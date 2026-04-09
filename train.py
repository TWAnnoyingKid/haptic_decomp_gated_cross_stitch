#!/usr/bin/env python3
"""
PBR Decomposition — Full Unfreeze + GatedCrossStitch Training

Backbone 全部解凍，GatedCrossStitch 全部可訓練。
兩組 optimizer：backbone / crossstitch。

GatedCrossStitch（3 分支：Local cross-map + Global cross-map + Condition）
取代 TokenGate、CrossStitch、CondLayerInjector。
SA 回到 N tokens（非 2N），CA/FFN 各跑一次，直接用 diffusers 標準 forward。
cond_tokens 預計算一次，20 層共用。

使用方式：
    python train.py --config configs/pbr_decomp.yaml
"""

import os
import re
import argparse
import math
import shutil
import threading
from pathlib import Path
from typing import Dict, Any, List, Optional

os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from diffusers import SanaTransformer2DModel, FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling
from tqdm.auto import tqdm

from data.dataset import PBRDecompDataset, pbr_decomp_collate_fn

from models.modifications import (
    wrap_regional_cross_attention,
    set_regional_info,
    clear_regional_info,
    project_regional_embeddings,
    build_regional_info,
    full_unfreeze,
    build_optimizer_groups,
    save_trainable_state,
    load_trainable_state,
)
from models.gated_crossstitch import (
    MultiScaleGatedCrossStitch,
    create_uv_projection,
    precompute_cond_tokens,
    set_cond_tokens,
    clear_cond_tokens,
)
from models.sana_with_gated_crossstitch import integrate_gcs_into_transformer, set_gcs_active

from utils import (
    set_seed, load_yaml, save_yaml, rms_norm,
    MetricTracker, Logger, create_scheduler,
)
from data.renderer import render_baked_texture, random_light_config
from autoclip.autoclip import autoclip_gradient
from inference import (
    generate_pbr as inference_generate_pbr,
    load_vae as inference_load_vae,
    load_text_encoder as inference_load_text_encoder,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="PBR Decomp Training (Full Unfreeze)")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--resume", type=str, default=None)
    return parser.parse_args()


def _resolve_optional_ckpt_path(path_str: str) -> Path:
    """Resolve checkpoint path: absolute, cwd-relative, or relative to train.py dir."""
    p = Path(path_str)
    if p.is_file():
        return p.resolve()
    cand = Path(__file__).resolve().parent / p
    if cand.is_file():
        return cand.resolve()
    cand = Path.cwd() / p
    if cand.is_file():
        return cand.resolve()
    return p.resolve()


def count_trainable_params_unique(*modules) -> int:
    """Count requires_grad params without double-counting shared tensors."""
    seen = set()
    total = 0
    for m in modules:
        if m is None:
            continue
        for p in m.parameters():
            if not p.requires_grad:
                continue
            pid = id(p)
            if pid in seen:
                continue
            seen.add(pid)
            total += p.numel()
    return total


# ============================================================
# Model Loading
# ============================================================

def load_model(config, device, dtype):
    """
    載入模型流程 (GatedCrossStitch single-stream):
      1. Base SANA (pretrained 32ch)
      2. GatedCrossStitch 整合 (3 branches: Local + Global + Condition)
      3. UVPosProjection
      4. Regional Cross-Attention
      5. Full Unfreeze

    Returns:
        transformer, uv_proj, crossstitch (MultiScaleGatedCrossStitch)
    """
    model_cfg = config['model']
    cs_cfg    = config.get('crossstitch', {})
    use_cs    = cs_cfg.get('enabled', True)

    # ── 1. Base SANA (32ch, no expansion) ──────────────────
    print("[Model] Loading SANA transformer...")
    transformer = SanaTransformer2DModel.from_pretrained(
        model_cfg['pretrained_model'],
        subfolder="transformer",
        torch_dtype=dtype,
    ).to(device)

    num_blocks  = len(transformer.transformer_blocks)
    hidden_size = (transformer.config.num_attention_heads *
                   transformer.config.attention_head_dim)
    print(f"[Model] {num_blocks} blocks, hidden_size={hidden_size}")

    # ── 2. GatedCrossStitch ─────────────────────────────────
    crossstitch = None
    if use_cs:
        insert_positions = cs_cfg.get('insert_positions', None)
        if insert_positions is None:
            insert_positions = list(range(num_blocks))
        cond_reduction = cs_cfg.get('cond_reduction', 8)

        crossstitch = MultiScaleGatedCrossStitch(
            num_layers=num_blocks,
            num_maps=3,
            channels=hidden_size,
            insert_positions=insert_positions,
            cond_reduction=cond_reduction,
        ).to(device)

        from_t2i = cs_cfg.get("from_t2i", False)
        if from_t2i:
            t2i_path = _resolve_optional_ckpt_path(str(from_t2i))
            if t2i_path.is_file():
                sd = torch.load(str(t2i_path), map_location=device, weights_only=True)
                missing, unexpected = crossstitch.load_state_dict(sd, strict=False)
                print(
                    f"[Model] from_t2i CrossStitch ← {t2i_path} "
                    f"(missing={len(missing)}, unexpected={len(unexpected)})"
                )
            else:
                print(f"[Model] WARNING: from_t2i path not found: {t2i_path}")

        integrate_gcs_into_transformer(
            transformer=transformer,
            gcs_module=crossstitch,
            insert_positions=insert_positions,
            num_maps=3,
        )
        set_gcs_active(transformer, True)

        cs_p = crossstitch.get_params_count()
        print(f"[Model] GatedCrossStitch integrated ({len(insert_positions)} layers, "
              f"{cs_p/1e6:.1f}M params, cond_reduction={cond_reduction})")
    else:
        print("[Model] GatedCrossStitch DISABLED")

    # ── 3. UVPosProjection ─────────────────────────────────
    uv_proj = create_uv_projection(transformer, device, dtype)

    # ── 4. Regional Cross-Attention ────────────────────────
    wrap_regional_cross_attention(transformer)

    # ── 5. Full Unfreeze ───────────────────────────────────
    print("[Model] Full backbone unfreeze...")
    full_unfreeze(transformer)

    return transformer, uv_proj, crossstitch


# ============================================================
# Batch Preparation
# ============================================================

def prepare_batch(batch, sched_timesteps_cuda, sched_sigmas_cuda, device, dtype,
                  vae_scale=0.41407, use_rms_norm=True):
    """Prepare batch. z_baked/uv_pos are NOT repeated (B, not B*3)."""
    B        = batch['z_albedo'].shape[0]
    H, W     = batch['z_albedo'].shape[-2:]

    z_gt = torch.stack([
        batch['z_albedo'], batch['z_normal'], batch['z_scalar']
    ], dim=1).view(B * 3, 32, H, W).to(device, dtype, non_blocking=True) * vae_scale

    noise = torch.randn_like(z_gt)

    u = compute_density_for_timestep_sampling(
        weighting_scheme='logit_normal', batch_size=B,
        logit_mean=0.0, logit_std=1.0,
        device=device,
    )
    u = torch.clamp(u.to(dtype), 0.0, 1.0 - 1e-8)

    num_ts  = len(sched_timesteps_cuda)
    indices = (u * num_ts).long().clamp(0, num_ts - 1)
    timesteps = sched_timesteps_cuda[indices]
    sigmas    = sched_sigmas_cuda[indices]
    while sigmas.ndim < z_gt.ndim:
        sigmas = sigmas.unsqueeze(-1)

    sigmas_3    = sigmas.repeat_interleave(3, dim=0)
    timesteps_3 = timesteps.repeat_interleave(3)

    z_noisy = (1 - sigmas_3) * z_gt + sigmas_3 * noise

    z_baked = batch['z_baked'].to(device, dtype, non_blocking=True) * vae_scale
    uv_pos  = batch['uv_pos'].to(device, dtype, non_blocking=True)

    mask     = batch['mask'].to(device, non_blocking=True)
    mask_rep = mask.unsqueeze(1).expand(B, 3, H, W).reshape(B * 3, H, W)

    embs_gpu  = batch['embs_stacked'].to(device, dtype, non_blocking=True)
    masks_gpu = batch['masks_stacked'].to(device, non_blocking=True)

    cap_drop_mask = torch.tensor(batch['caption_dropped'], device=device)
    if cap_drop_mask.any():
        embs_gpu[cap_drop_mask] = 0.0

    EMB_D = embs_gpu.shape[-1]
    if use_rms_norm:
        flat = embs_gpu.reshape(-1, embs_gpu.shape[-2], EMB_D)
        flat = rms_norm(flat)
        embs_gpu = flat.view(embs_gpu.shape)

    text_embs_expanded  = []
    attn_masks_expanded = []
    for b_idx in range(B):
        K = batch['K_list'][b_idx]
        for mi in range(3):
            text_embs_expanded.append(list(embs_gpu[b_idx, :K, mi].unbind(0)))
            attn_masks_expanded.append(list(masks_gpu[b_idx, :K].unbind(0)))

    first_emb = embs_gpu[0, 0, 0]
    SEQ = first_emb.shape[0]
    dummy_text  = first_emb.unsqueeze(0).expand(B * 3, -1, -1)
    dummy_amask = torch.ones(B * 3, SEQ, device=device, dtype=torch.bool)

    return {
        'z_noisy':             z_noisy,
        'z_baked':             z_baked,
        'uv_pos':              uv_pos,
        'z_gt':                z_gt,
        'noise':               noise,
        'timesteps':           timesteps_3,
        'sigmas':              sigmas_3,
        'mask':                mask_rep,
        'text_embs_regional':  text_embs_expanded,
        'attn_masks_regional': attn_masks_expanded,
        'dummy_text':          dummy_text,
        'dummy_attn_mask':     dummy_amask,
    }


# ============================================================
# Training Step
# ============================================================

def train_step(transformer, uv_proj, batch_prepared, optimizer,
               max_grad_norm, grad_accum, accum_idx, dtype,
               use_autoclip=False, grad_history=None, autoclip_percentile=10,
               train_cfg=None):
    z_noisy   = batch_prepared['z_noisy']
    z_baked   = batch_prepared['z_baked']
    uv_pos    = batch_prepared['uv_pos']
    z_gt      = batch_prepared['z_gt']
    noise     = batch_prepared['noise']
    timesteps = batch_prepared['timesteps']
    mask      = batch_prepared['mask']

    H, W = z_noisy.shape[-2:]

    proj_embs, proj_masks = project_regional_embeddings(
        transformer,
        batch_prepared['text_embs_regional'],
        batch_prepared['attn_masks_regional'],
    )

    stride  = transformer.patch_embed.proj.stride
    s       = stride[0] if isinstance(stride, tuple) else stride
    token_h, token_w = H // s, W // s
    regional_info = build_regional_info(
        mask, proj_embs, proj_masks, token_h, token_w)
    set_regional_info(transformer, regional_info)

    cond_tokens = precompute_cond_tokens(
        z_baked, uv_pos, transformer.patch_embed.proj, uv_proj)
    set_cond_tokens(transformer, cond_tokens)

    with torch.amp.autocast('cuda', dtype=dtype):
        v_pred = transformer(
            hidden_states=z_noisy,
            timestep=timesteps,
            encoder_hidden_states=batch_prepared['dummy_text'],
            encoder_attention_mask=batch_prepared['dummy_attn_mask'].bool(),
            return_dict=False,
        )[0]
        if torch.isnan(v_pred).any() or torch.isinf(v_pred).any():
            raise RuntimeError(
                "v_pred contains NaN/Inf. Enable gradient_checkpointing or reduce "
                "batch/accumulation; check GatedCrossStitch (fp32) and learning rate."
            )

        target   = noise - z_gt
        loss_per = F.mse_loss(v_pred, target, reduction='none').mean(dim=(1, 2, 3))

        B3     = z_noisy.shape[0]
        loss_a = loss_per[0::3].mean()
        loss_n = loss_per[1::3].mean()
        loss_s = loss_per[2::3].mean()

        _cfg = train_cfg or {}
        loss_scheme = _cfg.get('loss_scheme', 'mean')
        if loss_scheme == 'mean':
            loss = (loss_a + loss_n + loss_s) / 3.0 / grad_accum
        elif loss_scheme == 'weighted':
            w_albedo = _cfg.get('w_albedo', 1.0)
            w_normal = _cfg.get('w_normal', 1.0)
            w_scalar = _cfg.get('w_scalar', 1.0)
            total_weight = w_albedo + w_normal + w_scalar
            loss = (w_albedo * loss_a + w_normal * loss_n + w_scalar * loss_s) / total_weight / grad_accum
        elif loss_scheme == 'weighted_sum':
            w_albedo = _cfg.get('w_albedo', 1.0)
            w_normal = _cfg.get('w_normal', 1.0)
            w_scalar = _cfg.get('w_scalar', 1.0)
            loss = (w_albedo * loss_a + w_normal * loss_n + w_scalar * loss_s) / grad_accum
        else:
            loss = (loss_a + loss_n + loss_s) / 3.0 / grad_accum

    loss.backward()

    clear_regional_info(transformer)
    clear_cond_tokens(transformer)

    grad_norm = 0.0
    if (accum_idx + 1) % grad_accum == 0:
        all_params = []
        for pg in optimizer.param_groups:
            all_params.extend([p for p in pg['params'] if p.grad is not None])

        if use_autoclip:
            grad_norm = autoclip_gradient(
                all_params, grad_history, autoclip_percentile)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(
                all_params, max_grad_norm).item()

        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    return {
        'loss':        loss.item() * grad_accum,
        'loss_albedo': loss_a.item(),
        'loss_normal': loss_n.item(),
        'loss_scalar': loss_s.item(),
        'grad_norm':   grad_norm,
    }


# ============================================================
# Hugging Face Hub（與 haptic3d_fft 同思路：登入 + 背景上傳）
# ============================================================

def ensure_hf_login() -> None:
    """HF_TOKEN / HUGGING_FACE_HUB_TOKEN 登入；否則嘗試使用已快取的 huggingface-cli 登入。"""
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    if token:
        try:
            from huggingface_hub import login
            login(token=token)
            print("[HF] Logged in with HF_TOKEN / HUGGING_FACE_HUB_TOKEN")
        except Exception as e:
            print(f"[HF] Warning: login with token failed: {e}")
        return
    try:
        from huggingface_hub import whoami
        whoami()
        print("[HF] Using existing Hugging Face login (cache / huggingface-cli)")
    except Exception:
        print(
            "[HF] Warning: not logged in. Set HF_TOKEN or run: huggingface-cli login"
        )


def _upload_checkpoint_to_hf_background(
    repo_id: str,
    local_dir: str,
    path_in_repo: str,
) -> None:
    """背景上傳整個 checkpoint 目錄到 repo 的 path_in_repo 子路徑（不阻塞訓練）。"""

    def upload_task():
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            try:
                api.create_repo(repo_id=repo_id, repo_type="model", exist_ok=True)
            except Exception:
                pass
            print(
                f"[HF Upload] Starting: {local_dir} → {repo_id} (path={path_in_repo})",
                flush=True,
            )
            api.upload_folder(
                folder_path=local_dir,
                path_in_repo=path_in_repo,
                repo_id=repo_id,
                repo_type="model",
                commit_message=f"checkpoint {path_in_repo}",
            )
            print(
                f"[HF Upload] Done: {repo_id}/{path_in_repo}",
                flush=True,
            )
        except Exception as e:
            print(f"[HF Upload] Failed ({path_in_repo}): {e}", flush=True)

    threading.Thread(target=upload_task, daemon=True).start()


# ============================================================
# Checkpoint
# ============================================================

_CKPT_DIR_RE = re.compile(r"^checkpoint-(\d+)$")


def prune_checkpoints_before_save(
    checkpoints_root: Path,
    keep_max: int,
    incoming_step: int,
) -> None:
    """
    在寫入 checkpoint-{incoming_step} 之前，確保完成後至多 keep_max 個 checkpoint-* 目錄。
    若會超過，反覆刪除「step 最小」且可刪的目錄（不刪即將覆寫的 incoming_step 目錄）。
    """
    checkpoints_root = Path(checkpoints_root)
    if not checkpoints_root.is_dir() or keep_max < 1:
        return

    def list_ckpts():
        out = []
        for d in checkpoints_root.iterdir():
            if not d.is_dir():
                continue
            m = _CKPT_DIR_RE.match(d.name)
            if m:
                out.append((int(m.group(1)), d))
        return out

    while True:
        items = list_ckpts()
        steps_exist = {s for s, _ in items}
        incoming_exists = incoming_step in steps_exist
        n_after = len(items) if incoming_exists else len(items) + 1
        if n_after <= keep_max:
            break
        if incoming_exists:
            deletable = [x for x in items if x[0] != incoming_step]
        else:
            deletable = list(items)
        if not deletable:
            break
        deletable.sort(key=lambda x: x[0])
        _, path = deletable[0]
        shutil.rmtree(path)
        print(f"[Checkpoint] Pruned (max={keep_max}): removed {path.name}", flush=True)


def save_checkpoint(transformer, uv_proj, crossstitch,
                    optimizer, lr_scheduler, global_step, save_dir,
                    hf_repo_id: Optional[str] = None,
                    hf_path_in_repo: Optional[str] = None,
                    max_checkpoints: Optional[int] = None):
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    m_dir = _CKPT_DIR_RE.match(save_dir.name)
    if max_checkpoints and m_dir:
        prune_checkpoints_before_save(
            save_dir.parent, max_checkpoints, int(m_dir.group(1))
        )

    save_trainable_state(transformer, uv_proj, crossstitch, save_dir)

    ts_path = save_dir / "training_state.pt"
    tmp_path = save_dir / "training_state.pt.tmp"
    try:
        torch.save({
            'optimizer': optimizer.state_dict(),
            'scheduler': lr_scheduler.state_dict() if lr_scheduler else None,
            'step':      global_step,
        }, tmp_path)
        tmp_path.replace(ts_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    print(f"[Checkpoint] step={global_step} → {save_dir}")

    if hf_repo_id and hf_path_in_repo:
        _upload_checkpoint_to_hf_background(
            hf_repo_id, str(save_dir.resolve()), hf_path_in_repo,
        )


def load_checkpoint(transformer, uv_proj, crossstitch,
                    optimizer, lr_scheduler, ckpt_dir, device):
    ckpt_dir = Path(ckpt_dir)

    load_trainable_state(transformer, uv_proj, crossstitch, ckpt_dir, device)

    ts_path = ckpt_dir / "training_state.pt"
    step = 0
    if ts_path.exists():
        ts = torch.load(ts_path, map_location=device, weights_only=True)
        optimizer.load_state_dict(ts['optimizer'])
        if lr_scheduler and ts.get('scheduler'):
            lr_scheduler.load_state_dict(ts['scheduler'])
        step = ts.get('step', 0)
        print(f"[Checkpoint] Loaded training state, step={step}")

    return step


# ============================================================
# Validation Metrics
# ============================================================

def _img_to_tensor01(img_path: Path, device: torch.device) -> torch.Tensor:
    arr = np.array(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _psnr(pred: torch.Tensor, gt: torch.Tensor) -> float:
    mse = F.mse_loss(pred, gt).item()
    return float(-10.0 * math.log10(max(mse, 1e-12)))


def _ssim_simple(pred: torch.Tensor, gt: torch.Tensor) -> float:
    C1 = 0.01 ** 2
    C2 = 0.03 ** 2
    channels = pred.shape[1]
    size = 11
    sigma = 1.5

    coords = torch.arange(size, device=pred.device, dtype=pred.dtype) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel_2d = (g[:, None] * g[None, :]).view(1, 1, size, size)
    kernel = kernel_2d.repeat(channels, 1, 1, 1)

    mu_x = F.conv2d(pred, kernel, padding=size // 2, groups=channels)
    mu_y = F.conv2d(gt, kernel, padding=size // 2, groups=channels)

    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y

    sigma_x2 = F.conv2d(pred * pred, kernel, padding=size // 2, groups=channels) - mu_x2
    sigma_y2 = F.conv2d(gt * gt, kernel, padding=size // 2, groups=channels) - mu_y2
    sigma_xy = F.conv2d(pred * gt, kernel, padding=size // 2, groups=channels) - mu_xy

    ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / (
        (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + 1e-12
    )
    return float(ssim_map.mean().item())


def _try_init_lpips(device: torch.device):
    try:
        import lpips
        model = lpips.LPIPS(net='alex').to(device).eval()
        return model
    except Exception:
        return None


def _lpips_score(lpips_model, pred: torch.Tensor, gt: torch.Tensor) -> float:
    if lpips_model is None:
        return float("nan")
    with torch.no_grad():
        p = pred * 2.0 - 1.0
        g = gt * 2.0 - 1.0
        return float(lpips_model(p, g).mean().item())


def _build_validation_samples(dataset: PBRDecompDataset, val_cfg: Dict[str, Any]) -> List[Path]:
    max_samples = int(val_cfg.get('max_val_samples', 8))
    val_samples_dir = val_cfg.get('samples_dir', None)
    split_ratio = float(val_cfg.get('split_ratio', 0.1))
    split_seed = int(val_cfg.get('split_seed', 1234))

    if val_samples_dir:
        root = Path(val_samples_dir)
        if root.exists():
            samples = sorted([
                d for d in root.iterdir()
                if d.is_dir() and (d / "latents.npz").exists() and (d / "metadata.npz").exists()
            ])
            return samples[:max_samples]

    all_samples = [Path(p) for p in dataset.samples]
    if len(all_samples) == 0:
        return []
    rng = np.random.default_rng(split_seed)
    idx = np.arange(len(all_samples))
    rng.shuffle(idx)
    val_count = max(1, int(len(all_samples) * split_ratio))
    val_idx = idx[:val_count]
    samples = [all_samples[int(i)] for i in val_idx]
    return samples[:max_samples]


@torch.no_grad()
def run_validation_metrics(
    transformer, uv_proj, crossstitch, dataset: PBRDecompDataset,
    config: Dict[str, Any],
    device: torch.device, dtype: torch.dtype, logger: Logger, global_step: int,
):
    val_cfg = config.get('validation', {})
    max_samples = int(val_cfg.get('max_val_samples', 8))
    num_steps = int(val_cfg.get('num_inference_steps', 30))
    use_cfg = bool(val_cfg.get('use_cfg', False))
    guidance_scale = float(val_cfg.get('guidance_scale', 1.0))
    cfg_zero_star = bool(val_cfg.get('cfg_zero_star', False))
    cfg_zero_star_zero_init = bool(val_cfg.get('cfg_zero_star_zero_init', True))
    seed_base = int(val_cfg.get('seed', 1234))

    model_cfg = config['model']
    vae_scale = float(model_cfg.get('vae_scale_factor', 0.41407))

    cache_key = (str(device), model_cfg['pretrained_model'])
    if not hasattr(run_validation_metrics, "_runtime_cache"):
        run_validation_metrics._runtime_cache = {}
    runtime_cache = run_validation_metrics._runtime_cache
    if cache_key not in runtime_cache:
        runtime_cache[cache_key] = {
            "vae": inference_load_vae(device),
            "text_pipe": inference_load_text_encoder(model_cfg['pretrained_model'], device),
        }
    vae = runtime_cache[cache_key]["vae"]
    text_pipe = runtime_cache[cache_key]["text_pipe"]
    # 上一輪 validation 結束時會把它們搬到 CPU 釋放 VRAM，
    # 這裡搬回 device 確保 encode_prompt() 產出的 tensor 在 GPU 上。
    vae.to(device)
    text_pipe.to(device)
    noise_scheduler = FlowMatchEulerDiscreteScheduler()

    lpips_model = _try_init_lpips(device)
    if lpips_model is None:
        logger.info("[Val] LPIPS not available, will log NaN for LPIPS metrics")

    meter = {
        'psnr/albedo': [], 'ssim/albedo': [], 'lpips/albedo': [],
        'psnr/normal': [], 'ssim/normal': [], 'lpips/normal': [],
        'psnr/scalar': [], 'ssim/scalar': [], 'lpips/scalar': [],
        'relight/psnr': [], 'relight/ssim': [], 'relight/lpips': [],
    }

    samples = _build_validation_samples(dataset, val_cfg)
    logger.info(
        f"[Val] Running metrics on {len(samples)} samples @ step {global_step} "
        f"(inference: {'CFG' if use_cfg else 'single-pass'})"
    )

    max_save_images = int(val_cfg.get('max_save_images', 4))
    vis_dir = Path(config['output']['output_dir']) / "val_samples" / f"step_{global_step}"
    if max_save_images > 0:
        vis_dir.mkdir(parents=True, exist_ok=True)

    val_compare_chunks: List[np.ndarray] = []

    for i, sample_dir in enumerate(samples):
        sample_dir = Path(sample_dir)
        npz = np.load(sample_dir / "latents.npz", allow_pickle=True)
        meta = np.load(sample_dir / "metadata.npz", allow_pickle=True)

        z_baked = torch.from_numpy(npz['z_baked'].astype(np.float32)).to(device, dtype) * vae_scale
        uv_pos = torch.from_numpy(npz['uv_pos'].astype(np.float32)).to(device, dtype)
        mask = torch.from_numpy(npz['mask'].astype(np.int64)).to(device)

        descriptions = [str(x) for x in meta['descriptions'].tolist()]
        if len(descriptions) < int(mask.max().item()) + 1:
            descriptions = descriptions + [descriptions[-1]] * ((int(mask.max().item()) + 1) - len(descriptions))

        pred = inference_generate_pbr(
            transformer=transformer,
            noise_scheduler=noise_scheduler,
            text_pipeline=text_pipe,
            vae=vae,
            z_baked=z_baked,
            uv_pos=uv_pos,
            mask=mask,
            descriptions=descriptions[:int(mask.max().item()) + 1],
            config=config,
            uv_proj=uv_proj,
            num_steps=num_steps,
            use_cfg=use_cfg,
            guidance_scale=guidance_scale,
            cfg_zero_star=cfg_zero_star,
            cfg_zero_star_zero_init=cfg_zero_star_zero_init,
            seed=seed_base + i,
            device=device,
            dtype=dtype,
        )

        gt_albedo = _img_to_tensor01(sample_dir / "albedo_gt.png", device)
        gt_normal = _img_to_tensor01(sample_dir / "normal_gt.png", device)
        gt_scalar = _img_to_tensor01(sample_dir / "scalar_gt.png", device)

        pred_albedo = pred['albedo'].float().clamp(0, 1)
        pred_normal = pred['normal'].float().clamp(0, 1) if 'normal' in pred else None
        pred_scalar = pred['scalar'].float().clamp(0, 1)

        metrics_pairs = [
            ("albedo", pred_albedo, gt_albedo),
            ("scalar", pred_scalar, gt_scalar),
        ]
        if pred_normal is not None:
            metrics_pairs.append(("normal", pred_normal, gt_normal))
        for name, p, g in metrics_pairs:
            meter[f'psnr/{name}'].append(_psnr(p, g))
            meter[f'ssim/{name}'].append(_ssim_simple(p, g))
            meter[f'lpips/{name}'].append(_lpips_score(lpips_model, p, g))

        decode_h, decode_w = gt_albedo.shape[-2], gt_albedo.shape[-1]
        macro_normals = meta['macro_normals'].astype(np.float32)
        macro_normals_t = torch.from_numpy(macro_normals).to(device)

        if 'fragment_mask_full' in meta:
            frag_mask = meta['fragment_mask_full'].astype(np.int64)
            frag_mask_t = torch.from_numpy(frag_mask).to(device)
            frag_mask_t = frag_mask_t.clamp(min=0, max=macro_normals_t.shape[0] - 1)
            macro_map = macro_normals_t[frag_mask_t]
            macro_map = F.normalize(macro_map, dim=-1)
        elif (sample_dir / "full_masks.npz").exists():
            full_masks = np.load(sample_dir / "full_masks.npz", allow_pickle=True)
            frag_mask = full_masks['fragment_mask'].astype(np.int64)
            frag_mask_t = torch.from_numpy(frag_mask).to(device)
            frag_mask_t = frag_mask_t.clamp(min=0, max=macro_normals_t.shape[0] - 1)
            macro_map = macro_normals_t[frag_mask_t]
            macro_map = F.normalize(macro_map, dim=-1)
        else:
            frag_mask_small = meta['frag_mask'].astype(np.int64)
            fm_t = torch.from_numpy(frag_mask_small).to(device)
            fm_t = fm_t.clamp(min=0, max=macro_normals_t.shape[0] - 1)
            macro_map_small = macro_normals_t[fm_t]
            macro_map = F.interpolate(
                macro_map_small.permute(2, 0, 1).unsqueeze(0),
                size=(decode_h, decode_w), mode='bilinear', align_corners=False,
            ).squeeze(0).permute(1, 2, 0)
            macro_map = F.normalize(macro_map, dim=-1)

        gt_n = (gt_normal.permute(0, 2, 3, 1)[0] * 2.0 - 1.0).clamp(-1, 1)
        gt_n = F.normalize(gt_n, dim=-1)

        gt_h = gt_scalar[:, 0:1].permute(0, 2, 3, 1)[0]
        gt_r = gt_scalar[:, 1:2].permute(0, 2, 3, 1)[0]
        gt_m = gt_scalar[:, 2:3].permute(0, 2, 3, 1)[0]

        pr_a_hw3 = pred_albedo.permute(0, 2, 3, 1)[0]
        gt_a_hw3 = gt_albedo.permute(0, 2, 3, 1)[0]
        pr_h_hw1 = pred_scalar[:, 0:1].permute(0, 2, 3, 1)[0]
        pr_r_hw1 = pred_scalar[:, 1:2].permute(0, 2, 3, 1)[0]
        pr_m_hw1 = pred_scalar[:, 2:3].permute(0, 2, 3, 1)[0]

        if pred_normal is not None:
            pr_n = (pred_normal.permute(0, 2, 3, 1)[0] * 2.0 - 1.0).clamp(-1, 1)
            pr_n = F.normalize(pr_n, dim=-1)
        else:
            pr_n = gt_n

        light_cfg = random_light_config(np.random.default_rng(seed_base + 10000 + i))
        pred_relit, _ = render_baked_texture(
            basecolor=pr_a_hw3, normal=pr_n, roughness=pr_r_hw1, metallic=pr_m_hw1,
            height=pr_h_hw1, perpixel_normals=macro_map, light_config=light_cfg,
        )
        gt_relit, _ = render_baked_texture(
            basecolor=gt_a_hw3, normal=gt_n, roughness=gt_r, metallic=gt_m,
            height=gt_h, perpixel_normals=macro_map, light_config=light_cfg,
        )
        pred_relit = pred_relit.permute(2, 0, 1).unsqueeze(0).clamp(0, 1)
        gt_relit = gt_relit.permute(2, 0, 1).unsqueeze(0).clamp(0, 1)

        meter['relight/psnr'].append(_psnr(pred_relit, gt_relit))
        meter['relight/ssim'].append(_ssim_simple(pred_relit, gt_relit))
        meter['relight/lpips'].append(_lpips_score(lpips_model, pred_relit, gt_relit))

        if i < max_save_images:
            sid = vis_dir / f"sample_{i:02d}"
            sid.mkdir(parents=True, exist_ok=True)

            pairs = [
                (gt_albedo, pred_albedo, "albedo"),
                (gt_normal, pred_normal if pred_normal is not None else gt_normal, "normal"),
                (gt_scalar, pred_scalar, "scalar"),
                (gt_relit, pred_relit, "relit"),
            ]
            ref_h, ref_w = gt_albedo.shape[-2], gt_albedo.shape[-1]
            row_gt, row_pr = [], []
            for g_t, p_t, _ in pairs:
                g_np = (g_t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                p_np = (p_t[0].permute(1, 2, 0).clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
                if g_np.shape[:2] != (ref_h, ref_w):
                    g_np = np.array(Image.fromarray(g_np).resize((ref_w, ref_h), Image.LANCZOS))
                if p_np.shape[:2] != (ref_h, ref_w):
                    p_np = np.array(Image.fromarray(p_np).resize((ref_w, ref_h), Image.LANCZOS))
                row_gt.append(g_np)
                row_pr.append(p_np)
            concat = np.concatenate([
                np.concatenate(row_gt, axis=1),
                np.concatenate(row_pr, axis=1),
            ], axis=0)
            Image.fromarray(concat).save(str(sid / "compare.png"))
            val_compare_chunks.append(concat)

    # W&B：同一 step 上傳多張圖（list[wandb.Image]），Media 面板可随 step 滑動一次看齊所有 sample
    wandb_media = {}
    if val_compare_chunks and logger.use_wandb and logger.wandb_run is not None:
        import wandb
        wandb_media["val/samples"] = [
            wandb.Image(
                arr,
                caption=f"sample_{i:02d} ({i + 1}/{len(val_compare_chunks)}) @ step {global_step}",
            )
            for i, arr in enumerate(val_compare_chunks)
        ]

    out = {}
    for k, v in meter.items():
        if len(v) == 0:
            out[f'val/{k}'] = float("nan")
        else:
            arr = np.array(v, dtype=np.float64)
            out[f'val/{k}'] = float(np.nanmean(arr))
    logger.log_metrics(
        global_step, out,
        wandb_media=wandb_media if wandb_media else None,
    )
    logger.info("[Val] " + " | ".join([f"{k}={v:.4f}" for k, v in out.items() if not math.isnan(v)]))

    for obj in runtime_cache.get(cache_key, {}).values():
        if hasattr(obj, 'to'):
            obj.to('cpu')
    del lpips_model
    torch.cuda.empty_cache()


# ============================================================
# Main
# ============================================================

def main():
    args   = parse_args()
    config = load_yaml(args.config)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    dtype  = (torch.bfloat16
              if config['hardware'].get('mixed_precision') == 'bf16'
              else torch.float32)
    set_seed(config['hardware'].get('seed', 42))

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    output_dir = Path(config['output']['output_dir'])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "checkpoints").mkdir(exist_ok=True)
    save_yaml(config, str(output_dir / "config.yaml"))

    ckpt_cfg = config.get('checkpointing', {})
    hf_repo_id = ckpt_cfg.get('hf_repo_id') or "DanielChinGuy/decomp"
    hf_upload = ckpt_cfg.get('hf_upload', True)
    if hf_repo_id and hf_upload:
        ensure_hf_login()

    log_cfg = config.get('logging', {})
    logger  = Logger(
        output_dir=str(output_dir),
        name="train_pbr_decomp",
        use_wandb=log_cfg.get('use_wandb', False),
        wandb_project=log_cfg.get('wandb_project', 'haptic3d_pbr_decomp'),
        wandb_run_name=log_cfg.get('wandb_run_name'),
        config=config,
    )

    # ── 模型 ──────────────────────────────────────────────
    logger.info("Loading model (FFT + GatedCrossStitch)...")
    transformer, uv_proj, crossstitch = load_model(config, device, dtype)

    if config['training'].get('gradient_checkpointing', False):
        transformer.enable_gradient_checkpointing()
        if hasattr(transformer, 'enable_input_require_grads'):
            transformer.enable_input_require_grads()
        logger.info("Gradient checkpointing enabled")

    noise_scheduler = FlowMatchEulerDiscreteScheduler()

    # ── 資料 ──────────────────────────────────────────────
    data_cfg  = config['data']
    train_cfg = config['training']

    dataset = PBRDecompDataset(
        samples_dir=data_cfg['samples_dir'],
        text_embs_dir=data_cfg['text_embs_dir'],
        latent_resolution=data_cfg.get('latent_resolution', 32),
        baked_drop_prob=data_cfg.get('baked_drop_prob', 0.0),
        uv_drop_prob=data_cfg.get('uv_drop_prob', 0.05),
        caption_drop_prob=data_cfg.get('caption_drop_prob', 0.10),
    )
    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=train_cfg['batch_size'],
        shuffle=True,
        num_workers=config['hardware'].get('num_workers', 8),
        pin_memory=config['hardware'].get('pin_memory', True),
        persistent_workers=True,
        prefetch_factor=config['hardware'].get('prefetch_factor', 4),
        collate_fn=pbr_decomp_collate_fn,
        drop_last=True,
    )
    logger.info(f"Dataset: {len(dataset)} samples")

    # ── Optimizer ───────────────────────────────────────────
    base_lr = train_cfg['learning_rate']
    cs_lr   = config.get('crossstitch', {}).get('learning_rate', base_lr)

    param_groups = build_optimizer_groups(
        transformer=transformer,
        uv_proj=uv_proj,
        crossstitch=crossstitch,
        backbone_lr=base_lr,
        cs_lr=cs_lr,
    )

    use_fused = (config['training'].get('fused_optimizer', False)
                 and device.type == 'cuda')
    optimizer = torch.optim.AdamW(
        param_groups,
        betas=(0.9, 0.999),
        weight_decay=0.01,
        fused=use_fused,
    )
    if use_fused:
        logger.info("[Optimizer] fused AdamW enabled")

    max_steps  = train_cfg['max_train_steps']
    grad_accum = train_cfg['gradient_accumulation_steps']

    lr_scheduler = create_scheduler(
        optimizer=optimizer,
        scheduler_type=train_cfg.get('lr_scheduler', 'cosine'),
        num_warmup_steps=train_cfg.get('lr_warmup_steps', 500),
        num_training_steps=max_steps,
        min_lr_ratio=train_cfg.get('min_lr_ratio', 0.1),
    )

    # ── Resume ────────────────────────────────────────────
    global_step = 0
    if args.resume:
        global_step = load_checkpoint(
            transformer, uv_proj, crossstitch, optimizer, lr_scheduler,
            args.resume, device)

        lr_map = {
            'backbone': base_lr,
            'crossstitch': cs_lr,
        }
        for pg in optimizer.param_groups:
            name = pg.get('name', '')
            if name in lr_map:
                old_lr = pg['lr']
                pg['lr'] = lr_map[name]
                pg['initial_lr'] = lr_map[name]
                if old_lr != lr_map[name]:
                    logger.info(f"[Resume] Override LR: {name} {old_lr:.1e} → {lr_map[name]:.1e}")

    # ── Training Loop ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("Starting PBR Decomp training (Full Unfreeze)")
    total_trainable = count_trainable_params_unique(
        transformer, uv_proj, crossstitch)
    logger.info(f"Total trainable: {total_trainable/1e6:.1f}M")
    logger.info("=" * 60)

    transformer.train()
    uv_proj.train()
    if crossstitch is not None:
        crossstitch.train()

    sched_timesteps_cuda = noise_scheduler.timesteps.to(device)
    sched_sigmas_cuda    = noise_scheduler.sigmas.to(device, dtype=dtype)

    vae_scale      = config['model'].get('vae_scale_factor', 0.41407)
    max_grad_norm  = train_cfg.get('max_grad_norm', 1.0)
    use_rms_norm   = train_cfg.get('rms_norm', True)
    val_cfg        = config.get('validation', {})
    do_validation  = bool(val_cfg.get('enabled', True))
    val_steps      = int(val_cfg.get('validation_steps', 1000))
    val_at_step0   = bool(val_cfg.get('run_at_step0', False))

    use_autoclip = isinstance(max_grad_norm, str) and max_grad_norm.lower() == 'auto'
    autoclip_percentile = 10
    grad_history: list = []
    if use_autoclip:
        logger.info("Gradient clipping: AutoClip (p=10, adaptive)")
    else:
        logger.info(f"Gradient clipping: fixed max_grad_norm={max_grad_norm}")

    metrics  = MetricTracker(['loss', 'loss_albedo', 'loss_normal', 'loss_scalar',
                               'grad_norm', 'lr'])
    progress = tqdm(range(global_step, max_steps), desc="Training")
    accum_idx = 0

    num_epochs = math.ceil((max_steps - global_step) * grad_accum
                           / max(len(dataloader), 1))

    if do_validation and val_at_step0:
        transformer.eval()
        uv_proj.eval()
        if crossstitch is not None:
            crossstitch.eval()
        try:
            run_validation_metrics(
                transformer=transformer, uv_proj=uv_proj,
                crossstitch=crossstitch,
                dataset=dataset, config=config,
                device=device, dtype=dtype,
                logger=logger, global_step=global_step,
            )
        finally:
            transformer.train()
            uv_proj.train()
            if crossstitch is not None:
                crossstitch.train()

    for epoch in range(num_epochs):
        for batch in dataloader:
            batch_prepared = prepare_batch(
                batch, sched_timesteps_cuda, sched_sigmas_cuda, device, dtype,
                vae_scale=vae_scale,
                use_rms_norm=use_rms_norm,
            )

            step_metrics = train_step(
                transformer=transformer,
                uv_proj=uv_proj,
                batch_prepared=batch_prepared,
                optimizer=optimizer,
                max_grad_norm=max_grad_norm,
                grad_accum=grad_accum,
                accum_idx=accum_idx,
                dtype=dtype,
                use_autoclip=use_autoclip,
                grad_history=grad_history,
                autoclip_percentile=autoclip_percentile,
                train_cfg=train_cfg,
            )

            accum_idx += 1
            if accum_idx % grad_accum != 0:
                continue

            global_step += 1
            lr_scheduler.step()

            step_metrics['lr'] = optimizer.param_groups[0]['lr']
            metrics.update(step_metrics)
            progress.update(1)

            if global_step % log_cfg.get('log_steps', 10) == 0:
                avgs = metrics.get_averages()
                msg  = (f"Step {global_step} | "
                        f"L:{avgs['loss']:.4f} "
                        f"A:{avgs['loss_albedo']:.4f} "
                        f"N:{avgs['loss_normal']:.4f} "
                        f"S:{avgs['loss_scalar']:.4f} | "
                        f"LR:{avgs['lr']:.2e}")
                progress.set_postfix_str(msg)
                logger.log_metrics(global_step, avgs)
                metrics.reset()

            ckpt_cfg = config.get('checkpointing', {})
            if global_step % ckpt_cfg.get('save_steps', 2000) == 0:
                _hf = ckpt_cfg.get('hf_repo_id') or "DanielChinGuy/decomp"
                _up = ckpt_cfg.get('hf_upload', True)
                _mc = ckpt_cfg.get('max_checkpoints', 4)
                save_checkpoint(
                    transformer, uv_proj, crossstitch,
                    optimizer, lr_scheduler, global_step,
                    output_dir / "checkpoints" / f"checkpoint-{global_step}",
                    hf_repo_id=_hf if (_hf and _up) else None,
                    hf_path_in_repo=f"checkpoint-{global_step}"
                    if (_hf and _up) else None,
                    max_checkpoints=_mc if _mc else None,
                )

            if do_validation and val_steps > 0 and global_step % val_steps == 0:
                transformer.eval()
                uv_proj.eval()
                if crossstitch is not None:
                    crossstitch.eval()
                try:
                    run_validation_metrics(
                        transformer=transformer, uv_proj=uv_proj,
                        crossstitch=crossstitch,
                        dataset=dataset, config=config,
                        device=device, dtype=dtype,
                        logger=logger, global_step=global_step,
                    )
                finally:
                    transformer.train()
                    uv_proj.train()
                    if crossstitch is not None:
                        crossstitch.train()

            if global_step >= max_steps:
                break
        if global_step >= max_steps:
            break

    progress.close()

    _ck = config.get('checkpointing', {})
    _hf = _ck.get('hf_repo_id') or "DanielChinGuy/decomp"
    _up = _ck.get('hf_upload', True)
    _mc = _ck.get('max_checkpoints', 4)
    save_checkpoint(
        transformer, uv_proj, crossstitch,
        optimizer, lr_scheduler, global_step,
        output_dir / "final",
        hf_repo_id=_hf if (_hf and _up) else None,
        hf_path_in_repo="final" if (_hf and _up) else None,
        max_checkpoints=_mc if _mc else None,
    )
    logger.info(f"Training completed → {output_dir / 'final'}")
    logger.finish()


if __name__ == "__main__":
    main()

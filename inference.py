#!/usr/bin/env python3
"""
PBR Decomposition Inference

輸入 baked UV + regional text，輸出 albedo / normal / scalar。
預設單次 forward（無 CFG）；主訊號為 z_baked（KV-expansion），text 僅區域提示。

Usage:
    python inference.py \
        --checkpoint output/pbr_decomp/final \
        --baked_uv /path/to/baked_uv.png \
        --descriptions "rusty iron" "polished wood" \
        --output_dir ./pbr_output
"""

import os
import json
import argparse
from pathlib import Path
from typing import List, Optional

import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
import numpy as np
from PIL import Image
from tqdm.auto import tqdm

from diffusers import (
    SanaTransformer2DModel,
    FlowMatchEulerDiscreteScheduler,
    AutoencoderDC,
    SanaPipeline,
)

from models.modifications import (
    load_trainable_state,
    wrap_regional_cross_attention,
    set_regional_info,
    clear_regional_info,
    project_regional_embeddings,
    build_regional_info,
)
from models.gated_crossstitch import (
    MultiScaleGatedCrossStitch,
    create_uv_projection,
    precompute_cond_tokens,
    set_cond_tokens,
    clear_cond_tokens,
)
from models.sana_with_gated_crossstitch import integrate_gcs_into_transformer, set_gcs_active
from utils import load_yaml, set_seed, rms_norm


def _resolve_optional_ckpt_path(path_str: str) -> Path:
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


# ============================================================
# Helpers
# ============================================================

def _rms_norm_regional_embeddings(text_embs_regional: List[List[torch.Tensor]]):
    """
    與 train.prepare_batch 一致：對每個 regional text (seq, D) 做 RMS norm 後再 caption_projection。
    """
    flat_list = []
    idxs = []
    for mi, row in enumerate(text_embs_regional):
        for ki, emb in enumerate(row):
            flat_list.append(emb)
            idxs.append((mi, ki))
    if not flat_list:
        return text_embs_regional
    stacked = torch.stack(flat_list, dim=0)
    seq_len, emb_d = stacked.shape[-2], stacked.shape[-1]
    x = stacked.reshape(-1, seq_len, emb_d)
    x = rms_norm(x)
    stacked = x.reshape(stacked.shape)
    out = [[None] * len(text_embs_regional[mi]) for mi in range(len(text_embs_regional))]
    for t_idx, (mi, ki) in enumerate(idxs):
        out[mi][ki] = stacked[t_idx]
    return out

def _hf_local_only_kwargs():
    kwargs = {"local_files_only": True}
    hub_cache = os.getenv("HUGGINGFACE_HUB_CACHE")
    hf_home = os.getenv("HF_HOME")
    if hub_cache:
        kwargs["cache_dir"] = hub_cache
    elif hf_home:
        kwargs["cache_dir"] = str(Path(hf_home) / "hub")
    return kwargs


def parse_args():
    p = argparse.ArgumentParser(description="PBR Decomposition Inference")
    p.add_argument("--checkpoint", type=str, required=True,
                   help="Checkpoint directory (transformer.pt / uv_proj.pt / crossstitch.pt)")
    p.add_argument("--himat_config", type=str, default=None,
                   help="訓練時的 config.yaml")
    p.add_argument("--baked_uv", type=str, required=True,
                   help="Baked UV 圖片路徑")
    p.add_argument("--mask", type=str, default=None,
                   help="(可選) material region mask")
    p.add_argument("--uv_pos", type=str, default=None,
                   help="(可選) UV position map")
    p.add_argument("--descriptions", type=str, nargs="+", default=["material"],
                   help="每個 region 的材質描述")
    p.add_argument("--output_dir", type=str, default="./pbr_output")
    p.add_argument("--num_steps", type=int, default=50)
    p.add_argument(
        "--use_cfg", action="store_true",
        help="雙次 forward（uncond+cond）做 CFG；預設關閉（decomposition 不需 CFG，約 2× 較快）",
    )
    p.add_argument(
        "--guidance_scale", type=float, default=1.0,
        help="僅在 --use_cfg 時有效",
    )
    p.add_argument("--cfg_zero_star", action="store_true",
                   help="僅在 --use_cfg 時有效")
    p.add_argument("--cfg_zero_star_zero_init", action="store_true",
                   help="僅在 --use_cfg 時有效")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default="cuda")
    return p.parse_args()


def _downsample_mask_block_majority(mask_np: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    src_h, src_w = mask_np.shape
    if src_h == target_h and src_w == target_w:
        return mask_np.astype(np.int64, copy=False)

    y_bins = np.linspace(0, src_h, target_h + 1, dtype=np.int32)
    x_bins = np.linspace(0, src_w, target_w + 1, dtype=np.int32)
    out = np.zeros((target_h, target_w), dtype=np.int64)

    for i in range(target_h):
        y0, y1 = y_bins[i], y_bins[i + 1]
        if y1 <= y0:
            y1 = min(src_h, y0 + 1)
        for j in range(target_w):
            x0, x1 = x_bins[j], x_bins[j + 1]
            if x1 <= x0:
                x1 = min(src_w, x0 + 1)
            block = mask_np[y0:y1, x0:x1]
            vals, counts = np.unique(block, return_counts=True)
            out[i, j] = int(vals[np.argmax(counts)])

    return out


# ============================================================
# Model Loading
# ============================================================

def load_pbr_model(checkpoint_dir: str, config: dict, device, dtype):
    """
    載入 PBR Decomp 模型 (GatedCrossStitch single-stream):
    1. Base SANA (32ch)
    2. GatedCrossStitch (3 branches)
    3. UVPosProjection
    4. 載入 checkpoint weights
    5. Regional CA
    """
    ckpt = Path(checkpoint_dir)
    model_cfg = config['model']
    cs_cfg = config.get('crossstitch', {})
    use_cs = cs_cfg.get('enabled', True)
    local_kwargs = _hf_local_only_kwargs()

    print("[Model] Loading SANA transformer...")
    transformer = SanaTransformer2DModel.from_pretrained(
        model_cfg['pretrained_model'],
        subfolder="transformer",
        torch_dtype=dtype,
        **local_kwargs,
    ).to(device)

    num_layers = model_cfg.get('num_layers', 20)
    hidden_size = model_cfg.get('hidden_size', 2240)

    crossstitch = None
    if use_cs:
        insert_positions = cs_cfg.get('insert_positions', None)
        if insert_positions is None:
            insert_positions = list(range(num_layers))
        cond_reduction = cs_cfg.get('cond_reduction', 8)
        crossstitch = MultiScaleGatedCrossStitch(
            num_layers=num_layers, num_maps=3, channels=hidden_size,
            insert_positions=insert_positions,
            cond_reduction=cond_reduction,
        ).to(device)
        integrate_gcs_into_transformer(
            transformer, crossstitch, insert_positions, num_maps=3,
        )
        set_gcs_active(transformer, True)

    uv_proj = create_uv_projection(transformer, device, dtype)

    from_t2i = cs_cfg.get("from_t2i", False)
    if from_t2i and crossstitch is not None:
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

    load_trainable_state(transformer, uv_proj, crossstitch, ckpt, device)

    wrap_regional_cross_attention(transformer)

    transformer.eval()
    uv_proj.eval()
    return transformer, uv_proj, crossstitch


def load_vae(device):
    local_kwargs = _hf_local_only_kwargs()
    configs = [
        {"pretrained_model_name_or_path": "Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
         "subfolder": "vae"},
        {"pretrained_model_name_or_path": "mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers"},
    ]
    for cfg in configs:
        try:
            vae = AutoencoderDC.from_pretrained(
                **cfg, torch_dtype=torch.bfloat16, **local_kwargs,
            ).to(device)
            vae.eval().requires_grad_(False)
            print(f"[VAE] Loaded from {cfg['pretrained_model_name_or_path']}")
            return vae
        except Exception as e:
            print(f"[VAE] Failed: {cfg['pretrained_model_name_or_path']}: {e}")
    raise RuntimeError("Cannot load VAE")


def load_text_encoder(pretrained_model: str, device):
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    local_kwargs = _hf_local_only_kwargs()
    pipe = SanaPipeline.from_pretrained(
        pretrained_model,
        vae=None, transformer=None,
        torch_dtype=dtype,
        **local_kwargs,
    ).to(device)
    pipe.set_progress_bar_config(disable=True)
    print("[TextEncoder] Loaded via SanaPipeline")
    return pipe


# ============================================================
# Image → Latent
# ============================================================

def encode_image(image_path: str, vae, device, dtype,
                 target_size: int = 1024) -> torch.Tensor:
    img = Image.open(image_path).convert("RGB")
    transform = T.Compose([
        T.Resize((target_size, target_size), interpolation=T.InterpolationMode.LANCZOS),
        T.ToTensor(),
        T.Normalize([0.5], [0.5]),
    ])
    img_tensor = transform(img).unsqueeze(0).to(device, dtype)

    with torch.no_grad():
        latent = vae.encode(img_tensor)
        if hasattr(latent, 'latent'):
            latent = latent.latent
        elif hasattr(latent, 'latent_dist'):
            latent = latent.latent_dist.sample()

    return latent.squeeze(0)


def load_mask(mask_path, latent_h, latent_w, device):
    if mask_path and Path(mask_path).exists():
        mask_img = Image.open(mask_path).convert("L")
        mask_np = np.array(mask_img, dtype=np.int64)
        mask_ds = _downsample_mask_block_majority(mask_np, latent_h, latent_w)
        return torch.from_numpy(mask_ds.astype(np.int64)).to(device)
    return torch.zeros(latent_h, latent_w, dtype=torch.long, device=device)


def load_uv_pos(uv_path, latent_h, latent_w, device, dtype):
    if uv_path and Path(uv_path).exists():
        uv_img = Image.open(uv_path).convert("RGB")
        transform = T.Compose([
            T.Resize((latent_h, latent_w), interpolation=T.InterpolationMode.NEAREST),
            T.ToTensor(),
        ])
        return transform(uv_img).to(device, dtype)
    return torch.zeros(3, latent_h, latent_w, device=device, dtype=dtype)


# ============================================================
# Generation
# ============================================================

@torch.no_grad()
def generate_pbr(
    transformer, noise_scheduler, text_pipeline, vae,
    z_baked, uv_pos, mask, descriptions, config,
    uv_proj=None,
    num_steps=50,
    use_cfg=False,
    guidance_scale=1.0,
    cfg_zero_star=False, cfg_zero_star_zero_init=False,
    seed=42, device=torch.device('cuda'),
    dtype: Optional[torch.dtype] = None,
):
    """
    PBR Decomposition inference with GatedCrossStitch single-stream.
    """
    if dtype is None:
        dtype = next(transformer.parameters()).dtype
    vae_scale = config['model'].get('vae_scale_factor', 0.41407)
    latent_res = z_baked.shape[-1]
    K = len(descriptions)
    MAP_TYPES = ['albedo', 'normal', 'scalar']

    torch.manual_seed(seed)

    # ── Pre-compute cond_tokens (once, reused at all steps) ──
    cond_tokens = precompute_cond_tokens(
        z_baked.unsqueeze(0), uv_pos.unsqueeze(0),
        transformer.patch_embed.proj, uv_proj)
    set_cond_tokens(transformer, cond_tokens)

    # ── Text embeddings ──
    text_embs_regional, attn_masks_regional = [], []
    for map_type in MAP_TYPES:
        embs_k, masks_k = [], []
        for desc in descriptions:
            prompt = f"{map_type}, {desc}"
            pe, am, _, _ = text_pipeline.encode_prompt([prompt], max_sequence_length=256)
            embs_k.append(pe.squeeze(0))
            masks_k.append(am.squeeze(0).bool())
        text_embs_regional.append(embs_k)
        attn_masks_regional.append(masks_k)

    if config.get('training', {}).get('rms_norm', True):
        text_embs_regional = _rms_norm_regional_embeddings(text_embs_regional)

    proj_cond_text, pm_cond = project_regional_embeddings(
        transformer, text_embs_regional, attn_masks_regional)

    stride = transformer.patch_embed.proj.stride
    s = stride[0] if isinstance(stride, tuple) else stride
    token_h, token_w = latent_res // s, latent_res // s
    mask_3 = mask.unsqueeze(0).expand(3, -1, -1)

    ri_cond = build_regional_info(mask_3, proj_cond_text, pm_cond, token_h, token_w)

    ri_uncond = None
    if use_cfg:
        uncond_embs_regional, uncond_masks_regional = [], []
        ue, um, _, _ = text_pipeline.encode_prompt([""], max_sequence_length=256)
        for _ in MAP_TYPES:
            uncond_embs_regional.append([ue.squeeze(0)] * K)
            uncond_masks_regional.append([um.squeeze(0).bool()] * K)
        if config.get('training', {}).get('rms_norm', True):
            uncond_embs_regional = _rms_norm_regional_embeddings(uncond_embs_regional)
        proj_uncond_text, pm_uncond = project_regional_embeddings(
            transformer, uncond_embs_regional, uncond_masks_regional)
        ri_uncond = build_regional_info(
            mask_3, proj_uncond_text, pm_uncond, token_h, token_w)

    first_emb = text_embs_regional[0][0].to(device)
    dummy_text = first_emb.unsqueeze(0).expand(3, -1, -1)
    dummy_mask = torch.ones(3, first_emb.shape[0], device=device, dtype=torch.bool)

    latents = torch.randn(3, 32, latent_res, latent_res, device=device, dtype=dtype)
    noise_scheduler.set_timesteps(num_steps, device=device)

    def _run_forward(latents_in, timesteps_t, dummy_t, dummy_m):
        return transformer(
            hidden_states=latents_in,
            timestep=timesteps_t,
            encoder_hidden_states=dummy_t,
            encoder_attention_mask=dummy_m,
            return_dict=False,
        )[0]

    for step_idx, t in enumerate(
        tqdm(noise_scheduler.timesteps, desc="PBR Decomp", leave=False)
    ):
        timesteps_t = torch.full((3,), t, device=device, dtype=torch.long)
        if use_cfg and cfg_zero_star and cfg_zero_star_zero_init and step_idx == 0:
            continue

        if not use_cfg:
            set_regional_info(transformer, ri_cond)
            v_pred = _run_forward(latents, timesteps_t, dummy_text, dummy_mask)
            clear_regional_info(transformer)
        else:
            set_regional_info(transformer, ri_uncond)
            v_uncond = _run_forward(latents, timesteps_t, dummy_text, dummy_mask)
            clear_regional_info(transformer)

            set_regional_info(transformer, ri_cond)
            v_cond = _run_forward(latents, timesteps_t, dummy_text, dummy_mask)
            clear_regional_info(transformer)

            if cfg_zero_star:
                pos = v_cond.float().flatten(1)
                neg = v_uncond.float().flatten(1)
                dot = (pos * neg).sum(1, keepdim=True)
                sq = (neg * neg).sum(1, keepdim=True) + 1e-8
                ss = (dot / sq).to(dtype)
                while ss.ndim < v_uncond.ndim:
                    ss = ss.unsqueeze(-1)
                v_u_s = v_uncond * ss
                v_pred = v_u_s + guidance_scale * (v_cond - v_u_s)
            else:
                v_pred = v_uncond + guidance_scale * (v_cond - v_uncond)

        latents = noise_scheduler.step(v_pred, t, latents, return_dict=False)[0]

    clear_cond_tokens(transformer)

    latents_decode = latents / vae_scale
    decoded = {}
    for i, mt in enumerate(MAP_TYPES):
        lat_i = latents_decode[i:i+1]
        if next(vae.parameters()).dtype != lat_i.dtype:
            lat_i = lat_i.to(next(vae.parameters()).dtype)
        img = vae.decode(lat_i)
        if hasattr(img, 'sample'):
            img = img.sample
        elif isinstance(img, (tuple, list)):
            img = img[0]
        decoded[mt] = ((img + 1.0) / 2.0).clamp(0, 1)

    return decoded


# ============================================================
# Main
# ============================================================

def main():
    args = parse_args()
    device = torch.device(args.device)
    set_seed(args.seed)
    dtype = torch.bfloat16

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    ckpt_dir = Path(args.checkpoint)
    config = None
    for cp in [ckpt_dir / "config.yaml",
               ckpt_dir.parent.parent / "config.yaml",
               ckpt_dir.parent / "config.yaml"]:
        if cp.exists():
            config = load_yaml(str(cp))
            print(f"Config from {cp}")
            break
    if config is None:
        config = {
            'model': {
                'pretrained_model': 'Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers',
                'hidden_size': 2240, 'num_layers': 20,
                'extra_channels': 35, 'vae_scale_factor': 0.41407,
            },
        }

    print("=" * 60)
    print("PBR Decomposition Inference")
    print("=" * 60)

    transformer, uv_proj, crossstitch = load_pbr_model(
        args.checkpoint, config, device, dtype)
    vae = load_vae(device)
    text_pipe = load_text_encoder(config['model']['pretrained_model'], device)

    print(f"\nEncoding baked UV: {args.baked_uv}")
    z_baked = encode_image(args.baked_uv, vae, device, dtype)
    latent_h, latent_w = z_baked.shape[-2:]
    vae_scale = config['model'].get('vae_scale_factor', 0.41407)
    z_baked = z_baked * vae_scale

    mask = load_mask(args.mask, latent_h, latent_w, device)
    uv_pos = load_uv_pos(args.uv_pos, latent_h, latent_w, device, dtype)

    K = int(mask.max().item()) + 1
    descriptions = args.descriptions
    if len(descriptions) < K:
        descriptions = descriptions + [descriptions[-1]] * (K - len(descriptions))

    print(f"  Latent: {z_baked.shape}, K={K} regions")
    print(f"  Mask: {tuple(mask.shape)} (block-majority downsample)")
    print(f"  Descriptions: {descriptions[:K]}")

    result = generate_pbr(
        transformer=transformer,
        noise_scheduler=FlowMatchEulerDiscreteScheduler(),
        text_pipeline=text_pipe, vae=vae,
        z_baked=z_baked, uv_pos=uv_pos, mask=mask,
        descriptions=descriptions[:K], config=config,
        uv_proj=uv_proj,
        num_steps=args.num_steps,
        use_cfg=args.use_cfg,
        guidance_scale=args.guidance_scale,
        cfg_zero_star=args.cfg_zero_star,
        cfg_zero_star_zero_init=args.cfg_zero_star_zero_init,
        seed=args.seed, device=device,
    )

    for mt in ['albedo', 'normal', 'scalar']:
        torchvision.utils.save_image(result[mt][0], output_dir / f"{mt}.png")

    scalar = result['scalar'][0]
    torchvision.utils.save_image(scalar[0:1], output_dir / "height.png")
    torchvision.utils.save_image(scalar[1:2], output_dir / "roughness.png")
    torchvision.utils.save_image(scalar[2:3], output_dir / "metallic.png")

    combined = torch.cat([result['albedo'][0], result['normal'][0],
                          result['scalar'][0]], dim=2)
    torchvision.utils.save_image(combined, output_dir / "combined.png")

    baked_img = Image.open(args.baked_uv).convert("RGB")
    baked_img.save(output_dir / "input_baked_uv.png")

    info = {
        'checkpoint': args.checkpoint,
        'baked_uv': args.baked_uv,
        'descriptions': descriptions[:K],
        'num_steps': args.num_steps,
        'use_cfg': args.use_cfg,
        'guidance_scale': args.guidance_scale,
        'seed': args.seed,
        'method': 'single_pass' if not args.use_cfg else 'cfg',
    }
    with open(output_dir / "info.json", 'w') as f:
        json.dump(info, f, indent=2, ensure_ascii=False)

    print(f"\nResults saved to {output_dir.absolute()}")
    print("  albedo.png / normal.png / scalar.png")
    print("  height.png / roughness.png / metallic.png")
    print("  combined.png / info.json")


if __name__ == "__main__":
    main()

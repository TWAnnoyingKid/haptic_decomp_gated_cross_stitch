#!/usr/bin/env python3
"""
GatedCrossStitch 條件分支 h_cond 的 per-map RMS 與 SCL/ALB、SCL/NRM 比值。

與 gcs_map_ratio_analysis.md 方法一致：
- 驗證集第一筆樣本（與 validation 相同排序）
- σ = 0.5、timestep = 500（FlowMatch scheduler 索引對應）
- forward hook 內依模組權重重算條件分支（與 gated_crossstitch.py 一致）
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from diffusers import FlowMatchEulerDiscreteScheduler

from data.dataset import PBRDecompDataset, pbr_decomp_collate_fn
from models.modifications import (
    build_regional_info,
    load_trainable_state,
    project_regional_embeddings,
    set_regional_info,
    clear_regional_info,
)
from models.gated_crossstitch import (
    precompute_cond_tokens,
    set_cond_tokens,
    clear_cond_tokens,
)
from train import load_model
from utils import load_yaml, rms_norm


def _compute_h_cond_stats(module, x: torch.Tensor, cond: torch.Tensor | None):
    """與 GatedCrossStitchModule.forward 條件分支一致（僅 h_cond）。"""
    if cond is None:
        return None, None
    x = x.float()
    cond = cond.float()
    backbone_pool = x.mean(dim=-1)
    fused = module.cond_gelu(module.cond_down(backbone_pool + cond))
    c_val = module.cond_up(fused)
    c_gate = torch.sigmoid(module.cond_map_gate(fused))
    h_cond = c_val.unsqueeze(-1) * c_gate.unsqueeze(1)
    # RMS per map index 0=ALB, 1=NRM, 2=SCL
    rms = []
    for m in range(h_cond.shape[-1]):
        rms.append(h_cond[..., m].pow(2).mean().sqrt().item())
    sigma_mean = c_gate.mean(dim=0).detach().cpu().tolist()
    return rms, sigma_mean


def run_analysis(config: dict, checkpoint_dir: Path, device: torch.device, dtype: torch.dtype):
    transformer, uv_proj, crossstitch = load_model(config, device, dtype)
    load_trainable_state(transformer, uv_proj, crossstitch, checkpoint_dir, device)

    val_cfg = config.get("validation", {})
    val_root = Path(val_cfg.get("samples_dir", ""))
    if not val_root.is_dir():
        raise FileNotFoundError(f"validation.samples_dir not found: {val_root}")

    data_cfg = config["data"]
    dataset = PBRDecompDataset(
        samples_dir=str(val_root),
        text_embs_dir=data_cfg["text_embs_dir"],
        latent_resolution=data_cfg.get("latent_resolution", 32),
        baked_drop_prob=0.0,
        uv_drop_prob=0.0,
        caption_drop_prob=0.0,
    )
    if len(dataset) == 0:
        raise RuntimeError(f"No samples under {val_root}")

    batch_list = [dataset[0]]
    batch = pbr_decomp_collate_fn(batch_list)

    sched = FlowMatchEulerDiscreteScheduler()
    idx_500 = (sched.timesteps == 500).nonzero(as_tuple=True)[0].item()
    sigma = sched.sigmas[idx_500].to(device=device, dtype=dtype)
    timestep = sched.timesteps[idx_500].to(device=device, dtype=dtype)

    B = batch["z_albedo"].shape[0]
    H, W = batch["z_albedo"].shape[-2:]
    vae_scale = float(config["model"].get("vae_scale_factor", 0.41407))

    z_gt = (
        torch.stack([batch["z_albedo"], batch["z_normal"], batch["z_scalar"]], dim=1)
        .view(B * 3, 32, H, W)
        .to(device, dtype)
        * vae_scale
    )
    noise = torch.randn_like(z_gt)
    sigmas_3 = sigma.expand(B).repeat_interleave(3).view(B * 3, 1, 1, 1)
    timesteps_3 = timestep.expand(B).repeat_interleave(3)
    z_noisy = (1.0 - sigmas_3) * z_gt + sigmas_3 * noise

    z_baked = batch["z_baked"].to(device, dtype) * vae_scale
    uv_pos = batch["uv_pos"].to(device, dtype)
    mask = batch["mask"].to(device)
    mask_rep = mask.unsqueeze(1).expand(B, 3, H, W).reshape(B * 3, H, W)

    embs_gpu = batch["embs_stacked"].to(device, dtype)
    masks_gpu = batch["masks_stacked"].to(device)
    EMB_D = embs_gpu.shape[-1]
    flat = embs_gpu.reshape(-1, embs_gpu.shape[-2], EMB_D)
    flat = rms_norm(flat)
    embs_gpu = flat.view(embs_gpu.shape)

    text_embs_expanded = []
    attn_masks_expanded = []
    for b_idx in range(B):
        K = batch["K_list"][b_idx]
        for mi in range(3):
            text_embs_expanded.append(list(embs_gpu[b_idx, :K, mi].unbind(0)))
            attn_masks_expanded.append(list(masks_gpu[b_idx, :K].unbind(0)))

    first_emb = embs_gpu[0, 0, 0]
    SEQ = first_emb.shape[0]
    dummy_text = first_emb.unsqueeze(0).expand(B * 3, -1, -1)
    dummy_amask = torch.ones(B * 3, SEQ, device=device, dtype=torch.bool)

    stride = transformer.patch_embed.proj.stride
    s = stride[0] if isinstance(stride, tuple) else stride
    token_h, token_w = H // s, W // s
    proj_embs, proj_masks = project_regional_embeddings(
        transformer, text_embs_expanded, attn_masks_expanded
    )
    regional_info = build_regional_info(mask_rep, proj_embs, proj_masks, token_h, token_w)
    set_regional_info(transformer, regional_info)

    cond_tokens = precompute_cond_tokens(
        z_baked, uv_pos, transformer.patch_embed.proj, uv_proj
    )
    set_cond_tokens(transformer, cond_tokens)

    per_layer: dict[str, dict] = {}
    hooks = []

    def register_hooks():
        for key, mod in sorted(crossstitch.crossstitches.items(), key=lambda kv: int(kv[0])):

            def make_hook(layer_key):
                def hook(_module, inp, _out):
                    x_in, cond_in = inp[0], inp[1] if len(inp) > 1 else None
                    rms, sig = _compute_h_cond_stats(_module, x_in, cond_in)
                    per_layer[layer_key] = {
                        "rms_alb": rms[0] if rms else None,
                        "rms_nrm": rms[1] if rms else None,
                        "rms_scl": rms[2] if rms else None,
                        "scl_over_alb": (rms[2] / rms[0]) if rms and rms[0] > 1e-12 else None,
                        "scl_over_nrm": (rms[2] / rms[1]) if rms and rms[1] > 1e-12 else None,
                        "sigma_mean": sig,
                    }

                return hook

            hooks.append(mod.register_forward_hook(make_hook(key)))

    transformer.eval()
    register_hooks()

    with torch.no_grad():
        with torch.amp.autocast("cuda", enabled=device.type == "cuda", dtype=dtype):
            _ = transformer(
                hidden_states=z_noisy,
                timestep=timesteps_3,
                encoder_hidden_states=dummy_text,
                encoder_attention_mask=dummy_amask,
                return_dict=False,
            )[0]

    for h in hooks:
        h.remove()
    clear_regional_info(transformer)
    clear_cond_tokens(transformer)

    sample_dir = str(batch["sample_dirs"][0])
    return {
        "checkpoint": str(checkpoint_dir.resolve()),
        "sample_dir": sample_dir,
        "timestep": float(timestep.item()),
        "sigma": float(sigma.item()),
        "layers": per_layer,
    }


def summarize_layers(per_layer: dict) -> dict:
    ratios_ab = []
    ratios_nrm = []
    unstable_ab = []
    unstable_nrm = []
    for key in sorted(per_layer.keys(), key=int):
        row = per_layer[key]
        sab = row.get("scl_over_alb")
        sn = row.get("scl_over_nrm")
        ra, rn = row.get("rms_alb"), row.get("rms_nrm")
        if sab is not None:
            ratios_ab.append(sab)
            if ra is not None and ra < 0.05:
                unstable_ab.append(int(key))
        if sn is not None:
            ratios_nrm.append(sn)
            if rn is not None and rn < 0.05:
                unstable_nrm.append(int(key))

    def _median_mean(xs):
        if not xs:
            return None, None
        t = torch.tensor(xs, dtype=torch.float64)
        return float(t.median().item()), float(t.mean().item())

    med_ab, mean_ab = _median_mean(ratios_ab)
    med_n, mean_n = _median_mean(ratios_nrm)

    # 排除 NRM RMS < 0.05 的層後的 SCL/NRM
    ratios_nrm_f = []
    for key in sorted(per_layer.keys(), key=int):
        row = per_layer[key]
        rn = row.get("rms_nrm")
        sn = row.get("scl_over_nrm")
        if rn is not None and rn >= 0.05 and sn is not None:
            ratios_nrm_f.append(sn)

    med_n_f, mean_n_f = _median_mean(ratios_nrm_f)

    return {
        "scl_over_alb_median": med_ab,
        "scl_over_alb_mean": mean_ab,
        "scl_over_nrm_median": med_n,
        "scl_over_nrm_mean": mean_n,
        "scl_over_nrm_median_filtered": med_n_f,
        "scl_over_nrm_mean_filtered": mean_n_f,
        "unstable_scl_over_alb_layers_rms_alb_lt_0.05": unstable_ab,
        "unstable_scl_over_nrm_layers_rms_nrm_lt_0.05": unstable_nrm,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, default=str(ROOT / "configs/pbr_decomp.yaml"))
    p.add_argument("--checkpoint", type=str, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--json-out", type=str, default=None)
    args = p.parse_args()

    config = load_yaml(args.config)
    ckpt = Path(args.checkpoint).resolve()
    device = torch.device(
        args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    )
    dtype = (
        torch.bfloat16
        if config["hardware"].get("mixed_precision") == "bf16"
        else torch.float32
    )

    result = run_analysis(config, ckpt, device, dtype)
    result["summary"] = summarize_layers(result["layers"])

    if args.json_out:
        outp = Path(args.json_out)
        outp.parent.mkdir(parents=True, exist_ok=True)
        with open(outp, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Wrote {outp}")

    print(json.dumps(result["summary"], indent=2))
    return result


if __name__ == "__main__":
    main()

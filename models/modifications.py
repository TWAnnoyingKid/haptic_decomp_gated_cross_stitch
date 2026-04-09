#!/usr/bin/env python3
"""
PBR Decomposition — FFT + GatedCrossStitch + Regional CA

核心組件：
  1. GatedCrossStitch:              cross-map mixing + condition injection (3 branches)
  2. RegionalCrossAttentionWrapper: per-region text routing
  3. UVPosProjection:               UV position encoding

架構 (GCS single-stream):
  z_noisy → patch_embed → X tokens (N tokens, NOT 2N)
  z_baked + uv_pos → precompute cond_tokens (once)
  X → 20 × DiT block (SA + GCS(x_maps, cond) + CA + FFN)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional, Dict


# ============================================================
# 1. Masked Cross-Attention Wrapper (Regional CA)
# ============================================================

class RegionalCrossAttentionWrapper(nn.Module):
    """
    Masked Cross-Attention：per-region text routing。
    """

    def __init__(self, original_attn: nn.Module):
        super().__init__()
        self.attn = original_attn
        self._regional_info: Optional[dict] = None

    def set_regional_info(self, info: Optional[dict]):
        self._regional_info = info

    def clear_regional_info(self):
        self._regional_info = None

    def forward(self, hidden_states, encoder_hidden_states=None,
                attention_mask=None, **kwargs):
        if self._regional_info is None:
            return self.attn(hidden_states,
                             encoder_hidden_states=encoder_hidden_states,
                             attention_mask=attention_mask, **kwargs)

        info = self._regional_info
        attn = self.attn
        B3, N, _ = hidden_states.shape
        all_kv = info['all_kv']

        if hasattr(attn, 'norm_cross') and attn.norm_cross:
            all_kv = attn.norm_encoder_hidden_states(all_kv)

        query = attn.to_q(hidden_states)
        key   = attn.to_k(all_kv)
        value = attn.to_v(all_kv)

        head_dim = attn.inner_dim // attn.heads
        query = query.view(B3, N, attn.heads, head_dim).transpose(1, 2)
        kv_len = key.shape[1]
        key   = key.view(B3, kv_len, attn.heads, head_dim).transpose(1, 2)
        value = value.view(B3, kv_len, attn.heads, head_dim).transpose(1, 2)

        if hasattr(attn, 'norm_q') and attn.norm_q is not None:
            query = attn.norm_q(query)
        if hasattr(attn, 'norm_k') and attn.norm_k is not None:
            key = attn.norm_k(key)

        original_dtype = query.dtype
        out = F.scaled_dot_product_attention(
            query.float(), key.float(), value.float(),
            attn_mask=info['attn_mask'],
            dropout_p=0.0,
            is_causal=False,
        )
        out = out.to(original_dtype)

        out = out.transpose(1, 2).reshape(B3, N, attn.inner_dim)
        out = attn.to_out[0](out)
        out = attn.to_out[1](out)
        return out


# ============================================================
# 3. Setup Functions
# ============================================================

def _get_actual_block(block):
    """取得實際的 transformer block。"""
    return block.block if hasattr(block, 'block') else block


def wrap_regional_cross_attention(transformer) -> List[RegionalCrossAttentionWrapper]:
    """包裝每個 block 的 attn2。"""
    wrappers = []
    for block in transformer.transformer_blocks:
        actual = _get_actual_block(block)
        if hasattr(actual, 'attn2') and actual.attn2 is not None:
            wrapper = RegionalCrossAttentionWrapper(actual.attn2)
            actual.attn2 = wrapper
            if hasattr(block, 'block') and hasattr(block, 'attn2'):
                block.attn2 = wrapper
            wrappers.append(wrapper)
    print(f"[Model] Wrapped {len(wrappers)} blocks with Regional CA")
    return wrappers


def set_regional_info(transformer, info):
    for block in transformer.transformer_blocks:
        actual = _get_actual_block(block)
        if hasattr(actual, 'attn2') and isinstance(actual.attn2, RegionalCrossAttentionWrapper):
            actual.attn2.set_regional_info(info)


def clear_regional_info(transformer):
    set_regional_info(transformer, None)


def project_regional_embeddings(transformer, text_embs_list, attn_masks_list):
    """用 caption_projection + caption_norm 投影 regional text embeddings。"""
    proj = transformer.caption_projection
    norm = transformer.caption_norm
    hidden_dim = (transformer.config.attention_head_dim *
                  transformer.config.num_attention_heads)

    all_embs = []
    structure = []
    for bi, b_embs in enumerate(text_embs_list):
        for ki, emb in enumerate(b_embs):
            all_embs.append(emb)
            structure.append((bi, ki))

    if not all_embs:
        return text_embs_list, attn_masks_list

    proj_device = next(proj.parameters()).device
    stacked = torch.stack(all_embs, dim=0).to(proj_device)
    projected = proj(stacked)
    projected = projected.view(projected.shape[0], -1, hidden_dim)
    projected = norm(projected)

    result = [[None] * len(text_embs_list[bi]) for bi in range(len(text_embs_list))]
    for idx, (bi, ki) in enumerate(structure):
        result[bi][ki] = projected[idx]

    return result, attn_masks_list


def build_regional_info(mask, text_embs_projected, attn_masks,
                        latent_h, latent_w):
    """Masked Cross-Attention：拼接 KV + 建立 per-query bool mask。"""
    B3 = mask.shape[0]
    device = mask.device

    if mask.shape[-1] != latent_w:
        mask_ds = F.interpolate(
            mask.float().unsqueeze(1),
            size=(latent_h, latent_w),
            mode='nearest',
        ).squeeze(1).long()
    else:
        mask_ds = mask

    mask_flat = mask_ds.reshape(B3, -1)
    N = mask_flat.shape[1]

    K_per_b = [len(text_embs_projected[b]) for b in range(B3)]
    max_K = max(K_per_b) if K_per_b else 0
    if max_K == 0:
        return None

    seq_len    = text_embs_projected[0][0].shape[0]
    hidden_dim = text_embs_projected[0][0].shape[1]
    emb_dtype  = text_embs_projected[0][0].dtype
    total_kv   = max_K * seq_len

    all_kv       = torch.zeros(B3, total_kv, hidden_dim, device=device, dtype=emb_dtype)
    attn_mask_2d = torch.zeros(B3, N, total_kv, device=device, dtype=torch.bool)

    for k in range(max_K):
        kv_s, kv_e = k * seq_len, (k + 1) * seq_len
        region_mask = (mask_flat == k)

        e_list, m_list = [], []
        for b in range(B3):
            if k < K_per_b[b]:
                e_list.append(text_embs_projected[b][k])
                am = attn_masks[b][k]
                m_list.append(am if am is not None
                              else torch.ones(seq_len, device=device, dtype=torch.bool))
            else:
                e_list.append(torch.zeros(seq_len, hidden_dim,
                                          device=device, dtype=emb_dtype))
                m_list.append(torch.zeros(seq_len, device=device, dtype=torch.bool))

        e_k = torch.stack(e_list)
        m_k = torch.stack(m_list)

        all_kv[:, kv_s:kv_e] = e_k
        attn_mask_2d[:, :, kv_s:kv_e] = region_mask.unsqueeze(-1) & m_k.unsqueeze(1)

    return {
        'all_kv':    all_kv,
        'attn_mask': attn_mask_2d.unsqueeze(1),
        'B3': B3,
        'N': N,
    }


# ============================================================
# 4. Full Unfreeze
# ============================================================

def full_unfreeze(transformer):
    """Backbone 全部解凍。"""
    for param in transformer.parameters():
        param.requires_grad = True
    total = sum(p.numel() for p in transformer.parameters())
    print(f"[Unfreeze] Full backbone: {sum(1 for _ in transformer.parameters())} tensors "
          f"({total/1e6:.1f}M params)")


# ============================================================
# 5. Optimizer Groups
# ============================================================

def build_optimizer_groups(
    transformer,
    uv_proj=None,
    crossstitch=None,
    backbone_lr: float = 1e-4,
    cs_lr: float = 1e-4,
) -> List[Dict]:
    """
    Param groups for GatedCrossStitch single-stream architecture:
      1. Backbone (transformer, excl. GCS embedded in blocks) → backbone_lr
      2. GatedCrossStitch + UVPosProj                          → cs_lr
    """
    from .sana_with_gated_crossstitch import SanaBlockWithGatedCrossStitch

    cs_params = []
    cs_ids = set()
    for block in transformer.transformer_blocks:
        if isinstance(block, SanaBlockWithGatedCrossStitch) and block.gcs is not None:
            for p in block.gcs.parameters():
                cs_params.append(p)
                cs_ids.add(id(p))

    uv_params = list(uv_proj.parameters()) if uv_proj is not None else []
    uv_ids = {id(p) for p in uv_params}

    if crossstitch is not None:
        standalone = [p for p in crossstitch.parameters() if id(p) not in cs_ids]
        for p in standalone:
            cs_params.append(p)
            cs_ids.add(id(p))

    exclude_ids = cs_ids | uv_ids

    backbone_params = [p for p in transformer.parameters()
                       if p.requires_grad and id(p) not in exclude_ids]

    groups = []
    if backbone_params:
        groups.append({'params': backbone_params, 'lr': backbone_lr, 'name': 'backbone'})
    module_params = cs_params + uv_params
    if module_params:
        for p in module_params:
            p.requires_grad = True
        groups.append({'params': module_params, 'lr': cs_lr, 'name': 'crossstitch'})

    total_trainable = sum(p.numel() for g in groups for p in g['params'])
    print(f"\n[Optimizer] {len(groups)} param groups "
          f"(total trainable: {total_trainable/1e6:.1f}M)")
    for g in groups:
        n = sum(p.numel() for p in g['params'])
        print(f"  [{g['name']:20s}] {n/1e6:6.2f}M params  lr={g['lr']:.2e}")
    return groups


# ============================================================
# 6. Checkpoint
# ============================================================

def save_trainable_state(transformer, uv_proj, crossstitch, save_dir):
    """Save all trainable parameters."""
    from pathlib import Path
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    torch.save(transformer.state_dict(), save_dir / "transformer.pt")
    bb_mb = sum(p.numel() * p.element_size() for p in transformer.parameters()) / 1e6
    msg = f"[Checkpoint] Saved → {save_dir} (backbone: {bb_mb:.1f}MB"

    if uv_proj is not None:
        torch.save(uv_proj.state_dict(), save_dir / "uv_proj.pt")
        uv_mb = sum(p.numel() * p.element_size() for p in uv_proj.parameters()) / 1e6
        msg += f", uv_proj: {uv_mb:.1f}MB"

    if crossstitch is not None:
        torch.save(crossstitch.state_dict(), save_dir / "crossstitch.pt")
        cs_mb = sum(p.numel() * p.element_size() for p in crossstitch.parameters()) / 1e6
        msg += f", GatedCrossStitch: {cs_mb:.1f}MB"

    print(msg + ")")


def load_trainable_state(transformer, uv_proj, crossstitch, ckpt_dir, device):
    """Restore all parameters from checkpoint."""
    from pathlib import Path
    ckpt_dir = Path(ckpt_dir)

    bb_path = ckpt_dir / "transformer.pt"
    if bb_path.exists():
        sd = torch.load(bb_path, map_location=device, weights_only=True)
        missing, unexpected = transformer.load_state_dict(sd, strict=False)
        print(f"[Checkpoint] Loaded transformer "
              f"(missing={len(missing)}, unexpected={len(unexpected)})")

    if uv_proj is not None:
        uv_path = ckpt_dir / "uv_proj.pt"
        if uv_path.exists():
            uv_proj.load_state_dict(
                torch.load(uv_path, map_location=device, weights_only=True)
            )
            print("[Checkpoint] Loaded uv_proj")

    if crossstitch is not None:
        cs_path = ckpt_dir / "crossstitch.pt"
        if not cs_path.exists():
            cs_path = ckpt_dir / "gcs.pt"
        if cs_path.exists():
            sd = torch.load(cs_path, map_location=device, weights_only=True)
            missing, unexpected = crossstitch.load_state_dict(sd, strict=False)
            print(f"[Checkpoint] Loaded GatedCrossStitch from {cs_path.name} "
                  f"(missing={len(missing)}, unexpected={len(unexpected)})")

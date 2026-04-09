"""
GatedCrossStitch — Fused CrossStitch + Condition Injection

Replaces THREE modules with ONE:
  x CrossStitchModule  → local + global branches
  x CondLayerInjector  → condition branch
  x TokenGate          → cond_map_gate

Three branches (all zero-init output → starts as identity):

  1. Local: DW-Conv1d(M=3, zero-pad) → GELU⊙h → PW-Conv1d
     → A/N/S positional differentiation (proven)

  2. Global: PoolM → Conv1d → GELU → broadcast
     → cross-map information exchange (proven)

  3. Condition: (backbone_pool + cond) → down(C→C/r) → GELU
       → up(C/r→C)  × gate(C/r→M)  → (B*N, C, M)
     → per-layer, per-token, per-map condition injection (new)

Init: cond_up + cond_map_gate zero-init → h_cond=0 at start
      → module starts as standard CS, condition gradually learned

Structural advantages over GateControl (2N dual-stream):
  - SA stays at N tokens (not 2N) — same VRAM as old arch
  - No dual CA/FFN — single pass through each block
  - cond_tokens pre-computed ONCE, reused at all 20 layers as constant reference
  - Condition branch is content-aware (takes backbone state + cond)
  - Per-map gate → map-specific injection (unlike old SCL/ALB=1.000)

Checkpoint migration:
  Layer names (local_conv3x3 / local_conv1x1 / global_conv1x1) match old CS.
  Condition branch params are new → strict=False loads local+global, cond stays zero-init.

Numerics: all computation in fp32, output cast back to activation dtype.
"""

import torch
import torch.nn as nn


class GatedCrossStitchModule(nn.Module):
    """
    Single-layer GatedCrossStitch.

    Input:  x (B*N, C, M=3) — three maps' hidden states
            cond (B*N, C)   — pre-computed condition tokens (or None)
    Output: (B*N, C, M=3) residual
    """

    def __init__(self, num_maps: int = 3, channels: int = 2240,
                 cond_reduction: int = 8):
        super().__init__()
        self.num_maps = num_maps
        self.channels = channels
        self.active = True
        C, M, r = channels, num_maps, cond_reduction
        bottle = C // r

        # Branch 1: Local (cross-map, zero-pad → A/N/S differentiation)
        self.local_conv3x3 = nn.Conv1d(
            C, C, kernel_size=3, padding=1, groups=C, bias=True)
        self.local_gelu = nn.GELU()
        self.local_conv1x1 = nn.Conv1d(C, C, kernel_size=1, bias=True)

        # Branch 2: Global (cross-map exchange)
        self.global_conv1x1 = nn.Conv1d(C, C, kernel_size=1, bias=True)
        self.global_gelu = nn.GELU()

        # Branch 3: Condition (content-aware, map-specific)
        self.cond_down = nn.Linear(C, bottle, bias=True)
        self.cond_gelu = nn.GELU()
        self.cond_up = nn.Linear(bottle, C, bias=True)
        self.cond_map_gate = nn.Linear(bottle, M, bias=True)

        self._init_weights()

    def _init_weights(self):
        # Local: small Kaiming DW → zero-init PW
        nn.init.normal_(self.local_conv3x3.weight, std=1e-2)
        nn.init.zeros_(self.local_conv3x3.bias)
        nn.init.zeros_(self.local_conv1x1.weight)
        nn.init.zeros_(self.local_conv1x1.bias)
        # Global: zero-init
        nn.init.zeros_(self.global_conv1x1.weight)
        nn.init.zeros_(self.global_conv1x1.bias)
        # Condition: cond_down keeps Kaiming (gradient flow), output layers zero-init
        nn.init.zeros_(self.cond_up.weight)
        nn.init.zeros_(self.cond_up.bias)
        nn.init.zeros_(self.cond_map_gate.weight)
        nn.init.zeros_(self.cond_map_gate.bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor = None):
        """
        x:    (B*N, C, M=3)
        cond: (B*N, C) or None
        """
        if not self.active:
            return torch.zeros_like(x)

        orig_dtype = x.dtype
        x = x.float()

        # Branch 1: Local
        h = self.local_conv3x3(x)
        h_local = self.local_conv1x1(self.local_gelu(h) * h)

        # Branch 2: Global
        g = x.mean(dim=-1, keepdim=True)
        h_global = self.global_gelu(self.global_conv1x1(g)).expand_as(x)

        # Branch 3: Condition
        h_cond = 0
        if cond is not None:
            cond = cond.float()
            backbone_pool = x.mean(dim=-1)              # (B*N, C)
            fused = self.cond_gelu(self.cond_down(backbone_pool + cond))
            c_val = self.cond_up(fused)                  # (B*N, C)  what to inject
            c_gate = torch.sigmoid(self.cond_map_gate(fused))  # (B*N, M) per-map gate
            h_cond = c_val.unsqueeze(-1) * c_gate.unsqueeze(1)  # (B*N, C, M)

        out = h_local + h_global + h_cond
        return out.to(orig_dtype)


class MultiScaleGatedCrossStitch(nn.Module):
    """Manages per-layer GatedCrossStitch modules."""

    def __init__(self, num_layers: int, num_maps: int = 3,
                 channels: int = 2240, insert_positions: list = None,
                 cond_reduction: int = 8):
        super().__init__()
        if insert_positions is None:
            insert_positions = list(range(num_layers))
        self.insert_positions = insert_positions
        self.num_maps = num_maps
        self.channels = channels
        self.active = True

        self.crossstitches = nn.ModuleDict({
            str(pos): GatedCrossStitchModule(num_maps, channels, cond_reduction)
            for pos in insert_positions
        })

    def get_module(self, idx):
        return self.crossstitches[str(idx)]

    def set_active(self, active):
        self.active = active
        for m in self.crossstitches.values():
            m.active = active

    def get_params_count(self):
        return sum(p.numel() for p in self.parameters())


# ============================================================
# UVPosProjection
# ============================================================

class UVPosProjection(nn.Module):
    """Project uv_pos (3ch) → hidden_size. Zero-init."""

    def __init__(self, hidden_size: int, kernel_size: int, stride: int):
        super().__init__()
        self.proj = nn.Conv2d(3, hidden_size, kernel_size=kernel_size,
                              stride=stride, bias=True)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, uv_pos):
        return self.proj(uv_pos).flatten(2).transpose(1, 2)


def create_uv_projection(transformer, device, dtype):
    """Create UVPosProjection matching patch_embed kernel/stride."""
    hidden_size = (transformer.config.num_attention_heads *
                   transformer.config.attention_head_dim)
    patch_proj = transformer.patch_embed.proj
    ks = patch_proj.kernel_size
    st = patch_proj.stride
    ks = ks[0] if isinstance(ks, tuple) else ks
    st = st[0] if isinstance(st, tuple) else st
    uv_proj = UVPosProjection(hidden_size, ks, st).to(device, dtype)
    uv_p = sum(p.numel() for p in uv_proj.parameters())
    print(f"[GCS] UVPosProjection ({uv_p / 1e6:.3f}M, zero-init)")
    return uv_proj


# ============================================================
# Cond tokens: pre-compute once, set/clear on blocks
# ============================================================

def precompute_cond_tokens(z_baked, uv_pos, patch_proj, uv_proj):
    """
    Pre-compute condition tokens from z_baked + uv_pos.
    Called once per training step / inference run, reused at all 20 layers.

    z_baked: (B, 32, H, W) — NOT repeated for 3 maps
    uv_pos:  (B, 3, H, W)  — NOT repeated
    Returns: (B, N, C)
    """
    c_2d = patch_proj(z_baked) + uv_proj.proj(uv_pos)
    return c_2d.flatten(2).transpose(1, 2)


def set_cond_tokens(transformer, cond_tokens):
    """Set pre-computed cond_tokens on each block (constant reference)."""
    for block in transformer.transformer_blocks:
        block._cond_tokens = cond_tokens


def clear_cond_tokens(transformer):
    """Clear cond_tokens from each block."""
    for block in transformer.transformer_blocks:
        block._cond_tokens = None

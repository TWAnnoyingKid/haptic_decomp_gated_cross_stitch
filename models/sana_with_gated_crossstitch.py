"""
SanaTransformer Block with GatedCrossStitch (single-stream)

Block flow:
  X → Self-Attention (N tokens, NOT 2N)
    → GatedCrossStitch(x_maps, cond_tokens)  ← cross-map + condition
    → Cross-Attention + FFN
    → next block

Key difference from GateControl dual-stream:
  - SA on N tokens (not 2N) — same VRAM as old architecture
  - No dual CA/FFN — single pass per block
  - cond_tokens are pre-computed once and stored on each block as _cond_tokens
  - Standard diffusers transformer(...) forward works directly
"""

import torch
import torch.nn as nn
from typing import Optional


class SanaBlockWithGatedCrossStitch(nn.Module):

    def __init__(self, original_block, gcs_module=None,
                 num_maps=3, block_idx=0):
        super().__init__()
        self.block = original_block
        self.gcs = gcs_module
        self.num_maps = num_maps
        self.block_idx = block_idx

        self.norm1 = original_block.norm1
        self.attn1 = original_block.attn1
        self.norm2 = original_block.norm2
        self.attn2 = getattr(original_block, 'attn2', None)
        self.ff = original_block.ff
        self.scale_shift_table = original_block.scale_shift_table

        self._cond_tokens = None

    def _apply_gcs(self, hidden_states, height, width):
        """Apply GatedCrossStitch in cross-map view."""
        if self.gcs is None or not self.gcs.active:
            return hidden_states

        B_total, N, C = hidden_states.shape
        M = self.num_maps
        if B_total % M != 0 or height * width != N:
            return hidden_states

        B = B_total // M

        # (B*3, N, C) → (B*N, C, 3)
        x_maps = hidden_states.view(B, M, N, C).permute(0, 2, 3, 1).reshape(B * N, C, M)

        # Condition: (B, N, C) → (B*N, C)
        cond = None
        if self._cond_tokens is not None:
            cond = self._cond_tokens.reshape(B * N, C)

        residual = self.gcs(x_maps, cond)

        # (B*N, C, 3) → (B*3, N, C)
        residual = residual.view(B, N, C, M).permute(0, 3, 1, 2).reshape(B * M, N, C)
        return hidden_states + residual

    def forward(
        self,
        hidden_states,
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        timestep=None,
        height=None,
        width=None,
    ):
        batch_size = hidden_states.shape[0]
        N = height * width

        # AdaIN
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
        ).chunk(6, dim=1)

        # 1. Self-Attention (N tokens — single stream)
        norm_h = self.norm1(hidden_states)
        norm_h = norm_h * (1 + scale_msa) + shift_msa
        norm_h = norm_h.to(hidden_states.dtype)
        attn_out = self.attn1(norm_h)
        hidden_states = hidden_states + gate_msa * attn_out

        # 2. GatedCrossStitch: cross-map mixing + condition injection
        hidden_states = self._apply_gcs(hidden_states, height, width)

        # 3. Cross-Attention
        if self.attn2 is not None:
            attn_out = self.attn2(
                hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                attention_mask=encoder_attention_mask,
            )
            hidden_states = hidden_states + attn_out

        # 4. FFN
        norm_h = self.norm2(hidden_states)
        norm_h = norm_h * (1 + scale_mlp) + shift_mlp
        norm_h = norm_h.unflatten(1, (height, width)).permute(0, 3, 1, 2)
        ff_out = self.ff(norm_h)
        ff_out = ff_out.flatten(2, 3).permute(0, 2, 1)
        hidden_states = hidden_states + gate_mlp * ff_out

        return hidden_states


# ============================================================
# Integration helpers
# ============================================================

def integrate_gcs_into_transformer(
    transformer, gcs_module, insert_positions, num_maps=3,
):
    """Replace transformer blocks with GCS-wrapped versions."""
    for idx in insert_positions:
        if idx >= len(transformer.transformer_blocks):
            continue
        orig = transformer.transformer_blocks[idx]
        wrapped = SanaBlockWithGatedCrossStitch(
            original_block=orig,
            gcs_module=gcs_module.get_module(idx),
            num_maps=num_maps,
            block_idx=idx,
        )
        transformer.transformer_blocks[idx] = wrapped
    return transformer


def set_gcs_active(transformer, active):
    for b in transformer.transformer_blocks:
        if isinstance(b, SanaBlockWithGatedCrossStitch) and b.gcs is not None:
            b.gcs.active = active


def get_gcs_params(transformer):
    ps = []
    for b in transformer.transformer_blocks:
        if isinstance(b, SanaBlockWithGatedCrossStitch) and b.gcs is not None:
            ps.extend(b.gcs.parameters())
    return ps

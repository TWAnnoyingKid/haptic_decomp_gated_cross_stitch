"""
SanaTransformer Block with CrossStitch + GateControl

Matches GateControl Figure 3(d):
  [X; C_I] → Joint Linear Attn
           → Gate G: fuse C_I info into X
           → CrossStitch(X only)           [PBR-specific addition]
           → X: Cross Attn + Mix FFN
           → C_I: Cross Attn + Mix FFN     [same weights]
           → [X; C_I] → next block
"""

import torch
import torch.nn as nn
from typing import Optional, List


class SanaBlockWithCrossStitch(nn.Module):

    def __init__(self, original_block, crossstitch_module=None,
                 num_maps=3, block_idx=0):
        super().__init__()
        self.block = original_block
        self.crossstitch = crossstitch_module
        self.num_maps = num_maps
        self.block_idx = block_idx
        self.crossstitch_active = False
        self.cs_scale = 1.0

        # Set by setup_gatecontrol()
        self.token_gate = None

        self.norm1 = original_block.norm1
        self.attn1 = original_block.attn1
        self.norm2 = original_block.norm2
        self.attn2 = getattr(original_block, 'attn2', None)
        self.ff = original_block.ff
        self.scale_shift_table = original_block.scale_shift_table

    def set_crossstitch_active(self, active):
        self.crossstitch_active = active
        if self.crossstitch is not None:
            self.crossstitch.active = active

    def _apply_crossstitch(self, hidden_states, height, width):
        if self.crossstitch is None or not self.crossstitch_active:
            return None
        B_total, N, C = hidden_states.shape
        M = self.num_maps
        if B_total % M != 0 or height * width != N:
            return None
        B = B_total // M
        x = hidden_states.view(B, M, N, C).permute(0, 2, 3, 1).reshape(B * N, C, M)
        cs_out = self.crossstitch(x, height=height, width=width, batch_size=B)
        cs_out = cs_out.view(B, N, C, M).permute(0, 3, 1, 2).reshape(B * M, N, C)
        return cs_out

    def _run_cross_attn(self, h, encoder_hidden_states, encoder_attention_mask):
        """Run cross-attention (Regional CA) on a single stream."""
        if self.attn2 is None:
            return h
        out = self.attn2(
            h,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=encoder_attention_mask,
        )
        return h + out

    def _run_ffn(self, h, scale_mlp, shift_mlp, gate_mlp, height, width):
        """Run FFN (GLUMBConv) on a single stream."""
        norm_h = self.norm2(h)
        norm_h = norm_h * (1 + scale_mlp) + shift_mlp
        norm_h = norm_h.unflatten(1, (height, width)).permute(0, 3, 1, 2)
        ff_out = self.ff(norm_h)
        ff_out = ff_out.flatten(2, 3).permute(0, 2, 1)
        return h + gate_mlp * ff_out

    def forward(
        self,
        hidden_states,       # (B3, 2N, C) dual-stream or (B3, N, C) single
        attention_mask=None,
        encoder_hidden_states=None,
        encoder_attention_mask=None,
        timestep=None,
        height=None,
        width=None,
    ):
        batch_size = hidden_states.shape[0]
        N = height * width
        dual = (hidden_states.shape[1] == 2 * N) and (self.token_gate is not None)

        # ── AdaIN ──
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.scale_shift_table[None] + timestep.reshape(batch_size, 6, -1)
        ).chunk(6, dim=1)

        # ================================================================
        # ① Joint Self-Attention on [X; C_I]
        # ================================================================
        if dual:
            x_pre = hidden_states[:, :N]
            c_pre = hidden_states[:, N:]

        norm_h = self.norm1(hidden_states)
        norm_h = norm_h * (1 + scale_msa) + shift_msa
        norm_h = norm_h.to(hidden_states.dtype)

        attn_out = self.attn1(norm_h)
        hidden_states = hidden_states + gate_msa * attn_out

        if dual:
            # ============================================================
            # ② Gate: fuse C_I into X
            # ============================================================
            h_x = hidden_states[:, :N]
            h_c = hidden_states[:, N:]

            h_x = self.token_gate(h_x, h_c, x_pre, c_pre)

            # ============================================================
            # ③ CrossStitch on X only
            # ============================================================
            if self.crossstitch is not None and self.crossstitch_active:
                cs_out = self._apply_crossstitch(h_x, height, width)
                if cs_out is not None:
                    h_x = h_x + self.cs_scale * cs_out

            # ============================================================
            # ④ Dual Cross-Attention (shared weights, Figure 3d)
            #    C_I detached: forward runs (maintains features for next SA),
            #    but no activations stored for backward → saves ~40% VRAM.
            #    Gradients for shared CA/FFN weights come from X path.
            # ============================================================
            h_x = self._run_cross_attn(h_x, encoder_hidden_states,
                                       encoder_attention_mask)
            h_c = h_c.detach()  # gradient already captured by gate above
            h_c = self._run_cross_attn(h_c, encoder_hidden_states,
                                       encoder_attention_mask)

            # ============================================================
            # ⑤ Dual FFN (shared weights, Figure 3d)
            # ============================================================
            h_x = self._run_ffn(h_x, scale_mlp, shift_mlp, gate_mlp,
                                height, width)
            h_c = self._run_ffn(h_c, scale_mlp, shift_mlp, gate_mlp,
                                height, width)

            hidden_states = torch.cat([h_x, h_c], dim=1)

        else:
            # ── Single-stream fallback ──
            if self.crossstitch is not None and self.crossstitch_active:
                cs_out = self._apply_crossstitch(hidden_states, height, width)
                if cs_out is not None:
                    hidden_states = hidden_states + self.cs_scale * cs_out

            hidden_states = self._run_cross_attn(
                hidden_states, encoder_hidden_states, encoder_attention_mask)
            hidden_states = self._run_ffn(
                hidden_states, scale_mlp, shift_mlp, gate_mlp, height, width)

        return hidden_states


# ============================================================
# Integration helpers
# ============================================================

def integrate_crossstitch_into_transformer(
    transformer, crossstitch_module, insert_positions, num_maps=3,
):
    for idx in insert_positions:
        if idx >= len(transformer.transformer_blocks):
            continue
        orig = transformer.transformer_blocks[idx]
        wrapped = SanaBlockWithCrossStitch(
            original_block=orig,
            crossstitch_module=crossstitch_module.get_module(idx),
            num_maps=num_maps, block_idx=idx,
        )
        transformer.transformer_blocks[idx] = wrapped
    return transformer


def set_crossstitch_active(transformer, active):
    for b in transformer.transformer_blocks:
        if isinstance(b, SanaBlockWithCrossStitch):
            b.set_crossstitch_active(active)


def set_crossstitch_scale(transformer, scale):
    for b in transformer.transformer_blocks:
        if isinstance(b, SanaBlockWithCrossStitch):
            b.cs_scale = scale


def get_crossstitch_params(transformer):
    ps = []
    for b in transformer.transformer_blocks:
        if isinstance(b, SanaBlockWithCrossStitch) and b.crossstitch is not None:
            ps.extend(b.crossstitch.parameters())
    return ps


def get_transformer_params_without_crossstitch(transformer):
    cs_ids = set()
    for b in transformer.transformer_blocks:
        if isinstance(b, SanaBlockWithCrossStitch) and b.crossstitch is not None:
            for p in b.crossstitch.parameters():
                cs_ids.add(id(p))
    return [p for p in transformer.parameters() if id(p) not in cs_ids]
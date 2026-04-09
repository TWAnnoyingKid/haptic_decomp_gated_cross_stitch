#!/usr/bin/env python3
"""
PBR Decomposition Dataset
載入合成資料，組裝 67ch input。

每個 sample 的 latents.npz 包含：
  z_baked:  (32, H, W) float16 — baked UV latent
  z_albedo: (32, H, W) float16 — GT albedo latent
  z_normal: (32, H, W) float16 — GT normal latent
  z_scalar: (32, H, W) float16 — GT scalar latent
  mask:     (H, W) uint8       — material index map
  uv_pos:   (3, H, W) float16  — 網格座標 + 每材質一隨機深度（與 mask 材質分割對齊）
  K:        int                 — 材質數
  material_ids: array of str    — 材質 ID 列表
  descriptions: array of str    — 材質描述列表

Text embeddings 從預計算的 .npy 載入（lazy + LRU cache）。
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from functools import lru_cache
import random


MAP_TYPES = ['albedo', 'normal', 'scalar']


class PBRDecompDataset(Dataset):
    def __init__(
        self,
        samples_dir: str,
        text_embs_dir: str,
        latent_resolution: int = 32,
        max_samples: Optional[int] = None,
        augment: bool = True,
        augment_prob: float = 0.5,
        baked_drop_prob: float = 0.0,
        uv_drop_prob: float = 0.05,
        caption_drop_prob: float = 0.10,
    ):
        self.samples_dir = Path(samples_dir)
        self.text_embs_dir = Path(text_embs_dir)
        self.latent_res = latent_resolution
        self.baked_drop_prob = baked_drop_prob
        self.uv_drop_prob = uv_drop_prob
        self.caption_drop_prob = caption_drop_prob

        # 收集 sample 目錄（需要有 latents.npz）
        # 優先讀取快取 sample list，避免 50k 目錄每次掃描耗時數分鐘
        _cache = self.samples_dir / "_sample_list.txt"
        if _cache.exists():
            with open(_cache) as f:
                self.samples = [self.samples_dir / l.strip() for l in f if l.strip()]
            print(f"[Dataset] loaded sample list from cache ({len(self.samples)} entries)")
        else:
            print(f"[Dataset] scanning {self.samples_dir} (first run, may take a few minutes)...")
            self.samples = sorted([
                d for d in self.samples_dir.iterdir()
                if d.is_dir() and (d / "latents.npz").exists()
            ])
            with open(_cache, "w") as f:
                f.writelines(d.name + "\n" for d in self.samples)
            print(f"[Dataset] sample list cached to {_cache}")

        if max_samples:
            self.samples = self.samples[:max_samples]

        print(f"[Dataset] {len(self.samples)} samples from {samples_dir}")

    def __len__(self):
        return len(self.samples)

    @lru_cache(maxsize=4096)
    def _load_text_embs(self, material_id: str) -> Dict:
        """Lazy load + cache text embeddings for one material (keep float16, no CPU upcast)"""
        result = {}
        for prefix in MAP_TYPES:
            emb_path = self.text_embs_dir / f"{material_id}_{prefix}.npy"
            if emb_path.exists():
                result[prefix] = np.load(str(emb_path))   # 保留 float16，不做 astype
            else:
                result[prefix] = None

        mask_path = self.text_embs_dir / f"{material_id}_mask.npy"
        if mask_path.exists():
            result['mask'] = np.load(str(mask_path))
        else:
            result['mask'] = None

        return result

    _REQUIRED_KEYS = {'z_baked', 'z_albedo', 'z_normal', 'z_scalar',
                       'mask', 'uv_pos', 'K', 'material_ids'}

    def __getitem__(self, idx: int) -> Dict:
        for _ in range(8):
            try:
                return self._load_sample(idx)
            except Exception as e:
                if not hasattr(self, '_warned_bad'):
                    self._warned_bad = set()
                sid = str(self.samples[idx])
                if sid not in self._warned_bad:
                    self._warned_bad.add(sid)
                    print(f"[Dataset] skip corrupt sample {sid}: {e}")
                idx = random.randint(0, len(self.samples) - 1)
        raise RuntimeError(f"Failed to load sample after 8 retries (last idx={idx})")

    def _load_sample(self, idx: int) -> Dict:
        sample_dir = self.samples[idx]
        data = np.load(str(sample_dir / "latents.npz"), allow_pickle=True)

        missing = self._REQUIRED_KEYS - set(data.files)
        if missing:
            raise KeyError(f"missing keys {missing}")

        z_baked  = torch.from_numpy(np.array(data['z_baked']))
        z_albedo = torch.from_numpy(np.array(data['z_albedo']))
        z_normal = torch.from_numpy(np.array(data['z_normal']))
        z_scalar = torch.from_numpy(np.array(data['z_scalar']))
        mask     = torch.from_numpy(data['mask'].astype(np.int64))
        uv_pos   = torch.from_numpy(np.array(data['uv_pos']))
        K = int(data['K'])

        material_ids = list(data['material_ids'])

        text_embs = []
        attn_masks = []
        for mat_id in material_ids:
            embs = self._load_text_embs(mat_id)
            text_embs.append({
                'albedo': torch.from_numpy(embs['albedo']) if embs['albedo'] is not None else None,
                'normal': torch.from_numpy(embs['normal']) if embs['normal'] is not None else None,
                'scalar': torch.from_numpy(embs['scalar']) if embs['scalar'] is not None else None,
            })
            if embs['mask'] is not None:
                attn_masks.append(torch.from_numpy(embs['mask'].astype(np.bool_)))
            else:
                seq_len = embs['albedo'].shape[0] if embs['albedo'] is not None else 300
                attn_masks.append(torch.ones(seq_len, dtype=torch.bool))

        if self.baked_drop_prob > 0 and random.random() < self.baked_drop_prob:
            z_baked = torch.zeros_like(z_baked)

        if random.random() < self.uv_drop_prob:
            uv_pos = torch.zeros_like(uv_pos)

        caption_dropped = random.random() < self.caption_drop_prob

        return {
            'z_albedo': z_albedo,
            'z_normal': z_normal,
            'z_scalar': z_scalar,
            'z_baked': z_baked,
            'uv_pos': uv_pos,
            'mask': mask,
            'K': K,
            'text_embs': text_embs,
            'attn_masks': attn_masks,
            'caption_dropped': caption_dropped,
            'sample_dir': str(sample_dir),
        }


_EMB_SEQ = 300
_EMB_DIM = 2304


def pbr_decomp_collate_fn(batch: List[Dict]) -> Dict:
    """
    Collate function for variable-K samples.

    text embs 預先 stack 成 (B, max_K, 3, SEQ, EMB_D) float16 tensor，
    以便 DataLoader pin_memory 一次固定整塊記憶體，GPU 端一次 .to() 即可。
    attn_masks 同理 stack 成 (B, max_K, SEQ) bool tensor。
    """
    B     = len(batch)
    K_list = [b['K'] for b in batch]
    max_K  = max(K_list)

    z_albedo = torch.stack([b['z_albedo'] for b in batch])
    z_normal = torch.stack([b['z_normal'] for b in batch])
    z_scalar = torch.stack([b['z_scalar'] for b in batch])
    z_baked  = torch.stack([b['z_baked']  for b in batch])
    uv_pos   = torch.stack([b['uv_pos']   for b in batch])
    mask     = torch.stack([b['mask']     for b in batch])
    caption_dropped = [b['caption_dropped'] for b in batch]
    sample_dirs     = [b['sample_dir']      for b in batch]

    # ── 預 stack text embs → (B, max_K, 3, SEQ, EMB_D) float16 ──
    embs_stacked  = torch.zeros(B, max_K, 3, _EMB_SEQ, _EMB_DIM, dtype=torch.float16)
    # attn_mask → (B, max_K, SEQ) bool；預設 True（不 mask）
    masks_stacked = torch.ones(B, max_K, _EMB_SEQ, dtype=torch.bool)

    for bi, b in enumerate(batch):
        for ki, emb_dict in enumerate(b['text_embs']):
            for mi, map_type in enumerate(MAP_TYPES):
                e = emb_dict[map_type]
                if e is not None:
                    seq = min(e.shape[0], _EMB_SEQ)
                    embs_stacked[bi, ki, mi, :seq] = e[:seq].half()
            am = b['attn_masks'][ki]
            if am is not None:
                seq = min(len(am), _EMB_SEQ)
                masks_stacked[bi, ki, :seq] = am[:seq]
                masks_stacked[bi, ki, seq:] = False   # 超出部分 mask 掉

    return {
        'z_albedo':       z_albedo,
        'z_normal':       z_normal,
        'z_scalar':       z_scalar,
        'z_baked':        z_baked,
        'uv_pos':         uv_pos,
        'mask':           mask,
        'K_list':         K_list,
        'embs_stacked':   embs_stacked,    # (B, max_K, 3, SEQ, EMB_D) f16
        'masks_stacked':  masks_stacked,   # (B, max_K, SEQ) bool
        'caption_dropped': caption_dropped,
        'sample_dirs':    sample_dirs,
    }


def create_pbr_decomp_dataloader(
    samples_dir: str,
    text_embs_dir: str,
    batch_size: int = 1,
    num_workers: int = 4,
    **dataset_kwargs,
) -> DataLoader:
    dataset = PBRDecompDataset(
        samples_dir=samples_dir,
        text_embs_dir=text_embs_dir,
        **dataset_kwargs,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=pbr_decomp_collate_fn,
        drop_last=True,
    )


if __name__ == "__main__":
    print("PBR Decomp Dataset Test (pure decomposition)")
    print("This test requires latents.npz files from encode_pixel_to_latent.py")
    print("and text embeddings from precompute_text_embs.py")

"""
Phase A: Precompute Text Embeddings for PBR Decomposition

為每種 MatSynth 材質生成 3 個 instruction-aware text embeddings：
  "albedo, <description>"
  "normal, <description>"
  "scalar, <description>"

使用方式：
    python tools/precompute_text_embs.py \
        --matsyn_root /mnt/data1/abo_dataset/Mat_Synth_DTD/des_text/train \
        --output_dir /mnt/data1/abo_dataset/MS_mm/text_embs \
        --max_length 300 \
        --device cuda

注意：如果你的 HiMat 訓練已經有預計算的 text embeddings，
可以直接複用。只需確保格式一致：
  text_embs/matsyn_XXXX_albedo.npy  → (seq, 2304) float16
  text_embs/matsyn_XXXX_normal.npy
  text_embs/matsyn_XXXX_scalar.npy
  text_embs/matsyn_XXXX_mask.npy    → (seq,) bool
"""

import os
import sys
import argparse
from pathlib import Path
from typing import List, Dict

import numpy as np
import torch
from tqdm import tqdm
from transformers import AutoTokenizer
from diffusers import SanaPipeline

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))


MAP_PREFIXES = ["albedo", "normal", "scalar"]


def scan_materials_for_text(matsyn_root: str) -> List[Dict]:
    """
    優先沿用 synthesize_samples.scan_materials（需要 5 張 PBR maps）。
    若結果為 0，fallback 到 description-only 掃描（只看資料夾與 description.txt）。
    """
    from synthesize_samples import scan_materials as scan_materials_with_maps

    materials = scan_materials_with_maps(matsyn_root)
    if len(materials) > 0:
        return materials

    # Fallback: 只靠資料夾結構 + description 產生 ID（維持 category/material sorted 順序）
    root = Path(matsyn_root)
    fallback_materials: List[Dict] = []
    idx = 0

    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name

        for mat_dir in sorted(category_dir.iterdir()):
            if not mat_dir.is_dir():
                continue
            desc_path = mat_dir / "description.txt"
            description = ""
            if desc_path.exists():
                try:
                    description = desc_path.read_text(encoding="utf-8").strip()
                except Exception:
                    description = ""
            if not description:
                description = f"{category}, {mat_dir.name.replace('_', ' ')}"

            fallback_materials.append({
                "id": f"matsyn_{idx:04d}",
                "category": category,
                "name": mat_dir.name,
                "path": str(mat_dir),
                "description": description,
            })
            idx += 1

    if len(fallback_materials) > 0:
        print(f"[Scan] map-based scan returned 0; fallback to description-only scan: {len(fallback_materials)} materials")
    return fallback_materials


def load_text_encoder(pretrained_model: str, device: str = "cuda"):
    """直接載入 SANA text encoder（對齊 utils/text_embedding.py）"""
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    print(f"[TextEncoder] Loading SANA from {pretrained_model}...")

    tokenizer = AutoTokenizer.from_pretrained(pretrained_model, subfolder="tokenizer")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    pipe = SanaPipeline.from_pretrained(
        pretrained_model,
        vae=None,
        transformer=None,
        torch_dtype=dtype,
    )
    pipe.tokenizer = tokenizer
    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    print("[TextEncoder] Loaded SANA text encoder ✓")
    return pipe


def encode_prompts_batch(
    prompts: List[str],
    text_pipe: SanaPipeline,
    max_length: int = 300,
) -> List[Dict]:
    """
    批量編碼 prompts

    Returns:
        list of {
            'embedding': (seq, hidden) float16,
            'mask': (seq,) bool
        }
    """
    with torch.no_grad():
        prompt_embeds, attention_mask, _, _ = text_pipe.encode_prompt(
            prompts, max_sequence_length=max_length
        )

    results = []
    for i in range(len(prompts)):
        emb = prompt_embeds[i].float().cpu().numpy().astype(np.float16)
        mask = attention_mask[i].bool().cpu().numpy()
        results.append({'embedding': emb, 'mask': mask})

    return results


def main():
    parser = argparse.ArgumentParser(description="Precompute Text Embeddings")
    parser.add_argument("--matsyn_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--max_length", type=int, default=300)
    parser.add_argument("--batch_size", type=int, default=12,
                        help="3 prefixes × batch_materials")
    parser.add_argument(
        "--pretrained_model",
        type=str,
        default="Efficient-Large-Model/Sana_1600M_1024px_BF16_diffusers",
        help="SANA pretrained model id/path",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--exclude_list", type=str, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 掃描材質
    materials = scan_materials_for_text(args.matsyn_root)

    # 載入 text encoder
    text_pipe = load_text_encoder(args.pretrained_model, args.device)

    # 逐個編碼
    batch_size = args.batch_size // 3  # 每批幾種材質（×3 prefixes）
    batch_size = max(1, batch_size)

    skipped = 0
    for batch_start in tqdm(range(0, len(materials), batch_size), desc="Encoding"):
        batch_end = min(batch_start + batch_size, len(materials))
        batch_mats = materials[batch_start:batch_end]

        # 檢查是否已存在
        all_exist = True
        for mat in batch_mats:
            for prefix in MAP_PREFIXES:
                out_path = output_dir / f"{mat['id']}_{prefix}.npy"
                if not out_path.exists() or args.overwrite:
                    all_exist = False
                    break
            if not all_exist:
                break

        if all_exist:
            skipped += len(batch_mats)
            continue

        # 構建 prompts（每種材質 × 3 prefixes）
        prompts = []
        for mat in batch_mats:
            for prefix in MAP_PREFIXES:
                prompts.append(f"{prefix}, {mat['description']}")

        # 編碼
        results = encode_prompts_batch(
            prompts, text_pipe,
            max_length=args.max_length,
        )

        # 存檔
        idx = 0
        for mat in batch_mats:
            mask_saved = False
            for prefix in MAP_PREFIXES:
                emb_path = output_dir / f"{mat['id']}_{prefix}.npy"
                np.save(str(emb_path), results[idx]['embedding'])

                if not mask_saved:
                    mask_path = output_dir / f"{mat['id']}_mask.npy"
                    np.save(str(mask_path), results[idx]['mask'])
                    mask_saved = True

                idx += 1

    print(f"\n[Done] Encoded {len(materials)} materials ({skipped} skipped)")
    print(f"[Output] {output_dir}")
    print(f"[Files] {len(materials) * 4} .npy files")


if __name__ == "__main__":
    main()

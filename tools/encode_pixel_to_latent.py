#!/usr/bin/env python3
"""
Step 2: Encode pixel-space PNGs to DC-AE latents

將 synthesize_samples.py 產出的 PNG 轉成 latent space NPZ，
供訓練使用。

**僅四張 RGB 圖**（baked / albedo / normal / scalar）會經 VAE encode 成 z_*。
**uv_pos、mask 等 metadata 不經 VAE**：與 synthesize 時相同，已是 latent 格點尺寸
的 (3,H,W) float16，由 metadata.npz 原樣複製進 latents.npz。

每個 sample 目錄：
  輸入：baked.png, albedo_gt.png, normal_gt.png, scalar_gt.png, metadata.npz
  輸出：latents.npz（z_baked, z_albedo, z_normal, z_scalar + metadata 所有欄位）

使用方式：
    python encode_pixel_to_latent.py \
        --samples_dir /mnt/data1/abo_dataset/MS_mm \
        --device cuda \
        --batch_size 4
"""

import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import torch
from tqdm import tqdm

try:
    import cv2
    _USE_CV2 = True
except ImportError:
    _USE_CV2 = False
from PIL import Image


def load_vae(device: str = "cuda", cache_dir: str = None):
    """
    載入 DC-AE（與 SANA 1024px 相容的 32×32 latent）。

    優先從 Efficient-Large-Model/Sana_1600M_1024px_diffusers 的 vae 子目錄載入
    （diffusers 標準格式，無 404）。
    """
    from diffusers import AutoencoderDC

    # 與 inference_himat 一致：使用 SANA 官方 diffusers 的 vae subfolder
    pretrained = "Efficient-Large-Model/Sana_1600M_1024px_diffusers"
    vae = AutoencoderDC.from_pretrained(
        pretrained,
        subfolder="vae",
        torch_dtype=torch.float32,
    ).to(device)
    vae.eval().requires_grad_(False)
    return vae


def encode_single(vae, img_tensor: torch.Tensor) -> torch.Tensor:
    """
    img_tensor: (B, 3, H, W) float32, range [-1, 1]
    Returns: (B, 32, H//32, W//32) float32
    """
    with torch.no_grad():
        latent = vae.encode(img_tensor)
        if hasattr(latent, 'latent'):
            latent = latent.latent
        elif hasattr(latent, 'latent_dist'):
            latent = latent.latent_dist.sample()
        elif isinstance(latent, (tuple, list)):
            latent = latent[0]
    return latent


def load_and_preprocess(png_path: str, is_normal: bool = False) -> torch.Tensor:
    """
    載入 PNG → (1, 3, H, W) float32 [-1, 1]
    有 cv2 時用 cv2 解碼（較快），否則用 PIL。
    """
    if _USE_CV2:
        # cv2: BGR, uint8
        img = cv2.imread(str(png_path))
        if img is None:
            raise FileNotFoundError(png_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        arr = np.ascontiguousarray(img, dtype=np.float32) / 255.0
    else:
        img = Image.open(png_path).convert('RGB')
        arr = np.array(img, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # (1, 3, H, W)
    tensor = tensor * 2.0 - 1.0  # [-1, 1]
    return tensor


def process_sample(vae, sample_dir: Path, device: str) -> bool:
    """處理單個 sample：4 張 PNG → latents.npz"""
    out_path = sample_dir / "latents.npz"
    if out_path.exists():
        return True  # 已處理

    # 檢查所有檔案存在
    required = ["baked.png", "albedo_gt.png", "normal_gt.png", "scalar_gt.png", "metadata.npz"]
    if not all((sample_dir / f).exists() for f in required):
        return False

    # 載入 4 張圖，batch encode
    baked = load_and_preprocess(str(sample_dir / "baked.png"))
    albedo = load_and_preprocess(str(sample_dir / "albedo_gt.png"))
    normal = load_and_preprocess(str(sample_dir / "normal_gt.png"), is_normal=True)
    scalar = load_and_preprocess(str(sample_dir / "scalar_gt.png"))

    # Batch: (4, 3, 1024, 1024)
    batch = torch.cat([baked, albedo, normal, scalar], dim=0).to(device)

    # Encode
    z_all = encode_single(vae, batch)  # (4, 32, 32, 32)
    z_all = z_all.cpu().numpy().astype(np.float16)

    z_baked = z_all[0]
    z_albedo = z_all[1]
    z_normal = z_all[2]
    z_scalar = z_all[3]

    # 載入 metadata
    meta = np.load(str(sample_dir / "metadata.npz"), allow_pickle=True)

    # 合併存檔
    save_dict = {
        'z_baked': z_baked,
        'z_albedo': z_albedo,
        'z_normal': z_normal,
        'z_scalar': z_scalar,
    }
    # 複製 metadata 所有欄位
    for key in meta.files:
        save_dict[key] = meta[key]

    np.savez_compressed(str(out_path), **save_dict)
    return True


def load_chunk(sample_dirs: list) -> tuple:
    """
    僅在 CPU 載入一批 sample 的 PNG + metadata（可放進背景執行緒）。
    Returns (all_baked, all_albedo, all_normal, all_scalar, all_meta, valid_dirs)
    若無有效 sample 則 valid_dirs 為空，其餘為 []。
    """
    all_baked, all_albedo, all_normal, all_scalar, all_meta, valid_dirs = [], [], [], [], [], []
    required = ["baked.png", "albedo_gt.png", "normal_gt.png", "scalar_gt.png", "metadata.npz"]

    for sample_dir in sample_dirs:
        if not all((sample_dir / f).exists() for f in required):
            continue
        try:
            baked = load_and_preprocess(str(sample_dir / "baked.png"))
            albedo = load_and_preprocess(str(sample_dir / "albedo_gt.png"))
            normal = load_and_preprocess(str(sample_dir / "normal_gt.png"), is_normal=True)
            scalar = load_and_preprocess(str(sample_dir / "scalar_gt.png"))
            meta = np.load(str(sample_dir / "metadata.npz"), allow_pickle=True)
        except Exception:
            continue
        all_baked.append(baked)
        all_albedo.append(albedo)
        all_normal.append(normal)
        all_scalar.append(scalar)
        all_meta.append(meta)
        valid_dirs.append(sample_dir)

    return all_baked, all_albedo, all_normal, all_scalar, all_meta, valid_dirs


def encode_and_save(vae, loaded: tuple, device: str) -> tuple:
    """
    將 load_chunk 的結果送 GPU encode 並寫入 npz。
    loaded = (all_baked, all_albedo, all_normal, all_scalar, all_meta, valid_dirs)
    Returns (success_count, failed_count)。
    """
    all_baked, all_albedo, all_normal, all_scalar, all_meta, valid_dirs = loaded
    failed_count = 0  # 本批內載入失敗的已在 load_chunk 過濾，這裡失敗數指上一層傳入的 dir 數 - valid_dirs
    if not valid_dirs:
        return 0, 0

    batch = torch.cat(
        [torch.cat([b, a, n, s], dim=0) for b, a, n, s in zip(all_baked, all_albedo, all_normal, all_scalar)],
        dim=0,
    ).to(device)

    with torch.no_grad():
        z_all = vae.encode(batch)
        if hasattr(z_all, 'latent'):
            z_all = z_all.latent
        elif hasattr(z_all, 'latent_dist'):
            z_all = z_all.latent_dist.sample()
        elif isinstance(z_all, (tuple, list)):
            z_all = z_all[0]
    z_all = z_all.cpu().numpy().astype(np.float16)

    for i, sample_dir in enumerate(valid_dirs):
        base = i * 4
        save_dict = {
            'z_baked': z_all[base + 0],
            'z_albedo': z_all[base + 1],
            'z_normal': z_all[base + 2],
            'z_scalar': z_all[base + 3],
        }
        for key in all_meta[i].files:
            save_dict[key] = all_meta[i][key]
        np.savez_compressed(str(sample_dir / "latents.npz"), **save_dict)

    return len(valid_dirs), failed_count


def process_batch_of_samples(vae, sample_dirs: list, device: str) -> tuple:
    """
    一次 encode 多個 sample（載入 + encode + 寫入）。無 overlap。
    Returns (success_count, failed_count)。
    """
    if not sample_dirs:
        return 0, 0
    loaded = load_chunk(sample_dirs)
    _, _, _, _, _, valid_dirs = loaded
    failed_count = len(sample_dirs) - len(valid_dirs)
    n_ok, _ = encode_and_save(vae, loaded, device)
    return n_ok, failed_count


def main():
    parser = argparse.ArgumentParser(description="Encode PNGs to DC-AE latents")
    parser.add_argument("--samples_dir", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--batch_size", type=int, default=4,
                        help="每批同時 encode 幾個 sample（每 sample 4 張圖 → 每批 4*batch_size 張圖；越大 VRAM 越高、速度越快）")
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--max_samples", type=int, default=None)
    args = parser.parse_args()

    samples_dir = Path(args.samples_dir)

    # 收集所有 sample 目錄
    sample_dirs = sorted([
        d for d in samples_dir.iterdir()
        if d.is_dir() and d.name.startswith("sample_")
    ])
    print(f"[Scan] {len(sample_dirs)} sample directories found")

    if args.max_samples:
        sample_dirs = sample_dirs[:args.max_samples]
    sample_dirs = sample_dirs[args.start_idx:]

    # 待編碼的 sample（尚未有 latents.npz）
    to_encode = [d for d in sample_dirs if not (d / "latents.npz").exists()]
    skipped = len(sample_dirs) - len(to_encode)
    batch_size = max(1, args.batch_size)
    chunks = [to_encode[i:i + batch_size] for i in range(0, len(to_encode), batch_size)]

    # 載入 VAE
    print("[VAE] Loading DC-AE...")
    vae = load_vae(args.device)
    print("[VAE] Loaded ✓")
    if _USE_CV2:
        print("[I/O] Using cv2 for PNG decode (faster)")

    success = 0
    failed = 0
    # 背景預載：GPU encode 當批時，3 個執行緒預先載入「下一批」與「下下一批」與「下下下一批」PNG
    preload = batch_size > 0 and len(chunks) > 1
    pbar = tqdm(total=len(to_encode), desc="Encoding", ncols=100)

    with ThreadPoolExecutor(max_workers=3) as executor:
        # futures: chunk_index -> Future(load_chunk(chunks[index]))
        futures = {}
        if preload:
            for j in range(min(3, len(chunks))):
                futures[j] = executor.submit(load_chunk, chunks[j])

        for i, chunk in enumerate(chunks):
            # 取得本批的 loaded 結果（優先用預載的）
            if preload and i in futures:
                loaded = futures.pop(i).result()
            else:
                loaded = load_chunk(chunk)

            # 預載下一批與下下一批與下下下一批（保持最多 3 批在飛行）
            if preload:
                for j in (i + 1, i + 2, i + 3):
                    if j < len(chunks) and j not in futures:
                        futures[j] = executor.submit(load_chunk, chunks[j])

            _, _, _, _, _, valid_dirs = loaded
            failed += len(chunk) - len(valid_dirs)
            if not valid_dirs:
                pbar.update(len(chunk))
                pbar.set_postfix(ok=success, skip=skipped, fail=failed)
                continue
            try:
                n_ok, _ = encode_and_save(vae, loaded, args.device)
                success += n_ok
            except Exception as e:
                failed += len(valid_dirs)
                if failed <= 5:
                    print(f"\n  [ERROR] batch: {e}")
            pbar.update(len(chunk))
            pbar.set_postfix(ok=success, skip=skipped, fail=failed)

    print(f"\n[Done] {success} encoded, {skipped} skipped, {failed} failed (batch_size={batch_size}, preload={'2-batches' if preload else 'off'})")

    # 驗證一個
    if success > 0 or skipped > 0:
        test_dir = sample_dirs[0]
        npz_path = test_dir / "latents.npz"
        if npz_path.exists():
            data = np.load(str(npz_path), allow_pickle=True)
            print(f"\n[Verify] {test_dir.name}/latents.npz:")
            for key in ['z_baked', 'z_albedo', 'z_normal', 'z_scalar', 'mask', 'uv_pos', 'K']:
                if key in data:
                    val = data[key]
                    if isinstance(val, np.ndarray):
                        print(f"  {key}: shape={val.shape}, dtype={val.dtype}")
                    else:
                        print(f"  {key}: {val}")


if __name__ == "__main__":
    main()

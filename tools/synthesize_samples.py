#!/usr/bin/env python3
"""
PBR Decomposition Sample Synthesizer (Phase B - Step 1: CPU-only, PNG output)

從 MatSynth 4K 資料集合成訓練資料：
1. 掃描材質 + 讀取 description.txt
2. 隨機選 K=1~12 種材質，Voronoi 碎片化 + Greedy 面積分配
3. Per-fragment 旋轉 + tiling offset → 組裝 GT maps
4. Cook-Torrance 渲染 → baked texture
5. 存成 PNG (4 張圖) + metadata.npz (mask/boundary/uv_pos/descriptions)

Step 2 (GPU encode) 之後再跑，把 PNG 轉成 latent。

使用方式：
    # CPU 多核
    python tools/synthesize_samples.py \
        --matsyn_root /mnt/data1/abo_dataset/Mat_Synth_DTD/train \
        --output_dir /mnt/data1/abo_dataset/MS_mm \
        --num_samples 30000 --num_workers 8

    # GPU 加速渲染（單行程，渲染步驟 10-50x 加速）
    python tools/synthesize_samples.py \
        --matsyn_root /mnt/data1/abo_dataset/Mat_Synth_DTD/train \
        --output_dir /mnt/data1/abo_dataset/MS_mm \
        --num_samples 30000 --device cuda
"""

import os
import argparse
import sys
import json
import time
import threading
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from data.renderer import render_baked_texture, random_light_config
from mask_generator import (
    generate_full_mask_and_assignment,
    apply_transform_to_map,
    make_uv_position_map,
)


# ============================================================
# MatSynth 材質掃描
# ============================================================

def scan_materials(matsyn_root: str) -> List[Dict]:
    """
    掃描 MatSynth，與 encode_latents.py 的 _collect_samples 相同邏輯。
    讀取 description.txt 作為 text prompt。
    """
    root = Path(matsyn_root)
    required_maps = ['basecolor.png', 'normal.png', 'roughness.png', 'metallic.png', 'height.png']

    materials = []
    idx = 0
    for category_dir in sorted(root.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name

        for mat_dir in sorted(category_dir.iterdir()):
            if not mat_dir.is_dir():
                continue
            if not all((mat_dir / m).exists() for m in required_maps):
                continue

            desc_path = mat_dir / "description.txt"
            description = ""
            if desc_path.exists():
                try:
                    description = desc_path.read_text(encoding='utf-8').strip()
                except:
                    pass
            if not description:
                description = f"{category}, {mat_dir.name.replace('_', ' ')}"

            materials.append({
                'id': f'matsyn_{idx:04d}',
                'category': category,
                'name': mat_dir.name,
                'path': str(mat_dir),
                'description': description,
            })
            idx += 1

    return materials


# ============================================================
# 材質 map 載入 (4K → 1024) + 磁碟快取
# ============================================================

def _cv2_load_resize(path: str, res: int, flags=None) -> np.ndarray:
    """cv2 載入 + resize（比 PIL 快 1.5-2x for 4K → 1024）"""
    import cv2
    if flags is None:
        flags = cv2.IMREAD_UNCHANGED
    img = cv2.imread(path, flags)
    if img is None:
        raise FileNotFoundError(f"Cannot load: {path}")
    return cv2.resize(img, (res, res), interpolation=cv2.INTER_LINEAR)


def _mat_cache_path(mat_path: str, resolution: int, cache_dir: str) -> Path:
    """材質快取檔路徑：category__name_RES.npy"""
    p = Path(mat_path)
    key = f"{p.parent.name}__{p.name}_{resolution}.npy"
    return Path(cache_dir) / key


def _pack_maps_uint8(maps: Dict[str, np.ndarray]) -> np.ndarray:
    """5 張 PBR maps → (H, W, 9) uint8（bc3 + nm3 + ro1 + me1 + he1）"""
    bc = (maps['basecolor'].clip(0, 1) * 255).astype(np.uint8)         # (H,W,3)
    nm = ((maps['normal'] * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)  # (H,W,3)
    ro = (maps['roughness'].clip(0, 1) * 255).astype(np.uint8)         # (H,W,1)
    me = (maps['metallic'].clip(0, 1) * 255).astype(np.uint8)          # (H,W,1)
    he = (maps['height'].clip(0, 1) * 255).astype(np.uint8)            # (H,W,1)
    return np.concatenate([bc, nm, ro, me, he], axis=-1)                # (H,W,9)


def _unpack_maps_uint8(packed: np.ndarray) -> Dict[str, np.ndarray]:
    """(H, W, 9) uint8 → 5 張 float32 PBR maps"""
    bc = packed[..., 0:3].astype(np.float32) / 255.0
    nm = packed[..., 3:6].astype(np.float32) / 255.0 * 2.0 - 1.0
    norm = np.linalg.norm(nm, axis=-1, keepdims=True).clip(min=1e-8)
    nm = nm / norm
    ro = packed[..., 6:7].astype(np.float32) / 255.0
    me = packed[..., 7:8].astype(np.float32) / 255.0
    he = packed[..., 8:9].astype(np.float32) / 255.0
    return {'basecolor': bc, 'normal': nm, 'roughness': ro, 'metallic': me, 'height': he}


def load_material_maps(mat_path: str, resolution: int = 1024,
                       cache_dir: Optional[str] = None) -> Dict[str, np.ndarray]:
    """
    載入單個材質的 5 張 PBR maps，從 4K 下採樣到 resolution。
    若提供 cache_dir，首次從 PNG 載入後快取為 .npy，後續直接讀取（~20x 加速）。
    """
    # 嘗試讀快取
    if cache_dir:
        cp = _mat_cache_path(mat_path, resolution, cache_dir)
        if cp.exists():
            packed = np.load(str(cp))
            return _unpack_maps_uint8(packed)

    import cv2
    mat_dir = Path(mat_path)
    res = resolution

    bc = _cv2_load_resize(str(mat_dir / 'basecolor.png'), res, cv2.IMREAD_COLOR)
    basecolor = cv2.cvtColor(bc, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

    nm = _cv2_load_resize(str(mat_dir / 'normal.png'), res, cv2.IMREAD_COLOR)
    normal = cv2.cvtColor(nm, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0 * 2.0 - 1.0
    norm = np.linalg.norm(normal, axis=-1, keepdims=True).clip(min=1e-8)
    normal = normal / norm

    ro = _cv2_load_resize(str(mat_dir / 'roughness.png'), res, cv2.IMREAD_GRAYSCALE)
    roughness = ro.astype(np.float32)[..., np.newaxis] / 255.0

    me = _cv2_load_resize(str(mat_dir / 'metallic.png'), res, cv2.IMREAD_GRAYSCALE)
    metallic = me.astype(np.float32)[..., np.newaxis] / 255.0

    he = cv2.imread(str(mat_dir / 'height.png'), cv2.IMREAD_UNCHANGED)
    if he is None:
        raise FileNotFoundError(f"Cannot load height: {mat_dir / 'height.png'}")
    if he.dtype == np.uint16:
        he = (he >> 8).astype(np.uint8)
    elif he.ndim == 3:
        he = cv2.cvtColor(he, cv2.COLOR_BGR2GRAY)
    he = cv2.resize(he, (res, res), interpolation=cv2.INTER_LINEAR)
    height = he.astype(np.float32)[..., np.newaxis] / 255.0

    maps = {'basecolor': basecolor, 'normal': normal,
            'roughness': roughness, 'metallic': metallic, 'height': height}

    # 寫入快取（atomic write 避免多行程競爭）
    if cache_dir:
        cp = _mat_cache_path(mat_path, resolution, cache_dir)
        tmp = cp.parent / (cp.stem + '_tmp.npy')
        np.save(str(tmp), _pack_maps_uint8(maps))
        tmp.rename(cp)

    return maps


# ============================================================
# 工具函式
# ============================================================

def _ds_block_mode(arr: np.ndarray, target: int) -> np.ndarray:
    """Block majority-vote 下採樣（向量化，np.bincount）"""
    h, w = arr.shape
    bh, bw = h // target, w // target
    blocks = arr[:target * bh, :target * bw].reshape(target, bh, target, bw)
    blocks = blocks.transpose(0, 2, 1, 3).reshape(target * target, bh * bw)
    max_val = int(arr.max()) + 1
    result = np.empty(target * target, dtype=arr.dtype)
    for k in range(blocks.shape[0]):
        result[k] = np.bincount(blocks[k], minlength=max_val).argmax()
    return result.reshape(target, target)


# ============================================================
# 合成核心
# ============================================================

def fill_fragments(maps_list, fragments, fragment_mask, resolution):
    """用 per-fragment 旋轉的材質 maps 填充整張圖"""
    H = W = resolution
    map_names = ['basecolor', 'normal', 'roughness', 'metallic', 'height']
    result = {}
    for name in map_names:
        C = 3 if name in ('basecolor', 'normal') else 1
        result[name] = np.zeros((H, W, C), dtype=np.float32)

    for frag in fragments:
        region_mask = (fragment_mask == frag.frag_id)
        if not region_mask.any():
            continue
        mat_maps = maps_list[frag.material_idx]
        for name in map_names:
            filled = apply_transform_to_map(
                mat_maps[name], frag.angle, frag.flip_h, frag.offset, region_mask,
                tiling_scale=frag.tiling_scale,
            )
            result[name][region_mask] = filled[region_mask]

    return result


def save_as_png(arr: np.ndarray, path: str, is_normal: bool = False):
    """arr: (H,W,3 or 1) float32 → PNG"""
    if is_normal:
        arr_uint8 = ((arr * 0.5 + 0.5).clip(0, 1) * 255).astype(np.uint8)
    else:
        arr_uint8 = (arr.clip(0, 1) * 255).astype(np.uint8)
    if arr_uint8.ndim == 3 and arr_uint8.shape[-1] == 1:
        arr_uint8 = arr_uint8[..., 0]
    Image.fromarray(arr_uint8).save(path, optimize=False)


def synthesize_one_sample(
    sample_idx: int,
    all_materials: List[Dict],
    output_dir: Path,
    resolution: int = 1024,
    latent_res: int = 32,
    seed: int = 42,
    device: str = 'cpu',
    cache_dir: Optional[str] = None,
) -> bool:
    """
    合成一個 sample → sample_XXXXX/ 目錄

    輸出：
        baked.png        (1024,1024,3) baked texture with lighting
        albedo_gt.png    (1024,1024,3) GT basecolor
        normal_gt.png    (1024,1024,3) GT normal [0,255] encoded
        scalar_gt.png    (1024,1024,3) GT [height, roughness, metallic]
        metadata.npz     mask, boundary, uv_pos, descriptions, material_ids, ...
    """
    rng = np.random.default_rng(seed + sample_idx)
    sample_dir = output_dir / f"sample_{sample_idx:05d}"
    sample_dir.mkdir(parents=True, exist_ok=True)

    # 已完成則跳過
    if (sample_dir / "metadata.npz").exists() and (sample_dir / "baked.png").exists():
        return True

    # Step 1: 選材質
    K = int(rng.integers(1, 13))
    K = min(K, len(all_materials))
    selected_indices = rng.choice(len(all_materials), K, replace=False).tolist()
    selected_materials = [all_materials[i] for i in selected_indices]

    # Step 2: mask + 分配
    fragment_mask, material_mask, target_ratios, fragments = \
        generate_full_mask_and_assignment(K, resolution, rng)
    num_frags = len(fragments)

    # Step 2.5: per-material tiling_scale
    # 同一材質的所有 fragment 使用相同 tiling rate（物理正確）
    # 不同材質可有不同 tiling rate（木紋 vs 布紋密度不同）
    # 全域基底代表此物件的整體尺度（沙發 vs 抱枕）
    global_scale = float(np.clip(rng.lognormal(mean=0.7, sigma=0.4), 0.5, 5.0))
    material_scales = np.array([
        float(np.clip(rng.lognormal(mean=0.0, sigma=0.3), 0.5, 2.5))
        for _ in range(K)
    ])

    for frag in fragments:
        mat_base = material_scales[frag.material_idx]
        per_frag_jitter = float(rng.uniform(0.92, 1.08))
        frag.tiling_scale = global_scale * mat_base * per_frag_jitter

    # Step 3: 載入材質（有快取時 ~0.05s/material，無快取時多執行緒平行 I/O）
    from concurrent.futures import ThreadPoolExecutor as _TPool
    try:
        with _TPool(max_workers=min(K, 6)) as tex:
            futs = [tex.submit(load_material_maps, mat['path'], resolution, cache_dir)
                    for mat in selected_materials]
            maps_list = [f.result() for f in futs]
    except Exception:
        return False

    # Step 4: 填充
    gt_maps = fill_fragments(maps_list, fragments, fragment_mask, resolution)

    # Step 5: Cook-Torrance 渲染
    try:
        import torch
        from mask_generator import compute_perpixel_macro_normals

        perpixel_normals_np = compute_perpixel_macro_normals(
            fragment_mask, fragments, resolution, resolution,
        )

        dev = device if device else 'cpu'
        baked, light_config = render_baked_texture(
            basecolor=torch.from_numpy(gt_maps['basecolor']).float().to(dev),
            normal=torch.from_numpy(gt_maps['normal']).float().to(dev),
            roughness=torch.from_numpy(gt_maps['roughness']).float().to(dev),
            metallic=torch.from_numpy(gt_maps['metallic']).float().to(dev),
            height=torch.from_numpy(gt_maps['height']).float().to(dev),
            perpixel_normals=torch.from_numpy(perpixel_normals_np).float().to(dev),
            rng=rng,
        )
        baked_np = baked.cpu().numpy()
    except Exception as e:
        print(f"  [WARN] Render failed sample_{sample_idx}: {e}")
        return False

    # Step 6: 存 PNG
    save_as_png(baked_np, str(sample_dir / "baked.png"))
    save_as_png(gt_maps['basecolor'], str(sample_dir / "albedo_gt.png"))
    save_as_png(gt_maps['normal'], str(sample_dir / "normal_gt.png"), is_normal=True)
    scalar_img = np.concatenate([
        gt_maps['height'], gt_maps['roughness'], gt_maps['metallic'],
    ], axis=-1)
    save_as_png(scalar_img, str(sample_dir / "scalar_gt.png"))

    # Step 7: 下採樣 mask/uv_pos (majority vote per block)
    mask_ds = _ds_block_mode(material_mask, latent_res)
    frag_mask_ds = _ds_block_mode(fragment_mask, latent_res)

    # uv_pos ch2：依材質分割（與 mask / text 路由一致），非 fragment
    uv_pos = make_uv_position_map(resolution, resolution, material_mask, K, rng)
    uv_ds = np.zeros((3, latent_res, latent_res), dtype=np.float32)
    for c in range(3):
        ch = Image.fromarray((uv_pos[c] * 255).clip(0, 255).astype(np.uint8))
        ch = ch.resize((latent_res, latent_res), Image.BILINEAR)
        uv_ds[c] = np.array(ch, dtype=np.float32) / 255.0

    # Step 8: 修復 0-pixel region
    material_ids = [mat['id'] for mat in selected_materials]
    descriptions = [mat['description'] for mat in selected_materials]
    present = np.unique(mask_ds)
    if len(present) < K:
        old2new = {int(old): new for new, old in enumerate(sorted(present))}
        new_mask = np.zeros_like(mask_ds)
        for old, new in old2new.items():
            new_mask[mask_ds == old] = new
        mask_ds = new_mask
        material_ids = [material_ids[k] for k in sorted(present)]
        descriptions = [descriptions[k] for k in sorted(present)]
        K = len(present)

    # Step 9: metadata.npz（含 32×32 latent mask 與 full-res mask）
    np.savez_compressed(
        str(sample_dir / "metadata.npz"),
        # 32×32 latent resolution
        mask=mask_ds.astype(np.uint8),
        uv_pos=uv_ds.astype(np.float16),
        frag_mask=frag_mask_ds.astype(np.uint8),
        # full resolution (1024×1024)
        fragment_mask_full=fragment_mask.astype(np.uint8),
        material_mask_full=material_mask.astype(np.uint8),
        # per-fragment / per-sample info
        macro_normals=np.stack([f.macro_normal for f in fragments]).astype(np.float16),
        K=np.int32(K),
        material_ids=np.array(material_ids, dtype=object),
        descriptions=np.array(descriptions, dtype=object),
        light_config=json.dumps(light_config.to_dict()),
    )

    return True


# ============================================================
# Main
# ============================================================

class BackgroundEncoder:
    """
    背景 VAE 編碼器（producer-consumer）。
    render 每累積 N 個 sample，提交給背景執行緒做 encode，
    render 不等待、繼續跑。下一次提交前才 join 上一批。
    """

    def __init__(self, device: str = 'cuda'):
        self.device = device
        self._vae = None
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.Lock()
        self.encoded = 0
        self.failed = 0

    def _ensure_vae(self):
        if self._vae is not None:
            return
        from encode_pixel_to_latent import load_vae
        self._vae = load_vae(self.device)

    def wait(self):
        if self._thread is not None:
            self._thread.join()
            self._thread = None

    def submit(self, sample_dirs: list):
        self.wait()
        batch = list(sample_dirs)
        self._thread = threading.Thread(
            target=self._run, args=(batch,), daemon=False,
        )
        self._thread.start()

    def _run(self, sample_dirs: list):
        self._ensure_vae()
        from encode_pixel_to_latent import process_sample
        for d in sample_dirs:
            try:
                ok = process_sample(self._vae, Path(d), self.device)
                with self._lock:
                    if ok:
                        self.encoded += 1
                    else:
                        self.failed += 1
            except Exception as e:
                with self._lock:
                    self.failed += 1

    def release(self):
        self.wait()
        if self._vae is not None:
            import torch
            del self._vae
            self._vae = None
            torch.cuda.empty_cache()


def _warmup_one(args):
    """快取預熱：載入一個材質並寫入快取"""
    mat_path, resolution, cache_dir = args
    try:
        load_material_maps(mat_path, resolution, cache_dir)
        return True
    except Exception:
        return False


_worker_ctx: Dict = {}

def _init_worker(materials, resolution, cache_dir):
    """ProcessPoolExecutor initializer：每個 worker 行程只序列化一次 all_materials"""
    _worker_ctx['materials'] = materials
    _worker_ctx['resolution'] = resolution
    _worker_ctx['cache_dir'] = cache_dir


def worker_fn(args):
    sample_idx, output_dir, latent_res, seed, device = args
    try:
        return sample_idx, synthesize_one_sample(
            sample_idx, _worker_ctx['materials'], Path(output_dir),
            _worker_ctx['resolution'], latent_res, seed, device,
            _worker_ctx['cache_dir'],
        )
    except Exception as e:
        return sample_idx, False


def main():
    parser = argparse.ArgumentParser(description="PBR Decomp Synthesizer (CPU, PNG)")
    parser.add_argument("--matsyn_root", type=str, required=True)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_samples", type=int, default=30000)
    parser.add_argument("--resolution", type=int, default=1024)
    parser.add_argument("--latent_res", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--start_idx", type=int, default=0)
    parser.add_argument("--device", type=str, default='cpu',
                        choices=['cpu', 'cuda'],
                        help="cuda 加速 Cook-Torrance 渲染（建議搭配 num_workers=0）")
    parser.add_argument("--cache_dir", type=str, default=None,
                        help="材質快取目錄（預設 output_dir/_mat_cache_RES）。"
                             "首次從 4K PNG 載入後快取為 .npy，後續載入加速 ~200x")
    parser.add_argument("--encode_every", type=int, default=50,
                        help="每 render N 個 sample 就背景 encode 成 latent"
                             "（0=不做，需之後手動跑 encode_pixel_to_latent.py）")
    parser.add_argument("--encode_device", type=str, default='cuda',
                        help="encode 用的 device（預設同 --device）")
    args = parser.parse_args()

    device = args.device
    if device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            print("[WARN] CUDA not available, falling back to CPU")
            device = 'cpu'
        else:
            print(f"[GPU] {torch.cuda.get_device_name(0)}")
            if args.num_workers > 0:
                print("[WARN] CUDA + multiprocessing: 每個 worker 獨立 CUDA context")
                print("       建議 --num_workers 0 讓 GPU 渲染吞吐最大化")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 材質快取目錄
    cache_dir = args.cache_dir
    if cache_dir is None:
        cache_dir = str(output_dir / f"_mat_cache_{args.resolution}")
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    print(f"[Cache] {cache_dir}")

    # 掃描
    print(f"[Scan] {args.matsyn_root}")
    all_materials = scan_materials(args.matsyn_root)
    print(f"[Scan] {len(all_materials)} materials found")
    if not all_materials:
        print("[ERROR] No materials!")
        return

    # 存材質清單 (Phase A text embedding 用)
    manifest_path = output_dir / "materials_manifest.json"
    manifest = [{'id': m['id'], 'category': m['category'], 'name': m['name'],
                 'description': m['description']} for m in all_materials]
    with open(manifest_path, 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"[Manifest] {len(manifest)} materials → {manifest_path}")

    # 快取預熱：多行程並行將所有 4K PNG → 1024 .npy
    n_cached = sum(1 for m in all_materials
                   if _mat_cache_path(m['path'], args.resolution, cache_dir).exists())
    n_todo = len(all_materials) - n_cached
    if n_todo > 0:
        print(f"[Cache] {n_cached}/{len(all_materials)} already cached, warming {n_todo} ...")
        warmup_t0 = time.time()
        uncached = [m for m in all_materials
                    if not _mat_cache_path(m['path'], args.resolution, cache_dir).exists()]
        warmup_workers = max(1, min(args.num_workers, 12)) if args.num_workers > 0 else 8
        warmup_args = [(m['path'], args.resolution, cache_dir) for m in uncached]
        with ProcessPoolExecutor(max_workers=warmup_workers) as exe:
            results = list(tqdm(
                exe.map(_warmup_one, warmup_args), total=len(uncached),
                desc="Cache warmup", ncols=100))
        warmup_ok = sum(results)
        print(f"[Cache] warmed {warmup_ok}/{n_todo} in {time.time()-warmup_t0:.0f}s")
    else:
        print(f"[Cache] all {len(all_materials)} materials cached ✓")

    # ── 背景 encoder（可選）──
    encode_every = args.encode_every
    encoder = None
    encode_buffer = []
    if encode_every > 0:
        enc_dev = args.encode_device or device
        if enc_dev == 'cpu':
            enc_dev = 'cuda'
        encoder = BackgroundEncoder(enc_dev)
        print(f"[Encode] pipeline mode: every {encode_every} samples → "
              f"background encode on {enc_dev}")

    # 合成
    t0 = time.time()
    success = failed = 0

    if args.num_workers <= 0:
        pbar = tqdm(range(args.start_idx, args.num_samples), desc="Synth", ncols=100)
        for idx in pbar:
            ok = synthesize_one_sample(
                idx, all_materials, output_dir,
                args.resolution, args.latent_res, args.seed, device, cache_dir,
            )
            if ok:
                success += 1
                if encoder is not None:
                    encode_buffer.append(output_dir / f"sample_{idx:05d}")
                    if len(encode_buffer) >= encode_every:
                        encoder.submit(encode_buffer)
                        encode_buffer = []
            else:
                failed += 1
            enc_info = f" enc={encoder.encoded}" if encoder else ""
            pbar.set_postfix_str(f"ok={success} fail={failed}{enc_info}")
    else:
        from concurrent.futures import FIRST_COMPLETED, wait
        nw = args.num_workers
        preflight = nw * 3  # 保持 3 倍 worker 數的 task 在飛行
        print(f"[Workers] {nw}  (preflight={preflight})")

        all_indices = list(range(args.start_idx, args.num_samples))
        total = len(all_indices)
        pbar = tqdm(total=total, desc="Synth", ncols=100)

        with ProcessPoolExecutor(
            max_workers=nw,
            initializer=_init_worker,
            initargs=(all_materials, args.resolution, cache_dir),
        ) as exe:
            pending = {}
            cursor = 0

            # 初始填充
            while cursor < total and len(pending) < preflight:
                idx = all_indices[cursor]
                t = (idx, str(output_dir), args.latent_res, args.seed, device)
                f = exe.submit(worker_fn, t)
                pending[f] = idx
                cursor += 1

            while pending:
                done, _ = wait(pending, return_when=FIRST_COMPLETED)
                for f in done:
                    idx = pending.pop(f)
                    _, ok = f.result()
                    if ok:
                        success += 1
                        if encoder is not None:
                            encode_buffer.append(output_dir / f"sample_{idx:05d}")
                            if len(encode_buffer) >= encode_every:
                                encoder.submit(encode_buffer)
                                encode_buffer = []
                    else:
                        failed += 1
                    pbar.update(1)

                # 補充新 task
                while cursor < total and len(pending) < preflight:
                    idx = all_indices[cursor]
                    t = (idx, str(output_dir), args.latent_res, args.seed, device)
                    f = exe.submit(worker_fn, t)
                    pending[f] = idx
                    cursor += 1

                enc_info = f" enc={encoder.encoded}" if encoder else ""
                pbar.set_postfix_str(f"ok={success} fail={failed}{enc_info}")
            pbar.close()

    # flush 剩餘的 encode buffer — render 全部完成，等 encode 也完成才能退出
    if encoder is not None:
        if encode_buffer:
            encoder.submit(encode_buffer)
        if encoder._thread is not None and encoder._thread.is_alive():
            print(f"[Encode] render done, waiting for background encode to finish ...")
        encoder.wait()
        print(f"[Encode] {encoder.encoded} encoded, {encoder.failed} failed")
        encoder.release()

    elapsed = time.time() - t0
    print(f"\n{'='*60}")
    print(f"[Done] {success} OK, {failed} failed, {elapsed:.0f}s ({elapsed/max(success,1):.1f}s/sample)")
    print(f"[Output] {output_dir}")

    sample0 = output_dir / f"sample_{args.start_idx:05d}"
    if sample0.exists():
        sz = sum(f.stat().st_size for f in sample0.iterdir())
        print(f"[Size] ~{sz/1024:.0f} KB/sample, est total ~{sz*success/1024**3:.1f} GB")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()

"""
Fragmented Mask Generator v3

完整特性：
- 模式 A：Voronoi 碎片化（有機形狀，小零件多）
- 模式 B：XAtlas 風格矩形打包 + L/T 合併（更接近真實 UV atlas）
- 兩種模式隨機混合（atlas_style_prob 控制比例）
- Per-fragment 獨立旋轉 / tiling offset / tiling_scale
- 面積-法線相關性：大面積→正面，小面積→傾斜，細碎→極端角度
- Per-pixel 法線漸變：fragment 邊緣法線向外傾斜（模擬椅墊彎曲）
- 可控 curvature 強度
"""

import numpy as np
from typing import Tuple, List, Optional
from dataclasses import dataclass
from collections import defaultdict
from scipy.ndimage import distance_transform_edt


@dataclass
class FragmentInfo:
    """單個碎片的資訊"""
    frag_id: int
    material_idx: int
    area_pixels: int
    angle: int                     # 旋轉角度 (0/90/180/270)
    flip_h: bool
    offset: Tuple[int, int]        # tiling offset (row, col)
    macro_normal: np.ndarray       # (3,) 中心宏觀法線
    curvature: float               # 邊緣彎曲強度 [0=平面, 1=強彎曲]
    edge_tilt_max: float           # 邊緣最大傾斜角 (radians)
    tiling_scale: float = 1.0      # 紋素密度：>1 = 紋路更密(大物件), <1 = 紋路更疏(小物件)


# ============================================================
# Voronoi + Area
# ============================================================

def gen_voronoi_mask(H: int, W: int, num_cells: int,
                     rng: Optional[np.random.Generator] = None,
                     boundary_noise_scale: float = 0.12,
                     boundary_noise_freq: float = 2.5) -> np.ndarray:
    """
    生成不規則邊界的 Voronoi 碎片化 mask。

    原理：在 Voronoi 距離場上加低頻 spatial noise，
    讓邊界從直線變成平滑彎曲的不規則曲線（像真實 UV island）。

    Args:
        boundary_noise_scale: noise 強度（佔 cell 間距的比例，0.1~0.15 較自然）
        boundary_noise_freq: noise 的空間頻率（2~3 = 大尺度彎曲）
    """
    if rng is None:
        rng = np.random.default_rng()

    seeds_y = rng.uniform(0, H, num_cells).astype(np.float32)
    seeds_x = rng.uniform(0, W, num_cells).astype(np.float32)

    avg_spacing = np.sqrt(H * W / max(num_cells, 1))
    noise_amplitude = avg_spacing * boundary_noise_scale

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    mask = np.zeros((H, W), dtype=np.int32)
    min_dist = np.full((H, W), np.inf, dtype=np.float32)

    for i in range(num_cells):
        dist = (yy - seeds_y[i]) ** 2 + (xx - seeds_x[i]) ** 2

        # 低頻 noise：2 個 octave，頻率低（大尺度彎曲）
        noise = np.zeros((H, W), dtype=np.float32)
        for octave in range(2):
            freq = boundary_noise_freq * (1.5 ** octave)  # 1.5 而非 2，頻率增長慢
            amp = noise_amplitude / (1.3 ** octave)       # 衰減慢，低頻主導
            phase_y = rng.uniform(0, 2 * np.pi)
            phase_x = rng.uniform(0, 2 * np.pi)
            noise += amp * np.sin(freq * yy / H * 2 * np.pi + phase_y)
            noise += amp * np.cos(freq * xx / W * 2 * np.pi + phase_x)

        dist_noisy = dist + noise * avg_spacing

        closer = dist_noisy < min_dist
        mask[closer] = i
        min_dist[closer] = dist_noisy[closer]

    return mask


def compute_fragment_areas(mask: np.ndarray, num_frags: int) -> np.ndarray:
    areas = np.zeros(num_frags, dtype=np.int64)
    for i in range(num_frags):
        areas[i] = (mask == i).sum()
    return areas


# ============================================================
# XAtlas-style Rectangular Island Layout
# ============================================================

def _kdtree_subdivide(
    H: int, W: int, num_rects: int, rng: np.random.Generator,
) -> List[Tuple[int, int, int, int]]:
    """
    KD-tree 遞迴切割 → 矩形佈局（模擬 XAtlas bin-packing）。

    策略：
    - 偏好切割長軸，但 30% 機率反轉（增加 elongated shapes）
    - 30% 機率不對稱切割（模擬大小差異）
    - 最小邊長限制，避免過小碎片

    Returns: list of (y0, x0, h, w) rectangles
    """
    min_dim = max(8, max(H, W) // 80)
    rects = [(0, 0, H, W)]

    for _ in range(num_rects * 10):
        if len(rects) >= num_rects:
            break

        areas = np.array([r[2] * r[3] for r in rects], dtype=np.float64)
        can_split = areas > (min_dim * min_dim * 4)
        if not can_split.any():
            break

        probs = np.where(can_split, areas ** 1.5, 0.0)
        probs /= probs.sum()
        idx = int(rng.choice(len(rects), p=probs))
        y0, x0, h, w = rects.pop(idx)

        # 切割方向：偏好切長軸
        if h > w * 1.5:
            horizontal = True
        elif w > h * 1.5:
            horizontal = False
        else:
            horizontal = bool(rng.random() < 0.5)

        # 40% 反轉 → 讓部分 island 更瘦長（接近 XAtlas aspect=3.3）
        if rng.random() < 0.4:
            horizontal = not horizontal

        # 切割比例（40% 高度不對稱 → 薄片 + 大塊混合）
        if rng.random() < 0.4:
            ratio = float(rng.choice(
                [rng.uniform(0.10, 0.25), rng.uniform(0.75, 0.90)]))
        else:
            ratio = float(rng.uniform(0.30, 0.70))

        if horizontal:
            split = max(min_dim, min(h - min_dim, int(h * ratio)))
            if split < min_dim or h - split < min_dim:
                rects.insert(idx, (y0, x0, h, w))
                continue
            rects.append((y0, x0, split, w))
            rects.append((y0 + split, x0, h - split, w))
        else:
            split = max(min_dim, min(w - min_dim, int(w * ratio)))
            if split < min_dim or w - split < min_dim:
                rects.insert(idx, (y0, x0, h, w))
                continue
            rects.append((y0, x0, h, split))
            rects.append((y0, x0 + split, h, w - split))

    return rects


def _find_adjacent_pairs(
    rects: List[Tuple[int, int, int, int]],
) -> List[Tuple[int, int]]:
    """找出共享邊的矩形對（用於 L/T 合併）。"""
    n = len(rects)
    pairs = []
    for i in range(n):
        y0i, x0i, hi, wi = rects[i]
        for j in range(i + 1, n):
            y0j, x0j, hj, wj = rects[j]
            # 上下相鄰
            y_touch = (abs(y0i + hi - y0j) <= 1) or (abs(y0j + hj - y0i) <= 1)
            if y_touch:
                x_lo = max(x0i, x0j)
                x_hi = min(x0i + wi, x0j + wj)
                if x_hi - x_lo > min(wi, wj) * 0.2:
                    pairs.append((i, j))
                    continue
            # 左右相鄰
            x_touch = (abs(x0i + wi - x0j) <= 1) or (abs(x0j + wj - x0i) <= 1)
            if x_touch:
                y_lo = max(y0i, y0j)
                y_hi = min(y0i + hi, y0j + hj)
                if y_hi - y_lo > min(hi, hj) * 0.2:
                    pairs.append((i, j))
    return pairs


def _merge_rects(
    n_rects: int,
    pairs: List[Tuple[int, int]],
    target_count: int,
    rng: np.random.Generator,
) -> Tuple[List[int], int]:
    """
    Union-Find 合併相鄰矩形直到剩下 target_count 個 fragment。

    生成 2~3x 矩形再合併到目標數 → 大部分 fragment 都是
    多矩形合併的 L/T/U 凹形，有效降低 BBox Fill 和 Convexity。
    """
    parent = list(range(n_rects))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    current_count = n_rects
    indices = list(range(len(pairs)))
    rng.shuffle(indices)

    for pi in indices:
        if current_count <= target_count:
            break
        i, j = pairs[pi]
        ri, rj = find(i), find(j)
        if ri != rj:
            union(ri, rj)
            current_count -= 1

    roots = sorted(set(find(i) for i in range(n_rects)))
    root_to_id = {r: idx for idx, r in enumerate(roots)}
    id_map = [root_to_id[find(i)] for i in range(n_rects)]
    return id_map, len(roots)


def gen_xatlas_mask(
    H: int, W: int, num_islands: int,
    rng: Optional[np.random.Generator] = None,
    rect_factor: float = 2.5,
    edge_noise_scale: float = 0.04,
) -> Tuple[np.ndarray, int]:
    """
    XAtlas 風格的矩形 island 佈局。

    目標統計（對齊真實 XAtlas 分析結果）：
      BBox Fill:  ~0.50  (矩形+凹形混合)
      Aspect:     ~3.3   (大量長條形)
      Convexity:  ~0.73  (L/T 合併降低)

    流程：
      1. KD-tree 遞迴切割 → 生成 rect_factor 倍矩形
      2. Union-Find 合併到目標數 → 大量 L/T/U 凹形
      3. 每個矩形放多重 Voronoi 種子（長形多放）
      4. Per-fragment 噪聲場 + Voronoi → 微彎曲邊界

    Args:
        num_islands: 目標 island 數
        rect_factor: 初始矩形倍率（2.5 = 生成 2.5 倍再合併）
        edge_noise_scale: 邊緣扭曲強度

    Returns:
        mask: (H, W) int32 fragment IDs
        num_final: 實際 fragment 數
    """
    if rng is None:
        rng = np.random.default_rng()

    num_rects = max(int(num_islands * rect_factor), num_islands + 3)

    # Phase 1: KD-tree → rectangles
    rects = _kdtree_subdivide(H, W, num_rects, rng)
    num_rects = len(rects)

    # Phase 2: merge to target count → L/T/U shapes
    pairs = _find_adjacent_pairs(rects)
    id_map, num_final = _merge_rects(num_rects, pairs, num_islands, rng)

    # Phase 3: 為每個矩形放置 Voronoi 種子
    # 長形矩形沿長軸多放，確保 Voronoi 邊界貼近矩形邊
    seeds_y: List[float] = []
    seeds_x: List[float] = []
    seed_fids: List[int] = []

    for ri, (y0, x0, h, w) in enumerate(rects):
        fid = id_map[ri]
        aspect = max(h, w) / (min(h, w) + 1e-6)
        n_seeds = max(1, min(6, int(np.ceil(aspect / 1.8))))

        if h >= w:
            for k in range(n_seeds):
                t = (k + 0.5) / n_seeds
                seeds_y.append(y0 + t * h)
                seeds_x.append(x0 + w * 0.5)
                seed_fids.append(fid)
        else:
            for k in range(n_seeds):
                t = (k + 0.5) / n_seeds
                seeds_y.append(y0 + h * 0.5)
                seeds_x.append(x0 + t * w)
                seed_fids.append(fid)

    seeds_y_arr = np.array(seeds_y, dtype=np.float32)
    seeds_x_arr = np.array(seeds_x, dtype=np.float32)
    seed_fids_arr = np.array(seed_fids, dtype=np.int32)

    # Phase 4: Noisy Voronoi from seeds（per-fragment 噪聲，同 fragment 共享）
    n_total_seeds = len(seeds_y_arr)
    avg_spacing = np.sqrt(H * W / max(n_total_seeds, 1))
    noise_amp = avg_spacing * edge_noise_scale

    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    # 預產生 per-fragment 的噪聲相位
    frag_phases: dict = {}
    for fid in range(num_final):
        phases = []
        for _ in range(2):  # 2 octaves
            phases.append((float(rng.uniform(0, 2 * np.pi)),
                           float(rng.uniform(0, 2 * np.pi))))
        frag_phases[fid] = phases

    mask = np.zeros((H, W), dtype=np.int32)
    min_dist = np.full((H, W), np.inf, dtype=np.float32)

    # 按 fragment 分組，同 fragment 共享噪聲
    frag_seed_groups = defaultdict(list)
    for i in range(n_total_seeds):
        frag_seed_groups[seed_fids_arr[i]].append(i)

    for fid, seed_indices in frag_seed_groups.items():
        # 計算此 fragment 的噪聲場
        noise = np.zeros((H, W), dtype=np.float32)
        for octave in range(2):
            freq = 2.5 * (1.5 ** octave)
            amp = noise_amp / (1.3 ** octave)
            py, px = frag_phases[fid][octave]
            noise += amp * np.sin(freq * yy / H * 2 * np.pi + py)
            noise += amp * np.cos(freq * xx / W * 2 * np.pi + px)
        noise_scaled = noise * avg_spacing

        for i in seed_indices:
            dist = (yy - seeds_y_arr[i]) ** 2 + (xx - seeds_x_arr[i]) ** 2
            dist_noisy = dist + noise_scaled
            closer = dist_noisy < min_dist
            mask[closer] = fid
            min_dist[closer] = dist_noisy[closer]

    return mask, num_final


# ============================================================
# Greedy Area Matching
# ============================================================

def greedy_area_matching(
    frag_areas: np.ndarray,
    target_ratios: np.ndarray,
    K: int,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    num_frags = len(frag_areas)
    total_area = frag_areas.sum()
    target_areas = (target_ratios * total_area).astype(np.int64)

    sorted_frags = np.argsort(-frag_areas)
    assignment = np.full(num_frags, -1, dtype=np.int32)
    current_areas = np.zeros(K, dtype=np.int64)

    for k in range(min(K, num_frags)):
        frag_idx = sorted_frags[k]
        assignment[frag_idx] = k
        current_areas[k] += frag_areas[frag_idx]

    for i in range(K, num_frags):
        frag_idx = sorted_frags[i]
        deficits = target_areas - current_areas
        best_mat = np.argmax(deficits)
        assignment[frag_idx] = best_mat
        current_areas[best_mat] += frag_areas[frag_idx]

    return assignment


# ============================================================
# Fragment Transforms（面積-法線相關性 + curvature）
# ============================================================

def generate_fragment_transforms(
    num_frags: int,
    frag_areas: np.ndarray,
    resolution: int,
    rng: Optional[np.random.Generator] = None,
) -> List[FragmentInfo]:
    """
    模擬真實 3D 物件 UV 展開的法線分佈：
    - 一個物件有正面、側面、背面、底部的 UV island
    - 大面積 island 可能是正面（亮）也可能是背面（暗）
    - 小面積通常是側面或彎折處

    法線分佈策略：
      大面積 (>8%)  → tilt 0~55°, 有些正面有些側面
      中面積 (3~8%) → tilt 10~70°
      小面積 (1~3%) → tilt 20~80°
      細碎 (<1%)    → tilt 30~88°

    curvature（region 內部漸變）：
      大面積 → 0.2~0.6（椅墊、沙發面有弧度）
      中面積 → 0.3~0.7
      小面積 → 0.1~0.5
    """
    if rng is None:
        rng = np.random.default_rng()

    total_area = frag_areas.sum()
    fragments = []

    for i in range(num_frags):
        angle = int(rng.choice([0, 90, 180, 270]))
        flip_h = bool(rng.integers(0, 2))
        offset = (int(rng.integers(0, resolution)), int(rng.integers(0, resolution)))

        area_ratio = frag_areas[i] / total_area if total_area > 0 else 0

        if area_ratio > 0.08:
            # 大面積：桌面、椅墊、沙發靠背
            tilt_deg = rng.uniform(0, 55)
            curvature = rng.uniform(0.3, 0.8)
            edge_tilt_max = np.radians(rng.uniform(15, 50))
            # 大面積 fragment 可能代表大物件(沙發)或小物件(抱枕展開)
            # 用隨機分佈來涵蓋兩種情況
            tiling_scale = float(rng.lognormal(mean=0.3, sigma=0.5))
            tiling_scale = np.clip(tiling_scale, 0.5, 4.0)
        elif area_ratio > 0.03:
            # 中面積：椅面側邊、櫃門、扶手
            tilt_deg = rng.uniform(10, 70)
            curvature = rng.uniform(0.4, 0.9)
            edge_tilt_max = np.radians(rng.uniform(25, 60))
            tiling_scale = float(rng.lognormal(mean=0.2, sigma=0.4))
            tiling_scale = np.clip(tiling_scale, 0.4, 3.0)
        elif area_ratio > 0.01:
            # 小面積：桌腿、支撐件
            tilt_deg = rng.uniform(20, 80)
            curvature = rng.uniform(0.2, 0.6)
            edge_tilt_max = np.radians(rng.uniform(15, 45))
            tiling_scale = float(rng.lognormal(mean=0.0, sigma=0.3))
            tiling_scale = np.clip(tiling_scale, 0.3, 2.5)
        else:
            # 細碎：螺絲、裝飾件、把手
            tilt_deg = rng.uniform(30, 88)
            curvature = rng.uniform(0.0, 0.3)
            edge_tilt_max = np.radians(rng.uniform(5, 20))
            tiling_scale = float(rng.lognormal(mean=-0.2, sigma=0.2))
            tiling_scale = np.clip(tiling_scale, 0.25, 2.0)

        # 傾斜方向（隨機方位角）
        tilt_rad = np.radians(tilt_deg)
        azimuth = rng.uniform(0, 2 * np.pi)
        sin_t = np.sin(tilt_rad)
        cos_t = np.cos(tilt_rad)
        mn = np.array([
            sin_t * np.cos(azimuth),
            sin_t * np.sin(azimuth),
            cos_t,
        ], dtype=np.float32)
        mn = mn / (np.linalg.norm(mn) + 1e-8)

        fragments.append(FragmentInfo(
            frag_id=i, material_idx=-1,
            area_pixels=int(frag_areas[i]),
            angle=angle, flip_h=flip_h,
            offset=offset, macro_normal=mn,
            curvature=float(curvature),
            edge_tilt_max=float(edge_tilt_max),
            tiling_scale=float(tiling_scale),
        ))

    return fragments


# ============================================================
# Per-Pixel 法線漸變（椅墊彎曲效果）
# ============================================================

def compute_perpixel_macro_normals(
    fragment_mask: np.ndarray,
    fragments: List[FragmentInfo],
    H: int, W: int,
) -> np.ndarray:
    """
    為每個 pixel 計算宏觀法線，在 fragment 邊緣做漸變。

    原理：
    1. 算每個 pixel 到自己 fragment 邊界的距離（distance transform）
    2. 中心距離大 → 用 fragment 的 macro_normal
    3. 邊緣距離小 → 法線向外傾斜（遠離中心方向），模擬曲面

    Returns:
        normals: (H, W, 3) float32, per-pixel 宏觀法線（normalized）
    """
    num_frags = len(fragments)
    normals = np.zeros((H, W, 3), dtype=np.float32)

    # 預計算每個 fragment 的質心
    centroids = np.zeros((num_frags, 2), dtype=np.float32)
    for f in fragments:
        ys, xs = np.where(fragment_mask == f.frag_id)
        if len(ys) > 0:
            centroids[f.frag_id] = [ys.mean(), xs.mean()]

    for f in fragments:
        region = (fragment_mask == f.frag_id)
        if not region.any():
            continue

        # 如果 curvature ≈ 0，直接用固定法線（節省時間）
        if f.curvature < 0.02:
            normals[region] = f.macro_normal
            continue

        # Distance transform：每個 pixel 到 region 邊界的距離
        dt = distance_transform_edt(region).astype(np.float32)  # (H, W)
        max_dist = dt.max()
        if max_dist < 1:
            normals[region] = f.macro_normal
            continue

        # 歸一化距離 [0=邊界, 1=中心]
        dt_norm = dt / max_dist  # (H, W)

        # 整個 region 都有漸變，中心最小、邊緣最大
        # 用 quadratic falloff：邊緣 50% 區域快速增加傾斜
        edge_weight = (1.0 - dt_norm) ** 1.2  # 更線性，邊緣效果更強

        # 傾斜方向：從質心指向該 pixel 的方向
        cy, cx = centroids[f.frag_id]
        yy, xx = np.where(region)
        dy = (yy - cy).astype(np.float32)
        dx = (xx - cx).astype(np.float32)
        dist_from_center = np.sqrt(dy**2 + dx**2).clip(min=1e-6)
        # 歸一化方向
        dir_y = dy / dist_from_center
        dir_x = dx / dist_from_center

        # 傾斜量
        tilt_amount = edge_weight[yy, xx] * f.curvature * f.edge_tilt_max

        # 在 macro_normal 的 tangent plane 上傾斜
        # macro_normal 的 tangent/bitangent
        mn = f.macro_normal
        up = np.array([0, 1, 0], dtype=np.float32)
        if abs(np.dot(mn, up)) > 0.99:
            up = np.array([1, 0, 0], dtype=np.float32)
        tangent = np.cross(up, mn)
        tangent = tangent / (np.linalg.norm(tangent) + 1e-8)
        bitangent = np.cross(mn, tangent)
        bitangent = bitangent / (np.linalg.norm(bitangent) + 1e-8)

        # 傾斜向量：在 tangent plane 上沿著「遠離質心」的方向
        # dir_x → tangent 方向，dir_y → bitangent 方向
        tilt_dir = (dir_x[:, None] * tangent[None, :] +
                    dir_y[:, None] * bitangent[None, :])
        tilt_dir_norm = np.linalg.norm(tilt_dir, axis=-1, keepdims=True).clip(min=1e-8)
        tilt_dir = tilt_dir / tilt_dir_norm

        # 新法線 = cos(tilt) * macro_normal + sin(tilt) * tilt_dir
        cos_t = np.cos(tilt_amount)[:, None]
        sin_t = np.sin(tilt_amount)[:, None]
        pixel_normals = cos_t * mn[None, :] + sin_t * tilt_dir

        # normalize
        pn_norm = np.linalg.norm(pixel_normals, axis=-1, keepdims=True).clip(min=1e-8)
        pixel_normals = pixel_normals / pn_norm

        normals[yy, xx] = pixel_normals

    return normals


# ============================================================
# Apply Transform
# ============================================================

def apply_transform_to_map(
    material_map: np.ndarray,
    angle: int, flip_h: bool,
    offset: Tuple[int, int],
    region_mask: np.ndarray,
    tiling_scale: float = 1.0,
) -> np.ndarray:
    """
    將材質 map 經旋轉、翻轉、tiling、縮放後填入 region。

    tiling_scale: 紋素密度倍率
        > 1 → 紋理縮小後再 tile（更密，模擬大物件如沙發）
        < 1 → 紋理放大後再 tile（更疏，模擬小物件如抱枕）
    """
    import cv2

    H, W = region_mask.shape
    C = material_map.shape[2] if material_map.ndim == 3 else 1
    src = material_map if material_map.ndim == 3 else material_map[..., np.newaxis]

    # 紋素密度縮放：cv2.resize 比 scipy.ndimage.zoom 快 5-10x (SIMD)
    if abs(tiling_scale - 1.0) > 0.01 and tiling_scale > 0:
        inv_scale = 1.0 / tiling_scale
        new_h = max(1, int(round(src.shape[0] * inv_scale)))
        new_w = max(1, int(round(src.shape[1] * inv_scale)))
        if C == 1:
            src = cv2.resize(src[..., 0], (new_w, new_h),
                             interpolation=cv2.INTER_LINEAR)[..., np.newaxis]
        else:
            src = cv2.resize(src, (new_w, new_h),
                             interpolation=cv2.INTER_LINEAR)
            if src.ndim == 2:
                src = src[..., np.newaxis]
        src = np.clip(src, material_map.min(), material_map.max())

    k = angle // 90
    transformed = np.rot90(src, k=k, axes=(0, 1)).copy()
    if flip_h:
        transformed = np.flip(transformed, axis=1).copy()

    th, tw = transformed.shape[:2]
    if th < 1 or tw < 1:
        return np.zeros((H, W, C), dtype=material_map.dtype)

    oy, ox = offset
    oy = oy % th
    ox = ox % tw
    reps_h = (H // th) + 2
    reps_w = (W // tw) + 2
    tiled = np.tile(transformed, (reps_h, reps_w, 1))
    cropped = tiled[oy:oy + H, ox:ox + W]

    if cropped.shape[0] < H or cropped.shape[1] < W:
        pad_h = max(0, H - cropped.shape[0])
        pad_w = max(0, W - cropped.shape[1])
        cropped = np.pad(cropped, ((0, pad_h), (0, pad_w), (0, 0)), mode='wrap')
    cropped = cropped[:H, :W]

    result = np.zeros((H, W, C), dtype=cropped.dtype)
    result[region_mask] = cropped[region_mask]
    return result


# ============================================================
# Full Pipeline
# ============================================================

def generate_full_mask_and_assignment(
    K: int,
    resolution: int,
    rng: Optional[np.random.Generator] = None,
    high_density_prob: float = 0.15,
    atlas_style_prob: float = 0.7,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[FragmentInfo]]:
    """
    生成碎片化 mask + 材質分配。

    Args:
        atlas_style_prob: 使用 XAtlas 矩形模式的機率
            0.7 = 70% XAtlas + 30% Voronoi（預設，訓練用）
            0.0 = 純 Voronoi（向後相容）
            1.0 = 純 XAtlas
    """
    if rng is None:
        rng = np.random.default_rng()

    H = W = resolution

    if rng.random() < high_density_prob:
        total_frags = int(rng.integers(max(K, 20), max(K * 5, 60) + 1))
    else:
        total_frags = int(rng.integers(max(K, 3), max(K + 8, 25) + 1))

    # 選擇碎片化模式
    use_atlas = rng.random() < atlas_style_prob

    if use_atlas:
        fragment_mask, total_frags = gen_xatlas_mask(
            H, W, total_frags, rng,
            rect_factor=float(rng.uniform(2.0, 3.5)),
            edge_noise_scale=float(rng.uniform(0.02, 0.06)),
        )
    else:
        fragment_mask = gen_voronoi_mask(H, W, total_frags, rng)

    frag_areas = compute_fragment_areas(fragment_mask, total_frags)

    target_ratios = rng.dirichlet(np.ones(K) * 0.5).astype(np.float32)
    assignment = greedy_area_matching(frag_areas, target_ratios, K, rng)

    fragments = generate_fragment_transforms(total_frags, frag_areas, resolution, rng)
    for i, frag in enumerate(fragments):
        frag.material_idx = assignment[i]
        frag.area_pixels = int(frag_areas[i])

    material_mask = np.zeros((H, W), dtype=np.int32)
    for i in range(total_frags):
        material_mask[fragment_mask == i] = assignment[i]

    return fragment_mask, material_mask, target_ratios, fragments


# ============================================================
# Boundary + UV
# ============================================================

def extract_boundary(material_mask: np.ndarray) -> np.ndarray:
    H, W = material_mask.shape
    boundary = np.zeros((H, W), dtype=bool)
    if H > 1:
        diff_v = material_mask[:-1, :] != material_mask[1:, :]
        boundary[:-1, :] |= diff_v
        boundary[1:, :] |= diff_v
    if W > 1:
        diff_h = material_mask[:, :-1] != material_mask[:, 1:]
        boundary[:, :-1] |= diff_h
        boundary[:, 1:] |= diff_h
    return boundary.astype(np.float32)


def make_uv_position_map(H, W, material_mask, num_materials, rng=None):
    """
    合成 uv_pos（與訓練時 ``mask`` 語意一致，皆為材質分割）：

    - ch0/ch1：影像平面正規化座標 [0,1]（列、欄網格）。
    - ch2：每個 **材質區** 一個隨機 [0,1) 常數（同一材質內相同），用於與
      Regional CA / mask 對齊；**不用** fragment（碎片）id，因碎片層級細於材質。
    """
    if rng is None:
        rng = np.random.default_rng()
    uv_pos = np.zeros((3, H, W), dtype=np.float32)
    uv_pos[0] = np.linspace(0, 1, W, dtype=np.float32)[None, :].repeat(H, axis=0)
    uv_pos[1] = np.linspace(0, 1, H, dtype=np.float32)[:, None].repeat(W, axis=1)
    depths = rng.uniform(0, 1, num_materials).astype(np.float32)
    for i in range(num_materials):
        uv_pos[2, material_mask == i] = depths[i]
    return uv_pos




# ============================================================
# 測試
# ============================================================

def _compute_shape_stats(mask, num_frags):
    """計算 island 形狀統計（與真實 XAtlas 對比用）"""
    from scipy.spatial import ConvexHull
    fills, aspects, convexities = [], [], []
    for fid in range(num_frags):
        region = (mask == fid)
        area = region.sum()
        if area < 50:
            continue
        ys, xs = np.where(region)
        bh = ys.max() - ys.min() + 1
        bw = xs.max() - xs.min() + 1
        fills.append(area / (bh * bw))
        aspects.append(max(bh, bw) / (min(bh, bw) + 1e-6))
        pts = np.column_stack([xs[::max(1, len(xs)//300)],
                               ys[::max(1, len(ys)//300)]])
        try:
            hull = ConvexHull(pts)
            convexities.append(min(area / hull.volume, 1.0))
        except Exception:
            convexities.append(fills[-1])
    return fills, aspects, convexities


if __name__ == "__main__":
    print("Mask Generator v3 Test")
    print("=" * 60)

    # --- Voronoi mode ---
    rng = np.random.default_rng(42)
    K, res = 5, 512
    fmask_v, mmask_v, _, frags_v = generate_full_mask_and_assignment(
        K, res, rng, atlas_style_prob=0.0)
    fills_v, asp_v, cvx_v = _compute_shape_stats(fmask_v, len(frags_v))
    print(f"[Voronoi] K={K}, frags={len(frags_v)}")
    print(f"  BBox Fill:  {np.mean(fills_v):.3f} ± {np.std(fills_v):.3f}")
    print(f"  Aspect:     {np.mean(asp_v):.3f} ± {np.std(asp_v):.3f}")
    print(f"  Convexity:  {np.mean(cvx_v):.3f} ± {np.std(cvx_v):.3f}")

    # --- XAtlas mode ---
    rng2 = np.random.default_rng(42)
    fmask_x, mmask_x, _, frags_x = generate_full_mask_and_assignment(
        K, res, rng2, atlas_style_prob=1.0)
    fills_x, asp_x, cvx_x = _compute_shape_stats(fmask_x, len(frags_x))
    print(f"\n[XAtlas]  K={K}, frags={len(frags_x)}")
    print(f"  BBox Fill:  {np.mean(fills_x):.3f} ± {np.std(fills_x):.3f}")
    print(f"  Aspect:     {np.mean(asp_x):.3f} ± {np.std(asp_x):.3f}")
    print(f"  Convexity:  {np.mean(cvx_x):.3f} ± {np.std(cvx_x):.3f}")

    # --- 目標 ---
    print(f"\n[Target: Real XAtlas]")
    print(f"  BBox Fill:  0.504")
    print(f"  Aspect:     3.268")
    print(f"  Convexity:  0.726")

    # --- 混合模式（大量採樣統計） ---
    print(f"\n[Mixed mode] Running 20 samples...")
    all_f, all_a, all_c = [], [], []
    for seed in range(20):
        rng_m = np.random.default_rng(seed + 200)
        K_m = int(rng_m.integers(2, 10))
        fm, _, _, fr = generate_full_mask_and_assignment(K_m, 512, rng_m)
        f, a, c = _compute_shape_stats(fm, len(fr))
        all_f.extend(f)
        all_a.extend(a)
        all_c.extend(c)
    print(f"  BBox Fill:  {np.mean(all_f):.3f} ± {np.std(all_f):.3f}")
    print(f"  Aspect:     {np.mean(all_a):.3f} ± {np.std(all_a):.3f}")
    print(f"  Convexity:  {np.mean(all_c):.3f} ± {np.std(all_c):.3f}")

    # --- tiling_scale ---
    total = sum(f.area_pixels for f in frags_x[:5])
    print(f"\n[XAtlas fragments sample]")
    for f in frags_x[:5]:
        ar = f.area_pixels / max(total, 1) * 100
        tilt = np.degrees(np.arccos(np.clip(f.macro_normal[2], -1, 1)))
        print(f"  frag {f.frag_id}: area={ar:.1f}%, tilt={tilt:.1f}°, "
              f"tile_scale={f.tiling_scale:.2f}x")

    print("\n  ✅ OK")

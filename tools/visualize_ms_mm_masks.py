#!/usr/bin/env python3
"""將 MS_mm sample 的 mask / uv_pos 等欄位輸出為彩色 PNG。"""
import argparse
import colorsys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def palette(n: int) -> np.ndarray:
    """n 種標籤的 RGB 調色盤 (n,3) uint8。"""
    out = np.zeros((n, 3), dtype=np.uint8)
    for i in range(n):
        h = (i * 0.618033988749895) % 1.0
        r, g, b = colorsys.hsv_to_rgb(h, 0.82, 0.96)
        out[i] = [int(r * 255), int(g * 255), int(b * 255)]
    return out


def label_to_rgb(mask: np.ndarray, pal: np.ndarray) -> np.ndarray:
    """mask: int array, pal: (L,3) uint8"""
    m = mask.astype(np.int64)
    m = np.clip(m, 0, len(pal) - 1)
    return pal[m]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample_dir", type=str, help="例如 MS_mm_new/val/sample_00472")
    ap.add_argument("--up-small", type=int, default=512, help="32x32 欄位放大到此邊長")
    args = ap.parse_args()
    sample_dir = Path(args.sample_dir)
    meta_path = sample_dir / "metadata.npz"
    if not meta_path.exists():
        meta_path = sample_dir / "latents.npz"
    if not meta_path.exists():
        raise SystemExit(f"找不到 metadata.npz / latents.npz: {sample_dir}")

    d = np.load(meta_path, allow_pickle=True)
    out_dir = sample_dir / "mask_vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    # mask (32,32)
    mask = np.array(d["mask"])
    n_m = int(mask.max()) + 1
    rgb = label_to_rgb(mask, palette(max(n_m, 1)))
    Image.fromarray(rgb).save(out_dir / "mask_32.png")
    up = args.up_small
    Image.fromarray(rgb).resize((up, up), Image.NEAREST).save(out_dir / "mask_up.png")

    # frag_mask (32,32)
    fm = np.array(d["frag_mask"])
    n_f = int(fm.max()) + 1
    rgb_f = label_to_rgb(fm, palette(max(n_f, 1)))
    Image.fromarray(rgb_f).save(out_dir / "frag_mask_32.png")
    Image.fromarray(rgb_f).resize((up, up), Image.NEAREST).save(out_dir / "frag_mask_up.png")

    # uv_pos (3,32,32) -> RGB
    uv = np.array(d["uv_pos"], dtype=np.float32)
    uv_rgb = np.transpose(uv, (1, 2, 0))
    uv_rgb = np.clip(uv_rgb, 0.0, 1.0)
    uv_u8 = (uv_rgb * 255.0).astype(np.uint8)
    Image.fromarray(uv_u8).save(out_dir / "uv_pos_32.png")
    Image.fromarray(uv_u8).resize((up, up), Image.NEAREST).save(out_dir / "uv_pos_up.png")

    # full res
    ff = np.array(d["fragment_mask_full"])
    n_ff = int(ff.max()) + 1
    Image.fromarray(label_to_rgb(ff, palette(max(n_ff, 1)))).save(
        out_dir / "fragment_mask_full.png"
    )

    mm = np.array(d["material_mask_full"])
    n_mm = int(mm.max()) + 1
    Image.fromarray(label_to_rgb(mm, palette(max(n_mm, 1)))).save(
        out_dir / "material_mask_full.png"
    )

    # 2x3 總覽（小圖皆用 up 尺寸）
    w, h = up, up
    canvas = Image.new("RGB", (w * 3, h * 2), (40, 40, 40))
    canvas.paste(Image.fromarray(rgb).resize((w, h), Image.NEAREST), (0, 0))
    canvas.paste(Image.fromarray(rgb_f).resize((w, h), Image.NEAREST), (w, 0))
    canvas.paste(Image.fromarray(uv_u8).resize((w, h), Image.NEAREST), (2 * w, 0))
    ff_s = Image.fromarray(label_to_rgb(ff, palette(max(n_ff, 1)))).resize((w, h), Image.NEAREST)
    mm_s = Image.fromarray(label_to_rgb(mm, palette(max(n_mm, 1)))).resize((w, h), Image.NEAREST)
    canvas.paste(ff_s, (0, h))
    canvas.paste(mm_s, (w, h))
    legend = Image.new("RGB", (w, h), (30, 30, 30))
    dr = ImageDraw.Draw(legend)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 18)
    except Exception:
        font = ImageFont.load_default()
    lines = [
        "Row1: mask | frag_mask | uv_pos",
        "(32x32 upscaled)",
        "",
        "Row2: fragment_mask_full",
        "| material_mask_full",
        "(1024->up)",
    ]
    y = 12
    for line in lines:
        dr.text((12, y), line, fill=(220, 220, 220), font=font)
        y += 26
    canvas.paste(legend, (2 * w, h))
    canvas.save(out_dir / "overview_2x3.png")

    print(f"已寫入: {out_dir}")
    for p in sorted(out_dir.iterdir()):
        print(" ", p.name)


if __name__ == "__main__":
    main()

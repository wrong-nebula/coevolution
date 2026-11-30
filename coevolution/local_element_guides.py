#!/usr/bin/env python3
"""$0 Local Zoomed Element Depth + Normal Sculpting Guides (for 100% OpenRouter / offline runs).

Crops every picked 3D proposal tightly from its best Seedream 5.5 2K painted view, computes
high-resolution local photometric relief normals + Frankot-Chellappa FFT depth pass right on
the 768x768 zoomed crop, and builds the exact same 4-panel sculpting guides & master sheet!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def get_font(sz: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def plasma_map(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(0.05 + 1.45 * t - 0.52 * t * t, 0, 1)
    g = np.clip(-0.18 + 0.55 * t + 0.62 * t * t, 0, 1)
    b = np.clip(0.55 + 0.65 * t - 1.12 * t * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def compute_crop_normal_and_depth(rgb_path: Path, nrm_out: Path, dep_out: Path):
    im = Image.open(rgb_path).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    arr = np.asarray(im, dtype=np.float32) / 255.0
    lum = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    # Multi-scale relief shading
    blur_s = np.asarray(Image.fromarray((lum * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=2)), dtype=np.float32) / 255.0
    blur_l = np.asarray(Image.fromarray((lum * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=14)), dtype=np.float32) / 255.0
    rel = (blur_s - blur_l) * 1.8 + (lum - blur_s) * 1.2

    gx = np.zeros_like(rel)
    gy = np.zeros_like(rel)
    gx[:, 1:-1] = (rel[:, 2:] - rel[:, :-2]) * 6.5
    gy[1:-1, :] = (rel[2:, :] - rel[:-2, :]) * 6.5
    n = np.stack([-gx, gy, np.ones_like(gx)], axis=-1)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-6)
    Image.fromarray(np.clip((n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(nrm_out)

    # Frankot-Chellappa integration -> crisp relief depth pass
    H, W = gx.shape
    wx = np.fft.fftfreq(W)[None, :] * 2.0 * np.pi
    wy = np.fft.fftfreq(H)[:, None] * 2.0 * np.pi
    denom = wx * wx + wy * wy
    denom[0, 0] = 1.0
    Z = (-1j * wx * np.fft.fft2(gx) - 1j * wy * np.fft.fft2(gy)) / denom
    Z[0, 0] = 0.0
    z = np.real(np.fft.ifft2(Z))
    lo, hi = np.percentile(z, 3), np.percentile(z, 97)
    zn = np.clip((z - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    Image.fromarray(plasma_map(zn)).save(dep_out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--proposals-dir", required=True)
    ap.add_argument("--max-guides", type=int, default=5)
    args = ap.parse_args()

    views_dir = Path(args.views_dir)
    props_dir = Path(args.proposals_dir)
    prop_path = props_dir / "proposals.json"
    prop_json = json.loads(prop_path.read_text())
    views_json = json.loads((views_dir / "views.json").read_text())
    picked = (prop_json.get("proposals") or [])[: args.max_guides]

    font_h = get_font(15)
    font_s = get_font(12)
    cell = 240
    strips = []

    for p in picked:
        pid = p["id"]
        v = views_json["views"][p["best_view_idx"]]
        u0, v0, u1, v1 = p["uv_box"]
        pad = 0.05
        cu0, cv0 = max(0.0, u0 - pad), max(0.0, v0 - pad)
        cu1, cv1 = min(1.0, u1 + pad), min(1.0, v1 + pad)
        side = max(0.22, cu1 - cu0, cv1 - cv0)
        cx, cy = 0.5 * (cu0 + cu1), 0.5 * (cv0 + cv1)
        cu0 = max(0.0, min(1.0 - side, cx - side * 0.5))
        cv0 = max(0.0, min(1.0 - side, cy - side * 0.5))
        cu1, cv1 = min(1.0, cu0 + side), min(1.0, cv0 + side)

        rgb_p = props_dir / f"{pid}_crop_rgb.png"
        clay_p = props_dir / f"{pid}_crop_clay.png"
        nrm_p = props_dir / f"{pid}_guide_normal.png"
        dep_p = props_dir / f"{pid}_guide_depth.png"

        for src, dst in ((views_dir / v["painted"], rgb_p), (views_dir / v["clay"], clay_p)):
            im = Image.open(src).convert("RGB")
            W, H = im.size
            cr = im.crop((int(cu0 * W), int(cv0 * H), max(int(cu0 * W) + 32, int(cu1 * W)), max(int(cv0 * H) + 32, int(cv1 * H))))
            cr.resize((768, 768), Image.Resampling.LANCZOS).save(dst)

        compute_crop_normal_and_depth(rgb_p, nrm_p, dep_p)
        p["guideRgb"] = rgb_p.name
        p["guideClay"] = clay_p.name
        p["guideNormal"] = nrm_p.name
        p["guideDepth"] = dep_p.name
        p["guideStrip"] = f"{pid}_sculpt_guide.png"

        strip = Image.new("RGB", (cell * 4 + 18, cell + 50), (14, 15, 19))
        dr = ImageDraw.Draw(strip)
        is_t2 = p["tier"] == "TIER_2_STRUCTURAL_ORNAMENT"
        col = (34, 211, 238) if is_t2 else (251, 191, 36)
        dr.text((8, 6), f"{pid} · {p['zone']} · {'TIER 2 (3D/SDS)' if is_t2 else 'TIER 1 (0x8007)'} · Δθ={p['mean_residual_deg']}° · z-up={p['center_zup']}", fill=col, font=font_h)
        for k, (lbl, pth) in enumerate([("1. Gen-k Clay", clay_p), ("2. Seedream 5.5", rgb_p), ("3. Depth Pass", dep_p), ("4. Normal Pass", nrm_p)]):
            ox = k * (cell + 6)
            im = Image.open(pth).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            strip.paste(im, (ox, 46))
            dr.text((ox + 6, 28), lbl, fill=(195, 202, 212), font=font_s)
        strip.save(props_dir / p["guideStrip"])
        strips.append(strip)

    if strips:
        sw = strips[0].size[0]
        sh = sum(im.size[1] + 8 for im in strips) + 38
        master = Image.new("RGB", (sw + 16, sh), (10, 11, 14))
        md = ImageDraw.Draw(master)
        md.text((12, 10), "ZOOMED ELEMENT SCULPTING GUIDES · Clay | Seedream 5.5 | Photometric Depth Pass | Normal Pass", fill=(242, 244, 248), font=font_h)
        y = 38
        for im in strips:
            master.paste(im, (8, y))
            y += im.size[1] + 8
        master.save(props_dir / "element_guides_sheet.png")
        prop_json.setdefault("sheets", {})["elementGuides"] = "element_guides_sheet.png"

    prop_path.write_text(json.dumps(prop_json, indent=2))
    print(json.dumps({"ok": True, "guides": len(picked), "costUsd": 0.0}))


if __name__ == "__main__":
    main()

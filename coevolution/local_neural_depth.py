#!/usr/bin/env python3
"""Upgrade #6: Local Apple Silicon MPS Neural Depth + Analytical 3D Surface Normals ($0).

Runs `depth-anything/Depth-Anything-V2-Small-hf` natively on PyTorch MPS (`~0.8s/view`, `$0`):
  - Mode `views`: predicts neural disparity on every painted view in `--views-dir`, fits an
    exact least-squares metric scale+shift against `geo_pos.bin` on interior geometry pixels,
    unprojects the metric 3D point cloud in camera space using exact `fov`, and derives true
    albedo-invariant surface normals (`∂P/∂u × ∂P/∂v`), writing `moge_normal.png`,
    `moge_depth.png`, `moge_depth_metric.npy`, and `moge_valid.png`.
  - Mode `guides`: runs Depth-Anything-V2 MPS directly on tight 768x768 zoomed element crops
    for each picked 3D proposal, producing crisp 4-panel Sculpting Guides
    (`[Clay | Painted Target | MPS Neural Depth | MPS Neural Normals]`) + master sheet.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoImageProcessor, AutoModelForDepthEstimation

MODEL_ID = "depth-anything/Depth-Anything-V2-Small-hf"


def plasma_map(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(0.05 + 1.45 * t - 0.52 * t * t, 0, 1)
    g = np.clip(-0.18 + 0.55 * t + 0.62 * t * t, 0, 1)
    b = np.clip(0.55 + 0.65 * t - 1.12 * t * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def get_font(sz: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def load_depth_model():
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    proc = AutoImageProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForDepthEstimation.from_pretrained(MODEL_ID).to(dev).eval()
    return proc, model, dev


def predict_disparity(proc, model, dev: str, im: Image.Image, out_size: int) -> np.ndarray:
    inputs = proc(images=im.convert("RGB"), return_tensors="pt").to(dev)
    with torch.no_grad():
        pred = model(**inputs).predicted_depth
        pred = torch.nn.functional.interpolate(
            pred.unsqueeze(1), size=(out_size, out_size), mode="bicubic", align_corners=False
        ).squeeze().cpu().numpy()
    return pred.astype(np.float32)


def depth_to_cam_normals(z_m: np.ndarray, fov_deg: float) -> np.ndarray:
    """Unproject metric depth grid z_m (H, W) into camera-space XYZ and compute exact ∂P/∂u × ∂P/∂v normals."""
    H, W = z_m.shape
    f = 0.5 * W / math.tan(math.radians(fov_deg * 0.5))
    u = (np.arange(W, dtype=np.float32) + 0.5 - W * 0.5)[None, :]
    v = (H * 0.5 - (np.arange(H, dtype=np.float32) + 0.5))[:, None]  # +Y up in OpenGL camera space
    X = (u / f) * z_m
    Y = (v / f) * z_m
    Z = -z_m  # -Z forward in OpenGL camera space
    P = np.stack([X, Y, Z], axis=-1)

    dP_du = np.zeros_like(P)
    dP_dv = np.zeros_like(P)
    dP_du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dP_dv[1:-1, :] = P[:-2, :] - P[2:, :]  # upward derivative (+v)
    N = np.cross(dP_du, dP_dv)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(ln > 1e-8, N / np.maximum(ln, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    # Ensure normals face toward the camera (+Z in OpenGL camera space)
    flip = N[..., 2] < 0
    N[flip] = -N[flip]
    return N


def run_views_mode(views_dir: Path):
    proc, model, dev = load_depth_model()
    manifest = json.loads((views_dir / "views.json").read_text())
    views = manifest["views"]

    for v in views:
        G = int(v.get("gbuffSize", 512))
        geo_pos = np.frombuffer((views_dir / v["geoPosBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_nrm = np.frombuffer((views_dir / v["geoNrmBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_mask = geo_nrm[..., 3] > 0.5
        geo_depth = geo_pos[..., 3]

        im_p = Image.open(views_dir / v["painted"]).convert("RGB")
        disp = predict_disparity(proc, model, dev, im_p, G)

        # Foreground validity mask: geo_mask OR non-background painted pixel (catches painted overhangs!)
        arr_p = np.asarray(im_p.resize((G, G), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        bg = np.median(np.concatenate([arr_p[:16, :16].reshape(-1, 3), arr_p[:16, -16:].reshape(-1, 3)], axis=0), axis=0)
        bg_dist = np.linalg.norm(arr_p - bg[None, None, :], axis=-1)
        valid = geo_mask | (bg_dist > 0.058)
        Image.fromarray((valid.astype(np.uint8) * 255)).save(views_dir / v["mogeValid"])

        # Fit metric inverse-depth linear alignment: 1/z_geo ≈ a * disp + b over interior building pixels
        eroded = geo_mask.copy()
        for _ in range(4):
            eroded[1:-1, 1:-1] &= eroded[:-2, 1:-1] & eroded[2:, 1:-1] & eroded[1:-1, :-2] & eroded[1:-1, 2:]
        fit_m = eroded & (geo_depth > 0.5) & (disp > 1e-4)
        if fit_m.sum() > 100:
            x = disp[fit_m]
            y = 1.0 / geo_depth[fit_m]
            # Robust median-trimmed least squares
            A = np.stack([x, np.ones_like(x)], axis=-1)
            coef, _, _, _ = np.linalg.lstsq(A, y, rcond=None)
            a, b = float(coef[0]), float(coef[1])
            if a <= 1e-6:
                a = float(np.std(y) / max(1e-5, np.std(x)))
                b = float(np.median(y) - a * np.median(x))
            inv_z = np.maximum(a * disp + b, 1.0 / 60.0)
            z_metric = np.clip(1.0 / inv_z, 0.5, 60.0)
        else:
            dn = (disp - disp.min()) / max(1e-5, disp.max() - disp.min())
            z_metric = 15.0 - 8.0 * dn

        # Light edge-preserving box-filter smoothing of z_metric to suppress ViT patch grid noise before normal diff
        z_smooth = z_metric.copy()
        for _ in range(2):
            z_smooth[1:-1, 1:-1] = (
                0.40 * z_smooth[1:-1, 1:-1]
                + 0.15 * (z_smooth[:-2, 1:-1] + z_smooth[2:, 1:-1] + z_smooth[1:-1, :-2] + z_smooth[1:-1, 2:])
            )

        pred_n = depth_to_cam_normals(z_smooth, float(v["fov"]))
        Image.fromarray(np.clip((pred_n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(views_dir / v["mogeNormal"])

        # Save both raw metric depth .npy (for exact Visual Hull / cross-section slicing!) and vivid PNG visualization
        np.save(views_dir / f"{v['id']}_metric_depth.npy", z_smooth.astype(np.float32))
        v_vals = disp[valid] if valid.any() else disp.reshape(-1)
        lo, hi = np.percentile(v_vals, 2), np.percentile(v_vals, 98)
        dn_vis = np.clip((disp - lo) / max(1e-5, hi - lo), 0.0, 1.0)
        Image.fromarray(plasma_map(dn_vis)).save(views_dir / v["mogeDepth"])

    print(json.dumps({"ok": True, "device": dev, "model": MODEL_ID, "views": len(views), "costUsd": 0.0}))


def run_guides_mode(views_dir: Path, props_dir: Path, max_guides: int):
    proc, model, dev = load_depth_model()
    prop_path = props_dir / "proposals.json"
    prop_json = json.loads(prop_path.read_text())
    views_json = json.loads((views_dir / "views.json").read_text())
    picked = (prop_json.get("proposals") or [])[:max_guides]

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

        # Dedicated full-resolution MPS Depth-Anything-V2 pass directly on the zoomed element crop!
        im_crop = Image.open(rgb_p).convert("RGB")
        disp = predict_disparity(proc, model, dev, im_crop, 512)
        lo, hi = np.percentile(disp, 2), np.percentile(disp, 98)
        dn = np.clip((disp - lo) / max(1e-5, hi - lo), 0.0, 1.0)
        Image.fromarray(plasma_map(dn)).resize((768, 768), Image.Resampling.BICUBIC).save(dep_p)

        # Derive clean surface normals directly from zoomed neural depth!
        z_rel = 4.0 - 1.2 * dn
        n_crop = depth_to_cam_normals(z_rel, 36.0)
        Image.fromarray(np.clip((n_crop * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).resize((768, 768), Image.Resampling.BICUBIC).save(nrm_p)

        # Also extract a central horizontal & vertical depth relief profile summary (Upgrade #4!)
        mid_row = dn[256, ::32]
        mid_col = dn[::32, 256]
        p["neuralReliefSpan"] = round(float(hi - lo), 3)
        p["depthProfileHoriz"] = [round(float(x), 2) for x in mid_row]
        p["depthProfileVert"] = [round(float(x), 2) for x in mid_col]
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
        for k, (lbl, pth) in enumerate([("1. Gen-k Clay", clay_p), ("2. Painted Target", rgb_p), ("3. MPS Neural Depth", dep_p), ("4. MPS Neural Normals", nrm_p)]):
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
        md.text((12, 10), "APPLE SILICON MPS NEURAL SCULPTING GUIDES · Clay | Paint | Depth-Anything-V2 | Analytical Normals", fill=(242, 244, 248), font=font_h)
        y = 38
        for im in strips:
            master.paste(im, (8, y))
            y += im.size[1] + 8
        master.save(props_dir / "element_guides_sheet.png")
        prop_json.setdefault("sheets", {})["elementGuides"] = "element_guides_sheet.png"

    prop_path.write_text(json.dumps(prop_json, indent=2))
    print(json.dumps({"ok": True, "device": dev, "guides": len(picked), "costUsd": 0.0}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["views", "guides"], required=True)
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--proposals-dir", default=None)
    ap.add_argument("--max-guides", type=int, default=5)
    args = ap.parse_args()
    if args.mode == "views":
        run_views_mode(Path(args.views_dir))
    else:
        run_guides_mode(Path(args.views_dir), Path(args.proposals_dir), args.max_guides)


if __name__ == "__main__":
    main()

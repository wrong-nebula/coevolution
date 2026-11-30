#!/usr/bin/env python3
"""Step 3A: Lift `sky_view.png` to Metric 3D Depth + Gaussian-Splat-Compatible `.ply` Scaffold.

Runs `apple/DepthPro2-S` (24M lightweight variant) on Apple Silicon MPS in `bfloat16`
capped at 768px with `torch.mps.empty_cache()` to keep unified memory low (<700 MB peak).

Outputs:
  - public/village-aerial/sky_depth_metric.npy  (768x768 float32 metric depth)
  - public/village-aerial/sky_depth.png         (plasma visualization)
  - public/village-aerial/sky_normals.png       (analytical 3D camera-space normals)
  - public/village-aerial/sky_splat.ply         (3DGS + Three.js PLYLoader compatible Y-up splat cloud)
  - public/village-aerial/sky_depth_meta.json   (camera/ground plane fit & scaffold stats)
"""
from __future__ import annotations

import json
import math
import struct
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from depth_pro_2 import DepthPro2, load_rgb
from depth_pro_2.model import to_normalized_tensor

ROOT = Path(__file__).resolve().parent.parent.parent
PUB = ROOT / "public/village-aerial"
SKY_IMG = PUB / "sky_view.png"
MODEL_ID = "apple/DepthPro2-S"


def plasma_map(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(0.05 + 1.45 * t - 0.52 * t * t, 0, 1)
    g = np.clip(-0.18 + 0.55 * t + 0.62 * t * t, 0, 1)
    b = np.clip(0.55 + 0.65 * t - 1.12 * t * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def depth_to_cam_normals(z_m: np.ndarray, f_px: float) -> tuple[np.ndarray, np.ndarray]:
    H, W = z_m.shape
    u = (np.arange(W, dtype=np.float32) + 0.5 - W * 0.5)[None, :]
    v = (H * 0.5 - (np.arange(H, dtype=np.float32) + 0.5))[:, None]
    X = (u / f_px) * z_m
    Y = (v / f_px) * z_m
    Z = -z_m
    P = np.stack([X, Y, Z], axis=-1)

    dP_du = np.zeros_like(P)
    dP_dv = np.zeros_like(P)
    dP_du[:, 1:-1] = P[:, 2:] - P[:, :-2]
    dP_dv[1:-1, :] = P[:-2, :] - P[2:, :]
    N = np.cross(dP_du, dP_dv)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(ln > 1e-8, N / np.maximum(ln, 1e-8), np.array([0.0, 0.0, 1.0], dtype=np.float32))
    flip = N[..., 2] < 0
    N[flip] = -N[flip]
    return P, N


def fit_ground_plane_ransac(pts: np.ndarray, nrm: np.ndarray, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """Fit dominant horizontal plaza/floor plane in camera space via RANSAC."""
    # Candidate ground points have upward-ish camera normal (Y > 0.35)
    cand_mask = nrm[:, 1] > 0.35
    cand = pts[cand_mask]
    if len(cand) < 500:
        cand = pts
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(cand), size=min(8000, len(cand)), replace=False)
    sub = cand[idx]

    best_inliers = -1
    best_n = np.array([0.0, 0.707, 0.707], dtype=np.float32)
    best_d = 0.0
    thresh = float(np.std(sub[:, 2]) * 0.035)
    thresh = max(0.015, min(thresh, 0.15))

    for _ in range(400):
        s = sub[rng.choice(len(sub), size=3, replace=False)]
        v1 = s[1] - s[0]
        v2 = s[2] - s[0]
        n = np.cross(v1, v2)
        ln = np.linalg.norm(n)
        if ln < 1e-6:
            continue
        n = n / ln
        if n[1] < 0:
            n = -n
        if n[1] < 0.35:
            continue
        d = -float(np.dot(n, s[0]))
        dist = np.abs(sub @ n + d)
        cnt = int((dist < thresh).sum())
        if cnt > best_inliers:
            best_inliers = cnt
            best_n = n
            best_d = d

    # Refine on inliers via SVD
    dist_all = np.abs(sub @ best_n + best_d)
    inl = sub[dist_all < thresh * 1.5]
    if len(inl) > 100:
        c = inl.mean(axis=0)
        _, _, vt = np.linalg.svd(inl - c, full_matrices=False)
        n = vt[-1]
        if n[1] < 0:
            n = -n
        best_n = n / np.linalg.norm(n)
        best_d = -float(np.dot(best_n, c))
    else:
        c = np.median(sub, axis=0)
    return best_n.astype(np.float32), np.array([best_d], dtype=np.float32)


def write_3dgs_ply(out_path: Path, pos: np.ndarray, nrm: np.ndarray, rgb_u8: np.ndarray, scale_val: float):
    """Write binary little-endian PLY compatible with BOTH Three.js PLYLoader AND 3DGS viewers."""
    N = len(pos)
    SH_C0 = 0.28209479177387814
    f_dc = ((rgb_u8.astype(np.float32) / 255.0) - 0.5) / SH_C0
    log_s = math.log(max(1e-4, scale_val))
    op_logit = 2.2  # sigmoid(2.2) ~= 0.90

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {N}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property float f_dc_0\n"
        "property float f_dc_1\n"
        "property float f_dc_2\n"
        "property float opacity\n"
        "property float scale_0\n"
        "property float scale_1\n"
        "property float scale_2\n"
        "property float rot_0\n"
        "property float rot_1\n"
        "property float rot_2\n"
        "property float rot_3\n"
        "end_header\n"
    ).encode("ascii")

    dtype = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ("f_dc_0", "<f4"), ("f_dc_1", "<f4"), ("f_dc_2", "<f4"),
        ("opacity", "<f4"),
        ("scale_0", "<f4"), ("scale_1", "<f4"), ("scale_2", "<f4"),
        ("rot_0", "<f4"), ("rot_1", "<f4"), ("rot_2", "<f4"), ("rot_3", "<f4"),
    ])
    arr = np.empty(N, dtype=dtype)
    arr["x"] = pos[:, 0]
    arr["y"] = pos[:, 1]
    arr["z"] = pos[:, 2]
    arr["nx"] = nrm[:, 0]
    arr["ny"] = nrm[:, 1]
    arr["nz"] = nrm[:, 2]
    arr["red"] = rgb_u8[:, 0]
    arr["green"] = rgb_u8[:, 1]
    arr["blue"] = rgb_u8[:, 2]
    arr["f_dc_0"] = f_dc[:, 0]
    arr["f_dc_1"] = f_dc[:, 1]
    arr["f_dc_2"] = f_dc[:, 2]
    arr["opacity"] = op_logit
    arr["scale_0"] = log_s
    arr["scale_1"] = log_s
    arr["scale_2"] = log_s * 1.15
    arr["rot_0"] = 1.0
    arr["rot_1"] = 0.0
    arr["rot_2"] = 0.0
    arr["rot_3"] = 0.0

    with open(out_path, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())


def main():
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    prec = torch.bfloat16 if dev.type == "mps" else torch.float32
    print(f"Loading {MODEL_ID} on {dev} ({prec})...")
    model = DepthPro2.from_pretrained(MODEL_ID, precision=prec).to(dev).eval()

    img, _ = load_rgb(str(SKY_IMG))
    H0, W0 = img.shape[:2]
    MAX_SIDE = 768
    scale_img = MAX_SIDE / max(W0, H0)
    W = max(16, int(round(W0 * scale_img)))
    H = max(16, int(round(H0 * scale_img)))
    img_rs = np.asarray(Image.fromarray(img).resize((W, H), Image.Resampling.LANCZOS))
    # Aerial drone photograph (~38 deg vertical FOV)
    fov_deg = 38.0
    f_px = 0.5 * H / math.tan(math.radians(fov_deg * 0.5))

    with torch.no_grad():
        pred = model.infer(to_normalized_tensor(img_rs, device=dev), f_px=f_px)
    depth = pred["depth"].float().cpu().numpy()
    pred_f = float(pred.get("focallength_px", f_px)) if isinstance(pred, dict) and "focallength_px" in pred else f_px
    del pred
    if dev.type == "mps":
        torch.mps.empty_cache()

    depth = np.where(np.isfinite(depth), depth, np.nanmedian(depth)).astype(np.float32)
    np.save(PUB / "sky_depth_metric.npy", depth)

    # Full-bleed landscape: clip only far-horizon depth (> 92nd percentile), NO studio flood-fill!
    d_clip = float(np.percentile(depth, 92.0))
    fg_mask = depth <= d_clip
    Image.fromarray((fg_mask.astype(np.uint8) * 255)).save(PUB / "sky_fg_mask.png")

    # Depth visualization (plasma, brighter/warmer = closer to camera)
    fg_vals = depth[fg_mask]
    d_lo, d_hi = float(np.percentile(fg_vals, 2)), float(np.percentile(fg_vals, 98))
    dn = np.clip((d_hi - depth) / max(1e-4, d_hi - d_lo), 0.0, 1.0)
    dn_vis = np.where(fg_mask, dn, 0.04)
    Image.fromarray(plasma_map(dn_vis)).save(PUB / "sky_depth.png")

    # Analytical normals & unprojected 3D camera-space points
    P_cam, N_cam = depth_to_cam_normals(depth, f_px)
    Image.fromarray(np.clip((N_cam * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(PUB / "sky_normals.png")

    # Subsample foreground every 2px for crisp full-landscape 3DGS PLY
    stride = 2
    sub_mask = fg_mask[::stride, ::stride]
    pts_c = P_cam[::stride, ::stride][sub_mask]
    nrm_c = N_cam[::stride, ::stride][sub_mask]
    rgb_c = img_rs[::stride, ::stride][sub_mask]

    # Fit dominant ground slope via RANSAC so world +Y points straight up from the hillside
    up_cam, d_plane = fit_ground_plane_ransac(pts_c, nrm_c)
    cam_right_hint = np.array([1.0, 0.0, 0.0], dtype=np.float32)
    # In OpenGL cam space (+X right, +Y up, -Z into scene): cross(right, up) points toward camera (+Z world = South)
    fwd_raw = np.cross(cam_right_hint, up_cam)
    fwd_raw /= max(1e-6, np.linalg.norm(fwd_raw))
    right_raw = np.cross(up_cam, fwd_raw)
    right_raw /= max(1e-6, np.linalg.norm(right_raw))
    R = np.stack([right_raw, up_cam, fwd_raw], axis=0)  # rows are world X (East), Y (Up), Z (South)

    pts_w = (pts_c @ R.T)
    nrm_w = (nrm_c @ R.T)
    nrm_w /= np.maximum(1e-6, np.linalg.norm(nrm_w, axis=-1, keepdims=True))

    # Center XZ on median and normalize village landscape span to ~46.0 meters
    cx = float(np.median(pts_w[:, 0]))
    cz = float(np.median(pts_w[:, 2]))
    pts_w[:, 0] -= cx
    pts_w[:, 2] -= cz

    span_x = float(np.percentile(pts_w[:, 0], 95) - np.percentile(pts_w[:, 0], 5))
    span_z = float(np.percentile(pts_w[:, 2], 95) - np.percentile(pts_w[:, 2], 5))
    span = max(span_x, span_z, 1e-4)
    scale_to_m = 46.0 / span
    pts_w *= scale_to_m

    # Shift Y so central village road sits near y = 0.0
    y_ground = float(np.percentile(pts_w[:, 1], 25))
    pts_w[:, 1] -= y_ground

    # Clip extreme edge depth-bleed flyers
    keep = (np.abs(pts_w[:, 0]) < 28.0) & (np.abs(pts_w[:, 2]) < 26.0) & (pts_w[:, 1] > -5.0) & (pts_w[:, 1] < 18.0)
    pts_w = pts_w[keep].astype(np.float32)
    nrm_w = nrm_w[keep].astype(np.float32)
    rgb_c = rgb_c[keep].astype(np.uint8)

    splat_scale = (46.0 / (W / stride)) * 0.90
    ply_path = PUB / "sky_splat.ply"
    write_3dgs_ply(ply_path, pts_w, nrm_w, rgb_c, splat_scale)

    pitch_est = math.degrees(math.acos(float(np.clip(up_cam[1], -1.0, 1.0))))
    meta = {
        "model": MODEL_ID,
        "device": str(dev),
        "inputSize": [W0, H0],
        "depthSize": [W, H],
        "fovDeg": fov_deg,
        "estimatedPitchDeg": round(pitch_est, 1),
        "foregroundPixels": int(fg_mask.sum()),
        "splatPoints": int(len(pts_w)),
        "plyBytes": ply_path.stat().st_size,
        "worldBoundsMin": [round(float(v), 2) for v in pts_w.min(axis=0)],
        "worldBoundsMax": [round(float(v), 2) for v in pts_w.max(axis=0)],
        "depthRangeMetricRaw": [round(d_lo, 3), round(d_hi, 3)],
        "scaleToWorldMeters": round(scale_to_m, 4),
    }
    (PUB / "sky_depth_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({"ok": True, **meta}, indent=2))


if __name__ == "__main__":
    main()

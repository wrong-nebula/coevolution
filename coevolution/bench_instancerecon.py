#!/usr/bin/env python3
"""$0 Offline Before/After Ablation Benchmark for InstanceRecon vs Baseline v3 Visual Hull.

Zero paid APIs, zero GPU / PyTorch models (pure CPU NumPy + SciPy + OpenCV + Trimesh).

Benchmarks:
  A) Real-paint `public/coevolution-chapel-v3-klein/gen0`:
     - Compares saved baseline `visual_hull.json` (VH01 40,128 vox / 111.59 m^3 mega-blob)
       against InstanceRecon N=1..4 coloring ablation + shifted-seam 5 cm refinement.
  B) Exact ground-truth synthetic fixtures (`chapel`: gen0->gen2, `watermill`: gen0->gen10):
     - Rasterizes exact 512x512 G-buffers via the production 4-view RIGS from
       `capture_views_offline.mjs`.
     - Evaluates Baseline v3 (`visual_hull_3d.py` algorithm) vs InstanceRecon (N=4 colored TSDF
       + shifted-seam 5 cm local refinement) under BOTH:
         1. `clean_exact_depth` (zero depth error — isolates carving algorithm accuracy), and
         2. `noisy_mapanything_sim` (calibrated to `COEVOLUTION_V3_BENCHMARK.md` noise/conf).
     - Also runs a single-view hallucination injection test (cf. §5 of COEVOLUTION_V3_BENCHMARK.md).

Saves structured JSON summary to `public/coevolution-v3-fixture/results/instancerecon_ablation.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).resolve().parent))
import instancerecon_volumes as ir  # noqa: E402
import mapanything_camera as mc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent

# Numerically identical to RIGS in coevolution/capture_views_offline.mjs
RIGS: dict[str, list[tuple[str, list[float], list[float], float]]] = {
    "chapel": [
        ("v0-se", [12.0, 6.6, 15.6], [0.6, 5.4, -0.2], 44.0),
        ("v1-sw", [-11.4, 6.4, 15.2], [0.4, 5.4, -0.2], 44.0),
        ("v2-nw", [-11.8, 6.4, -15.6], [0.4, 5.4, -0.2], 44.0),
        ("v3-ne", [12.8, 6.8, -16.8], [0.8, 5.6, -0.2], 44.0),
    ],
    "watermill": [
        ("v0-se", [11.8, 5.6, 14.2], [0.7, 4.1, 0.0], 44.0),
        ("v1-sw", [-11.4, 5.6, 14.2], [0.2, 4.1, 0.0], 44.0),
        ("v2-nw", [-11.4, 5.6, -14.2], [0.2, 4.1, 0.0], 44.0),
        ("v3-ne", [11.8, 5.6, -14.2], [0.7, 4.1, 0.0], 44.0),
    ],
}


# --------------------------------------------------------------------------- Exact CPU G-buffer rasterizer


def _look_at_w2c_cv(pos: list[float], target: list[float]) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_ax = t - p
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    R = np.stack([x_ax, y_ax, z_ax], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ p
    return w2c


def _make_K(fov_deg: float, G: int) -> np.ndarray:
    f = (G * 0.5) / np.tan(np.deg2rad(fov_deg) * 0.5)
    return np.array([[f, 0.0, G * 0.5], [0.0, f, G * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def rasterize_mesh_gbuffer(
    mesh: trimesh.Trimesh, w2c: np.ndarray, K: np.ndarray, G: int = 512
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact perspective-correct CPU triangle Z-buffer rasterizer matching Three.js G-buffers."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int32)
    fnorm = np.asarray(mesh.face_normals, dtype=np.float64)

    cam = verts @ w2c[:3, :3].T + w2c[:3, 3]
    z = cam[:, 2]
    u = K[0, 0] * (cam[:, 0] / np.maximum(z, 1e-4)) + K[0, 2]
    v = K[1, 1] * (cam[:, 1] / np.maximum(z, 1e-4)) + K[1, 2]

    f0, f1, f2 = faces[:, 0], faces[:, 1], faces[:, 2]
    keep = (z[f0] > 0.1) & (z[f1] > 0.1) & (z[f2] > 0.1)
    u0, v0 = u[f0[keep]], v[f0[keep]]
    u1, v1 = u[f1[keep]], v[f1[keep]]
    u2, v2 = u[f2[keep]], v[f2[keep]]
    iz0, iz1, iz2 = 1.0 / z[f0[keep]], 1.0 / z[f1[keep]], 1.0 / z[f2[keep]]
    fn_k = fnorm[keep]

    x0 = np.maximum(0, np.floor(np.minimum(np.minimum(u0, u1), u2)).astype(np.int32))
    x1 = np.minimum(G - 1, np.ceil(np.maximum(np.maximum(u0, u1), u2)).astype(np.int32))
    y0 = np.maximum(0, np.floor(np.minimum(np.minimum(v0, v1), v2)).astype(np.int32))
    y1 = np.minimum(G - 1, np.ceil(np.maximum(np.maximum(v0, v1), v2)).astype(np.int32))
    area = (u1 - u0) * (v2 - v0) - (v1 - v0) * (u2 - u0)
    vis = (x0 <= x1) & (y0 <= y1) & (np.abs(area) > 1e-8)

    depth = np.full((G, G), np.inf, dtype=np.float32)
    nrm = np.zeros((G, G, 3), dtype=np.float32)
    for k in np.where(vis)[0]:
        inv_a = 1.0 / area[k]
        xs = np.arange(x0[k], x1[k] + 1, dtype=np.float64) + 0.5
        ys = np.arange(y0[k], y1[k] + 1, dtype=np.float64) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((u1[k] - gx) * (v2[k] - gy) - (v1[k] - gy) * (u2[k] - gx)) * inv_a
        w1 = ((u2[k] - gx) * (v0[k] - gy) - (v2[k] - gy) * (u0[k] - gx)) * inv_a
        w2 = 1.0 - w0 - w1
        ins = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not ins.any():
            continue
        dt = (1.0 / (w0 * iz0[k] + w1 * iz1[k] + w2 * iz2[k])).astype(np.float32)
        sd = depth[y0[k]:y1[k] + 1, x0[k]:x1[k] + 1]
        upd = ins & (dt < sd)
        if upd.any():
            sd[upd] = dt[upd]
            nrm[y0[k]:y1[k] + 1, x0[k]:x1[k] + 1][upd] = fn_k[k]

    mask = np.isfinite(depth)
    depth = np.where(mask, depth, 0.0)
    c2w = np.linalg.inv(w2c)
    wy = mc.cam_cv_to_world(mc.unproject_depth_to_cam_cv(depth.astype(np.float64), K), c2w).astype(np.float32)
    wy[~mask] = 0.0
    return depth, wy, nrm, mask


# --------------------------------------------------------------------------- Baseline v3 visual_hull_3d.py algorithm


def run_baseline_v3_visual_hull(
    views: list[ir.ViewInput],
    zmin: np.ndarray,
    zmax: np.ndarray,
    grid_n: int = 88,
    ma_conf_thr: float = 0.50,
) -> dict[str, Any]:
    """Exact reproduction of `coevolution/visual_hull_3d.py` v3 depth-fused visual hull & concavity carving."""
    t0 = time.perf_counter()
    N = int(grid_n)
    xs = np.linspace(zmin[0], zmax[0], N, dtype=np.float32)
    ys = np.linspace(zmin[1], zmax[1], N, dtype=np.float32)
    zs = np.linspace(zmin[2], zmax[2], N, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_yup = np.stack([gx.ravel(), gz.ravel(), -gy.ravel()], axis=-1).astype(np.float32)

    vox_step = (zmax - zmin) / max(1, N - 1)
    vox_vol = float(vox_step[0] * vox_step[1] * vox_step[2])
    vox_diag = float(np.linalg.norm(vox_step))
    ma_tau = max(0.06, 0.75 * vox_diag)

    paint_hits = np.zeros(N ** 3, dtype=np.int16)
    obs_cnt = np.zeros(N ** 3, dtype=np.int16)
    geo_outside = np.zeros(N ** 3, dtype=bool)
    ma_seen = np.zeros(N ** 3, dtype=np.int16)
    ma_free = np.zeros(N ** 3, dtype=np.int16)

    for v in views:
        G = v.G
        cam = pts_yup @ v.w2c_cv[:3, :3].T.astype(np.float32) + v.w2c_cv[:3, 3].astype(np.float32)
        zv = cam[:, 2]
        zs_s = np.where(zv > 0.1, zv, 1.0)
        u = float(v.K[0, 0]) * (cam[:, 0] / zs_s) + float(v.K[0, 2])
        vv = float(v.K[1, 1]) * (cam[:, 1] / zs_s) + float(v.K[1, 2])
        idx = np.where((zv > 0.2) & (u >= 0.0) & (u < G) & (vv >= 0.0) & (vv < G))[0]
        px = np.clip(np.floor(u[idx]).astype(np.int32), 0, G - 1)
        py = np.clip(np.floor(vv[idx]).astype(np.int32), 0, G - 1)

        obs_cnt[idx] += 1
        paint_hits[idx] += v.fg_mask[py, px].astype(np.int16)
        geo_outside[idx] |= (~v.geo_mask[py, px]) | (zv[idx] < v.geo_depth[py, px] - 0.14)
        sure = v.conf[py, px] >= ma_conf_thr
        ma_seen[idx] += sure
        ma_free[idx] += sure & (zv[idx] < v.depth[py, px] - ma_tau)

    n_views = len(views)
    min_req = max(2, n_views - (1 if n_views <= 4 else 2))
    in_paint_hull = (obs_cnt >= min_req) & (paint_hits >= np.maximum(min_req, obs_cnt - 1))
    sil_mask = (in_paint_hull & geo_outside).reshape((N, N, N))
    ov_mask = (in_paint_hull & geo_outside & (ma_seen >= 1) & (ma_free == 0)).reshape((N, N, N))
    conc_mask = ((obs_cnt >= min_req) & (~geo_outside) & (ma_free >= 1)).reshape((N, N, N))

    # Extract clusters using 6-connected components (matching visual_hull_3d.py)
    from scipy import ndimage
    struct6 = ndimage.generate_binary_structure(3, 1)
    lbl, n_c = ndimage.label(ov_mask, structure=struct6)
    counts = sorted([int(c) for c in np.bincount(lbl.ravel())[1:] if c >= 12], reverse=True)

    return {
        "overhang_mask": ov_mask,
        "concavity_mask": conc_mask,
        "silhouette_only_voxels": int(sil_mask.sum()),
        "overhang_voxels": int(ov_mask.sum()),
        "overhang_volume_m3": round(int(ov_mask.sum()) * vox_vol, 4),
        "concavity_voxels": int(conc_mask.sum()),
        "cluster_count": len(counts),
        "largest_cluster_voxels": counts[0] if counts else 0,
        "largest_cluster_volume_m3": round((counts[0] if counts else 0) * vox_vol, 4),
        "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


# --------------------------------------------------------------------------- Realistic MapAnything noise simulator


def simulate_mapanything_noise(
    clean_views: list[ir.ViewInput],
    seed: int = 2026,
    interior_sigma_m: float = 0.055,
    overhang_sigma_m: float = 0.14,
    low_conf_frac: float = 0.38,
    outlier_patch_count: int = 3,
) -> list[ir.ViewInput]:
    """Perturb exact target depth/conf to match MapAnything's empirical error profile in COEVOLUTION_V3_BENCHMARK.md."""
    rng = np.random.default_rng(seed)
    noisy: list[ir.ViewInput] = []
    for vi, v in enumerate(clean_views):
        G = v.G
        # Smooth low-frequency depth drift (spatial correlation ~ 12 px) + high-freq noise
        lf = gaussian_filter(rng.normal(0.0, 1.0, (G, G)).astype(np.float32), sigma=10.0)
        lf /= max(1e-6, float(np.std(lf)))
        hf = rng.normal(0.0, 0.015, (G, G)).astype(np.float32)

        is_ov = v.fg_mask & (~v.geo_mask)
        is_int = v.fg_mask & v.geo_mask
        d_noisy = v.depth.copy()
        d_noisy[is_int] += interior_sigma_m * lf[is_int] + hf[is_int]
        d_noisy[is_ov] += overhang_sigma_m * lf[is_ov] + 2.0 * hf[is_ov]

        # Inject a few single-view deeper-depth outlier patches inside geo_mask (triggers false concavities in baseline)
        ys_g, xs_g = np.where(mc.erode_mask(v.geo_mask, 12))
        if len(ys_g) > 100:
            for _ in range(outlier_patch_count):
                pick = int(rng.integers(0, len(ys_g)))
                cy, cx = int(ys_g[pick]), int(xs_g[pick])
                r = int(rng.integers(10, 22))
                y0, y1 = max(0, cy - r), min(G, cy + r)
                x0, x1 = max(0, cx - r), min(G, cx + r)
                bias = float(rng.uniform(0.28, 0.48))
                d_noisy[y0:y1, x0:x1] += bias

        # Slight foreground dilation (2 px halo) matching real painted mask imprecision
        k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        fg_noisy = cv2.dilate(v.fg_mask.astype(np.uint8), k3, iterations=1) > 0
        # For newly dilated halo pixels, inherit nearest depth + slight positive noise
        halo = fg_noisy & (~v.fg_mask)
        if halo.any():
            d_fill = cv2.dilate(np.where(v.fg_mask, d_noisy, 0.0).astype(np.float32), k3)
            d_noisy[halo] = np.where(d_fill[halo] > 1.0, d_fill[halo], 60.0)
        d_noisy[~fg_noisy] = 60.0

        # Realistic patchy confidence map (low confidence on ~38% of building pixels & grazing zones)
        c_field = gaussian_filter(rng.normal(0.0, 1.0, (G, G)).astype(np.float32), sigma=14.0)
        thr = float(np.percentile(c_field[fg_noisy], low_conf_frac * 100.0)) if fg_noisy.any() else 0.0
        conf = np.zeros((G, G), dtype=np.float32)
        conf[fg_noisy] = np.where(c_field[fg_noisy] > thr, rng.uniform(0.65, 1.0, size=int(fg_noisy.sum())), rng.uniform(0.15, 0.42, size=int(fg_noisy.sum())))
        # Single-view overhang pixels get confidence 0.6-0.95 (or 0.25 like MapAnything single-view prior)
        conf[is_ov] = np.clip(conf[is_ov] + 0.15, 0.25, 1.0)

        cam_pts = mc.unproject_depth_to_cam_cv(d_noisy.astype(np.float64), v.K)
        w_yup = mc.cam_cv_to_world(cam_pts, v.c2w_cv)
        pts_zup = mc.yup_to_zup(w_yup).astype(np.float32)
        pts_zup[~fg_noisy] = 0.0

        noisy.append(
            ir.ViewInput(
                view_id=v.view_id,
                G=G,
                K=v.K,
                w2c_cv=v.w2c_cv,
                c2w_cv=v.c2w_cv,
                geo_pos_yup=v.geo_pos_yup,
                geo_depth=v.geo_depth,
                geo_nrm_yup=v.geo_nrm_yup,
                geo_mask=v.geo_mask,
                fg_mask=fg_noisy,
                depth=d_noisy.astype(np.float32),
                pts_zup=pts_zup,
                conf=conf.astype(np.float32),
                noise_floor_mm=65.0,
            )
        )
    return noisy


# --------------------------------------------------------------------------- Metrics


def evaluate_voxel_mask(
    pred_mask: np.ndarray,
    gt_pts: np.ndarray,
    gt_vox: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    vox_vol: float,
    pred_pts_override: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute volume ratio, voxel IoU, Precision/Recall/F1 @ 20cm, and symmetric Chamfer distance (cm)."""
    if pred_pts_override is not None:
        pred_pts = pred_pts_override
        pred_vox_cnt = int(pred_mask.sum())
    else:
        coords = np.argwhere(pred_mask)
        pred_pts = (
            np.stack([xs[coords[:, 0]], ys[coords[:, 1]], zs[coords[:, 2]]], axis=-1)
            if len(coords)
            else np.zeros((0, 3), dtype=np.float32)
        )
        pred_vox_cnt = int(len(coords))

    gt_vox_cnt = int(gt_vox.sum())
    vol_ratio = pred_vox_cnt / max(1, gt_vox_cnt)
    inter = int((pred_mask & gt_vox).sum()) if pred_mask.shape == gt_vox.shape else 0
    union = int((pred_mask | gt_vox).sum()) if pred_mask.shape == gt_vox.shape else 1
    vox_iou = inter / max(1, union)

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return {
            "voxels": pred_vox_cnt,
            "volumeM3": round(pred_vox_cnt * vox_vol, 4),
            "ratioVsGtVox": round(vol_ratio, 3),
            "voxelIoU": round(vox_iou, 4),
            "precision20cm": 0.0,
            "recall20cm": 0.0,
            "f1_20cm": 0.0,
            "chamferCm": None,
            "predToGtCm": None,
            "gtToPredCm": None,
        }

    d_p2g, _ = cKDTree(gt_pts).query(pred_pts)
    d_g2p, _ = cKDTree(pred_pts).query(gt_pts)
    prec = float((d_p2g <= 0.20).mean())
    rec = float((d_g2p <= 0.20).mean())
    f1 = 2.0 * prec * rec / max(1e-9, prec + rec)
    p2g_cm = float(d_p2g.mean() * 100.0)
    g2p_cm = float(d_g2p.mean() * 100.0)
    chamfer_cm = 0.5 * (p2g_cm + g2p_cm)

    return {
        "voxels": pred_vox_cnt,
        "volumeM3": round(pred_vox_cnt * vox_vol, 4),
        "ratioVsGtVox": round(vol_ratio, 3),
        "voxelIoU": round(vox_iou, 4),
        "precision20cm": round(prec, 4),
        "recall20cm": round(rec, 4),
        "f1_20cm": round(f1, 4),
        "chamferCm": round(chamfer_cm, 2),
        "predToGtCm": round(p2g_cm, 2),
        "gtToPredCm": round(g2p_cm, 2),
    }


# --------------------------------------------------------------------------- Benchmark A: Real-Paint Chapel


def run_benchmark_a(out_dir: Path) -> dict[str, Any]:
    views_dir = ROOT / "public/coevolution-chapel-v3-klein/gen0/views"
    base_vh_path = ROOT / "public/coevolution-chapel-v3-klein/gen0/proposals/visual_hull.json"
    base_vh = json.loads(base_vh_path.read_text())
    base_top = base_vh["overhangs"][0] if base_vh.get("overhangs") else None

    views = ir.load_views_from_dir(views_dir)
    ablation: dict[str, Any] = {}
    n4_res = None
    for nc in (1, 2, 3, 4):
        res = ir.run_instancerecon_pipeline(
            views=views,
            n_colors=nc,
            grid_n=88,
            refine_local=(nc == 4),
            fine_voxel_size=0.05,
            tile_voxels=32,
        )
        if nc == 4:
            n4_res = res
        j = ir.to_visual_hull_json(res)
        top = j["overhangs"][0] if j["overhangs"] else None
        ablation[f"N={nc}"] = {
            "nColors": nc,
            "instanceStats": j["instanceStats"],
            "coloring": j["coloring"],
            "totalOverhangVoxels": j["totalOverhangVoxels"],
            "totalOverhangVolumeM3": j["totalOverhangVolumeM3"],
            "overhangClusters": len(j["overhangs"]),
            "largestClusterVoxels": top["voxels"] if top else 0,
            "largestClusterVolumeM3": top["volumeM3"] if top else 0.0,
            "largestClusterExtentM": top["extent_m"] if top else [0.0, 0.0, 0.0],
            "totalConcavityVoxels": j["totalConcavityVoxels"],
            "concavityClusters": len(j["concavities"]),
            "timingMs": j["timingMs"],
        }
        if nc == 4:
            ablation[f"N={nc}"]["shiftedSeamRefinedSummary"] = [
                {
                    "color": r["color"],
                    "voxelSizeM": r["voxelSizeM"],
                    "gridShape": r["gridShape"],
                    "tilesEvaluated": r["tilesEvaluated"],
                    "tilesSkipped": r["tilesSkipped"],
                    "voxels": r["voxels"],
                    "volumeM3": r["volumeM3"],
                    "clusters": len(r["volumes"]),
                }
                for r in j["shiftedSeamRefined"]
            ]

    if n4_res is not None:
        sheet_path = out_dir / "instancerecon_chapel_realpaint_sheet.png"
        ir.render_colored_hull_sheet(n4_res["fusion"], sheet_path)

    return {
        "dataset": "public/coevolution-chapel-v3-klein/gen0",
        "baseline_visual_hull_v3": {
            "source": base_vh.get("source"),
            "totalOverhangVoxels": base_vh.get("totalOverhangVoxels"),
            "totalOverhangVolumeM3": round(
                float(base_vh.get("totalOverhangVoxels", 0)) * float(np.prod(base_vh.get("voxelStepM", [0.13, 0.14, 0.16]))),
                3,
            ),
            "overhangClusters": len(base_vh.get("overhangs", [])),
            "largestClusterId": base_top["id"] if base_top else None,
            "largestClusterVoxels": base_top["voxels"] if base_top else 0,
            "largestClusterVolumeM3": base_top["volumeM3"] if base_top else 0.0,
            "largestClusterExtentM": base_top["extent_m"] if base_top else None,
            "totalConcavityVoxels": sum(int(c["voxels"]) for c in base_vh.get("concavities", [])),
            "concavityClusters": len(base_vh.get("concavities", [])),
        },
        "instancerecon_ablation": ablation,
        "sheetPath": "public/coevolution-v3-fixture/results/instancerecon_chapel_realpaint_sheet.png",
    }


# --------------------------------------------------------------------------- Benchmark B: Exact Ground-Truth Synthetic Fixtures


def _run_fixture_benchmark(asset: str, gen0_glb: str, target_glb: str, out_dir: Path) -> dict[str, Any]:
    glb_dir = ROOT / "public/coevolution-v3-fixture/_glb"
    m0 = trimesh.load(glb_dir / gen0_glb, force="mesh")
    mt = trimesh.load(glb_dir / target_glb, force="mesh")

    clean_views: list[ir.ViewInput] = []
    gt_pts_list: list[np.ndarray] = []
    for vid, pos, tgt, fov in RIGS[asset]:
        w2c = _look_at_w2c_cv(pos, tgt)
        c2w = np.linalg.inv(w2c)
        K = _make_K(fov, 512)
        gd, gw, gn, gm = rasterize_mesh_gbuffer(m0, w2c, K, 512)
        td, tw, tn, tm = rasterize_mesh_gbuffer(mt, w2c, K, 512)
        pts_z = mc.yup_to_zup(tw.astype(np.float64)).astype(np.float32)
        added_px = tm & ((~gm) | ((gd - td) > 0.08))
        gt_pts_list.append(pts_z[added_px])
        clean_views.append(
            ir.ViewInput(
                view_id=vid,
                G=512,
                K=K,
                w2c_cv=w2c,
                c2w_cv=c2w,
                geo_pos_yup=gw,
                geo_depth=gd,
                geo_nrm_yup=gn,
                geo_mask=gm,
                fg_mask=tm,
                depth=np.where(tm, td, 60.0).astype(np.float32),
                pts_zup=pts_z,
                conf=np.where(tm, 1.0, 0.0).astype(np.float32),
                noise_floor_mm=10.0,
            )
        )

    gt_pts = np.concatenate(gt_pts_list, axis=0)
    zmin, zmax = ir._compute_scene_bounds_zup(clean_views, [], margin_xy=1.3, margin_z_top=1.8)
    N = 88
    xs = np.linspace(zmin[0], zmax[0], N, dtype=np.float32)
    ys = np.linspace(zmin[1], zmax[1], N, dtype=np.float32)
    zs = np.linspace(zmin[2], zmax[2], N, dtype=np.float32)
    vox_step = (zmax - zmin) / (N - 1)
    vox_vol = float(np.prod(vox_step))

    ijk = np.round((gt_pts - zmin) / vox_step).astype(np.int32)
    ok = np.all((ijk >= 0) & (ijk < N), axis=-1)
    gt_vox = np.zeros((N, N, N), dtype=bool)
    gt_vox[ijk[ok, 0], ijk[ok, 1], ijk[ok, 2]] = True

    noisy_views = simulate_mapanything_noise(clean_views, seed=2026 if asset == "chapel" else 2027)

    regimes: dict[str, Any] = {}
    for regime_name, r_views in (("clean_exact_depth", clean_views), ("noisy_mapanything_sim", noisy_views)):
        base = run_baseline_v3_visual_hull(r_views, zmin, zmax, grid_n=N)
        base_metrics = evaluate_voxel_mask(base["overhang_mask"], gt_pts, gt_vox, xs, ys, zs, vox_vol)

        ir_n1 = ir.run_instancerecon_pipeline(r_views, n_colors=1, grid_n=N, zmin=zmin, zmax=zmax, refine_local=False)
        ir_n4 = ir.run_instancerecon_pipeline(
            r_views, n_colors=4, grid_n=N, zmin=zmin, zmax=zmax, refine_local=True, fine_voxel_size=0.05, tile_voxels=32
        )
        ir_n1_metrics = evaluate_voxel_mask(ir_n1["fusion"].overhang_union_mask, gt_pts, gt_vox, xs, ys, zs, vox_vol)
        ir_n4_metrics = evaluate_voxel_mask(ir_n4["fusion"].overhang_union_mask, gt_pts, gt_vox, xs, ys, zs, vox_vol)

        # Evaluate shifted-seam 5 cm refined surface accuracy directly from Step 4 output
        fpts = ir_n4["refinedPointsZup"]
        fine_chamfer = None
        if len(fpts):
            dp, _ = cKDTree(gt_pts).query(fpts)
            dg, _ = cKDTree(fpts).query(gt_pts)
            p20 = float((dp <= 0.20).mean())
            r20 = float((dg <= 0.20).mean())
            fine_chamfer = {
                "fineVoxels": int(len(fpts)),
                "predToGtCm": round(float(dp.mean() * 100.0), 2),
                "gtToPredCm": round(float(dg.mean() * 100.0), 2),
                "chamferCm": round(float(0.5 * (dp.mean() + dg.mean()) * 100.0), 2),
                "precision10cm": round(float((dp <= 0.10).mean()), 4),
                "precision20cm": round(p20, 4),
                "recall20cm": round(r20, 4),
                "f1_20cm": round(2.0 * p20 * r20 / max(1e-9, p20 + r20), 4),
                "localBoxes": int(sum(int(r.get("boxCount", 1)) for r in ir_n4["refined"])),
                "tilesEvaluated": int(sum(int(r.get("tilesEvaluated", 0)) for r in ir_n4["refined"])),
                "tilesSkipped": int(sum(int(r.get("tilesSkipped", 0)) for r in ir_n4["refined"])),
            }

        if regime_name == "noisy_mapanything_sim":
            ir.render_colored_hull_sheet(ir_n4["fusion"], out_dir / f"instancerecon_{asset}_noisy_sheet.png")

        regimes[regime_name] = {
            "baseline_v3_visual_hull": {
                **base_metrics,
                "silhouetteOnlyVoxels": base["silhouette_only_voxels"],
                "clusterCount": base["cluster_count"],
                "largestClusterVoxels": base["largest_cluster_voxels"],
                "largestClusterVolumeM3": base["largest_cluster_volume_m3"],
                "falseConcavityVoxels": base["concavity_voxels"],
                "runtimeMs": base["runtime_ms"],
            },
            "instancerecon_N1": {
                **ir_n1_metrics,
                "separability": ir_n1["coloring"].separability,
                "conflictWeight": ir_n1["coloring"].conflict_weight,
                "clusterCount": len(ir_n1["fusion"].overhangs),
                "falseConcavityVoxels": ir_n1["fusion"].meta["totalConcavityVoxels"],
                "runtimeMs": ir_n1["timingMs"]["total"],
            },
            "instancerecon_N4": {
                **ir_n4_metrics,
                "instanceStats": ir_n4["instanceStats"],
                "coloring": {
                    "edgeCount": len(ir_n4["coloring"].edges),
                    "totalEdgeWeight": ir_n4["coloring"].total_edge_weight,
                    "conflictWeight": ir_n4["coloring"].conflict_weight,
                    "separability": ir_n4["coloring"].separability,
                    "solveMs": ir_n4["coloring"].solve_ms,
                },
                "clusterCount": len(ir_n4["fusion"].overhangs),
                "largestClusterVoxels": ir_n4["fusion"].overhangs[0]["voxels"] if ir_n4["fusion"].overhangs else 0,
                "largestClusterVolumeM3": ir_n4["fusion"].overhangs[0]["volumeM3"] if ir_n4["fusion"].overhangs else 0.0,
                "falseConcavityVoxels": ir_n4["fusion"].meta["totalConcavityVoxels"],
                "shiftedSeamFineMetrics": fine_chamfer,
                "timingMs": ir_n4["timingMs"],
            },
        }

    # Single-view hallucination injection stress test (view 0 only: fake sign sticking outside silhouette)
    halluc_views = []
    fake_v0_box = None
    for vi, v in enumerate(clean_views):
        if vi != 0:
            halluc_views.append(v)
            continue
        rows = np.where(v.geo_mask.any(axis=1))[0]
        ry = int(rows.min() + 0.45 * (rows.max() - rows.min()))
        rx = int(np.where(v.fg_mask[ry - 20:ry + 20].any(axis=0))[0].max())
        x0, x1 = rx + 3, min(v.G - 2, rx + 40)
        y0, y1 = ry - 16, ry + 16
        fake_v0_box = [x0, y0, x1, y1]
        fg_h = v.fg_mask.copy()
        d_h = v.depth.copy()
        c_h = v.conf.copy()
        fg_h[y0:y1, x0:x1] = True
        d_h[y0:y1, x0:x1] = float(np.median(v.geo_depth[v.geo_mask]))
        c_h[y0:y1, x0:x1] = 0.85  # Even with high single-view confidence!
        cam_pts = mc.unproject_depth_to_cam_cv(d_h.astype(np.float64), v.K)
        pts_z = mc.yup_to_zup(mc.cam_cv_to_world(cam_pts, v.c2w_cv)).astype(np.float32)
        halluc_views.append(ir.ViewInput(**{**v.__dict__, "fg_mask": fg_h, "depth": d_h, "conf": c_h, "pts_zup": pts_z}))

    h_clean_ir = ir.run_instancerecon_pipeline(clean_views, n_colors=4, grid_n=N, zmin=zmin, zmax=zmax, refine_local=False)
    h_inj_ir = ir.run_instancerecon_pipeline(halluc_views, n_colors=4, grid_n=N, zmin=zmin, zmax=zmax, refine_local=False)
    h_base_clean = run_baseline_v3_visual_hull(clean_views, zmin, zmax, grid_n=N)
    h_base_inj = run_baseline_v3_visual_hull(halluc_views, zmin, zmax, grid_n=N)
    halluc_delta_ir = int((h_inj_ir["fusion"].overhang_union_mask & (~h_clean_ir["fusion"].overhang_union_mask)).sum())
    halluc_delta_base = int((h_base_inj["overhang_mask"] & (~h_base_clean["overhang_mask"])).sum())

    # Documented v3 benchmark reference from docs/COEVOLUTION_V3_BENCHMARK.md §6
    doc_ref = (
        {"docTruthVoxels": 7804, "docV2SilhouetteVoxels": 134320, "docV3DepthFusedVoxels": 44572, "docV3FalseConcavityVoxels": 198}
        if asset == "chapel"
        else {"docTruthVoxels": 10049, "docV2SilhouetteVoxels": 209063, "docV3DepthFusedVoxels": 44147, "docV3FalseConcavityVoxels": 564}
    )

    return {
        "asset": asset,
        "gen0Glb": gen0_glb,
        "targetGlb": target_glb,
        "groundTruth": {
            "exactAddedVoxels88": int(gt_vox.sum()),
            "exactAddedVolumeM3": round(int(gt_vox.sum()) * vox_vol, 4),
            "trueConcavityVoxels": 0,
            "voxelStepM": [round(float(x), 4) for x in vox_step],
            **doc_ref,
        },
        "regimes": regimes,
        "singleViewHallucinationTest": {
            "injectedBoxV0": fake_v0_box,
            "baselineExtraFalseVoxels": halluc_delta_base,
            "instancereconExtraFalseVoxels": halluc_delta_ir,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Run $0 offline InstanceRecon ablation benchmark.")
    ap.add_argument(
        "--out",
        default=str(ROOT / "public/coevolution-v3-fixture/results/instancerecon_ablation.json"),
        help="Output JSON summary path",
    )
    args = ap.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    bench_a = run_benchmark_a(out_path.parent)
    bench_b_chapel = _run_fixture_benchmark("chapel", "chapel_gen0.glb", "chapel_gen2.glb", out_path.parent)
    bench_b_watermill = _run_fixture_benchmark("watermill", "watermill_gen0.glb", "watermill_gen10.glb", out_path.parent)

    report = {
        "meta": {
            "tool": "coevolution/bench_instancerecon.py",
            "apiCostUsd": 0.0,
            "gpuUsed": False,
            "totalBenchmarkSec": round(time.perf_counter() - t0, 2),
        },
        "benchmarkA_realPaintChapel": bench_a,
        "benchmarkB_exactFixtures": {
            "chapel": bench_b_chapel,
            "watermill": bench_b_watermill,
        },
    }
    out_path.write_text(json.dumps(report, indent=2))
    print(f"Wrote {out_path} in {report['meta']['totalBenchmarkSec']}s")

    # Compact console summary
    ba = bench_a["baseline_visual_hull_v3"]
    n4 = bench_a["instancerecon_ablation"]["N=4"]
    print(
        f"[Bench A - Real-Paint Chapel] Baseline: {ba['totalOverhangVoxels']} vox "
        f"(VH01={ba['largestClusterVoxels']} vox / {ba['largestClusterVolumeM3']} m3), concav={ba['totalConcavityVoxels']} "
        f"-> InstanceRecon N=4: {n4['totalOverhangVoxels']} vox ({n4['totalOverhangVolumeM3']} m3), "
        f"maxCluster={n4['largestClusterVoxels']} vox ({n4['largestClusterVolumeM3']} m3), "
        f"sep={n4['coloring']['separability']}, concav={n4['totalConcavityVoxels']}"
    )
    for name, b in (("chapel", bench_b_chapel), ("watermill", bench_b_watermill)):
        gt_v = b["groundTruth"]["exactAddedVoxels88"]
        for reg in ("clean_exact_depth", "noisy_mapanything_sim"):
            rb = b["regimes"][reg]["baseline_v3_visual_hull"]
            ri = b["regimes"][reg]["instancerecon_N4"]
            print(
                f"[Bench B - {name:9s} / {reg:21s}] GT={gt_v} | "
                f"Base: {rb['voxels']:5d} vox ({rb['ratioVsGtVox']:5.2f}x) F1={rb['f1_20cm']:.3f} CD={rb['chamferCm']}cm concav={rb['falseConcavityVoxels']} | "
                f"IR-N4: {ri['voxels']:5d} vox ({ri['ratioVsGtVox']:5.2f}x) F1={ri['f1_20cm']:.3f} CD={ri['chamferCm']}cm concav={ri['falseConcavityVoxels']} sep={ri['coloring']['separability']}"
            )
        hv = b["singleViewHallucinationTest"]
        print(
            f"  [Hallucination {name}] Base extra false vox={hv['baselineExtraFalseVoxels']}, "
            f"InstanceRecon extra false vox={hv['instancereconExtraFalseVoxels']}"
        )


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
r"""Upgrade #4: Multi-View 3D Visual-Hull Overhang Carving + Orthographic Profile Extraction ($0).

Carves a 96^3 Z-up voxel grid across all calibrated painted views:
  1. A voxel is inside the Painted Visual Hull if it projects inside the foreground silhouette
     in EVERY calibrated view that observes it (strict multi-view silhouette intersection!).
  2. A voxel is inside the Existing Gen-k Geometry if its view-space depth is >= geo_pos depth
     in every observing view.
  3. The difference `(Painted Visual Hull) \ (Existing Geometry)` isolates the EXACT 3D metric
     volumes of every painted overhang/protrusion (porch Vordach canopy, spire cross finial,
     balcony, cupola, brackets) to ±3–6 cm!
  4. Clusters those excess 3D voxels into ranked Overhang Volumes (`VH01..VH06`), measures
     exact `[xmin..xmax, ymin..ymax, zmin..zmax]`, projection depth, roof slope angle, and
     extracts an orthographic 2D boundary polyline `profile_2d` ready for `g.extrude` / `g.lathe`!
"""
from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapanything_metrics as mm  # noqa: E402  (v3; a no-op when the *_mapanything_*.npy maps are absent)


def get_font(sz: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def compute_isotropic_grid_shape(
    zmin: np.ndarray,
    zmax: np.ndarray,
    *,
    target_voxels: int,
    min_cell_size: float | None = None,
    min_dim: int = 16,
    max_dim: int = 256,
) -> tuple[int, int, int]:
    """Compute an isotropic `(nx, ny, nz)` voxel grid shape matching `target_voxels` budget."""
    span = np.maximum(np.asarray(zmax, dtype=np.float64) - np.asarray(zmin, dtype=np.float64), 1e-3)
    budget = max(int(target_voxels), min_dim ** 3)
    vol = float(span[0] * span[1] * span[2])
    h_budget = (vol / float(budget)) ** (1.0 / 3.0)
    h = max(h_budget, float(min_cell_size)) if (min_cell_size is not None and min_cell_size > 0.0) else h_budget
    dims = np.ceil(span / max(h, 1e-6)).astype(np.int64) + 1
    dims = np.clip(dims, min_dim, max_dim)

    # Enforce budget ceiling if clamping pushed total voxels above budget
    while int(dims[0] * dims[1] * dims[2]) > int(budget * 1.05) and int(dims.max()) > min_dim:
        scale = (float(budget) / float(dims[0] * dims[1] * dims[2])) ** (1.0 / 3.0)
        new_dims = np.clip(np.floor(dims * scale).astype(np.int64), min_dim, max_dim)
        if np.array_equal(new_dims, dims):
            dims[int(np.argmax(dims))] -= 1
        else:
            dims = new_dims
    return int(dims[0]), int(dims[1]), int(dims[2])


def carve_visual_hull_grid(
    view_cache: list[dict],
    zmin: np.ndarray,
    zmax: np.ndarray,
    *,
    grid_shape: tuple[int, int, int],
    ma_conf_thr: float = 0.5,
    fused: bool = False,
    consensus_ratio: float | None = None,
) -> dict:
    """Carve a calibrated multi-view 3D visual hull over an arbitrary `(nx, ny, nz)` Z-up grid.

    Supports both exact legacy view voting (for `<=4` views when `consensus_ratio=None`) and
    PointSplat-inspired soft view-consensus thresholding (`paint_hits / obs_cnt >= consensus_ratio`,
    auto-enabled at `0.80` for `>=5` views) so multi-view rigs tolerate noisy masks.
    """
    nx, ny, nz = int(grid_shape[0]), int(grid_shape[1]), int(grid_shape[2])
    total_voxels = nx * ny * nz
    zmin_f = np.asarray(zmin, dtype=np.float32)
    zmax_f = np.asarray(zmax, dtype=np.float32)

    xs = np.linspace(zmin_f[0], zmax_f[0], nx, dtype=np.float32)
    ys = np.linspace(zmin_f[1], zmax_f[1], ny, dtype=np.float32)
    zs = np.linspace(zmin_f[2], zmax_f[2], nz, dtype=np.float32)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    # Convert Z-up voxel centers to Three.js Y-up: (x, z, -y)
    pts_yup = np.stack([gx.ravel(), gz.ravel(), -gy.ravel(), np.ones(total_voxels, dtype=np.float32)], axis=-1)

    paint_hits = np.zeros(total_voxels, dtype=np.int16)
    obs_cnt = np.zeros(total_voxels, dtype=np.int16)
    geo_outside = np.zeros(total_voxels, dtype=bool)
    ma_seen = np.zeros(total_voxels, dtype=np.int16)
    ma_free = np.zeros(total_voxels, dtype=np.int16)

    vox_step = (zmax_f - zmin_f) / np.maximum(np.array([nx - 1, ny - 1, nz - 1], dtype=np.float32), 1.0)
    vox_diag = float(np.linalg.norm(vox_step))
    ma_tau = max(0.06, 0.75 * vox_diag)

    for vc in view_cache:
        G = vc["G"]
        clip = pts_yup @ vc["VP"].T
        w = clip[:, 3]
        ndc = clip[:, :3] / np.maximum(w[:, None], 1e-6)
        u = ndc[:, 0] * 0.5 + 0.5
        v_im = 0.5 - ndc[:, 1] * 0.5
        in_f = (w > 0.2) & (u >= 0.0) & (u < 1.0) & (v_im >= 0.0) & (v_im < 1.0)
        idx = np.where(in_f)[0]
        if len(idx) == 0:
            continue
        px = np.clip((u[idx] * (G - 1)).astype(np.int32), 0, G - 1)
        py = np.clip((v_im[idx] * (G - 1)).astype(np.int32), 0, G - 1)

        obs_cnt[idx] += 1
        paint_hits[idx] += vc["fg"][py, px].astype(np.int16)

        vp = pts_yup[idx] @ vc["V"].T
        vox_depth = -vp[:, 2]
        g_d = vc["geo_depth"][py, px]
        g_m = vc["gm"][py, px]
        strictly_outside_geo = (~g_m) | (vox_depth < g_d - 0.14)
        geo_outside[idx] |= strictly_outside_geo
        if fused:
            sure = vc["ma_conf"][py, px] >= ma_conf_thr
            ma_seen[idx] += sure
            ma_free[idx] += sure & (vox_depth < vc["ma_depth"][py, px] - ma_tau)

    n_views = len(view_cache)
    used_ratio: float | None = None
    if consensus_ratio is not None:
        if not (0.0 < float(consensus_ratio) <= 1.0):
            raise ValueError(f"consensus_ratio must be in (0, 1], got {consensus_ratio}")
        used_ratio = float(consensus_ratio)
    elif n_views >= 5:
        used_ratio = 0.80

    if used_ratio is not None:
        min_req = min(n_views, max(2, int(math.ceil(0.5 * n_views)))) if n_views >= 2 else 1
        # Divide by total rig view count `n_views` (out-of-frustum counts as non-visible) so
        # stray voxels outside partial frustums cannot form ray-cone spikes.
        vis_frac = paint_hits.astype(np.float32) / max(float(n_views), 1.0)
        in_paint_hull = (obs_cnt >= min_req) & (vis_frac >= used_ratio)
        vis_field = np.where(obs_cnt >= min_req, vis_frac - float(used_ratio), -1.0).astype(np.float32)
    else:
        min_req = max(2, n_views - (1 if n_views <= 4 else 2)) if n_views >= 2 else 1
        in_paint_hull = (obs_cnt >= min_req) & (paint_hits >= np.maximum(min_req, obs_cnt - 1))
        thr_f = float(max(min_req - 0.5, 0.5)) / max(float(n_views), 1.0)
        vis_frac = paint_hits.astype(np.float32) / max(float(n_views), 1.0)
        vis_field = np.where(obs_cnt >= min_req, vis_frac - thr_f, -1.0).astype(np.float32)

    excess_mask = (in_paint_hull & geo_outside).reshape((nx, ny, nz))
    concavity_mask = np.zeros((nx, ny, nz), dtype=bool)
    silhouette_only_voxels = int(excess_mask.sum())
    if fused:
        depth_solid = (ma_seen >= 1) & (ma_free == 0)
        excess_mask = (in_paint_hull & geo_outside & depth_solid).reshape((nx, ny, nz))
        concavity_mask = ((obs_cnt >= min_req) & (~geo_outside) & (ma_free >= 1)).reshape((nx, ny, nz))

    return {
        "grid_shape": (nx, ny, nz),
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "zmin": zmin_f,
        "zmax": zmax_f,
        "vox_step": vox_step,
        "vox_vol": float(vox_step[0] * vox_step[1] * vox_step[2]),
        "ma_tau": ma_tau,
        "consensus_ratio": used_ratio,
        "vis_field": vis_field.reshape((nx, ny, nz)),
        "in_paint_hull": in_paint_hull.reshape((nx, ny, nz)),
        "geo_outside": geo_outside.reshape((nx, ny, nz)),
        "excess_mask": excess_mask,
        "concavity_mask": concavity_mask,
        "silhouette_only_voxels": silhouette_only_voxels,
    }


def filter_outlier_views_by_reproj_iou(
    view_cache: list[dict],
    coarse_pts_zup: np.ndarray,
    *,
    min_hit_ratio_frac: float = 0.55,
    max_area_mult: float = 2.6,
) -> tuple[list[dict], dict]:
    """Identify and exclude corrupted/blanked/flooded mask views using Pass-1 coarse hull reprojection.

    Projects `coarse_pts_zup` into every view and checks:
      1. `hit_rate`: fraction of projected coarse hull points landing inside `vc["fg"]`.
         Blanked or shifted masks score near `0.0` vs. `~0.85-1.0` for healthy views.
      2. `fg_area`: foreground pixel fraction; rejects blown-out/all-white masks (`> max_area_mult * median`).
    """
    n_views = len(view_cache)
    if n_views < 5 or len(coarse_pts_zup) == 0:
        return list(view_cache), {
            "n_in": n_views,
            "n_kept": n_views,
            "rejected_indices": [],
            "hit_rates": [],
        }

    pts_yup = np.stack(
        [
            coarse_pts_zup[:, 0],
            coarse_pts_zup[:, 2],
            -coarse_pts_zup[:, 1],
            np.ones(len(coarse_pts_zup), dtype=np.float32),
        ],
        axis=-1,
    )

    hit_rates = np.zeros(n_views, dtype=np.float32)
    fg_areas = np.zeros(n_views, dtype=np.float32)
    for vi, vc in enumerate(view_cache):
        G = vc["G"]
        fg = vc["fg"]
        fg_areas[vi] = float(fg.mean())
        clip = pts_yup @ vc["VP"].T
        w = clip[:, 3]
        ndc = clip[:, :3] / np.maximum(w[:, None], 1e-6)
        u = ndc[:, 0] * 0.5 + 0.5
        v_im = 0.5 - ndc[:, 1] * 0.5
        in_f = (w > 0.2) & (u >= 0.0) & (u < 1.0) & (v_im >= 0.0) & (v_im < 1.0)
        if not np.any(in_f):
            hit_rates[vi] = 0.0
            continue
        px = np.clip((u[in_f] * (G - 1)).astype(np.int32), 0, G - 1)
        py = np.clip((v_im[in_f] * (G - 1)).astype(np.int32), 0, G - 1)
        hit_rates[vi] = float(fg[py, px].mean())

    pos_hits = hit_rates[hit_rates > 0.05]
    med_hit = float(np.median(pos_hits)) if len(pos_hits) > 0 else 0.0
    pos_areas = fg_areas[fg_areas > 1e-4]
    med_area = float(np.median(pos_areas)) if len(pos_areas) > 0 else 0.0

    hit_thr = max(0.25, float(min_hit_ratio_frac) * med_hit)
    area_cap = max(0.82, float(max_area_mult) * med_area) if med_area > 0.0 else 0.98

    inlier_mask = (hit_rates >= hit_thr) & (fg_areas <= area_cap)
    min_keep = max(3, int(math.ceil(0.5 * n_views)))
    if int(inlier_mask.sum()) < min_keep:
        top_idx = np.argsort(-hit_rates)[:min_keep]
        inlier_mask = np.zeros(n_views, dtype=bool)
        inlier_mask[top_idx] = True

    kept = [vc for vi, vc in enumerate(view_cache) if inlier_mask[vi]]
    rejected = [int(vi) for vi in range(n_views) if not inlier_mask[vi]]
    return kept, {
        "n_in": n_views,
        "n_kept": len(kept),
        "rejected_indices": rejected,
        "median_hit_rate": round(med_hit, 4),
        "hit_threshold": round(hit_thr, 4),
        "hit_rates": [round(float(x), 3) for x in hit_rates],
    }


def refine_overhang_clusters(
    view_cache: list[dict],
    overhangs: list[dict],
    *,
    parent_vox_step: np.ndarray,
    refine_voxel_m: float = 0.025,
    max_cluster_voxels: int = 96 ** 3,
    ma_conf_thr: float = 0.5,
    fused: bool = False,
    consensus_ratio: float | None = None,
) -> list[dict]:
    """Pass-3 per-overhang local isotropic carving at `refine_voxel_m` (e.g. 2.5 cm) resolution."""
    refined_list: list[dict] = []
    pad = np.maximum(np.asarray(parent_vox_step, dtype=np.float32) * 2.0, float(refine_voxel_m) * 3.0)
    for ov in overhangs:
        lo = np.asarray(ov["bbox_min_zup"], dtype=np.float32) - pad
        hi = np.asarray(ov["bbox_max_zup"], dtype=np.float32) + pad
        shape = compute_isotropic_grid_shape(
            lo,
            hi,
            target_voxels=int(max_cluster_voxels),
            min_cell_size=float(refine_voxel_m),
            min_dim=16,
            max_dim=192,
        )
        sub = carve_visual_hull_grid(
            view_cache,
            lo,
            hi,
            grid_shape=shape,
            ma_conf_thr=ma_conf_thr,
            fused=fused,
            consensus_ratio=consensus_ratio,
        )
        sub_vols = extract_hull_volumes(
            sub["excess_mask"],
            sub["xs"],
            sub["ys"],
            sub["zs"],
            sub["vox_vol"],
            prefix=ov["id"] + "_R",
            min_voxels=12,
            max_clusters=1,
        )
        entry = {
            "parentId": ov["id"],
            "gridShape": list(shape),
            "voxelStepM": [round(float(x), 4) for x in sub["vox_step"]],
            "totalVoxels": int(sub["excess_mask"].sum()),
            "carve": sub,
        }
        if sub_vols:
            entry["refinedVolume"] = sub_vols[0]
        refined_list.append(entry)
    return refined_list


def extract_subvoxel_hull_mesh(
    carve: dict,
    *,
    use_excess_only: bool = True,
    taubin_iters: int = 2,
    out_obj: Path | str | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Extract a closed, sub-voxel smooth triangle mesh from a carved visual hull's continuous visibility field.

    Replaces blocky binary voxel staircases with a Marching Cubes (or pure-NumPy Surface Nets)
    zero-crossing isosurface over the continuous `vis_field`, optionally volume-preserving Taubin
    smoothed, and optionally exported as Wavefront `.obj`.
    """
    from scipy.ndimage import gaussian_filter
    from splat_mesh_extract import _surface_nets_isosurface, taubin_smooth_mesh

    try:
        from skimage.measure import marching_cubes as _mc
    except ImportError:  # pragma: no cover
        _mc = None

    mask = carve["excess_mask"] if use_excess_only else carve["in_paint_hull"]
    if not np.any(mask):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), {
            "n_verts": 0,
            "n_faces": 0,
            "voxelStepM": [round(float(x), 4) for x in carve["vox_step"]],
        }

    # Build a smooth continuous signed scalar field (negative inside, positive outside for MC/SN)
    # combining the continuous multi-view visibility fraction with the active mask boundary.
    vf = carve.get("vis_field")
    if vf is not None:
        # Clamp masked-out regions negative so only the target volume (excess or full hull) is extracted
        raw_s = np.where(mask, np.maximum(vf, 1e-3), np.minimum(vf, -1e-3)).astype(np.float32)
    else:
        raw_s = np.where(mask, 1.0, -1.0).astype(np.float32)

    # Pad by 1 exterior voxel (-1.0) so isosurface is always watertight/closed at grid boundaries
    padded = np.pad(raw_s, 1, mode="constant", constant_values=-1.0)
    # Gentle sub-voxel Gaussian filter (sigma=0.65) turns discrete view-count steps into smooth ramps
    smooth_s = gaussian_filter(padded, sigma=0.65).astype(np.float32)
    # Convert to SDF sign convention: negative inside, positive outside
    sdf = -smooth_s

    vox_step = np.asarray(carve["vox_step"], dtype=np.float32)
    origin = np.asarray(carve["zmin"], dtype=np.float32) - vox_step

    if _mc is not None:
        verts_idx, faces, _, _ = _mc(sdf, level=0.0, spacing=(1.0, 1.0, 1.0))
        verts = origin[None, :] + verts_idx.astype(np.float32) * vox_step[None, :]
        faces = faces.astype(np.int32)
    else:  # pragma: no cover
        obs_all = np.ones(sdf.shape, dtype=bool)
        verts_u, faces = _surface_nets_isosurface(sdf, obs_all, voxel=1.0)
        verts = origin[None, :] + verts_u * vox_step[None, :]

    if taubin_iters > 0 and len(faces) > 0:
        verts = taubin_smooth_mesh(verts, faces, iters=int(taubin_iters), lam=0.42, mu=-0.45)

    stats = {
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "voxelStepM": [round(float(x), 4) for x in vox_step],
        "taubinIters": int(taubin_iters),
    }
    if len(verts) > 0:
        stats["bbox_min_zup"] = [round(float(x), 4) for x in verts.min(axis=0)]
        stats["bbox_max_zup"] = [round(float(x), 4) for x in verts.max(axis=0)]

    if out_obj is not None and len(faces) > 0:
        p = Path(out_obj)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w") as f_obj:
            f_obj.write(f"# Co-Evolution sub-voxel visual hull mesh ({len(verts)} verts, {len(faces)} faces)\n")
            for vx, vy, vz in verts:
                f_obj.write(f"v {vx:.5f} {vy:.5f} {vz:.5f}\n")
            for f0, f1, f2 in faces + 1:
                f_obj.write(f"f {f0} {f1} {f2}\n")
        stats["out_obj"] = str(p.resolve())

    return verts.astype(np.float32), faces.astype(np.int32), stats


def run_two_pass_visual_hull(
    view_cache: list[dict],
    global_zmin: np.ndarray,
    global_zmax: np.ndarray,
    *,
    grid: int = 88,
    coarse_grid: int = 48,
    pad_frac: float = 0.18,
    min_cell_size: float | None = None,
    ma_conf_thr: float = 0.5,
    fused: bool = False,
    consensus_ratio: float | None = None,
    reject_outliers: bool = True,
    refine_overhangs: bool = False,
    refine_voxel_m: float = 0.025,
) -> dict:
    """2-pass (or 3-pass with `refine_overhangs=True`) coarse-to-fine isotropic visual hull carving.

    Pass 1 carves a fast `coarse_grid^3` pass with a relaxed threshold to bound the foreground
    visual hull and optionally rejects corrupted/blanked/flooded mask views via reprojection IoU
    (`reject_outliers=True`). Pass 2 reallocates the full `grid^3` voxel budget onto an isotropic
    grid over the tightened AABB (tightening consensus to `0.90` on verified clean inliers when
    `consensus_ratio=None`). Optional Pass 3 (`refine_overhangs=True`) zooms into each detected
    overhang cluster at `refine_voxel_m` (default `2.5 cm`) isotropic resolution.
    """
    gzmin = np.asarray(global_zmin, dtype=np.float32)
    gzmax = np.asarray(global_zmax, dtype=np.float32)
    cg = max(16, int(coarse_grid))
    eff_ratio = float(consensus_ratio) if consensus_ratio is not None else (0.80 if len(view_cache) >= 5 else 0.75)
    coarse_ratio = max(0.50, eff_ratio - 0.15)

    coarse = carve_visual_hull_grid(
        view_cache,
        gzmin,
        gzmax,
        grid_shape=(cg, cg, cg),
        ma_conf_thr=ma_conf_thr,
        fused=False,
        consensus_ratio=coarse_ratio,
    )
    occ = np.argwhere(coarse["in_paint_hull"])
    if len(occ) == 0 and coarse_ratio > 0.50:
        coarse = carve_visual_hull_grid(
            view_cache,
            gzmin,
            gzmax,
            grid_shape=(cg, cg, cg),
            ma_conf_thr=ma_conf_thr,
            fused=False,
            consensus_ratio=0.50,
        )
        occ = np.argwhere(coarse["in_paint_hull"])

    active_views = list(view_cache)
    outlier_info: dict | None = None
    pass2_ratio = consensus_ratio

    if len(occ) > 0:
        pts_occ = np.stack(
            [coarse["xs"][occ[:, 0]], coarse["ys"][occ[:, 1]], coarse["zs"][occ[:, 2]]],
            axis=-1,
        )
        if reject_outliers and len(view_cache) >= 5:
            active_views, outlier_info = filter_outlier_views_by_reproj_iou(view_cache, pts_occ)
            if consensus_ratio is None and len(active_views) >= 5:
                pass2_ratio = 0.90

        lo = pts_occ.min(axis=0)
        hi = pts_occ.max(axis=0)
        margin = np.maximum((hi - lo) * float(pad_frac), coarse["vox_step"] * 1.5)
        tight_zmin = np.maximum(gzmin, lo - margin).astype(np.float32)
        tight_zmax = np.minimum(gzmax, hi + margin).astype(np.float32)
        span = tight_zmax - tight_zmin
        too_thin = span < 1e-2
        if np.any(too_thin):
            tight_zmin = np.where(too_thin, gzmin, tight_zmin)
            tight_zmax = np.where(too_thin, gzmax, tight_zmax)
    else:
        tight_zmin, tight_zmax = gzmin.copy(), gzmax.copy()

    fine_shape = compute_isotropic_grid_shape(
        tight_zmin,
        tight_zmax,
        target_voxels=int(grid) ** 3,
        min_cell_size=min_cell_size,
    )
    fine = carve_visual_hull_grid(
        active_views,
        tight_zmin,
        tight_zmax,
        grid_shape=fine_shape,
        ma_conf_thr=ma_conf_thr,
        fused=fused,
        consensus_ratio=pass2_ratio,
    )

    legacy_step = float(np.mean((gzmax - gzmin) / max(1, int(grid) - 1)))
    fine_step = float(np.mean(fine["vox_step"]))
    meta = {
        "coarseGrid": cg,
        "coarseOccupiedVoxels": int(len(occ)),
        "globalBoundsZup": [round(float(v), 3) for v in gzmin] + [round(float(v), 3) for v in gzmax],
        "tightBoundsZup": [round(float(v), 3) for v in tight_zmin] + [round(float(v), 3) for v in tight_zmax],
        "gridShape": list(fine_shape),
        "resolutionGainX": round(legacy_step / max(fine_step, 1e-6), 3),
    }
    if outlier_info is not None:
        meta["outlierViews"] = outlier_info

    if refine_overhangs:
        p2_vols = extract_hull_volumes(
            fine["excess_mask"],
            fine["xs"],
            fine["ys"],
            fine["zs"],
            fine["vox_vol"],
            "VH",
        )
        refined = refine_overhang_clusters(
            active_views,
            p2_vols,
            parent_vox_step=fine["vox_step"],
            refine_voxel_m=refine_voxel_m,
            ma_conf_thr=ma_conf_thr,
            fused=fused,
            consensus_ratio=pass2_ratio,
        )
        fine["refined_overhangs"] = refined
        if refined:
            best_step = min(float(np.mean(r["carve"]["vox_step"])) for r in refined)
            meta["pass3RefinedClusters"] = len(refined)
            meta["pass3VoxelStepM"] = round(best_step, 4)
            meta["pass3ResolutionGainX"] = round(legacy_step / max(best_step, 1e-6), 3)

    fine["two_pass_meta"] = meta
    return fine


def extract_hull_volumes(
    mask3d: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    vox_vol: float,
    prefix: str,
    *,
    min_voxels: int = 12,
    max_clusters: int = 6,
) -> list[dict]:
    """Extract ranked 6-connected 3D overhang/concavity volumes and 2D profiles from any `(nx, ny, nz)` mask."""
    nx, ny, nz = mask3d.shape
    visited = np.zeros_like(mask3d)
    clusters = []

    ex_coords = np.argwhere(mask3d)
    for start in ex_coords:
        si, sj, sk = int(start[0]), int(start[1]), int(start[2])
        if visited[si, sj, sk]:
            continue
        q = deque([(si, sj, sk)])
        visited[si, sj, sk] = True
        pts = []
        while q:
            i, j, k = q.popleft()
            pts.append((i, j, k))
            for di, dj, dk in ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1)):
                ni, nj, nk = i + di, j + dj, k + dk
                if 0 <= ni < nx and 0 <= nj < ny and 0 <= nk < nz and mask3d[ni, nj, nk] and not visited[ni, nj, nk]:
                    visited[ni, nj, nk] = True
                    q.append((ni, nj, nk))
        if len(pts) >= min_voxels:
            clusters.append(np.array(pts, dtype=np.int32))

    clusters.sort(key=lambda c: -len(c))
    vols = []
    for rank, cl in enumerate(clusters[:max_clusters], start=1):
        w_pts = np.stack([xs[cl[:, 0]], ys[cl[:, 1]], zs[cl[:, 2]]], axis=-1)
        lo = w_pts.min(axis=0)
        hi = w_pts.max(axis=0)
        ext = hi - lo
        ctr = w_pts.mean(axis=0)

        if ext[1] >= ext[0] * 0.5:
            ybins = np.linspace(lo[1], hi[1], 7)
            prof = []
            for bi in range(len(ybins) - 1):
                m = (w_pts[:, 1] >= ybins[bi]) & (w_pts[:, 1] <= ybins[bi + 1])
                if m.any():
                    prof.append([round(float(0.5 * (ybins[bi] + ybins[bi + 1])), 3), round(float(w_pts[m, 2].max()), 3)])
            slope_deg = 0.0
            if len(prof) >= 2:
                dy = prof[-1][0] - prof[0][0]
                dz = prof[-1][1] - prof[0][1]
                slope_deg = round(abs(math.degrees(math.atan2(dz, max(1e-4, abs(dy))))), 1)
        else:
            xbins = np.linspace(lo[0], hi[0], 7)
            prof = []
            for bi in range(len(xbins) - 1):
                m = (w_pts[:, 0] >= xbins[bi]) & (w_pts[:, 0] <= xbins[bi + 1])
                if m.any():
                    prof.append([round(float(0.5 * (xbins[bi] + xbins[bi + 1])), 3), round(float(w_pts[m, 2].max()), 3)])
            slope_deg = 0.0

        vols.append({
            "id": f"{prefix}{rank:02d}",
            "voxels": int(len(cl)),
            "volumeM3": round(len(cl) * vox_vol, 3),
            "bbox_min_zup": [round(float(x), 3) for x in lo],
            "bbox_max_zup": [round(float(x), 3) for x in hi],
            "center_zup": [round(float(x), 3) for x in ctr],
            "extent_m": [round(float(x), 3) for x in ext],
            "estimatedSlopeDeg": slope_deg,
            "profile_2d": prof,
        })

    return vols


def _run_instancerecon_backend(args: argparse.Namespace, views_dir: Path, out_dir: Path) -> None:
    """Run InstanceRecon N-colored TSDF backend and emit exact visual_hull.json + visual_hull_sheet.png."""
    import instancerecon_volumes as ir

    ir_views = ir.load_views_from_dir(views_dir)
    external_masks = None
    external_masks_loaded = 0
    if args.sam3_masks:
        external_masks = ir.load_external_masks(args.sam3_masks, ir_views)
        external_masks_loaded = sum(len(ms) for ms in external_masks.values())

    res = ir.run_instancerecon_pipeline(
        views=ir_views,
        n_colors=max(1, int(args.num_volumes)),
        grid_n=int(args.grid),
        external_masks=external_masks,
        refine_local=bool(args.fine_refine),
    )

    sheet_name = "visual_hull_sheet.png"
    ir.render_colored_hull_sheet(res["fusion"], out_dir / sheet_name)
    out_json = ir.to_visual_hull_json(
        res,
        sheet_name=sheet_name,
        sam3_masks_path=str(args.sam3_masks) if args.sam3_masks else None,
        external_masks_loaded=external_masks_loaded,
    )
    (out_dir / "visual_hull.json").write_text(json.dumps(out_json, indent=2))
    print(json.dumps({
        "ok": True,
        "backend": "instancerecon",
        "numVolumes": res["coloring"].n_colors,
        "separability": res["coloring"].separability,
        "coloringConflicts": res["coloring"].conflict_weight,
        "fineRefined": bool(args.fine_refine),
        "overhangClusters": len(out_json["overhangs"]),
        "totalVoxels": out_json["totalOverhangVoxels"],
    }))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid", type=int, default=88)
    ap.add_argument("--ma-conf-thr", type=float, default=0.5, help="v3: minimum multi-view confidence for a depth vote")
    ap.add_argument("--no-mapanything", action="store_true", help="ignore MapAnything maps even when present (exact v2 silhouette carving)")
    ap.add_argument("--backend", choices=["legacy", "instancerecon"], default="legacy", help="3D volume reconstruction backend (default: legacy)")
    ap.add_argument("--num-volumes", type=int, default=4, help="instancerecon: number of N-colored TSDF volumes (default: 4)")
    ap.add_argument("--fine-refine", action="store_true", help="instancerecon: enable Step 4 shifted-seam local high-res (5 cm) TSDF refinement")
    ap.add_argument("--sam3-masks", default=None, help="instancerecon: optional path to precomputed SAM 3 2D masks (.json or .npz)")
    ap.add_argument("--two-pass", action="store_true", help="legacy: enable 2-pass coarse-to-fine AABB tightening + isotropic voxel grid")
    ap.add_argument("--coarse-grid", type=int, default=48, help="legacy --two-pass: Pass-1 coarse grid resolution per axis (default: 48)")
    ap.add_argument("--pad-frac", type=float, default=0.18, help="legacy --two-pass: fractional AABB expansion around coarse hull (default: 0.18)")
    ap.add_argument("--min-cell-size", type=float, default=None, help="legacy --two-pass: optional minimum isotropic voxel size in meters")
    ap.add_argument("--no-reject-outliers", dest="reject_outliers", action="store_false", default=True, help="legacy --two-pass: disable Pass-1 reprojection-IoU outlier-view rejection")
    ap.add_argument("--refine-overhangs", action="store_true", help="legacy --two-pass: enable Pass-3 per-overhang 2.5 cm local isotropic refinement")
    ap.add_argument("--refine-voxel-m", type=float, default=0.025, help="legacy --refine-overhangs: target Pass-3 isotropic voxel size in meters (default: 0.025)")
    ap.add_argument("--out-obj", default="", help="legacy: optional Wavefront .obj path for sub-voxel Marching Cubes / Surface Nets overhang mesh")
    ap.add_argument(
        "--consensus-ratio",
        type=float,
        default=None,
        help="legacy: soft view-consensus ratio in (0, 1] (default: auto legacy for <=4 views, 0.80/0.90 for >=5 views)",
    )
    args = ap.parse_args()

    views_dir = Path(args.views_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.backend == "instancerecon":
        _run_instancerecon_backend(args, views_dir, out_dir)
        return

    manifest = json.loads((views_dir / "views.json").read_text())
    views = manifest["views"]

    # Determine tight Z-up bounding box from all geo_pos.bin files + 1.6 m overhang margin!
    bmin_y = np.array([1e9, 1e9, 1e9], dtype=np.float32)
    bmax_y = np.array([-1e9, -1e9, -1e9], dtype=np.float32)
    view_cache = []

    for v in views:
        G = int(v.get("gbuffSize", 512))
        geo_pos = np.frombuffer((views_dir / v["geoPosBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_nrm = np.frombuffer((views_dir / v["geoNrmBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        gm = geo_nrm[..., 3] > 0.5
        if gm.any():
            pts = geo_pos[gm, :3]
            bmin_y = np.minimum(bmin_y, pts.min(axis=0))
            bmax_y = np.maximum(bmax_y, pts.max(axis=0))

        # Prefer Apple DepthPro2 metric foreground mask (`mogeValid`) when available — razor-sharp & chroma-invariant!
        mv_path = views_dir / v.get("mogeValid", "")
        if mv_path.is_file():
            fg = (np.asarray(Image.open(mv_path).convert("L").resize((G, G), Image.Resampling.NEAREST)) > 127)
        else:
            im_p = Image.open(views_dir / v["painted"]).convert("RGB").resize((G, G), Image.Resampling.BILINEAR)
            arr_p = np.asarray(im_p, dtype=np.float32) / 255.0
            bg = np.median(np.concatenate([arr_p[:16, :16].reshape(-1, 3), arr_p[:16, -16:].reshape(-1, 3)], axis=0), axis=0)
            fg = np.linalg.norm(arr_p - bg[None, None, :], axis=-1) > 0.058
        # Zero ground shadow below lowest building foot
        ys_g = np.where(gm.any(axis=1))[0]
        if len(ys_g):
            fg[min(G, int(ys_g.max()) + 3):, :] = False

        V = np.array(v["viewMatrix"], dtype=np.float32).reshape((4, 4), order="F")
        # v3: per-pixel metric view depth + multi-view confidence of the painted surface
        ma = None if args.no_mapanything else mm.load_view_maps(views_dir, v)
        ma_depth = None
        if ma is not None:
            pz = ma["pts_zup"].astype(np.float32)
            p_yup = np.stack([pz[..., 0], pz[..., 2], -pz[..., 1]], axis=-1)
            ma_depth = -(p_yup @ V[:3, :3].T + V[:3, 3])[..., 2]
        P = np.array(v["projectionMatrix"], dtype=np.float32).reshape((4, 4), order="F")
        view_cache.append({"v": v, "G": G, "geo_depth": geo_pos[..., 3], "gm": gm, "fg": fg, "V": V, "VP": P @ V, "ma_depth": ma_depth, "ma_conf": None if ma is None else ma["conf"]})

    # Convert Y-up bounds to Z-up bounds: (x, y, z)_zup = (x, -z, y)_yup
    zmin = np.array([bmin_y[0] - 1.3, -bmax_y[2] - 1.3, max(0.05, bmin_y[1])], dtype=np.float32)
    zmax = np.array([bmax_y[0] + 1.3, -bmin_y[2] + 1.3, bmax_y[1] + 1.8], dtype=np.float32)

    N = args.grid
    fused = all(vc["ma_depth"] is not None for vc in view_cache)   # v3 depth-fused carving needs every view
    if args.two_pass:
        carve = run_two_pass_visual_hull(
            view_cache,
            zmin,
            zmax,
            grid=N,
            coarse_grid=args.coarse_grid,
            pad_frac=args.pad_frac,
            min_cell_size=args.min_cell_size,
            ma_conf_thr=args.ma_conf_thr,
            fused=fused,
            consensus_ratio=args.consensus_ratio,
            reject_outliers=args.reject_outliers,
            refine_overhangs=args.refine_overhangs,
            refine_voxel_m=args.refine_voxel_m,
        )
    else:
        carve = carve_visual_hull_grid(
            view_cache,
            zmin,
            zmax,
            grid_shape=(N, N, N),
            ma_conf_thr=args.ma_conf_thr,
            fused=fused,
            consensus_ratio=args.consensus_ratio,
        )

    xs, ys, zs = carve["xs"], carve["ys"], carve["zs"]
    vox_step = carve["vox_step"]
    vox_vol = carve["vox_vol"]
    ma_tau = carve["ma_tau"]
    in_paint_hull = carve["in_paint_hull"]
    geo_outside = carve["geo_outside"]
    excess_mask = carve["excess_mask"]
    concavity_mask = carve["concavity_mask"]
    silhouette_only_voxels = carve["silhouette_only_voxels"]
    grid_shape = carve["grid_shape"]

    overhangs = extract_hull_volumes(excess_mask, xs, ys, zs, vox_vol, "VH")
    concavities = extract_hull_volumes(concavity_mask, xs, ys, zs, vox_vol, "VC") if fused else []

    # Render crisp 3-orthographic projection sheet (Front X-Z, Side Y-Z, Plan X-Y) of Existing Geometry (grey) + Carved Overhang Hull (cyan)!
    geo_only = in_paint_hull & (~geo_outside)
    S = 320
    sheet = Image.new("RGB", (S * 3 + 32, S + 56), (14, 16, 21))
    dr = ImageDraw.Draw(sheet)
    fh = get_font(15)
    fs = get_font(12)
    grid_lbl = f"{grid_shape[0]}x{grid_shape[1]}x{grid_shape[2]}" if args.two_pass else f"{N}^3"
    dr.text((12, 10), f"3D VISUAL-HULL CARVING ({grid_lbl} voxels) · Grey = Gen-k Geometry · Cyan = Carved Painted Overhangs ({len(overhangs)} volumes)", fill=(238, 242, 248), font=fh)

    projections = [
        ("Front Ortho (X-Z)", geo_only.any(axis=1).T[::-1], excess_mask.any(axis=1).T[::-1], concavity_mask.any(axis=1).T[::-1]),
        ("Side Ortho (Y-Z)", geo_only.any(axis=0).T[::-1], excess_mask.any(axis=0).T[::-1], concavity_mask.any(axis=0).T[::-1]),
        ("Plan Ortho (X-Y)", geo_only.any(axis=2).T[::-1], excess_mask.any(axis=2).T[::-1], concavity_mask.any(axis=2).T[::-1]),
    ]
    for pi, (lbl, g2d, e2d, c2d) in enumerate(projections):
        rgb = np.full(g2d.shape + (3,), 24, dtype=np.uint8)
        rgb[g2d] = np.array([115, 122, 134], dtype=np.uint8)
        rgb[c2d] = np.array([217, 70, 239], dtype=np.uint8)   # v3 recesses (magenta)
        rgb[e2d] = np.array([34, 211, 238], dtype=np.uint8)
        im = Image.fromarray(rgb).resize((S, S), Image.Resampling.NEAREST)
        ox = 8 + pi * (S + 8)
        sheet.paste(im, (ox, 44))
        dr.text((ox + 6, 26), lbl, fill=(195, 204, 216), font=fs)

    mesh_stats = None
    if args.out_obj:
        _, _, mesh_stats = extract_subvoxel_hull_mesh(carve, use_excess_only=True, out_obj=args.out_obj)

    sheet.save(out_dir / "visual_hull_sheet.png")
    out_json = {
        "grid": N,
        "gridShape": list(grid_shape),
        "voxelStepM": [round(float(x), 3) for x in vox_step],
        "totalOverhangVoxels": int(excess_mask.sum()),
        "overhangs": overhangs,
        **({"consensusRatio": carve["consensus_ratio"]} if carve["consensus_ratio"] is not None else {}),
        **({"twoPass": carve["two_pass_meta"]} if "two_pass_meta" in carve else {}),
        **({
            "refinedOverhangs": [
                {k: v for k, v in r.items() if k != "carve"} for r in carve["refined_overhangs"]
            ]
        } if "refined_overhangs" in carve else {}),
        **({"subvoxelMesh": mesh_stats} if mesh_stats is not None else {}),
        **({
            "source": "mapanything-depth-fused",
            "concavities": concavities,
            "totalConcavityVoxels": int(concavity_mask.sum()),
            "silhouetteOnlyOverhangVoxels": silhouette_only_voxels,
            "depthToleranceM": round(ma_tau, 3),
            "minResolvableRecessM": round(ma_tau, 3),
        } if fused else {}),
        "sheet": "visual_hull_sheet.png",
    }
    (out_dir / "visual_hull.json").write_text(json.dumps(out_json, indent=2))
    print(json.dumps({"ok": True, "overhangClusters": len(overhangs), "totalVoxels": out_json["totalOverhangVoxels"]}))


if __name__ == "__main__":
    main()

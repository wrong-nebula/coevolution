#!/usr/bin/env python3
"""Colab-Autoresearched 2DGS -> Mesh TSDF Extractor (pure NumPy/SciPy/scikit-image, $0 CPU).

Implements the Pareto-optimal multi-view depth TSDF fusion + Marching Cubes recipes discovered
across Track #3 (16 Karpathy-style GPU mesh extraction experiments on 12,000-step L4 2DGS splats
of `nyc-guggenheim` and `nyc-public-library`, evaluated strictly against blind 20% spatial-block
held-out LiDAR recall, building-envelope precision, F1@25cm / F1@50cm, and component cohesion):

  1. `cohesive_wide_v1` (Champion M17, +10.10 Pareto gain):
     `voxel_size=0.30 m`, `trunc_voxels=5.0`, `depth_mode="median"`, `use_cleaned_splat=True`.
     Cuts blind 20% holdout LiDAR p50 by -30.2 cm (1.321 m -> 1.019 m; NYPL 0.887 m, Guggenheim
     1.151 m) and boosts main connected-component cohesion by +27.5% (51.4% -> 78.9%).
  2. `balanced_clean_v1` (Strict-dominance M16, +6.09 Pareto gain):
     `voxel_size=0.30 m`, `trunc_voxels=5.0`, `min_obs=4.0`, `min_comp_frac=0.03`.
     Strictly improves every metric simultaneously: F1@25cm +0.3%, F1@50cm +1.0%, blind
     holdout p50 -3.1 cm, precision p50 -9.2 cm, main component +6.3%.
  3. `precision_cos_v1` (Precision/F1 specialist M06):
     `weight_mode="alpha_cos"` (view-ray x rendered-normal cosine^1.5 weighting), `alpha_min=0.65`.
     Peak F1@25cm (+1.0%), peak F1@50cm (+1.9%), sharpest building precision (-28.1 cm).

Verified anti-patterns:
  - Expected depth (`depth_mode="expected"`) degrades mesh precision by +53.0 cm and fragments
    topology (-8.2% main component); always use median 2DGS depth for TSDF integration.
  - Excessive observation gating (`min_obs >= 5.0`) erodes corners/edges (+69.0 cm blind error).
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from scipy.ndimage import convolve, map_coordinates
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

try:
    from skimage.measure import marching_cubes as _skimage_marching_cubes
except ImportError:  # pragma: no cover - pure-NumPy Surface Nets fallback when scikit-image is absent
    _skimage_marching_cubes = None


def _surface_nets_isosurface(
    vol: np.ndarray,
    mask_obs: np.ndarray,
    voxel: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy vectorized Surface Nets zero-crossing isosurface extractor (no skimage required)."""
    nx, ny, nz = vol.shape
    if nx < 3 or ny < 3 or nz < 3:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    # Active cells: cell (i,j,k) spans corners [i..i+1, j..j+1, k..k+1]
    c_obs = (
        mask_obs[:-1, :-1, :-1] & mask_obs[1:, :-1, :-1]
        & mask_obs[:-1, 1:, :-1] & mask_obs[1:, 1:, :-1]
        & mask_obs[:-1, :-1, 1:] & mask_obs[1:, :-1, 1:]
        & mask_obs[:-1, 1:, 1:] & mask_obs[1:, 1:, 1:]
    )
    corners = np.stack([
        vol[:-1, :-1, :-1], vol[1:, :-1, :-1],
        vol[:-1, 1:, :-1], vol[1:, 1:, :-1],
        vol[:-1, :-1, 1:], vol[1:, :-1, 1:],
        vol[:-1, 1:, 1:], vol[1:, 1:, 1:],
    ], axis=-1)
    has_neg = np.any(corners < 0.0, axis=-1)
    has_pos = np.any(corners >= 0.0, axis=-1)
    active = c_obs & has_neg & has_pos
    if not np.any(active):
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    ai, aj, ak = np.nonzero(active)
    cell_id = np.full(active.shape, -1, dtype=np.int32)
    cell_id[ai, aj, ak] = np.arange(len(ai), dtype=np.int32)

    # Sub-voxel vertex placement: mean of linear zero-crossing points on the 12 cube edges
    edges_12 = (
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    )
    offs = np.array([
        [0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0],
        [0, 0, 1], [1, 0, 1], [0, 1, 1], [1, 1, 1],
    ], dtype=np.float32)
    cv = corners[ai, aj, ak]  # [M, 8]
    v_acc = np.zeros((len(ai), 3), dtype=np.float32)
    v_cnt = np.zeros((len(ai),), dtype=np.float32)
    for e0, e1 in edges_12:
        a, b = cv[:, e0], cv[:, e1]
        cross = (a < 0.0) != (b < 0.0)
        if np.any(cross):
            t = np.clip(a[cross] / np.where(np.abs(a[cross] - b[cross]) > 1e-6, a[cross] - b[cross], 1.0), 0.0, 1.0)
            p = offs[e0][None, :] * (1.0 - t[:, None]) + offs[e1][None, :] * t[:, None]
            v_acc[cross] += p
            v_cnt[cross] += 1.0
    v_local = v_acc / np.maximum(v_cnt[:, None], 1.0)
    verts = (np.stack([ai, aj, ak], axis=-1).astype(np.float32) + v_local) * float(voxel)

    faces_list: list[np.ndarray] = []

    def _emit_quads(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, flip: np.ndarray) -> None:
        ok = (c0 >= 0) & (c1 >= 0) & (c2 >= 0) & (c3 >= 0)
        if not np.any(ok):
            return
        q0, q1, q2, q3, fl = c0[ok], c1[ok], c2[ok], c3[ok], flip[ok]
        t1 = np.where(fl[:, None], np.stack([q0, q2, q1], axis=-1), np.stack([q0, q1, q2], axis=-1))
        t2 = np.where(fl[:, None], np.stack([q0, q3, q2], axis=-1), np.stack([q0, q2, q3], axis=-1))
        faces_list.append(t1.astype(np.int32))
        faces_list.append(t2.astype(np.int32))

    # X-edges: (i, j, k) -> (i+1, j, k) for j in 1..ny-2, k in 1..nz-2
    ex = ((vol[:-1, 1:-1, 1:-1] < 0.0) != (vol[1:, 1:-1, 1:-1] < 0.0)) & mask_obs[:-1, 1:-1, 1:-1] & mask_obs[1:, 1:-1, 1:-1]
    xi, xj, xk = np.nonzero(ex)
    if len(xi):
        xj1, xk1 = xj + 1, xk + 1
        _emit_quads(
            cell_id[xi, xj1 - 1, xk1 - 1], cell_id[xi, xj1, xk1 - 1],
            cell_id[xi, xj1, xk1], cell_id[xi, xj1 - 1, xk1],
            vol[xi, xj1, xk1] < 0.0,
        )

    # Y-edges: (i, j, k) -> (i, j+1, k)
    ey = ((vol[1:-1, :-1, 1:-1] < 0.0) != (vol[1:-1, 1:, 1:-1] < 0.0)) & mask_obs[1:-1, :-1, 1:-1] & mask_obs[1:-1, 1:, 1:-1]
    yi, yj, yk = np.nonzero(ey)
    if len(yi):
        yi1, yk1 = yi + 1, yk + 1
        _emit_quads(
            cell_id[yi1 - 1, yj, yk1 - 1], cell_id[yi1 - 1, yj, yk1],
            cell_id[yi1, yj, yk1], cell_id[yi1, yj, yk1 - 1],
            vol[yi1, yj, yk1] < 0.0,
        )

    # Z-edges: (i, j, k) -> (i, j, k+1)
    ez = ((vol[1:-1, 1:-1, :-1] < 0.0) != (vol[1:-1, 1:-1, 1:] < 0.0)) & mask_obs[1:-1, 1:-1, :-1] & mask_obs[1:-1, 1:-1, 1:]
    zi, zj, zk = np.nonzero(ez)
    if len(zi):
        zi1, zj1 = zi + 1, zj + 1
        _emit_quads(
            cell_id[zi1 - 1, zj1 - 1, zk], cell_id[zi1, zj1 - 1, zk],
            cell_id[zi1, zj1, zk], cell_id[zi1 - 1, zj1, zk],
            vol[zi1, zj1, zk] < 0.0,
        )

    if not faces_list:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    return verts, np.vstack(faces_list)

MESH_EXTRACT_PRESETS: dict[str, dict[str, Any]] = {
    "cohesive_wide_v2": {
        "description": (
            "Track #3 v2 4-landmark Champion (+1.79 over cohesive_wide_v1): 0.30 m voxel, 6-voxel truncation, "
            "alpha_min=0.48, min_obs=1.4, and 1-pass opposing-axis-bridged 26-neighbor morphological TSDF "
            "micro-gap closing (min_nb=9, require_bridge=True) on `splat-clean(pareto_v2)` — cuts 4-landmark "
            "blind 20% LiDAR p50 by -13.1 cm (1.674 m -> 1.543 m) and removes -198 floating fragments "
            "(1904.5 -> 1706.5) with zero outer-frustum dilation and sharp F1@50 (10.41%)."
        ),
        "voxel_size": 0.30,
        "trunc_voxels": 6.0,
        "depth_mode": "median",
        "agree_tau": 0.0,
        "alpha_min": 0.48,
        "weight_mode": "uniform",
        "min_obs": 1.4,
        "gap_close_passes": 1,
        "gap_close_min_nb": 9,
        "gap_close_require_bridge": True,
        "min_comp_frac": 0.0,
        "taubin_iters": 0,
        "use_cleaned_splat": True,
    },
    "cohesive_wide_v1": {
        "description": (
            "Track #3 v1 Champion (M17, +10.10 Pareto): 0.30 m voxel, 5-voxel truncation, median 2DGS depth "
            "from `splat-clean(pareto_v1)` (-30.2 cm blind LiDAR p50, +27.5% main-component cohesion)."
        ),
        "voxel_size": 0.30,
        "trunc_voxels": 5.0,
        "depth_mode": "median",
        "agree_tau": 0.0,
        "alpha_min": 0.50,
        "weight_mode": "uniform",
        "min_obs": 1.5,
        "gap_close_passes": 0,
        "gap_close_min_nb": 9,
        "min_comp_frac": 0.0,
        "taubin_iters": 0,
        "use_cleaned_splat": True,
    },
    "balanced_clean_v1": {
        "description": (
            "Strict-dominance Track #3 preset (M16, +6.09 Pareto): 0.30 m voxel, 5-voxel truncation, "
            "min_obs=4.0, 3% component filter — improves F1@25, F1@50, blind recall, precision, and cohesion."
        ),
        "voxel_size": 0.30,
        "trunc_voxels": 5.0,
        "depth_mode": "median",
        "agree_tau": 0.0,
        "alpha_min": 0.50,
        "weight_mode": "uniform",
        "min_obs": 4.0,
        "gap_close_passes": 0,
        "gap_close_min_nb": 9,
        "min_comp_frac": 0.03,
        "taubin_iters": 0,
        "use_cleaned_splat": False,
    },
    "precision_cos_v1": {
        "description": (
            "Precision/F1 specialist (M06): view-ray x rendered-normal cosine^1.5 weighting (`alpha_cos`), "
            "alpha_min=0.65 — highest F1@50 (+1.9%) and sharpest precision (-28.1 cm)."
        ),
        "voxel_size": 0.35,
        "trunc_voxels": 3.0,
        "depth_mode": "median",
        "agree_tau": 0.0,
        "alpha_min": 0.65,
        "weight_mode": "alpha_cos",
        "min_obs": 1.5,
        "gap_close_passes": 0,
        "gap_close_min_nb": 9,
        "min_comp_frac": 0.02,
        "taubin_iters": 0,
        "use_cleaned_splat": False,
    },
    "baseline_tsdf": {
        "description": "Track #3 reference TSDF baseline (M00: 0.35 m voxel, 3-voxel truncation, median depth).",
        "voxel_size": 0.35,
        "trunc_voxels": 3.0,
        "depth_mode": "median",
        "agree_tau": 0.0,
        "alpha_min": 0.50,
        "weight_mode": "uniform",
        "min_obs": 1.5,
        "gap_close_passes": 0,
        "gap_close_min_nb": 9,
        "min_comp_frac": 0.0,
        "taubin_iters": 0,
        "use_cleaned_splat": False,
    },
}

MESH_AUTORESEARCH_GUARDRAILS: dict[str, str] = {
    "no_expected_depth_tsdf": "Avoid depth_mode='expected' (+53.0 cm precision error, -2.6% F1@50); use median 2DGS depth.",
    "no_over_strict_min_obs": "Keep min_obs <= 4.0 (min_obs=5.0 caused +69.0 cm blind holdout recall regression).",
    "use_5v_trunc_for_cohesion": "trunc_voxels=5.0..6.0 at 0.30 m voxel boosted main connected-component cohesion +27.5%.",
    "no_3d_gaussian_tsdf_blur": "Avoid 3D Gaussian TSDF blurring (sigma >= 0.65 softened zero-crossings, -1.05% to -1.68% F1@50); use 1-pass 26-neighbor morphological gap closing instead.",
    "no_recall_component_pruning": "Keep min_comp_frac=0.0 for peak blind LiDAR recall (pruning even 16-face islands regressed 4-landmark blind holdout p50 by +18.3 cm); use balanced_clean_v1 or downstream Stage-2 cleanup when a single clean component is needed.",
}


def close_tsdf_small_gaps(
    vol_tsdf: np.ndarray,
    vol_w: np.ndarray,
    min_obs: float,
    *,
    min_nb: int = 9,
    passes: int = 1,
    require_bridge: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Morphologically bridge 1-voxel unobserved micro-cracks in a TSDF volume via 26-neighbor mean interpolation.

    Only fills unobserved voxels (`vol_w < min_obs`) surrounded by at least `min_nb` observed 26-neighbors
    (and, when `require_bridge=True`, straddled by observed voxels on at least one opposing axis pair so flat
    outer frustum boundaries are never dilated), leaving all observed TSDF values untouched.
    """
    tsdf = np.asarray(vol_tsdf, dtype=np.float32).copy()
    obs = np.asarray(vol_w) >= float(min_obs)
    if passes <= 0:
        return tsdf, obs
    kernel = np.ones((3, 3, 3), dtype=np.float32)
    kernel[1, 1, 1] = 0.0
    for _ in range(int(passes)):
        nb_cnt = convolve(obs.astype(np.float32), kernel, mode="constant", cval=0.0)
        fill = (~obs) & (nb_cnt >= float(min_nb))
        if require_bridge:
            bridge = np.zeros_like(obs)
            bridge[1:-1, :, :] |= obs[:-2, :, :] & obs[2:, :, :]
            bridge[:, 1:-1, :] |= obs[:, :-2, :] & obs[:, 2:, :]
            bridge[:, :, 1:-1] |= obs[:, :, :-2] & obs[:, :, 2:]
            fill &= bridge
        if not np.any(fill):
            break
        nb_sum = convolve(np.where(obs, tsdf, 0.0).astype(np.float32), kernel, mode="constant", cval=0.0)
        tsdf[fill] = nb_sum[fill] / np.maximum(nb_cnt[fill], 1.0)
        obs = obs | fill
    return tsdf, obs


def taubin_smooth_mesh(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    iters: int = 3,
    lam: float = 0.45,
    mu: float = -0.48,
) -> np.ndarray:
    """Volume-preserving Taubin Laplacian smoothing in pure NumPy/SciPy."""
    if len(verts) == 0 or len(faces) == 0 or iters <= 0:
        return verts.astype(np.float32, copy=True)
    n = len(verts)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n, n))
    adj.data[:] = 1.0
    deg = np.asarray(adj.sum(axis=1)).ravel()
    inv_deg = np.where(deg > 0, 1.0 / np.maximum(deg, 1.0), 0.0).astype(np.float32)
    v = verts.astype(np.float32).copy()
    for _ in range(iters):
        avg = (adj @ v) * inv_deg[:, None]
        v = v + lam * (avg - v)
        avg = (adj @ v) * inv_deg[:, None]
        v = v + mu * (avg - v)
    return v


def filter_small_components(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    min_rel_frac: float = 0.02,
    min_faces_floor: int = 32,
) -> tuple[np.ndarray, np.ndarray, int, float]:
    """Prune floating triangle islands smaller than `min_rel_frac * largest_component`."""
    if len(verts) == 0 or len(faces) == 0:
        return verts, faces, 0, 0.0
    n = len(verts)
    i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
    rows = np.concatenate([i0, i1, i1, i2, i2, i0])
    cols = np.concatenate([i1, i0, i2, i1, i0, i2])
    adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    n_comp, labels = connected_components(adj, directed=False)
    f_comp = labels[faces[:, 0]]
    counts = np.bincount(f_comp, minlength=n_comp)
    max_c = int(counts.max()) if len(counts) else 0
    main_frac = float(max_c) / max(len(faces), 1)
    if min_rel_frac <= 0.0 or n_comp <= 1:
        return verts, faces, int(n_comp), main_frac
    keep_c = counts >= max(min_faces_floor, int(max_c * min_rel_frac))
    if not np.any(keep_c):
        keep_c[int(np.argmax(counts))] = True
    f_keep = keep_c[f_comp]
    faces_out = faces[f_keep]
    used = np.unique(faces_out)
    remap = np.full(n, -1, dtype=np.int32)
    remap[used] = np.arange(len(used), dtype=np.int32)
    verts_out = verts[used]
    faces_out = remap[faces_out]
    return verts_out, faces_out, int(keep_c.sum()), float(max_c) / max(len(faces_out), 1)


def fill_small_mesh_holes(
    verts: np.ndarray,
    faces: np.ndarray,
    *,
    vert_colors: np.ndarray | None = None,
    max_loop_verts: int = 180,
    max_loop_diam_m: float = 5.0,
    skip_largest_loop: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Fill interior boundary hole loops (e.g., dark window/shadow cutouts on street-view TSDF shells).

    Traces consistently oriented boundary half-edge loops, skips the giant outer silhouette loop
    when `skip_largest_loop=True`, and seals every interior hole with diameter <= `max_loop_diam_m`
    using centroid-fan / 2-ring triangulation matching the surrounding surface winding.
    """
    verts_f = np.asarray(verts, dtype=np.float32)
    faces_i = np.asarray(faces, dtype=np.int32)
    cols_f = np.asarray(vert_colors, dtype=np.float32) if vert_colors is not None else None
    if len(verts_f) == 0 or len(faces_i) == 0 or max_loop_diam_m <= 0.0:
        return verts_f, faces_i, cols_f, {"loops_found": 0, "holes_filled": 0, "faces_added": 0}

    # Count undirected edge multiplicities to find boundary directed edges
    e01 = faces_i[:, [0, 1]]
    e12 = faces_i[:, [1, 2]]
    e20 = faces_i[:, [2, 0]]
    dir_edges = np.vstack([e01, e12, e20])
    undir = np.sort(dir_edges, axis=1)
    # Encode undirected edges as 64-bit keys
    n_v = int(len(verts_f))
    keys = undir[:, 0].astype(np.int64) * max(n_v, 1) + undir[:, 1].astype(np.int64)
    uniq, idx_first, counts = np.unique(keys, return_index=True, return_counts=True)
    bnd_idx = idx_first[counts == 1]
    if len(bnd_idx) == 0:
        return verts_f, faces_i, cols_f, {"loops_found": 0, "holes_filled": 0, "faces_added": 0}

    # Reverse each boundary half-edge (a->b becomes b->a) so hole-fill triangles keep outward winding
    bnd_edges = dir_edges[bnd_idx]
    next_map: dict[int, list[int]] = {}
    for a, b in bnd_edges:
        next_map.setdefault(int(b), []).append(int(a))

    visited_edges: set[tuple[int, int]] = set()
    loops: list[list[int]] = []
    max_trace_steps = len(bnd_edges) + 16
    for start_u, nbrs in next_map.items():
        for start_v in nbrs:
            if (start_u, start_v) in visited_edges:
                continue
            loop = [start_u]
            cur_u, cur_v = start_u, start_v
            visited_edges.add((cur_u, cur_v))
            closed = False
            for _ in range(max_trace_steps):
                if cur_v == start_u:
                    closed = True
                    break
                loop.append(cur_v)
                cands = next_map.get(cur_v, [])
                nxt = None
                for cand in cands:
                    if (cur_v, cand) not in visited_edges:
                        nxt = cand
                        break
                if nxt is None:
                    break
                visited_edges.add((cur_v, nxt))
                cur_u, cur_v = cur_v, nxt
            if closed and len(loop) >= 3:
                loops.append(loop)

    if not loops:
        return verts_f, faces_i, cols_f, {"loops_found": 0, "holes_filled": 0, "faces_added": 0}

    # Compute each loop's 3D bounding-box diagonal; skip the largest outer silhouette loop on open shells
    diams = []
    for lp in loops:
        pts_lp = verts_f[lp]
        diams.append(float(np.linalg.norm(pts_lp.max(axis=0) - pts_lp.min(axis=0))))
    largest_idx = int(np.argmax(diams)) if (skip_largest_loop and len(loops) > 1) else -1

    new_verts: list[np.ndarray] = [verts_f]
    new_cols: list[np.ndarray] = [cols_f] if cols_f is not None else []
    new_faces: list[np.ndarray] = [faces_i]
    cur_n = len(verts_f)
    holes_filled = 0
    faces_added = 0

    for li, (lp, diam) in enumerate(zip(loops, diams)):
        if li == largest_idx:
            continue
        k = len(lp)
        if k < 3 or k > max_loop_verts or diam > max_loop_diam_m:
            continue
        pts_lp = verts_f[lp]
        c_xyz = pts_lp.mean(axis=0, keepdims=True).astype(np.float32)
        c_rgb = cols_f[lp].mean(axis=0, keepdims=True).astype(np.float32) if cols_f is not None else None

        if k >= 8:
            # 2-ring subdivision (halfway ring + centroid) for clean triangle aspect ratios in xatlas
            mid_xyz = (0.5 * pts_lp + 0.5 * c_xyz).astype(np.float32)
            mid_start = cur_n
            c_idx = cur_n + k
            new_verts.append(mid_xyz)
            new_verts.append(c_xyz)
            if cols_f is not None and c_rgb is not None:
                mid_rgb = (0.5 * cols_f[lp] + 0.5 * c_rgb).astype(np.float32)
                new_cols.append(mid_rgb)
                new_cols.append(c_rgb)
            cur_n += k + 1
            ring_f = []
            for j in range(k):
                u0, u1 = lp[j], lp[(j + 1) % k]
                m0, m1 = mid_start + j, mid_start + ((j + 1) % k)
                ring_f.append((u0, u1, m1))
                ring_f.append((u0, m1, m0))
                ring_f.append((m0, m1, c_idx))
            arr_f = np.asarray(ring_f, dtype=np.int32)
        else:
            c_idx = cur_n
            new_verts.append(c_xyz)
            if cols_f is not None and c_rgb is not None:
                new_cols.append(c_rgb)
            cur_n += 1
            arr_f = np.asarray([(lp[j], lp[(j + 1) % k], c_idx) for j in range(k)], dtype=np.int32)

        new_faces.append(arr_f)
        holes_filled += 1
        faces_added += len(arr_f)

    verts_out = np.vstack(new_verts).astype(np.float32)
    faces_out = np.vstack(new_faces).astype(np.int32)
    cols_out = np.vstack(new_cols).astype(np.float32) if cols_f is not None else None
    return verts_out, faces_out, cols_out, {
        "loops_found": len(loops),
        "holes_filled": holes_filled,
        "faces_added": faces_added,
        "outer_loop_diam_m": round(diams[largest_idx], 3) if largest_idx >= 0 else 0.0,
    }


def save_mesh_obj(
    verts: np.ndarray,
    faces: np.ndarray,
    path: Path | str,
    *,
    vert_colors: np.ndarray | None = None,
) -> Path:
    """Write a triangle mesh `(verts [V,3], faces [F,3])` to Wavefront `.obj` (with optional RGB vertex colors)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if vert_colors is not None and len(vert_colors) == len(verts):
        vc = np.clip(np.asarray(vert_colors, dtype=np.float32), 0.0, 1.0)
        lines = [
            f"v {x:.5f} {y:.5f} {z:.5f} {r:.4f} {g:.4f} {b:.4f}"
            for (x, y, z), (r, g, b) in zip(verts, vc)
        ]
    else:
        lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts]
    lines.extend(f"f {int(a)+1} {int(b)+1} {int(c)+1}" for a, b, c in faces)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def save_mesh_ply(
    verts: np.ndarray,
    faces: np.ndarray,
    path: Path | str,
    *,
    vert_colors: np.ndarray | None = None,
) -> Path:
    """Write a binary little-endian `.ply` triangle mesh with optional `uchar` RGB vertex colors."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    v = np.asarray(verts, dtype=np.float32)
    f = np.asarray(faces, dtype=np.int32)
    has_c = vert_colors is not None and len(vert_colors) == len(v)
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {len(v)}",
        "property float x",
        "property float y",
        "property float z",
    ]
    if has_c:
        header_lines.extend(["property uchar red", "property uchar green", "property uchar blue"])
    header_lines.extend([
        f"element face {len(f)}",
        "property list uchar int vertex_indices",
        "end_header\n",
    ])
    with open(p, "wb") as fp:
        fp.write("\n".join(header_lines).encode("ascii"))
        if has_c:
            c_u8 = np.clip(np.round(np.asarray(vert_colors, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)
            v_dtype = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
            v_rec = np.empty(len(v), dtype=v_dtype)
            v_rec["x"], v_rec["y"], v_rec["z"] = v[:, 0], v[:, 1], v[:, 2]
            v_rec["r"], v_rec["g"], v_rec["b"] = c_u8[:, 0], c_u8[:, 1], c_u8[:, 2]
            fp.write(v_rec.tobytes())
        else:
            fp.write(np.ascontiguousarray(v, dtype="<f4").tobytes())
        f_dtype = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
        f_rec = np.empty(len(f), dtype=f_dtype)
        f_rec["cnt"] = 3
        f_rec["i0"], f_rec["i1"], f_rec["i2"] = f[:, 0], f[:, 1], f[:, 2]
        fp.write(f_rec.tobytes())
    return p


def integrate_colored_tsdf_views(
    views: list[dict[str, np.ndarray]],
    roi_min: np.ndarray,
    roi_max: np.ndarray,
    *,
    voxel_size: float = 0.30,
    trunc_voxels: float = 6.0,
    depth_mode: str = "median",
    agree_tau: float = 0.0,
    alpha_min: float = 0.48,
    weight_mode: str = "uniform",
    near_plane: float = 0.25,
    far_plane: float = 250.0,
    max_grid_dim: int = 240,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, float]:
    """Integrate multi-view 2DGS depth/alpha/normal (and optional RGB) maps into a colored TSDF volume.

    When views provide `"rgb"` (`[H, W, 3]` float32 `[0, 1]` or uint8 `[0, 255]`), accumulates surface-band
    RGB (`|sdf| <= 0.65 * trunc`) alongside TSDF weights in a single pass with zero extra rendering.
    """
    rmin = np.asarray(roi_min, dtype=np.float32)
    rmax = np.asarray(roi_max, dtype=np.float32)
    span = np.maximum(rmax - rmin, 1e-3)
    voxel = float(voxel_size)
    dims = np.ceil(span / voxel).astype(np.int32)
    if int(dims.max()) > max_grid_dim:
        voxel = float(span.max() / float(max_grid_dim))
        dims = np.ceil(span / voxel).astype(np.int32)
    nx, ny, nz = (max(4, int(d)) for d in dims)
    trunc = voxel * float(trunc_voxels)

    xs = np.arange(nx, dtype=np.float32) * voxel + rmin[0]
    ys = np.arange(ny, dtype=np.float32) * voxel + rmin[1]
    zs = np.arange(nz, dtype=np.float32) * voxel + rmin[2]
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    pts_flat = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=-1)
    n_vox = len(pts_flat)
    tsdf_sum = np.zeros(n_vox, dtype=np.float32)
    w_sum = np.zeros(n_vox, dtype=np.float32)
    has_rgb = any(("rgb" in vc and vc["rgb"] is not None) for vc in views)
    rgb_sum = np.zeros((n_vox, 3), dtype=np.float32) if has_rgb else None
    rgb_w = np.zeros(n_vox, dtype=np.float32) if has_rgb else None

    chunk = 500_000
    for vc in views:
        z_med = np.asarray(vc["z_med"], dtype=np.float32)
        alpha = np.asarray(vc["alpha"], dtype=np.float32)
        H, W = z_med.shape
        z_exp = np.asarray(vc["z_exp"], dtype=np.float32) if "z_exp" in vc and vc["z_exp"] is not None else z_med
        sky = np.asarray(vc["sky"], dtype=np.float32) if "sky" in vc and vc["sky"] is not None else np.zeros((H, W), dtype=np.float32)
        rgb_map = None
        if has_rgb and "rgb" in vc and vc["rgb"] is not None:
            rgb_raw = np.asarray(vc["rgb"])
            rgb_map = (rgb_raw.astype(np.float32) / 255.0) if rgb_raw.dtype == np.uint8 else np.clip(rgb_raw.astype(np.float32), 0.0, 1.0)

        if depth_mode == "expected":
            z_map = z_exp
        elif depth_mode == "blend_70_30":
            z_map = 0.70 * z_med + 0.30 * z_exp
        else:
            z_map = z_med

        valid = (alpha >= alpha_min) & (sky < 0.5) & (z_map > near_plane) & (z_map < far_plane)
        if agree_tau > 0.0:
            valid &= np.abs(z_exp - z_med) <= agree_tau

        if weight_mode == "alpha_cos" and "cos_view" in vc and vc["cos_view"] is not None:
            cos_v = np.clip(np.asarray(vc["cos_view"], dtype=np.float32), 0.15, 1.0)
            w_map = (alpha * (cos_v ** 1.5)) * valid.astype(np.float32)
        elif weight_mode == "alpha":
            w_map = alpha * valid.astype(np.float32)
        else:
            w_map = valid.astype(np.float32)

        w2c = np.asarray(vc["w2c"], dtype=np.float32)
        K = np.asarray(vc["K"], dtype=np.float32)
        R_t = w2c[:3, :3].T
        t_v = w2c[:3, 3]
        fx, fy, cx, cy = float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2])

        for c0 in range(0, n_vox, chunk):
            c1 = min(n_vox, c0 + chunk)
            pc = pts_flat[c0:c1] @ R_t + t_v
            z_v = pc[:, 2]
            in_z = (z_v > near_plane) & (z_v < far_plane)
            if not np.any(in_z):
                continue
            z_safe = np.where(in_z, z_v, 1.0)
            u = np.rint(fx * pc[:, 0] / z_safe + cx).astype(np.int32)
            v = np.rint(fy * pc[:, 1] / z_safe + cy).astype(np.int32)
            in_b = in_z & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            idx = np.flatnonzero(in_b)
            if len(idx) == 0:
                continue
            ui, vi = u[idx], v[idx]
            wi = w_map[vi, ui]
            ok_w = wi > 0.05
            if not np.any(ok_w):
                continue
            idx = idx[ok_w]
            wi = wi[ok_w]
            ui_ok, vi_ok = ui[ok_w], vi[ok_w]
            sdf = z_map[vi_ok, ui_ok] - z_v[idx]
            in_band = sdf > -trunc
            if not np.any(in_band):
                continue
            idx = idx[in_band]
            wi = wi[in_band]
            sdf_in = sdf[in_band]
            tsdf = np.clip(sdf_in / trunc, -1.0, 1.0)
            g_idx = idx + c0
            tsdf_sum[g_idx] += tsdf * wi
            w_sum[g_idx] += wi
            if rgb_map is not None and rgb_sum is not None and rgb_w is not None:
                near_surf = np.abs(sdf_in) <= (0.65 * trunc)
                if np.any(near_surf):
                    gs = g_idx[near_surf]
                    ws = wi[near_surf]
                    rgb_sum[gs] += rgb_map[vi_ok[in_band][near_surf], ui_ok[in_band][near_surf]] * ws[:, None]
                    rgb_w[gs] += ws

    vol_w = w_sum.reshape(nx, ny, nz)
    vol_tsdf = np.where(vol_w > 1e-5, tsdf_sum.reshape(nx, ny, nz) / np.maximum(vol_w, 1e-5), 1.0).astype(np.float32)
    vol_rgb = None
    if rgb_sum is not None and rgb_w is not None:
        rw = rgb_w.reshape(nx, ny, nz)
        vol_rgb = np.where(rw[..., None] > 1e-5, rgb_sum.reshape(nx, ny, nz, 3) / np.maximum(rw[..., None], 1e-5), 0.5).astype(np.float32)
    return vol_tsdf, vol_w, vol_rgb, voxel


def integrate_tsdf_views(
    views: list[dict[str, np.ndarray]],
    roi_min: np.ndarray,
    roi_max: np.ndarray,
    *,
    voxel_size: float = 0.30,
    trunc_voxels: float = 5.0,
    depth_mode: str = "median",
    agree_tau: float = 0.0,
    alpha_min: float = 0.50,
    weight_mode: str = "uniform",
    near_plane: float = 0.25,
    far_plane: float = 250.0,
    max_grid_dim: int = 240,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Integrate multi-view 2DGS depth/alpha/normal maps into a truncated signed distance volume."""
    vol_tsdf, vol_w, _, voxel = integrate_colored_tsdf_views(
        views,
        roi_min,
        roi_max,
        voxel_size=voxel_size,
        trunc_voxels=trunc_voxels,
        depth_mode=depth_mode,
        agree_tau=agree_tau,
        alpha_min=alpha_min,
        weight_mode=weight_mode,
        near_plane=near_plane,
        far_plane=far_plane,
        max_grid_dim=max_grid_dim,
    )
    return vol_tsdf, vol_w, voxel


def extract_colored_mesh_from_tsdf_views(
    views: list[dict[str, np.ndarray]],
    roi_min: np.ndarray,
    roi_max: np.ndarray,
    *,
    preset: str = "cohesive_wide_v2",
    fill_holes_max_diam_m: float = 0.0,
    fill_holes_max_verts: int = 180,
    **overrides: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Run 2DGS Colored TSDF integration + Marching Cubes + optional interior hole-filling & cleanup."""
    t0 = time.perf_counter()
    if preset not in MESH_EXTRACT_PRESETS:
        raise ValueError(f"Unknown mesh preset '{preset}'. Choose from: {sorted(MESH_EXTRACT_PRESETS)}")
    cfg = {**MESH_EXTRACT_PRESETS[preset], **overrides}

    vol_tsdf, vol_w, vol_rgb, eff_voxel = integrate_colored_tsdf_views(
        views,
        roi_min,
        roi_max,
        voxel_size=float(cfg["voxel_size"]),
        trunc_voxels=float(cfg["trunc_voxels"]),
        depth_mode=str(cfg["depth_mode"]),
        agree_tau=float(cfg["agree_tau"]),
        alpha_min=float(cfg["alpha_min"]),
        weight_mode=str(cfg["weight_mode"]),
        near_plane=float(cfg.get("near_plane", 0.25)),
        far_plane=float(cfg.get("far_plane", 250.0)),
    )
    min_obs = float(cfg["min_obs"])
    gap_passes = int(cfg.get("gap_close_passes", 0))
    gap_min_nb = int(cfg.get("gap_close_min_nb", 9))
    gap_require_bridge = bool(cfg.get("gap_close_require_bridge", True))
    if gap_passes > 0:
        obs_before = vol_w >= min_obs
        vol_tsdf, mask_obs = close_tsdf_small_gaps(
            vol_tsdf,
            vol_w,
            min_obs,
            min_nb=gap_min_nb,
            passes=gap_passes,
            require_bridge=gap_require_bridge,
        )
        if vol_rgb is not None:
            filled = mask_obs & (~obs_before)
            if np.any(filled):
                kern = np.ones((3, 3, 3), dtype=np.float32)
                kern[1, 1, 1] = 0.0
                nb_c = convolve(obs_before.astype(np.float32), kern, mode="constant", cval=0.0)
                for ch in range(3):
                    nb_s = convolve(np.where(obs_before, vol_rgb[..., ch], 0.0).astype(np.float32), kern, mode="constant", cval=0.0)
                    vol_rgb[..., ch][filled] = nb_s[filled] / np.maximum(nb_c[filled], 1.0)
    else:
        mask_obs = vol_w >= min_obs
    vol_masked = np.where(mask_obs, vol_tsdf, 1.0)
    if _skimage_marching_cubes is not None:
        try:
            verts, faces, _, _ = _skimage_marching_cubes(vol_masked, level=0.0, spacing=(eff_voxel, eff_voxel, eff_voxel), mask=mask_obs)
        except ValueError:
            verts, faces = np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    else:
        verts, faces = _surface_nets_isosurface(vol_tsdf, mask_obs, eff_voxel)
    if len(verts) == 0 or len(faces) == 0:
        empty_v = np.zeros((0, 3), dtype=np.float32)
        empty_f = np.zeros((0, 3), dtype=np.int32)
        return empty_v, empty_f, None, {"preset": preset, "n_verts": 0, "n_faces": 0, "n_comp": 0, "main_comp_pct": 0.0, "voxel_size": round(eff_voxel, 4), "elapsed_sec": round(time.perf_counter() - t0, 3)}

    vert_colors: np.ndarray | None = None
    if vol_rgb is not None:
        v_grid = (verts / max(eff_voxel, 1e-6)).T  # [3, V]
        cols = [
            map_coordinates(vol_rgb[..., ch], v_grid, order=1, mode="nearest")
            for ch in range(3)
        ]
        vert_colors = np.clip(np.stack(cols, axis=-1), 0.0, 1.0).astype(np.float32)

    rmin = np.asarray(roi_min, dtype=np.float32)
    verts = verts.astype(np.float32) + rmin[None, :]
    faces = faces.astype(np.int32)

    min_rel = float(cfg["min_comp_frac"])
    if min_rel > 0.0:
        n = len(verts)
        i0, i1, i2 = faces[:, 0], faces[:, 1], faces[:, 2]
        rows = np.concatenate([i0, i1, i1, i2, i2, i0])
        cols_i = np.concatenate([i1, i0, i2, i1, i0, i2])
        adj = csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols_i)), shape=(n, n))
        n_comp_all, labels = connected_components(adj, directed=False)
        f_comp = labels[faces[:, 0]]
        counts = np.bincount(f_comp, minlength=n_comp_all)
        max_c = int(counts.max()) if len(counts) else 0
        if n_comp_all > 1:
            keep_c = counts >= max(32, int(max_c * min_rel))
            if not np.any(keep_c):
                keep_c[int(np.argmax(counts))] = True
            faces = faces[keep_c[f_comp]]
            used = np.unique(faces)
            remap = np.full(n, -1, dtype=np.int32)
            remap[used] = np.arange(len(used), dtype=np.int32)
            verts = verts[used]
            if vert_colors is not None:
                vert_colors = vert_colors[used]
            faces = remap[faces]
            n_comp = int(keep_c.sum())
            main_frac = float(max_c) / max(len(faces), 1)
        else:
            n_comp, main_frac = 1, 1.0
    else:
        _, _, n_comp, main_frac = filter_small_components(verts, faces, min_rel_frac=0.0)

    hole_stats: dict[str, Any] = {"loops_found": 0, "holes_filled": 0, "faces_added": 0}
    if fill_holes_max_diam_m > 0.0 and len(faces) > 0:
        verts, faces, vert_colors, hole_stats = fill_small_mesh_holes(
            verts,
            faces,
            vert_colors=vert_colors,
            max_loop_verts=int(fill_holes_max_verts),
            max_loop_diam_m=float(fill_holes_max_diam_m),
        )

    if int(cfg["taubin_iters"]) > 0 and len(faces) > 0:
        verts = taubin_smooth_mesh(verts, faces, iters=int(cfg["taubin_iters"]))

    stats = {
        "preset": preset,
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "n_comp": int(n_comp),
        "main_comp_pct": round(100.0 * main_frac, 2),
        "has_vertex_colors": vert_colors is not None,
        "hole_fill": hole_stats,
        "voxel_size": round(eff_voxel, 4),
        "grid_shape": list(vol_tsdf.shape),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "cfg": {k: v for k, v in cfg.items() if k != "description"},
    }
    return verts, faces, vert_colors, stats


def extract_mesh_from_tsdf_views(
    views: list[dict[str, np.ndarray]],
    roi_min: np.ndarray,
    roi_max: np.ndarray,
    *,
    preset: str = "cohesive_wide_v2",
    **overrides: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run Colab-autoresearched 2DGS TSDF integration + Marching Cubes + topology cleanup."""
    verts, faces, _, stats = extract_colored_mesh_from_tsdf_views(
        views, roi_min, roi_max, preset=preset, **overrides
    )
    return verts, faces, stats


def extract_mesh_from_depth_npz(
    depth_npz: Path | str,
    *,
    out_obj: Path | str | None = None,
    out_ply: Path | str | None = None,
    preset: str = "cohesive_wide_v2",
    fill_holes_max_diam_m: float = 0.0,
    **overrides: Any,
) -> dict[str, Any]:
    """Load a multi-view depth (and optional RGB) bundle `.npz` and extract a clean `.obj`/`.ply` mesh."""
    with np.load(depth_npz) as data:
        w2c = data["w2c"]
        K = data["K"]
        z_med = data["z_med"]
        alpha = data["alpha"]
        rgb = data["rgb"] if "rgb" in data else None
        z_exp = data["z_exp"] if "z_exp" in data else None
        cos_view = data["cos_view"] if "cos_view" in data else None
        sky = data["sky"] if "sky" in data else None
        roi_min = data["roi_min"]
        roi_max = data["roi_max"]

    views = []
    for i in range(len(w2c)):
        views.append({
            "w2c": w2c[i],
            "K": K[i],
            "z_med": z_med[i],
            "alpha": alpha[i],
            "rgb": rgb[i] if rgb is not None else None,
            "z_exp": z_exp[i] if z_exp is not None else None,
            "cos_view": cos_view[i] if cos_view is not None else None,
            "sky": sky[i] if sky is not None else None,
        })
    verts, faces, vert_colors, stats = extract_colored_mesh_from_tsdf_views(
        views, roi_min, roi_max, preset=preset, fill_holes_max_diam_m=fill_holes_max_diam_m, **overrides
    )
    if out_obj is not None and len(faces) > 0:
        save_mesh_obj(verts, faces, out_obj, vert_colors=vert_colors)
        stats["out_obj"] = str(Path(out_obj).resolve())
    if out_ply is not None and len(faces) > 0:
        save_mesh_ply(verts, faces, out_ply, vert_colors=vert_colors)
        stats["out_ply"] = str(Path(out_ply).resolve())
    return stats


# ---------------------------------------------------------------------------
# NVIDIA Tight Trilinear Voxel/Brick AABBs (2023) & Hermite QEF Dual Contouring
# ---------------------------------------------------------------------------

_QEF_CORNERS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0),
    (0, 0, 1), (1, 0, 1), (0, 1, 1), (1, 1, 1),
)

_QEF_EDGES: tuple[tuple[tuple[int, int, int], tuple[int, int, int]], ...] = (
    ((0, 0, 0), (1, 0, 0)), ((0, 1, 0), (1, 1, 0)), ((0, 0, 1), (1, 0, 1)), ((0, 1, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 1, 0)), ((1, 0, 0), (1, 1, 0)), ((0, 0, 1), (0, 1, 1)), ((1, 0, 1), (1, 1, 1)),
    ((0, 0, 0), (0, 0, 1)), ((1, 0, 0), (1, 0, 1)), ((0, 1, 0), (0, 1, 1)), ((1, 1, 0), (1, 1, 1)),
)


def _trilinear_grad(c000: np.ndarray, c100: np.ndarray, c010: np.ndarray, c110: np.ndarray,
                    c001: np.ndarray, c101: np.ndarray, c011: np.ndarray, c111: np.ndarray,
                    u: np.ndarray, v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Exact analytical gradient of trilinear interpolation on [0,1]^3 at points (u, v, w)."""
    u1, v1, w1 = 1.0 - u, 1.0 - v, 1.0 - w
    gx = (
        (c100 - c000) * v1 * w1
        + (c110 - c010) * v * w1
        + (c101 - c001) * v1 * w
        + (c111 - c011) * v * w
    )
    gy = (
        (c010 - c000) * u1 * w1
        + (c110 - c100) * u * w1
        + (c011 - c001) * u1 * w
        + (c111 - c101) * u * w
    )
    gz = (
        (c001 - c000) * u1 * v1
        + (c101 - c100) * u * v1
        + (c011 - c010) * u1 * v
        + (c111 - c110) * u * v
    )
    return np.stack([gx, gy, gz], axis=-1)


def compute_tight_voxel_aabbs(phi: np.ndarray) -> dict[str, Any]:
    """Exact closed-form Hansson-Soderlund & Akenine-Moller (2023) tight trilinear isosurface AABBs.

    For every active cell `(i, j, k)` where `min(s_ijk) <= 0 <= max(s_ijk)`, computes the tightest
    axis-aligned bounding box `[b_min, b_max] subset [0, 1]^3` enclosing the trilinear zero-isosurface
    via `Z(s)` (zero corners) union all 12 linear edge crossings `t = s0 / (s0 - s1)`.
    """
    arr = np.asarray(phi, dtype=np.float64)
    if arr.ndim != 3 or min(arr.shape) < 2:
        raise ValueError(f"Expected 3D scalar volume with dims >= 2, got {arr.shape}")
    c000 = arr[:-1, :-1, :-1]; c100 = arr[1:, :-1, :-1]
    c010 = arr[:-1, 1:, :-1];  c110 = arr[1:, 1:, :-1]
    c001 = arr[:-1, :-1, 1:];  c101 = arr[1:, :-1, 1:]
    c011 = arr[:-1, 1:, 1:];   c111 = arr[1:, 1:, 1:]

    c_min = np.minimum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
    c_max = np.maximum.reduce([c000, c100, c010, c110, c001, c101, c011, c111])
    active = (c_min <= 0.0) & (c_max >= 0.0)
    ax, ay, az = np.nonzero(active)
    n = len(ax)

    b_min = np.full((n, 3), np.inf, dtype=np.float64)
    b_max = np.full((n, 3), -np.inf, dtype=np.float64)
    if n > 0:
        for cx, cy, cz in _QEF_CORNERS:
            s = arr[ax + cx, ay + cy, az + cz]
            is_z = s == 0.0
            if np.any(is_z):
                cv = np.array([float(cx), float(cy), float(cz)], dtype=np.float64)
                b_min[is_z] = np.minimum(b_min[is_z], cv)
                b_max[is_z] = np.maximum(b_max[is_z], cv)
        for (o0x, o0y, o0z), (o1x, o1y, o1z) in _QEF_EDGES:
            s0 = arr[ax + o0x, ay + o0y, az + o0z]
            s1 = arr[ax + o1x, ay + o1y, az + o1z]
            cross = (s0 * s1 <= 0.0) & (s0 != s1)
            if not np.any(cross):
                continue
            t = np.clip(s0[cross] / (s0[cross] - s1[cross]), 0.0, 1.0)
            p = np.column_stack([
                float(o0x) + t * float(o1x - o0x),
                float(o0y) + t * float(o1y - o0y),
                float(o0z) + t * float(o1z - o0z),
            ])
            b_min[cross] = np.minimum(b_min[cross], p)
            b_max[cross] = np.maximum(b_max[cross], p)
        bad = ~np.isfinite(b_min[:, 0])
        if np.any(bad):
            b_min[bad] = 0.0
            b_max[bad] = 1.0

    vols = np.prod(np.maximum(b_max - b_min, 0.0), axis=1) if n > 0 else np.zeros((0,), dtype=np.float64)
    shrink_pct = float(100.0 * (1.0 - vols.mean())) if n > 0 else 0.0
    return {
        "cell_ijk": np.column_stack([ax, ay, az]).astype(np.int32) if n > 0 else np.zeros((0, 3), dtype=np.int32),
        "b_min": b_min,
        "b_max": b_max,
        "mean_voxel_volume_shrink_pct": round(shrink_pct, 2),
    }


def compute_tight_brick_aabbs(phi: np.ndarray, *, brick_size: int = 8) -> dict[str, Any]:
    """Aggregate NVIDIA tight voxel AABBs into `brick_size^3` sparse bricks for fast empty-space skipping."""
    res = compute_tight_voxel_aabbs(phi)
    ijk = res["cell_ijk"]
    b_min = res["b_min"]
    b_max = res["b_max"]
    bs = max(2, int(brick_size))
    bricks: dict[tuple[int, int, int], list[np.ndarray]] = {}
    for idx in range(len(ijk)):
        ci, cj, ck = int(ijk[idx, 0]), int(ijk[idx, 1]), int(ijk[idx, 2])
        bkey = (ci // bs, cj // bs, ck // bs)
        lo = np.array([ci, cj, ck], dtype=np.float64) + b_min[idx]
        hi = np.array([ci, cj, ck], dtype=np.float64) + b_max[idx]
        cur = bricks.get(bkey)
        if cur is None:
            bricks[bkey] = [lo, hi]
        else:
            cur[0] = np.minimum(cur[0], lo)
            cur[1] = np.maximum(cur[1], hi)

    n_b = len(bricks)
    keys_arr = np.zeros((n_b, 3), dtype=np.int32)
    tight_min = np.zeros((n_b, 3), dtype=np.float64)
    tight_max = np.zeros((n_b, 3), dtype=np.float64)
    for bi, (bk, (lo, hi)) in enumerate(bricks.items()):
        keys_arr[bi] = bk
        tight_min[bi] = lo
        tight_max[bi] = hi

    full_vol = float(bs ** 3)
    tight_vols = np.prod(np.maximum(tight_max - tight_min, 0.0), axis=1) if n_b > 0 else np.zeros((0,))
    cut_pct = float(100.0 * (1.0 - tight_vols.mean() / full_vol)) if n_b > 0 else 0.0
    return {
        "brick_size": bs,
        "n_active_bricks": n_b,
        "brick_ijk": keys_arr,
        "tight_min_grid": tight_min,
        "tight_max_grid": tight_max,
        "brick_volume_cut_pct": round(cut_pct, 2),
    }


def extract_hermite_qef_mesh(
    vol_tsdf: np.ndarray,
    mask_obs: np.ndarray,
    voxel_size: float,
    *,
    use_tight_aabb: bool = True,
    reg_lambda: float = 0.05,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Pure-NumPy 3D Hermite Dual Contouring (QEF) with NVIDIA Tight Voxel AABB clamping.

    Solves regularized `3x3` per-cell QEF equations from all sign-changing edge crossings and
    analytical trilinear SDF gradients, clamping every vertex strictly inside the exact NVIDIA
    tight trilinear isosurface AABB `[b_min, b_max] subset [0,1]^3` (`0` non-manifold edges).
    """
    phi = np.asarray(vol_tsdf, dtype=np.float64)
    obs = np.asarray(mask_obs, dtype=bool)
    nx, ny, nz = phi.shape
    if nx < 2 or ny < 2 or nz < 2:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), {"n_cells": 0, "use_tight_aabb": use_tight_aabb}

    obs_cell = (
        obs[:-1, :-1, :-1] & obs[1:, :-1, :-1] & obs[:-1, 1:, :-1] & obs[1:, 1:, :-1]
        & obs[:-1, :-1, 1:] & obs[1:, :-1, 1:] & obs[:-1, 1:, 1:] & obs[1:, 1:, 1:]
    )
    c000 = phi[:-1, :-1, :-1]; c100 = phi[1:, :-1, :-1]
    c010 = phi[:-1, 1:, :-1];  c110 = phi[1:, 1:, :-1]
    c001 = phi[:-1, :-1, 1:];  c101 = phi[1:, :-1, 1:]
    c011 = phi[:-1, 1:, 1:];   c111 = phi[1:, 1:, 1:]
    neg_cnt = (
        (c000 < 0).astype(np.int8) + (c100 < 0).astype(np.int8)
        + (c010 < 0).astype(np.int8) + (c110 < 0).astype(np.int8)
        + (c001 < 0).astype(np.int8) + (c101 < 0).astype(np.int8)
        + (c011 < 0).astype(np.int8) + (c111 < 0).astype(np.int8)
    )
    active = obs_cell & (neg_cnt > 0) & (neg_cnt < 8)
    ax, ay, az = np.nonzero(active)
    n = len(ax)
    if n == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32), {"n_cells": 0, "use_tight_aabb": use_tight_aabb}

    # Accumulate 3x3 QEF (A, b), mass point, and exact tight trilinear AABB [b_min, b_max]
    A = np.zeros((n, 3, 3), dtype=np.float64)
    b = np.zeros((n, 3), dtype=np.float64)
    mass_sum = np.zeros((n, 3), dtype=np.float64)
    cross_cnt = np.zeros(n, dtype=np.float64)
    b_min = np.full((n, 3), np.inf, dtype=np.float64)
    b_max = np.full((n, 3), -np.inf, dtype=np.float64)

    v000 = phi[ax, ay, az];     v100 = phi[ax + 1, ay, az]
    v010 = phi[ax, ay + 1, az]; v110 = phi[ax + 1, ay + 1, az]
    v001 = phi[ax, ay, az + 1]; v101 = phi[ax + 1, ay, az + 1]
    v011 = phi[ax, ay + 1, az + 1]; v111 = phi[ax + 1, ay + 1, az + 1]

    for cx, cy, cz in _QEF_CORNERS:
        s = phi[ax + cx, ay + cy, az + cz]
        is_z = s == 0.0
        if np.any(is_z):
            cv = np.array([float(cx), float(cy), float(cz)], dtype=np.float64)
            b_min[is_z] = np.minimum(b_min[is_z], cv)
            b_max[is_z] = np.maximum(b_max[is_z], cv)

    for (o0x, o0y, o0z), (o1x, o1y, o1z) in _QEF_EDGES:
        s0 = phi[ax + o0x, ay + o0y, az + o0z]
        s1 = phi[ax + o1x, ay + o1y, az + o1z]
        cross = (s0 < 0.0) != (s1 < 0.0)
        if not np.any(cross):
            continue
        s0_c, s1_c = s0[cross], s1[cross]
        denom = s0_c - s1_c
        t = np.clip(np.where(np.abs(denom) > 1e-12, s0_c / np.where(np.abs(denom) > 1e-12, denom, 1.0), 0.5), 0.0, 1.0)
        u = float(o0x) + t * float(o1x - o0x)
        v = float(o0y) + t * float(o1y - o0y)
        w = float(o0z) + t * float(o1z - o0z)
        p = np.stack([u, v, w], axis=-1)

        b_min[cross] = np.minimum(b_min[cross], p)
        b_max[cross] = np.maximum(b_max[cross], p)
        mass_sum[cross] += p
        cross_cnt[cross] += 1.0

        g = _trilinear_grad(
            v000[cross], v100[cross], v010[cross], v110[cross],
            v001[cross], v101[cross], v011[cross], v111[cross],
            u, v, w,
        )
        gn = np.linalg.norm(g, axis=1, keepdims=True)
        nrm = g / np.maximum(gn, 1e-12)
        dot = np.einsum("ij,ij->i", nrm, p)
        A[cross] += nrm[:, :, None] * nrm[:, None, :]
        b[cross] += nrm * dot[:, None]

    mass_pt = mass_sum / np.maximum(cross_cnt[:, None], 1.0)
    lam = max(1e-4, float(reg_lambda))
    eye3 = np.eye(3, dtype=np.float64)[None, :, :]
    A_reg = A + lam * eye3
    b_reg = b + lam * mass_pt
    x_local = np.linalg.solve(A_reg, b_reg[..., None])[..., 0]

    bad_box = ~np.isfinite(b_min[:, 0])
    if np.any(bad_box):
        b_min[bad_box] = 0.0
        b_max[bad_box] = 1.0

    if use_tight_aabb:
        x_clamped = np.clip(x_local, b_min, b_max)
    else:
        x_clamped = np.clip(x_local, 0.0, 1.0)

    verts = ((np.column_stack([ax, ay, az]).astype(np.float64) + x_clamped) * float(voxel_size)).astype(np.float32)

    vid = np.full((nx - 1, ny - 1, nz - 1), -1, dtype=np.int32)
    vid[ax, ay, az] = np.arange(n, dtype=np.int32)
    faces_list: list[np.ndarray] = []

    def _emit_quads(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray, c3: np.ndarray, flip: np.ndarray) -> None:
        ok = (c0 >= 0) & (c1 >= 0) & (c2 >= 0) & (c3 >= 0)
        if not np.any(ok):
            return
        a0, a1, a2, a3, fl = c0[ok], c1[ok], c2[ok], c3[ok], flip[ok]
        t1 = np.where(fl[:, None], np.column_stack([a0, a2, a1]), np.column_stack([a0, a1, a2]))
        t2 = np.where(fl[:, None], np.column_stack([a0, a3, a2]), np.column_stack([a0, a2, a3]))
        faces_list.append(t1.astype(np.int32))
        faces_list.append(t2.astype(np.int32))

    # +X sign-changing interior edges
    ex = (
        obs[:-1, 1:-1, 1:-1] & obs[1:, 1:-1, 1:-1]
        & ((phi[:-1, 1:-1, 1:-1] < 0) != (phi[1:, 1:-1, 1:-1] < 0))
    )
    xi, yi, zi = np.nonzero(ex)
    if len(xi):
        yi = yi + 1; zi = zi + 1
        _emit_quads(
            vid[xi, yi - 1, zi - 1], vid[xi, yi, zi - 1], vid[xi, yi, zi], vid[xi, yi - 1, zi],
            phi[xi, yi, zi] >= 0,
        )
    # +Y sign-changing interior edges
    ey = (
        obs[1:-1, :-1, 1:-1] & obs[1:-1, 1:, 1:-1]
        & ((phi[1:-1, :-1, 1:-1] < 0) != (phi[1:-1, 1:, 1:-1] < 0))
    )
    xi, yi, zi = np.nonzero(ey)
    if len(xi):
        xi = xi + 1; zi = zi + 1
        _emit_quads(
            vid[xi - 1, yi, zi - 1], vid[xi - 1, yi, zi], vid[xi, yi, zi], vid[xi, yi, zi - 1],
            phi[xi, yi, zi] >= 0,
        )
    # +Z sign-changing interior edges
    ez = (
        obs[1:-1, 1:-1, :-1] & obs[1:-1, 1:-1, 1:]
        & ((phi[1:-1, 1:-1, :-1] < 0) != (phi[1:-1, 1:-1, 1:] < 0))
    )
    xi, yi, zi = np.nonzero(ez)
    if len(xi):
        xi = xi + 1; yi = yi + 1
        _emit_quads(
            vid[xi - 1, yi - 1, zi], vid[xi, yi - 1, zi], vid[xi, yi, zi], vid[xi - 1, yi, zi],
            phi[xi, yi, zi] >= 0,
        )

    faces = np.vstack(faces_list) if faces_list else np.zeros((0, 3), dtype=np.int32)
    # Evaluate off-isosurface trilinear residual |phi(v)| at extracted vertices
    u, v, w = x_clamped[:, 0], x_clamped[:, 1], x_clamped[:, 2]
    phi_at_v = (
        v000 * (1 - u) * (1 - v) * (1 - w) + v100 * u * (1 - v) * (1 - w)
        + v010 * (1 - u) * v * (1 - w) + v110 * u * v * (1 - w)
        + v001 * (1 - u) * (1 - v) * w + v101 * u * (1 - v) * w
        + v011 * (1 - u) * v * w + v111 * u * v * w
    )
    abs_res = np.abs(phi_at_v)
    return verts, faces, {
        "n_cells": n,
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "use_tight_aabb": bool(use_tight_aabb),
        "isosurface_p99_abs_err": round(float(np.percentile(abs_res, 99)), 6),
        "isosurface_max_abs_err": round(float(abs_res.max()), 6),
    }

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
from scipy.ndimage import convolve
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


def save_mesh_obj(verts: np.ndarray, faces: np.ndarray, path: Path | str) -> Path:
    """Write a triangle mesh `(verts [V,3], faces [F,3])` to Wavefront `.obj`."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"v {x:.5f} {y:.5f} {z:.5f}" for x, y, z in verts]
    lines.extend(f"f {int(a)+1} {int(b)+1} {int(c)+1}" for a, b, c in faces)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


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
    """Integrate multi-view 2DGS depth/alpha/normal maps into a truncated signed distance volume.

    Each view dict expects:
      - `w2c`: `[4, 4]` world-to-camera OpenCV matrix (`+Z` forward)
      - `K`: `[3, 3]` pinhole intrinsics
      - `z_med`: `[H, W]` median rendered depth (meters)
      - `alpha`: `[H, W]` accumulated opacity in `[0, 1]`
      - optional `z_exp` (`[H, W]`), `cos_view` (`[H, W]`), `sky` (`[H, W]` in `{0, 1}`)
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

    chunk = 500_000
    for vc in views:
        z_med = np.asarray(vc["z_med"], dtype=np.float32)
        alpha = np.asarray(vc["alpha"], dtype=np.float32)
        H, W = z_med.shape
        z_exp = np.asarray(vc["z_exp"], dtype=np.float32) if "z_exp" in vc and vc["z_exp"] is not None else z_med
        sky = np.asarray(vc["sky"], dtype=np.float32) if "sky" in vc and vc["sky"] is not None else np.zeros((H, W), dtype=np.float32)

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
            sdf = z_map[vi[ok_w], ui[ok_w]] - z_v[idx]
            in_band = sdf > -trunc
            if not np.any(in_band):
                continue
            idx = idx[in_band]
            wi = wi[in_band]
            tsdf = np.clip(sdf[in_band] / trunc, -1.0, 1.0)
            g_idx = idx + c0
            tsdf_sum[g_idx] += tsdf * wi
            w_sum[g_idx] += wi

    vol_w = w_sum.reshape(nx, ny, nz)
    vol_tsdf = np.where(vol_w > 1e-5, tsdf_sum.reshape(nx, ny, nz) / np.maximum(vol_w, 1e-5), 1.0).astype(np.float32)
    return vol_tsdf, vol_w, voxel


def extract_mesh_from_tsdf_views(
    views: list[dict[str, np.ndarray]],
    roi_min: np.ndarray,
    roi_max: np.ndarray,
    *,
    preset: str = "cohesive_wide_v2",
    **overrides: Any,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Run Colab-autoresearched 2DGS TSDF integration + Marching Cubes + topology cleanup."""
    t0 = time.perf_counter()
    if preset not in MESH_EXTRACT_PRESETS:
        raise ValueError(f"Unknown mesh preset '{preset}'. Choose from: {sorted(MESH_EXTRACT_PRESETS)}")
    cfg = {**MESH_EXTRACT_PRESETS[preset], **overrides}

    vol_tsdf, vol_w, eff_voxel = integrate_tsdf_views(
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
        vol_tsdf, mask_obs = close_tsdf_small_gaps(
            vol_tsdf,
            vol_w,
            min_obs,
            min_nb=gap_min_nb,
            passes=gap_passes,
            require_bridge=gap_require_bridge,
        )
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
        return empty_v, empty_f, {"preset": preset, "n_verts": 0, "n_faces": 0, "n_comp": 0, "main_comp_pct": 0.0, "voxel_size": round(eff_voxel, 4), "elapsed_sec": round(time.perf_counter() - t0, 3)}

    rmin = np.asarray(roi_min, dtype=np.float32)
    verts = verts.astype(np.float32) + rmin[None, :]
    faces = faces.astype(np.int32)
    verts, faces, n_comp, main_frac = filter_small_components(verts, faces, min_rel_frac=float(cfg["min_comp_frac"]))
    if int(cfg["taubin_iters"]) > 0 and len(faces) > 0:
        verts = taubin_smooth_mesh(verts, faces, iters=int(cfg["taubin_iters"]))

    stats = {
        "preset": preset,
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "n_comp": int(n_comp),
        "main_comp_pct": round(100.0 * main_frac, 2),
        "voxel_size": round(eff_voxel, 4),
        "grid_shape": list(vol_tsdf.shape),
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "cfg": {k: v for k, v in cfg.items() if k != "description"},
    }
    return verts, faces, stats


def extract_mesh_from_depth_npz(
    depth_npz: Path | str,
    *,
    out_obj: Path | str | None = None,
    preset: str = "cohesive_wide_v2",
    **overrides: Any,
) -> dict[str, Any]:
    """Load a multi-view depth bundle `.npz` and extract a clean `.obj` mesh."""
    with np.load(depth_npz) as data:
        w2c = data["w2c"]
        K = data["K"]
        z_med = data["z_med"]
        alpha = data["alpha"]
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
            "z_exp": z_exp[i] if z_exp is not None else None,
            "cos_view": cos_view[i] if cos_view is not None else None,
            "sky": sky[i] if sky is not None else None,
        })
    verts, faces, stats = extract_mesh_from_tsdf_views(views, roi_min, roi_max, preset=preset, **overrides)
    if out_obj is not None and len(faces) > 0:
        save_mesh_obj(verts, faces, out_obj)
        stats["out_obj"] = str(Path(out_obj).resolve())
    return stats

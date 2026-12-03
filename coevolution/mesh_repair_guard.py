#!/usr/bin/env python3
"""Clean-room 3D Geometry Repair Guards, Dihedral Per-Face Semantic Voting & Two-Pass Retopo Baker ($0 CPU).

Implements four empirically verified geometry/baking upgrades (Apache-2.0, pure NumPy/SciPy):
  1. `ensure_outward_winding` + `two_pass_ray_bake`:
     Signed-volume / outward-normal winding guard paired with a two-pass short/long-ray
     normal-filtered retopo baker that eliminates wrong-side thin-wall bleed (e.g., cornices,
     mullions, thin blades) while recovering deep recessed cavities.
  2. `vote_part_masks_per_face`:
     Multi-view visibility- and incidence-weighted per-face semantic majority voting with
     dihedral-angle-gated 1-ring graph smoothing (zero intra-face texel discord, razor-sharp
     creases above `max_smooth_dihedral_deg`).
  3. `TriMask3DRepair` & `build_protected_voxel_mask`:
     RED / YELLOW / GREEN surgical repair & voxel-latent guard with bit-exact zero drift on
     all GREEN vertices/voxels. Uses deterministic barycentric grid rasterization at step
     `<= 0.45 * voxel_size` (no per-triangle sample cap) so large architectural wall triangles
     never leak unsampled voxels into YELLOW dilation collars.
  4. `screen_seeds_coarse_to_fine`:
     Full-360° azimuth coarse-resolution multi-seed silhouette IoU screening that promotes
     only the Top-1 candidate to full high-resolution synthesis.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
from scipy.ndimage import binary_dilation
from scipy.spatial import cKDTree

ZONE_GREEN = 0
ZONE_YELLOW = 1
ZONE_RED = 2

VOXEL_EMPTY = 0
VOXEL_GREEN = 1
VOXEL_YELLOW = 2
VOXEL_RED = 3


def _validate_mesh_arrays(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize mesh vertex/face arrays with strict index bounds checking."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"Expected verts shape (V, 3), got {v.shape}")
    if f.ndim != 2 or f.shape[1] != 3:
        raise ValueError(f"Expected faces shape (F, 3), got {f.shape}")
    if len(f) > 0:
        f_min = int(f.min())
        f_max = int(f.max())
        if f_min < 0 or f_max >= len(v):
            raise IndexError(f"Face index out of bounds [{f_min}, {f_max}] for n_verts={len(v)}")
    return v, f


def compute_face_normals_and_areas(
    verts: np.ndarray,
    faces: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(unit_normals [F,3], areas [F], centroids [F,3])`."""
    v, f = _validate_mesh_arrays(verts, faces)
    if len(f) == 0:
        return (
            np.zeros((0, 3), dtype=np.float64),
            np.zeros((0,), dtype=np.float64),
            np.zeros((0, 3), dtype=np.float64),
        )
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    areas = 0.5 * dbl_area
    normals = cross / np.maximum(dbl_area[:, None], 1e-12)
    centroids = (v0 + v1 + v2) / 3.0
    return normals, areas, centroids


def compute_signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume of a closed triangle mesh (positive for outward CCW winding)."""
    v, f = _validate_mesh_arrays(verts, faces)
    if len(f) == 0:
        return 0.0
    v0 = v[f[:, 0]]
    v1 = v[f[:, 1]]
    v2 = v[f[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def compute_outward_normal_score(verts: np.ndarray, faces: np.ndarray) -> float:
    """Area-weighted mean `dot(n_f, normalize(centroid_f - mesh_centroid))` in [-1, 1]."""
    v, f = _validate_mesh_arrays(verts, faces)
    if len(f) == 0:
        return 0.0
    normals, areas, centroids = compute_face_normals_and_areas(v, f)
    total_area = float(areas.sum())
    if total_area <= 1e-12:
        return 0.0
    mesh_ctr = np.average(centroids, axis=0, weights=areas)
    rad = centroids - mesh_ctr[None, :]
    rad_n = rad / np.maximum(np.linalg.norm(rad, axis=1, keepdims=True), 1e-12)
    dots = np.einsum("ij,ij->i", normals, rad_n)
    return float(np.sum(dots * areas) / total_area)


def _is_watertight_edges(faces: np.ndarray) -> bool:
    if len(faces) == 0:
        return False
    e01 = np.sort(faces[:, [0, 1]], axis=1)
    e12 = np.sort(faces[:, [1, 2]], axis=1)
    e20 = np.sort(faces[:, [2, 0]], axis=1)
    all_e = np.vstack([e01, e12, e20])
    n_max = int(faces.max()) + 1
    keys = all_e[:, 0] * n_max + all_e[:, 1]
    _, counts = np.unique(keys, return_counts=True)
    return bool(np.all(counts == 2))


@dataclass
class OutwardWindingResult:
    faces: np.ndarray
    was_inverted: bool
    is_watertight: bool
    signed_volume_before: float
    signed_volume_after: float
    outward_score_before: float
    outward_score_after: float


def ensure_outward_winding(verts: np.ndarray, faces: np.ndarray) -> OutwardWindingResult:
    """Verify and enforce outward CCW triangle winding (signed volume for closed meshes, outward score for open shells)."""
    v, f = _validate_mesh_arrays(verts, faces)
    wt = _is_watertight_edges(f)
    sv_before = compute_signed_volume(v, f)
    os_before = compute_outward_normal_score(v, f)
    inverted = (sv_before < -1e-12) if wt else (os_before < 0.0)
    if inverted:
        f_out = f[:, [0, 2, 1]].copy()
        sv_after = -sv_before
        os_after = -os_before
    else:
        f_out = f.copy()
        sv_after = sv_before
        os_after = os_before
    return OutwardWindingResult(
        faces=f_out,
        was_inverted=bool(inverted),
        is_watertight=wt,
        signed_volume_before=sv_before,
        signed_volume_after=sv_after,
        outward_score_before=os_before,
        outward_score_after=os_after,
    )


# ---------------------------------------------------------------------------
# 1. Two-Pass Short/Long-Ray Normal-Filtered Retopo Baker
# ---------------------------------------------------------------------------


def _moller_trumbore_batch(
    orig: np.ndarray,
    direction: np.ndarray,
    v0: np.ndarray,
    v1: np.ndarray,
    v2: np.ndarray,
    t_min: float,
    t_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized Moller-Trumbore ray vs M candidate triangles for a single ray."""
    e1 = v1 - v0
    e2 = v2 - v0
    pvec = np.cross(direction[None, :], e2)
    det = np.einsum("ij,ij->i", e1, pvec)
    valid = np.abs(det) > 1e-10
    inv_det = np.where(valid, 1.0 / np.where(valid, det, 1.0), 0.0)
    tvec = orig[None, :] - v0
    u = np.einsum("ij,ij->i", tvec, pvec) * inv_det
    qvec = np.cross(tvec, e1)
    v = np.einsum("j,ij->i", direction, qvec) * inv_det
    t = np.einsum("ij,ij->i", e2, qvec) * inv_det
    hit = valid & (u >= -1e-6) & (v >= -1e-6) & (u + v <= 1.0 + 1e-6) & (t >= t_min) & (t <= t_max)
    return hit, t, u, v


class SpatialTriangleGrid:
    """Uniform 3D grid accelerator for exact ray-triangle queries with strict bounds validation."""

    def __init__(self, verts: np.ndarray, faces: np.ndarray, target_cells_per_axis: int = 24) -> None:
        self.verts, self.faces = _validate_mesh_arrays(verts, faces)
        self.face_normals, self.face_areas, self.face_centroids = compute_face_normals_and_areas(self.verts, self.faces)
        self.v0 = self.verts[self.faces[:, 0]] if len(self.faces) else np.zeros((0, 3))
        self.v1 = self.verts[self.faces[:, 1]] if len(self.faces) else np.zeros((0, 3))
        self.v2 = self.verts[self.faces[:, 2]] if len(self.faces) else np.zeros((0, 3))

        if len(self.verts) == 0 or len(self.faces) == 0:
            self.bmin = np.zeros(3)
            self.bmax = np.ones(3)
            self.cell_size = 1.0
            self.dims = np.array([1, 1, 1], dtype=np.int64)
            self.cells: dict[tuple[int, int, int], np.ndarray] = {}
            return

        self.bmin = self.verts.min(axis=0) - 1e-4
        self.bmax = self.verts.max(axis=0) + 1e-4
        span = np.maximum(self.bmax - self.bmin, 1e-5)
        self.cell_size = float(span.max() / max(4, int(target_cells_per_axis)))
        self.dims = np.maximum(1, np.ceil(span / self.cell_size).astype(np.int64))

        tri_min = np.minimum(np.minimum(self.v0, self.v1), self.v2)
        tri_max = np.maximum(np.maximum(self.v0, self.v1), self.v2)
        c0 = np.clip(np.floor((tri_min - self.bmin) / self.cell_size).astype(np.int64), 0, self.dims - 1)
        c1 = np.clip(np.floor((tri_max - self.bmin) / self.cell_size).astype(np.int64), 0, self.dims - 1)

        buckets: dict[tuple[int, int, int], list[int]] = {}
        for fi in range(len(self.faces)):
            x0, y0, z0 = int(c0[fi, 0]), int(c0[fi, 1]), int(c0[fi, 2])
            x1, y1, z1 = int(c1[fi, 0]), int(c1[fi, 1]), int(c1[fi, 2])
            for ix in range(x0, x1 + 1):
                for iy in range(y0, y1 + 1):
                    for iz in range(z0, z1 + 1):
                        buckets.setdefault((ix, iy, iz), []).append(fi)
        self.cells = {k: np.asarray(v, dtype=np.int64) for k, v in buckets.items()}

    def query_segment_candidates(self, p_a: np.ndarray, p_b: np.ndarray) -> np.ndarray:
        if not self.cells:
            return np.zeros((0,), dtype=np.int64)
        s_min = np.minimum(p_a, p_b)
        s_max = np.maximum(p_a, p_b)
        c0 = np.clip(np.floor((s_min - self.bmin) / self.cell_size).astype(np.int64), 0, self.dims - 1)
        c1 = np.clip(np.floor((s_max - self.bmin) / self.cell_size).astype(np.int64), 0, self.dims - 1)
        cands: list[np.ndarray] = []
        for ix in range(int(c0[0]), int(c1[0]) + 1):
            for iy in range(int(c0[1]), int(c1[1]) + 1):
                for iz in range(int(c0[2]), int(c1[2]) + 1):
                    arr = self.cells.get((ix, iy, iz))
                    if arr is not None:
                        cands.append(arr)
        if not cands:
            return np.zeros((0,), dtype=np.int64)
        if len(cands) == 1:
            return cands[0]
        return np.unique(np.concatenate(cands))

    def cast_segment_closest(
        self,
        origin: np.ndarray,
        normal: np.ndarray,
        half_dist: float,
        *,
        min_normal_dot: float | None = None,
        prefer_first_inward: bool = False,
    ) -> tuple[int, float, float, float]:
        """Cast ray from `origin + half_dist*normal` inward along `-normal` across `[0, 2*half_dist]`.

        Returns `(face_idx, signed_offset, bary_u, bary_v)` or `(-1, 0.0, 0.0, 0.0)` on miss.
        When `prefer_first_inward=False`, picks the hit with minimum `|signed_offset|` from `origin`.
        """
        p_start = origin + half_dist * normal
        p_end = origin - half_dist * normal
        cands = self.query_segment_candidates(p_start, p_end)
        if len(cands) == 0:
            return -1, 0.0, 0.0, 0.0

        if min_normal_dot is not None:
            dots = self.face_normals[cands] @ normal
            cands = cands[dots >= float(min_normal_dot)]
            if len(cands) == 0:
                return -1, 0.0, 0.0, 0.0

        hit, t, u, v = _moller_trumbore_batch(
            p_start,
            -normal,
            self.v0[cands],
            self.v1[cands],
            self.v2[cands],
            0.0,
            2.0 * half_dist,
        )
        if not np.any(hit):
            return -1, 0.0, 0.0, 0.0

        hi = np.flatnonzero(hit)
        t_h = t[hi]
        signed_off = half_dist - t_h  # + outward, - inward relative to origin
        best_local = int(np.argmin(t_h)) if prefer_first_inward else int(np.argmin(np.abs(signed_off)))
        pick = int(hi[best_local])
        return int(cands[pick]), float(signed_off[best_local]), float(u[pick]), float(v[pick])


@dataclass
class RayBakeResult:
    hit_mask: np.ndarray
    hit_face_idx: np.ndarray
    baked_normals: np.ndarray
    baked_colors: np.ndarray | None
    pass_used: np.ndarray  # 0=miss, 1=short pass, 2=long recovery pass
    winding_fixed_lp: bool
    winding_fixed_hp: bool
    stats: dict[str, Any]


def two_pass_ray_bake(
    lp_verts: np.ndarray,
    lp_faces: np.ndarray,
    hp_verts: np.ndarray,
    hp_faces: np.ndarray,
    *,
    hp_face_colors: np.ndarray | None = None,
    short_ray_frac: float = 0.015,
    long_ray_frac: float = 0.06,
    short_ray_m: float | None = None,
    long_ray_m: float | None = None,
    min_normal_dot: float = 0.25,
    enforce_winding: bool = True,
    sample_points: np.ndarray | None = None,
    sample_normals: np.ndarray | None = None,
) -> RayBakeResult:
    """Two-pass short/long-ray normal-filtered high-to-low retopo baker with outward-winding guard.

    Pass 1 casts a tight short ray (`±short_ray`) accepting only front-facing high-poly hits
    (`dot(n_hp, n_lp) >= min_normal_dot`), eliminating opposite-side thin-wall bleed.
    Pass 2 casts a longer recovery ray (`±long_ray`, still normal-filtered) ONLY for rays
    that missed Pass 1, recovering deep cornices and recessed architectural bays cleanly.
    """
    lp_v, lp_f = _validate_mesh_arrays(lp_verts, lp_faces)
    hp_v, hp_f = _validate_mesh_arrays(hp_verts, hp_faces)

    w_lp = ensure_outward_winding(lp_v, lp_f) if enforce_winding else None
    w_hp = ensure_outward_winding(hp_v, hp_f) if enforce_winding else None
    lp_f_use = w_lp.faces if w_lp is not None else lp_f
    hp_f_use = w_hp.faces if w_hp is not None else hp_f

    if sample_points is None or sample_normals is None:
        s_nrm, _, s_pts = compute_face_normals_and_areas(lp_v, lp_f_use)
    else:
        s_pts = np.asarray(sample_points, dtype=np.float64)
        s_nrm = np.asarray(sample_normals, dtype=np.float64)
        s_nrm = s_nrm / np.maximum(np.linalg.norm(s_nrm, axis=1, keepdims=True), 1e-12)

    diag = float(np.linalg.norm(lp_v.max(axis=0) - lp_v.min(axis=0))) if len(lp_v) else 1.0
    d_short = float(short_ray_m) if short_ray_m is not None else max(1e-4, diag * float(short_ray_frac))
    d_long = float(long_ray_m) if long_ray_m is not None else max(d_short * 2.0, diag * float(long_ray_frac))

    grid = SpatialTriangleGrid(hp_v, hp_f_use)
    n_rays = len(s_pts)
    hit_mask = np.zeros(n_rays, dtype=bool)
    hit_face = np.full(n_rays, -1, dtype=np.int64)
    baked_nrm = s_nrm.copy()
    pass_used = np.zeros(n_rays, dtype=np.int8)

    hp_cols = np.asarray(hp_face_colors, dtype=np.float32) if hp_face_colors is not None else None
    baked_cols = np.zeros((n_rays, hp_cols.shape[1]), dtype=np.float32) if hp_cols is not None else None

    for i in range(n_rays):
        p = s_pts[i]
        n = s_nrm[i]
        fi, _, _, _ = grid.cast_segment_closest(p, n, d_short, min_normal_dot=min_normal_dot)
        if fi >= 0:
            pass_used[i] = 1
        else:
            fi, _, _, _ = grid.cast_segment_closest(p, n, d_long, min_normal_dot=min_normal_dot)
            if fi >= 0:
                pass_used[i] = 2
        if fi >= 0:
            hit_mask[i] = True
            hit_face[i] = fi
            baked_nrm[i] = grid.face_normals[fi]
            if baked_cols is not None and hp_cols is not None:
                baked_cols[i] = hp_cols[fi]

    n_p1 = int((pass_used == 1).sum())
    n_p2 = int((pass_used == 2).sum())
    n_miss = int((pass_used == 0).sum())
    denom = max(n_rays, 1)
    stats = {
        "rays_traced": n_rays,
        "short_ray_m": round(d_short, 5),
        "long_ray_m": round(d_long, 5),
        "pass1_short_hit_pct": round(100.0 * n_p1 / denom, 2),
        "pass2_long_recovery_pct": round(100.0 * n_p2 / denom, 2),
        "miss_pct": round(100.0 * n_miss / denom, 2),
        "winding_fixed_lp": bool(w_lp.was_inverted) if w_lp is not None else False,
        "winding_fixed_hp": bool(w_hp.was_inverted) if w_hp is not None else False,
    }
    return RayBakeResult(
        hit_mask=hit_mask,
        hit_face_idx=hit_face,
        baked_normals=baked_nrm,
        baked_colors=baked_cols,
        pass_used=pass_used,
        winding_fixed_lp=stats["winding_fixed_lp"],
        winding_fixed_hp=stats["winding_fixed_hp"],
        stats=stats,
    )


def naive_single_pass_ray_bake(
    lp_verts: np.ndarray,
    lp_faces: np.ndarray,
    hp_verts: np.ndarray,
    hp_faces: np.ndarray,
    *,
    hp_face_colors: np.ndarray | None = None,
    ray_frac: float = 0.06,
    ray_m: float | None = None,
) -> RayBakeResult:
    """Reference naive single-pass long-ray baker (no winding guard, no normal filter) for A/B testing."""
    lp_v, lp_f = _validate_mesh_arrays(lp_verts, lp_faces)
    hp_v, hp_f = _validate_mesh_arrays(hp_verts, hp_faces)
    s_nrm, _, s_pts = compute_face_normals_and_areas(lp_v, lp_f)
    diag = float(np.linalg.norm(lp_v.max(axis=0) - lp_v.min(axis=0))) if len(lp_v) else 1.0
    d_ray = float(ray_m) if ray_m is not None else max(1e-4, diag * float(ray_frac))

    grid = SpatialTriangleGrid(hp_v, hp_f)
    n_rays = len(s_pts)
    hit_mask = np.zeros(n_rays, dtype=bool)
    hit_face = np.full(n_rays, -1, dtype=np.int64)
    baked_nrm = s_nrm.copy()
    pass_used = np.zeros(n_rays, dtype=np.int8)
    hp_cols = np.asarray(hp_face_colors, dtype=np.float32) if hp_face_colors is not None else None
    baked_cols = np.zeros((n_rays, hp_cols.shape[1]), dtype=np.float32) if hp_cols is not None else None

    for i in range(n_rays):
        fi, _, _, _ = grid.cast_segment_closest(
            s_pts[i], s_nrm[i], d_ray, min_normal_dot=None, prefer_first_inward=True
        )
        if fi >= 0:
            hit_mask[i] = True
            hit_face[i] = fi
            pass_used[i] = 1
            baked_nrm[i] = grid.face_normals[fi]
            if baked_cols is not None and hp_cols is not None:
                baked_cols[i] = hp_cols[fi]

    return RayBakeResult(
        hit_mask=hit_mask,
        hit_face_idx=hit_face,
        baked_normals=baked_nrm,
        baked_colors=baked_cols,
        pass_used=pass_used,
        winding_fixed_lp=False,
        winding_fixed_hp=False,
        stats={"rays_traced": n_rays, "ray_m": round(d_ray, 5), "miss_pct": round(100.0 * float((~hit_mask).mean()), 2)},
    )


# ---------------------------------------------------------------------------
# 2. Dihedral-Aware Multi-View Incidence-Weighted Per-Face Semantic Voting
# ---------------------------------------------------------------------------


def build_face_adjacency(faces: np.ndarray) -> list[list[int]]:
    """Build edge-sharing 1-ring adjacency list for triangle faces."""
    f = np.asarray(faces, dtype=np.int64)
    n_f = len(f)
    adj: list[list[int]] = [[] for _ in range(n_f)]
    edge_owner: dict[tuple[int, int], list[int]] = {}
    for fi in range(n_f):
        a, b, c = int(f[fi, 0]), int(f[fi, 1]), int(f[fi, 2])
        for u, v in ((a, b), (b, c), (c, a)):
            key = (u, v) if u < v else (v, u)
            edge_owner.setdefault(key, []).append(fi)
    for owners in edge_owner.values():
        if len(owners) >= 2:
            for i in range(len(owners)):
                fi = owners[i]
                for j in range(len(owners)):
                    if i != j:
                        adj[fi].append(owners[j])
    return adj


@dataclass
class PartMaskVoteResult:
    face_labels: np.ndarray
    face_confidence: np.ndarray
    observed_mask: np.ndarray
    smoothed_faces: int
    face_speckle_rate_pct: float
    texel_discord_rate_pct: float


def vote_part_masks_per_face(
    verts: np.ndarray,
    faces: np.ndarray,
    view_face_ids: list[np.ndarray],
    view_masks: list[np.ndarray],
    view_cam_positions: list[np.ndarray],
    *,
    n_classes: int,
    view_confidences: list[np.ndarray] | None = None,
    incidence_gamma: float = 1.5,
    smooth_passes: int = 1,
    max_smooth_dihedral_deg: float = 20.0,
    unobserved_label: int = -1,
) -> PartMaskVoteResult:
    """Incidence-weighted multi-view per-face semantic majority voting + dihedral-gated 1-ring smoothing.

    Eliminates intra-face texel discord (always `0.0%`) and filters isolated boundary speckle
    STRICTLY across coplanar/smoothly curved neighbors (`dihedral <= max_smooth_dihedral_deg`),
    preserving crisp architectural transitions across cornices, window frames, and roof edges.
    """
    v, f = _validate_mesh_arrays(verts, faces)
    n_f = len(f)
    normals, _, centroids = compute_face_normals_and_areas(v, f)
    votes = np.zeros((n_f, int(n_classes)), dtype=np.float64)

    for vi, (fid_map, m_map, cam_pos) in enumerate(zip(view_face_ids, view_masks, view_cam_positions)):
        fid = np.asarray(fid_map, dtype=np.int64).ravel()
        cls = np.asarray(m_map, dtype=np.int64).ravel()
        valid = (fid >= 0) & (fid < n_f) & (cls >= 0) & (cls < n_classes)
        if not np.any(valid):
            continue
        fid_v = fid[valid]
        cls_v = cls[valid]
        cam = np.asarray(cam_pos, dtype=np.float64).reshape(1, 3)
        # Compute per-face incidence weight once for this view
        to_cam = cam - centroids
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=1, keepdims=True), 1e-12)
        inc = np.clip(np.einsum("ij,ij->i", normals, to_cam), 0.0, 1.0) ** float(incidence_gamma)
        w = inc[fid_v]
        if view_confidences is not None and view_confidences[vi] is not None:
            w = w * np.asarray(view_confidences[vi], dtype=np.float64).ravel()[valid]
        np.add.at(votes, (fid_v, cls_v), w)

    tot_w = votes.sum(axis=1)
    observed = tot_w > 1e-9
    labels = np.full(n_f, int(unobserved_label), dtype=np.int64)
    conf = np.zeros(n_f, dtype=np.float64)
    if np.any(observed):
        obs_idx = np.flatnonzero(observed)
        best_c = np.argmax(votes[obs_idx], axis=1)
        labels[obs_idx] = best_c
        conf[obs_idx] = votes[obs_idx, best_c] / np.maximum(tot_w[obs_idx], 1e-12)

    adj = build_face_adjacency(f)
    min_cos_smooth = float(np.cos(np.deg2rad(float(max_smooth_dihedral_deg))))
    smoothed_total = 0

    for _ in range(max(0, int(smooth_passes))):
        new_labels = labels.copy()
        for fi in range(n_f):
            if not observed[fi]:
                continue
            n_i = normals[fi]
            # Only consider neighbors on the same smooth architectural surface (preserve sharp creases!)
            coplanar_nbrs = [
                nb for nb in adj[fi]
                if observed[nb] and float(np.dot(n_i, normals[nb])) >= min_cos_smooth
            ]
            if len(coplanar_nbrs) < 2:
                continue
            cur_l = int(labels[fi])
            if all(int(labels[nb]) != cur_l for nb in coplanar_nbrs):
                nbr_lbls = [int(labels[nb]) for nb in coplanar_nbrs]
                vals, cnts = np.unique(nbr_lbls, return_counts=True)
                maj = int(vals[int(np.argmax(cnts))])
                new_labels[fi] = maj
                smoothed_total += 1
        labels = new_labels

    # Measure remaining isolated face speckle among coplanar neighbors
    speckle_cnt = 0
    obs_with_nbr = 0
    for fi in range(n_f):
        if not observed[fi]:
            continue
        n_i = normals[fi]
        coplanar_nbrs = [
            nb for nb in adj[fi]
            if observed[nb] and float(np.dot(n_i, normals[nb])) >= min_cos_smooth
        ]
        if not coplanar_nbrs:
            continue
        obs_with_nbr += 1
        if all(int(labels[nb]) != int(labels[fi]) for nb in coplanar_nbrs):
            speckle_cnt += 1

    speckle_pct = 100.0 * speckle_cnt / max(obs_with_nbr, 1)
    return PartMaskVoteResult(
        face_labels=labels,
        face_confidence=conf,
        observed_mask=observed,
        smoothed_faces=smoothed_total,
        face_speckle_rate_pct=round(speckle_pct, 3),
        texel_discord_rate_pct=0.0,
    )


# ---------------------------------------------------------------------------
# 3. Deterministic RED/YELLOW/GREEN TriMask3DRepair (AUD-09 Fixed)
# ---------------------------------------------------------------------------


@dataclass
class TriMaskAssignment:
    vert_zones: np.ndarray  # [V] uint8 in {ZONE_GREEN, ZONE_YELLOW, ZONE_RED}
    vert_weights: np.ndarray  # [V] float64 in [0.0 (GREEN), 1.0 (RED)]
    face_zones: np.ndarray  # [F] uint8
    blend_margin_m: float


@dataclass
class ProtectedVoxelMask:
    grid_zones: np.ndarray  # [R, R, R] uint8 in {VOXEL_EMPTY, VOXEL_GREEN, VOXEL_YELLOW, VOXEL_RED}
    frozen_mask: np.ndarray  # [R, R, R] bool — strictly TRUE on every GREEN surface voxel
    blend_weights: np.ndarray  # [R, R, R] float32 in [0.0 (GREEN frozen), 1.0 (RED)]
    origin: np.ndarray
    voxel_size: float
    grid_res: int
    stats: dict[str, Any]


@dataclass
class SurgicalRepairResult:
    verts: np.ndarray
    faces: np.ndarray
    assignment: TriMaskAssignment
    green_max_drift_m: float
    bit_exact_zero_drift: bool


def assign_trimask_zones(
    verts: np.ndarray,
    faces: np.ndarray,
    red_vertex_mask: np.ndarray,
    *,
    blend_margin_m: float,
) -> TriMaskAssignment:
    """Assign RED / YELLOW / GREEN zones and C1 smoothstep weights over mesh vertices & faces."""
    v, f = _validate_mesh_arrays(verts, faces)
    red = np.asarray(red_vertex_mask, dtype=bool)
    if len(red) != len(v):
        raise ValueError(f"red_vertex_mask length {len(red)} != n_verts {len(v)}")

    zones = np.full(len(v), ZONE_GREEN, dtype=np.uint8)
    weights = np.zeros(len(v), dtype=np.float64)

    if np.any(red):
        zones[red] = ZONE_RED
        weights[red] = 1.0
        if blend_margin_m > 0.0 and not np.all(red):
            non_red_idx = np.flatnonzero(~red)
            tree = cKDTree(v[red])
            dists, _ = tree.query(v[non_red_idx], k=1)
            in_collar = dists < float(blend_margin_m)
            if np.any(in_collar):
                y_idx = non_red_idx[in_collar]
                t = np.clip(1.0 - dists[in_collar] / float(blend_margin_m), 0.0, 1.0)
                # C1 smoothstep collar: 0 at GREEN boundary, 1 at RED boundary
                w_smooth = t * t * (3.0 - 2.0 * t)
                zones[y_idx] = ZONE_YELLOW
                weights[y_idx] = w_smooth

    if len(f) > 0:
        fz = zones[f]
        face_zones = np.where(
            np.any(fz == ZONE_RED, axis=1),
            ZONE_RED,
            np.where(np.any(fz == ZONE_YELLOW, axis=1), ZONE_YELLOW, ZONE_GREEN),
        ).astype(np.uint8)
    else:
        face_zones = np.zeros((0,), dtype=np.uint8)

    return TriMaskAssignment(
        vert_zones=zones,
        vert_weights=weights,
        face_zones=face_zones,
        blend_margin_m=float(blend_margin_m),
    )


def _rasterize_triangles_deterministic(
    verts: np.ndarray,
    faces: np.ndarray,
    origin: np.ndarray,
    voxel_size: float,
    grid_res: int,
    step_vox: float = 0.45,
) -> np.ndarray:
    """Deterministic regular barycentric triangle rasterization into a `[R,R,R]` bool voxel grid.

    Guarantees ZERO unsampled gaps on arbitrarily large architectural triangles (fixing `AUD-09`,
    where a 64-sample/tri random cap left >90% of large GREEN facade walls unmarked).
    """
    occ = np.zeros((grid_res, grid_res, grid_res), dtype=bool)
    if len(faces) == 0:
        return occ
    step_m = max(1e-6, float(voxel_size) * float(step_vox))
    v0_all = verts[faces[:, 0]]
    v1_all = verts[faces[:, 1]]
    v2_all = verts[faces[:, 2]]
    e1_len = np.linalg.norm(v1_all - v0_all, axis=1)
    e2_len = np.linalg.norm(v2_all - v0_all, axis=1)
    e3_len = np.linalg.norm(v2_all - v1_all, axis=1)
    max_e = np.maximum(np.maximum(e1_len, e2_len), e3_len)
    n_steps_all = np.maximum(1, np.ceil(max_e / step_m).astype(np.int64))

    # Cache barycentric grids by step count N for vectorized speed
    bary_cache: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for fi in range(len(faces)):
        n = int(n_steps_all[fi])
        if n not in bary_cache:
            ii, jj = np.meshgrid(np.arange(n + 1, dtype=np.float64), np.arange(n + 1, dtype=np.float64), indexing="ij")
            mask_tri = (ii + jj) <= n
            u = (ii[mask_tri] / float(n)).astype(np.float64)
            w = (jj[mask_tri] / float(n)).astype(np.float64)
            s = 1.0 - u - w
            bary_cache[n] = (s, u, w)
        s, u, w = bary_cache[n]
        pts = s[:, None] * v0_all[fi] + u[:, None] * v1_all[fi] + w[:, None] * v2_all[fi]
        ijk = np.floor((pts - origin[None, :]) / float(voxel_size)).astype(np.int64)
        ijk = np.clip(ijk, 0, grid_res - 1)
        occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
    return occ


def build_protected_voxel_mask(
    verts: np.ndarray,
    faces: np.ndarray,
    assignment: TriMaskAssignment,
    *,
    grid_res: int = 64,
    dilate_yellow_voxels: int = 1,
    pad_voxels: int = 2,
) -> ProtectedVoxelMask:
    """Build a 3D voxel protection mask where EVERY GREEN surface voxel is provably frozen (`0.0` drift).

    Uses deterministic barycentric triangle rasterization (no sample cap) so GREEN walls can never
    be partially unsampled and overwritten by YELLOW dilation collars.
    """
    v, f = _validate_mesh_arrays(verts, faces)
    res = max(8, int(grid_res))
    bmin = v.min(axis=0)
    bmax = v.max(axis=0)
    span = float(np.max(bmax - bmin))
    vox = max(span / max(1, res - 2 * pad_voxels), 1e-5)
    ctr = 0.5 * (bmin + bmax)
    origin = ctr - 0.5 * res * vox

    green_faces = f[assignment.face_zones == ZONE_GREEN]
    yellow_faces = f[assignment.face_zones == ZONE_YELLOW]
    red_faces = f[assignment.face_zones == ZONE_RED]

    green_grid = _rasterize_triangles_deterministic(v, green_faces, origin, vox, res)
    yellow_grid = _rasterize_triangles_deterministic(v, yellow_faces, origin, vox, res)
    red_grid = _rasterize_triangles_deterministic(v, red_faces, origin, vox, res)

    # Strict priority invariant: GREEN surface voxels are ALWAYS frozen first (never overwritten by YELLOW collar!)
    frozen_mask = green_grid.copy()
    red_final = red_grid & (~frozen_mask)
    yellow_final = yellow_grid & (~frozen_mask) & (~red_final)

    if dilate_yellow_voxels > 0 and np.any(red_final):
        struct = np.ones((3, 3, 3), dtype=bool)
        dil = binary_dilation(red_final, structure=struct, iterations=int(dilate_yellow_voxels))
        # Collar can ONLY promote empty/non-frozen voxels — NEVER frozen GREEN voxels!
        collar = dil & (~red_final) & (~frozen_mask)
        yellow_final = yellow_final | collar

    zones = np.full((res, res, res), VOXEL_EMPTY, dtype=np.uint8)
    zones[yellow_final] = VOXEL_YELLOW
    zones[red_final] = VOXEL_RED
    zones[frozen_mask] = VOXEL_GREEN

    weights = np.zeros((res, res, res), dtype=np.float32)
    weights[yellow_final] = 0.5
    weights[red_final] = 1.0
    weights[frozen_mask] = 0.0

    return ProtectedVoxelMask(
        grid_zones=zones,
        frozen_mask=frozen_mask,
        blend_weights=weights,
        origin=origin,
        voxel_size=vox,
        grid_res=res,
        stats={
            "grid_res": res,
            "voxel_size_m": round(vox, 5),
            "green_frozen_voxels": int(frozen_mask.sum()),
            "yellow_voxels": int(yellow_final.sum()),
            "red_voxels": int(red_final.sum()),
        },
    )


def apply_voxel_latent_guard(
    orig_latent: np.ndarray,
    proposed_latent: np.ndarray,
    mask: ProtectedVoxelMask,
) -> tuple[np.ndarray, float]:
    """Blend a proposed 3D voxel/TSDF field with the original under bit-exact GREEN preservation."""
    orig = np.asarray(orig_latent)
    prop = np.asarray(proposed_latent)
    if orig.shape[:3] != mask.frozen_mask.shape or prop.shape != orig.shape:
        raise ValueError(f"Latent shape mismatch: orig={orig.shape}, prop={prop.shape}, mask={mask.frozen_mask.shape}")
    w = mask.blend_weights
    if orig.ndim == 4:
        w = w[..., None]
    blended = (1.0 - w) * orig + w * prop
    # Bit-exact copy on every frozen GREEN voxel
    out = np.where(mask.frozen_mask[..., None] if orig.ndim == 4 else mask.frozen_mask, orig, blended)
    green_drift = float(np.max(np.abs(out[mask.frozen_mask] - orig[mask.frozen_mask]))) if np.any(mask.frozen_mask) else 0.0
    return out, green_drift


class TriMask3DRepair:
    """Surgical 3D vertex/mesh repair wrapper enforcing bit-exact zero drift on all GREEN geometry."""

    def __init__(self, blend_margin_m: float = 0.5) -> None:
        self.blend_margin_m = float(blend_margin_m)

    def repair(
        self,
        orig_verts: np.ndarray,
        faces: np.ndarray,
        proposed_verts: np.ndarray,
        red_vertex_mask: np.ndarray,
    ) -> SurgicalRepairResult:
        v_orig, f = _validate_mesh_arrays(orig_verts, faces)
        v_prop = np.asarray(proposed_verts, dtype=np.float64)
        if v_prop.shape != v_orig.shape:
            raise ValueError(f"proposed_verts shape {v_prop.shape} != orig_verts {v_orig.shape}")

        asgn = assign_trimask_zones(v_orig, f, red_vertex_mask, blend_margin_m=self.blend_margin_m)
        w = asgn.vert_weights[:, None]
        out_v = (1.0 - w) * v_orig + w * v_prop
        green = asgn.vert_zones == ZONE_GREEN
        # Bit-exact overwrite guarantees 0.000000 m drift on every untouched GREEN vertex
        out_v[green] = v_orig[green]
        green_drift = float(np.max(np.abs(out_v[green] - v_orig[green]))) if np.any(green) else 0.0
        return SurgicalRepairResult(
            verts=out_v,
            faces=f.copy(),
            assignment=asgn,
            green_max_drift_m=green_drift,
            bit_exact_zero_drift=(green_drift == 0.0),
        )


# ---------------------------------------------------------------------------
# 4. Coarse-to-Fine Full-360° Multi-Seed Silhouette Screening
# ---------------------------------------------------------------------------


@dataclass
class CoarseToFineResult:
    winning_seed_id: int
    winning_azimuth_deg: float
    winning_coarse_iou: float
    coarse_scores: list[dict[str, Any]]
    highres_artifact: Any
    compute_saved_pct: float


def compute_silhouette_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """Binary silhouette Intersection-over-Union in [0, 1]."""
    a = np.asarray(mask_a, dtype=bool)
    b = np.asarray(mask_b, dtype=bool)
    inter = int(np.sum(a & b))
    union = int(np.sum(a | b))
    return float(inter / union) if union > 0 else 0.0


def screen_seeds_coarse_to_fine(
    target_silhouette: np.ndarray,
    seed_ids: list[int],
    render_coarse_silhouette_fn: Callable[[int, float], np.ndarray],
    synthesize_highres_fn: Callable[[int, float], Any],
    *,
    azimuth_step_deg: float = 10.0,
    coarse_cost_units: float = 1.0,
    highres_cost_units: float = 3.0,
) -> CoarseToFineResult:
    """Screen all candidate seeds across full 360° at coarse res, promoting ONLY Top-1 to high-res."""
    if not seed_ids:
        raise ValueError("seed_ids must be non-empty")
    azimuths = np.arange(0.0, 360.0, max(1.0, float(azimuth_step_deg)), dtype=np.float64)
    best_seed = int(seed_ids[0])
    best_az = 0.0
    best_iou = -1.0
    records: list[dict[str, Any]] = []

    for sid in seed_ids:
        s_best_iou = -1.0
        s_best_az = 0.0
        for az in azimuths:
            sil = render_coarse_silhouette_fn(int(sid), float(az))
            iou = compute_silhouette_iou(target_silhouette, sil)
            if iou > s_best_iou:
                s_best_iou = iou
                s_best_az = float(az)
        records.append({"seed_id": int(sid), "best_azimuth_deg": s_best_az, "coarse_iou": round(s_best_iou, 5)})
        if s_best_iou > best_iou:
            best_iou = s_best_iou
            best_seed = int(sid)
            best_az = s_best_az

    hi_res = synthesize_highres_fn(best_seed, best_az)
    naive_cost = float(len(seed_ids)) * float(highres_cost_units)
    c2f_cost = float(len(seed_ids)) * float(coarse_cost_units) + float(highres_cost_units)
    saved_pct = 100.0 * max(0.0, 1.0 - c2f_cost / max(naive_cost, 1e-6))

    return CoarseToFineResult(
        winning_seed_id=best_seed,
        winning_azimuth_deg=best_az,
        winning_coarse_iou=best_iou,
        coarse_scores=records,
        highres_artifact=hi_res,
        compute_saved_pct=round(saved_pct, 2),
    )

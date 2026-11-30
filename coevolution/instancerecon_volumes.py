#!/usr/bin/env python3
"""InstanceRecon-inspired Multi-View Instance Volumes & Confidence-Weighted Colored TSDF ($0 CPU).

Implements four core InstanceRecon algorithms adapted to Co-Evolution's calibrated 4-view
architectural pipeline (zero GPU / zero paid APIs; pure NumPy + SciPy + OpenCV):

  1. Appendix B Multi-View 2D Mask Lifting & Cross-View Matching (`extract_multiview_instances`):
     - Accepts optional external SAM 3 instance masks (`external_masks`) OR extracts clean
       per-view 2D overhang + interior structural displacement connected components via
       morphological opening + depth-discontinuity splitting (`> 5%` 3x3 depth jumps excluded;
       1-px mask border left unassigned).
     - Lifts each 2D mask to Z-up 3D points via `*_mapanything_pts3d_zup.npy` (or calibrated
       `views.json` unprojection).
     - Matches masks across views via exact `views.json` camera projection (`>= 50%` of
       non-occluded lifted points reproject inside the partner mask within
       `max(0.05, 0.03 * depth)`).
     - Greedy strongest-first grouping (max 1 mask/view per group) + 3D-AABB IoU > 0.4 merge
       for disjoint-view groups. Completely replaces hardcoded `elem_bucket` coordinates.

  2. Proximity-Weighted N=4 Graph Coloring (`solve_volume_coloring`):
     - Fixes base `gen0` blockout geometry as structure node `0` in volume `0`.
     - Voxelizes each grouped instance, dilates by Euclidean ball B_r, computes symmetric
       overlap weights w_ij = |(V_i (+) B_r) cap (V_j (+) B_r)|.
     - Solves argmin_{c: c_0 = 0} sum w_ij * 1[c_i == c_j] for N colors (default N=4) using
       `scipy.optimize.milp` (exact HiGHS solver) or optional `ortools` CP-SAT.

  3. Per-Volume Confidence-Weighted TSDF + Other-Volume Free-Space Carving (`fuse_colored_tsdf`):
     - Replaces monolithic binary 88^3 votes (`ma_seen >= 1 & ma_free == 0`) with per-volume
       confidence-weighted projective TSDF (truncation = 4 voxels, depth-jump exclusion > 5%).
     - For each colored volume v: pixels of volume v integrate signed distance; pixels of
       ALL other volumes, unobstructed blockout, and sky carve free space along the ray
       (`tsdf = +1` for z < d - tau), eliminating 4.4-5.7x overhang volume bloat and the
       111.6 m^3 VH01 mega-blob.
     - Concavity/recess detection requires sustained multi-view positive weighted TSDF
       (`tsdf > +0.5` AND multi-view weight >= threshold beyond noise-aware margin),
       eliminating single-ray false-positive concavities.

  4. Shifted-Seam Local Tiled High-Res TSDF Refinement (`refine_shifted_seam_tsdf`):
     - Refines each colored volume's active overhang region at 4-6 cm voxel size using
       half-stride overlapping 3D tiles blended with an exact raised-cosine partition of unity
       (zero seam cracks, bounded RAM).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csc_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapanything_camera as mc  # noqa: E402


# --------------------------------------------------------------------------- Data containers


@dataclass
class ViewInput:
    """Calibrated single-view geometry + depth + confidence bundle."""

    view_id: str
    G: int
    K: np.ndarray                 # (3, 3) float64 corner-origin intrinsics
    w2c_cv: np.ndarray            # (4, 4) float64 world (Y-up) -> OpenCV cam
    c2w_cv: np.ndarray            # (4, 4) float64 OpenCV cam -> world (Y-up)
    geo_pos_yup: np.ndarray       # (G, G, 3) float32 blockout Y-up world XYZ
    geo_depth: np.ndarray         # (G, G) float32 blockout OpenCV Z depth
    geo_nrm_yup: np.ndarray       # (G, G, 3) float32 blockout Y-up world normal
    geo_mask: np.ndarray          # (G, G) bool blockout silhouette
    fg_mask: np.ndarray           # (G, G) bool painted foreground silhouette
    depth: np.ndarray             # (G, G) float32 painted metric OpenCV Z depth
    pts_zup: np.ndarray           # (G, G, 3) float32 painted Z-up world XYZ
    conf: np.ndarray              # (G, G) float32 confidence in [0, 1]
    delta_m: np.ndarray | None = None        # (G, G) float32 signed displacement along blockout normal
    normal_res_deg: np.ndarray | None = None # (G, G) float32 optional normal residual (deg)
    noise_floor_mm: float | None = None


@dataclass
class Instance2D:
    """One 2D candidate mask in a single view, lifted to Z-up 3D points."""

    local_id: int
    view_idx: int
    view_id: str
    kind: str                     # "overhang" | "interior_protrusion" | "interior_recess" | "external"
    mask: np.ndarray              # (G, G) bool full 2D mask
    core_mask: np.ndarray         # (G, G) bool 1-px border stripped
    points_zup: np.ndarray        # (M, 3) float32 filtered lifted 3D points (Z-up)
    bbox_min_zup: np.ndarray      # (3,) float32
    bbox_max_zup: np.ndarray      # (3,) float32
    area_px: int
    mean_conf: float
    label: str = ""               # optional semantic label (e.g. from SAM 3)
    score: float = 1.0            # optional detection score (e.g. from SAM 3)
    is_structural: bool = False   # True for base-structure prompts (wall/roof/plinth)


@dataclass
class Instance3D:
    """Multi-view grouped 3D instance (max 1 mask per view)."""

    instance_id: int              # 1..K (0 is reserved for base blockout structure)
    kind: str                     # "overhang" | "interior" | "mixed" | "external"
    member_ids: list[int]
    masks_by_view: dict[int, np.ndarray]       # view_idx -> (G, G) bool full mask
    core_masks_by_view: dict[int, np.ndarray]  # view_idx -> (G, G) bool border-stripped mask
    views_seen: list[str]
    points_zup: np.ndarray        # (M, 3) float32 concatenated lifted points
    bbox_min_zup: np.ndarray      # (3,) float32 robust [p2]
    bbox_max_zup: np.ndarray      # (3,) float32 robust [p98]
    center_zup: np.ndarray        # (3,) float32
    mean_conf: float
    match_scores: list[float] = field(default_factory=list)
    label: str = ""               # propagated semantic label (e.g. from SAM 3)
    mean_score: float = 1.0       # mean detection score across member 2D masks
    is_structural: bool = False   # True if all member masks are structural base masks


@dataclass
class ColoringResult:
    """Proximity-weighted N-coloring of the instance proximity graph."""

    n_colors: int
    colors: dict[int, int]        # node_id (0=blockout, 1..K=instances) -> color in [0..N-1]
    edges: list[tuple[int, int, int]]  # (u, v, overlap_voxels)
    total_edge_weight: int
    conflict_weight: int
    separability: float           # 1.0 - conflict_weight / max(1, total_edge_weight)
    solver_used: str
    status: str
    solve_ms: float


@dataclass
class FusionResult:
    """Per-volume confidence-weighted TSDF fusion output."""

    grid_shape: tuple[int, int, int]
    zmin: np.ndarray              # (3,) float32
    zmax: np.ndarray              # (3,) float32
    voxel_step: np.ndarray        # (3,) float32
    tsdf_by_color: np.ndarray     # (N, Nx, Ny, Nz) float32
    weight_by_color: np.ndarray   # (N, Nx, Ny, Nz) float32
    overhang_mask_by_color: np.ndarray  # (N, Nx, Ny, Nz) bool
    overhang_union_mask: np.ndarray     # (Nx, Ny, Nz) bool
    concavity_mask: np.ndarray          # (Nx, Ny, Nz) bool
    geo_outside_mask: np.ndarray        # (Nx, Ny, Nz) bool
    overhangs: list[dict[str, Any]]
    concavities: list[dict[str, Any]]
    refined_overhangs: list[dict[str, Any]] = field(default_factory=list)
    meta: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- View loading


def _decode_moge_normal(img_path: Path, size: int) -> np.ndarray:
    im = Image.open(img_path).convert("RGB").resize((size, size), Image.Resampling.BILINEAR)
    arr = np.asarray(im, dtype=np.float32) / 255.0 * 2.0 - 1.0
    ln = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.maximum(ln, 1e-6)


def _auto_align_moge_normal(geo_cam_n: np.ndarray, moge_n: np.ndarray, valid: np.ndarray) -> np.ndarray:
    if valid.sum() < 50:
        return moge_n
    g = geo_cam_n[valid]
    m = moge_n[valid]
    best_score = -1e9
    best_signs = (1.0, 1.0, 1.0)
    for sx in (1.0, -1.0):
        for sy in (1.0, -1.0):
            for sz in (1.0, -1.0):
                dot = g[:, 0] * (m[:, 0] * sx) + g[:, 1] * (m[:, 1] * sy) + g[:, 2] * (m[:, 2] * sz)
                sc = float(np.median(dot))
                if sc > best_score:
                    best_score = sc
                    best_signs = (sx, sy, sz)
    return moge_n * np.array(best_signs, dtype=np.float32)[None, None, :]


def load_views_from_dir(views_dir: Path | str, suffix: str = "") -> list[ViewInput]:
    """Load calibrated ViewInput list from a Co-Evolution views directory."""
    views_dir = Path(views_dir)
    man = mc.load_manifest(views_dir)
    meta_path = views_dir / f"mapanything{suffix}_meta.json"
    noise_floor_mm = None
    if meta_path.is_file():
        try:
            noise_floor_mm = json.loads(meta_path.read_text()).get("metricNoiseFloorMm")
        except Exception:
            noise_floor_mm = None

    out: list[ViewInput] = []
    for v in man["views"]:
        vid = v["id"]
        g = mc.load_view_geometry(views_dir, v, prefix="geo")
        G = int(g["G"])
        K = mc.view_intrinsics(v, G, G)
        w2c = mc.world2cam_cv(v)
        c2w = mc.cam2world_cv(v)

        # Painted foreground mask (prefer crisp DepthPro2/MoGe valid mask if present)
        mv_rel = v.get("mogeValid", "")
        mv_path = views_dir / mv_rel if mv_rel else Path("")
        if mv_rel and mv_path.is_file():
            fg = np.asarray(Image.open(mv_path).convert("L").resize((G, G), Image.Resampling.NEAREST)) > 127
        elif v.get("painted") and (views_dir / v["painted"]).is_file():
            im_p = Image.open(views_dir / v["painted"]).convert("RGB").resize((G, G), Image.Resampling.BILINEAR)
            arr_p = np.asarray(im_p, dtype=np.float32) / 255.0
            bg = np.median(
                np.concatenate([arr_p[:16, :16].reshape(-1, 3), arr_p[:16, -16:].reshape(-1, 3)], axis=0),
                axis=0,
            )
            fg = np.linalg.norm(arr_p - bg[None, None, :], axis=-1) > 0.058
        else:
            fg = g["mask"].copy()

        # Clip ground shadow below lowest building pixel
        ys_g = np.where(g["mask"].any(axis=1))[0]
        if len(ys_g):
            fg = fg.copy()
            fg[min(G, int(ys_g.max()) + 3):, :] = False

        # Load MapAnything maps if present, else fall back to metric_depth.npy
        base = views_dir / f"{vid}_mapanything{suffix}"
        pts_path = Path(f"{base}_pts3d_zup.npy")
        conf_path = Path(f"{base}_conf.npy")
        delta_path = Path(f"{base}_delta_m.npy")

        if pts_path.is_file() and conf_path.is_file():
            pts_zup = np.load(pts_path).astype(np.float32)
            conf = np.load(conf_path).astype(np.float32)
            p_yup = mc.zup_to_yup(pts_zup.astype(np.float64))
            depth = mc.world_to_cam_cv(p_yup, w2c)[..., 2].astype(np.float32)
            delta_m = np.load(delta_path).astype(np.float32) if delta_path.is_file() else None
        else:
            md_path = views_dir / f"{vid}_metric_depth.npy"
            if md_path.is_file():
                depth = np.load(md_path).astype(np.float32)
                if depth.shape != (G, G):
                    depth = cv2.resize(depth, (G, G), interpolation=cv2.INTER_NEAREST)
            else:
                depth = g["depth"].astype(np.float32)
            cam_pts = mc.unproject_depth_to_cam_cv(depth.astype(np.float64), K)
            p_yup = mc.cam_cv_to_world(cam_pts, c2w)
            pts_zup = mc.yup_to_zup(p_yup).astype(np.float32)
            conf = np.where(fg, 0.75, 0.0).astype(np.float32)
            delta_m = None

        # Optional normal residual from mogeNormal
        normal_res_deg = None
        mn_rel = v.get("mogeNormal", "")
        if mn_rel and (views_dir / mn_rel).is_file():
            geo_cam_n = mc.world_normals_to_gl_cam(g["normal_world"], v).astype(np.float32)
            geo_cam_n /= np.maximum(np.linalg.norm(geo_cam_n, axis=-1, keepdims=True), 1e-6)
            moge_raw = _decode_moge_normal(views_dir / mn_rel, G)
            moge_n = _auto_align_moge_normal(geo_cam_n, moge_raw, g["mask"] & fg)
            dot = np.clip(np.sum(geo_cam_n * moge_n, axis=-1), -1.0, 1.0)
            normal_res_deg = np.degrees(np.arccos(dot)).astype(np.float32)

        out.append(
            ViewInput(
                view_id=vid,
                G=G,
                K=K,
                w2c_cv=w2c,
                c2w_cv=c2w,
                geo_pos_yup=g["world"].astype(np.float32),
                geo_depth=g["depth"].astype(np.float32),
                geo_nrm_yup=g["normal_world"].astype(np.float32),
                geo_mask=g["mask"].astype(bool),
                fg_mask=fg.astype(bool),
                depth=depth,
                pts_zup=pts_zup,
                conf=conf,
                delta_m=delta_m,
                normal_res_deg=normal_res_deg,
                noise_floor_mm=float(noise_floor_mm) if noise_floor_mm is not None else None,
            )
        )
    return out


# --------------------------------------------------------------------------- Depth-jump & mask hygiene


def compute_depth_jump_mask(depth: np.ndarray, valid: np.ndarray, rel_thresh: float = 0.05) -> np.ndarray:
    """Flag valid pixels whose 3x3 valid-neighbor depth span exceeds `rel_thresh * depth` (default 5%)."""
    k3 = np.ones((3, 3), dtype=np.uint8)
    d = depth.astype(np.float32)
    v = valid & np.isfinite(d) & (d > 1e-3)
    d_max = cv2.dilate(np.where(v, d, 0.0).astype(np.float32), k3)
    d_min = cv2.erode(np.where(v, d, 1e7).astype(np.float32), k3)
    return v & ((d_max - d_min) > (rel_thresh * d))


def strip_mask_border(mask: np.ndarray, pixels: int = 1) -> np.ndarray:
    """Erode mask by `pixels` (4-connected cross) so 1-px mask borders remain unassigned."""
    if pixels <= 0:
        return mask.copy()
    k = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    out = cv2.erode(mask.astype(np.uint8), k, iterations=pixels) > 0
    out[0, :] = False
    out[-1, :] = False
    out[:, 0] = False
    out[:, -1] = False
    return out


def _aabb_iou_3d(lo_a: np.ndarray, hi_a: np.ndarray, lo_b: np.ndarray, hi_b: np.ndarray, pad: float = 0.03) -> float:
    """3D Axis-Aligned Bounding Box Intersection-over-Union with small planar padding."""
    a0, a1 = lo_a - pad, hi_a + pad
    b0, b1 = lo_b - pad, hi_b + pad
    i0 = np.maximum(a0, b0)
    i1 = np.minimum(a1, b1)
    inter = float(np.prod(np.maximum(0.0, i1 - i0)))
    if inter <= 0.0:
        return 0.0
    vol_a = float(np.prod(np.maximum(0.0, a1 - a0)))
    vol_b = float(np.prod(np.maximum(0.0, b1 - b0)))
    denom = vol_a + vol_b - inter
    return inter / denom if denom > 1e-12 else 0.0


def _filter_3d_outliers(pts: np.ndarray, mad_mult: float = 4.0, min_radius: float = 0.6) -> np.ndarray:
    """Reject stray background/edge 3D points using robust median + MAD radius."""
    if len(pts) < 8:
        return pts
    med = np.median(pts, axis=0)
    dist = np.linalg.norm(pts - med[None, :], axis=-1)
    mad = float(np.median(dist))
    thr = max(min_radius, mad_mult * max(mad, 0.05))
    keep = dist <= thr
    return pts[keep] if keep.sum() >= 5 else pts


# --------------------------------------------------------------------------- Step 1: Multi-View Lifting & Matching


def _compute_view_excess_masks(
    view: ViewInput,
    depth_valid: np.ndarray,
    min_conf_interior: float,
    front_protrusion_m: float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute (silhouette overhang mask, front-face protrusion mask) for a single view."""
    G = view.G
    ys_g = np.where(view.geo_mask.any(axis=1))[0]
    above_floor = np.ones((G, G), dtype=bool)
    if len(ys_g):
        b_top, b_bot = int(ys_g.min()), int(ys_g.max())
        cut_y = max(b_top + 1, b_bot - max(4, int(0.025 * (b_bot - b_top))))
        above_floor[cut_y:, :] = False

    dil_r = max(16, int(round(48 * G / 512.0)))
    k_near = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * dil_r + 1, 2 * dil_r + 1))
    near_bldg = cv2.dilate(view.geo_mask.astype(np.uint8), k_near) > 0

    ov = view.fg_mask & (~view.geo_mask) & above_floor & near_bldg & depth_valid

    noise_m = (view.noise_floor_mm / 1000.0) if view.noise_floor_mm is not None else 0.03
    prot_thr = float(front_protrusion_m) if front_protrusion_m is not None else max(0.10, 2.0 * noise_m)
    eroded_geo = mc.erode_mask(view.geo_mask, 1)
    front_prot = (
        view.fg_mask
        & eroded_geo
        & ((view.geo_depth - view.depth) >= prot_thr)
        & (view.conf >= min_conf_interior)
        & above_floor
        & depth_valid
    )
    return ov, front_prot


def _unpack_external_mask_entry(entry: np.ndarray | dict[str, Any]) -> tuple[np.ndarray, str, float, bool]:
    """Normalize an external mask item (plain bool array or SAM 3 metadata dict)."""
    if isinstance(entry, dict):
        return (
            np.asarray(entry["mask"], dtype=bool),
            str(entry.get("label", "") or ""),
            float(entry.get("score", 1.0)),
            bool(entry.get("is_structural", False)),
        )
    return np.asarray(entry, dtype=bool), "", 1.0, False


def _extract_2d_masks_for_view(
    view: ViewInput,
    view_idx: int,
    depth_valid: np.ndarray,
    depth_jump: np.ndarray,
    external_view_masks: list[np.ndarray | dict[str, Any]] | None,
    include_interior: bool,
    min_overhang_px: int,
    min_interior_px: int,
    min_conf_interior: float,
    front_protrusion_m: float | None,
    start_local_id: int,
    restrict_structural_to_excess: bool = True,
) -> list[Instance2D]:
    G = view.G
    # Each entry: (kind, mask, label, score, is_structural)
    raw_candidates: list[tuple[str, np.ndarray, str, float, bool]] = []
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    if external_view_masks is not None:
        # Clean SAM 3 / external mask hook (supports plain masks or labeled metadata dicts)
        parsed: list[tuple[np.ndarray, str, float, bool]] = []
        non_struct_union = np.zeros((G, G), dtype=bool)
        geo_area = int(view.geo_mask.sum())
        for entry in external_view_masks:
            bm, lbl, sc, is_struct = _unpack_external_mask_entry(entry)
            if bm.shape != (G, G):
                bm = cv2.resize(bm.astype(np.uint8), (G, G), interpolation=cv2.INTER_NEAREST) > 0
            area_px = int(bm.sum())
            if area_px < min_overhang_px:
                continue
            # Defensive guard: if an external non-structural mask covers >75% of the entire building
            # silhouette, treat it as structural base rather than letting it swallow every element.
            if (not is_struct) and geo_area >= 500:
                geo_cov = int((bm & view.geo_mask).sum()) / float(geo_area)
                if geo_cov > 0.75:
                    is_struct = True
            parsed.append((bm, lbl, sc, is_struct))
            if not is_struct:
                non_struct_union |= bm

        excess_split = None
        if restrict_structural_to_excess and any(p[3] for p in parsed):
            ov, front_prot = _compute_view_excess_masks(view, depth_valid, min_conf_interior, front_protrusion_m)
            ex_clean = cv2.morphologyEx((ov | front_prot).astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
            excess_split = ex_clean & (~depth_jump)

        for bm, lbl, sc, is_struct in parsed:
            if not is_struct:
                raw_candidates.append(("external", bm, lbl, sc, False))
            else:
                # Subtract foreground architectural elements so base-structure masks never swallow them
                rem = bm & (~non_struct_union)
                if restrict_structural_to_excess and excess_split is not None:
                    # Keep only genuine overhang/protrusion parts of structural masks (e.g. roof eaves);
                    # flat blockout wall/plinth regions remain part of structure node 0.
                    rem_ex = rem & excess_split
                    n_cc, cc_lbl, stats, _ = cv2.connectedComponentsWithStats(rem_ex.astype(np.uint8), connectivity=8)
                    for cid in range(1, n_cc):
                        if int(stats[cid, cv2.CC_STAT_AREA]) >= min_overhang_px:
                            raw_candidates.append(("external", cc_lbl == cid, lbl, sc, True))
                elif int(rem.sum()) >= min_overhang_px:
                    raw_candidates.append(("external", rem, lbl, sc, True))
    else:
        # Built-in 2D candidate mask extraction: unified excess painted geometry
        # (silhouette overhangs outside geo_mask UNION front-face protrusions closer than geo_depth),
        # morphologically cleaned and split along internal >5% depth discontinuities.
        noise_m = (view.noise_floor_mm / 1000.0) if view.noise_floor_mm is not None else 0.03
        ov, front_prot = _compute_view_excess_masks(view, depth_valid, min_conf_interior, front_protrusion_m)

        excess = ov | front_prot
        ex_clean = cv2.morphologyEx(excess.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
        # Split along internal depth discontinuities (>5% jump) so separate depth planes don't fuse in 2D
        ex_split = ex_clean & (~depth_jump)
        n_cc, lbl, stats, _ = cv2.connectedComponentsWithStats(ex_split.astype(np.uint8), connectivity=8)
        for cid in range(1, n_cc):
            area = int(stats[cid, cv2.CC_STAT_AREA])
            if area >= min_overhang_px:
                comp = lbl == cid
                ov_frac = float((comp & ov).sum()) / float(max(1, area))
                kind = "overhang" if ov_frac >= 0.25 else "protrusion"
                raw_candidates.append((kind, comp, "", 1.0, False))

        if include_interior and view.delta_m is not None:
            eroded_in = mc.erode_mask(view.geo_mask, 3)
            disp_thr = max(0.08, 2.0 * noise_m)
            dm = eroded_in & (view.delta_m <= -disp_thr) & (view.conf >= min_conf_interior) & depth_valid & (~depth_jump)
            dm_clean = cv2.morphologyEx(dm.astype(np.uint8), cv2.MORPH_OPEN, k_open) > 0
            n_d, lbl_d, stats_d, _ = cv2.connectedComponentsWithStats(dm_clean.astype(np.uint8), connectivity=8)
            for cid in range(1, n_d):
                area = int(stats_d[cid, cv2.CC_STAT_AREA])
                if area >= min_interior_px:
                    raw_candidates.append(("interior_recess", lbl_d == cid, "", 1.0, False))

    instances_2d: list[Instance2D] = []
    lid = start_local_id
    for kind, mask, lbl, sc, is_struct in raw_candidates:
        core = strip_mask_border(mask, 1)
        if int((core & depth_valid & (~depth_jump)).sum()) < 6:
            core = mask & depth_valid & (~depth_jump)
        lift = core & depth_valid & (~depth_jump)
        if int(lift.sum()) < 5:
            continue
        pts = view.pts_zup[lift].astype(np.float32)
        pts = pts[np.all(np.isfinite(pts), axis=-1)]
        if len(pts) < 5:
            continue
        pts = _filter_3d_outliers(pts)
        lo = np.percentile(pts, 2, axis=0).astype(np.float32)
        hi = np.percentile(pts, 98, axis=0).astype(np.float32)
        instances_2d.append(
            Instance2D(
                local_id=lid,
                view_idx=view_idx,
                view_id=view.view_id,
                kind=kind,
                mask=mask,
                core_mask=core,
                points_zup=pts,
                bbox_min_zup=lo,
                bbox_max_zup=hi,
                area_px=int(mask.sum()),
                mean_conf=float(view.conf[lift].mean()),
                label=lbl,
                score=sc,
                is_structural=is_struct,
            )
        )
        lid += 1
    return instances_2d


def _aggregate_instance_label(members: list[Instance2D]) -> tuple[str, float, bool]:
    """Select the consensus semantic label, mean score, and structural flag across matched 2D masks."""
    scores = [float(m.score) for m in members]
    mean_score = float(np.mean(scores)) if scores else 1.0
    is_struct = all(bool(m.is_structural) for m in members) if members else False

    # Prefer non-structural semantic labels when a group mixes foreground and structural detections
    non_struct_labeled = [m for m in members if m.label and not m.is_structural]
    pool = non_struct_labeled if non_struct_labeled else [m for m in members if m.label]
    if not pool:
        return "", mean_score, is_struct

    weights: dict[str, float] = {}
    for m in pool:
        w = max(0.05, float(m.score)) * (1.0 + 0.1 * math.log1p(max(1, m.area_px)))
        weights[m.label] = weights.get(m.label, 0.0) + w
    best_label = min(weights.keys(), key=lambda lbl: (-weights[lbl], lbl))
    return best_label, mean_score, is_struct


def extract_multiview_instances(
    views: list[ViewInput],
    external_masks: dict[str, list[np.ndarray | dict[str, Any]]] | None = None,
    include_interior: bool = False,
    depth_jump_rel: float = 0.05,
    min_overhang_px: int = 12,
    min_interior_px: int = 35,
    min_conf_interior: float = 0.35,
    front_protrusion_m: float | None = None,
    match_thresh: float = 0.50,
    depth_tol_abs: float = 0.05,
    depth_tol_rel: float = 0.03,
    aabb_merge_iou: float = 0.40,
    reproj_dilate_px: int = 2,
    restrict_structural_to_excess: bool = True,
) -> tuple[list[Instance3D], dict[str, Any]]:
    """Appendix B multi-view 2D mask lifting, exact-camera cross-view matching, and greedy grouping."""
    depth_valids: list[np.ndarray] = []
    depth_jumps: list[np.ndarray] = []
    all_2d: list[Instance2D] = []

    for vi, view in enumerate(views):
        finite_d = np.isfinite(view.depth) & (view.depth > 0.1) & (view.depth < 58.0)
        eff_fg = view.fg_mask
        ext = None if external_masks is None else external_masks.get(view.view_id, [])
        if ext:
            # Promote pixels where BOTH a non-structural SAM 3 mask AND MapAnything depth+conf agree
            # (recovers thin elements like cross finials that mogeValid occasionally drops).
            G = view.G
            ext_fg = np.zeros((G, G), dtype=bool)
            for item in ext:
                bm, _lbl, _sc, is_struct = _unpack_external_mask_entry(item)
                if is_struct:
                    continue
                if bm.shape != (G, G):
                    bm = cv2.resize(bm.astype(np.uint8), (G, G), interpolation=cv2.INTER_NEAREST) > 0
                ext_fg |= bm
            eff_fg = view.fg_mask | (ext_fg & finite_d & (view.conf >= 0.20))

        dv = eff_fg & finite_d
        dj = compute_depth_jump_mask(view.depth, dv, rel_thresh=depth_jump_rel)
        depth_valids.append(dv)
        depth_jumps.append(dj)
        cands = _extract_2d_masks_for_view(
            view=view,
            view_idx=vi,
            depth_valid=dv,
            depth_jump=dj,
            external_view_masks=ext,
            include_interior=include_interior,
            min_overhang_px=min_overhang_px,
            min_interior_px=min_interior_px,
            min_conf_interior=min_conf_interior,
            front_protrusion_m=front_protrusion_m,
            start_local_id=len(all_2d),
            restrict_structural_to_excess=restrict_structural_to_excess,
        )
        all_2d.extend(cands)

    if not all_2d:
        return [], {"num2dMasks": 0, "numPairsMatched": 0, "numAabbMerges": 0, "numInstances3d": 0}

    # Pre-dilate masks slightly for sub-pixel reprojection tolerance
    k_dil = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * reproj_dilate_px + 1, 2 * reproj_dilate_px + 1))
    dilated_masks = [
        (cv2.dilate(inst.mask.astype(np.uint8), k_dil) > 0) if reproj_dilate_px > 0 else inst.mask
        for inst in all_2d
    ]

    # Pre-project each 2D instance's lifted points into every other view once
    # proj_cache[(idx, target_vi)] = (iy, ix, z_proj, non_occluded_mask, valid_d_target, d_target, tol)
    proj_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = {}
    for idx, inst in enumerate(all_2d):
        pts_yup = mc.zup_to_yup(inst.points_zup.astype(np.float64))
        for vj, target_v in enumerate(views):
            if vj == inst.view_idx:
                continue
            G = target_v.G
            u, vv, zp = mc.project_world_to_pixels(pts_yup, target_v.w2c_cv, target_v.K)
            in_b = (zp > 0.1) & (u >= 0.0) & (u < G) & (vv >= 0.0) & (vv < G)
            if not in_b.any():
                continue
            ix = np.clip(np.floor(u[in_b]).astype(np.int32), 0, G - 1)
            iy = np.clip(np.floor(vv[in_b]).astype(np.int32), 0, G - 1)
            z_in = zp[in_b]
            d_t = target_v.depth[iy, ix]
            vd_t = depth_valids[vj][iy, ix]
            tol = np.maximum(depth_tol_abs, depth_tol_rel * z_in)
            occluded = vd_t & (z_in > d_t + tol)
            non_occ = ~occluded
            proj_cache[(idx, vj)] = (iy, ix, z_in, non_occ, vd_t, d_t, tol)

    # Directed cross-view match scores
    def directed_score(src_idx: int, dst_idx: int) -> tuple[float, int]:
        dst = all_2d[dst_idx]
        entry = proj_cache.get((src_idx, dst.view_idx))
        if entry is None:
            return 0.0, 0
        iy, ix, z_in, non_occ, vd_t, d_t, tol = entry
        n_non_occ = int(non_occ.sum())
        min_req = max(5, int(0.15 * len(all_2d[src_idx].points_zup)))
        if n_non_occ < min_req:
            return 0.0, 0
        in_dst = dilated_masks[dst_idx][iy, ix]
        depth_ok = vd_t & (np.abs(z_in - d_t) <= tol)
        matched = int((non_occ & in_dst & depth_ok).sum())
        return matched / float(n_non_occ), matched

    # Score every cross-view pair
    by_view: dict[int, list[int]] = {}
    for idx, inst in enumerate(all_2d):
        by_view.setdefault(inst.view_idx, []).append(idx)

    pair_edges: list[tuple[float, int, int, int]] = []
    view_indices = sorted(by_view.keys())
    for a_pos, va in enumerate(view_indices):
        for vb in view_indices[a_pos + 1:]:
            for ia in by_view[va]:
                for ib in by_view[vb]:
                    s_ab, m_ab = directed_score(ia, ib)
                    s_ba, m_ba = directed_score(ib, ia)
                    score = max(s_ab, s_ba)
                    if score >= match_thresh:
                        # Slight preference for mutual high agreement in tie-breaking
                        tie = 0.5 * (s_ab + s_ba)
                        pair_edges.append((score + 1e-3 * tie, m_ab + m_ba, ia, ib))

    # Stage 1: Greedy strongest-first grouping (max 1 mask per view per group)
    pair_edges.sort(key=lambda e: (-e[0], -e[1]))
    parent = list(range(len(all_2d)))
    group_views: dict[int, set[int]] = {i: {all_2d[i].view_idx} for i in range(len(all_2d))}
    group_members: dict[int, list[int]] = {i: [i] for i in range(len(all_2d))}
    group_scores: dict[int, list[float]] = {i: [] for i in range(len(all_2d))}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    num_pairs_merged = 0
    for sc, _cnt, ia, ib in pair_edges:
        ra, rb = find(ia), find(ib)
        if ra == rb:
            continue
        if not group_views[ra].isdisjoint(group_views[rb]):
            continue
        # Merge rb into ra
        parent[rb] = ra
        group_views[ra] |= group_views[rb]
        group_members[ra].extend(group_members[rb])
        group_scores[ra].extend(group_scores[rb])
        group_scores[ra].append(float(min(1.0, sc)))
        del group_views[rb]
        del group_members[rb]
        del group_scores[rb]
        num_pairs_merged += 1

    # Stage 2: 3D-AABB IoU > aabb_merge_iou merge for groups without a shared view
    num_aabb_merges = 0
    if aabb_merge_iou < 1.0:
        while True:
            roots = sorted(group_members.keys())
            aabbs: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            for r in roots:
                pts = np.concatenate([all_2d[m].points_zup for m in group_members[r]], axis=0)
                aabbs[r] = (
                    np.percentile(pts, 2, axis=0).astype(np.float32),
                    np.percentile(pts, 98, axis=0).astype(np.float32),
                )
            best_pair = None
            best_iou = aabb_merge_iou
            for i_pos, ra in enumerate(roots):
                for rb in roots[i_pos + 1:]:
                    if not group_views[ra].isdisjoint(group_views[rb]):
                        continue
                    iou = _aabb_iou_3d(aabbs[ra][0], aabbs[ra][1], aabbs[rb][0], aabbs[rb][1])
                    if iou > best_iou:
                        best_iou = iou
                        best_pair = (ra, rb, iou)
            if best_pair is None:
                break
            ra, rb, iou = best_pair
            parent[rb] = ra
            group_views[ra] |= group_views[rb]
            group_members[ra].extend(group_members[rb])
            group_scores[ra].extend(group_scores[rb])
            group_scores[ra].append(float(iou))
            del group_views[rb]
            del group_members[rb]
            del group_scores[rb]
            num_aabb_merges += 1

    # Stage 2b: Same-view over-segmentation merge (if SAM 3 splits one physical feature
    # into 2 adjacent masks in the same view whose 3D AABBs strongly overlap and share
    # a compatible label, merge them instead of fracturing the instance).
    num_same_view_merges = 0
    if aabb_merge_iou < 1.0:
        same_view_iou_thr = max(0.35, float(aabb_merge_iou))
        while True:
            roots = sorted(group_members.keys())
            aabbs_sv: dict[int, tuple[np.ndarray, np.ndarray]] = {}
            labels_sv: dict[int, tuple[str, bool]] = {}
            for r in roots:
                pts = np.concatenate([all_2d[m].points_zup for m in group_members[r]], axis=0)
                aabbs_sv[r] = (
                    np.percentile(pts, 2, axis=0).astype(np.float32),
                    np.percentile(pts, 98, axis=0).astype(np.float32),
                )
                lbl_r, _, is_st_r = _aggregate_instance_label([all_2d[m] for m in group_members[r]])
                labels_sv[r] = (lbl_r, is_st_r)
            best_sv = None
            best_iou = same_view_iou_thr
            for i_pos, ra in enumerate(roots):
                lbl_a, st_a = labels_sv[ra]
                for rb in roots[i_pos + 1:]:
                    if group_views[ra].isdisjoint(group_views[rb]):
                        continue
                    lbl_b, st_b = labels_sv[rb]
                    if st_a != st_b:
                        continue
                    # Only merge within-view fragments when semantic labels match (or both unlabeled)
                    if lbl_a and lbl_b and lbl_a != lbl_b:
                        continue
                    iou = _aabb_iou_3d(aabbs_sv[ra][0], aabbs_sv[ra][1], aabbs_sv[rb][0], aabbs_sv[rb][1])
                    if iou > best_iou:
                        best_iou = iou
                        best_sv = (ra, rb, iou)
            if best_sv is None:
                break
            ra, rb, iou = best_sv
            parent[rb] = ra
            group_views[ra] |= group_views[rb]
            group_members[ra].extend(group_members[rb])
            group_scores[ra].extend(group_scores[rb])
            group_scores[ra].append(float(iou))
            del group_views[rb]
            del group_members[rb]
            del group_scores[rb]
            num_same_view_merges += 1

    # Build Instance3D objects, sorted by multi-view support & point count
    grouped: list[Instance3D] = []
    sorted_roots = sorted(
        group_members.keys(),
        key=lambda r: (-len(group_views[r]), -sum(all_2d[m].area_px for m in group_members[r])),
    )
    for rank, r in enumerate(sorted_roots, start=1):
        mids = group_members[r]
        pts = np.concatenate([all_2d[m].points_zup for m in mids], axis=0)
        lo = np.percentile(pts, 2, axis=0).astype(np.float32)
        hi = np.percentile(pts, 98, axis=0).astype(np.float32)
        ctr = np.median(pts, axis=0).astype(np.float32)
        kinds = {all_2d[m].kind for m in mids}
        if len(kinds) == 1:
            k_str = next(iter(kinds))
        elif all(k.startswith("interior") for k in kinds):
            k_str = "interior"
        else:
            k_str = "mixed"
        # Union masks per view so same-view merged fragments never overwrite each other
        masks_by_view: dict[int, np.ndarray] = {}
        core_by_view: dict[int, np.ndarray] = {}
        for m in mids:
            vi_m = all_2d[m].view_idx
            if vi_m in masks_by_view:
                masks_by_view[vi_m] = masks_by_view[vi_m] | all_2d[m].mask
                core_by_view[vi_m] = core_by_view[vi_m] | all_2d[m].core_mask
            else:
                masks_by_view[vi_m] = all_2d[m].mask.copy()
                core_by_view[vi_m] = all_2d[m].core_mask.copy()
        views_seen = [views[vi].view_id for vi in sorted(masks_by_view.keys())]
        mean_conf = float(np.mean([all_2d[m].mean_conf for m in mids]))
        lbl, mean_score, is_struct = _aggregate_instance_label([all_2d[m] for m in mids])
        grouped.append(
            Instance3D(
                instance_id=rank,
                kind=k_str,
                member_ids=mids,
                masks_by_view=masks_by_view,
                core_masks_by_view=core_by_view,
                views_seen=views_seen,
                points_zup=pts,
                bbox_min_zup=lo,
                bbox_max_zup=hi,
                center_zup=ctr,
                mean_conf=mean_conf,
                match_scores=group_scores[r],
                label=lbl,
                mean_score=mean_score,
                is_structural=is_struct,
            )
        )

    stats = {
        "num2dMasks": len(all_2d),
        "numPairsAboveThresh": len(pair_edges),
        "numPairsMerged": num_pairs_merged,
        "numAabbMerges": num_aabb_merges,
        "numSameViewMerges": num_same_view_merges,
        "numInstances3d": len(grouped),
        "multiViewInstances3d": sum(1 for g in grouped if len(g.views_seen) >= 2),
        "labeledInstances3d": sum(1 for g in grouped if bool(g.label)),
    }
    return grouped, stats


# --------------------------------------------------------------------------- Step 2: Proximity-Weighted Graph Coloring


def _ball_structure(radius_vox: int) -> np.ndarray:
    r = max(1, int(radius_vox))
    ax = np.arange(-r, r + 1)
    gx, gy, gz = np.meshgrid(ax, ax, ax, indexing="ij")
    return (gx * gx + gy * gy + gz * gz) <= (r * r + 0.25)


def build_proximity_graph(
    instances: list[Instance3D],
    blockout_pts_zup: np.ndarray,
    voxel_size: float = 0.14,
    dilation_radius_m: float = 0.30,
) -> tuple[list[tuple[int, int, int]], dict[int, int]]:
    """Voxelize structure node 0 + instances 1..K, dilate by ball B_r, compute overlap weights w_ij."""
    node_pts: dict[int, np.ndarray] = {0: np.asarray(blockout_pts_zup, dtype=np.float32).reshape(-1, 3)}
    for inst in instances:
        node_pts[inst.instance_id] = inst.points_zup

    valid_clouds = [p for p in node_pts.values() if len(p) > 0]
    if not valid_clouds:
        return [], {nid: 0 for nid in node_pts}

    all_min = np.min(np.stack([p.min(axis=0) for p in valid_clouds], axis=0), axis=0)
    all_max = np.max(np.stack([p.max(axis=0) for p in valid_clouds], axis=0), axis=0)
    r_vox = max(1, int(round(dilation_radius_m / max(1e-3, voxel_size))))
    pad = (r_vox + 2) * voxel_size
    origin = all_min - pad
    dims = np.ceil((all_max + pad - origin) / voxel_size).astype(np.int32) + 1
    dims = np.clip(dims, 4, 240)
    ball = _ball_structure(r_vox)

    # Store each node's dilated occupancy strictly within its tight local slice for speed & low RAM
    dilated_slices: dict[int, tuple[tuple[int, int, int], tuple[int, int, int], np.ndarray]] = {}
    vox_counts: dict[int, int] = {}

    for nid, pts in node_pts.items():
        if len(pts) == 0:
            vox_counts[nid] = 0
            continue
        ijk = np.floor((pts - origin[None, :]) / voxel_size).astype(np.int32)
        ijk = np.clip(ijk, 0, dims[None, :] - 1)
        lo = np.maximum(0, ijk.min(axis=0) - r_vox)
        hi = np.minimum(dims, ijk.max(axis=0) + r_vox + 1)
        sub_shape = tuple(int(x) for x in (hi - lo))
        occ = np.zeros(sub_shape, dtype=bool)
        rel = ijk - lo[None, :]
        occ[rel[:, 0], rel[:, 1], rel[:, 2]] = True
        vox_counts[nid] = int(occ.sum())
        dil = ndimage.binary_dilation(occ, structure=ball)
        dilated_slices[nid] = (tuple(int(x) for x in lo), tuple(int(x) for x in hi), dil)

    edges: list[tuple[int, int, int]] = []
    nids = sorted(dilated_slices.keys())
    for a_i, u in enumerate(nids):
        lo_u, hi_u, dil_u = dilated_slices[u]
        for v in nids[a_i + 1:]:
            lo_v, hi_v, dil_v = dilated_slices[v]
            # Intersect local bounding boxes
            o0 = (max(lo_u[0], lo_v[0]), max(lo_u[1], lo_v[1]), max(lo_u[2], lo_v[2]))
            o1 = (min(hi_u[0], hi_v[0]), min(hi_u[1], hi_v[1]), min(hi_u[2], hi_v[2]))
            if o0[0] >= o1[0] or o0[1] >= o1[1] or o0[2] >= o1[2]:
                continue
            su = dil_u[o0[0] - lo_u[0]:o1[0] - lo_u[0], o0[1] - lo_u[1]:o1[1] - lo_u[1], o0[2] - lo_u[2]:o1[2] - lo_u[2]]
            sv = dil_v[o0[0] - lo_v[0]:o1[0] - lo_v[0], o0[1] - lo_v[1]:o1[1] - lo_v[1], o0[2] - lo_v[2]:o1[2] - lo_v[2]]
            w = int(np.count_nonzero(su & sv))
            if w > 0:
                edges.append((u, v, w))

    return edges, vox_counts


def solve_volume_coloring(
    instances: list[Instance3D],
    blockout_pts_zup: np.ndarray,
    n_colors: int = 4,
    voxel_size: float = 0.14,
    dilation_radius_m: float = 0.30,
    solver: str = "auto",
    precomputed_edges: list[tuple[int, int, int]] | None = None,
) -> ColoringResult:
    """Solve argmin_{c: c_0 = 0} sum w_ij * 1[c_i == c_j] for N volume colors."""
    t0 = time.perf_counter()
    node_ids = [0] + [inst.instance_id for inst in instances]
    idx_of = {nid: i for i, nid in enumerate(node_ids)}
    n_nodes = len(node_ids)

    if precomputed_edges is not None:
        edges = [(u, v, int(w)) for (u, v, w) in precomputed_edges if w > 0 and u in idx_of and v in idx_of]
    else:
        edges, _ = build_proximity_graph(
            instances=instances,
            blockout_pts_zup=blockout_pts_zup,
            voxel_size=voxel_size,
            dilation_radius_m=dilation_radius_m,
        )

    total_w = int(sum(w for _, _, w in edges))

    if n_colors <= 1 or n_nodes <= 1:
        colors = {nid: 0 for nid in node_ids}
        conflict_w = total_w
        sep = 1.0 - conflict_w / max(1, total_w) if total_w > 0 else 1.0
        return ColoringResult(
            n_colors=max(1, n_colors),
            colors=colors,
            edges=edges,
            total_edge_weight=total_w,
            conflict_weight=conflict_w,
            separability=round(sep, 6),
            solver_used="trivial",
            status="optimal",
            solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Optional OR-Tools CP-SAT path if explicitly requested or auto-selected when installed
    use_cpsat = False
    if solver in ("cpsat", "auto"):
        try:
            from ortools.sat.python import cp_model  # type: ignore
            if solver == "cpsat":
                use_cpsat = True
        except Exception:
            if solver == "cpsat":
                raise RuntimeError("ortools is not installed; use solver='highs' or 'auto'")

    if use_cpsat:
        from ortools.sat.python import cp_model  # type: ignore

        model = cp_model.CpModel()
        c_vars = [model.NewIntVar(0, n_colors - 1, f"c_{i}") for i in range(n_nodes)]
        model.Add(c_vars[0] == 0)
        obj_terms = []
        for ei, (u, v, w) in enumerate(edges):
            same = model.NewBoolVar(f"same_{ei}")
            model.Add(c_vars[idx_of[u]] == c_vars[idx_of[v]]).OnlyEnforceIf(same)
            model.Add(c_vars[idx_of[u]] != c_vars[idx_of[v]]).OnlyEnforceIf(same.Not())
            obj_terms.append(w * same)
        model.Minimize(sum(obj_terms))
        cp_solver = cp_model.CpSolver()
        cp_solver.parameters.max_time_in_seconds = 10.0
        st = cp_solver.Solve(model)
        colors = {node_ids[i]: int(cp_solver.Value(c_vars[i])) for i in range(n_nodes)}
        conflict_w = sum(w for u, v, w in edges if colors[u] == colors[v])
        sep = 1.0 - conflict_w / max(1, total_w) if total_w > 0 else 1.0
        return ColoringResult(
            n_colors=n_colors,
            colors=colors,
            edges=edges,
            total_edge_weight=total_w,
            conflict_weight=int(conflict_w),
            separability=round(sep, 6),
            solver_used="ortools-cpsat",
            status=cp_solver.StatusName(st).lower(),
            solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    # Exact MILP via SciPy HiGHS
    # Variables:
    #   x_{i, c} in {0, 1} for i in 0..n_nodes-1, c in 0..n_colors-1  (index: i * n_colors + c)
    #   y_e      in [0, 1] for e in 0..n_edges-1                      (index: n_x + e)
    n_x = n_nodes * n_colors
    n_e = len(edges)
    n_vars = n_x + n_e

    c_obj = np.zeros(n_vars, dtype=np.float64)
    # Tiny deterministic tie-break so zero-conflict instances distribute across colors 1..N-1 instead of piling on color 0
    for i in range(1, n_nodes):
        for col in range(n_colors):
            if col == 0:
                c_obj[i * n_colors + col] = 1e-4
            else:
                # Gently prefer cycling colors 1..N-1 for balanced volumes when conflict is equal
                pref = ((i - 1) % (n_colors - 1)) + 1
                c_obj[i * n_colors + col] = 1e-6 if col == pref else 2e-6
    for ei, (_u, _v, w) in enumerate(edges):
        c_obj[n_x + ei] = float(w)

    integrality = np.zeros(n_vars, dtype=np.int8)
    integrality[:n_x] = 1  # y_e is naturally exact in [0, 1] given binary x

    lb = np.zeros(n_vars, dtype=np.float64)
    ub = np.ones(n_vars, dtype=np.float64)
    # Fix node 0 (blockout structure) to color 0
    lb[0] = 1.0
    ub[0] = 1.0
    for col in range(1, n_colors):
        ub[col] = 0.0

    # Symmetry breaking: if there are non-zero nodes with edges to node 0, fix the heaviest neighbor's color <= 1
    deg_to_0: dict[int, int] = {}
    for u, v, w in edges:
        if u == 0:
            deg_to_0[idx_of[v]] = deg_to_0.get(idx_of[v], 0) + w
        elif v == 0:
            deg_to_0[idx_of[u]] = deg_to_0.get(idx_of[u], 0) + w
    if deg_to_0 and n_colors >= 3:
        first_nb = max(deg_to_0.items(), key=lambda kv: kv[1])[0]
        for col in range(2, n_colors):
            ub[first_nb * n_colors + col] = 0.0

    # Build sparse constraint matrix:
    #   (A) sum_c x_{i, c} == 1 for each node i
    #   (B) x_{u, c} + x_{v, c} - y_e <= 1 for each edge e=(u, v) and color c
    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    con_lb: list[float] = []
    con_ub: list[float] = []

    r_idx = 0
    for i in range(n_nodes):
        for col in range(n_colors):
            rows.append(r_idx)
            cols.append(i * n_colors + col)
            vals.append(1.0)
        con_lb.append(1.0)
        con_ub.append(1.0)
        r_idx += 1

    for ei, (u, v, _w) in enumerate(edges):
        iu, iv = idx_of[u], idx_of[v]
        for col in range(n_colors):
            rows.extend((r_idx, r_idx, r_idx))
            cols.extend((iu * n_colors + col, iv * n_colors + col, n_x + ei))
            vals.extend((1.0, 1.0, -1.0))
            con_lb.append(-np.inf)
            con_ub.append(1.0)
            r_idx += 1

    A = csc_matrix((vals, (rows, cols)), shape=(r_idx, n_vars))
    res = milp(
        c=c_obj,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=LinearConstraint(A, np.array(con_lb), np.array(con_ub)),
        options={"time_limit": 10.0},
    )

    if res.x is None:
        # Fallback greedy coloring (should never trigger for small K)
        colors = {0: 0}
        adj: dict[int, list[tuple[int, int]]] = {nid: [] for nid in node_ids}
        for u, v, w in edges:
            adj[u].append((v, w))
            adj[v].append((u, w))
        for nid in sorted(node_ids[1:], key=lambda n: -sum(w for _, w in adj[n])):
            best_c = min(
                range(n_colors),
                key=lambda c: sum(w for nb, w in adj[nid] if colors.get(nb) == c) + (1e-3 if c == 0 else 0.0),
            )
            colors[nid] = best_c
        status = "fallback_greedy"
    else:
        x_sol = res.x[:n_x].reshape((n_nodes, n_colors))
        colors = {node_ids[i]: int(np.argmax(x_sol[i])) for i in range(n_nodes)}
        colors[0] = 0
        status = "optimal" if res.status == 0 else f"status_{res.status}"

    conflict_w = sum(w for u, v, w in edges if colors[u] == colors[v])
    sep = 1.0 - conflict_w / max(1, total_w) if total_w > 0 else 1.0
    return ColoringResult(
        n_colors=n_colors,
        colors=colors,
        edges=edges,
        total_edge_weight=total_w,
        conflict_weight=int(conflict_w),
        separability=round(sep, 6),
        solver_used="scipy-highs-milp",
        status=status,
        solve_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )


# --------------------------------------------------------------------------- Step 3: Per-Volume Colored TSDF Fusion


def _compute_scene_bounds_zup(
    views: list[ViewInput],
    instances: list[Instance3D],
    margin_xy: float = 1.3,
    margin_z_top: float = 1.8,
) -> tuple[np.ndarray, np.ndarray]:
    bmin_y = np.array([1e9, 1e9, 1e9], dtype=np.float32)
    bmax_y = np.array([-1e9, -1e9, -1e9], dtype=np.float32)
    for v in views:
        if v.geo_mask.any():
            pts = v.geo_pos_yup[v.geo_mask]
            bmin_y = np.minimum(bmin_y, pts.min(axis=0))
            bmax_y = np.maximum(bmax_y, pts.max(axis=0))
    # Same Z-up convention as visual_hull_3d.py: (x, y, z)_zup = (x, -z, y)_yup
    zmin = np.array([bmin_y[0] - margin_xy, -bmax_y[2] - margin_xy, max(0.05, bmin_y[1])], dtype=np.float32)
    zmax = np.array([bmax_y[0] + margin_xy, -bmin_y[2] + margin_xy, bmax_y[1] + margin_z_top], dtype=np.float32)
    for inst in instances:
        zmin = np.minimum(zmin, inst.bbox_min_zup - 0.25)
        zmax = np.maximum(zmax, inst.bbox_max_zup + 0.25)
    zmin[2] = max(0.05, float(zmin[2]))
    return zmin, zmax


def _build_color_masks_per_view(
    views: list[ViewInput],
    instances: list[Instance3D],
    coloring: ColoringResult,
    use_core: bool = False,
) -> list[dict[int, np.ndarray]]:
    """For each view, build per-color union of 2D instance masks (depth-jump pixels are filtered in TSDF)."""
    n_colors = coloring.n_colors
    out: list[dict[int, np.ndarray]] = []
    for vi, view in enumerate(views):
        G = view.G
        per_c = {c: np.zeros((G, G), dtype=bool) for c in range(n_colors)}
        for inst in instances:
            src = inst.core_masks_by_view if use_core else inst.masks_by_view
            if vi in src:
                c = coloring.colors[inst.instance_id]
                per_c[c] |= src[vi]
        out.append(per_c)
    return out


def _extract_profile_2d(w_pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> tuple[list[list[float]], float]:
    ext = hi - lo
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
    return prof, slope_deg


def _extract_26cc_volumes(
    mask_by_color: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    vox_vol: float,
    prefix: str = "VH",
    min_voxels: int = 8,
    max_volumes: int = 24,
    protrusion_grid: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Extract 26-connected components per colored volume so distinct colors NEVER merge."""
    struct26 = np.ones((3, 3, 3), dtype=np.int8)
    raw_vols: list[dict[str, Any]] = []

    n_colors = mask_by_color.shape[0]
    for col in range(n_colors):
        m3 = mask_by_color[col]
        if not m3.any():
            continue
        labeled, n_comp = ndimage.label(m3, structure=struct26)
        if n_comp == 0:
            continue
        counts = np.bincount(labeled.ravel())
        for cid in range(1, n_comp + 1):
            cnt = int(counts[cid])
            if cnt < min_voxels:
                continue
            coords = np.argwhere(labeled == cid)
            w_pts = np.stack([xs[coords[:, 0]], ys[coords[:, 1]], zs[coords[:, 2]]], axis=-1)
            lo = w_pts.min(axis=0)
            hi = w_pts.max(axis=0)
            ext = hi - lo
            ctr = w_pts.mean(axis=0)
            prof, slope_deg = _extract_profile_2d(w_pts, lo, hi)
            prot_m = None
            if protrusion_grid is not None:
                pvals = protrusion_grid[coords[:, 0], coords[:, 1], coords[:, 2]]
                pvals = pvals[np.isfinite(pvals) & (pvals > 0)]
                if len(pvals):
                    prot_m = round(float(np.percentile(pvals, 95)), 3)
            raw_vols.append(
                {
                    "voxels": cnt,
                    "volumeM3": round(cnt * vox_vol, 4),
                    "volumeColor": int(col),
                    "bbox_min_zup": [round(float(x), 3) for x in lo],
                    "bbox_max_zup": [round(float(x), 3) for x in hi],
                    "center_zup": [round(float(x), 3) for x in ctr],
                    "extent_m": [round(float(x), 3) for x in ext],
                    "protrusionDepthM": prot_m,
                    "estimatedSlopeDeg": slope_deg,
                    "profile_2d": prof,
                }
            )

    raw_vols.sort(key=lambda d: -d["voxels"])
    out = []
    for rank, item in enumerate(raw_vols[:max_volumes], start=1):
        out.append({"id": f"{prefix}{rank:02d}", **item})
    return out


def _effective_fg_mask(view: ViewInput, view_idx: int, instances: list[Instance3D]) -> np.ndarray:
    """Foreground mask promoted with non-structural external (SAM 3) detections backed by finite depth+conf."""
    ext_union: np.ndarray | None = None
    for inst in instances:
        if inst.kind != "external" or inst.is_structural:
            continue
        m = inst.masks_by_view.get(view_idx)
        if m is None:
            continue
        if ext_union is None:
            ext_union = m.copy()
        else:
            ext_union |= m
    if ext_union is None:
        return view.fg_mask
    finite_d = np.isfinite(view.depth) & (view.depth > 0.1) & (view.depth < 58.0)
    return view.fg_mask | (ext_union & finite_d & (view.conf >= 0.20))


def _annotate_volumes_with_instances(
    volumes: list[dict[str, Any]],
    instances: list[Instance3D],
    coloring: ColoringResult,
) -> None:
    """Attach `semantic_label`, `instance_id`, `instance_ids`, and `semantic_labels` to overhang volumes."""
    if not volumes:
        return
    if not instances:
        for vol in volumes:
            vol.setdefault("semantic_label", "")
            vol.setdefault("instance_id", None)
        return

    for vol in volumes:
        col = int(vol.get("volumeColor", -1))
        v_lo = np.asarray(vol["bbox_min_zup"], dtype=np.float32)
        v_hi = np.asarray(vol["bbox_max_zup"], dtype=np.float32)
        v_ctr = np.asarray(vol["center_zup"], dtype=np.float32)

        same_col = [inst for inst in instances if coloring.colors.get(inst.instance_id) == col]
        pool = same_col if same_col else instances

        scored: list[tuple[float, float, Instance3D]] = []
        overlapping_ids: list[int] = []
        overlapping_labels: list[str] = []
        for inst in pool:
            i_lo = inst.bbox_min_zup
            i_hi = inst.bbox_max_zup
            iou = _aabb_iou_3d(v_lo, v_hi, i_lo, i_hi)
            # Fraction of lifted instance points inside padded volume AABB
            pts = inst.points_zup
            if len(pts):
                in_box = np.all((pts >= (v_lo - 0.15)) & (pts <= (v_hi + 0.15)), axis=1)
                pt_frac = float(in_box.mean())
            else:
                pt_frac = 0.0
            dist = float(np.linalg.norm(v_ctr - inst.center_zup))
            overlap_score = iou + 0.65 * pt_frac
            if overlap_score > 0.02:
                overlapping_ids.append(int(inst.instance_id))
                if inst.label and inst.label not in overlapping_labels:
                    overlapping_labels.append(inst.label)
            # Small bonus for non-structural labeled instances so foreground features beat roof/wall fallback
            lbl_bonus = 0.12 if (inst.label and not inst.is_structural) else (0.04 if inst.label else 0.0)
            scored.append((overlap_score + lbl_bonus, -dist, inst))

        scored.sort(key=lambda t: (-t[0], -t[1]))
        best_score, neg_dist, best_inst = scored[0]
        if best_score > 0.05 or (-neg_dist) <= 0.75:
            vol["instance_id"] = int(best_inst.instance_id)
            vol["semantic_label"] = str(best_inst.label or "")
            vol["instance_ids"] = overlapping_ids if overlapping_ids else [int(best_inst.instance_id)]
            if overlapping_labels:
                vol["semantic_labels"] = overlapping_labels
            elif best_inst.label:
                vol["semantic_labels"] = [best_inst.label]
        else:
            vol["instance_id"] = None
            vol["semantic_label"] = ""


def fuse_colored_tsdf(
    views: list[ViewInput],
    instances: list[Instance3D],
    coloring: ColoringResult,
    grid_n: int = 88,
    zmin: np.ndarray | None = None,
    zmax: np.ndarray | None = None,
    trunc_voxels: float = 4.0,
    max_back_trunc_m: float | None = None,
    depth_jump_rel: float = 0.05,
    geo_margin_m: float = 0.04,
    sky_carve_weight: float = 1.25,
    other_carve_weight: float = 1.0,
    blockout_carve_weight: float = 1.0,
    min_tsdf_weight: float = 0.25,
    iso_level: float = 0.08,
    concavity_tsdf_thr: float = 0.50,
    concavity_conf_thr: float = 0.55,
    min_concavity_views: int = 2,
    min_concavity_weight: float = 1.2,
    min_voxels: int = 8,
    min_solid_hits: int = 1,
) -> FusionResult:
    """Per-volume confidence-weighted projective TSDF with other-volume + sky free-space carving."""
    if zmin is None or zmax is None:
        zmin, zmax = _compute_scene_bounds_zup(views, instances)
    zmin = np.asarray(zmin, dtype=np.float32)
    zmax = np.asarray(zmax, dtype=np.float32)

    N = int(grid_n)
    xs = np.linspace(zmin[0], zmax[0], N, dtype=np.float32)
    ys = np.linspace(zmin[1], zmax[1], N, dtype=np.float32)
    zs = np.linspace(zmin[2], zmax[2], N, dtype=np.float32)
    vox_step = (zmax - zmin) / max(1, N - 1)
    vox_mean = float(np.mean(vox_step))
    vox_vol = float(vox_step[0] * vox_step[1] * vox_step[2])

    tau = max(0.08, float(trunc_voxels) * vox_mean)
    tau_back = tau if max_back_trunc_m is None else min(tau, max(float(max_back_trunc_m), 1.5 * vox_mean))
    tau_carve = max(0.05, 0.75 * vox_mean)

    # Noise-aware margin for concavity detection (prevents single-view depth noise from carving fake recesses)
    noise_floors = [v.noise_floor_mm for v in views if v.noise_floor_mm is not None]
    noise_floor_m = (float(np.median(noise_floors)) / 1000.0) if noise_floors else 0.04
    recess_margin = max(tau_carve, 0.14, 3.0 * noise_floor_m)

    n_colors = coloring.n_colors
    color_masks_per_view = _build_color_masks_per_view(views, instances, coloring)

    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    n_vox = N * N * N
    pts_yup = np.stack([gx.ravel(), gz.ravel(), -gy.ravel()], axis=-1).astype(np.float32)

    tsdf_num = np.zeros((n_colors, n_vox), dtype=np.float32)
    tsdf_den = np.zeros((n_colors, n_vox), dtype=np.float32)
    solid_hits = np.zeros((n_colors, n_vox), dtype=np.uint8)

    geo_outside = np.zeros(n_vox, dtype=bool)
    geo_obs_cnt = np.zeros(n_vox, dtype=np.uint8)
    paint_hits = np.zeros(n_vox, dtype=np.uint8)
    geo_min_behind = np.full(n_vox, 1e6, dtype=np.float32)
    max_protrusion = np.zeros(n_vox, dtype=np.float32)

    # Global concavity TSDF accumulators (strictly inside blockout)
    rec_num = np.zeros(n_vox, dtype=np.float32)
    rec_den = np.zeros(n_vox, dtype=np.float32)
    rec_free_views = np.zeros(n_vox, dtype=np.uint8)

    for vi, view in enumerate(views):
        G = view.G
        eff_fg = _effective_fg_mask(view, vi, instances)
        dv = eff_fg & np.isfinite(view.depth) & (view.depth > 0.1) & (view.depth < 58.0)
        dj = compute_depth_jump_mask(view.depth, dv, rel_thresh=depth_jump_rel)
        clean_d = dv & (~dj)

        R = view.w2c_cv[:3, :3].astype(np.float32)
        t = view.w2c_cv[:3, 3].astype(np.float32)
        cam = pts_yup @ R.T + t[None, :]
        z_vox = cam[:, 2]
        zs_safe = np.where(z_vox > 0.1, z_vox, 1.0)
        u = float(view.K[0, 0]) * (cam[:, 0] / zs_safe) + float(view.K[0, 2])
        vv = float(view.K[1, 1]) * (cam[:, 1] / zs_safe) + float(view.K[1, 2])
        in_f = (z_vox > 0.2) & (u >= 0.0) & (u < G) & (vv >= 0.0) & (vv < G)
        idx = np.where(in_f)[0]
        if len(idx) == 0:
            continue

        px = np.clip(np.floor(u[idx]).astype(np.int32), 0, G - 1)
        py = np.clip(np.floor(vv[idx]).astype(np.int32), 0, G - 1)
        zv = z_vox[idx]

        g_m = view.geo_mask[py, px]
        g_d = view.geo_depth[py, px]
        fg = eff_fg[py, px]
        d_obs = view.depth[py, px]
        c_obs = view.conf[py, px]
        d_ok = clean_d[py, px]

        geo_obs_cnt[idx] += 1
        paint_hits[idx] += fg.astype(np.uint8)
        strictly_out = (~g_m) | (zv < g_d - geo_margin_m)
        geo_outside[idx] |= strictly_out
        behind = np.where(g_m, zv - g_d, -1.0)
        geo_min_behind[idx] = np.minimum(geo_min_behind[idx], behind)
        prot = np.where(g_m & (g_d > zv), g_d - zv, np.where(~g_m & fg, tau_back, 0.0))
        max_protrusion[idx] = np.maximum(max_protrusion[idx], prot)

        # Build union of all instance masks in this view
        per_c = color_masks_per_view[vi]
        any_inst_px = np.zeros(len(idx), dtype=bool)
        c_hit: list[np.ndarray] = []
        for col in range(n_colors):
            mc_px = per_c[col][py, px]
            c_hit.append(mc_px)
            any_inst_px |= mc_px

        is_sky = ~fg
        # Global concavity integration (only on valid non-jump pixels inside blockout)
        g_interior_valid = g_m & d_ok & (c_obs >= concavity_conf_thr)
        if g_interior_valid.any():
            # Voxel strictly behind blockout surface, evaluate signed distance to painted surface
            # Positive sdf = painted surface is deeper than voxel -> free space (recess)
            # Negative/near-zero sdf = painted surface is at or in front of voxel -> solid
            inside_cand = g_interior_valid & (zv >= g_d + 0.04) & (zv <= d_obs + tau)
            if inside_cand.any():
                ii = idx[inside_cand]
                sdf_rec = np.clip((d_obs[inside_cand] - zv[inside_cand]) / tau, -1.0, 1.0)
                w_rec = np.clip(c_obs[inside_cand], 0.2, 1.0)
                rec_num[ii] += w_rec * sdf_rec
                rec_den[ii] += w_rec
                is_free_rec = zv[inside_cand] < (d_obs[inside_cand] - recess_margin)
                if is_free_rec.any():
                    rec_free_views[ii[is_free_rec]] += 1

        # Per-volume colored TSDF integration
        for col in range(n_colors):
            in_self = c_hit[col]
            in_other = any_inst_px & (~in_self)

            # 1) Own-volume surface integration (instance pixels of color `col`, excluding depth jumps)
            own = in_self & d_ok & (zv <= d_obs + tau_back)
            if own.any():
                ii = idx[own]
                raw_sdf = d_obs[own] - zv[own]
                tsdf_val = np.clip(raw_sdf / tau, -1.0, 1.0)
                # Confidence weight (preserve >=0.25 floor for genuine single-view overhangs while
                # weighting multi-view confident pixels up to 1.0)
                w = np.clip(c_obs[own], 0.25, 1.0)
                tsdf_num[col, ii] += w * tsdf_val
                tsdf_den[col, ii] += w
                is_surf_or_solid = raw_sdf <= (0.5 * vox_mean)
                if is_surf_or_solid.any():
                    solid_hits[col, ii[is_surf_or_solid]] += 1

            # 2) Other-volume free-space carving (smooth projective TSDF in front of other volumes; +1 beyond tau)
            if other_carve_weight > 0.0:
                carve_other = in_other & d_ok & (zv < d_obs - tau_carve)
                if carve_other.any():
                    ii = idx[carve_other]
                    sdf_c = np.clip((d_obs[carve_other] - zv[carve_other]) / tau, 0.0, 1.0)
                    w = other_carve_weight * np.clip(c_obs[carve_other], 0.35, 1.0)
                    tsdf_num[col, ii] += w * sdf_c
                    tsdf_den[col, ii] += w

            # 3) Sky free-space carving (rays hitting empty background carve entire ray with tsdf=+1)
            if sky_carve_weight > 0.0 and is_sky.any():
                ii = idx[is_sky]
                tsdf_num[col, ii] += sky_carve_weight
                tsdf_den[col, ii] += sky_carve_weight

            # 4) Unobstructed blockout free-space carving (smooth projective TSDF in front of min(g_d, d_obs))
            if blockout_carve_weight > 0.0:
                eff_d = np.where(d_ok, np.minimum(g_d, d_obs), g_d)
                bare_geo = g_m & (~in_self) & (~in_other) & (zv < eff_d - tau_carve)
                if bare_geo.any():
                    ii = idx[bare_geo]
                    sdf_b = np.clip((eff_d[bare_geo] - zv[bare_geo]) / tau, 0.0, 1.0)
                    tsdf_num[col, ii] += blockout_carve_weight * sdf_b
                    tsdf_den[col, ii] += blockout_carve_weight

    # Finalize TSDF grids
    tsdf = np.where(tsdf_den > 1e-6, tsdf_num / np.maximum(tsdf_den, 1e-6), 1.0).astype(np.float32)

    overhang_by_c = np.zeros((n_colors, n_vox), dtype=bool)
    req_solid = np.minimum(max(1, int(min_solid_hits)), np.maximum(1, geo_obs_cnt))
    for col in range(n_colors):
        overhang_by_c[col] = (
            geo_outside
            & (tsdf_den[col] >= min_tsdf_weight)
            & (solid_hits[col] >= req_solid)
            & (tsdf[col] <= iso_level)
        )

    # Concavity / recess mask: sustained multi-view positive TSDF strictly inside blockout
    rec_tsdf = np.where(rec_den > 1e-6, rec_num / np.maximum(rec_den, 1e-6), 0.0)
    req_views = np.minimum(min_concavity_views, np.maximum(1, geo_obs_cnt))
    concavity_flat = (
        (~geo_outside)
        & (geo_obs_cnt >= 2)
        & (geo_min_behind >= 0.05)
        & (rec_tsdf > concavity_tsdf_thr)
        & (rec_den >= min_concavity_weight)
        & (rec_free_views >= req_views)
    )

    tsdf_3d = tsdf.reshape((n_colors, N, N, N))
    weight_3d = tsdf_den.reshape((n_colors, N, N, N))
    ov_by_c_3d = overhang_by_c.reshape((n_colors, N, N, N))
    ov_union_3d = ov_by_c_3d.any(axis=0)
    conc_3d = concavity_flat.reshape((N, N, N))
    geo_out_3d = geo_outside.reshape((N, N, N))
    prot_3d = max_protrusion.reshape((N, N, N))

    overhangs = _extract_26cc_volumes(
        ov_by_c_3d,
        xs,
        ys,
        zs,
        vox_vol=vox_vol,
        prefix="VH",
        min_voxels=min_voxels,
        protrusion_grid=prot_3d,
    )
    _annotate_volumes_with_instances(overhangs, instances, coloring)
    concavities = _extract_26cc_volumes(
        conc_3d[None, ...],
        xs,
        ys,
        zs,
        vox_vol=vox_vol,
        prefix="VC",
        min_voxels=min_voxels,
    )

    # Silhouette-only overhang voxel count (matches legacy visual_hull_3d.py diagnostic field)
    n_views = len(views)
    min_sil_req = max(2, n_views - (1 if n_views <= 4 else 2))
    sil_only_voxels = int(
        np.count_nonzero(
            geo_outside & (geo_obs_cnt >= min_sil_req) & (paint_hits >= np.maximum(min_sil_req, geo_obs_cnt - 1))
        )
    )

    return FusionResult(
        grid_shape=(N, N, N),
        zmin=zmin,
        zmax=zmax,
        voxel_step=vox_step.astype(np.float32),
        tsdf_by_color=tsdf_3d,
        weight_by_color=weight_3d,
        overhang_mask_by_color=ov_by_c_3d,
        overhang_union_mask=ov_union_3d,
        concavity_mask=conc_3d,
        geo_outside_mask=geo_out_3d,
        overhangs=overhangs,
        concavities=concavities,
        meta={
            "tauM": round(tau, 4),
            "tauBackM": round(tau_back, 4),
            "tauCarveM": round(tau_carve, 4),
            "recessMarginM": round(recess_margin, 4),
            "noiseFloorMm": round(noise_floor_m * 1000.0, 2),
            "totalOverhangVoxels": int(ov_union_3d.sum()),
            "totalOverhangVolumeM3": round(int(ov_union_3d.sum()) * vox_vol, 4),
            "silhouetteOnlyOverhangVoxels": sil_only_voxels,
            "totalConcavityVoxels": int(conc_3d.sum()),
            "overhangClusters": len(overhangs),
            "concavityClusters": len(concavities),
        },
    )


# --------------------------------------------------------------------------- Step 4: Shifted-Seam Local Tiled High-Res TSDF


def _raised_cosine_window_1d(length: int) -> np.ndarray:
    """Exact partition-of-unity 1D window for 50% overlap (half-stride shifted tiles): sin^2(pi*(i+0.5)/L)."""
    t = (np.arange(length, dtype=np.float32) + 0.5) / float(length)
    return (np.sin(np.pi * t) ** 2).astype(np.float32)


def _merge_local_aabbs(
    boxes: list[tuple[np.ndarray, np.ndarray]],
    merge_gap_m: float = 0.0,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Iteratively merge overlapping or within-`merge_gap_m` 3D AABBs into tight pairwise-disjoint boxes."""
    if not boxes:
        return []
    cur = [(np.asarray(lo, dtype=np.float32).copy(), np.asarray(hi, dtype=np.float32).copy()) for lo, hi in boxes]
    gap = float(max(0.0, merge_gap_m))
    changed = True
    while changed:
        changed = False
        out: list[tuple[np.ndarray, np.ndarray]] = []
        used = [False] * len(cur)
        for i in range(len(cur)):
            if used[i]:
                continue
            lo_a, hi_a = cur[i]
            used[i] = True
            for j in range(i + 1, len(cur)):
                if used[j]:
                    continue
                lo_b, hi_b = cur[j]
                if np.all(lo_a <= hi_b + gap) and np.all(lo_b <= hi_a + gap):
                    lo_a = np.minimum(lo_a, lo_b)
                    hi_a = np.maximum(hi_a, hi_b)
                    used[j] = True
                    changed = True
            out.append((lo_a, hi_a))
        cur = out
    cur.sort(
        key=lambda b: (
            -float(np.prod(np.maximum(0.01, b[1] - b[0]))),
            float(b[0][0]),
            float(b[0][1]),
            float(b[0][2]),
        )
    )
    return cur


def collect_local_refinement_aabbs(
    color: int,
    instances: list[Instance3D],
    coloring: ColoringResult,
    active_coarse_mask: np.ndarray | None = None,
    coarse_zmin: np.ndarray | None = None,
    coarse_zmax: np.ndarray | None = None,
    fine_voxel_size: float = 0.05,
    pad_m: float | None = None,
    merge_gap_m: float = 0.0,
    include_thin_instances: bool = True,
    thin_min_points: int = 6,
    thin_min_conf: float = 0.65,
    z_floor_m: float = 0.05,
    views: list[ViewInput] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Collect tight local AABBs for one color: coarse 26-CC clusters UNION lifted thin instances, merged."""
    pad = float(pad_m) if pad_m is not None else max(0.12, 2.5 * float(fine_voxel_size))
    raw_boxes: list[tuple[np.ndarray, np.ndarray]] = []

    if active_coarse_mask is not None and coarse_zmin is not None and coarse_zmax is not None and active_coarse_mask.any():
        cN = active_coarse_mask.shape
        xs_c = np.linspace(float(coarse_zmin[0]), float(coarse_zmax[0]), cN[0], dtype=np.float32)
        ys_c = np.linspace(float(coarse_zmin[1]), float(coarse_zmax[1]), cN[1], dtype=np.float32)
        zs_c = np.linspace(float(coarse_zmin[2]), float(coarse_zmax[2]), cN[2], dtype=np.float32)
        struct26 = np.ones((3, 3, 3), dtype=np.int8)
        labeled, _ = ndimage.label(active_coarse_mask, structure=struct26)
        for sl in ndimage.find_objects(labeled):
            if sl is None:
                continue
            sx, sy, sz = sl
            lo = np.array([xs_c[sx.start], ys_c[sy.start], zs_c[sz.start]], dtype=np.float32) - pad
            hi = np.array([xs_c[sx.stop - 1], ys_c[sy.stop - 1], zs_c[sz.stop - 1]], dtype=np.float32) + pad
            lo[2] = max(z_floor_m, float(lo[2]))
            raw_boxes.append((lo, hi))

    if include_thin_instances:
        noise_floor_m = (
            max((float(v.noise_floor_mm) for v in views if v.noise_floor_mm is not None), default=10.0) / 1000.0
            if views
            else 0.01
        )
        strong_prot_thr = max(0.12, 2.7 * noise_floor_m)
        if active_coarse_mask is not None and coarse_zmin is not None and coarse_zmax is not None:
            coarse_step_m = float(
                np.mean((coarse_zmax - coarse_zmin) / np.maximum(1, np.array(active_coarse_mask.shape) - 1))
            )
        else:
            coarse_step_m = 0.18
        subvoxel_extent_thr = 1.25 * coarse_step_m

        for inst in instances:
            if coloring.colors.get(inst.instance_id) != color:
                continue
            if len(inst.points_zup) == 0:
                continue
            is_multiview = len(inst.views_seen) >= 2
            is_overhang_like = inst.kind in ("overhang", "mixed", "external") and inst.mean_conf >= 0.35
            is_strong_prot = False
            if not (is_multiview or is_overhang_like):
                if len(inst.points_zup) >= thin_min_points and inst.mean_conf >= thin_min_conf:
                    ext = inst.bbox_max_zup - inst.bbox_min_zup
                    is_subvoxel_detail = float(np.max(ext)) <= subvoxel_extent_thr
                    if is_subvoxel_detail:
                        is_strong_prot = True
                    elif views and inst.masks_by_view:
                        prots: list[np.ndarray] = []
                        for vidx, mask2d in inst.masks_by_view.items():
                            if 0 <= vidx < len(views):
                                vv = views[vidx]
                                gm_in = mask2d & vv.geo_mask
                                if gm_in.any():
                                    prots.append(vv.geo_depth[gm_in] - vv.depth[gm_in])
                        if prots:
                            med_prot = float(np.median(np.concatenate(prots)))
                            is_strong_prot = med_prot >= strong_prot_thr
                        else:
                            is_strong_prot = True
                    else:
                        is_strong_prot = True
            if is_multiview or is_overhang_like or is_strong_prot:
                lo = inst.bbox_min_zup.astype(np.float32) - pad
                hi = inst.bbox_max_zup.astype(np.float32) + pad
                lo[2] = max(z_floor_m, float(lo[2]))
                raw_boxes.append((lo, hi))

    return _merge_local_aabbs(raw_boxes, merge_gap_m=merge_gap_m)


def _prepare_color_tile_context(
    views: list[ViewInput],
    color_masks_per_view: list[dict[int, np.ndarray]],
    depth_cache: list[tuple[np.ndarray, np.ndarray]],
    color: int,
    other_carve_weight: float,
    instances: list[Instance3D] | None = None,
) -> list[dict[str, Any]]:
    """Precompute per-view projection params and boolean/depth maps once per colored volume."""
    n_colors = len(color_masks_per_view[0]) if color_masks_per_view else 0
    ctx: list[dict[str, Any]] = []
    for vi, view in enumerate(views):
        G = view.G
        clean_d = depth_cache[vi][1]
        eff_fg = _effective_fg_mask(view, vi, instances) if instances else view.fg_mask
        per_c = color_masks_per_view[vi]
        self_mask = per_c[color]
        other_mask = np.zeros((G, G), dtype=bool)
        for oc in range(n_colors):
            if oc != color:
                other_mask |= per_c[oc]
        ctx.append({
            "G": G,
            "R": view.w2c_cv[:3, :3].astype(np.float32),
            "t": view.w2c_cv[:3, 3].astype(np.float32),
            "fx": float(view.K[0, 0]),
            "fy": float(view.K[1, 1]),
            "cx": float(view.K[0, 2]),
            "cy": float(view.K[1, 2]),
            "geo_mask": view.geo_mask,
            "geo_depth": view.geo_depth,
            "depth": view.depth,
            "self_clean": self_mask & clean_d,
            "other_clean": other_mask & clean_d,
            "is_sky": ~eff_fg,
            "bare_geo": view.geo_mask & (~self_mask) & (~other_mask),
            "eff_d": np.where(clean_d, np.minimum(view.geo_depth, view.depth), view.geo_depth).astype(np.float32),
            "self_w": np.clip(view.conf, 0.25, 1.0).astype(np.float32),
            "other_w": (float(other_carve_weight) * np.clip(view.conf, 0.35, 1.0)).astype(np.float32),
        })
    return ctx


def _integrate_tile_tsdf(
    tile_ctx: list[dict[str, Any]],
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    tau: float,
    tau_back: float,
    tau_carve: float,
    geo_margin_m: float,
    sky_carve_weight: float,
    other_carve_weight: float,
    blockout_carve_weight: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrate confidence-weighted projective TSDF for one colored volume inside a single local tile."""
    nx, ny, nz = len(xs), len(ys), len(zs)
    n_vox = nx * ny * nz

    vox_mean = float(np.mean([
        xs[1] - xs[0] if nx > 1 else tau / 4.0,
        ys[1] - ys[0] if ny > 1 else tau / 4.0,
        zs[1] - zs[0] if nz > 1 else tau / 4.0,
    ]))
    inv_tau = np.float32(1.0 / max(1e-6, tau))
    solid_thr = np.float32(0.5 * vox_mean)

    num = np.zeros(n_vox, dtype=np.float32)
    den = np.zeros(n_vox, dtype=np.float32)
    solid = np.zeros(n_vox, dtype=np.uint8)
    geo_out = np.zeros(n_vox, dtype=bool)

    for vc in tile_ctx:
        G = vc["G"]
        R = vc["R"]
        t = vc["t"]
        # Separable 1D-broadcast projection of Z-up (xs, ys, zs) -> Y-up (xs, zs, -ys) -> OpenCV cam
        cz_xy = (R[2, 0] * xs)[:, None] + (-R[2, 2] * ys)[None, :] + t[2]
        cam_z = (cz_xy[:, :, None] + (R[2, 1] * zs)[None, None, :]).ravel()
        if float(cam_z.max()) <= 0.2:
            continue

        cx_xy = (R[0, 0] * xs)[:, None] + (-R[0, 2] * ys)[None, :] + t[0]
        cam_x = (cx_xy[:, :, None] + (R[0, 1] * zs)[None, None, :]).ravel()
        cy_xy = (R[1, 0] * xs)[:, None] + (-R[1, 2] * ys)[None, :] + t[1]
        cam_y = (cy_xy[:, :, None] + (R[1, 1] * zs)[None, None, :]).ravel()

        inv_z = np.float32(1.0) / np.maximum(cam_z, np.float32(0.1))
        u = vc["fx"] * (cam_x * inv_z) + vc["cx"]
        vv = vc["fy"] * (cam_y * inv_z) + vc["cy"]
        in_f = (cam_z > 0.2) & (u >= 0.0) & (u < G) & (vv >= 0.0) & (vv < G)
        idx = np.flatnonzero(in_f)
        if len(idx) == 0:
            continue

        px = u[idx].astype(np.int32)
        py = vv[idx].astype(np.int32)
        z_i = cam_z[idx]

        g_m = vc["geo_mask"][py, px]
        g_d = vc["geo_depth"][py, px]
        geo_out[idx] |= (~g_m) | (z_i < g_d - geo_margin_m)

        # Sub-pixel bilinear depth sampling inside continuous regions (avoids staircase
        # quantization at 2-5 cm voxel grids while falling back to nearest-neighbor across
        # depth discontinuities or mask edges).
        uf = u[idx] - np.float32(0.5)
        vf = vv[idx] - np.float32(0.5)
        x0 = np.clip(np.floor(uf).astype(np.int32), 0, G - 1)
        y0 = np.clip(np.floor(vf).astype(np.int32), 0, G - 1)
        x1 = np.minimum(x0 + 1, G - 1)
        y1 = np.minimum(y0 + 1, G - 1)
        wx = np.clip(uf - x0, np.float32(0.0), np.float32(1.0))
        wy = np.clip(vf - y0, np.float32(0.0), np.float32(1.0))

        d_nn = vc["depth"][py, px]
        sc = vc["self_clean"]
        d_map = vc["depth"]
        c00 = sc[y0, x0]
        c10 = sc[y0, x1]
        c01 = sc[y1, x0]
        c11 = sc[y1, x1]
        d00 = d_map[y0, x0]
        d10 = d_map[y0, x1]
        d01 = d_map[y1, x0]
        d11 = d_map[y1, x1]
        d_min = np.minimum(np.minimum(d00, d10), np.minimum(d01, d11))
        d_max = np.maximum(np.maximum(d00, d10), np.maximum(d01, d11))
        bilin_ok = c00 & c10 & c01 & c11 & ((d_max - d_min) <= np.float32(max(0.08, 1.5 * tau)))
        d_bilin = (
            (np.float32(1.0) - wy) * ((np.float32(1.0) - wx) * d00 + wx * d10)
            + wy * ((np.float32(1.0) - wx) * d01 + wx * d11)
        )
        d_obs = np.where(bilin_ok, d_bilin, d_nn)

        own = vc["self_clean"][py, px] & (z_i <= d_obs + tau_back)
        if own.any():
            ii = idx[own]
            raw_sdf = d_obs[own] - z_i[own]
            tsdf_val = np.clip(raw_sdf * inv_tau, -1.0, 1.0)
            w = vc["self_w"][py[own], px[own]]
            num[ii] += w * tsdf_val
            den[ii] += w
            s_hit = raw_sdf <= solid_thr
            if s_hit.any():
                solid[ii[s_hit]] += 1

        if other_carve_weight > 0.0:
            co = vc["other_clean"][py, px] & (z_i < d_obs - tau_carve)
            if co.any():
                ii = idx[co]
                sdf_c = np.clip((d_obs[co] - z_i[co]) * inv_tau, 0.0, 1.0)
                w = vc["other_w"][py[co], px[co]]
                num[ii] += w * sdf_c
                den[ii] += w

        if sky_carve_weight > 0.0:
            is_sky = vc["is_sky"][py, px]
            if is_sky.any():
                ii = idx[is_sky]
                num[ii] += sky_carve_weight
                den[ii] += sky_carve_weight

        if blockout_carve_weight > 0.0:
            bg_mask = vc["bare_geo"][py, px]
            if bg_mask.any():
                eff_d = vc["eff_d"][py, px]
                bg = bg_mask & (z_i < eff_d - tau_carve)
                if bg.any():
                    ii = idx[bg]
                    sdf_b = np.clip((eff_d[bg] - z_i[bg]) * inv_tau, 0.0, 1.0)
                    num[ii] += blockout_carve_weight * sdf_b
                    den[ii] += blockout_carve_weight

    tsdf_tile = np.where(den > 1e-6, num / np.maximum(den, 1e-6), 1.0).astype(np.float32)
    return (
        tsdf_tile.reshape((nx, ny, nz)),
        den.reshape((nx, ny, nz)),
        (solid > 0).reshape((nx, ny, nz)),
        geo_out.reshape((nx, ny, nz)),
    )


def extract_tsdf_isosurface_mesh(
    tsdf: np.ndarray,
    weight: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    zs: np.ndarray,
    min_weight: float = 0.25,
    iso_level: float = 0.0,
    valid_mask: np.ndarray | None = None,
    taubin_iters: int = 2,
    filter_unobserved_shells: bool = True,
) -> dict[str, Any]:
    """Extract sub-voxel continuous zero-crossing isosurface mesh from a float32 TSDF volume.

    Unlike coarse 26-CC voxel bounding boxes, Marching Cubes interpolates the
    continuous signed-distance zero crossing to sub-voxel accuracy (~5-15 mm on
    a 2-5 cm grid) and returns vertices (Z-up), faces, smooth normals, and an
    optional `trimesh.Trimesh` object.

    When `filter_unobserved_shells=True` (Curless & Levoy 1996 rule), triangles
    created solely by the transition from an observed negative TSDF region into
    an unobserved (`weight < min_weight`) interior void are discarded, leaving
    only true observed zero-crossing surfaces.
    """
    from skimage.measure import marching_cubes

    vol = np.asarray(tsdf, dtype=np.float32).copy()
    w = np.asarray(weight, dtype=np.float32)
    obs = w >= float(min_weight)
    if valid_mask is not None:
        obs &= np.asarray(valid_mask, dtype=bool)
    invalid = ~obs
    # Set unobserved / exterior voxels strictly positive so the surface closes cleanly
    vol[invalid] = 1.0

    # Pad with +1.0 border so surfaces touching the AABB boundary stay closed/watertight
    vol_pad = np.pad(vol, pad_width=1, mode="constant", constant_values=1.0)
    obs_pad = np.pad(obs, pad_width=1, mode="constant", constant_values=False)
    if not (np.any(vol_pad <= iso_level) and np.any(vol_pad > iso_level)):
        return {
            "vertices_zup": np.zeros((0, 3), dtype=np.float32),
            "faces": np.zeros((0, 3), dtype=np.int32),
            "normals_zup": np.zeros((0, 3), dtype=np.float32),
            "numVertices": 0,
            "numFaces": 0,
            "mesh": None,
        }

    dx = float(xs[1] - xs[0]) if len(xs) > 1 else 0.05
    dy = float(ys[1] - ys[0]) if len(ys) > 1 else 0.05
    dz = float(zs[1] - zs[0]) if len(zs) > 1 else 0.05
    verts_idx, faces, normals, _vals = marching_cubes(vol_pad, level=float(iso_level), spacing=(dx, dy, dz))

    # Curless & Levoy observed-zero-crossing filter: discard fake back-wall shells
    # produced where an observed negative TSDF band meets unobserved (w < min_weight) voxels.
    if filter_unobserved_shells and len(faces) > 0:
        tri_center = verts_idx[faces].mean(axis=1)
        ci = np.clip(np.floor(tri_center[:, 0] / max(dx, 1e-9)).astype(np.int32), 0, vol_pad.shape[0] - 2)
        cj = np.clip(np.floor(tri_center[:, 1] / max(dy, 1e-9)).astype(np.int32), 0, vol_pad.shape[1] - 2)
        ck = np.clip(np.floor(tri_center[:, 2] / max(dz, 1e-9)).astype(np.int32), 0, vol_pad.shape[2] - 2)
        has_obs_pos = np.zeros(len(faces), dtype=bool)
        has_obs_neg = np.zeros(len(faces), dtype=bool)
        for di in (0, 1):
            for dj in (0, 1):
                for dk in (0, 1):
                    o_c = obs_pad[ci + di, cj + dj, ck + dk]
                    v_c = vol_pad[ci + di, cj + dj, ck + dk]
                    has_obs_pos |= o_c & (v_c > iso_level)
                    has_obs_neg |= o_c & (v_c <= iso_level)
        keep_f = has_obs_pos & has_obs_neg
        if np.any(keep_f):
            faces = faces[keep_f]
        else:
            return {
                "vertices_zup": np.zeros((0, 3), dtype=np.float32),
                "faces": np.zeros((0, 3), dtype=np.int32),
                "normals_zup": np.zeros((0, 3), dtype=np.float32),
                "numVertices": 0,
                "numFaces": 0,
                "mesh": None,
            }

    # Remove the 1-voxel padding offset to land in exact world Z-up coordinates
    origin = np.array([float(xs[0]) - dx, float(ys[0]) - dy, float(zs[0]) - dz], dtype=np.float64)
    verts_zup = verts_idx.astype(np.float64) + origin[None, :]
    faces_i = faces.astype(np.int64)

    # Compact unused vertices after face filtering
    used_v, inv_idx = np.unique(faces_i.reshape(-1), return_inverse=True)
    verts_zup = verts_zup[used_v]
    faces_i = inv_idx.reshape(-1, 3)
    normals = normals[used_v]

    mesh_obj = None
    try:
        import trimesh
        mesh_obj = trimesh.Trimesh(vertices=verts_zup, faces=faces_i, process=True)
        if taubin_iters > 0 and len(mesh_obj.vertices) > 4:
            trimesh.smoothing.filter_taubin(mesh_obj, iterations=int(taubin_iters))
        if mesh_obj.is_volume and mesh_obj.volume < 0:
            mesh_obj.invert()
        verts_zup = np.asarray(mesh_obj.vertices, dtype=np.float32)
        faces_i = np.asarray(mesh_obj.faces, dtype=np.int32)
        normals_out = np.asarray(mesh_obj.vertex_normals, dtype=np.float32)
    except Exception:
        verts_zup = verts_zup.astype(np.float32)
        faces_i = faces_i.astype(np.int32)
        normals_out = normals.astype(np.float32)

    return {
        "vertices_zup": verts_zup,
        "faces": faces_i,
        "normals_zup": normals_out,
        "numVertices": int(len(verts_zup)),
        "numFaces": int(len(faces_i)),
        "mesh": mesh_obj,
    }


def _refine_single_aabb_tsdf(
    tile_ctx: list[dict[str, Any]],
    color: int,
    bbox_min_zup: np.ndarray,
    bbox_max_zup: np.ndarray,
    fine_voxel_size: float,
    tile_voxels: int,
    trunc_voxels: float,
    geo_margin_m: float,
    sky_carve_weight: float,
    other_carve_weight: float,
    blockout_carve_weight: float,
    min_tsdf_weight: float,
    iso_level: float,
    cull_support_pts: np.ndarray | None = None,
    max_dim: int = 224,
    allow_coarsen: bool = False,
    extract_mesh: bool = False,
) -> dict[str, Any]:
    """Evaluate exact half-stride shifted-seam raised-cosine partition-of-unity TSDF inside one local AABB.

    Never silently degrades `fine_voxel_size` when an AABB exceeds `max_dim`:
    by default (`allow_coarsen=False`) oversized boxes are subdivided along their
    longest axis into overlapping chunks evaluated at the EXACT requested voxel size.
    """
    T = max(8, int(tile_voxels))
    if T % 2 != 0:
        T += 1
    stride = T // 2

    lo = np.asarray(bbox_min_zup, dtype=np.float32)
    hi = np.asarray(bbox_max_zup, dtype=np.float32)
    vox_sz = float(fine_voxel_size)
    dims = np.maximum(4, np.ceil((hi - lo) / vox_sz).astype(np.int32) + 1)
    resolution_degraded = False
    if np.any(dims > max_dim):
        if not allow_coarsen:
            # Subdivide along longest axis into overlapping chunks so exact resolution is preserved!
            axis = int(np.argmax(dims))
            n_chunks = int(math.ceil(float(dims[axis]) / float(max(32, max_dim - 16))))
            span = float(hi[axis] - lo[axis])
            step = span / float(n_chunks)
            overlap = float(max(0.10, trunc_voxels * vox_sz))
            all_pts: list[np.ndarray] = []
            all_vols: list[dict[str, Any]] = []
            all_meshes: list[Any] = []
            total_vox = 0
            total_tiles_eval = 0
            total_tiles_skip = 0
            for ci in range(n_chunks):
                c_lo = lo.copy()
                c_hi = hi.copy()
                c_lo[axis] = max(float(lo[axis]), float(lo[axis]) + ci * step - (overlap if ci > 0 else 0.0))
                c_hi[axis] = min(float(hi[axis]), float(lo[axis]) + (ci + 1) * step + (overlap if ci + 1 < n_chunks else 0.0))
                sub = _refine_single_aabb_tsdf(
                    tile_ctx=tile_ctx,
                    color=color,
                    bbox_min_zup=c_lo,
                    bbox_max_zup=c_hi,
                    fine_voxel_size=vox_sz,
                    tile_voxels=tile_voxels,
                    trunc_voxels=trunc_voxels,
                    geo_margin_m=geo_margin_m,
                    sky_carve_weight=sky_carve_weight,
                    other_carve_weight=other_carve_weight,
                    blockout_carve_weight=blockout_carve_weight,
                    min_tsdf_weight=min_tsdf_weight,
                    iso_level=iso_level,
                    cull_support_pts=cull_support_pts,
                    max_dim=max_dim,
                    allow_coarsen=False,
                    extract_mesh=extract_mesh,
                )
                total_tiles_eval += int(sub["tilesEvaluated"])
                total_tiles_skip += int(sub["tilesSkipped"])
                # Trim overlap half-margin to avoid double-counting voxels across chunks
                pts_c = sub["points_zup"]
                if len(pts_c) > 0:
                    cut_lo = float(lo[axis]) + ci * step - (1e-5 if ci == 0 else 0.0)
                    cut_hi = float(lo[axis]) + (ci + 1) * step + (1e-5 if ci + 1 == n_chunks else 0.0)
                    keep = (pts_c[:, axis] >= cut_lo) & (pts_c[:, axis] <= cut_hi)
                    pts_c = pts_c[keep]
                    all_pts.append(pts_c)
                    total_vox += int(len(pts_c))
                all_vols.extend(sub["volumes"])
                if extract_mesh and sub.get("isosurface") and sub["isosurface"].get("mesh") is not None:
                    all_meshes.append(sub["isosurface"]["mesh"])
            merged_pts = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 3), dtype=np.float32)
            vox_vol = float(vox_sz ** 3)
            out_dict: dict[str, Any] = {
                "color": int(color),
                "voxelSizeM": round(float(vox_sz), 4),
                "resolutionDegraded": False,
                "chunksEvaluated": n_chunks,
                "gridShape": [int(d) for d in dims],
                "originZup": [round(float(x), 3) for x in lo],
                "bboxMinZup": [round(float(x), 3) for x in lo],
                "bboxMaxZup": [round(float(x), 3) for x in hi],
                "tilesEvaluated": total_tiles_eval,
                "tilesSkipped": total_tiles_skip,
                "voxels": int(total_vox),
                "volumeM3": round(int(total_vox) * vox_vol, 4),
                "points_zup": merged_pts,
                "volumes": all_vols,
            }
            if extract_mesh:
                import trimesh
                merged_mesh = trimesh.util.concatenate(all_meshes) if all_meshes else None
                out_dict["isosurface"] = {
                    "mesh": merged_mesh,
                    "numVertices": int(len(merged_mesh.vertices)) if merged_mesh is not None else 0,
                    "numFaces": int(len(merged_mesh.faces)) if merged_mesh is not None else 0,
                }
            return out_dict
        scale = float(np.max(dims)) / float(max_dim)
        vox_sz = float(vox_sz * scale)
        dims = np.maximum(4, np.ceil((hi - lo) / vox_sz).astype(np.int32) + 1)
        resolution_degraded = True

    nx, ny, nz = int(dims[0]), int(dims[1]), int(dims[2])
    xs = lo[0] + np.arange(nx, dtype=np.float32) * vox_sz
    ys = lo[1] + np.arange(ny, dtype=np.float32) * vox_sz
    zs = lo[2] + np.arange(nz, dtype=np.float32) * vox_sz

    tau = float(trunc_voxels) * vox_sz
    tau_back = tau
    tau_carve = max(0.04, 1.0 * vox_sz)

    blend_num = np.zeros((nx, ny, nz), dtype=np.float32)
    blend_den = np.zeros((nx, ny, nz), dtype=np.float32)
    weight_acc = np.zeros((nx, ny, nz), dtype=np.float32)
    win_acc = np.zeros((nx, ny, nz), dtype=np.float32)
    solid_any = np.zeros((nx, ny, nz), dtype=bool)
    geo_out_any = np.zeros((nx, ny, nz), dtype=bool)

    def tile_starts(n_dim: int) -> list[int]:
        if n_dim <= T:
            return [0]
        starts = list(range(0, n_dim - T + 1, stride))
        if starts[-1] + T < n_dim:
            starts.append(n_dim - T)
        return starts

    sx_list = tile_starts(nx)
    sy_list = tile_starts(ny)
    sz_list = tile_starts(nz)
    n_tiles_total = len(sx_list) * len(sy_list) * len(sz_list)

    # Optional O(1) sparse tile skip inside large multi-tile local boxes using union of
    # coarse voxels + lifted thin-instance 3D points (padded by >= max(0.30m, 1.5*tau) so
    # every active voxel and all of its overlapping shifted-seam neighbor tiles are preserved).
    supp_occ = None
    supp_ds = 4
    supp_pad_cells = 0
    if cull_support_pts is not None and len(cull_support_pts) > 0 and n_tiles_total > 1:
        cull_pad = max(0.30, 1.5 * tau)
        in_box = np.all((cull_support_pts >= lo - cull_pad) & (cull_support_pts <= hi + cull_pad), axis=-1)
        pts_b = cull_support_pts[in_box]
        if len(pts_b) > 0:
            gnx = (nx + supp_ds - 1) // supp_ds
            gny = (ny + supp_ds - 1) // supp_ds
            gnz = (nz + supp_ds - 1) // supp_ds
            supp_occ = np.zeros((gnx, gny, gnz), dtype=bool)
            ijk = np.floor((pts_b - lo[None, :]) / (vox_sz * supp_ds)).astype(np.int32)
            ijk[:, 0] = np.clip(ijk[:, 0], 0, gnx - 1)
            ijk[:, 1] = np.clip(ijk[:, 1], 0, gny - 1)
            ijk[:, 2] = np.clip(ijk[:, 2], 0, gnz - 1)
            supp_occ[ijk[:, 0], ijk[:, 1], ijk[:, 2]] = True
            supp_pad_cells = max(1, int(math.ceil(cull_pad / (vox_sz * supp_ds))))

    tiles_evaluated = 0
    tiles_skipped = 0

    for i0 in sx_list:
        i1 = min(nx, i0 + T)
        wx = _raised_cosine_window_1d(i1 - i0)
        if i0 == 0:
            wx[: min(stride, len(wx))] = np.maximum(wx[: min(stride, len(wx))], 0.5)
        if i1 == nx:
            wx[max(0, len(wx) - stride):] = np.maximum(wx[max(0, len(wx) - stride):], 0.5)
        for j0 in sy_list:
            j1 = min(ny, j0 + T)
            wy = _raised_cosine_window_1d(j1 - j0)
            if j0 == 0:
                wy[: min(stride, len(wy))] = np.maximum(wy[: min(stride, len(wy))], 0.5)
            if j1 == ny:
                wy[max(0, len(wy) - stride):] = np.maximum(wy[max(0, len(wy) - stride):], 0.5)
            for k0 in sz_list:
                k1 = min(nz, k0 + T)
                if supp_occ is not None:
                    ci0 = max(0, i0 // supp_ds - supp_pad_cells)
                    ci1 = min(supp_occ.shape[0], (i1 - 1) // supp_ds + supp_pad_cells + 1)
                    cj0 = max(0, j0 // supp_ds - supp_pad_cells)
                    cj1 = min(supp_occ.shape[1], (j1 - 1) // supp_ds + supp_pad_cells + 1)
                    ck0 = max(0, k0 // supp_ds - supp_pad_cells)
                    ck1 = min(supp_occ.shape[2], (k1 - 1) // supp_ds + supp_pad_cells + 1)
                    if not supp_occ[ci0:ci1, cj0:cj1, ck0:ck1].any():
                        tiles_skipped += 1
                        continue

                wz = _raised_cosine_window_1d(k1 - k0)
                if k0 == 0:
                    wz[: min(stride, len(wz))] = np.maximum(wz[: min(stride, len(wz))], 0.5)
                if k1 == nz:
                    wz[max(0, len(wz) - stride):] = np.maximum(wz[max(0, len(wz) - stride):], 0.5)

                t_tsdf, t_w, t_solid, t_gout = _integrate_tile_tsdf(
                    tile_ctx=tile_ctx,
                    xs=xs[i0:i1],
                    ys=ys[j0:j1],
                    zs=zs[k0:k1],
                    tau=tau,
                    tau_back=tau_back,
                    tau_carve=tau_carve,
                    geo_margin_m=geo_margin_m,
                    sky_carve_weight=sky_carve_weight,
                    other_carve_weight=other_carve_weight,
                    blockout_carve_weight=blockout_carve_weight,
                )

                W3 = wx[:, None, None] * wy[None, :, None] * wz[None, None, :]
                sl = (slice(i0, i1), slice(j0, j1), slice(k0, k1))
                blend_num[sl] += W3 * t_w * t_tsdf
                blend_den[sl] += W3 * t_w
                weight_acc[sl] += W3 * t_w
                win_acc[sl] += W3
                solid_any[sl] |= t_solid
                geo_out_any[sl] |= t_gout
                tiles_evaluated += 1

    fine_tsdf = np.where(blend_den > 1e-6, blend_num / np.maximum(blend_den, 1e-6), 1.0).astype(np.float32)
    fine_weight = np.where(win_acc > 1e-6, weight_acc / np.maximum(win_acc, 1e-6), 0.0).astype(np.float32)
    fine_mask = geo_out_any & solid_any & (fine_weight >= min_tsdf_weight) & (fine_tsdf <= iso_level)
    vox_vol = float(vox_sz ** 3)

    coords = np.argwhere(fine_mask)
    pts_zup = (
        np.stack([xs[coords[:, 0]], ys[coords[:, 1]], zs[coords[:, 2]]], axis=-1).astype(np.float32)
        if len(coords)
        else np.zeros((0, 3), dtype=np.float32)
    )

    vols = _extract_26cc_volumes(
        fine_mask[None, ...],
        xs,
        ys,
        zs,
        vox_vol=vox_vol,
        prefix=f"VHR{color}_",
        min_voxels=max(8, int(round(0.004 / max(1e-6, vox_vol)))),
    )

    out_res: dict[str, Any] = {
        "color": int(color),
        "voxelSizeM": round(float(vox_sz), 4),
        "resolutionDegraded": bool(resolution_degraded),
        "chunksEvaluated": 1,
        "gridShape": [nx, ny, nz],
        "originZup": [round(float(x), 3) for x in lo],
        "bboxMinZup": [round(float(x), 3) for x in lo],
        "bboxMaxZup": [round(float(x), 3) for x in hi],
        "tilesEvaluated": tiles_evaluated,
        "tilesSkipped": tiles_skipped,
        "voxels": int(fine_mask.sum()),
        "volumeM3": round(int(fine_mask.sum()) * vox_vol, 4),
        "tsdf": fine_tsdf,
        "weight": fine_weight,
        "mask": fine_mask,
        "xs": xs,
        "ys": ys,
        "zs": zs,
        "points_zup": pts_zup,
        "volumes": vols,
    }
    if extract_mesh:
        # Keep the continuous positive TSDF band outside the surface intact so
        # Marching Cubes interpolates the exact zero crossing (mask only voxels
        # with insufficient weight or strictly inside the blockout).
        # Also clear stray negative noise where solid_any is False.
        tsdf_mc = fine_tsdf.copy()
        tsdf_mc[(~solid_any) & (tsdf_mc <= iso_level)] = 1.0
        out_res["isosurface"] = extract_tsdf_isosurface_mesh(
            tsdf=tsdf_mc,
            weight=fine_weight,
            xs=xs,
            ys=ys,
            zs=zs,
            min_weight=min_tsdf_weight,
            iso_level=0.0,
            valid_mask=geo_out_any,
            taubin_iters=1,
        )
    return out_res


def refine_shifted_seam_tsdf(
    views: list[ViewInput],
    instances: list[Instance3D],
    coloring: ColoringResult,
    color: int,
    bbox_min_zup: np.ndarray | None = None,
    bbox_max_zup: np.ndarray | None = None,
    fine_voxel_size: float = 0.05,
    tile_voxels: int = 32,
    trunc_voxels: float = 4.0,
    depth_jump_rel: float = 0.05,
    geo_margin_m: float = 0.04,
    sky_carve_weight: float = 1.25,
    other_carve_weight: float = 1.0,
    blockout_carve_weight: float = 1.0,
    min_tsdf_weight: float = 0.25,
    iso_level: float = 0.08,
    active_coarse_mask: np.ndarray | None = None,
    coarse_zmin: np.ndarray | None = None,
    coarse_zmax: np.ndarray | None = None,
    local_aabbs: list[tuple[np.ndarray, np.ndarray]] | None = None,
    include_thin_instances: bool = True,
    aabb_pad_m: float | None = None,
    aabb_merge_gap_m: float = 0.0,
    color_masks_per_view: list[dict[int, np.ndarray]] | None = None,
    depth_cache: list[tuple[np.ndarray, np.ndarray]] | None = None,
    max_dim: int = 224,
    allow_coarsen: bool = False,
    extract_mesh: bool = False,
) -> dict[str, Any]:
    """Shifted-seam local tiled high-res (4-6 cm) TSDF with raised-cosine partition-of-unity blending.

    Supports two modes:
      1. Explicit single-AABB mode (`bbox_min_zup` & `bbox_max_zup` provided, `active_coarse_mask=None`,
         `local_aabbs=None`): evaluates all half-stride overlapping tiles over that exact box and returns
         dense `tsdf`/`weight`/`mask`/`xs`/`ys`/`zs` arrays.
      2. Local cluster + thin-instance AABB mode (default when `active_coarse_mask` or `local_aabbs` is
         provided, or when `bbox_min_zup`/`bbox_max_zup` are omitted): tiles tightly per coarse 26-CC
         cluster AABB UNION lifted thin-instance 3D AABBs (merged into pairwise-disjoint padded boxes),
         preserving exact raised-cosine partition-of-unity blending inside each local AABB.
    """
    if color_masks_per_view is None:
        color_masks_per_view = _build_color_masks_per_view(views, instances, coloring)
    if depth_cache is None:
        depth_cache = []
        for vi, view in enumerate(views):
            eff_fg = _effective_fg_mask(view, vi, instances)
            dv = eff_fg & np.isfinite(view.depth) & (view.depth > 0.1) & (view.depth < 58.0)
            dj = compute_depth_jump_mask(view.depth, dv, rel_thresh=depth_jump_rel)
            depth_cache.append((dv, dv & (~dj)))

    tile_ctx = _prepare_color_tile_context(
        views=views,
        color_masks_per_view=color_masks_per_view,
        depth_cache=depth_cache,
        color=color,
        other_carve_weight=other_carve_weight,
        instances=instances,
    )

    # Mode 1: Explicit single-box evaluation (exact dense grid, zero tile skipping)
    if local_aabbs is None and bbox_min_zup is not None and bbox_max_zup is not None and active_coarse_mask is None:
        single = _refine_single_aabb_tsdf(
            tile_ctx=tile_ctx,
            color=color,
            bbox_min_zup=bbox_min_zup,
            bbox_max_zup=bbox_max_zup,
            fine_voxel_size=fine_voxel_size,
            tile_voxels=tile_voxels,
            trunc_voxels=trunc_voxels,
            geo_margin_m=geo_margin_m,
            sky_carve_weight=sky_carve_weight,
            other_carve_weight=other_carve_weight,
            blockout_carve_weight=blockout_carve_weight,
            min_tsdf_weight=min_tsdf_weight,
            iso_level=iso_level,
            cull_support_pts=None,
            max_dim=max_dim,
            allow_coarsen=allow_coarsen,
            extract_mesh=extract_mesh,
        )
        single["boxCount"] = 1
        single["localBoxes"] = [{
            "bbox_min_zup": single["bboxMinZup"],
            "bbox_max_zup": single["bboxMaxZup"],
            "gridShape": single["gridShape"],
            "voxelSizeM": single["voxelSizeM"],
            "tilesEvaluated": single["tilesEvaluated"],
            "tilesSkipped": single["tilesSkipped"],
            "voxels": single["voxels"],
            "volumeM3": single["volumeM3"],
        }]
        return single

    # Mode 2: Tight local cluster AABBs UNION lifted thin-instance 3D AABBs (merged into disjoint boxes)
    if local_aabbs is None:
        boxes = collect_local_refinement_aabbs(
            color=color,
            instances=instances,
            coloring=coloring,
            active_coarse_mask=active_coarse_mask,
            coarse_zmin=coarse_zmin,
            coarse_zmax=coarse_zmax,
            fine_voxel_size=fine_voxel_size,
            pad_m=aabb_pad_m,
            merge_gap_m=aabb_merge_gap_m,
            include_thin_instances=include_thin_instances,
            views=views,
        )
        if not boxes and bbox_min_zup is not None and bbox_max_zup is not None:
            boxes = [(np.asarray(bbox_min_zup, dtype=np.float32), np.asarray(bbox_max_zup, dtype=np.float32))]
    else:
        boxes = _merge_local_aabbs(local_aabbs, merge_gap_m=aabb_merge_gap_m)

    if not boxes:
        return {
            "color": int(color),
            "voxelSizeM": round(float(fine_voxel_size), 4),
            "gridShape": [0, 0, 0],
            "boxCount": 0,
            "localBoxes": [],
            "tilesEvaluated": 0,
            "tilesSkipped": 0,
            "voxels": 0,
            "volumeM3": 0.0,
            "points_zup": np.zeros((0, 3), dtype=np.float32),
            "volumes": [],
        }

    # Build combined 3D support points for safe O(1) off-diagonal tile culling inside large local boxes
    supp_clouds: list[np.ndarray] = []
    if active_coarse_mask is not None and coarse_zmin is not None and coarse_zmax is not None and active_coarse_mask.any():
        cN = active_coarse_mask.shape
        xs_c = np.linspace(float(coarse_zmin[0]), float(coarse_zmax[0]), cN[0], dtype=np.float32)
        ys_c = np.linspace(float(coarse_zmin[1]), float(coarse_zmax[1]), cN[1], dtype=np.float32)
        zs_c = np.linspace(float(coarse_zmin[2]), float(coarse_zmax[2]), cN[2], dtype=np.float32)
        cc = np.argwhere(active_coarse_mask)
        supp_clouds.append(np.stack([xs_c[cc[:, 0]], ys_c[cc[:, 1]], zs_c[cc[:, 2]]], axis=-1).astype(np.float32))
    for inst in instances:
        if coloring.colors.get(inst.instance_id) == color and len(inst.points_zup) > 0:
            supp_clouds.append(inst.points_zup.astype(np.float32))
    cull_support_pts = np.concatenate(supp_clouds, axis=0) if supp_clouds else None

    all_pts: list[np.ndarray] = []
    all_iso_meshes: list[Any] = []
    raw_vols: list[dict[str, Any]] = []
    local_boxes_meta: list[dict[str, Any]] = []
    tiles_evaluated = 0
    tiles_skipped = 0
    total_voxels = 0
    total_vol_m3 = 0.0
    max_dims = [0, 0, 0]
    eff_vox_sizes: list[float] = []
    any_degraded = False

    for lo, hi in boxes:
        sub = _refine_single_aabb_tsdf(
            tile_ctx=tile_ctx,
            color=color,
            bbox_min_zup=lo,
            bbox_max_zup=hi,
            fine_voxel_size=fine_voxel_size,
            tile_voxels=tile_voxels,
            trunc_voxels=trunc_voxels,
            geo_margin_m=geo_margin_m,
            sky_carve_weight=sky_carve_weight,
            other_carve_weight=other_carve_weight,
            blockout_carve_weight=blockout_carve_weight,
            min_tsdf_weight=min_tsdf_weight,
            iso_level=iso_level,
            cull_support_pts=cull_support_pts,
            max_dim=max_dim,
            allow_coarsen=allow_coarsen,
            extract_mesh=extract_mesh,
        )
        if sub.get("resolutionDegraded"):
            any_degraded = True
        tiles_evaluated += int(sub["tilesEvaluated"])
        tiles_skipped += int(sub["tilesSkipped"])
        total_voxels += int(sub["voxels"])
        total_vol_m3 += float(sub["volumeM3"])
        eff_vox_sizes.append(float(sub["voxelSizeM"]))
        for a in range(3):
            max_dims[a] = max(max_dims[a], int(sub["gridShape"][a]))
        if len(sub["points_zup"]):
            all_pts.append(sub["points_zup"])
        if extract_mesh and sub.get("isosurface") and sub["isosurface"].get("mesh") is not None:
            all_iso_meshes.append(sub["isosurface"]["mesh"])
        for vrec in sub["volumes"]:
            v_copy = dict(vrec)
            v_copy["volumeColor"] = int(color)
            raw_vols.append(v_copy)
        local_boxes_meta.append({
            "bbox_min_zup": sub["bboxMinZup"],
            "bbox_max_zup": sub["bboxMaxZup"],
            "gridShape": sub["gridShape"],
            "voxelSizeM": sub["voxelSizeM"],
            "tilesEvaluated": sub["tilesEvaluated"],
            "tilesSkipped": sub["tilesSkipped"],
            "voxels": sub["voxels"],
            "volumeM3": sub["volumeM3"],
        })

    raw_vols.sort(key=lambda d: -int(d["voxels"]))
    vols_ranked = []
    for rank, item in enumerate(raw_vols[:32], start=1):
        item["id"] = f"VHR{color}_{rank:02d}"
        vols_ranked.append(item)

    pts_concat = np.concatenate(all_pts, axis=0) if all_pts else np.zeros((0, 3), dtype=np.float32)
    out_m2: dict[str, Any] = {
        "color": int(color),
        "voxelSizeM": round(float(np.mean(eff_vox_sizes)) if eff_vox_sizes else float(fine_voxel_size), 4),
        "resolutionDegraded": any_degraded,
        "gridShape": max_dims,
        "boxCount": len(boxes),
        "localBoxes": local_boxes_meta,
        "tilesEvaluated": tiles_evaluated,
        "tilesSkipped": tiles_skipped,
        "voxels": total_voxels,
        "volumeM3": round(total_vol_m3, 4),
        "points_zup": pts_concat,
        "volumes": vols_ranked,
    }
    if extract_mesh:
        import trimesh
        merged_iso = trimesh.util.concatenate(all_iso_meshes) if all_iso_meshes else None
        out_m2["isosurface"] = {
            "mesh": merged_iso,
            "numVertices": int(len(merged_iso.vertices)) if merged_iso is not None else 0,
            "numFaces": int(len(merged_iso.faces)) if merged_iso is not None else 0,
        }
    return out_m2


# --------------------------------------------------------------------------- External SAM 3 Mask Loading


def _decode_rle_mask(rle: dict[str, Any]) -> np.ndarray:
    """Decode uncompressed COCO-style RLE dict {'size': [H, W], 'counts': [int, ...]} into (H, W) bool."""
    h, w = int(rle["size"][0]), int(rle["size"][1])
    counts = [int(c) for c in rle["counts"]]
    flat = np.zeros(h * w, dtype=bool)
    pos = 0
    val = False
    for run in counts:
        if val:
            flat[pos: min(h * w, pos + run)] = True
        pos += run
        val = not val
    return flat.reshape((h, w), order="F")


_STRUCTURAL_SEMANTIC_LABELS: frozenset[str] = frozenset({
    "roof",
    "wall",
    "plinth",
    "ground",
    "floor",
    "ceiling",
    "sky",
    "facade",
})


def load_external_masks(
    masks_path: Path | str,
    views: list[ViewInput],
) -> dict[str, list[np.ndarray | dict[str, Any]]]:
    """Load precomputed SAM 3 / external 2D instance masks from a `.npz` or `.json` file.

    Supported `.npz` layouts:
      - `sam3_masks.py` indexed layout: `masks_{vi}` (`bool[K,H,W]`), optional `scores_{vi}`,
        `labels_{vi}`, `is_structural_{vi}`, and `view_names` (`str[V]`). Returns per-mask metadata
        dicts `{"mask", "score", "label", "is_structural"}` when scores/labels are present.
      - `<view_id>`: `(K, H, W)` bool/uint8 stack, `(H, W)` bool mask, or `(H, W)` int label map (`1..K`).
      - `<view_id>__<idx>` / `<view_id>_<idx>`: individual `(H, W)` masks grouped by `view_id`.
      - `masks` + `view_ids`: parallel arrays (with optional `scores`, `labels`).

    Supported `.json` layouts:
      - `{view_id: [mask_entry, ...]}` (or wrapped under top-level `"views"` or `"masks"`), where
        each `mask_entry` is a 2D list, a path string (`.png`/`.npy`), or a dict with `"mask"`,
        `"path"`, `"rle"`, or `"bbox"` (`[x0, y0, x1, y1]`), plus optional `"label"`, `"score"`,
        `"is_structural"`.
    """
    path = Path(masks_path)
    if not path.is_file():
        raise FileNotFoundError(f"External masks file not found: {path}")

    view_by_id = {v.view_id: v for v in views}
    out: dict[str, list[np.ndarray | dict[str, Any]]] = {v.view_id: [] for v in views}

    def _split_array(arr: np.ndarray) -> list[np.ndarray]:
        a = np.asarray(arr)
        if a.ndim == 3:
            return [a[i] > 0 for i in range(a.shape[0])]
        if a.ndim == 2:
            if np.issubdtype(a.dtype, np.integer) and int(a.max()) > 1:
                return [(a == cid) for cid in range(1, int(a.max()) + 1) if (a == cid).any()]
            return [a > 0]
        return []

    def _wrap_entry(mask: np.ndarray, entry: dict[str, Any]) -> np.ndarray | dict[str, Any]:
        if any(k in entry for k in ("label", "score", "is_structural")):
            lbl = str(entry.get("label", "") or "")
            return {
                "mask": np.asarray(mask, dtype=bool),
                "label": lbl,
                "score": float(entry.get("score", 1.0)),
                "is_structural": bool(entry.get("is_structural", lbl in _STRUCTURAL_SEMANTIC_LABELS)),
            }
        return np.asarray(mask, dtype=bool)

    suf = path.suffix.lower()
    if suf == ".npz":
        data = np.load(path, allow_pickle=False)
        keys = set(data.files)

        # Layout A: sam3_masks.py indexed layout (`masks_{vi}`, `scores_{vi}`, `labels_{vi}`, `view_names`)
        indexed_mask_keys = sorted(
            [k for k in keys if k.startswith("masks_") and k[len("masks_"):].isdigit()],
            key=lambda k: int(k[len("masks_"):]),
        )
        if indexed_mask_keys:
            view_names = [str(x) for x in data["view_names"]] if "view_names" in keys else [v.view_id for v in views]
            for mk in indexed_mask_keys:
                vi = int(mk[len("masks_"):])
                vid = view_names[vi] if vi < len(view_names) else (views[vi].view_id if vi < len(views) else None)
                if vid is None or vid not in out:
                    continue
                m_stack = np.asarray(data[mk])
                if m_stack.ndim == 2:
                    m_stack = m_stack[None, ...]
                if m_stack.ndim != 3 or m_stack.shape[0] == 0:
                    continue
                k_cnt = m_stack.shape[0]
                scores_arr = data[f"scores_{vi}"] if f"scores_{vi}" in keys else None
                labels_arr = data[f"labels_{vi}"] if f"labels_{vi}" in keys else None
                struct_arr = data[f"is_structural_{vi}"] if f"is_structural_{vi}" in keys else None
                has_meta = (scores_arr is not None) or (labels_arr is not None) or (struct_arr is not None)
                for j in range(k_cnt):
                    bm = np.asarray(m_stack[j]) > 0
                    if has_meta:
                        lbl = str(labels_arr[j]) if (labels_arr is not None and j < len(labels_arr)) else ""
                        sc = float(scores_arr[j]) if (scores_arr is not None and j < len(scores_arr)) else 1.0
                        is_st = (
                            bool(struct_arr[j])
                            if (struct_arr is not None and j < len(struct_arr))
                            else (lbl in _STRUCTURAL_SEMANTIC_LABELS)
                        )
                        out[vid].append({
                            "mask": bm,
                            "label": lbl,
                            "score": sc,
                            "is_structural": is_st,
                        })
                    else:
                        out[vid].append(bm)
            return out

        # Layout B: flat parallel arrays `masks` + `view_ids` (with optional `scores` / `labels`)
        if "masks" in keys and "view_ids" in keys:
            m_arr = data["masks"]
            v_ids = [str(x) for x in data["view_ids"]]
            scores_arr = data["scores"] if "scores" in keys else None
            labels_arr = data["labels"] if "labels" in keys else None
            has_meta = (scores_arr is not None) or (labels_arr is not None)
            for j, (vid, m) in enumerate(zip(v_ids, m_arr)):
                if vid not in out:
                    continue
                bm = np.asarray(m) > 0
                if has_meta:
                    lbl = str(labels_arr[j]) if (labels_arr is not None and j < len(labels_arr)) else ""
                    sc = float(scores_arr[j]) if (scores_arr is not None and j < len(scores_arr)) else 1.0
                    out[vid].append({
                        "mask": bm,
                        "label": lbl,
                        "score": sc,
                        "is_structural": lbl in _STRUCTURAL_SEMANTIC_LABELS,
                    })
                else:
                    out[vid].append(bm)
        else:
            # Layout C: `<view_id>` or `<view_id>_<idx>`
            for k in sorted(keys):
                if k in out:
                    out[k].extend(_split_array(data[k]))
                else:
                    for vid in view_by_id:
                        if k.startswith(f"{vid}__") or k.startswith(f"{vid}_"):
                            out[vid].extend(_split_array(data[k]))
                            break
        return out

    if suf == ".json":
        raw = json.loads(path.read_text())
        if isinstance(raw, dict):
            if "views" in raw and isinstance(raw["views"], dict):
                mapping = raw["views"]
            elif "masks" in raw and isinstance(raw["masks"], dict):
                mapping = raw["masks"]
            else:
                mapping = raw
        else:
            raise ValueError(f"Unsupported SAM 3 JSON structure in {path}")

        base_dir = path.parent
        for vid, entries in mapping.items():
            if vid not in out or not isinstance(entries, list):
                continue
            G = view_by_id[vid].G
            for entry in entries:
                if isinstance(entry, str):
                    p = Path(entry)
                    if not p.is_absolute():
                        p = base_dir / p
                    if p.suffix.lower() == ".npy":
                        out[vid].extend(_split_array(np.load(p)))
                    else:
                        im = np.asarray(Image.open(p).convert("L"))
                        out[vid].append(im > 127)
                elif isinstance(entry, dict):
                    if "mask" in entry:
                        out[vid].append(_wrap_entry(np.asarray(entry["mask"]) > 0, entry))
                    elif "path" in entry:
                        p = Path(entry["path"])
                        if not p.is_absolute():
                            p = base_dir / p
                        if p.suffix.lower() == ".npy":
                            for m in _split_array(np.load(p)):
                                out[vid].append(_wrap_entry(m, entry))
                        else:
                            out[vid].append(_wrap_entry(np.asarray(Image.open(p).convert("L")) > 127, entry))
                    elif "rle" in entry:
                        out[vid].append(_wrap_entry(_decode_rle_mask(entry["rle"]), entry))
                    elif "bbox" in entry:
                        x0, y0, x1, y1 = [int(round(float(c))) for c in entry["bbox"]]
                        bm = np.zeros((G, G), dtype=bool)
                        bm[max(0, y0):min(G, y1), max(0, x0):min(G, x1)] = True
                        out[vid].append(_wrap_entry(bm, entry))
                elif isinstance(entry, list):
                    out[vid].append(np.asarray(entry) > 0)
        return out

    raise ValueError(f"Unsupported external masks extension '{suf}'; expected .npz or .json")


# --------------------------------------------------------------------------- End-to-end Pipeline & Sheet Rendering


def run_instancerecon_pipeline(
    views: list[ViewInput],
    n_colors: int = 4,
    grid_n: int = 88,
    external_masks: dict[str, list[np.ndarray | dict[str, Any]]] | None = None,
    include_interior: bool = False,
    refine_local: bool = True,
    fine_voxel_size: float = 0.05,
    tile_voxels: int = 32,
    solver: str = "auto",
    **kwargs: Any,
) -> dict[str, Any]:
    """Run full InstanceRecon pipeline: lifting+matching -> N-coloring -> colored TSDF -> shifted-seam refinement."""
    t_start = time.perf_counter()

    # Step 1: Multi-view 2D mask lifting & cross-view matching
    t1 = time.perf_counter()
    instances, inst_stats = extract_multiview_instances(
        views=views,
        external_masks=external_masks,
        include_interior=include_interior,
        **{k: v for k, v in kwargs.items() if k in {
            "depth_jump_rel", "min_overhang_px", "min_interior_px", "min_conf_interior",
            "front_protrusion_m", "match_thresh", "depth_tol_abs", "depth_tol_rel",
            "aabb_merge_iou", "reproj_dilate_px", "restrict_structural_to_excess",
        }},
    )
    t_step1_ms = (time.perf_counter() - t1) * 1000.0

    # Sample blockout points in Z-up for proximity graph node 0
    b_clouds = []
    for v in views:
        if v.geo_mask.any():
            pts = mc.yup_to_zup(v.geo_pos_yup[v.geo_mask][::4]).astype(np.float32)
            b_clouds.append(pts)
    blockout_pts = np.concatenate(b_clouds, axis=0) if b_clouds else np.zeros((0, 3), dtype=np.float32)

    # Step 2: Proximity-weighted N-coloring (with blockout node 0 fixed to color 0)
    coloring = solve_volume_coloring(
        instances=instances,
        blockout_pts_zup=blockout_pts,
        n_colors=n_colors,
        voxel_size=float(kwargs.get("graph_voxel_size", 0.14)),
        dilation_radius_m=float(kwargs.get("dilation_radius_m", 0.30)),
        solver=solver,
    )

    # Step 3: Per-volume confidence-weighted projective TSDF + free-space carving
    t3 = time.perf_counter()
    fusion = fuse_colored_tsdf(
        views=views,
        instances=instances,
        coloring=coloring,
        grid_n=grid_n,
        **{k: v for k, v in kwargs.items() if k in {
            "zmin", "zmax", "trunc_voxels", "max_back_trunc_m", "depth_jump_rel",
            "geo_margin_m", "sky_carve_weight", "other_carve_weight", "blockout_carve_weight",
            "min_tsdf_weight", "iso_level", "concavity_tsdf_thr", "concavity_conf_thr",
            "min_concavity_views", "min_concavity_weight", "min_voxels",
        }},
    )
    t_step3_ms = (time.perf_counter() - t3) * 1000.0

    # Step 4: Shifted-seam local high-res TSDF refinement per cluster AABB UNION thin-instance AABBs
    t4 = time.perf_counter()
    refined_summaries = []
    refined_pts_list: list[np.ndarray] = []
    if refine_local:
        depth_jump_rel = float(kwargs.get("depth_jump_rel", 0.05))
        shared_color_masks = _build_color_masks_per_view(views, instances, coloring)
        shared_depth_cache: list[tuple[np.ndarray, np.ndarray]] = []
        for vi, view in enumerate(views):
            eff_fg = _effective_fg_mask(view, vi, instances)
            dv = eff_fg & np.isfinite(view.depth) & (view.depth > 0.1) & (view.depth < 58.0)
            dj = compute_depth_jump_mask(view.depth, dv, rel_thresh=depth_jump_rel)
            shared_depth_cache.append((dv, dv & (~dj)))

        for col in range(coloring.n_colors):
            m_c = fusion.overhang_mask_by_color[col]
            local_boxes = collect_local_refinement_aabbs(
                color=col,
                instances=instances,
                coloring=coloring,
                active_coarse_mask=m_c,
                coarse_zmin=fusion.zmin,
                coarse_zmax=fusion.zmax,
                fine_voxel_size=fine_voxel_size,
                pad_m=kwargs.get("aabb_pad_m"),
                merge_gap_m=float(kwargs.get("aabb_merge_gap_m", 0.0)),
                include_thin_instances=bool(kwargs.get("include_thin_instances", True)),
                views=views,
            )
            if not local_boxes:
                continue
            ref = refine_shifted_seam_tsdf(
                views=views,
                instances=instances,
                coloring=coloring,
                color=col,
                fine_voxel_size=fine_voxel_size,
                tile_voxels=tile_voxels,
                depth_jump_rel=depth_jump_rel,
                active_coarse_mask=m_c,
                coarse_zmin=fusion.zmin,
                coarse_zmax=fusion.zmax,
                local_aabbs=local_boxes,
                color_masks_per_view=shared_color_masks,
                depth_cache=shared_depth_cache,
            )
            _annotate_volumes_with_instances(ref["volumes"], instances, coloring)
            refined_summaries.append({
                "color": ref["color"],
                "voxelSizeM": ref["voxelSizeM"],
                "gridShape": ref["gridShape"],
                "boxCount": ref["boxCount"],
                "localBoxes": ref["localBoxes"],
                "tilesEvaluated": ref["tilesEvaluated"],
                "tilesSkipped": ref["tilesSkipped"],
                "voxels": ref["voxels"],
                "volumeM3": ref["volumeM3"],
                "volumes": ref["volumes"],
            })
            if len(ref["points_zup"]):
                refined_pts_list.append(ref["points_zup"])
            fusion.refined_overhangs.extend(ref["volumes"])
    t_step4_ms = (time.perf_counter() - t4) * 1000.0
    refined_points_zup = (
        np.concatenate(refined_pts_list, axis=0) if refined_pts_list else np.zeros((0, 3), dtype=np.float32)
    )

    # Serialize discovered instances (replacement for hardcoded elem_bucket proposals!)
    instance_records = []
    for inst in instances:
        instance_records.append({
            "instanceId": inst.instance_id,
            "volumeColor": coloring.colors[inst.instance_id],
            "kind": inst.kind,
            "semantic_label": inst.label,
            "meanScore": round(float(inst.mean_score), 3),
            "isStructural": bool(inst.is_structural),
            "viewsSeen": inst.views_seen,
            "viewCount": len(inst.views_seen),
            "pointCount": int(len(inst.points_zup)),
            "meanConf": round(inst.mean_conf, 3),
            "bbox_min_zup": [round(float(x), 3) for x in inst.bbox_min_zup],
            "bbox_max_zup": [round(float(x), 3) for x in inst.bbox_max_zup],
            "center_zup": [round(float(x), 3) for x in inst.center_zup],
            "extent_m": [round(float(x), 3) for x in (inst.bbox_max_zup - inst.bbox_min_zup)],
        })

    return {
        "instances": instances,
        "instanceRecords": instance_records,
        "instanceStats": inst_stats,
        "coloring": coloring,
        "fusion": fusion,
        "refined": refined_summaries,
        "refinedPointsZup": refined_points_zup,
        "fineRefined": bool(refine_local),
        "fineVoxelSizeM": float(fine_voxel_size),
        "timingMs": {
            "step1_lifting_matching": round(t_step1_ms, 1),
            "step2_graph_coloring": round(coloring.solve_ms, 1),
            "step3_colored_tsdf": round(t_step3_ms, 1),
            "step4_shifted_seam_refine": round(t_step4_ms, 1),
            "total": round((time.perf_counter() - t_start) * 1000.0, 1),
        },
    }


def render_colored_hull_sheet(fusion: FusionResult, out_path: Path) -> None:
    """Render 3-orthographic projection sheet showing per-volume colored overhangs + blockout."""
    N = fusion.grid_shape[0]
    geo_only = ~fusion.geo_outside_mask
    S = 320
    sheet = Image.new("RGB", (S * 3 + 32, S + 56), (14, 16, 21))
    dr = ImageDraw.Draw(sheet)
    try:
        fh = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
        fs = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 12)
    except Exception:
        fh = fs = ImageFont.load_default()

    palette = [
        np.array([250, 204, 21], dtype=np.uint8),   # color 0: gold
        np.array([34, 211, 238], dtype=np.uint8),   # color 1: cyan
        np.array([52, 211, 153], dtype=np.uint8),   # color 2: emerald
        np.array([251, 146, 60], dtype=np.uint8),   # color 3: orange
        np.array([167, 139, 250], dtype=np.uint8),  # color 4+: violet
    ]

    dr.text(
        (12, 10),
        f"INSTANCERECON COLORED TSDF ({N}^3, N={fusion.overhang_mask_by_color.shape[0]} vols) · "
        f"{len(fusion.overhangs)} overhangs ({fusion.meta['totalOverhangVolumeM3']:.2f} m^3) · "
        f"{fusion.meta['totalConcavityVoxels']} concav vox",
        fill=(238, 242, 248),
        font=fh,
    )

    axes = [("Front Ortho (X-Z)", 1), ("Side Ortho (Y-Z)", 0), ("Plan Ortho (X-Y)", 2)]
    for pi, (lbl, ax) in enumerate(axes):
        rgb = np.full((N, N, 3), 24, dtype=np.uint8)
        g2d = geo_only.any(axis=ax).T[::-1]
        rgb[g2d] = np.array([105, 112, 124], dtype=np.uint8)
        c2d = fusion.concavity_mask.any(axis=ax).T[::-1]
        rgb[c2d] = np.array([217, 70, 239], dtype=np.uint8)
        for col in range(fusion.overhang_mask_by_color.shape[0]):
            e2d = fusion.overhang_mask_by_color[col].any(axis=ax).T[::-1]
            rgb[e2d] = palette[col % len(palette)]
        im = Image.fromarray(rgb).resize((S, S), Image.Resampling.NEAREST)
        ox = 8 + pi * (S + 8)
        sheet.paste(im, (ox, 44))
        dr.text((ox + 6, 26), lbl, fill=(195, 204, 216), font=fs)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path)


def to_visual_hull_json(
    res: dict[str, Any],
    sheet_name: str = "instancerecon_hull_sheet.png",
    sam3_masks_path: str | None = None,
    external_masks_loaded: int = 0,
) -> dict[str, Any]:
    """Format pipeline result into a schema compatible with visual_hull.json + InstanceRecon metadata."""
    fusion: FusionResult = res["fusion"]
    coloring: ColoringResult = res["coloring"]
    voxel_step = [round(float(x), 3) for x in fusion.voxel_step]
    voxel_size_m = round(float(np.mean(fusion.voxel_step)), 4)
    fine_refined = bool(res.get("fineRefined", bool(res.get("refined"))))
    refined_list = res.get("refined", [])
    fine_total_voxels = sum(int(r.get("voxels", 0)) for r in refined_list)
    fine_total_boxes = sum(int(r.get("boxCount", 1)) for r in refined_list)

    coloring_dict = {
        "nColors": coloring.n_colors,
        "solver": coloring.solver_used,
        "status": coloring.status,
        "edgeCount": len(coloring.edges),
        "totalEdgeWeight": coloring.total_edge_weight,
        "conflictWeight": coloring.conflict_weight,
        "separability": coloring.separability,
        "solveMs": coloring.solve_ms,
    }
    sil_only = int(fusion.meta.get("silhouetteOnlyOverhangVoxels", 0))
    depth_tol = round(float(fusion.meta.get("tauCarveM", voxel_size_m)), 3)
    min_recess = round(float(fusion.meta.get("recessMarginM", depth_tol)), 3)
    discovered_labels = sorted({
        str(rec.get("semantic_label", "")).strip()
        for rec in res.get("instanceRecords", [])
        if str(rec.get("semantic_label", "")).strip()
    })

    return {
        "source": "instancerecon-colored-tsdf",
        "grid": fusion.grid_shape[0],
        "voxelStepM": voxel_step,
        "voxel_size_m": voxel_size_m,
        "totalOverhangVoxels": fusion.meta["totalOverhangVoxels"],
        "totalOverhangVolumeM3": fusion.meta["totalOverhangVolumeM3"],
        "overhangs": fusion.overhangs,
        "concavities": fusion.concavities,
        "totalConcavityVoxels": fusion.meta["totalConcavityVoxels"],
        "silhouetteOnlyOverhangVoxels": sil_only,
        "depthToleranceM": depth_tol,
        "minResolvableRecessM": min_recess,
        "stats": {
            "totalOverhangVoxels": fusion.meta["totalOverhangVoxels"],
            "totalOverhangVolumeM3": fusion.meta["totalOverhangVolumeM3"],
            "overhangClusters": len(fusion.overhangs),
            "totalConcavityVoxels": fusion.meta["totalConcavityVoxels"],
            "concavityClusters": len(fusion.concavities),
            "silhouetteOnlyOverhangVoxels": sil_only,
            "voxelSizeM": voxel_size_m,
            "fineRefinedVoxels": fine_total_voxels,
            "fineRefinedBoxes": fine_total_boxes,
            "timingMs": res["timingMs"],
        },
        "instancerecon": {
            "num_volumes": coloring.n_colors,
            "coloring_conflicts": coloring.conflict_weight,
            "total_edge_weight": coloring.total_edge_weight,
            "edge_count": len(coloring.edges),
            "separability": coloring.separability,
            "solver": coloring.solver_used,
            "status": coloring.status,
            "solve_ms": coloring.solve_ms,
            "fine_refined": fine_refined,
            "fine_voxel_size_m": round(float(res.get("fineVoxelSizeM", 0.05)), 4),
            "fine_local_boxes": fine_total_boxes,
            "fine_voxels": fine_total_voxels,
            "sam3_masks_path": sam3_masks_path,
            "external_masks_loaded": int(external_masks_loaded),
            "discovered_semantic_labels": discovered_labels,
            "instance_stats": res["instanceStats"],
            "tsdf_params": fusion.meta,
            "timing_ms": res["timingMs"],
        },
        "coloring": coloring_dict,
        "instances": res["instanceRecords"],
        "instanceStats": res["instanceStats"],
        "shiftedSeamRefined": refined_list,
        "tsdfParams": fusion.meta,
        "timingMs": res["timingMs"],
        "sheet": sheet_name,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="InstanceRecon multi-view colored TSDF volume decomposition ($0 CPU).")
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--grid", type=int, default=88)
    ap.add_argument("--n-colors", type=int, default=4)
    ap.add_argument("--include-interior", action="store_true")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--fine-voxel-m", type=float, default=0.05)
    ap.add_argument("--tile-voxels", type=int, default=32)
    ap.add_argument("--suffix", default="", help="Optional MapAnything filename suffix (e.g. _poseonly)")
    args = ap.parse_args()

    views = load_views_from_dir(Path(args.views_dir), suffix=args.suffix)
    res = run_instancerecon_pipeline(
        views=views,
        n_colors=args.n_colors,
        grid_n=args.grid,
        include_interior=args.include_interior,
        refine_local=not args.no_refine,
        fine_voxel_size=args.fine_voxel_m,
        tile_voxels=args.tile_voxels,
    )
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sheet_name = "instancerecon_hull_sheet.png"
    render_colored_hull_sheet(res["fusion"], out_dir / sheet_name)
    out_json = to_visual_hull_json(res, sheet_name=sheet_name)
    (out_dir / "instancerecon_hull.json").write_text(json.dumps(out_json, indent=2))
    print(json.dumps({
        "ok": True,
        "instances3d": len(res["instances"]),
        "separability": res["coloring"].separability,
        "overhangClusters": len(res["fusion"].overhangs),
        "totalOverhangVoxels": out_json["totalOverhangVoxels"],
        "totalOverhangVolumeM3": out_json["totalOverhangVolumeM3"],
        "totalConcavityVoxels": out_json["totalConcavityVoxels"],
        "timingMs": res["timingMs"],
    }, indent=2))


if __name__ == "__main__":
    main()

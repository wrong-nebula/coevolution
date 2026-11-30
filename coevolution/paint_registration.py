#!/usr/bin/env python3
"""Paint-to-geometry registration: does a painted view sit on the blockout's silhouette?

Replaces the old "silhouette IoU" check, which thresholded colour distance from the top-corner median
and therefore counted studio gradients, vignettes and soft ground shadows as foreground (a correctly
placed Seedream paint scored 0.40 on it). This compares EDGES instead:

  1. strong painted edges, kept only where their orientation matches the blockout silhouette's
     (texture and backdrop edges at other angles are ignored),
  2. distance from every blockout silhouette pixel to the nearest such edge,
  3. a small search over shift (+/- 16 px at G) and scale (+/- 6 %) for the best alignment.

Per view it reports
  score        share of silhouette pixels with a matching painted edge within 3 px, as painted
  aligned      the same share after the best small shift/scale (what a snap could recover)
  dx, dy, s    that best alignment, in G-buffer pixels / scale about the silhouette centre
  medianPx     median silhouette-to-edge distance, as painted
  legacyIou    the old IoU, kept only for comparison

numpy + scipy + Pillow only, so it runs under the system python3 the painter and bakers use.

  paint_registration.py split-grid <grid.png> <out_dir> '<views json>'   (used by mv_grid_paint.mjs)
  paint_registration.py score-views --views-dir <dir>                    (re-score painted tiles)
  paint_registration.py bench --views-dir <dir> [--bench-dir <dir>]      (paint_model_bench results)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage, optimize

try:
    import cv2
except ImportError:  # pragma: no cover - optional fallback for minimal system python
    cv2 = None

# Calibrated on 2026-11-29 (docs/COEVOLUTION_V3_BENCHMARK.md §18, 52 labelled cases): every paint
# that sits on the blockout, or is off by a shift/scale the snap can undo, reaches an ALIGNED score
# >= 0.910; every bad case (a reframed paint, shift beyond the search range, 10 % scale, 4 deg rotation,
# edge clutter, blank) stays <= 0.893. The margin is narrow: treat 0.88-0.92 as a judgement call.
ACCEPT_ALIGNED = 0.90        # retry a grid when any measurable tile is below this
EDGE_PERCENTILE = 80         # painted pixels above this gradient percentile count as edges
MIN_OUTER_CUES = 300         # fewer outer-silhouette pixels than this (a close-up): add occlusion edges
WITHIN_PX = 3.0
TRUNC_PX = 6.0               # chamfer truncation for the alignment search
MAX_SHIFT_PX = 16
MAX_SCALE = 0.06


def load_geo_mask(nrm_path: Path, G: int) -> np.ndarray:
    return np.frombuffer(Path(nrm_path).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1, :, 3] > 0.5


def load_geo_depth(pos_path: Path, G: int) -> np.ndarray:
    return np.frombuffer(Path(pos_path).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1, :, 3].astype(np.float64)


def load_view_geometry(views_dir: Path, v: dict) -> tuple[np.ndarray, np.ndarray | None]:
    G = int(v["gbuffSize"])
    mask = load_geo_mask(Path(views_dir) / v["geoNrmBin"], G)
    pos = Path(views_dir) / v.get("geoPosBin", "")
    return mask, (load_geo_depth(pos, G) if v.get("geoPosBin") and pos.is_file() else None)


def _to_float_rgb(img, G: int) -> np.ndarray:
    if isinstance(img, Image.Image):
        im = img
    elif isinstance(img, np.ndarray):
        arr = img
        if arr.dtype != np.uint8:
            arr = np.clip(arr * (255.0 if float(np.nanmax(arr)) <= 1.5 else 1.0), 0, 255).astype(np.uint8)
        im = Image.fromarray(arr)
    else:
        im = Image.open(img)
    return np.asarray(im.convert("RGB").resize((G, G), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0


def legacy_iou(rgb: np.ndarray, geo_mask: np.ndarray) -> float:
    """The old check, unchanged, for comparison only."""
    G = geo_mask.shape[0]
    bg = np.median(np.concatenate([rgb[:16, :16].reshape(-1, 3), rgb[:16, -16:].reshape(-1, 3)]), axis=0)
    fg = np.linalg.norm(rgb - bg[None, None, :], axis=-1) > 0.055
    ys = np.where(geo_mask.any(axis=1))[0]
    if len(ys):
        fg[min(G, int(ys.max()) + 4):, :] = False
    return float((geo_mask & fg).sum()) / max(1, int((geo_mask | fg).sum()))


N_BINS = 8                    # edge-orientation bins over 180 degrees; +/- 1 bin tolerance (~ +/- 34 deg)


def geometry_contours(geo_mask: np.ndarray, geo_depth: np.ndarray | None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Registration cues of the blockout: the outer silhouette plus occlusion boundaries inside it
    (a tower in front of the nave, a roof edge in front of a wall), with each cue's edge orientation.

    Returns (points (N, 2) as x,y; orientation bin per point; geometry image used for orientation).
    The foot of the building is dropped: there paint meets a ground plane or shadow, not a backdrop.
    """
    inner = ndimage.binary_erosion(geo_mask, structure=np.ones((3, 3), bool), border_value=0)
    cue = geo_mask & ~inner
    rows = np.where(geo_mask.any(axis=1))[0]

    def trim(m):
        if len(rows):
            m[max(0, int(rows.max()) - 6):, :] = False
        m[:3, :] = m[-3:, :] = False
        m[:, :3] = m[:, -3:] = False
        return m

    cue = trim(cue)
    geo_img = geo_mask.astype(np.float64)
    # The outer silhouette against the backdrop is the most reliable cue (calibration: adding occlusion
    # edges everywhere lowered good and bad scores alike, since same-material occlusions paint weakly).
    # Use occlusion edges only when a close-up leaves too little outer silhouette to register against.
    if geo_depth is not None and geo_mask.any() and cue.sum() < MIN_OUTER_CUES:
        near = np.where(geo_mask, 1.0 / np.maximum(geo_depth, 1e-3), 0.0)
        near /= max(1e-9, near.max())
        geo_img = near
        d = np.where(geo_mask, geo_depth, np.inf)
        occl = np.zeros_like(geo_mask)
        for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            nb = np.roll(d, (dy, dx), axis=(0, 1))
            occl |= geo_mask & np.isfinite(nb) & (nb > d * 1.15)          # this pixel occludes a farther one
        cue = trim(cue | occl)
    gi = ndimage.gaussian_filter(geo_img, 2.0)
    gx, gy = ndimage.sobel(gi, axis=1), ndimage.sobel(gi, axis=0)
    ys, xs = np.nonzero(cue)
    ang = np.mod(np.arctan2(gy[ys, xs], gx[ys, xs]), np.pi)
    bins = np.floor(ang / np.pi * N_BINS).astype(np.int64) % N_BINS
    return np.stack([xs, ys], axis=-1).astype(np.float64), bins, geo_img


def oriented_distance_maps(rgb: np.ndarray) -> np.ndarray:
    """(N_BINS, G, G): distance to the nearest strong painted edge whose orientation is within one bin."""
    G = rgb.shape[0]
    gray = ndimage.gaussian_filter(rgb.mean(axis=-1).astype(np.float64), 1.0)
    gx, gy = ndimage.sobel(gray, axis=1), ndimage.sobel(gray, axis=0)
    mag = np.hypot(gx, gy)
    # Global percentile (calibration: a band-local threshold or a stricter 85-88th percentile both
    # dropped real building edges and narrowed the good/bad margin).
    thr = np.percentile(mag, EDGE_PERCENTILE)
    strong = (mag > thr) & (mag > 1e-3)
    ebin = np.floor(np.mod(np.arctan2(gy, gx), np.pi) / np.pi * N_BINS).astype(np.int64) % N_BINS
    out = np.empty((N_BINS, G, G), dtype=np.float32)
    for k in range(N_BINS):
        sel = strong & ((ebin == k) | (ebin == (k - 1) % N_BINS) | (ebin == (k + 1) % N_BINS))
        out[k] = ndimage.distance_transform_edt(~sel) if sel.any() else 1e3
    return out


def warp_image_homography(
    img,
    H: np.ndarray,
    dsize: tuple[int, int] | None = None,
    interpolation: int | None = None,
    border_mode: int | None = None,
    border_value: float = 0.0,
):
    """Warp an RGB image, grayscale/depth map, or boolean mask by a 3x3 homography `H` (src -> dst).

    Accepts numpy arrays `(H, W)` / `(H, W, C)` of bool/uint8/uint16/float32/float64 or `PIL.Image.Image`.
    """
    is_pil = isinstance(img, Image.Image)
    arr = np.asarray(img)
    h_in, w_in = arr.shape[:2]
    w_out, h_out = dsize if dsize is not None else (w_in, h_in)
    H64 = np.asarray(H, dtype=np.float64).reshape((3, 3))
    orig_dtype = arr.dtype
    is_bool = orig_dtype == np.bool_

    if cv2 is not None:
        if is_bool:
            src = arr.astype(np.uint8) * 255
            interp = cv2.INTER_NEAREST if interpolation is None else interpolation
            bmode = cv2.BORDER_CONSTANT if border_mode is None else border_mode
            warped = cv2.warpPerspective(src, H64, (w_out, h_out), flags=interp, borderMode=bmode, borderValue=0)
            out = warped > 127
        else:
            src = arr if orig_dtype in (np.uint8, np.uint16, np.float32, np.float64) else arr.astype(np.float32)
            interp = cv2.INTER_LINEAR if interpolation is None else interpolation
            bmode = cv2.BORDER_REPLICATE if border_mode is None else border_mode
            warped = cv2.warpPerspective(src, H64, (w_out, h_out), flags=interp, borderMode=bmode, borderValue=border_value)
            out = warped.astype(orig_dtype, copy=False)
    else:
        H_inv = np.linalg.inv(H64)
        yy, xx = np.mgrid[0:h_out, 0:w_out].astype(np.float64)
        denom = H_inv[2, 0] * xx + H_inv[2, 1] * yy + H_inv[2, 2]
        denom = np.where(np.abs(denom) < 1e-12, 1e-12, denom)
        sx = (H_inv[0, 0] * xx + H_inv[0, 1] * yy + H_inv[0, 2]) / denom
        sy = (H_inv[1, 0] * xx + H_inv[1, 1] * yy + H_inv[1, 2]) / denom
        order = 0 if is_bool else 1
        mode = "constant" if is_bool else "nearest"
        if arr.ndim == 2:
            warped = ndimage.map_coordinates(arr.astype(np.float64), [sy, sx], order=order, mode=mode, cval=border_value)
            out = (warped > 0.5) if is_bool else warped.astype(orig_dtype)
        else:
            chans = [
                ndimage.map_coordinates(arr[..., c].astype(np.float64), [sy, sx], order=order, mode=mode, cval=border_value)
                for c in range(arr.shape[2])
            ]
            out = np.stack(chans, axis=-1).astype(orig_dtype)

    if is_pil:
        return Image.fromarray(out)
    return out


def _to_float_array(img) -> np.ndarray:
    if isinstance(img, Image.Image):
        arr = np.asarray(img)
    else:
        arr = np.asarray(img)
    if arr.dtype == np.bool_:
        return arr.astype(np.float32)
    f = arr.astype(np.float32)
    if arr.dtype == np.uint8:
        f /= 255.0
    elif arr.dtype == np.uint16:
        f /= 65535.0
    elif f.size and float(np.nanmax(f)) > 1.5:
        f /= 255.0
    return np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0)


def _extract_edge_map(img, *, is_geo: bool = False, blur_sigma: float = 1.0) -> np.ndarray:
    """Domain-invariant normalized Sobel/Canny gradient magnitude map in [0, 1] (float32).

    Handles RGB paint, clay/normal G-buffers, binary masks, depth maps, and pre-computed edge maps.
    """
    arr = np.asarray(img) if not isinstance(img, Image.Image) else np.asarray(img)
    f = _to_float_array(arr)
    if f.ndim == 3 and f.shape[2] == 4:
        f = f[..., :3]
    if f.size == 0:
        return np.zeros((0, 0), dtype=np.float32)

    # Detect already-sparse precomputed edge maps (2D non-binary images where >78% of pixels are near 0)
    is_binary = (arr.dtype == np.bool_) or (f.ndim == 2 and len(np.unique(np.round(f[::4, ::4], 3))) <= 2)
    f_max = float(f.max())
    f_min = float(f.min())
    if f_max - f_min < 1e-5:
        return np.zeros(f.shape[:2], dtype=np.float32)

    if f.ndim == 2 and not is_binary:
        norm = (f - f_min) / max(1e-6, f_max - f_min)
        sparse_frac = float((norm < 0.05).mean())
        if is_geo and sparse_frac > 0.78 and float(norm.mean()) < 0.12:
            # Already an edge map
            out = ndimage.gaussian_filter(norm.astype(np.float32), max(0.8, blur_sigma))
            hi = float(np.percentile(out[out > 1e-4], 98)) if (out > 1e-4).any() else float(out.max())
            return np.clip(out / max(hi, 1e-6), 0.0, 1.0).astype(np.float32)

    if f.ndim == 3:
        # 3-channel vector Sobel gradient magnitude (captures chromatic & normal-map boundaries too)
        mag_sq = np.zeros(f.shape[:2], dtype=np.float32)
        for c in range(f.shape[2]):
            ch = ndimage.gaussian_filter(f[..., c], 1.0)
            gx = ndimage.sobel(ch, axis=1)
            gy = ndimage.sobel(ch, axis=0)
            mag_sq += gx * gx + gy * gy
        mag = np.sqrt(mag_sq)
        gray = (0.299 * f[..., 0] + 0.587 * f[..., 1] + 0.114 * f[..., 2]).astype(np.float32)
    else:
        sm = ndimage.gaussian_filter(f, 1.0)
        gx = ndimage.sobel(sm, axis=1)
        gy = ndimage.sobel(sm, axis=0)
        mag = np.hypot(gx, gy).astype(np.float32)
        gray = f.astype(np.float32)

    # Suppress subtle backdrop gradient / grain noise floor and normalize robustly
    nz = mag[mag > 1e-5]
    if nz.size == 0:
        return np.zeros(f.shape[:2], dtype=np.float32)
    floor = float(np.percentile(mag, 35)) if not is_binary else 0.0
    mag = np.maximum(0.0, mag - floor)
    nz2 = mag[mag > 1e-5]
    if nz2.size == 0:
        return np.zeros(f.shape[:2], dtype=np.float32)
    scale_ref = float(np.percentile(nz2, 96))
    edge = np.clip(mag / max(scale_ref, 1e-6), 0.0, 1.0).astype(np.float32)

    # Blend soft Canny response when OpenCV is available to sharpen contour localization across domain gaps
    if cv2 is not None and not is_binary:
        g_u8 = np.clip((gray - float(gray.min())) / max(1e-6, float(gray.max() - gray.min())) * 255.0, 0, 255).astype(np.uint8)
        g_u8 = cv2.GaussianBlur(g_u8, (5, 5), 1.0)
        med = float(np.median(g_u8))
        lo_t = int(max(12, 0.55 * med))
        hi_t = int(min(240, max(lo_t + 25, 1.35 * med)))
        canny = cv2.Canny(g_u8, lo_t, hi_t).astype(np.float32) / 255.0
        canny = cv2.GaussianBlur(canny, (5, 5), 1.1)
        if canny.max() > 1e-4:
            canny /= float(canny.max())
            edge = np.clip(0.80 * edge + 0.20 * canny, 0.0, 1.0).astype(np.float32)

    if blur_sigma > 0.0:
        edge = ndimage.gaussian_filter(edge, blur_sigma).astype(np.float32)
        emax = float(edge.max())
        if emax > 1e-6:
            edge /= emax
    return edge


def _similarity_geo_to_paint(dx: float, dy: float, scale: float, rot_deg: float, cx: float, cy: float) -> np.ndarray:
    """3x3 similarity matrix mapping geo -> paint matching OpenCV `getRotationMatrix2D` + `(dx, dy)`."""
    rad = np.deg2rad(rot_deg)
    a = float(scale * np.cos(rad))
    b = float(scale * np.sin(rad))
    tx = (1.0 - a) * cx - b * cy + dx
    ty = b * cx + (1.0 - a) * cy + dy
    return np.array([[a, b, tx], [-b, a, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _decompose_homography_about_center(H_paint_to_geo: np.ndarray, cx: float, cy: float) -> tuple[float, float, float, float]:
    """Decompose `H_geo_to_paint = inv(H_paint_to_geo)` at `(cx, cy)` into `(dx, dy, scale, rot_deg)`."""
    H_inv = np.linalg.inv(H_paint_to_geo)
    H_inv /= H_inv[2, 2]
    # Mapped center
    w = H_inv[2, 0] * cx + H_inv[2, 1] * cy + H_inv[2, 2]
    px = (H_inv[0, 0] * cx + H_inv[0, 1] * cy + H_inv[0, 2]) / w
    py = (H_inv[1, 0] * cx + H_inv[1, 1] * cy + H_inv[1, 2]) / w
    dx = float(px - cx)
    dy = float(py - cy)
    # Exact local Jacobian d(px, py)/d(x, y) at (cx, cy)
    J = np.array([
        [(H_inv[0, 0] - px * H_inv[2, 0]) / w, (H_inv[0, 1] - px * H_inv[2, 1]) / w],
        [(H_inv[1, 0] - py * H_inv[2, 0]) / w, (H_inv[1, 1] - py * H_inv[2, 1]) / w],
    ], dtype=np.float64)
    det_j = float(np.linalg.det(J))
    scale = float(np.sqrt(max(det_j, 1e-12)))
    rot_deg = float(np.rad2deg(np.arctan2(J[0, 1] - J[1, 0], J[0, 0] + J[1, 1])))
    return dx, dy, scale, rot_deg


def _edge_alignment_score(geo_edge: np.ndarray, paint_edge: np.ndarray, eval_mask: np.ndarray | None = None) -> float:
    """Normalized cosine similarity of edge maps (optionally restricted to `eval_mask`)."""
    if eval_mask is not None and eval_mask.any():
        a = geo_edge[eval_mask].astype(np.float64)
        b = paint_edge[eval_mask].astype(np.float64)
    else:
        a = geo_edge.ravel().astype(np.float64)
        b = paint_edge.ravel().astype(np.float64)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-7 or nb < 1e-7:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _estimate_reproj_err_px(geo_edge: np.ndarray, paint_edge: np.ndarray, eval_mask: np.ndarray | None = None) -> float:
    """Estimate residual alignment error (px) from strong geometry edges to nearest warped paint edge."""
    g_max = float(geo_edge.max())
    p_max = float(paint_edge.max())
    if g_max < 1e-4 or p_max < 1e-4:
        return float(max(geo_edge.shape))
    g_strong = geo_edge >= (0.35 * g_max)
    if eval_mask is not None and eval_mask.any():
        g_strong &= eval_mask
    if not g_strong.any():
        return 0.0
    p_thr = max(float(np.percentile(paint_edge, 85)), 0.25 * p_max)
    p_strong = paint_edge >= p_thr
    if not p_strong.any():
        return float(max(geo_edge.shape))
    dt = ndimage.distance_transform_edt(~p_strong)
    return float(np.median(dt[g_strong]))


def _is_valid_homography(
    H_paint_to_geo: np.ndarray,
    H_stageA: np.ndarray,
    W: int,
    H_img: int,
    max_shift_px: float,
    max_scale_delta: float,
    max_rot_deg: float,
    bbox: tuple[float, float, float, float] | None = None,
) -> bool:
    """Reject degenerate, flipped, wildly sheared, or runaway projective homographies."""
    if not np.all(np.isfinite(H_paint_to_geo)) or abs(H_paint_to_geo[2, 2]) < 1e-6:
        return False
    Hn = H_paint_to_geo / H_paint_to_geo[2, 2]
    det_full = float(np.linalg.det(Hn))
    if not np.isfinite(det_full) or det_full <= 0.35 or det_full >= 2.8:
        return False
    # Check projective horizon stays far outside image
    if abs(Hn[2, 0]) * W + abs(Hn[2, 1]) * H_img > 0.35:
        return False

    x0, y0, x1, y1 = bbox if bbox is not None else (0.0, 0.0, float(W - 1), float(H_img - 1))
    corners = np.array([[x0, y0, 1.0], [x1, y0, 1.0], [x1, y1, 1.0], [x0, y1, 1.0]], dtype=np.float64)

    def project(M: np.ndarray) -> np.ndarray | None:
        q = (M @ corners.T).T
        if np.any(q[:, 2] <= 0.25):
            return None
        return q[:, :2] / q[:, 2:3]

    q_h = project(Hn)
    q_a = project(H_stageA)
    if q_h is None or q_a is None:
        return False

    # Convexity and orientation preservation on the 4 corners
    crosses = []
    for i in range(4):
        e1 = q_h[(i + 1) % 4] - q_h[i]
        e2 = q_h[(i + 2) % 4] - q_h[(i + 1) % 4]
        crosses.append(e1[0] * e2[1] - e1[1] * e2[0])
    if min(crosses) <= 0.0:
        return False

    # Local Jacobian singular values at center
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    try:
        dx, dy, sc, rot = _decompose_homography_about_center(Hn, cx, cy)
    except np.linalg.LinAlgError:
        return False
    if abs(dx) > max_shift_px * 1.25 + 2.0 or abs(dy) > max_shift_px * 1.25 + 2.0:
        return False
    if abs(sc - 1.0) > max_scale_delta * 1.35 + 0.02:
        return False
    if abs(rot) > max_rot_deg * 1.35 + 1.5:
        return False

    # Corner displacement bounds relative to identity and Stage A
    diag = float(np.hypot(x1 - x0, y1 - y0))
    max_id_disp = max_shift_px + 0.55 * diag * (max_scale_delta + np.deg2rad(max_rot_deg)) + 0.06 * diag
    disp_id = np.linalg.norm(q_h - corners[:, :2], axis=1)
    if float(disp_id.max()) > max_id_disp:
        return False
    disp_a = np.linalg.norm(q_h - q_a, axis=1)
    if float(disp_a.max()) > max(20.0, 0.08 * diag):
        return False
    return True


def register_view_homography(
    paint_rgb,
    geo_edges_or_clay,
    mask=None,
    max_rot_deg: float = 6.0,
    max_shift_px: float = 24.0,
    max_scale_delta: float = 0.08,
    enable_flow: bool = False,
    max_flow_px: float = 4.0,
) -> dict:
    """Multi-stage projective + rotational + optional regularized flow paint-to-geometry registration.

    Stages:
      A. Coarse-to-fine similarity `(dx, dy, scale, rot_deg)` via FFT cross-correlation sweep + Powell refinement.
      B. Sub-pixel projective Homography via OpenCV `cv2.findTransformECC(MOTION_HOMOGRAPHY)` on normalized
         Sobel/Canny gradient magnitude maps, guarded by determinant/convexity/corner-displacement checks.
      C. Optional regularized DIS optical flow (`enable_flow=True`), Gaussian-smoothed (`sigma=9.0`), magnitude-clamped
         to `<= max_flow_px`, accepted only when edge overlap strictly improves.
    """
    paint_orig = np.asarray(paint_rgb) if not isinstance(paint_rgb, Image.Image) else np.asarray(paint_rgb)
    geo_arr = np.asarray(geo_edges_or_clay) if not isinstance(geo_edges_or_clay, Image.Image) else np.asarray(geo_edges_or_clay)
    Hp, Wp = paint_orig.shape[:2]
    Hg, Wg = geo_arr.shape[:2]

    # Work at geo resolution (capped at 512 for fast registration, rescaling H back to paint_orig cleanly)
    work_scale = min(1.0, 512.0 / max(Hg, Wg))
    Hw = max(32, int(round(Hg * work_scale)))
    Ww = max(32, int(round(Wg * work_scale)))

    if (Hp, Wp) != (Hw, Ww):
        if cv2 is not None:
            paint_w = cv2.resize(_to_float_array(paint_orig), (Ww, Hw), interpolation=cv2.INTER_AREA if Hp > Hw else cv2.INTER_LINEAR)
        else:
            paint_w = _to_float_rgb(Image.fromarray(np.clip(_to_float_array(paint_orig) * 255, 0, 255).astype(np.uint8)), Ww)
    else:
        paint_w = _to_float_array(paint_orig)

    if (Hg, Wg) != (Hw, Ww):
        if cv2 is not None:
            geo_w = cv2.resize(_to_float_array(geo_arr), (Ww, Hw), interpolation=cv2.INTER_AREA)
        else:
            geo_w = ndimage.zoom(_to_float_array(geo_arr), (Hw / Hg, Ww / Wg) + ((1,) if geo_arr.ndim == 3 else ()), order=1)
    else:
        geo_w = geo_arr

    mask_w = None
    if mask is not None:
        m_arr = np.asarray(mask) > 0.5
        if m_arr.shape[:2] != (Hw, Ww):
            if cv2 is not None:
                mask_w = cv2.resize(m_arr.astype(np.uint8), (Ww, Hw), interpolation=cv2.INTER_NEAREST) > 0
            else:
                mask_w = ndimage.zoom(m_arr.astype(np.uint8), (Hw / m_arr.shape[0], Ww / m_arr.shape[1]), order=0) > 0
        else:
            mask_w = m_arr

    geo_edge = _extract_edge_map(geo_w, is_geo=True, blur_sigma=1.2)
    paint_edge = _extract_edge_map(paint_w, is_geo=False, blur_sigma=1.2)

    # Evaluation mask: dilate `mask_w` so silhouette edges are completely included
    eval_mask = None
    if mask_w is not None and mask_w.any():
        pad_r = max(6, int(round(0.03 * max(Hw, Ww))))
        eval_mask = ndimage.binary_dilation(mask_w, iterations=pad_r)

    if mask_w is not None and mask_w.any():
        ys_m, xs_m = np.nonzero(mask_w)
        cx_w = 0.5 * (float(xs_m.min()) + float(xs_m.max()))
        cy_w = 0.5 * (float(ys_m.min()) + float(ys_m.max()))
        bbox_w = (float(xs_m.min()), float(ys_m.min()), float(xs_m.max()), float(ys_m.max()))
    else:
        cx_w, cy_w = 0.5 * (Ww - 1), 0.5 * (Hw - 1)
        bbox_w = (0.0, 0.0, float(Ww - 1), float(Hw - 1))

    score_before = _edge_alignment_score(geo_edge, paint_edge, eval_mask)
    I3 = np.eye(3, dtype=np.float64)

    # Early exit on blank paint or blank geometry
    if float(geo_edge.max()) < 1e-4 or float(paint_edge.max()) < 1e-4:
        return {
            "warped_rgb": paint_orig.copy(),
            "H": I3,
            "dx": 0.0,
            "dy": 0.0,
            "scale": 1.0,
            "rot_deg": 0.0,
            "score_before": round(score_before, 5),
            "score_after": round(score_before, 5),
            "accepted": False,
            "method": "identity",
            "reproj_err_px_est": round(_estimate_reproj_err_px(geo_edge, paint_edge, eval_mask) / work_scale, 3),
        }

    # Shift bound in working coordinates
    max_shift_w = float(max_shift_px) * (Ww / max(1.0, float(Wg)))

    # ------------------------------------------------------------------
    # Stage A: Coarse similarity (dx, dy, scale, rot_deg) via FFT + Powell
    # ------------------------------------------------------------------
    coarse_dim = min(192, max(96, min(Hw, Ww) // 2))
    c_scale = coarse_dim / float(max(Hw, Ww))
    Hc = max(32, int(round(Hw * c_scale)))
    Wc = max(32, int(round(Ww * c_scale)))
    if cv2 is not None:
        geo_c = cv2.resize(geo_edge, (Wc, Hc), interpolation=cv2.INTER_AREA)
        paint_c = cv2.resize(paint_edge, (Wc, Hc), interpolation=cv2.INTER_AREA)
    else:
        geo_c = ndimage.zoom(geo_edge, (Hc / Hw, Wc / Ww), order=1)
        paint_c = ndimage.zoom(paint_edge, (Hc / Hw, Wc / Ww), order=1)
    if eval_mask is not None:
        em_c = ndimage.zoom(eval_mask.astype(np.uint8), (Hc / Hw, Wc / Ww), order=0) > 0
        geo_c_masked = geo_c * em_c.astype(np.float32)
    else:
        geo_c_masked = geo_c

    geo_c_norm = float(np.linalg.norm(geo_c_masked)) + 1e-8
    F_geo = np.fft.rfft2(geo_c_masked.astype(np.float64))
    cx_c, cy_c = cx_w * (Wc / Ww), cy_w * (Hc / Hw)
    max_shift_c = max(1, int(np.ceil(max_shift_w * (Wc / Ww))))

    n_rot = max(1, int(round(2 * max_rot_deg / 1.0)) + 1) if max_rot_deg > 1e-6 else 1
    n_sc = max(1, int(round(2 * max_scale_delta / 0.02)) + 1) if max_scale_delta > 1e-6 else 1
    rot_grid = np.linspace(-max_rot_deg, max_rot_deg, n_rot) if n_rot > 1 else np.array([0.0])
    sc_grid = np.linspace(1.0 - max_scale_delta, 1.0 + max_scale_delta, n_sc) if n_sc > 1 else np.array([1.0])

    # Pre-index valid shift window in FFT wraparound coordinates
    dy_idx = np.arange(-max_shift_c, max_shift_c + 1) % Hc
    dx_idx = np.arange(-max_shift_c, max_shift_c + 1) % Wc
    dy_vals = np.arange(-max_shift_c, max_shift_c + 1, dtype=np.float64)
    dx_vals = np.arange(-max_shift_c, max_shift_c + 1, dtype=np.float64)

    candidates: list[tuple[float, float, float, float, float]] = []
    for rot_d in rot_grid:
        for sc in sc_grid:
            M_geo2p = _similarity_geo_to_paint(0.0, 0.0, float(sc), float(rot_d), cx_c, cy_c)
            M_p2geo = np.linalg.inv(M_geo2p)
            if cv2 is not None:
                p_rs = cv2.warpAffine(paint_c, M_p2geo[:2], (Wc, Hc), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            else:
                p_rs = warp_image_homography(paint_c, M_p2geo, dsize=(Wc, Hc), border_value=0.0)
            p_norm = float(np.linalg.norm(p_rs)) + 1e-8
            cc = np.fft.irfft2(np.fft.rfft2(p_rs.astype(np.float64)) * np.conj(F_geo), s=(Hc, Wc))
            sub = cc[np.ix_(dy_idx, dx_idx)]
            flat_best = int(np.argmax(sub))
            by, bx = divmod(flat_best, sub.shape[1])
            score_c = float(sub[by, bx]) / (geo_c_norm * p_norm)
            dx_p, dy_p = float(dx_vals[bx]), float(dy_vals[by])
            # Convert shift in un-rotated/un-scaled frame back to paint frame: d = M_lin @ d'
            d_paint = M_geo2p[:2, :2] @ np.array([dx_p, dy_p], dtype=np.float64)
            dx_w = float(d_paint[0]) * (Ww / Wc)
            dy_w = float(d_paint[1]) * (Hw / Hc)
            if abs(dx_w) <= max_shift_w + 1.5 and abs(dy_w) <= max_shift_w + 1.5:
                candidates.append((score_c, dx_w, dy_w, float(sc), float(rot_d)))

    candidates.sort(key=lambda t: -t[0])
    top_cands = candidates[:3] if candidates else [(score_before, 0.0, 0.0, 1.0, 0.0)]

    # Fine Powell refinement at mid/working resolution (<= 256)
    ref_dim = min(256, max(Hw, Ww))
    r_scale = ref_dim / float(max(Hw, Ww))
    Hr = max(32, int(round(Hw * r_scale)))
    Wr = max(32, int(round(Ww * r_scale)))
    if (Hr, Wr) != (Hw, Ww):
        if cv2 is not None:
            geo_r = cv2.resize(geo_edge, (Wr, Hr), interpolation=cv2.INTER_AREA)
            paint_r = cv2.resize(paint_edge, (Wr, Hr), interpolation=cv2.INTER_AREA)
        else:
            geo_r = ndimage.zoom(geo_edge, (Hr / Hw, Wr / Ww), order=1)
            paint_r = ndimage.zoom(paint_edge, (Hr / Hw, Wr / Ww), order=1)
        em_r = ndimage.zoom(eval_mask.astype(np.uint8), (Hr / Hw, Wr / Ww), order=0) > 0 if eval_mask is not None else None
    else:
        geo_r, paint_r, em_r = geo_edge, paint_edge, eval_mask
    cx_r, cy_r = cx_w * (Wr / Ww), cy_w * (Hr / Hw)
    max_shift_r = max_shift_w * (Wr / Ww)

    def neg_sim_score(params: np.ndarray) -> float:
        dx_r, dy_r, sc_r, rot_r = float(params[0]), float(params[1]), float(params[2]), float(params[3])
        if abs(dx_r) > max_shift_r + 0.5 or abs(dy_r) > max_shift_r + 0.5:
            return 1.0
        if abs(sc_r - 1.0) > max_scale_delta + 0.005 or abs(rot_r) > max_rot_deg + 0.25:
            return 1.0
        M_g2p = _similarity_geo_to_paint(dx_r, dy_r, sc_r, rot_r, cx_r, cy_r)
        M_p2g = np.linalg.inv(M_g2p)
        if cv2 is not None:
            w_p = cv2.warpAffine(paint_r, M_p2g[:2], (Wr, Hr), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
        else:
            w_p = warp_image_homography(paint_r, M_p2g, dsize=(Wr, Hr), border_value=0.0)
        return -_edge_alignment_score(geo_r, w_p, em_r)

    best_params = (0.0, 0.0, 1.0, 0.0)
    best_stageA_score = score_before
    H_stageA = I3.copy()

    for _, dx0, dy0, sc0, rot0 in top_cands:
        x0 = np.array([dx0 * (Wr / Ww), dy0 * (Hr / Hw), sc0, rot0], dtype=np.float64)
        res = optimize.minimize(
            neg_sim_score,
            x0,
            method="Powell",
            options={"xtol": 5e-3, "ftol": 1e-4, "maxiter": 60},
        )
        dx_f = float(np.clip(res.x[0] * (Ww / Wr), -max_shift_w, max_shift_w))
        dy_f = float(np.clip(res.x[1] * (Hw / Hr), -max_shift_w, max_shift_w))
        sc_f = float(np.clip(res.x[2], 1.0 - max_scale_delta, 1.0 + max_scale_delta))
        rot_f = float(np.clip(res.x[3], -max_rot_deg, max_rot_deg))
        H_cand_a = np.linalg.inv(_similarity_geo_to_paint(dx_f, dy_f, sc_f, rot_f, cx_w, cy_w))
        H_cand_a /= H_cand_a[2, 2]
        w_edge_a = warp_image_homography(paint_edge, H_cand_a, dsize=(Ww, Hw), border_value=0.0)
        s_a = _edge_alignment_score(geo_edge, w_edge_a, eval_mask)
        if s_a > best_stageA_score + 1e-5:
            best_stageA_score = s_a
            best_params = (dx_f, dy_f, sc_f, rot_f)
            H_stageA = H_cand_a

    best_H_w = H_stageA.copy()
    best_score = best_stageA_score
    method = "similarity" if best_stageA_score > score_before + 1e-4 else "identity"
    if method == "identity":
        best_H_w = I3.copy()
        best_score = score_before

    # ------------------------------------------------------------------
    # Stage B: Sub-pixel Homography via cv2.findTransformECC
    # ------------------------------------------------------------------
    if cv2 is not None:
        # Use sharper gradient magnitude maps for sub-pixel ECC lock-on.
        # Apply `eval_mask` directly onto `geo_ecc` instead of OpenCV's `inputMask`
        # (avoids OpenCV `findTransformECCWithMask` boundary convergence failures).
        geo_ecc = _extract_edge_map(geo_w, is_geo=True, blur_sigma=1.0)
        if eval_mask is not None:
            geo_ecc = (geo_ecc * eval_mask.astype(np.float32)).astype(np.float32)
        paint_ecc = _extract_edge_map(paint_w, is_geo=False, blur_sigma=1.0)
        warp_mat = np.linalg.inv(H_stageA).astype(np.float32)
        warp_mat /= warp_mat[2, 2]
        crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-5)

        # 2-level coarse-to-fine ECC pyramid: if coarse fails, still attempt full resolution from Stage A
        for pyr_s in (0.5, 1.0) if max(Hw, Ww) >= 256 else (1.0,):
            try:
                if pyr_s < 1.0:
                    hp, wp = max(32, int(round(Hw * pyr_s))), max(32, int(round(Ww * pyr_s)))
                    g_p = cv2.resize(geo_ecc, (wp, hp), interpolation=cv2.INTER_AREA)
                    p_p = cv2.resize(paint_ecc, (wp, hp), interpolation=cv2.INTER_AREA)
                    S_down = np.diag([wp / float(Ww), hp / float(Hw), 1.0])
                    S_up = np.diag([float(Ww) / wp, float(Hw) / hp, 1.0])
                    wm_p = (S_down @ warp_mat.astype(np.float64) @ S_up).astype(np.float32)
                    wm_p /= wm_p[2, 2]
                    _, wm_p = cv2.findTransformECC(g_p, p_p, wm_p, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
                    wm_cand = (S_up @ wm_p.astype(np.float64) @ S_down).astype(np.float32)
                    wm_cand /= wm_cand[2, 2]
                    warp_mat = wm_cand
                else:
                    _, warp_mat = cv2.findTransformECC(geo_ecc, paint_ecc, warp_mat, cv2.MOTION_HOMOGRAPHY, crit, None, 5)
            except cv2.error:
                continue

        try:
            H_cand_b = np.linalg.inv(warp_mat.astype(np.float64))
            H_cand_b /= H_cand_b[2, 2]
            if _is_valid_homography(H_cand_b, H_stageA, Ww, Hw, max_shift_w, max_scale_delta, max_rot_deg, bbox=bbox_w):
                w_edge_b = warp_image_homography(paint_edge, H_cand_b, dsize=(Ww, Hw), border_value=0.0)
                s_b = _edge_alignment_score(geo_edge, w_edge_b, eval_mask)
                if s_b > best_score + 1e-4:
                    best_H_w = H_cand_b
                    best_score = s_b
                    method = "homography"
        except np.linalg.LinAlgError:
            pass

    # Scale H from working coordinates (Ww, Hw) to paint_orig coordinates (Wp, Hp)
    S_w2p = np.diag([Wp / float(Ww), Hp / float(Hw), 1.0])
    S_p2w = np.diag([float(Ww) / Wp, float(Hw) / Hp, 1.0])
    H_paint = S_w2p @ best_H_w @ S_p2w
    H_paint /= H_paint[2, 2]

    warped_rgb = paint_orig.copy() if method == "identity" else warp_image_homography(paint_orig, H_paint, dsize=(Wp, Hp))
    warped_edge_w = paint_edge if method == "identity" else warp_image_homography(paint_edge, best_H_w, dsize=(Ww, Hw), border_value=0.0)

    # ------------------------------------------------------------------
    # Stage C: Optional Regularized DIS Optical Flow
    # ------------------------------------------------------------------
    if enable_flow and cv2 is not None and max_flow_px > 0.0:
        try:
            g_u8 = np.clip(geo_edge * 255.0, 0, 255).astype(np.uint8)
            p_u8 = np.clip(warped_edge_w * 255.0, 0, 255).astype(np.uint8)
            dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
            flow_w = dis.calc(g_u8, p_u8, None)  # maps geo(x, y) -> paint(x + fx, y + fy)
            fx = ndimage.gaussian_filter(flow_w[..., 0].astype(np.float32), sigma=9.0)
            fy = ndimage.gaussian_filter(flow_w[..., 1].astype(np.float32), sigma=9.0)
            max_flow_w = float(max_flow_px) * (Ww / max(1.0, float(Wg)))
            mag = np.hypot(fx, fy)
            clamp_s = np.minimum(1.0, max_flow_w / np.maximum(mag, 1e-6))
            fx *= clamp_s
            fy *= clamp_s

            yy_w, xx_w = np.mgrid[0:Hw, 0:Ww].astype(np.float32)
            warped_edge_c = cv2.remap(warped_edge_w, xx_w + fx, yy_w + fy, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0.0)
            s_c = _edge_alignment_score(geo_edge, warped_edge_c, eval_mask)
            if s_c > best_score + 1e-4:
                best_score = s_c
                warped_edge_w = warped_edge_c
                method = f"{method}+flow" if method != "identity" else "flow"
                # Upsample flow to paint_orig resolution and remap warped_rgb
                if (Hp, Wp) != (Hw, Ww):
                    fx_p = cv2.resize(fx, (Wp, Hp), interpolation=cv2.INTER_LINEAR) * (Wp / float(Ww))
                    fy_p = cv2.resize(fy, (Wp, Hp), interpolation=cv2.INTER_LINEAR) * (Hp / float(Hw))
                else:
                    fx_p, fy_p = fx, fy
                yy_p, xx_p = np.mgrid[0:Hp, 0:Wp].astype(np.float32)
                warped_rgb = cv2.remap(warped_rgb, xx_p + fx_p, yy_p + fy_p, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        except cv2.error:
            pass

    # Decompose H in geo pixel coordinates for intuitive dx/dy/scale/rot_deg reporting
    S_w2g = np.diag([Wg / float(Ww), Hg / float(Hw), 1.0])
    S_g2w = np.diag([float(Ww) / Wg, float(Hw) / Hg, 1.0])
    H_geo = S_w2g @ best_H_w @ S_g2w
    H_geo /= H_geo[2, 2]
    cx_g, cy_g = cx_w * (Wg / float(Ww)), cy_w * (Hg / float(Hw))
    dx_g, dy_g, sc_g, rot_g = _decompose_homography_about_center(H_geo, cx_g, cy_g)
    reproj_err = _estimate_reproj_err_px(geo_edge, warped_edge_w, eval_mask) * (Wg / float(Ww))
    accepted = method != "identity" and (best_score > score_before + 1e-4)

    return {
        "warped_rgb": warped_rgb,
        "H": H_paint,
        "dx": round(float(dx_g), 3),
        "dy": round(float(dy_g), 3),
        "scale": round(float(sc_g), 5),
        "rot_deg": round(float(rot_g), 3),
        "score_before": round(float(score_before), 5),
        "score_after": round(float(best_score), 5),
        "accepted": bool(accepted),
        "method": method,
        "reproj_err_px_est": round(float(reproj_err), 3),
    }


def register(
    rgb: np.ndarray,
    geo_mask: np.ndarray,
    geo_depth: np.ndarray | None = None,
    search: bool = True,
    mode: str = "homography",
    allow_homography: bool = True,
    enable_flow: bool = False,
) -> dict:
    G = geo_mask.shape[0]
    P, bins, geo_img = geometry_contours(geo_mask, geo_depth)
    if len(P) < 150:
        # e.g. a close-up that the building fills: nothing to register against, so no verdict
        return {"measurable": False, "score": None, "aligned": None, "dx": 0.0, "dy": 0.0, "s": 1.0, "rot_deg": 0.0, "H": np.eye(3).tolist(), "method": "unmeasurable", "medianPx": None, "p90Px": None, "cuePx": int(len(P))}
    dts = oriented_distance_maps(rgb)
    ys, xs = np.nonzero(geo_mask)
    c = np.array([0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max())])

    def dists(s: float, dx: float, dy: float) -> np.ndarray:
        q = np.rint(c + s * (P - c) + np.array([dx, dy])).astype(np.int64)
        ok = (q[:, 0] >= 0) & (q[:, 0] < G) & (q[:, 1] >= 0) & (q[:, 1] < G)
        d = np.full(len(P), 1e3, dtype=np.float32)
        d[ok] = dts[bins[ok], q[ok, 1], q[ok, 0]]
        return d

    def dists_homography(H_paint_to_geo: np.ndarray, rot_deg: float) -> np.ndarray:
        H_inv = np.linalg.inv(H_paint_to_geo)
        P_h = np.concatenate([P, np.ones((len(P), 1), dtype=np.float64)], axis=1)
        q_h = (H_inv @ P_h.T).T
        w = q_h[:, 2]
        valid_w = w > 1e-6
        q = np.zeros((len(P), 2), dtype=np.int64)
        q[valid_w] = np.rint(q_h[valid_w, :2] / w[valid_w, None]).astype(np.int64)
        ok = valid_w & (q[:, 0] >= 0) & (q[:, 0] < G) & (q[:, 1] >= 0) & (q[:, 1] < G)
        # Rotate contour orientation bin to match paint frame
        bin_shift = int(round((-rot_deg / 180.0) * N_BINS))
        rbins = (bins + bin_shift) % N_BINS
        d = np.full(len(P), 1e3, dtype=np.float32)
        d[ok] = dts[rbins[ok], q[ok, 1], q[ok, 0]]
        return d

    d0 = dists(1.0, 0.0, 0.0)
    cost0 = float(np.minimum(d0, TRUNC_PX).mean())
    best = (cost0, 1.0, 0.0, 0.0)
    if search:
        for s in np.arange(1.0 - MAX_SCALE, 1.0 + MAX_SCALE + 1e-9, 0.02):
            for dx in range(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1, 2):
                for dy in range(-MAX_SHIFT_PX, MAX_SHIFT_PX + 1, 2):
                    cost = float(np.minimum(dists(s, dx, dy), TRUNC_PX).mean())
                    if cost < best[0]:
                        best = (cost, float(s), float(dx), float(dy))
        _, s0, x0, y0 = best
        for s in np.arange(s0 - 0.01, s0 + 0.0101, 0.005):
            for dx in range(int(x0) - 2, int(x0) + 3):
                for dy in range(int(y0) - 2, int(y0) + 3):
                    cost = float(np.minimum(dists(s, dx, dy), TRUNC_PX).mean())
                    if cost < best[0]:
                        best = (cost, float(s), float(dx), float(dy))
    cost_sim, s, dx, dy = best
    da = dists(s, dx, dy)
    aligned_sim = float((da <= WITHIN_PX).mean())
    rot_deg = 0.0
    method = "shift_scale" if (abs(dx) > 0 or abs(dy) > 0 or abs(s - 1.0) > 1e-6) else "identity"
    H_best = np.linalg.inv(_similarity_geo_to_paint(dx, dy, s, 0.0, float(c[0]), float(c[1])))
    H_best /= H_best[2, 2]
    reproj_err = float(np.median(da))

    use_hom = search and allow_homography and mode != "shift_scale"
    if use_hom and float(np.std(rgb)) > 1e-4:
        # Run multi-stage homography registration and accept when it beats shift+scale chamfer alignment
        hom = register_view_homography(
            rgb,
            geo_img,
            mask=geo_mask,
            max_rot_deg=6.0,
            max_shift_px=24.0,
            max_scale_delta=0.08,
            enable_flow=enable_flow,
        )
        if hom["accepted"]:
            da_h = dists_homography(hom["H"], hom["rot_deg"])
            cost_h = float(np.minimum(da_h, TRUNC_PX).mean())
            aligned_h = float((da_h <= WITHIN_PX).mean())
            if (aligned_h > aligned_sim + 0.01) or (aligned_h >= aligned_sim - 0.005 and cost_h < cost_sim - 0.15):
                da = da_h
                aligned_sim = aligned_h
                H_best = hom["H"]
                dx, dy, s, rot_deg = float(hom["dx"]), float(hom["dy"]), float(hom["scale"]), float(hom["rot_deg"])
                method = hom["method"]
                reproj_err = float(hom["reproj_err_px_est"])

    return {
        "measurable": True,
        "score": round(float((d0 <= WITHIN_PX).mean()), 4),
        "aligned": round(float(aligned_sim), 4),
        "dx": round(float(dx), 3),
        "dy": round(float(dy), 3),
        "s": round(float(s), 4),
        "rot_deg": round(float(rot_deg), 3),
        "H": [[round(float(v), 8) for v in row] for row in H_best],
        "method": method,
        "reproj_err_px_est": round(float(reproj_err), 3),
        "centre": [round(float(c[0]), 1), round(float(c[1]), 1)],
        "medianPx": round(float(np.median(d0)), 2),
        "p90Px": round(float(np.percentile(d0, 90)), 2),
        "cuePx": int(len(P)),
    }


def score_image(
    img,
    geo_mask: np.ndarray,
    geo_depth: np.ndarray | None = None,
    search: bool = True,
    mode: str = "homography",
    allow_homography: bool = True,
    enable_flow: bool = False,
) -> dict:
    rgb = _to_float_rgb(img, geo_mask.shape[0])
    r = register(
        rgb,
        geo_mask,
        geo_depth,
        search=search,
        mode=mode,
        allow_homography=allow_homography,
        enable_flow=enable_flow,
    )
    r["legacyIou"] = round(legacy_iou(rgb, geo_mask), 4)
    return r


def snap_homography(reg: dict | None, G: int, min_gain: float = 0.03) -> tuple[np.ndarray, bool]:
    """Return `(H_norm_geo_to_paint, applied)` mapping normalized geometry UV `[0,1]^2` -> painted UV `[0,1]^2`."""
    if not reg or not reg.get("measurable") or reg.get("aligned") is None or reg["aligned"] - reg["score"] < min_gain:
        return np.eye(3, dtype=np.float64), False
    if reg.get("H") is not None:
        H_p2g = np.asarray(reg["H"], dtype=np.float64).reshape((3, 3))
        try:
            H_g2p = np.linalg.inv(H_p2g)
            S_n2g = np.diag([float(G), float(G), 1.0])
            S_g2n = np.diag([1.0 / float(G), 1.0 / float(G), 1.0])
            H_norm = S_g2n @ H_g2p @ S_n2g
            H_norm /= H_norm[2, 2]
            return H_norm, True
        except np.linalg.LinAlgError:
            pass
    us, u0, vs, v0, applied = snap(reg, G, min_gain=min_gain)
    H_norm = np.array([[us, 0.0, u0], [0.0, vs, v0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return H_norm, applied


def view_weight(reg: dict | None) -> float:
    """Projection confidence for a view from its registration (replaces the old silhouette-IoU curve).

    Uses the aligned score, because the baker applies the found alignment (`snap`). A view that cannot
    be brought onto the silhouette is cut to almost nothing, as the old curve did for a low IoU.
    Unmeasurable views (close-ups) keep full weight.
    """
    if not reg or not reg.get("measurable", True) or reg.get("aligned") is None:
        return 1.0
    a = float(reg["aligned"])
    return a ** 8          # 0.96 -> 0.72, 0.91 -> 0.47, 0.85 -> 0.27, 0.79 -> 0.15, 0.5 -> 0.004


def snap(reg: dict | None, G: int, min_gain: float = 0.03) -> tuple[float, float, float, float, bool]:
    """(u_scale, u_shift, v_scale, v_shift, applied) mapping normalised geometry-image coordinates to
    painted-image coordinates: painted = c + s (geometry - c) + d. Applied only when the alignment
    gains at least `min_gain` of silhouette pixels; otherwise the identity."""
    if not reg or not reg.get("measurable") or reg.get("aligned") is None or reg["aligned"] - reg["score"] < min_gain:
        return 1.0, 0.0, 1.0, 0.0, False
    s = float(reg["s"])
    cx, cy = (float(x) / G for x in reg["centre"])
    return s, cx * (1.0 - s) + float(reg["dx"]) / G, s, cy * (1.0 - s) + float(reg["dy"]) / G, True


def split_grid(grid_path: Path, out_dir: Path, views: list[dict]) -> list[dict]:
    """Split the painted 2x2 grid into tiles exactly as mv_grid_paint.mjs always has, then score each."""
    im = Image.open(grid_path).convert("RGB")
    W, H = im.size
    hw, hh = W // 2, H // 2
    out = []
    for v, b in zip(views, [(0, 0, hw, hh), (hw, 0, W, hh), (0, hh, hw, H), (hw, hh, W, H)]):
        tile = im.crop(b).resize((1024, 1024), Image.Resampling.LANCZOS)
        tile.save(out_dir / f"{v['id']}_try.png")
        tile.resize((768, 768), Image.Resampling.LANCZOS).save(out_dir / f"{v['id']}_ref768.jpg", format="JPEG", quality=88, optimize=True)
        mask, depth = load_view_geometry(out_dir, v)
        r = score_image(tile, mask, depth)
        r["id"] = v["id"]
        out.append(r)
    return out


def summarize(tiles: list[dict]) -> dict:
    """Grid verdict over the measurable tiles. `meanRegistration` is as painted; `meanAligned` after the
    small shift/scale the baker will apply; `accepted` when every measurable tile's aligned score passes."""
    m = [t for t in tiles if t.get("measurable")]
    if not m:
        return {"meanRegistration": None, "meanAligned": None, "minAligned": None, "accepted": True, "measurableTiles": 0,
                "meanLegacyIou": round(float(np.mean([t["legacyIou"] for t in tiles])), 4) if tiles else None}
    return {
        "meanRegistration": round(float(np.mean([t["score"] for t in m])), 4),
        "meanAligned": round(float(np.mean([t["aligned"] for t in m])), 4),
        "minAligned": round(float(np.min([t["aligned"] for t in m])), 4),
        "accepted": bool(min(t["aligned"] for t in m) >= ACCEPT_ALIGNED),
        "measurableTiles": len(m),
        "meanLegacyIou": round(float(np.mean([t["legacyIou"] for t in tiles])), 4),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("split-grid")
    a.add_argument("grid")
    a.add_argument("out_dir")
    a.add_argument("views_json")
    b = sub.add_parser("score-views")
    b.add_argument("--views-dir", required=True)
    b.add_argument("--no-search", action="store_true")
    c = sub.add_parser("bench")
    c.add_argument("--views-dir", required=True)
    c.add_argument("--bench-dir", default=None)
    args = ap.parse_args()

    if args.cmd == "split-grid":
        tiles = split_grid(Path(args.grid), Path(args.out_dir), json.loads(args.views_json))
        print(json.dumps({"tiles": tiles, **summarize(tiles)}))
    elif args.cmd == "score-views":
        vd = Path(args.views_dir)
        views = json.loads((vd / "views.json").read_text())["views"]
        tiles = []
        for v in views:
            r = score_image(vd / v["painted"], *load_view_geometry(vd, v), search=not args.no_search)
            r["id"] = v["id"]
            tiles.append(r)
        print(json.dumps({"tiles": tiles, **summarize(tiles)}))
    else:
        vd = Path(args.views_dir)
        bench = Path(args.bench_dir) if args.bench_dir else vd.parent / "paint_bench"
        views = json.loads((vd / "views.json").read_text())["views"]
        res_path = bench / "results.json"
        data = json.loads(res_path.read_text())
        for r in data["results"]:
            if not r.get("ok"):
                continue
            d = bench / "".join(ch if ch.isalnum() or ch in ".-" else "_" for ch in r["model"])
            tiles = [score_image(d / f"{v['id']}_tile.png", *load_view_geometry(vd, v)) for v in views]
            r["registration"] = {**summarize(tiles), "tiles": tiles}
        data["registrationMetric"] = "oriented-edge chamfer (coevolution/paint_registration.py)"
        res_path.write_text(json.dumps(data, indent=2))
        for r in sorted((r for r in data["results"] if r.get("ok")), key=lambda r: -r["registration"]["meanAligned"]):
            g = r["registration"]
            print(f"{r['model']:38s} as painted {g['meanRegistration']:.3f} | aligned {g['meanAligned']:.3f} (min {g['minAligned']:.3f}) accepted={g['accepted']} | legacy IoU {g['meanLegacyIou']:.3f} | ${r.get('costUsd', 0):.3f}")


if __name__ == "__main__":
    sys.exit(main())

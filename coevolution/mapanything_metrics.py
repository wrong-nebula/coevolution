#!/usr/bin/env python3
"""Co-Evolution v3: metric measurements on top of the `local_mapanything.py` per-view maps.

numpy only (runs under the system interpreter, like `discover_proposals.py`). Everything here
returns `None`/no-ops when the `*_mapanything_*.npy` files are absent so v2 runs are untouched.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

STRUCT_THRESHOLD_MM = 15.0      # |delta| above this is real 3D geometry (Tier 2), below is relief (Tier 1)
FEATURE_MIN_MM = 4.0            # pixels flatter than this are treated as "no displacement"
POM_MAX_MM = 20.0               # the baker folds displacement up to this into the height map


def load_view_maps(views_dir: Path, v: dict, suffix: str = "") -> dict | None:
    """conf / signed delta (m) / Z-up points of one view (+ the run's measured noise floor), or None when v3 did not run."""
    base = Path(views_dir) / f"{v['id']}_mapanything{suffix}"
    paths = {k: Path(f"{base}_{k}.npy") for k in ("conf", "delta_m", "pts3d_zup")}
    if not all(p.is_file() for p in paths.values()):
        return None
    noise = None
    meta_path = Path(views_dir) / f"mapanything{suffix}_meta.json"
    if meta_path.is_file():
        try:
            noise = json.loads(meta_path.read_text()).get("metricNoiseFloorMm")
        except Exception:
            noise = None
    return {"conf": np.load(paths["conf"]), "delta": np.load(paths["delta_m"]), "pts_zup": np.load(paths["pts3d_zup"]), "noise_floor_mm": noise}


def resolvable_threshold_mm(noise_floor_mm: float | None) -> float:
    """Smallest displacement this run can actually tell from zero: 3x the measured held-out noise floor,
    never below the 15 mm design threshold. At a 20 m stand-off the noise floor is tens of mm, so the
    design threshold is NOT resolvable there and routing must not pretend it is."""
    if noise_floor_mm is None:
        return STRUCT_THRESHOLD_MM
    return max(STRUCT_THRESHOLD_MM, 3.0 * float(noise_floor_mm))


def relief_usable(noise_floor_mm: float | None) -> bool:
    """Sub-20 mm relief can only be baked when the depth noise is well below it."""
    return noise_floor_mm is not None and float(noise_floor_mm) <= POM_MAX_MM / 4.0


def gate_candidates(candidate: np.ndarray, conf: np.ndarray, conf_thr: float) -> tuple[np.ndarray, int, int]:
    """Drop proposal pixels the other views do not back up. Returns (kept, n_before, n_suppressed)."""
    kept = candidate & (conf >= conf_thr)
    return kept, int(candidate.sum()), int((candidate & ~kept).sum())


def route_tier(p90_abs_delta_mm: float, noise_floor_mm: float | None = None) -> str | None:
    """Tier from measured displacement, or None when the measurement cannot decide.

    > resolvable threshold                    -> Tier 2 (a real, measured 3D offset)
    <= 15 mm and 15 mm is resolvable          -> Tier 1 (measured shallow relief)
    otherwise (inside the noise band)         -> None: caller keeps the normal-residual routing
    """
    thr = resolvable_threshold_mm(noise_floor_mm)
    if abs(p90_abs_delta_mm) > thr:
        return "TIER_2_STRUCTURAL_ORNAMENT"
    if thr <= STRUCT_THRESHOLD_MM + 1e-9:
        return "TIER_1_SHALLOW_RELIEF"
    return None


def proposal_metric_specs(maps: dict, uv_box: list[float], normal_zup: list[float], ground_z: float, conf_thr: float = 0.5) -> dict | None:
    """Exact metric description of one proposal from its best view's box.

    protrusion/recess are distances along the blockout normal; width runs along the facade,
    depth along the outward normal, height along Z.
    """
    conf, delta, pts = maps["conf"], maps["delta"], maps["pts_zup"]
    G = conf.shape[0]
    u0, v0, u1, v1 = uv_box
    x0, x1 = int(max(0, math.floor(u0 * G))), int(min(G, math.ceil(u1 * G) + 1))
    y0, y1 = int(max(0, math.floor(v0 * G))), int(min(G, math.ceil(v1 * G) + 1))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    c, d, p = conf[y0:y1, x0:x1], delta[y0:y1, x0:x1] * 1000.0, pts[y0:y1, x0:x1]
    trusted = c >= conf_thr
    if trusted.sum() < 12:
        return {"measured": False, "reason": "too few multi-view-confirmed pixels", "multiview_conf": round(float(c.mean()), 3), "trusted_px": int(trusted.sum())}
    feat = trusted & (np.abs(d) >= FEATURE_MIN_MM)
    use = feat if feat.sum() >= max(20, 0.03 * trusted.sum()) else trusted
    dd = d[use]
    p90_abs = float(np.percentile(np.abs(dd), 90))
    hi, lo = float(np.percentile(dd, 95)), float(np.percentile(dd, 5))
    q = p[use].astype(np.float64)
    lo3, hi3 = np.percentile(q, 2, axis=0), np.percentile(q, 98, axis=0)

    n = np.asarray(normal_zup, dtype=np.float64)
    nh = np.array([n[0], n[1], 0.0])
    if np.linalg.norm(nh) > 0.35:                      # wall-like: measure along / across the facade
        nh /= np.linalg.norm(nh)
        t = np.cross(np.array([0.0, 0.0, 1.0]), nh)
        width = float(np.ptp(np.percentile(q @ t, [2, 98])))
        depth = float(np.ptp(np.percentile(q @ nh, [2, 98])))
    else:                                              # roof / horizontal surface
        width, depth = float(hi3[0] - lo3[0]), float(hi3[1] - lo3[1])

    slope = None
    if len(q) >= 12:                                   # dominant plane of the feature surface
        w, vec = np.linalg.eigh(np.cov((q - q.mean(axis=0)).T))
        if w[0] < 0.25 * w[1]:
            slope = round(math.degrees(math.acos(float(np.clip(abs(vec[2, 0]), 0.0, 1.0)))), 1)   # 0 = flat, 90 = vertical

    noise = maps.get("noise_floor_mm")
    thr = resolvable_threshold_mm(noise)
    is_pro, is_rec = hi > thr, lo < -thr
    return {
        "measured": True,
        "median_delta_mm": round(float(np.median(dd)), 1),
        "p90_abs_delta_mm": round(p90_abs, 1),
        "is_protrusion": bool(is_pro),
        "is_recess": bool(is_rec),
        "protrusion_m": round(max(0.0, hi) / 1000.0, 4),
        "recess_m": round(max(0.0, -lo) / 1000.0, 4),
        "bbox_zup": [round(float(x), 3) for x in (lo3[0], hi3[0], lo3[1], hi3[1], lo3[2], hi3[2])],
        "width_m": round(width, 3),
        "depth_m": round(depth, 3),
        "height_m": round(float(hi3[2] - lo3[2]), 3),
        "z_base_m": round(float(lo3[2]), 3),
        "z_top_m": round(float(hi3[2]), 3),
        "clearance_above_ground_m": round(float(lo3[2] - ground_z), 3),
        "slope_deg": slope,
        "multiview_conf": round(float(c[use].mean()), 3),
        "feature_px": int(use.sum()),
        "noise_floor_mm": noise,
        "resolvable_threshold_mm": round(thr, 1),
        "above_noise_floor": bool(p90_abs > thr),
        "tier": route_tier(p90_abs, noise),
    }


def format_metric_specs(ms: dict | None) -> str:
    """One compact line for the modeling-agent brief."""
    if not ms or not ms.get("measured"):
        return "metricSpecs: not measured (no multi-view-confirmed metric depth for this proposal)"
    parts = [
        f"protrusion_m={ms['protrusion_m']}", f"recess_m={ms['recess_m']}", f"width_m={ms['width_m']}", f"depth_m={ms['depth_m']}",
        f"height_m={ms['height_m']}", f"z_base_m={ms['z_base_m']}", f"z_top_m={ms['z_top_m']}",
        f"clearance_m={ms['clearance_above_ground_m']}", f"slope_deg={ms['slope_deg']}", f"multiview_conf={ms['multiview_conf']}",
        f"p90_abs_delta_mm={ms['p90_abs_delta_mm']}", f"resolvable_threshold_mm={ms.get('resolvable_threshold_mm')}",
        f"above_noise_floor={ms.get('above_noise_floor')}",
    ]
    return "metricSpecs: " + ", ".join(parts)


def routing_text(tier: str) -> str:
    if tier == "TIER_2_STRUCTURAL_ORNAMENT":
        return ("Model as real parametric kitlib CAD geometry sized from metricSpecs (g.let datums for protrusion/recess, width, height, "
                "z_base, slope); never as displaced vertices")
    return ("Emit 0x8007 SDF surface details (G.courses, G.seam, G.rivets, G.stamp, kittype.inscribe); the baker folds the measured "
            "sub-15 mm relief into the Metric POM height map")

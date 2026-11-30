"""Active Next-Best-View (NBV) camera planner for Co-Evolution.

Replaces fixed 4-corner far-standoff capture with adaptive viewpoint selection
driven by `world_memory.py` occupancy frontiers, multi-view observation gaps,
occluded overhang/concavity centroids, and stand-off depth-noise budgets.

Physics rationale:
  MapAnything's metric depth noise scales approximately linearly with stand-off
  distance (`~26-45 mm` synthetic / `~71-103 mm` painted at 20 m). Placing
  targeted close-up NBV cameras at 6-9 m over high-residual proposals and
  occluded overhangs reduces the depth noise floor by ~2.5-3.5x while revealing
  undersides, porches, courtyards, and interior concavities invisible from
  4 exterior corners.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass
class CameraCandidate:
    """A candidate viewpoint in Three.js Y-up coordinates (matching views.json)."""
    view_id: str
    label: str
    position_yup: list[float]
    target_yup: list[float]
    fov: float
    standoff_m: float
    expected_noise_floor_mm: float
    score: float
    reason: str
    target_proposal_id: str | None = None

    def to_view_dict(self) -> dict[str, Any]:
        return {
            "id": self.view_id,
            "label": self.label,
            "fov": round(float(self.fov), 2),
            "position": [round(float(x), 3) for x in self.position_yup],
            "target": [round(float(x), 3) for x in self.target_yup],
            "standoffM": round(float(self.standoff_m), 3),
            "expectedNoiseFloorMm": round(float(self.expected_noise_floor_mm), 1),
            "nbvScore": round(float(self.score), 4),
            "reason": self.reason,
            **({"targetProposalId": self.target_proposal_id} if self.target_proposal_id else {}),
        }


def zup_to_yup(v: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return np.array([arr[0], arr[2], -arr[1]], dtype=np.float64)


def yup_to_zup(v: np.ndarray | list[float]) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64)
    return np.array([arr[0], -arr[2], arr[1]], dtype=np.float64)


def estimate_noise_floor_mm(standoff_m: float, base_noise_at_20m_mm: float = 35.0) -> float:
    """Linear stand-off scaling estimate of MapAnything depth noise floor."""
    return float(max(3.0, base_noise_at_20m_mm * (max(1.5, standoff_m) / 20.0)))


def _angular_separation_deg(d1: np.ndarray, d2: np.ndarray) -> float:
    n1 = float(np.linalg.norm(d1))
    n2 = float(np.linalg.norm(d2))
    if n1 < 1e-8 or n2 < 1e-8:
        return 180.0
    cos_a = float(np.clip(np.dot(d1 / n1, d2 / n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_a))


def _ray_hits_aabb(
    origin: np.ndarray,
    direction: np.ndarray,
    aabb_min: np.ndarray,
    aabb_max: np.ndarray,
    t_max: float,
) -> bool:
    """Slab test checking whether segment [origin, origin + t_max * dir] intersects AABB."""
    inv = np.where(np.abs(direction) > 1e-9, 1.0 / np.where(np.abs(direction) > 1e-9, direction, 1.0), np.inf)
    t0 = (aabb_min - origin) * inv
    t1 = (aabb_max - origin) * inv
    tmin = np.maximum.reduce(np.minimum(t0, t1))
    tmax = np.minimum.reduce(np.maximum(t0, t1))
    return bool(tmax >= max(0.05, tmin) and tmin <= t_max - 0.15)


def plan_next_best_views(
    existing_views: list[dict[str, Any]],
    asset_bbox_min_zup: np.ndarray | list[float],
    asset_bbox_max_zup: np.ndarray | list[float],
    proposals: list[dict[str, Any]] | None = None,
    low_coverage_points_zup: np.ndarray | None = None,
    world_memory: Any | None = None,
    num_views: int = 4,
    min_standoff_m: float = 4.5,
    max_standoff_m: float = 11.0,
    min_angular_sep_deg: float = 28.0,
    fov_deg: float = 46.0,
    base_noise_at_20m_mm: float = 35.0,
) -> list[CameraCandidate]:
    """Select up to `num_views` maximally informative Next-Best-View camera poses.

    Scores candidate viewpoints by:
      1. Visibility / angular novelty relative to existing cameras (covering blind
         zones, undersides, and occluded azimuths).
      2. Coverage of high-uncertainty proposals and low-observation 3D frontier points.
      3. Closer stand-off distance (shrinking expected depth noise floor) while
         staying strictly outside the asset AABB and any `world_memory` OCCUPIED bricks.
      4. Clear line-of-sight to the target point.
    """
    bmin = np.asarray(asset_bbox_min_zup, dtype=np.float64)
    bmax = np.asarray(asset_bbox_max_zup, dtype=np.float64)
    center = 0.5 * (bmin + bmax)
    ext = np.maximum(bmax - bmin, 0.5)
    radius = float(0.5 * np.linalg.norm(ext))

    # Extract existing view directions (in Z-up) relative to asset center
    existing_dirs: list[np.ndarray] = []
    existing_positions_zup: list[np.ndarray] = []
    for v in existing_views:
        pos_y = v.get("position", v.get("cameraPosition"))
        tgt_y = v.get("target", [center[0], center[2], -center[1]])
        if pos_y is None:
            continue
        pz = yup_to_zup(pos_y)
        tz = yup_to_zup(tgt_y)
        existing_positions_zup.append(pz)
        d = pz - tz
        n = float(np.linalg.norm(d))
        if n > 1e-6:
            existing_dirs.append(d / n)

    # Collect high-value interest targets in Z-up: (target_pt, outward_normal_hint, weight, reason, prop_id)
    targets: list[tuple[np.ndarray, np.ndarray | None, float, str, str | None]] = []

    if proposals:
        for idx, p in enumerate(proposals):
            lo = p.get("bbox_min_zup")
            hi = p.get("bbox_max_zup")
            if lo is None or hi is None:
                continue
            pt = 0.5 * (np.asarray(lo, dtype=np.float64) + np.asarray(hi, dtype=np.float64))
            nrm = p.get("normal_zup")
            nrm_arr = np.asarray(nrm, dtype=np.float64) if nrm is not None else None
            if nrm_arr is not None and np.linalg.norm(nrm_arr) > 1e-6:
                nrm_arr = nrm_arr / np.linalg.norm(nrm_arr)
            else:
                nrm_arr = pt - center
                nrm_arr[2] *= 0.4
                if np.linalg.norm(nrm_arr) > 1e-6:
                    nrm_arr = nrm_arr / np.linalg.norm(nrm_arr)
                else:
                    nrm_arr = np.array([1.0, 0.0, 0.25], dtype=np.float64)
            # Prioritize high-residual, fewer-view, or overhang proposals
            views_seen = len(p.get("views_seen", []))
            novelty_boost = 1.6 if views_seen <= 1 else (1.2 if views_seen == 2 else 0.9)
            tier_boost = 1.35 if p.get("tier") == "TIER_2_STRUCTURAL_ORNAMENT" else 1.0
            pid = str(p.get("id", f"P{idx+1:02d}"))
            lbl = str(p.get("semantic_label") or p.get("zone") or pid)
            targets.append((pt, nrm_arr, novelty_boost * tier_boost, f"close-up on {lbl}", pid))

    if low_coverage_points_zup is not None and len(low_coverage_points_zup) > 0:
        pts = np.asarray(low_coverage_points_zup, dtype=np.float64)
        # Cluster frontier points into up to 4 spatial quantiles along azimuth around center
        rel = pts - center[None, :]
        az = np.arctan2(rel[:, 1], rel[:, 0])
        bins = np.linspace(-math.pi, math.pi, 5)
        for bi in range(4):
            sel = (az >= bins[bi]) & (az < bins[bi + 1])
            if np.count_nonzero(sel) < 3:
                continue
            c_pt = np.median(pts[sel], axis=0)
            n_dir = c_pt - center
            n_dir[2] *= 0.3
            nn = float(np.linalg.norm(n_dir))
            n_dir = n_dir / nn if nn > 1e-6 else np.array([math.cos(0.5 * (bins[bi] + bins[bi + 1])), math.sin(0.5 * (bins[bi] + bins[bi + 1])), 0.15])
            targets.append((c_pt, n_dir, 1.25 + min(0.75, np.count_nonzero(sel) / 200.0), "occluded frontier cluster", None))

    # Always include orbital & low-elevation undercut sweep candidates around the asset center
    for az_deg in range(0, 360, 30):
        az_r = math.radians(az_deg)
        for el_deg, r_tag in [(8.0, "low-elevation undercut"), (28.0, "mid-elevation fill"), (58.0, "high-angle roof/crown")]:
            el_r = math.radians(el_deg)
            d = np.array([math.cos(el_r) * math.cos(az_r), math.cos(el_r) * math.sin(az_r), math.sin(el_r)], dtype=np.float64)
            targets.append((center.copy(), d, 0.85, f"{r_tag} ({az_deg}°)", None))

    # Generate candidate cameras from targets
    def _is_camera_free(pos_zup: np.ndarray) -> bool:
        # Must stay outside padded asset bounding box and above ground
        if pos_zup[2] < max(0.35, bmin[2] + 0.25):
            return False
        pad = 0.6
        if np.all((pos_zup >= bmin - pad) & (pos_zup <= bmax + pad)):
            return False
        if world_memory is not None and hasattr(world_memory, "query_point"):
            try:
                st = world_memory.query_point(pos_zup.tolist())
                if st in ("OCCUPIED", 1):
                    return False
            except Exception:
                pass
        return True

    pool: list[tuple[float, np.ndarray, np.ndarray, float, str, str | None]] = []
    # Clamp stand-off tightly enough to cut depth noise while framing the target cleanly
    default_close = float(np.clip(max(min_standoff_m, radius * 1.15), min_standoff_m, max_standoff_m))
    for tgt, n_hint, base_w, reason, pid in targets:
        if n_hint is None:
            continue
        # For proposal targets, evaluate nominal direction plus slight +/-20° azimuth & low/mid elevation offsets
        dirs = [n_hint]
        if pid is not None:
            az0 = math.atan2(n_hint[1], n_hint[0])
            for da in (-0.35, 0.35):
                for ez in (0.12, 0.38):
                    dv = np.array([math.cos(az0 + da), math.sin(az0 + da), ez], dtype=np.float64)
                    dirs.append(dv / np.linalg.norm(dv))
        standoff = float(np.clip(default_close * (0.78 if pid is not None else 1.05), min_standoff_m, max_standoff_m))
        for d in dirs:
            dn = d / max(1e-8, float(np.linalg.norm(d)))
            cam_z = tgt + dn * standoff
            # Ensure camera sits cleanly outside asset bbox along ray
            if not _is_camera_free(cam_z):
                cam_z = tgt + dn * max(standoff, radius + 1.4)
                if not _is_camera_free(cam_z):
                    continue
            actual_dist = float(np.linalg.norm(cam_z - tgt))
            # Angular novelty against existing cameras
            ray_dir = (cam_z - center)
            if existing_dirs:
                min_sep = min(_angular_separation_deg(ray_dir, ed) for ed in existing_dirs)
            else:
                min_sep = 90.0
            # Reward angular novelty and closer stand-off (lower noise floor)
            novelty = min(1.0, min_sep / 55.0)
            noise_gain = min(2.5, 20.0 / max(3.5, actual_dist)) / 2.5
            # Slight bonus if line of sight to proposal does not cross back of asset bbox
            los_bonus = 1.0
            if pid is not None and _ray_hits_aabb(cam_z, (tgt - cam_z) / actual_dist, bmin + 0.15, bmax - 0.15, actual_dist - 0.35):
                los_bonus = 0.72
            score = base_w * (0.45 + 0.55 * novelty) * (0.55 + 0.45 * noise_gain) * los_bonus
            pool.append((score, cam_z, tgt, actual_dist, reason, pid))

    pool.sort(key=lambda item: -item[0])

    # Greedy diversity-aware selection (enforce angular separation among selected NBV cameras too)
    chosen: list[CameraCandidate] = []
    chosen_dirs: list[np.ndarray] = []
    seen_pids: set[str] = set()

    for score, cam_z, tgt_z, dist, reason, pid in pool:
        if len(chosen) >= num_views:
            break
        if pid is not None and pid in seen_pids:
            continue
        ray_dir = cam_z - center
        if chosen_dirs and min(_angular_separation_deg(ray_dir, cd) for cd in chosen_dirs) < min_angular_sep_deg:
            continue
        idx = len(chosen) + 1
        cand = CameraCandidate(
            view_id=f"nbv-{idx:02d}",
            label=f"NBV {idx:02d} ({reason})",
            position_yup=zup_to_yup(cam_z).tolist(),
            target_yup=zup_to_yup(tgt_z).tolist(),
            fov=fov_deg,
            standoff_m=dist,
            expected_noise_floor_mm=estimate_noise_floor_mm(dist, base_noise_at_20m_mm),
            score=score,
            reason=reason,
            target_proposal_id=pid,
        )
        chosen.append(cand)
        chosen_dirs.append(ray_dir)
        if pid is not None:
            seen_pids.add(pid)

    return chosen

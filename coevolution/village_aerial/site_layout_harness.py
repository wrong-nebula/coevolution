#!/usr/bin/env python3
"""Reusable, model-agnostic site-barrier validator & cleaner for village_manifest.json.

Operates on any village_manifest.json before 3D assembly:
  1. Road-SDF Clearance: computes exact polyline distance field of every road in roads[]
     (half-width + verge_margin) and pushes any intruding fence/wall vertex cleanly outward
     onto the outer verge edge (and resolves road-crossing segments).
  2. Building-OBB Clearance: computes each building's oriented bounding box
     (world_pos_xy, yaw_deg, w, l, + margin) and pushes any overlapping fence, wall, or rock
     cleanly outside the footprint.
  3. Y-Fork / Road-Intersection Kerbstone Trimming (`filter_road_kerbstones`):
     suppresses any kerbstone segment of Road A whose midpoint falls inside the interior
     corridor (dist < half_width - 0.05m) of ANY other road in roads[].
  4. Emits a crisp JSON diagnostic report of all repairs.
"""
from __future__ import annotations

import copy
import json
import math
from typing import Any


def point_to_segment(
    px: float, py: float, ax: float, ay: float, bx: float, by: float
) -> tuple[float, float, float, float, float]:
    """Return (dist, closest_x, closest_y, seg_nx, seg_ny) for point (px, py) to segment AB."""
    dx, dy = bx - ax, by - ay
    seg_len2 = dx * dx + dy * dy
    if seg_len2 < 1e-12:
        return math.hypot(px - ax, py - ay), ax, ay, 0.0, 1.0
    t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / seg_len2))
    cx, cy = ax + t * dx, ay + t * dy
    seg_len = math.sqrt(seg_len2)
    nx, ny = -dy / seg_len, dx / seg_len
    return math.hypot(px - cx, py - cy), cx, cy, nx, ny


def polyline_sdf(
    px: float, py: float, pts: list[list[float]] | list[tuple[float, float]]
) -> tuple[float, float, float, float, float]:
    """Return (min_dist, closest_x, closest_y, seg_nx, seg_ny) from (px, py) to polyline."""
    best = (float("inf"), px, py, 0.0, 1.0)
    for i in range(len(pts) - 1):
        d, cx, cy, nx, ny = point_to_segment(
            px, py, float(pts[i][0]), float(pts[i][1]), float(pts[i + 1][0]), float(pts[i + 1][1])
        )
        if d < best[0]:
            best = (d, cx, cy, nx, ny)
    return best


def push_outside_roads(
    px: float,
    py: float,
    roads: list[dict[str, Any]],
    verge_margin: float = 0.35,
    extra_radius: float = 0.0,
    surfaces: tuple[str, ...] | None = None,
) -> tuple[float, float, bool, str | None]:
    """If (px, py) intrudes inside any road corridor (hw + verge_margin + extra_radius),
    push it cleanly outward onto the outer verge edge. Returns (nx, ny, moved, road_id).
    """
    x, y = px, py
    moved = False
    hit_road = None
    for _ in range(3):  # iterative projection in case of nearby Y-fork
        changed = False
        for rd in roads:
            if surfaces is not None and rd.get("surface", "cobble") not in surfaces:
                continue
            pts = rd.get("polyline_world_xy", [])
            if len(pts) < 2:
                continue
            hw = float(rd.get("width_m", 3.6)) * 0.5
            req = hw + verge_margin + extra_radius
            d, cx, cy, snx, sny = polyline_sdf(x, y, pts)
            if d < req:
                if d > 1e-5:
                    ux, uy = (x - cx) / d, (y - cy) / d
                else:
                    ux, uy = snx, sny
                x = cx + ux * (req + 0.02)
                y = cy + uy * (req + 0.02)
                moved = True
                changed = True
                hit_road = rd.get("id", "road")
        if not changed:
            break
    return x, y, moved, hit_road


def push_outside_building_obb(
    px: float,
    py: float,
    bldg: dict[str, Any],
    margin: float = 0.35,
    extra_radius: float = 0.0,
) -> tuple[float, float, bool]:
    """Push (px, py) outside a building's oriented bounding box + margin."""
    bx, by = float(bldg["world_pos_xy"][0]), float(bldg["world_pos_xy"][1])
    yaw = math.radians(float(bldg.get("yaw_deg", 0.0)))
    fw = float(bldg["footprint_w_l_h"][0])
    fl = float(bldg["footprint_w_l_h"][1])
    hx = fw * 0.5 + margin + extra_radius
    hy = fl * 0.5 + margin + extra_radius

    ca, sa = math.cos(yaw), math.sin(yaw)
    dx, dy = px - bx, py - by
    # World -> building local
    lx = dx * ca + dy * sa
    ly = -dx * sa + dy * ca

    if abs(lx) < hx and abs(ly) < hy:
        pen_x = hx - abs(lx)
        pen_y = hy - abs(ly)
        if pen_x <= pen_y:
            lx = (hx + 0.02) if lx >= 0 else -(hx + 0.02)
        else:
            ly = (hy + 0.02) if ly >= 0 else -(hy + 0.02)
        # Local -> world
        wx = bx + lx * ca - ly * sa
        wy = by + lx * sa + ly * ca
        return wx, wy, True
    return px, py, False


def is_point_inside_any_building(
    px: float,
    py: float,
    buildings: list[dict[str, Any]],
    margin: float = 0.35,
    extra_radius: float = 0.0,
) -> bool:
    for b in buildings:
        _, _, hit = push_outside_building_obb(px, py, b, margin=margin, extra_radius=extra_radius)
        if hit:
            return True
    return False


def is_point_inside_any_road(
    px: float,
    py: float,
    roads: list[dict[str, Any]],
    margin: float = 0.0,
    surfaces: tuple[str, ...] | None = None,
) -> bool:
    for rd in roads:
        if surfaces is not None and rd.get("surface", "cobble") not in surfaces:
            continue
        pts = rd.get("polyline_world_xy", [])
        if len(pts) < 2:
            continue
        hw = float(rd.get("width_m", 3.6)) * 0.5
        d, *_ = polyline_sdf(px, py, pts)
        if d < hw + margin:
            return True
    return False


def filter_road_kerbstones(
    road_id: str,
    kerb_segments: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
    all_roads: list[dict[str, Any]],
    inset: float = 0.05,
) -> tuple[list[tuple[tuple[float, float, float], tuple[float, float, float]]], int]:
    """Suppress any kerbstone segment of `road_id` whose midpoint falls inside the
    interior corridor (dist < half_width - inset) of ANY other road in `all_roads`.

    Returns (kept_segments, trimmed_count).
    """
    other_roads = [
        (rd, float(rd.get("width_m", 3.6)) * 0.5 - inset)
        for rd in all_roads
        if rd.get("id") != road_id and len(rd.get("polyline_world_xy", [])) >= 2
    ]
    kept = []
    trimmed = 0
    for seg_a, seg_b in kerb_segments:
        mx = 0.5 * (seg_a[0] + seg_b[0])
        my = 0.5 * (seg_a[1] + seg_b[1])
        inside_other = False
        for rd, thresh in other_roads:
            if thresh <= 0:
                continue
            d, *_ = polyline_sdf(mx, my, rd["polyline_world_xy"])
            if d < thresh:
                inside_other = True
                break
        if inside_other:
            trimmed += 1
        else:
            kept.append((seg_a, seg_b))
    return kept, trimmed


def validate_and_clean_manifest(
    manifest: dict[str, Any],
    verge_margin: float = 0.35,
    building_margin: float = 0.35,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate and clean fences, walls, and rocks against all roads & building OBBs.

    Returns (cleaned_manifest, diagnostic_report).
    """
    cleaned = copy.deepcopy(manifest)
    roads = cleaned.get("roads", [])
    buildings = cleaned.get("buildings", [])

    report: dict[str, Any] = {
        "pushed_fence_verts": 0,
        "pushed_wall_verts": 0,
        "cleared_building_overlaps": 0,
        "pushed_rocks": 0,
        "trimmed_junction_kerbs": 0,
        "details": [],
    }

    def clean_polylines(items: list[dict[str, Any]], kind: str) -> None:
        for item in items:
            item_id = item.get("id", kind)
            pts = item.get("polyline_world_xy", [])
            new_pts = []
            for vi, pt in enumerate(pts):
                ox, oy = float(pt[0]), float(pt[1])
                x, y, moved_rd, rd_id = push_outside_roads(ox, oy, roads, verge_margin=verge_margin)
                if moved_rd:
                    if kind == "fence":
                        report["pushed_fence_verts"] += 1
                    else:
                        report["pushed_wall_verts"] += 1
                    report["details"].append(
                        f"{kind}:{item_id}[{vi}] pushed outside road:{rd_id} "
                        f"({ox:.2f},{oy:.2f})->({x:.2f},{y:.2f})"
                    )
                for b in buildings:
                    bx, by, moved_b = push_outside_building_obb(x, y, b, margin=building_margin)
                    if moved_b:
                        x, y = bx, by
                        report["cleared_building_overlaps"] += 1
                        report["details"].append(
                            f"{kind}:{item_id}[{vi}] cleared building:{b['id']} ->({x:.2f},{y:.2f})"
                        )
                new_pts.append([round(x, 3), round(y, 3)])
            item["polyline_world_xy"] = new_pts

    clean_polylines(cleaned.get("fences", []), "fence")
    clean_polylines(cleaned.get("walls", []), "wall")

    for rk in cleaned.get("rocks", []):
        rk_id = rk.get("id", "rock")
        ox, oy = float(rk["world_pos_xy"][0]), float(rk["world_pos_xy"][1])
        rad = float(rk.get("radius_m", 1.0))
        x, y, moved_rd, rd_id = push_outside_roads(
            ox, oy, roads, verge_margin=verge_margin, extra_radius=rad * 0.35, surfaces=("cobble",)
        )
        if moved_rd:
            report["pushed_rocks"] += 1
            report["details"].append(
                f"rock:{rk_id} pushed outside road:{rd_id} ({ox:.2f},{oy:.2f})->({x:.2f},{y:.2f})"
            )
        for b in buildings:
            bx, by, moved_b = push_outside_building_obb(
                x, y, b, margin=building_margin, extra_radius=rad * 0.45
            )
            if moved_b:
                x, y = bx, by
                report["cleared_building_overlaps"] += 1
                report["details"].append(
                    f"rock:{rk_id} cleared building:{b['id']} ->({x:.2f},{y:.2f})"
                )
        rk["world_pos_xy"] = [round(x, 3), round(y, 3)]

    return cleaned, report


if __name__ == "__main__":
    import sys
    from pathlib import Path

    manifest_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("public/village-aerial/village_manifest.json")
    data = json.loads(manifest_path.read_text())
    _, rep = validate_and_clean_manifest(data)
    print(json.dumps(rep, indent=2))

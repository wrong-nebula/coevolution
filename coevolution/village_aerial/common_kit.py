"""Shared watertight kitlib procedural geometry helpers for the 4-building Alpine Village."""
from __future__ import annotations

import math
import sys
from pathlib import Path

_COEVO_DIR = str(Path(__file__).resolve().parent.parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_procgen_recipes

PROCGEN_RECIPES = resolve_procgen_recipes()
if str(PROCGEN_RECIPES) not in sys.path:
    sys.path.insert(0, str(PROCGEN_RECIPES))

from kitlib import Kit, Graph, C, control, port  # noqa: E402

BUTT = 0.0005  # 0.5 mm butt clearance (0 self-intersections, <= 3 mm pgm audit contact)


def make_arch_cutter(g: Graph, cid: str, width: float, depth: float, rect_h: float, center_xy, z_base, axis: str = "y"):
    """Single clean extruded watertight arched opening cutter (odd n_arc -> zero apex BSP degeneracy)."""
    r = width * 0.5
    n_arc = 9
    pts = [[-r, 0.0], [r, 0.0], [r, rect_h]]
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        pts.append([round(r * math.cos(ang), 6), round(rect_h + r * math.sin(ang), 6)])
    pts.append([-r, rect_h])
    g.n(f"{cid}_ext", "extrude", profile=pts, depth=depth)
    if axis == "y":
        g.xf(cid, f"{cid}_ext", r=[math.pi * 0.5, 0, 0], t=[center_xy[0], center_xy[1] + depth * 0.5, z_base])
    else:
        g.xf(cid, f"{cid}_ext", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[center_xy[0] - depth * 0.5, center_xy[1], z_base])
    return cid


def make_arched_wall_bay(
    g: Graph,
    bid: str,
    bay_w,
    wall_t: float,
    wall_h,
    arch_w: float,
    arch_rh: float,
    arch_z_rel,
    center_xyz,
    rot_z: float = 0.0,
    cut_to_bottom: bool = False,
):
    """Build a 100%-manifold arched boolean wall bay in canonical Y-facing frame, then rigidly rotate by rot_z."""
    g.box(f"{bid}_sol", [bay_w, wall_t, wall_h], [0, 0, wall_h * 0.5])
    z_cut = -0.02 if cut_to_bottom else arch_z_rel
    make_arch_cutter(g, f"{bid}_ac", arch_w, wall_t + 0.24, arch_rh, [0, 0], z_cut, axis="y")
    g.n(f"{bid}_raw", "meshBoolean", [f"{bid}_sol", f"{bid}_ac"], operation="difference")
    g.xf(f"{bid}_xf", f"{bid}_raw", r=[0, 0, rot_z] if rot_z else None, t=center_xyz)
    return f"{bid}_xf"


def make_rect_wall_bay(
    g: Graph,
    bid: str,
    bay_w,
    wall_t: float,
    wall_h,
    openings: list[tuple[float, float, float, float]],  # (cx_local, z_bot_rel, ow, oh)
    center_xyz,
    rot_z: float = 0.0,
):
    """Build a 100%-manifold wall bay with rectangular true-boolean openings, then rotate by rot_z."""
    g.box(f"{bid}_sol", [bay_w, wall_t, wall_h], [0, 0, wall_h * 0.5])
    cur = f"{bid}_sol"
    for i, (ocx, ozb, ow, oh) in enumerate(openings):
        cut_id = f"{bid}_c{i}"
        g.box(cut_id, [ow, wall_t + 0.24, oh], [ocx, 0, ozb + oh * 0.5])
        nxt = f"{bid}_b{i}"
        g.n(nxt, "meshBoolean", [cur, cut_id], operation="difference")
        cur = nxt
    g.xf(f"{bid}_xf", cur, r=[0, 0, rot_z] if rot_z else None, t=center_xyz)
    return f"{bid}_xf"


def make_gable_prism(g: Graph, pid: str, y_center, thickness: float, z0, rise: float, w_half):
    y0 = y_center - thickness * 0.5
    y1 = y_center + thickness * 0.5
    vs = [
        [-w_half, y0, z0], [w_half, y0, z0], [0, y0, z0 + rise],
        [-w_half, y1, z0], [w_half, y1, z0], [0, y1, z0 + rise],
    ]
    fs = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
    g.n(pid, "surface", vertices=vs, faces=fs)
    return pid


def make_roof_slab(g: Graph, rid: str, sign_x: float, y0, y1, w_half, z_eave, gable_rise: float, overhang: float, rt: float = 0.22):
    """Clean closed prismatic gable roof slab (sign_x = -1 for -X slope, +1 for +X slope)."""
    xr = sign_x * BUTT
    xe = sign_x * (w_half + overhang)
    zr = z_eave + gable_rise + rt
    ze = z_eave - (gable_rise * overhang / w_half) + rt
    if sign_x > 0:
        vs = [
            [xr, y0, zr], [xe, y0, ze], [xe, y1, ze], [xr, y1, zr],
            [xr, y0, zr - rt], [xe, y0, ze - rt], [xe, y1, ze - rt], [xr, y1, zr - rt],
        ]
    else:
        vs = [
            [xe, y0, ze], [xr, y0, zr], [xr, y1, zr], [xe, y1, ze],
            [xe, y0, ze - rt], [xr, y0, zr - rt], [xr, y1, zr - rt], [xe, y1, ze - rt],
        ]
    fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
    g.n(rid, "surface", vertices=vs, faces=fs)
    return rid


def seat_arched_glass(g: Graph, parts: list[str], tag: str, cx, cy, z_bot, w: float, rect_h: float, axis: str = "x"):
    gw = w - 0.008
    gh = rect_h - 0.004
    gr = gw * 0.5
    n_arc = 11
    pts = [[-gr, 0.0], [gr, 0.0], [gr, gh]]
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        pts.append([round(gr * math.cos(ang), 6), round(gh + gr * math.sin(ang), 6)])
    pts.append([-gr, gh])
    g.n(f"{tag}_ext", "extrude", profile=pts, depth=0.020)
    if axis == "y":
        g.xf(f"{tag}_x", f"{tag}_ext", r=[math.pi * 0.5, 0, 0], t=[cx, cy + 0.010, z_bot + BUTT])
    else:
        g.xf(f"{tag}_x", f"{tag}_ext", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[cx - 0.010, cy, z_bot + BUTT])
    g.mat(tag, f"{tag}_x", "glass")
    parts.append(tag)


def add_corner_quoins(
    g: Graph,
    parts: list[str],
    prefix: str,
    w_half,
    l_half,
    z_start,
    count: int,
    step_z: float,
    h_q: float = 0.34,
    mat: str = "limestone",
    faces: tuple[tuple[str, int], ...] = (("s", -1), ("n", 1)),
    sides: tuple[tuple[str, int], ...] = (("w", -1), ("e", 1)),
):
    for face, sy in faces:
        for side, sx in sides:
            for i in range(count):
                length = 0.38 if i % 2 == 0 else 0.26
                x = sx * (w_half - length * 0.5 - 0.02)
                y = sy * (l_half + BUTT + 0.024)
                nm = f"{prefix}_{face}_{side}_{i}"
                g.box(f"{nm}_r", [length, 0.048, h_q], [x, y, z_start + h_q * 0.5 + i * step_z])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", mat)
                parts.append(nm)

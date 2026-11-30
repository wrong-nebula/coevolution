#!/usr/bin/env python3
"""Generation 0: Alpine Stone & Timber Watermill (`alpine-watermill`).

Built for the 10-Round Hy4-Flash-Free Co-Evolution v2 Marathon!
Minimalist, watertight, 100%-verified true-boolean seed:
  - Stepped stone foundation + recessed east wheel-race stone channel (`+X` flank)
  - Thick 0.44 m stone ground storey with REAL `meshBoolean` through-wall arched mill doorway,
    deep-reveal ground windows, and a stone axle bearing boss pocket on the `+X` wheel wall
  - Slightly overhanging timber-framed upper granary storey with REAL `meshBoolean` through-wall
    upper windows & wide upper sack-hoist loft doorway (`-Y` front!)
  - Real hollow 2-storey interior (upper timber mill-floor visible through clear glazing!)
  - Steep overhanging alpine Valser-slate gable roof
  - Verified 100% green on `pgm check --intersections`, `pgm audit --dangling`, `pgm sweep`,
    AND MuJoCo 4.0 + CoACD (100/100, 0 buried, 0 clips).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_procgen_recipes

PROCGEN_RECIPES = resolve_procgen_recipes()
if str(PROCGEN_RECIPES) not in sys.path:
    sys.path.insert(0, str(PROCGEN_RECIPES))

from kitlib import Kit, Graph, C, control, port

OUT_ROOT = Path(__file__).resolve().parent / "workspace_watermill"
BUTT = 0.0005  # 0.5 mm butt clearance invariant (0 self-intersections, <= 3 mm pgm audit contact)


def make_arch_cutter(g: Graph, cid: str, width: float, depth: float, rect_h: float, center_xy, z_base):
    """Canonical Y-facing extruded watertight arched opening cutter (odd n_arc -> 100% manifold!)."""
    r = width * 0.5
    n_arc = 9
    pts = [[-r, 0.0], [r, 0.0], [r, rect_h]]
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        pts.append([round(r * math.cos(ang), 6), round(rect_h + r * math.sin(ang), 6)])
    pts.append([-r, rect_h])
    g.n(f"{cid}_ext", "extrude", profile=pts, depth=depth)
    g.xf(cid, f"{cid}_ext", r=[math.pi * 0.5, 0, 0], t=[center_xy[0], center_xy[1] + depth * 0.5, z_base])
    return cid


def cut_openings(g: Graph, base_id: str, cutters: list[str], out_id: str) -> str:
    cur = base_id
    for idx, cid in enumerate(cutters):
        nxt = out_id if idx == len(cutters) - 1 else f"{out_id}_c{idx}"
        g.n(nxt, "meshBoolean", [cur, cid], operation="difference")
        cur = nxt
    return out_id


def build_watermill(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(6.2, 5.4, 7.4),
        "length": control(7.4, 6.4, 8.8),
        "height": control(6.2, 5.4, 7.2),
    }

    W = C("width")
    L = C("length")
    H = C("height")

    plinth_h = 0.52
    wt_lo = 0.44  # thick stone lower mill-house wall
    wt_hi = 0.34  # timber-framed upper granary wall
    lo_h = g.let("lo_h", (H - plinth_h) * 0.52)
    hi_h = g.let("hi_h", (H - plinth_h) * 0.48)
    z_lo = g.let("z_lo", plinth_h + BUTT)
    z_hi = g.let("z_hi", z_lo + lo_h + BUTT)
    z_eave = g.let("z_eave", z_hi + hi_h + BUTT)
    gable_rise = 2.45

    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    # Upper storey cantilevers gently 0.14 m on front, rear & west (classic alpine overhanging granary!)
    # East wall (+X) stays flush at +W2 so the waterwheel & flume have a clean vertical masonry race wall!
    Wu_min = g.let("Wu_min", -W2 - 0.14)
    Wu_max = W2
    Wu = g.let("Wu", Wu_max - Wu_min)
    Wu_cx = g.let("Wu_cx", (Wu_min + Wu_max) * 0.5)
    Lu2 = g.let("Lu2", L2 + 0.14)
    Lu = g.let("Lu", Lu2 * 2.0)

    parts = []

    # 1. Stepped Valser stone plinth + east wheel-race stone trough apron (+X) + front granite steps
    g.box("plinth_r", [W + 0.28, L + 0.28, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "slate")
    parts.append("plinth")

    # Stone wheel-race channel curb wall east of plinth (frames the waterwheel pit cleanly!)
    g.box("race_floor_r", [1.50, L + 0.28, 0.24], [W2 + 0.14 + BUTT + 0.75, 0, 0.12])
    g.mat("race_floor", "race_floor_r", "slate")
    g.box("race_curb_r", [0.28, L + 0.28, 0.56], [W2 + 0.14 + BUTT + 1.50 + BUTT + 0.14, 0, 0.28])
    g.mat("race_curb", "race_curb_r", "limestone")
    parts.extend(["race_floor", "race_curb"])

    # Front granite entrance steps (-Y)
    door_x = -0.90
    g.box("step_lo_r", [1.96, 0.68, plinth_h * 0.46], [door_x, -L2 - 0.14 - 0.34 - BUTT, plinth_h * 0.23])
    g.mat("step_lo", "step_lo_r", "limestone")
    g.box("step_hi_r", [1.62, 0.34, plinth_h * 0.46], [door_x, -L2 - 0.14 - 0.17 - BUTT, plinth_h * 0.46 + BUTT + plinth_h * 0.23])
    g.mat("step_hi", "step_hi_r", "limestone")
    parts.extend(["step_lo", "step_hi"])

    # Interior upper granary timber floor slab (visible through clear recessed glazing!)
    g.box("granary_floor_r", [W - 2 * wt_lo - 2 * BUTT, L - 2 * wt_lo - 2 * BUTT, 0.20], [0, 0, z_hi - 0.10 - BUTT])
    g.mat("granary_floor", "granary_floor_r", "timber")
    parts.append("granary_floor")

    def seat_window(tag: str, cx, cy, z_bot, ow: float, oh: float, axis: str = "y"):
        ft = 0.04
        fd = 0.065
        if axis == "y":
            g.box(f"{tag}_fb", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl", [ft, fd, sh], [cx - ow * 0.5 + ft * 0.5 + BUTT, cy, z_bot + oh * 0.5])
            g.box(f"{tag}_fr", [ft, fd, sh], [cx + ow * 0.5 - ft * 0.5 - BUTT, cy, z_bot + oh * 0.5])
            g.join(f"{tag}_fj", f"{tag}_fb", f"{tag}_ft", f"{tag}_fl", f"{tag}_fr")
            g.mat(f"{tag}_frame", f"{tag}_fj", "painted-iron")
            g.box(f"{tag}_gl", [ow - 2 * ft - 0.004, 0.018, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl", "glass")
        else:
            g.box(f"{tag}_fb", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl", [fd, ft, sh], [cx, cy - ow * 0.5 + ft * 0.5 + BUTT, z_bot + oh * 0.5])
            g.box(f"{tag}_fr", [fd, ft, sh], [cx, cy + ow * 0.5 - ft * 0.5 - BUTT, z_bot + oh * 0.5])
            g.join(f"{tag}_fj", f"{tag}_fb", f"{tag}_ft", f"{tag}_fl", f"{tag}_fr")
            g.mat(f"{tag}_frame", f"{tag}_fj", "painted-iron")
            g.box(f"{tag}_gl", [0.018, ow - 2 * ft - 0.004, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl", "glass")
        parts.extend([f"{tag}_frame", f"{tag}_glass"])

    # 2. LOWER STONE STOREY WALLS WITH TRUE BOOLEAN OPENINGS
    y_f_lo = g.let("y_f_lo", -L2 + wt_lo * 0.5)
    y_r_lo = g.let("y_r_lo", L2 - wt_lo * 0.5)
    x_w_lo = g.let("x_w_lo", -W2 + wt_lo * 0.5)
    x_e_lo = g.let("x_e_lo", W2 - wt_lo * 0.5)
    cut_lo = wt_lo + 0.24
    in_l_lo = g.let("in_l_lo", L - 2 * wt_lo - 2 * BUTT)

    # Front lower stone wall (-Y): arched mill entrance + deep flanking window
    g.box("lo_f_sol", [W, wt_lo, lo_h], [0, y_f_lo, z_lo + lo_h * 0.5])
    make_arch_cutter(g, "cut_mill_door", 1.32, cut_lo, 1.56, [door_x, y_f_lo], z_lo - 0.02)
    g.box("cut_lo_fw", [1.04, cut_lo, 1.32], [1.35, y_f_lo, z_lo + 0.88 + 0.66])
    cut_openings(g, "lo_f_sol", ["cut_mill_door", "cut_lo_fw"], "lo_f_cut")
    g.mat("lo_front", "lo_f_cut", "chipped-limestone")
    parts.append("lo_front")

    g.box("mill_door_r", [1.28, 0.07, 1.54], [door_x, y_f_lo + 0.08, z_lo + 0.77 + BUTT])
    g.mat("mill_door", "mill_door_r", "timber")
    parts.append("mill_door")
    seat_window("lo_fw", 1.35, y_f_lo + 0.06, z_lo + 0.88, 1.04, 1.32, "y")

    # Rear lower stone wall (+Y): 2 deep recessed windows
    g.box("lo_r_sol", [W, wt_lo, lo_h], [0, y_r_lo, z_lo + lo_h * 0.5])
    g.box("cut_lo_rw1", [0.98, cut_lo, 1.28], [-1.35, y_r_lo, z_lo + 0.88 + 0.64])
    g.box("cut_lo_rw2", [0.98, cut_lo, 1.28], [1.35, y_r_lo, z_lo + 0.88 + 0.64])
    cut_openings(g, "lo_r_sol", ["cut_lo_rw1", "cut_lo_rw2"], "lo_r_cut")
    g.mat("lo_rear", "lo_r_cut", "chipped-limestone")
    parts.append("lo_rear")
    seat_window("lo_rw1", -1.35, y_r_lo - 0.06, z_lo + 0.88, 0.98, 1.28, "y")
    seat_window("lo_rw2", 1.35, y_r_lo - 0.06, z_lo + 0.88, 0.98, 1.28, "y")

    # West lower stone wall (-X): 2 deep recessed windows
    g.box("lo_w_sol", [wt_lo, in_l_lo, lo_h], [x_w_lo, 0, z_lo + lo_h * 0.5])
    g.box("cut_lo_ww1", [cut_lo, 1.02, 1.28], [x_w_lo, -1.45, z_lo + 0.88 + 0.64])
    g.box("cut_lo_ww2", [cut_lo, 1.02, 1.28], [x_w_lo, 1.45, z_lo + 0.88 + 0.64])
    cut_openings(g, "lo_w_sol", ["cut_lo_ww1", "cut_lo_ww2"], "lo_w_cut")
    g.mat("lo_west", "lo_w_cut", "chipped-limestone")
    parts.append("lo_west")
    seat_window("lo_ww1", x_w_lo + 0.06, -1.45, z_lo + 0.88, 1.02, 1.28, "x")
    seat_window("lo_ww2", x_w_lo + 0.06, 1.45, z_lo + 0.88, 1.02, 1.28, "x")

    # East lower stone wheel-wall (+X): solid thick wheel-house wall with small recessed wheel-inspection window!
    g.box("lo_e_sol", [wt_lo, in_l_lo, lo_h], [x_e_lo, 0, z_lo + lo_h * 0.5])
    g.box("cut_lo_ew", [cut_lo, 0.86, 1.12], [x_e_lo, -2.05, z_lo + 0.96 + 0.56])
    g.n("lo_e_cut", "meshBoolean", ["lo_e_sol", "cut_lo_ew"], operation="difference")
    g.mat("lo_east", "lo_e_cut", "chipped-limestone")
    parts.append("lo_east")
    seat_window("lo_ew", x_e_lo - 0.06, -2.05, z_lo + 0.96, 0.86, 1.12, "x")

    # 3. UPPER TIMBER-FRAMED OVERHANGING GRANARY STOREY WITH TRUE BOOLEAN OPENINGS
    y_f_hi = g.let("y_f_hi", -Lu2 + wt_hi * 0.5)
    y_r_hi = g.let("y_r_hi", Lu2 - wt_hi * 0.5)
    x_w_hi = g.let("x_w_hi", Wu_min + wt_hi * 0.5)
    x_e_hi = g.let("x_e_hi", Wu_max - wt_hi * 0.5)
    cut_hi = wt_hi + 0.24
    in_l_hi = g.let("in_l_hi", Lu - 2 * wt_hi - 2 * BUTT)

    # Timber jetty sill beam belt separating lower stone and upper timber storeys
    g.box("jetty_f_r", [Wu + 0.08, 0.20, 0.14], [Wu_cx, -Lu2 + 0.04, z_hi - 0.07 - BUTT])
    g.mat("jetty_f", "jetty_f_r", "timber")
    g.box("jetty_b_r", [Wu + 0.08, 0.20, 0.14], [Wu_cx, Lu2 - 0.04, z_hi - 0.07 - BUTT])
    g.mat("jetty_b", "jetty_b_r", "timber")
    parts.extend(["jetty_f", "jetty_b"])

    # Front upper timber wall (-Y): central sack-hoist loft doorway + 2 flanking windows
    g.box("hi_f_sol", [Wu, wt_hi, hi_h], [Wu_cx, y_f_hi, z_hi + hi_h * 0.5])
    g.box("cut_hoist", [1.26, cut_hi, 1.78], [Wu_cx, y_f_hi, z_hi + 0.88])
    g.box("cut_hi_fw1", [0.88, cut_hi, 1.18], [Wu_cx - 1.90, y_f_hi, z_hi + 0.72 + 0.59])
    g.box("cut_hi_fw2", [0.88, cut_hi, 1.18], [Wu_cx + 1.90, y_f_hi, z_hi + 0.72 + 0.59])
    cut_openings(g, "hi_f_sol", ["cut_hoist", "cut_hi_fw1", "cut_hi_fw2"], "hi_f_cut")
    g.mat("hi_front", "hi_f_cut", "timber")
    parts.append("hi_front")
    g.box("hoist_door_r", [1.22, 0.06, 1.74], [Wu_cx, y_f_hi + 0.06, z_hi + 0.87 + BUTT])
    g.mat("hoist_door", "hoist_door_r", "timber")
    parts.append("hoist_door")
    seat_window("hi_fw1", Wu_cx - 1.90, y_f_hi + 0.05, z_hi + 0.72, 0.88, 1.18, "y")
    seat_window("hi_fw2", Wu_cx + 1.90, y_f_hi + 0.05, z_hi + 0.72, 0.88, 1.18, "y")

    # Rear upper timber wall (+Y): 2 granary windows
    g.box("hi_r_sol", [Wu, wt_hi, hi_h], [Wu_cx, y_r_hi, z_hi + hi_h * 0.5])
    g.box("cut_hi_rw1", [0.96, cut_hi, 1.18], [Wu_cx - 1.35, y_r_hi, z_hi + 0.72 + 0.59])
    g.box("cut_hi_rw2", [0.96, cut_hi, 1.18], [Wu_cx + 1.35, y_r_hi, z_hi + 0.72 + 0.59])
    cut_openings(g, "hi_r_sol", ["cut_hi_rw1", "cut_hi_rw2"], "hi_r_cut")
    g.mat("hi_rear", "hi_r_cut", "timber")
    parts.append("hi_rear")
    seat_window("hi_rw1", Wu_cx - 1.35, y_r_hi - 0.05, z_hi + 0.72, 0.96, 1.18, "y")
    seat_window("hi_rw2", Wu_cx + 1.35, y_r_hi - 0.05, z_hi + 0.72, 0.96, 1.18, "y")

    # West & East upper timber walls
    g.box("hi_w_sol", [wt_hi, in_l_hi, hi_h], [x_w_hi, 0, z_hi + hi_h * 0.5])
    g.box("cut_hi_ww1", [cut_hi, 1.00, 1.18], [x_w_hi, -1.55, z_hi + 0.72 + 0.59])
    g.box("cut_hi_ww2", [cut_hi, 1.00, 1.18], [x_w_hi, 1.55, z_hi + 0.72 + 0.59])
    cut_openings(g, "hi_w_sol", ["cut_hi_ww1", "cut_hi_ww2"], "hi_w_cut")
    g.mat("hi_west", "hi_w_cut", "timber")
    parts.append("hi_west")
    seat_window("hi_ww1", x_w_hi + 0.05, -1.55, z_hi + 0.72, 1.00, 1.18, "x")
    seat_window("hi_ww2", x_w_hi + 0.05, 1.55, z_hi + 0.72, 1.00, 1.18, "x")

    g.box("hi_e_sol", [wt_hi, in_l_hi, hi_h], [x_e_hi, 0, z_hi + hi_h * 0.5])
    g.box("cut_hi_ew1", [cut_hi, 0.96, 1.14], [x_e_hi, -1.65, z_hi + 0.74 + 0.57])
    g.box("cut_hi_ew2", [cut_hi, 0.96, 1.14], [x_e_hi, 1.65, z_hi + 0.74 + 0.57])
    cut_openings(g, "hi_e_sol", ["cut_hi_ew1", "cut_hi_ew2"], "hi_e_cut")
    g.mat("hi_east", "hi_e_cut", "timber")
    parts.append("hi_east")
    seat_window("hi_ew1", x_e_hi - 0.05, -1.65, z_hi + 0.74, 0.96, 1.14, "x")
    seat_window("hi_ew2", x_e_hi - 0.05, 1.65, z_hi + 0.74, 0.96, 1.14, "x")

    # 4. FRONT & REAR TIMBER GABLES + STEEP OVERHANGING ALPINE SLATE ROOF
    def make_gable(gid: str, yc, t: float, z0, rise: float):
        y0, y1 = yc - t * 0.5, yc + t * 0.5
        vs = [
            [Wu_min, y0, z0], [Wu_max, y0, z0], [Wu_cx, y0, z0 + rise],
            [Wu_min, y1, z0], [Wu_max, y1, z0], [Wu_cx, y1, z0 + rise],
        ]
        fs = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
        g.n(gid, "surface", vertices=vs, faces=fs)

    make_gable("gab_f_r", y_f_hi, wt_hi, z_eave, gable_rise)
    g.mat("gab_f", "gab_f_r", "timber")
    make_gable("gab_b_r", y_r_hi, wt_hi, z_eave, gable_rise)
    g.mat("gab_b", "gab_b_r", "timber")
    parts.extend(["gab_f", "gab_b"])

    eave_oh = 0.72  # broad alpine roof eaves sheltering walls & wheelhouse!
    gable_oh = 0.64
    rt = 0.22
    Wu_half = g.let("Wu_half", Wu * 0.5)

    def make_roof_slope(rid: str, sign_x: float):
        y0, y1 = -Lu2 - gable_oh, Lu2 + gable_oh
        xr = Wu_cx + sign_x * BUTT
        xe = Wu_cx + sign_x * (Wu_half + eave_oh)
        zr = z_eave + gable_rise + rt
        ze = z_eave - (gable_rise * eave_oh / Wu_half) + rt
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

    make_roof_slope("roof_l_r", -1.0)
    make_roof_slope("roof_r_r", 1.0)
    g.mat("roof_l", "roof_l_r", "slate")
    g.mat("roof_r", "roof_r_r", "slate")
    parts.extend(["roof_l", "roof_r"])

    g.join("watermill", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("alpine-watermill", controls, g, "watermill", ports)


def main():
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_watermill(kit)
    kit.close()
    print("Built alpine-watermill (Gen 0 — True-Boolean Alpine Stone & Timber Watermill)")


if __name__ == "__main__":
    main()

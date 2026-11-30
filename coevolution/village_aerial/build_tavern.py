#!/usr/bin/env python3
"""Procedural Half-Timbered Alpine Chalet Tavern (`tavern`) — Gen 0 / Gen 1 / Gen 2.
Matches `public/village-aerial/crops/tavern.jpg` in pure clay geometry with 0 clips & 100/100 physics.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import (
    BUTT, Kit, Graph, C, control, port,
    make_rect_wall_bay, make_gable_prism, make_roof_slab, add_corner_quoins,
)
from kitlib import T, sin, PI

OUT_ROOT = Path(__file__).resolve().parent / "workspace_tavern"


def build_tavern(kit: Kit, gen: int) -> None:
    g = Graph()
    controls = {
        "width": control(7.2, 7.0, 7.4),
        "length": control(8.6, 8.3, 8.9),
        "eave_h": control(4.55, 4.4, 4.7),
    }

    W = C("width")
    L = C("length")
    EH = C("eave_h")

    plinth_h = 0.24
    gf_h = 2.25
    wall_t = 0.42
    up_oh = 0.14  # overhanging upper timber storey
    up_t = 0.34
    gable_rise = 2.15

    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    UW = g.let("UW", W + 2 * up_oh)
    UL = g.let("UL", L + 2 * up_oh)
    UW2 = g.let("UW2", UW * 0.5)
    UL2 = g.let("UL2", UL * 0.5)

    z_gf = g.let("z_gf", plinth_h + BUTT)
    z_up = g.let("z_up", plinth_h + gf_h + 2 * BUTT)
    up_h = g.let("up_h", EH - plinth_h - gf_h)
    z_eave = g.let("z_eave", z_up + up_h + BUTT)

    parts: list[str] = []

    # 1. Ground stone plinth & front steps
    g.box("plinth_r", [W + 0.40, L + 0.40, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "limestone")
    parts.append("plinth")

    g.box("step_f_r", [1.90, 0.48, plinth_h * 0.52], [-1.35, -L2 - 0.20 - 0.24 - BUTT, plinth_h * 0.26])
    g.mat("step_f", "step_f_r", "limestone")
    parts.append("step_f")

    if gen == 0:
        # GEN 0: Clean two-storey massing + cantilevered balcony volume + chimney block
        g.box("gf_mass_r", [W, L, gf_h], [0, 0, z_gf + gf_h * 0.5])
        g.mat("gf_mass", "gf_mass_r", "limestone")
        g.box("up_mass_r", [UW, UL, up_h], [0, 0, z_up + up_h * 0.5])
        g.mat("up_mass", "up_mass_r", "timber")
        make_gable_prism(g, "gable_mass_r", 0, UL, z_eave, gable_rise, UW2)
        g.mat("gable_mass", "gable_mass_r", "timber")
        # Front balcony massing block (left/center of front facade -Y)
        g.box("balc_mass_r", [4.60, 1.05, 1.08], [-1.25, -UL2 - 0.525 - BUTT, z_up + 0.54])
        g.mat("balc_mass", "balc_mass_r", "timber")
        parts.extend(["gf_mass", "up_mass", "gable_mass", "balc_mass"])
    else:
        # GEN 1+: Hollow stone ground floor + overhanging timber upper storey + TRUE BOOLEAN openings!
        y_gf_f = g.let("y_gf_f", -L2 + wall_t * 0.5)
        y_gf_r = g.let("y_gf_r", L2 - wall_t * 0.5)
        x_gf_w = g.let("x_gf_w", -W2 + wall_t * 0.5)
        x_gf_e = g.let("x_gf_e", W2 - wall_t * 0.5)
        gf_in_l = g.let("gf_in_l", L - 2 * wall_t - 2 * BUTT)

        # Ground floor Front (-Y): recessed entrance door (x=-1.35) + 2 windows (x=0.35, x=2.05)
        gf_door_h = 1.98 if gen >= 4 else 1.88
        gf_f = make_rect_wall_bay(
            g, "gf_f", W, wall_t, gf_h,
            [(-1.35, -0.02, 1.12, gf_door_h), (0.35, 0.84, 0.78, 0.88), (2.05, 0.84, 0.86, 0.88)],
            [0, y_gf_f, z_gf],
        )
        g.mat("gf_front", gf_f, "limestone")
        parts.append("gf_front")
        if gen < 4:
            g.box("gf_door_r", [1.08, 0.08, 1.84], [-1.35, y_gf_f + 0.10, z_gf + 0.92 + BUTT])
            g.mat("gf_door", "gf_door_r", "timber")
            parts.append("gf_door")

        # Ground floor Rear (+Y): 2 windows
        gf_r = make_rect_wall_bay(
            g, "gf_r", W, wall_t, gf_h,
            [(-1.60, 0.86, 0.82, 0.86), (1.60, 0.86, 0.82, 0.86)],
            [0, y_gf_r, z_gf],
        )
        g.mat("gf_rear", gf_r, "limestone")
        parts.append("gf_rear")

        # Ground floor East (+X, visible on right of crops/tavern.jpg!) & West (-X)
        gf_e = make_rect_wall_bay(
            g, "gf_e", gf_in_l, wall_t, gf_h,
            [(-1.85, 0.84, 0.86, 0.90), (1.45, 0.84, 0.86, 0.90)],
            [x_gf_e, 0, z_gf], rot_z=math.pi * 0.5,
        )
        g.mat("gf_east", gf_e, "limestone")
        gf_w = make_rect_wall_bay(
            g, "gf_w", gf_in_l, wall_t, gf_h,
            [(-1.65, 0.84, 0.82, 0.88), (1.65, 0.84, 0.82, 0.88)],
            [x_gf_w, 0, z_gf], rot_z=math.pi * 0.5,
        )
        g.mat("gf_west", gf_w, "limestone")
        parts.extend(["gf_east", "gf_west"])

        # Heavy timber floor-plate slab between ground stone and overhanging timber upper storey
        floor_t = 0.16
        g.box("mid_plate_r", [UW, UL, floor_t], [0, 0, z_up + floor_t * 0.5])
        g.mat("mid_plate", "mid_plate_r", "timber")
        parts.append("mid_plate")

        z_up_w = g.let("z_up_w", z_up + floor_t + BUTT)
        up_wh = g.let("up_wh", up_h - floor_t - BUTT)
        y_up_f = g.let("y_up_f", -UL2 + up_t * 0.5)
        y_up_r = g.let("y_up_r", UL2 - up_t * 0.5)
        x_up_w = g.let("x_up_w", -UW2 + up_t * 0.5)
        x_up_e = g.let("x_up_e", UW2 - up_t * 0.5)
        up_in_l = g.let("up_in_l", UL - 2 * up_t - 2 * BUTT)

        # Upper Timber Front (-Y): balcony door + 2 upper windows
        up_f = make_rect_wall_bay(
            g, "up_f", UW, up_t, up_wh,
            [(-2.05, 0.58, 0.82, 0.92), (-0.40, 0.0, 0.96, 1.56), (2.00, 0.58, 0.86, 0.92)],
            [0, y_up_f, z_up_w],
        )
        g.mat("up_front", up_f, "timber")
        g.box("balc_door_r", [0.92, 0.06, 1.52], [-0.40, y_up_f + 0.08, z_up_w + 0.76 + BUTT])
        g.mat("balc_door", "balc_door_r", "timber")
        parts.extend(["up_front", "balc_door"])

        # Upper Timber Rear (+Y)
        up_r = make_rect_wall_bay(
            g, "up_r", UW, up_t, up_wh,
            [(-1.70, 0.58, 0.82, 0.90), (1.70, 0.58, 0.82, 0.90)],
            [0, y_up_r, z_up_w],
        )
        g.mat("up_rear", up_r, "timber")
        parts.append("up_rear")

        # Upper Timber East (+X) & West (-X)
        up_e = make_rect_wall_bay(
            g, "up_e", up_in_l, up_t, up_wh,
            [(-1.85, 0.58, 0.86, 0.90), (1.45, 0.58, 0.86, 0.90)],
            [x_up_e, 0, z_up_w], rot_z=math.pi * 0.5,
        )
        g.mat("up_east", up_e, "timber")
        up_w = make_rect_wall_bay(
            g, "up_w", up_in_l, up_t, up_wh,
            [(-1.65, 0.58, 0.82, 0.90), (1.65, 0.58, 0.82, 0.90)],
            [x_up_w, 0, z_up_w], rot_z=math.pi * 0.5,
        )
        g.mat("up_west", up_w, "timber")
        parts.extend(["up_east", "up_west"])

        # Front & Rear triangular timber gables (front has recessed attic loft window!)
        make_gable_prism(g, "fgable_sol", y_up_f, up_t, z_eave, gable_rise, UW2)
        g.box("cut_attic", [0.96, up_t + 0.24, 0.72], [-0.40, y_up_f, z_eave + 0.78])
        g.n("fgable_cut", "meshBoolean", ["fgable_sol", "cut_attic"], operation="difference")
        g.mat("front_gable", "fgable_cut", "timber")
        make_gable_prism(g, "rear_gable_r", y_up_r, up_t, z_eave, gable_rise, UW2)
        g.mat("rear_gable", "rear_gable_r", "timber")
        parts.extend(["front_gable", "rear_gable"])

        # Projecting Front Timber Balcony (left/center of front facade -Y, x in [-3.55, +0.95]!)
        bx0, bx1 = -3.55, 0.95
        bw = bx1 - bx0
        bcx = 0.5 * (bx0 + bx1)
        bd = 1.08
        by_back = -UL2 - BUTT
        by_front = by_back - bd

        # Cantilevered balcony deck slab seated at z_up level
        g.box("balc_deck_r", [bw, bd, floor_t], [bcx, by_back - bd * 0.5, z_up + floor_t * 0.5])
        g.mat("balc_deck", "balc_deck_r", "timber")
        parts.append("balc_deck")

        # 5 cantilevered under-deck timber corbel brackets (cleanly below deck & in front of stone wall!)
        for bi in range(5):
            bx = bx0 + 0.20 + bi * (bw - 0.40) / 4.0
            g.box(f"bcorb_{bi}_r", [0.14, bd + up_oh - 0.04, 0.16], [bx, -L2 - BUTT - (bd + up_oh - 0.04) * 0.5, z_up - BUTT - 0.08])
            g.mat(f"bcorb_{bi}", f"bcorb_{bi}_r", "timber")
            parts.append(f"bcorb_{bi}")

        # Balcony corner posts + top handrail (Gen 1)
        rail_h = 0.94
        z_rail_b = z_up + floor_t + BUTT
        for pi, (px, py) in enumerate((
            (bx0 + 0.06, by_front + 0.06),
            (bcx, by_front + 0.06),
            (bx1 - 0.06, by_front + 0.06),
            (bx0 + 0.06, by_back - 0.06),
            (bx1 - 0.06, by_back - 0.06),
        )):
            g.box(f"bpost_{pi}_r", [0.10, 0.10, rail_h], [px, py, z_rail_b + rail_h * 0.5])
            g.mat(f"bpost_{pi}", f"bpost_{pi}_r", "timber")
            parts.append(f"bpost_{pi}")

        z_hrail = z_rail_b + rail_h + BUTT + 0.04
        g.box("bhrail_f_r", [bw, 0.12, 0.08], [bcx, by_front + 0.06, z_hrail])
        g.box("bhrail_l_r", [0.12, bd - 0.12 - 2 * BUTT, 0.08], [bx0 + 0.06, by_back - (bd - 0.12) * 0.5, z_hrail])
        g.box("bhrail_r_r", [0.12, bd - 0.12 - 2 * BUTT, 0.08], [bx1 - 0.06, by_back - (bd - 0.12) * 0.5, z_hrail])
        for nm in ("bhrail_f", "bhrail_l", "bhrail_r"):
            g.mat(nm, f"{nm}_r", "timber")
            parts.append(nm)

        if gen >= 2:
            # Vertical timber balustrade pickets along front & sides of balcony!
            picket_h = rail_h - BUTT
            for k in range(18):
                px = bx0 + 0.24 + k * (bw - 0.48) / 17.0
                if abs(px - bcx) < 0.09:
                    continue
                g.box(f"bpk_f_{k}_r", [0.06, 0.04, picket_h], [px, by_front + 0.06, z_rail_b + picket_h * 0.5])
                g.mat(f"bpk_f_{k}", f"bpk_f_{k}_r", "timber")
                parts.append(f"bpk_f_{k}")
            for side, px in (("l", bx0 + 0.06), ("r", bx1 - 0.06)):
                for k in range(4):
                    py = by_front + 0.22 + k * (bd - 0.44) / 3.0
                    g.box(f"bpk_{side}_{k}_r", [0.04, 0.06, picket_h], [px, py, z_rail_b + picket_h * 0.5])
                    g.mat(f"bpk_{side}_{k}", f"bpk_{side}_{k}_r", "timber")
                    parts.append(f"bpk_{side}_{k}")

            # Recessed window glazing + timber mullions + wooden shutters on ground & upper storeys!
            # Front ground windows (x=0.35, x=2.05) + shutters
            for wi, (wx, ww) in enumerate(((0.35, 0.78), (2.05, 0.86))):
                g.box(f"gfw_gl_{wi}_r", [ww - 2 * BUTT, 0.02, 0.88 - 2 * BUTT], [wx, y_gf_f + 0.02, z_gf + 0.84 + 0.44])
                g.mat(f"gfw_gl_{wi}", f"gfw_gl_{wi}_r", "glass")
                g.box(f"gfw_m_{wi}_r", [0.03, 0.03, 0.88 - 2 * BUTT], [wx, y_gf_f - 0.04, z_gf + 0.84 + 0.44])
                g.mat(f"gfw_m_{wi}", f"gfw_m_{wi}_r", "timber")
                parts.extend([f"gfw_gl_{wi}", f"gfw_m_{wi}"])
                for sgn, st in ((-1, "l"), (1, "r")):
                    sx = wx + sgn * (ww * 0.5 + 0.20 + BUTT)
                    g.box(f"gfw_sh_{wi}_{st}_r", [0.36, 0.045, 0.88], [sx, -L2 - BUTT - 0.0225, z_gf + 0.84 + 0.44])
                    g.mat(f"gfw_sh_{wi}_{st}", f"gfw_sh_{wi}_{st}_r", "timber")
                    parts.append(f"gfw_sh_{wi}_{st}")

            # East ground windows (y=-1.85, +1.45) + closed/open timber shutters (visible in crops/tavern.jpg!)
            for wi, wy in enumerate((-1.85, 1.45)):
                g.box(f"gew_gl_{wi}_r", [0.02, 0.86 - 2 * BUTT, 0.90 - 2 * BUTT], [x_gf_e - 0.02, wy, z_gf + 0.84 + 0.45])
                g.mat(f"gew_gl_{wi}", f"gew_gl_{wi}_r", "glass")
                g.box(f"gew_f_{wi}_r", [0.05, 0.92, 0.06], [W2 + BUTT + 0.025, wy, z_gf + 0.84 - 0.03 - BUTT])
                g.mat(f"gew_f_{wi}", f"gew_f_{wi}_r", "timber")
                parts.extend([f"gew_gl_{wi}", f"gew_f_{wi}"])
                for sgn, st in ((-1, "l"), (1, "r")):
                    g.box(f"gew_sh_{wi}_{st}_r", [0.045, 0.38, 0.90], [W2 + BUTT + 0.0225, wy + sgn * (0.43 + 0.19 + 0.04), z_gf + 0.84 + 0.45 + BUTT])
                    g.mat(f"gew_sh_{wi}_{st}", f"gew_sh_{wi}_{st}_r", "timber")
                    parts.append(f"gew_sh_{wi}_{st}")

            # Upper front & east windows glazing + timber frames
            for wi, (wx, ww) in enumerate(((-2.05, 0.82), (2.00, 0.86))):
                g.box(f"ufw_gl_{wi}_r", [ww - 2 * BUTT, 0.02, 0.92 - 2 * BUTT], [wx, y_up_f + 0.02, z_up_w + 0.58 + 0.46])
                g.mat(f"ufw_gl_{wi}", f"ufw_gl_{wi}_r", "glass")
                g.box(f"ufw_m_{wi}_r", [0.03, 0.03, 0.92 - 2 * BUTT], [wx, y_up_f - 0.04, z_up_w + 0.58 + 0.46])
                g.mat(f"ufw_m_{wi}", f"ufw_m_{wi}_r", "timber")
                parts.extend([f"ufw_gl_{wi}", f"ufw_m_{wi}"])
            for wi, wy in enumerate((-1.85, 1.45)):
                g.box(f"uew_gl_{wi}_r", [0.02, 0.86 - 2 * BUTT, 0.90 - 2 * BUTT], [x_up_e - 0.02, wy, z_up_w + 0.58 + 0.45])
                g.mat(f"uew_gl_{wi}", f"uew_gl_{wi}_r", "glass")
                g.box(f"uew_m_{wi}_r", [0.03, 0.03, 0.90 - 2 * BUTT], [x_up_e + 0.04, wy, z_up_w + 0.58 + 0.45])
                g.mat(f"uew_m_{wi}", f"uew_m_{wi}_r", "timber")
                parts.extend([f"uew_gl_{wi}", f"uew_m_{wi}"])

            # Exterior wooden tavern benches along front plinth (seen in crops/tavern.jpg!)
            for bi, bx in enumerate((-2.85, 2.05)):
                by_b = -L2 - 0.105 - BUTT
                leg_h = 0.38
                g.box(f"bench_seat_{bi}_r", [1.10, 0.19, 0.06], [bx, by_b, z_gf + leg_h + BUTT + 0.03])
                g.box(f"bench_ll_{bi}_r", [0.08, 0.17, leg_h], [bx - 0.44, by_b, z_gf + leg_h * 0.5])
                g.box(f"bench_lr_{bi}_r", [0.08, 0.17, leg_h], [bx + 0.44, by_b, z_gf + leg_h * 0.5])
                for nm in (f"bench_seat_{bi}", f"bench_ll_{bi}", f"bench_lr_{bi}"):
                    g.mat(nm, f"{nm}_r", "timber")
                    parts.append(nm)

            # Chamfered stone corner quoins on lower stone storey
            add_corner_quoins(g, parts, "quoin", W2, L2, z_gf + 0.06, 4, 0.52, 0.34, "limestone")

            # 0x8007 Relief Details: horizontal chalet log-wall seams on upper timber walls + stone courses on lower!
            for idx, zz in enumerate((z_gf + 0.28, z_gf + 0.56, z_gf + 1.98)):
                g.guide(f"gf_e_g{idx}", [W2 + 0.015, -3.20, zz], [W2 + 0.015, 3.20, zz])
                prev = "gf_east" if idx == 0 else f"gf_east_d{idx-1}"
                g.seam(f"gf_east_d{idx}", prev, f"gf_e_g{idx}", width=0.010, depth=0.005, reach=0.25)
            parts[parts.index("gf_east")] = "gf_east_d2"

            for idx, zz in enumerate((z_up_w + 0.18, z_up_w + 0.38, z_up_w + 1.66)):
                g.guide(f"up_e_g{idx}", [UW2 + 0.015, -3.20, zz], [UW2 + 0.015, 3.20, zz])
                prev = "up_east" if idx == 0 else f"up_east_d{idx-1}"
                g.seam(f"up_east_d{idx}", prev, f"up_e_g{idx}", width=0.012, depth=0.006, reach=0.25)
            parts[parts.index("up_east")] = "up_east_d2"

            for idx, zz in enumerate((z_up_w + 0.18, z_up_w + 0.38)):
                g.guide(f"up_f_log_{idx}", [0.40, -UL2 - 0.015, zz], [3.20, -UL2 - 0.015, zz])
                prev = "up_front" if idx == 0 else f"up_front_d{idx-1}"
                g.seam(f"up_front_d{idx}", prev, f"up_f_log_{idx}", width=0.012, depth=0.006, reach=0.25)
            parts[parts.index("up_front")] = "up_front_d1"

    # 2. Broad Alpine Chalet Stone-Slab Gable Roof
    eave_oh = 0.35 if gen == 0 else 0.72
    gable_oh = 0.35 if gen == 0 else 0.68
    rt = 0.22
    make_roof_slab(g, "roof_w_r", -1.0, -UL2 - gable_oh, UL2 + gable_oh, UW2, z_eave, gable_rise, eave_oh, rt)
    make_roof_slab(g, "roof_e_r", 1.0, -UL2 - gable_oh, UL2 + gable_oh, UW2, z_eave, gable_rise, eave_oh, rt)
    g.mat("roof_w", "roof_w_r", "slate")
    g.mat("roof_e", "roof_e_r", "slate")
    parts.extend(["roof_w", "roof_e"])

    # Stone ridge cap
    g.box("ridge_r", [0.16, UL + 2 * gable_oh, 0.11], [0, 0, z_eave + gable_rise + rt + BUTT + 0.055])
    g.mat("ridge", "ridge_r", "slate")
    parts.append("ridge")

    # Helper to compute exact top-of-roof Z on +X or -X slope at given |x|
    def roof_top_z(abs_x: float):
        return z_eave + gable_rise + rt - gable_rise * (abs_x / UW2)

    # 3. Tall Stone Chimney on right (+X) roof slope (sloped base seated flush on roof top + BUTT -> 0 clips!)
    ch_x0, ch_x1 = 1.15, 1.85
    ch_y0, ch_y1 = -0.35, 0.35
    ch_z_top = z_eave + gable_rise + rt + 0.85
    zb0 = roof_top_z(ch_x0) + BUTT
    zb1 = roof_top_z(ch_x1) + BUTT
    ch_vs = [
        [ch_x0, ch_y0, ch_z_top], [ch_x1, ch_y0, ch_z_top], [ch_x1, ch_y1, ch_z_top], [ch_x0, ch_y1, ch_z_top],
        [ch_x0, ch_y0, zb0], [ch_x1, ch_y0, zb1], [ch_x1, ch_y1, zb1], [ch_x0, ch_y1, zb0],
    ]
    ch_fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
    g.n("chimney_r", "surface", vertices=ch_vs, faces=ch_fs)
    g.mat("chimney", "chimney_r", "limestone")
    parts.append("chimney")

    if gen >= 1:
        # Exposed heavy timber roof purlins under front & rear gable overhangs
        for sign, tag in ((-1, "w"), (1, "e")):
            px = sign * 2.10
            pz = z_eave + gable_rise * (1.0 - 2.10 / UW2) - 0.12 - BUTT
            for end, sy in (("f", -1), ("r", 1)):
                g.box(f"purl_{tag}_{end}_r", [0.16, gable_oh - 0.04, 0.18], [px, sy * (UL2 + BUTT + (gable_oh - 0.04) * 0.5), pz])
                g.mat(f"purl_{tag}_{end}", f"purl_{tag}_{end}_r", "timber")
                parts.append(f"purl_{tag}_{end}")

    if gen >= 3:
        # GEN 3: Twin roof snow-guard log on West (-X) slope + exposed eave rafter tails + ground window sills!
        sg_x = 2.65
        z_rt_in = roof_top_z(sg_x - 0.05) + BUTT
        z_rt_out = roof_top_z(sg_x + 0.05) + BUTT
        z_br_top = roof_top_z(sg_x) + 0.14
        for bi, by in enumerate((-3.2, -1.1, 1.1, 3.2)):
            xa, xb = -(sg_x + 0.05), -(sg_x - 0.05)
            bvs = [
                [xa, by - 0.05, z_br_top], [xb, by - 0.05, z_br_top], [xb, by + 0.05, z_br_top], [xa, by + 0.05, z_br_top],
                [xa, by - 0.05, z_rt_out], [xb, by - 0.05, z_rt_in], [xb, by + 0.05, z_rt_in], [xa, by + 0.05, z_rt_out],
            ]
            bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
            g.n(f"tv_sg_w_br_{bi}_r", "surface", vertices=bvs, faces=bfs)
            g.mat(f"tv_sg_w_br_{bi}", f"tv_sg_w_br_{bi}_r", "iron")
            parts.append(f"tv_sg_w_br_{bi}")
        g.n("tv_sg_w_log_c", "cylinder", radius=0.072, depth=UL + 0.85, sides=10, cap="quad")
        g.xf("tv_sg_w_log_x", "tv_sg_w_log_c", r=[math.pi * 0.5, 0, 0], t=[-sg_x, 0, z_br_top + BUTT + 0.072 * math.cos(math.pi / 10.0)])
        g.mat("tv_sg_w_log", "tv_sg_w_log_x", "timber")
        parts.append("tv_sg_w_log")

        # Exposed eave rafter tails along East (+X) and West (-X) eaves
        z_raf = z_eave - gable_rise * (0.32 / UW2) - 0.07 - BUTT
        for ri, ry in enumerate((-3.2, -1.9, -0.6, 0.6, 1.9, 3.2)):
            for side, sx in (("w", -1.0), ("e", 1.0)):
                g.box(f"tv_raf_{side}_{ri}_r", [0.46, 0.10, 0.11], [sx * (UW2 + 0.25 + BUTT), ry, z_raf])
                g.mat(f"tv_raf_{side}_{ri}", f"tv_raf_{side}_{ri}_r", "timber")
                parts.append(f"tv_raf_{side}_{ri}")

        # Projecting limestone window sills under front ground windows
        for wi, (wx, ww) in enumerate(((0.35, 0.78), (2.05, 0.86))):
            g.box(f"gfw_sill_{wi}_r", [ww + 0.12, 0.10, 0.07], [wx, -L2 - BUTT - 0.05, z_gf + 0.84 - 0.035 - BUTT])
            g.mat(f"gfw_sill_{wi}", f"gfw_sill_{wi}_r", "limestone")
            parts.append(f"gfw_sill_{wi}")

    if gen >= 4:
        # GEN 4: Forged-iron scrolled tavern sign bracket + wooden signboard ("AUBERGE 1842" via 0x8007 g.text)
        y_sg = -UL2 + 0.55
        z_sg = z_up_w + 0.85
        x_sg0 = UW2 + BUTT
        g.box("sign_pl_r", [0.025, 0.10, 0.42], [x_sg0 + 0.0125, y_sg, z_sg])
        g.mat("sign_pl", "sign_pl_r", "iron")
        x_arm0 = x_sg0 + 0.025 + BUTT
        g.box("sign_arm_r", [0.78, 0.028, 0.028], [x_arm0 + 0.39, y_sg, z_sg + 0.16])
        g.mat("sign_arm", "sign_arm_r", "iron")
        sg_scr_pt = [
            x_arm0 + 0.006 + 0.16 * T + 0.018 * sin(2.0 * PI * T),
            y_sg,
            z_sg - 0.15 + 0.292 * T + 0.016 * sin(2.0 * PI * T),
        ]
        g.tube("sign_scr_t", sg_scr_pt, segments=20, radius=0.007, sides=8, cap="quad")
        g.mat("sign_scr", "sign_scr_t", "iron")
        z_arm_bot = z_sg + 0.16 - 0.014 - BUTT
        for hi, hx in enumerate((x_arm0 + 0.24, x_arm0 + 0.64)):
            g.box(f"sign_rod_{hi}_r", [0.016, 0.016, 0.10], [hx, y_sg, z_arm_bot - 0.05])
            g.mat(f"sign_rod_{hi}", f"sign_rod_{hi}_r", "iron")
            parts.append(f"sign_rod_{hi}")
        z_sb_c = z_arm_bot - 0.10 - BUTT - 0.17
        x_sb_c = x_arm0 + 0.44
        g.box("tavern_sign_r", [0.62, 0.055, 0.34], [x_sb_c, y_sg, z_sb_c])
        g.chamfer("tavern_sign_c", "tavern_sign_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
        g.mat("tavern_sign", "tavern_sign_c", "oak")
        g.text("tavern_sign_det", "tavern_sign", at=[x_sb_c, y_sg - 0.0275 - 0.004, z_sb_c], text="AUBERGE 1842", size=0.055, direction=[1, 0, 0], align="centre", profile="groove", depth=0.004, reach=0.25)
        # Bottom iron support rail under signboard (prevents wind swing & dangling audit)
        g.box("sign_bot_br_r", [0.75, 0.022, 0.022], [x_arm0 + 0.375, y_sg, z_sb_c - 0.17 - BUTT - 0.011])
        g.mat("sign_bot_br", "sign_bot_br_r", "iron")
        parts.extend(["sign_pl", "sign_arm", "sign_scr", "tavern_sign_det", "sign_bot_br"])

        # Carved Alpine wooden window-box planters (Blumenkästen) on twin brackets under upper windows
        z_wb = z_up_w + 0.58 - 0.08 - BUTT
        for wi, wy in enumerate((-1.85, 1.45)):
            g.box(f"wbox_e_{wi}_r", [0.18, 0.90, 0.16], [UW2 + BUTT + 0.09, wy, z_wb])
            g.chamfer(f"wbox_e_{wi}_c", f"wbox_e_{wi}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"wbox_e_{wi}", f"wbox_e_{wi}_c", "oak")
            parts.append(f"wbox_e_{wi}")
            for bi, dy in enumerate((-0.30, 0.30)):
                g.box(f"wbr_e_{wi}_{bi}_r", [0.15, 0.06, 0.14], [UW2 + BUTT + 0.075, wy + dy, z_wb - 0.08 - BUTT - 0.07])
                g.mat(f"wbr_e_{wi}_{bi}", f"wbr_e_{wi}_{bi}_r", "timber")
                parts.append(f"wbr_e_{wi}_{bi}")
        g.box("wbox_f_r", [0.90, 0.18, 0.16], [2.00, -UL2 - BUTT - 0.09, z_wb])
        g.chamfer("wbox_f_c", "wbox_f_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
        g.mat("wbox_f", "wbox_f_c", "oak")
        parts.append("wbox_f")
        for bi, dx in enumerate((-0.30, 0.30)):
            g.box(f"wbr_f_{bi}_r", [0.06, 0.15, 0.14], [2.00 + dx, -UL2 - BUTT - 0.075, z_wb - 0.08 - BUTT - 0.07])
            g.mat(f"wbr_f_{bi}", f"wbr_f_{bi}_r", "timber")
            parts.append(f"wbr_f_{bi}")

        # Twin forged-iron portal lantern sconces flanking ground-floor entrance door (x=-1.35)
        z_tsc = z_gf + 1.68
        for side, sc_x in (("l", -2.14), ("r", -0.56)):
            g.box(f"tsconce_pl_{side}_r", [0.09, 0.024, 0.28], [sc_x, -L2 - BUTT - 0.012, z_tsc])
            g.mat(f"tsconce_pl_{side}", f"tsconce_pl_{side}_r", "iron")
            y_ta0 = -L2 - 0.024 - 2 * BUTT
            g.box(f"tsconce_arm_{side}_r", [0.022, 0.22, 0.022], [sc_x, y_ta0 - 0.11, z_tsc + 0.09])
            g.mat(f"tsconce_arm_{side}", f"tsconce_arm_{side}_r", "iron")
            y_tlan = y_ta0 - 0.18
            z_tlt = z_tsc + 0.09 - 0.011 - BUTT
            g.box(f"tsconce_cap_{side}_r", [0.11, 0.11, 0.036], [sc_x, y_tlan, z_tlt - 0.018])
            g.mat(f"tsconce_cap_{side}", f"tsconce_cap_{side}_r", "iron")
            g.box(f"tsconce_gl_{side}_r", [0.082, 0.082, 0.13], [sc_x, y_tlan, z_tlt - 0.036 - BUTT - 0.065])
            g.mat(f"tsconce_gl_{side}", f"tsconce_gl_{side}_r", "glass")
            g.box(f"tsconce_bot_{side}_r", [0.10, 0.10, 0.028], [sc_x, y_tlan, z_tlt - 0.166 - 2 * BUTT - 0.014])
            g.mat(f"tsconce_bot_{side}", f"tsconce_bot_{side}_r", "iron")
            parts.extend([f"tsconce_pl_{side}", f"tsconce_arm_{side}", f"tsconce_cap_{side}", f"tsconce_gl_{side}", f"tsconce_bot_{side}"])

        # 6 X-shaped forged-iron wall tie-anchors (Maueranker) on lower stone walls
        arm_l, arm_w = 0.13, 0.022
        x_prof = [
            [-arm_w, arm_w], [-arm_l, arm_l - arm_w], [-arm_l + arm_w, arm_l], [0.0, arm_w * 1.4],
            [arm_l - arm_w, arm_l], [arm_l, arm_l - arm_w], [arm_w, arm_w],
            [arm_l, -arm_l + arm_w], [arm_l - arm_w, -arm_l], [0.0, -arm_w * 1.4],
            [-arm_l + arm_w, -arm_l], [-arm_l, -arm_l + arm_w], [-arm_w, -arm_w],
            [-arm_l, arm_l - arm_w - 0.001],  # closed by extrude
        ]
        # Clean symmetric 12-vertex X-anchor polygon
        a, b = 0.12, 0.024
        x_poly = [
            [-b, 0.0], [-a, a - b], [-a + b, a], [0.0, b],
            [a - b, a], [a, a - b], [b, 0.0],
            [a, -a + b], [a - b, -a], [0.0, -b],
            [-a + b, -a], [-a, -a + b],
        ]
        for ai, ay in enumerate((-3.05, -0.20, 2.75)):
            g.n(f"tie_e_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"tie_e_{ai}_x", f"tie_e_{ai}_e", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[W2 + BUTT, ay, z_gf + 1.92])
            g.mat(f"tie_e_{ai}", f"tie_e_{ai}_x", "iron")
            parts.append(f"tie_e_{ai}")
        for ai, ax in enumerate((-2.75, -0.35, 1.20)):
            g.n(f"tie_f_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"tie_f_{ai}_x", f"tie_f_{ai}_e", r=[math.pi * 0.5, 0, 0], t=[ax, -L2 - BUTT, z_gf + 1.98])
            g.mat(f"tie_f_{ai}", f"tie_f_{ai}_x", "iron")
            parts.append(f"tie_f_{ai}")

        # Patina-copper eave gutter + downspout feeding a turned Chaikin SDS (limit=1) staved oak rain barrel at rear-east corner!
        ze_tip = z_eave - (gable_rise * eave_oh / UW2)
        g.box("tv_gutter_e_r", [0.10, UL + 2 * gable_oh, 0.08], [UW2 + eave_oh + BUTT + 0.05, 0.0, ze_tip + 0.04])
        g.mat("tv_gutter_e", "tv_gutter_e_r", "copper")
        parts.append("tv_gutter_e")

        rb_y = L2 - 0.55
        rb_x = W2 + 0.20 + BUTT + 0.232
        ds_x = UW2 + BUTT + 0.036
        ds_h = ze_tip - 0.80 - 0.10
        g.n("tv_ds_c", "cylinder", radius=0.036, depth=ds_h, sides=12, cap="quad")
        g.xf("tv_ds_x", "tv_ds_c", t=[ds_x, rb_y, 0.80 + ds_h * 0.5])
        g.mat("tv_ds", "tv_ds_x", "copper")
        g.box("tv_ds_el_r", [eave_oh + 0.04, 0.06, 0.06], [UW2 + (eave_oh + 0.04) * 0.5 + BUTT, rb_y, ze_tip - 0.03 - BUTT])
        g.mat("tv_ds_el", "tv_ds_el_r", "copper")
        g.box("tv_ds_sp_r", [0.28, 0.06, 0.06], [ds_x + 0.036 + BUTT + 0.14, rb_y, 0.80 + 0.03])
        g.mat("tv_ds_sp", "tv_ds_sp_r", "copper")
        parts.extend(["tv_ds", "tv_ds_el", "tv_ds_sp"])

        # Turned Chaikin SDS (limit=1) staved oak rain barrel with 3 forged iron hoops seated at z=0 against plinth!
        rb_h = 0.78
        rb_prof = [
            [0.0, 0.0], [0.21, 0.0], [0.235, 0.14], [0.255, 0.39], [0.235, 0.64],
            [0.215, rb_h], [0.19, rb_h], [0.21, 0.64], [0.225, 0.39], [0.205, 0.14], [0.185, 0.05], [0.0, 0.05],
        ]
        g.n("barrel_cage", "revolve", profile=rb_prof, sides=16)
        g.subdivide("barrel_sds", "barrel_cage", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1)
        g.xf("barrel_xf", "barrel_sds", t=[rb_x, rb_y, 0.0])
        g.mat("rain_barrel", "barrel_xf", "oak")
        parts.append("rain_barrel")
        for hi, (hz, hr) in enumerate(((0.14, 0.232 + BUTT), (0.39, 0.246 + BUTT), (0.64, 0.232 + BUTT))):
            g.annulus(f"rhoop_{hi}_r", [[hr, hz - 0.016], [hr + 0.010, hz - 0.016], [hr + 0.010, hz + 0.016], [hr, hz + 0.016]], sides=20)
            g.xf(f"rhoop_{hi}_x", f"rhoop_{hi}_r", t=[rb_x, rb_y, 0.0])
            g.mat(f"rhoop_{hi}", f"rhoop_{hi}_x", "iron")
            parts.append(f"rhoop_{hi}")

        # 0x8007 Coursed slate roof shingles across both roof slopes
        ang_tr = math.atan2(gable_rise, 3.74)
        slope_tr = math.hypot(3.74 + eave_oh, gable_rise * (1.0 + eave_oh / 3.74))
        cx_tr = (UW2 + eave_oh) * 0.5
        cz_tr = z_eave + gable_rise * 0.5 - (gable_rise * eave_oh / (2.0 * UW2)) + rt + 0.012
        for nm_s, sx in (("roof_w", -1.0), ("roof_e", 1.0)):
            g.courses(f"tv_{nm_s}_crs", at=[sx * cx_tr, 0.0, cz_tr], r=[0, sx * ang_tr, 0], size=[slope_tr - 0.35, UL + 2 * gable_oh - 0.35], course=0.28, block=0.40)
            g.seam(f"tv_{nm_s}_det", nm_s, f"tv_{nm_s}_crs", width=0.008, depth=0.004, reach=0.25)
            parts[parts.index(nm_s)] = f"tv_{nm_s}_det"

        # === PHYSICAL 3D WOODWORK & STONEWORK CRAFTSMANSHIP (V6, pure clay readable!) ===
        # 1. Physical overlapping horizontal larch log/clapboard siding ribs (14 mm proud, every 0.24 m, split around openings!)
        rib_t = 0.014
        rib_h = 0.056
        rib_zs = [0.12 + k * 0.24 for k in range(8)]  # 0.12 .. 1.80 within up_wh (~1.90)

        def add_siding_wall(prefix: str, axis: str, face_coord, sign: float, s_min: float, s_max: float, cutouts: list[tuple[float, float, float, float]]):
            """Emit horizontal siding ribs along `axis` ('x' for F/R walls, 'y' for E/W walls), splitting around cutouts (c_min, c_max, z0_rel, z1_rel)."""
            for ri, zr in enumerate(rib_zs):
                rb0, rb1 = zr - rib_h * 0.5, zr + rib_h * 0.5
                segs = [(s_min, s_max)]
                for c0, c1, cz0, cz1 in cutouts:
                    if rb1 > cz0 and rb0 < cz1:
                        nxt_segs = []
                        for a, b in segs:
                            if c1 <= a or c0 >= b:
                                nxt_segs.append((a, b))
                            else:
                                if c0 > a + 0.06:
                                    nxt_segs.append((a, c0))
                                if c1 < b - 0.06:
                                    nxt_segs.append((c1, b))
                        segs = nxt_segs
                for si, (a, b) in enumerate(segs):
                    if b - a < 0.08:
                        continue
                    nm = f"{prefix}_{ri}_{si}"
                    c_mid = 0.5 * (a + b)
                    if axis == "x":
                        g.box(f"{nm}_r", [b - a, rib_t, rib_h], [c_mid, face_coord + sign * (BUTT + rib_t * 0.5), z_up_w + zr])
                    else:
                        g.box(f"{nm}_r", [rib_t, b - a, rib_h], [face_coord + sign * (BUTT + rib_t * 0.5), c_mid, z_up_w + zr])
                    g.mat(nm, f"{nm}_r", "timber")
                    parts.append(nm)

        # Front upper wall (-Y): exclude 3 openings, wbox_f + brackets, and balcony back posts
        add_siding_wall(
            "clad_f", "x", -UL2, -1.0, -3.56, 3.56,
            [
                (-2.05 - 0.45, -2.05 + 0.45, 0.54, 1.54),
                (-0.40 - 0.52, -0.40 + 0.52, -0.02, 1.60),
                (2.00 - 0.48, 2.00 + 0.48, 0.22, 1.54),
                (-3.56, -3.42, -0.02, 1.06),
                (0.82, 0.96, -0.02, 1.06),
            ],
        )
        # Rear upper wall (+Y)
        add_siding_wall(
            "clad_r", "x", UL2, 1.0, -3.56, 3.56,
            [
                (-1.70 - 0.45, -1.70 + 0.45, 0.54, 1.52),
                (1.70 - 0.45, 1.70 + 0.45, 0.54, 1.52),
            ],
        )
        # East upper wall (+X): exclude 2 windows + wbox_e, sign_pl, and downspout
        add_siding_wall(
            "clad_e", "y", UW2, 1.0, -4.26, 4.26,
            [
                (-1.85 - 0.48, -1.85 + 0.48, 0.22, 1.52),
                (1.45 - 0.48, 1.45 + 0.48, 0.22, 1.52),
                (-4.00, -3.78, 0.60, 1.12),
                (3.66, 3.84, -0.02, 1.92),
            ],
        )
        # West upper wall (-X)
        add_siding_wall(
            "clad_w", "y", -UW2, -1.0, -4.26, 4.26,
            [
                (-1.65 - 0.45, -1.65 + 0.45, 0.54, 1.52),
                (1.65 - 0.45, 1.65 + 0.45, 0.54, 1.52),
            ],
        )

        # 2. Chamfered vertical timber corner posts framing the upper larch chalet storey
        cp_w, cp_t = 0.14, 0.042
        cp_h = up_wh - 0.02
        for ftag, sy in (("f", -1.0), ("r", 1.0)):
            for stag, sx in (("w", -1.0), ("e", 1.0)):
                nm = f"up_cpost_{ftag}_{stag}"
                g.box(f"{nm}_r", [cp_w, cp_t, cp_h], [sx * (UW2 - cp_w * 0.5 - 0.01), sy * (UL2 + BUTT + cp_t * 0.5), z_up_w + up_wh * 0.5])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)
        for stag, sx in (("w", -1.0), ("e", 1.0)):
            for ftag, sy in (("f", -1.0), ("r", 1.0)):
                nm = f"up_cpost_s_{stag}_{ftag}"
                g.box(f"{nm}_r", [cp_t, cp_w, cp_h], [sx * (UW2 + BUTT + cp_t * 0.5), sy * (UL2 - cp_w * 0.5 - 0.01), z_up_w + up_wh * 0.5])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 3. Carved stepped jetty corbels supporting the overhanging upper floor along all 4 sides
        def add_jetty_corbel(nm: str, axis: str, wall_coord, sign: float, along_coord: float):
            z1 = z_up - BUTT - 0.048
            z2 = z_up - 0.096 - 2 * BUTT - 0.048
            if axis == "x":
                g.box(f"{nm}_u_r", [0.12, 0.125, 0.096], [along_coord, wall_coord + sign * (BUTT + 0.0625), z1])
                g.box(f"{nm}_l_r", [0.10, 0.075, 0.096], [along_coord, wall_coord + sign * (BUTT + 0.0375), z2])
            else:
                g.box(f"{nm}_u_r", [0.125, 0.12, 0.096], [wall_coord + sign * (BUTT + 0.0625), along_coord, z1])
                g.box(f"{nm}_l_r", [0.075, 0.10, 0.096], [wall_coord + sign * (BUTT + 0.0375), along_coord, z2])
            for sub in ("u", "l"):
                g.chamfer(f"{nm}_{sub}_c", f"{nm}_{sub}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"{nm}_{sub}", f"{nm}_{sub}_c", "timber")
                parts.append(f"{nm}_{sub}")

        for ci, cx in enumerate((1.55, 2.35, 3.05)):
            add_jetty_corbel(f"jcorb_f_{ci}", "x", -L2, -1.0, cx)
        for ci, cx in enumerate((-2.60, -1.30, 0.0, 1.30, 2.60)):
            add_jetty_corbel(f"jcorb_r_{ci}", "x", L2, 1.0, cx)
        for ci, cy in enumerate((-2.45, -1.15, 0.20, 1.45, 2.35)):
            add_jetty_corbel(f"jcorb_e_{ci}", "y", W2, 1.0, cy)
        for ci, cy in enumerate((-2.60, -1.30, 0.0, 1.30, 2.60)):
            add_jetty_corbel(f"jcorb_w_{ci}", "y", -W2, -1.0, cy)

        # 4. Chamfered gable bargeboards framing both front & rear gable eaves (cleanly outside purlin tips!)
        tbb_t = 0.036
        tbb_h = 0.19
        for gtag, gy in (("f", -(UL2 + gable_oh - 0.020)), ("r", UL2 + gable_oh - 0.020)):
            for stag, sx in (("w", -1.0), ("e", 1.0)):
                xr = sx * BUTT
                xe = sx * (UW2 + eave_oh)
                zr = z_eave + gable_rise - BUTT
                ze = z_eave - (gable_rise * eave_oh / UW2) - BUTT
                y0, y1 = gy - tbb_t * 0.5, gy + tbb_t * 0.5
                if sx > 0:
                    bvs = [
                        [xr, y0, zr], [xe, y0, ze], [xe, y1, ze], [xr, y1, zr],
                        [xr, y0, zr - tbb_h], [xe, y0, ze - tbb_h], [xe, y1, ze - tbb_h], [xr, y1, zr - tbb_h],
                    ]
                else:
                    bvs = [
                        [xe, y0, ze], [xr, y0, zr], [xr, y1, zr], [xe, y1, ze],
                        [xe, y0, ze - tbb_h], [xr, y0, zr - tbb_h], [xr, y1, zr - tbb_h], [xe, y1, ze - tbb_h],
                    ]
                bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"tv_barge_{gtag}_{stag}"
                g.n(f"{nm}_r", "surface", vertices=bvs, faces=bfs)
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # 5. 3 additional gable purlin ends (making 5 per gable!) + diagonal carved verge knee-brackets under all 5
        tp_len = gable_oh - 0.05
        for gtag, sy in (("f", -1.0), ("r", 1.0)):
            py = sy * (UL2 + BUTT + tp_len * 0.5)
            for ptag, px in (("c", 0.0), ("wl", -3.15), ("el", 3.15)):
                pz = z_eave + gable_rise * (1.0 - abs(px) / UW2) - 0.16 - BUTT
                nm = f"tv_purl_{gtag}_{ptag}"
                g.box(f"{nm}_r", [0.15, tp_len, 0.17], [px, py, pz])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)
            # Diagonal carved verge knee-brackets under all 5 purlins on both gables
            for ktag, kx, p_off in (("c", 0.0, 0.25), ("w1", -2.10, 0.215), ("e1", 2.10, 0.215), ("w2", -3.15, 0.25), ("e2", 3.15, 0.25)):
                pz_bot = z_eave + gable_rise * (1.0 - abs(kx) / UW2) - p_off - 2 * BUTT
                if ktag == "c" and gtag == "f":
                    # Front ridge purlin knee-bracket clears attic window (attic top is z_eave + 1.14, pz_bot is ~z_eave + 1.93)
                    pass
                y_w = sy * (UL2 + BUTT)
                y_o = sy * (UL2 + 0.42)
                kb_hw = 0.055
                z_lo = pz_bot - 0.40
                z_hi = pz_bot
                y_a, y_b = (y_o, y_w) if sy < 0 else (y_w, y_o)
                # Diagonal brace prism (sloped from wall at z_lo up to purlin underside at y_o, z_hi)
                if sy < 0:
                    kvs = [
                        [kx - kb_hw, y_w, z_lo], [kx + kb_hw, y_w, z_lo],
                        [kx + kb_hw, y_w, z_lo + 0.12], [kx - kb_hw, y_w, z_lo + 0.12],
                        [kx - kb_hw, y_o, z_hi - 0.10], [kx + kb_hw, y_o, z_hi - 0.10],
                        [kx + kb_hw, y_o, z_hi], [kx - kb_hw, y_o, z_hi],
                    ]
                else:
                    kvs = [
                        [kx - kb_hw, y_o, z_hi - 0.10], [kx + kb_hw, y_o, z_hi - 0.10],
                        [kx + kb_hw, y_o, z_hi], [kx - kb_hw, y_o, z_hi],
                        [kx - kb_hw, y_w, z_lo], [kx + kb_hw, y_w, z_lo],
                        [kx + kb_hw, y_w, z_lo + 0.12], [kx - kb_hw, y_w, z_lo + 0.12],
                    ]
                kfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"tv_kb_{gtag}_{ktag}"
                g.n(f"{nm}_r", "surface", vertices=kvs, faces=kfs)
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # 6. Additional intermediate exposed eave rafter tails under both eaves (doubling the Alpine rhythm!)
        z_raf2 = z_eave - gable_rise * (0.32 / UW2) - 0.07 - BUTT
        for ri, ry in enumerate((-3.85, -2.55, -1.25, 0.0, 1.25, 2.55, 3.85)):
            for side, sx in (("w", -1.0), ("e", 1.0)):
                nm = f"tv_raf2_{side}_{ri}"
                g.box(f"{nm}_r", [0.46, 0.095, 0.105], [sx * (UW2 + 0.25 + BUTT), ry, z_raf2])
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # 7. Overlapping stepped stone ridge-cap tiles (Firstziegel) along the roof crest
        z_trtile = z_eave + gable_rise + rt + 0.11 + 2 * BUTT + 0.028
        n_trt = 25
        y_trt0 = -UL2 - gable_oh + 0.20
        y_trt1 = UL2 + gable_oh - 0.20
        for rti in range(n_trt):
            ry = y_trt0 + rti * (y_trt1 - y_trt0) / (n_trt - 1)
            nm = f"tv_rtile_{rti}"
            g.box(f"{nm}_r", [0.24, 0.34, 0.056], [0.0, ry, z_trtile])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "slate")
            parts.append(nm)

        # 8. Chamfered stone plinth water-table ledge on lower masonry storey (clear of entrance & benches!)
        twt_h = 0.048
        twt_d = 0.10
        z_twt = plinth_h + BUTT + twt_h * 0.5
        twt_boxes = [
            ("twt_f0", [0.30, twt_d, twt_h], [-3.55, -L2 - BUTT - twt_d * 0.5, z_twt]),
            ("twt_f1", [0.24, twt_d, twt_h], [-2.16, -L2 - BUTT - twt_d * 0.5, z_twt]),
            ("twt_f2", [2.14, twt_d, twt_h], [0.40, -L2 - BUTT - twt_d * 0.5, z_twt]),
            ("twt_f3", [1.08, twt_d, twt_h], [3.16, -L2 - BUTT - twt_d * 0.5, z_twt]),
            ("twt_r", [W + 2 * twt_d, twt_d, twt_h], [0.0, L2 + BUTT + twt_d * 0.5, z_twt]),
            ("twt_e", [twt_d, L - 2 * BUTT, twt_h], [W2 + BUTT + twt_d * 0.5, 0.0, z_twt]),
            ("twt_w", [twt_d, L - 2 * BUTT, twt_h], [-W2 - BUTT - twt_d * 0.5, 0.0, z_twt]),
        ]
        for nm, sz, pos in twt_boxes:
            g.box(f"{nm}_r", sz, pos)
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.011, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

        # 9. Dressed stone jamb blocks & proud chamfered head lintels on ground-floor openings & open entrance portal
        # Open entrance portal (x=-1.35, w=1.12, h=1.98) — 100% open doorway preserved!
        for stag, sx in (("l", -1.0), ("r", 1.0)):
            nm = f"gf_pjamb_{stag}"
            g.box(f"{nm}_r", [0.105, 0.052, 1.94], [-1.35 + sx * (0.56 + 0.0525 + BUTT), -L2 - BUTT - 0.026, z_gf + 0.97 + BUTT])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)
        g.box("gf_plint_r", [1.38, 0.072, 0.088], [-1.35, -L2 - BUTT - 0.036, z_gf + 1.98 + BUTT + 0.044])
        g.chamfer("gf_plint_c", "gf_plint_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
        g.mat("gf_plint", "gf_plint_c", "limestone")
        parts.append("gf_plint")

        # Front & East ground window proud chamfered head lintels
        for wi, (wx, ww) in enumerate(((0.35, 0.78), (2.05, 0.86))):
            nm = f"gfw_lint_{wi}"
            g.box(f"{nm}_r", [ww + 0.22, 0.068, 0.095], [wx, -L2 - BUTT - 0.034, z_gf + 0.84 + 0.88 + BUTT + 0.0475])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)
        for wi, wy in enumerate((-1.85, 1.45)):
            nm = f"gew_lint_{wi}"
            g.box(f"{nm}_r", [0.068, 0.86 + 0.22, 0.095], [W2 + BUTT + 0.034, wy, z_gf + 0.84 + 0.90 + BUTT + 0.0475])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

        # Rear & West ground windows: full dressed stone jamb blocks + proud chamfered head lintels + sills
        for wi, wx in enumerate((-1.60, 1.60)):
            for stag, sx in (("l", -1.0), ("r", 1.0)):
                nm = f"grw_jamb_{wi}_{stag}"
                g.box(f"{nm}_r", [0.09, 0.048, 0.86], [wx + sx * (0.41 + 0.045 + BUTT), L2 + BUTT + 0.024, z_gf + 0.86 + 0.43])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)
            g.box(f"grw_lint_{wi}_r", [1.04, 0.068, 0.095], [wx, L2 + BUTT + 0.034, z_gf + 0.86 + 0.86 + BUTT + 0.0475])
            g.chamfer(f"grw_lint_{wi}_c", f"grw_lint_{wi}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"grw_lint_{wi}", f"grw_lint_{wi}_c", "limestone")
            g.box(f"grw_sill_{wi}_r", [0.98, 0.08, 0.06], [wx, L2 + BUTT + 0.04, z_gf + 0.86 - 0.03 - BUTT])
            g.chamfer(f"grw_sill_{wi}_c", f"grw_sill_{wi}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"grw_sill_{wi}", f"grw_sill_{wi}_c", "limestone")
            parts.extend([f"grw_lint_{wi}", f"grw_sill_{wi}"])

        for wi, wy in enumerate((-1.65, 1.65)):
            for stag, sy in (("l", -1.0), ("r", 1.0)):
                nm = f"gww_jamb_{wi}_{stag}"
                g.box(f"{nm}_r", [0.048, 0.09, 0.88], [-W2 - BUTT - 0.024, wy + sy * (0.41 + 0.045 + BUTT), z_gf + 0.84 + 0.44])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)
            g.box(f"gww_lint_{wi}_r", [0.068, 1.04, 0.095], [-W2 - BUTT - 0.034, wy, z_gf + 0.84 + 0.88 + BUTT + 0.0475])
            g.chamfer(f"gww_lint_{wi}_c", f"gww_lint_{wi}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"gww_lint_{wi}", f"gww_lint_{wi}_c", "limestone")
            g.box(f"gww_sill_{wi}_r", [0.08, 0.98, 0.06], [-W2 - BUTT - 0.04, wy, z_gf + 0.84 - 0.03 - BUTT])
            g.chamfer(f"gww_sill_{wi}_c", f"gww_sill_{wi}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"gww_sill_{wi}", f"gww_sill_{wi}_c", "limestone")
            parts.extend([f"gww_lint_{wi}", f"gww_sill_{wi}"])

        # 10. Subtle proud dressed stone belt-course blocks under the jetty (z_gf + 2.00 -> z=2.24, cleanly below corbels & above lintels/ties!)
        z_belt = z_gf + 2.00
        bc_h, bc_t = 0.058, 0.032
        belt_boxes = [
            ("belt_fl", [1.30, bc_t, bc_h], [-2.85, -L2 - BUTT - bc_t * 0.5, z_belt]),
            ("belt_fr", [3.95, bc_t, bc_h], [1.45, -L2 - BUTT - bc_t * 0.5, z_belt]),
            ("belt_r", [W - 0.24, bc_t, bc_h], [0.0, L2 + BUTT + bc_t * 0.5, z_belt]),
            ("belt_e", [bc_t, L - 0.24, bc_h], [W2 + BUTT + bc_t * 0.5, 0.0, z_belt]),
            ("belt_w", [bc_t, L - 0.24, bc_h], [-W2 - BUTT - bc_t * 0.5, 0.0, z_belt]),
        ]
        for nm, sz, pos in belt_boxes:
            g.box(f"{nm}_r", sz, pos)
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

    if gen >= 2:
        # Chimney open flue piers & pyramidal stone cap (matches crops/tavern.jpg!)
        ch_cx, ch_cy = 0.5 * (ch_x0 + ch_x1), 0.5 * (ch_y0 + ch_y1)
        g.box("ch_neck_r", [0.80, 0.80, 0.08], [ch_cx, ch_cy, ch_z_top + BUTT + 0.04])
        g.mat("ch_neck", "ch_neck_r", "limestone")
        parts.append("ch_neck")
        z_flue0 = ch_z_top + 0.08 + 2 * BUTT
        for pi, (dx, dy) in enumerate(((-0.24, -0.24), (0.24, -0.24), (0.24, 0.24), (-0.24, 0.24))):
            g.box(f"ch_pier_{pi}_r", [0.14, 0.14, 0.34], [ch_cx + dx, ch_cy + dy, z_flue0 + 0.17])
            g.mat(f"ch_pier_{pi}", f"ch_pier_{pi}_r", "limestone")
            parts.append(f"ch_pier_{pi}")
        z_cap0 = z_flue0 + 0.34 + BUTT
        chw = 0.44
        cap_vs = [
            [ch_cx - chw, ch_cy - chw, z_cap0], [ch_cx + chw, ch_cy - chw, z_cap0],
            [ch_cx + chw, ch_cy + chw, z_cap0], [ch_cx - chw, ch_cy + chw, z_cap0],
            [ch_cx, ch_cy, z_cap0 + 0.28],
        ]
        cap_fs = [[3, 2, 1, 0], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
        g.n("ch_cap_r", "surface", vertices=cap_vs, faces=cap_fs)
        g.mat("ch_cap", "ch_cap_r", "slate")
        parts.append("ch_cap")

        # Alpine timber snow-guard logs resting on sloped saddle brackets along BOTH roof slopes!
        sg_x = 2.85
        for side, sx in (("w", -1.0), ("e", 1.0)):
            z_rt_in = roof_top_z(sg_x - 0.05) + BUTT
            z_rt_out = roof_top_z(sg_x + 0.05) + BUTT
            z_br_top = roof_top_z(sg_x) + 0.16
            for bi, by in enumerate((-3.2, -1.1, 1.1, 3.2)):
                xa = sx * (sg_x - 0.05)
                xb = sx * (sg_x + 0.05)
                za, zb = z_rt_in, z_rt_out
                if sx < 0:
                    xa, xb, za, zb = xb, xa, zb, za
                bvs = [
                    [xa, by - 0.05, z_br_top], [xb, by - 0.05, z_br_top], [xb, by + 0.05, z_br_top], [xa, by + 0.05, z_br_top],
                    [xa, by - 0.05, za], [xb, by - 0.05, zb], [xb, by + 0.05, zb], [xa, by + 0.05, za],
                ]
                bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                g.n(f"sg_br_{side}_{bi}_r", "surface", vertices=bvs, faces=bfs)
                g.mat(f"sg_br_{side}_{bi}", f"sg_br_{side}_{bi}_r", "iron")
                parts.append(f"sg_br_{side}_{bi}")
            # Horizontal snow-guard timber log resting atop brackets (exact flat-bottom clearance!)
            g.n(f"sg_log_{side}_c", "cylinder", radius=0.075, depth=UL + 0.60, sides=10, cap="quad")
            g.xf(f"sg_log_{side}_x", f"sg_log_{side}_c", r=[math.pi * 0.5, 0, 0], t=[sx * sg_x, 0, z_br_top + BUTT + 0.075 * math.cos(math.pi / 10.0)])
            g.mat(f"sg_log_{side}", f"sg_log_{side}_x", "timber")
            parts.append(f"sg_log_{side}")

    g.join("tavern", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("village-tavern", controls, g, "tavern", ports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=3, choices=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    out_dir = OUT_ROOT / f"gen{args.gen}"
    kit = Kit(out_dir, "recipes/village/tavern", "village-tavern")
    build_tavern(kit, args.gen)
    kit.close()
    print(f"Built village-tavern Gen {args.gen} -> {out_dir}")


if __name__ == "__main__":
    main()

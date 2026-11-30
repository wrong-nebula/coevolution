#!/usr/bin/env python3
"""Procedural Two-Storey Alpine Stone & Dark-Larch Hay Barn (`barn`) — Gen 0 / Gen 1 / Gen 2.
Matches `public/village-aerial/crops/barn.jpg` in pure clay geometry with 0 clips & 100/100 physics.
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

OUT_ROOT = Path(__file__).resolve().parent / "workspace_barn"


def build_barn(kit: Kit, gen: int) -> None:
    g = Graph()
    controls = {
        "width": control(6.4, 6.2, 6.6),
        "length": control(8.4, 8.1, 8.7),
        "eave_h": control(4.55, 4.4, 4.7),
    }

    W = C("width")
    L = C("length")
    EH = C("eave_h")

    plinth_h = 0.20
    stone_h = 2.15 if gen >= 4 else 1.95
    wall_t = 0.44
    timb_t = 0.30
    gable_rise = 1.55

    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    z_st0 = g.let("z_st0", plinth_h + BUTT)
    z_up0 = g.let("z_up0", z_st0 + stone_h + BUTT)
    up_h = g.let("up_h", EH - z_up0)
    z_eave = g.let("z_eave", EH + BUTT)
    in_l_st = g.let("in_l_st", L - 2 * wall_t - 2 * BUTT)
    in_l_up = g.let("in_l_up", L - 2 * timb_t - 2 * BUTT)

    parts: list[str] = []

    # 1. Ground stone plinth pad
    g.box("plinth_r", [W + 0.30, L + 0.30, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "limestone")
    parts.append("plinth")

    y_f_st = g.let("y_f_st", -L2 + wall_t * 0.5)
    y_r_st = g.let("y_r_st", L2 - wall_t * 0.5)
    x_w_st = g.let("x_w_st", -W2 + wall_t * 0.5)
    x_e_st = g.let("x_e_st", W2 - wall_t * 0.5)

    y_f_up = g.let("y_f_up", -L2 + timb_t * 0.5)
    y_r_up = g.let("y_r_up", L2 - timb_t * 0.5)
    x_w_up = g.let("x_w_up", -W2 + timb_t * 0.5)
    x_e_up = g.let("x_e_up", W2 - timb_t * 0.5)

    if gen == 0:
        # GEN 0: Clean two-tier massing (stone basement + timber hayloft + gable prism)
        g.box("stone_mass_r", [W, L, stone_h], [0, 0, z_st0 + stone_h * 0.5])
        g.mat("stone_mass", "stone_mass_r", "limestone")
        g.box("timber_mass_r", [W, L, up_h], [0, 0, z_up0 + up_h * 0.5])
        g.mat("timber_mass", "timber_mass_r", "timber")
        make_gable_prism(g, "gable_mass_r", 0, L, z_eave, gable_rise, W2)
        g.mat("gable_mass", "gable_mass_r", "timber")
        parts.extend(["stone_mass", "timber_mass", "gable_mass"])
    else:
        # GEN 1+: Hollow stone basement with wide double barn doors + dark-larch upper hayloft!
        # Ground stone walls
        bdoor_h = 1.98 if gen >= 4 else 1.72
        sf = make_rect_wall_bay(
            g, "st_f", W, wall_t, stone_h,
            [(0.0, -0.02, 2.30, bdoor_h)],
            [0, y_f_st, z_st0],
        )
        g.mat("st_front", sf, "limestone")
        sr = make_rect_wall_bay(
            g, "st_r", W, wall_t, stone_h,
            [(-1.45, 0.85, 0.64, 0.56), (1.45, 0.85, 0.64, 0.56)],
            [0, y_r_st, z_st0],
        )
        g.mat("st_rear", sr, "limestone")
        sw = make_rect_wall_bay(
            g, "st_w", in_l_st, wall_t, stone_h,
            [(-1.60, 0.85, 0.72, 0.58), (1.60, 0.85, 0.72, 0.58)],
            [x_w_st, 0, z_st0], rot_z=math.pi * 0.5,
        )
        g.mat("st_west", sw, "limestone")
        se = make_rect_wall_bay(
            g, "st_e", in_l_st, wall_t, stone_h,
            [(0.0, -0.02, 1.32, 1.62)],
            [x_e_st, 0, z_st0], rot_z=math.pi * 0.5,
        )
        g.mat("st_east", se, "limestone")
        parts.extend(["st_front", "st_rear", "st_west", "st_east"])

        # Recessed double timber barn doors (omitted in Gen 4 walk-in shell; exported as separate door_l/door_r.glb)
        g.box("edoor_r", [0.08, 1.28, 1.58], [x_e_st - 0.08, 0.0, z_st0 + 0.79 + BUTT])
        g.mat("edoor", "edoor_r", "timber")
        parts.append("edoor")
        if gen < 4:
            g.box("bdoor_l_r", [1.10, 0.08, 1.68], [-0.57, y_f_st + 0.08, z_st0 + 0.84 + BUTT])
            g.box("bdoor_r_r", [1.10, 0.08, 1.68], [0.57, y_f_st + 0.08, z_st0 + 0.84 + BUTT])
            for nm in ("bdoor_l", "bdoor_r"):
                g.mat(nm, f"{nm}_r", "timber")
            parts.extend(["bdoor_l", "bdoor_r"])

        # Upper dark-larch timber hayloft walls
        uf = make_rect_wall_bay(
            g, "up_f", W, timb_t, up_h,
            [(0.0, 0.24, 1.50, 1.55), (-2.05, 0.85, 0.66, 0.72), (2.05, 0.85, 0.66, 0.72)],
            [0, y_f_up, z_up0],
        )
        g.mat("up_front", uf, "timber")
        ur = make_rect_wall_bay(
            g, "up_r", W, timb_t, up_h,
            [(-1.55, 0.85, 0.72, 0.72), (1.55, 0.85, 0.72, 0.72)],
            [0, y_r_up, z_up0],
        )
        g.mat("up_rear", ur, "timber")
        uw = make_rect_wall_bay(
            g, "up_w", in_l_up, timb_t, up_h,
            [(-1.90, 0.75, 0.82, 0.88), (0.0, 0.75, 0.82, 0.88), (1.90, 0.75, 0.82, 0.88)],
            [x_w_up, 0, z_up0], rot_z=math.pi * 0.5,
        )
        g.mat("up_west", uw, "timber")
        ue = make_rect_wall_bay(
            g, "up_e", in_l_up, timb_t, up_h,
            [(-1.90, 0.75, 0.82, 0.88), (0.0, 0.75, 0.82, 0.88), (1.90, 0.75, 0.82, 0.88)],
            [x_e_up, 0, z_up0], rot_z=math.pi * 0.5,
        )
        g.mat("up_east", ue, "timber")
        parts.extend(["up_front", "up_rear", "up_west", "up_east"])

        # Recessed hayloft loading door
        g.box("loft_d_r", [1.46, 0.07, 1.52], [0.0, y_f_up + 0.06, z_up0 + 0.24 + 0.76 + BUTT])
        g.mat("loft_d", "loft_d_r", "timber")
        parts.append("loft_d")

        # Front & Rear timber gable prisms
        make_gable_prism(g, "fgable_r", y_f_up, timb_t, z_eave, gable_rise, W2)
        make_gable_prism(g, "rgable_r", y_r_up, timb_t, z_eave, gable_rise, W2)
        g.mat("front_gable", "fgable_r", "timber")
        g.mat("rear_gable", "rgable_r", "timber")
        parts.extend(["front_gable", "rear_gable"])

        if gen >= 2:
            # Heavy timber lintel beam over ground double barn doors
            g.box("bdoor_lin_r", [2.76, 0.14, 0.14], [0.0, -L2 - BUTT - 0.07, z_st0 + bdoor_h + 0.07])
            g.chamfer("bdoor_lin_c", "bdoor_lin_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat("bdoor_lin", "bdoor_lin_c", "timber")
            parts.append("bdoor_lin")

            # Vertical larch battens / ventilation slats along upper hayloft facades (replaced by full board-and-batten in Gen 4)
            if gen < 4:
                for bx in (-2.70, -1.25, 1.25, 2.70):
                    nm = f"bat_f_{int((bx+3)*10)}"
                    g.box(f"{nm}_r", [0.08, 0.045, up_h - 0.12], [bx, -L2 - BUTT - 0.0225, z_up0 + up_h * 0.5])
                    g.mat(nm, f"{nm}_r", "timber")
                    parts.append(nm)
                for by in (-3.10, -0.95, 0.95, 3.10):
                    for side, sx in (("w", -1.0), ("e", 1.0)):
                        nm = f"bat_{side}_{int((by+4)*10)}"
                        g.box(f"{nm}_r", [0.045, 0.08, up_h - 0.12], [sx * (W2 + BUTT + 0.0225), by, z_up0 + up_h * 0.5])
                        g.mat(nm, f"{nm}_r", "timber")
                        parts.append(nm)

            # Corner stone quoins on ground basement
            add_corner_quoins(g, parts, "quoin_st", W2, L2, z_st0 + 0.06, 4, 0.44, 0.28, "limestone")

            # 0x8007 Relief Details: horizontal log/board seams on upper hayloft + iron strap rivets on barn doors
            for idx, zz in enumerate((z_up0 + 0.32, z_up0 + 0.58, z_up0 + 1.92)):
                g.guide(f"up_w_g{idx}", [-W2 - 0.015, -3.6, zz], [-W2 - 0.015, 3.6, zz])
                prev = "up_west" if idx == 0 else f"up_west_d{idx-1}"
                g.seam(f"up_west_d{idx}", prev, f"up_w_g{idx}", width=0.012, depth=0.005, reach=0.25)
            parts[parts.index("up_west")] = "up_west_d2"

            for idx, zz in enumerate((z_up0 + 0.32, z_up0 + 0.58, z_up0 + 1.92)):
                g.guide(f"up_e_g{idx}", [W2 + 0.015, -3.6, zz], [W2 + 0.015, 3.6, zz])
                prev = "up_east" if idx == 0 else f"up_east_d{idx-1}"
                g.seam(f"up_east_d{idx}", prev, f"up_e_g{idx}", width=0.012, depth=0.005, reach=0.25)
            parts[parts.index("up_east")] = "up_east_d2"

            if gen < 4:
                for side, cx in (("l", -0.57), ("r", 0.57)):
                    g.guide(f"bd_riv_{side}", [cx - 0.42, y_f_st + 0.035, z_st0 + 1.32], [cx + 0.42, y_f_st + 0.035, z_st0 + 1.32])
                    g.rivets(f"bdoor_{side}_riv", f"bdoor_{side}", f"bd_riv_{side}", pitch=0.14, radius=0.011, height=0.005, reach=0.25, slot="iron")
                    parts[parts.index(f"bdoor_{side}")] = f"bdoor_{side}_riv"

    # 2. Overhanging Split-Slate Gable Roof + Ridge + Exposed Purlins
    eave_oh = 0.28 if gen == 0 else 0.62
    gable_oh = 0.28 if gen == 0 else 0.58
    rt = 0.22
    make_roof_slab(g, "roof_w_r", -1.0, -L2 - gable_oh, L2 + gable_oh, W2, z_eave, gable_rise, eave_oh, rt)
    make_roof_slab(g, "roof_e_r", 1.0, -L2 - gable_oh, L2 + gable_oh, W2, z_eave, gable_rise, eave_oh, rt)
    g.mat("roof_w", "roof_w_r", "slate")
    g.mat("roof_e", "roof_e_r", "slate")
    g.box("ridge_r", [0.16, L + 2 * gable_oh, 0.10], [0, 0, z_eave + gable_rise + rt + BUTT + 0.05])
    g.mat("ridge", "ridge_r", "slate")
    parts.extend(["roof_w", "roof_e", "ridge"])

    if gen >= 1:
        for side, sx in (("w", -1.0), ("e", 1.0)):
            px = sx * 1.90
            pz = z_eave + gable_rise * (1.0 - 1.90 / W2) - 0.12 - BUTT
            for end, sy in (("f", -1.0), ("r", 1.0)):
                g.box(f"purl_{side}_{end}_r", [0.15, gable_oh - 0.05, 0.16], [px, sy * (L2 + BUTT + (gable_oh - 0.05) * 0.5), pz])
                g.mat(f"purl_{side}_{end}", f"purl_{side}_{end}_r", "timber")
                parts.append(f"purl_{side}_{end}")

    if gen >= 3:
        # GEN 3: Roof snow-guard log on iron brackets + double barn door iron strap hinges + gable ventilation louvres!
        sg_x = 2.25
        z_rt_in = z_eave + gable_rise + rt - gable_rise * ((sg_x - 0.05) / W2) + BUTT
        z_rt_out = z_eave + gable_rise + rt - gable_rise * ((sg_x + 0.05) / W2) + BUTT
        z_br_top = z_eave + gable_rise + rt - gable_rise * (sg_x / W2) + 0.14
        for bi, by in enumerate((-2.8, -0.95, 0.95, 2.8)):
            xa, xb = -(sg_x + 0.05), -(sg_x - 0.05)
            bvs = [
                [xa, by - 0.05, z_br_top], [xb, by - 0.05, z_br_top], [xb, by + 0.05, z_br_top], [xa, by + 0.05, z_br_top],
                [xa, by - 0.05, z_rt_out], [xb, by - 0.05, z_rt_in], [xb, by + 0.05, z_rt_in], [xa, by + 0.05, z_rt_out],
            ]
            bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
            g.n(f"bn_sg_br_{bi}_r", "surface", vertices=bvs, faces=bfs)
            g.mat(f"bn_sg_br_{bi}", f"bn_sg_br_{bi}_r", "iron")
            parts.append(f"bn_sg_br_{bi}")
        g.n("bn_sg_log_c", "cylinder", radius=0.068, depth=L + 0.65, sides=10, cap="quad")
        g.xf("bn_sg_log_x", "bn_sg_log_c", r=[math.pi * 0.5, 0, 0], t=[-sg_x, 0, z_br_top + BUTT + 0.068 * math.cos(math.pi / 10.0)])
        g.mat("bn_sg_log", "bn_sg_log_x", "timber")
        parts.append("bn_sg_log")

        # Barn door iron strap hinges (omitted in Gen 4; exported on separate door_l/door_r.glb)
        if gen < 4:
            for side, cx in (("l", -0.57), ("r", 0.57)):
                for hi, hz in enumerate((z_st0 + 0.52, z_st0 + 1.56)):
                    g.box(f"bdoor_strap_{side}_{hi}_r", [0.84, 0.022, 0.06], [cx, y_f_st + 0.04 - BUTT - 0.011, hz])
                    g.mat(f"bdoor_strap_{side}_{hi}", f"bdoor_strap_{side}_{hi}_r", "iron")
                    parts.append(f"bdoor_strap_{side}_{hi}")

        # Front gable vertical larch ventilation slats
        for vi, vx in enumerate((-1.20, -0.60, 0.0, 0.60, 1.20)):
            g.box(f"gab_slat_{vi}_r", [0.06, 0.04, 0.92], [vx, -L2 - BUTT - 0.02, z_eave + 0.55])
            g.mat(f"gab_slat_{vi}", f"gab_slat_{vi}_r", "timber")
            parts.append(f"gab_slat_{vi}")

    if gen >= 4:
        # GEN 4: Projecting timber hay-hoist beam + forged iron clevis + turned Chaikin SDS (limit=1) open-bore iron pulley
        z_hb = z_eave + 1.24
        hb_len = 1.04
        g.box("bn_hoist_r", [0.16, hb_len, 0.16], [0.0, -L2 - BUTT - hb_len * 0.5, z_hb])
        g.chamfer("bn_hoist_c", "bn_hoist_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
        g.mat("bn_hoist", "bn_hoist_c", "timber")
        parts.append("bn_hoist")

        y_pul = -L2 - 0.88
        z_cl_top = z_hb - 0.08 - BUTT
        g.box("bn_clev_top_r", [0.11, 0.06, 0.022], [0.0, y_pul, z_cl_top - 0.011])
        g.mat("bn_clev_top", "bn_clev_top_r", "iron")
        parts.append("bn_clev_top")
        z_axle = z_cl_top - 0.022 - BUTT - 0.15
        for side, sx in (("l", -1.0), ("r", 1.0)):
            g.box(f"bn_clev_{side}_r", [0.018, 0.048, 0.19], [sx * 0.046, y_pul, z_cl_top - 0.022 - BUTT - 0.095])
            g.mat(f"bn_clev_{side}", f"bn_clev_{side}_r", "iron")
            parts.append(f"bn_clev_{side}")
        g.n("bn_axle_c", "cylinder", radius=0.025, depth=0.074 - 2 * BUTT, sides=12, cap="quad")
        g.xf("bn_axle_x", "bn_axle_c", r=[0, math.pi * 0.5, 0], t=[0.0, y_pul, z_axle])
        g.mat("bn_axle", "bn_axle_x", "iron")
        parts.append("bn_axle")
        p_prof = [
            [0.023, -0.026], [0.112, -0.026], [0.112, -0.016], [0.088, 0.0],
            [0.112, 0.016], [0.112, 0.026], [0.023, 0.026],
        ]
        g.annulus("bn_pul_cage", p_prof, sides=16)
        g.subdivide("bn_pul_sds", "bn_pul_cage", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1)
        g.xf("bn_pul_xf", "bn_pul_sds", r=[0, math.pi * 0.5, 0], t=[0.0, y_pul, z_axle])
        g.mat("bn_pulley", "bn_pul_xf", "iron")
        parts.append("bn_pulley")

        # Chamfered diagonal gable verge brackets supporting front purlins (purl_w_f, purl_e_f)
        for side, sx in (("w", -1.0), ("e", 1.0)):
            px = sx * 1.90
            pz_bot = z_eave + gable_rise * (1.0 - 1.90 / W2) - 0.12 - 0.08 - 2 * BUTT
            y_w = -L2 - BUTT
            y_out = y_w - 0.44
            bw_b = 0.06
            th_b = 0.11
            bvs = [
                [px - bw_b, y_w, pz_bot - 0.44], [px - bw_b, y_out + th_b, pz_bot], [px - bw_b, y_out, pz_bot], [px - bw_b, y_w, pz_bot - 0.44 - th_b],
                [px + bw_b, y_w, pz_bot - 0.44], [px + bw_b, y_out + th_b, pz_bot], [px + bw_b, y_out, pz_bot], [px + bw_b, y_w, pz_bot - 0.44 - th_b],
            ]
            bfs = [[3, 2, 1, 0], [4, 5, 6, 7], [1, 5, 4, 0], [2, 6, 5, 1], [3, 7, 6, 2], [0, 4, 7, 3]]
            g.n(f"verge_br_{side}_r", "surface", vertices=bvs, faces=bfs)
            g.chamfer(f"verge_br_{side}_c", f"verge_br_{side}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"verge_br_{side}", f"verge_br_{side}_c", "timber")
            parts.append(f"verge_br_{side}")

        # Forged iron barn lantern sconce beside the double barn doors (x=+1.68)
        sc_x = 1.68
        z_bsc = z_st0 + 1.65
        g.box("bsconce_pl_r", [0.10, 0.025, 0.30], [sc_x, -L2 - BUTT - 0.0125, z_bsc])
        g.mat("bsconce_pl", "bsconce_pl_r", "iron")
        y_ba0 = -L2 - 0.025 - 2 * BUTT
        g.box("bsconce_arm_r", [0.024, 0.24, 0.024], [sc_x, y_ba0 - 0.12, z_bsc + 0.09])
        g.mat("bsconce_arm", "bsconce_arm_r", "iron")
        y_blan = y_ba0 - 0.20
        z_blt = z_bsc + 0.09 - 0.012 - BUTT
        g.box("bsconce_cap_r", [0.12, 0.12, 0.04], [sc_x, y_blan, z_blt - 0.02])
        g.mat("bsconce_cap", "bsconce_cap_r", "iron")
        g.box("bsconce_gl_r", [0.09, 0.09, 0.14], [sc_x, y_blan, z_blt - 0.04 - BUTT - 0.07])
        g.mat("bsconce_gl", "bsconce_gl_r", "glass")
        g.box("bsconce_bot_r", [0.11, 0.11, 0.03], [sc_x, y_blan, z_blt - 0.18 - 2 * BUTT - 0.015])
        g.mat("bsconce_bot", "bsconce_bot_r", "iron")
        parts.extend(["bsconce_pl", "bsconce_arm", "bsconce_cap", "bsconce_gl", "bsconce_bot"])

        # 6 X-shaped forged-iron wall tie-anchors (Maueranker) on lower stone walls
        a, b = 0.12, 0.024
        x_poly = [
            [-b, 0.0], [-a, a - b], [-a + b, a], [0.0, b],
            [a - b, a], [a, a - b], [b, 0.0],
            [a, -a + b], [a - b, -a], [0.0, -b],
            [-a + b, -a], [-a, -a + b],
        ]
        for ai, ax in enumerate((-1.85, 2.35)):
            g.n(f"bn_tie_f_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"bn_tie_f_{ai}_x", f"bn_tie_f_{ai}_e", r=[math.pi * 0.5, 0, 0], t=[ax, -L2 - BUTT, z_st0 + 1.65])
            g.mat(f"bn_tie_f_{ai}", f"bn_tie_f_{ai}_x", "iron")
            parts.append(f"bn_tie_f_{ai}")
        for ai, ay in enumerate((-2.25, 2.25)):
            g.n(f"bn_tie_e_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"bn_tie_e_{ai}_x", f"bn_tie_e_{ai}_e", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[W2 + BUTT, ay, z_st0 + 1.65])
            g.mat(f"bn_tie_e_{ai}", f"bn_tie_e_{ai}_x", "iron")
            parts.append(f"bn_tie_e_{ai}")
        for ai, ay in enumerate((0.0, 2.95)):
            g.n(f"bn_tie_w_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"bn_tie_w_{ai}_x", f"bn_tie_w_{ai}_e", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[-W2 - BUTT - 0.022, ay, z_st0 + 1.65])
            g.mat(f"bn_tie_w_{ai}", f"bn_tie_w_{ai}_x", "iron")
            parts.append(f"bn_tie_w_{ai}")

        # 0x8007 Coursed slate roof shingles across both roof slopes
        ang_bn = math.atan2(gable_rise, 3.20)
        slope_bn = math.hypot(3.20 + eave_oh, gable_rise * (1.0 + eave_oh / 3.20))
        cx_bn = (W2 + eave_oh) * 0.5
        cz_bn = z_eave + gable_rise * 0.5 - (gable_rise * eave_oh / (2.0 * W2)) + rt + 0.012
        for nm_s, sx in (("roof_w", -1.0), ("roof_e", 1.0)):
            g.courses(f"bn_{nm_s}_crs", at=[sx * cx_bn, 0.0, cz_bn], r=[0, sx * ang_bn, 0], size=[slope_bn - 0.34, L + 2 * gable_oh - 0.34], course=0.28, block=0.40)
            g.seam(f"bn_{nm_s}_det", nm_s, f"bn_{nm_s}_crs", width=0.008, depth=0.004, reach=0.25)
            parts[parts.index(nm_s)] = f"bn_{nm_s}_det"

        # --- V6 PHYSICAL MASONRY, STONEWORK & WOODWORK CRAFT ---
        # 1. Horizontal chamfered timber belt-beam wrapping all 4 upper hayloft walls at stone-to-timber transition
        belt_h = 0.14
        belt_d = 0.044
        z_belt = z_up0 + belt_h * 0.5
        for side, sy in (("f", -1.0), ("r", 1.0)):
            g.box(f"bn_belt_{side}_r", [W - 0.02, belt_d, belt_h], [0.0, sy * (L2 + BUTT + belt_d * 0.5), z_belt])
            g.chamfer(f"bn_belt_{side}_c", f"bn_belt_{side}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"bn_belt_{side}", f"bn_belt_{side}_c", "timber")
            parts.append(f"bn_belt_{side}")
        for side, sx in (("w", -1.0), ("e", 1.0)):
            g.box(f"bn_belt_{side}_r", [belt_d, L - 0.02, belt_h], [sx * (W2 + BUTT + belt_d * 0.5), 0.0, z_belt])
            g.chamfer(f"bn_belt_{side}_c", f"bn_belt_{side}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"bn_belt_{side}", f"bn_belt_{side}_c", "timber")
            parts.append(f"bn_belt_{side}")

        # 2. Chamfered corner timber posts on all 4 corners of the upper hayloft (paired L-trim boards -> 0 clips!)
        cp_z0 = z_up0 + belt_h + BUTT
        cp_h = up_h - belt_h - 0.12
        cp_zc = cp_z0 + cp_h * 0.5
        for end, sy in (("f", -1.0), ("r", 1.0)):
            for side, sx in (("w", -1.0), ("e", 1.0)):
                nm_y = f"bn_cpost_{end}_{side}_y"
                g.box(f"{nm_y}_r", [0.14, 0.036, cp_h], [sx * (W2 - 0.08), sy * (L2 + BUTT + 0.018), cp_zc])
                g.chamfer(f"{nm_y}_c", f"{nm_y}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm_y, f"{nm_y}_c", "timber")
                nm_x = f"bn_cpost_{end}_{side}_x"
                g.box(f"{nm_x}_r", [0.036, 0.14, cp_h], [sx * (W2 + BUTT + 0.018), sy * (L2 - 0.08), cp_zc])
                g.chamfer(f"{nm_x}_c", f"{nm_x}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm_x, f"{nm_x}_c", "timber")
                parts.extend([nm_y, nm_x])

        # 3. Physical vertical board-and-batten timber siding strips (14mm proud, 0.32m spacing, cleared around openings!)
        bat_w = 0.034
        bat_d = 0.014
        bat_z0 = 0.14 + BUTT
        bat_z1 = 2.04

        def _add_batten_segments(tag: str, axis: str, wall_coord, pos: float, openings: list[tuple[float, float, float, float]]):
            segs = [(bat_z0, bat_z1)]
            for ocx, ozb, ow, oh in openings:
                if abs(pos - ocx) < ow * 0.5 + bat_w * 0.5 + 0.025:
                    new_segs = []
                    oa, ob = ozb - 0.02, ozb + oh + 0.02
                    for sa, sb in segs:
                        if sb <= oa or sa >= ob:
                            new_segs.append((sa, sb))
                        else:
                            if sa < oa - 0.10:
                                new_segs.append((sa, oa))
                            if sb > ob + 0.10:
                                new_segs.append((ob, sb))
                    segs = new_segs
            for si, (sa, sb) in enumerate(segs):
                sh = sb - sa
                if sh < 0.10:
                    continue
                zc = z_up0 + 0.5 * (sa + sb)
                nm = f"{tag}_{si}"
                if axis == "y":
                    g.box(f"{nm}_r", [bat_w, bat_d, sh], [pos, wall_coord, zc])
                else:
                    g.box(f"{nm}_r", [bat_d, bat_w, sh], [wall_coord, pos, zc])
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # Front (-Y) and Rear (+Y) upper hayloft battens
        f_open = [(0.0, 0.24, 1.50, 1.55), (-2.05, 0.85, 0.66, 0.72), (2.05, 0.85, 0.66, 0.72)]
        r_open = [(-1.55, 0.85, 0.72, 0.72), (1.55, 0.85, 0.72, 0.72)]
        for bi in range(-9, 10):
            bx = round(bi * 0.32, 4)
            if abs(bx) > 2.92:
                continue
            _add_batten_segments(f"bnbat_f_{bi+10}", "y", -L2 - BUTT - bat_d * 0.5, bx, f_open)
            _add_batten_segments(f"bnbat_r_{bi+10}", "y", L2 + BUTT + bat_d * 0.5, bx, r_open)

        # West (-X) and East (+X) upper hayloft battens (leaving |y| > 3.40 clear for corner knee braces!)
        s_open = [(-1.90, 0.75, 0.82, 0.88), (0.0, 0.75, 0.82, 0.88), (1.90, 0.75, 0.82, 0.88)]
        for bi in range(-10, 11):
            by = round(bi * 0.32, 4)
            if abs(by) > 3.35:
                continue
            _add_batten_segments(f"bnbat_w_{bi+12}", "x", -W2 - BUTT - bat_d * 0.5, by, s_open)
            _add_batten_segments(f"bnbat_e_{bi+12}", "x", W2 + BUTT + bat_d * 0.5, by, s_open)

        # 4. Diagonal half-timber knee braces at the 4 upper corners on West & East walls (clear of battens & windows!)
        for side, sx in (("w", -1.0), ("e", 1.0)):
            x0 = sx * (W2 + BUTT)
            x1 = sx * (W2 + BUTT + 0.032)
            xa, xb = (x1, x0) if sx < 0 else (x0, x1)
            for end, sy in (("s", -1.0), ("n", 1.0)):
                y_post = sy * (L2 - 0.15 - BUTT)
                y_far = sy * (L2 - 0.72)
                z_top = z_up0 + up_h - 0.12
                z_bot = z_up0 + up_h - 0.70
                th_k = 0.09
                if sy < 0:
                    kvs = [
                        [xa, y_post, z_bot], [xa, y_far, z_top], [xa, y_far + th_k, z_top], [xa, y_post, z_bot - th_k],
                        [xb, y_post, z_bot], [xb, y_far, z_top], [xb, y_far + th_k, z_top], [xb, y_post, z_bot - th_k],
                    ]
                else:
                    kvs = [
                        [xa, y_far, z_top], [xa, y_post, z_bot], [xa, y_post, z_bot - th_k], [xa, y_far - th_k, z_top],
                        [xb, y_far, z_top], [xb, y_post, z_bot], [xb, y_post, z_bot - th_k], [xb, y_far - th_k, z_top],
                    ]
                kfs = [[3, 2, 1, 0], [4, 5, 6, 7], [1, 5, 4, 0], [2, 6, 5, 1], [3, 7, 6, 2], [0, 4, 7, 3]]
                nm = f"bn_kbr_{side}_{end}"
                g.n(f"{nm}_r", "surface", vertices=kvs, faces=kfs)
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 5. Chamfered gable bargeboards framing both Front & Rear gables
        t_bb, h_bb = 0.049, 0.16
        for end, sy in (("f", -1.0), ("r", 1.0)):
            y_in = sy * (L2 + gable_oh - t_bb)
            y_out = sy * (L2 + gable_oh)
            ya, yb = (y_out, y_in) if sy < 0 else (y_in, y_out)
            for side, sx in (("w", -1.0), ("e", 1.0)):
                x0 = sx * 0.02
                x1 = sx * (W2 + eave_oh - 0.02)
                z0_t = z_eave + gable_rise * (1.0 - 0.02 / W2) - BUTT
                z1_t = z_eave - gable_rise * ((eave_oh - 0.02) / W2) - BUTT
                if sx > 0:
                    bvs = [
                        [x0, ya, z0_t], [x1, ya, z1_t], [x1, yb, z1_t], [x0, yb, z0_t],
                        [x0, ya, z0_t - h_bb], [x1, ya, z1_t - h_bb], [x1, yb, z1_t - h_bb], [x0, yb, z0_t - h_bb],
                    ]
                else:
                    bvs = [
                        [x1, ya, z1_t], [x0, ya, z0_t], [x0, yb, z0_t], [x1, yb, z1_t],
                        [x1, ya, z1_t - h_bb], [x0, ya, z0_t - h_bb], [x0, yb, z0_t - h_bb], [x1, yb, z1_t - h_bb],
                    ]
                bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"bn_barge_{end}_{side}"
                g.n(f"{nm}_r", "surface", vertices=bvs, faces=bfs)
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 6. Exposed eave rafter tails under both West & East eaves (11 per side, touching wall & roof!)
        for ri in range(11):
            ry = -4.0 + ri * 0.80
            for side, sx in (("w", -1.0), ("e", 1.0)):
                x0 = sx * (W2 + BUTT)
                x1 = sx * (W2 + eave_oh - 0.08)
                z0_t = z_eave - BUTT
                z1_t = z_eave - gable_rise * ((eave_oh - 0.08) / W2) - BUTT
                rh = 0.10
                rw2 = 0.044
                if sx > 0:
                    rvs = [
                        [x0, ry - rw2, z0_t], [x1, ry - rw2, z1_t], [x1, ry + rw2, z1_t], [x0, ry + rw2, z0_t],
                        [x0, ry - rw2, z0_t - rh], [x1, ry - rw2, z1_t - rh], [x1, ry + rw2, z1_t - rh], [x0, ry + rw2, z0_t - rh],
                    ]
                else:
                    rvs = [
                        [x1, ry - rw2, z1_t], [x0, ry - rw2, z0_t], [x0, ry + rw2, z0_t], [x1, ry + rw2, z1_t],
                        [x1, ry - rw2, z1_t - rh], [x0, ry - rw2, z0_t - rh], [x0, ry + rw2, z0_t - rh], [x1, ry + rw2, z1_t - rh],
                    ]
                rfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"bn_raf_{side}_{ri}"
                g.n(f"{nm}_r", "surface", vertices=rvs, faces=rfs)
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # 7. Overlapping stepped stone ridge-cap tiles along the ridge
        z_rcap = z_eave + gable_rise + rt + BUTT + 0.10 + BUTT + 0.022
        for ti in range(19):
            ty = -4.50 + ti * 0.50
            nm = f"bn_rcap_{ti}"
            g.box(f"{nm}_r", [0.22, 0.46, 0.044], [0.0, ty, z_rcap])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "slate")
            parts.append(nm)

        # 8. Alternating dressed limestone corner quoins wrapping onto West (-X) & East (+X) faces of stone base
        for side, sx in (("w", -1.0), ("e", 1.0)):
            for end, sy in (("s", -1.0), ("n", 1.0)):
                for qi in range(4):
                    qlen = 0.26 if qi % 2 == 0 else 0.38
                    qy = sy * (L2 - qlen * 0.5 - 0.02)
                    qx = sx * (W2 + BUTT + 0.024)
                    qz = z_st0 + 0.06 + 0.14 + qi * 0.44
                    nm = f"bn_quoin_{side}_{end}_{qi}"
                    g.box(f"{nm}_r", [0.048, qlen, 0.28], [qx, qy, qz])
                    g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(nm, f"{nm}_c", "limestone")
                    parts.append(nm)

        # 9. Dressed stone jamb blocks flanking the open double barn doors (x in [-1.15, 1.15])
        for jside, jsx in (("l", -1.0), ("r", 1.0)):
            for ji in range(5):
                jz = z_st0 + 0.24 + ji * 0.37
                nm = f"bdoor_jamb_{jside}_{ji}"
                g.box(f"{nm}_r", [0.22, 0.045, 0.34], [jsx * (1.15 + BUTT + 0.11), -L2 - BUTT - 0.0225, jz])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)

        # 10. Chamfered stone plinth cap moulding along all 4 stone base walls (split cleanly around open doors & jambs!)
        z_pm = plinth_h + BUTT + 0.026
        for seg_i, (xa, xb) in enumerate(((-3.16, -1.39), (1.39, 3.16))):
            g.box(f"bn_pm_f_{seg_i}_r", [xb - xa, 0.11, 0.052], [0.5 * (xa + xb), -L2 - BUTT - 0.055, z_pm])
            g.chamfer(f"bn_pm_f_{seg_i}_c", f"bn_pm_f_{seg_i}_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"bn_pm_f_{seg_i}", f"bn_pm_f_{seg_i}_c", "limestone")
            parts.append(f"bn_pm_f_{seg_i}")
        g.box("bn_pm_r_r", [W - 0.08, 0.11, 0.052], [0.0, L2 + BUTT + 0.055, z_pm])
        g.chamfer("bn_pm_r_c", "bn_pm_r_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
        g.mat("bn_pm_r", "bn_pm_r_c", "limestone")
        g.box("bn_pm_w_r", [0.11, L - 0.08, 0.052], [-W2 - BUTT - 0.055, 0.0, z_pm])
        g.chamfer("bn_pm_w_c", "bn_pm_w_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
        g.mat("bn_pm_w", "bn_pm_w_c", "limestone")
        parts.extend(["bn_pm_r", "bn_pm_w"])
        for seg_i, (ya, yb) in enumerate(((-4.16, -0.68), (0.68, 4.16))):
            g.box(f"bn_pm_e_{seg_i}_r", [0.11, yb - ya, 0.052], [W2 + BUTT + 0.055, 0.5 * (ya + yb), z_pm])
            g.chamfer(f"bn_pm_e_{seg_i}_c", f"bn_pm_e_{seg_i}_r", width=0.009, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"bn_pm_e_{seg_i}", f"bn_pm_e_{seg_i}_c", "limestone")
            parts.append(f"bn_pm_e_{seg_i}")

    g.join("barn", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("village-barn", controls, g, "barn", ports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=3, choices=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    out_dir = OUT_ROOT / f"gen{args.gen}"
    kit = Kit(out_dir, "recipes/village/barn", "village-barn")
    build_barn(kit, args.gen)
    kit.close()
    print(f"Built village-barn Gen {args.gen} -> {out_dir}")


if __name__ == "__main__":
    main()

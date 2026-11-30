#!/usr/bin/env python3
"""Procedural Stone Alpine Granary with External Staircase (`granary`) — Gen 0 / Gen 1 / Gen 2.
Matches `public/village-aerial/crops/granary.jpg` in pure clay geometry with 0 clips & 100/100 physics.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import (
    BUTT, Kit, Graph, C, control, port,
    make_arch_cutter, make_arched_wall_bay, make_rect_wall_bay,
    make_gable_prism, make_roof_slab, add_corner_quoins,
)

OUT_ROOT = Path(__file__).resolve().parent / "workspace_granary"


def build_granary(kit: Kit, gen: int) -> None:
    g = Graph()
    controls = {
        "width": control(5.4, 5.2, 5.6),
        "length": control(6.8, 6.5, 7.1),
        "eave_h": control(3.55, 3.4, 3.7),
    }

    W = C("width")
    L = C("length")
    EH = C("eave_h")

    plinth_h = 0.22
    wall_t = 0.44
    gable_rise = 1.62
    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    body_h = g.let("body_h", EH - plinth_h)
    z_body = g.let("z_body", plinth_h + BUTT)
    z_eave = g.let("z_eave", plinth_h + body_h + 2 * BUTT)
    in_l = g.let("in_l", L - 2 * wall_t - 2 * BUTT)

    parts: list[str] = []

    # 1. Low stone plinth pad (flush on front -L2 so external stairs sit cleanly from z=0 against front wall!)
    g.box("plinth_r", [W + 0.34, L + 0.17, plinth_h], [0, 0.085, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "limestone")
    parts.append("plinth")

    y_front = g.let("y_front", -L2 + wall_t * 0.5)
    y_rear = g.let("y_rear", L2 - wall_t * 0.5)
    x_west = g.let("x_west", -W2 + wall_t * 0.5)
    x_east = g.let("x_east", W2 - wall_t * 0.5)

    # External staircase geometry on Front gable (-Y):
    # Starts at left (-X) corner, climbs right (+X) to elevated landing above the arched cellar door!
    st_depth = 0.96
    st_y_back = -L2 - BUTT
    st_y_mid = st_y_back - st_depth * 0.5
    land_h = 1.42

    if gen == 0:
        # GEN 0: Solid stone block + gable prism + stair/landing blockout
        g.box("body_mass_r", [W, L, body_h], [0, 0, z_body + body_h * 0.5])
        g.mat("body_mass", "body_mass_r", "limestone")
        make_gable_prism(g, "gable_mass_r", 0, L, z_eave, gable_rise, W2)
        g.mat("gable_mass", "gable_mass_r", "limestone")
        # Stair ramp + landing massing block
        g.box("land_mass_r", [2.10, st_depth, land_h], [1.15, st_y_mid, plinth_h + BUTT + land_h * 0.5])
        g.mat("land_mass", "land_mass_r", "limestone")
        svs = [
            [-2.45, st_y_back, plinth_h + BUTT], [0.10 - BUTT, st_y_back, plinth_h + BUTT],
            [0.10 - BUTT, st_y_back, plinth_h + BUTT + land_h],
            [-2.45, st_y_back - st_depth, plinth_h + BUTT], [0.10 - BUTT, st_y_back - st_depth, plinth_h + BUTT],
            [0.10 - BUTT, st_y_back - st_depth, plinth_h + BUTT + land_h],
        ]
        sfs = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
        g.n("stair_mass_r", "surface", vertices=svs, faces=sfs)
        g.mat("stair_mass", "stair_mass_r", "limestone")
        parts.extend(["body_mass", "gable_mass", "land_mass", "stair_mass"])
    else:
        # GEN 1+: Hollow thick stone walls + TRUE BOOLEAN arched cellar/side doors + stepped external stone stairs!
        cut_d = wall_t + 0.24

        # Front gable wall (-Y):
        #   - Upper loft door at x = +0.95 (z_rel = 1.54 -> opening onto timber landing deck!)
        #   - Left upper shuttered window at x = -1.25 (z_rel = 1.72)
        #   - Ground cellar arch at x = +1.05 (tucked under landing!)
        g.box("front_sol", [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])
        make_arch_cutter(g, "cut_cellar", 0.96, cut_d, 0.72, [1.05, y_front], z_body - 0.02, axis="y")
        g.n("front_b1", "meshBoolean", ["front_sol", "cut_cellar"], operation="difference")
        g.box("cut_loft_door", [1.06, cut_d, 1.54], [0.95, y_front, z_body + land_h + 0.14 + 0.77])
        g.n("front_b2", "meshBoolean", ["front_b1", "cut_loft_door"], operation="difference")
        g.box("cut_fwin", [0.80, cut_d, 0.78], [-1.25, y_front, z_body + 1.80 + 0.39])
        g.n("front_cut", "meshBoolean", ["front_b2", "cut_fwin"], operation="difference")
        g.mat("front_wall", "front_cut", "limestone")
        parts.append("front_wall")

        # Recessed loft door & cellar door
        g.box("loft_door_r", [1.02, 0.08, 1.50], [0.95, y_front + 0.08, z_body + land_h + 0.14 + 0.75 + BUTT])
        g.mat("loft_door", "loft_door_r", "timber")
        g.box("cellar_door_r", [0.92, 0.08, 0.72], [1.05, y_front + 0.08, z_body + 0.36 + BUTT])
        g.mat("cellar_door", "cellar_door_r", "timber")
        parts.extend(["loft_door", "cellar_door"])

        # Front gable prism with small square attic vent near peak
        make_gable_prism(g, "fgable_sol", y_front, wall_t, z_eave, gable_rise, W2)
        g.box("cut_gvent", [0.42, cut_d, 0.42], [0.0, y_front, z_eave + 0.72])
        g.n("fgable_cut", "meshBoolean", ["fgable_sol", "cut_gvent"], operation="difference")
        g.mat("front_gable", "fgable_cut", "limestone")
        parts.append("front_gable")

        # Rear wall (+Y) + rear gable
        rear_xf = make_rect_wall_bay(
            g, "rear_w", W, wall_t, body_h,
            [(-1.15, 1.78, 0.76, 0.76), (1.15, 1.78, 0.76, 0.76)],
            [0, y_rear, z_body],
        )
        g.mat("rear_wall", rear_xf, "limestone")
        make_gable_prism(g, "rear_gable_r", y_rear, wall_t, z_eave, gable_rise, W2)
        g.mat("rear_gable", "rear_gable_r", "limestone")
        parts.extend(["rear_wall", "rear_gable"])

        # West side wall (-X, facing camera in crops/granary.jpg!):
        #   - Large arched ground-floor doorway (y = -0.65)
        #   - Small ground vent (y = +1.65)
        #   - Two upper loft windows (y = -1.20 or -1.55 in gen4, +1.35)
        # Build in canonical Y-facing frame and rotate +90 deg around Z!
        # Note: after rot_z(+90 deg), local +x maps to world +y!
        w_arch_w = 1.16 if gen >= 4 else 1.12
        w_arch_rh = 1.42 if gen >= 4 else 1.16
        w_u0_y = -1.55 if gen >= 4 else -1.20
        w_u_z = 2.04 if gen >= 4 else 1.88
        g.box("west_sol", [in_l, wall_t, body_h], [0, 0, body_h * 0.5])
        make_arch_cutter(g, "cut_w_arch", w_arch_w, cut_d, w_arch_rh, [-0.65, 0], -0.02, axis="y")
        g.n("west_b1", "meshBoolean", ["west_sol", "cut_w_arch"], operation="difference")
        g.box("cut_w_gv", [0.46, cut_d, 0.46], [1.65, 0, 0.78])
        g.n("west_b2", "meshBoolean", ["west_b1", "cut_w_gv"], operation="difference")
        g.box("cut_w_u0", [0.76, cut_d, 0.76], [w_u0_y, 0, w_u_z + 0.38])
        g.n("west_b3", "meshBoolean", ["west_b2", "cut_w_u0"], operation="difference")
        g.box("cut_w_u1", [0.76, cut_d, 0.76], [1.35, 0, w_u_z + 0.38])
        g.n("west_b4", "meshBoolean", ["west_b3", "cut_w_u1"], operation="difference")
        g.xf("west_xf", "west_b4", r=[0, 0, math.pi * 0.5], t=[x_west, 0, z_body])
        g.mat("west_wall", "west_xf", "limestone")
        parts.append("west_wall")
        if gen < 4:
            g.box("west_door_r", [0.08, 1.08, 1.14], [x_west + 0.08, -0.65, z_body + 0.57 + BUTT])
            g.mat("west_door", "west_door_r", "timber")
            parts.append("west_door")

        # East side wall (+X): 2 upper windows
        east_xf = make_rect_wall_bay(
            g, "east_w", in_l, wall_t, body_h,
            [(-1.20, 1.88, 0.76, 0.76), (1.35, 1.88, 0.76, 0.76)],
            [x_east, 0, z_body], rot_z=math.pi * 0.5,
        )
        g.mat("east_wall", east_xf, "limestone")
        parts.append("east_wall")

        # External Stepped Stone Staircase + Vaulted Cellar-Arch Landing (matches crops/granary.jpg!)
        # 8 solid stepped stone treads climbing from x=-2.40 up to x=+0.08
        n_steps = 8
        x_st0, x_st1 = -2.40, 0.08
        tw_step = (x_st1 - x_st0) / n_steps
        for si in range(n_steps):
            sh = (si + 1) * (land_h / n_steps)
            sx = x_st0 + (si + 0.5) * tw_step
            g.box(f"st_{si}_r", [tw_step - BUTT, st_depth, sh], [sx, st_y_mid, sh * 0.5])
            g.mat(f"st_{si}", f"st_{si}_r", "limestone")
            parts.append(f"st_{si}")

        # Vaulted stone landing bridge with TRUE BOOLEAN arch over cellar doorway (x in [0.08 + BUTT, 2.08 + BUTT])!
        land_w = 2.00
        land_cx = 1.08 + BUTT
        g.box("land_sol", [land_w, st_depth, land_h], [land_cx, st_y_mid, land_h * 0.5])
        make_arch_cutter(g, "cut_land_arch", 1.04, st_depth + 0.24, 0.64, [1.05, st_y_mid], -0.02, axis="y")
        g.n("land_cut", "meshBoolean", ["land_sol", "cut_land_arch"], operation="difference")
        g.mat("landing_stone", "land_cut", "limestone")
        parts.append("landing_stone")

        # Thick timber plank landing deck slab atop stone vault (back face strictly at st_y_back!)
        ld_d = st_depth + 0.08
        g.box("land_deck_r", [land_w + 0.12, ld_d, 0.13], [land_cx, st_y_back - ld_d * 0.5, land_h + BUTT + 0.065])
        g.mat("land_deck", "land_deck_r", "timber")
        parts.append("land_deck")

        if gen >= 2:
            # Heavy timber lintel beam over upper loft door (matches crops/granary.jpg!)
            g.box("loft_lintel_r", [1.56, 0.14, 0.14], [0.95, -L2 - BUTT - 0.07, z_body + land_h + 0.14 + 1.54 + 0.07])
            g.chamfer("loft_lintel_c", "loft_lintel_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat("loft_lintel", "loft_lintel_c", "timber")
            parts.append("loft_lintel")

            # Wooden double-leaf shutters + recessed glass on front & west/east upper windows
            g.box("fwin_gl_r", [0.80 - 2 * BUTT, 0.02, 0.78 - 2 * BUTT], [-1.25, y_front + 0.02, z_body + 1.80 + 0.39])
            g.mat("fwin_gl", "fwin_gl_r", "glass")
            g.box("fwin_shl_r", [0.38, 0.045, 0.78], [-1.25 - 0.20, -L2 - BUTT - 0.0225, z_body + 1.80 + 0.39])
            g.box("fwin_shr_r", [0.38, 0.045, 0.78], [-1.25 + 0.20, -L2 - BUTT - 0.0225, z_body + 1.80 + 0.39])
            g.box("fwin_lin_r", [0.96, 0.08, 0.08], [-1.25, -L2 - BUTT - 0.04, z_body + 1.80 + 0.78 + 0.04 + BUTT])
            for nm in ("fwin_shl", "fwin_shr", "fwin_lin"):
                g.mat(nm, f"{nm}_r", "timber")
            parts.extend(["fwin_gl", "fwin_shl", "fwin_shr", "fwin_lin"])

            for wi, wy in enumerate((w_u0_y, 1.35)):
                g.box(f"wwin_gl_{wi}_r", [0.02, 0.76 - 2 * BUTT, 0.76 - 2 * BUTT], [x_west + 0.02, wy, z_body + w_u_z + 0.38])
                g.mat(f"wwin_gl_{wi}", f"wwin_gl_{wi}_r", "glass")
                g.box(f"wwin_sh_{wi}_r", [0.045, 0.74, 0.76], [-W2 - BUTT - 0.0225, wy, z_body + w_u_z + 0.38])
                g.box(f"wwin_lin_{wi}_r", [0.08, 0.92, 0.08], [-W2 - BUTT - 0.04, wy, z_body + w_u_z + 0.76 + 0.04 + BUTT])
                g.mat(f"wwin_sh_{wi}", f"wwin_sh_{wi}_r", "timber")
                g.mat(f"wwin_lin_{wi}", f"wwin_lin_{wi}_r", "timber")
                parts.extend([f"wwin_gl_{wi}", f"wwin_sh_{wi}", f"wwin_lin_{wi}"])

            # Arched stone voussoirs around West (-X) ground arch doorway
            r_in, r_out = w_arch_w * 0.5 + 0.01, w_arch_w * 0.5 + 0.16
            n_v = 7
            z_sp = z_body + w_arch_rh
            for vi in range(n_v):
                a0 = math.pi * (vi + 0.04) / n_v
                a1 = math.pi * (vi + 0.96) / n_v
                pts_v = [
                    [round(r_in * math.cos(a0), 5), round(r_in * math.sin(a0), 5)],
                    [round(r_out * math.cos(a0), 5), round(r_out * math.sin(a0), 5)],
                    [round(r_out * math.cos(a1), 5), round(r_out * math.sin(a1), 5)],
                    [round(r_in * math.cos(a1), 5), round(r_in * math.sin(a1), 5)],
                ]
                g.n(f"wvous_{vi}_e", "extrude", profile=pts_v, depth=0.07)
                g.xf(f"wvous_{vi}_x", f"wvous_{vi}_e", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[-W2 - BUTT - 0.07, -0.65, z_sp])
                g.mat(f"wvous_{vi}", f"wvous_{vi}_x", "limestone")
                parts.append(f"wvous_{vi}")

            # Chamfered stone corner quoins on rear & upper front corners (clear of stair!)
            add_corner_quoins(g, parts, "quoin_n", W2, L2, z_body + 0.06, 5, 0.54, 0.34, "limestone", faces=(("n", 1),))
            add_corner_quoins(g, parts, "quoin_s", W2, L2, z_body + 1.62, 3, 0.54, 0.34, "limestone", faces=(("s", -1),))

            # 0x8007 Rough-coursed alpine rubble stone seams across front & west walls + loft door rivets!
            for idx, zz in enumerate((z_body + 1.78, z_body + 2.84, z_body + 3.08)):
                g.guide(f"west_crs_{idx}", [-W2 - 0.015, -2.50, zz], [-W2 - 0.015, 2.50, zz])
                prev = "west_wall" if idx == 0 else f"west_wall_d{idx-1}"
                g.seam(f"west_wall_d{idx}", prev, f"west_crs_{idx}", width=0.011, depth=0.005, reach=0.25)
            parts[parts.index("west_wall")] = "west_wall_d2"

            g.guide("front_crs_0", [-2.35, -L2 - 0.015, z_body + 1.62], [-0.15, -L2 - 0.015, z_body + 1.62])
            g.seam("front_wall_d0", "front_wall", "front_crs_0", width=0.011, depth=0.005, reach=0.25)
            g.guide("front_crs_1", [-2.35, -L2 - 0.015, z_body + 3.16], [2.35, -L2 - 0.015, z_body + 3.16])
            g.seam("front_wall_d1", "front_wall_d0", "front_crs_1", width=0.011, depth=0.005, reach=0.25)
            parts[parts.index("front_wall")] = "front_wall_d1"

            for i, zz in enumerate((z_body + land_h + 0.48, z_body + land_h + 1.24)):
                g.guide(f"ld_riv_{i}", [0.55, y_front + 0.035, zz], [1.35, y_front + 0.035, zz])
                prev = "loft_door" if i == 0 else "loft_door_r0"
                g.rivets(f"loft_door_r{i}", prev, f"ld_riv_{i}", pitch=0.12, radius=0.011, height=0.005, reach=0.25, slot="iron")
            parts[parts.index("loft_door")] = "loft_door_r1"

    # 2. Pitched Stone-Slab Gable Roof + Ridge + Snow-Guard Log
    eave_oh = 0.24 if gen == 0 else 0.44
    gable_oh = 0.24 if gen == 0 else 0.42
    rt = 0.21
    make_roof_slab(g, "roof_w_r", -1.0, -L2 - gable_oh, L2 + gable_oh, W2, z_eave, gable_rise, eave_oh, rt)
    make_roof_slab(g, "roof_e_r", 1.0, -L2 - gable_oh, L2 + gable_oh, W2, z_eave, gable_rise, eave_oh, rt)
    g.mat("roof_w", "roof_w_r", "slate")
    g.mat("roof_e", "roof_e_r", "slate")
    g.box("ridge_r", [0.15, L + 2 * gable_oh, 0.10], [0, 0, z_eave + gable_rise + rt + BUTT + 0.05])
    g.mat("ridge", "ridge_r", "slate")
    parts.extend(["roof_w", "roof_e", "ridge"])

    if gen >= 1:
        # Exposed purlin ends under front & rear gable eaves
        for side, sx in (("w", -1.0), ("e", 1.0)):
            px = sx * 1.65
            pz = z_eave + gable_rise * (1.0 - 1.65 / W2) - 0.11 - BUTT
            for end, sy in (("f", -1.0), ("r", 1.0)):
                g.box(f"purl_{side}_{end}_r", [0.14, gable_oh - 0.04, 0.16], [px, sy * (L2 + BUTT + (gable_oh - 0.04) * 0.5), pz])
                g.mat(f"purl_{side}_{end}", f"purl_{side}_{end}_r", "timber")
                parts.append(f"purl_{side}_{end}")

    if gen >= 2:
        # Timber snow-guard log with sloped saddle brackets on West (-X) roof slope (matches crops/granary.jpg!)
        sg_x = 2.15
        z_rt_in = z_eave + gable_rise + rt - gable_rise * ((sg_x - 0.05) / W2) + BUTT
        z_rt_out = z_eave + gable_rise + rt - gable_rise * ((sg_x + 0.05) / W2) + BUTT
        z_br_top = z_eave + gable_rise + rt - gable_rise * (sg_x / W2) + 0.14
        for bi, by in enumerate((-2.4, -0.8, 0.8, 2.4)):
            xa, xb = -(sg_x + 0.05), -(sg_x - 0.05)
            bvs = [
                [xa, by - 0.05, z_br_top], [xb, by - 0.05, z_br_top], [xb, by + 0.05, z_br_top], [xa, by + 0.05, z_br_top],
                [xa, by - 0.05, z_rt_out], [xb, by - 0.05, z_rt_in], [xb, by + 0.05, z_rt_in], [xa, by + 0.05, z_rt_out],
            ]
            bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
            g.n(f"sg_br_{bi}_r", "surface", vertices=bvs, faces=bfs)
            g.mat(f"sg_br_{bi}", f"sg_br_{bi}_r", "iron")
            parts.append(f"sg_br_{bi}")
        g.n("sg_log_c", "cylinder", radius=0.068, depth=L + 0.48, sides=10, cap="quad")
        g.xf("sg_log_x", "sg_log_c", r=[math.pi * 0.5, 0, 0], t=[-sg_x, 0, z_br_top + BUTT + 0.068 * math.cos(math.pi / 10.0)])
        g.mat("sg_log", "sg_log_x", "timber")
        parts.append("sg_log")

    if gen >= 3:
        # GEN 3: External stone stair & landing timber railing balusters + loft door strap hinges + roof chimney stack!
        rail_y = st_y_back - st_depth + 0.07
        # Stairway balusters seated cleanly atop treads 0, 2, 4, 6
        n_steps = 8
        x_st0, x_st1 = -2.40, 0.08
        tw_step = (x_st1 - x_st0) / n_steps
        for si in (0, 2, 4, 6):
            sh = (si + 1) * (land_h / n_steps)
            sx = x_st0 + (si + 0.5) * tw_step
            g.box(f"st_bal_{si}_r", [0.07, 0.07, 0.86], [sx, rail_y, sh + BUTT + 0.43])
            g.mat(f"st_bal_{si}", f"st_bal_{si}_r", "timber")
            parts.append(f"st_bal_{si}")
        # Landing deck railing posts + horizontal top rail
        z_ld_top = land_h + BUTT + 0.13 + BUTT
        for pi, px in enumerate((0.20, 1.08, 1.98)):
            g.box(f"ld_post_{pi}_r", [0.08, 0.08, 0.86], [px, rail_y, z_ld_top + 0.43])
            g.mat(f"ld_post_{pi}", f"ld_post_{pi}_r", "timber")
            parts.append(f"ld_post_{pi}")
        g.box("ld_rail_r", [1.92, 0.09, 0.07], [1.09, rail_y, z_ld_top + 0.86 + BUTT + 0.035])
        g.mat("ld_rail", "ld_rail_r", "timber")
        parts.append("ld_rail")

        # Stone roof chimney stack on rear East (+X) roof slope (matches sky_view.png!)
        ch_x0, ch_x1 = 0.85, 1.45
        ch_y0, ch_y1 = 1.40, 2.00
        zb0 = z_eave + gable_rise + rt - gable_rise * (ch_x0 / W2) + BUTT
        zb1 = z_eave + gable_rise + rt - gable_rise * (ch_x1 / W2) + BUTT
        ch_zt = z_eave + gable_rise + rt + 0.55
        ch_vs = [
            [ch_x0, ch_y0, ch_zt], [ch_x1, ch_y0, ch_zt], [ch_x1, ch_y1, ch_zt], [ch_x0, ch_y1, ch_zt],
            [ch_x0, ch_y0, zb0], [ch_x1, ch_y0, zb1], [ch_x1, ch_y1, zb1], [ch_x0, ch_y1, zb0],
        ]
        ch_fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        g.n("gr_chim_r", "surface", vertices=ch_vs, faces=ch_fs)
        g.mat("gr_chim", "gr_chim_r", "limestone")
        g.box("gr_chim_cap_r", [0.72, 0.72, 0.08], [0.5 * (ch_x0 + ch_x1), 0.5 * (ch_y0 + ch_y1), ch_zt + BUTT + 0.04])
        g.mat("gr_chim_cap", "gr_chim_cap_r", "slate")
        parts.extend(["gr_chim", "gr_chim_cap"])

    if gen >= 4:
        # GEN 4: Projecting timber sack-hoist cantilever beam + forged iron clevis + turned Chaikin SDS (limit=1) open-bore iron pulley
        z_hb = z_eave + 1.24
        hb_len = 0.96
        g.box("hoist_beam_r", [0.16, hb_len, 0.16], [0.0, -L2 - BUTT - hb_len * 0.5, z_hb])
        g.chamfer("hoist_beam_c", "hoist_beam_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
        g.mat("hoist_beam", "hoist_beam_c", "timber")
        parts.append("hoist_beam")

        y_pul = -L2 - 0.80
        z_cl_top = z_hb - 0.08 - BUTT
        g.box("clevis_top_r", [0.11, 0.06, 0.022], [0.0, y_pul, z_cl_top - 0.011])
        g.mat("clevis_top", "clevis_top_r", "iron")
        parts.append("clevis_top")
        z_axle = z_cl_top - 0.022 - BUTT - 0.15
        for side, sx in (("l", -1.0), ("r", 1.0)):
            g.box(f"clevis_arm_{side}_r", [0.018, 0.048, 0.19], [sx * 0.046, y_pul, z_cl_top - 0.022 - BUTT - 0.095])
            g.mat(f"clevis_arm_{side}", f"clevis_arm_{side}_r", "iron")
            parts.append(f"clevis_arm_{side}")
        # Iron axle pin spanning between clevis arms
        g.n("pulley_axle_c", "cylinder", radius=0.025, depth=0.074 - 2 * BUTT, sides=12, cap="quad")
        g.xf("pulley_axle_x", "pulley_axle_c", r=[0, math.pi * 0.5, 0], t=[0.0, y_pul, z_axle])
        g.mat("pulley_axle", "pulley_axle_x", "iron")
        parts.append("pulley_axle")
        # Turned Chaikin SDS (limit=1) open-bore grooved iron pulley wheel
        p_prof = [
            [0.023, -0.026], [0.112, -0.026], [0.112, -0.016], [0.088, 0.0],
            [0.112, 0.016], [0.112, 0.026], [0.023, 0.026],
        ]
        g.annulus("pulley_cage", p_prof, sides=16)
        g.subdivide("pulley_sds", "pulley_cage", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1)
        g.xf("pulley_xf", "pulley_sds", r=[0, math.pi * 0.5, 0], t=[0.0, y_pul, z_axle])
        g.mat("hoist_pulley", "pulley_xf", "iron")
        parts.append("hoist_pulley")

        # 6 X-shaped forged-iron wall tie-anchors (Maueranker) on West & East stone walls
        a, b = 0.12, 0.024
        x_poly = [
            [-b, 0.0], [-a, a - b], [-a + b, a], [0.0, b],
            [a - b, a], [a, a - b], [b, 0.0],
            [a, -a + b], [a - b, -a], [0.0, -b],
            [-a + b, -a], [-a, -a + b],
        ]
        for ai, ay in enumerate((-2.55, 0.30, 2.55)):
            g.n(f"gr_tie_w_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"gr_tie_w_{ai}_x", f"gr_tie_w_{ai}_e", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[-W2 - BUTT - 0.022, ay, z_body + 1.62])
            g.mat(f"gr_tie_w_{ai}", f"gr_tie_w_{ai}_x", "iron")
            parts.append(f"gr_tie_w_{ai}")
        for ai, ay in enumerate((-2.45, 0.05, 2.55)):
            g.n(f"gr_tie_e_{ai}_e", "extrude", profile=x_poly, depth=0.022)
            g.xf(f"gr_tie_e_{ai}_x", f"gr_tie_e_{ai}_e", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[W2 + BUTT, ay, z_body + 1.55])
            g.mat(f"gr_tie_e_{ai}", f"gr_tie_e_{ai}_x", "iron")
            parts.append(f"gr_tie_e_{ai}")

        # Twin limestone corner bumper bollards (Abweissteine) seated cleanly at z=0 against plinth corners
        bol_prof = [[0.0, 0.0], [0.145, 0.0], [0.135, 0.36], [0.105, 0.52], [0.06, 0.58], [0.0, 0.59]]
        for side, sx in (("w", -1.0), ("e", 1.0)):
            g.n(f"bollard_{side}_r", "revolve", profile=bol_prof, sides=14)
            g.xf(f"bollard_{side}_x", f"bollard_{side}_r", t=[sx * (W2 + 0.17 + BUTT + 0.145), -L2 + 0.22, 0.0])
            g.mat(f"bollard_{side}", f"bollard_{side}_x", "limestone")
            parts.append(f"bollard_{side}")

        # 0x8007 Coursed slate roof shingles across both roof slopes
        ang_gr = math.atan2(gable_rise, 2.70)
        slope_gr = math.hypot(2.70 + eave_oh, gable_rise * (1.0 + eave_oh / 2.70))
        cx_gr = (W2 + eave_oh) * 0.5
        cz_gr = z_eave + gable_rise * 0.5 - (gable_rise * eave_oh / (2.0 * W2)) + rt + 0.012
        for nm_s, sx in (("roof_w", -1.0), ("roof_e", 1.0)):
            g.courses(f"gr_{nm_s}_crs", at=[sx * cx_gr, 0.0, cz_gr], r=[0, sx * ang_gr, 0], size=[slope_gr - 0.30, L + 2 * gable_oh - 0.30], course=0.26, block=0.38)
            g.seam(f"gr_{nm_s}_det", nm_s, f"gr_{nm_s}_crs", width=0.008, depth=0.004, reach=0.25)
            parts[parts.index(nm_s)] = f"gr_{nm_s}_det"

        # --- V6 PHYSICAL MASONRY, STONEWORK & WOODWORK CRAFT ---
        # 1. 9 radial dressed limestone arch voussoirs framing the vaulted external stone staircase arch
        lv_rin, lv_rout = 0.52 + 0.01, 0.52 + 0.16
        n_lv = 9
        z_lv_sp = 0.62
        y_lv_face = st_y_back - st_depth - BUTT
        for vi in range(n_lv):
            a0 = math.pi * (vi + 0.04) / n_lv
            a1 = math.pi * (vi + 0.96) / n_lv
            pts_lv = [
                [round(lv_rin * math.cos(a0), 5), round(lv_rin * math.sin(a0), 5)],
                [round(lv_rout * math.cos(a0), 5), round(lv_rout * math.sin(a0), 5)],
                [round(lv_rout * math.cos(a1), 5), round(lv_rout * math.sin(a1), 5)],
                [round(lv_rin * math.cos(a1), 5), round(lv_rin * math.sin(a1), 5)],
            ]
            g.n(f"lvous_{vi}_e", "extrude", profile=pts_lv, depth=0.055)
            g.xf(f"lvous_{vi}_x", f"lvous_{vi}_e", r=[math.pi * 0.5, 0, 0], t=[1.05, y_lv_face, z_lv_sp])
            g.mat(f"lvous_{vi}", f"lvous_{vi}_x", "limestone")
            parts.append(f"lvous_{vi}")

        # 2. Chamfered overhanging granite tread nosings & stair landing coping slabs
        n_steps = 8
        x_st0, x_st1 = -2.40, 0.08
        tw_step = (x_st1 - x_st0) / n_steps
        for si in range(n_steps):
            sh = (si + 1) * (land_h / n_steps)
            sx = x_st0 + (si + 0.5) * tw_step
            # Front (-Y) overhanging granite nosing lip
            g.box(f"st_nos_f_{si}_r", [tw_step - 2 * BUTT, 0.045, 0.048], [sx, st_y_back - st_depth - BUTT - 0.0225, sh - 0.024])
            g.chamfer(f"st_nos_f_{si}_c", f"st_nos_f_{si}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"st_nos_f_{si}", f"st_nos_f_{si}_c", "limestone")
            parts.append(f"st_nos_f_{si}")
            # Left (-X) riser nosing lip
            g.box(f"st_nos_l_{si}_r", [0.032, st_depth - 2 * BUTT, 0.048], [sx - tw_step * 0.5 - BUTT - 0.016, st_y_mid, sh - 0.024])
            g.chamfer(f"st_nos_l_{si}_c", f"st_nos_l_{si}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"st_nos_l_{si}", f"st_nos_l_{si}_c", "limestone")
            parts.append(f"st_nos_l_{si}")

        # Segmented chamfered granite landing coping slabs along front (-Y) of stone vault under timber deck
        for ci in range(3):
            cw = 0.65
            cx_c = 0.42 + ci * 0.665
            g.box(f"land_cop_{ci}_r", [cw, 0.055, 0.085], [cx_c, st_y_back - st_depth - BUTT - 0.0275, land_h - 0.0425])
            g.chamfer(f"land_cop_{ci}_c", f"land_cop_{ci}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"land_cop_{ci}", f"land_cop_{ci}_c", "limestone")
            parts.append(f"land_cop_{ci}")

        # 3. Full-height alternating dressed corner quoins wrapping onto West (-X) & East (+X) faces at all 4 corners
        for side, sx in (("w", -1.0), ("e", 1.0)):
            for end, sy in (("s", -1.0), ("n", 1.0)):
                for qi in range(6):
                    qlen = 0.26 if qi % 2 == 0 else 0.38
                    qy = sy * (L2 - qlen * 0.5 - 0.02)
                    qx = sx * (W2 + BUTT + 0.024)
                    qz = z_body + 0.06 + 0.17 + qi * 0.54
                    nm = f"quoin_{side}_{end}_{qi}"
                    g.box(f"{nm}_r", [0.048, qlen, 0.34], [qx, qy, qz])
                    g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(nm, f"{nm}_c", "limestone")
                    parts.append(nm)

        # 4. Dressed stone window sills, jambs & proud head lintels on all windows
        # Front upper window (x=-1.25, z=z_body+1.80, w=0.80, h=0.78)
        g.box("fwin_sill_r", [0.98, 0.095, 0.085], [-1.25, -L2 - BUTT - 0.0475, z_body + 1.80 - 0.0425 - BUTT])
        g.chamfer("fwin_sill_c", "fwin_sill_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
        g.mat("fwin_sill", "fwin_sill_c", "limestone")
        parts.append("fwin_sill")
        for jside, jsx in (("l", -1.0), ("r", 1.0)):
            nm = f"fwin_jamb_{jside}"
            g.box(f"{nm}_r", [0.095, 0.048, 0.78], [-1.25 + jsx * (0.40 + 0.0475 + BUTT), -L2 - BUTT - 0.024, z_body + 1.80 + 0.39])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

        # West upper windows (y in (w_u0_y, 1.35), z=z_body+w_u_z, w=0.76, h=0.76)
        # Note: keep sill & south/north jambs clear of wvous arch (y in [-1.39, 0.09], z up to 2.38)
        for wi, wy in enumerate((w_u0_y, 1.35)):
            sill_y0 = wy - 0.47
            sill_y1 = -1.40 if wi == 0 else wy + 0.47
            g.box(f"wwin_sill_{wi}_r", [0.095, sill_y1 - sill_y0, 0.085], [-W2 - BUTT - 0.0475, 0.5 * (sill_y0 + sill_y1), z_body + w_u_z - 0.0425 - BUTT])
            g.chamfer(f"wwin_sill_{wi}_c", f"wwin_sill_{wi}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"wwin_sill_{wi}", f"wwin_sill_{wi}_c", "limestone")
            parts.append(f"wwin_sill_{wi}")
            for jside, jsy in (("s", -1.0), ("n", 1.0)):
                nm = f"wwin_jamb_{wi}_{jside}"
                jb_z0 = (z_body + w_u_z + 0.14) if (wi == 0 and jside == "n") else (z_body + w_u_z)
                jb_h = (z_body + w_u_z + 0.76) - jb_z0
                g.box(f"{nm}_r", [0.048, 0.095, jb_h], [-W2 - BUTT - 0.024, wy + jsy * (0.38 + 0.0475 + BUTT), jb_z0 + jb_h * 0.5])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)

        # East upper windows (y in (-1.20, 1.35), z=z_body+1.88, w=0.76, h=0.76)
        for wi, wy in enumerate((-1.20, 1.35)):
            g.box(f"ewin_sill_{wi}_r", [0.095, 0.94, 0.085], [W2 + BUTT + 0.0475, wy, z_body + 1.88 - 0.0425 - BUTT])
            g.chamfer(f"ewin_sill_{wi}_c", f"ewin_sill_{wi}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"ewin_sill_{wi}", f"ewin_sill_{wi}_c", "limestone")
            g.box(f"ewin_lint_{wi}_r", [0.09, 0.98, 0.105], [W2 + BUTT + 0.045, wy, z_body + 1.88 + 0.76 + 0.0525 + BUTT])
            g.chamfer(f"ewin_lint_{wi}_c", f"ewin_lint_{wi}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"ewin_lint_{wi}", f"ewin_lint_{wi}_c", "limestone")
            parts.extend([f"ewin_sill_{wi}", f"ewin_lint_{wi}"])
            for jside, jsy in (("s", -1.0), ("n", 1.0)):
                nm = f"ewin_jamb_{wi}_{jside}"
                g.box(f"{nm}_r", [0.048, 0.095, 0.76], [W2 + BUTT + 0.024, wy + jsy * (0.38 + 0.0475 + BUTT), z_body + 1.88 + 0.38])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)

        # Rear upper windows (x in (-1.15, 1.15), z=z_body+1.78, w=0.76, h=0.76)
        for wi, wx in enumerate((-1.15, 1.15)):
            g.box(f"rwin_sill_{wi}_r", [0.94, 0.095, 0.085], [wx, L2 + BUTT + 0.0475, z_body + 1.78 - 0.0425 - BUTT])
            g.chamfer(f"rwin_sill_{wi}_c", f"rwin_sill_{wi}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"rwin_sill_{wi}", f"rwin_sill_{wi}_c", "limestone")
            g.box(f"rwin_lint_{wi}_r", [0.98, 0.09, 0.105], [wx, L2 + BUTT + 0.045, z_body + 1.78 + 0.76 + 0.0525 + BUTT])
            g.chamfer(f"rwin_lint_{wi}_c", f"rwin_lint_{wi}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"rwin_lint_{wi}", f"rwin_lint_{wi}_c", "limestone")
            parts.extend([f"rwin_sill_{wi}", f"rwin_lint_{wi}"])
            for jside, jsx in (("l", -1.0), ("r", 1.0)):
                nm = f"rwin_jamb_{wi}_{jside}"
                g.box(f"{nm}_r", [0.095, 0.048, 0.76], [wx + jsx * (0.38 + 0.0475 + BUTT), L2 + BUTT + 0.024, z_body + 1.78 + 0.38])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)

        # 5. Chamfered stone plinth water-table ledge (West split around open portal, East & Rear continuous)
        z_wt = plinth_h + BUTT + 0.028
        for seg_i, (ya, yb) in enumerate(((-3.36, -1.26), (-0.04, 3.36))):
            g.box(f"wt_w_{seg_i}_r", [0.13, yb - ya, 0.056], [-W2 - BUTT - 0.065, 0.5 * (ya + yb), z_wt])
            g.chamfer(f"wt_w_{seg_i}_c", f"wt_w_{seg_i}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"wt_w_{seg_i}", f"wt_w_{seg_i}_c", "limestone")
            parts.append(f"wt_w_{seg_i}")
        g.box("wt_e_r", [0.13, L - 0.08, 0.056], [W2 + BUTT + 0.065, 0.0, z_wt])
        g.chamfer("wt_e_c", "wt_e_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
        g.mat("wt_e", "wt_e_c", "limestone")
        g.box("wt_n_r", [W - 0.08, 0.13, 0.056], [0.0, L2 + BUTT + 0.065, z_wt])
        g.chamfer("wt_n_c", "wt_n_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
        g.mat("wt_n", "wt_n_c", "limestone")
        parts.extend(["wt_e", "wt_n"])

        # 6. Chamfered timber bargeboards framing both gables
        t_bb, h_bb = 0.039, 0.15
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
                nm = f"gr_barge_{end}_{side}"
                g.n(f"{nm}_r", "surface", vertices=bvs, faces=bfs)
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 7. Exposed eave rafter tails under both West & East eaves
        for ri, ry in enumerate((-3.0, -2.25, -1.50, -0.75, 0.0, 0.75, 1.50, 2.25, 3.0)):
            for side, sx in (("w", -1.0), ("e", 1.0)):
                x0 = sx * (W2 + BUTT)
                x1 = sx * (W2 + eave_oh - 0.06)
                z0_t = z_eave - BUTT
                z1_t = z_eave - gable_rise * ((eave_oh - 0.06) / W2) - BUTT
                rh = 0.095
                rw2 = 0.042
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
                nm = f"gr_raf_{side}_{ri}"
                g.n(f"{nm}_r", "surface", vertices=rvs, faces=rfs)
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # 8. Carved diagonal verge brackets supporting all 4 protruding gable purlins
        for end, sy in (("f", -1.0), ("r", 1.0)):
            for side, sx in (("w", -1.0), ("e", 1.0)):
                px = sx * 1.65
                pz_bot = z_eave + gable_rise * (1.0 - 1.65 / W2) - 0.11 - 0.08 - 2 * BUTT
                y_w = sy * (L2 + BUTT)
                y_out = sy * (L2 + 0.34)
                bw_b, th_b = 0.055, 0.095
                if sy < 0:
                    bvs = [
                        [px - bw_b, y_w, pz_bot - 0.34], [px - bw_b, y_out + th_b, pz_bot], [px - bw_b, y_out, pz_bot], [px - bw_b, y_w, pz_bot - 0.34 - th_b],
                        [px + bw_b, y_w, pz_bot - 0.34], [px + bw_b, y_out + th_b, pz_bot], [px + bw_b, y_out, pz_bot], [px + bw_b, y_w, pz_bot - 0.34 - th_b],
                    ]
                else:
                    bvs = [
                        [px - bw_b, y_out - th_b, pz_bot], [px - bw_b, y_w, pz_bot - 0.34], [px - bw_b, y_w, pz_bot - 0.34 - th_b], [px - bw_b, y_out, pz_bot],
                        [px + bw_b, y_out - th_b, pz_bot], [px + bw_b, y_w, pz_bot - 0.34], [px + bw_b, y_w, pz_bot - 0.34 - th_b], [px + bw_b, y_out, pz_bot],
                    ]
                bfs = [[3, 2, 1, 0], [4, 5, 6, 7], [1, 5, 4, 0], [2, 6, 5, 1], [3, 7, 6, 2], [0, 4, 7, 3]]
                nm = f"gr_vbr_{end}_{side}"
                g.n(f"{nm}_r", "surface", vertices=bvs, faces=bfs)
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 9. Overlapping stepped stone ridge-cap tiles along the ridge
        z_rcap = z_eave + gable_rise + rt + BUTT + 0.10 + BUTT + 0.022
        for ti in range(15):
            ty = -3.36 + ti * 0.48
            nm = f"gr_rcap_{ti}"
            g.box(f"{nm}_r", [0.20, 0.44, 0.044], [0.0, ty, z_rcap])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "slate")
            parts.append(nm)

        # 10. Panelled Z-braced timber battens + forged iron strap hinges on the upper loft door
        z_ld0 = z_body + land_h + 0.14 + BUTT
        y_ld_face = y_front + 0.04 - BUTT
        for bi, bz in enumerate((z_ld0 + 0.22, z_ld0 + 1.28)):
            g.box(f"ld_bat_{bi}_r", [0.92, 0.024, 0.10], [0.95, y_ld_face - 0.012, bz])
            g.mat(f"ld_bat_{bi}", f"ld_bat_{bi}_r", "timber")
            parts.append(f"ld_bat_{bi}")
        # Diagonal Z-brace between top & bottom battens
        z_zb0 = z_ld0 + 0.27 + BUTT
        z_zb1 = z_ld0 + 1.23 - BUTT
        x_zb0, x_zb1 = 0.95 - 0.42, 0.95 + 0.42
        y_z0, y_z1 = y_ld_face - 0.022, y_ld_face
        zvs = [
            [x_zb0, y_z0, z_zb0], [x_zb0 + 0.09, y_z0, z_zb0], [x_zb1, y_z0, z_zb1], [x_zb1 - 0.09, y_z0, z_zb1],
            [x_zb0, y_z1, z_zb0], [x_zb0 + 0.09, y_z1, z_zb0], [x_zb1, y_z1, z_zb1], [x_zb1 - 0.09, y_z1, z_zb1],
        ]
        zfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        g.n("ld_zbrace_r", "surface", vertices=zvs, faces=zfs)
        g.mat("ld_zbrace", "ld_zbrace_r", "timber")
        parts.append("ld_zbrace")
        # Forged iron strap hinges
        for hi, hz in enumerate((z_ld0 + 0.22, z_ld0 + 1.28)):
            g.box(f"ld_hinge_{hi}_r", [0.76, 0.014, 0.044], [0.87, y_ld_face - 0.024 - BUTT - 0.007, hz])
            g.mat(f"ld_hinge_{hi}", f"ld_hinge_{hi}_r", "iron")
            parts.append(f"ld_hinge_{hi}")

    g.join("granary", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("village-granary", controls, g, "granary", ports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=3, choices=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    out_dir = OUT_ROOT / f"gen{args.gen}"
    kit = Kit(out_dir, "recipes/village/granary", "village-granary")
    build_granary(kit, args.gen)
    kit.close()
    print(f"Built village-granary Gen {args.gen} -> {out_dir}")


if __name__ == "__main__":
    main()

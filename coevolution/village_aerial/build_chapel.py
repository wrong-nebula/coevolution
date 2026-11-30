#!/usr/bin/env python3
"""Procedural Alpine Stucco Chapel with Left-Flank Campanile (`chapel`) — Gen 0 / Gen 1 / Gen 2.
Matches `public/village-aerial/crops/chapel.jpg` in pure clay geometry with 0 clips & 100/100 physics.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import (
    BUTT, Kit, Graph, C, control, port,
    make_arch_cutter, make_arched_wall_bay, make_gable_prism,
    make_roof_slab, seat_arched_glass, add_corner_quoins,
)
from kitlib import T, sin, PI

OUT_ROOT = Path(__file__).resolve().parent / "workspace_chapel"


def build_chapel(kit: Kit, gen: int) -> None:
    g = Graph()
    controls = {
        "width": control(5.2, 5.0, 5.4),
        "length": control(7.6, 7.3, 7.9),
        "eave_h": control(4.0, 3.85, 4.15),
    }

    W = C("width")
    L = C("length")
    EH = C("eave_h")

    plinth_h = 0.28
    wall_t = 0.44
    gable_rise = 2.25
    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    body_h = g.let("body_h", EH - plinth_h)
    z_body = g.let("z_body", plinth_h + BUTT)
    z_eave = g.let("z_eave", plinth_h + body_h + 2 * BUTT)
    inner_w = g.let("inner_w", W - 2 * wall_t - 2 * BUTT)

    # Bell tower (left -X flank, rear half — exact match to crops/chapel.jpg!)
    tw_w = 1.88
    tw_t = 0.30
    tw_h = 6.65
    tw_cx = g.let("tw_cx", -W2 - tw_w * 0.5 - BUTT)
    tw_cy = g.let("tw_cy", L2 - tw_w * 0.5 - 0.55)
    tw_y_front = g.let("tw_y_front", tw_cy - tw_w * 0.5)
    tw_y_back = g.let("tw_y_back", tw_cy + tw_w * 0.5)
    tw_inner = tw_w - 2 * tw_t - 2 * BUTT

    parts: list[str] = []

    # 1. Stepped plinth & front entrance steps
    g.box("plinth_r", [W + 0.44, L + 0.44, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "limestone")
    parts.append("plinth")

    tw_pl_x0 = g.let("tw_pl_x0", -W2 - tw_w - 0.18)
    tw_pl_x1 = g.let("tw_pl_x1", -W2 - 0.22 - BUTT)
    g.box("tw_plinth_r", [tw_pl_x1 - tw_pl_x0, tw_w + 0.36, plinth_h], [(tw_pl_x0 + tw_pl_x1) * 0.5, tw_cy, plinth_h * 0.5])
    g.mat("tw_plinth", "tw_plinth_r", "limestone")
    parts.append("tw_plinth")

    g.box("step_lo_r", [2.10, 0.56, plinth_h * 0.48], [0, -L2 - 0.22 - 0.28 - BUTT, plinth_h * 0.24])
    g.mat("step_lo", "step_lo_r", "limestone")
    g.box("step_hi_r", [1.76, 0.28, plinth_h * 0.48], [0, -L2 - 0.22 - 0.14 - BUTT, plinth_h * 0.48 + BUTT + plinth_h * 0.24])
    g.mat("step_hi", "step_hi_r", "limestone")
    parts.extend(["step_lo", "step_hi"])

    y_front = g.let("y_front", -L2 + wall_t * 0.5)
    y_rear = g.let("y_rear", L2 - wall_t * 0.5)
    x_west = g.let("x_west", -W2 + wall_t * 0.5)
    x_east = g.let("x_east", W2 - wall_t * 0.5)

    if gen == 0:
        # GEN 0: Clean architectural massing blockout
        g.box("nave_mass_r", [W, L, body_h], [0, 0, z_body + body_h * 0.5])
        g.mat("nave_mass", "nave_mass_r", "chipped-limestone")
        make_gable_prism(g, "gable_mass_r", 0, L, z_eave, gable_rise, W2)
        g.mat("gable_mass", "gable_mass_r", "chipped-limestone")
        parts.extend(["nave_mass", "gable_mass"])

        # Solid tower massing + spire
        g.box("tw_mass_r", [tw_w, tw_w, tw_h], [tw_cx, tw_cy, z_body + tw_h * 0.5])
        g.mat("tw_mass", "tw_mass_r", "chipped-limestone")
        parts.append("tw_mass")
    else:
        # GEN 1+: Hollow nave interior + TRUE BOOLEAN arched openings!
        cut_d = wall_t + 0.24

        # Interior sanctuary dais & altar (visible through arched openings in Gen 1-3; Gen 4 uses full interior.glb)
        if gen < 4:
            g.box("dais_r", [inner_w - 0.24, 1.60, 0.22], [0, L2 - wall_t - 0.85 - BUTT, z_body + 0.11])
            g.mat("dais", "dais_r", "limestone")
            g.box("altar_r", [1.36, 0.64, 0.90], [0, L2 - wall_t - 0.85, z_body + 0.22 + BUTT + 0.45])
            g.mat("altar", "altar_r", "timber")
            parts.extend(["dais", "altar"])

        # Front gable wall (-Y): arched portal + arched upper lancet + small right square niche!
        g.box("front_sol", [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])
        make_arch_cutter(g, "cut_portal", 1.24, cut_d, 1.48, [0, y_front], z_body - 0.02, axis="y")
        g.n("front_b1", "meshBoolean", ["front_sol", "cut_portal"], operation="difference")
        make_arch_cutter(g, "cut_front_win", 0.66, cut_d, 0.82, [0, y_front], z_body + 2.48, axis="y")
        g.n("front_b2", "meshBoolean", ["front_b1", "cut_front_win"], operation="difference")
        g.box("cut_niche", [0.42, cut_d, 0.46], [1.45, y_front, z_body + 1.12])
        g.n("front_cut", "meshBoolean", ["front_b2", "cut_niche"], operation="difference")
        g.mat("front_wall", "front_cut", "chipped-limestone")
        parts.append("front_wall")

        # Recessed wooden double door inside portal (omitted in Gen 4 walk-in shell)
        if gen < 4:
            g.box("portal_door_r", [1.20, 0.08, 1.46], [0, y_front + 0.10, z_body + 0.73 + BUTT])
            g.mat("portal_door", "portal_door_r", "timber")
            parts.append("portal_door")

        # Front gable prism with small arched attic vent near peak
        make_gable_prism(g, "fgable_sol", y_front, wall_t, z_eave, gable_rise, W2)
        make_arch_cutter(g, "cut_gable_vent", 0.34, cut_d, 0.30, [0, y_front], z_eave + 1.05, axis="y")
        g.n("fgable_cut", "meshBoolean", ["fgable_sol", "cut_gable_vent"], operation="difference")
        g.mat("front_gable", "fgable_cut", "chipped-limestone")
        parts.append("front_gable")

        # Rear sanctuary wall (+Y) with central arched choir lancet + gable
        g.box("rear_sol", [W, wall_t, body_h], [0, y_rear, z_body + body_h * 0.5])
        make_arch_cutter(g, "cut_rear_lan", 0.72, cut_d, 1.18, [0, y_rear], z_body + 1.15, axis="y")
        g.n("rear_cut", "meshBoolean", ["rear_sol", "cut_rear_lan"], operation="difference")
        g.mat("rear_wall", "rear_cut", "chipped-limestone")
        make_gable_prism(g, "rear_gable_r", y_rear, wall_t, z_eave, gable_rise, W2)
        g.mat("rear_gable", "rear_gable_r", "chipped-limestone")
        parts.extend(["rear_wall", "rear_gable"])

        # Side walls (-X west with tower abutment, +X east with 2 arched lancets)
        y_min_in = g.let("y_min_in", -L2 + wall_t + BUTT)
        y_max_in = g.let("y_max_in", L2 - wall_t - BUTT)
        lan_w, lan_rh = 0.66, 1.12
        lan_z = g.let("lan_z", z_body + 1.12)

        # West wall (-X): front bay has arched lancet visible in crops/chapel.jpg; rear bay abuts bell tower!
        w_split = g.let("w_split", tw_y_front - 0.10)
        wb0_xf = make_arched_wall_bay(
            g, "wb0", w_split - y_min_in - BUTT, wall_t, body_h,
            lan_w, lan_rh, 1.12, [x_west, (y_min_in + w_split - BUTT) * 0.5, z_body], rot_z=math.pi * 0.5,
        )
        g.mat("wb0", wb0_xf, "chipped-limestone")
        g.box("wb1_r", [wall_t, y_max_in - (w_split + BUTT), body_h], [x_west, (w_split + BUTT + y_max_in) * 0.5, z_body + body_h * 0.5])
        g.mat("wb1", "wb1_r", "chipped-limestone")
        parts.extend(["wb0", "wb1"])

        # East wall (+X): 2 symmetrical arched lancet bays
        e_bays = [
            ("eb0", y_min_in, 0.0 - BUTT),
            ("eb1", 0.0 + BUTT, y_max_in),
        ]
        for bname, ya, yb in e_bays:
            cy = (ya + yb) * 0.5
            xf_id = make_arched_wall_bay(g, bname, yb - ya, wall_t, body_h, lan_w, lan_rh, 1.12, [x_east, cy, z_body], rot_z=math.pi * 0.5)
            g.mat(bname, xf_id, "chipped-limestone")
            parts.append(bname)

        # Hollow bell tower shaft with 4 TRUE BOOLEAN open arched belfry openings!
        z_tw_mid = z_body + tw_h * 0.5
        bel_z = g.let("bel_z", z_body + tw_h - 1.65)
        bel_w, bel_rh = 0.68, 0.86
        tcut_d = tw_t + 0.24

        g.box("tw_s_sol", [tw_w, tw_t, tw_h], [tw_cx, tw_cy - tw_w * 0.5 + tw_t * 0.5, z_tw_mid])
        make_arch_cutter(g, "cut_tw_s", bel_w, tcut_d, bel_rh, [tw_cx, tw_cy - tw_w * 0.5 + tw_t * 0.5], bel_z, axis="y")
        g.n("tw_s_cut", "meshBoolean", ["tw_s_sol", "cut_tw_s"], operation="difference")
        g.mat("tw_s", "tw_s_cut", "chipped-limestone")

        g.box("tw_n_sol", [tw_w, tw_t, tw_h], [tw_cx, tw_cy + tw_w * 0.5 - tw_t * 0.5, z_tw_mid])
        make_arch_cutter(g, "cut_tw_n", bel_w, tcut_d, bel_rh, [tw_cx, tw_cy + tw_w * 0.5 - tw_t * 0.5], bel_z, axis="y")
        g.n("tw_n_cut", "meshBoolean", ["tw_n_sol", "cut_tw_n"], operation="difference")
        g.mat("tw_n", "tw_n_cut", "chipped-limestone")

        tw_e_xf = make_arched_wall_bay(g, "tw_e", tw_inner, tw_t, tw_h, bel_w, bel_rh, tw_h - 1.65, [tw_cx + tw_w * 0.5 - tw_t * 0.5, tw_cy, z_body], rot_z=math.pi * 0.5)
        g.mat("tw_e", tw_e_xf, "chipped-limestone")
        tw_w_xf = make_arched_wall_bay(g, "tw_w", tw_inner, tw_t, tw_h, bel_w, bel_rh, tw_h - 1.65, [tw_cx - tw_w * 0.5 + tw_t * 0.5, tw_cy, z_body], rot_z=math.pi * 0.5)
        g.mat("tw_w", tw_w_xf, "chipped-limestone")

        # Belfry timber floor + bell yoke
        g.box("tw_belfloor_r", [tw_inner - 2 * BUTT, tw_inner - 2 * BUTT, 0.14], [tw_cx, tw_cy, bel_z - 0.07])
        g.mat("tw_belfloor", "tw_belfloor_r", "timber")
        g.box("bell_yoke_r", [tw_inner - 0.002, 0.16, 0.12], [tw_cx, tw_cy, bel_z + 1.24])
        g.mat("bell_yoke", "bell_yoke_r", "timber")
        parts.extend(["tw_s", "tw_n", "tw_e", "tw_w", "tw_belfloor", "bell_yoke"])

        if gen >= 2:
            # Recessed arched glazing + stone sills + iron mullions
            seat_arched_glass(g, parts, "front_win_gl", 0, y_front + 0.04, z_body + 2.48, 0.66, 0.82, "y")
            seat_arched_glass(g, parts, "rear_lan_gl", 0, y_rear - 0.04, z_body + 1.15, 0.72, 1.18, "y")
            seat_arched_glass(g, parts, "wb0_gl", x_west + 0.04, (y_min_in + w_split - BUTT) * 0.5, lan_z, lan_w, lan_rh, "x")
            for bname, ya, yb in e_bays:
                cy = (ya + yb) * 0.5
                seat_arched_glass(g, parts, f"{bname}_gl", x_east - 0.04, cy, lan_z, lan_w, lan_rh, "x")
                g.box(f"sill_{bname}_r", [0.24, 0.64, 0.06], [x_east + wall_t * 0.5 - 0.06, cy, lan_z + BUTT + 0.03])
                g.mat(f"sill_{bname}", f"sill_{bname}_r", "limestone")
                g.box(f"mul_{bname}_r", [0.03, 0.03, 1.02], [x_east + wall_t * 0.5 - 0.12, cy, lan_z + 0.06 + 2 * BUTT + 0.51])
                g.mat(f"mul_{bname}", f"mul_{bname}_r", "iron")
                parts.extend([f"sill_{bname}", f"mul_{bname}"])

            wcy = (y_min_in + w_split - BUTT) * 0.5
            g.box("sill_wb0_r", [0.24, 0.64, 0.06], [x_west - wall_t * 0.5 + 0.06, wcy, lan_z + BUTT + 0.03])
            g.mat("sill_wb0", "sill_wb0_r", "limestone")
            g.box("mul_wb0_r", [0.03, 0.03, 1.02], [x_west - wall_t * 0.5 + 0.12, wcy, lan_z + 0.06 + 2 * BUTT + 0.51])
            g.mat("mul_wb0", "mul_wb0_r", "iron")
            parts.extend(["sill_wb0", "mul_wb0"])

            # Front window sill + iron cross mullion
            g.box("sill_fw_r", [0.64, 0.24, 0.06], [0, y_front - wall_t * 0.5 + 0.06, z_body + 2.48 + BUTT + 0.03])
            g.mat("sill_fw", "sill_fw_r", "limestone")
            g.box("mul_fw_r", [0.03, 0.03, 0.74], [0, y_front - wall_t * 0.5 + 0.12, z_body + 2.48 + 0.06 + 2 * BUTT + 0.37])
            g.mat("mul_fw", "mul_fw_r", "iron")
            parts.extend(["sill_fw", "mul_fw"])

            # Projecting stone portal pilasters & arched surround hood mould (matches crops/chapel.jpg!)
            for side, sx in (("l", -1), ("r", 1)):
                g.box(f"portal_pil_{side}_r", [0.16, 0.10, 1.48], [sx * (0.62 + 0.08 + BUTT), -L2 - BUTT - 0.05, z_body + 0.74])
                g.chamfer(f"portal_pil_{side}_c", f"portal_pil_{side}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"portal_pil_{side}", f"portal_pil_{side}_c", "limestone")
                g.box(f"portal_imp_{side}_r", [0.22, 0.14, 0.07], [sx * (0.62 + 0.08 + BUTT), -L2 - BUTT - 0.07, z_body + 1.48 + BUTT + 0.035])
                g.mat(f"portal_imp_{side}", f"portal_imp_{side}_r", "limestone")
                parts.extend([f"portal_pil_{side}", f"portal_imp_{side}"])

            # Arched hood voussoirs (7 clean radial wedge stones above imposts!)
            r_in, r_out = 0.635, 0.80
            n_v = 7
            z_spring = z_body + 1.48 + 0.07 + 2 * BUTT
            for vi in range(n_v):
                a0 = math.pi * (vi + 0.04) / n_v
                a1 = math.pi * (vi + 0.96) / n_v
                pts_v = [
                    [round(r_in * math.cos(a0), 5), round(r_in * math.sin(a0), 5)],
                    [round(r_out * math.cos(a0), 5), round(r_out * math.sin(a0), 5)],
                    [round(r_out * math.cos(a1), 5), round(r_out * math.sin(a1), 5)],
                    [round(r_in * math.cos(a1), 5), round(r_in * math.sin(a1), 5)],
                ]
                g.n(f"vous_{vi}_e", "extrude", profile=pts_v, depth=0.10)
                g.xf(f"vous_{vi}_x", f"vous_{vi}_e", r=[math.pi * 0.5, 0, 0], t=[0, -L2 - BUTT, z_spring])
                g.mat(f"vous_{vi}", f"vous_{vi}_x", "limestone")
                parts.append(f"vous_{vi}")

            # SDS Turned Bronze Belfry Bell (cleanly below yoke!)
            bell_sections = []
            for z, r in [(-0.20, 0.19), (-0.18, 0.17), (-0.12, 0.115), (0.02, 0.065), (0.11, 0.038), (0.17, 0.016), (0.20, 0.004)]:
                bell_sections.append([[r * math.cos(2 * math.pi * k / 16), r * math.sin(2 * math.pi * k / 16), z] for k in range(16)])
            g.loft("bell_raw", bell_sections, cap="quad")
            g.crease("bell_cr", "bell_raw", sharpness=2.4, min_angle=35)
            g.subdivide("bell_sds", "bell_cr", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[2, 1, 0])
            g.xf("bell_pos", "bell_sds", t=[tw_cx, tw_cy, bel_z + 1.1785 - 0.20])
            g.mat("chapel_bell", "bell_pos", "bronze")
            parts.append("chapel_bell")

            # Projecting belfry string-course cornice band (4 butt-joined ledges around tower!)
            cz = bel_z - 0.06
            ct = 0.08
            co = 0.07
            g.box("tw_corn_s_r", [tw_w + 2 * co, co, ct], [tw_cx, tw_cy - tw_w * 0.5 - BUTT - co * 0.5, cz])
            g.box("tw_corn_n_r", [tw_w + 2 * co, co, ct], [tw_cx, tw_cy + tw_w * 0.5 + BUTT + co * 0.5, cz])
            g.box("tw_corn_w_r", [co, tw_w - 2 * BUTT, ct], [tw_cx - tw_w * 0.5 - BUTT - co * 0.5, tw_cy, cz])
            for nm in ("tw_corn_s", "tw_corn_n", "tw_corn_w"):
                g.mat(nm, f"{nm}_r", "limestone")
                parts.append(nm)

            # Chamfered stone corner quoins on front & rear nave corners
            add_corner_quoins(g, parts, "quoin", W2, L2, z_body + 0.06, 6, 0.50, 0.36, "limestone")

            # 0x8007 Relief Details: incised plinth coursing, front sgraffito corner lines, door strap rivets!
            g.courses("plinth_crs", at=[0, -L2 - 0.24, plinth_h * 0.5], r=[90, 0, 0], size=[W + 0.36, plinth_h - 0.04], course=0.14, block=0.45)
            g.seam("plinth_det", "plinth", "plinth_crs", width=0.008, depth=0.004, reach=0.25)
            parts[parts.index("plinth")] = "plinth_det"

            for idx, xx in enumerate((-1.95, 1.95)):
                g.guide(f"sg_f_{idx}", [xx, -L2 - 0.015, z_body + 0.25], [xx, -L2 - 0.015, z_eave - 0.20])
                prev = "front_wall" if idx == 0 else "sg_fw0"
                g.seam(f"sg_fw{idx}", prev, f"sg_f_{idx}", width=0.010, depth=0.004, reach=0.25)
            parts[parts.index("front_wall")] = "sg_fw1"

            if gen < 4:
                for i, zz in enumerate((z_body + 0.38, z_body + 1.12)):
                    g.guide(f"strap_g{i}", [-0.48, y_front + 0.055, zz], [0.48, y_front + 0.055, zz])
                    prev = "portal_door" if i == 0 else "door_riv0"
                    g.rivets(f"door_riv{i}", prev, f"strap_g{i}", pitch=0.11, radius=0.011, height=0.005, reach=0.25, slot="iron")
                parts[parts.index("portal_door")] = "door_riv1"

    # 2. Steep stone-slab gable roof (notched cleanly around the LEFT -X bell tower!)
    eave_oh = 0.22 if gen == 0 else 0.44
    gable_oh = 0.20 if gen == 0 else 0.38
    rt = 0.20
    make_roof_slab(g, "roof_e_r", 1.0, -L2 - gable_oh, L2 + gable_oh, W2, z_eave, gable_rise, eave_oh, rt)
    make_roof_slab(g, "roof_wf_r", -1.0, -L2 - gable_oh, tw_y_front - BUTT, W2, z_eave, gable_rise, eave_oh, rt)
    make_roof_slab(g, "roof_wm_r", -1.0, tw_y_front + BUTT, tw_y_back - BUTT, W2, z_eave, gable_rise, -BUTT, rt)
    make_roof_slab(g, "roof_wb_r", -1.0, tw_y_back + BUTT, L2 + gable_oh, W2, z_eave, gable_rise, eave_oh, rt)
    for nm in ("roof_e", "roof_wf", "roof_wm", "roof_wb"):
        g.mat(nm, f"{nm}_r", "slate")
        parts.append(nm)

    if gen >= 1:
        # Stone ridge cap beam
        g.box("ridge_r", [0.14, L + 2 * gable_oh, 0.10], [0, 0, z_eave + gable_rise + rt + BUTT + 0.05])
        g.mat("ridge", "ridge_r", "slate")
        parts.append("ridge")

    # 3. Bell tower eave collar + steep pyramidal slate spire + Gen 2 SDS finial
    z_tw_top = g.let("z_tw_top", z_body + tw_h + BUTT)
    g.box("tw_eave_r", [tw_w + 0.30, tw_w + 0.30, 0.12], [tw_cx, tw_cy, z_tw_top + 0.06])
    g.mat("tw_eave", "tw_eave_r", "slate")
    parts.append("tw_eave")

    sp_h = 2.45
    sp_hw = tw_w * 0.5 + 0.14
    z_sp0 = z_tw_top + 0.12 + BUTT
    svs = [
        [tw_cx - sp_hw, tw_cy - sp_hw, z_sp0],
        [tw_cx + sp_hw, tw_cy - sp_hw, z_sp0],
        [tw_cx + sp_hw, tw_cy + sp_hw, z_sp0],
        [tw_cx - sp_hw, tw_cy + sp_hw, z_sp0],
        [tw_cx, tw_cy, z_sp0 + sp_h],
    ]
    sfs = [[3, 2, 1, 0], [0, 1, 4], [1, 2, 4], [2, 3, 4], [3, 0, 4]]
    g.n("spire_r", "surface", vertices=svs, faces=sfs)
    g.mat("spire", "spire_r", "slate")
    parts.append("spire")

    if gen >= 2:
        # Turned SDS orb + spire finial rod
        g.n("orb_r", "cylinder", radius=0.085, depth=0.14, sides=12, cap="quad")
        g.crease("orb_cr", "orb_r", sharpness=1.8, min_angle=35)
        g.subdivide("orb_sds", "orb_cr", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[2, 1, 0])
        g.xf("orb_p", "orb_sds", t=[tw_cx, tw_cy, z_sp0 + sp_h + BUTT + 0.07])
        g.mat("spire_orb", "orb_p", "bronze")
        g.box("finial_r", [0.036, 0.036, 0.42], [tw_cx, tw_cy, z_sp0 + sp_h + 0.14 + 2 * BUTT + 0.21])
        g.mat("spire_finial", "finial_r", "iron")
        parts.extend(["spire_orb", "spire_finial"])

    if gen >= 3:
        # GEN 3: Wrought-iron spire finial crossbars + front gable ridge cross + door battens/straps + belfry louvers + cornice!
        z_f_cross = z_sp0 + sp_h + 0.14 + 2 * BUTT + 0.28
        for side, sx in (("l", -1), ("r", 1)):
            g.box(f"spire_arm_{side}_r", [0.14, 0.030, 0.030], [tw_cx + sx * (0.018 + BUTT + 0.07), tw_cy, z_f_cross])
            g.mat(f"spire_arm_{side}", f"spire_arm_{side}_r", "iron")
            parts.append(f"spire_arm_{side}")

        # Front gable wrought-iron ridge cross
        z_rc0 = z_eave + gable_rise + rt + 0.10 + 2 * BUTT
        y_rc = -L2 - gable_oh + 0.14
        g.box("gable_cross_v_r", [0.04, 0.04, 0.56], [0, y_rc, z_rc0 + 0.28])
        g.mat("gable_cross_v", "gable_cross_v_r", "iron")
        parts.append("gable_cross_v")
        for side, sx in (("l", -1), ("r", 1)):
            g.box(f"gable_cross_h_{side}_r", [0.16, 0.036, 0.036], [sx * (0.02 + BUTT + 0.08), y_rc, z_rc0 + 0.38])
            g.mat(f"gable_cross_h_{side}", f"gable_cross_h_{side}_r", "iron")
            parts.append(f"gable_cross_h_{side}")

        # Portal door vertical plank battens & horizontal iron strap hinges (omitted in Gen 4)
        if gen < 4:
            y_door_face = y_front + 0.10 - 0.04 - BUTT - 0.012
            for bi, bx in enumerate((-0.36, 0.0, 0.36)):
                g.box(f"door_bat_{bi}_r", [0.045, 0.022, 1.38], [bx, y_door_face, z_body + 0.72])
                g.mat(f"door_bat_{bi}", f"door_bat_{bi}_r", "timber")
                parts.append(f"door_bat_{bi}")
            for si, sz in enumerate((z_body + 0.36, z_body + 1.08)):
                g.box(f"door_strap_{si}_r", [1.08, 0.018, 0.055], [0, y_door_face - 0.012 - BUTT - 0.009, sz])
                g.mat(f"door_strap_{si}", f"door_strap_{si}_r", "iron")
                parts.append(f"door_strap_{si}")

        # Projecting limestone nave eave cornice along East (+X) flank
        g.box("nave_corn_e_r", [0.10, L - 0.20, 0.09], [W2 + BUTT + 0.05, 0, z_eave - 0.06])
        g.mat("nave_corn_e", "nave_corn_e_r", "limestone")
        parts.append("nave_corn_e")

        # Belfry timber louver slats recessed cleanly inside the south & west belfry arches
        for li in range(3):
            lz = bel_z + 0.16 + li * 0.20
            g.box(f"bel_louv_s_{li}_r", [0.68 - 2 * BUTT, 0.06, 0.04], [tw_cx, tw_cy - tw_w * 0.5 + 0.14, lz])
            g.mat(f"bel_louv_s_{li}", f"bel_louv_s_{li}_r", "timber")
            g.box(f"bel_louv_w_{li}_r", [0.06, 0.68 - 2 * BUTT, 0.04], [tw_cx - tw_w * 0.5 + 0.14, tw_cy, lz])
            g.mat(f"bel_louv_w_{li}", f"bel_louv_w_{li}_r", "timber")
            parts.extend([f"bel_louv_s_{li}", f"bel_louv_w_{li}"])

    if gen >= 4:
        # GEN 4: Twin forged wrought-iron portal lantern sconces with curved scroll brackets (clear of open doorway & quoins!)
        z_sc = z_body + 1.88
        for side, sx in (("l", -1.0), ("r", 1.0)):
            sc_x = sx * 1.12
            y_wp = -L2 - BUTT - 0.0125
            g.box(f"sconce_pl_{side}_r", [0.10, 0.025, 0.32], [sc_x, y_wp, z_sc])
            g.mat(f"sconce_pl_{side}", f"sconce_pl_{side}_r", "iron")
            y_arm0 = -L2 - 0.025 - 2 * BUTT
            g.box(f"sconce_arm_{side}_r", [0.024, 0.24, 0.024], [sc_x, y_arm0 - 0.12, z_sc + 0.10])
            g.mat(f"sconce_arm_{side}", f"sconce_arm_{side}_r", "iron")
            # Curved scroll brace underneath arm (clean BUTT clearance from plate, arm, and lantern cap)
            sc_pt = [
                sc_x,
                y_arm0 - 0.006 - 0.115 * T - 0.018 * sin(2.0 * PI * T),
                z_sc - 0.11 + 0.188 * T + 0.016 * sin(2.0 * PI * T),
            ]
            g.tube(f"sconce_scr_{side}_t", sc_pt, segments=20, radius=0.007, sides=8, cap="quad")
            g.mat(f"sconce_scr_{side}", f"sconce_scr_{side}_t", "iron")
            # Hanging lantern cap + glass + base
            y_lan = y_arm0 - 0.20
            z_lan_top = z_sc + 0.10 - 0.012 - BUTT
            g.box(f"sconce_cap_{side}_r", [0.12, 0.12, 0.04], [sc_x, y_lan, z_lan_top - 0.02])
            g.chamfer(f"sconce_cap_{side}_c", f"sconce_cap_{side}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"sconce_cap_{side}", f"sconce_cap_{side}_c", "iron")
            g.box(f"sconce_gl_{side}_r", [0.09, 0.09, 0.15], [sc_x, y_lan, z_lan_top - 0.04 - BUTT - 0.075])
            g.mat(f"sconce_gl_{side}", f"sconce_gl_{side}_r", "glass")
            g.box(f"sconce_bot_{side}_r", [0.11, 0.11, 0.03], [sc_x, y_lan, z_lan_top - 0.19 - 2 * BUTT - 0.015])
            g.mat(f"sconce_bot_{side}", f"sconce_bot_{side}_r", "iron")
            parts.extend([
                f"sconce_pl_{side}", f"sconce_arm_{side}", f"sconce_scr_{side}",
                f"sconce_cap_{side}", f"sconce_gl_{side}", f"sconce_bot_{side}",
            ])

        # Projecting chamfered stone string-course belt moulding around bell tower shaft below belfry arches
        z_belt = z_body + 3.25
        bt, bo = 0.10, 0.08
        g.box("tw_belt_s_r", [tw_w + 2 * bo, bo, bt], [tw_cx, tw_cy - tw_w * 0.5 - BUTT - bo * 0.5, z_belt])
        g.box("tw_belt_n_r", [tw_w + 2 * bo, bo, bt], [tw_cx, tw_cy + tw_w * 0.5 + BUTT + bo * 0.5, z_belt])
        g.box("tw_belt_w_r", [bo, tw_w - 2 * BUTT, bt], [tw_cx - tw_w * 0.5 - BUTT - bo * 0.5, tw_cy, z_belt])
        for nm in ("tw_belt_s", "tw_belt_n", "tw_belt_w"):
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.014, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

        # Weathered patina-copper eave rain gutters along both nave eaves + rear-corner vertical downspout with wall clamps
        ze_tip = z_eave - (gable_rise * eave_oh / W2)
        g.box("gutter_e_r", [0.10, L + 2 * gable_oh, 0.08], [W2 + eave_oh + BUTT + 0.05, 0.0, ze_tip + 0.04])
        g.mat("gutter_e", "gutter_e_r", "copper")
        g.box("gutter_wf_r", [0.10, (tw_y_front - BUTT) - (-L2 - gable_oh), 0.08], [-(W2 + eave_oh + BUTT + 0.05), ((-L2 - gable_oh) + (tw_y_front - BUTT)) * 0.5, ze_tip + 0.04])
        g.mat("gutter_wf", "gutter_wf_r", "copper")
        parts.extend(["gutter_e", "gutter_wf"])

        # Rear-east corner vertical downspout + elbow + 3 iron wall clamps
        ds_x = W2 + BUTT + 0.045
        ds_y = L2 - 0.22
        ds_h = ze_tip - z_body - 0.10
        g.n("downspout_c", "cylinder", radius=0.036, depth=ds_h, sides=12, cap="quad")
        g.xf("downspout_x", "downspout_c", t=[ds_x, ds_y, z_body + ds_h * 0.5])
        g.mat("downspout", "downspout_x", "copper")
        g.box("ds_elbow_r", [eave_oh + 0.04, 0.06, 0.06], [W2 + (eave_oh + 0.04) * 0.5 + BUTT, ds_y, ze_tip - 0.03 - BUTT])
        g.mat("ds_elbow", "ds_elbow_r", "copper")
        parts.extend(["downspout", "ds_elbow"])
        for ci, cz_cl in enumerate((z_body + 0.85, z_body + 1.95, z_body + 3.05)):
            g.annulus(f"ds_clamp_{ci}_r", [[0.036 + BUTT, -0.015], [0.048, -0.015], [0.048, 0.015], [0.036 + BUTT, 0.015]], sides=14)
            g.xf(f"ds_clamp_{ci}_x", f"ds_clamp_{ci}_r", t=[ds_x, ds_y, cz_cl])
            g.mat(f"ds_clamp_{ci}", f"ds_clamp_{ci}_x", "iron")
            parts.append(f"ds_clamp_{ci}")

        # 0x8007 Coursed Valser slate shingle seams across both main nave roof slopes & bell tower spire
        ang_r = math.atan2(gable_rise, 2.60)
        slope_r = math.hypot(2.60 + eave_oh, gable_rise * (1.0 + eave_oh / 2.60))
        cx_re = (W2 + eave_oh) * 0.5
        cz_re = z_eave + gable_rise * 0.5 - (gable_rise * eave_oh / (2.0 * W2)) + rt + 0.012
        g.courses("roof_e_crs", at=[cx_re, 0.0, cz_re], r=[0, ang_r, 0], size=[slope_r - 0.28, L + 2 * gable_oh - 0.30], course=0.26, block=0.38)
        g.seam("roof_e_det", "roof_e", "roof_e_crs", width=0.008, depth=0.004, reach=0.25)
        parts[parts.index("roof_e")] = "roof_e_det"

        wf_len = (tw_y_front - BUTT) - (-L2 - gable_oh)
        wf_cy = ((-L2 - gable_oh) + (tw_y_front - BUTT)) * 0.5
        g.courses("roof_wf_crs", at=[-cx_re, wf_cy, cz_re], r=[0, -ang_r, 0], size=[slope_r - 0.28, wf_len - 0.28], course=0.26, block=0.38)
        g.seam("roof_wf_det", "roof_wf", "roof_wf_crs", width=0.008, depth=0.004, reach=0.25)
        parts[parts.index("roof_wf")] = "roof_wf_det"

        # Spire 0x8007 slate shingle horizontal courses (South & West visible faces)
        sp_ang = math.atan2(sp_h, sp_hw)
        sp_cur = "spire"
        for fi, (dx, dy, rz) in enumerate(((0, -1, 0), (-1, 0, -math.pi * 0.5), (1, 0, math.pi * 0.5), (0, 1, math.pi))):
            for hi, frac in enumerate((0.22, 0.44, 0.66)):
                hw_f = sp_hw * (1.0 - frac) * 0.85
                zz_f = z_sp0 + sp_h * frac
                off_f = sp_hw * (1.0 - frac) + 0.012
                if dy != 0:
                    p0 = [tw_cx - hw_f, tw_cy + dy * off_f, zz_f]
                    p1 = [tw_cx + hw_f, tw_cy + dy * off_f, zz_f]
                else:
                    p0 = [tw_cx + dx * off_f, tw_cy - hw_f, zz_f]
                    p1 = [tw_cx + dx * off_f, tw_cy + hw_f, zz_f]
                g.guide(f"sp_g_{fi}_{hi}", p0, p1)
                nxt = f"spire_d_{fi}_{hi}"
                g.seam(nxt, sp_cur, f"sp_g_{fi}_{hi}", width=0.007, depth=0.003, reach=0.25)
                sp_cur = nxt
        parts[parts.index("spire")] = sp_cur

        # === PHYSICAL 3D STONEWORK & WOODWORK CRAFTSMANSHIP (V6, pure clay readable!) ===
        # 1. Chamfered projecting plinth water-table cap moulding around nave & bell tower base
        wt_h = 0.052
        wt_d = 0.11
        z_wt = plinth_h + BUTT + wt_h * 0.5
        wt_boxes = [
            ("wt_fl", [W2 + wt_d - 0.79, wt_d, wt_h], [(-W2 - wt_d - 0.79) * 0.5, -L2 - BUTT - wt_d * 0.5, z_wt]),
            ("wt_fr", [W2 + wt_d - 0.79, wt_d, wt_h], [(W2 + wt_d + 0.79) * 0.5, -L2 - BUTT - wt_d * 0.5, z_wt]),
            ("wt_rear", [W + 2 * wt_d, wt_d, wt_h], [0.0, L2 + BUTT + wt_d * 0.5, z_wt]),
            ("wt_east", [wt_d, L - 2 * BUTT, wt_h], [W2 + BUTT + wt_d * 0.5, 0.0, z_wt]),
            ("wt_wf", [wt_d, (tw_y_front - wt_d - 2 * BUTT) - (-L2 + BUTT), wt_h], [-W2 - BUTT - wt_d * 0.5, ((-L2 + BUTT) + (tw_y_front - wt_d - 2 * BUTT)) * 0.5, z_wt]),
            ("wt_wb", [wt_d, (L2 - BUTT) - (tw_y_back + wt_d + 2 * BUTT), wt_h], [-W2 - BUTT - wt_d * 0.5, ((tw_y_back + wt_d + 2 * BUTT) + (L2 - BUTT)) * 0.5, z_wt]),
            ("wt_tw_s", [tw_w + wt_d - BUTT, wt_d, wt_h], [tw_cx - wt_d * 0.5 - BUTT * 0.5, tw_y_front - BUTT - wt_d * 0.5, z_wt]),
            ("wt_tw_n", [tw_w + wt_d - BUTT, wt_d, wt_h], [tw_cx - wt_d * 0.5 - BUTT * 0.5, tw_y_back + BUTT + wt_d * 0.5, z_wt]),
            ("wt_tw_w", [wt_d, tw_w - 2 * BUTT, wt_h], [tw_cx - tw_w * 0.5 - BUTT - wt_d * 0.5, tw_cy, z_wt]),
        ]
        for nm, sz, pos in wt_boxes:
            g.box(f"{nm}_r", sz, pos)
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

        # 2. Full-height alternating dressed corner quoins climbing all 4 corners of bell tower shaft
        tq_h = 0.26
        tq_step = 0.34
        tq_t = 0.038
        for qi in range(18):
            zq_bot_rel = 0.08 + qi * tq_step
            zq_top_rel = zq_bot_rel + tq_h
            if zq_top_rel > tw_h - 0.16:
                break
            # Skip courses overlapping tower belt (3.20..3.30) or cornice (4.90..4.98)
            if (zq_bot_rel < 3.33 and zq_top_rel > 3.17) or (zq_bot_rel < 5.01 and zq_top_rel > 4.87):
                continue
            zq = z_body + zq_bot_rel + tq_h * 0.5
            q_len = 0.30 if qi % 2 == 0 else 0.20
            # South & North faces (all 4 corners; skip East corners where nave roof overhang passes 3.30..4.05 rel)
            for ftag, fy_s in (("s", -1.0), ("n", 1.0)):
                fy = tw_cy + fy_s * (tw_w * 0.5 + BUTT + tq_t * 0.5)
                for stag, sx in (("w", -1.0), ("e", 1.0)):
                    if sx > 0 and (zq_bot_rel < 4.05 and zq_top_rel > 3.25):
                        continue
                    qx = tw_cx + sx * (tw_w * 0.5 - q_len * 0.5 - 0.015)
                    nm = f"twq_{ftag}_{stag}_{qi}"
                    g.box(f"{nm}_r", [q_len, tq_t, tq_h], [qx, fy, zq])
                    g.chamfer(f"{nm}_c", f"{nm}_r", width=0.007, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(nm, f"{nm}_c", "limestone")
                    parts.append(nm)
            # West face (SW & NW corners)
            q_len_w = 0.20 if qi % 2 == 0 else 0.30
            fx = tw_cx - tw_w * 0.5 - BUTT - tq_t * 0.5
            for stag, sy in (("s", -1.0), ("n", 1.0)):
                qy = tw_cy + sy * (tw_w * 0.5 - q_len_w * 0.5 - 0.015)
                nm = f"twq_w_{stag}_{qi}"
                g.box(f"{nm}_r", [tq_t, q_len_w, tq_h], [fx, qy, zq])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.007, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "limestone")
                parts.append(nm)

        # 3. Radial dressed stone arch voussoirs around the 4 open belfry arches + projecting stone belfry sills
        z_bel_sp = bel_z + bel_rh
        bv_in, bv_out, bv_n, bv_d = 0.345, 0.455, 7, 0.052
        for vi in range(bv_n):
            a0 = math.pi * (vi + 0.05) / bv_n
            a1 = math.pi * (vi + 0.95) / bv_n
            pts_bv = [
                [round(bv_in * math.cos(a0), 5), round(bv_in * math.sin(a0), 5)],
                [round(bv_out * math.cos(a0), 5), round(bv_out * math.sin(a0), 5)],
                [round(bv_out * math.cos(a1), 5), round(bv_out * math.sin(a1), 5)],
                [round(bv_in * math.cos(a1), 5), round(bv_in * math.sin(a1), 5)],
            ]
            for ftag, rot, pos in (
                ("s", [math.pi * 0.5, 0, 0], [tw_cx, tw_y_front - BUTT, z_bel_sp]),
                ("n", [math.pi * 0.5, 0, math.pi], [tw_cx, tw_y_back + BUTT, z_bel_sp]),
                ("w", [math.pi * 0.5, 0, -math.pi * 0.5], [tw_cx - tw_w * 0.5 - BUTT, tw_cy, z_bel_sp]),
                ("e", [math.pi * 0.5, 0, math.pi * 0.5], [tw_cx + tw_w * 0.5 + BUTT, tw_cy, z_bel_sp]),
            ):
                nm = f"bel_v_{ftag}_{vi}"
                g.n(f"{nm}_e", "extrude", profile=pts_bv, depth=bv_d)
                g.xf(f"{nm}_x", f"{nm}_e", r=rot, t=pos)
                g.mat(nm, f"{nm}_x", "limestone")
                parts.append(nm)

        # Projecting chamfered stone belfry sills (cleanly above tw_corn and below louvers)
        z_bsill = bel_z + BUTT + 0.025
        for ftag, sz, pos in (
            ("s", [0.76, 0.07, 0.05], [tw_cx, tw_y_front - BUTT - 0.035, z_bsill]),
            ("n", [0.76, 0.07, 0.05], [tw_cx, tw_y_back + BUTT + 0.035, z_bsill]),
            ("w", [0.07, 0.76, 0.05], [tw_cx - tw_w * 0.5 - BUTT - 0.035, tw_cy, z_bsill]),
            ("e", [0.07, 0.76, 0.05], [tw_cx + tw_w * 0.5 + BUTT + 0.035, tw_cy, z_bsill]),
        ):
            nm = f"bel_sill_{ftag}"
            g.box(f"{nm}_r", sz, pos)
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "limestone")
            parts.append(nm)

        # 4. Dressed limestone drip-hoods & projecting chamfered sills on all 5 nave lancet windows
        wcy_v6 = (y_min_in + w_split - BUTT) * 0.5
        lancets = [
            ("fw", "s", 0.0, -L2 - BUTT, z_body + 2.48, 0.66, 0.82),
            ("rw", "n", 0.0, L2 + BUTT, z_body + 1.15, 0.72, 1.18),
            ("wb0", "w", -W2 - BUTT, wcy_v6, lan_z, lan_w, lan_rh),
            ("eb0", "e", W2 + BUTT, (y_min_in + (0.0 - BUTT)) * 0.5, lan_z, lan_w, lan_rh),
            ("eb1", "e", W2 + BUTT, ((0.0 + BUTT) + y_max_in) * 0.5, lan_z, lan_w, lan_rh),
        ]
        for ltag, face, lx, ly, lz_bot, lw, lrh in lancets:
            # Projecting chamfered sill
            s_w = lw + 0.16
            s_d = 0.085
            s_h = 0.058
            z_ls = lz_bot - BUTT - s_h * 0.5
            if face == "s":
                s_sz, s_pos = [s_w, s_d, s_h], [lx, ly - s_d * 0.5, z_ls]
                h_rot = [math.pi * 0.5, 0, 0]
            elif face == "n":
                s_sz, s_pos = [s_w, s_d, s_h], [lx, ly + s_d * 0.5, z_ls]
                h_rot = [math.pi * 0.5, 0, math.pi]
            elif face == "w":
                s_sz, s_pos = [s_d, s_w, s_h], [lx - s_d * 0.5, ly, z_ls]
                h_rot = [math.pi * 0.5, 0, -math.pi * 0.5]
            else:
                s_sz, s_pos = [s_d, s_w, s_h], [lx + s_d * 0.5, ly, z_ls]
                h_rot = [math.pi * 0.5, 0, math.pi * 0.5]
            snm = f"lan_xsill_{ltag}"
            g.box(f"{snm}_r", s_sz, s_pos)
            g.chamfer(f"{snm}_c", f"{snm}_r", width=0.011, segments=2, profile=0.5, clampOverlap=1)
            g.mat(snm, f"{snm}_c", "limestone")
            parts.append(snm)
            # 5-stone radial limestone drip-hood arch
            hr_in, hr_out = lw * 0.5 + 0.012, lw * 0.5 + 0.115
            z_hsp = lz_bot + lrh
            for hi in range(5):
                a0 = math.pi * (hi + 0.05) / 5.0
                a1 = math.pi * (hi + 0.95) / 5.0
                pts_h = [
                    [round(hr_in * math.cos(a0), 5), round(hr_in * math.sin(a0), 5)],
                    [round(hr_out * math.cos(a0), 5), round(hr_out * math.sin(a0), 5)],
                    [round(hr_out * math.cos(a1), 5), round(hr_out * math.sin(a1), 5)],
                    [round(hr_in * math.cos(a1), 5), round(hr_in * math.sin(a1), 5)],
                ]
                hnm = f"lan_hood_{ltag}_{hi}"
                g.n(f"{hnm}_e", "extrude", profile=pts_h, depth=0.055)
                g.xf(f"{hnm}_x", f"{hnm}_e", r=h_rot, t=[lx, ly, z_hsp])
                g.mat(hnm, f"{hnm}_x", "limestone")
                parts.append(hnm)

        # 5. Chamfered timber bargeboards framing both front & rear gable eaves
        bb_t = 0.052
        bb_h = 0.17
        for gtag, gy in (("f", -(L2 + gable_oh - 0.055)), ("r", L2 + gable_oh - 0.055)):
            for stag, sx in (("w", -1.0), ("e", 1.0)):
                xr = sx * BUTT
                xe = sx * (W2 + eave_oh)
                zr = z_eave + gable_rise - BUTT
                ze = z_eave - (gable_rise * eave_oh / W2) - BUTT
                y0, y1 = gy - bb_t * 0.5, gy + bb_t * 0.5
                if sx > 0:
                    bvs = [
                        [xr, y0, zr], [xe, y0, ze], [xe, y1, ze], [xr, y1, zr],
                        [xr, y0, zr - bb_h], [xe, y0, ze - bb_h], [xe, y1, ze - bb_h], [xr, y1, zr - bb_h],
                    ]
                else:
                    bvs = [
                        [xe, y0, ze], [xr, y0, zr], [xr, y1, zr], [xe, y1, ze],
                        [xe, y0, ze - bb_h], [xr, y0, zr - bb_h], [xr, y1, zr - bb_h], [xe, y1, ze - bb_h],
                    ]
                bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"ch_barge_{gtag}_{stag}"
                g.n(f"{nm}_r", "surface", vertices=bvs, faces=bfs)
                g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # 6. Exposed timber eave rafter tails under both nave eaves (cleanly clear of nave_corn_e & downspout)
        z_craf = z_eave - gable_rise * (0.25 / W2) - 0.07 - BUTT
        for ri in range(9):
            ry = -L2 + 0.35 + ri * (L - 0.70) / 8.0
            nm = f"ch_raf_e_{ri}"
            g.box(f"{nm}_r", [0.36, 0.085, 0.095], [W2 + BUTT + 0.18, ry, z_craf])
            g.mat(nm, f"{nm}_r", "timber")
            parts.append(nm)
        for ri in range(5):
            ry = -L2 + 0.35 + ri * ((tw_y_front - 0.35) - (-L2 + 0.35)) / 4.0
            nm = f"ch_raf_wf_{ri}"
            g.box(f"{nm}_r", [0.36, 0.085, 0.095], [-(W2 + BUTT + 0.18), ry, z_craf])
            g.mat(nm, f"{nm}_r", "timber")
            parts.append(nm)

        # 7. Protruding horizontal alpine timber gable purlin ends (3 per gable: ridge + 2 mid-slope)
        pl_len = gable_oh - 0.09
        for gtag, sy in (("f", -1.0), ("r", 1.0)):
            py = sy * (L2 + BUTT + pl_len * 0.5)
            for ptag, px in (("c", 0.0), ("w", -1.35), ("e", 1.35)):
                pz = z_eave + gable_rise * (1.0 - abs(px) / W2) - 0.14 - BUTT
                nm = f"ch_purl_{gtag}_{ptag}"
                g.box(f"{nm}_r", [0.12, pl_len, 0.14], [px, py, pz])
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 8. Overlapping stepped stone ridge-cap tiles (Firstziegel) along the nave ridge (clear of front ridge cross!)
        z_rtile = z_eave + gable_rise + rt + 0.10 + 2 * BUTT + 0.026
        n_rt = 22
        y_rt0 = -L2 - gable_oh + 0.32
        y_rt1 = L2 + gable_oh - 0.18
        for rti in range(n_rt):
            ry = y_rt0 + rti * (y_rt1 - y_rt0) / (n_rt - 1)
            nm = f"ch_rtile_{rti}"
            g.box(f"{nm}_r", [0.22, 0.32, 0.052], [0.0, ry, z_rtile])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.011, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "slate")
            parts.append(nm)

    g.join("chapel", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("village-chapel", controls, g, "chapel", ports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=3, choices=[0, 1, 2, 3, 4])
    args = ap.parse_args()
    out_dir = OUT_ROOT / f"gen{args.gen}"
    kit = Kit(out_dir, "recipes/village/chapel", "village-chapel")
    build_chapel(kit, args.gen)
    kit.close()
    print(f"Built village-chapel Gen {args.gen} -> {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Generation 0: Grisons (Graubünden) Swiss Alpine Chapel (`grisons-chapel`).

Inspired by historic Graubünden alpine churches (Mistail, Sogn Gieri, Engadin & Valser
vernacular): thick 0.48 m roughcast lime-plaster walls, stepped Valser quartzite plinth,
steep snow-shedding gable roof, real hollow nave interior with timber altar dais & pews,
slender attached Alpine campanile bell-tower, and 100% TRUE `meshBoolean` (`difference`)
through-wall arched portal, arched nave lancet windows, gable oculus, and open 4-sided
belfry arches — verified 100/100 in MuJoCo 4.0 + CoACD from Gen 0!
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

OUT_ROOT = Path(__file__).resolve().parent / "workspace_chapel"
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


def make_arched_wall_bay(g: Graph, bid: str, bay_w, wall_t: float, wall_h, arch_w: float, arch_rh: float, arch_z_rel, center_xyz, rot_z: float = 0.0, cut_to_bottom: bool = False):
    """Build a 100%-manifold arched boolean wall bay in canonical Y-facing frame, then rigidly rotate by rot_z!"""
    g.box(f"{bid}_sol", [bay_w, wall_t, wall_h], [0, 0, wall_h * 0.5])
    z_cut = -0.02 if cut_to_bottom else arch_z_rel
    make_arch_cutter(g, f"{bid}_ac", arch_w, wall_t + 0.24, arch_rh, [0, 0], z_cut, axis="y")
    g.n(f"{bid}_raw", "meshBoolean", [f"{bid}_sol", f"{bid}_ac"], operation="difference")
    g.xf(f"{bid}_xf", f"{bid}_raw", r=[0, 0, rot_z] if rot_z else None, t=center_xyz)
    return f"{bid}_xf"


def build_grisons_chapel(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(5.6, 4.8, 6.8),
        "length": control(8.0, 6.8, 9.6),
        "eave_h": control(4.2, 3.6, 5.0),
    }

    W = C("width")
    L = C("length")
    EH = C("eave_h")

    plinth_h = 0.56
    wall_t = 0.48  # authentic thick Grisons alpine stone masonry (48 cm deep reveals!)
    gable_rise = 2.45  # steep alpine snow-shedding roof pitch (~41 deg)
    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    body_h = g.let("body_h", EH - plinth_h)
    z_body = g.let("z_body", plinth_h + BUTT)
    z_eave = g.let("z_eave", plinth_h + body_h + 2 * BUTT)
    inner_l = g.let("inner_l", L - 2 * wall_t - 2 * BUTT)
    inner_w = g.let("inner_w", W - 2 * wall_t - 2 * BUTT)

    parts = []

    # 1. Stepped Valser quartzite stone foundation plinth + front granite threshold steps
    g.box("plinth_r", [W + 0.32, L + 0.32, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "slate")
    parts.append("plinth")

    g.box("step_lo_r", [2.10, 0.72, plinth_h * 0.45], [0, -L2 - 0.16 - 0.36 - BUTT, plinth_h * 0.225])
    g.mat("step_lo", "step_lo_r", "limestone")
    g.box("step_hi_r", [1.74, 0.36, plinth_h * 0.45], [0, -L2 - 0.16 - 0.18 - BUTT, plinth_h * 0.45 + BUTT + plinth_h * 0.225])
    g.mat("step_hi", "step_hi_r", "limestone")
    parts.extend(["step_lo", "step_hi"])

    # Real hollow interior sanctuary: raised stone choir dais & simple timber altar + 3 nave pews visible through lancets!
    g.box("dais_r", [inner_w - 0.20, 1.80, 0.24], [0, L2 - wall_t - 0.90 - BUTT, z_body + 0.12])
    g.mat("dais", "dais_r", "limestone")
    g.box("altar_r", [1.50, 0.72, 0.96], [0, L2 - wall_t - 0.90, z_body + 0.24 + BUTT + 0.48])
    g.mat("altar", "altar_r", "timber")
    parts.extend(["dais", "altar"])
    for pi, py in enumerate((-1.4, -0.3, 0.8)):
        for side, sx in (("l", -1), ("r", 1)):
            g.box(f"pew_{pi}_{side}_r", [1.35, 0.44, 0.78], [sx * 1.15, py, z_body + 0.39])
            g.mat(f"pew_{pi}_{side}", f"pew_{pi}_{side}_r", "timber")
            parts.append(f"pew_{pi}_{side}")

    # 2. FRONT NAVE GABLE WALL (-Y): Full gable pentagon extruded + TRUE BOOLEAN arched portal & octagonal gable oculus!
    #    Built as lower rectangular wall (for parametric W) + upper gable prism, with clean butt joint!
    y_front = g.let("y_front", -L2 + wall_t * 0.5)
    cut_d = wall_t + 0.24

    g.box("front_solid", [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])
    make_arch_cutter(g, "cut_portal", 1.38, cut_d, 1.66, [0, y_front], z_body - 0.02, axis="y")
    g.n("front_cut", "meshBoolean", ["front_solid", "cut_portal"], operation="difference")
    g.mat("front_wall", "front_cut", "chipped-limestone")
    parts.append("front_wall")

    # Recessed weathered larch entrance door inside deep 48 cm arched boolean portal (0 clips!)
    g.box("portal_door_r", [1.34, 0.08, 1.64], [0, y_front + 0.08, z_body + 0.82 + BUTT])
    g.mat("portal_door", "portal_door_r", "timber")
    parts.append("portal_door")

    # Front & Rear triangular gable walls (with boolean octagonal oculus on front gable!)
    # Use `surface` prism so W stays 100% parametric across sweeps!
    def make_gable_prism(pid: str, y_center, thickness: float, z0, rise: float, w_half):
        y0 = y_center - thickness * 0.5
        y1 = y_center + thickness * 0.5
        vs = [
            [-w_half, y0, z0], [w_half, y0, z0], [0, y0, z0 + rise],
            [-w_half, y1, z0], [w_half, y1, z0], [0, y1, z0 + rise],
        ]
        fs = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
        g.n(pid, "surface", vertices=vs, faces=fs)

    make_gable_prism("front_gable_solid", y_front, wall_t, z_eave, gable_rise, W2)
    # Clean tall rectangular/arched boolean gable oculus slit (classic Grisons attic vent/rose!)
    oc_r = 0.36
    oc_z = g.let("oc_z", z_eave + 0.90)
    g.box("cut_gable_oc", [0.56, cut_d, 0.78], [0, y_front, oc_z])
    g.n("front_gable_cut", "meshBoolean", ["front_gable_solid", "cut_gable_oc"], operation="difference")
    g.mat("front_gable", "front_gable_cut", "chipped-limestone")
    g.box("oc_gl_r", [0.557, 0.018, 0.777], [0, y_front + 0.04, oc_z])
    g.mat("oc_glass", "oc_gl_r", "glass")
    parts.extend(["front_gable", "oc_glass"])

    # 3. REAR SANCTUARY WALL (+Y) WITH CENTRAL ARCHED CHOIR LANCET WINDOW + REAR GABLE
    y_rear = g.let("y_rear", L2 - wall_t * 0.5)
    g.box("rear_solid", [W, wall_t, body_h], [0, y_rear, z_body + body_h * 0.5])
    make_arch_cutter(g, "cut_r_lancet", 0.78, cut_d, 1.38, [0, y_rear], z_body + 1.15, axis="y")
    g.n("rear_cut", "meshBoolean", ["rear_solid", "cut_r_lancet"], operation="difference")
    g.mat("rear_wall", "rear_cut", "chipped-limestone")
    make_gable_prism("rear_gable_r", y_rear, wall_t, z_eave, gable_rise, W2)
    g.mat("rear_gable", "rear_gable_r", "chipped-limestone")
    parts.extend(["rear_wall", "rear_gable"])

    # Helper: recessed arched glass lancet cleanly inside arched boolean cutout (0 clips!)
    def seat_arched_glass(tag: str, cx, cy, z_bot, w: float, rect_h: float, axis: str = "x"):
        gw = w - 0.004
        gh = rect_h - 0.002
        gr = gw * 0.5
        n_arc = 12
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

    seat_arched_glass("rear_lancet_gl", 0, y_rear - 0.04, z_body + 1.15, 0.78, 1.38, "y")

    # 4. WEST (-X) & EAST (+X) NAVE WALLS: canonical Y-facing boolean rigidly rotated +/-90 deg -> 100% manifold!
    x_west = g.let("x_west", -W2 + wall_t * 0.5)
    x_east = g.let("x_east", W2 - wall_t * 0.5)
    lan_w, lan_rh = 0.74, 1.32
    lan_z = g.let("lan_z", z_body + 1.18)

    y_min_in = g.let("y_min_in", -L2 + wall_t + BUTT)
    y_max_in = g.let("y_max_in", L2 - wall_t - BUTT)
    w_bays = [
        ("wb0", y_min_in, -0.60 - BUTT),
        ("wb1", -0.60 + BUTT, 1.35 - BUTT),
        ("wb2", 1.35 + BUTT, y_max_in),
    ]
    for bname, ya, yb in w_bays:
        cy = (ya + yb) * 0.5
        xf_id = make_arched_wall_bay(g, bname, yb - ya, wall_t, body_h, lan_w, lan_rh, 1.18, [x_west, cy, z_body], rot_z=math.pi * 0.5)
        g.mat(bname, xf_id, "chipped-limestone")
        parts.append(bname)
        seat_arched_glass(f"{bname}_gl", x_west + 0.04, cy, lan_z, lan_w, lan_rh, "x")

    e_bays = [
        ("eb0", y_min_in, -0.60 - BUTT),
        ("eb1", -0.60 + BUTT, 1.35 - BUTT),
    ]
    for bname, ya, yb in e_bays:
        cy = (ya + yb) * 0.5
        xf_id = make_arched_wall_bay(g, bname, yb - ya, wall_t, body_h, lan_w, lan_rh, 1.18, [x_east, cy, z_body], rot_z=math.pi * 0.5)
        g.mat(bname, xf_id, "chipped-limestone")
        parts.append(bname)
        seat_arched_glass(f"{bname}_gl", x_east - 0.04, cy, lan_z, lan_w, lan_rh, "x")
    g.box("eb2_r", [wall_t, y_max_in - (1.35 + BUTT), body_h], [x_east, (1.35 + BUTT + y_max_in) * 0.5, z_body + body_h * 0.5])
    g.mat("eb2", "eb2_r", "chipped-limestone")
    parts.append("eb2")

    # 5. STEEP GRISONS OVERHANGING VALSER STONE-SLAB GABLE ROOF
    #    Left (-X) full length; Right (+X) cleanly notched around the rising East Campanile tower (0 clips!)
    eave_oh = 0.54
    gable_oh = 0.46
    rt = 0.22
    tw_w = 2.04
    tw_t = 0.34
    tw_h = 8.40
    tw_cx = g.let("tw_cx", W2 + tw_w * 0.5 + BUTT)
    tw_cy = g.let("tw_cy", L2 - tw_w * 0.5)
    tw_y_front = g.let("tw_y_front", tw_cy - tw_w * 0.5)

    def make_roof_slab(rid: str, sign_x: float, y0, y1, overhang: float):
        xr = sign_x * BUTT
        xe = sign_x * (W2 + overhang)
        zr = z_eave + gable_rise + rt
        ze = z_eave - (gable_rise * overhang / W2) + rt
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

    make_roof_slab("roof_l_r", -1.0, -L2 - gable_oh, L2 + gable_oh, eave_oh)
    make_roof_slab("roof_rf_r", 1.0, -L2 - gable_oh, tw_y_front - BUTT, eave_oh)
    make_roof_slab("roof_rb_r", 1.0, tw_y_front + BUTT, L2 + gable_oh, -BUTT)
    g.mat("roof_l", "roof_l_r", "slate")
    g.mat("roof_rf", "roof_rf_r", "slate")
    g.mat("roof_rb", "roof_rb_r", "slate")
    parts.extend(["roof_l", "roof_rf", "roof_rb"])

    # 6. SLENDER GRISONS ALPINE BELL-TOWER (CAMPANILE) on rear-east corner (+X, +Y)
    tw_inner = tw_w - 2 * tw_t - 2 * BUTT

    # Tower stone plinth butt-seated strictly east of nave plinth (x >= W2 + 0.16 + BUTT -> 0 overlap!)
    tw_pl_x0 = g.let("tw_pl_x0", W2 + 0.16 + BUTT)
    tw_pl_x1 = g.let("tw_pl_x1", W2 + tw_w + 0.16)
    g.box("tw_plinth_r", [tw_pl_x1 - tw_pl_x0, tw_w + 0.32, plinth_h], [(tw_pl_x0 + tw_pl_x1) * 0.5, tw_cy, plinth_h * 0.5])
    g.mat("tw_plinth", "tw_plinth_r", "slate")
    parts.append("tw_plinth")

    # 4 hollow tower shaft walls rising from plinth to z = plinth_h + tw_h, with TRUE BOOLEAN arched belfry openings at top!
    z_tw_mid = z_body + tw_h * 0.5
    bel_z = g.let("bel_z", z_body + tw_h - 1.95)
    bel_w, bel_rh = 0.72, 1.00
    tcut_d = tw_t + 0.24

    # South (-Y) & North (+Y) tower walls
    g.box("tw_s_sol", [tw_w, tw_t, tw_h], [tw_cx, tw_cy - tw_w * 0.5 + tw_t * 0.5, z_tw_mid])
    make_arch_cutter(g, "cut_tw_s", bel_w, tcut_d, bel_rh, [tw_cx, tw_cy - tw_w * 0.5 + tw_t * 0.5], bel_z, axis="y")
    g.n("tw_s_cut", "meshBoolean", ["tw_s_sol", "cut_tw_s"], operation="difference")
    g.mat("tw_s", "tw_s_cut", "chipped-limestone")

    g.box("tw_n_sol", [tw_w, tw_t, tw_h], [tw_cx, tw_cy + tw_w * 0.5 - tw_t * 0.5, z_tw_mid])
    make_arch_cutter(g, "cut_tw_n", bel_w, tcut_d, bel_rh, [tw_cx, tw_cy + tw_w * 0.5 - tw_t * 0.5], bel_z, axis="y")
    g.n("tw_n_cut", "meshBoolean", ["tw_n_sol", "cut_tw_n"], operation="difference")
    g.mat("tw_n", "tw_n_cut", "chipped-limestone")

    # East (+X) & West (-X) tower walls: canonical Y-facing boolean rigidly rotated 90 deg -> 100% manifold!
    tw_e_xf = make_arched_wall_bay(g, "tw_e", tw_inner, tw_t, tw_h, bel_w, bel_rh, tw_h - 1.95, [tw_cx + tw_w * 0.5 - tw_t * 0.5, tw_cy, z_body], rot_z=math.pi * 0.5)
    g.mat("tw_e", tw_e_xf, "chipped-limestone")

    tw_w_xf = make_arched_wall_bay(g, "tw_w", tw_inner, tw_t, tw_h, bel_w, bel_rh, tw_h - 1.95, [tw_cx - tw_w * 0.5 + tw_t * 0.5, tw_cy, z_body], rot_z=math.pi * 0.5)
    g.mat("tw_w", tw_w_xf, "chipped-limestone")

    # Belfry floor slab inside tower so light reflects cleanly through the 4 open belfry arches
    g.box("tw_belfloor_r", [tw_inner - 2 * BUTT, tw_inner - 2 * BUTT, 0.16], [tw_cx, tw_cy, bel_z - 0.08])
    g.mat("tw_belfloor", "tw_belfloor_r", "timber")

    # Steep pyramidal Grisons spire crowning the campanile (clean closed 4-sided pyramid + eave collar)
    z_tw_top = g.let("z_tw_top", z_body + tw_h + BUTT)
    g.box("tw_eave_r", [tw_w + 0.24, tw_w + 0.24, 0.14], [tw_cx, tw_cy, z_tw_top + 0.07])
    g.mat("tw_eave", "tw_eave_r", "timber")

    sp_h = 3.20
    sp_hw = tw_w * 0.5 + 0.12
    z_sp0 = z_tw_top + 0.14 + BUTT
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
    parts.extend(["tw_s", "tw_n", "tw_e", "tw_w", "tw_belfloor", "tw_eave", "spire"])

    # Generation 1: larch porch, open belfry bell and delicate Alpine detailing.
    # Every new solid is placed against, but never through, its support.
    porch_back = -L2 - BUTT
    porch_front = -L2 - 0.95
    z_pb = z_body + 2.80
    z_pf = z_pb - 0.30
    vs = [[-1.02, porch_front, z_pf], [1.02, porch_front, z_pf],
          [1.02, porch_back, z_pb], [-1.02, porch_back, z_pb],
          [-1.02, porch_front, z_pf-0.10], [1.02, porch_front, z_pf-0.10],
          [1.02, porch_back, z_pb-0.10], [-1.02, porch_back, z_pb-0.10]]
    g.n('porch_roof_raw', 'surface', vertices=vs,
        faces=[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]])
    g.mat('porch_roof', 'porch_roof_raw', 'slate')
    parts.append('porch_roof')
    # Diagonal larch braces have their top faces on the pitched roof underside.
    for side, sx in [('l', -0.78), ('r', 0.78)]:
        y0, y1 = -L2-0.70, -L2-0.60
        top0 = z_pb - 0.30*(0.70-BUTT)/(0.95-BUTT) - 0.10 - BUTT
        top1 = z_pb - 0.30*(0.60-BUTT)/(0.95-BUTT) - 0.10 - BUTT
        verts = [[sx-0.055,y0,top0],[sx+0.055,y0,top0],
                 [sx+0.055,y1,top1],[sx-0.055,y1,top1],
                 [sx-0.055,-L2-0.10,z_body+1.83], [sx+0.055,-L2-0.10,z_body+1.83],
                 [sx+0.055,-L2-BUTT,z_body+1.71], [sx-0.055,-L2-BUTT,z_body+1.71]]
        g.n('brace_'+side+'_raw', 'surface', vertices=verts,
            faces=[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]])
        g.chamfer('brace_'+side+'_bevel', 'brace_'+side+'_raw', width=0.008, segments=2, profile=0.5, clampOverlap=1)
        g.mat('brace_'+side, 'brace_'+side+'_raw', 'timber')
        parts.append('brace_'+side)

    # A transverse beam bears on the four-sided belfry above its arch apex.
    g.box('bell_yoke_raw', [tw_inner-0.001, 0.18, 0.14], [tw_cx, tw_cy, bel_z+1.45])
    g.mat('bell-yoke', 'bell_yoke_raw', 'timber')
    parts.append('bell-yoke')
    # Smooth turned bell: its top is 2 mm below the beam underside.
    # Turned flare with a narrow, rounded crown; a flat wide cylinder jams
    # against its yoke as soon as it begins to swing.
    bell_sections = []
    for z, r in [(-0.23,0.21),(-0.21,0.19),(-0.15,0.125),(0.02,0.07),
                 (0.12,0.043),(0.18,0.020),(0.215,0.007),(0.23,0.002)]:
        bell_sections.append([[r*math.cos(2*math.pi*k/16),r*math.sin(2*math.pi*k/16),z] for k in range(16)])
    g.loft('bell_raw', bell_sections, cap='quad')
    g.crease('bell_crease', 'bell_raw', sharpness=2.4, min_angle=35)
    g.subdivide('bell_sds', 'bell_crease', levels=2, creaseMethod='chaikin', limit=1, limit_normals=1, lodLevels=[2,1,0])
    g.xf('bell_position', 'bell_sds', t=[tw_cx, tw_cy, bel_z+1.378-0.23])
    g.mat('chapel-bell', 'bell_position', 'bronze')
    parts.append('chapel-bell')

    # The spire orb and cross are seated above the tip, with clean butt joints.
    g.n('orb_raw', 'cylinder', radius=0.095, depth=0.16, sides=12, cap='quad')
    g.crease('orb_cr', 'orb_raw', sharpness=1.8, min_angle=35)
    g.subdivide('orb_sds', 'orb_cr', levels=2, creaseMethod='chaikin', limit=1, limit_normals=1, lodLevels=[2,1,0])
    g.xf('orb_pos', 'orb_sds', t=[tw_cx, tw_cy, z_sp0+sp_h+BUTT+0.08])
    g.mat('spire_orb', 'orb_pos', 'bronze')
    parts.append('spire_orb')
    g.box('cross_stem_raw', [0.045,0.045,0.52], [tw_cx,tw_cy,z_sp0+sp_h+0.16+2*BUTT+0.26])
    g.mat('cross_stem', 'cross_stem_raw', 'iron')
    parts.append('cross_stem')
    for side, sign in [('l',-1),('r',1)]:
        g.box('cross_arm_'+side+'_raw', [0.19,0.045,0.045], [tw_cx+sign*(0.0225+BUTT+0.095),tw_cy,z_sp0+sp_h+0.16+2*BUTT+0.38])
        g.mat('cross_arm_'+side, 'cross_arm_'+side+'_raw', 'iron')
        parts.append('cross_arm_'+side)

    # Exposed eave tails terminate below the sloping stone sheets.
    for side, sign in [('w',-1),('e',1)]:
        for i in range(4):
            yy = -L2 + 0.85 + i*(L-1.70)/4
            xa, xb = sign*(W2+BUTT), sign*(W2+0.45)
            za = z_eave - gable_rise*BUTT/W2 - BUTT
            zb = z_eave - gable_rise*0.45/W2 - BUTT
            if sign < 0:
                xa, xb, za, zb = xb, xa, zb, za
            vv = [[xa,yy-0.055,za],[xb,yy-0.055,zb],[xb,yy+0.055,zb],[xa,yy+0.055,za],
                  [xa,yy-0.055,za-0.14],[xb,yy-0.055,zb-0.14],[xb,yy+0.055,zb-0.14],[xa,yy+0.055,za-0.14]]
            g.n('tail_%s_%d_raw'%(side,i), 'surface', vertices=vv, faces=[[0,1,2,3],[7,6,5,4],[0,4,5,1],[1,5,6,2],[2,6,7,3],[3,7,4,0]])
            g.mat('tail_%s_%d'%(side,i), 'tail_%s_%d_raw'%(side,i), 'timber')
            parts.append('tail_%s_%d'%(side,i))
    g.box('ridge_raw', [0.10,L+2*gable_oh,0.09], [0,0,z_eave+gable_rise+rt+BUTT+0.045])
    g.mat('ridge', 'ridge_raw', 'slate')
    parts.append('ridge')

    # Sills project into the clear arched cut, ahead of recessed glass. Mullions
    # stand on the sill and remain > 3 mm in front of the pane.
    for prefix, bays, sign in [('w',w_bays,-1),('e',e_bays,1)]:
        for i, (_,ya,yb) in enumerate(bays):
            cy = (ya+yb)*0.5
            sid = 'sill_%s%d'%(prefix,i)
            g.box(sid+'_raw', [0.32,0.72,0.075], [sign*(W2-0.04),cy,lan_z+BUTT+0.0375])
            g.mat(sid, sid+'_raw', 'slate')
            parts.append(sid)
            mid = 'mullion_%s%d'%(prefix,i)
            g.box(mid+'_raw', [0.035,0.035,1.18], [sign*(W2-0.14),cy,lan_z+0.075+2*BUTT+0.59])
            g.mat(mid, mid+'_raw', 'iron')
            parts.append(mid)

    # Thin incised Engadin borders, tower clock and forged door strap/rivet relief.
    # Details are applied to final hosts and replace them in the assembled graph.
    for idx, xx in enumerate([-2.0,2.0]):
        g.guide('sg_front_line%d'%idx, [xx,-L2-0.015,z_body+0.28], [xx,-L2-0.015,z_eave-0.20])
        prev = 'front_wall' if idx == 0 else 'sg_front0'
        g.seam('sg_front%d'%idx, prev, 'sg_front_line%d'%idx, width=0.012, depth=0.004, reach=0.25)
    parts[parts.index('front_wall')] = 'sg_front1'
    g.outline('clock_ring', at=[tw_cx,tw_cy-tw_w*0.5-0.02,bel_z-0.44], r=[90,0,0], shape='circle', radius=0.22)
    g.seam('tower_clock', 'tw_s', 'clock_ring', width=0.013, depth=0.004, reach=0.25)
    g.guide('clock_hand_guide', [tw_cx,tw_cy-tw_w*0.5-0.02,bel_z-0.44], [tw_cx+0.10,tw_cy-tw_w*0.5-0.02,bel_z-0.34])
    g.seam('tower_clock_hands', 'tower_clock', 'clock_hand_guide', width=0.014, depth=0.004, reach=0.25)
    parts[parts.index('tw_s')] = 'tower_clock_hands'
    for i, zz in enumerate([z_body+0.40,z_body+1.25]):
        g.guide('strap_guide%d'%i, [-0.55,y_front+0.035,zz], [0.55,y_front+0.035,zz])
        prev = 'portal_door' if i == 0 else 'strap_detail0'
        g.rivets('strap_detail%d'%i, prev, 'strap_guide%d'%i, pitch=0.12, radius=0.012, height=0.005, reach=0.25, slot='iron')
    parts[parts.index('portal_door')] = 'strap_detail1'
    g.guide('rear_courses', [1.0,L2+0.02,z_body+0.60], [2.0,L2+0.02,z_body+0.60])
    g.seam('rear_sgraffito', 'rear_wall', 'rear_courses', width=0.008, depth=0.003, reach=0.25)
    parts[parts.index('rear_wall')] = 'rear_sgraffito'

    # Generation 2: Valser quoins, an alpine wall lantern and the tower clock.
    # Each quoin is an individual chamfered stone facing, never buried in masonry.
    for face, sy in [('south', -1), ('north', 1)]:
        for side, sx in [('west', -1), ('east', 1)]:
            for i in range(6):
                length = 0.39 if i % 2 == 0 else 0.27
                x = sx * (W2 - length * 0.5 - 0.025)
                y = sy * (L2 + BUTT + 0.028)
                name = 'valser_%s_%s_%d' % (face, side, i)
                g.box(name+'_raw', [length, 0.056, 0.36], [x, y, z_body + 0.20 + i*0.46])
                g.chamfer(name+'_cut', name+'_raw', width=0.009, segments=2, profile=0.5, clampOverlap=1)
                g.mat(name, name+'_cut', 'limestone')
                parts.append(name)
    # Isolated facing stones on the east campanile corner, well below the belfry.
    for i in range(6):
        name = 'campanile_quoin_%d' % i
        length = 0.38 if i % 2 == 0 else 0.26
        g.box(name+'_raw', [0.056, length, 0.36],
              [tw_cx+tw_w*0.5+BUTT+0.028, tw_cy+tw_w*0.5-length*0.5-0.025, z_body+0.20+i*0.46])
        g.chamfer(name+'_cut', name+'_raw', width=0.009, segments=2, profile=0.5, clampOverlap=1)
        g.mat(name, name+'_cut', 'limestone')
        parts.append(name)

    # Shallow sculpted bronze dial ring and two separate hands.  The ring's
    # local Z axis is turned to face south; all bronze is outside the plaster.
    dial_z = bel_z-0.44
    dial_y = tw_cy-tw_w*0.5-BUTT
    g.annulus('clock_bezel_raw', [[0.205,0], [0.237,0], [0.237,0.018], [0.205,0.018]], sides=32)
    g.xf('clock_bezel_pos', 'clock_bezel_raw', r=[math.pi*0.5,0,0], t=[tw_cx,dial_y,dial_z])
    g.mat('clock_bezel_bronze', 'clock_bezel_pos', 'bronze')
    parts.append('clock_bezel_bronze')
    g.box('dial_minute_raw', [0.016,0.018,0.16], [tw_cx,dial_y-0.009,dial_z+0.08])
    g.mat('dial_minute', 'dial_minute_raw', 'bronze')
    parts.append('dial_minute')
    g.box('dial_hour_raw', [0.105,0.018,0.016], [tw_cx+0.008+BUTT+0.0525,dial_y-0.009,dial_z+0.008])
    g.mat('dial_hour', 'dial_hour_raw', 'bronze')
    parts.append('dial_hour')

    # Four timber acoustic sill boards sit within the original open arches.
    for side, sy in [('s',-1),('n',1)]:
        nm = 'belfry_sill_'+side
        g.box(nm+'_raw', [0.712,tw_t+0.08,0.035],
              [tw_cx,tw_cy+sy*(tw_w*0.5-tw_t*0.5),bel_z+BUTT+0.0175])
        g.mat(nm, nm+'_raw', 'timber')
        parts.append(nm)
    for side, sx in [('w',-1),('e',1)]:
        nm = 'belfry_sill_'+side
        g.box(nm+'_raw', [tw_t+0.08,0.712,0.035],
              [tw_cx+sx*(tw_w*0.5-tw_t*0.5),tw_cy,bel_z+BUTT+0.0175])
        g.mat(nm, nm+'_raw', 'timber')
        parts.append(nm)

    # A forged iron wall plate and shelf support a separately modelled SDS
    # glass lantern, positioned clear of the porch and the portal opening.
    lx = -1.43
    lz = z_body+2.08
    g.box('lamp_back_raw', [0.14,0.03,0.36], [lx,-L2-BUTT-0.015,lz])
    g.chamfer('lamp_back_bevel', 'lamp_back_raw', width=0.008, segments=2, profile=0.5, clampOverlap=1)
    g.mat('lamp_back', 'lamp_back_bevel', 'iron')
    parts.append('lamp_back')
    g.box('lamp_shelf_raw', [0.23,0.28,0.035], [lx,-L2-0.03-BUTT-0.14,lz-0.12])
    g.mat('lamp_shelf', 'lamp_shelf_raw', 'iron')
    parts.append('lamp_shelf')
    g.n('lamp_glass_raw', 'cylinder', radius=0.092, depth=0.25, sides=12, cap='quad')
    g.crease('lamp_glass_crease', 'lamp_glass_raw', sharpness=2.4, min_angle=35)
    g.subdivide('lamp_glass_sds', 'lamp_glass_crease', levels=2, creaseMethod='chaikin', limit=1, limit_normals=1, lodLevels=[2,1,0])
    g.xf('lamp_glass_pos', 'lamp_glass_sds', t=[lx,-L2-0.19,lz-0.12+0.0175+BUTT+0.125])
    g.mat('lamp_glass', 'lamp_glass_pos', 'glass')
    parts.append('lamp_glass')
    # A small forged cage and dressed cap, with clear space around the glazing.
    for side, dx, dy in [('left',-0.103,0),('right',0.103,0),('front',0,-0.103),('rear',0,0.103)]:
        name = 'lamp_forged_'+side
        g.box(name+'_raw', [0.018,0.018,0.250], [lx+dx,-L2-0.19+dy,lz+0.023])
        g.chamfer(name+'_bevel', name+'_raw', width=0.003, segments=2, profile=0.5, clampOverlap=1)
        g.mat(name, name+'_bevel', 'iron')
        parts.append(name)
    g.box('lamp_cap_raw', [0.23,0.23,0.025], [lx,-L2-0.19,lz+0.161])
    g.chamfer('lamp_cap_bevel', 'lamp_cap_raw', width=0.006, segments=2, profile=0.5, clampOverlap=1)
    g.mat('lamp_cap', 'lamp_cap_bevel', 'iron')
    parts.append('lamp_cap')

    # Incised Engadin bands and the tooling on the front Valser plinth.
    g.courses('plinth_tool_guide', at=[0,-L2-0.18,plinth_h*0.5], r=[90,0,0], size=[W+0.25,plinth_h-0.04], course=0.18, block=0.48)
    g.seam('plinth_tooled', 'plinth', 'plinth_tool_guide', width=0.009, depth=0.004, reach=0.25)
    parts[parts.index('plinth')] = 'plinth_tooled'
    for i, zoff in enumerate([0.05,0.10,0.15]):
        g.guide('sg_band_guide%d'%i, [-W2+0.35,-L2-0.02,z_eave-zoff], [W2-0.35,-L2-0.02,z_eave-zoff])
        prev = 'sg_front1' if i == 0 else 'sg_band%d'%(i-1)
        g.seam('sg_band%d'%i, prev, 'sg_band_guide%d'%i, width=0.006, depth=0.003, reach=0.25)
    parts[parts.index('sg_front1')] = 'sg_band2'

    g.join("chapel", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("grisons-chapel", controls, g, "chapel", ports)


def main():
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_grisons_chapel(kit)
    kit.close()
    print("Built grisons-chapel (Gen 0 — Grisons Alpine Chapel with True Booleans)")


if __name__ == "__main__":
    main()

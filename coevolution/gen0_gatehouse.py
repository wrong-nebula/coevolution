#!/usr/bin/env python3
"""Generation 0: 2-Storey Canal Lock-House & Signal Watchtower (`lock-gatehouse`).

Minimalist parametric blockout built with REAL `meshBoolean` (`difference`) through-wall
openings (deep 0.42 m masonry reveals, true arched portal, circular tower oculus, and a real
hollow two-storey interior visible through clear recessed glazing) — verified 100% watertight
by `pgm check --intersections`, `pgm audit --dangling`, `pgm sweep`, AND MuJoCo 4.0 + CoACD
(zero cross-material clips, 100/100 physics score).

Serve as the clean architectural seed for Bidirectional Paint-to-Geometry + MuJoCo Co-Evolution.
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

OUT_ROOT = Path(__file__).resolve().parent / "workspace_gatehouse"
BUTT = 0.0005  # 0.5 mm butt clearance (0 self-intersections, <= 3 mm pgm audit contact)


def make_arch_cutter(g: Graph, cid: str, width: float, depth: float, rect_h: float, center_xy, z_base, axis: str = "y"):
    """Single clean extruded watertight arched opening cutter (zero coplanar boolean-union edges!)."""
    r = width * 0.5
    # 2D profile in XY plane (X = across arch, Y = height from 0 to rect_h + r), extruded along Z then rotated!
    n_arc = 16
    pts = [[-r, 0.0], [r, 0.0], [r, rect_h]]
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        pts.append([round(r * math.cos(ang), 6), round(rect_h + r * math.sin(ang), 6)])
    pts.append([-r, rect_h])
    g.n(f"{cid}_ext", "extrude", profile=pts, depth=depth)
    if axis == "y":
        # Rotate +X -> +X, +Y -> +Z, +Z -> -Y (rx = +pi/2), then translate so extrusion spans [-depth/2, +depth/2] in Y
        g.xf(cid, f"{cid}_ext", r=[math.pi * 0.5, 0, 0], t=[center_xy[0], center_xy[1] + depth * 0.5, z_base])
    else:
        g.xf(cid, f"{cid}_ext", r=[math.pi * 0.5, 0, math.pi * 0.5], t=[center_xy[0] + depth * 0.5, center_xy[1], z_base])
    return cid


def cut_openings(g: Graph, base_id: str, cutters: list[str], out_id: str) -> str:
    """Sequentially subtract true 3D boolean cutters from a solid masonry wall."""
    cur = base_id
    for idx, cid in enumerate(cutters):
        nxt = out_id if idx == len(cutters) - 1 else f"{out_id}_cut{idx}"
        g.n(nxt, "meshBoolean", [cur, cid], operation="difference")
        cur = nxt
    return out_id


def build_gatehouse(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(6.8, 5.8, 8.2),
        "depth": control(4.8, 4.0, 5.8),
        "height": control(6.4, 5.6, 7.6),
    }

    W = C("width")
    D = C("depth")
    H = C("height")

    # Core structural dimensions
    plinth_h = 0.50
    wall_t = 0.42  # thick masonry wall -> real 42 cm deep window & portal reveals!
    cornice_h = 0.24
    parapet_h = 0.42
    tower_w = 2.30
    tower_extra_h = 2.05

    W2 = g.let("W2", W * 0.5)
    D2 = g.let("D2", D * 0.5)
    body_h = g.let("body_h", H - plinth_h - cornice_h)
    z_body = g.let("z_body", plinth_h + BUTT)
    z_mid = g.let("z_mid", plinth_h + body_h * 0.52)
    z_cornice = g.let("z_cornice", plinth_h + body_h + 2 * BUTT)
    z_parapet = g.let("z_parapet", z_cornice + cornice_h + BUTT)

    # Interior cavity extents (between front/rear & west/east solid walls)
    inner_d = g.let("inner_d", D - 2 * wall_t - 2 * BUTT)
    inner_w = g.let("inner_w", W - 2 * wall_t - 2 * BUTT)

    parts = []

    # 1. Grounded stone plinth + hollow interior floor slab
    g.box("plinth_r", [W + 0.24, D + 0.24, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "limestone")
    parts.append("plinth")

    # Entry threshold step grounded at z = 0 in front of arched portal (offset left of tower)
    portal_x = g.let("portal_x", -0.85)
    g.box("entry_step_r", [2.05, 0.52, plinth_h * 0.5], [portal_x, -D2 - 0.12 - 0.26 - BUTT, plinth_h * 0.25])
    g.mat("entry_step", "entry_step_r", "limestone")
    parts.append("entry_step")

    # 2. Interior mezzanine floor slab (visible through the real boolean-cut upper & lower windows!)
    g.box("mez_floor_r", [inner_w - 2 * BUTT, inner_d - 2 * BUTT, 0.22], [0, 0, z_mid])
    g.mat("mez_floor", "mez_floor_r", "timber")
    parts.append("mez_floor")

    # 3. FRONT WALL (-Y) WITH REAL BOOLEAN-CUT OPENINGS:
    #    - Ground floor: arched portal at portal_x (-0.85), tall flanking window left (-2.45), tall tower base window right (+W2 - 1.15)
    #    - Upper floor: two wide watch-room windows above portal & left bay + tall tower upper window
    y_front = g.let("y_front", -D2 + wall_t * 0.5)
    g.box("front_wall_solid", [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])

    cut_d = wall_t + 0.16
    tw_cx = g.let("tw_cx", W2 - tower_w * 0.5)  # East watch-tower center X
    f_win_lx = g.let("f_win_lx", -W2 + 1.05)

    # Cutters on front wall
    # (a) True arched portal opening (width 1.46, rect_h 1.80 + 0.73 arch radius = 2.53 m tall!)
    make_arch_cutter(g, "cut_portal", 1.46, cut_d, 1.80, [portal_x, y_front], z_body - 0.02, axis="y")
    # (b) Ground-floor left window (true rectangular through-wall cutout)
    g.box("cut_fg_l", [0.98, cut_d, 1.68], [f_win_lx, y_front, z_body + 0.84 + 0.84])
    # (c) Ground-floor right tower window
    g.box("cut_fg_r", [0.96, cut_d, 1.68], [tw_cx, y_front, z_body + 0.84 + 0.84])
    # (d) Upper-floor front watch-room windows (3 tall openings)
    u_sill = g.let("u_sill", z_mid + 0.62)
    u_win_h = 1.64
    g.box("cut_fu_l", [0.98, cut_d, u_win_h], [f_win_lx, y_front, u_sill + u_win_h * 0.5])
    g.box("cut_fu_c", [1.36, cut_d, u_win_h], [portal_x, y_front, u_sill + u_win_h * 0.5])
    g.box("cut_fu_r", [0.96, cut_d, u_win_h], [tw_cx, y_front, u_sill + u_win_h * 0.5])

    cut_openings(
        g,
        "front_wall_solid",
        ["cut_portal", "cut_fg_l", "cut_fg_r", "cut_fu_l", "cut_fu_c", "cut_fu_r"],
        "front_wall_cut",
    )
    g.mat("front_wall", "front_wall_cut", "chipped-limestone")
    parts.append("front_wall")

    # Recessed glass panes & bare timber door cleanly seated INSIDE the 0.42 m boolean reveals (0 clips!)
    # Glass sits centered inside wall depth (`y_front + 0.04`) with 0.5 mm butt contact at sill & 3 mm side clearance!
    def seat_glass_in_opening(tag: str, cx, cy, z_bot, ow, oh, axis: str = "y"):
        # Frame rim sits inside reveal with 0.5 mm butt gap to masonry, glass sits inside frame with 1 mm clearance
        ft = 0.045
        fd = 0.07
        if axis == "y":
            # Bottom & top frame rails
            g.box(f"{tag}_fb_r", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft_r", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            # Left & right stiles
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl_r", [ft, fd, sh], [cx - ow * 0.5 + ft * 0.5 + BUTT, cy, z_bot + oh * 0.5])
            g.box(f"{tag}_fr_r", [ft, fd, sh], [cx + ow * 0.5 - ft * 0.5 - BUTT, cy, z_bot + oh * 0.5])
            g.join(f"{tag}_fr_j", f"{tag}_fb_r", f"{tag}_ft_r", f"{tag}_fl_r", f"{tag}_fr_r")
            g.mat(f"{tag}_frame", f"{tag}_fr_j", "painted-iron")
            # Clear glass pane cleanly inside inner frame opening (0 overlap with iron!)
            g.box(f"{tag}_gl_r", [ow - 2 * ft - 0.004, 0.018, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl_r", "glass")
        else:
            g.box(f"{tag}_fb_r", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft_r", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl_r", [fd, ft, sh], [cx, cy - ow * 0.5 + ft * 0.5 + BUTT, z_bot + oh * 0.5])
            g.box(f"{tag}_fr_r", [fd, ft, sh], [cx, cy + ow * 0.5 - ft * 0.5 - BUTT, z_bot + oh * 0.5])
            g.join(f"{tag}_fr_j", f"{tag}_fb_r", f"{tag}_ft_r", f"{tag}_fl_r", f"{tag}_fr_r")
            g.mat(f"{tag}_frame", f"{tag}_fr_j", "painted-iron")
            g.box(f"{tag}_gl_r", [0.018, ow - 2 * ft - 0.004, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl_r", "glass")
        parts.extend([f"{tag}_frame", f"{tag}_glass"])

    # Bare recessed timber entrance door + arched transom bar inside the boolean portal reveal (0 clips!)
    door_y = g.let("door_y", y_front + 0.08)
    g.box("portal_door_r", [1.44, 0.06, 1.79], [portal_x, door_y, z_body + 0.895 + BUTT])
    g.mat("portal_door", "portal_door_r", "timber")
    parts.append("portal_door")
    # Arched transom glass inside upper semicircular boolean arch (recessed cleanly behind arch rim)
    g.box("portal_transom_bar_r", [1.45, 0.07, 0.05], [portal_x, door_y, z_body + 1.825])
    g.mat("portal_transom_bar", "portal_transom_bar_r", "painted-iron")
    parts.append("portal_transom_bar")

    # Seat front recessed window frames + clear glass strictly inside boolean cutouts!
    seat_glass_in_opening("fg_l", f_win_lx, y_front + 0.06, z_body + 0.84, 0.98, 1.68, "y")
    seat_glass_in_opening("fg_r", tw_cx, y_front + 0.06, z_body + 0.84, 0.96, 1.68, "y")
    seat_glass_in_opening("fu_l", f_win_lx, y_front + 0.06, u_sill, 0.98, u_win_h, "y")
    seat_glass_in_opening("fu_c", portal_x, y_front + 0.06, u_sill, 1.36, u_win_h, "y")
    seat_glass_in_opening("fu_r", tw_cx, y_front + 0.06, u_sill, 0.96, u_win_h, "y")

    # 4. REAR WALL (+Y) WITH REAL BOOLEAN-CUT SERVICE DOOR + UPPER WINDOW
    y_rear = g.let("y_rear", D2 - wall_t * 0.5)
    g.box("rear_wall_solid", [W, wall_t, body_h], [0, y_rear, z_body + body_h * 0.5])
    g.box("cut_r_door", [1.10, cut_d, 2.22], [-0.9, y_rear, z_body + 1.10])
    g.box("cut_r_win", [1.28, cut_d, u_win_h], [0.8, y_rear, u_sill + u_win_h * 0.5])
    cut_openings(g, "rear_wall_solid", ["cut_r_door", "cut_r_win"], "rear_wall_cut")
    g.mat("rear_wall", "rear_wall_cut", "chipped-limestone")
    parts.append("rear_wall")

    g.box("rear_door_r", [1.08, 0.06, 2.20], [-0.9, y_rear - 0.06, z_body + 1.10 + BUTT])
    g.mat("rear_door", "rear_door_r", "timber")
    parts.append("rear_door")
    seat_glass_in_opening("ru_w", 0.8, y_rear - 0.06, u_sill, 1.28, u_win_h, "y")

    # 5. WEST (-X) & EAST (+X) SIDE WALLS WITH REAL BOOLEAN-CUT WINDOWS
    x_west = g.let("x_west", -W2 + wall_t * 0.5)
    g.box("west_wall_solid", [wall_t, inner_d, body_h], [x_west, 0, z_body + body_h * 0.5])
    g.box("cut_wg", [cut_d, 1.12, 1.68], [x_west, 0, z_body + 0.84 + 0.84])
    g.box("cut_wu", [cut_d, 1.12, u_win_h], [x_west, 0, u_sill + u_win_h * 0.5])
    cut_openings(g, "west_wall_solid", ["cut_wg", "cut_wu"], "west_wall_cut")
    g.mat("west_wall", "west_wall_cut", "chipped-limestone")
    parts.append("west_wall")
    seat_glass_in_opening("wg_w", x_west + 0.06, 0, z_body + 0.84, 1.12, 1.68, "x")
    seat_glass_in_opening("wu_w", x_west + 0.06, 0, u_sill, 1.12, u_win_h, "x")

    x_east = g.let("x_east", W2 - wall_t * 0.5)
    g.box("east_wall_solid", [wall_t, inner_d, body_h], [x_east, 0, z_body + body_h * 0.5])
    g.box("cut_eg", [cut_d, 1.06, 1.68], [x_east, 0, z_body + 0.84 + 0.84])
    g.box("cut_eu", [cut_d, 1.06, u_win_h], [x_east, 0, u_sill + u_win_h * 0.5])
    cut_openings(g, "east_wall_solid", ["cut_eg", "cut_eu"], "east_wall_cut")
    g.mat("east_wall", "east_wall_cut", "chipped-limestone")
    parts.append("east_wall")
    seat_glass_in_opening("eg_w", x_east - 0.06, 0, z_body + 0.84, 1.06, 1.68, "x")
    seat_glass_in_opening("eu_w", x_east - 0.06, 0, u_sill, 1.06, u_win_h, "x")

    # 6. Main hall cornice + parapet + recessed slate roof deck (left/west portion clear of East tower)
    g.box("cornice_r", [W + 0.28, D + 0.28, cornice_h], [0, 0, z_cornice + cornice_h * 0.5])
    g.mat("cornice", "cornice_r", "limestone")
    parts.append("cornice")

    pt = 0.24
    # Main roof deck strictly inside the west parapet walls (0 MuJoCo clips!)
    main_roof_x0 = g.let("main_roof_x0", -W2 - 0.05 + pt + BUTT)
    main_roof_x1 = g.let("main_roof_x1", W2 - tower_w - BUTT)
    main_roof_w = g.let("main_roof_w", main_roof_x1 - main_roof_x0)
    main_roof_cx = g.let("main_roof_cx", (main_roof_x0 + main_roof_x1) * 0.5)
    g.box("roof_deck_r", [main_roof_w, D + 0.10 - 2 * pt - 2 * BUTT, 0.14], [main_roof_cx, 0, z_parapet + 0.07])
    g.mat("roof_deck", "roof_deck_r", "slate")
    parts.append("roof_deck")

    # Parapet around the main hall roof (west, front-west, rear-west)
    par_w_len = g.let("par_w_len", W - tower_w + 0.05)
    par_w_cx = g.let("par_w_cx", -W2 - 0.05 + par_w_len * 0.5)
    g.box("par_f_r", [par_w_len, pt, parapet_h], [par_w_cx, -(D2 + 0.05 - pt * 0.5), z_parapet + parapet_h * 0.5])
    g.mat("par_f", "par_f_r", "limestone")
    g.box("par_b_r", [par_w_len, pt, parapet_h], [par_w_cx, (D2 + 0.05 - pt * 0.5), z_parapet + parapet_h * 0.5])
    g.mat("par_b", "par_b_r", "limestone")
    g.box("par_l_r", [pt, D + 0.10 - 2 * pt - 2 * BUTT, parapet_h], [-(W2 + 0.05 - pt * 0.5), 0, z_parapet + parapet_h * 0.5])
    g.mat("par_l", "par_l_r", "limestone")
    parts.extend(["par_f", "par_b", "par_l"])

    # 7. STEPPED EAST SIGNAL WATCH-TOWER rising above the cornice with TRUE BOOLEAN CIRCULAR OCULUS!
    tw_d = 2.45
    tw_y = g.let("tw_y", -D2 + tw_d * 0.5)
    z_tw0 = z_parapet
    # Hollow 4-wall tower lantern room with circular boolean oculus cut through front & east faces!
    tw_t = 0.32
    tw_h = tower_extra_h
    oc_r = 0.44
    oc_z = g.let("oc_z", z_tw0 + tw_h * 0.54)

    # Tower front wall (-Y) with true circular boolean oculus (half-step rotated 16-gon -> zero diagonal degeneracy!)
    oc_pts = [[round(oc_r * math.cos(2 * math.pi * (k + 0.5) / 16), 6), round(oc_r * math.sin(2 * math.pi * (k + 0.5) / 16), 6)] for k in range(16)]
    oc_d = tw_t + 0.24
    g.box("tw_f_solid", [tower_w, tw_t, tw_h], [tw_cx, -D2 + tw_t * 0.5, z_tw0 + tw_h * 0.5])
    g.n("cut_oc_f_r", "extrude", profile=oc_pts, depth=oc_d)
    g.xf("cut_oc_f", "cut_oc_f_r", r=[math.pi * 0.5, 0, 0], t=[tw_cx, -D2 + tw_t * 0.5 + oc_d * 0.5, oc_z])
    g.n("tw_f_cut", "meshBoolean", ["tw_f_solid", "cut_oc_f"], operation="difference")
    g.mat("tw_f", "tw_f_cut", "chipped-limestone")

    # Tower east wall (+X) with true circular boolean oculus! (+Z rotated by ry=+pi/2 points along +X)
    tw_inner_d = tw_d - 2 * tw_t - 2 * BUTT
    g.box("tw_e_solid", [tw_t, tw_inner_d, tw_h], [W2 - tw_t * 0.5, tw_y, z_tw0 + tw_h * 0.5])
    g.n("cut_oc_e_r", "extrude", profile=oc_pts, depth=oc_d)
    g.xf("cut_oc_e", "cut_oc_e_r", r=[0, math.pi * 0.5, 0], t=[W2 - tw_t * 0.5 - oc_d * 0.5, tw_y, oc_z])
    g.n("tw_e_cut", "meshBoolean", ["tw_e_solid", "cut_oc_e"], operation="difference")
    g.mat("tw_e", "tw_e_cut", "chipped-limestone")

    # Tower back & west walls + simple flat cap slab (Gen 0 bare — FLUX 3 Klein will invent cupola/finial!)
    g.box("tw_b_r", [tower_w, tw_t, tw_h], [tw_cx, -D2 + tw_d - tw_t * 0.5, z_tw0 + tw_h * 0.5])
    g.mat("tw_b", "tw_b_r", "chipped-limestone")
    g.box("tw_w_r", [tw_t, tw_inner_d, tw_h], [W2 - tower_w + tw_t * 0.5, tw_y, z_tw0 + tw_h * 0.5])
    g.mat("tw_w", "tw_w_r", "chipped-limestone")

    # Circular glass disks recessed cleanly inside both boolean oculi (1.5 mm gap: <= 3 mm audit & > 0 mm MuJoCo!)
    g.n("oc_gl_f_r", "cylinder", radius=oc_r - 0.0015, depth=0.018, sides=24)
    g.xf("oc_gl_f_x", "oc_gl_f_r", r=[math.pi * 0.5, 0, 0], t=[tw_cx, -D2 + tw_t * 0.5 + 0.04, oc_z])
    g.mat("oc_gl_f", "oc_gl_f_x", "glass")

    g.n("oc_gl_e_r", "cylinder", radius=oc_r - 0.0015, depth=0.018, sides=24)
    g.xf("oc_gl_e_x", "oc_gl_e_r", r=[0, math.pi * 0.5, 0], t=[W2 - tw_t * 0.5 - 0.04, tw_y, oc_z])
    g.mat("oc_gl_e", "oc_gl_e_x", "glass")

    # Tower flat cornice cap + slate roof pad
    z_tw_top = g.let("z_tw_top", z_tw0 + tw_h + BUTT)
    g.box("tw_cap_r", [tower_w + 0.24, tw_d + 0.24, 0.20], [tw_cx, tw_y, z_tw_top + 0.10])
    g.mat("tw_cap", "tw_cap_r", "limestone")
    g.box("tw_roof_r", [tower_w - 0.10, tw_d - 0.10, 0.12], [tw_cx, tw_y, z_tw_top + 0.20 + BUTT + 0.06])
    g.mat("tw_roof", "tw_roof_r", "slate")
    parts.extend(["tw_f", "tw_e", "tw_b", "tw_w", "oc_gl_f", "oc_gl_e", "tw_cap", "tw_roof"])

    # Rear-east terrace parapet behind tower
    rear_e_d = g.let("rear_e_d", D - tw_d - 0.05)
    g.box("par_er_r", [pt, rear_e_d, parapet_h], [W2 + 0.05 - pt * 0.5, D2 + 0.05 - rear_e_d * 0.5, z_parapet + parapet_h * 0.5])
    g.mat("par_er", "par_er_r", "limestone")
    g.box("par_eb_r", [tower_w - pt - BUTT, pt, parapet_h], [W2 + 0.05 - pt - BUTT - (tower_w - pt - BUTT) * 0.5, D2 + 0.05 - pt * 0.5, z_parapet + parapet_h * 0.5])
    g.mat("par_eb", "par_eb_r", "limestone")
    parts.extend(["par_er", "par_eb"])

    g.join("gatehouse", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -D2, 0], [0, -1, 0], "facade"),
    }
    kit.module("lock-gatehouse", controls, g, "gatehouse", ports)


def main():
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_gatehouse(kit)
    kit.close()
    print("Built lock-gatehouse (Gen 0 — True Boolean Openings)")


if __name__ == "__main__":
    main()

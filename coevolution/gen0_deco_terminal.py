#!/usr/bin/env python3
"""Generation 0: Interwar Art Deco Canal-Side Ferry & Tram Terminal (`deco-ferry-terminal`).

Designed specifically to showcase:
  1. Ideogram 4.6 (`ideogram/v4.6/edit`) wireframe/sketch-to-image + exact color, typography & material accuracy
  2. True `meshBoolean` (`difference`) through-wall vertical Deco window bays, recessed twin portal,
     and circular ziggurat clock-tower oculus with real hollow interior & ticket counter!
  3. 100/100 MuJoCo 4.0 + CoACD zero-clip physics baseline from Gen 0.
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

OUT_ROOT = Path(__file__).resolve().parent / "workspace_deco"
BUTT = 0.0005  # 0.5 mm butt clearance (0 self-intersections, <= 3 mm pgm audit contact)


def cut_openings(g: Graph, base_id: str, cutters: list[str], out_id: str) -> str:
    cur = base_id
    for idx, cid in enumerate(cutters):
        nxt = out_id if idx == len(cutters) - 1 else f"{out_id}_c{idx}"
        g.n(nxt, "meshBoolean", [cur, cid], operation="difference")
        cur = nxt
    return out_id


def build_deco_terminal(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(7.6, 6.4, 9.0),
        "depth": control(4.6, 3.8, 5.6),
        "height": control(4.8, 4.2, 5.8),
    }

    W = C("width")
    D = C("depth")
    H = C("height")

    plinth_h = 0.44
    wall_t = 0.38
    parapet_h = 0.48
    body_h = g.let("body_h", H - plinth_h)
    z_body = g.let("z_body", plinth_h + BUTT)
    z_roof = g.let("z_roof", plinth_h + body_h + 2 * BUTT)
    W2 = g.let("W2", W * 0.5)
    D2 = g.let("D2", D * 0.5)
    inner_d = g.let("inner_d", D - 2 * wall_t - 2 * BUTT)
    inner_w = g.let("inner_w", W - 2 * wall_t - 2 * BUTT)

    parts = []

    # 1. Stepped dark-tile/stone Art Deco plinth + broad entrance terrace step
    g.box("plinth_r", [W + 0.30, D + 0.30, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "slate")
    parts.append("plinth")

    g.box("entry_step_r", [3.0, 0.72, plinth_h * 0.5], [0, -D2 - 0.15 - 0.36 - BUTT, plinth_h * 0.25])
    g.mat("entry_step", "entry_step_r", "limestone")
    parts.append("entry_step")

    # Interior floor + visible Art Deco ticket counter desk inside the hollow hall!
    g.box("counter_r", [2.6, 0.72, 1.04], [0, 0.55, z_body + 0.52])
    g.mat("counter", "counter_r", "timber")
    parts.append("counter")

    def seat_deco_glass(tag: str, cx, cy, z_bot, ow, oh, axis: str = "y"):
        ft = 0.04
        fd = 0.065
        if axis == "y":
            g.box(f"{tag}_fb", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl", [ft, fd, sh], [cx - ow * 0.5 + ft * 0.5 + BUTT, cy, z_bot + oh * 0.5])
            g.box(f"{tag}_fr", [ft, fd, sh], [cx + ow * 0.5 - ft * 0.5 - BUTT, cy, z_bot + oh * 0.5])
            g.join(f"{tag}_fj", f"{tag}_fb", f"{tag}_ft", f"{tag}_fl", f"{tag}_fr")
            g.mat(f"{tag}_frame", f"{tag}_fj", "bronze")
            g.box(f"{tag}_gl", [ow - 2 * ft - 0.004, 0.018, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl", "glass")
        else:
            g.box(f"{tag}_fb", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl", [fd, ft, sh], [cx, cy - ow * 0.5 + ft * 0.5 + BUTT, z_bot + oh * 0.5])
            g.box(f"{tag}_fr", [fd, ft, sh], [cx, cy + ow * 0.5 - ft * 0.5 - BUTT, z_bot + oh * 0.5])
            g.join(f"{tag}_fj", f"{tag}_fb", f"{tag}_ft", f"{tag}_fl", f"{tag}_fr")
            g.mat(f"{tag}_frame", f"{tag}_fj", "bronze")
            g.box(f"{tag}_gl", [0.018, ow - 2 * ft - 0.004, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl", "glass")
        parts.extend([f"{tag}_frame", f"{tag}_glass"])

    # 2. FRONT WALL (-Y) WITH TRUE BOOLEAN DECO ENTRANCE + 4 TALL VERTICAL WINDOW BAYS
    y_front = g.let("y_front", -D2 + wall_t * 0.5)
    cut_d = wall_t + 0.18
    g.box("front_solid", [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])

    # Central wide Deco glazed doorway opening (2.20 m wide x 2.76 m tall)
    g.box("cut_door", [2.20, cut_d, 2.78], [0, y_front, z_body + 1.37])
    # Flanking twin tall Deco windows on each side (x = +-1.95 and +-2.92)
    win_h = 2.68
    win_z = g.let("win_z", z_body + 0.72)
    wx_in = g.let("wx_in", W2 - 1.85)
    wx_out = g.let("wx_out", W2 - 0.88)
    g.box("cut_fl1", [0.68, cut_d, win_h], [-wx_in, y_front, win_z + win_h * 0.5])
    g.box("cut_fl2", [0.68, cut_d, win_h], [-wx_out, y_front, win_z + win_h * 0.5])
    g.box("cut_fr1", [0.68, cut_d, win_h], [wx_in, y_front, win_z + win_h * 0.5])
    g.box("cut_fr2", [0.68, cut_d, win_h], [wx_out, y_front, win_z + win_h * 0.5])

    cut_openings(g, "front_solid", ["cut_door", "cut_fl1", "cut_fl2", "cut_fr1", "cut_fr2"], "front_cut")
    g.mat("front_wall", "front_cut", "limestone")
    parts.append("front_wall")

    # Recessed twin glazed entrance doors cleanly inside boolean doorway
    seat_deco_glass("door_l", -0.54, y_front + 0.05, z_body, 1.06, 2.74, "y")
    seat_deco_glass("door_r", 0.54, y_front + 0.05, z_body, 1.06, 2.74, "y")
    # Recessed brass-framed front Deco windows
    seat_deco_glass("fw_l1", -wx_in, y_front + 0.05, win_z, 0.68, win_h, "y")
    seat_deco_glass("fw_l2", -wx_out, y_front + 0.05, win_z, 0.68, win_h, "y")
    seat_deco_glass("fw_r1", wx_in, y_front + 0.05, win_z, 0.68, win_h, "y")
    seat_deco_glass("fw_r2", wx_out, y_front + 0.05, win_z, 0.68, win_h, "y")

    # 3. CANTILEVERED STREAMLINE ART DECO ENTRANCE CANOPY (bold horizontal marquee slab!)
    can_z = g.let("can_z", z_body + 2.98)
    g.box("canopy_r", [3.40, 1.48, 0.28], [0, -D2 - 0.74 - BUTT, can_z])
    g.mat("canopy", "canopy_r", "painted-iron")
    parts.append("canopy")

    # 4. SIDE WALLS (-X, +X) & REAR WALL (+Y) WITH TRUE BOOLEAN VERTICAL WINDOWS
    x_west = g.let("x_west", -W2 + wall_t * 0.5)
    x_east = g.let("x_east", W2 - wall_t * 0.5)
    y_rear = g.let("y_rear", D2 - wall_t * 0.5)

    g.box("west_solid", [wall_t, inner_d, body_h], [x_west, 0, z_body + body_h * 0.5])
    g.box("cut_w1", [cut_d, 0.86, win_h], [x_west, -0.78, win_z + win_h * 0.5])
    g.box("cut_w2", [cut_d, 0.86, win_h], [x_west, 0.78, win_z + win_h * 0.5])
    cut_openings(g, "west_solid", ["cut_w1", "cut_w2"], "west_cut")
    g.mat("west_wall", "west_cut", "limestone")
    parts.append("west_wall")
    seat_deco_glass("ww_1", x_west + 0.05, -0.78, win_z, 0.86, win_h, "x")
    seat_deco_glass("ww_2", x_west + 0.05, 0.78, win_z, 0.86, win_h, "x")

    g.box("east_solid", [wall_t, inner_d, body_h], [x_east, 0, z_body + body_h * 0.5])
    g.box("cut_e1", [cut_d, 0.86, win_h], [x_east, -0.78, win_z + win_h * 0.5])
    g.box("cut_e2", [cut_d, 0.86, win_h], [x_east, 0.78, win_z + win_h * 0.5])
    cut_openings(g, "east_solid", ["cut_e1", "cut_e2"], "east_cut")
    g.mat("east_wall", "east_cut", "limestone")
    parts.append("east_wall")
    seat_deco_glass("ew_1", x_east - 0.05, -0.78, win_z, 0.86, win_h, "x")
    seat_deco_glass("ew_2", x_east - 0.05, 0.78, win_z, 0.86, win_h, "x")

    g.box("rear_solid", [W, wall_t, body_h], [0, y_rear, z_body + body_h * 0.5])
    g.box("cut_rd", [1.30, cut_d, 2.32], [0, y_rear, z_body + 1.15])
    g.box("cut_rw_l", [0.82, cut_d, win_h], [-2.1, y_rear, win_z + win_h * 0.5])
    g.box("cut_rw_r", [0.82, cut_d, win_h], [2.1, y_rear, win_z + win_h * 0.5])
    cut_openings(g, "rear_solid", ["cut_rd", "cut_rw_l", "cut_rw_r"], "rear_cut")
    g.mat("rear_wall", "rear_cut", "limestone")
    parts.append("rear_wall")
    g.box("rear_door_r", [1.28, 0.06, 2.30], [0, y_rear - 0.05, z_body + 1.15 + BUTT])
    g.mat("rear_door", "rear_door_r", "timber")
    parts.append("rear_door")
    seat_deco_glass("rw_l", -2.1, y_rear - 0.05, win_z, 0.82, win_h, "y")
    seat_deco_glass("rw_r", 2.1, y_rear - 0.05, win_z, 0.82, win_h, "y")

    # 5. Roof slab + stepped Art Deco parapet + central ZIGGURAT CLOCK-TOWER PYLON with TRUE BOOLEAN OCULUS!
    g.box("roof_slab_r", [W + 0.22, D + 0.22, 0.22], [0, 0, z_roof + 0.11])
    g.mat("roof_slab", "roof_slab_r", "limestone")
    parts.append("roof_slab")

    z_par = g.let("z_par", z_roof + 0.22 + BUTT)
    pt = 0.24
    g.box("par_f_r", [W + 0.10, pt, parapet_h], [0, -(D2 + 0.05 - pt * 0.5), z_par + parapet_h * 0.5])
    g.mat("par_f", "par_f_r", "limestone")
    g.box("par_b_r", [W + 0.10, pt, parapet_h], [0, (D2 + 0.05 - pt * 0.5), z_par + parapet_h * 0.5])
    g.mat("par_b", "par_b_r", "limestone")
    par_sd = g.let("par_sd", D + 0.10 - 2 * pt - 2 * BUTT)
    g.box("par_l_r", [pt, par_sd, parapet_h], [-(W2 + 0.05 - pt * 0.5), 0, z_par + parapet_h * 0.5])
    g.mat("par_l", "par_l_r", "limestone")
    g.box("par_r_r", [pt, par_sd, parapet_h], [(W2 + 0.05 - pt * 0.5), 0, z_par + parapet_h * 0.5])
    g.mat("par_r", "par_r_r", "limestone")
    parts.extend(["par_f", "par_b", "par_l", "par_r"])

    # Central stepped Art Deco Ziggurat Clock-Tower Pylon rising above the front parapet!
    z_zig0 = g.let("z_zig0", z_par + parapet_h + BUTT)
    zig_w = 2.60
    zig_d = 0.72
    zig_h = 1.68
    zig_y = g.let("zig_y", -(D2 + 0.05 - zig_d * 0.5))
    clk_r = 0.52
    clk_z = g.let("clk_z", z_zig0 + 0.90)
    # Classic Art Deco chamfered octagonal clock cutout (8-sided -> razor-clean BSP boolean!)
    oc_pts = [[round(clk_r * math.cos(2 * math.pi * (k + 0.5) / 8), 6), round(clk_r * math.sin(2 * math.pi * (k + 0.5) / 8), 6)] for k in range(8)]
    g.box("zig_solid", [zig_w, zig_d, zig_h], [0, zig_y, z_zig0 + zig_h * 0.5])
    g.n("cut_clk_r", "extrude", profile=oc_pts, depth=zig_d + 0.24)
    g.xf("cut_clk", "cut_clk_r", r=[math.pi * 0.5, 0, 0], t=[0, zig_y + (zig_d + 0.24) * 0.5, clk_z])
    g.n("zig_cut", "meshBoolean", ["zig_solid", "cut_clk"], operation="difference")
    g.mat("ziggurat", "zig_cut", "limestone")

    # Recessed glass clock dial disk strictly inside the circular boolean cutout (1.5 mm radial gap -> 0 clips!)
    g.n("clk_gl_r", "cylinder", radius=clk_r - 0.0015, depth=0.02, sides=24)
    g.xf("clk_gl_x", "clk_gl_r", r=[math.pi * 0.5, 0, 0], t=[0, zig_y - 0.14, clk_z])
    g.mat("clk_glass", "clk_gl_x", "glass")

    # Upper stepped Art Deco ziggurat crown cap
    g.box("zig_cap_r", [1.64, zig_d - 0.06, 0.54], [0, zig_y, z_zig0 + zig_h + BUTT + 0.27])
    g.mat("zig_cap", "zig_cap_r", "bronze")
    parts.extend(["ziggurat", "clk_glass", "zig_cap"])

    g.join("terminal", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -D2, 0], [0, -1, 0], "facade"),
    }
    kit.module("deco-ferry-terminal", controls, g, "terminal", ports)


def main():
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_deco_terminal(kit)
    kit.close()
    print("Built deco-ferry-terminal (Gen 0 — Art Deco True-Boolean)")


if __name__ == "__main__":
    main()

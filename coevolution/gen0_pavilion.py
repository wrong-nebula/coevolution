#!/usr/bin/env python3
"""Generation 0: Deliberately Minimalist Canal-Side Customs Pavilion Blockout.

Built with procgen's kitlib DSL (Workmanship of Certainty — clean, watertight,
zero self-intersections, zero dangling parts, zero ornament/details).

This bare architectural massing is the seed for Bidirectional "Paint-to-Geometry"
Co-Evolution: Potemkin + FLUX 3 Klein (Workmanship of Risk) will paint rich
architectural relief, awnings, brackets, quoins, plaques, lanterns, and courses
onto it; MoGe-2 normal residuals + silhouette overhangs will localize those
inventions in 3D and feed them BACK into this parametric builder!
"""
from __future__ import annotations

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

OUT_ROOT = Path(__file__).resolve().parent / "workspace"
BUTT = 0.0005  # 0.5 mm butt-clearance invariant (0 self-intersections, <= 3 mm audit contact)


def build_pavilion(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(6.0, 4.8, 7.6),
        "depth": control(4.6, 3.8, 5.8),
        "height": control(4.2, 3.6, 5.2),
    }

    W = C("width")
    D = C("depth")
    H = C("height")

    # Derived dimensions
    plinth_h = 0.45
    wall_t = 0.34
    cornice_h = 0.24
    parapet_h = 0.36
    body_h = g.let("body_h", H - plinth_h - cornice_h)
    z_body = g.let("z_body", plinth_h + BUTT)
    z_cornice = g.let("z_cornice", plinth_h + body_h + 2 * BUTT)
    z_parapet = g.let("z_parapet", z_cornice + cornice_h + BUTT)

    W2 = g.let("W2", W * 0.5)
    D2 = g.let("D2", D * 0.5)
    inner_w = g.let("inner_w", W - 2 * wall_t - 2 * BUTT)
    inner_d = g.let("inner_d", D - 2 * wall_t - 2 * BUTT)

    parts = []

    # 1. Stepped stone plinth (grounded at z = 0)
    g.box("plinth_raw", [W + 0.24, D + 0.24, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_raw", "limestone")
    parts.append("plinth")

    # 2. Front wall (-Y) with bare rectangular entrance opening & two flanking window recesses
    #    Keep construction cleanly modular so future generations can add surrounds, brackets,
    #    awnings, quoins, relief friezes, and 0x8007 masonry courses directly onto known wall planes!
    door_w = 1.44
    door_h = 2.48
    win_w = 0.96
    win_h = 1.48
    win_sill_z = g.let("win_sill_z", z_body + 0.88)
    win_x = g.let("win_x", W2 - 1.12)
    y_front = g.let("y_front", -D2 + wall_t * 0.5)

    # Front wall: solid main masonry slab + recessed dark backing for door & flanking windows
    # (Clean unbroken front plane at y = -D2 so Gen-0 is unmistakably bare and MoGe-2 sees pure flat plane)
    g.box("front_wall_raw", [W, wall_t, body_h], [0, y_front, z_body + body_h * 0.5])
    g.mat("front_wall", "front_wall_raw", "chipped-limestone")
    parts.append("front_wall")

    # Shallow entrance door slab seated proudly 0.04m on front face (bare timber door + bare transom glass)
    g.box("door_frame_raw", [door_w + 0.14, 0.08, door_h + 0.08], [0, -D2 - 0.04 - BUTT, z_body + (door_h + 0.08) * 0.5])
    g.mat("door_frame", "door_frame_raw", "limestone")
    parts.append("door_frame")

    g.box("door_leaf_raw", [door_w - 0.06, 0.05, door_h - 0.52], [0, -D2 - 0.085 - 2 * BUTT, z_body + (door_h - 0.52) * 0.5])
    g.mat("door_leaf", "door_leaf_raw", "timber")
    parts.append("door_leaf")

    g.box("door_transom_raw", [door_w - 0.08, 0.04, 0.42], [0, -D2 - 0.085 - 2 * BUTT, z_body + door_h - 0.25])
    g.mat("door_transom", "door_transom_raw", "glass")
    parts.append("door_transom")

    # Front entry step grounded at z = 0
    g.box("entry_step_raw", [door_w + 0.48, 0.46, plinth_h * 0.5], [0, -D2 - 0.12 - 0.23 - BUTT, plinth_h * 0.25])
    g.mat("entry_step", "entry_step_raw", "limestone")
    parts.append("entry_step")

    # Two bare front flanking window blocks (plain frame + plain glazing, no surrounds/sills/brackets yet)
    for tag, sx in (("L", -1), ("R", 1)):
        wx = g.let(f"fwin_x_{tag}", win_x * sx)
        g.box(f"fwin_fr_{tag}_r", [win_w + 0.10, 0.07, win_h + 0.10], [wx, -D2 - 0.035 - BUTT, win_sill_z + win_h * 0.5])
        g.mat(f"fwin_fr_{tag}", f"fwin_fr_{tag}_r", "painted-iron")
        parts.append(f"fwin_fr_{tag}")
        g.box(f"fwin_gl_{tag}_r", [win_w - 0.04, 0.03, win_h - 0.04], [wx, -D2 - 0.075 - 2 * BUTT, win_sill_z + win_h * 0.5])
        g.mat(f"fwin_gl_{tag}", f"fwin_gl_{tag}_r", "glass")
        parts.append(f"fwin_gl_{tag}")

    # 3. Rear wall (+Y) and two side walls (-X, +X)
    g.box("rear_wall_raw", [W, wall_t, body_h], [0, D2 - wall_t * 0.5, z_body + body_h * 0.5])
    g.mat("rear_wall", "rear_wall_raw", "chipped-limestone")
    parts.append("rear_wall")

    # Rear service door (bare)
    g.box("rear_door_raw", [1.08, 0.07, 2.18], [0, D2 + 0.035 + BUTT, z_body + 1.09])
    g.mat("rear_door", "rear_door_raw", "timber")
    parts.append("rear_door")

    for tag, sx in (("W", -1), ("E", 1)):
        g.box(f"side_wall_{tag}_r", [wall_t, inner_d, body_h], [sx * (W2 - wall_t * 0.5), 0, z_body + body_h * 0.5])
        g.mat(f"side_wall_{tag}", f"side_wall_{tag}_r", "chipped-limestone")
        parts.append(f"side_wall_{tag}")

        # One bare side window per side elevation
        g.box(f"swin_fr_{tag}_r", [0.07, 1.18, win_h + 0.08], [sx * (W2 + 0.035 + BUTT), 0, win_sill_z + win_h * 0.5])
        g.mat(f"swin_fr_{tag}", f"swin_fr_{tag}_r", "painted-iron")
        parts.append(f"swin_fr_{tag}")
        g.box(f"swin_gl_{tag}_r", [0.03, 1.04, win_h - 0.04], [sx * (W2 + 0.075 + 2 * BUTT), 0, win_sill_z + win_h * 0.5])
        g.mat(f"swin_gl_{tag}", f"swin_gl_{tag}_r", "glass")
        parts.append(f"swin_gl_{tag}")

    # 4. Simple flat cornice slab + low parapet + flat roof deck (bare — no cupola, chimney, brackets, or cresting)
    g.box("cornice_raw", [W + 0.28, D + 0.28, cornice_h], [0, 0, z_cornice + cornice_h * 0.5])
    g.mat("cornice", "cornice_raw", "limestone")
    parts.append("cornice")

    # Four parapet walls sitting on cornice
    p_t = 0.24
    g.box("par_f_r", [W + 0.10, p_t, parapet_h], [0, -(D2 + 0.05 - p_t * 0.5), z_parapet + parapet_h * 0.5])
    g.mat("par_f", "par_f_r", "limestone")
    g.box("par_b_r", [W + 0.10, p_t, parapet_h], [0, (D2 + 0.05 - p_t * 0.5), z_parapet + parapet_h * 0.5])
    g.mat("par_b", "par_b_r", "limestone")
    par_side_d = g.let("par_side_d", D + 0.10 - 2 * p_t - 2 * BUTT)
    g.box("par_l_r", [p_t, par_side_d, parapet_h], [-(W2 + 0.05 - p_t * 0.5), 0, z_parapet + parapet_h * 0.5])
    g.mat("par_l", "par_l_r", "limestone")
    g.box("par_r_r", [p_t, par_side_d, parapet_h], [(W2 + 0.05 - p_t * 0.5), 0, z_parapet + parapet_h * 0.5])
    g.mat("par_r", "par_r_r", "limestone")
    parts.extend(["par_f", "par_b", "par_l", "par_r"])

    # Flat recessed roof deck
    g.box("roof_deck_r", [W - 0.42, D - 0.42, 0.12], [0, 0, z_parapet + 0.06])
    g.mat("roof_deck", "roof_deck_r", "slate")
    parts.append("roof_deck")

    g.join("pavilion", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -D2, 0], [0, -1, 0], "facade"),
    }
    kit.module("customs-pavilion", controls, g, "pavilion", ports)


def main():
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_pavilion(kit)
    kit.close()
    print("Built customs-pavilion (Gen 0)")


if __name__ == "__main__":
    main()

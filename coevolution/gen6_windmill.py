#!/usr/bin/env python3
"""Generation 6 (Master Convergence): Historic Octagonal Stone & Shingled Smock Windmill (`smock-windmill`).

Round 6/6 Master Convergence Upgrade over Gen 5:
  - `0x8007` coursed cedar wood shingle lines (`g.courses` + `g.stroke`) across all 8 facets of
    `smock_shell` and across both sloped cheeks of the boat-shaped `cap_body`.
  - `0x8007` coursed coastal stone masonry mortar seams (`g.courses` + `g.stroke`) across all
    8 facets of `base_shell` and `plinth`, plus chiselled inset border panels (`g.outline` +
    `g.stroke`) on all 160 corner quoin blocks.
  - `0x8007` 24 radial grinding-furrow grooves (`g.ticks`) on both `spare_millstone_se` and
    `spare_millstone_sw`, forged iron strap-hinge rivets (`g.fasteners`) on the portal door
    hinges & upper window shutter straps, and oak mortise-and-tenon dowel pegs along gallery
    struts, newel posts & staircase stringers.
  - Interior stone millstone grinding bed (`Mahlgang` + timber vat curb + 4-legged hopper horse
    + open-bore tapered timber grain hopper `Mühltrichter` + central oak `king_shaft_inner`)
    centered cleanly inside the hollow octagonal ground floor.

All Gen 0-5 parametric controls (`width`, `length`, `height`), hollow interiors, real
`meshBoolean` openings, gallery + 16 struts + East stairs, 80 quoins, 61-part free-spinning
`windmill_sail_rotor`, boat-shaped cap + copper crest + weathervane + 10-blade rear fantail,
7/7 window mullions + shutters + portal voussoirs + `"MOULIN DU VENT 1876"` plaque, twin SDS
lanterns, 8 wall anchors, 2 spare millstones, West gallery hoist davit + SDS pulley, 2 SDS oak
barrels & entry handrails are 100% intact.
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

OUT_ROOT = Path(__file__).resolve().parent / "workspace_windmill"
BUTT = 0.0005  # 0.5 mm butt clearance invariant (0 self-intersections, <= 3 mm pgm audit contact)
COS225 = math.cos(math.pi / 8.0)  # flat-to-vertex ratio for regular octagon
TAN225 = math.tan(math.pi / 8.0)  # half-edge / flat-radius ratio for regular octagon


def oct_profile(r_flat: float) -> list[list[float]]:
    """Regular 8-gon profile with flat facets perpendicular to ±X and ±Y."""
    rv = r_flat / COS225
    pts = []
    for k in range(8):
        ang = (k + 0.5) * (math.pi / 4.0)
        pts.append([round(rv * math.cos(ang), 6), round(rv * math.sin(ang), 6)])
    return pts


def oct_annulus(g: Graph, id_: str, r_flat_in_bot, r_flat_out_bot, r_flat_in_top, r_flat_out_top, z0, z1):
    """Flat-faceted watertight hollow tapered octagonal wall shell aligned with ±X and ±Y."""
    k = 1.0 / COS225
    sec = [
        [r_flat_in_bot * k, z0],
        [r_flat_out_bot * k, z0],
        [r_flat_out_top * k, z1],
        [r_flat_in_top * k, z1],
        [r_flat_in_bot * k, z0],
    ]
    g.n(f"{id_}_rev", "revolve", profile=sec, sides=8)
    g.xf(id_, f"{id_}_rev", r=[0, 0, math.pi / 8.0])
    return id_


def oct_frustum(g: Graph, id_: str, r_flat_bot, r_flat_top, z0, z1):
    """Flat-faceted watertight solid tapered octagonal prism aligned with ±X and ±Y."""
    k = 1.0 / COS225
    sec = [
        [0.0, z0],
        [r_flat_bot * k, z0],
        [r_flat_top * k, z1],
        [0.0, z1],
    ]
    g.n(f"{id_}_rev", "revolve", profile=sec, sides=8)
    g.xf(id_, f"{id_}_rev", r=[0, 0, math.pi / 8.0])
    return id_


def y_annulus(g: Graph, id_: str, r_in: float, r_out: float, y_back, length: float, z_center, sides: int = 24, chaikin: bool = False) -> str:
    """Watertight open-bore hollow cylinder along -Y from y_back to y_back - length."""
    if chaikin:
        bevel = min(0.04, length * 0.12)
        sec = [
            [r_in, 0.0],
            [r_out, 0.0],
            [r_out, bevel],
            [r_out, length - bevel],
            [r_out, length],
            [r_in, length],
            [r_in, length - bevel],
            [r_in, bevel],
            [r_in, 0.0],
        ]
    else:
        sec = [
            [r_in, 0.0],
            [r_out, 0.0],
            [r_out, length],
            [r_in, length],
            [r_in, 0.0],
        ]
    rev_id = f"{id_}_rev"
    g.n(rev_id, "revolve", profile=sec, sides=sides)
    src = rev_id
    if chaikin:
        sds_id = f"{id_}_sds"
        g.n(sds_id, "subdivide", [rev_id], crease_method="chaikin", limit=1, limit_normals=1)
        src = sds_id
    # R_x(+pi/2) maps (x, y, +z) -> (x, -z, y), so z in [0, length] maps to y in [y_back - length, y_back]
    g.xf(id_, src, r=[math.pi * 0.5, 0.0, 0.0], t=[0.0, y_back, z_center])
    return id_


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


def rot_box(g: Graph, id_: str, size, center_xy, z_center, yaw: float) -> str:
    """Create a box of `size` centered at origin, rotate by `yaw` around Z, and translate."""
    g.box(f"{id_}_raw", size, [0.0, 0.0, 0.0])
    g.xf(id_, f"{id_}_raw", r=[0.0, 0.0, yaw], t=[center_xy[0], center_xy[1], z_center])
    return id_


def blade_box(g: Graph, id_: str, size_ryt, center_ryt, ang: float, y_hub, z_hub) -> str:
    """Create a box in local blade coordinates (r, dy, t) and rotate by -ang around Y at (0, y_hub, z_hub)."""
    g.box(f"{id_}_raw", size_ryt, center_ryt)
    g.xf(id_, f"{id_}_raw", r=[0.0, -ang, 0.0], t=[0.0, y_hub, z_hub])
    return id_


def build_windmill(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(6.4, 5.8, 7.2),   # octagonal stone base flat-to-flat diameter
        "length": control(4.2, 3.8, 4.8),  # gallery stage elevation
        "height": control(9.6, 8.8, 10.6), # top of shingled smock tower (cap curb base)
    }

    W = C("width")
    Z_GAL = C("length")
    H = C("height")

    R_base = g.let("R_base", W * 0.5)               # 3.20 m flat radius
    R_base_top = g.let("R_base_top", R_base - 0.16) # subtle masonry batter (3.04 m)
    wt_base = 0.48
    plinth_h = 0.44
    z_base0 = plinth_h + BUTT
    z_base1 = Z_GAL
    gal_h = 0.24
    z_gal0 = g.let("z_gal0", z_base1 + BUTT)
    z_gal1 = g.let("z_gal1", z_gal0 + gal_h)
    z_smock0 = g.let("z_smock0", z_gal1 + BUTT)
    z_smock1 = H

    R_gal = g.let("R_gal", R_base_top + 1.04)       # 4.08 m cantilevered gallery flat radius
    R_smock_bot = g.let("R_smock_bot", R_base_top - 0.08)   # 2.96 m
    R_smock_top = g.let("R_smock_top", R_base * 0.65)       # 2.08 m
    wt_smock = 0.34

    parts = []

    # 1. Stepped octagonal coastal stone plinth + front (-Y) granite entrance steps
    oct_frustum(g, "plinth_raw", R_base + 0.16, R_base + 0.12, 0.0, plinth_h)
    plinth_cur = "plinth_raw"
    r_plinth_mid = g.let("r_plinth_mid", R_base + 0.14)
    w_plinth_f = g.let("w_plinth_f", 2.0 * r_plinth_mid * TAN225 - 0.08)
    for f in range(8):
        ang_f = f * (math.pi / 4.0)
        cf, sf = math.cos(ang_f), math.sin(ang_f)
        cid = f"plinth_crs_{f}"
        g.courses(
            cid,
            at=[r_plinth_mid * cf, r_plinth_mid * sf, plinth_h * 0.5],
            r=[math.pi * 0.5, 0.0, ang_f + math.pi * 0.5],
            size=[w_plinth_f, plinth_h - 0.04],
            course=0.22,
            block=0.62,
            bond=0.5,
        )
        nxt = f"plinth_det_{f}"
        g.stroke(nxt, plinth_cur, cid, profile="groove", width=0.014, depth=0.007)
        plinth_cur = nxt
    g.mat("plinth_m", plinth_cur, "chipped-limestone")
    parts.append("plinth_m")

    # Two granite entrance steps at South (-Y) portal
    step_w = 2.08
    g.box("step1", [step_w + 0.28, 0.46, 0.21], [0.0, -(R_base + 0.14) - BUTT - 0.36 - BUTT - 0.23, 0.105])
    g.mat("step1_m", "step1", "limestone")
    parts.append("step1_m")
    g.box("step2", [step_w, 0.36, 0.42], [0.0, -(R_base + 0.14) - BUTT - 0.18, 0.21])
    g.mat("step2_m", "step2", "limestone")
    parts.append("step2_m")

    # 2. Hollow battered octagonal stone lower base with REAL meshBoolean openings
    oct_annulus(
        g, "base_shell_raw",
        R_base - wt_base, R_base,
        R_base_top - wt_base, R_base_top,
        z_base0, z_base1,
    )

    base_cutters = []
    # South (-Y) arched cartway entrance portal
    door_w = 1.48
    door_rect_h = 1.65
    make_arch_cutter(g, "cut_portal", door_w, 1.40, door_rect_h, [0.0, -R_base + 0.22], z_base0 - 0.02)
    base_cutters.append("cut_portal")

    # Three deep-reveal rectangular masonry windows (East +X, West -X, North +Y)
    win_w, win_h = 0.92, 1.24
    win_z = z_base0 + 1.15
    g.box("cut_bw_e", [1.40, win_w, win_h], [R_base - 0.22, 0.0, win_z + win_h * 0.5])
    g.box("cut_bw_w", [1.40, win_w, win_h], [-(R_base - 0.22), 0.0, win_z + win_h * 0.5])
    g.box("cut_bw_n", [win_w, 1.40, win_h], [0.0, R_base - 0.22, win_z + win_h * 0.5])
    base_cutters.extend(["cut_bw_e", "cut_bw_w", "cut_bw_n"])

    cut_openings(g, "base_shell_raw", base_cutters, "base_shell_cut")
    base_cur = "base_shell_cut"
    r_base_mid = g.let("r_base_mid", (R_base + R_base_top) * 0.5)
    z_base_mid = g.let("z_base_mid", (z_base0 + z_base1) * 0.5)
    w_base_f = g.let("w_base_f", 2.0 * r_base_mid * TAN225 - 0.08)
    h_base_f = g.let("h_base_f", z_base1 - z_base0 - 0.08)
    for f in range(8):
        ang_f = f * (math.pi / 4.0)
        cf, sf = math.cos(ang_f), math.sin(ang_f)
        cid = f"base_crs_{f}"
        g.courses(
            cid,
            at=[r_base_mid * cf, r_base_mid * sf, z_base_mid],
            r=[math.pi * 0.5 - 0.042, 0.0, ang_f + math.pi * 0.5],
            size=[w_base_f, h_base_f],
            course=0.28,
            block=0.52,
            bond=0.5,
        )
        nxt = f"base_det_{f}"
        g.stroke(nxt, base_cur, cid, profile="groove", width=0.014, depth=0.007, reach=1.0)
        base_cur = nxt
    g.mat("base_shell_m", base_cur, "stone")
    parts.append("base_shell_m")

    # Recessed oak cartway door inside South arched portal (4 mm clear of stone jambs!)
    door_r = door_w * 0.5 - 0.008
    n_arc = 9
    dpts = [[-door_r, 0.0], [door_r, 0.0], [door_r, door_rect_h]]
    for k in range(1, n_arc):
        ang = math.pi * k / n_arc
        dpts.append([round(door_r * math.cos(ang), 6), round(door_rect_h + door_r * math.sin(ang), 6)])
    dpts.append([-door_r, door_rect_h])
    g.n("portal_door_ext", "extrude", profile=dpts, depth=0.07)
    g.xf("portal_door", "portal_door_ext", r=[math.pi * 0.5, 0, 0], t=[0.0, -R_base + 0.30, z_base0 + BUTT])
    g.mat("portal_door_m", "portal_door", "timber")
    parts.append("portal_door_m")

    # Recessed clear glass panes inside lower masonry windows (1.5 mm gap -> 0 clips & <= 3 mm audit connectivity!)
    g_pad = 0.0015
    for wid, sz, pos in [
        ("gl_bw_e", [0.025, win_w - 2 * g_pad, win_h - 2 * g_pad], [R_base - 0.28, 0.0, win_z + win_h * 0.5]),
        ("gl_bw_w", [0.025, win_w - 2 * g_pad, win_h - 2 * g_pad], [-(R_base - 0.28), 0.0, win_z + win_h * 0.5]),
        ("gl_bw_n", [win_w - 2 * g_pad, 0.025, win_h - 2 * g_pad], [0.0, R_base - 0.28, win_z + win_h * 0.5]),
    ]:
        g.box(wid, sz, pos)
        g.mat(f"{wid}_m", wid, "glass")
        parts.append(f"{wid}_m")

    base_h_expr = g.let("base_h", z_base1 - z_base0)

    def r_base_at(z_expr):
        return R_base + (R_base_top - R_base) * ((z_expr - z_base0) / base_h_expr)

    # =========================================================================
    # 2a. ROUND 4/6: Lower Masonry Window Mullions, Chamfered Limestone Sills &
    #     Dressed Head Lintels (`bw_e`, `bw_w`, `bw_n`)
    # =========================================================================
    mul_d = 0.024
    mul_t = 0.024
    # Glass outer face is at R_base - 0.28 + 0.0125; mullion inner face at +0.006 m gap (>= 0.004 m)
    r_bmul = g.let("r_bmul", R_base - 0.28 + 0.0125 + 0.006 + mul_d * 0.5)
    bw_z_mid = win_z + win_h * 0.5
    bw_half_tr = (win_w - mul_t) * 0.5 - 2.0 * BUTT
    bw_u_tr = mul_t * 0.5 + BUTT + bw_half_tr * 0.5

    sill_w, sill_h, sill_d = win_w + 0.18, 0.11, 0.12
    z_sill_bot = win_z - sill_h - BUTT
    z_sill_mid = z_sill_bot + sill_h * 0.5
    r_sill_c = g.let("r_sill_c", r_base_at(z_sill_bot) + BUTT + sill_d * 0.5)

    lint_w, lint_h, lint_d = win_w + 0.20, 0.14, 0.10
    z_lint_bot = win_z + win_h + BUTT
    z_lint_mid = z_lint_bot + lint_h * 0.5
    r_lint_c = g.let("r_lint_c", r_base_at(z_lint_bot) + BUTT + lint_d * 0.5)

    for w_lbl, ang_w in (("e", 0.0), ("w", math.pi), ("n", math.pi * 0.5)):
        cw, sw = math.cos(ang_w), math.sin(ang_w)
        # Central vertical iron mullion
        vm_id = f"mul_bw_{w_lbl}_v"
        rot_box(g, vm_id, [mul_d, mul_t, win_h - 2.0 * BUTT], [r_bmul * cw, r_bmul * sw], bw_z_mid, ang_w)
        g.mat(f"{vm_id}_m", vm_id, "painted-iron")
        parts.append(f"{vm_id}_m")

        # Two horizontal iron transoms split left/right around vertical mullion (6-light grid)
        for t_idx, z_tr in enumerate((bw_z_mid - win_h / 6.0, bw_z_mid + win_h / 6.0)):
            for s_idx, sgn in enumerate((-1.0, 1.0)):
                u_t = sgn * bw_u_tr
                hm_id = f"mul_bw_{w_lbl}_h{t_idx}_{s_idx}"
                rot_box(
                    g, hm_id,
                    [mul_d, bw_half_tr, mul_t],
                    [r_bmul * cw - u_t * sw, r_bmul * sw + u_t * cw],
                    z_tr, ang_w,
                )
                g.mat(f"{hm_id}_m", hm_id, "painted-iron")
                parts.append(f"{hm_id}_m")

        # Projecting chamfered limestone sill
        sl_id = f"sill_bw_{w_lbl}"
        rot_box(g, sl_id, [sill_d, sill_w, sill_h], [r_sill_c * cw, r_sill_c * sw], z_sill_mid, ang_w)
        g.mat(f"{sl_id}_m", sl_id, "limestone")
        parts.append(f"{sl_id}_m")

        # Projecting dressed limestone head lintel
        lt_id = f"lint_bw_{w_lbl}"
        rot_box(g, lt_id, [lint_d, lint_w, lint_h], [r_lint_c * cw, r_lint_c * sw], z_lint_mid, ang_w)
        g.mat(f"{lt_id}_m", lt_id, "limestone")
        parts.append(f"{lt_id}_m")

    # =========================================================================
    # 2a2. ROUND 4/6: Arched South Cartway Portal Voussoirs, Dressed Jambs,
    #      Split Oak Door Joinery & Carved "MOULIN DU VENT 1876" Plaque
    # =========================================================================
    z_spring = z_base0 + door_rect_h  # 2.0905 m
    y_door_front = g.let("y_door_front", -R_base + 0.23)

    # Split oak door joinery on outer (-Y) face of portal_door (strictly BUTT-clear)
    stile_w, stile_d = 0.055, 0.022
    stile_h = door_rect_h + door_r - 0.04
    g.box(
        "door_stile",
        [stile_w, stile_d, stile_h],
        [0.0, y_door_front - BUTT - stile_d * 0.5, z_base0 + BUTT + stile_h * 0.5],
    )
    g.mat("door_stile_m", "door_stile", "timber")
    parts.append("door_stile_m")

    # 4 vertical plank battens
    bat_w, bat_d = 0.028, 0.016
    for b_idx, bx in enumerate((-0.48, -0.24, 0.24, 0.48)):
        bh = door_rect_h + math.sqrt(max(0.01, door_r * door_r - bx * bx)) - 0.04
        bid = f"door_batten_{b_idx}"
        g.box(bid, [bat_w, bat_d, bh], [bx, y_door_front - BUTT - bat_d * 0.5, z_base0 + BUTT + bh * 0.5])
        g.mat(f"{bid}_m", bid, "timber")
        parts.append(f"{bid}_m")

    # 2 horizontal cross-ledges (split left/right around central stile, BUTT-proud of battens)
    ledge_d, ledge_h = 0.020, 0.11
    ledge_w = door_r - stile_w * 0.5 - 0.03
    y_ledge_c = g.let("y_ledge_c", y_door_front - BUTT - bat_d - BUTT - ledge_d * 0.5)
    y_hinge_c = g.let("y_hinge_c", y_door_front - BUTT - bat_d - BUTT - ledge_d - BUTT - 0.006)
    for l_idx, z_ld in enumerate((z_base0 + 0.42, z_base0 + 1.38)):
        for s_idx, sgn in enumerate((-1.0, 1.0)):
            lx = sgn * (stile_w * 0.5 + 0.01 + ledge_w * 0.5)
            lid = f"door_ledge_{l_idx}_{s_idx}"
            g.box(lid, [ledge_w, ledge_d, ledge_h], [lx, y_ledge_c, z_ld])
            g.mat(f"{lid}_m", lid, "timber")
            parts.append(f"{lid}_m")

            # Forged black-iron strap hinge on outer face of each cross-ledge (+ 0x8007 rivets)
            strap_w = 0.46
            sx = sgn * (door_r - 0.04 - strap_w * 0.5)
            hid = f"door_hinge_{l_idx}_{s_idx}"
            g.box(hid, [strap_w, 0.012, 0.052], [sx, y_hinge_c, z_ld])
            hg_id = f"{hid}_guide"
            hr_id = f"{hid}_riv"
            g.guide(hg_id, [sx - strap_w * 0.38, y_hinge_c - 0.006, z_ld], [sx + strap_w * 0.38, y_hinge_c - 0.006, z_ld])
            g.fasteners(hr_id, hid, hg_id, head="rivet", count=4, radius=0.010, height=0.006, slot="painted-iron")
            g.mat(f"{hid}_m", hr_id, "painted-iron")
            parts.append(f"{hid}_m")

            # Vertical cylindrical iron pin knuckle seated BUTT-proud at outer end of strap hinge
            kx = sgn * (door_r - 0.04 - 0.018)
            ky = y_hinge_c - 0.006 - BUTT - 0.014
            kid = f"door_knuckle_{l_idx}_{s_idx}"
            g.rod(kid, [kx, ky, z_ld - 0.045], [kx, ky, z_ld + 0.045], 0.014, sides=10)
            g.mat(f"{kid}_m", kid, "painted-iron")
            parts.append(f"{kid}_m")

    # Vertical dressed limestone jamb blocks framing cut_portal (4 courses per side)
    jamb_w, jamb_d = 0.16, 0.075
    n_jamb = 4
    jamb_gap = 0.008
    jamb_step = (door_rect_h - 0.02) / n_jamb
    jamb_blk_h = jamb_step - jamb_gap
    for j_idx in range(n_jamb):
        z_j0 = z_base0 + 0.01 + j_idx * jamb_step
        z_jm = z_j0 + jamb_blk_h * 0.5
        y_jc = -r_base_at(z_j0) - BUTT - jamb_d * 0.5
        for s_idx, sgn in enumerate((-1.0, 1.0)):
            jid = f"portal_jamb_{j_idx}_{s_idx}"
            g.box(jid, [jamb_w, jamb_d, jamb_blk_h], [sgn * (door_w * 0.5 + BUTT + jamb_w * 0.5), y_jc, z_jm])
            g.mat(f"{jid}_m", jid, "limestone")
            parts.append(f"{jid}_m")

    # 9-block radial dressed limestone arch voussoir ring (with proud keystone!)
    n_vous = 9
    r_v_in = door_w * 0.5 + 0.004
    da_v = math.pi / n_vous
    ang_pad = 0.008
    for v_idx in range(n_vous):
        is_key = (v_idx == n_vous // 2)
        r_v_out = r_v_in + (0.24 if is_key else 0.18)
        v_depth = 0.095 if is_key else 0.075
        a0 = v_idx * da_v + ang_pad
        a1 = (v_idx + 1) * da_v - ang_pad
        z_v_min = z_spring + r_v_in * min(math.sin(a0), math.sin(a1))
        y_v_back = -r_base_at(z_v_min) - BUTT
        v_pts = [
            [round(r_v_in * math.cos(a0), 6), round(r_v_in * math.sin(a0), 6)],
            [round(r_v_out * math.cos(a0), 6), round(r_v_out * math.sin(a0), 6)],
            [round(r_v_out * math.cos(a1), 6), round(r_v_out * math.sin(a1), 6)],
            [round(r_v_in * math.cos(a1), 6), round(r_v_in * math.sin(a1), 6)],
        ]
        vid = f"portal_voussoir_{v_idx}"
        g.n(f"{vid}_ext", "extrude", profile=v_pts, depth=v_depth)
        g.xf(vid, f"{vid}_ext", r=[math.pi * 0.5, 0.0, 0.0], t=[0.0, y_v_back, z_spring])
        g.mat(f"{vid}_m", vid, "limestone")
        parts.append(f"{vid}_m")

    # Carved "MOULIN DU VENT 1876" limestone plaque above portal keystone (below gallery deck)
    z_key_top = z_spring + (r_v_in + 0.24)  # ~3.0745 m
    plq_w, plq_h, plq_d = 0.96, 0.50, 0.055
    z_plq = z_key_top + 0.36                # ~3.4345 m (clear of keystone & gallery deck even at min Z_GAL=3.8)
    y_plq_back = g.let("y_plq_back", -r_base_at(z_plq - plq_h * 0.5) - BUTT)
    y_plq_front = g.let("y_plq_front", y_plq_back - plq_d)

    g.box("plaque_tablet", [plq_w, plq_d, plq_h], [0.0, y_plq_back - plq_d * 0.5, z_plq])
    g.text(
        "plaque_txt1", "plaque_tablet",
        [0.0, y_plq_front, z_plq + 0.09],
        "MOULIN DU VENT",
        size=0.072, direction=[1, 0, 0], align="center", profile="bead", height=0.010, slot="bronze",
    )
    g.text(
        "plaque_txt2", "plaque_txt1",
        [0.0, y_plq_front, z_plq - 0.09],
        "1876",
        size=0.092, direction=[1, 0, 0], align="center", profile="bead", height=0.010, slot="bronze",
    )
    g.mat("plaque_m", "plaque_txt2", "limestone")
    parts.append("plaque_m")

    # Bronze perimeter border trim on plaque face (BUTT-clear of tablet & each other)
    tr_w, tr_d = 0.024, 0.014
    y_tr_c = g.let("y_tr_c", y_plq_front - BUTT - tr_d * 0.5)
    for tid, sz, pos in [
        ("plaque_trim_t", [plq_w, tr_d, tr_w], [0.0, y_tr_c, z_plq + plq_h * 0.5 - tr_w * 0.5]),
        ("plaque_trim_b", [plq_w, tr_d, tr_w], [0.0, y_tr_c, z_plq - plq_h * 0.5 + tr_w * 0.5]),
        ("plaque_trim_l", [tr_w, tr_d, plq_h - 2.0 * tr_w - 2.0 * BUTT], [-(plq_w * 0.5 - tr_w * 0.5), y_tr_c, z_plq]),
        ("plaque_trim_r", [tr_w, tr_d, plq_h - 2.0 * tr_w - 2.0 * BUTT], [plq_w * 0.5 - tr_w * 0.5, y_tr_c, z_plq]),
    ]:
        g.box(tid, sz, pos)
        g.mat(f"{tid}_m", tid, "bronze")
        parts.append(f"{tid}_m")

    # 4 corner iron mounting studs on plaque face
    for s_idx, (sx, sz) in enumerate(((-0.41, 0.18), (0.41, 0.18), (-0.41, -0.18), (0.41, -0.18))):
        sid = f"plaque_stud_{s_idx}"
        g.box(sid, [0.026, 0.016, 0.026], [sx, y_plq_front - BUTT - 0.008, z_plq + sz])
        g.mat(f"{sid}_m", sid, "painted-iron")
        parts.append(f"{sid}_m")

    # 2b. Dressed limestone corner quoins climbing all 8 outer corners of the battered stone base
    n_quoin_courses = 10
    quoin_t = 0.045
    quoin_gap = 0.014
    q_span_h = g.let("q_span_h", base_h_expr - 0.20)
    q_step_h = g.let("q_step_h", q_span_h / n_quoin_courses)
    q_blk_h = g.let("q_blk_h", q_step_h - quoin_gap)

    for c in range(n_quoin_courses):
        z_c0 = z_base0 + 0.02 + q_step_h * c
        z_c_mid = z_c0 + q_blk_h * 0.5
        t_bat = (z_c0 - z_base0) / base_h_expr
        R_c = R_base + (R_base_top - R_base) * t_bat
        r_out = R_c + BUTT + quoin_t * 0.5
        half_edge = R_c * TAN225

        len_a = 0.30 if (c % 2 == 0) else 0.18
        len_b = 0.18 if (c % 2 == 0) else 0.30

        for k in range(8):
            f_a = k
            f_b = (k + 1) % 8
            ang_a = f_a * (math.pi / 4.0)
            ang_b = f_b * (math.pi / 4.0)

            u_a = half_edge - 0.003 - len_a * 0.5
            cx_a = r_out * math.cos(ang_a) - u_a * math.sin(ang_a)
            cy_a = r_out * math.sin(ang_a) + u_a * math.cos(ang_a)
            qa_id = f"quoin_c{c}_k{k}_a"
            rot_box(g, qa_id, [quoin_t, len_a, q_blk_h], [cx_a, cy_a], z_c_mid, ang_a)
            qa_out = f"{qa_id}_out"
            qa_pan = f"{qa_id}_pan"
            r_qa_face = r_out + quoin_t * 0.5
            g.outline(
                qa_out,
                at=[r_qa_face * math.cos(ang_a) - u_a * math.sin(ang_a), r_qa_face * math.sin(ang_a) + u_a * math.cos(ang_a), z_c_mid],
                r=[math.pi * 0.5, 0.0, ang_a + math.pi * 0.5],
                shape="rect",
                size=[len_a - 0.055, q_blk_h - 0.055],
                corner=0.012,
            )
            g.stroke(qa_pan, qa_id, qa_out, profile="groove", width=0.008, depth=0.004)
            g.mat(f"{qa_id}_m", qa_pan, "limestone")
            parts.append(f"{qa_id}_m")

            u_b = -(half_edge - 0.003 - len_b * 0.5)
            cx_b = r_out * math.cos(ang_b) - u_b * math.sin(ang_b)
            cy_b = r_out * math.sin(ang_b) + u_b * math.cos(ang_b)
            qb_id = f"quoin_c{c}_k{k}_b"
            rot_box(g, qb_id, [quoin_t, len_b, q_blk_h], [cx_b, cy_b], z_c_mid, ang_b)
            qb_out = f"{qb_id}_out"
            qb_pan = f"{qb_id}_pan"
            g.outline(
                qb_out,
                at=[r_qa_face * math.cos(ang_b) - u_b * math.sin(ang_b), r_qa_face * math.sin(ang_b) + u_b * math.cos(ang_b), z_c_mid],
                r=[math.pi * 0.5, 0.0, ang_b + math.pi * 0.5],
                shape="rect",
                size=[len_b - 0.055, q_blk_h - 0.055],
                corner=0.012,
            )
            g.stroke(qb_pan, qb_id, qb_out, profile="groove", width=0.008, depth=0.004)
            g.mat(f"{qb_id}_m", qb_pan, "limestone")
            parts.append(f"{qb_id}_m")

    # 3. Cantilevered octagonal timber reefing stage gallery (`R_gal = R_base_top + 1.04`)
    oct_frustum(g, "gal_deck_raw", R_gal, R_gal, z_gal0, z_gal1)
    g.mat("gal_deck_m", "gal_deck_raw", "timber")
    parts.append("gal_deck_m")

    # Crisp octagonal perimeter rim fascia boards (`timber` slot)
    fascia_t = 0.055
    fascia_h = gal_h + 0.06
    z_fascia_mid = z_gal1 - fascia_h * 0.5
    r_fascia = R_gal + BUTT + fascia_t * 0.5
    fascia_len = g.let("fascia_len", 2.0 * R_gal * TAN225 - 0.012)
    for f in range(8):
        ang_f = f * (math.pi / 4.0)
        fx = r_fascia * math.cos(ang_f)
        fy = r_fascia * math.sin(ang_f)
        fid = f"gal_fascia_{f}"
        rot_box(g, fid, [fascia_t, fascia_len, fascia_h], [fx, fy], z_fascia_mid, ang_f)
        g.mat(f"{fid}_m", fid, "timber")
        parts.append(f"{fid}_m")

    # 3b. 8 pairs (= 16) of diagonal timber raking struts bracing the cantilevered gallery deck
    strut_r = 0.062
    strut_dz = 1.08
    strut_ang_off = 0.115
    delta_f = math.pi / 8.0 - strut_ang_off
    cos_df = math.cos(delta_f)
    sin_t_s = 0.66

    z_strut_bot = g.let("z_strut_bot", z_gal0 - strut_dz)
    t_strut_bot = g.let("t_strut_bot", (z_strut_bot - z_base0) / base_h_expr)
    R_wall_strut = g.let("R_wall_strut", R_base + (R_base_top - R_base) * t_strut_bot)
    r_strut_a = g.let("r_strut_a", (R_wall_strut + strut_r * 0.65 + BUTT) / cos_df)
    r_strut_b = g.let("r_strut_b", (R_gal - 0.14) / cos_df)
    z_strut_top = g.let("z_strut_top", z_gal0 - BUTT - strut_r * sin_t_s + 0.0075)

    for k in range(8):
        ang_v = (k + 0.5) * (math.pi / 4.0)
        for s_idx, side in enumerate((-1.0, 1.0)):
            ang = ang_v + side * strut_ang_off
            ca, sa = math.cos(ang), math.sin(ang)
            sid = f"gal_strut_k{k}_s{s_idx}"
            g.rod(
                sid,
                [r_strut_a * ca, r_strut_a * sa, z_strut_bot],
                [r_strut_b * ca, r_strut_b * sa, z_strut_top],
                strut_r,
                sides=6,
            )
            sp_pts = f"{sid}_peg_pts"
            sp_det = f"{sid}_peg"
            g.points(sp_pts, [
                [(r_strut_a + (r_strut_b - r_strut_a) * 0.14) * ca, (r_strut_a + (r_strut_b - r_strut_a) * 0.14) * sa, z_strut_bot + (z_strut_top - z_strut_bot) * 0.14],
                [(r_strut_a + (r_strut_b - r_strut_a) * 0.86) * ca, (r_strut_a + (r_strut_b - r_strut_a) * 0.86) * sa, z_strut_bot + (z_strut_top - z_strut_bot) * 0.86],
            ])
            g.fasteners(sp_det, sid, sp_pts, head="stud", radius=0.011, height=0.005, slot="timber")
            g.mat(f"{sid}_m", sp_det, "timber")
            parts.append(f"{sid}_m")

    # 3c. Octagonal X-braced timber gallery balustrades (`z_gal1 + BUTT .. z_gal1 + 1.05`)
    R_rail = g.let("R_rail", R_gal - 0.12)
    R_rail_v = g.let("R_rail_v", R_rail / COS225)
    post_r = 0.068
    z_post0 = g.let("z_post0", z_gal1 + BUTT)
    z_post1 = g.let("z_post1", z_gal1 + 1.05)

    for k in range(8):
        ang_v = (k + 0.5) * (math.pi / 4.0)
        px = R_rail_v * math.cos(ang_v)
        py = R_rail_v * math.sin(ang_v)
        pid = f"bal_post_{k}"
        g.rod(pid, [px, py, z_post0], [px, py, z_post1], post_r, sides=8)
        bp_pts = f"{pid}_peg_pts"
        bp_det = f"{pid}_peg"
        px_out = (R_rail_v + post_r) * math.cos(ang_v)
        py_out = (R_rail_v + post_r) * math.sin(ang_v)
        g.points(bp_pts, [
            [px_out, py_out, z_gal1 + 0.13],
            [px_out, py_out, z_gal1 + 0.97],
        ])
        g.fasteners(bp_det, pid, bp_pts, head="stud", radius=0.011, height=0.005, slot="timber")
        g.mat(f"{pid}_m", bp_det, "timber")
        parts.append(f"{pid}_m")

        cid = f"bal_cap_{k}"
        g.rod(cid, [px, py, z_post1 + BUTT], [px, py, z_post1 + 0.045], post_r + 0.018, sides=8)
        g.mat(f"{cid}_m", cid, "timber")
        parts.append(f"{cid}_m")

    L_bay = g.let("L_bay", 2.0 * R_rail * TAN225 - 0.138)
    z_top_rail = g.let("z_top_rail", z_gal1 + 0.97)
    z_bot_rail = g.let("z_bot_rail", z_gal1 + 0.13)
    xb_r = 0.022
    z_xb0 = g.let("z_xb0", z_bot_rail + 0.032 + BUTT + xb_r * 0.95)
    z_xb1 = g.let("z_xb1", z_top_rail - 0.036 - BUTT - xb_r * 0.95)
    u_xb = g.let("u_xb", L_bay * 0.45)

    for f in range(1, 8):
        ang_f = f * (math.pi / 4.0)
        cf, sf = math.cos(ang_f), math.sin(ang_f)
        mx = R_rail * cf
        my = R_rail * sf

        tr_id = f"bal_top_{f}"
        rot_box(g, tr_id, [0.092, L_bay, 0.072], [mx, my], z_top_rail, ang_f)
        g.mat(f"{tr_id}_m", tr_id, "timber")
        parts.append(f"{tr_id}_m")

        br_id = f"bal_bot_{f}"
        rot_box(g, br_id, [0.082, L_bay, 0.064], [mx, my], z_bot_rail, ang_f)
        g.mat(f"{br_id}_m", br_id, "timber")
        parts.append(f"{br_id}_m")

        for d_idx, (r_off, u_sign) in enumerate(((-0.026, 1.0), (0.026, -1.0))):
            r_d = R_rail + r_off
            ax = r_d * cf - (-u_sign * u_xb) * sf
            ay = r_d * sf + (-u_sign * u_xb) * cf
            bx = r_d * cf - (u_sign * u_xb) * sf
            by = r_d * sf + (u_sign * u_xb) * cf
            xid = f"bal_xb_{f}_{d_idx}"
            g.rod(xid, [ax, ay, z_xb0], [bx, by, z_xb1], xb_r, sides=6)
            g.mat(f"{xid}_m", xid, "timber")
            parts.append(f"{xid}_m")

    # 3d. Exterior timber access staircase on the East (+X) flank (f = 0)
    stair_w = 1.04
    stringer_t = 0.075
    stringer_d = 0.24
    stair_run = 3.10
    x_st_top = g.let("x_st_top", R_gal + BUTT + fascia_t + BUTT)
    x_st_bot = g.let("x_st_bot", x_st_top + stair_run)
    pad_h = 0.06

    for s_idx, side in enumerate((-1.0, 1.0)):
        sy = side * (stair_w * 0.5)
        pad_id = f"stair_pad_{s_idx}"
        g.box(pad_id, [0.42, 0.24, pad_h], [x_st_bot - 0.14, sy, pad_h * 0.5])
        g.mat(f"{pad_id}_m", pad_id, "limestone")
        parts.append(f"{pad_id}_m")

        z_s0 = pad_h + BUTT
        z_s1 = z_gal1
        str_pts = [
            [x_st_bot, z_s0],
            [x_st_bot - 0.28, z_s0],
            [x_st_top, z_s1 - stringer_d],
            [x_st_top, z_s1],
            [x_st_top + 0.08, z_s1],
            [x_st_bot, z_s0 + stringer_d],
        ]
        st_ext = f"stair_str_ext_{s_idx}"
        st_id = f"stair_str_{s_idx}"
        g.n(st_ext, "extrude", profile=str_pts, depth=stringer_t)
        g.xf(st_id, st_ext, r=[math.pi * 0.5, 0.0, 0.0], t=[0.0, sy + stringer_t * 0.5, 0.0])
        st_gd = f"{st_id}_peg_gd"
        st_det = f"{st_id}_peg"
        sy_out = sy + side * (stringer_t * 0.5)
        g.guide(st_gd, [x_st_bot - 0.18, sy_out, z_s0 + 0.12], [x_st_top + 0.18, sy_out, z_s1 - 0.12])
        g.fasteners(st_det, st_id, st_gd, head="stud", count=14, radius=0.012, height=0.005, slot="timber")
        g.mat(f"{st_id}_m", st_det, "timber")
        parts.append(f"{st_id}_m")

        n_sposts = 4
        post_h_st = 0.88
        st_slope = (z_s1 - (z_s0 + stringer_d)) / (stair_run - 0.08)
        post_half_rise = 0.034 * st_slope
        for p_idx in range(n_sposts):
            frac = p_idx / (n_sposts - 1)
            px_s = x_st_bot - 0.12 - frac * (stair_run - 0.24)
            t_edge = (x_st_bot - px_s) / (stair_run - 0.08)
            z_edge = (z_s0 + stringer_d) + (z_s1 - (z_s0 + stringer_d)) * t_edge + post_half_rise
            sp_id = f"stair_post_{s_idx}_{p_idx}"
            g.box(sp_id, [0.068, 0.068, post_h_st], [px_s, sy, z_edge + BUTT + post_h_st * 0.5])
            g.mat(f"{sp_id}_m", sp_id, "timber")
            parts.append(f"{sp_id}_m")

        hr_h = 0.065
        hr_t = 0.075
        px_b = x_st_bot - 0.06
        px_t = x_st_top + 0.06
        t_b = (x_st_bot - px_b) / (stair_run - 0.08)
        t_t = (x_st_bot - px_t) / (stair_run - 0.08)
        z_hr_b = (z_s0 + stringer_d) + (z_s1 - (z_s0 + stringer_d)) * t_b + post_half_rise + BUTT + post_h_st + post_half_rise + BUTT
        z_hr_t = (z_s0 + stringer_d) + (z_s1 - (z_s0 + stringer_d)) * t_t + post_half_rise + BUTT + post_h_st + post_half_rise + BUTT
        hr_pts = [
            [px_b, z_hr_b],
            [px_t, z_hr_t],
            [px_t, z_hr_t + hr_h],
            [px_b, z_hr_b + hr_h],
        ]
        hr_ext = f"stair_hr_ext_{s_idx}"
        hr_id = f"stair_hr_{s_idx}"
        g.n(hr_ext, "extrude", profile=hr_pts, depth=hr_t)
        g.xf(hr_id, hr_ext, r=[math.pi * 0.5, 0.0, 0.0], t=[0.0, sy + hr_t * 0.5, 0.0])
        g.mat(f"{hr_id}_m", hr_id, "timber")
        parts.append(f"{hr_id}_m")

    n_treads = 14
    tread_w = stair_w - stringer_t - 2.0 * BUTT
    tread_d = 0.24
    tread_h = 0.044
    for i in range(n_treads):
        frac = (i + 1) / (n_treads + 1)
        tx = x_st_bot - 0.14 - frac * (stair_run - 0.20)
        tz = (pad_h + 0.12) + frac * (z_gal1 - (pad_h + 0.12))
        tid = f"stair_tread_{i}"
        g.box(tid, [tread_d, tread_w, tread_h], [tx, 0.0, tz])
        g.mat(f"{tid}_m", tid, "timber")
        parts.append(f"{tid}_m")

    # 4. Hollow tapered octagonal shingled smock tower with REAL meshBoolean upper windows
    oct_annulus(
        g, "smock_shell_raw",
        R_smock_bot - wt_smock, R_smock_bot,
        R_smock_top - wt_smock, R_smock_top,
        z_smock0, z_smock1,
    )

    smock_h = g.let("smock_h", z_smock1 - z_smock0)
    uw_w, uw_h = 0.80, 1.06
    uw_z = g.let("uw_z", z_smock0 + smock_h * 0.44)
    R_mid = g.let("R_mid", R_smock_bot + (R_smock_top - R_smock_bot) * 0.48)

    g.box("cut_uw_s", [uw_w, 1.20, uw_h], [0.0, -R_mid + 0.14, uw_z])
    g.box("cut_uw_n", [uw_w, 1.20, uw_h], [0.0, R_mid - 0.14, uw_z])
    g.box("cut_uw_e", [1.20, uw_w, uw_h], [R_mid - 0.14, 0.0, uw_z])
    g.box("cut_uw_w", [1.20, uw_w, uw_h], [-R_mid + 0.14, 0.0, uw_z])

    cut_openings(g, "smock_shell_raw", ["cut_uw_s", "cut_uw_n", "cut_uw_e", "cut_uw_w"], "smock_shell_cut")
    smock_cur = "smock_shell_cut"
    r_smock_mid = g.let("r_smock_mid", (R_smock_bot + R_smock_top) * 0.5)
    z_smock_mid = g.let("z_smock_mid", (z_smock0 + z_smock1) * 0.5)
    w_smock_f = g.let("w_smock_f", 2.0 * R_smock_bot * TAN225 - 0.08)
    h_smock_f = g.let("h_smock_f", smock_h - 0.08)
    for f in range(8):
        ang_f = f * (math.pi / 4.0)
        cf, sf = math.cos(ang_f), math.sin(ang_f)
        cid = f"smock_shingle_crs_{f}"
        g.courses(
            cid,
            at=[r_smock_mid * cf, r_smock_mid * sf, z_smock_mid],
            r=[math.pi * 0.5 - 0.165, 0.0, ang_f + math.pi * 0.5],
            size=[w_smock_f, h_smock_f],
            course=0.22,
            block=0.26,
            bond=0.5,
        )
        nxt = f"smock_shingle_det_{f}"
        g.stroke(nxt, smock_cur, cid, profile="groove", width=0.009, depth=0.005, reach=1.0)
        smock_cur = nxt
    g.mat("smock_shell_m", smock_cur, "timber")
    parts.append("smock_shell_m")

    for wid, sz, pos in [
        ("gl_uw_s", [uw_w - 0.003, 0.025, uw_h - 0.003], [0.0, -(R_mid - 0.22), uw_z]),
        ("gl_uw_n", [uw_w - 0.003, 0.025, uw_h - 0.003], [0.0, R_mid - 0.22, uw_z]),
        ("gl_uw_e", [0.025, uw_w - 0.003, uw_h - 0.003], [R_mid - 0.22, 0.0, uw_z]),
        ("gl_uw_w", [0.025, uw_w - 0.003, uw_h - 0.003], [-(R_mid - 0.22), 0.0, uw_z]),
    ]:
        g.box(wid, sz, pos)
        g.mat(f"{wid}_m", wid, "glass")
        parts.append(f"{wid}_m")

    # =========================================================================
    # 4b. ROUND 4/6: Upper Smock Window Divided-Light Mullions, Timber Sills,
    #     Pitched Weatherboard Hoods & Open Panelled Timber Shutters (`uw_s/n/e/w`)
    # =========================================================================
    def r_smock_at(z_expr):
        return R_smock_bot + (R_smock_top - R_smock_bot) * ((z_expr - z_smock0) / smock_h)

    umul_d, umul_t = 0.022, 0.022
    # Glass outer face is at R_mid - 0.22 + 0.0125; mullion inner face at +0.006 m gap (>= 0.004 m)
    r_umul = g.let("r_umul", R_mid - 0.22 + 0.0125 + 0.006 + umul_d * 0.5)
    uw_half_tr = (uw_w - umul_t) * 0.5 - 2.0 * BUTT
    uw_u_tr = umul_t * 0.5 + BUTT + uw_half_tr * 0.5

    z_uw_bot = g.let("z_uw_bot", uw_z - uw_h * 0.5)
    z_uw_top = g.let("z_uw_top", uw_z + uw_h * 0.5)

    usill_w, usill_h, usill_d = uw_w + 0.16, 0.08, 0.12
    z_usill_bot = g.let("z_usill_bot", z_uw_bot - usill_h - BUTT)
    r_usill_c = g.let("r_usill_c", r_smock_at(z_usill_bot) + BUTT + usill_d * 0.5)

    uhood_w, uhood_h, uhood_d = uw_w + 0.22, 0.10, 0.16
    z_uhood_bot = g.let("z_uhood_bot", z_uw_top + BUTT)
    r_uhood_c = g.let("r_uhood_c", r_smock_at(z_uhood_bot) + BUTT + uhood_d * 0.5)

    sh_w, sh_h, sh_t = uw_w * 0.44, uw_h - 0.04, 0.038
    u_sh = uw_w * 0.5 + 0.02 + sh_w * 0.5
    r_sh_c = g.let("r_sh_c", r_smock_at(z_uw_bot + 0.02) + BUTT + sh_t * 0.5)
    r_sh_hinge = g.let("r_sh_hinge", r_sh_c + sh_t * 0.5 + BUTT + 0.006)

    for w_lbl, ang_w in (("s", -math.pi * 0.5), ("n", math.pi * 0.5), ("e", 0.0), ("w", math.pi)):
        cw, sw = math.cos(ang_w), math.sin(ang_w)

        # Central vertical iron mullion
        uvm_id = f"mul_uw_{w_lbl}_v"
        rot_box(g, uvm_id, [umul_d, umul_t, uw_h - 2.0 * BUTT], [r_umul * cw, r_umul * sw], uw_z, ang_w)
        g.mat(f"{uvm_id}_m", uvm_id, "painted-iron")
        parts.append(f"{uvm_id}_m")

        # Central horizontal iron transom split left/right (4-light grid)
        for s_idx, sgn in enumerate((-1.0, 1.0)):
            u_t = sgn * uw_u_tr
            uhm_id = f"mul_uw_{w_lbl}_h_{s_idx}"
            rot_box(
                g, uhm_id,
                [umul_d, uw_half_tr, umul_t],
                [r_umul * cw - u_t * sw, r_umul * sw + u_t * cw],
                uw_z, ang_w,
            )
            g.mat(f"{uhm_id}_m", uhm_id, "painted-iron")
            parts.append(f"{uhm_id}_m")

        # Projecting timber sill
        us_id = f"usill_uw_{w_lbl}"
        rot_box(g, us_id, [usill_d, usill_w, usill_h], [r_usill_c * cw, r_usill_c * sw], z_usill_bot + usill_h * 0.5, ang_w)
        g.mat(f"{us_id}_m", us_id, "timber")
        parts.append(f"{us_id}_m")

        # Pitched weatherboard window hood
        uh_id = f"uhood_uw_{w_lbl}"
        rot_box(g, uh_id, [uhood_d, uhood_w, uhood_h], [r_uhood_c * cw, r_uhood_c * sw], z_uhood_bot + uhood_h * 0.5, ang_w)
        g.mat(f"{uh_id}_m", uh_id, "timber")
        parts.append(f"{uh_id}_m")

        # Pair of open panelled timber shutter leaves + forged iron hinge straps
        for s_idx, sgn in enumerate((-1.0, 1.0)):
            u_s = sgn * u_sh
            sh_id = f"shutter_uw_{w_lbl}_{s_idx}"
            rot_box(
                g, sh_id,
                [sh_t, sh_w, sh_h],
                [r_sh_c * cw - u_s * sw, r_sh_c * sw + u_s * cw],
                uw_z, ang_w,
            )
            g.mat(f"{sh_id}_m", sh_id, "timber")
            parts.append(f"{sh_id}_m")

            for h_idx, dz_h in enumerate((-0.30, 0.30)):
                shh_id = f"shutter_hinge_{w_lbl}_{s_idx}_{h_idx}"
                rot_box(
                    g, shh_id,
                    [0.012, sh_w * 0.72, 0.036],
                    [r_sh_hinge * cw - u_s * sw, r_sh_hinge * sw + u_s * cw],
                    uw_z + dz_h, ang_w,
                )
                r_sh_out = r_sh_hinge + 0.006
                du_riv = sh_w * 0.28
                shg_id = f"{shh_id}_gd"
                shr_id = f"{shh_id}_riv"
                g.guide(
                    shg_id,
                    [r_sh_out * cw - (u_s - du_riv) * sw, r_sh_out * sw + (u_s - du_riv) * cw, uw_z + dz_h],
                    [r_sh_out * cw - (u_s + du_riv) * sw, r_sh_out * sw + (u_s + du_riv) * cw, uw_z + dz_h],
                )
                g.fasteners(shr_id, shh_id, shg_id, head="rivet", count=3, radius=0.007, height=0.005, slot="painted-iron")
                g.mat(f"{shh_id}_m", shr_id, "painted-iron")
                parts.append(f"{shh_id}_m")

    # =========================================================================
    # 5. ROUND 3/6: Traditional Boat-Shaped Rotating Smock Cap (`Haube`),
    #    Verdigris Copper Eave Skirt, Copper Ridge Crest & Weathervane Finial
    # =========================================================================
    z_cap0 = g.let("z_cap0", z_smock1 + BUTT)
    z_cap1 = g.let("z_cap1", z_cap0 + 0.24)
    R_curb = g.let("R_curb", R_smock_top + 0.18)  # 2.26 m at default W=6.4
    oct_frustum(g, "cap_curb_raw", R_curb, R_curb, z_cap0, z_cap1)
    g.mat("cap_curb_m", "cap_curb_raw", "limestone")
    parts.append("cap_curb_m")

    # 5a. Verdigris patina-copper cap eave drip skirt hugging cap_curb perimeter
    oct_annulus(
        g, "cap_eave_skirt",
        R_curb + BUTT, R_curb + 0.10,
        R_curb + BUTT, R_curb + 0.05,
        z_cap0 + 0.02, z_cap1 + 0.07,
    )
    g.mat("cap_eave_skirt_m", "cap_eave_skirt", "patina")
    parts.append("cap_eave_skirt_m")

    # 5b. Boat-shaped overturned-hull cap (`cap_body`) with softly curved hogged side cheeks
    z_dome0 = g.let("z_dome0", z_cap1 + BUTT)
    cap_h = 2.25
    z_cap_ridge = g.let("z_cap_ridge", z_dome0 + cap_h)
    y_cap_front = g.let("y_cap_front", -(R_smock_top + 0.04))  # -2.12 m at default
    y_cap_rear = g.let("y_cap_rear", R_smock_top + 0.10)       # +2.18 m at default
    L_cap_y = g.let("L_cap_y", y_cap_rear - y_cap_front)       # 4.30 m at default
    rx_cap = g.let("rx_cap", R_smock_top + 0.12)               # 2.20 m half-width (inside R_curb=2.26)

    # 14-point hogged boat-hull cross-section in local (X, Z) extruded along Y
    cheek_fracs = [
        (1.00, 0.00),
        (0.98, 0.18),
        (0.89, 0.40),
        (0.72, 0.62),
        (0.46, 0.82),
        (0.20, 0.94),
        (0.06, 1.00),
    ]
    boat_pts = []
    for fx, fz in cheek_fracs:
        boat_pts.append([rx_cap * fx, cap_h * fz])
    for fx, fz in reversed(cheek_fracs):
        boat_pts.append([-rx_cap * fx, cap_h * fz])

    g.n("cap_body_ext", "extrude", profile=boat_pts, depth=L_cap_y)
    # R_x(+pi/2): (x, y, z) -> (x, -z, y); z in [0, L_cap_y] maps to world y in [y_cap_front, y_cap_rear]
    g.xf("cap_body_raw", "cap_body_ext", r=[math.pi * 0.5, 0.0, 0.0], t=[0.0, y_cap_rear, z_dome0])
    cap_cur = "cap_body_raw"
    y_cap_mid = g.let("y_cap_mid", (y_cap_front + y_cap_rear) * 0.5)
    for s_lbl, sgn, yaw_c in (("e", 1.0, math.pi * 0.5), ("w", -1.0, -math.pi * 0.5)):
        # Lower steep cheek & upper curved cheek coursed cedar shingle lines
        for b_idx, (fx_c, fz_c, tilt_c, h_band) in enumerate((
            (0.92, 0.28, 0.34, 1.15),
            (0.48, 0.76, 0.96, 1.35),
        )):
            cid = f"cap_shingle_crs_{s_lbl}_{b_idx}"
            g.courses(
                cid,
                at=[sgn * rx_cap * fx_c, y_cap_mid, z_dome0 + cap_h * fz_c],
                r=[math.pi * 0.5 - tilt_c, 0.0, yaw_c],
                size=[L_cap_y - 0.16, h_band],
                course=0.20,
                block=0.24,
                bond=0.5,
            )
            nxt = f"cap_shingle_det_{s_lbl}_{b_idx}"
            g.stroke(nxt, cap_cur, cid, profile="groove", width=0.008, depth=0.004, reach=1.0)
            cap_cur = nxt
    g.mat("cap_body_m", cap_cur, "slate")
    parts.append("cap_body_m")

    # 5c. Verdigris copper ridge crest beam running front-to-back along top keel of boat cap
    z_ridge0 = g.let("z_ridge0", z_cap_ridge + BUTT)
    ridge_h = 0.18
    ridge_pts = [
        [0.145, 0.0],
        [0.145, 0.065],
        [0.032, ridge_h],
        [-0.032, ridge_h],
        [-0.145, 0.065],
        [-0.145, 0.0],
    ]
    g.n("cap_ridge_ext", "extrude", profile=ridge_pts, depth=L_cap_y + 0.08)
    g.xf("cap_ridge_crest", "cap_ridge_ext", r=[math.pi * 0.5, 0.0, 0.0], t=[0.0, y_cap_rear + 0.04, z_ridge0])
    g.mat("cap_ridge_crest_m", "cap_ridge_crest", "patina")
    parts.append("cap_ridge_crest_m")

    # 5d. Slender wrought-iron weathervane finial on front-center of copper ridge crest
    y_wv = g.let("y_wv", y_cap_front + 0.85)
    z_wv0 = g.let("z_wv0", z_ridge0 + ridge_h + BUTT)
    r_wv_mast = 0.018
    r_wv_orb = 0.062
    z_wv_orb = g.let("z_wv_orb", z_wv0 + 0.34)
    z_wv_top = g.let("z_wv_top", z_wv0 + 1.04)

    g.rod("weathervane_mast_lo", [0.0, y_wv, z_wv0], [0.0, y_wv, z_wv_orb - r_wv_orb - BUTT], r_wv_mast, sides=12)
    g.mat("weathervane_mast_lo_m", "weathervane_mast_lo", "painted-iron")
    parts.append("weathervane_mast_lo_m")

    # Turned bronze orb (revolved sphere profile, zero intersection with split masts)
    orb_pts = []
    n_orb = 8
    for k in range(n_orb + 1):
        th = -math.pi * 0.5 + math.pi * k / n_orb
        orb_pts.append([round(max(0.0, r_wv_orb * math.cos(th)), 6), round(r_wv_orb * math.sin(th), 6)])
    g.n("weathervane_orb_rev", "revolve", profile=orb_pts, sides=16)
    g.xf("weathervane_orb", "weathervane_orb_rev", t=[0.0, y_wv, z_wv_orb])
    g.mat("weathervane_orb_m", "weathervane_orb", "bronze")
    parts.append("weathervane_orb_m")

    g.rod("weathervane_mast_hi", [0.0, y_wv, z_wv_orb + r_wv_orb + BUTT], [0.0, y_wv, z_wv_top], r_wv_mast, sides=12)
    g.mat("weathervane_mast_hi_m", "weathervane_mast_hi", "painted-iron")
    parts.append("weathervane_mast_hi_m")

    # N/E/S/W cardinal cross-bars (split cleanly at r_wv_mast + BUTT)
    z_card = g.let("z_card", z_wv0 + 0.66)
    r_card = 0.010
    card_len = 0.24
    for cid, p0, p1 in [
        ("weathervane_card_e", [r_wv_mast + BUTT, y_wv, z_card], [r_wv_mast + card_len, y_wv, z_card]),
        ("weathervane_card_w", [-(r_wv_mast + BUTT), y_wv, z_card], [-(r_wv_mast + card_len), y_wv, z_card]),
        ("weathervane_card_n", [0.0, y_wv + r_wv_mast + BUTT, z_card], [0.0, y_wv + r_wv_mast + card_len, z_card]),
        ("weathervane_card_s", [0.0, y_wv - (r_wv_mast + BUTT), z_card], [0.0, y_wv - (r_wv_mast + card_len), z_card]),
    ]:
        g.rod(cid, p0, p1, r_card, sides=8)
        g.mat(f"{cid}_m", cid, "painted-iron")
        parts.append(f"{cid}_m")

    # Weathervane pointer arrow & flared tail fin at z_arr = z_wv0 + 0.90
    z_arr = g.let("z_arr", z_wv0 + 0.90)
    g.rod("weathervane_arr_f", [0.0, y_wv - (r_wv_mast + BUTT), z_arr], [0.0, y_wv - 0.34, z_arr], 0.011, sides=8)
    g.mat("weathervane_arr_f_m", "weathervane_arr_f", "painted-iron")
    parts.append("weathervane_arr_f_m")

    g.rod("weathervane_arr_b", [0.0, y_wv + r_wv_mast + BUTT, z_arr], [0.0, y_wv + 0.30, z_arr], 0.011, sides=8)
    g.mat("weathervane_arr_b_m", "weathervane_arr_b", "painted-iron")
    parts.append("weathervane_arr_b_m")

    # Bronze arrowhead tip & flared tail fin
    g.box("weathervane_tip", [0.014, 0.11, 0.055], [0.0, y_wv - 0.34 - BUTT - 0.055, z_arr])
    g.mat("weathervane_tip_m", "weathervane_tip", "bronze")
    parts.append("weathervane_tip_m")

    g.box("weathervane_tail", [0.012, 0.18, 0.11], [0.0, y_wv + 0.30 + BUTT + 0.09, z_arr])
    g.mat("weathervane_tail_m", "weathervane_tail", "bronze")
    parts.append("weathervane_tail_m")

    # =========================================================================
    # 6. ROUND 2/6: Static Windshaft & Open-Bore Pillow-Block Bearing
    #    (NO "sail" in any static part name!)
    # =========================================================================
    z_hub = g.let("z_hub", z_dome0 + 0.85)  # ~10.69 m at default H=9.6
    y_col_front = g.let("y_col_front", y_cap_front - 0.16)     # -2.28 m at default W=6.4
    y_hub = g.let("y_hub", y_col_front - 1.02)                 # -3.30 m at default W=6.4
    r_shaft = 0.11
    r_bore = r_shaft + 0.0018  # 0.1118 m (1.8 mm clearance: passes <=3 mm audit AND 0-clip MuJoCo!)

    # 6a. Front cap collar seated BUTT-flush on the vertical -Y front gable of cap_body
    col_h_half = 0.24
    col_w = 0.56
    col_d = 0.16 - BUTT
    g.box(
        "cap_front_collar_raw",
        [col_w, col_d, col_h_half * 2.0],
        [0.0, y_col_front + col_d * 0.5, z_hub],
    )

    # Post-mesh 0x8007 iron clamping bolts on front face of cap_front_collar!
    bolt_pts = [
        [-0.21, y_col_front, z_hub - 0.17],
        [0.21, y_col_front, z_hub - 0.17],
        [-0.21, y_col_front, z_hub + 0.17],
        [0.21, y_col_front, z_hub + 0.17],
    ]
    g.points("collar_bolt_guide", bolt_pts)
    g.fasteners(
        "cap_front_collar_bolted",
        "cap_front_collar_raw",
        "collar_bolt_guide",
        head="hex",
        radius=0.022,
        height=0.018,
        washer=0.032,
        slot="painted-iron",
    )
    g.mat("cap_front_collar_m", "cap_front_collar_bolted", "painted-iron")
    parts.append("cap_front_collar_m")

    # 6b. Horizontal forged-steel windshaft (`windshaft_axle`, static, does NOT penetrate cap_front_collar!)
    g.rod("windshaft_axle", [0.0, y_col_front - BUTT, z_hub], [0.0, y_col_front - 1.36, z_hub], r_shaft, sides=24)
    g.mat("windshaft_axle_m", "windshaft_axle", "steel")
    parts.append("windshaft_axle_m")

    # 6c. Static bearing pedestal bracket (`cap_bearing_bracket`) + open-bore bronze pillow-block bearing (`cap_pillow_bearing`)
    r_bear_out = 0.165
    br_z_top = g.let("br_z_top", z_hub - r_bear_out - BUTT)
    br_z_bot = g.let("br_z_bot", z_hub - col_h_half)
    br_h = g.let("br_h", br_z_top - br_z_bot)
    br_len = 0.64
    g.box(
        "cap_bearing_bracket",
        [0.44, br_len, br_h],
        [0.0, y_col_front - BUTT - br_len * 0.5, br_z_bot + br_h * 0.5],
    )
    g.mat("cap_bearing_bracket_m", "cap_bearing_bracket", "painted-iron")
    parts.append("cap_bearing_bracket_m")

    y_annulus(g, "cap_pillow_bearing", r_bore, r_bear_out, y_col_front - 0.08, 0.52, z_hub, sides=24, chaikin=False)
    g.mat("cap_pillow_bearing_m", "cap_pillow_bearing", "bronze")
    parts.append("cap_pillow_bearing_m")

    # 6d. Rear & front static bronze shaft keeper rings (`shaft_keeper_b`, `shaft_keeper_f`, ~1.5 mm clear of SDS poll head!)
    y_annulus(g, "shaft_keeper_b", r_bore, 0.175, y_hub + 0.24 + 0.0585, 0.06, z_hub, sides=24, chaikin=False)
    g.mat("shaft_keeper_b_m", "shaft_keeper_b", "bronze")
    parts.append("shaft_keeper_b_m")

    y_annulus(g, "shaft_keeper_f", r_bore, 0.175, y_hub - 0.24 + 0.0015, 0.06, z_hub, sides=24, chaikin=False)
    g.mat("shaft_keeper_f_m", "shaft_keeper_f", "bronze")
    parts.append("shaft_keeper_f_m")

    # =========================================================================
    # 7. ROUND 2/6: Articulated 4-Blade Lattice Windmill Sail Rotor (`windmill_sail_*`)
    #    Every rotating part starts with `windmill_sail_` so mujoco_bell_test.py
    #    groups them as one rigid rotor spinning around Y = [0, 1, 0]!
    # =========================================================================
    # 7a. Chaikin SDS (limit=1, limit_normals=1) open-bore cast-iron poll head
    r_poll_bore = r_shaft + 0.012  # 0.122 m open bore -> CoACD 0-clip 360 deg free spin around r=0.11 shaft!
    r_poll_out = 0.27
    L_poll = 0.48  # y in [y_hub - 0.24, y_hub + 0.24]
    y_annulus(g, "windmill_sail_poll_head", r_poll_bore, r_poll_out, y_hub + L_poll * 0.5, L_poll, z_hub, sides=24, chaikin=True)
    g.mat("windmill_sail_poll_head_m", "windmill_sail_poll_head", "painted-iron")
    parts.append("windmill_sail_poll_head_m")

    # 7b. 4 Tapered Oak Sail Stocks + Lattice Grids + Furled Cream Canvas Rolls in 45 deg X-formation
    r_stock_in = r_poll_out - 0.0125  # seats ~1.4 mm clear of Chaikin SDS poll-head outer wall (0 clips & <=3 mm audit!)
    r_stock_out = 4.28
    L_stock = r_stock_out - r_stock_in
    stock_w = 0.15   # tangential width
    stock_d = 0.14   # axial depth along Y

    r_lat0 = 0.90
    r_lat1 = 4.22
    L_lat = r_lat1 - r_lat0
    n_bars = 10
    bar_t_len = 0.78
    bar_r_w = 0.045
    bar_dy = 0.044

    for b_idx in range(4):
        ang = math.radians(45.0 + 90.0 * b_idx)

        # Tapered oak sail stock
        st_id = f"windmill_sail_stock_{b_idx}"
        blade_box(
            g, st_id,
            [L_stock, stock_d, stock_w],
            [r_stock_in + L_stock * 0.5, 0.0, 0.0],
            ang, y_hub, z_hub,
        )
        g.mat(f"{st_id}_m", st_id, "timber")
        parts.append(f"{st_id}_m")

        # Leading-edge windboard on -t side of stock
        ld_w = 0.18
        ld_id = f"windmill_sail_lead_{b_idx}"
        blade_box(
            g, ld_id,
            [L_lat, 0.046, ld_w],
            [r_lat0 + L_lat * 0.5, 0.0, -(stock_w * 0.5 + BUTT + ld_w * 0.5)],
            ang, y_hub, z_hub,
        )
        g.mat(f"{ld_id}_m", ld_id, "timber")
        parts.append(f"{ld_id}_m")

        # 10 transverse wooden sail-bars extending +0.78 m to trailing +t side of stock
        t_bar_start = stock_w * 0.5 + BUTT
        for j in range(n_bars):
            r_bar = r_lat0 + (L_lat * j) / (n_bars - 1)
            bid = f"windmill_sail_bar_{b_idx}_{j}"
            blade_box(
                g, bid,
                [bar_r_w, bar_dy, bar_t_len],
                [r_bar, 0.0, t_bar_start + bar_t_len * 0.5],
                ang, y_hub, z_hub,
            )
            g.mat(f"{bid}_m", bid, "timber")
            parts.append(f"{bid}_m")

        # Longitudinal trailing hemlock rail tying the outer tips of the 10 sail-bars
        rail_t_w = 0.042
        rl_id = f"windmill_sail_rail_{b_idx}"
        blade_box(
            g, rl_id,
            [L_lat + bar_r_w, bar_dy, rail_t_w],
            [r_lat0 + L_lat * 0.5, 0.0, t_bar_start + bar_t_len + BUTT + rail_t_w * 0.5],
            ang, y_hub, z_hub,
        )
        g.mat(f"{rl_id}_m", rl_id, "timber")
        parts.append(f"{rl_id}_m")

        # Mid-span longitudinal lattice purlin seated BUTT-flush on rear (+dy) face of sail-bars
        pur_dy = 0.024
        pur_id = f"windmill_sail_purlin_{b_idx}"
        blade_box(
            g, pur_id,
            [L_lat, pur_dy, 0.036],
            [r_lat0 + L_lat * 0.5, bar_dy * 0.5 + BUTT + pur_dy * 0.5, t_bar_start + bar_t_len * 0.5],
            ang, y_hub, z_hub,
        )
        g.mat(f"{pur_id}_m", pur_id, "timber")
        parts.append(f"{pur_id}_m")

        # Furled cream canvas reefing roll seated BUTT-clear along the front (-dy) face of the sail-bars
        canv_dy = 0.078
        canv_t_w = 0.30
        cv_id = f"windmill_sail_canvas_{b_idx}"
        blade_box(
            g, cv_id,
            [L_lat - 0.04, canv_dy, canv_t_w],
            [r_lat0 + L_lat * 0.5, -(bar_dy * 0.5 + BUTT + canv_dy * 0.5), t_bar_start + 0.03 + canv_t_w * 0.5],
            ang, y_hub, z_hub,
        )
        g.mat(f"{cv_id}_m", cv_id, "chipped-limestone")
        parts.append(f"{cv_id}_m")

    # =========================================================================
    # 8. ROUND 3/6: Rear 10-Blade Self-Winding Fantail Wheel (`fantail_*`)
    #    on the North (+Y) rear of the boat cap.
    #    CRITICAL: NEVER use "sail" or "waterwheel" in fantail part names!
    # =========================================================================
    ft_x = 0.48
    ft_beam_w = 0.12
    ft_beam_h = 0.14
    z_ft_beam = g.let("z_ft_beam", z_dome0 + 0.30)       # ~10.14 m (above cap_eave_skirt)
    L_ft_beam = 1.48
    y_ft_end = g.let("y_ft_end", y_cap_rear + L_ft_beam) # ~+3.66 m at default
    y_ft_post = g.let("y_ft_post", y_ft_end - 0.36)      # ~+3.30 m
    z_ft_hub = g.let("z_ft_hub", z_dome0 + 1.70)         # ~11.54 m
    y_ft_wheel = g.let("y_ft_wheel", y_ft_post + 0.18)   # ~+3.48 m

    # Twin cantilevered oak tail-beams (`fantail_beam_l`, `fantail_beam_r`)
    for s_lbl, sgn in (("l", -1.0), ("r", 1.0)):
        bid = f"fantail_beam_{s_lbl}"
        g.box(bid, [ft_beam_w, L_ft_beam - BUTT, ft_beam_h], [sgn * ft_x, y_cap_rear + BUTT + (L_ft_beam - BUTT) * 0.5, z_ft_beam])
        g.mat(f"{bid}_m", bid, "timber")
        parts.append(f"{bid}_m")

        # Diagonal timber raking strut bracing tail-beam down onto upper smock wall
        ft_st_r = 0.048
        z_ft_st_bot = g.let(f"z_ft_st_bot_{s_lbl}", z_smock1 - 0.85)
        t_ft_st = g.let(f"t_ft_st_{s_lbl}", (z_ft_st_bot - z_smock0) / smock_h)
        R_ft_wall = g.let(f"R_ft_wall_{s_lbl}", R_smock_bot + (R_smock_top - R_smock_bot) * t_ft_st)
        sid = f"fantail_strut_{s_lbl}"
        g.rod(
            sid,
            [sgn * ft_x, R_ft_wall + ft_st_r * 0.72 + BUTT, z_ft_st_bot],
            [sgn * ft_x, y_cap_rear + 1.12, z_ft_beam - ft_beam_h * 0.5 - BUTT - ft_st_r * 0.56],
            ft_st_r,
            sides=6,
        )
        g.mat(f"{sid}_m", sid, "timber")
        parts.append(f"{sid}_m")

        # Upright A-frame bearing post rising from tail-beam to top bearing crossbar
        ft_p_r = 0.044
        pid = f"fantail_post_{s_lbl}"
        g.rod(
            pid,
            [sgn * ft_x, y_ft_post, z_ft_beam + ft_beam_h * 0.5 + BUTT + ft_p_r * 0.25],
            [sgn * 0.16, y_ft_post, z_ft_hub - 0.06 - BUTT - ft_p_r * 0.25],
            ft_p_r,
            sides=6,
        )
        g.mat(f"{pid}_m", pid, "timber")
        parts.append(f"{pid}_m")

    # Horizontal cross-ties between twin tail-beams
    tie_len = 2.0 * ft_x - ft_beam_w - 2.0 * BUTT
    for t_idx, dy_tie in enumerate((0.62, L_ft_beam - 0.18)):
        tid = f"fantail_tie_{t_idx}"
        g.box(tid, [tie_len, 0.10, 0.10], [0.0, y_cap_rear + dy_tie, z_ft_beam])
        g.mat(f"{tid}_m", tid, "timber")
        parts.append(f"{tid}_m")

    # Top bearing crossbar (`fantail_head_bar`)
    g.box("fantail_head_bar", [0.46, 0.12, 0.12], [0.0, y_ft_post, z_ft_hub])
    g.mat("fantail_head_bar_m", "fantail_head_bar", "timber")
    parts.append("fantail_head_bar_m")

    # Cast-iron fantail axle (`fantail_axle`) & hub (`fantail_hub`)
    r_ft_axle = 0.032
    g.rod(
        "fantail_axle",
        [0.0, y_ft_post + 0.06 + BUTT, z_ft_hub],
        [0.0, y_ft_wheel + 0.10, z_ft_hub],
        r_ft_axle,
        sides=16,
    )
    g.mat("fantail_axle_m", "fantail_axle", "painted-iron")
    parts.append("fantail_axle_m")

    r_ft_hub_out = 0.16
    y_annulus(g, "fantail_hub", r_ft_axle + BUTT, r_ft_hub_out, y_ft_wheel + 0.05, 0.10, z_ft_hub, sides=20, chaikin=False)
    g.mat("fantail_hub_m", "fantail_hub", "painted-iron")
    parts.append("fantail_hub_m")

    # Intermediate timber stiffening ring (`fantail_rim`, seated BUTT-clear on -Y face of blades)
    ft_blade_dy = 0.028
    y_annulus(
        g, "fantail_rim",
        0.70, 0.745,
        y_ft_wheel - ft_blade_dy * 0.5 - BUTT, 0.036,
        z_ft_hub, sides=24, chaikin=False,
    )
    g.mat("fantail_rim_m", "fantail_rim", "timber")
    parts.append("fantail_rim_m")

    # 10 radiating timber fan spokes + wider paddles (`fantail_spoke_0..9`, `fantail_blade_0..9`, r_outer = 1.28 m)
    r_ft_in = r_ft_hub_out + BUTT
    r_ft_mid = 0.36
    r_ft_out = 1.28
    L_ft_spoke = r_ft_mid - r_ft_in
    L_ft_blade = r_ft_out - (r_ft_mid + BUTT)
    ft_spoke_w = 0.056
    ft_blade_w = 0.18
    for i in range(10):
        ang_ft = i * (2.0 * math.pi / 10.0)
        fs_id = f"fantail_spoke_{i}"
        blade_box(
            g, fs_id,
            [L_ft_spoke, ft_blade_dy, ft_spoke_w],
            [r_ft_in + L_ft_spoke * 0.5, 0.0, 0.0],
            ang_ft, y_ft_wheel, z_ft_hub,
        )
        g.mat(f"{fs_id}_m", fs_id, "timber")
        parts.append(f"{fs_id}_m")

        fb_id = f"fantail_blade_{i}"
        blade_box(
            g, fb_id,
            [L_ft_blade, ft_blade_dy, ft_blade_w],
            [r_ft_mid + BUTT + L_ft_blade * 0.5, 0.0, 0.0],
            ang_ft, y_ft_wheel, z_ft_hub,
        )
        g.mat(f"{fb_id}_m", fb_id, "timber")
        parts.append(f"{fb_id}_m")

    # =========================================================================
    # 9. ROUND 5/6: Forged Hardware, Portal Lanterns, Wall Tie-Plates,
    #    Spare Millstones, Gallery Hoist Davit & Staved Oak Barrels
    #    CRITICAL: NEVER include "sail" or "wheel" in any static part name!
    # =========================================================================

    # 9a. Twin Chaikin SDS (limit=1) Forged Iron & Warm-Opal Portal Lantern Sconces
    #     Flanking the South (-Y) arched cartway portal, strictly clear of voussoirs & quoins.
    z_lan_bp = z_spring + 0.34   # ~2.43 m (voussoir outer x <= 0.875 m here; quoin inner x >= 0.993 m)
    lan_bp_w, lan_bp_h, lan_bp_d = 0.056, 0.24, 0.022
    y_lan_bp_back = g.let("y_lan_bp_back", -r_base_at(z_lan_bp - lan_bp_h * 0.5) - BUTT)
    y_lan_bp_front = g.let("y_lan_bp_front", y_lan_bp_back - lan_bp_d)
    lan_arm_len = 0.22
    y_lan_c = g.let("y_lan_c", y_lan_bp_front - lan_arm_len)
    z_lan_arm = z_lan_bp + 0.06
    z_lan_cap_top = z_lan_arm - 0.014 - BUTT
    lan_cap_h = 0.085
    lan_body_h = 0.19
    lan_base_h = 0.048
    z_lan_cap_bot = z_lan_cap_top - lan_cap_h
    z_lan_base_top = z_lan_cap_bot - lan_body_h
    z_lan_base_bot = z_lan_base_top - lan_base_h

    # Chaikin SDS octagonal lantern cap profile (local z in [0, lan_cap_h])
    lan_cap_prof = [
        [0.0, 0.0],
        [0.098, 0.0],
        [0.094, 0.018],
        [0.055, 0.058],
        [0.022, lan_cap_h],
        [0.0, lan_cap_h],
    ]
    # Chaikin SDS octagonal lantern base profile (local z in [0, lan_base_h])
    lan_base_prof = [
        [0.0, 0.0],
        [0.036, 0.0],
        [0.072, 0.024],
        [0.082, lan_base_h],
        [0.0, lan_base_h],
    ]
    # Warm-opal inner glass core (sits BUTT on lantern base, >= 4 mm radial & top air clearance!)
    lan_opal_h = lan_body_h - 0.008  # 8 mm top air gap below cap
    lan_opal_prof = [
        [0.0, 0.0],
        [0.050, 0.0],
        [0.058, lan_opal_h * 0.5],
        [0.054, lan_opal_h],
        [0.0, lan_opal_h],
    ]

    for s_lbl, sgn in (("l", -1.0), ("r", 1.0)):
        lx = sgn * 0.945
        # Wall backplate
        bp_id = f"portal_lantern_bp_{s_lbl}"
        g.box(bp_id, [lan_bp_w, lan_bp_d, lan_bp_h], [lx, y_lan_bp_back - lan_bp_d * 0.5, z_lan_bp])
        g.mat(f"{bp_id}_m", bp_id, "painted-iron")
        parts.append(f"{bp_id}_m")

        # Horizontal forged iron bracket arm
        arm_id = f"portal_lantern_arm_{s_lbl}"
        g.box(arm_id, [0.024, lan_arm_len + 0.03, 0.024], [lx, y_lan_bp_front - BUTT - (lan_arm_len + 0.03) * 0.5, z_lan_arm])
        g.mat(f"{arm_id}_m", arm_id, "painted-iron")
        parts.append(f"{arm_id}_m")

        # Diagonal scroll strut under arm
        br_id = f"portal_lantern_brace_{s_lbl}"
        g.rod(
            br_id,
            [lx, y_lan_bp_front - BUTT - 0.007, z_lan_bp - 0.08],
            [lx, y_lan_bp_front - 0.14, z_lan_arm - 0.012 - BUTT - 0.010],
            0.009,
            sides=8,
        )
        g.mat(f"{br_id}_m", br_id, "painted-iron")
        parts.append(f"{br_id}_m")

        # Chaikin SDS octagonal forged-iron lantern cap
        cap_rev = f"portal_lantern_cap_{s_lbl}_rev"
        cap_sds = f"portal_lantern_cap_{s_lbl}_sds"
        cap_id = f"portal_lantern_cap_{s_lbl}"
        g.n(cap_rev, "revolve", profile=lan_cap_prof, sides=8)
        g.n(cap_sds, "subdivide", [cap_rev], crease_method="chaikin", limit=1, limit_normals=1)
        g.xf(cap_id, cap_sds, t=[lx, y_lan_c, z_lan_cap_bot])
        g.mat(f"{cap_id}_m", cap_id, "painted-iron")
        parts.append(f"{cap_id}_m")

        # Chaikin SDS octagonal forged-iron lantern base
        base_rev = f"portal_lantern_base_{s_lbl}_rev"
        base_sds = f"portal_lantern_base_{s_lbl}_sds"
        base_id = f"portal_lantern_base_{s_lbl}"
        g.n(base_rev, "revolve", profile=lan_base_prof, sides=8)
        g.n(base_sds, "subdivide", [base_rev], crease_method="chaikin", limit=1, limit_normals=1)
        g.xf(base_id, base_sds, t=[lx, y_lan_c, z_lan_base_bot])
        g.mat(f"{base_id}_m", base_id, "painted-iron")
        parts.append(f"{base_id}_m")

        # 4 slender forged-iron corner cage ribs (radial r = 0.068 m -> >= 10 mm clear of r=0.058 opal!)
        for r_idx in range(4):
            ang_r = (r_idx + 0.5) * (math.pi * 0.5)
            rx_r = lx + 0.068 * math.cos(ang_r)
            ry_r = y_lan_c + 0.068 * math.sin(ang_r)
            rib_id = f"portal_lantern_rib_{s_lbl}_{r_idx}"
            g.rod(rib_id, [rx_r, ry_r, z_lan_base_top - 0.002], [rx_r, ry_r, z_lan_cap_bot - BUTT], 0.006, sides=6)
            g.mat(f"{rib_id}_m", rib_id, "painted-iron")
            parts.append(f"{rib_id}_m")

        # Warm-opal inner glass core (Chaikin SDS, seated BUTT on base, >= 8 mm clear of cap & >= 8 mm clear of ribs)
        op_rev = f"portal_lantern_opal_{s_lbl}_rev"
        op_sds = f"portal_lantern_opal_{s_lbl}_sds"
        op_id = f"portal_lantern_opal_{s_lbl}"
        g.n(op_rev, "revolve", profile=lan_opal_prof, sides=12)
        g.n(op_sds, "subdivide", [op_rev], crease_method="chaikin", limit=1, limit_normals=1)
        g.xf(op_id, op_sds, t=[lx, y_lan_c, z_lan_base_top + BUTT])
        g.mat(f"{op_id}_m", op_id, "opal")
        parts.append(f"{op_id}_m")

    # 9b. 8 Forged Wrought-Iron Wall Tie-Plate Anchors (`Maueranker`)
    #     2 anchors on each of the 4 diagonal stone base facets (f = 1, 3, 5, 7: NE, NW, SW, SE),
    #     at z = 2.35 m, u = +/- 0.38 m (clear of windows, portal, quoins, millstones & gallery struts).
    z_ma = 2.35
    ma_v_h, ma_v_w, ma_v_d = 0.44, 0.048, 0.020
    ma_h_w, ma_h_h, ma_h_d = 0.24, 0.042, 0.018
    ma_boss_sz, ma_boss_d = 0.068, 0.022
    r_ma_v = g.let("r_ma_v", r_base_at(z_ma - ma_v_h * 0.5) + BUTT + ma_v_d * 0.5)
    r_ma_h = g.let("r_ma_h", r_ma_v + ma_v_d * 0.5 + BUTT + ma_h_d * 0.5)
    r_ma_b = g.let("r_ma_b", r_ma_h + ma_h_d * 0.5 + BUTT + ma_boss_d * 0.5)

    for f_idx, f_num in enumerate((1, 3, 5, 7)):
        ang_f = f_num * (math.pi / 4.0)
        cf, sf = math.cos(ang_f), math.sin(ang_f)
        for u_idx, u_ma in enumerate((-0.38, 0.38)):
            tag = f"maueranker_{f_idx}_{u_idx}"
            # Vertical forged anchor bar
            rot_box(
                g, f"{tag}_v", [ma_v_d, ma_v_w, ma_v_h],
                [r_ma_v * cf - u_ma * sf, r_ma_v * sf + u_ma * cf], z_ma, ang_f,
            )
            g.mat(f"{tag}_v_m", f"{tag}_v", "painted-iron")
            parts.append(f"{tag}_v_m")

            # Horizontal forged cross-bar
            rot_box(
                g, f"{tag}_h", [ma_h_d, ma_h_w, ma_h_h],
                [r_ma_h * cf - u_ma * sf, r_ma_h * sf + u_ma * cf], z_ma, ang_f,
            )
            g.mat(f"{tag}_h_m", f"{tag}_h", "painted-iron")
            parts.append(f"{tag}_h_m")

            # Central forged square bolt boss
            rot_box(
                g, f"{tag}_boss", [ma_boss_d, ma_boss_sz, ma_boss_sz],
                [r_ma_b * cf - u_ma * sf, r_ma_b * sf + u_ma * cf], z_ma, ang_f,
            )
            g.mat(f"{tag}_boss_m", f"{tag}_boss", "painted-iron")
            parts.append(f"{tag}_boss_m")

    # 9c. Two Spare Carved Open-Bore Limestone Millstones (`spare_millstone_se`, `spare_millstone_sw`)
    #     Seated on timber resting chocks at z = 0 beside the SE (f=7) and SW (f=5) plinth facets.
    ms_r_out = 0.54
    ms_r_eye = 0.11
    ms_thick = 0.18
    ms_band_r_in = ms_r_out + 0.001   # 1 mm clearance -> 0 clip & <= 3 mm audit contact!
    ms_band_r_out = ms_band_r_in + 0.015
    ms_band_thick = 0.15
    ms_chock_h = 0.07
    z_ms_c = ms_chock_h + BUTT + ms_band_r_out  # ~0.6265 m
    r_ms = g.let("r_ms", R_base + 0.16 + 0.06 + ms_thick * 0.5)  # 0.06 m clear of plinth

    ms_stone_prof = [
        [ms_r_eye, -ms_thick * 0.5],
        [ms_r_out, -ms_thick * 0.5],
        [ms_r_out, ms_thick * 0.5],
        [ms_r_eye, ms_thick * 0.5],
        [ms_r_eye, -ms_thick * 0.5],
    ]
    ms_band_prof = [
        [ms_band_r_in, -ms_band_thick * 0.5],
        [ms_band_r_out, -ms_band_thick * 0.5],
        [ms_band_r_out, ms_band_thick * 0.5],
        [ms_band_r_in, ms_band_thick * 0.5],
        [ms_band_r_in, -ms_band_thick * 0.5],
    ]

    for ms_lbl, ang_ms in (("se", -math.pi * 0.25), ("sw", -math.pi * 0.75)):
        cm, sm = math.cos(ang_ms), math.sin(ang_ms)
        mx = r_ms * cm
        my = r_ms * sm

        # Timber resting chock grounded at z = 0 and seated BUTT against plinth
        ch_id = f"spare_millstone_{ms_lbl}_chock"
        rot_box(g, ch_id, [ms_thick + 0.12 - 2.0 * BUTT, 0.56, ms_chock_h], [mx, my], ms_chock_h * 0.5, ang_ms)
        g.mat(f"{ch_id}_m", ch_id, "timber")
        parts.append(f"{ch_id}_m")

        # Open-bore carved limestone millstone (revolve around Z, rotate to align axis with facet normal)
        st_rev = f"spare_millstone_{ms_lbl}_rev"
        st_rot1 = f"spare_millstone_{ms_lbl}_r1"
        st_id = f"spare_millstone_{ms_lbl}"
        g.n(st_rev, "revolve", profile=ms_stone_prof, sides=28)
        g.xf(st_rot1, st_rev, r=[0.0, math.pi * 0.5, 0.0])  # local +Z -> +X
        g.xf(st_id, st_rot1, r=[0.0, 0.0, ang_ms], t=[mx, my, z_ms_c])
        # 24 radial grinding-furrow grooves on outer face (`0x8007` g.ticks)
        ms_circ = f"spare_millstone_{ms_lbl}_circ"
        ms_fur = f"spare_millstone_{ms_lbl}_furrows"
        r_ms_face = r_ms + ms_thick * 0.5
        g.outline(
            ms_circ,
            at=[r_ms_face * cm, r_ms_face * sm, z_ms_c],
            r=[math.pi * 0.5, 0.0, ang_ms + math.pi * 0.5],
            shape="circle",
            radius=0.32,
            sides=32,
        )
        g.ticks(ms_fur, st_id, ms_circ, count=24, length=0.34, width=0.010, depth=0.006, side="centre")
        g.mat(f"{st_id}_m", ms_fur, "limestone")
        parts.append(f"{st_id}_m")

        # Forged iron outer binding band (`r_bore = r_outer + 0.001 m`, zero clip!)
        bd_rev = f"spare_millstone_{ms_lbl}_band_rev"
        bd_rot1 = f"spare_millstone_{ms_lbl}_band_r1"
        bd_id = f"spare_millstone_{ms_lbl}_band"
        g.n(bd_rev, "revolve", profile=ms_band_prof, sides=28)
        g.xf(bd_rot1, bd_rev, r=[0.0, math.pi * 0.5, 0.0])
        g.xf(bd_id, bd_rot1, r=[0.0, 0.0, ang_ms], t=[mx, my, z_ms_c])
        g.mat(f"{bd_id}_m", bd_id, "painted-iron")
        parts.append(f"{bd_id}_m")

    # 9d. Gallery Sack-Hoist Timber Davit Crane + Turned Chaikin SDS (limit=1) Iron Pulley
    #     Mounted on the West (-X) gallery deck (strictly outside front sail-rotor zone!).
    x_dp = g.let("x_dp", -(R_gal - 0.42))
    dp_w = 0.13
    dp_h = 2.35
    z_dp_bot = g.let("z_dp_bot", z_gal1 + BUTT)
    z_dp_top = g.let("z_dp_top", z_dp_bot + dp_h)
    g.box("hoist_davit_post", [dp_w, dp_w, dp_h], [x_dp, 0.0, z_dp_bot + dp_h * 0.5])
    g.mat("hoist_davit_post_m", "hoist_davit_post", "timber")
    parts.append("hoist_davit_post_m")

    # Horizontal projecting oak jib beam extending outward in -X past gallery rim
    jib_h = 0.12
    jib_w = 0.12
    x_jib_in = g.let("x_jib_in", x_dp + 0.18)
    x_jib_tip = g.let("x_jib_tip", -(R_gal + 0.72))
    jib_len = g.let("jib_len", x_jib_in - x_jib_tip)
    z_jib_bot = g.let("z_jib_bot", z_dp_top + BUTT)
    z_jib_c = g.let("z_jib_c", z_jib_bot + jib_h * 0.5)
    g.box("hoist_davit_jib", [jib_len, jib_w, jib_h], [x_jib_tip + jib_len * 0.5, 0.0, z_jib_c])
    g.mat("hoist_davit_jib_m", "hoist_davit_jib", "timber")
    parts.append("hoist_davit_jib_m")

    # Diagonal oak knee brace supporting jib beam
    g.rod(
        "hoist_davit_brace",
        [x_dp - dp_w * 0.5 - BUTT - 0.036, 0.0, z_dp_top - 0.68],
        [x_dp - 0.68, 0.0, z_jib_bot - BUTT - 0.026],
        0.042,
        sides=6,
    )
    g.mat("hoist_davit_brace_m", "hoist_davit_brace", "timber")
    parts.append("hoist_davit_brace_m")

    # Forged iron U-clevis & pulley pin hanging under jib tip
    x_pul = g.let("x_pul", x_jib_tip + 0.18)
    clev_t = 0.016
    clev_w_x = 0.072
    clev_span_y = 0.088
    clev_drop = 0.25
    z_clev_top = g.let("z_clev_top", z_jib_bot - BUTT - clev_t * 0.5)
    z_pul = g.let("z_pul", z_jib_bot - BUTT - clev_t - clev_drop + 0.04)

    g.box("hoist_davit_clevis_top", [clev_w_x, clev_span_y, clev_t], [x_pul, 0.0, z_clev_top])
    g.mat("hoist_davit_clevis_top_m", "hoist_davit_clevis_top", "painted-iron")
    parts.append("hoist_davit_clevis_top_m")

    for s_lbl, sgn in (("l", -1.0), ("r", 1.0)):
        ck_id = f"hoist_davit_clevis_{s_lbl}"
        g.box(
            ck_id,
            [clev_w_x, clev_t, clev_drop],
            [x_pul, sgn * (clev_span_y * 0.5 - clev_t * 0.5), z_jib_bot - BUTT - clev_t - BUTT - clev_drop * 0.5],
        )
        g.mat(f"{ck_id}_m", ck_id, "painted-iron")
        parts.append(f"{ck_id}_m")

    r_pul_pin = 0.016
    y_pin_half = clev_span_y * 0.5 - clev_t - BUTT
    g.rod("hoist_davit_pin", [x_pul, -y_pin_half, z_pul], [x_pul, y_pin_half, z_pul], r_pul_pin, sides=16)
    g.mat("hoist_davit_pin_m", "hoist_davit_pin", "steel")
    parts.append("hoist_davit_pin_m")

    # Turned Chaikin SDS (limit=1) open-bore iron pulley (actual SDS bore ~ r_pin + 0.002 m, NEVER use "wheel"!)
    r_pul_bore = r_pul_pin - 0.0025
    r_pul_out = 0.14
    r_pul_groove = 0.116
    pul_w = 0.044
    pul_prof = [
        [r_pul_bore, -pul_w * 0.5],
        [r_pul_out, -pul_w * 0.5],
        [r_pul_out, -pul_w * 0.28],
        [r_pul_groove, 0.0],
        [r_pul_out, pul_w * 0.28],
        [r_pul_out, pul_w * 0.5],
        [r_pul_bore, pul_w * 0.5],
        [r_pul_bore, -pul_w * 0.5],
    ]
    g.n("hoist_davit_pulley_rev", "revolve", profile=pul_prof, sides=24)
    g.n("hoist_davit_pulley_sds", "subdivide", ["hoist_davit_pulley_rev"], crease_method="chaikin", limit=1, limit_normals=1)
    g.xf("hoist_davit_pulley", "hoist_davit_pulley_sds", r=[math.pi * 0.5, 0.0, 0.0], t=[x_pul, 0.0, z_pul])
    g.mat("hoist_davit_pulley_m", "hoist_davit_pulley", "painted-iron")
    parts.append("hoist_davit_pulley_m")

    # 9e. Pair of Chaikin SDS (limit=1) Staved Oak Barrels with 3 Forged Iron Hoops Each
    #     Seated on timber skids at z = 0 beside the NW (f=3, ang = 3*pi/4) masonry plinth.
    ang_nw = 3.0 * math.pi * 0.25
    cnw, snw = math.cos(ang_nw), math.sin(ang_nw)
    skid_h = 0.06
    bar_h = 0.78
    bar_r_end = 0.23
    bar_r_belly = 0.285
    z_bar0 = skid_h + BUTT
    skid_d = 0.62
    r_bar = g.let("r_bar", R_base + 0.16 + BUTT + skid_d * 0.5)

    # Timber barrel skid platform seated BUTT against NW plinth at z = 0
    rot_box(g, "barrel_skid_0", [skid_d, 1.32, skid_h], [r_bar * cnw, r_bar * snw], skid_h * 0.5, ang_nw)
    g.mat("barrel_skid_0_m", "barrel_skid_0", "timber")
    parts.append("barrel_skid_0_m")

    # Chaikin SDS staved oak barrel profile (local z in [0, bar_h])
    bar_prof = [
        [0.0, 0.0],
        [bar_r_end, 0.0],
        [bar_r_end + 0.032, bar_h * 0.22],
        [bar_r_belly, bar_h * 0.50],
        [bar_r_end + 0.032, bar_h * 0.78],
        [bar_r_end, bar_h],
        [0.0, bar_h],
    ]
    hoop_specs = [
        (0.14, bar_r_end + 0.018),
        (0.50, bar_r_belly - 0.010),
        (0.86, bar_r_end + 0.018),
    ]
    for b_idx, u_bar in enumerate((-0.36, 0.36)):
        bx = r_bar * cnw - u_bar * snw
        by = r_bar * snw + u_bar * cnw

        brev = f"oak_barrel_{b_idx}_rev"
        bsds = f"oak_barrel_{b_idx}_sds"
        bid = f"oak_barrel_{b_idx}"
        g.n(brev, "revolve", profile=bar_prof, sides=20)
        g.n(bsds, "subdivide", [brev], crease_method="chaikin", limit=1, limit_normals=1)
        g.xf(bid, bsds, t=[bx, by, z_bar0])
        g.mat(f"{bid}_m", bid, "timber")
        parts.append(f"{bid}_m")

        # 3 forged iron barrel hoops (`r_inner >= r_barrel + 0.002 m` -> 0 clips, <= 3 mm audit!)
        for h_idx, (zf_h, r_at_h) in enumerate(hoop_specs):
            r_hp_in = r_at_h + 0.0025
            r_hp_out = r_hp_in + 0.010
            hp_h = 0.028
            hp_prof = [
                [r_hp_in, -hp_h * 0.5],
                [r_hp_out, -hp_h * 0.5],
                [r_hp_out, hp_h * 0.5],
                [r_hp_in, hp_h * 0.5],
                [r_hp_in, -hp_h * 0.5],
            ]
            hrev = f"oak_barrel_{b_idx}_hoop_{h_idx}_rev"
            hid = f"oak_barrel_{b_idx}_hoop_{h_idx}"
            g.n(hrev, "revolve", profile=hp_prof, sides=20)
            g.xf(hid, hrev, t=[bx, by, z_bar0 + bar_h * zf_h])
            g.mat(f"{hid}_m", hid, "painted-iron")
            parts.append(f"{hid}_m")

    # 9f. Twin Forged Wrought-Iron Entry Step Handrails flanking the South (-Y) granite steps
    y_hr_lo = g.let("y_hr_lo", -(R_base + 0.14) - BUTT - 0.36 - BUTT - 0.23)
    y_hr_hi = g.let("y_hr_hi", -(R_base + 0.14) - BUTT - 0.14)
    z_hr_p0_lo = 0.21 + BUTT
    z_hr_p1_lo = z_hr_p0_lo + 0.84
    z_hr_p0_hi = 0.42 + BUTT
    z_hr_p1_hi = z_hr_p0_hi + 0.84
    r_hr_p = 0.018

    for s_lbl, sgn in (("l", -1.0), ("r", 1.0)):
        hx = sgn * 0.94
        # Lower & upper forged iron newel posts
        pl_id = f"entry_step_hr_post_lo_{s_lbl}"
        g.rod(pl_id, [hx, y_hr_lo, z_hr_p0_lo], [hx, y_hr_lo, z_hr_p1_lo], r_hr_p, sides=12)
        g.mat(f"{pl_id}_m", pl_id, "painted-iron")
        parts.append(f"{pl_id}_m")

        ph_id = f"entry_step_hr_post_hi_{s_lbl}"
        g.rod(ph_id, [hx, y_hr_hi, z_hr_p0_hi], [hx, y_hr_hi, z_hr_p1_hi], r_hr_p, sides=12)
        g.mat(f"{ph_id}_m", ph_id, "painted-iron")
        parts.append(f"{ph_id}_m")

        # Sloped forged iron top handrail seated cleanly above posts (1.9 mm clear of -Y post rim -> 0 clip & <= 3 mm audit!)
        hr_slope = (z_hr_p1_hi - z_hr_p1_lo) / 0.4505
        tr_id = f"entry_step_hr_top_{s_lbl}"
        g.rod(
            tr_id,
            [hx, y_hr_lo - 0.05, z_hr_p1_lo + r_hr_p + 0.010 - 0.05 * hr_slope],
            [hx, y_hr_hi + 0.05, z_hr_p1_hi + r_hr_p + 0.010 + 0.05 * hr_slope],
            0.016,
            sides=12,
        )
        g.mat(f"{tr_id}_m", tr_id, "painted-iron")
        parts.append(f"{tr_id}_m")

        # Parallel forged iron mid-rail spanning cleanly between the two posts
        mr_id = f"entry_step_hr_mid_{s_lbl}"
        g.rod(
            mr_id,
            [hx, y_hr_lo + r_hr_p + 0.006, z_hr_p1_lo - 0.36],
            [hx, y_hr_hi - r_hr_p - 0.006, z_hr_p1_hi - 0.36],
            0.011,
            sides=10,
        )
        g.mat(f"{mr_id}_m", mr_id, "painted-iron")
        parts.append(f"{mr_id}_m")

    # =========================================================================
    # 10. ROUND 6/6: Interior Stone Millstone Grinding Bed (`Mahlgang` +
    #     Timber Grain Hopper `Mühltrichter` + Upright `king_shaft_inner`)
    #     Centered at (0, 0) inside the hollow ground storey (`z = plinth_h + BUTT`).
    #     CRITICAL: NEVER include "sail" or "wheel" in any node name!
    # =========================================================================
    z_mg0 = plinth_h + BUTT
    mg_plinth_h = 0.36
    z_bed0 = z_mg0 + mg_plinth_h + BUTT
    mg_bed_h = 0.22
    z_run0 = z_bed0 + mg_bed_h + BUTT
    mg_run_h = 0.24
    z_run1 = z_run0 + mg_run_h

    # Dressed stone plinth, bedstone & runner stone (`r = 0.62 m`)
    g.rod("mahlgang_plinth", [0.0, 0.0, z_mg0], [0.0, 0.0, z_mg0 + mg_plinth_h], 0.68, sides=24)
    g.mat("mahlgang_plinth_m", "mahlgang_plinth", "limestone")
    parts.append("mahlgang_plinth_m")

    g.rod("mahlgang_bedstone", [0.0, 0.0, z_bed0], [0.0, 0.0, z_bed0 + mg_bed_h], 0.62, sides=24)
    g.mat("mahlgang_bedstone_m", "mahlgang_bedstone", "limestone")
    parts.append("mahlgang_bedstone_m")

    g.rod("mahlgang_runner", [0.0, 0.0, z_run0], [0.0, 0.0, z_run1], 0.62, sides=24)
    g.mat("mahlgang_runner_m", "mahlgang_runner", "limestone")
    parts.append("mahlgang_runner_m")

    # Octagonal timber vat curb surrounding the grinding stones (30 mm radial clearance)
    z_curb1 = z_run1 + 0.08
    oct_annulus(g, "mahlgang_curb", 0.65, 0.72, 0.65, 0.72, z_bed0, z_curb1)
    g.mat("mahlgang_curb_m", "mahlgang_curb", "timber")
    parts.append("mahlgang_curb_m")

    # 4-legged timber hopper horse + twin cross-bearers seated on top of vat curb
    horse_h = 0.56
    z_horse0 = z_curb1 + BUTT
    z_horse1 = z_horse0 + horse_h
    h_leg_off = 0.484  # r = 0.484 * sqrt(2) = 0.6845 m -> centered on vat curb (r in [0.65, 0.72])
    for l_idx, (hx, hy) in enumerate((
        (-h_leg_off, -h_leg_off), (h_leg_off, -h_leg_off),
        (h_leg_off, h_leg_off), (-h_leg_off, h_leg_off),
    )):
        hl_id = f"mahlgang_horse_leg_{l_idx}"
        g.box(hl_id, [0.07, 0.07, horse_h], [hx, hy, z_horse0 + horse_h * 0.5])
        g.mat(f"{hl_id}_m", hl_id, "timber")
        parts.append(f"{hl_id}_m")

    bar_h = 0.07
    z_bar0 = z_horse1 + BUTT
    z_bar1 = z_bar0 + bar_h
    for b_idx, by in enumerate((-h_leg_off, h_leg_off)):
        hb_id = f"mahlgang_horse_bar_{b_idx}"
        g.box(hb_id, [h_leg_off * 2.0 + 0.14, 0.07, bar_h], [0.0, by, z_bar0 + bar_h * 0.5])
        g.mat(f"{hb_id}_m", hb_id, "timber")
        parts.append(f"{hb_id}_m")

    # Twin transverse hopper cradle rails spanning between the cross-bearers to seat the grain hopper
    cradle_len = h_leg_off * 2.0 - 0.07 - 2.0 * BUTT
    for c_idx, cx in enumerate((-0.155, 0.155)):
        hc_id = f"mahlgang_cradle_{c_idx}"
        g.box(hc_id, [0.055, cradle_len, bar_h], [cx, 0.0, z_bar0 + bar_h * 0.5])
        g.mat(f"{hc_id}_m", hc_id, "timber")
        parts.append(f"{hc_id}_m")

    # Open-bore tapered inverted-frustum timber grain hopper (`Mühltrichter`, clear of king_shaft_inner!)
    z_hop0 = z_bar1 + BUTT
    z_hop1 = z_hop0 + 0.52
    oct_annulus(g, "mahlgang_hopper", 0.125, 0.175, 0.40, 0.45, z_hop0, z_hop1)
    g.mat("mahlgang_hopper_m", "mahlgang_hopper", "timber")
    parts.append("mahlgang_hopper_m")

    # Central vertical oak upright king-shaft rising cleanly from runner stone to gallery underside
    g.rod("king_shaft_inner", [0.0, 0.0, z_run1 + BUTT], [0.0, 0.0, z_gal0 - BUTT], 0.095, sides=16)
    g.mat("king_shaft_inner_m", "king_shaft_inner", "timber")
    parts.append("king_shaft_inner_m")

    g.join("windmill", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -R_base, 0], [0, -1, 0], "facade"),
    }
    kit.module("smock-windmill", controls, g, "windmill", ports)


def main() -> None:
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_windmill(kit)
    kit.close()
    print("Built smock-windmill (Gen 6 Master Convergence — 0x8007 Shingles, Masonry Seams, Quoin Panels, Millstone Furrows, Hardware Rivets/Pegs & Interior Mahlgang)")


if __name__ == "__main__":
    main()

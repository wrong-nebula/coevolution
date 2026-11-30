#!/usr/bin/env python3
"""Procedural Pure-Clay Interior for the Alpine Hay Barn (`barn`) — V2 Co-Evolution.
Matches `public/village-aerial/interiors/barn/scene_input.png` in building-local Z-up coords.
Room interior bounds: X in [-2.76, +2.76], Y in [-3.76, +3.76], floor z0 = 0.20 + BUTT.
Front double barn doors at y = -3.76, x in [-1.15, +1.15] (central aisle unobstructed, z >= 2.45 m head height!).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import BUTT, Kit, Graph, control, port

OUT_DIR = Path(__file__).resolve().parent / "workspace_barn" / "interior"


def add_hollow_ring_z(
    g: Graph,
    parts: list[str],
    tag: str,
    cx: float,
    cy: float,
    cz: float,
    r_in: float,
    r_out: float,
    h: float,
    sides: int = 8,
    mat: str = "iron",
) -> None:
    """Watertight closed manifold hollow ring with axis along Z."""
    hz = h * 0.5
    vs: list[list[float]] = []
    for z in (cz - hz, cz + hz):
        for r in (r_in, r_out):
            for k in range(sides):
                a = 2.0 * math.pi * k / sides
                vs.append([round(cx + r * math.cos(a), 6), round(cy + r * math.sin(a), 6), round(z, 6)])
    fs: list[list[int]] = []
    n = sides
    for k in range(n):
        kn = (k + 1) % n
        ib0, ib1 = k, kn
        ob0, ob1 = n + k, n + kn
        it0, it1 = 2 * n + k, 2 * n + kn
        ot0, ot1 = 3 * n + k, 3 * n + kn
        fs.append([ob0, ob1, ot1, ot0])
        fs.append([ib1, ib0, it0, it1])
        fs.append([ot0, ot1, it1, it0])
        fs.append([ib0, ib1, ob1, ob0])
    g.n(f"{tag}_s", "surface", vertices=vs, faces=fs)
    g.mat(tag, f"{tag}_s", mat)
    parts.append(tag)


def add_hollow_ring_x(
    g: Graph,
    parts: list[str],
    tag: str,
    cx: float,
    cy: float,
    cz: float,
    r_in: float,
    r_out: float,
    w: float,
    sides: int = 16,
    mat: str = "timber",
) -> None:
    """Watertight closed manifold hollow wheel rim/tire ring with axis along X."""
    hx = w * 0.5
    vs: list[list[float]] = []
    for x in (cx - hx, cx + hx):
        for r in (r_in, r_out):
            for k in range(sides):
                a = 2.0 * math.pi * k / sides
                vs.append([round(x, 6), round(cy + r * math.cos(a), 6), round(cz + r * math.sin(a), 6)])
    fs: list[list[int]] = []
    n = sides
    for k in range(n):
        kn = (k + 1) % n
        ib0, ib1 = k, kn
        ob0, ob1 = n + k, n + kn
        it0, it1 = 2 * n + k, 2 * n + kn
        ot0, ot1 = 3 * n + k, 3 * n + kn
        # Outer wall
        fs.append([ob1, ob0, ot0, ot1])
        # Inner wall
        fs.append([ib0, ib1, it1, it0])
        # +X face
        fs.append([ot1, ot0, it0, it1])
        # -X face
        fs.append([ib1, ib0, ob0, ob1])
    g.n(f"{tag}_s", "surface", vertices=vs, faces=fs)
    g.mat(tag, f"{tag}_s", mat)
    parts.append(tag)


def add_sds_barrel(g: Graph, parts: list[str], tag: str, cx: float, cy: float, z0: float, h: float = 0.78, r_mid: float = 0.248) -> None:
    """24-sided smooth bilged staved oak barrel with skin-tight conformal 24-sided forged black-iron hoops."""
    def r_at(zv: float) -> float:
        u = max(0.0, min(1.0, zv / h))
        return r_mid * (0.84 + 0.16 * (1.0 - (2.0 * u - 1.0) ** 2))

    zs = [0.00, 0.06, h * 0.18, h * 0.34, h * 0.50, h * 0.66, h * 0.82, h - 0.06, h]
    prof = [[0.0, 0.0]] + [[round(r_at(zv), 6), round(zv, 6)] for zv in zs] + [[0.0, round(h, 6)]]
    g.lathe(f"{tag}_lth", prof, sides=24, cap="pole")
    g.xf(f"{tag}_x", f"{tag}_lth", t=[cx, cy, z0])
    g.mat(f"{tag}_body", f"{tag}_x", "timber")
    parts.append(f"{tag}_body")

    for hi, hz in enumerate((0.08, h * 0.30, h * 0.70, h - 0.08)):
        r_max = max(r_at(hz - 0.016), r_at(hz), r_at(hz + 0.016))
        add_hollow_ring_z(g, parts, f"{tag}_hp{hi}", cx, cy, z0 + hz, r_max + 0.0012, r_max + 0.011, 0.032, sides=24, mat="iron")


def add_spoked_wheel(g: Graph, parts: list[str], tag: str, cx: float, cy: float, cz: float, r: float = 0.36) -> None:
    """Detailed 8-spoke wooden wheel with hub, wooden felloe rim, and forged iron tire band (0 clips!)."""
    hub_r = 0.056
    hub_w = 0.090
    rim_in = r - 0.052
    rim_out = r - 0.014
    tire_in = rim_out + BUTT
    tire_out = r

    # Hub
    g.n(f"{tag}_hub_c", "cylinder", radius=hub_r, depth=hub_w, sides=10, cap="quad")
    g.xf(f"{tag}_hub_x", f"{tag}_hub_c", r=[0, math.pi * 0.5, 0], t=[cx, cy, cz])
    g.mat(f"{tag}_hub", f"{tag}_hub_x", "timber")
    parts.append(f"{tag}_hub")

    # Wooden felloe rim & forged iron tire band
    add_hollow_ring_x(g, parts, f"{tag}_rim", cx, cy, cz, rim_in, rim_out, 0.052, sides=16, mat="timber")
    add_hollow_ring_x(g, parts, f"{tag}_tire", cx, cy, cz, tire_in, tire_out, 0.054, sides=16, mat="iron")

    # 8 wooden spokes cleanly between hub_r and rim_in
    sp_len = rim_in - hub_r - 0.006
    sp_mid = hub_r + 0.003 + sp_len * 0.5
    for k in range(8):
        a = 2.0 * math.pi * k / 8
        g.box(f"{tag}_sp_{k}_r", [0.026, 0.028, sp_len], [0, 0, 0])
        g.xf(
            f"{tag}_sp_{k}_x",
            f"{tag}_sp_{k}_r",
            r=[a, 0, 0],
            t=[cx, cy - sp_mid * math.sin(a), cz + sp_mid * math.cos(a)],
        )
        g.mat(f"{tag}_sp_{k}", f"{tag}_sp_{k}_x", "timber")
        parts.append(f"{tag}_sp_{k}")


def build_barn_interior(kit: Kit) -> None:
    g = Graph()
    parts: list[str] = []

    z0 = 0.20 + BUTT  # top of barn plinth

    # =========================================================================
    # HERO #3 — Heavy Knee-Braced Timber Hayloft Gallery Framing (`loft_*`)
    # Clear head height z >= 2.45 m throughout the walkable central aisle!
    # =========================================================================
    post_h = 2.25  # z0 + 2.25 = 2.4505 m -> beams start at >= 2.451 m!
    for pi, (px, py) in enumerate(((-1.38, -1.55), (-1.38, 1.55), (1.38, -1.55), (1.38, 1.55))):
        g.box(f"loft_post_{pi}_r", [0.22, 0.22, post_h], [px, py, z0 + post_h * 0.5])
        g.chamfer(f"loft_post_{pi}_c", f"loft_post_{pi}_r", width=0.010, segments=1, profile=0.5, clampOverlap=1)
        g.mat(f"loft_post_{pi}", f"loft_post_{pi}_c", "timber")
        parts.append(f"loft_post_{pi}")

        # Chamfered diagonal knee braces along +/-Y under the longitudinal girders (BUTT-seated on post & girder!)
        br_len = 0.42
        br_half_span = (br_len * 0.5 + 0.05) * math.sqrt(0.5)
        for bi, sy in enumerate((-1, 1)):
            g.box(f"loft_br_{pi}_{bi}_r", [0.10, 0.10, br_len], [0, 0, 0])
            g.xf(
                f"loft_br_{pi}_{bi}_x",
                f"loft_br_{pi}_{bi}_r",
                r=[sy * (-math.pi * 0.25), 0, 0],
                t=[px, py + sy * (0.11 + BUTT + br_half_span), z0 + post_h - br_half_span],
            )
            g.mat(f"loft_br_{pi}_{bi}", f"loft_br_{pi}_{bi}_x", "timber")
            parts.append(f"loft_br_{pi}_{bi}")

    # Massive horizontal longitudinal loft girders (z_bot = z0 + post_h + BUTT = 2.451 m)
    beam_h = 0.22
    z_beam = z0 + post_h + BUTT + beam_h * 0.5
    for side, px in (("l", -1.38), ("r", 1.38)):
        g.box(f"loft_gird_{side}_r", [0.22, 7.20, beam_h], [px, 0.0, z_beam])
        g.mat(f"loft_gird_{side}", f"loft_gird_{side}_r", "timber")
        parts.append(f"loft_gird_{side}")

    # Transverse cross-joists spanning the aisle (BUTT-seated between girders at x = +/-1.27, z_bot >= 2.46 m!)
    for bi, by in enumerate((-2.55, -1.55, 0.0, 1.55, 2.55)):
        g.box(f"loft_joist_{bi}_r", [2.54 - 2 * BUTT, 0.18, 0.18], [0.0, by, z_beam])
        g.mat(f"loft_joist_{bi}", f"loft_joist_{bi}_r", "timber")
        parts.append(f"loft_joist_{bi}")

    # Upper hayloft timber balustrade rail overhead (along left gallery & rear loft)
    z_loft_top = z_beam + beam_h * 0.5 + BUTT
    bal_h = 0.78
    # Left gallery rail along x = -1.38, y in [-2.6, +2.6]
    g.box("loft_rail_l_r", [0.10, 5.20, 0.08], [-1.38, 0.0, z_loft_top + bal_h])
    g.mat("loft_rail_l", "loft_rail_l_r", "timber")
    parts.append("loft_rail_l")
    for ki, ky in enumerate((-2.40, -1.55, -0.70, 0.15, 1.00, 1.85, 2.40)):
        g.box(f"loft_bal_l_{ki}_r", [0.08, 0.08, bal_h - 0.04 - BUTT], [-1.38, ky, z_loft_top + (bal_h - 0.04) * 0.5])
        g.mat(f"loft_bal_l_{ki}", f"loft_bal_l_{ki}_r", "timber")
        parts.append(f"loft_bal_l_{ki}")

    # Rear hayloft gallery rail along y = 1.55, x in [-1.25, +1.25] (seated on loft_joist_3 top!)
    z_joist_top = z_beam + 0.09 + BUTT
    bal_b_h = (z_loft_top + bal_h - 0.04 - BUTT) - z_joist_top
    g.box("loft_rail_b_r", [2.50, 0.10, 0.08], [0.0, 1.55, z_loft_top + bal_h])
    g.mat("loft_rail_b", "loft_rail_b_r", "timber")
    parts.append("loft_rail_b")
    for ki, kx in enumerate((-0.90, -0.30, 0.30, 0.90)):
        g.box(f"loft_bal_b_{ki}_r", [0.08, 0.08, bal_b_h], [kx, 1.55, z_joist_top + bal_b_h * 0.5])
        g.mat(f"loft_bal_b_{ki}", f"loft_bal_b_{ki}_r", "timber")
        parts.append(f"loft_bal_b_{ki}")

    # =========================================================================
    # HERO #2 — Timber Livestock Stalls & Slatted Hay Manger (`stall_*`, `manger_*`)
    # 2 bays on the left (-X) side of the aisle, with 0x8007 plank grooves & oak pegs!
    # =========================================================================
    curb_h = 0.14
    # Heavy base curb beam along stall front (x = -1.58 -> clear of loft posts at x_min = -1.49!)
    g.box("stall_curb_r", [0.14, 3.08, curb_h], [-1.58, 0.06, z0 + curb_h * 0.5])
    g.mat("stall_curb", "stall_curb_r", "timber")
    parts.append("stall_curb")

    # 3 chamfered stall partition walls (2 bays: y in [-1.42, 0.06] and [0.06, 1.54])
    for si, sy in enumerate((-1.42, 0.06, 1.54)):
        g.box(f"stall_div_{si}_r", [1.06, 0.08, 1.18], [-2.20, sy, z0 + 0.59])
        g.chamfer(f"stall_div_{si}_c", f"stall_div_{si}_r", width=0.006, segments=1, profile=0.5, clampOverlap=1)
        g.mat(f"stall_div_{si}", f"stall_div_{si}_c", "timber")
        parts.append(f"stall_div_{si}")

    # Front stall plank wall (rear bay y in [0.12, 1.48]) with 0x8007 horizontal plank grooves & oak pegs!
    z_sf0 = z0 + curb_h + BUTT
    sf_h = 0.96
    g.box("stall_front_b_r", [0.075, 1.36, sf_h], [-1.58, 0.80, z_sf0 + sf_h * 0.5])
    g.mat("stall_front_b_m", "stall_front_b_r", "timber")
    cur_sf = "stall_front_b_m"
    for gi, frac in enumerate((0.25, 0.50, 0.75)):
        zz = z_sf0 + sf_h * frac
        g.guide(f"stall_fg_{gi}", [-1.54, 0.14, zz], [-1.54, 1.46, zz])
        nxt = f"stall_front_s{gi}"
        g.seam(nxt, cur_sf, f"stall_fg_{gi}", width=0.007, depth=0.003, reach=0.08)
        cur_sf = nxt
    g.guide("stall_peg_g", [-1.54, 0.22, z_sf0 + sf_h * 0.5], [-1.54, 1.38, z_sf0 + sf_h * 0.5])
    g.rivets("stall_front_b", cur_sf, "stall_peg_g", pitch=0.22, radius=0.010, height=0.004, reach=0.08, slot="timber")
    parts.append("stall_front_b")

    # Slatted vertical-bar hay rack on front bay (y in [-1.38 + BUTT, 0.02 - BUTT], supported on stall_curb!)
    rack_x = -1.58
    rack_z0 = z_sf0 + 0.34
    rack_h = 0.62
    rack_len = 1.40 - 2 * BUTT
    g.box("manger_rail_bot_r", [0.065, rack_len, 0.055], [rack_x, -0.68, rack_z0])
    g.box("manger_rail_top_r", [0.065, rack_len, 0.055], [rack_x, -0.68, rack_z0 + rack_h])
    g.mat("manger_rail_bot", "manger_rail_bot_r", "timber")
    g.mat("manger_rail_top", "manger_rail_top_r", "timber")
    parts.extend(["manger_rail_bot", "manger_rail_top"])
    # Two vertical rack support posts from stall_curb (z_sf0) up to manger_rail_bot
    rpost_h = (rack_z0 - 0.0275 - BUTT) - z_sf0
    for side, py in (("l", -1.32), ("r", -0.04)):
        g.box(f"manger_post_{side}_r", [0.065, 0.065, rpost_h], [rack_x, py, z_sf0 + rpost_h * 0.5])
        g.mat(f"manger_post_{side}", f"manger_post_{side}_r", "timber")
        parts.append(f"manger_post_{side}")
    bar_h = rack_h - 0.055 - 2 * BUTT
    for bi in range(9):
        by = -1.28 + bi * 0.15
        g.box(f"manger_bar_{bi}_r", [0.032, 0.032, bar_h], [rack_x, by, rack_z0 + rack_h * 0.5])
        g.mat(f"manger_bar_{bi}", f"manger_bar_{bi}_r", "timber")
        parts.append(f"manger_bar_{bi}")

    # Angled feeding trough manger seated cleanly in front of the slatted hay rack (x = -1.28)
    mx, my = -1.28, -0.68
    mw, ml, mh = 0.32, 1.34, 0.34
    # Two short manger support legs
    leg_h_m = 0.16
    for side, dy in (("a", -0.52), ("b", 0.52)):
        g.box(f"manger_leg_{side}_r", [0.08, 0.08, leg_h_m], [mx, my + dy, z0 + leg_h_m * 0.5])
        g.mat(f"manger_leg_{side}", f"manger_leg_{side}_r", "timber")
        parts.append(f"manger_leg_{side}")
    z_m0 = z0 + leg_h_m + BUTT
    g.box("manger_bot_r", [mw, ml, 0.045], [mx, my, z_m0 + 0.0225])
    g.box("manger_f_r", [0.04, ml, mh - 0.045 - BUTT], [mx + mw * 0.5 - 0.02, my, z_m0 + 0.045 + BUTT + (mh - 0.045) * 0.5])
    g.box("manger_b_r", [0.04, ml, mh - 0.045 - BUTT], [mx - mw * 0.5 + 0.02, my, z_m0 + 0.045 + BUTT + (mh - 0.045) * 0.5])
    g.box("manger_el_r", [mw - 0.08 - 2 * BUTT, 0.04, mh - 0.045 - BUTT], [mx, my - ml * 0.5 + 0.02, z_m0 + 0.045 + BUTT + (mh - 0.045) * 0.5])
    g.box("manger_er_r", [mw - 0.08 - 2 * BUTT, 0.04, mh - 0.045 - BUTT], [mx, my + ml * 0.5 - 0.02, z_m0 + 0.045 + BUTT + (mh - 0.045) * 0.5])
    for nm in ("manger_bot", "manger_f", "manger_b", "manger_el", "manger_er"):
        g.mat(nm, f"{nm}_r", "timber")
        parts.append(nm)

    # =========================================================================
    # HERO #1 — Traditional Spoked-Wheel Wooden Handcart (`cart_*`)
    # Parked cleanly on the right (+X) side of the stone aisle!
    # =========================================================================
    cx, cy = 1.92, -0.35
    wheel_r = 0.36
    z_axle = z0 + wheel_r

    # Twin detailed 8-spoke wooden wheels with forged iron tire bands & hubs
    add_spoked_wheel(g, parts, "cart_whl_l", cx - 0.46, cy, z_axle, wheel_r)
    add_spoked_wheel(g, parts, "cart_whl_r", cx + 0.46, cy, z_axle, wheel_r)

    # Forged iron axle beam between hubs (0 clips!)
    g.n("cart_axle_c", "cylinder", radius=0.028, depth=0.82, sides=10, cap="quad")
    g.xf("cart_axle_x", "cart_axle_c", r=[0, math.pi * 0.5, 0], t=[cx, cy, z_axle])
    g.mat("cart_axle", "cart_axle_x", "iron")
    parts.append("cart_axle")

    # Axle bolster block supporting cart bed
    z_bol = z_axle + 0.028 + BUTT + 0.026
    g.box("cart_bolster_r", [0.76, 0.12, 0.052], [cx, cy, z_bol])
    g.mat("cart_bolster", "cart_bolster_r", "timber")
    parts.append("cart_bolster")

    # Timber-plank cart bed + side boards + back board + corner cleats (shifted slightly forward so CoM rests on wheels + front legs!)
    z_bed = z_bol + 0.026 + BUTT + 0.026
    cy_bed = cy - 0.08
    g.box("cart_bed_r", [0.78, 1.18, 0.052], [cx, cy_bed, z_bed])
    g.mat("cart_bed", "cart_bed_r", "timber")
    z_side0 = z_bed + 0.026 + BUTT
    side_h = 0.34
    g.box("cart_sl_r", [0.048, 1.18, side_h], [cx - 0.366, cy_bed, z_side0 + side_h * 0.5])
    g.box("cart_sr_r", [0.048, 1.18, side_h], [cx + 0.366, cy_bed, z_side0 + side_h * 0.5])
    g.box("cart_sb_r", [0.68, 0.048, side_h], [cx, cy_bed + 0.566, z_side0 + side_h * 0.5])
    g.box("cart_sf_r", [0.68, 0.048, side_h], [cx, cy_bed - 0.566, z_side0 + side_h * 0.5])
    for nm in ("cart_sl", "cart_sr", "cart_sb", "cart_sf"):
        g.mat(nm, f"{nm}_r", "timber")
        parts.append(nm)
    parts.append("cart_bed")

    # Twin protruding pulling shafts + front support legs resting cleanly on z0!
    for side, dx in (("l", -0.26), ("r", 0.26)):
        sh_y = cy_bed - 0.59 - BUTT - 0.46
        g.box(f"cart_sh_{side}_r", [0.052, 0.92, 0.052], [cx + dx, sh_y, z_bed])
        g.mat(f"cart_sh_{side}", f"cart_sh_{side}_r", "timber")
        parts.append(f"cart_sh_{side}")
        # Support leg under shaft reaching z0
        sleg_h = z_bed - 0.026 - BUTT - z0
        g.box(f"cart_leg_{side}_r", [0.048, 0.048, sleg_h], [cx + dx, cy_bed - 0.72, z0 + sleg_h * 0.5])
        g.mat(f"cart_leg_{side}", f"cart_leg_{side}_r", "timber")
        parts.append(f"cart_leg_{side}")

    # =========================================================================
    # SMALL PROPS & RUSTIC BARN GEAR
    # =========================================================================
    # 3 Bilged Chaikin SDS (limit=1) staved oak barrels with 4 iron hoops each
    for bi, (bx, by) in enumerate(((2.18, -2.55), (2.15, 2.55), (2.15, 3.18))):
        add_sds_barrel(g, parts, f"bbar_{bi}", bx, by, z0)

    # Upright stack of 8 weathered sawn timber planks seated flat on floor against the right stone wall (x = 2.76 - BUTT!)
    for pi in range(8):
        ph = 1.78 + (pi % 3) * 0.14
        px = (2.76 - BUTT) - 0.019 - (pi % 2) * (0.038 + BUTT)
        py = 0.85 + pi * 0.155
        g.box(f"plank_{pi}_raw", [0.038, 0.13, ph], [px, py, z0 + ph * 0.5])
        g.mat(f"plank_{pi}", f"plank_{pi}_raw", "timber")
        parts.append(f"plank_{pi}")

    # Rustic wooden hay rake & forged pitchfork standing on floor along right stone wall (x = 2.62)
    # 1) Wooden Hay Rake
    rk_x, rk_y = 2.62, -1.88
    rk_hdl_h = 1.55
    g.n("rake_hdl_c", "cylinder", radius=0.016, depth=rk_hdl_h, sides=8, cap="quad")
    g.xf("rake_hdl_x", "rake_hdl_c", t=[rk_x, rk_y, z0 + rk_hdl_h * 0.5])
    g.mat("rake_hdl", "rake_hdl_x", "timber")
    rk_bar_z = z0 + rk_hdl_h + BUTT + 0.018
    g.box("rake_bar_r", [0.036, 0.48, 0.036], [rk_x, rk_y, rk_bar_z])
    g.mat("rake_bar", "rake_bar_r", "timber")
    parts.extend(["rake_hdl", "rake_bar"])
    for ti in range(7):
        ty = rk_y - 0.21 + ti * 0.07
        g.box(f"rake_t_{ti}_r", [0.085, 0.014, 0.014], [rk_x - 0.018 - BUTT - 0.0425, ty, rk_bar_z])
        g.mat(f"rake_t_{ti}", f"rake_t_{ti}_r", "timber")
        parts.append(f"rake_t_{ti}")

    # 2) Forged Pitchfork
    pf_x, pf_y = 2.62, -1.42
    pf_hdl_h = 1.35
    g.n("pfork_hdl_c", "cylinder", radius=0.016, depth=pf_hdl_h, sides=8, cap="quad")
    g.xf("pfork_hdl_x", "pfork_hdl_c", t=[pf_x, pf_y, z0 + pf_hdl_h * 0.5])
    g.mat("pfork_hdl", "pfork_hdl_x", "timber")
    pf_sh_z = z0 + pf_hdl_h + BUTT + 0.012
    g.box("pfork_sh_r", [0.024, 0.26, 0.024], [pf_x, pf_y, pf_sh_z])
    g.mat("pfork_sh", "pfork_sh_r", "iron")
    parts.extend(["pfork_hdl", "pfork_sh"])
    for ti, dy in enumerate((-0.11, -0.036, 0.036, 0.11)):
        g.box(f"pfork_t_{ti}_r", [0.014, 0.014, 0.26], [pf_x, pf_y + dy, pf_sh_z + 0.012 + BUTT + 0.13])
        g.mat(f"pfork_t_{ti}", f"pfork_t_{ti}_r", "iron")
        parts.append(f"pfork_t_{ti}")

    # Wall-mounted forged iron barn lantern sconce on right stone wall (x = 2.76 - BUTT!)
    slx, sly, slz = 2.52, -1.02, 1.88
    brk_len = (2.76 - BUTT) - slx
    g.box("blant_brk_r", [brk_len, 0.032, 0.032], [slx + brk_len * 0.5, sly, slz + 0.16])
    g.mat("blant_brk", "blant_brk_r", "iron")
    z_cap = slz + 0.16 - 0.016 - BUTT - 0.016
    g.n("blant_cap_c", "cylinder", radius=0.075, depth=0.032, sides=8, cap="quad")
    g.xf("blant_cap_x", "blant_cap_c", t=[slx, sly, z_cap])
    g.mat("blant_cap", "blant_cap_x", "iron")
    z_gl = z_cap - 0.016 - BUTT - 0.0725
    g.n("blant_gl_c", "cylinder", radius=0.056, depth=0.145, sides=8, cap="quad")
    g.xf("blant_gl_x", "blant_gl_c", t=[slx, sly, z_gl])
    g.mat("blant_gl", "blant_gl_x", "glass")
    z_bot = z_gl - 0.0725 - BUTT - 0.014
    g.n("blant_bot_c", "cylinder", radius=0.072, depth=0.028, sides=8, cap="quad")
    g.xf("blant_bot_x", "blant_bot_c", t=[slx, sly, z_bot])
    g.mat("blant_bot", "blant_bot_x", "iron")
    parts.extend(["blant_brk", "blant_cap", "blant_gl", "blant_bot"])

    # Upright 11-rung timber hayloft ladder seated flat on floor against rear stone wall (y = 3.76 - BUTT!)
    lad_x, lad_len = 0.55, 2.38
    lad_tilt = 0.0
    lad_w = 0.44
    lad_y = (3.76 - BUTT) - 0.0275
    lad_base_z = z0
    for side, dx in (("l", -lad_w * 0.5), ("r", lad_w * 0.5)):
        g.box(f"blad_r_{side}_raw", [0.052, 0.055, lad_len], [dx, 0, lad_len * 0.5])
        g.xf(f"blad_r_{side}_x", f"blad_r_{side}_raw", r=[lad_tilt, 0, 0], t=[lad_x, lad_y, lad_base_z])
        g.mat(f"blad_r_{side}", f"blad_r_{side}_x", "timber")
        parts.append(f"blad_r_{side}")
    rung_w = lad_w - 0.052 - 2 * BUTT
    for ri in range(11):
        rz_loc = 0.18 + ri * 0.20
        g.box(f"blad_g_{ri}_raw", [rung_w, 0.034, 0.034], [0, 0, rz_loc])
        g.xf(f"blad_g_{ri}_x", f"blad_g_{ri}_raw", r=[lad_tilt, 0, 0], t=[lad_x, lad_y, lad_base_z])
        g.mat(f"blad_g_{ri}", f"blad_g_{ri}_x", "timber")
        parts.append(f"blad_g_{ri}")

    # =========================================================================
    # ROUND 3 HIGH-CRAFT ADDITIONS: Milk Churns (2x), Chopping Block + Axe, Ox Yoke, Stall Feed/Hay
    # =========================================================================
    # 1. Turned Chaikin SDS Metal/Timber Alpine Milk Churns (2x) beside the stalls
    churn_prof = [
        [0.000, 0.000],
        [0.142, 0.000],
        [0.146, 0.270],
        [0.120, 0.340],
        [0.088, 0.385],
        [0.088, 0.435],
        [0.108, 0.465],
        [0.092, 0.480],
        [0.000, 0.480],
    ]
    for ci, (mcx, mcy, mmat) in enumerate(((-1.85, 2.15, "iron"), (-2.32, 2.20, "bronze"))):
        g.lathe(f"mchurn_{ci}_lth", churn_prof, sides=10, cap="pole")
        g.subdivide(f"mchurn_{ci}_sds", f"mchurn_{ci}_lth", levels=1, limit=1)
        g.xf(f"mchurn_{ci}_x", f"mchurn_{ci}_sds", t=[mcx, mcy, z0])
        g.mat(f"mchurn_{ci}", f"mchurn_{ci}_x", mmat)
        # Lid handle seated BUTT on top
        g.box(f"mchurn_{ci}_hdl_r", [0.095, 0.022, 0.028], [mcx, mcy, z0 + 0.480 + BUTT + 0.014])
        g.mat(f"mchurn_{ci}_hdl", f"mchurn_{ci}_hdl_r", "iron")
        parts.extend([f"mchurn_{ci}", f"mchurn_{ci}_hdl"])

    # 2. Timber Chopping Block + Embedded Forged Splitting Axe near leaning plank stack
    cbx, cby = 2.02, 1.42
    cb_h = 0.46
    g.n("chop_blk_c", "cylinder", radius=0.22, depth=cb_h, sides=12, cap="quad")
    g.xf("chop_blk_x", "chop_blk_c", t=[cbx, cby, z0 + cb_h * 0.5])
    g.mat("chop_blk", "chop_blk_x", "timber")
    parts.append("chop_blk")
    z_cb_top = z0 + cb_h + BUTT
    g.box("axe_hd_r", [0.15, 0.036, 0.095], [cbx, cby, z_cb_top + 0.0475])
    g.chamfer("axe_hd_c", "axe_hd_r", width=0.005, segments=1, profile=0.5, clampOverlap=1)
    g.mat("axe_hd", "axe_hd_c", "iron")
    g.box("axe_hdl_r", [0.036, 0.026, 0.54], [cbx, cby, z_cb_top + 0.095 + BUTT + 0.27])
    g.mat("axe_hdl", "axe_hdl_r", "timber")
    parts.extend(["axe_hd", "axe_hdl"])

    # 3. Wall-Mounted Carved Wooden Ox Yoke & Harness Pegs on East stone wall (x = 2.76 - BUTT)
    yx_wall = 2.76 - BUTT
    yy_c, yz_c = -0.35, z0 + 1.82
    for side, dy in (("a", -0.38), ("b", 0.38)):
        g.box(f"yoke_peg_{side}_r", [0.12, 0.04, 0.04], [yx_wall - 0.06, yy_c + dy, yz_c])
        g.mat(f"yoke_peg_{side}", f"yoke_peg_{side}_r", "timber")
        parts.append(f"yoke_peg_{side}")
    yx_beam = yx_wall - 0.12 - BUTT - 0.04
    g.box("yoke_beam_r", [0.08, 1.18, 0.11], [yx_beam, yy_c, yz_c])
    g.chamfer("yoke_beam_c", "yoke_beam_r", width=0.008, segments=1, profile=0.5, clampOverlap=1)
    g.mat("yoke_beam", "yoke_beam_c", "timber")
    parts.append("yoke_beam")
    # Twin wooden ox bows hanging BUTT under yoke beam
    for bi, by_off in enumerate((-0.30, 0.30)):
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            g.box(f"yoke_bow_{bi}_{side}_r", [0.032, 0.032, 0.26], [yx_beam, yy_c + by_off + sgn * 0.12, yz_c - 0.055 - BUTT - 0.13])
            g.mat(f"yoke_bow_{bi}_{side}", f"yoke_bow_{bi}_{side}_r", "timber")
            parts.append(f"yoke_bow_{bi}_{side}")
        g.box(f"yoke_bow_{bi}_bot_r", [0.032, 0.272, 0.032], [yx_beam, yy_c + by_off, yz_c - 0.055 - BUTT - 0.26 - BUTT - 0.016])
        g.mat(f"yoke_bow_{bi}_bot", f"yoke_bow_{bi}_bot_r", "timber")
        parts.append(f"yoke_bow_{bi}_bot")
    # 3 wall-mounted harness pegs along East wall
    for pi, py_p in enumerate((0.25, 0.45, 0.65)):
        g.box(f"hpeg_{pi}_r", [0.14, 0.036, 0.036], [yx_wall - 0.07, py_p, z0 + 1.55])
        g.mat(f"hpeg_{pi}", f"hpeg_{pi}_r", "timber")
        parts.append(f"hpeg_{pi}")

    # 4. Two Slatted Wooden Feed Boxes / Hay Bales seated cleanly inside livestock stalls
    # Bay 0 (-2.20, -0.68): Bound golden hay bale with 0x8007 baling-twine grooves
    g.box("stall_bale_r", [0.54, 0.78, 0.38], [-2.20, -0.68, z0 + 0.19])
    g.chamfer("stall_bale_c", "stall_bale_r", width=0.014, segments=1, profile=0.5, clampOverlap=1)
    g.mat("stall_bale_m", "stall_bale_c", "limestone")
    cur_sb = "stall_bale_m"
    for ti, dy in enumerate((-0.20, 0.20)):
        g.guide(f"stall_bale_g{ti}", [-2.48, -0.68 + dy, z0 + 0.385], [-1.92, -0.68 + dy, z0 + 0.385])
        nxt = f"stall_bale_s{ti}"
        g.seam(nxt, cur_sb, f"stall_bale_g{ti}", width=0.010, depth=0.005, reach=0.06)
        cur_sb = nxt
    parts.append(cur_sb)

    # Bay 1 (-2.20, 0.80): Slatted wooden feed box seated flat on z0
    fbx, fby = -2.20, 0.80
    fbw, fbl, fbh = 0.52, 0.72, 0.36
    g.box("fbox_bot_r", [fbw, fbl, 0.04], [fbx, fby, z0 + 0.02])
    g.mat("fbox_bot", "fbox_bot_r", "timber")
    z_fb1 = z0 + 0.04 + BUTT
    fb_wh = fbh - 0.04 - BUTT
    g.box("fbox_wl_r", [0.036, fbl, fb_wh], [fbx - fbw * 0.5 + 0.018, fby, z_fb1 + fb_wh * 0.5])
    g.box("fbox_wr_r", [0.036, fbl, fb_wh], [fbx + fbw * 0.5 - 0.018, fby, z_fb1 + fb_wh * 0.5])
    g.box("fbox_wf_r", [fbw - 0.072 - 2 * BUTT, 0.036, fb_wh], [fbx, fby - fbl * 0.5 + 0.018, z_fb1 + fb_wh * 0.5])
    g.box("fbox_wb_r", [fbw - 0.072 - 2 * BUTT, 0.036, fb_wh], [fbx, fby + fbl * 0.5 - 0.018, z_fb1 + fb_wh * 0.5])
    for nm in ("fbox_wl", "fbox_wr", "fbox_wf", "fbox_wb"):
        g.mat(nm, f"{nm}_r", "timber")
        parts.append(nm)
    g.box("fbox_hay_r", [fbw - 0.09, fbl - 0.09, fb_wh * 0.72], [fbx, fby, z_fb1 + fb_wh * 0.36])
    g.mat("fbox_hay", "fbox_hay_r", "limestone")
    parts.extend(["fbox_bot", "fbox_hay"])

    g.join("barn_interior", *parts)
    kit.module(
        "barn-interior",
        {"scale": control(1.0, 0.99, 1.01)},
        g,
        "barn_interior",
        {"base": port([0, 0, z0], [0, 0, -1], "floor")},
    )


def main():
    kit = Kit(OUT_DIR, "recipes/village/barn_interior", "barn-interior")
    build_barn_interior(kit)
    kit.close()
    print(f"Built barn-interior -> {OUT_DIR}")


if __name__ == "__main__":
    main()

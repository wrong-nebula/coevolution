#!/usr/bin/env python3
"""Procedural Pure-Clay Interior for the Alpine Granary (`granary`) — V2 Co-Evolution.
Matches `public/village-aerial/interiors/granary/scene_input.png` in building-local Z-up coords.
Room interior bounds: X in [-2.26, +2.26], Y in [-2.96, +2.96], floor z0 = 0.22 + BUTT.
West walk-in doorway at x = -2.26, y = -0.65 (kept >= 1.5 m unobstructed!).
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import BUTT, Kit, Graph, control, port

OUT_DIR = Path(__file__).resolve().parent / "workspace_granary" / "interior"


def add_hollow_ring(
    g: Graph,
    parts: list[str],
    tag: str,
    cx: float,
    cy: float,
    cz: float,
    r_in: float,
    r_out: float,
    h: float,
    sides: int = 12,
    mat: str = "iron",
) -> None:
    """Watertight closed manifold hollow cylindrical ring (zero clips with inner barrel!)."""
    hz = h * 0.5
    vs: list[list[float]] = []
    # 0..sides-1: inner bottom, sides..2*sides-1: outer bottom
    # 2*sides..3*sides-1: inner top, 3*sides..4*sides-1: outer top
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
        # Outer wall (+normal outward)
        fs.append([ob0, ob1, ot1, ot0])
        # Inner wall (+normal inward)
        fs.append([ib1, ib0, it0, it1])
        # Top cap (+Z)
        fs.append([ot0, ot1, it1, it0])
        # Bottom cap (-Z)
        fs.append([ib0, ib1, ob1, ob0])
    g.n(f"{tag}_s", "surface", vertices=vs, faces=fs)
    g.mat(tag, f"{tag}_s", mat)
    parts.append(tag)


def add_sds_barrel(g: Graph, parts: list[str], tag: str, cx: float, cy: float, z0: float, h: float = 0.78, r_mid: float = 0.248) -> None:
    """24-sided smooth bilged staved oak barrel with skin-tight conformal 24-sided forged black-iron hoops."""
    def r_at(zv: float) -> float:
        u = max(0.0, min(1.0, zv / h))
        # Exact smooth parabolic bilge profile: r_mid * 0.84 at ends, r_mid at belly
        return r_mid * (0.84 + 0.16 * (1.0 - (2.0 * u - 1.0) ** 2))

    zs = [0.00, 0.06, h * 0.18, h * 0.34, h * 0.50, h * 0.66, h * 0.82, h - 0.06, h]
    prof = [[0.0, 0.0]] + [[round(r_at(zv), 6), round(zv, 6)] for zv in zs] + [[0.0, round(h, 6)]]
    g.lathe(f"{tag}_lth", prof, sides=24, cap="pole")
    g.xf(f"{tag}_x", f"{tag}_lth", t=[cx, cy, z0])
    g.mat(f"{tag}_body", f"{tag}_x", "timber")
    parts.append(f"{tag}_body")

    # 4 conformal 24-sided forged black-iron hoops hugging the exact barrel profile (1.2 mm clearance -> 0 clips, 0 gap!)
    for hi, hz in enumerate((0.08, h * 0.30, h * 0.70, h - 0.08)):
        r_max = max(r_at(hz - 0.016), r_at(hz), r_at(hz + 0.016))
        add_hollow_ring(g, parts, f"{tag}_hp{hi}", cx, cy, z0 + hz, r_max + 0.0012, r_max + 0.011, 0.032, sides=24, mat="iron")


def add_sds_sack(
    g: Graph,
    parts: list[str],
    tag: str,
    cx: float,
    cy: float,
    z0: float,
    rx: float = 0.21,
    ry: float = 0.17,
    h: float = 0.44,
    rot_z: float = 0.0,
    lying: bool = False,
) -> None:
    """Plump Chaikin SDS (limit=1) tied burlap flour sack (upright or lying pillow)."""
    n = 6
    sections = []
    if lying:
        # Soft pillow-like horizontal sack resting cleanly at z0
        prof = [
            (0.00, 0.55, 0.55),
            (h * 0.18, 0.92, 0.90),
            (h * 0.50, 1.00, 0.98),
            (h * 0.82, 0.90, 0.88),
            (h, 0.48, 0.48),
        ]
    else:
        # Upright slumped burlap sack with gathered tied neck
        prof = [
            (0.00, 0.76, 0.76),
            (h * 0.18, 1.00, 0.96),
            (h * 0.50, 0.96, 0.92),
            (h * 0.78, 0.68, 0.66),
            (h * 0.88, 0.36, 0.36),
            (h, 0.46, 0.44),
        ]
    for zr, sx, sy in prof:
        sections.append([
            [round(rx * sx * math.cos(2.0 * math.pi * k / n), 6),
             round(ry * sy * math.sin(2.0 * math.pi * k / n), 6),
             round(zr, 6)]
            for k in range(n)
        ])
    g.loft(f"{tag}_raw", sections, cap="quad")
    g.subdivide(f"{tag}_sds", f"{tag}_raw", levels=1, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[1, 0])
    g.xf(f"{tag}_x", f"{tag}_sds", r=[0, 0, rot_z] if rot_z else None, t=[cx, cy, z0])
    g.mat(tag, f"{tag}_x", "limestone")
    parts.append(tag)


def add_slatted_crate(
    g: Graph,
    parts: list[str],
    tag: str,
    cx: float,
    cy: float,
    z0: float,
    w: float,
    d: float,
    h: float,
) -> float:
    """Slatted wooden storage crate with 4 corner posts, bottom deck, and horizontal side slats. Returns top Z."""
    post_t = 0.045
    slat_t = 0.022
    # Bottom panel
    bot_h = 0.032
    g.box(f"{tag}_bot_r", [w - 2 * slat_t - 2 * BUTT, d - 2 * slat_t - 2 * BUTT, bot_h], [cx, cy, z0 + bot_h * 0.5])
    g.mat(f"{tag}_bot", f"{tag}_bot_r", "timber")
    parts.append(f"{tag}_bot")

    # 4 corner posts inside slats
    px_off = w * 0.5 - slat_t - BUTT - post_t * 0.5
    py_off = d * 0.5 - slat_t - BUTT - post_t * 0.5
    post_h = h - bot_h - BUTT
    z_p = z0 + bot_h + BUTT + post_h * 0.5
    for pi, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        g.box(f"{tag}_p{pi}_r", [post_t, post_t, post_h], [cx + sx * px_off, cy + sy * py_off, z_p])
        g.mat(f"{tag}_p{pi}", f"{tag}_p{pi}_r", "timber")
        parts.append(f"{tag}_p{pi}")

    # 3 horizontal slats on front/back and left/right
    n_slats = 3
    slat_h = (h - 0.06) / n_slats
    gap = 0.02
    for si in range(n_slats):
        sz = z0 + 0.02 + slat_h * 0.5 + si * (slat_h + gap)
        if sz + slat_h * 0.5 > z0 + h:
            sz = z0 + h - slat_h * 0.5
        # Front & Back (-Y, +Y)
        for side, sy in (("f", -1), ("b", 1)):
            g.box(f"{tag}_s{side}{si}_r", [w, slat_t, slat_h], [cx, cy + sy * (d * 0.5 - slat_t * 0.5), sz])
            g.mat(f"{tag}_s{side}{si}", f"{tag}_s{side}{si}_r", "timber")
            parts.append(f"{tag}_s{side}{si}")
        # Left & Right (-X, +X)
        side_d = d - 2 * slat_t - 2 * BUTT
        for side, sx in (("l", -1), ("r", 1)):
            g.box(f"{tag}_s{side}{si}_r", [slat_t, side_d, slat_h], [cx + sx * (w * 0.5 - slat_t * 0.5), cy, sz])
            g.mat(f"{tag}_s{side}{si}", f"{tag}_s{side}{si}_r", "timber")
            parts.append(f"{tag}_s{side}{si}")

    return z0 + h


def build_granary_interior(kit: Kit) -> None:
    g = Graph()
    parts: list[str] = []

    z0 = 0.22 + BUTT  # top of granary plinth

    # =========================================================================
    # HERO #2 — Three Open-Top Timber-Plank Grain Storage Bins along North (+Y) Wall
    # Framed corner posts, chamfered plank side walls, horizontal cleats, top rim ledges,
    # mounded interior grain beds, and 0x8007 plank seams & iron corner-strap rivets!
    # =========================================================================
    bin_w, bin_d, bin_h = 1.24, 0.88, 0.92
    for bi, bx in enumerate((-1.40, 0.0, 1.40)):
        by = 2.40
        bt = f"bin_{bi}"
        foot_h = 0.055
        # 4 short block feet
        for fi, (sx, sy) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
            g.box(
                f"{bt}_ft{fi}_r",
                [0.10, 0.10, foot_h],
                [bx + sx * (bin_w * 0.5 - 0.08), by + sy * (bin_d * 0.5 - 0.08), z0 + foot_h * 0.5],
            )
            g.mat(f"{bt}_ft{fi}", f"{bt}_ft{fi}_r", "timber")
            parts.append(f"{bt}_ft{fi}")

        z_bot = z0 + foot_h + BUTT
        bot_t = 0.055
        g.box(f"{bt}_bot_r", [bin_w, bin_d, bot_t], [bx, by, z_bot + bot_t * 0.5])
        g.mat(f"{bt}_bot", f"{bt}_bot_r", "timber")
        parts.append(f"{bt}_bot")

        z_bb = z_bot + bot_t + BUTT
        rim_h = 0.045
        wh = bin_h - foot_h - bot_t - rim_h - 3 * BUTT
        wt = 0.052

        # Front & back walls (chamfered)
        g.box(f"{bt}_f_r", [bin_w, wt, wh], [bx, by - bin_d * 0.5 + wt * 0.5, z_bb + wh * 0.5])
        g.chamfer(f"{bt}_f_c", f"{bt}_f_r", width=0.006, segments=1, profile=0.5, clampOverlap=1)
        g.mat(f"{bt}_f_m", f"{bt}_f_c", "timber")

        # 0x8007 horizontal plank seams + corner strap rivets on front bin wall!
        cur_f = f"{bt}_f_m"
        for si, frac in enumerate((0.25, 0.50, 0.75)):
            zz = z_bb + wh * frac
            g.guide(f"{bt}_fg{si}", [bx - bin_w * 0.48, by - bin_d * 0.5 - 0.005, zz], [bx + bin_w * 0.48, by - bin_d * 0.5 - 0.005, zz])
            nxt = f"{bt}_f_s{si}"
            g.seam(nxt, cur_f, f"{bt}_fg{si}", width=0.007, depth=0.003, reach=0.08)
            cur_f = nxt
        for ri, sx in enumerate((-1, 1)):
            rx_riv = bx + sx * (bin_w * 0.5 - 0.045)
            g.guide(f"{bt}_rg{ri}", [rx_riv, by - bin_d * 0.5 - 0.005, z_bb + 0.08], [rx_riv, by - bin_d * 0.5 - 0.005, z_bb + wh - 0.08])
            nxt = f"{bt}_f_rv{ri}"
            g.rivets(nxt, cur_f, f"{bt}_rg{ri}", pitch=0.14, radius=0.009, height=0.004, reach=0.08, slot="iron")
            cur_f = nxt
        parts.append(cur_f)

        g.box(f"{bt}_b_r", [bin_w, wt, wh], [bx, by + bin_d * 0.5 - wt * 0.5, z_bb + wh * 0.5])
        g.mat(f"{bt}_b", f"{bt}_b_r", "timber")
        g.box(f"{bt}_l_r", [wt, bin_d - 2 * wt - 2 * BUTT, wh], [bx - bin_w * 0.5 + wt * 0.5, by, z_bb + wh * 0.5])
        g.mat(f"{bt}_l", f"{bt}_l_r", "timber")
        g.box(f"{bt}_r_r", [wt, bin_d - 2 * wt - 2 * BUTT, wh], [bx + bin_w * 0.5 - wt * 0.5, by, z_bb + wh * 0.5])
        g.mat(f"{bt}_r", f"{bt}_r_r", "timber")
        parts.extend([f"{bt}_b", f"{bt}_l", f"{bt}_r"])

        # Top rim ledges (4 chamfered cap boards)
        z_rim = z_bb + wh + BUTT + rim_h * 0.5
        rim_w = 0.072
        g.box(f"{bt}_rf_r", [bin_w + 0.02, rim_w, rim_h], [bx, by - bin_d * 0.5 + wt * 0.5, z_rim])
        g.box(f"{bt}_rb_r", [bin_w + 0.02, rim_w, rim_h], [bx, by + bin_d * 0.5 - wt * 0.5, z_rim])
        g.box(f"{bt}_rl_r", [rim_w, bin_d - 2 * rim_w - 2 * BUTT, rim_h], [bx - bin_w * 0.5 + wt * 0.5, by, z_rim])
        g.box(f"{bt}_rr_r", [rim_w, bin_d - 2 * rim_w - 2 * BUTT, rim_h], [bx + bin_w * 0.5 - wt * 0.5, by, z_rim])
        for nm in (f"{bt}_rf", f"{bt}_rb", f"{bt}_rl", f"{bt}_rr"):
            g.mat(nm, f"{nm}_r", "timber")
            parts.append(nm)

        # Gently mounded interior grain bed inside each bin (clear of inner walls!)
        gw = bin_w - 2 * wt - 0.02
        gd = bin_d - 2 * wt - 0.02
        gh_base = wh * 0.58
        g_z0 = z_bb + 0.002
        g_z1 = g_z0 + gh_base
        g_zpeak = g_z1 + 0.11
        gvs = [
            [bx - gw * 0.5, by - gd * 0.5, g_z0],
            [bx + gw * 0.5, by - gd * 0.5, g_z0],
            [bx + gw * 0.5, by + gd * 0.5, g_z0],
            [bx - gw * 0.5, by + gd * 0.5, g_z0],
            [bx - gw * 0.5, by - gd * 0.5, g_z1],
            [bx + gw * 0.5, by - gd * 0.5, g_z1],
            [bx + gw * 0.5, by + gd * 0.5, g_z1],
            [bx - gw * 0.5, by + gd * 0.5, g_z1],
            [bx - gw * 0.18, by - gd * 0.15, g_zpeak],
            [bx + gw * 0.18, by - gd * 0.15, g_zpeak],
            [bx + gw * 0.18, by + gd * 0.15, g_zpeak],
            [bx - gw * 0.18, by + gd * 0.15, g_zpeak],
        ]
        gfs = [
            [3, 2, 1, 0],
            [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7],
            [4, 5, 9, 8], [5, 6, 10, 9], [6, 7, 11, 10], [7, 4, 8, 11],
            [8, 9, 10, 11],
        ]
        g.n(f"{bt}_grain_s", "surface", vertices=gvs, faces=gfs)
        g.mat(f"{bt}_grain", f"{bt}_grain_s", "limestone")
        parts.append(f"{bt}_grain")

    # =========================================================================
    # HERO #1 — Heavy Timber Weighing Table + Antique Brass Balance Scale & Wooden Grain Scoop
    # =========================================================================
    tx, ty = 1.56, -0.55
    tw, tl, th = 0.86, 1.64, 0.78
    top_t = 0.068
    leg_h = th - top_t - BUTT
    leg_s = 0.088

    # Chamfered plank tabletop
    g.box("weigh_top_r", [tw, tl, top_t], [tx, ty, z0 + leg_h + BUTT + top_t * 0.5])
    g.chamfer("weigh_top_c", "weigh_top_r", width=0.008, segments=1, profile=0.5, clampOverlap=1)
    g.mat("weigh_top_m", "weigh_top_c", "timber")
    # 0x8007 plank seams along tabletop
    cur_t = "weigh_top_m"
    for si, dx in enumerate((-0.20, 0.0, 0.20)):
        g.guide(f"weigh_tg{si}", [tx + dx, ty - tl * 0.48, z0 + th + 0.005], [tx + dx, ty + tl * 0.48, z0 + th + 0.005])
        nxt = f"weigh_top_s{si}"
        g.seam(nxt, cur_t, f"weigh_tg{si}", width=0.006, depth=0.003, reach=0.06)
        cur_t = nxt
    parts.append(cur_t)

    # 4 mortised legs
    lx_off, ly_off = 0.32, 0.66
    for li, (dx, dy) in enumerate(((-lx_off, -ly_off), (lx_off, -ly_off), (-lx_off, ly_off), (lx_off, ly_off))):
        g.box(f"weigh_leg_{li}_r", [leg_s, leg_s, leg_h], [tx + dx, ty + dy, z0 + leg_h * 0.5])
        g.mat(f"weigh_leg_{li}", f"weigh_leg_{li}_r", "timber")
        parts.append(f"weigh_leg_{li}")

    # Upper aprons (between legs, cleanly BUTT-separated)
    ap_h = 0.095
    ap_z = z0 + leg_h - ap_h * 0.5 - 0.015
    ap_t = 0.036
    ap_y_len = 2 * ly_off - leg_s - 2 * BUTT
    ap_x_len = 2 * lx_off - leg_s - 2 * BUTT
    for side, sx in (("l", -1), ("r", 1)):
        g.box(f"weigh_apy_{side}_r", [ap_t, ap_y_len, ap_h], [tx + sx * lx_off, ty, ap_z])
        g.mat(f"weigh_apy_{side}", f"weigh_apy_{side}_r", "timber")
        parts.append(f"weigh_apy_{side}")
    for side, sy in (("f", -1), ("b", 1)):
        g.box(f"weigh_apx_{side}_r", [ap_x_len, ap_t, ap_h], [tx, ty + sy * ly_off, ap_z])
        g.mat(f"weigh_apx_{side}", f"weigh_apx_{side}_r", "timber")
        parts.append(f"weigh_apx_{side}")

    # Lower H-stretcher rails
    st_z = z0 + 0.18
    st_h = 0.055
    for side, sy in (("f", -1), ("b", 1)):
        g.box(f"weigh_stx_{side}_r", [ap_x_len, 0.048, st_h], [tx, ty + sy * ly_off, st_z])
        g.mat(f"weigh_stx_{side}", f"weigh_stx_{side}_r", "timber")
        parts.append(f"weigh_stx_{side}")
    g.box("weigh_sty_r", [0.055, 2 * ly_off - 0.048 - 2 * BUTT, st_h], [tx, ty, st_z])
    g.mat("weigh_sty", "weigh_sty_r", "timber")
    parts.append("weigh_sty")

    z_tt = z0 + th + BUTT

    # Antique Brass Balance Scale (turned Chaikin SDS pedestal + upright post + balance bar + twin suspended brass pans!)
    sc_x, sc_y = tx - 0.04, ty + 0.28
    # Cast pedestal base (SDS loft)
    ped_secs = []
    for zr, rx, ry in [(0.0, 0.105, 0.175), (0.022, 0.098, 0.165), (0.045, 0.068, 0.115), (0.060, 0.045, 0.065)]:
        ped_secs.append([[round(rx * math.cos(2 * math.pi * k / 10), 6), round(ry * math.sin(2 * math.pi * k / 10), 6), zr] for k in range(10)])
    g.loft("weigh_sc_base_raw", ped_secs, cap="quad")
    g.crease("weigh_sc_base_cr", "weigh_sc_base_raw", sharpness=2.0, min_angle=45)
    g.subdivide("weigh_sc_base_sds", "weigh_sc_base_cr", levels=1, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[1, 0])
    g.xf("weigh_sc_base_x", "weigh_sc_base_sds", t=[sc_x, sc_y, z_tt])
    g.mat("weigh_sc_base", "weigh_sc_base_x", "bronze")
    parts.append("weigh_sc_base")

    # Upright turned column
    col_h = 0.28
    z_col0 = z_tt + 0.060 + BUTT
    g.n("weigh_sc_col_c", "cylinder", radius=0.018, depth=col_h, sides=10, cap="quad")
    g.xf("weigh_sc_col_x", "weigh_sc_col_c", t=[sc_x, sc_y, z_col0 + col_h * 0.5])
    g.mat("weigh_sc_col", "weigh_sc_col_x", "bronze")
    parts.append("weigh_sc_col")

    # Horizontal balance beam
    z_beam = z_col0 + col_h + BUTT + 0.014
    g.box("weigh_sc_beam_r", [0.024, 0.44, 0.028], [sc_x, sc_y, z_beam])
    g.mat("weigh_sc_beam", "weigh_sc_beam_r", "bronze")
    parts.append("weigh_sc_beam")

    # Twin suspended brass weighing pans (SDS bowls + suspension stems)
    for side, dy in (("l", -0.19), ("r", 0.19)):
        py = sc_y + dy
        stem_h = 0.155
        z_pan_top = z_beam - 0.014 - BUTT - stem_h
        g.n(f"weigh_sc_st_{side}_c", "cylinder", radius=0.006, depth=stem_h, sides=8, cap="quad")
        g.xf(f"weigh_sc_st_{side}_x", f"weigh_sc_st_{side}_c", t=[sc_x, py, z_pan_top + stem_h * 0.5])
        g.mat(f"weigh_sc_st_{side}", f"weigh_sc_st_{side}_x", "bronze")
        # Turned brass pan (SDS)
        pan_secs = []
        for zr, r in [(-0.028, 0.055), (-0.018, 0.088), (0.0, 0.095)]:
            pan_secs.append([[round(r * math.cos(2 * math.pi * k / 10), 6), round(r * math.sin(2 * math.pi * k / 10), 6), zr] for k in range(10)])
        g.loft(f"weigh_sc_pan_{side}_raw", pan_secs, cap="quad")
        g.subdivide(f"weigh_sc_pan_{side}_sds", f"weigh_sc_pan_{side}_raw", levels=1, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[1, 0])
        g.xf(f"weigh_sc_pan_{side}_x", f"weigh_sc_pan_{side}_sds", t=[sc_x, py, z_pan_top - BUTT])
        g.mat(f"weigh_sc_pan_{side}", f"weigh_sc_pan_{side}_x", "bronze")
        parts.extend([f"weigh_sc_st_{side}", f"weigh_sc_pan_{side}"])

    # Sculpted Carved Wooden Grain Scoop (SDS bowl + cylindrical handle)
    scp_x, scp_y = tx - 0.08, ty - 0.36
    scp_secs = []
    for zr, rx, ry in [(0.0, 0.055, 0.095), (0.028, 0.082, 0.132), (0.062, 0.086, 0.138)]:
        scp_secs.append([[round(rx * math.cos(2 * math.pi * k / 10), 6), round(ry * math.sin(2 * math.pi * k / 10), 6), zr] for k in range(10)])
    g.loft("weigh_scoop_raw", scp_secs, cap="quad")
    g.subdivide("weigh_scoop_sds", "weigh_scoop_raw", levels=1, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[1, 0])
    g.xf("weigh_scoop_x", "weigh_scoop_sds", t=[scp_x, scp_y, z_tt])
    g.mat("weigh_scoop", "weigh_scoop_x", "timber")
    g.n("weigh_scoop_h_c", "cylinder", radius=0.017, depth=0.14, sides=8, cap="quad")
    g.xf("weigh_scoop_h_x", "weigh_scoop_h_c", r=[math.pi * 0.5, 0, 0], t=[scp_x, scp_y - 0.195, z_tt + 0.036])
    g.mat("weigh_scoop_h", "weigh_scoop_h_x", "timber")
    parts.extend(["weigh_scoop", "weigh_scoop_h"])

    # Small stoneware measuring jar on table
    jar_x, jar_y = tx + 0.22, ty - 0.52
    jar_secs = []
    for zr, r in [(0.0, 0.048), (0.04, 0.062), (0.11, 0.058), (0.14, 0.042), (0.16, 0.048)]:
        jar_secs.append([[round(r * math.cos(2 * math.pi * k / 10), 6), round(r * math.sin(2 * math.pi * k / 10), 6), zr] for k in range(10)])
    g.loft("weigh_jar_raw", jar_secs, cap="quad")
    g.subdivide("weigh_jar_sds", "weigh_jar_raw", levels=1, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[1, 0])
    g.xf("weigh_jar_x", "weigh_jar_sds", t=[jar_x, jar_y, z_tt])
    g.mat("weigh_jar", "weigh_jar_x", "limestone")
    parts.append("weigh_jar")

    # =========================================================================
    # HERO #3 — 4 Bilged Chaikin SDS Oak Barrels, 5 Slatted Crates & 6 Burlap Flour Sacks
    # (All clear of West doorway at x = -2.26, y = -0.65!)
    # =========================================================================
    for bi, (bx, by) in enumerate((
        (-1.74, 1.34),
        (-1.12, 1.38),
        (-1.74, -2.32),
        (1.68, -2.35),
    )):
        add_sds_barrel(g, parts, f"barrel_{bi}", bx, by, z0)

    # 5 Slatted Wooden Storage Crates (stacked cleanly BUTT-clear!)
    c0_top = add_slatted_crate(g, parts, "crate_0", -0.86, -2.52, z0, 0.74, 0.54, 0.48)
    c1_top = add_slatted_crate(g, parts, "crate_1", -0.02, -2.52, z0, 0.74, 0.54, 0.48)
    c2_top = add_slatted_crate(g, parts, "crate_2", -0.44, -2.52, c0_top + BUTT, 0.66, 0.48, 0.42)
    c3_top = add_slatted_crate(g, parts, "crate_3", 0.78, -2.52, z0, 0.68, 0.52, 0.46)
    c4_top = add_slatted_crate(g, parts, "crate_4", 0.64, 1.56, z0, 0.68, 0.50, 0.44)

    # 6 Plump Chaikin SDS (limit=1) Tied Burlap Flour Sacks (seated on crate bottom decks or floor!)
    crate_bot_h = 0.032
    add_sds_sack(g, parts, "sack_0", -0.44, -2.52, c0_top + BUTT + crate_bot_h + BUTT, rx=0.23, ry=0.165, h=0.22, rot_z=0.12, lying=True)
    add_sds_sack(g, parts, "sack_1", 0.78, -2.52, z0 + crate_bot_h + BUTT, rx=0.23, ry=0.17, h=0.22, rot_z=-0.18, lying=True)
    add_sds_sack(g, parts, "sack_2", 0.64, 1.56, z0 + crate_bot_h + BUTT, rx=0.23, ry=0.165, h=0.22, rot_z=0.08, lying=True)
    add_sds_sack(g, parts, "sack_3", -0.48, 1.48, z0, rx=0.21, ry=0.18, h=0.46, rot_z=0.25, lying=False)
    add_sds_sack(g, parts, "sack_4", 0.02, 1.52, z0, rx=0.20, ry=0.17, h=0.44, rot_z=-0.30, lying=False)
    add_sds_sack(g, parts, "sack_5", 1.18, -1.85, z0, rx=0.20, ry=0.18, h=0.45, rot_z=0.40, lying=False)

    # =========================================================================
    # FIXTURES & LOFT ACCESS — Angled 11-Rung Timber Loft Ladder, Framed Ceiling Hatch,
    # Chamfered Ceiling Joists & Forged Iron Hanging Ceiling Lantern (z >= 2.15 m!)
    # =========================================================================
    # Angled timber loft ladder on East-North side (climbing from floor up into hatch_r at x = 2.075!)
    hx0, hx1 = 1.38, 2.12
    lad_y = 0.55
    lad_len = 2.44
    lad_tilt = 0.14  # radians (~8 deg lean toward +X into hatch_r)
    lad_w = 0.44
    lad_base_x = (hx1 - 0.045 - BUTT) - lad_len * math.sin(lad_tilt) - 0.0275 * math.cos(lad_tilt)
    lad_base_z = z0 + 0.0275 * math.sin(lad_tilt)  # lowest rail corner sits cleanly at z0 = floor + BUTT!

    for side, dy in (("a", -lad_w * 0.5), ("b", lad_w * 0.5)):
        g.box(f"lad_r_{side}_raw", [0.055, 0.045, lad_len], [0, dy, lad_len * 0.5])
        g.xf(f"lad_r_{side}_x", f"lad_r_{side}_raw", r=[0, lad_tilt, 0], t=[lad_base_x, lad_y, lad_base_z])
        g.mat(f"lad_r_{side}", f"lad_r_{side}_x", "timber")
        parts.append(f"lad_r_{side}")

    rung_w = lad_w - 0.045 - 2 * BUTT
    for ri in range(11):
        rz_loc = 0.18 + ri * 0.202
        g.box(f"lad_g_{ri}_raw", [0.036, rung_w, 0.032], [0, 0, rz_loc])
        g.xf(f"lad_g_{ri}_x", f"lad_g_{ri}_raw", r=[0, lad_tilt, 0], t=[lad_base_x, lad_y, lad_base_z])
        g.mat(f"lad_g_{ri}", f"lad_g_{ri}_x", "timber")
        parts.append(f"lad_g_{ri}")

    # Heavy chamfered ceiling joists (z = 2.68, bottom at 2.60; span wall-to-wall X in [-2.26, +2.26] - BUTT)
    for ji, jy in enumerate((-2.20, -1.10, 0.0, 1.10, 2.20)):
        g.box(f"gjoist_{ji}_r", [4.52 - 2 * BUTT, 0.16, 0.16], [0.0, jy, 2.68])
        g.chamfer(f"gjoist_{ji}_c", f"gjoist_{ji}_r", width=0.010, segments=1, profile=0.5, clampOverlap=1)
        g.mat(f"gjoist_{ji}", f"gjoist_{ji}_c", "timber")
        parts.append(f"gjoist_{ji}")

    # Framed timber ceiling hatch opening above the loft ladder (between joists y=0.0 and y=1.10, x in [1.35, 2.15])
    # Two cross-headers framing the hatch cleanly between joist 2 (y=0.0) and joist 3 (y=1.10)
    hx0, hx1 = 1.38, 2.12
    hy_mid = 0.55
    hy_span = 1.10 - 0.16 - 2 * BUTT
    for side, hx in (("l", hx0), ("r", hx1)):
        g.box(f"hatch_{side}_r", [0.09, hy_span, 0.14], [hx, hy_mid, 2.68])
        g.mat(f"hatch_{side}", f"hatch_{side}_r", "timber")
        parts.append(f"hatch_{side}")

    # Forged iron hanging ceiling lantern (strictly z >= 2.15 m for walk-under clearance!)
    # Joist 2 bottom is at z = 2.60
    lx, ly = 0.0, 0.0
    g.n("glant_rod_c", "cylinder", radius=0.012, depth=0.186, sides=8, cap="quad")
    g.xf("glant_rod_x", "glant_rod_c", t=[lx, ly, 2.60 - BUTT - 0.093])
    g.mat("glant_rod", "glant_rod_x", "iron")
    # Pyramidal iron hood (z = 2.345..2.413)
    hood_secs = [
        [[0.095 * math.cos(2 * math.pi * k / 6), 0.095 * math.sin(2 * math.pi * k / 6), 0.0] for k in range(6)],
        [[0.025 * math.cos(2 * math.pi * k / 6), 0.025 * math.sin(2 * math.pi * k / 6), 0.068] for k in range(6)],
    ]
    g.loft("glant_hood_raw", hood_secs, cap="quad")
    g.xf("glant_hood_x", "glant_hood_raw", t=[lx, ly, 2.345])
    g.mat("glant_hood", "glant_hood_x", "iron")
    # Glass lantern core (z = 2.1895..2.3445)
    g.n("glant_glass_c", "cylinder", radius=0.064, depth=0.155, sides=6, cap="quad")
    g.xf("glant_glass_x", "glant_glass_c", t=[lx, ly, 2.345 - BUTT - 0.0775])
    g.mat("glant_glass", "glant_glass_x", "glass")
    # Bottom iron base plate (z = 2.161..2.189 -> strictly >= 2.15 m!)
    g.n("glant_base_c", "cylinder", radius=0.088, depth=0.028, sides=6, cap="quad")
    g.xf("glant_base_x", "glant_base_c", t=[lx, ly, 2.345 - BUTT - 0.155 - BUTT - 0.014])
    g.mat("glant_base", "glant_base_x", "iron")
    parts.extend(["glant_rod", "glant_hood", "glant_glass", "glant_base"])

    # =========================================================================
    # ROUND 3 HIGH-CRAFT ADDITIONS: Sack-Truck, Grain Measure Buckets (2x), Cheese Rack
    # =========================================================================
    # 1. Two-Wheel Wooden Sack-Truck / Hand-Trolley grounded on floor & backed BUTT against East wall (x = 2.26)
    st_y = -1.65
    st_x_rail = 2.26 - BUTT - 0.021
    # Twin wheels seated on z0
    wh_r = 0.105
    wh_x = st_x_rail - 0.021 - BUTT - 0.065
    for side, dy in (("l", -0.20), ("r", 0.20)):
        g.n(f"struck_wh_{side}_c", "cylinder", radius=wh_r, depth=0.036, sides=12, cap="quad")
        g.xf(f"struck_wh_{side}_x", f"struck_wh_{side}_c", r=[math.pi * 0.5, 0, 0], t=[wh_x, st_y + dy, z0 + wh_r])
        g.mat(f"struck_wh_{side}", f"struck_wh_{side}_x", "iron")
        parts.append(f"struck_wh_{side}")
    g.n("struck_ax_c", "cylinder", radius=0.014, depth=0.40 - 0.036 - 2 * BUTT, sides=8, cap="quad")
    g.xf("struck_ax_x", "struck_ax_c", r=[math.pi * 0.5, 0, 0], t=[wh_x, st_y, z0 + wh_r])
    g.mat("struck_ax", "struck_ax_x", "iron")
    parts.append("struck_ax")
    # Twin upright wooden handles seated on z0 & BUTT against East wall
    for side, dy in (("l", -0.16), ("r", 0.16)):
        g.box(f"struck_h_{side}_r", [0.042, 0.042, 1.18], [st_x_rail, st_y + dy, z0 + 0.59])
        g.mat(f"struck_h_{side}", f"struck_h_{side}_r", "timber")
        parts.append(f"struck_h_{side}")
    # 4 horizontal cross-slats between handles
    for si, sz_off in enumerate((0.24, 0.48, 0.72, 0.96)):
        g.box(f"struck_sl_{si}_r", [0.028, 0.32 - 0.042 - 2 * BUTT, 0.065], [st_x_rail, st_y, z0 + sz_off])
        g.mat(f"struck_sl_{si}", f"struck_sl_{si}_r", "timber")
        parts.append(f"struck_sl_{si}")
    # Forged iron toe-plate resting on z0 protruding toward -X
    g.box("struck_toe_r", [0.24, 0.36, 0.014], [st_x_rail - 0.021 - BUTT - 0.12, st_y, z0 + 0.007])
    g.mat("struck_toe", "struck_toe_r", "iron")
    parts.append("struck_toe")

    # 2. Turned 24-sided Wooden Grain Measure Buckets (2x) with conformal 24-sided iron hoops & bail handles
    for bi, (bkx, bky) in enumerate(((1.26, 1.55), (1.72, 1.55))):
        bt = f"gbucket_{bi}"
        bk_prof = [
            [0.000, 0.000],
            [0.115, 0.000],
            [0.123, 0.070],
            [0.138, 0.210],
            [0.146, 0.280],
            [0.132, 0.280],
            [0.118, 0.210],
            [0.000, 0.200],
        ]
        g.lathe(f"{bt}_lth", bk_prof, sides=24, cap="pole")
        g.xf(f"{bt}_x", f"{bt}_lth", t=[bkx, bky, z0])
        g.mat(f"{bt}_body", f"{bt}_x", "timber")
        parts.append(f"{bt}_body")
        # Exact linear outer radius r(z) = 0.115 + 0.031 * (z / 0.280) -> conformal 1.2mm hoop clearance!
        r_hp0 = 0.115 + 0.031 * (0.076 / 0.280) + 0.0012
        r_hp1 = 0.115 + 0.031 * (0.246 / 0.280) + 0.0012
        add_hollow_ring(g, parts, f"{bt}_hp0", bkx, bky, z0 + 0.065, r_hp0, r_hp0 + 0.008, 0.022, sides=24, mat="iron")
        add_hollow_ring(g, parts, f"{bt}_hp1", bkx, bky, z0 + 0.235, r_hp1, r_hp1 + 0.008, 0.022, sides=24, mat="iron")
        # Forged iron bail handle (two upright side bars seated BUTT on top iron hoop + top grip bar)
        z_ba0 = z0 + 0.235 + 0.011 + BUTT
        ba_r = r_hp1 + 0.004
        for side, dy in (("a", -ba_r), ("b", ba_r)):
            g.box(f"{bt}_ba_{side}_r", [0.012, 0.008, 0.18], [bkx, bky + dy, z_ba0 + 0.09])
            g.mat(f"{bt}_ba_{side}", f"{bt}_ba_{side}_r", "iron")
            parts.append(f"{bt}_ba_{side}")
        g.box(f"{bt}_batop_r", [0.016, ba_r * 2.0 + 0.008, 0.016], [bkx, bky, z_ba0 + 0.18 + BUTT + 0.008])
        g.mat(f"{bt}_batop", f"{bt}_batop_r", "iron")
        parts.append(f"{bt}_batop")

    # 3. Wall-Mounted Timber Cheese / Dry-Goods Rack (3-tier shelf on West wall x = -2.26 + BUTT) + 4 cheese wheels
    cr_y = 0.95
    cr_x_wall = -2.26 + BUTT
    for side, dy in (("a", -0.42), ("b", 0.42)):
        g.box(f"crack_cl_{side}_r", [0.036, 0.055, 0.92], [cr_x_wall + 0.018, cr_y + dy, z0 + 1.58])
        g.mat(f"crack_cl_{side}", f"crack_cl_{side}_r", "timber")
        parts.append(f"crack_cl_{side}")
    sh_x = cr_x_wall + 0.036 + BUTT + 0.14
    for si, sz_c in enumerate((z0 + 1.24, z0 + 1.58, z0 + 1.92)):
        g.box(f"crack_sh_{si}_r", [0.28, 1.04, 0.032], [sh_x, cr_y, sz_c])
        g.chamfer(f"crack_sh_{si}_c", f"crack_sh_{si}_r", width=0.004, segments=1, profile=0.5, clampOverlap=1)
        g.mat(f"crack_sh_{si}", f"crack_sh_{si}_c", "timber")
        parts.append(f"crack_sh_{si}")
    # 4 cylindrical Alpine cheese wheels seated BUTT on bottom & middle shelves
    for ci, (sz_c, dy) in enumerate((
        (z0 + 1.24, -0.24), (z0 + 1.24, 0.24),
        (z0 + 1.58, -0.24), (z0 + 1.58, 0.24),
    )):
        ch_h = 0.085
        g.n(f"cheese_{ci}_c", "cylinder", radius=0.105, depth=ch_h, sides=14, cap="quad")
        g.xf(f"cheese_{ci}_x", f"cheese_{ci}_c", t=[sh_x, cr_y + dy, sz_c + 0.016 + BUTT + ch_h * 0.5])
        g.mat(f"cheese_{ci}", f"cheese_{ci}_x", "limestone")
        parts.append(f"cheese_{ci}")

    g.join("granary_interior", *parts)
    kit.module(
        "granary-interior",
        {"scale": control(1.0, 0.99, 1.01)},
        g,
        "granary_interior",
        {"base": port([0, 0, z0], [0, 0, -1], "floor")},
    )


def main():
    kit = Kit(OUT_DIR, "recipes/village/granary_interior", "granary-interior")
    build_granary_interior(kit)
    kit.close()
    print(f"Built granary-interior -> {OUT_DIR}")


if __name__ == "__main__":
    main()

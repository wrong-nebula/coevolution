#!/usr/bin/env python3
"""Procedural Pure-Clay Interior for the Alpine Tavern (`tavern`) — Gen 5 (Two-Phase Co-Evolution).
Matches `public/village-aerial/interiors/tavern/scene_input.png` in building-local Z-up coords.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import BUTT, Kit, Graph, control, port

OUT_DIR = Path(__file__).resolve().parent / "workspace_tavern" / "interior"


def _cbox(
    g: Graph,
    parts: list[str],
    name: str,
    size: list[float],
    pos: list[float],
    mat: str,
    width: float = 0.007,
    rot: list[float] | None = None,
) -> str:
    if rot is not None:
        g.box(f"{name}_r", size, [0.0, 0.0, 0.0])
        g.chamfer(f"{name}_c", f"{name}_r", width=width, segments=1, profile=0.5, clampOverlap=1)
        g.xf(f"{name}_x", f"{name}_c", r=rot, t=pos)
        g.mat(name, f"{name}_x", mat)
    else:
        g.box(f"{name}_r", size, pos)
        g.chamfer(f"{name}_c", f"{name}_r", width=width, segments=1, profile=0.5, clampOverlap=1)
        g.mat(name, f"{name}_c", mat)
    parts.append(name)
    return name


def _turned_vessel(
    g: Graph,
    parts: list[str],
    name: str,
    profile: list[list[float]],
    pos: list[float],
    mat: str,
    sides: int = 10,
    sds: bool = False,
) -> None:
    """Closed watertight revolved vessel (profile starts & ends at r=0)."""
    g.lathe(f"{name}_lth", profile, sides=sides, cap="pole")
    src = f"{name}_lth"
    if sds:
        g.subdivide(f"{name}_sds", src, levels=1, limit=1)
        src = f"{name}_sds"
    g.xf(f"{name}_x", src, t=pos)
    g.mat(name, f"{name}_x", mat)
    parts.append(name)


def _add_pitcher(g: Graph, parts: list[str], name: str, pos: list[float], mat: str = "limestone", scale: float = 1.0, sds: bool = False) -> None:
    s = scale
    prof = [
        [0.0, 0.0],
        [0.048 * s, 0.0],
        [0.072 * s, 0.065 * s],
        [0.068 * s, 0.125 * s],
        [0.036 * s, 0.175 * s],
        [0.044 * s, 0.215 * s],
        [0.034 * s, 0.220 * s],
        [0.0, 0.215 * s],
    ]
    _turned_vessel(g, parts, name, prof, pos, mat, sides=10, sds=sds)


def _add_bottle(g: Graph, parts: list[str], name: str, pos: list[float], mat: str = "glass", scale: float = 1.0) -> None:
    s = scale
    prof = [
        [0.0, 0.0],
        [0.036 * s, 0.0],
        [0.038 * s, 0.130 * s],
        [0.016 * s, 0.175 * s],
        [0.014 * s, 0.235 * s],
        [0.018 * s, 0.245 * s],
        [0.0, 0.245 * s],
    ]
    _turned_vessel(g, parts, name, prof, pos, mat, sides=8, sds=False)


def _add_mug(g: Graph, parts: list[str], name: str, pos: list[float], mat: str = "timber", scale: float = 1.0) -> None:
    s = scale
    prof = [
        [0.0, 0.0],
        [0.044 * s, 0.0],
        [0.048 * s, 0.055 * s],
        [0.042 * s, 0.115 * s],
        [0.045 * s, 0.125 * s],
        [0.0, 0.125 * s],
    ]
    _turned_vessel(g, parts, name, prof, pos, mat, sides=8, sds=False)


def _add_bowl(g: Graph, parts: list[str], name: str, pos: list[float], mat: str = "timber", scale: float = 1.0) -> None:
    s = scale
    prof = [
        [0.0, 0.0],
        [0.048 * s, 0.0],
        [0.082 * s, 0.032 * s],
        [0.088 * s, 0.062 * s],
        [0.078 * s, 0.066 * s],
        [0.0, 0.058 * s],
    ]
    _turned_vessel(g, parts, name, prof, pos, mat, sides=10, sds=False)


def _add_kettle(g: Graph, parts: list[str], name: str, pos: list[float], mat: str = "bronze", sds: bool = True) -> None:
    prof = [
        [0.0, 0.0],
        [0.068, 0.0],
        [0.092, 0.045],
        [0.086, 0.098],
        [0.052, 0.132],
        [0.056, 0.145],
        [0.022, 0.162],
        [0.0, 0.168],
    ]
    _turned_vessel(g, parts, name, prof, pos, mat, sides=10, sds=sds)


def _add_candle_holder(g: Graph, parts: list[str], name: str, pos: list[float], mat: str = "bronze") -> None:
    prof = [
        [0.0, 0.0],
        [0.056, 0.0],
        [0.058, 0.014],
        [0.024, 0.024],
        [0.022, 0.046],
        [0.0, 0.046],
    ]
    _turned_vessel(g, parts, f"{name}_b", prof, pos, mat, sides=10, sds=False)
    c_prof = [
        [0.0, 0.0],
        [0.015, 0.0],
        [0.014, 0.115],
        [0.011, 0.128],
        [0.0, 0.128],
    ]
    _turned_vessel(g, parts, f"{name}_c", c_prof, [pos[0], pos[1], pos[2] + 0.046 + BUTT], "limestone", sides=8, sds=False)


def _add_framed_picture(g: Graph, parts: list[str], name: str, pos: list[float], w: float, h: float, axis: str = "y") -> None:
    """Chamfered framed Alpine wall engraving with recessed mat."""
    if axis == "y":
        _cbox(g, parts, f"{name}_frm", [w, 0.034, h], pos, "timber", width=0.005)
        _cbox(g, parts, f"{name}_mat", [w - 0.08, 0.012, h - 0.08], [pos[0], pos[1] - 0.017 - BUTT - 0.006, pos[2]], "limestone", width=0.002)
    else:
        sgn = -1.0 if pos[0] > 0 else 1.0
        _cbox(g, parts, f"{name}_frm", [0.034, w, h], pos, "timber", width=0.005)
        _cbox(g, parts, f"{name}_mat", [0.012, w - 0.08, h - 0.08], [pos[0] + sgn * (0.017 + BUTT + 0.006), pos[1], pos[2]], "limestone", width=0.002)


def add_table_and_benches(g: Graph, parts: list[str], tag: str, cx: float, cy: float, z0: float) -> None:
    tw, tl, th = 0.82, 1.62, 0.76
    leg_h = th - 0.06 - BUTT

    # Thick chamfered plank tabletop with 0x8007 central plank seam
    g.box(f"{tag}_top_r", [tw, tl, 0.06], [cx, cy, z0 + leg_h + BUTT + 0.03])
    g.chamfer(f"{tag}_top_c", f"{tag}_top_r", width=0.008, segments=1, profile=0.5, clampOverlap=1)
    g.guide(f"{tag}_seam_g", [cx, cy - tl * 0.48, z0 + th], [cx, cy + tl * 0.48, z0 + th])
    g.seam(f"{tag}_top_s", f"{tag}_top_c", f"{tag}_seam_g", width=0.006, depth=0.003)
    g.mat(f"{tag}_top", f"{tag}_top_s", "timber")
    parts.append(f"{tag}_top")

    # Upright chamfered trestle legs + bottom feet + cross-bars + pegged lower stretcher
    leg_z_h = leg_h - 0.06 - BUTT
    for end_i, ey in (("a", cy - 0.58), ("b", cy + 0.58)):
        _cbox(g, parts, f"{tag}_ft_{end_i}", [0.68, 0.08, 0.06], [cx, ey, z0 + 0.03], "timber", width=0.005)
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            _cbox(
                g, parts, f"{tag}_leg_{end_i}_{side}", [0.075, 0.075, leg_z_h],
                [cx + sgn * 0.24, ey, z0 + 0.06 + BUTT + leg_z_h * 0.5],
                "timber", width=0.005,
            )
        _cbox(
            g, parts, f"{tag}_xbar_{end_i}", [0.48 - 0.075 - 2 * BUTT, 0.065, 0.07],
            [cx, ey, z0 + 0.20], "timber", width=0.005,
        )
    _cbox(g, parts, f"{tag}_str", [0.07, 2 * (0.58 - 0.0325 - BUTT), 0.07], [cx, cy, z0 + 0.20], "timber", width=0.005)

    # Tabletop props seated BUTT-clean on tabletop
    z_tt = z0 + th + BUTT
    _add_candle_holder(g, parts, f"{tag}_cnd", [cx, cy, z_tt], mat="bronze")
    _add_pitcher(g, parts, f"{tag}_pit", [cx - 0.16, cy + 0.34, z_tt], mat="limestone", scale=0.88, sds=False)
    _add_bowl(g, parts, f"{tag}_bwl", [cx + 0.16, cy - 0.32, z_tt], mat="timber", scale=0.95)
    _add_mug(g, parts, f"{tag}_mug", [cx - 0.18, cy - 0.28, z_tt], mat="timber", scale=0.90)
    # Round 3 extra tabletop storytelling props: turned breadboard + SDS bread loaf, soup bowl & stoneware tankard
    g.n(f"{tag}_brd_c", "cylinder", radius=0.115, depth=0.018, sides=12, cap="quad")
    g.xf(f"{tag}_brd_x", f"{tag}_brd_c", t=[cx + 0.15, cy + 0.36, z_tt + 0.009])
    g.mat(f"{tag}_brd", f"{tag}_brd_x", "timber")
    parts.append(f"{tag}_brd")
    loaf_secs = []
    for zr, rx, ry in [(0.0, 0.068, 0.095), (0.025, 0.072, 0.102), (0.052, 0.055, 0.080), (0.068, 0.022, 0.036)]:
        loaf_secs.append([[round(rx * math.cos(2 * math.pi * k / 8), 6), round(ry * math.sin(2 * math.pi * k / 8), 6), zr] for k in range(8)])
    g.loft(f"{tag}_loaf_raw", loaf_secs, cap="quad")
    g.subdivide(f"{tag}_loaf_sds", f"{tag}_loaf_raw", levels=1, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[1, 0])
    g.xf(f"{tag}_loaf_x", f"{tag}_loaf_sds", t=[cx + 0.15, cy + 0.36, z_tt + 0.018 + BUTT])
    g.mat(f"{tag}_loaf", f"{tag}_loaf_x", "limestone")
    parts.append(f"{tag}_loaf")
    _add_bowl(g, parts, f"{tag}_soup", [cx - 0.18, cy + 0.04, z_tt], mat="limestone", scale=0.88)
    _add_mug(g, parts, f"{tag}_tank", [cx + 0.20, cy + 0.06, z_tt], mat="limestone", scale=0.92)

    # 2 flanking wooden benches
    bh = 0.44
    bl_h = bh - 0.05 - BUTT
    for side, sx in (("l", cx - 0.68), ("r", cx + 0.68)):
        bt = f"{tag}_b_{side}"
        _cbox(g, parts, f"{bt}_seat", [0.30, 1.48, 0.05], [sx, cy, z0 + bl_h + BUTT + 0.025], "timber", width=0.006)
        for bi, by in (("a", cy - 0.54), ("b", cy + 0.54)):
            _cbox(g, parts, f"{bt}_leg_{bi}", [0.24, 0.055, bl_h], [sx, by, z0 + bl_h * 0.5], "timber", width=0.005)
        _cbox(g, parts, f"{bt}_str", [0.05, 2 * (0.54 - 0.0275 - BUTT), 0.055], [sx, cy, z0 + 0.16], "timber", width=0.004)


def build_tavern_interior(kit: Kit) -> None:
    g = Graph()
    parts: list[str] = []

    z0 = 0.24 + BUTT  # top of tavern stone plinth

    # ------------------------------------------------------------------
    # 1. Hero #1 — Back-Wall Open Stone Hearth Fireplace (+Y wall, x = -0.85)
    # ------------------------------------------------------------------
    hx, hy = -0.85, 3.36
    _cbox(g, parts, "hearth_slab", [1.76, 0.96, 0.14], [hx, hy, z0 + 0.07], "limestone", width=0.010)
    z_hs = z0 + 0.14 + BUTT

    # Dressed stone jamb piers with 0x8007 stone courses
    for side, dx in (("l", -0.68), ("r", 0.68)):
        g.box(f"hearth_chk_{side}_r", [0.32, 0.84, 1.10], [hx + dx, hy + 0.04, z_hs + 0.55])
        g.chamfer(f"hearth_chk_{side}_c", f"hearth_chk_{side}_r", width=0.008, segments=1, profile=0.5, clampOverlap=1)
        g.courses(
            f"hearth_chk_{side}_crs",
            at=[hx + dx, hy + 0.04 - 0.42, z_hs + 0.55],
            r=[math.pi * 0.5, 0.0, 0.0],
            size=[0.28, 1.00],
            course=0.22,
            block=0.26,
            bond=0.5,
        )
        g.stroke(f"hearth_chk_{side}_s", f"hearth_chk_{side}_c", f"hearth_chk_{side}_crs", profile="groove", width=0.008, depth=0.004)
        g.mat(f"hearth_chk_{side}", f"hearth_chk_{side}_s", "limestone")
        parts.append(f"hearth_chk_{side}")

    # Twin timber corbels + heavy projecting timber mantel beam
    z_man = z_hs + 1.10 + BUTT
    for side, dx in (("l", -0.68), ("r", 0.68)):
        _cbox(g, parts, f"hearth_corb_{side}", [0.16, 0.12, 0.18], [hx + dx, hy - 0.38 - BUTT - 0.06, z_man - 0.09 - BUTT], "timber", width=0.005)
    _cbox(g, parts, "hearth_mantel", [1.90, 0.94, 0.16], [hx, hy + 0.02, z_man + 0.08], "timber", width=0.010)

    # Tapered stone chimney hood up to ceiling (set back 0.25 m from mantel front edge for mantel props)
    z_hd0 = z_man + 0.16 + BUTT
    z_hd1 = 2.44
    hvs = [
        [hx - 0.82, hy - 0.20, z_hd0], [hx + 0.82, hy - 0.20, z_hd0],
        [hx + 0.82, hy + 0.44, z_hd0], [hx - 0.82, hy + 0.44, z_hd0],
        [hx - 0.52, hy - 0.04, z_hd1], [hx + 0.52, hy - 0.04, z_hd1],
        [hx + 0.52, hy + 0.44, z_hd1], [hx - 0.52, hy + 0.44, z_hd1],
    ]
    hfs = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    g.n("hearth_hood_r", "surface", vertices=hvs, faces=hfs)
    g.mat("hearth_hood", "hearth_hood_r", "limestone")
    parts.append("hearth_hood")

    # Iron hearth crane & turned Chaikin SDS (limit=1) cast-iron cauldron inside firebox
    _cbox(g, parts, "crane_post", [0.028, 0.028, 0.72], [hx - 0.44, hy + 0.18, z_hs + 0.36], "iron", width=0.003)
    _cbox(g, parts, "crane_arm", [0.46, 0.026, 0.026], [hx - 0.20, hy + 0.18, z_hs + 0.72 + BUTT + 0.013], "iron", width=0.003)
    chain_bot = z_hs + 0.4045
    chain_top = z_hs + 0.7200
    g.n("crane_chain_c", "cylinder", radius=0.010, depth=chain_top - chain_bot, sides=8, cap="quad")
    g.xf("crane_chain_x", "crane_chain_c", t=[hx, hy + 0.18, 0.5 * (chain_bot + chain_top)])
    g.mat("crane_chain", "crane_chain_x", "iron")
    parts.append("crane_chain")

    caul_prof = [
        [0.0, 0.0],
        [0.115, 0.0],
        [0.185, 0.065],
        [0.195, 0.135],
        [0.155, 0.205],
        [0.172, 0.232],
        [0.148, 0.236],
        [0.0, 0.222],
    ]
    _turned_vessel(g, parts, "cauldron", caul_prof, [hx, hy + 0.18, z_hs + 0.17], "iron", sides=12, sds=True)

    # Low iron fire grate bars seated BUTT on twin iron grate feet touching hearth_slab
    grate_ft_h = 0.0285
    for fi, fy_off in (("a", -0.13), ("b", 0.13)):
        _cbox(g, parts, f"grate_ft_{fi}", [0.40, 0.030, grate_ft_h], [hx, hy + 0.18 + fy_off, z_hs + grate_ft_h * 0.5], "iron", width=0.003)
    for gi, gx in enumerate((hx - 0.18, hx, hx + 0.18)):
        _cbox(g, parts, f"grate_bar_{gi}", [0.032, 0.36, 0.032], [gx, hy + 0.18, z_hs + grate_ft_h + BUTT + 0.016], "iron", width=0.003)

    # Mantel props: turned SDS copper kettle + 2 small brass mugs seated BUTT-clean on mantel front shelf
    _add_kettle(g, parts, "mantel_kettle", [hx - 0.52, hy - 0.34, z_hd0], mat="bronze", sds=True)
    _add_mug(g, parts, "mantel_mug_a", [hx + 0.42, hy - 0.34, z_hd0], mat="bronze", scale=0.82)
    _add_mug(g, parts, "mantel_mug_b", [hx + 0.62, hy - 0.34, z_hd0], mat="bronze", scale=0.76)

    # Stacked split firewood pile neatly tucked beside left jamb (flat-seated billets, BUTT between rows)
    log_h = 0.095
    for row in range(3):
        n_logs = 4 - row
        lz = z0 + log_h * 0.5 + row * (log_h + BUTT)
        for li in range(n_logs):
            lx = -2.42 + (li + row * 0.5) * 0.125
            _cbox(g, parts, f"flog_{row}_{li}", [0.11, 0.46, log_h], [lx, 3.50, lz], "timber", width=0.018)

    # ------------------------------------------------------------------
    # 2. Hero #3 — Two Heavy Alpine Oak Dining Tables + 4 Splayed-Leg Benches
    #    (clear walk-in zone y < -2.10!)
    # ------------------------------------------------------------------
    add_table_and_benches(g, parts, "tbl_l", -1.55, -0.45, z0)
    add_table_and_benches(g, parts, "tbl_r", 1.15, 1.35, z0)

    # ------------------------------------------------------------------
    # 3. Hero #2 — Right-Wall Timber Hutch Cupboard & Wall Shelf (+X wall)
    # ------------------------------------------------------------------
    ux, uy = 2.80, -1.05
    # Lower cupboard body with 0x8007 recessed panelled double doors & 2 drawer outlines
    g.box("hutch_base_r", [0.58, 1.66, 0.84], [ux, uy, z0 + 0.42])
    g.chamfer("hutch_base_c", "hutch_base_r", width=0.008, segments=1, profile=0.5, clampOverlap=1)
    cur_hb = "hutch_base_c"
    for di, dy_off in enumerate((-0.38, 0.38)):
        # Lower door recessed panel
        g.outline(
            f"hutch_dp_{di}_o",
            at=[ux - 0.29, uy + dy_off, z0 + 0.30],
            r=[0.0, math.pi * 0.5, 0.0],
            shape="rect",
            size=[0.46, 0.62],
            corner=0.015,
        )
        nxt = f"hutch_dp_{di}_s"
        g.stroke(nxt, cur_hb, f"hutch_dp_{di}_o", profile="groove", width=0.009, depth=0.0045)
        cur_hb = nxt
        # Upper drawer bead outline
        g.outline(
            f"hutch_dr_{di}_o",
            at=[ux - 0.29, uy + dy_off, z0 + 0.70],
            r=[0.0, math.pi * 0.5, 0.0],
            shape="rect",
            size=[0.16, 0.66],
            corner=0.01,
        )
        nxt2 = f"hutch_dr_{di}_s"
        g.stroke(nxt2, cur_hb, f"hutch_dr_{di}_o", profile="bead", width=0.007, height=0.0035)
        cur_hb = nxt2
    g.mat("hutch_base", cur_hb, "timber")
    parts.append("hutch_base")

    # 2 brass drawer knobs + 2 door knobs seated BUTT on front (-X) face
    for ki, (ky_off, kz_off) in enumerate(((-0.38, 0.70), (0.38, 0.70), (-0.08, 0.36), (0.08, 0.36))):
        g.n(f"hutch_knob_{ki}_c", "cylinder", radius=0.016, depth=0.022, sides=8, cap="quad")
        g.xf(f"hutch_knob_{ki}_x", f"hutch_knob_{ki}_c", r=[0, math.pi * 0.5, 0], t=[ux - 0.29 - BUTT - 0.011, uy + ky_off, z0 + kz_off])
        g.mat(f"hutch_knob_{ki}", f"hutch_knob_{ki}_x", "bronze")
        parts.append(f"hutch_knob_{ki}")

    # Overhanging chamfered timber countertop
    z_cnt0 = z0 + 0.84 + BUTT
    _cbox(g, parts, "hutch_top", [0.64, 1.74, 0.045], [ux - 0.02, uy, z_cnt0 + 0.0225], "timber", width=0.008)
    z_cnt = z_cnt0 + 0.045 + BUTT

    # Upper 2-tier plate/bottle rack: back board, side cheeks, 2 shelves
    _cbox(g, parts, "hutch_back", [0.05, 1.62, 0.78], [ux + 0.24, uy, z_cnt + 0.39], "timber", width=0.005)
    for side, dy_s in (("a", -0.80), ("b", 0.80)):
        _cbox(g, parts, f"hutch_chk_{side}", [0.34, 0.045, 0.78], [ux + 0.04, uy + dy_s, z_cnt + 0.39], "timber", width=0.006)
    z_sh0_c = z_cnt + 0.32
    z_sh1_c = z_cnt + 0.64
    _cbox(g, parts, "hutch_sh_0", [0.32, 1.54, 0.036], [ux + 0.04, uy, z_sh0_c], "timber", width=0.005)
    _cbox(g, parts, "hutch_sh_1", [0.32, 1.54, 0.036], [ux + 0.04, uy, z_sh1_c], "timber", width=0.005)
    z_sh0 = z_sh0_c + 0.018 + BUTT
    z_sh1 = z_sh1_c + 0.018 + BUTT

    # Upper bracketed wall shelf above hutch (seated BUTT against +X inner stone wall x=3.18)
    z_wsh_c = z_cnt + 0.96
    x_wsh_w = (3.18 - BUTT) - (ux - 0.09)
    _cbox(g, parts, "wall_shelf", [x_wsh_w, 1.84, 0.042], [ux - 0.09 + x_wsh_w * 0.5, uy, z_wsh_c], "timber", width=0.006)
    x_br_w = (3.18 - BUTT) - (ux - 0.01)
    for bi, by_off in (("a", -0.72), ("b", 0.72)):
        _cbox(g, parts, f"wall_sh_br_{bi}", [x_br_w, 0.05, 0.12], [ux - 0.01 + x_br_w * 0.5, uy + by_off, z_wsh_c - 0.021 - BUTT - 0.06], "timber", width=0.005)
    z_wsh = z_wsh_c + 0.021 + BUTT

    # 22 Turned Chaikin SDS & Lathe Small Props (all BUTT-seated, zero sibling overlaps!)
    # Tier 0: Countertop (7 props)
    _add_pitcher(g, parts, "hp_cnt_p0", [ux - 0.10, uy - 0.62, z_cnt], mat="limestone", scale=1.0, sds=True)
    _add_pitcher(g, parts, "hp_cnt_p1", [ux - 0.10, uy - 0.40, z_cnt], mat="limestone", scale=0.90, sds=True)
    _add_mug(g, parts, "hp_cnt_m0", [ux - 0.12, uy - 0.16, z_cnt], mat="glass", scale=0.72)
    _add_mug(g, parts, "hp_cnt_m1", [ux - 0.12, uy + 0.02, z_cnt], mat="glass", scale=0.72)
    _add_bottle(g, parts, "hp_cnt_b0", [ux - 0.10, uy + 0.24, z_cnt], mat="glass", scale=1.05)
    _add_bottle(g, parts, "hp_cnt_b1", [ux - 0.10, uy + 0.42, z_cnt], mat="glass", scale=0.95)
    _add_mug(g, parts, "hp_cnt_m2", [ux - 0.10, uy + 0.62, z_cnt], mat="bronze", scale=1.05)

    # Tier 1: Lower hutch shelf (6 props)
    _add_mug(g, parts, "hp_s0_0", [ux + 0.02, uy - 0.58, z_sh0], mat="bronze", scale=0.92)
    _add_mug(g, parts, "hp_s0_1", [ux + 0.02, uy - 0.36, z_sh0], mat="limestone", scale=0.88)
    _add_mug(g, parts, "hp_s0_2", [ux + 0.02, uy - 0.14, z_sh0], mat="glass", scale=0.78)
    _add_mug(g, parts, "hp_s0_3", [ux + 0.02, uy + 0.08, z_sh0], mat="glass", scale=0.78)
    _add_mug(g, parts, "hp_s0_4", [ux + 0.02, uy + 0.30, z_sh0], mat="timber", scale=0.95)
    _add_mug(g, parts, "hp_s0_5", [ux + 0.02, uy + 0.54, z_sh0], mat="timber", scale=0.95)

    # Tier 2: Upper hutch shelf (5 props)
    _add_pitcher(g, parts, "hp_s1_0", [ux + 0.02, uy - 0.56, z_sh1], mat="limestone", scale=0.88, sds=False)
    _add_bottle(g, parts, "hp_s1_1", [ux + 0.02, uy - 0.28, z_sh1], mat="glass", scale=0.92)
    _add_candle_holder(g, parts, "hp_s1_2", [ux + 0.02, uy, z_sh1], mat="bronze")
    _add_mug(g, parts, "hp_s1_3", [ux + 0.02, uy + 0.30, z_sh1], mat="timber", scale=1.05)
    _add_mug(g, parts, "hp_s1_4", [ux + 0.02, uy + 0.56, z_sh1], mat="timber", scale=1.05)

    # Tier 3: Upper wall shelf (4 props)
    _add_mug(g, parts, "hp_ws_0", [ux + 0.04, uy - 0.62, z_wsh], mat="bronze", scale=1.35)
    _add_mug(g, parts, "hp_ws_1", [ux + 0.04, uy - 0.26, z_wsh], mat="bronze", scale=1.18)
    _add_bowl(g, parts, "hp_ws_2", [ux + 0.04, uy + 0.14, z_wsh], mat="timber", scale=1.15)
    _add_kettle(g, parts, "hp_ws_3", [ux + 0.04, uy + 0.56, z_wsh], mat="bronze", sds=False)

    # 2 Hanging copper pans beside the hutch seated BUTT on +X wall (x = 3.18)
    for pi, (py_pan, rad_pan) in enumerate(((-2.06, 0.115), (-2.34, 0.095))):
        px_pan = 3.18 - BUTT - 0.016
        g.n(f"hpan_{pi}_d", "cylinder", radius=rad_pan, depth=0.032, sides=12, cap="quad")
        g.xf(f"hpan_{pi}_dx", f"hpan_{pi}_d", r=[0, math.pi * 0.5, 0], t=[px_pan, py_pan, z0 + 1.56])
        g.mat(f"hpan_{pi}", f"hpan_{pi}_dx", "bronze")
        _cbox(g, parts, f"hpan_{pi}_h", [0.016, 0.022, 0.24], [px_pan, py_pan, z0 + 1.56 + rad_pan + BUTT + 0.12], "iron", width=0.002)
        parts.append(f"hpan_{pi}")

    # ------------------------------------------------------------------
    # 4. Suspended Forged Wrought-Iron 6-Candle Wheel Chandelier (anchored to joist_3 at y=0.75!)
    # ------------------------------------------------------------------
    ch_x, ch_y, ch_z = 0.0, 0.75, 2.10
    # Annular iron wheel ring
    g.annulus("chand_ring_l", [[0.385, -0.022], [0.430, -0.022], [0.430, 0.022], [0.385, 0.022]], sides=18)
    g.xf("chand_ring_x", "chand_ring_l", t=[ch_x, ch_y, ch_z])
    g.mat("chand_ring", "chand_ring_x", "iron")
    parts.append("chand_ring")

    # Central iron hub + 4 radial spokes + suspension rod up to joist_3 underside (z=2.31)
    g.n("chand_hub_c", "cylinder", radius=0.055, depth=0.055, sides=10, cap="quad")
    g.xf("chand_hub_x", "chand_hub_c", t=[ch_x, ch_y, ch_z])
    g.mat("chand_hub", "chand_hub_x", "iron")
    parts.append("chand_hub")

    for si in range(4):
        ang = si * math.pi * 0.5
        _cbox(
            g, parts, f"chand_spk_{si}", [0.330 - 2 * BUTT, 0.020, 0.020],
            [ch_x + 0.22 * math.cos(ang), ch_y + 0.22 * math.sin(ang), ch_z],
            "iron", width=0.002, rot=[0.0, 0.0, ang],
        )

    rod_bot = ch_z + 0.0275 + BUTT
    rod_top = 2.31 - BUTT
    g.n("chand_rod_c", "cylinder", radius=0.016, depth=rod_top - rod_bot, sides=8, cap="quad")
    g.xf("chand_rod_x", "chand_rod_c", t=[ch_x, ch_y, 0.5 * (rod_bot + rod_top)])
    g.mat("chand_rod", "chand_rod_x", "iron")
    parts.append("chand_rod")

    # 6 iron candle cups + 6 wax taper candles seated BUTT around wheel ring
    for ci in range(6):
        ang = ci * math.pi / 3.0 + math.pi / 6.0
        ccx = ch_x + 0.408 * math.cos(ang)
        ccy = ch_y + 0.408 * math.sin(ang)
        g.n(f"chand_cup_{ci}_c", "cylinder", radius=0.026, depth=0.024, sides=8, cap="quad")
        g.xf(f"chand_cup_{ci}_x", f"chand_cup_{ci}_c", t=[ccx, ccy, ch_z + 0.022 + BUTT + 0.012])
        g.mat(f"chand_cup_{ci}", f"chand_cup_{ci}_x", "iron")
        g.n(f"chand_wax_{ci}_c", "cylinder", radius=0.013, depth=0.095, sides=8, cap="quad")
        g.xf(f"chand_wax_{ci}_x", f"chand_wax_{ci}_c", t=[ccx, ccy, ch_z + 0.046 + 2 * BUTT + 0.0475])
        g.mat(f"chand_wax_{ci}", f"chand_wax_{ci}_x", "limestone")
        parts.extend([f"chand_cup_{ci}", f"chand_wax_{ci}"])

    # ------------------------------------------------------------------
    # 5. 3 Chamfered Framed Alpine Wall Engravings + Exposed Ceiling Joists
    # ------------------------------------------------------------------
    _add_framed_picture(g, parts, "pic_rear", [0.85, 3.88 - BUTT - 0.017, z0 + 1.52], 0.58, 0.44, axis="y")
    _add_framed_picture(g, parts, "pic_east", [3.18 - BUTT - 0.017, 1.65, z0 + 1.56], 0.56, 0.42, axis="x")
    _add_framed_picture(g, parts, "pic_west", [-3.18 + BUTT + 0.017, 1.65, z0 + 1.56], 0.56, 0.42, axis="x")

    for ji, jy in enumerate((-2.85, -1.65, -0.45, 0.75, 1.95, 3.15)):
        _cbox(g, parts, f"joist_{ji}", [2 * (3.18 - BUTT), 0.16, 0.14], [0.0, jy, 2.38], "timber", width=0.008)

    # ------------------------------------------------------------------
    # 6. Round 3 High-Craft Additions: Fireplace Tool Rack, Alpine Pendulum Clock, Beer Keg on Cradle
    # ------------------------------------------------------------------
    # 6a. Standing Forged-Iron Fireplace Tool Rack beside right hearth jamb (x = 0.24, y = 3.45)
    trx, try_ = 0.24, 3.45
    g.n("ftrack_base_c", "cylinder", radius=0.11, depth=0.026, sides=12, cap="quad")
    g.xf("ftrack_base_x", "ftrack_base_c", t=[trx, try_, z0 + 0.013])
    g.mat("ftrack_base", "ftrack_base_x", "iron")
    z_tr1 = z0 + 0.026 + BUTT
    g.n("ftrack_post_c", "cylinder", radius=0.012, depth=0.72, sides=8, cap="quad")
    g.xf("ftrack_post_x", "ftrack_post_c", t=[trx, try_, z_tr1 + 0.36])
    g.mat("ftrack_post", "ftrack_post_x", "iron")
    z_tr_bar = z_tr1 + 0.72 + BUTT + 0.011
    _cbox(g, parts, "ftrack_bar", [0.22, 0.072, 0.022], [trx, try_ - 0.016, z_tr_bar], "iron", width=0.003)
    parts.extend(["ftrack_base", "ftrack_post"])
    # 3 hanging iron tools (poker, shovel, tongs) suspended BUTT under crossbar
    z_tool_top = z_tr_bar - 0.011 - BUTT
    # Poker (dx = -0.075)
    g.n("ftool_pok_c", "cylinder", radius=0.007, depth=0.58, sides=8, cap="quad")
    g.xf("ftool_pok_x", "ftool_pok_c", t=[trx - 0.075, try_, z_tool_top - 0.29])
    g.mat("ftool_pok", "ftool_pok_x", "iron")
    parts.append("ftool_pok")
    # Shovel (dx = 0.0, y offset -0.032 to clear central post!)
    g.n("ftool_shv_c", "cylinder", radius=0.007, depth=0.46, sides=8, cap="quad")
    g.xf("ftool_shv_x", "ftool_shv_c", t=[trx, try_ - 0.032, z_tool_top - 0.23])
    g.mat("ftool_shv", "ftool_shv_x", "iron")
    _cbox(g, parts, "ftool_shv_b", [0.075, 0.012, 0.11], [trx, try_ - 0.032, z_tool_top - 0.46 - BUTT - 0.055], "iron", width=0.002)
    parts.append("ftool_shv")
    # Tongs (dx = +0.075)
    _cbox(g, parts, "ftool_tng_top", [0.038, 0.014, 0.024], [trx + 0.075, try_, z_tool_top - 0.012], "iron", width=0.002)
    for side, sgn in (("a", -1.0), ("b", 1.0)):
        g.n(f"ftool_tng_{side}_c", "cylinder", radius=0.006, depth=0.50, sides=8, cap="quad")
        g.xf(f"ftool_tng_{side}_x", f"ftool_tng_{side}_c", t=[trx + 0.075 + sgn * 0.014, try_, z_tool_top - 0.024 - BUTT - 0.25])
        g.mat(f"ftool_tng_{side}", f"ftool_tng_{side}_x", "iron")
        parts.append(f"ftool_tng_{side}")

    # 6b. Carved Wooden Alpine Wall Pendulum Clock (0x8007 g.ticks dial + brass pendulum & weights) on rear wall (y = 3.88)
    clx, cly, clz = 1.95, 3.88 - BUTT - 0.055, z0 + 1.58
    _cbox(g, parts, "clock_case", [0.32, 0.11, 0.44], [clx, cly, clz], "timber", width=0.006)
    _cbox(g, parts, "clock_cap", [0.38, 0.13, 0.045], [clx, cly - 0.005, clz + 0.22 + BUTT + 0.0225], "timber", width=0.005)
    # Recessed circular clock dial with 0x8007 g.ticks (12 hour ticks)
    dial_y = cly - 0.055 - BUTT - 0.006
    g.n("clock_dial_c", "cylinder", radius=0.115, depth=0.012, sides=16, cap="quad")
    g.xf("clock_dial_x", "clock_dial_c", r=[math.pi * 0.5, 0, 0], t=[clx, dial_y, clz + 0.03])
    g.mat("clock_dial_m", "clock_dial_x", "limestone")
    g.outline(
        "clock_dial_o", at=[clx, dial_y - 0.006, clz + 0.03], r=[math.pi * 0.5, 0, 0],
        shape="circle", radius=0.092, sides=24,
    )
    g.ticks(
        "clock_dial", "clock_dial_m", "clock_dial_o",
        count=12, length=0.016, major=3, majorLength=0.024, width=0.005, depth=0.003, slot="iron",
    )
    parts.append("clock_dial")
    # Brass pendulum rod + bob & twin brass weights hanging BUTT under clock case
    z_cl_bot = clz - 0.22 - BUTT
    g.n("clock_pend_r_c", "cylinder", radius=0.005, depth=0.32, sides=8, cap="quad")
    g.xf("clock_pend_r_x", "clock_pend_r_c", t=[clx, cly, z_cl_bot - 0.16])
    g.mat("clock_pend_r", "clock_pend_r_x", "bronze")
    g.n("clock_pend_b_c", "cylinder", radius=0.036, depth=0.016, sides=12, cap="quad")
    g.xf("clock_pend_b_x", "clock_pend_b_c", r=[math.pi * 0.5, 0, 0], t=[clx, cly, z_cl_bot - 0.32 - BUTT - 0.036])
    g.mat("clock_pend_b", "clock_pend_b_x", "bronze")
    parts.extend(["clock_pend_r", "clock_pend_b"])
    for side, dx_w, drop in (("l", -0.075, 0.24), ("r", 0.075, 0.18)):
        g.n(f"clock_wc_{side}_c", "cylinder", radius=0.004, depth=drop, sides=6, cap="quad")
        g.xf(f"clock_wc_{side}_x", f"clock_wc_{side}_c", t=[clx + dx_w, cly, z_cl_bot - drop * 0.5])
        g.mat(f"clock_wc_{side}", f"clock_wc_{side}_x", "iron")
        g.n(f"clock_wt_{side}_c", "cylinder", radius=0.018, depth=0.095, sides=10, cap="quad")
        g.xf(f"clock_wt_{side}_x", f"clock_wt_{side}_c", t=[clx + dx_w, cly, z_cl_bot - drop - BUTT - 0.0475])
        g.mat(f"clock_wt_{side}", f"clock_wt_{side}_x", "bronze")
        parts.extend([f"clock_wc_{side}", f"clock_wt_{side}"])

    # 6c. Turned Chaikin SDS Oak Beer Keg on Timber Cradle with Brass Tap Spigot beside hutch (x = 2.68, y = 0.32)
    kx, ky = 2.68, 0.32
    cr_h = 0.18
    for side, dx in (("a", -0.18), ("b", 0.18)):
        _cbox(g, parts, f"keg_cr_ft_{side}", [0.06, 0.44, cr_h], [kx + dx, ky, z0 + cr_h * 0.5], "timber", width=0.005)
    for side, dy in (("l", -0.14), ("r", 0.14)):
        _cbox(g, parts, f"keg_cr_rl_{side}", [0.36 - 0.06 - 2 * BUTT, 0.05, 0.05], [kx, ky + dy, z0 + 0.08], "timber", width=0.004)
    # Horizontal turned Chaikin SDS oak beer keg (axis along X, spigot facing -X into room)
    keg_r = 0.205
    keg_l = 0.52
    keg_prof = [
        [0.000, 0.000],
        [keg_r * 0.84, 0.000],
        [keg_r * 0.92, keg_l * 0.12],
        [keg_r * 1.00, keg_l * 0.50],
        [keg_r * 0.92, keg_l * 0.88],
        [keg_r * 0.84, keg_l],
        [0.000, keg_l],
    ]
    g.lathe("beer_keg_lth", keg_prof, sides=10, cap="pole")
    g.subdivide("beer_keg_sds", "beer_keg_lth", levels=1, limit=1)
    z_keg_c = z0 + cr_h + BUTT + keg_r * 0.875
    g.xf("beer_keg_x", "beer_keg_sds", r=[0, math.pi * 0.5, 0], t=[kx - keg_l * 0.5, ky, z_keg_c])
    g.mat("beer_keg", "beer_keg_x", "timber")
    parts.append("beer_keg")
    # Brass tap spigot seated BUTT on -X front head of keg
    sp_x = kx - keg_l * 0.5 + 0.005 - BUTT
    g.n("keg_spig_b_c", "cylinder", radius=0.015, depth=0.085, sides=8, cap="quad")
    g.xf("keg_spig_b_x", "keg_spig_b_c", r=[0, math.pi * 0.5, 0], t=[sp_x - 0.0425, ky, z_keg_c - 0.06])
    g.mat("keg_spig_b", "keg_spig_b_x", "bronze")
    g.n("keg_spig_k_c", "cylinder", radius=0.008, depth=0.055, sides=8, cap="quad")
    g.xf("keg_spig_k_x", "keg_spig_k_c", t=[sp_x - 0.055, ky, z_keg_c - 0.06 + 0.015 + BUTT + 0.0275])
    g.mat("keg_spig_k", "keg_spig_k_x", "bronze")
    parts.extend(["keg_spig_b", "keg_spig_k"])

    g.join("tavern_interior", *parts)
    kit.module(
        "tavern-interior",
        {"scale": control(1.0, 0.99, 1.01)},
        g,
        "tavern_interior",
        {"base": port([0, 0, z0], [0, 0, -1], "floor")},
    )


def main():
    kit = Kit(OUT_DIR, "recipes/village/tavern_interior", "tavern-interior")
    build_tavern_interior(kit)
    kit.close()
    print(f"Built tavern-interior -> {OUT_DIR}")


if __name__ == "__main__":
    main()

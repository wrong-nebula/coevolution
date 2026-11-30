#!/usr/bin/env python3
"""Procedural Pure-Clay Interior for the Alpine Chapel (`chapel`) — Gen 5 (Two-Phase Co-Evolution).
Matches `public/village-aerial/interiors/chapel/scene_input.png` in building-local Z-up coords.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import BUTT, Kit, Graph, control, port

OUT_DIR = Path(__file__).resolve().parent / "workspace_chapel" / "interior"


def _add_chamfer_box(
    g: Graph,
    parts: list[str],
    name: str,
    size: list[float],
    pos: list[float],
    mat: str,
    width: float = 0.008,
    segments: int = 1,
    rot: list[float] | None = None,
) -> str:
    if rot is not None:
        g.box(f"{name}_r", size, [0.0, 0.0, 0.0])
        g.chamfer(f"{name}_c", f"{name}_r", width=width, segments=segments, profile=0.5, clampOverlap=1)
        g.xf(f"{name}_x", f"{name}_c", r=rot, t=pos)
        g.mat(name, f"{name}_x", mat)
    else:
        g.box(f"{name}_r", size, pos)
        g.chamfer(f"{name}_c", f"{name}_r", width=width, segments=segments, profile=0.5, clampOverlap=1)
        g.mat(name, f"{name}_c", mat)
    parts.append(name)
    return name


def _add_turned_candlestick(
    g: Graph, parts: list[str], tag: str, cx: float, cy: float, z_base: float
) -> None:
    """Turned Chaikin SDS (limit=1) brass candlestick with flared drip-pan & tapered wax candle."""
    # Profile (radius, z) from z=0 to z=0.285 (closed at r=0 on both ends)
    prof = [
        [0.000, 0.000],
        [0.062, 0.000],
        [0.064, 0.012],
        [0.048, 0.028],
        [0.024, 0.048],
        [0.016, 0.075],
        [0.028, 0.105],
        [0.015, 0.135],
        [0.014, 0.185],
        [0.026, 0.215],
        [0.016, 0.238],
        [0.044, 0.256],
        [0.046, 0.268],
        [0.024, 0.272],
        [0.022, 0.285],
        [0.000, 0.285],
    ]
    g.lathe(f"{tag}_lth", prof, sides=10, cap="pole")
    g.subdivide(f"{tag}_sds", f"{tag}_lth", levels=1, limit=1)
    g.xf(f"{tag}_x", f"{tag}_sds", t=[cx, cy, z_base])
    g.mat(tag, f"{tag}_x", "bronze")
    parts.append(tag)

    # Tapered wax candle seated BUTT on top of candlestick socket
    c_prof = [
        [0.000, 0.000],
        [0.015, 0.000],
        [0.0145, 0.060],
        [0.0135, 0.135],
        [0.011, 0.148],
        [0.000, 0.148],
    ]
    g.lathe(f"{tag}_cnd_lth", c_prof, sides=10, cap="pole")
    g.xf(f"{tag}_cnd_x", f"{tag}_cnd_lth", t=[cx, cy, z_base + 0.285 + BUTT])
    g.mat(f"{tag}_cnd", f"{tag}_cnd_x", "limestone")
    parts.append(f"{tag}_cnd")


def _add_pew(
    g: Graph, parts: list[str], tag: str, sx: float, py: float, z0: float, pew_w: float = 1.24
) -> None:
    """Sculpted Alpine larch pew with chamfered cheeks, backrest, kneeler & 0x8007 panels/pegs."""
    pew_d = 0.52
    cheek_t = 0.06
    inner_w = pew_w - 2 * cheek_t - 2 * BUTT

    # Left & right shaped chamfered end-cheeks (lower base foot + main upright cheek)
    for ei, ex in (("a", sx - pew_w * 0.5 + cheek_t * 0.5), ("b", sx + pew_w * 0.5 - cheek_t * 0.5)):
        _add_chamfer_box(
            g, parts, f"{tag}_end_{ei}",
            [cheek_t, pew_d, 0.86], [ex, py, z0 + 0.43], "timber", width=0.007, segments=1,
        )
        # Peg fasteners on outer cheek face
        if (ei == "a" and sx < 0) or (ei == "b" and sx > 0):
            pass  # outer wall side
        else:
            # Aisle-facing cheek gets 0x8007 recessed panel + oak pegs
            face_x = ex + (cheek_t * 0.5 if ei == "b" else -cheek_t * 0.5)
            g.outline(
                f"{tag}_ckp_{ei}_o",
                at=[face_x, py, z0 + 0.44],
                r=[0.0, math.pi * 0.5, 0.0],
                shape="rect",
                size=[0.54, 0.30],
                corner=0.02,
            )
            g.stroke(
                f"{tag}_ckp_{ei}_s", f"{tag}_end_{ei}", f"{tag}_ckp_{ei}_o",
                profile="groove", width=0.008, depth=0.004,
            )
            parts[-1] = f"{tag}_ckp_{ei}_s"

    # Plank bench seat (chamfered)
    _add_chamfer_box(
        g, parts, f"{tag}_seat",
        [inner_w, 0.34, 0.05], [sx, py + 0.03, z0 + 0.44], "timber", width=0.006, segments=1,
    )
    # Under-seat apron rail
    _add_chamfer_box(
        g, parts, f"{tag}_apron",
        [inner_w, 0.036, 0.07], [sx, py + 0.14, z0 + 0.44 - 0.025 - BUTT - 0.035], "timber", width=0.004, segments=1,
    )

    # Ergonomic backrest board with 0x8007 recessed twin panels + oak pegs
    g.box(f"{tag}_back_r", [inner_w, 0.048, 0.34], [sx, py - 0.18, z0 + 0.67])
    g.chamfer(f"{tag}_back_c", f"{tag}_back_r", width=0.006, segments=1, profile=0.5, clampOverlap=1)
    cur_back = f"{tag}_back_c"
    for pi, px_off in enumerate((-0.26, 0.26)):
        g.outline(
            f"{tag}_bp{pi}_o",
            at=[sx + px_off, py - 0.18 - 0.024, z0 + 0.67],
            r=[math.pi * 0.5, 0.0, 0.0],
            shape="rect",
            size=[0.42, 0.20],
            corner=0.015,
        )
        nxt = f"{tag}_bp{pi}_s"
        g.stroke(nxt, cur_back, f"{tag}_bp{pi}_o", profile="groove", width=0.007, depth=0.0035)
        cur_back = nxt
    g.points(
        f"{tag}_pegs_p",
        [
            [sx - inner_w * 0.45, py - 0.18 - 0.024, z0 + 0.56],
            [sx - inner_w * 0.45, py - 0.18 - 0.024, z0 + 0.78],
            [sx + inner_w * 0.45, py - 0.18 - 0.024, z0 + 0.56],
            [sx + inner_w * 0.45, py - 0.18 - 0.024, z0 + 0.78],
        ],
    )
    g.fasteners(f"{tag}_back_f", cur_back, f"{tag}_pegs_p", head="stud", radius=0.009, height=0.004)
    g.mat(f"{tag}_back", f"{tag}_back_f", "timber")
    parts.append(f"{tag}_back")

    # Overhanging chamfered top cap rail
    _add_chamfer_box(
        g, parts, f"{tag}_cap",
        [pew_w + 0.04, 0.085, 0.046], [sx, py - 0.18, z0 + 0.86 + BUTT + 0.023], "timber", width=0.007, segments=1,
    )

    # Lower kneeler board on twin end brackets (seated on floor)
    kn_y = py + 0.34
    for bi, bx in (("a", sx - pew_w * 0.42), ("b", sx + pew_w * 0.42)):
        _add_chamfer_box(
            g, parts, f"{tag}_kbr_{bi}",
            [0.05, 0.13, 0.11], [bx, kn_y, z0 + 0.055], "timber", width=0.004, segments=1,
        )
    _add_chamfer_box(
        g, parts, f"{tag}_kneel",
        [pew_w - 0.06, 0.15, 0.038], [sx, kn_y, z0 + 0.11 + BUTT + 0.019], "timber", width=0.005, segments=1,
    )


def _add_sconce(
    g: Graph, parts: list[str], nm: str, sx_wall: float, sgn: float, sy: float, lz: float
) -> None:
    """Forged wrought-iron wall sconce lantern with scroll bracket, iron frame & >=4mm clear glass core."""
    # Wall backplate seated BUTT against inner stone wall
    _add_chamfer_box(
        g, parts, f"{nm}_plate",
        [0.022, 0.075, 0.24], [sx_wall + sgn * (BUTT + 0.011), sy, lz + 0.14], "iron", width=0.003, segments=1,
    )
    # Upper horizontal scroll arm seated BUTT against backplate
    x_pl_in = sx_wall + sgn * (BUTT + 0.022)
    _add_chamfer_box(
        g, parts, f"{nm}_arm",
        [0.20, 0.024, 0.024], [x_pl_in + sgn * (BUTT + 0.10), sy, lz + 0.21], "iron", width=0.003, segments=1,
    )
    # Diagonal scroll brace: mitered prism seated BUTT against backplate & arm underside
    bx0 = x_pl_in + sgn * BUTT
    bx1 = x_pl_in + sgn * 0.115
    bx2 = x_pl_in + sgn * 0.143
    bz0 = lz + 0.062
    bz1 = lz + 0.090
    bz2 = lz + 0.21 - 0.012 - BUTT
    # Order vertices so outward normals are consistent for both sgn=+1 and sgn=-1
    if sgn > 0:
        bvs = [
            [bx0, sy - 0.010, bz0], [bx2, sy - 0.010, bz2], [bx1, sy - 0.010, bz2], [bx0, sy - 0.010, bz1],
            [bx0, sy + 0.010, bz0], [bx2, sy + 0.010, bz2], [bx1, sy + 0.010, bz2], [bx0, sy + 0.010, bz1],
        ]
    else:
        bvs = [
            [bx0, sy - 0.010, bz1], [bx1, sy - 0.010, bz2], [bx2, sy - 0.010, bz2], [bx0, sy - 0.010, bz0],
            [bx0, sy + 0.010, bz1], [bx1, sy + 0.010, bz2], [bx2, sy + 0.010, bz2], [bx0, sy + 0.010, bz0],
        ]
    bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
    g.n(f"{nm}_brace_r", "surface", vertices=bvs, faces=bfs)
    g.mat(f"{nm}_brace", f"{nm}_brace_r", "iron")
    parts.append(f"{nm}_brace")

    cx = sx_wall + sgn * 0.195
    # Pointed top finial & hood cap (octagonal lathe), top finial BUTT under arm
    cap_prof = [
        [0.000, 0.000],
        [0.082, 0.000],
        [0.068, 0.028],
        [0.032, 0.065],
        [0.012, 0.092],
        [0.000, 0.105],
    ]
    g.lathe(f"{nm}_cap_lth", cap_prof, sides=8, cap="pole")
    g.xf(f"{nm}_cap_x", f"{nm}_cap_lth", t=[cx, sy, lz + 0.0925])
    g.mat(f"{nm}_cap", f"{nm}_cap_x", "iron")
    parts.append(f"{nm}_cap")

    # Inner opal glass core (octagonal cylinder, strictly >= 5 mm clear of iron corner stiles, BUTT to caps)
    g.n(f"{nm}_gls_c", "cylinder", radius=0.052, depth=2 * (0.0925 - BUTT), sides=8, cap="quad")
    g.xf(f"{nm}_gls_x", f"{nm}_gls_c", t=[cx, sy, lz])
    g.mat(f"{nm}_gls", f"{nm}_gls_x", "glass")
    parts.append(f"{nm}_gls")

    # 4 iron corner stiles around glass core (radius 0.066 -> >= 6 mm gap to glass, BUTT to caps!)
    for ci in range(4):
        ang = math.pi * 0.25 + ci * math.pi * 0.5
        stx = cx + 0.066 * math.cos(ang)
        sty = sy + 0.066 * math.sin(ang)
        g.box(f"{nm}_st{ci}_r", [0.012, 0.012, 2 * (0.0925 - BUTT)], [stx, sty, lz])
        g.mat(f"{nm}_st{ci}", f"{nm}_st{ci}_r", "iron")
        parts.append(f"{nm}_st{ci}")

    # Bottom octagonal iron pan & pointed finial, top BUTT under stiles & glass
    bot_prof = [
        [0.000, 0.000],
        [0.014, 0.022],
        [0.042, 0.048],
        [0.074, 0.068],
        [0.074, 0.078],
        [0.000, 0.078],
    ]
    g.lathe(f"{nm}_bot_lth", bot_prof, sides=8, cap="pole")
    g.xf(f"{nm}_bot_x", f"{nm}_bot_lth", t=[cx, sy, lz - 0.0925 - 0.078])
    g.mat(f"{nm}_bot", f"{nm}_bot_x", "iron")
    parts.append(f"{nm}_bot")


def build_chapel_interior(kit: Kit) -> None:
    g = Graph()
    parts: list[str] = []

    z0 = 0.28 + BUTT  # top of chapel stone plinth

    # ------------------------------------------------------------------
    # 1. 6 Sculpted Alpine Larch Pews (3 left, 3 right; 1.40 m clear aisle; entry y < -1.65 clear)
    # ------------------------------------------------------------------
    for row_i, py in enumerate((-1.35, -0.35, 0.65)):
        for side, sx in (("l", -1.32), ("r", 1.32)):
            _add_pew(g, parts, f"pew_{side}_{row_i}", sx, py, z0, pew_w=1.24)

    # ------------------------------------------------------------------
    # 2. Raised 2-Step Chamfered Granite Chancel at Rear (+Y)
    # ------------------------------------------------------------------
    step1_h = 0.14
    step2_h = 0.14
    _add_chamfer_box(
        g, parts, "chancel_s1", [4.16, 1.64, step1_h], [0.0, 2.48, z0 + step1_h * 0.5],
        "limestone", width=0.010, segments=1,
    )
    z_s1 = z0 + step1_h + BUTT
    _add_chamfer_box(
        g, parts, "chancel_s2", [4.16, 1.30, step2_h], [0.0, 2.65, z_s1 + step2_h * 0.5],
        "limestone", width=0.010, segments=1,
    )
    z_dais = z_s1 + step2_h + BUTT

    # ------------------------------------------------------------------
    # 3. Hero #1 — Carved Stone Altar + Twin SDS Candlesticks + Altar Crucifix
    # ------------------------------------------------------------------
    ay = 2.72
    _add_chamfer_box(
        g, parts, "altar_base1", [1.58, 0.80, 0.08], [0.0, ay, z_dais + 0.04],
        "limestone", width=0.010, segments=1,
    )
    z_ab1 = z_dais + 0.08 + BUTT
    _add_chamfer_box(
        g, parts, "altar_base2", [1.46, 0.68, 0.05], [0.0, ay, z_ab1 + 0.025],
        "limestone", width=0.008, segments=1,
    )
    z_ab = z_ab1 + 0.05 + BUTT

    # Panelled stone altar block with 0x8007 recessed frame & carved relief medallion
    g.box("altar_body_r", [1.38, 0.62, 0.72], [0.0, ay, z_ab + 0.36])
    g.chamfer("altar_body_c", "altar_body_r", width=0.008, segments=1, profile=0.5, clampOverlap=1)
    g.outline(
        "altar_frm_o", at=[0.0, ay - 0.31, z_ab + 0.36], r=[math.pi * 0.5, 0.0, 0.0],
        shape="rect", size=[1.12, 0.50], corner=0.02,
    )
    g.stroke("altar_body_s1", "altar_body_c", "altar_frm_o", profile="groove", width=0.014, depth=0.007)
    g.outline(
        "altar_med_o", at=[0.0, ay - 0.31, z_ab + 0.36], r=[math.pi * 0.5, 0.0, 0.0],
        shape="circle", radius=0.17, sides=24,
    )
    g.stroke("altar_body_s2", "altar_body_s1", "altar_med_o", profile="groove", width=0.012, depth=0.006)
    g.points("altar_med_pt", [[0.0, ay - 0.31, z_ab + 0.36]])
    g.stamp(
        "altar_body_s3", "altar_body_s2", "altar_med_pt",
        shape="ring", profile="dome", radius=0.13, inner=0.09, height=0.006,
    )
    g.mat("altar_body", "altar_body_s3", "limestone")
    parts.append("altar_body")

    z_am0 = z_ab + 0.72 + BUTT
    _add_chamfer_box(
        g, parts, "altar_mould", [1.50, 0.72, 0.04], [0.0, ay, z_am0 + 0.02],
        "limestone", width=0.008, segments=1,
    )
    z_at = z_am0 + 0.04 + BUTT
    _add_chamfer_box(
        g, parts, "altar_mensa", [1.66, 0.86, 0.095], [0.0, ay, z_at + 0.0475],
        "limestone", width=0.015, segments=1,
    )
    z_cloth = z_at + 0.095 + BUTT
    _add_chamfer_box(
        g, parts, "altar_cloth", [1.58, 0.78, 0.014], [0.0, ay, z_cloth + 0.007],
        "limestone", width=0.003, segments=1,
    )
    z_top = z_cloth + 0.014 + BUTT

    # Twin turned Chaikin SDS brass candlesticks with tapered wax candles
    for side, cx in (("l", -0.50), ("r", 0.50)):
        _add_turned_candlestick(g, parts, f"cstick_{side}", cx, ay, z_top)

    # Detailed wooden/bronze altar crucifix on 2-step chamfered plinth
    _add_chamfer_box(
        g, parts, "cross_b1", [0.19, 0.13, 0.042], [0.0, ay, z_top + 0.021],
        "timber", width=0.005, segments=1,
    )
    z_cb1 = z_top + 0.042 + BUTT
    _add_chamfer_box(
        g, parts, "cross_b2", [0.13, 0.095, 0.036], [0.0, ay, z_cb1 + 0.018],
        "timber", width=0.004, segments=1,
    )
    z_cb2 = z_cb1 + 0.036 + BUTT
    _add_chamfer_box(
        g, parts, "cross_v", [0.036, 0.032, 0.46], [0.0, ay, z_cb2 + 0.23],
        "timber", width=0.004, segments=1,
    )
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        _add_chamfer_box(
            g, parts, f"cross_h_{side}", [0.125, 0.028, 0.034],
            [sgn * (0.018 + BUTT + 0.0625), ay, z_cb2 + 0.34],
            "timber", width=0.004, segments=1,
        )
    # Bronze corpus & plaque seated BUTT on front (-Y) face of cross
    _add_chamfer_box(
        g, parts, "cross_corpus_t", [0.026, 0.016, 0.15],
        [0.0, ay - 0.016 - BUTT - 0.008, z_cb2 + 0.28], "bronze", width=0.003, segments=1,
    )
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        _add_chamfer_box(
            g, parts, f"cross_corpus_a_{side}", [0.060, 0.012, 0.016],
            [sgn * (0.013 + BUTT + 0.030), ay - 0.014 - BUTT - 0.006, z_cb2 + 0.34],
            "bronze", width=0.002, segments=1,
        )
    _add_chamfer_box(
        g, parts, "cross_inri", [0.044, 0.010, 0.022],
        [0.0, ay - 0.016 - BUTT - 0.005, z_cb2 + 0.415], "bronze", width=0.002, segments=1,
    )

    # ------------------------------------------------------------------
    # 4. 2 Side Chancel Benches (on raised dais, clear of altar & walls)
    # ------------------------------------------------------------------
    for side, bx in (("l", -1.62), ("r", 1.62)):
        bt = f"sbench_{side}"
        _add_chamfer_box(
            g, parts, f"{bt}_seat", [0.30, 0.88, 0.045], [bx, 2.72, z_dais + 0.40 + BUTT + 0.0225],
            "timber", width=0.005, segments=1,
        )
        for bi, by in (("a", 2.38), ("b", 3.06)):
            _add_chamfer_box(
                g, parts, f"{bt}_leg_{bi}", [0.24, 0.055, 0.40], [bx, by, z_dais + 0.20],
                "timber", width=0.004, segments=1,
            )

    # ------------------------------------------------------------------
    # 5. Hero #3 — Corbelled Timber Corner Pulpit (front-left chancel corner)
    # ------------------------------------------------------------------
    px, py = -1.78, 1.40
    _add_chamfer_box(
        g, parts, "pulpit_plinth", [0.42, 0.42, 0.12], [px, py, z0 + 0.06],
        "limestone", width=0.008, segments=1,
    )
    z_pp0 = z0 + 0.12 + BUTT
    _add_chamfer_box(
        g, parts, "pulpit_pier", [0.32, 0.32, 0.86], [px, py, z_pp0 + 0.43],
        "limestone", width=0.008, segments=1,
    )
    z_p1 = z_pp0 + 0.86 + BUTT
    # Tapered octagonal corbelled timber base (lathe)
    corb_prof = [
        [0.000, 0.00],
        [0.19, 0.00],
        [0.24, 0.08],
        [0.31, 0.17],
        [0.36, 0.24],
        [0.000, 0.24],
    ]
    g.lathe("pulpit_corb_lth", corb_prof, sides=8, cap="pole")
    g.xf("pulpit_corb_x", "pulpit_corb_lth", t=[px, py, z_p1])
    g.mat("pulpit_corb", "pulpit_corb_x", "timber")
    parts.append("pulpit_corb")

    z_p2 = z_p1 + 0.24 + BUTT
    # Chamfered panelled timber pulpit box with 0x8007 recessed panels
    g.box("pulpit_box_r", [0.64, 0.64, 0.90], [px, py, z_p2 + 0.45])
    g.chamfer("pulpit_box_c", "pulpit_box_r", width=0.012, segments=1, profile=0.5, clampOverlap=1)
    g.outline(
        "pulpit_pan_e", at=[px + 0.32, py, z_p2 + 0.45], r=[0.0, math.pi * 0.5, 0.0],
        shape="rect", size=[0.66, 0.44], corner=0.02,
    )
    g.stroke("pulpit_box_s1", "pulpit_box_c", "pulpit_pan_e", profile="groove", width=0.010, depth=0.005)
    g.outline(
        "pulpit_pan_s", at=[px, py - 0.32, z_p2 + 0.45], r=[math.pi * 0.5, 0.0, 0.0],
        shape="rect", size=[0.44, 0.66], corner=0.02,
    )
    g.stroke("pulpit_box_s2", "pulpit_box_s1", "pulpit_pan_s", profile="groove", width=0.010, depth=0.005)
    g.mat("pulpit_box", "pulpit_box_s2", "timber")
    parts.append("pulpit_box")

    z_p3 = z_p2 + 0.90 + BUTT
    _add_chamfer_box(
        g, parts, "pulpit_rim", [0.74, 0.74, 0.075], [px, py, z_p3 + 0.0375],
        "timber", width=0.010, segments=1,
    )
    # Moulded lectern bookrest & carved timber book seated on front-right rim
    z_p4 = z_p3 + 0.075 + BUTT
    _add_chamfer_box(
        g, parts, "pulpit_lectern", [0.24, 0.32, 0.035], [px + 0.16, py - 0.10, z_p4 + 0.048],
        "timber", width=0.004, segments=1, rot=[0.0, 0.22, 0.0],
    )
    _add_chamfer_box(
        g, parts, "pulpit_book", [0.18, 0.25, 0.032], [px + 0.165, py - 0.10, z_p4 + 0.088],
        "bronze", width=0.003, segments=1, rot=[0.0, 0.22, 0.0],
    )

    # ------------------------------------------------------------------
    # 6. 4 Forged Wrought-Iron Wall Sconce Lanterns (2 left, 2 right)
    # ------------------------------------------------------------------
    for si, sy in enumerate((-1.65, 0.35)):
        for side, sx_wall, sgn in (("l", -2.16, 1.0), ("r", 2.16, -1.0)):
            _add_sconce(g, parts, f"sconce_{side}_{si}", sx_wall, sgn, sy, z0 + 1.88)

    # ------------------------------------------------------------------
    # 7. Round 3 High-Craft Additions: Baptismal Font, Hymn Board, Altar Chalice & Bible, Offering Box
    # ------------------------------------------------------------------
    # 7a. Carved Stone Baptismal Font (front-left nave corner, clear of entry & pews)
    fx, fy = -1.70, -2.25
    font_base_prof = [
        [0.000, 0.000],
        [0.240, 0.000],
        [0.240, 0.055],
        [0.205, 0.085],
        [0.165, 0.135],
        [0.000, 0.135],
    ]
    g.lathe("font_base_lth", font_base_prof, sides=8, cap="pole")
    g.xf("font_base_x", "font_base_lth", t=[fx, fy, z0])
    g.mat("font_base", "font_base_x", "limestone")
    parts.append("font_base")

    z_f1 = z0 + 0.135 + BUTT
    font_ped_prof = [
        [0.000, 0.000],
        [0.135, 0.000],
        [0.115, 0.060],
        [0.105, 0.440],
        [0.135, 0.500],
        [0.000, 0.500],
    ]
    g.lathe("font_ped_lth", font_ped_prof, sides=8, cap="pole")
    g.xf("font_ped_x", "font_ped_lth", t=[fx, fy, z_f1])
    g.mat("font_ped", "font_ped_x", "limestone")
    parts.append("font_ped")

    z_f2 = z_f1 + 0.500 + BUTT
    font_basin_prof = [
        [0.000, 0.000],
        [0.145, 0.000],
        [0.215, 0.075],
        [0.265, 0.195],
        [0.285, 0.255],
        [0.285, 0.295],
        [0.235, 0.295],
        [0.195, 0.210],
        [0.000, 0.195],
    ]
    g.lathe("font_basin_lth", font_basin_prof, sides=8, cap="pole")
    g.subdivide("font_basin_sds", "font_basin_lth", levels=1, limit=1)
    g.xf("font_basin_x", "font_basin_sds", t=[fx, fy, z_f2])
    g.mat("font_basin", "font_basin_x", "limestone")
    parts.append("font_basin")

    # 7b. Framed Wooden Hymn-Number Board (0x8007 g.text numbers) on East chancel wall (x = 2.16)
    hbx, hby, hbz = 2.16 - BUTT - 0.018, 2.05, z_dais + 1.55
    _add_chamfer_box(
        g, parts, "hymn_frame", [0.036, 0.56, 0.72], [hbx, hby, hbz], "timber", width=0.005, segments=1,
    )
    hbx_face = hbx - 0.018 - BUTT - 0.006
    g.box("hymn_slate_r", [0.012, 0.46, 0.62], [hbx_face, hby, hbz])
    g.mat("hymn_slate_m", "hymn_slate_r", "iron")
    cur_hb = "hymn_slate_m"
    for hi, (h_txt, hz_off) in enumerate((("142", 0.17), ("285", 0.0), ("319", -0.17))):
        nxt = f"hymn_slate_t{hi}"
        g.text(
            nxt, cur_hb, [hbx_face - 0.006, hby, hbz + hz_off], h_txt,
            size=0.095, direction=[0, 1, 0], align="centre", profile="bead", height=0.004, slot="limestone",
        )
        cur_hb = nxt
    parts.append(cur_hb)

    # 7c. Turned Chaikin SDS Brass Altar Chalice + Open Bible on Sloped Wooden Lectern Bookstand (on altar mensa)
    chal_prof = [
        [0.000, 0.000],
        [0.048, 0.000],
        [0.046, 0.012],
        [0.022, 0.032],
        [0.012, 0.068],
        [0.024, 0.092],
        [0.012, 0.114],
        [0.032, 0.140],
        [0.046, 0.185],
        [0.042, 0.195],
        [0.000, 0.188],
    ]
    g.lathe("chalice_lth", chal_prof, sides=10, cap="pole")
    g.subdivide("chalice_sds", "chalice_lth", levels=1, limit=1)
    g.xf("chalice_x", "chalice_sds", t=[0.26, ay - 0.16, z_top])
    g.mat("altar_chalice", "chalice_x", "bronze")
    parts.append("altar_chalice")

    # Sloped wooden lectern bookstand + open Bible on altar mensa
    bkx, bky = -0.26, ay - 0.16
    bw, bd, bh0, bh1 = 0.26, 0.20, 0.024, 0.088
    wvs = [
        [bkx - bw * 0.5, bky - bd * 0.5, z_top], [bkx + bw * 0.5, bky - bd * 0.5, z_top],
        [bkx + bw * 0.5, bky + bd * 0.5, z_top], [bkx - bw * 0.5, bky + bd * 0.5, z_top],
        [bkx - bw * 0.5, bky - bd * 0.5, z_top + bh0], [bkx + bw * 0.5, bky - bd * 0.5, z_top + bh0],
        [bkx + bw * 0.5, bky + bd * 0.5, z_top + bh1], [bkx - bw * 0.5, bky + bd * 0.5, z_top + bh1],
    ]
    wfs = [[3, 2, 1, 0], [4, 5, 6, 7], [0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7]]
    g.n("altar_lectern_r", "surface", vertices=wvs, faces=wfs)
    g.mat("altar_lectern", "altar_lectern_r", "timber")
    parts.append("altar_lectern")

    bk_tilt = math.atan2(bh1 - bh0, bd)
    nz_off = (0.014 + BUTT) * math.cos(bk_tilt)
    ny_off = -(0.014 + BUTT) * math.sin(bk_tilt)
    z_slope_mid = z_top + 0.5 * (bh0 + bh1)
    for side, sgn in (("l", -1.0), ("r", 1.0)):
        _add_chamfer_box(
            g, parts, f"altar_bible_{side}", [0.105, 0.165, 0.024],
            [bkx + sgn * 0.056, bky + ny_off, z_slope_mid + nz_off],
            "limestone", width=0.003, segments=1, rot=[bk_tilt, 0.0, 0.0],
        )

    # 7d. Wooden Offering Box (Opferstock) on chamfered post beside right entrance pier
    ox, oy = 1.72, -2.25
    _add_chamfer_box(g, parts, "opfer_plinth", [0.28, 0.28, 0.08], [ox, oy, z0 + 0.04], "limestone", width=0.006, segments=1)
    z_op1 = z0 + 0.08 + BUTT
    _add_chamfer_box(g, parts, "opfer_post", [0.14, 0.14, 0.78], [ox, oy, z_op1 + 0.39], "timber", width=0.006, segments=1)
    z_op2 = z_op1 + 0.78 + BUTT
    _add_chamfer_box(g, parts, "opfer_box", [0.26, 0.22, 0.26], [ox, oy, z_op2 + 0.13], "timber", width=0.007, segments=1)
    z_op3 = z_op2 + 0.26 + BUTT
    _add_chamfer_box(g, parts, "opfer_plate", [0.12, 0.055, 0.010], [ox, oy, z_op3 + 0.005], "iron", width=0.002, segments=1)

    # ------------------------------------------------------------------
    # 8. 5 Full King-Post Alpine Timber Roof Trusses Overhead
    # ------------------------------------------------------------------
    z_tie = 3.82
    z_tie_top = z_tie + 0.09
    x_wall = 2.16
    for ti, ty in enumerate((-2.50, -1.25, 0.0, 1.25, 2.50)):
        # Main tie beam seated BUTT against both East & West inner stone walls
        _add_chamfer_box(
            g, parts, f"truss_tie_{ti}", [2 * (x_wall - BUTT), 0.16, 0.18], [0.0, ty, z_tie],
            "timber", width=0.008, segments=1,
        )
        # Wall corbels under both ends of tie beam, seated BUTT against stone walls & tie beam
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            _add_chamfer_box(
                g, parts, f"truss_corb_{ti}_{side}", [0.26, 0.15, 0.16],
                [sgn * (x_wall - BUTT - 0.13), ty, z_tie - 0.09 - BUTT - 0.08], "timber", width=0.006, segments=1,
            )
        # Central king-post seated BUTT on tie beam
        _add_chamfer_box(
            g, parts, f"truss_kp_{ti}", [0.14, 0.14, 1.56],
            [0.0, ty, z_tie_top + BUTT + 0.78], "timber", width=0.007, segments=1,
        )
        # Twin sloped principal rafters & twin diagonal struts (mitered prisms, BUTT at both ends)
        x_kp_face = 0.07 + BUTT
        z_raf_foot = z_tie_top + BUTT
        x_raf_toe = 1.98
        x_raf_heel = 1.76
        z_raf_top = 5.45
        z_raf_bot = 5.28
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            # Principal rafter: horizontal foot on tie beam, vertical plumb cut against king-post
            if sgn > 0:
                rvs = [
                    [x_raf_heel, ty - 0.06, z_raf_foot], [x_raf_toe, ty - 0.06, z_raf_foot],
                    [x_kp_face, ty - 0.06, z_raf_top], [x_kp_face, ty - 0.06, z_raf_bot],
                    [x_raf_heel, ty + 0.06, z_raf_foot], [x_raf_toe, ty + 0.06, z_raf_foot],
                    [x_kp_face, ty + 0.06, z_raf_top], [x_kp_face, ty + 0.06, z_raf_bot],
                ]
            else:
                rvs = [
                    [-x_raf_toe, ty - 0.06, z_raf_foot], [-x_raf_heel, ty - 0.06, z_raf_foot],
                    [-x_kp_face, ty - 0.06, z_raf_bot], [-x_kp_face, ty - 0.06, z_raf_top],
                    [-x_raf_toe, ty + 0.06, z_raf_foot], [-x_raf_heel, ty + 0.06, z_raf_foot],
                    [-x_kp_face, ty + 0.06, z_raf_bot], [-x_kp_face, ty + 0.06, z_raf_top],
                ]
            rfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
            g.n(f"truss_raf_{ti}_{side}_r", "surface", vertices=rvs, faces=rfs)
            g.mat(f"truss_raf_{ti}_{side}", f"truss_raf_{ti}_{side}_r", "timber")
            parts.append(f"truss_raf_{ti}_{side}")

            # Diagonal strut: vertical cut BUTT against king-post, sloped cut BUTT against rafter underside
            slope_bot = (z_raf_bot - z_raf_foot) / (x_raf_heel - x_kp_face)
            xs_a, xs_b = 0.80, 0.94
            zs_a = z_raf_bot - (xs_a - x_kp_face) * slope_bot - BUTT
            zs_b = z_raf_bot - (xs_b - x_kp_face) * slope_bot - BUTT
            zs_0 = z_tie_top + 0.08
            zs_1 = z_tie_top + 0.22
            if sgn > 0:
                svs = [
                    [x_kp_face, ty - 0.05, zs_0], [xs_b, ty - 0.05, zs_b],
                    [xs_a, ty - 0.05, zs_a], [x_kp_face, ty - 0.05, zs_1],
                    [x_kp_face, ty + 0.05, zs_0], [xs_b, ty + 0.05, zs_b],
                    [xs_a, ty + 0.05, zs_a], [x_kp_face, ty + 0.05, zs_1],
                ]
            else:
                svs = [
                    [-x_kp_face, ty - 0.05, zs_1], [-xs_a, ty - 0.05, zs_a],
                    [-xs_b, ty - 0.05, zs_b], [-x_kp_face, ty - 0.05, zs_0],
                    [-x_kp_face, ty + 0.05, zs_1], [-xs_a, ty + 0.05, zs_a],
                    [-xs_b, ty + 0.05, zs_b], [-x_kp_face, ty + 0.05, zs_0],
                ]
            g.n(f"truss_str_{ti}_{side}_r", "surface", vertices=svs, faces=rfs)
            g.mat(f"truss_str_{ti}_{side}", f"truss_str_{ti}_{side}_r", "timber")
            parts.append(f"truss_str_{ti}_{side}")

    g.join("chapel_interior", *parts)
    kit.module(
        "chapel-interior",
        {"scale": control(1.0, 0.99, 1.01)},
        g,
        "chapel_interior",
        {"base": port([0, 0, z0], [0, 0, -1], "floor")},
    )


def main():
    kit = Kit(OUT_DIR, "recipes/village/chapel_interior", "chapel-interior")
    build_chapel_interior(kit)
    kit.close()
    print(f"Built chapel-interior -> {OUT_DIR}")


if __name__ == "__main__":
    main()

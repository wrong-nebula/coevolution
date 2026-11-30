#!/usr/bin/env python3
"""Procedural Timber-Framed Covered Stone Wellhouse Pavilion (`wellhouse`) — Gen 0 / Gen 1 / Gen 2.
Matches `public/village-aerial/crops/wellhouse.jpg` in pure clay geometry with 0 clips & 100/100 physics.
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common_kit import BUTT, Kit, Graph, C, control, port
from kitlib import T, sin, cos, PI

OUT_ROOT = Path(__file__).resolve().parent / "workspace_wellhouse"


def build_wellhouse(kit: Kit, gen: int) -> None:
    g = Graph()
    controls = {
        "span": control(2.90, 2.75, 3.05),
        "eave_h": control(2.68, 2.55, 2.80),
    }

    S = C("span")
    EH = C("eave_h")
    S2 = g.let("S2", S * 0.5)

    plinth_h = 0.18
    ped_w = 0.44
    ped_h = 0.68
    post_w = 0.24
    beam_h = 0.22
    basin_t = 0.28
    basin_h = 0.90

    z_pl = g.let("z_pl", plinth_h + BUTT)
    ped_off = g.let("ped_off", S2 - ped_w * 0.5)
    z_post0 = g.let("z_post0", z_pl + ped_h + BUTT)
    z_beam0 = g.let("z_beam0", EH - beam_h)
    post_h = g.let("post_h", z_beam0 - BUTT - z_post0)
    z_roof0 = g.let("z_roof0", EH + BUTT)

    parts: list[str] = []

    # 1. Stepped square stone paving plinth
    g.box("plinth_r", [S + 0.90, S + 0.90, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "limestone")
    parts.append("plinth")

    if gen == 0:
        # GEN 0: Solid stone basin massing + 4 corner posts + hipped roof pyramid
        g.box("basin_mass_r", [S - 0.16, S - 0.16, basin_h], [0, 0, z_pl + basin_h * 0.5])
        g.mat("basin_mass", "basin_mass_r", "limestone")
        parts.append("basin_mass")

        for ci, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            g.box(f"post_{ci}_r", [post_w, post_w, EH - z_pl - basin_h - 2 * BUTT], [sx * ped_off, sy * ped_off, z_pl + basin_h + BUTT + (EH - z_pl - basin_h - 2 * BUTT) * 0.5])
            g.mat(f"post_{ci}", f"post_{ci}_r", "timber")
            parts.append(f"post_{ci}")
    else:
        # GEN 1+: 4 stone corner pedestals + REAL HOLLOW square stone well basin + 4 timber posts + eave beams + 8 knee braces!
        for ci, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            g.box(f"ped_{ci}_r", [ped_w, ped_w, ped_h], [sx * ped_off, sy * ped_off, z_pl + ped_h * 0.5])
            if gen >= 2:
                g.chamfer(f"ped_{ci}_c", f"ped_{ci}_r", width=0.016, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"ped_{ci}", f"ped_{ci}_c", "limestone")
            else:
                g.mat(f"ped_{ci}", f"ped_{ci}_r", "limestone")
            parts.append(f"ped_{ci}")

        # 4 hollow well-basin masonry walls cleanly butt-jointed between the 4 corner pedestals!
        bw_len = g.let("bw_len", S - 2 * ped_w - 2 * BUTT)
        bw_off = g.let("bw_off", ped_off)
        for side, sy in (("s", -1), ("n", 1)):
            g.box(f"basin_{side}_r", [bw_len, basin_t, basin_h], [0, sy * bw_off, z_pl + basin_h * 0.5])
            g.mat(f"basin_{side}", f"basin_{side}_r", "limestone")
            parts.append(f"basin_{side}")
        for side, sx in (("w", -1), ("e", 1)):
            g.box(f"basin_{side}_r", [basin_t, bw_len, basin_h], [sx * bw_off, 0, z_pl + basin_h * 0.5])
            g.mat(f"basin_{side}", f"basin_{side}_r", "limestone")
            parts.append(f"basin_{side}")

        # Recessed dark stone water-floor inside the hollow well basin!
        in_span = g.let("in_span", S - 2 * ped_w - 0.04)
        g.box("basin_floor_r", [in_span, in_span, 0.16], [0, 0, z_pl + 0.08])
        g.mat("basin_floor", "basin_floor_r", "slate")
        parts.append("basin_floor")

        # 4 heavy dark-timber corner posts atop stone pedestals (with chamfered stone post plinth blocks in Gen 3!)
        pl_blk_h = 0.08 if gen >= 3 else 0.0
        for ci, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            if gen >= 3:
                g.box(f"post_pl_{ci}_r", [0.33, 0.33, pl_blk_h], [sx * ped_off, sy * ped_off, z_post0 + pl_blk_h * 0.5])
                g.chamfer(f"post_pl_{ci}_c", f"post_pl_{ci}_r", width=0.014, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"post_pl_{ci}", f"post_pl_{ci}_c", "limestone")
                parts.append(f"post_pl_{ci}")
                p_z0 = z_post0 + pl_blk_h + BUTT
                p_h = post_h - pl_blk_h - BUTT
            else:
                p_z0 = z_post0
                p_h = post_h
            g.box(f"post_{ci}_r", [post_w, post_w, p_h], [sx * ped_off, sy * ped_off, p_z0 + p_h * 0.5])
            if gen >= 2:
                g.chamfer(f"post_{ci}_c", f"post_{ci}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"post_{ci}", f"post_{ci}_c", "timber")
            else:
                g.mat(f"post_{ci}", f"post_{ci}_r", "timber")
            parts.append(f"post_{ci}")

        # 4 eave wall-plate ring beams (clean butt-joints at corners!)
        bm_t = 0.24
        for side, sy in (("s", -1), ("n", 1)):
            g.box(f"beam_{side}_r", [2 * ped_off + bm_t, bm_t, beam_h], [0, sy * ped_off, z_beam0 + beam_h * 0.5])
            if gen >= 3:
                g.chamfer(f"beam_{side}_c", f"beam_{side}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"beam_{side}", f"beam_{side}_c", "timber")
            else:
                g.mat(f"beam_{side}", f"beam_{side}_r", "timber")
            parts.append(f"beam_{side}")
        for side, sx in (("w", -1), ("e", 1)):
            g.box(f"beam_{side}_r", [bm_t, 2 * ped_off - bm_t - 2 * BUTT, beam_h], [sx * ped_off, 0, z_beam0 + beam_h * 0.5])
            if gen >= 3:
                g.chamfer(f"beam_{side}_c", f"beam_{side}_r", width=0.010, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"beam_{side}", f"beam_{side}_c", "timber")
            else:
                g.mat(f"beam_{side}", f"beam_{side}_r", "timber")
            parts.append(f"beam_{side}")

        # 8 diagonal timber knee braces (2 per corner post, strictly between post face & beam underside -> 0 clips!)
        br_run = 0.58
        br_drop = 0.62
        br_w = 0.12
        br_th = 0.14
        z_bm_bot = z_beam0 - BUTT

        # X-aligned braces on South (-Y) and North (+Y) faces
        for side, sy in (("s", -1), ("n", 1)):
            cy = sy * ped_off
            for end, sx in (("w", -1), ("e", 1)):
                x_post_in = sx * (ped_off - post_w * 0.5 - BUTT)
                x_far = x_post_in - sx * br_run
                x_far2 = x_far + sx * br_th
                # Clean closed prism spanning from post face to eave beam underside
                if sx < 0:
                    vs = [
                        [x_post_in, cy - br_w * 0.5, z_bm_bot - br_drop],
                        [x_far2, cy - br_w * 0.5, z_bm_bot],
                        [x_far, cy - br_w * 0.5, z_bm_bot],
                        [x_post_in, cy - br_w * 0.5, z_bm_bot - br_drop - br_th],
                        [x_post_in, cy + br_w * 0.5, z_bm_bot - br_drop],
                        [x_far2, cy + br_w * 0.5, z_bm_bot],
                        [x_far, cy + br_w * 0.5, z_bm_bot],
                        [x_post_in, cy + br_w * 0.5, z_bm_bot - br_drop - br_th],
                    ]
                else:
                    vs = [
                        [x_far2, cy - br_w * 0.5, z_bm_bot],
                        [x_post_in, cy - br_w * 0.5, z_bm_bot - br_drop],
                        [x_post_in, cy - br_w * 0.5, z_bm_bot - br_drop - br_th],
                        [x_far, cy - br_w * 0.5, z_bm_bot],
                        [x_far2, cy + br_w * 0.5, z_bm_bot],
                        [x_post_in, cy + br_w * 0.5, z_bm_bot - br_drop],
                        [x_post_in, cy + br_w * 0.5, z_bm_bot - br_drop - br_th],
                        [x_far, cy + br_w * 0.5, z_bm_bot],
                    ]
                fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"brace_{side}_{end}"
                g.n(f"{nm}_r", "surface", vertices=vs, faces=fs)
                if gen >= 3:
                    g.chamfer(f"{nm}_c", f"{nm}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(nm, f"{nm}_c", "timber")
                else:
                    g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        # Y-aligned braces on West (-X) and East (+X) faces
        for side, sx in (("w", -1), ("e", 1)):
            cx = sx * ped_off
            for end, sy in (("s", -1), ("n", 1)):
                y_post_in = sy * (ped_off - post_w * 0.5 - BUTT)
                y_far = y_post_in - sy * br_run
                y_far2 = y_far + sy * br_th
                if sy < 0:
                    vs = [
                        [cx - br_w * 0.5, y_post_in, z_bm_bot - br_drop],
                        [cx - br_w * 0.5, y_far2, z_bm_bot],
                        [cx - br_w * 0.5, y_far, z_bm_bot],
                        [cx - br_w * 0.5, y_post_in, z_bm_bot - br_drop - br_th],
                        [cx + br_w * 0.5, y_post_in, z_bm_bot - br_drop],
                        [cx + br_w * 0.5, y_far2, z_bm_bot],
                        [cx + br_w * 0.5, y_far, z_bm_bot],
                        [cx + br_w * 0.5, y_post_in, z_bm_bot - br_drop - br_th],
                    ]
                else:
                    vs = [
                        [cx - br_w * 0.5, y_far2, z_bm_bot],
                        [cx - br_w * 0.5, y_post_in, z_bm_bot - br_drop],
                        [cx - br_w * 0.5, y_post_in, z_bm_bot - br_drop - br_th],
                        [cx - br_w * 0.5, y_far, z_bm_bot],
                        [cx + br_w * 0.5, y_far2, z_bm_bot],
                        [cx + br_w * 0.5, y_post_in, z_bm_bot - br_drop],
                        [cx + br_w * 0.5, y_post_in, z_bm_bot - br_drop - br_th],
                        [cx + br_w * 0.5, y_far, z_bm_bot],
                    ]
                fs = [[3, 2, 1, 0], [4, 5, 6, 7], [1, 5, 4, 0], [2, 6, 5, 1], [3, 7, 6, 2], [0, 4, 7, 3]]
                nm = f"brace_{side}_{end}"
                g.n(f"{nm}_r", "surface", vertices=vs, faces=fs)
                if gen >= 3:
                    g.chamfer(f"{nm}_c", f"{nm}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(nm, f"{nm}_c", "timber")
                else:
                    g.mat(nm, f"{nm}_r", "timber")
                parts.append(nm)

        if gen >= 2:
            # Chamfered stone coping stones capping the 4 basin walls (segmented overhanging moulded slabs in Gen 3!)
            z_cop = z_pl + basin_h + BUTT + 0.045
            if gen >= 3:
                for side, sy in (("s", -1), ("n", 1)):
                    for si, off_s in enumerate((-0.67, 0.0, 0.67)):
                        nm = f"cop_{side}_{si}"
                        g.box(f"{nm}_r", [0.655, basin_t + 0.11, 0.09], [off_s, sy * bw_off, z_cop])
                        g.chamfer(f"{nm}_c", f"{nm}_r", width=0.014, segments=2, profile=0.5, clampOverlap=1)
                        g.mat(nm, f"{nm}_c", "limestone")
                        parts.append(nm)
                for side, sx in (("w", -1), ("e", 1)):
                    for si, off_s in enumerate((-0.67, 0.0, 0.67)):
                        nm = f"cop_{side}_{si}"
                        g.box(f"{nm}_r", [basin_t + 0.11, 0.655, 0.09], [sx * bw_off, off_s, z_cop])
                        g.chamfer(f"{nm}_c", f"{nm}_r", width=0.014, segments=2, profile=0.5, clampOverlap=1)
                        g.mat(nm, f"{nm}_c", "limestone")
                        parts.append(nm)
            else:
                for side, sy in (("s", -1), ("n", 1)):
                    g.box(f"cop_{side}_r", [bw_len - 0.01, basin_t + 0.08, 0.09], [0, sy * bw_off, z_cop])
                    g.chamfer(f"cop_{side}_c", f"cop_{side}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(f"cop_{side}", f"cop_{side}_c", "limestone")
                    parts.append(f"cop_{side}")
                for side, sx in (("w", -1), ("e", 1)):
                    g.box(f"cop_{side}_r", [basin_t + 0.08, bw_len - 0.01, 0.09], [sx * bw_off, 0, z_cop])
                    g.chamfer(f"cop_{side}_c", f"cop_{side}_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
                    g.mat(f"cop_{side}", f"cop_{side}_c", "limestone")
                    parts.append(f"cop_{side}")

            # Forged iron bucket-hoist tie-rod spanning cleanly between South-West and South-East posts!
            g.n("tie_rod_c", "cylinder", radius=0.020, depth=S - ped_w - post_w - 2 * BUTT, sides=10, cap="quad")
            g.xf("tie_rod_x", "tie_rod_c", r=[0, math.pi * 0.5, 0], t=[0, -ped_off, z_post0 + 0.65])
            g.mat("tie_rod", "tie_rod_x", "iron")
            parts.append("tie_rod")

            # 0x8007 Ashlar stone masonry seam joints on basin walls
            for side, sy in (("s", -1), ("n", 1)):
                g.courses(f"b_crs_{side}", at=[0, sy * (bw_off + basin_t * 0.5 + 0.015), z_pl + basin_h * 0.5], r=[90, 0, 0], size=[bw_len - 0.18, basin_h - 0.16], course=0.28, block=0.52)
                g.seam(f"basin_{side}_det", f"basin_{side}", f"b_crs_{side}", width=0.009, depth=0.004, reach=0.25)
                parts[parts.index(f"basin_{side}")] = f"basin_{side}_det"
            for side, sx in (("w", -1), ("e", 1)):
                for idx, zz in enumerate((z_pl + 0.30, z_pl + 0.60)):
                    g.guide(f"b_g_{side}_{idx}", [sx * (bw_off + basin_t * 0.5 + 0.015), -0.85, zz], [sx * (bw_off + basin_t * 0.5 + 0.015), 0.85, zz])
                    prev = f"basin_{side}" if idx == 0 else f"basin_{side}_d{idx-1}"
                    g.seam(f"basin_{side}_d{idx}", prev, f"b_g_{side}_{idx}", width=0.009, depth=0.004, reach=0.25)
                parts[parts.index(f"basin_{side}")] = f"basin_{side}_d1"

    # 2. Pitched Gable Shingle Roof Canopy + Timber Gable Pediments + Ridge Cap (matches sky_view.png!)
    eave_oh = 0.42 if gen == 0 else 0.56
    rhw = g.let("rhw", S2 + eave_oh)
    roof_fascia_h = 0.10
    roof_h = 1.24

    g.box("roof_fascia_r", [2 * rhw, 2 * rhw, roof_fascia_h], [0, 0, z_roof0 + roof_fascia_h * 0.5])
    g.mat("roof_fascia", "roof_fascia_r", "timber" if gen >= 1 else "slate")
    parts.append("roof_fascia")

    z_gab0 = z_roof0 + roof_fascia_h + BUTT
    rt = 0.16
    # Two clean sloped gable roof slabs (west -X and east +X slopes)
    for nm_s, sign_x in (("roof_w", -1.0), ("roof_e", 1.0)):
        xr = sign_x * BUTT
        xe = sign_x * rhw
        zr = z_gab0 + roof_h + rt
        ze = z_gab0 + rt
        y0, y1 = -rhw, rhw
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
        g.n(f"{nm_s}_r", "surface", vertices=vs, faces=fs)
        g.mat(nm_s, f"{nm_s}_r", "slate")
        parts.append(nm_s)

    # Ridge cap beam along Y
    g.box("roof_ridge_r", [0.14, 2 * rhw, 0.09], [0, 0, z_gab0 + roof_h + rt + BUTT + 0.045])
    g.mat("roof_ridge", "roof_ridge_r", "slate")
    parts.append("roof_ridge")

    if gen >= 1:
        # Timber gable king-post truss triangles at front (-Y) and rear (+Y)
        gt = 0.14
        gh_in = roof_h - 0.04
        gw_in = S2 - 0.04
        for side, sy in (("f", -1.0), ("r", 1.0)):
            yc = sy * ped_off
            y0g, y1g = yc - gt * 0.5, yc + gt * 0.5
            gvs = [
                [-gw_in, y0g, z_gab0], [gw_in, y0g, z_gab0], [0, y0g, z_gab0 + gh_in],
                [-gw_in, y1g, z_gab0], [gw_in, y1g, z_gab0], [0, y1g, z_gab0 + gh_in],
            ]
            gfs = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
            g.n(f"gable_{side}_r", "surface", vertices=gvs, faces=gfs)
            g.mat(f"gable_{side}", f"gable_{side}_r", "timber")
            parts.append(f"gable_{side}")

    if gen >= 2:
        # Carved vertical granite fountain pillar + iron spout inside the trough (matches sky_view.png!)
        fp_y = bw_off - basin_t * 0.5 - 0.28
        g.box("fount_post_r", [0.34, 0.34, 1.38], [0, fp_y, z_pl + 0.16 + BUTT + 0.69])
        g.chamfer("fount_post_c", "fount_post_r", width=0.015, segments=2, profile=0.5, clampOverlap=1)
        g.mat("fount_post", "fount_post_c", "limestone")
        g.n("fount_spout_c", "cylinder", radius=0.022, depth=0.28, sides=10, cap="quad")
        g.xf("fount_spout_x", "fount_spout_c", r=[math.pi * 0.5, 0, 0], t=[0, fp_y - 0.17 - BUTT - 0.14, z_pl + 1.18])
        g.mat("fount_spout", "fount_spout_x", "bronze")
        parts.extend(["fount_post", "fount_spout"])

    if gen >= 3:
        # GEN 3: Carved stone fountain cap + iron scroll brace under bronze spout + turned Chaikin SDS oak water bucket
        #        + bucket-chain windlass drum + ridge crest finials + rafter tails + 0x8007 coursed wood-shingle roof!
        fp_y = bw_off - basin_t * 0.5 - 0.28
        g.box("fount_cap_r", [0.42, 0.42, 0.08], [0, fp_y, z_pl + 0.16 + 1.38 + 2 * BUTT + 0.04])
        g.chamfer("fount_cap_c", "fount_cap_r", width=0.012, segments=2, profile=0.5, clampOverlap=1)
        g.mat("fount_cap", "fount_cap_c", "limestone")
        parts.append("fount_cap")

        # Forged iron scroll brace cleanly under the bronze fountain spout (zero self-intersection)
        y_fp_front = fp_y - 0.17 - BUTT
        z_sp_bot = z_pl + 1.18 - 0.022 - BUTT
        scroll_pt = [
            0.0,
            y_fp_front - 0.009 - 0.21 * T - 0.032 * sin(2.0 * PI * T),
            z_sp_bot - 0.24 + (0.24 - 0.004) * T + 0.028 * sin(2.0 * PI * T),
        ]
        g.tube("spout_scroll_t", scroll_pt, segments=24, radius=0.009, sides=8, cap="quad")
        g.mat("spout_scroll", "spout_scroll_t", "iron")
        parts.append("spout_scroll")

        # Turned Chaikin SDS (limit=1) wooden water bucket with 3 forged iron hoops resting cleanly on South trough rim
        z_cop_top = z_pl + basin_h + BUTT + 0.09
        bx, by, bz = 0.48, -bw_off, z_cop_top + BUTT
        b_h = 0.26
        r0, r1, wt = 0.105, 0.138, 0.018
        b_prof = [
            [0.0, 0.0], [r0, 0.0], [r0 + (r1 - r0) * 0.08, 0.02],
            [r1, b_h - 0.012], [r1, b_h],
            [r1 - wt, b_h], [r1 - wt, b_h - 0.012],
            [r0 - wt + 0.008, 0.032], [0.0, 0.032],
        ]
        g.n("bucket_cage", "revolve", profile=b_prof, sides=16)
        g.subdivide("bucket_sds", "bucket_cage", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1)
        g.xf("bucket_xf", "bucket_sds", t=[bx, by, bz])
        g.mat("bucket_wood", "bucket_xf", "oak")
        parts.append("bucket_wood")
        for hi, hz in enumerate((0.045, 0.135, 0.225)):
            t_h = hz / b_h
            hr = r0 + (r1 - r0) * t_h + BUTT
            g.annulus(f"bhoop_{hi}_r", [[hr, hz - 0.009], [hr + 0.007, hz - 0.009], [hr + 0.007, hz + 0.009], [hr, hz + 0.009]], sides=20)
            g.xf(f"bhoop_{hi}_x", f"bhoop_{hi}_r", t=[bx, by, bz])
            g.mat(f"bhoop_{hi}", f"bhoop_{hi}_x", "iron")
            parts.append(f"bhoop_{hi}")

        # 0x8007 Coursed wood-shingle relief across both gable roof slopes
        ang_rad = math.atan2(roof_h, 2.01)
        slope_l = math.hypot(2.01, roof_h)
        for nm_s, sign_x in (("roof_w", -1.0), ("roof_e", 1.0)):
            cx_s = sign_x * (rhw * 0.5)
            cz_s = z_gab0 + roof_h * 0.5 + rt + 0.012
            g.courses(f"{nm_s}_crs", at=[cx_s, 0.0, cz_s], r=[0, sign_x * ang_rad, 0], size=[slope_l - 0.24, 2 * 1.90], course=0.22, block=0.34)
            g.seam(f"{nm_s}_det", nm_s, f"{nm_s}_crs", width=0.008, depth=0.004, reach=0.25)
            parts[parts.index(nm_s)] = f"{nm_s}_det"

        # Windlass roller drum seated cleanly around center of tie_rod
        g.n("windlass_c", "cylinder", radius=0.075, depth=0.64, sides=12, cap="quad")
        g.xf("windlass_x", "windlass_c", r=[0, math.pi * 0.5, 0], t=[0, -ped_off, z_post0 + 0.65 + 0.095 + BUTT])
        g.mat("windlass", "windlass_x", "timber")
        parts.append("windlass")

        # Exposed ridge crest finials at front (-Y) and rear (+Y) gable peaks
        z_fin = z_gab0 + roof_h + rt + 0.09 + 2 * BUTT
        for end, sy in (("f", -1.0), ("r", 1.0)):
            g.box(f"ridge_fin_{end}_r", [0.06, 0.06, 0.26], [0, sy * (rhw - 0.10), z_fin + 0.13])
            g.mat(f"ridge_fin_{end}", f"ridge_fin_{end}_r", "timber")
            parts.append(f"ridge_fin_{end}")

        # Exposed chamfered eave rafter tails along West (-X) and East (+X) under fascia
        for ri, ry in enumerate((-1.15, -0.40, 0.40, 1.15)):
            for side, sx in (("w", -1.0), ("e", 1.0)):
                g.box(f"raf_{side}_{ri}_r", [eave_oh - 0.12, 0.08, 0.09], [sx * (S2 + (eave_oh - 0.12) * 0.5 + BUTT), ry, z_roof0 - 0.045 - BUTT])
                g.chamfer(f"raf_{side}_{ri}_c", f"raf_{side}_{ri}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
                g.mat(f"raf_{side}_{ri}", f"raf_{side}_{ri}_c", "timber")
                parts.append(f"raf_{side}_{ri}")

        # --- V6 PHYSICAL MASONRY, STONEWORK & WOODWORK CRAFT ---
        # 1. Chamfered corner dressed stone quoins on outer faces of all 4 corner pedestals
        for ci, (sx, sy) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            for qi in range(2):
                qz = z_pl + 0.17 + qi * 0.33
                q_ly = 0.24 if qi == 0 else 0.32
                q_lx = 0.32 if qi == 0 else 0.24
                nm_y = f"wh_qy_{ci}_{qi}"
                g.box(f"{nm_y}_r", [q_lx, 0.036, 0.24], [sx * (S2 - q_lx * 0.5 - 0.02), sy * (S2 + BUTT + 0.018), qz])
                g.chamfer(f"{nm_y}_c", f"{nm_y}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm_y, f"{nm_y}_c", "limestone")
                nm_x = f"wh_qx_{ci}_{qi}"
                g.box(f"{nm_x}_r", [0.036, q_ly, 0.24], [sx * (S2 + BUTT + 0.018), sy * (S2 - q_ly * 0.5 - 0.02), qz])
                g.chamfer(f"{nm_x}_c", f"{nm_x}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm_x, f"{nm_x}_c", "limestone")
                parts.extend([nm_y, nm_x])

        # 2. Pegged oak tenon dowel pins on both faces of all 8 diagonal knee braces
        pin_r, pin_d = 0.014, 0.012
        for side, sy in (("s", -1), ("n", 1)):
            cy = sy * ped_off
            for end, sx in (("w", -1), ("e", 1)):
                x_p0 = sx * (ped_off - post_w * 0.5 - 0.12)
                z_p0 = z_beam0 - BUTT - 0.54
                x_p1 = sx * (ped_off - post_w * 0.5 - 0.44)
                z_p1 = z_beam0 - BUTT - 0.12
                for pi, (px_p, pz_p) in enumerate(((x_p0, z_p0), (x_p1, z_p1))):
                    for fside, fsy in (("o", -1), ("i", 1)):
                        nm = f"peg_{side}_{end}_{pi}_{fside}"
                        g.n(f"{nm}_c", "cylinder", radius=pin_r, depth=pin_d, sides=8, cap="quad")
                        g.xf(f"{nm}_x", f"{nm}_c", r=[math.pi * 0.5, 0, 0], t=[px_p, cy + fsy * (0.06 + BUTT + pin_d * 0.5), pz_p])
                        g.mat(nm, f"{nm}_x", "oak")
                        parts.append(nm)
        for side, sx in (("w", -1), ("e", 1)):
            cx = sx * ped_off
            for end, sy in (("s", -1), ("n", 1)):
                y_p0 = sy * (ped_off - post_w * 0.5 - 0.12)
                z_p0 = z_beam0 - BUTT - 0.54
                y_p1 = sy * (ped_off - post_w * 0.5 - 0.44)
                z_p1 = z_beam0 - BUTT - 0.12
                for pi, (py_p, pz_p) in enumerate(((y_p0, z_p0), (y_p1, z_p1))):
                    for fside, fsx in (("o", -1), ("i", 1)):
                        nm = f"peg_{side}_{end}_{pi}_{fside}"
                        g.n(f"{nm}_c", "cylinder", radius=pin_r, depth=pin_d, sides=8, cap="quad")
                        g.xf(f"{nm}_x", f"{nm}_c", r=[0, math.pi * 0.5, 0], t=[cx + fsx * (0.06 + BUTT + pin_d * 0.5), py_p, pz_p])
                        g.mat(nm, f"{nm}_x", "oak")
                        parts.append(nm)

        # 3. Chamfered gable bargeboards framing both front (-Y) and rear (+Y) roof verges (strictly outside roof_fascia!)
        t_bb, h_bb = 0.036, 0.11
        for end, sy in (("f", -1.0), ("r", 1.0)):
            y_in = sy * (rhw + BUTT)
            y_out = sy * (rhw + BUTT + t_bb)
            ya, yb = (y_out, y_in) if sy < 0 else (y_in, y_out)
            for side, sx in (("w", -1.0), ("e", 1.0)):
                x0 = sx * 0.02
                x1 = sx * (rhw - 0.02)
                z0_t = z_gab0 + roof_h * (1.0 - 0.02 / rhw) - BUTT
                z1_t = z_gab0 + roof_h * (0.02 / rhw) - BUTT
                if sx > 0:
                    bvs = [
                        [x0, ya, z0_t], [x1, ya, z1_t], [x1, yb, z1_t], [x0, yb, z0_t],
                        [x0, ya, z0_t - h_bb], [x1, ya, z1_t - h_bb], [x1, yb, z1_t - h_bb], [x0, yb, z0_t - h_bb],
                    ]
                else:
                    bvs = [
                        [x1, ya, z1_t], [x0, ya, z0_t], [x0, yb, z0_t], [x1, yb, z1_t],
                        [x1, ya, z1_t - h_bb], [x0, ya, z0_t - h_bb], [x0, yb, z0_t - h_bb], [x1, yb, z1_t - h_bb],
                    ]
                bfs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
                nm = f"wh_barge_{end}_{side}"
                g.n(f"{nm}_r", "surface", vertices=bvs, faces=bfs)
                g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
                g.mat(nm, f"{nm}_c", "timber")
                parts.append(nm)

        # 4. Exposed chamfered collar tie & king-post on both front (-Y) and rear (+Y) gables
        for end, sy in (("f", -1.0), ("r", 1.0)):
            y_tr = sy * (ped_off + 0.07 + BUTT + 0.045)
            z_ct = z_gab0 + 0.42
            g.box(f"wh_ctie_{end}_r", [1.34, 0.09, 0.11], [0.0, y_tr, z_ct])
            g.chamfer(f"wh_ctie_{end}_c", f"wh_ctie_{end}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"wh_ctie_{end}", f"wh_ctie_{end}_c", "timber")
            kp_h = 0.56
            g.box(f"wh_kpost_{end}_r", [0.11, 0.09, kp_h], [0.0, y_tr, z_ct + 0.055 + BUTT + kp_h * 0.5])
            g.chamfer(f"wh_kpost_{end}_c", f"wh_kpost_{end}_r", width=0.008, segments=2, profile=0.5, clampOverlap=1)
            g.mat(f"wh_kpost_{end}", f"wh_kpost_{end}_c", "timber")
            parts.extend([f"wh_ctie_{end}", f"wh_kpost_{end}"])

        # 5. Overlapping stepped wood-shingle ridge cap tiles along ridge (between finials)
        z_rcap = z_gab0 + roof_h + rt + BUTT + 0.09 + BUTT + 0.020
        for ti in range(10):
            ty = -1.62 + ti * 0.36
            nm = f"wh_rcap_{ti}"
            g.box(f"{nm}_r", [0.19, 0.32, 0.040], [0.0, ty, z_rcap])
            g.chamfer(f"{nm}_c", f"{nm}_r", width=0.006, segments=2, profile=0.5, clampOverlap=1)
            g.mat(nm, f"{nm}_c", "timber")
            parts.append(nm)

    g.join("wellhouse", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -S2, 0], [0, -1, 0], "facade"),
    }
    kit.module("village-wellhouse", controls, g, "wellhouse", ports)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen", type=int, default=3, choices=[0, 1, 2, 3])
    args = ap.parse_args()
    out_dir = OUT_ROOT / f"gen{args.gen}"
    kit = Kit(out_dir, "recipes/village/wellhouse", "village-wellhouse")
    build_wellhouse(kit, args.gen)
    kit.close()
    print(f"Built village-wellhouse Gen {args.gen} -> {out_dir}")


if __name__ == "__main__":
    main()

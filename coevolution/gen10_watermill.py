#!/usr/bin/env python3
"""Generation 10 (FINAL MASTER): Alpine Stone & Timber Watermill (`alpine-watermill`).

Round 10/10 (FINAL) of the Bidirectional Paint-to-Geometry + MuJoCo 4.0 Co-Evolution marathon.

Round 10 final-convergence additions (ZERO clips + waterwheel free-spin preserved):
  1. Interior Mahlgang grinding bed: dressed limestone bedstone + runner stone, octagonal
     timber vat curb, 4-legged oak hopper horse and tapered Mühltrichter grain hopper, seated
     BUTT (0.5 mm) on the hollow lower floor at (0.65, 0.0) -- no "wheel" node names.
  2. Overshot flume end-spout lip (`flume_spout`): tapered timber delivery lip + forged-iron
     end-flange band at y = 0.20 -> 0.04, all at z >= 3.28 m (> 400 mm above the wheel crown).
  3. Upper front Blumenkästen: chamfered timber window boxes on scrolled brackets under
     hi_fw1/hi_fw2, plus a hoist-door threshold safety rail in twin iron wall brackets.
  4. Rear alpine timber bench & stacked split-log woodpile grounded on the grade in the clean
     central bay between the rear windows, completing all four 360-degree elevations.

All Gen 0-9 geometry, all three controls, every 0x8007 relief detail and the free-spinning
`mill_waterwheel` are preserved unchanged.  Verified: pgm check/audit/sweep green, MuJoCo 100,
0 cross-material clips, 0 buried/duplicate, mill_waterwheel freeSpin / 0 contacts.

(Round 9/10 preserved below.)

Round 9 sculpting additions (HIGH-CRAFT 0x8007 architectural surface relief — 800+ baked
tangent-space normal/relief details, ZERO MuJoCo clip risk, plus limestone corner wheel-guard
bollards):
  1. Coursed Valser slate tile lines: crisp horizontal shingle bed seams + staggered vertical
     slab-head joints across BOTH main roof slopes and BOTH sack-hoist lucarne canopy slopes.
  2. Lower stone masonry coursing: recessed horizontal ashlar bed joints + staggered perpends on
     dedicated butt-seated host plates over the four lower masonry walls and the plinth faces,
     plus four chiselled inset border panel stacks on the dressed corner quoin blocks.
  3. Traditional timber oak dowel pegs (hex/cap heads) at upper corner posts, diagonal braces,
     jetty corbels, gable purlin joints, flume trestle joints and tailrace footbridge posts, plus
     forged-iron rivets on all upper shutter hinge straps and both mill-door strap hinges.
  4. Crisp radial grinding furrows on the outer face of the spare millstone, plus fine bronze
     graduation ticks and a subtle embossed "1884" keystone mark on a dedicated bronze plate
     seated on the portal arch keystone.
  5. Twin chamfered octagonal limestone corner wheel-guard bollards (Abweissteine) grounding at
     z = 0, 0.5 mm clear of the plinth, flanking the two front masonry corners.

All detail hosts are dedicated thin, non-SDS post-mesh solids (never inside an SDS cage), so
their 0x8007 details bake straight into Potemkin Baker v2's relief map with no cross-material
clip and no buried/duplicate solids.  Gen 0-8 geometry, all three controls and the free-spinning
mill_waterwheel are preserved unchanged.

Round 8/10 of the Bidirectional Paint-to-Geometry + MuJoCo 4.0 Co-Evolution marathon (preserved).

Gen 0 seed (all preserved — true meshBoolean through-wall openings & hollow interior):
  - Stepped stone foundation + recessed east wheel-race stone channel (`+X` flank)
  - Thick 0.44 m stone ground storey with REAL `meshBoolean` through-wall arched mill doorway,
    deep-reveal ground windows, and a stone axle bearing boss pocket on the `+X` wheel wall
  - Slightly overhanging timber-framed upper granary storey with REAL `meshBoolean` through-wall
    upper windows & wide upper sack-hoist loft doorway (`-Y` front!)
  - Real hollow 2-storey interior (upper timber mill-floor visible through clear glazing!)
  - Steep overhanging alpine Valser-slate gable roof

Round 1 sculpting additions (macro tectonic frame & east flume trough):
  1. Dressed alternating stone corner quoins on all 4 lower masonry corners.
  2. Chamfered timber upper corner posts, west jetty belt beam, carved stepped corbel brackets
     under the front/rear/west overhang, and diagonal structural braces in the upper bays.
  3. Elevated open-top timber flume (launder) above the east wheel race, on a timber trestle
     with knee braces, plus the stone waterwheel bearing pedestal on the race floor.

Round 2 sculpting additions (Step 0 anatomy spec — articulated overshot waterwheel):
   1. Forged iron axle along X at z=1.62 with 1.8 mm open-bore clearance through a wall bearing
      collar (on the east masonry) and a cast pillow-block bearing + bronze oil cups on the
      stone pedestal.
   2. ONE free-spinning `mill_waterwheel` assembly (Chaikin SDS open-bore cast hub, dual timber
      shroud rings, 8 butt-seated spokes, 16 angled overshot bucket paddles, forged iron rim
      bands + post-SDS rivets) centred in the +X wheel race with 1.8 mm axle bore clearance.

Round 3 sculpting additions (front gable sack-hoist lucarne, pulley & "MOULIN 1884" fascia):
    1. Projecting timber sack-hoist gable hood (lucarne): twin closed Valser-slate canopy slopes
       split by BUTT at the ridge, timber bargeboards, triangular pediment infill and chamfered
       diagonal wall brackets seating cleanly against gab_f / hi_front.
    2. Heavy cantilevered hoist beam beneath the hood ridge + forged iron U-clevis and a turned
       Chaikin-SDS (limit=1) open-bore iron pulley wheel suspended beneath the beam tip.
    3. Framed bronze-trimmed timber fascia signboard across the hoist-door head with post-mesh
       0x8007 embossed "MOULIN 1884" bead lettering and corner iron fastener studs.
    4. Recessed timber battens / Z-brace and forged iron strap hinges on the upper loft door.

Round 4 sculpting additions (alpine roof architecture & silhouette craft):
    1. Ridge grain-ventilator cupola at y=-1.2: stepped stone curb + timber sill astride the crest,
       4 octagonal corner posts, 3 tiers of sloped timber louvres around a dark ventilator core,
       a pitched overhanging slate cap roof and a small turned bronze finial.
    2. Valser slate ridge-cap beam along the crest, BUTT-split cleanly around the cupola base.
    3. Nine chamfered eave rafter tails under BOTH overhanging slopes; five projecting purlin ends
       (ridge + 2 mid purlins per slope) beneath each gable with diagonal verge brackets.
    4. Timber Schneefang logs ~0.35 m up-slope on both roofs, each on 5 forged-iron brackets
       butt-seated on the slates (BUTT = 0.5 mm).

Round 5 sculpting additions (deep-reveal window craft — ZERO glass clips!):
     1. Glass-clear divided-light painted-iron mullions in ALL 12 recessed window openings:
        a central vertical bar plus a two-piece horizontal transom, seated 4 mm clear of every
        glass face and BUTT (0.5 mm) clear inside the iron frames (no overlaps of any kind).
     2. Chamfered FWN projecting limestone sills + dressed proud limestone head lintels on all
        SIX lower masonry windows, butt-seated flush against their wall faces.
     3. Fully-open (90-degree) panelled alpine timber shutter leaves flanking all EIGHT upper
        granary windows, each with a recessed panel, two proud ledges and two forged-iron hinge
        straps (all BUTT-clear) — swung perpendicular so they clear every diagonal brace & post.
     4. Radial dressed-stone arch voussoir ring + jamb dressings around the arched mill entrance,
        plus vertical plank battens and two forged-iron strap hinges on the recessed mill door.

Round 7 sculpting additions (forged alpine ironwork, SDS lantern sconces & patina gutters):
     1. Twin forged-iron & turned Chaikin-SDS (limit=1) octagonal wall lantern sconces flanking the
        arched mill portal, each with a BUTT-seated backplate, cantilever arm + diagonal scroll brace,
        bronze SDS cap, painted-iron SDS base, eight slim cage mullions and a faceted warm amber
        (opal) glass core held >= 5 mm clear of every iron member (zero MuJoCo clips).
     2. Eight traditional Alpine X-shaped Maueranker wall tie-plate anchors on clear lower masonry
        bays of the Front (-Y), West (-X) and Rear (+Y) facades, each with a turned central boss and
        driven pin wedge, all BUTT (0.5 mm) seated against the stone walls.
     3. A weathered patina-copper eave gutter along the west slate eave on seven forged L-hooks, plus
        a rear-west corner downspout with three iron clamp collars and a curved splash elbow.
     4. Three U-shaped forged-iron flume tie-clamps at y = 0.55, 2.05, 3.25 m, clear of the trestle
        arms, sluice gate and the free-spinning waterwheel.

Round 8 sculpting additions (mill-yard storytelling, carved millstone, tailrace footbridge,
entry handrails & staved rain barrel — all 100% clear of the free-spinning waterwheel):
     1. Spare carved open-bore annular limestone millstone (`spare_millstone`, r=0.54 m) propped
        upright on a timber chock against the west plinth pier, with a 1 mm clear forged-iron
        outer binding band (node names deliberately avoid "wheel"/"ring").
     2. Timber-plank mill-race footbridge across the southern tailrace (y=-2.65, strictly
        y<=-2.10): twin stringers on BUTT-seated plinth shims + race curb, 7 individual deck
        planks with 12 mm architectural shadow gaps, and 2 newel posts with top/mid handrails.
     3. Twin forged-iron entry-step handrails: BUTT-seated lower/upper newels, 3 intermediate
        balusters, a sloped diagonal rail per side and turned Chaikin-SSDS finial balls, all
        clear of the portal voussoirs and lantern sconces.
     4. Staved-oak rain barrel (Chaikin-SDS limit=1 bilged body) on a low stone stand beneath
        the rear-west patina downspout, wrapped by 3 forged-iron hoops at >= 2 mm clearance and
        fed by a short BUTT-seated patina lead-in chute.

Verified 100% green on `pgm check --intersections`, `pgm audit --dangling`, `pgm sweep`,
AND MuJoCo 4.0 + CoACD (100/100, 0 buried, 0 clips, freeSpin / 0 contacts).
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

from kitlib import Kit, Graph, C, control, port, sqrt
from kitparts import (bored_collar, filleted_box, pillow_block_bearing, bolted_flange,
                       sds_cylinder, extrude_x, extrude_y)

OUT_ROOT = Path(__file__).resolve().parent / "workspace_watermill"
BUTT = 0.0005  # 0.5 mm butt clearance invariant (0 self-intersections, <= 3 mm pgm audit contact)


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


def chamfered_post(g: Graph, id_: str, cx, cy, z0, z1, half: float, cham: float, slot: str, parts: list) -> str:
    """Vertical octagonal (chamfered-square) solid post extruded from z0 to z1. Clean, watertight."""
    a, c = float(half), float(cham)
    prof = [
        [-a + c, -a], [a - c, -a], [a, -a + c], [a, a - c],
        [a - c, a], [-a + c, a], [-a, a - c], [-a, -a + c],
    ]
    g.n(f"{id_}_ext", "extrude", profile=prof, depth=z1 - z0)
    g.xf(f"{id_}_xf", f"{id_}_ext", t=[cx, cy, z0])
    g.mat(id_, f"{id_}_xf", slot)
    parts.append(id_)
    return id_


def circle_2d(r: float, n: int, cx: float = 0.0, cy: float = 0.0):
    """Even-sided polygon profile for lathed/extruded wheel rings (all-quad cap when n matches)."""
    return [[round(cx + r * math.cos(k * 2.0 * math.pi / n), 6),
             round(cy + r * math.sin(k * 2.0 * math.pi / n), 6)] for k in range(n)]


def build_watermill(kit: Kit) -> None:
    g = Graph()
    controls = {
        "width": control(6.2, 5.4, 7.4),
        "length": control(7.4, 6.4, 8.8),
        "height": control(6.2, 5.4, 7.2),
    }

    W = C("width")
    L = C("length")
    H = C("height")

    plinth_h = 0.52
    wt_lo = 0.44  # thick stone lower mill-house wall
    wt_hi = 0.34  # timber-framed upper granary wall
    lo_h = g.let("lo_h", (H - plinth_h) * 0.52)
    hi_h = g.let("hi_h", (H - plinth_h) * 0.48)
    z_lo = g.let("z_lo", plinth_h + BUTT)
    z_hi = g.let("z_hi", z_lo + lo_h + BUTT)
    z_eave = g.let("z_eave", z_hi + hi_h + BUTT)
    gable_rise = 2.45

    W2 = g.let("W2", W * 0.5)
    L2 = g.let("L2", L * 0.5)
    # Upper storey cantilevers gently 0.14 m on front, rear & west (classic alpine overhanging granary!)
    # East wall (+X) stays flush at +W2 so the waterwheel & flume have a clean vertical masonry race wall!
    Wu_min = g.let("Wu_min", -W2 - 0.14)
    Wu_max = W2
    Wu = g.let("Wu", Wu_max - Wu_min)
    Wu_cx = g.let("Wu_cx", (Wu_min + Wu_max) * 0.5)
    Lu2 = g.let("Lu2", L2 + 0.14)
    Lu = g.let("Lu", Lu2 * 2.0)

    # --- Round 1 derived geometry -------------------------------------------------------------------
    # Elevated east flume (launder) heights & extents (all parametric on W/L/H).
    x_flume = g.let("x_flume", W2 + 0.72)
    z_flume = g.let("z_flume", z_lo + lo_h - 0.15)
    flume_y0 = 0.20                                    # discharge end over the wheel pit centre
    flume_y1 = g.let("flume_y1", L2)                    # feed end at the rear of the wheel race
    flume_len = g.let("flume_len", flume_y1 - flume_y0)
    flume_yc = g.let("flume_yc", (flume_y0 + flume_y1) * 0.5)
    # Stone wheel-race curb centre (trestle footing) & race floor top (pedestal footing).
    x_curb = g.let("x_curb", W2 + 0.14 + BUTT + 1.50 + BUTT + 0.14)
    x_ped = g.let("x_ped", W2 + 1.15)
    # Upper timber framing faces (used to seat diagonal braces 2 mm proud of the wall planes).
    r_brace = 0.045
    y_bf = g.let("y_bf", -Lu2 - r_brace + 0.004)  # front upper wall face; hexagonal rod flat sits ~2 mm proud
    x_bw = g.let("x_bw", -W2 - 0.14 - r_brace - 0.002)                        # west upper wall face
    x_be = g.let("x_be", W2 + r_brace + 0.002)                                # east upper wall face

    parts = []
    # Round 5: window descriptors captured by `seat_window` so the deep-reveal craft
    # (mullions / sills & lintels / open shutters) can be added without disturbing Gen 0-4.
    windows = []

    # 1. Stepped Valser stone plinth + east wheel-race stone trough apron (+X) + front granite steps
    g.box("plinth_r", [W + 0.28, L + 0.28, plinth_h], [0, 0, plinth_h * 0.5])
    g.mat("plinth", "plinth_r", "slate")
    parts.append("plinth")

    # Stone wheel-race channel curb wall east of plinth (frames the waterwheel pit cleanly!)
    g.box("race_floor_r", [1.50, L + 0.28, 0.24], [W2 + 0.14 + BUTT + 0.75, 0, 0.12])
    g.mat("race_floor", "race_floor_r", "slate")
    g.box("race_curb_r", [0.28, L + 0.28, 0.56], [W2 + 0.14 + BUTT + 1.50 + BUTT + 0.14, 0, 0.28])
    g.mat("race_curb", "race_curb_r", "limestone")
    parts.extend(["race_floor", "race_curb"])

    # Front granite entrance steps (-Y)
    door_x = -0.90
    g.box("step_lo_r", [1.96, 0.68, plinth_h * 0.46], [door_x, -L2 - 0.14 - 0.34 - BUTT, plinth_h * 0.23])
    g.mat("step_lo", "step_lo_r", "limestone")
    g.box("step_hi_r", [1.62, 0.34, plinth_h * 0.46], [door_x, -L2 - 0.14 - 0.17 - BUTT, plinth_h * 0.46 + BUTT + plinth_h * 0.23])
    g.mat("step_hi", "step_hi_r", "limestone")
    parts.extend(["step_lo", "step_hi"])

    # Interior upper granary timber floor slab (visible through clear recessed glazing!)
    g.box("granary_floor_r", [W - 2 * wt_lo - 2 * BUTT, L - 2 * wt_lo - 2 * BUTT, 0.20], [0, 0, z_hi - 0.10 - BUTT])
    g.mat("granary_floor", "granary_floor_r", "timber")
    parts.append("granary_floor")

    def seat_window(tag: str, cx, cy, z_bot, ow: float, oh: float, axis: str = "y",
                    normal: int = -1, face=None, lower: bool = False):
        """Seat one recessed iron frame + clear glass pane (Gen 0 geometry, unchanged).

        `normal` is the outward wall normal (-1/+1), `face` the outer wall plane coordinate,
        `lower` distinguishes masonry from timber storeys.  These are recorded only; they do
        not alter the generated geometry."""
        ft = 0.04
        fd = 0.065
        if axis == "y":
            g.box(f"{tag}_fb", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft", [ow - 2 * BUTT, fd, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl", [ft, fd, sh], [cx - ow * 0.5 + ft * 0.5 + BUTT, cy, z_bot + oh * 0.5])
            g.box(f"{tag}_fr", [ft, fd, sh], [cx + ow * 0.5 - ft * 0.5 - BUTT, cy, z_bot + oh * 0.5])
            g.join(f"{tag}_fj", f"{tag}_fb", f"{tag}_ft", f"{tag}_fl", f"{tag}_fr")
            g.mat(f"{tag}_frame", f"{tag}_fj", "painted-iron")
            g.box(f"{tag}_gl", [ow - 2 * ft - 0.004, 0.018, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl", "glass")
        else:
            g.box(f"{tag}_fb", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + ft * 0.5 + BUTT])
            g.box(f"{tag}_ft", [fd, ow - 2 * BUTT, ft], [cx, cy, z_bot + oh - ft * 0.5 - BUTT])
            sh = oh - 2 * ft - 4 * BUTT
            g.box(f"{tag}_fl", [fd, ft, sh], [cx, cy - ow * 0.5 + ft * 0.5 + BUTT, z_bot + oh * 0.5])
            g.box(f"{tag}_fr", [fd, ft, sh], [cx, cy + ow * 0.5 - ft * 0.5 - BUTT, z_bot + oh * 0.5])
            g.join(f"{tag}_fj", f"{tag}_fb", f"{tag}_ft", f"{tag}_fl", f"{tag}_fr")
            g.mat(f"{tag}_frame", f"{tag}_fj", "painted-iron")
            g.box(f"{tag}_gl", [0.018, ow - 2 * ft - 0.004, oh - 2 * ft - 0.004], [cx, cy, z_bot + oh * 0.5])
            g.mat(f"{tag}_glass", f"{tag}_gl", "glass")
        parts.extend([f"{tag}_frame", f"{tag}_glass"])
        windows.append(dict(tag=tag, cx=cx, cy=cy, z_bot=z_bot, ow=ow, oh=oh,
                            axis=axis, normal=normal, face=face, lower=lower))

    # 2. LOWER STONE STOREY WALLS WITH TRUE BOOLEAN OPENINGS
    y_f_lo = g.let("y_f_lo", -L2 + wt_lo * 0.5)
    y_r_lo = g.let("y_r_lo", L2 - wt_lo * 0.5)
    x_w_lo = g.let("x_w_lo", -W2 + wt_lo * 0.5)
    x_e_lo = g.let("x_e_lo", W2 - wt_lo * 0.5)
    cut_lo = wt_lo + 0.24
    in_l_lo = g.let("in_l_lo", L - 2 * wt_lo - 2 * BUTT)

    # Front lower stone wall (-Y): arched mill entrance + deep flanking window
    g.box("lo_f_sol", [W, wt_lo, lo_h], [0, y_f_lo, z_lo + lo_h * 0.5])
    make_arch_cutter(g, "cut_mill_door", 1.32, cut_lo, 1.56, [door_x, y_f_lo], z_lo - 0.02)
    g.box("cut_lo_fw", [1.04, cut_lo, 1.32], [1.35, y_f_lo, z_lo + 0.88 + 0.66])
    cut_openings(g, "lo_f_sol", ["cut_mill_door", "cut_lo_fw"], "lo_f_cut")
    g.mat("lo_front", "lo_f_cut", "chipped-limestone")
    parts.append("lo_front")

    g.box("mill_door_r", [1.28, 0.07, 1.54], [door_x, y_f_lo + 0.08, z_lo + 0.77 + BUTT])
    g.mat("mill_door", "mill_door_r", "timber")
    parts.append("mill_door")
    seat_window("lo_fw", 1.35, y_f_lo + 0.06, z_lo + 0.88, 1.04, 1.32, "y",
                -1, y_f_lo - wt_lo * 0.5, True)

    # Rear lower stone wall (+Y): 2 deep recessed windows
    g.box("lo_r_sol", [W, wt_lo, lo_h], [0, y_r_lo, z_lo + lo_h * 0.5])
    g.box("cut_lo_rw1", [0.98, cut_lo, 1.28], [-1.35, y_r_lo, z_lo + 0.88 + 0.64])
    g.box("cut_lo_rw2", [0.98, cut_lo, 1.28], [1.35, y_r_lo, z_lo + 0.88 + 0.64])
    cut_openings(g, "lo_r_sol", ["cut_lo_rw1", "cut_lo_rw2"], "lo_r_cut")
    g.mat("lo_rear", "lo_r_cut", "chipped-limestone")
    parts.append("lo_rear")
    seat_window("lo_rw1", -1.35, y_r_lo - 0.06, z_lo + 0.88, 0.98, 1.28, "y",
                1, y_r_lo + wt_lo * 0.5, True)
    seat_window("lo_rw2", 1.35, y_r_lo - 0.06, z_lo + 0.88, 0.98, 1.28, "y",
                1, y_r_lo + wt_lo * 0.5, True)

    # West lower stone wall (-X): 2 deep recessed windows
    g.box("lo_w_sol", [wt_lo, in_l_lo, lo_h], [x_w_lo, 0, z_lo + lo_h * 0.5])
    g.box("cut_lo_ww1", [cut_lo, 1.02, 1.28], [x_w_lo, -1.45, z_lo + 0.88 + 0.64])
    g.box("cut_lo_ww2", [cut_lo, 1.02, 1.28], [x_w_lo, 1.45, z_lo + 0.88 + 0.64])
    cut_openings(g, "lo_w_sol", ["cut_lo_ww1", "cut_lo_ww2"], "lo_w_cut")
    g.mat("lo_west", "lo_w_cut", "chipped-limestone")
    parts.append("lo_west")
    seat_window("lo_ww1", x_w_lo + 0.06, -1.45, z_lo + 0.88, 1.02, 1.28, "x",
                -1, x_w_lo - wt_lo * 0.5, True)
    seat_window("lo_ww2", x_w_lo + 0.06, 1.45, z_lo + 0.88, 1.02, 1.28, "x",
                -1, x_w_lo - wt_lo * 0.5, True)

    # East lower stone wheel-wall (+X): solid thick wheel-house wall with small recessed wheel-inspection window!
    g.box("lo_e_sol", [wt_lo, in_l_lo, lo_h], [x_e_lo, 0, z_lo + lo_h * 0.5])
    g.box("cut_lo_ew", [cut_lo, 0.86, 1.12], [x_e_lo, -2.05, z_lo + 0.96 + 0.56])
    g.n("lo_e_cut", "meshBoolean", ["lo_e_sol", "cut_lo_ew"], operation="difference")
    g.mat("lo_east", "lo_e_cut", "chipped-limestone")
    parts.append("lo_east")
    seat_window("lo_ew", x_e_lo - 0.06, -2.05, z_lo + 0.96, 0.86, 1.12, "x",
                1, x_e_lo + wt_lo * 0.5, True)

    # 3. UPPER TIMBER-FRAMED OVERHANGING GRANARY STOREY WITH TRUE BOOLEAN OPENINGS
    y_f_hi = g.let("y_f_hi", -Lu2 + wt_hi * 0.5)
    y_r_hi = g.let("y_r_hi", Lu2 - wt_hi * 0.5)
    x_w_hi = g.let("x_w_hi", Wu_min + wt_hi * 0.5)
    x_e_hi = g.let("x_e_hi", Wu_max - wt_hi * 0.5)
    cut_hi = wt_hi + 0.24
    in_l_hi = g.let("in_l_hi", Lu - 2 * wt_hi - 2 * BUTT)

    # Timber jetty sill beam belt separating lower stone and upper timber storeys
    g.box("jetty_f_r", [Wu + 0.08, 0.20, 0.14], [Wu_cx, -Lu2 + 0.04, z_hi - 0.07 - BUTT])
    g.mat("jetty_f", "jetty_f_r", "timber")
    g.box("jetty_b_r", [Wu + 0.08, 0.20, 0.14], [Wu_cx, Lu2 - 0.04, z_hi - 0.07 - BUTT])
    g.mat("jetty_b", "jetty_b_r", "timber")
    parts.extend(["jetty_f", "jetty_b"])

    # Front upper timber wall (-Y): central sack-hoist loft doorway + 2 flanking windows
    g.box("hi_f_sol", [Wu, wt_hi, hi_h], [Wu_cx, y_f_hi, z_hi + hi_h * 0.5])
    g.box("cut_hoist", [1.26, cut_hi, 1.78], [Wu_cx, y_f_hi, z_hi + 0.88])
    g.box("cut_hi_fw1", [0.88, cut_hi, 1.18], [Wu_cx - 1.90, y_f_hi, z_hi + 0.72 + 0.59])
    g.box("cut_hi_fw2", [0.88, cut_hi, 1.18], [Wu_cx + 1.90, y_f_hi, z_hi + 0.72 + 0.59])
    cut_openings(g, "hi_f_sol", ["cut_hoist", "cut_hi_fw1", "cut_hi_fw2"], "hi_f_cut")
    g.mat("hi_front", "hi_f_cut", "timber")
    parts.append("hi_front")
    g.box("hoist_door_r", [1.22, 0.06, 1.74], [Wu_cx, y_f_hi + 0.06, z_hi + 0.87 + BUTT])
    g.mat("hoist_door", "hoist_door_r", "timber")
    parts.append("hoist_door")
    seat_window("hi_fw1", Wu_cx - 1.90, y_f_hi + 0.05, z_hi + 0.72, 0.88, 1.18, "y",
                -1, y_f_hi - wt_hi * 0.5, False)
    seat_window("hi_fw2", Wu_cx + 1.90, y_f_hi + 0.05, z_hi + 0.72, 0.88, 1.18, "y",
                -1, y_f_hi - wt_hi * 0.5, False)

    # Rear upper timber wall (+Y): 2 granary windows
    g.box("hi_r_sol", [Wu, wt_hi, hi_h], [Wu_cx, y_r_hi, z_hi + hi_h * 0.5])
    g.box("cut_hi_rw1", [0.96, cut_hi, 1.18], [Wu_cx - 1.35, y_r_hi, z_hi + 0.72 + 0.59])
    g.box("cut_hi_rw2", [0.96, cut_hi, 1.18], [Wu_cx + 1.35, y_r_hi, z_hi + 0.72 + 0.59])
    cut_openings(g, "hi_r_sol", ["cut_hi_rw1", "cut_hi_rw2"], "hi_r_cut")
    g.mat("hi_rear", "hi_r_cut", "timber")
    parts.append("hi_rear")
    seat_window("hi_rw1", Wu_cx - 1.35, y_r_hi - 0.05, z_hi + 0.72, 0.96, 1.18, "y",
                1, y_r_hi + wt_hi * 0.5, False)
    seat_window("hi_rw2", Wu_cx + 1.35, y_r_hi - 0.05, z_hi + 0.72, 0.96, 1.18, "y",
                1, y_r_hi + wt_hi * 0.5, False)

    # West & East upper timber walls
    g.box("hi_w_sol", [wt_hi, in_l_hi, hi_h], [x_w_hi, 0, z_hi + hi_h * 0.5])
    g.box("cut_hi_ww1", [cut_hi, 1.00, 1.18], [x_w_hi, -1.55, z_hi + 0.72 + 0.59])
    g.box("cut_hi_ww2", [cut_hi, 1.00, 1.18], [x_w_hi, 1.55, z_hi + 0.72 + 0.59])
    cut_openings(g, "hi_w_sol", ["cut_hi_ww1", "cut_hi_ww2"], "hi_w_cut")
    g.mat("hi_west", "hi_w_cut", "timber")
    parts.append("hi_west")
    seat_window("hi_ww1", x_w_hi + 0.05, -1.55, z_hi + 0.72, 1.00, 1.18, "x",
                -1, x_w_hi - wt_hi * 0.5, False)
    seat_window("hi_ww2", x_w_hi + 0.05, 1.55, z_hi + 0.72, 1.00, 1.18, "x",
                -1, x_w_hi - wt_hi * 0.5, False)

    g.box("hi_e_sol", [wt_hi, in_l_hi, hi_h], [x_e_hi, 0, z_hi + hi_h * 0.5])
    g.box("cut_hi_ew1", [cut_hi, 0.96, 1.14], [x_e_hi, -1.65, z_hi + 0.74 + 0.57])
    g.box("cut_hi_ew2", [cut_hi, 0.96, 1.14], [x_e_hi, 1.65, z_hi + 0.74 + 0.57])
    cut_openings(g, "hi_e_sol", ["cut_hi_ew1", "cut_hi_ew2"], "hi_e_cut")
    g.mat("hi_east", "hi_e_cut", "timber")
    parts.append("hi_east")
    seat_window("hi_ew1", x_e_hi - 0.05, -1.65, z_hi + 0.74, 0.96, 1.14, "x",
                1, x_e_hi + wt_hi * 0.5, False)
    seat_window("hi_ew2", x_e_hi - 0.05, 1.65, z_hi + 0.74, 0.96, 1.14, "x",
                1, x_e_hi + wt_hi * 0.5, False)

    # 4. FRONT & REAR TIMBER GABLES + STEEP OVERHANGING ALPINE SLATE ROOF
    def make_gable(gid: str, yc, t: float, z0, rise: float):
        y0, y1 = yc - t * 0.5, yc + t * 0.5
        vs = [
            [Wu_min, y0, z0], [Wu_max, y0, z0], [Wu_cx, y0, z0 + rise],
            [Wu_min, y1, z0], [Wu_max, y1, z0], [Wu_cx, y1, z0 + rise],
        ]
        fs = [[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]]
        g.n(gid, "surface", vertices=vs, faces=fs)

    make_gable("gab_f_r", y_f_hi, wt_hi, z_eave, gable_rise)
    g.mat("gab_f", "gab_f_r", "timber")
    make_gable("gab_b_r", y_r_hi, wt_hi, z_eave, gable_rise)
    g.mat("gab_b", "gab_b_r", "timber")
    parts.extend(["gab_f", "gab_b"])

    eave_oh = 0.72  # broad alpine roof eaves sheltering walls & wheelhouse!
    gable_oh = 0.64
    rt = 0.22
    Wu_half = g.let("Wu_half", Wu * 0.5)

    def make_roof_slope(rid: str, sign_x: float):
        y0, y1 = -Lu2 - gable_oh, Lu2 + gable_oh
        xr = Wu_cx + sign_x * BUTT
        xe = Wu_cx + sign_x * (Wu_half + eave_oh)
        zr = z_eave + gable_rise + rt
        ze = z_eave - (gable_rise * eave_oh / Wu_half) + rt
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

    make_roof_slope("roof_l_r", -1.0)
    make_roof_slope("roof_r_r", 1.0)
    g.mat("roof_l", "roof_l_r", "slate")
    g.mat("roof_r", "roof_r_r", "slate")
    parts.extend(["roof_l", "roof_r"])

    # =============================================================================================
    # ROUND 1 ADDITIONS
    # =============================================================================================

    # 5. DRESSED ALTERNATING STONE CORNER QUOINS (all 4 lower masonry corners).
    #    The helper seats each long-and-short chamfered stone 0.5 mm proud of the wall faces,
    #    clear of all window/door openings, bonding to the walls & plinth within audit tolerance.
    #    Quoin band stops 0.18 m below the wall head so the proud stones clear the timber jetty
    #    beams above (no cross-material clip) while still bonding to the masonry over their height.
    g.corner_quoins(
        "lo_quoins", W, L, z_base=z_lo, height=lo_h - 0.18,
        course_h=0.34, long_len=0.34, short_len=0.22,
        proud=0.030, bevel=0.012, gap=BUTT, slot="limestone",
    )
    parts.append("lo_quoins")

    # 6. UPPER TIMBER GRANARY FRAMING & OVERHANGING CORBELS -----------------------------------------
    # 6a. Chamfered (octagonal) timber corner posts, seated 0.5 mm outside all 4 upper corners.
    post_a, post_c = 0.13, 0.035
    z_post_top = g.let("z_post_top", z_eave - 0.35)  # stop clear of the overhanging slate eaves
    for tag_x, sx, xe in (("w", -1.0, Wu_min), ("e", 1.0, Wu_max)):
        cx = xe + sx * (BUTT + post_a)
        for tag_y, sy in (("f", -1.0), ("b", 1.0)):
            cy = sy * (Lu2 + BUTT + post_a)
            chamfered_post(g, f"ucorner_{tag_x}{tag_y}", cx, cy, z_hi, z_post_top,
                           post_a, post_c, "timber", parts)

    # 6b. West jetty belt beam (front & rear jetties already exist from gen 0). Butt-stopped short
    #     of the front/rear jetties so the same-material timbers never overlap.
    g.box("jetty_w_r", [0.20, L - 2 * BUTT, 0.14], [Wu_min + 0.04, 0, z_hi - 0.07 - BUTT])
    g.mat("jetty_w", "jetty_w_r", "timber")
    parts.append("jetty_w")

    # 6c. Carved stepped corbel brackets beneath the front, rear & west overhang.
    z_jet = g.let("z_jet", z_hi - 0.14 - BUTT)   # jetty underside
    z_cor_lo0 = g.let("z_cor_lo0", z_jet - 0.26)  # lower step bottom
    z_cor_lo1 = g.let("z_cor_lo1", z_jet - 0.13 - BUTT)
    z_cor_hi0 = g.let("z_cor_hi0", z_jet - 0.13)  # upper step bottom
    z_cor_hi1 = g.let("z_cor_hi1", z_jet - BUTT)  # upper step top (butts the jetty)

    def corbel(tag, size, at_lo, at_hi, proj_lo, proj_hi, axis):
        # lower step
        if axis == "y":
            s_lo = [size[0], proj_lo, z_cor_lo1 - z_cor_lo0]
            s_hi = [size[0], proj_hi, z_cor_hi1 - z_cor_hi0]
        else:
            s_lo = [proj_lo, size[1], z_cor_lo1 - z_cor_lo0]
            s_hi = [proj_hi, size[1], z_cor_hi1 - z_cor_hi0]
        g.box(f"{tag}_lo_r", s_lo, at_lo)
        g.mat(f"{tag}_lo", f"{tag}_lo_r", "timber")
        g.box(f"{tag}_hi_r", s_hi, at_hi)
        g.mat(f"{tag}_hi", f"{tag}_hi_r", "timber")
        parts.extend([f"{tag}_lo", f"{tag}_hi"])

    # Front corbels (-Y): project from the lower wall face (y=-L2) out to the jetty edge.
    for i, xf in enumerate((-0.75, -0.25, 0.25, 0.75)):
        cx = g.let(f"corb_fx{i}", W2 * xf)
        corbel(f"corb_f{i}", [0.20, 0, 0], [cx, -L2 - 0.065 - BUTT, (z_cor_lo0 + z_cor_lo1) * 0.5],
               [cx, -L2 - 0.10 - BUTT, (z_cor_hi0 + z_cor_hi1) * 0.5], 0.13, 0.20, "y")
    # Rear corbels (+Y)
    for i, xf in enumerate((-0.75, -0.25, 0.25, 0.75)):
        cx = g.let(f"corb_rx{i}", W2 * xf)
        corbel(f"corb_r{i}", [0.20, 0, 0], [cx, L2 + 0.065 + BUTT, (z_cor_lo0 + z_cor_lo1) * 0.5],
               [cx, L2 + 0.10 + BUTT, (z_cor_hi0 + z_cor_hi1) * 0.5], 0.13, 0.20, "y")
    # West corbels (-X): project from the lower west wall face (x=-W2).
    for i, yf in enumerate((-0.75, -0.25, 0.25, 0.75)):
        cy = g.let(f"corb_wy{i}", L2 * yf)
        corbel(f"corb_w{i}", [0, 0.20, 0], [-W2 - 0.065 - BUTT, cy, (z_cor_lo0 + z_cor_lo1) * 0.5],
               [-W2 - 0.10 - BUTT, cy, (z_cor_hi0 + z_cor_hi1) * 0.5], 0.13, 0.20, "x")

    # 6d. Diagonal timber structural braces on the upper front / west / east bays, seated 2 mm
    #     proud of the wall planes; every bay chosen clear of the boolean window openings.
    z_br0 = g.let("z_br0", z_hi + 0.13)
    z_br1 = g.let("z_br1", z_eave - 0.30)

    def brace(tag, a, b):
        g.rod(tag + "_s", a, b, r_brace, sides=6, cap="ngon")
        g.mat(tag, tag + "_s", "timber")
        parts.append(tag)

    # Front bays (x gaps: [-3.24,-2.41], [-1.53,-0.70], [0.56,1.39], [2.27,3.1])
    for i, (xa, xb) in enumerate(((-3.15, -2.46), (-1.47, -0.76), (0.61, 1.34), (2.32, 3.00))):
        brace(f"br_f{i}", [xa, y_bf, z_br0], [xb, y_bf, z_br1])
    # West bays (y gaps: [-3.5,-2.05], [-1.05,1.05], [2.05,3.5])
    for i, (ya, yb) in enumerate(((-3.30, -2.10), (-1.00, 1.00), (2.10, 3.30))):
        brace(f"br_w{i}", [x_bw, ya, z_br0], [x_bw, yb, z_br1])
    # East bays (y gaps: [-3.5,-2.13], [-1.17,1.17], [2.13,3.5])
    for i, (ya, yb) in enumerate(((-3.30, -2.18), (-1.12, 1.12), (2.18, 3.30))):
        brace(f"br_e{i}", [x_be, ya, z_br0], [x_be, yb, z_br1])

    # 7. ELEVATED TIMBER WATER FLUME / LAUNDER + TRESTLE (east +X wheel-race flank) ------------------
    # 7a. Open-top trough: bottom board + two side boards, all butt-separated by BUTT.
    fw, bt, sh = 0.46, 0.055, 0.30
    g.box("flume_bottom_r", [fw, flume_len, bt], [x_flume, flume_yc, z_flume])
    g.mat("flume_bottom", "flume_bottom_r", "timber")
    g.box("flume_side_l_r", [bt, flume_len, sh],
          [x_flume - fw * 0.5 + bt * 0.5, flume_yc, z_flume + bt * 0.5 + BUTT + sh * 0.5])
    g.mat("flume_side_l", "flume_side_l_r", "timber")
    g.box("flume_side_r_r", [bt, flume_len, sh],
          [x_flume + fw * 0.5 - bt * 0.5, flume_yc, z_flume + bt * 0.5 + BUTT + sh * 0.5])
    g.mat("flume_side_r", "flume_side_r_r", "timber")
    parts.extend(["flume_bottom", "flume_side_l", "flume_side_r"])

    # 7b. Heavy timber trestle grounded on the stone race curb: two posts, a longitudinal cap beam,
    #     cantilever arms under the flume and diagonal knee braces. All heights track the flume so
    #     the trestle stays valid across the full parametric range of the height control.
    z_curb_top = 0.56
    ty1 = 0.90
    ty2 = g.let("trestle_ty2", flume_y1 - 0.80)
    # Stack downward from the flume underside with clean 0.5 mm butt contacts.
    arm_z1 = g.let("arm_z1", z_flume - bt * 0.5 - BUTT)   # arm top (butts flume bottom)
    arm_z0 = g.let("arm_z0", arm_z1 - 0.205)              # arm bottom
    cap_z1 = g.let("cap_z1", arm_z0 - BUTT)               # cap top (butts arm bottom)
    cap_z0 = g.let("cap_z0", cap_z1 - 0.14)               # cap bottom
    z_post_top_tr = g.let("z_post_top_tr", cap_z0 - BUTT) # post top (butts cap bottom)
    post_h = g.let("trestle_post_h", z_post_top_tr - (z_curb_top + BUTT))
    for i, ty in enumerate((ty1, ty2)):
        g.box(f"trestle_post{i}_r", [0.22, 0.22, post_h], [x_curb, ty, (z_curb_top + BUTT) + post_h * 0.5])
        g.mat(f"trestle_post{i}", f"trestle_post{i}_r", "timber")
        parts.append(f"trestle_post{i}")

    cap_y0, cap_y1 = ty1 - 0.11, ty2 + 0.11
    cap_len = cap_y1 - cap_y0
    cap_cy = g.let("cap_cy", (cap_y0 + cap_y1) * 0.5)
    g.box("trestle_cap_r", [0.24, cap_len, cap_z1 - cap_z0], [x_curb, cap_cy, (cap_z0 + cap_z1) * 0.5])
    g.mat("trestle_cap", "trestle_cap_r", "timber")
    parts.append("trestle_cap")

    arm_x0 = x_flume - 0.07   # under the flume bottom
    arm_len = x_curb - arm_x0
    arm_cx = g.let("arm_cx", (arm_x0 + x_curb) * 0.5)
    for i, ty in enumerate((ty1, ty2)):
        g.box(f"trestle_arm{i}_r", [arm_len, 0.16, arm_z1 - arm_z0], [arm_cx, ty, (arm_z0 + arm_z1) * 0.5])
        g.mat(f"trestle_arm{i}", f"trestle_arm{i}_r", "timber")
        parts.append(f"trestle_arm{i}")

    # Diagonal knee braces: the low end seats into the post face, the high end butts the arm underside.
    knee_x0 = x_curb - 0.11 - 0.0355  # rod tangent ~1 mm clear of the post face (audit bond, no overlap)
    knee_x1 = arm_x0 + 0.50
    knee_z0 = g.let("knee_z0", z_curb_top + 1.60)
    knee_z1 = g.let("knee_z1", arm_z0 - r_brace - 0.002)
    for i, ty in enumerate((ty1, ty2)):
        brace(f"trestle_knee{i}", [knee_x0, ty, knee_z0], [knee_x1, ty, knee_z1])

    # 7c. Stone waterwheel bearing pedestal on the race floor (ready for Round 2's axle).
    ped_z0, ped_z1 = 0.24 + BUTT, 1.45
    g.box("wheel_pedestal_r", [0.42, 0.42, ped_z1 - ped_z0], [x_ped, 0, (ped_z0 + ped_z1) * 0.5])
    g.mat("wheel_pedestal", "wheel_pedestal_r", "limestone")
    parts.append("wheel_pedestal")

    # =============================================================================================
    # ROUND 2 ADDITIONS — ARTICULATED OPEN-BORE OVERSHOT WATERWHEEL (Step 0 anatomy spec)
    # =============================================================================================
    # Spec datums: axle along X at y=0, z=1.62; wheel centre x = W2 + 0.58; r_shaft = 0.075;
    # r_bore = 0.0768 (1.8 mm open clearance), outer radius 1.22, axial width ~0.50 m.
    R_SHAFT = 0.075
    R_BORE = 0.0768
    Z_AXIS = 1.62
    R_OUT = 1.22
    X_WHEEL = g.let("x_wheel", W2 + 0.58)
    X_ROT = [0, math.pi * 0.5, 0]  # local lathe/extrude Z axis -> world +X axle

    # --- 8a. Forged iron axle, wall bearing collar and pedestal pillow-block bearing --------------
    x_collar = g.let("x_collar", W2 + 0.06 + BUTT)   # collar stands 0.5 mm proud of the east masonry
    axle_x0 = g.let("axle_x0", W2 - 0.06)
    axle_x1 = g.let("axle_x1", x_ped + 0.15)
    g.rod("drive_shaft", [axle_x0, 0, Z_AXIS], [axle_x1, 0, Z_AXIS], R_SHAFT, sides=16, cap="quad")
    g.mat("drive_shaft_m", "drive_shaft", "steel")
    parts.append("drive_shaft_m")

    # Open-bore wall bearing collar (true turned ring, bore = shaft + 1.8 mm).
    bored_collar(g, "wall_bearing_collar", 0.22, R_BORE, 0.12,
                 at=[x_collar, 0, Z_AXIS], axis="x", sides=32, bevel=0.004)
    g.mat("wall_bearing_collar_m", "wall_bearing_collar", "painted-iron")
    parts.append("wall_bearing_collar_m")
    # Eight small forged bolt heads clamp the collar to the masonry (butt-seated, no overlap).
    for i in range(8):
        a = math.pi * 2.0 * i / 8.0
        by, bz = 0.175 * math.cos(a), Z_AXIS + 0.175 * math.sin(a)
        bx = g.let(f"wbolt_x{i}", x_collar + 0.06 + BUTT + 0.010)
        g.n(f"wall_bolt{i}_stock", "cylinder", radius=0.013, depth=0.020, sides=8, cap="quad")
        g.xf(f"wall_bolt{i}", f"wall_bolt{i}_stock", r=X_ROT, t=[bx, by, bz])
        g.mat(f"wall_bolt{i}_m", f"wall_bolt{i}", "steel")
        parts.append(f"wall_bolt{i}_m")

    # Thin bearing shim closes the 6 mm gap from the gen-1 pedestal top (z=1.45) to the pillow
    # block's lowest ear, so the bearing is genuinely seated within the 3 mm audit tolerance.
    g.box("bearing_shim_r", [0.42, 0.42, 0.005], [x_ped, 0, 1.45 + BUTT + 0.0025])
    g.mat("bearing_shim", "bearing_shim_r", "steel")
    parts.append("bearing_shim")

    pillow_block_bearing(g, "pedestal_pillow_block", R_BORE, length=0.09,
                         at=[x_ped, 0, Z_AXIS], axis="x", sides=20)
    g.mat("pedestal_pillow_block_m", "pedestal_pillow_block", "painted-iron")
    parts.append("pedestal_pillow_block_m")

    # Two turned bronze oil cups (second Chaikin-SDS casting family) atop each bearing.
    sds_cylinder(g, "oil_cup_wall", 0.050, 0.070,
                 at=[x_collar, 0, Z_AXIS + 0.22 + BUTT + 0.035], axis="z", sides=12, levels=1)
    g.mat("oil_cup_wall_m", "oil_cup_wall", "bronze")
    parts.append("oil_cup_wall_m")
    sds_cylinder(g, "oil_cup_pedestal", 0.050, 0.070,
                 at=[x_ped, 0, Z_AXIS + 0.164 + BUTT + 0.035], axis="z", sides=12, levels=1)
    g.mat("oil_cup_pedestal_m", "oil_cup_pedestal", "bronze")
    parts.append("oil_cup_pedestal_m")

    # --- 8b. ONE rotating assembly: `mill_waterwheel` ---------------------------------------------
    wheel_parts = []

    # Cast Chaikin-SDS open-bore hub (multi-ring all-quad lathe cage, zero-shrink limit surface).
    hub_sec = [[R_BORE, -0.15], [R_BORE, -0.10], [R_BORE, -0.05], [R_BORE, 0.0],
               [R_BORE, 0.05], [R_BORE, 0.10], [R_BORE, 0.15],
               [0.24, 0.15], [0.24, 0.10], [0.24, 0.05], [0.24, 0.0],
               [0.24, -0.05], [0.24, -0.10], [0.24, -0.15]]
    g.annulus("center_boss_cage", hub_sec, sides=24)
    g.crease("center_boss_cr", "center_boss_cage", sharpness=3.4, min_angle=28)
    g.subdivide("center_boss_sds", "center_boss_cr", levels=1,
                creaseMethod="chaikin", limit=1, limit_normals=1)
    g.xf("center_boss", "center_boss_sds", r=X_ROT, t=[X_WHEEL, 0, Z_AXIS])
    g.mat("center_boss_m", "center_boss", "patina")
    wheel_parts.append("center_boss_m")

    # Dual timber shroud rings (pierced annuli) enclosing the bucket ends.
    shroud_sec = [[0.94, -0.020], [R_OUT, -0.020], [R_OUT, 0.020], [0.94, 0.020]]
    for tag, dx in (("l", -0.185), ("r", 0.185)):
        g.annulus(f"mill_waterwheel_shroud_{tag}_wall", shroud_sec, sides=48)
        g.xf(f"mill_waterwheel_shroud_{tag}", f"mill_waterwheel_shroud_{tag}_wall",
             r=X_ROT, t=[g.let(f"shroud_x_{tag}", X_WHEEL + dx), 0, Z_AXIS])
        g.mat(f"mill_waterwheel_shroud_{tag}_m", f"mill_waterwheel_shroud_{tag}", "timber")
        wheel_parts.append(f"mill_waterwheel_shroud_{tag}_m")

    # Forged iron rim bands shrunk onto the OUTER faces of the timber shrouds (0.5 mm butt seat).
    rim_sec = [[1.17, -0.0225], [R_OUT, -0.0225], [R_OUT, 0.0225], [1.17, 0.0225]]
    for tag, dx in (("l", -0.228), ("r", 0.228)):
        g.annulus(f"mill_waterwheel_rim_band_{tag}_ring", rim_sec, sides=48)
        g.xf(f"mill_waterwheel_rim_band_{tag}", f"mill_waterwheel_rim_band_{tag}_ring",
             r=X_ROT, t=[g.let(f"rim_x_{tag}", X_WHEEL + dx), 0, Z_AXIS])
        g.mat(f"mill_waterwheel_rim_band_{tag}_m", f"mill_waterwheel_rim_band_{tag}", "painted-iron")
        # Post-SDS 0x8007 domed rivets around the band face.
        face_x = g.let(f"rivet_x_{tag}", X_WHEEL + dx + (0.0231 if dx > 0 else -0.0231))
        g.outline(f"mill_waterwheel_rivet_guide_{tag}", at=[face_x, 0, Z_AXIS],
                  r=X_ROT, shape="circle", radius=1.195, sides=48)
        g.rivets(f"mill_waterwheel_rivets_{tag}", f"mill_waterwheel_rim_band_{tag}_m",
                 f"mill_waterwheel_rivet_guide_{tag}", pitch=0.18, radius=0.009,
                 height=0.004, reach=0.05, slot="painted-iron")
        wheel_parts.append(f"mill_waterwheel_rivets_{tag}")

    # Eight radial mortised timber spokes, seated between the cast hub (r=0.24) and shrouds (r=0.94).
    filleted_box(g, "mill_waterwheel_spoke_proto", [0.701, 0.09, 0.329],
                 at=[0.589, 0, 0], width=0.008, segments=2, mode="fwn")
    g.ring("mill_waterwheel_spokes_local", "mill_waterwheel_spoke_proto", 8, math.pi * 0.25)
    g.xf("mill_waterwheel_spokes", "mill_waterwheel_spokes_local", r=X_ROT, t=[X_WHEEL, 0, Z_AXIS])
    g.mat("mill_waterwheel_spokes_m", "mill_waterwheel_spokes", "timber")
    wheel_parts.append("mill_waterwheel_spokes_m")

    # Forged iron spoke reinforcement straps (2.5 mm butt seat beside each timber spoke).
    # Low-radius mass keeps the assembly's inertia light enough for a genuine free-spin test.
    filleted_box(g, "mill_waterwheel_spoke_strap_proto", [0.701, 0.06, 0.329],
                 at=[0.589, 0.0775, 0], width=0.006, segments=2, mode="fwn")
    g.ring("mill_waterwheel_spoke_straps_local", "mill_waterwheel_spoke_strap_proto", 8, math.pi * 0.25)
    g.xf("mill_waterwheel_spoke_straps", "mill_waterwheel_spoke_straps_local",
         r=X_ROT, t=[X_WHEEL, 0, Z_AXIS])
    g.mat("mill_waterwheel_spoke_straps_m", "mill_waterwheel_spoke_straps", "painted-iron")
    wheel_parts.append("mill_waterwheel_spoke_straps_m")

    # Sixteen angled overshot bucket paddles between the shrouds (22-degree stagger -> real scoops).
    filleted_box(g, "mill_waterwheel_bucket_proto", [0.26, 0.035, 0.329],
                 at=[1.07, 0, 0], width=0.006, segments=2, mode="fwn")
    g.ring("mill_waterwheel_buckets_local", "mill_waterwheel_bucket_proto", 16,
           math.pi * 0.125, start_angle=math.pi * 0.0625 + 0.38)
    g.xf("mill_waterwheel_buckets", "mill_waterwheel_buckets_local", r=X_ROT, t=[X_WHEEL, 0, Z_AXIS])
    g.mat("mill_waterwheel_buckets_m", "mill_waterwheel_buckets", "timber")
    wheel_parts.append("mill_waterwheel_buckets_m")

    # Open-bore split iron keeper collars flanking the hub (1.8 mm axle clearance, 5 mm axial gap).
    for tag, dx in (("l", -0.165), ("r", 0.165)):
        bored_collar(g, f"axle_keeper_{tag}", 0.105, R_BORE, 0.02,
                     at=[g.let(f"retainer_x_{tag}", X_WHEEL + dx), 0, Z_AXIS], axis="x",
                     sides=16, bevel=0.002)
        g.mat(f"axle_keeper_{tag}_m", f"axle_keeper_{tag}", "steel")
        parts.append(f"axle_keeper_{tag}_m")

    # Join every wheel sub-part into ONE named rotating assembly (`mill_waterwheel`).  Its only
    # coupling to the static world is the 1.8 mm clearance axle bore (audit <=3 mm bond).
    g.join("mill_waterwheel", *wheel_parts)
    parts.append("mill_waterwheel")

    # =============================================================================================
    # ROUND 3 ADDITIONS — FRONT GABLE SACK-HOIST LUCARNE, PULLEY & "MOULIN 1884" FASCIA
    # =============================================================================================
    # Datums: the upper front wall / gable face is y = -Lu2; the hoist door is centred on x = Wu_cx.
    # Every new part either butt-seats (<= 2 mm) on those faces or stands fully clear, so the
    # audit finds sound bonds and zero cross-material clips.
    hood_y0 = g.let("hood_y0", -Lu2 - 0.85)     # projecting lucarne front tip (-Y)
    hood_y1 = g.let("hood_y1", -Lu2 - BUTT)     # back edge, butted to the front wall face
    hood_hw = 0.78                              # half width of the little hood (1.56 m wide)
    hood_z0 = g.let("hood_z0", z_hi + 2.30)     # canopy eaves, just above the hoist-door head
    hood_zr = g.let("hood_zr", hood_z0 + 0.65)  # canopy ridge
    hood_rt = 0.10                              # slate slab thickness

    # 9a. Twin pitched Valser-slate canopy slopes — CLOSED surface prisms, BUTT-split at the ridge.
    def make_hood_slope(rid: str, sign_x: float):
        xr = Wu_cx + sign_x * BUTT
        xe = Wu_cx + sign_x * hood_hw
        zr, ze, y0, y1 = hood_zr, hood_z0, hood_y0, hood_y1
        if sign_x > 0:
            vs = [
                [xr, y0, zr], [xe, y0, ze], [xe, y1, ze], [xr, y1, zr],
                [xr, y0, zr - hood_rt], [xe, y0, ze - hood_rt],
                [xe, y1, ze - hood_rt], [xr, y1, zr - hood_rt],
            ]
        else:
            vs = [
                [xe, y0, ze], [xr, y0, zr], [xr, y1, zr], [xe, y1, ze],
                [xe, y0, ze - hood_rt], [xr, y0, zr - hood_rt],
                [xr, y1, zr - hood_rt], [xe, y1, ze - hood_rt],
            ]
        fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        g.n(rid, "surface", vertices=vs, faces=fs)

    make_hood_slope("lucarne_slate_l_r", -1.0)
    make_hood_slope("lucarne_slate_r_r", 1.0)
    g.mat("lucarne_slate_l", "lucarne_slate_l_r", "slate")
    g.mat("lucarne_slate_r", "lucarne_slate_r_r", "slate")
    parts.extend(["lucarne_slate_l", "lucarne_slate_r"])

    # 9b. Timber bargeboards capping both front rakes (thin rods just kissing the slate front edge).
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        g.rod(f"lucarne_barge_{tag}",
              [Wu_cx + sx * 0.042, hood_y0 - 0.019, hood_zr + 0.025],
              [Wu_cx + sx * hood_hw, hood_y0 - 0.019, hood_z0 + 0.025],
              0.035, sides=6, cap="ngon")
        g.mat(f"lucarne_barge_{tag}_m", f"lucarne_barge_{tag}", "timber")
        parts.append(f"lucarne_barge_{tag}_m")

    # 9c. Triangular timber gable pediment infill, recessed just behind the slate front edge.
    py_f = hood_y0 + 0.06
    py_b = hood_y0 + 0.11
    ped_z0 = hood_z0 - 0.12
    ped_z1 = hood_zr - 0.14
    ped_vs = [
        [Wu_cx - 0.70, py_f, ped_z0], [Wu_cx + 0.70, py_f, ped_z0], [Wu_cx, py_f, ped_z1],
        [Wu_cx - 0.70, py_b, ped_z0], [Wu_cx + 0.70, py_b, ped_z0], [Wu_cx, py_b, ped_z1],
    ]
    g.n("lucarne_pediment_r", "surface", vertices=ped_vs,
        faces=[[0, 1, 2], [5, 4, 3], [0, 3, 4, 1], [1, 4, 5, 2], [2, 5, 3, 0]])
    g.mat("lucarne_pediment", "lucarne_pediment_r", "timber")
    parts.append("lucarne_pediment")

    # 9d. Chamfered (octagonal) diagonal timber wall-brackets seating the hood against the wall.
    #     Wall ends land in the clear bay at x = +/-1.80 (outboard of the signboard AND the gen-1
    #     front diagonal braces), then rake inward to the hood underside at x = +/-0.62.
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        g.rod(f"lucarne_bracket_{tag}",
              [Wu_cx + sx * 1.05, -Lu2 - 0.035, hood_z0 - 0.55],
              [Wu_cx + sx * 0.62, hood_y0 + 0.113, hood_z0 + 0.031],
              0.048, sides=8, cap="ngon")
        g.mat(f"lucarne_bracket_{tag}_m", f"lucarne_bracket_{tag}", "timber")
        parts.append(f"lucarne_bracket_{tag}_m")

    # 10a. Heavy horizontal timber hoist cantilever beneath the lucarne ridge.
    beam_z = g.let("hoist_beam_z", z_hi + 2.16)
    beam_y0 = g.let("hoist_beam_y0", -Lu2 - BUTT)
    beam_y1 = g.let("hoist_beam_y1", -Lu2 - 0.739)
    g.box("hoist_beam_r", [0.18, 0.739 - BUTT, 0.20],
          [Wu_cx, (beam_y0 + beam_y1) * 0.5, beam_z])
    g.mat("hoist_beam", "hoist_beam_r", "timber")
    parts.append("hoist_beam")

    # 10b. Turned Chaikin-SDS (limit=1) open-bore forged-iron pulley sheave r = 0.14 m.
    #      Local lathe Z maps to world +X (X_ROT); 1.8 mm bore clearance to the 0.016 cross-pin.
    R_PUL, PUL_HW, PUL_BORE = 0.14, 0.030, 0.0178
    py = g.let("hoist_pulley_y", -Lu2 - 0.68)
    pz = g.let("hoist_pulley_z", z_hi + 1.83)
    pulley_sec = [
        [PUL_BORE, -PUL_HW], [0.045, -PUL_HW], [0.045, -PUL_HW + 0.008],
        [0.104, -PUL_HW + 0.008], [R_PUL, -0.009], [0.126, 0.0],
        [R_PUL, 0.009], [0.104, PUL_HW - 0.008], [0.045, PUL_HW - 0.008],
        [0.045, PUL_HW], [PUL_BORE, PUL_HW],
    ]
    g.annulus("hoist_pulley_cage", pulley_sec, sides=32)
    g.crease("hoist_pulley_cr", "hoist_pulley_cage", sharpness=3.2, min_angle=28)
    g.subdivide("hoist_pulley_sds", "hoist_pulley_cr", levels=1,
                creaseMethod="chaikin", limit=1, limit_normals=1)
    g.xf("hoist_pulley", "hoist_pulley_sds", r=X_ROT, t=[Wu_cx, py, pz])
    g.mat("hoist_pulley_m", "hoist_pulley", "painted-iron")
    parts.append("hoist_pulley_m")

    # Forged U-clevis cheeks: open-bore turned eyes at the pin + straps butting the beam underside.
    # The bores clear the pin by 1.8 mm, so the pin never clips the ironwork (zero solid overlap).
    cheek_top = g.let("hoist_cheek_top", beam_z - 0.10 - BUTT)
    eye_top_z = g.let("hoist_eye_top", pz + 0.030)
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        bored_collar(g, f"hoist_clevis_eye_{tag}", 0.030, PUL_BORE, 0.012,
                     at=[Wu_cx + sx * 0.042, py, pz], axis="x", sides=16, bevel=0.002)
        g.box(f"hoist_clevis_strap_{tag}_r", [0.012, 0.050, cheek_top - eye_top_z],
              [Wu_cx + sx * 0.042, py, (cheek_top + eye_top_z) * 0.5])
        g.join(f"hoist_clevis_{tag}_j", f"hoist_clevis_eye_{tag}", f"hoist_clevis_strap_{tag}_r")
        g.mat(f"hoist_clevis_{tag}_m", f"hoist_clevis_{tag}_j", "painted-iron")
        parts.append(f"hoist_clevis_{tag}_m")
    g.rod("hoist_pulley_pin", [Wu_cx - 0.055, py, pz], [Wu_cx + 0.055, py, pz],
          0.016, sides=12, cap="ngon")
    g.mat("hoist_pulley_pin_m", "hoist_pulley_pin", "painted-iron")
    parts.append("hoist_pulley_pin_m")

    # 11a. Framed timber fascia signboard across the head of the upper sack-hoist doorway.
    #      The board stands 9 cm proud of the wall so its full 1.70 m width clears the gen-1 front
    #      diagonal braces; two short timber posts in the brace-free central bay seat it back.
    z_sign = g.let("sign_z", z_hi + 1.88)
    sign_yc = g.let("sign_yc", -Lu2 - 0.120)
    g.box("sign_board_r", [1.70, 0.06, 0.26], [Wu_cx, sign_yc, z_sign])
    g.mat("sign_board", "sign_board_r", "timber")
    parts.append("sign_board")
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        g.box(f"sign_post_{tag}_r", [0.08, 0.089, 0.10],
              [Wu_cx + sx * 0.30, -Lu2 - 0.045, z_sign])
        g.mat(f"sign_post_{tag}", f"sign_post_{tag}_r", "timber")
        parts.append(f"sign_post_{tag}")
    # Bronze picture-frame trim, four butted strips seated 0.5 mm proud of the board face.
    trim_y = g.let("sign_trim_y", -Lu2 - 0.150 - 0.006 - BUTT)
    g.box("sign_trim_t_r", [1.70, 0.012, 0.028], [Wu_cx, trim_y, z_sign + 0.116])
    g.box("sign_trim_b_r", [1.70, 0.012, 0.028], [Wu_cx, trim_y, z_sign - 0.116])
    g.box("sign_trim_l_r", [0.028, 0.012, 0.26 - 0.056 - 2 * BUTT], [Wu_cx - 0.836, trim_y, z_sign])
    g.box("sign_trim_r_r", [0.028, 0.012, 0.26 - 0.056 - 2 * BUTT], [Wu_cx + 0.836, trim_y, z_sign])
    g.join("sign_trim_j", "sign_trim_t_r", "sign_trim_b_r", "sign_trim_l_r", "sign_trim_r_r")
    g.mat("sign_trim", "sign_trim_j", "bronze")
    parts.append("sign_trim")

    # 11b. Post-mesh 0x8007 embossed bead lettering on a thin bronze letter plate.  The plate is the
    #      detailText host (and NOT a separate part), so the timber board is never duplicated.
    g.box("sign_plate_r", [1.52, 0.004, 0.19], [Wu_cx, -Lu2 - 0.1525, z_sign])
    g.text("sign_text", "sign_plate_r", at=[Wu_cx, -Lu2 - 0.1565, z_sign],
           text="MOULIN 1884", size=0.135, direction=[1, 0, 0],
           align="centre", profile="bead", height=0.006, slot="bronze", reach=0.25)
    parts.append("sign_text")
    # Four corner iron fastener studs.
    for i, (sx, sz) in enumerate(((-1, -1), (1, -1), (-1, 1), (1, 1))):
        g.n(f"sign_stud{i}_stock", "cylinder", radius=0.010, depth=0.014, sides=10, cap="quad")
        g.xf(f"sign_stud{i}", f"sign_stud{i}_stock",
             r=[math.pi * 0.5, 0, 0], t=[Wu_cx + sx * 0.75, -Lu2 - 0.1575, z_sign + sz * 0.080])
        g.mat(f"sign_stud{i}_m", f"sign_stud{i}", "painted-iron")
        parts.append(f"sign_stud{i}_m")

    # 12. Upper loft-door joinery: recessed timber battens + Z-brace and forged strap hinges.
    door_face = g.let("loft_door_face", y_f_hi + 0.03)
    bat_y = g.let("loft_batten_y", door_face - 0.0175 - BUTT)
    for i, dz in enumerate((-0.62, 0.0, 0.62)):
        g.box(f"loft_batten{i}_r", [1.14, 0.035, 0.10],
              [Wu_cx, bat_y, z_hi + 0.87 + dz])
        g.mat(f"loft_batten{i}", f"loft_batten{i}_r", "timber")
        parts.append(f"loft_batten{i}")
    brace_y = g.let("loft_brace_y", bat_y - 0.050)
    g.rod("loft_zbrace", [Wu_cx - 0.54, brace_y, z_hi + 0.16],
          [Wu_cx + 0.54, brace_y, z_hi + 1.58], 0.032, sides=6, cap="ngon")
    g.mat("loft_zbrace_m", "loft_zbrace", "timber")
    parts.append("loft_zbrace_m")
    strap_y = g.let("loft_strap_y", bat_y - 0.090)
    for i, dz in enumerate((-0.42, 0.44)):
        hz = g.let(f"loft_hinge_z{i}", z_hi + 0.87 + dz)
        g.box(f"loft_hinge{i}_r", [0.98, 0.016, 0.06], [Wu_cx - 0.09, strap_y, hz])
        g.mat(f"loft_hinge{i}", f"loft_hinge{i}_r", "painted-iron")
        parts.append(f"loft_hinge{i}")
        g.n(f"loft_knuckle{i}_stock", "cylinder", radius=0.018, depth=0.09, sides=10, cap="quad")
        g.xf(f"loft_knuckle{i}", f"loft_knuckle{i}_stock", t=[Wu_cx - 0.600, strap_y, hz])
        g.mat(f"loft_knuckle{i}_m", f"loft_knuckle{i}", "painted-iron")
        parts.append(f"loft_knuckle{i}_m")

    # =============================================================================================
    # ROUND 4 ADDITIONS — ALPINE ROOF ARCHITECTURE & SILHOUETTE CRAFT
    # =============================================================================================
    # Shared roof datums: the slate top at the crest and the true pitch of both Valser slopes.
    r4_ridge_z = g.let("r4_ridge_z", z_eave + gable_rise + rt)
    r4_slope = g.let("r4_slope", gable_rise / Wu_half)     # dz per 1 m travelled away from the ridge
    r4_cos_pitch = g.let("r4_cos_pitch", 1 / sqrt(1 + r4_slope * r4_slope))
    r4_sin_pitch = g.let("r4_sin_pitch", r4_slope * r4_cos_pitch)
    r4_y0 = g.let("r4_y0", -Lu2 - gable_oh)
    r4_y1 = g.let("r4_y1", Lu2 + gable_oh)

    # --- 13. Valser slate ridge-cap beam, BUTT-split cleanly around the cupola base ----------------
    r4_cup_y = -1.2
    r4_cup_hy = 0.45
    r4_ridge_w = 0.30
    r4_ridge_h = 0.14
    r4_ridge_z0 = g.let("r4_ridge_z0", r4_ridge_z + BUTT)
    r4_ridge_zc = g.let("r4_ridge_zc", r4_ridge_z0 + r4_ridge_h * 0.5)
    r4_front_end = r4_cup_y - r4_cup_hy - BUTT
    r4_rear_start = r4_cup_y + r4_cup_hy + BUTT
    g.box("r4_ridge_cap_front_r", [r4_ridge_w, r4_front_end - r4_y0, r4_ridge_h],
          [Wu_cx, (r4_y0 + r4_front_end) * 0.5, r4_ridge_zc])
    g.mat("r4_ridge_cap_front", "r4_ridge_cap_front_r", "slate")
    parts.append("r4_ridge_cap_front")
    g.box("r4_ridge_cap_rear_r", [r4_ridge_w, r4_y1 - r4_rear_start, r4_ridge_h],
          [Wu_cx, (r4_rear_start + r4_y1) * 0.5, r4_ridge_zc])
    g.mat("r4_ridge_cap_rear", "r4_ridge_cap_rear_r", "slate")
    parts.append("r4_ridge_cap_rear")

    # --- 14. Ridge grain-ventilator cupola / louvred timber chimney turret ------------------------
    r4_cup_hx = 0.28
    # 14a. Stepped curb: dressed stone lower course straddles the crest with a 0.5 mm butt seat,
    #      timber upper sill seats on it with a second 0.5 mm butt gap.
    r4_curb_h = 0.10
    r4_curb_z0 = g.let("r4_curb_z0", r4_ridge_z + BUTT)
    r4_curb_zc = g.let("r4_curb_zc", r4_curb_z0 + r4_curb_h * 0.5)
    g.box("r4_cup_curb_stone_r", [r4_cup_hx * 2.0, r4_cup_hy * 2.0, r4_curb_h],
          [Wu_cx, r4_cup_y, r4_curb_zc])
    g.mat("r4_cup_curb_stone", "r4_cup_curb_stone_r", "chipped-limestone")
    parts.append("r4_cup_curb_stone")
    r4_sill_h = 0.08
    r4_sill_z0 = g.let("r4_sill_z0", r4_curb_z0 + r4_curb_h + BUTT)
    r4_sill_zc = g.let("r4_sill_zc", r4_sill_z0 + r4_sill_h * 0.5)
    g.box("r4_cup_sill_timber_r", [0.48, 0.80, r4_sill_h], [Wu_cx, r4_cup_y, r4_sill_zc])
    g.mat("r4_cup_sill_timber", "r4_cup_sill_timber_r", "timber")
    parts.append("r4_cup_sill_timber")

    # 14b. Four chamfered (octagonal) timber corner posts on the upper sill.
    r4_post_hx, r4_post_hy = 0.19, 0.35
    r4_post_a, r4_post_c = 0.05, 0.014
    r4_post_z0 = g.let("r4_post_z0", r4_sill_z0 + r4_sill_h + BUTT)
    r4_turret_h = 0.78
    r4_post_z1 = g.let("r4_post_z1", r4_post_z0 + r4_turret_h)
    for tag_x, sx in (("w", -1.0), ("e", 1.0)):
        for tag_y, sy in (("f", -1.0), ("b", 1.0)):
            chamfered_post(g, f"r4_cup_post_{tag_x}{tag_y}",
                           Wu_cx + sx * r4_post_hx, r4_cup_y + sy * r4_post_hy,
                           r4_post_z0, r4_post_z1, r4_post_a, r4_post_c, "timber", parts)

    # 14c. Dark ventilator core, recessed clear of the posts and seated on the timber sill.
    r4_core_z1 = g.let("r4_core_z1", r4_post_z1 - 0.05)
    g.box("r4_cup_core_r", [0.26, 0.58, r4_core_z1 - r4_post_z0],
          [Wu_cx, r4_cup_y, (r4_post_z0 + r4_core_z1) * 0.5])
    g.mat("r4_cup_core", "r4_cup_core_r", "black")
    parts.append("r4_cup_core")

    # 14d. Three tiers of 28-degree sloped timber louvre slats on all four faces.  Each slat
    #      ends 0.5 mm short of a post inner face, so the fretwork never self-intersects.
    r4_louvre_ang = math.radians(28.0)
    r4_slat_x, r4_slat_y = 0.279, 0.599
    r4_slat_dep, r4_slat_thk = 0.10, 0.022
    for tier, dz in enumerate((0.16, 0.39, 0.62)):
        sz = g.let(f"r4_slat_z{tier}", r4_post_z0 + dz)
        for face, rot, tpos, dims in (
            ("f", [r4_louvre_ang, 0, 0], [Wu_cx, r4_cup_y - r4_post_hy, sz],
             [r4_slat_x, r4_slat_dep, r4_slat_thk]),
            ("b", [-r4_louvre_ang, 0, 0], [Wu_cx, r4_cup_y + r4_post_hy, sz],
             [r4_slat_x, r4_slat_dep, r4_slat_thk]),
            ("e", [0, r4_louvre_ang, 0], [Wu_cx + r4_post_hx, r4_cup_y, sz],
             [r4_slat_dep, r4_slat_y, r4_slat_thk]),
            ("w", [0, -r4_louvre_ang, 0], [Wu_cx - r4_post_hx, r4_cup_y, sz],
             [r4_slat_dep, r4_slat_y, r4_slat_thk]),
        ):
            g.n(f"r4_slat_{face}{tier}_stock", "cube", size=dims)
            g.xf(f"r4_slat_{face}{tier}", f"r4_slat_{face}{tier}_stock", r=rot, t=tpos)
            g.mat(f"r4_slat_{face}{tier}_m", f"r4_slat_{face}{tier}", "timber")
            parts.append(f"r4_slat_{face}{tier}_m")

    # 14e. Pitched overhanging slate cap, BUTT-split at its ridge; soffit butts the four post heads.
    r4_cap_hx, r4_cap_hy = 0.40, 0.56
    r4_cap_rt, r4_cap_rise = 0.08, 0.22
    # Seat the soffit on the INNER top edge of each post, so the pitched slate never cuts a post
    # head anywhere across its chamfered width (zero cross-material interpenetration).
    r4_cap_ridge_top = g.let(
        "r4_cap_ridge_top",
        r4_post_z1 + r4_cap_rt + (r4_post_hx - r4_post_a) * r4_cap_rise / r4_cap_hx + BUTT)
    r4_cap_eave_top = g.let("r4_cap_eave_top", r4_cap_ridge_top - r4_cap_rise)

    def make_cupola_cap(rid: str, sign_x: float):
        xr = Wu_cx + sign_x * BUTT
        xe = Wu_cx + sign_x * r4_cap_hx
        zr, ze = r4_cap_ridge_top, r4_cap_eave_top
        y0, y1 = r4_cup_y - r4_cap_hy, r4_cup_y + r4_cap_hy
        if sign_x > 0:
            vs = [[xr, y0, zr], [xe, y0, ze], [xe, y1, ze], [xr, y1, zr],
                  [xr, y0, zr - r4_cap_rt], [xe, y0, ze - r4_cap_rt],
                  [xe, y1, ze - r4_cap_rt], [xr, y1, zr - r4_cap_rt]]
        else:
            vs = [[xe, y0, ze], [xr, y0, zr], [xr, y1, zr], [xe, y1, ze],
                  [xe, y0, ze - r4_cap_rt], [xr, y0, zr - r4_cap_rt],
                  [xr, y1, zr - r4_cap_rt], [xe, y1, ze - r4_cap_rt]]
        fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1], [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
        g.n(rid, "surface", vertices=vs, faces=fs)

    make_cupola_cap("r4_cup_cap_l_r", -1.0)
    make_cupola_cap("r4_cup_cap_r_r", 1.0)
    g.mat("r4_cup_cap_l", "r4_cup_cap_l_r", "slate")
    g.mat("r4_cup_cap_r", "r4_cup_cap_r_r", "slate")
    parts.extend(["r4_cup_cap_l", "r4_cup_cap_r"])

    # 14f. Small turned bronze finial: collar, neck and ball, each butted 0.5 mm to the last.
    r4_fin_z0 = g.let("r4_fin_z0", r4_cap_ridge_top + BUTT)
    sds_cylinder(g, "r4_fin_collar", 0.050, 0.050,
                 at=[Wu_cx, r4_cup_y, r4_fin_z0 + 0.025], axis="z", sides=12, levels=1)
    g.mat("r4_fin_collar_m", "r4_fin_collar", "bronze")
    parts.append("r4_fin_collar_m")
    sds_cylinder(g, "r4_fin_neck", 0.022, 0.10,
                 at=[Wu_cx, r4_cup_y, r4_fin_z0 + 0.100 + BUTT], axis="z", sides=12, levels=1)
    g.mat("r4_fin_neck_m", "r4_fin_neck", "bronze")
    parts.append("r4_fin_neck_m")
    sds_cylinder(g, "r4_fin_ball", 0.038, 0.060,
                 at=[Wu_cx, r4_cup_y, r4_fin_z0 + 0.150 + 2 * BUTT + 0.030],
                 axis="z", sides=12, levels=1)
    g.mat("r4_fin_ball_m", "r4_fin_ball", "bronze")
    parts.append("r4_fin_ball_m")

    # --- 15. Exposed chamfered timber eave rafter tails (both overhanging slopes) -----------------
    r4_raf_n = 9
    r4_raf_r = 0.045
    for tag, sign_x in (("w", -1.0), ("e", 1.0)):
        # A sloped rod's axial reach is r*sin(pitch) in X and r/cos(pitch) in Z at a fixed X:
        # use those true extents to butt the wall face and the slate soffit with 0.5/1 mm gaps.
        r4_raf_din = g.let(f"r4_raf_din_{tag}", Wu_half + r4_raf_r * r4_sin_pitch + BUTT)
        r4_raf_dout = g.let(f"r4_raf_dout_{tag}", Wu_half + eave_oh - 0.10)
        r4_raf_vh = g.let(f"r4_raf_vh_{tag}", r4_raf_r / r4_cos_pitch)
        x_in = g.let(f"r4_raf_xin_{tag}", Wu_cx + sign_x * r4_raf_din)
        x_out = g.let(f"r4_raf_xout_{tag}", Wu_cx + sign_x * r4_raf_dout)
        z_in = g.let(f"r4_raf_zin_{tag}", r4_ridge_z - r4_raf_din * r4_slope - rt - r4_raf_vh + 0.001)
        z_out = g.let(f"r4_raf_zout_{tag}", r4_ridge_z - r4_raf_dout * r4_slope - rt - r4_raf_vh + 0.001)
        for i in range(r4_raf_n):
            yy = g.let(f"r4_raf_y_{tag}{i}",
                       -Lu2 + 0.10 + (2 * Lu2 - 0.20) * ((i + 0.5) / r4_raf_n))
            g.rod(f"r4_rafter_{tag}{i}", [x_in, yy, z_in], [x_out, yy, z_out],
                  r4_raf_r, sides=8, cap="ngon")
            g.mat(f"r4_rafter_{tag}{i}_m", f"r4_rafter_{tag}{i}", "timber")
            parts.append(f"r4_rafter_{tag}{i}_m")

    # --- 16. Five gable purlin ends per gable + chamfered diagonal verge brackets -----------------
    r4_purlin_r = 0.05
    for tag, sy in (("f", -1.0), ("b", 1.0)):
        # Inner tip butts the gable's outer face (no timber/timber overlap with the gable).
        py_in = g.let(f"r4_purlin_yin_{tag}", sy * (Lu2 + BUTT))
        py_out = g.let(f"r4_purlin_yout_{tag}", sy * (Lu2 + gable_oh - 0.10))
        for k in (-2, -1, 0, 1, 2):
            px = g.let(f"r4_purlin_x_{tag}{k}", Wu_cx + k * (Wu_half * 0.55 * 0.5))
            # Deep enough that the verge rods above can sweep the full rake without ever
            # clipping a purlin crown across its 0.10 m width.
            pz = g.let(f"r4_purlin_z_{tag}{k}",
                       r4_ridge_z - abs(k) * (0.55 * gable_rise * 0.5) - rt - 0.21)
            g.rod(f"r4_purlin_{tag}{k}", [px, py_in, pz], [px, py_out, pz],
                  r4_purlin_r, sides=8, cap="ngon")
            g.mat(f"r4_purlin_{tag}{k}_m", f"r4_purlin_{tag}{k}", "timber")
            parts.append(f"r4_purlin_{tag}{k}_m")
        # Verge brackets run just proud of the gable's outer face (0.042 rod radius + 0.5 mm
        # butt) so each is genuinely seated on the gable, not merely hung from the overhang.
        vy = g.let(f"r4_verge_y_{tag}", sy * (Lu2 + 0.042 + BUTT))
        for tag_x, sx in (("l", -1.0), ("r", 1.0)):
            r4_verge_d = g.let(f"r4_verge_d_{tag}{tag_x}", Wu_half + eave_oh - 0.14)
            vx_e = g.let(f"r4_verge_xe_{tag}{tag_x}", Wu_cx + sx * r4_verge_d)
            # A sloped rod's vertical half-extent at a fixed x is r/cos(pitch), not r: seat it
            # 2 mm under the slate soffit and 2 mm over the purlin crowns -- two sound butt bonds,
            # zero same-material merge (no self-intersecting timber prototype).
            vz_e = g.let(f"r4_verge_ze_{tag}{tag_x}", r4_ridge_z - r4_verge_d * r4_slope - rt - 0.055)
            vx_r = g.let(f"r4_verge_xr_{tag}{tag_x}", Wu_cx + sx * 0.10)
            vz_r = g.let(f"r4_verge_zr_{tag}{tag_x}", r4_ridge_z - 0.10 * r4_slope - rt - 0.055)
            g.rod(f"r4_verge_{tag}{tag_x}", [vx_e, vy, vz_e], [vx_r, vy, vz_r],
                  0.042, sides=8, cap="ngon")
            g.mat(f"r4_verge_{tag}{tag_x}_m", f"r4_verge_{tag}{tag_x}", "timber")
            parts.append(f"r4_verge_{tag}{tag_x}_m")

    # --- 17. Timber & forged-iron Schneefang snow guards ------------------------------------------
    r4_sg_up = 0.35                              # metres travelled up-slope from the eave edge
    r4_sg_dx = g.let("r4_sg_dx", r4_sg_up / sqrt(1 + r4_slope * r4_slope))
    r4_sg_br_r = 0.022
    r4_sg_br_h = 0.16
    r4_sg_saddle_h = 0.022
    r4_sg_log_r = 0.05
    r4_sg_n = 5
    for tag, sign_x in (("l", -1.0), ("r", 1.0)):
        r4_sg_dist = g.let(f"r4_sg_dist_{tag}", Wu_half + eave_oh - r4_sg_dx)
        x_log = g.let(f"r4_sg_x_{tag}", Wu_cx + sign_x * r4_sg_dist)
        z_roof = g.let(f"r4_sg_zroof_{tag}", r4_ridge_z - r4_sg_dist * r4_slope)
        z_br_top = g.let(f"r4_sg_btop_{tag}", z_roof + r4_sg_br_h)
        # Saddle butts the bracket head; the log rests tangent on the saddle crown.
        z_saddle_top = g.let(f"r4_sg_stop_{tag}", z_br_top + r4_sg_saddle_h + BUTT)
        z_log = g.let(f"r4_sg_logz_{tag}", z_saddle_top + r4_sg_log_r)
        y_a = g.let(f"r4_sg_ya_{tag}", r4_y0 + 0.30)
        y_b = g.let(f"r4_sg_yb_{tag}", r4_y1 - 0.30)
        g.rod(f"r4_snow_log_{tag}", [x_log, y_a, z_log], [x_log, y_b, z_log],
              r4_sg_log_r, sides=10, cap="ngon")
        g.mat(f"r4_snow_log_{tag}_m", f"r4_snow_log_{tag}", "timber")
        parts.append(f"r4_snow_log_{tag}_m")
        for i in range(r4_sg_n):
            by = g.let(f"r4_sg_by_{tag}{i}", y_a + (y_b - y_a) * ((i + 0.5) / r4_sg_n))
            # The foot seats on the uphill edge of the bracket bore, 0.5 mm off the slate.
            bz0 = g.let(f"r4_sg_bz0_{tag}{i}",
                        r4_ridge_z - (r4_sg_dist - r4_sg_br_r) * r4_slope + BUTT)
            g.rod(f"r4_sg_bracket_{tag}{i}", [x_log, by, bz0], [x_log, by, z_br_top],
                  r4_sg_br_r, sides=12, cap="ngon")
            g.mat(f"r4_sg_bracket_{tag}{i}_m", f"r4_sg_bracket_{tag}{i}", "painted-iron")
            parts.append(f"r4_sg_bracket_{tag}{i}_m")
            g.box(f"r4_sg_saddle_{tag}{i}_r", [0.09, 0.07, r4_sg_saddle_h],
                  [x_log, by, z_br_top + BUTT + r4_sg_saddle_h * 0.5])
            g.mat(f"r4_sg_saddle_{tag}{i}", f"r4_sg_saddle_{tag}{i}_r", "painted-iron")
            parts.append(f"r4_sg_saddle_{tag}{i}")

    # =============================================================================================
    # ROUND 5 ADDITIONS — DEEP-REVEAL WINDOW CRAFT, SHUTTERS & STONE DRESSINGS (ZERO GLASS CLIPS)
    # =============================================================================================
    # Every new part is a single convex solid (box / chamfered FWN box / rotated box).  Iron meets
    # glass across a guaranteed 4 mm air gap, every butt joint is BUTT = 0.5 mm, and the open
    # shutters are swung 90 degrees so they clear all diagonal braces and corner posts.

    R5_FT = 0.04              # matches the iron frame bar thickness in `seat_window`
    MULL_GAP = 0.004          # >= 4 mm clear air between iron mullions and each glass pane
    MULL_W = 0.020            # slim divided-light bar width
    MULL_D = 0.012            # mullion bar depth, perpendicular to the wall plane
    GLASS_HALF = 0.009        # half of the recessed glass thickness (0.018 m)

    # --- 18. GLASS-CLEAR DIVIDED-LIGHT IRON MULLIONS IN ALL 12 WINDOW OPENINGS ---------------------
    # A central vertical bar + a two-piece horizontal transom.  The transom is split at the
    # vertical so the two same-material bars never overlap; every end butts the frame with BUTT.
    for w in windows:
        tag, axis, n = w["tag"], w["axis"], w["normal"]
        cx, cy = w["cx"], w["cy"]
        z_bot, ow, oh = w["z_bot"], w["ow"], w["oh"]
        base = cy if axis == "y" else cx
        plane = base + n * (GLASS_HALF + MULL_GAP + MULL_D * 0.5)
        v_len = oh - 2 * R5_FT - 4 * BUTT
        half_span = (ow - 2 * R5_FT) * 0.5 - 2 * BUTT
        seg_len = half_span - MULL_W * 0.5 - BUTT
        seg_off = (half_span + MULL_W * 0.5 + BUTT) * 0.5
        zc = z_bot + oh * 0.5
        if axis == "y":
            g.box(f"r5_mull_v_{tag}_r", [MULL_W, MULL_D, v_len], [cx, plane, zc])
            for s, side in ((-1, "l"), (1, "r")):
                g.box(f"r5_mull_h_{tag}{side}_r", [seg_len, MULL_D, MULL_W],
                      [cx + s * seg_off, plane, zc])
                g.mat(f"r5_mull_h_{tag}{side}", f"r5_mull_h_{tag}{side}_r", "painted-iron")
                parts.append(f"r5_mull_h_{tag}{side}")
        else:
            g.box(f"r5_mull_v_{tag}_r", [MULL_D, MULL_W, v_len], [plane, cy, zc])
            for s, side in ((-1, "l"), (1, "r")):
                g.box(f"r5_mull_h_{tag}{side}_r", [MULL_D, seg_len, MULL_W],
                      [plane, cy + s * seg_off, zc])
                g.mat(f"r5_mull_h_{tag}{side}", f"r5_mull_h_{tag}{side}_r", "painted-iron")
                parts.append(f"r5_mull_h_{tag}{side}")
        g.mat(f"r5_mull_v_{tag}", f"r5_mull_v_{tag}_r", "painted-iron")
        parts.append(f"r5_mull_v_{tag}")

    # --- 19. PROJECTING MOULDED LIMESTONE SILLS + DRESSED HEAD LINTELS (SIX LOWER WINDOWS) --------
    R5_SILL_H, R5_SILL_D, R5_SILL_OW = 0.085, 0.16, 0.18
    R5_LINTEL_H, R5_LINTEL_D = 0.10, 0.11
    for w in windows:
        if not w["lower"]:
            continue
        tag, axis, n, face = w["tag"], w["axis"], w["normal"], w["face"]
        z_bot, ow, oh = w["z_bot"], w["ow"], w["oh"]
        lateral = w["cx"] if axis == "y" else w["cy"]
        width = ow + R5_SILL_OW
        sill_off = n * (R5_SILL_D * 0.5 + BUTT)
        lint_off = n * (R5_LINTEL_D * 0.5 + BUTT)
        szc = z_bot - R5_SILL_H * 0.5 - BUTT          # sill top butts the opening underside
        lzc = z_bot + oh + R5_LINTEL_H * 0.5 + BUTT   # lintel bottom butts the opening head
        if axis == "y":
            dims_s, at_s = [width, R5_SILL_D, R5_SILL_H], [lateral, face + sill_off, szc]
            dims_l, at_l = [width, R5_LINTEL_D, R5_LINTEL_H], [lateral, face + lint_off, lzc]
        else:
            dims_s, at_s = [R5_SILL_D, width, R5_SILL_H], [face + sill_off, lateral, szc]
            dims_l, at_l = [R5_LINTEL_D, width, R5_LINTEL_H], [face + lint_off, lateral, lzc]
        filleted_box(g, f"r5_sill_{tag}", dims_s, at=at_s,
                     width=0.012, segments=2, mode="fwn")
        g.mat(f"r5_sill_{tag}_m", f"r5_sill_{tag}", "limestone")
        parts.append(f"r5_sill_{tag}_m")
        g.box(f"r5_lintel_{tag}_r", dims_l, at_l)
        g.mat(f"r5_lintel_{tag}", f"r5_lintel_{tag}_r", "limestone")
        parts.append(f"r5_lintel_{tag}")

    # --- 20. FULLY-OPEN PANELLED TIMBER SHUTTERS ON ALL EIGHT UPPER GRANARY WINDOWS ----------------
    # The leaves stand 90 degrees out from the wall (perpendicular), so their lateral footprint
    # is only the 45 mm leaf thickness: they cannot reach any adjacent diagonal brace or post.
    R5_SH_T, R5_SH_PROJ, R5_SH_H_INSET = 0.045, 0.36, 0.10
    R5_SH_LEDGE_T, R5_SH_LEDGE_H = 0.030, 0.05
    R5_SH_STRAP_T, R5_SH_STRAP_H = 0.014, 0.05
    for w in windows:
        if w["lower"]:
            continue
        tag, axis, n, face = w["tag"], w["axis"], w["normal"], w["face"]
        z_bot, ow, oh = w["z_bot"], w["ow"], w["oh"]
        centre = w["cx"] if axis == "y" else w["cy"]
        zc, sh_h = z_bot + oh * 0.5, oh - R5_SH_H_INSET
        proj_centre = face + n * (R5_SH_PROJ * 0.5 + BUTT)
        for s, side in ((-1, "l"), (1, "r")):
            hinge = centre + s * (ow * 0.5 + BUTT)
            lc = hinge + s * R5_SH_T * 0.5
            leaf_out = lc + s * (R5_SH_T * 0.5 + BUTT + R5_SH_LEDGE_T * 0.5)
            leaf_in = lc - s * (R5_SH_T * 0.5 + BUTT + R5_SH_STRAP_T * 0.5)
            if axis == "y":
                g.box(f"r5_sh_leaf_{tag}{side}_r", [R5_SH_T, R5_SH_PROJ, sh_h],
                      [lc, proj_centre, zc])
                for k, dz in enumerate((-sh_h * 0.32, sh_h * 0.32)):
                    g.box(f"r5_sh_ledge_{tag}{side}{k}_r",
                          [R5_SH_LEDGE_T, R5_SH_PROJ * 0.82, R5_SH_LEDGE_H],
                          [leaf_out, proj_centre, zc + dz])
                    g.mat(f"r5_sh_ledge_{tag}{side}{k}",
                          f"r5_sh_ledge_{tag}{side}{k}_r", "timber")
                    parts.append(f"r5_sh_ledge_{tag}{side}{k}")
                    g.box(f"r5_sh_strap_{tag}{side}{k}_r",
                          [R5_SH_STRAP_T, 0.16, R5_SH_STRAP_H],
                          [leaf_in, face + n * 0.085, zc + dz])
                    g.mat(f"r5_sh_strap_{tag}{side}{k}",
                          f"r5_sh_strap_{tag}{side}{k}_r", "painted-iron")
                    parts.append(f"r5_sh_strap_{tag}{side}{k}")
            else:
                g.box(f"r5_sh_leaf_{tag}{side}_r", [R5_SH_PROJ, R5_SH_T, sh_h],
                      [proj_centre, lc, zc])
                for k, dz in enumerate((-sh_h * 0.32, sh_h * 0.32)):
                    g.box(f"r5_sh_ledge_{tag}{side}{k}_r",
                          [R5_SH_PROJ * 0.82, R5_SH_LEDGE_T, R5_SH_LEDGE_H],
                          [proj_centre, leaf_out, zc + dz])
                    g.mat(f"r5_sh_ledge_{tag}{side}{k}",
                          f"r5_sh_ledge_{tag}{side}{k}_r", "timber")
                    parts.append(f"r5_sh_ledge_{tag}{side}{k}")
                    g.box(f"r5_sh_strap_{tag}{side}{k}_r",
                          [0.16, R5_SH_STRAP_T, R5_SH_STRAP_H],
                          [face + n * 0.085, leaf_in, zc + dz])
                    g.mat(f"r5_sh_strap_{tag}{side}{k}",
                          f"r5_sh_strap_{tag}{side}{k}_r", "painted-iron")
                    parts.append(f"r5_sh_strap_{tag}{side}{k}")
            g.mat(f"r5_sh_leaf_{tag}{side}", f"r5_sh_leaf_{tag}{side}_r", "timber")
            parts.append(f"r5_sh_leaf_{tag}{side}")

    # --- 21. ARCHED MILL ENTRANCE: RADIAL DRESSED-STONE VOUSSOIRS + JAMB DRESSINGS -----------------
    # The arch is a half-circle of radius 0.66 m on a 1.56 m straight jamb (see `make_arch_cutter`).
    # Nine radial limestone blocks butt 0.5 mm clear of the opening; 4 stones dress each jamb.
    R5_R_ARCH = 1.32 * 0.5
    R5_Z_ARCH = (z_lo - 0.02) + 1.56
    R5_RING_W, R5_RING_D, R5_N_VOUS = 0.16, 0.13, 9
    R5_RMID = R5_R_ARCH + R5_RING_W * 0.5 + BUTT
    R5_VOUS_Y = -L2 - BUTT - R5_RING_D * 0.5
    R5_TANG = 2 * (R5_R_ARCH + BUTT) * math.sin(math.pi / (2 * R5_N_VOUS)) - 0.010
    for i in range(R5_N_VOUS):
        phi = math.pi * (i + 0.5) / R5_N_VOUS
        vx = door_x + R5_RMID * math.cos(phi)
        vz = R5_Z_ARCH + R5_RMID * math.sin(phi)
        g.n(f"r5_vous{i}_box", "cube", size=[R5_RING_W, R5_RING_D, R5_TANG])
        g.xf(f"r5_vous{i}", f"r5_vous{i}_box", r=[0, -phi, 0], t=[vx, R5_VOUS_Y, vz])
        g.mat(f"r5_vous{i}_m", f"r5_vous{i}", "limestone")
        parts.append(f"r5_vous{i}_m")
    R5_N_JAMB = 4
    R5_JH = (R5_Z_ARCH - z_lo) / R5_N_JAMB
    for s, side in ((-1, "l"), (1, "r")):
        jx = door_x + s * (R5_R_ARCH + R5_RING_W * 0.5 + BUTT)
        for k in range(R5_N_JAMB):
            jz = z_lo + BUTT + R5_JH * (k + 0.5)
            g.box(f"r5_jamb{side}{k}_r", [R5_RING_W, R5_RING_D, R5_JH - 2 * BUTT],
                  [jx, R5_VOUS_Y, jz])
            g.mat(f"r5_jamb{side}{k}", f"r5_jamb{side}{k}_r", "limestone")
            parts.append(f"r5_jamb{side}{k}")

    # --- 22. RECESSED MILL DOOR: VERTICAL PLANK BATTENS + FORGED STRAP HINGES ---------------------
    R5_DOOR_FRONT = (y_f_lo + 0.08) - 0.035
    R5_DOOR_ZC = z_lo + 0.77 + BUTT
    for i, dx in enumerate((-0.48, -0.24, 0.0, 0.24, 0.48)):
        g.box(f"r5_door_batten{i}_r", [0.026, 0.024, 1.50],
              [door_x + dx, R5_DOOR_FRONT - BUTT - 0.012, R5_DOOR_ZC])
        g.mat(f"r5_door_batten{i}", f"r5_door_batten{i}_r", "timber")
        parts.append(f"r5_door_batten{i}")
    R5_BATTEN_FRONT = R5_DOOR_FRONT - BUTT - 0.024
    for i, dz in enumerate((-0.52, 0.52)):
        g.box(f"r5_door_strap{i}_r", [1.12, 0.016, 0.055],
              [door_x + 0.02, R5_BATTEN_FRONT - BUTT - 0.008, R5_DOOR_ZC + dz])
        g.mat(f"r5_door_strap{i}", f"r5_door_strap{i}_r", "painted-iron")
        parts.append(f"r5_door_strap{i}")

    # =============================================================================================
    # ROUND 6 ADDITIONS — VICTORIAN/ALPINE SLUICE-GATE CONTROLS & CHAIKIN-SDS HANDWHEELS
    # =============================================================================================
    # Both mechanisms are strictly OUTSIDE the rotating mill_waterwheel envelope
    # (wheel: y in [-1.22,+1.22], z in [0.40,2.84], x in [3.43,3.93]).  Every new solid either
    # BUTT-seats (0.5 mm) against its neighbour or turns inside a 1.8 mm open bore, so MuJoCo still
    # reports a ~189-degree FREE SPIN with 0 contacts for mill_waterwheel.
    R6_BORE = 0.016
    R6_CLEAR_BORE = R6_BORE + 0.0018          # 1.8 mm open-bore clearance invariant

    # -----------------------------------------------------------------------------------------
    # 23. ELEVATED FLUME SLUICE-GATE ASSEMBLY (y = 1.45: clear of trestle_arm0 at y<=0.98 & wheel)
    # -----------------------------------------------------------------------------------------
    r6_y_gate = g.let("r6_sluice_gate_y", flume_y0 + 1.25)            # = 1.45 m at default length
    r6_side_top = g.let("r6_flume_side_top", z_flume + bt * 0.5 + BUTT + sh)
    r6_post_h = 0.58
    r6_post_top = g.let("r6_guide_post_top", r6_side_top + r6_post_h)
    r6_post_lx = g.let("r6_post_lx", x_flume - fw * 0.5 + bt * 0.5)    # 3.6175 (left side board)
    r6_post_rx = g.let("r6_post_rx", x_flume + fw * 0.5 - bt * 0.5)    # 4.0225 (right side board)

    # 23a. Paired iron channel guide-posts seated on the two flume side boards.
    for tag, px in (("l", r6_post_lx), ("r", r6_post_rx)):
        filleted_box(g, f"r6_guide_post_{tag}", [bt, 0.058, r6_post_h],
                     at=[px, r6_y_gate, r6_side_top + r6_post_h * 0.5],
                     width=0.004, segments=2, mode="fwn")
        g.mat(f"r6_guide_post_{tag}_m", f"r6_guide_post_{tag}", "painted-iron")
        parts.append(f"r6_guide_post_{tag}_m")

    # 23b. Horizontal iron yoke, BUTT-split around the open-bore bronze threaded nut/gland.
    r6_gland_r = 0.046
    r6_yoke_h = 0.05
    r6_yoke_z0 = g.let("r6_yoke_z0", r6_post_top + BUTT)
    r6_yoke_zc = g.let("r6_yoke_zc", r6_yoke_z0 + r6_yoke_h * 0.5)
    r6_yoke_x0 = g.let("r6_yoke_x0", r6_post_lx - 0.032)
    r6_yoke_x1 = g.let("r6_yoke_x1", r6_post_rx + 0.032)
    r6_yoke_l_hi = g.let("r6_yoke_l_hi", x_flume - r6_gland_r - BUTT)
    r6_yoke_r_lo = g.let("r6_yoke_r_lo", x_flume + r6_gland_r + BUTT)
    for tag, xa, xb in (("l", r6_yoke_x0, r6_yoke_l_hi), ("r", r6_yoke_r_lo, r6_yoke_x1)):
        g.box(f"r6_yoke_{tag}_r", [xb - xa, 0.050, r6_yoke_h],
              [(xa + xb) * 0.5, r6_y_gate, r6_yoke_zc])
        g.mat(f"r6_yoke_{tag}", f"r6_yoke_{tag}_r", "painted-iron")
        parts.append(f"r6_yoke_{tag}")

    # Bored bronze nut/gland: the rising stem turns inside the 1.8 mm-clear open bore.
    bored_collar(g, "r6_flume_gland", r6_gland_r, R6_CLEAR_BORE, 0.10,
                 at=[x_flume, r6_y_gate, r6_yoke_zc], axis="z", sides=24, bevel=0.004)
    g.mat("r6_flume_gland_m", "r6_flume_gland", "bronze")
    parts.append("r6_flume_gland_m")

    # 23c. Sliding oak & iron-strapped sluice paddle, 0.5 mm clear of the flume bottom & side walls.
    r6_pad_w = g.let("r6_pad_w", fw - 2 * bt - 2 * BUTT)              # channel inner width - 2 BUTT
    r6_pad_z0 = g.let("r6_pad_z0", z_flume + bt * 0.5 + BUTT)
    r6_pad_z1 = g.let("r6_pad_z1", r6_pad_z0 + 0.24)
    filleted_box(g, "r6_sluice_paddle", [r6_pad_w, 0.060, 0.24],
                 at=[x_flume, r6_y_gate, (r6_pad_z0 + r6_pad_z1) * 0.5],
                 width=0.006, segments=2, mode="fwn")
    g.mat("r6_sluice_paddle_m", "r6_sluice_paddle", "timber")
    parts.append("r6_sluice_paddle_m")
    r6_strap_y = g.let("r6_strap_y", r6_y_gate + 0.030 + BUTT + 0.006)
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        g.box(f"r6_pad_strap_{tag}_r", [0.042, 0.012, 0.20],
              [x_flume + sx * 0.11, r6_strap_y, (r6_pad_z0 + r6_pad_z1) * 0.5])
        g.mat(f"r6_pad_strap_{tag}", f"r6_pad_strap_{tag}_r", "painted-iron")
        parts.append(f"r6_pad_strap_{tag}")

    # 23d. Vertical rising steel stem: butts the paddle head, turns in the gland bore, tops the wheel.
    r6_wheel_z = g.let("r6_flume_wheel_z", r6_yoke_zc + r6_yoke_h * 0.5 + 0.22)
    g.rod("r6_sluice_stem", [x_flume, r6_y_gate, r6_pad_z1 + BUTT],
          [x_flume, r6_y_gate, r6_wheel_z + 0.04], R6_BORE, sides=12, cap="ngon")
    g.mat("r6_sluice_stem_m", "r6_sluice_stem", "steel")
    parts.append("r6_sluice_stem_m")

    # 23e. Turned horizontal Chaikin-SDS (limit=1) 4-spoke iron handwheel (r = 0.22 m).
    r6_fw_r = 0.22
    r6_fw_sec = [
        [0.190, -0.010], [0.202, -0.014], [0.214, -0.010],
        [r6_fw_r, 0.0], [0.214, 0.010], [0.202, 0.014], [0.190, 0.010],
    ]
    g.annulus("r6_flume_wheel_rim_cage", r6_fw_sec, sides=32)
    g.crease("r6_flume_wheel_rim_cr", "r6_flume_wheel_rim_cage", sharpness=3.2, min_angle=28)
    g.subdivide("r6_flume_wheel_rim_sds", "r6_flume_wheel_rim_cr", levels=1,
                creaseMethod="chaikin", limit=1, limit_normals=1)
    g.xf("r6_flume_wheel_rim", "r6_flume_wheel_rim_sds", t=[x_flume, r6_y_gate, r6_wheel_z])
    g.rod("r6_flume_wheel_spoke_proto", [0.040, 0, 0], [0.195, 0, 0], 0.013, sides=8, cap="ngon")
    g.ring("r6_flume_wheel_spokes_local", "r6_flume_wheel_spoke_proto", 4, math.pi * 0.5)
    g.xf("r6_flume_wheel_spokes", "r6_flume_wheel_spokes_local", t=[x_flume, r6_y_gate, r6_wheel_z])
    bored_collar(g, "r6_flume_wheel_hub", 0.045, R6_CLEAR_BORE, 0.05,
                 at=[x_flume, r6_y_gate, r6_wheel_z], axis="z", sides=20, bevel=0.003)
    g.join("sluice_gate_handle", "r6_flume_wheel_rim", "r6_flume_wheel_spokes", "r6_flume_wheel_hub")
    g.mat("sluice_gate_handle_m", "sluice_gate_handle", "painted-iron")
    parts.append("sluice_gate_handle_m")

    # 23f. Post-mesh 0x8007 hex bolts on the yoke + graduation gauge ticks on the left guide-post.
    #      Each detail's surface is a DEDICATED thin host that is NOT appended to `parts` (a mesh used
    #      both as a part and as a detail surface is exported twice -> false buried-duplicate flags).
    for tag, xa, xb in (("l", r6_yoke_x0, r6_yoke_l_hi), ("r", r6_yoke_r_lo, r6_yoke_x1)):
        g.box(f"r6_yoke_bolt_seat_{tag}_r", [xb - xa, 0.040, 0.004],
              [(xa + xb) * 0.5, r6_y_gate, r6_yoke_z0 + r6_yoke_h + 0.002 + BUTT])
        g.points(f"r6_yoke_bolt_pts_{tag}",
                 [[xa + 0.045, r6_y_gate, r6_yoke_z0 + r6_yoke_h + 0.004 + 2 * BUTT],
                  [xb - 0.045, r6_y_gate, r6_yoke_z0 + r6_yoke_h + 0.004 + 2 * BUTT]])
        g.fasteners(f"r6_yoke_bolts_{tag}", f"r6_yoke_bolt_seat_{tag}_r", f"r6_yoke_bolt_pts_{tag}",
                    head="hex", radius=0.010, height=0.006, slot="steel")
        parts.append(f"r6_yoke_bolts_{tag}")
    g.box("r6_gauge_strip_r", [0.004, 0.024, 0.44],
          [r6_post_lx - bt * 0.5 - 0.004, r6_y_gate, (r6_side_top + r6_post_top) * 0.5])
    g.guide("r6_slider_gauge_curve",
            [r6_post_lx - bt * 0.5 - 0.0065, r6_y_gate, r6_side_top + 0.05],
            [r6_post_lx - bt * 0.5 - 0.0065, r6_y_gate, r6_post_top - 0.05])
    g.ticks("r6_slider_gauge", "r6_gauge_strip_r", "r6_slider_gauge_curve",
            count=9, major=3, length=0.018, majorLength=0.030, width=0.004,
            depth=0.002, slot="bronze")
    parts.append("r6_slider_gauge")

    # -----------------------------------------------------------------------------------------
    # 24. LOWER WHEEL-RACE SLUICE PEDESTAL & 5-SPOKE SDS CONTROL VALVE (x=4.25, y=1.65)
    # -----------------------------------------------------------------------------------------
    r6_valve_x = g.let("r6_valve_x", x_ped)      # W2 + 1.15 = 4.25
    r6_valve_y = 1.65                            # clear of wheel y<=1.22 and pedestal at y=0
    r6_vz0 = g.let("r6_valve_stand_z0", 0.24 + BUTT)
    r6_vz1 = g.let("r6_valve_stand_z1", 1.18)
    r6_vz_a = g.let("r6_vz_a", r6_vz0 + 0.26)
    r6_vz_b = g.let("r6_vz_b", r6_vz1 - 0.10)

    # 24a. Cast Chaikin-SDS (limit=1) tapered iron valve stand grounded on the race floor.
    #      Solid lathed frustum (r=0 poles) translated onto the race floor at (x_ped, y=1.65).
    g.lathe("r6_valve_stand_cage", [
        [0.0, r6_vz0], [0.17, r6_vz0], [0.165, r6_vz_a],
        [0.11, r6_vz_b], [0.095, r6_vz1], [0.0, r6_vz1],
    ], sides=16)
    g.crease("r6_valve_stand_cr", "r6_valve_stand_cage", sharpness=3.2, min_angle=30)
    g.subdivide("r6_valve_stand_sds", "r6_valve_stand_cr", levels=1,
                creaseMethod="chaikin", limit=1, limit_normals=1)
    g.xf("r6_valve_stand", "r6_valve_stand_sds", t=[r6_valve_x, r6_valve_y, 0])
    g.mat("r6_valve_stand_m", "r6_valve_stand", "patina")
    parts.append("r6_valve_stand_m")

    # 24b. Bronze gland collar seated on the stand head, carrying a horizontal steel shaft.
    r6_shaft_z = g.let("r6_valve_shaft_z", r6_vz1 + 0.055 + BUTT)
    bored_collar(g, "r6_valve_gland", 0.055, R6_CLEAR_BORE, 0.10,
                 at=[r6_valve_x, r6_valve_y, r6_shaft_z], axis="x", sides=20, bevel=0.004)
    g.mat("r6_valve_gland_m", "r6_valve_gland", "bronze")
    parts.append("r6_valve_gland_m")
    g.rod("r6_valve_shaft", [r6_valve_x - 0.05, r6_valve_y, r6_shaft_z],
          [r6_valve_x + 0.20, r6_valve_y, r6_shaft_z], R6_BORE, sides=12, cap="ngon")
    g.mat("r6_valve_shaft_m", "r6_valve_shaft", "steel")
    parts.append("r6_valve_shaft_m")

    # 24c. Turned Chaikin-SDS (limit=1) 5-spoke VERTICAL iron handwheel (r = 0.24 m).
    r6_vw_r = 0.24
    r6_vw_sec = [
        [0.208, -0.011], [0.221, -0.016], [0.234, -0.011],
        [r6_vw_r, 0.0], [0.234, 0.011], [0.221, 0.016], [0.208, 0.011],
    ]
    g.annulus("r6_valve_wheel_rim_cage", r6_vw_sec, sides=32)
    g.crease("r6_valve_wheel_rim_cr", "r6_valve_wheel_rim_cage", sharpness=3.2, min_angle=28)
    g.subdivide("r6_valve_wheel_rim_sds", "r6_valve_wheel_rim_cr", levels=1,
                creaseMethod="chaikin", limit=1, limit_normals=1)
    r6_vw_x = g.let("r6_valve_wheel_x", r6_valve_x + 0.18)
    g.xf("r6_valve_wheel_rim", "r6_valve_wheel_rim_sds", r=X_ROT,
         t=[r6_vw_x, r6_valve_y, r6_shaft_z])
    g.rod("r6_valve_wheel_spoke_proto", [0.042, 0, 0], [0.214, 0, 0], 0.014, sides=8, cap="ngon")
    g.ring("r6_valve_wheel_spokes_local", "r6_valve_wheel_spoke_proto", 5, math.pi * 2.0 / 5.0)
    g.xf("r6_valve_wheel_spokes", "r6_valve_wheel_spokes_local", r=X_ROT,
         t=[r6_vw_x, r6_valve_y, r6_shaft_z])
    #      Named "bore_boss" (NOT wheel_hub) so mujoco_bell_test's rotor regex never captures it.
    bored_collar(g, "r6_valve_bore_boss", 0.050, R6_CLEAR_BORE, 0.05,
                 at=[r6_vw_x, r6_valve_y, r6_shaft_z], axis="x", sides=20, bevel=0.003)
    g.join("r6_valve_handle", "r6_valve_wheel_rim", "r6_valve_wheel_spokes", "r6_valve_bore_boss")
    g.mat("r6_valve_handle_m", "r6_valve_handle", "painted-iron")
    parts.append("r6_valve_handle_m")

    # 24d. Post-SDS 0x8007 hex bolt circle on the bronze valve gland (dedicated non-part host strip).
    g.n("r6_valve_bolt_seat_ring", "cylinder", radius=0.050, depth=0.004, sides=16, cap="quad")
    g.xf("r6_valve_bolt_seat", "r6_valve_bolt_seat_ring", r=X_ROT,
         t=[r6_valve_x + 0.052, r6_valve_y, r6_shaft_z])
    g.outline("r6_valve_bolt_circle", at=[r6_valve_x + 0.055, r6_valve_y, r6_shaft_z],
              r=X_ROT, shape="circle", radius=0.041, sides=12)
    g.fasteners("r6_valve_gland_bolts", "r6_valve_bolt_seat", "r6_valve_bolt_circle",
                head="hex", radius=0.008, height=0.005, count=8, seed=11, reach=0.10)
    parts.append("r6_valve_gland_bolts")

    # =============================================================================================
    # ROUND 7 ADDITIONS — FORGED IRONWORK, SDS LANTERN SCONCES & PATINA EAVE GUTTERS
    # =============================================================================================
    # Every new solid is either BUTT-seated (<= 2 mm) against the masonry / timber or stands fully
    # clear of the rotating mill_waterwheel envelope (x in [3.43,3.93], y in [-1.22,1.22],
    # z in [0.40,2.84]).  MuJoCo therefore still reports a genuine free spin with 0 contacts and
    # zero cross-material / buried clips.
    R7_AIR = 0.005                       # lantern glass-to-iron air gap (> required 4 mm)

    # --- 25. TWIN FORGED-IRON & TURNED CHAIKIN-SDS (limit=1) WALL LANTERN SCONCES ----------------
    # The arched portal spans x in [-1.56,-0.24] (voussoirs to [-1.72,-0.08]) and the lower front
    # window x in [0.83,1.87] (dressings to [0.74,1.96]).  The sconces sit in the two genuine clear
    # masonry piers at x = -2.24 and x = +0.34, far from quoins, door, window and shutters.
    R7_LAN_GLASS_R = 0.068
    R7_LAN_CAGE_R = 0.098
    R7_LAN_MULL_R = 0.006
    R7_LAN_GLASS_H = 0.200
    R7_LAN_CAP_R = 0.115
    R7_LAN_CAP_H = 0.045

    for tag, lx in (("L", -2.24), ("R", 0.34)):
        lz = g.let(f"r7_lan_z_{tag}", z_lo + 1.60)
        ly = g.let(f"r7_lan_y_{tag}", -L2 - 0.34)
        lan_iron = []
        # 25a. Wall backplate, BUTT (0.5 mm) seated against the chipped-limestone front wall.
        filleted_box(g, f"r7_lan_plate_{tag}", [0.17, 0.018, 0.45],
                     at=[lx, -L2 - BUTT - 0.009, lz - 0.06], width=0.005, segments=2, mode="fwn")
        g.mat(f"r7_lan_plate_{tag}_m", f"r7_lan_plate_{tag}", "painted-iron")
        lan_iron.append(f"r7_lan_plate_{tag}_m")
        arm_y0 = g.let(f"r7_lan_arm_y0_{tag}", -L2 - 0.018 - BUTT)
        # 25b. Lantern cap / base datums: each turned casting clears the glass core by 5 mm.
        base_z = g.let(f"r7_lan_base_z_{tag}",
                       lz - R7_LAN_GLASS_H * 0.5 - R7_AIR - R7_LAN_CAP_H * 0.5)
        cap_z = g.let(f"r7_lan_cap_z_{tag}",
                      lz + R7_LAN_GLASS_H * 0.5 + R7_AIR + R7_LAN_CAP_H * 0.5)
        base_bot = g.let(f"r7_lan_base_bot_{tag}", base_z - R7_LAN_CAP_H * 0.5)
        # 25c. Cantilevered square-iron arm: butts the backplate, stops directly UNDER the base.
        arm_z = g.let(f"r7_lan_arm_z_{tag}", base_bot - 0.012 - BUTT)
        g.rod(f"r7_lan_arm_{tag}", [lx, arm_y0, arm_z], [lx, ly, arm_z], 0.012, sides=8, cap="ngon")
        g.mat(f"r7_lan_arm_{tag}_m", f"r7_lan_arm_{tag}", "painted-iron")
        lan_iron.append(f"r7_lan_arm_{tag}_m")
        # 25d. Diagonal scroll brace: lower foot butts the backplate, upper foot butts the arm.
        g.rod(f"r7_lan_brace_{tag}",
              [lx, arm_y0, lz - 0.27],
              [lx, ly + 0.10, arm_z - 0.012 - R7_LAN_MULL_R - BUTT],
              0.008, sides=6, cap="ngon")
        g.mat(f"r7_lan_brace_{tag}_m", f"r7_lan_brace_{tag}", "painted-iron")
        lan_iron.append(f"r7_lan_brace_{tag}_m")
        # 25e. Turned Chaikin-SDS (limit=1) octagonal cap & base — the classic lantern casting.
        sds_cylinder(g, f"r7_lan_base_{tag}", R7_LAN_CAP_R, R7_LAN_CAP_H,
                     at=[lx, ly, base_z], axis="z", sides=8, levels=1)
        g.mat(f"r7_lan_base_{tag}_m", f"r7_lan_base_{tag}", "painted-iron")
        lan_iron.append(f"r7_lan_base_{tag}_m")
        sds_cylinder(g, f"r7_lan_cap_{tag}", R7_LAN_CAP_R, R7_LAN_CAP_H,
                     at=[lx, ly, cap_z], axis="z", sides=8, levels=1)
        g.mat(f"r7_lan_cap_{tag}_m", f"r7_lan_cap_{tag}", "bronze")
        lan_iron.append(f"r7_lan_cap_{tag}_m")
        # 25f. Eight slim corner cage mullions, each butting cap and base with 0.5 mm seats.
        mz0 = g.let(f"r7_lan_mz0_{tag}", base_z + R7_LAN_CAP_H * 0.5 + BUTT)
        mz1 = g.let(f"r7_lan_mz1_{tag}", cap_z - R7_LAN_CAP_H * 0.5 - BUTT)
        for k in range(8):
            a = math.pi * 0.25 * k + math.pi * 0.125
            mx = lx + R7_LAN_CAGE_R * math.cos(a)
            my = ly + R7_LAN_CAGE_R * math.sin(a)
            g.rod(f"r7_lan_mull_{tag}{k}", [mx, my, mz0], [mx, my, mz1],
                  R7_LAN_MULL_R, sides=6, cap="ngon")
            g.mat(f"r7_lan_mull_{tag}{k}_m", f"r7_lan_mull_{tag}{k}", "painted-iron")
            lan_iron.append(f"r7_lan_mull_{tag}{k}_m")
        g.join(f"r7_lan_iron_{tag}", *lan_iron)
        parts.append(f"r7_lan_iron_{tag}")
        # 25g. Inner faceted warm-amber (opal = lit lamp glass) lantern core.  24 mm radial and
        #      5 mm vertical air clearance from every iron frame member => zero MuJoCo clips.
        g.n(f"r7_lan_glass_{tag}_stock", "cylinder",
            radius=R7_LAN_GLASS_R, depth=R7_LAN_GLASS_H, sides=8, cap="ngon")
        g.xf(f"r7_lan_glass_{tag}", f"r7_lan_glass_{tag}_stock", t=[lx, ly, lz])
        g.mat(f"r7_lan_glass_{tag}_m", f"r7_lan_glass_{tag}", "opal")
        parts.append(f"r7_lan_glass_{tag}_m")
        # 25h. Thin bronze seating disc: bonds the glass to the cast base with 0.5 mm seats,
        #      preserving the required >= 4 mm glass-to-IRON air clearance (audit stays joined).
        g.n(f"r7_lan_seat_{tag}_stock", "cylinder", radius=0.085, depth=0.004,
            sides=8, cap="quad")
        g.xf(f"r7_lan_seat_{tag}", f"r7_lan_seat_{tag}_stock",
             t=[lx, ly, lz - R7_LAN_GLASS_H * 0.5 - 0.0025])
        g.mat(f"r7_lan_seat_{tag}_m", f"r7_lan_seat_{tag}", "bronze")
        parts.append(f"r7_lan_seat_{tag}_m")

    # --- 26. EIGHT FORGED WROUGHT-IRON WALL TIE-PLATE ANCHORS (MAUERANKER) -----------------------
    # X-shaped flat iron bars with a turned central boss and a driven pin wedge, 0.5 mm butt-seated
    # against clear lower masonry bays on the Front (-Y), West (-X) and Rear (+Y) facades.
    R7_ANCH_ARM, R7_ANCH_HW, R7_ANCH_THK = 0.20, 0.032, 0.016
    R7_ANCH_BOSS_R, R7_ANCH_BOSS_H = 0.042, 0.020

    def r7_plus_profile(a, b):
        raw = [(-b, -a), (b, -a), (b, -b), (a, -b), (a, b), (b, b),
               (b, a), (-b, a), (-b, b), (-a, b), (-a, -b), (-b, -b)]
        ca, sa = math.cos(math.pi * 0.25), math.sin(math.pi * 0.25)
        return [[round(x * ca - y * sa, 6), round(x * sa + y * ca, 6)] for x, y in raw]

    r7_x_local = r7_plus_profile(R7_ANCH_ARM, R7_ANCH_HW)

    def r7_anchor(tag, wall, lateral, zc):
        prof = [[round(lateral + x, 6), round(zc + y, 6)] for x, y in r7_x_local]
        if wall == "front":
            extrude_y(g, f"r7_anch_{tag}", prof, R7_ANCH_THK, -L2 - BUTT)
            g.mat(f"r7_anch_{tag}_m", f"r7_anch_{tag}", "painted-iron")
            parts.append(f"r7_anch_{tag}_m")
            bx, by, bz = lateral, -L2 - BUTT - R7_ANCH_THK - BUTT - R7_ANCH_BOSS_H * 0.5, zc
            ax, az = lateral, zc
            ay0 = by - R7_ANCH_BOSS_H * 0.5 - BUTT
            ay1 = ay0 - 0.030
            p0, p1 = [ax, ay0, az], [ax, ay1, az]
        elif wall == "rear":
            extrude_y(g, f"r7_anch_{tag}", prof, R7_ANCH_THK, L2 + BUTT + R7_ANCH_THK)
            g.mat(f"r7_anch_{tag}_m", f"r7_anch_{tag}", "painted-iron")
            parts.append(f"r7_anch_{tag}_m")
            bx, by, bz = lateral, L2 + BUTT + R7_ANCH_THK + BUTT + R7_ANCH_BOSS_H * 0.5, zc
            ax, az = lateral, zc
            ay0 = by + R7_ANCH_BOSS_H * 0.5 + BUTT
            ay1 = ay0 + 0.030
            p0, p1 = [ax, ay0, az], [ax, ay1, az]
        else:  # west (-X) wall: profile is in (y, z)
            extrude_x(g, f"r7_anch_{tag}", prof, R7_ANCH_THK, -W2 - BUTT - R7_ANCH_THK)
            g.mat(f"r7_anch_{tag}_m", f"r7_anch_{tag}", "painted-iron")
            parts.append(f"r7_anch_{tag}_m")
            bx, by, bz = -W2 - BUTT - R7_ANCH_THK - BUTT - R7_ANCH_BOSS_H * 0.5, lateral, zc
            ax, az = bx - R7_ANCH_BOSS_H * 0.5 - BUTT, zc
            p0, p1 = [ax, lateral, az], [ax - 0.030, lateral, az]
        baxis = "x" if wall == "west" else "y"
        sds_cylinder(g, f"r7_anch_boss_{tag}", R7_ANCH_BOSS_R, R7_ANCH_BOSS_H,
                     at=[bx, by, bz], axis=baxis, sides=10, levels=1)
        g.mat(f"r7_anch_boss_{tag}_m", f"r7_anch_boss_{tag}", "painted-iron")
        parts.append(f"r7_anch_boss_{tag}_m")
        g.rod(f"r7_anch_pin_{tag}", p0, p1, 0.009, sides=6, cap="ngon")
        g.mat(f"r7_anch_pin_{tag}_m", f"r7_anch_pin_{tag}", "painted-iron")
        parts.append(f"r7_anch_pin_{tag}_m")

    r7_anchor_z = g.let("r7_anchor_z", z_lo + 0.45)
    for tag, wall, lat in (("ff", "front", -2.24), ("fr", "front", 2.35),
                           ("wf", "west", -2.65), ("wm", "west", 0.0), ("wr", "west", 2.65),
                           ("rl", "rear", -2.30), ("rm", "rear", 0.0), ("rr", "rear", 2.30)):
        r7_anchor(tag, wall, lat, r7_anchor_z)

    # --- 27. WEATHERED PATINA-COPPER EAVE GUTTER & CORNER DOWNSPOUT (Dachrinne / Fallrohr) -------
    # Trough hangs just outboard of the west slate eave, 0.5 mm clear of the slate soffit on forged
    # hooks; the rear-west corner downspout drops past three wall-clamped collars to a splash elbow.
    r7_eave_soffit = g.let("r7_eave_soffit", r4_ridge_z - (Wu_half + eave_oh) * r4_slope - rt)
    r7_gut_x = g.let("r7_gut_x", Wu_cx - (Wu_half + eave_oh) - 0.06)
    r7_gut_z = g.let("r7_gut_z", r7_eave_soffit - 0.125)      # trough floor
    r7_gut_top = g.let("r7_gut_top", r7_gut_z + 0.090)
    gx0 = g.let("r7_gut_x0", r7_gut_x - 0.070)
    gx1 = g.let("r7_gut_x1", r7_gut_x + 0.070)
    ix0 = g.let("r7_gut_ix0", gx0 + 0.012)
    ix1 = g.let("r7_gut_ix1", gx1 - 0.012)
    gutter_prof = [
        [gx0, r7_gut_z], [gx1, r7_gut_z], [gx1, r7_gut_top], [ix1, r7_gut_top],
        [ix1, r7_gut_z + 0.012], [ix0, r7_gut_z + 0.012], [ix0, r7_gut_top], [gx0, r7_gut_top],
    ]
    r7_gut_rear = g.let("r7_gut_rear", Lu2 + gable_oh - 0.08)
    r7_gut_front = g.let("r7_gut_front", -Lu2 - gable_oh + 0.08)
    extrude_y(g, "r7_gutter", gutter_prof,
              g.let("r7_gut_len", r7_gut_rear - r7_gut_front), r7_gut_rear)
    g.mat("r7_gutter_m", "r7_gutter", "patina")
    parts.append("r7_gutter_m")

    # Forged gutter hooks: L-sectional straps under the eave fascia, clear of every rafter tail.
    r7_hook_top = g.let("r7_hook_top", r7_eave_soffit + BUTT)
    hook_prof = [
        [gx1 + 0.010, r7_gut_z], [gx1 + 0.022, r7_gut_z],
        [gx1 + 0.022, r7_hook_top], [gx1 + 0.010, r7_hook_top],
        [gx1 + 0.010, r7_gut_top - 0.003], [gx1 + 0.001, r7_gut_top - 0.003],
        [gx1 + 0.001, r7_gut_top - 0.015], [gx1 + 0.010, r7_gut_top - 0.015],
    ]
    for i in range(7):
        hy = g.let(f"r7_hook_y{i}", -3.8 + 7.6 * i / 6.0)
        extrude_y(g, f"r7_hook{i}", hook_prof, 0.030, hy + 0.015)
        g.mat(f"r7_hook{i}_m", f"r7_hook{i}", "painted-iron")
        parts.append(f"r7_hook{i}_m")

    # Corner downspout: vertical patina pipe + gutter outlet + curved splash elbow (one assembly).
    # The upper granary overhangs the west wall by 0.14 m, so the pipe must stand clear of x = Wu_min.
    r7_pipe_x = g.let("r7_pipe_x", Wu_min - 0.08)
    r7_pipe_y = g.let("r7_pipe_y", 3.00)
    g.rod("r7_downspout_main", [r7_pipe_x, r7_pipe_y, 0.65],
          [r7_pipe_x, r7_pipe_y, r7_gut_z], 0.042, sides=12, cap="ngon")
    g.rod("r7_downspout_outlet", [ix0 + 0.006, r7_pipe_y, r7_gut_z - 0.035 - BUTT],
          [r7_pipe_x - 0.042 - 0.001, r7_pipe_y, r7_gut_z - 0.035 - BUTT],
          0.035, sides=10, cap="ngon")
    g.rod("r7_downspout_elbow", [r7_pipe_x - 0.042 - 0.001, r7_pipe_y, 0.65],
          [r7_pipe_x - 0.23, r7_pipe_y, 0.65], 0.035, sides=10, cap="ngon")
    g.join("r7_downspout", "r7_downspout_main", "r7_downspout_outlet", "r7_downspout_elbow")
    g.mat("r7_downspout_m", "r7_downspout", "patina")
    parts.append("r7_downspout_m")
    # Dressed stone splash pad under the elbow: butts the plinth edge and catches the discharge,
    # so the elbow is genuinely seated rather than a hanging shoe (zero pgm dangling flags).
    r7_pad_x0 = g.let("r7_pad_x0", r7_pipe_x - 0.28)
    r7_pad_x1 = g.let("r7_pad_x1", -W2 - 0.14 - BUTT)
    g.box("r7_splash_pad_r", [r7_pad_x1 - r7_pad_x0, 0.16, 0.6145],
          [(r7_pad_x0 + r7_pad_x1) * 0.5, r7_pipe_y, 0.6145 * 0.5])
    g.mat("r7_splash_pad", "r7_splash_pad_r", "limestone")
    parts.append("r7_splash_pad")

    # Three iron pipe-clamp collars: open bore clears the 42 mm pipe, each with a butt-seated
    # strap reaching the clean west masonry face (no windows, quoins or anchors at y = 3.00).
    r7_clamp_outer = 0.052
    r7_clamp_x0 = g.let("r7_clamp_x0", r7_pipe_x + r7_clamp_outer + BUTT)
    for i, cz in enumerate((1.20, 2.90, 4.60)):
        # The top collar seats on the overhanging upper granary (x = Wu_min); the lower two
        # seat on the lower stone wall (x = -W2).  Neither strap may enter the other's wall.
        r7_clamp_x1 = g.let(f"r7_clamp_x1_{i}", (Wu_min if i == 2 else -W2) - BUTT)
        bored_collar(g, f"r7_clamp{i}_ring", r7_clamp_outer, 0.042 + BUTT, 0.030,
                     at=[r7_pipe_x, r7_pipe_y, cz], axis="z", sides=16, bevel=0.002)
        g.mat(f"r7_clamp{i}_ring_m", f"r7_clamp{i}_ring", "painted-iron")
        g.box(f"r7_clamp{i}_strap_r", [r7_clamp_x1 - r7_clamp_x0, 0.030, 0.020],
              [(r7_clamp_x0 + r7_clamp_x1) * 0.5, r7_pipe_y, cz])
        g.mat(f"r7_clamp{i}_strap", f"r7_clamp{i}_strap_r", "painted-iron")
        g.join(f"r7_clamp{i}_m", f"r7_clamp{i}_ring_m", f"r7_clamp{i}_strap")
        parts.append(f"r7_clamp{i}_m")

    # --- 28. FORGED-IRON FLUME TIE-CLAMPS / HOOPS ----------------------------------------------
    # Three U-straps wrap the outer sides & underside of the east launder at y = 0.55, 2.05, 3.25,
    # strictly clear of the trestle arms (y = 0.90, 2.90), sluice gate (y = 1.45) and the wheel.
    R7_HOOP_T, R7_HOOP_YW = 0.018, 0.050
    r7_hoop_out = fw * 0.5
    for i, hy in enumerate((0.55, 2.05, 3.25)):
        r7_bw = g.let(f"r7_hoop_bw{i}", 2 * (r7_hoop_out + BUTT + R7_HOOP_T))
        r7_bz = g.let(f"r7_hoop_bz{i}", z_flume - bt * 0.5 - BUTT - R7_HOOP_T * 0.5)
        g.box(f"r7_hoop_bottom{i}_r", [r7_bw, R7_HOOP_YW, R7_HOOP_T], [x_flume, hy, r7_bz])
        g.mat(f"r7_hoop_bottom{i}", f"r7_hoop_bottom{i}_r", "painted-iron")
        parts.append(f"r7_hoop_bottom{i}")
        r7_sx = g.let(f"r7_hoop_sx{i}", r7_hoop_out + BUTT + R7_HOOP_T * 0.5)
        r7_sz0 = g.let(f"r7_hoop_sz0{i}", r7_bz + R7_HOOP_T * 0.5)
        r7_sz1 = g.let(f"r7_hoop_sz1{i}", z_flume + bt * 0.5 + BUTT + sh)
        for side, sgn in (("l", -1.0), ("r", 1.0)):
            g.box(f"r7_hoop_{side}{i}_r", [R7_HOOP_T, R7_HOOP_YW, r7_sz1 - r7_sz0],
                  [x_flume + sgn * r7_sx, hy, (r7_sz0 + r7_sz1) * 0.5])
            g.mat(f"r7_hoop_{side}{i}", f"r7_hoop_{side}{i}_r", "painted-iron")
            parts.append(f"r7_hoop_{side}{i}")

    # =============================================================================================
    # ROUND 8 ADDITIONS — MILL-YARD STORYTELLING: CARVED MILLSTONE, TAILRACE FOOTBRIDGE,
    #                     ENTRY HANDRAILS & STAVED RAIN BARREL
    # =============================================================================================
    # The complete mill_waterwheel rotation zone (y in [-1.25,+1.25], x in [3.43,3.93],
    # z in [0.40,2.84]) is kept 100% clear.  Every new solid is either on the west side
    # (x <= -3.24), south of y = -2.10, or on the front entry steps (y <= -3.89,
    # x in [-1.70,-0.10]).  All new nodes BUTT-seat within 0.5-2 mm so MuJoCo keeps reporting
    # the genuine ~189.7-degree FREE SPIN with 0 contacts, 0 cross-material clips and 0 buried.

    # --- 29. SPARE CARVED LIMESTONE MILLSTONE (Mühlstein) AGAINST THE WEST PLINTH ----------------
    # A free-standing open-bore annular grinding stone propped upright on a timber chock in the
    # clear lower west masonry pier (the two window dressings stop at y=-0.85 / start at y=+0.85
    # and the gen-7 west X-anchor sits at y=0, x > -3.14).  Node names deliberately contain
    # neither "wheel" nor "ring", so mujoco_bell_test keeps testing `mill_waterwheel` alone.
    R8_MS_RO, R8_MS_EYE, R8_MS_TH = 0.54, 0.11, 0.18
    r8_ms_cy = -0.55
    r8_ms_cx = g.let("r8_millstone_x", -W2 - 0.14 - BUTT - R8_MS_TH * 0.5)
    r8_ms_ch_h = 0.06
    r8_ms_cz = g.let("r8_millstone_z", r8_ms_ch_h + BUTT + R8_MS_RO)

    # 29a. Timber resting chock: bottom on grade, +X face BUTT (0.5 mm) off the plinth west face.
    g.box("r8_millstone_chock_r", [R8_MS_TH, 0.46, r8_ms_ch_h],
          [r8_ms_cx, r8_ms_cy, r8_ms_ch_h * 0.5])
    g.mat("r8_millstone_chock", "r8_millstone_chock_r", "timber")
    parts.append("r8_millstone_chock")

    # 29b. Chamfered open-bore limestone grinding disc (local lathe Z -> world +X axle).
    r8_ms_h = R8_MS_TH * 0.5
    r8_ms_ch = 0.014
    r8_ms_sec = [
        [R8_MS_EYE, -r8_ms_h + r8_ms_ch],
        [R8_MS_EYE + r8_ms_ch, -r8_ms_h],
        [R8_MS_RO - r8_ms_ch, -r8_ms_h],
        [R8_MS_RO, -r8_ms_h + r8_ms_ch],
        [R8_MS_RO, r8_ms_h - r8_ms_ch],
        [R8_MS_RO - r8_ms_ch, r8_ms_h],
        [R8_MS_EYE + r8_ms_ch, r8_ms_h],
        [R8_MS_EYE, r8_ms_h - r8_ms_ch],
    ]
    g.annulus("r8_millstone_cage", r8_ms_sec, sides=48)
    g.xf("r8_millstone_raw", "r8_millstone_cage", r=X_ROT,
         t=[r8_ms_cx, r8_ms_cy, r8_ms_cz])
    g.mat("spare_millstone", "r8_millstone_raw", "limestone")
    parts.append("spare_millstone")

    # 29c. Forged-iron binding band shrunk around the rim: bore = r_outer + 1 mm (zero clip),
    #      a shade narrower axially than the stone so both chamfered stone faces stay exposed.
    R8_BAND_GAP = 0.001
    r8_band_sec = [
        [R8_MS_RO + R8_BAND_GAP, -0.050],
        [R8_MS_RO + R8_BAND_GAP + 0.018, -0.050],
        [R8_MS_RO + R8_BAND_GAP + 0.018, 0.050],
        [R8_MS_RO + R8_BAND_GAP, 0.050],
    ]
    g.annulus("r8_millstone_band_cage", r8_band_sec, sides=48)
    g.xf("r8_millstone_band", "r8_millstone_band_cage", r=X_ROT,
         t=[r8_ms_cx, r8_ms_cy, r8_ms_cz])
    g.mat("r8_millstone_band_m", "r8_millstone_band", "painted-iron")
    parts.append("r8_millstone_band_m")

    # --- 30. TIMBER PLANK MILL-RACE FOOTBRIDGE & ALPINE HANDRAIL (SOUTHERN TAILRACE) ------------
    # Crosses the open east race channel at y=-2.65 (every component satisfies y <= -2.10),
    # from the 0.14 m east plinth ledge (x=W2) to the stone race curb (x=x_curb).
    R8_BR_Y = -2.65
    r8_br_x0 = g.let("r8_bridge_x0", W2 + BUTT)
    r8_br_x1 = g.let("r8_bridge_x1", x_curb)
    R8_BR_W = 0.95
    r8_str_w, r8_str_h = 0.10, 0.12
    r8_str_z0 = g.let("r8_bridge_stringer_z0", 0.56 + BUTT)
    r8_str_zc = g.let("r8_bridge_stringer_zc", r8_str_z0 + r8_str_h * 0.5)
    for tag, sy in (("l", -1.0), ("r", 1.0)):
        yy = g.let(f"r8_bridge_stringer_y_{tag}",
                   R8_BR_Y + sy * (R8_BR_W * 0.5 - r8_str_w * 0.5))
        g.box(f"r8_bridge_stringer_{tag}_r",
              [r8_br_x1 - r8_br_x0, r8_str_w, r8_str_h],
              [(r8_br_x0 + r8_br_x1) * 0.5, yy, r8_str_zc])
        g.mat(f"r8_bridge_stringer_{tag}", f"r8_bridge_stringer_{tag}_r", "timber")
        parts.append(f"r8_bridge_stringer_{tag}")
        # 40 mm timber shim lifts the plinth-side seat (top z=0.52) to the race curb top (z=0.56).
        g.box(f"r8_bridge_shim_{tag}_r", [W2 + 0.14 - r8_br_x0, r8_str_w, 0.04],
              [(r8_br_x0 + W2 + 0.14) * 0.5, yy, 0.52 + BUTT + 0.02])
        g.mat(f"r8_bridge_shim_{tag}", f"r8_bridge_shim_{tag}_r", "timber")
        parts.append(f"r8_bridge_shim_{tag}")

    # 30b. Seven weathered timber deck planks; 12 mm clear gaps give crisp architectural shadows.
    r8_plk_w, r8_plk_gap, r8_plk_t = 0.22, 0.012, 0.05
    r8_plk_z = g.let("r8_bridge_plank_z", r8_str_z0 + r8_str_h + BUTT + r8_plk_t * 0.5)
    r8_span = g.let("r8_bridge_span", r8_br_x1 - r8_br_x0)
    r8_occupied = 7 * r8_plk_w + 6 * r8_plk_gap
    r8_start = g.let("r8_bridge_plank_start", r8_br_x0 + (r8_span - r8_occupied) * 0.5)
    for i in range(7):
        px = g.let(f"r8_bridge_plank_x{i}",
                   r8_start + r8_plk_w * 0.5 + i * (r8_plk_w + r8_plk_gap))
        g.box(f"r8_bridge_plank{i}_r", [r8_plk_w, R8_BR_W, r8_plk_t], [px, R8_BR_Y, r8_plk_z])
        g.mat(f"r8_bridge_plank{i}", f"r8_bridge_plank{i}_r", "timber")
        parts.append(f"r8_bridge_plank{i}")

    # 30c. Two vertical newel posts + top/mid horizontal rails on the outer (-Y) side.
    r8_post_a = 0.09
    r8_post_y = g.let("r8_bridge_post_y", R8_BR_Y - R8_BR_W * 0.5 - BUTT - r8_post_a * 0.5)
    r8_bridge_top = 1.3505
    for tag, pxx, z_base in (("near", 3.20, 0.52 + BUTT), ("far", x_curb, 0.56 + BUTT)):
        ph = g.let(f"r8_bridge_post_h_{tag}", r8_bridge_top - z_base)
        g.box(f"r8_bridge_post_{tag}_r", [r8_post_a, r8_post_a, ph],
              [pxx, r8_post_y, z_base + ph * 0.5])
        g.mat(f"r8_bridge_post_{tag}", f"r8_bridge_post_{tag}_r", "timber")
        parts.append(f"r8_bridge_post_{tag}")
    r8_rail_x0, r8_rail_x1 = 3.20 + r8_post_a * 0.5 + BUTT, x_curb - r8_post_a * 0.5 - BUTT
    for tag, rz, rh in (("top", 1.32, 0.06), ("mid", 1.05, 0.05)):
        g.box(f"r8_bridge_rail_{tag}_r", [r8_rail_x1 - r8_rail_x0, 0.05, rh],
              [(r8_rail_x0 + r8_rail_x1) * 0.5, r8_post_y, rz])
        g.mat(f"r8_bridge_rail_{tag}", f"r8_bridge_rail_{tag}_r", "timber")
        parts.append(f"r8_bridge_rail_{tag}")

    # --- 31. FORGED WROUGHT-IRON ENTRY STEP HANDRAILS (BOTH SIDES) ------------------------------
    # Seated on the granite steps at x=-1.65 / -0.15 — inside both step footprints, 65 mm clear
    # of the portal voussoirs (y >= -3.83) and >= 0.49 m clear of the lantern sconces.
    r8_hr_lower_top = g.let("r8_hr_lower_top", 0.2392 + BUTT + 0.78)
    r8_hr_upper_top = g.let("r8_hr_upper_top", 0.4789 + BUTT + 0.78)
    for tag, hx in (("l", -1.65), ("r", -0.15)):
        # 31a. Lower (front) newel on the broad bottom step; upper newel on the top step.
        g.box(f"r8_hr_lower_post_{tag}_r", [0.05, 0.05, 0.78],
              [hx, -4.42, 0.2392 + BUTT + 0.39])
        g.mat(f"r8_hr_lower_post_{tag}", f"r8_hr_lower_post_{tag}_r", "painted-iron")
        parts.append(f"r8_hr_lower_post_{tag}")
        g.box(f"r8_hr_upper_post_{tag}_r", [0.05, 0.05, 0.78],
              [hx, -3.92, 0.4789 + BUTT + 0.39])
        g.mat(f"r8_hr_upper_post_{tag}", f"r8_hr_upper_post_{tag}_r", "painted-iron")
        parts.append(f"r8_hr_upper_post_{tag}")

        # 31b. Sloped diagonal handrail BUTT-seated against the inner faces of both newels.
        #      A swept rod's end-cap extends r*u_z in Y and r*u_y in Z (u = unit path direction),
        #      so the end centres are pulled back by those exact half-extents to leave a 0.5 mm seat.
        r8_rail_y0, r8_rail_y1 = -4.395 + 0.013 + BUTT, -3.945 - 0.013 - BUTT
        r8_rail_z0, r8_rail_z1 = 0.92, 1.16
        g.rod(f"r8_hr_rail_{tag}", [hx, r8_rail_y0, r8_rail_z0],
              [hx, r8_rail_y1, r8_rail_z1], 0.026, sides=10, cap="ngon")
        g.mat(f"r8_hr_rail_{tag}_m", f"r8_hr_rail_{tag}", "painted-iron")
        parts.append(f"r8_hr_rail_{tag}_m")

        # 31c. Three slim vertical balusters, each seated on the correct granite tread and
        #      BUTT-stopped against the underside of the sloped rail.
        r8_slope = (r8_rail_z1 - r8_rail_z0) / (r8_rail_y1 - r8_rail_y0)
        r8_u_y = 1.0 / sqrt(1.0 + r8_slope * r8_slope)
        for i, byy in enumerate((-4.32, -4.22, -4.12)):
            z_seat = 0.2392 + BUTT if byy < -4.1805 else 0.4789 + BUTT
            z_rail = r8_rail_z0 + (byy - r8_rail_y0) * r8_slope
            # A tilted cylinder sliced at constant Y is an ellipse: its vertical half-height
            # is r/u_y (NOT r*u_y), so stop the baluster fully under that elliptical underside.
            z_top = z_rail - 0.026 / r8_u_y - r8_slope * 0.012 - 2 * BUTT
            g.rod(f"r8_hr_baluster_{tag}{i}", [hx, byy, z_seat], [hx, byy, z_top],
                  0.012, sides=8, cap="ngon")
            g.mat(f"r8_hr_baluster_{tag}{i}_m", f"r8_hr_baluster_{tag}{i}", "painted-iron")
            parts.append(f"r8_hr_baluster_{tag}{i}_m")

        # 31d. Turned Chaikin-SSDS (limit=1) finial ball crowning the lower newel post.
        g.lathe(f"r8_hr_finial_cage_{tag}",
                [[0.0, 0.0], [0.032, 0.008], [0.045, 0.030], [0.032, 0.052], [0.0, 0.060]],
                sides=12)
        g.crease(f"r8_hr_finial_cr_{tag}", f"r8_hr_finial_cage_{tag}",
                 sharpness=3.0, min_angle=30)
        g.subdivide(f"r8_hr_finial_sds_{tag}", f"r8_hr_finial_cr_{tag}", levels=1,
                    creaseMethod="chaikin", limit=1, limit_normals=1)
        g.xf(f"r8_hr_finial_{tag}", f"r8_hr_finial_sds_{tag}",
             t=[hx, -4.42, r8_hr_lower_top + BUTT])
        g.mat(f"r8_hr_finial_{tag}_m", f"r8_hr_finial_{tag}", "painted-iron")
        parts.append(f"r8_hr_finial_{tag}_m")

    # --- 32. STAVED OAK RAIN BARREL (Regenfass) UNDER THE REAR-WEST DOWNSPOUT -------------------
    # Sits beside (and BUTT-clear of) the gen-7 limestone splash pad under the splash elbow at
    # (-3.55, 3.00, 0.65): the low stone stand bonds to the plinth west face (x=-3.24), the barrel
    # body bonds to the stand, and a short patina lead-in chute butts the elbow and overhangs the
    # barrel mouth.  Three forged hoops clear the bilged staves by >= 2 mm (zero cross-material
    # clips).  Stands fully clear of plinth, downspout and wall.
    r8_bar_w = 0.559
    r8_bar_cx = g.let("r8_barrel_x", -W2 - 0.14 - r8_bar_w * 0.5 + BUTT)
    r8_bar_cy = g.let("r8_barrel_y", 3.355)
    r8_bar_stand_h = 0.10
    g.box("r8_barrel_stand_r", [r8_bar_w, 0.52, r8_bar_stand_h],
          [r8_bar_cx, r8_bar_cy, r8_bar_stand_h * 0.5])
    g.mat("r8_barrel_stand", "r8_barrel_stand_r", "limestone")
    parts.append("r8_barrel_stand")

    r8_bar_z0 = g.let("r8_barrel_z0", r8_bar_stand_h + BUTT)
    r8_bar_prof = [
        [0.0, 0.0], [0.205, 0.0], [0.215, 0.04], [0.240, 0.14],
        [0.250, 0.24], [0.240, 0.34], [0.215, 0.43], [0.205, 0.46], [0.0, 0.46],
    ]
    g.lathe("r8_barrel_cage", r8_bar_prof, sides=20)
    g.crease("r8_barrel_cr", "r8_barrel_cage", sharpness=3.0, min_angle=30)
    g.subdivide("r8_barrel_sds", "r8_barrel_cr", levels=1,
                creaseMethod="chaikin", limit=1, limit_normals=1)
    g.xf("r8_barrel_body", "r8_barrel_sds", t=[r8_bar_cx, r8_bar_cy, r8_bar_z0])
    g.mat("r8_barrel_body_m", "r8_barrel_body", "timber")
    parts.append("r8_barrel_body_m")

    # The Chaikin limit surface shrinks the lathed staves by 6-7 mm, so the hoop bores are
    # fitted to the MEASURED turned radii (0.2336 / 0.2426 / 0.2336 m) plus 1.6 mm of running
    # clearance: a sound <= 3 mm audit bond with zero cross-material overlap.
    for i, (hz, r_bore) in enumerate(((0.14, 0.2352), (0.24, 0.2442), (0.34, 0.2352))):
        bored_collar(g, f"r8_barrel_hoop{i}", r_bore + 0.014, r_bore, 0.028,
                     at=[r8_bar_cx, r8_bar_cy, r8_bar_z0 + hz], axis="z", sides=24, bevel=0.003)
        g.mat(f"r8_barrel_hoop{i}_m", f"r8_barrel_hoop{i}", "painted-iron")
        parts.append(f"r8_barrel_hoop{i}_m")

    # The swept chute's start cap extends r*sqrt(1-u_y^2) ~ 8 mm back in Y, so pull its centre
    # up to the elbow's outer surface for a genuine 0.5 mm butt seat (audit bond, no overlap).
    r8_chute_y0 = g.let("r8_barrel_chute_y0", r7_pipe_y + 0.035 + 0.008 + BUTT)
    g.rod("r8_barrel_lead_in",
          [r7_pipe_x - 0.23, r8_chute_y0, 0.65],
          [r8_bar_cx, r8_bar_cy - 0.12, 0.600], 0.024, sides=10, cap="ngon")
    g.mat("r8_barrel_lead_in_m", "r8_barrel_lead_in", "patina")
    parts.append("r8_barrel_lead_in_m")

    # =============================================================================================
    # ROUND 9 ADDITIONS — HIGH-CRAFT 0x8007 SURFACE RELIEF + LIMESTONE CORNER GUARD BOLLARDS
    # =============================================================================================
    # Every new 0x8007 detail is attached DIRECTLY to a clean, post-mesh, non-SDS solid that is
    # ALREADY in the assembly (never inside an SDS cage).  A detail node re-emits its surface with
    # the relief baked in, so the raw part node is swapped for the detailed one in `parts` at the
    # end (same mesh, zero duplicated solids).  Guides sit 1-4 mm proud of their host faces: well
    # inside the 0.25 m projection reach, far from any cross-material clip, and invisible to
    # MuJoCo (0x8007 is shading data, never collision geometry).

    r9_replace: dict[str, str] = {}      # raw part id -> detailed successor id

    # Derived numeric pitch angles for the two slate roof families (control defaults; the relief
    # guides stay well within the 0.25 m projection reach across the whole control range).
    r9_wu_half_d = 3.17                 # (6.2 + 0.14) / 2
    r9_alpha = math.atan(2.45 / r9_wu_half_d)          # main Valser slate pitch
    r9_sa, r9_ca = math.sin(r9_alpha), math.cos(r9_alpha)
    r9_ah = math.atan(0.65 / 0.78)                     # sack-hoist lucarne canopy pitch
    r9_sah, r9_cah = math.sin(r9_ah), math.cos(r9_ah)

    def r9_chain(tag, surface, guides, slot, width=0.005, depth=0.0025):
        """Chain one recessed stroke per world-space guide onto a post-mesh surface."""
        prev = surface
        for k, (a, b) in enumerate(guides):
            gid = f"{tag}_g{k}"
            g.guide(gid, a, b)
            prev = g.seam(f"{tag}_s{k}", prev, gid,
                          width=width, depth=depth, slot=slot, step=0.20)
        return prev

    def r9_slope_guides(cx, cz, dx, dz, nx, nz, span_u, span_t, nt, nu, cy=0.0):
        """Bed joints (along world Y) + staggered slab-head joints (down-slope) on a sloped roof.

        `dx,dz` is the unit down-slope vector and `nx,nz` the outward face normal; the whole
        guide field sits 3 mm proud of the slate so every vertex projects to the outer face.
        `nt`/`nu` are numeric course/block counts (spans may be control expressions).
        """
        guides = []
        ht, hu = span_t / nt, span_u / nu
        off = 0.003

        def pt(u, t):
            return [cx + dx * t + nx * off, cy + u, cz + dz * t + nz * off]

        for j in range(1, nt):
            t = -span_t * 0.5 + ht * j
            guides.append((pt(-span_u * 0.5, t), pt(span_u * 0.5, t)))
        for j in range(nt):
            t0 = -span_t * 0.5 + ht * j
            t1 = t0 + ht
            odd = bool(j % 2)
            for i in range(nu + 1):
                if (not odd and i in (0, nu)) or (odd and i == nu):
                    continue
                u = -span_u * 0.5 + (0.5 if odd else 0.0) * hu + hu * i
                guides.append((pt(u, t0), pt(u, t1)))
        return guides

    # --- 33. COURSED VALSER SLATE TILE LINES ON BOTH MAIN ROOF SLOPES ------------------------------
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        if sx > 0:
            dx, dz = r9_ca, -r9_sa
            nx, nz = r9_sa, r9_ca
            xr = Wu_cx + BUTT
            xe = Wu_cx + (Wu_half + eave_oh)
        else:
            dx, dz = -r9_ca, -r9_sa
            nx, nz = -r9_sa, r9_ca
            xr = Wu_cx - BUTT
            xe = Wu_cx - (Wu_half + eave_oh)
        cx = g.let(f"r9_roof_cx_{tag}", (xr + xe) * 0.5)
        zr = z_eave + gable_rise + rt
        ze = z_eave - (gable_rise * eave_oh / Wu_half) + rt
        cz = g.let(f"r9_roof_cz_{tag}", (zr + ze) * 0.5)
        guides = r9_slope_guides(cx, cz, dx, dz, nx, nz,
                                 2.0 * (Lu2 + gable_oh) - 0.34,
                                 (Wu_half + eave_oh) / r9_ca - 0.32,
                                 15, 18)
        r9_replace[f"roof_{tag}"] = r9_chain(
            f"r9_roof_slates_{tag}", f"roof_{tag}", guides, "slate")

    # --- 34. COURSED VALSER SLATE TILE LINES ON THE LUCARNE CANOPY SLOPES -------------------------
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        if sx > 0:
            dx, dz = r9_cah, -r9_sah
            nx, nz = r9_sah, r9_cah
            xr = Wu_cx + BUTT
            xe = Wu_cx + hood_hw
        else:
            dx, dz = -r9_cah, -r9_sah
            nx, nz = -r9_sah, r9_cah
            xr = Wu_cx - BUTT
            xe = Wu_cx - hood_hw
        cx = g.let(f"r9_luc_cx_{tag}", (xr + xe) * 0.5)
        cz = g.let(f"r9_luc_cz_{tag}", (hood_zr + hood_z0) * 0.5)
        cy = g.let(f"r9_luc_cy_{tag}", (hood_y0 + hood_y1) * 0.5)
        guides = r9_slope_guides(cx, cz, dx, dz, nx, nz,
                                 (hood_y1 - hood_y0) - 0.10,
                                 hood_hw / r9_cah - 0.10,
                                 5, 3, cy=cy)
        r9_replace[f"lucarne_slate_{tag}"] = r9_chain(
            f"r9_lucarne_slates_{tag}", f"lucarne_slate_{tag}", guides, "slate",
            width=0.004, depth=0.002)

    # --- 35. LOWER STONE MASONRY COURsing — ASHLAR BED JOINTS + STAGGERED PERPENDS ----------------
    def r9_wall_guides(face, fcoord, ndir, ranges, z0, z1, nz_, nbs):
        guides = []
        yz = fcoord + ndir * 0.0015
        for (la, lb), nb in zip(ranges, nbs):
            h, bl = (z1 - z0) / nz_, (lb - la) / nb
            for j in range(1, nz_):
                z = z0 + h * j
                if face in ("front", "rear"):
                    guides.append(((la, yz, z), (lb, yz, z)))
                else:
                    guides.append(((yz, la, z), (yz, lb, z)))
            for j in range(nz_):
                za, zb = z0 + h * j, z0 + h * (j + 1)
                odd = bool(j % 2)
                for i in range(nb + 1):
                    if (not odd and i in (0, nb)) or (odd and i == nb):
                        continue
                    lat = la + (0.5 if odd else 0.0) * bl + bl * i
                    if face in ("front", "rear"):
                        guides.append(((lat, yz, za), (lat, yz, zb)))
                    else:
                        guides.append(((yz, lat, za), (yz, lat, zb)))
        return guides

    def r9_wall_courses(tag, surface, face, fcoord, ndir, ranges, z0, z1, nz_, nbs, slot):
        r9_replace[surface] = r9_chain(
            tag, surface,
            r9_wall_guides(face, fcoord, ndir, ranges, z0, z1, nz_, nbs),
            slot)

    zc0, zc1 = z_lo + 0.10, z_lo + 2.40
    # Front (-Y): two clean piers flanking the mill door and lower window.
    r9_wall_courses("r9_front_masonry", "lo_front", "front", -L2, -1.0,
                    [(-W2 + 0.08, -1.78), (2.06, W2 - 0.08)],
                    zc0, zc1, 9, [2, 2], "chipped-limestone")
    # Rear (+Y): two flanking piers + the clean central bay.
    r9_wall_courses("r9_rear_masonry", "lo_rear", "rear", L2, 1.0,
                    [(-W2 + 0.08, -2.02), (-0.68, 0.68), (2.02, W2 - 0.08)],
                    zc0, zc1, 9, [2, 2, 2], "chipped-limestone")
    # West (-X): clean bays between/before/after the two lower windows.
    r9_wall_courses("r9_west_masonry", "lo_west", "west", -W2, -1.0,
                    [(-L2 + 0.45, -2.15), (-0.75, 0.75), (2.15, L2 - 0.45)],
                    zc0, zc1, 9, [2, 3, 2], "chipped-limestone")
    # East (+X): the long clean wheel-house bay (well clear of the rotating wheel envelope).
    r9_wall_courses("r9_east_masonry", "lo_east", "east", W2, 1.0,
                    [(-1.45, L2 - 0.45)],
                    zc0, zc1, 9, [9], "chipped-limestone")

    # Plinth faces: a tight two-course ashlar band around the exposed plinth skirt.
    r9_wall_courses("r9_plinth_front", "plinth", "front", -(L2 + 0.14), -1.0,
                    [(-(W2 + 0.12), W2 + 0.12)], 0.05, 0.48, 2, [12], "limestone")
    r9_wall_courses("r9_plinth_rear", "plinth", "rear", L2 + 0.14, 1.0,
                    [(-(W2 + 0.12), W2 + 0.12)], 0.05, 0.48, 2, [12], "limestone")
    r9_wall_courses("r9_plinth_west", "plinth", "west", -(W2 + 0.14), -1.0,
                    [(-(L2 + 0.12), L2 + 0.12)], 0.05, 0.48, 2, [14], "limestone")

    # --- 36. CHISELLED INSET BORDER PANELS ON THE DRESSED CORNER QUOIN BLOCKS --------------------
    # Five stacked recessed rectangular panels per corner (20 panels = 80 segment details).
    quoin_guides = []
    for tag_x, sx in (("w", -1.0), ("e", 1.0)):
        for tag_y, sy in (("f", -1.0), ("b", 1.0)):
            face_y = (-L2 if sy < 0 else L2) + sy * 0.0305
            py = face_y + sy * 0.001
            px = sx * (W2 - 0.11)
            for k in range(5):
                pz = z_lo + 0.35 + k * 0.40
                a, b = px - 0.075, px + 0.075
                lo, hi = pz - 0.15, pz + 0.15
                quoin_guides.extend([
                    ((a, py, lo), (b, py, lo)), ((a, py, hi), (b, py, hi)),
                    ((a, py, lo), (a, py, hi)), ((b, py, lo), (b, py, hi)),
                ])
    r9_replace["lo_quoins"] = r9_chain(
        "r9_quoin_panels", "lo_quoins", quoin_guides, "limestone",
        width=0.004, depth=0.002)

    # --- 37. RADIAL GRINDING FURROWS ON THE OUTER FACE OF THE SPARE MILLSTONE -------------------
    # The annulus local +Z maps to world -X (the west-facing, viewer-side grinding face).
    prev = "spare_millstone"
    r9_ms_face_x = g.let("r9_millstone_face_x", r8_ms_cx - R8_MS_TH * 0.5 - 0.001)
    for k in range(24):
        a = math.pi * 2.0 * k / 24.0
        ca, sa = math.cos(a), math.sin(a)
        gid = f"r9_furrow_guide_{k}"
        g.guide(gid,
                [r9_ms_face_x, r8_ms_cy + R8_MS_EYE * ca, r8_ms_cz + R8_MS_EYE * sa],
                [r9_ms_face_x, r8_ms_cy + (R8_MS_RO - 0.02) * ca,
                 r8_ms_cz + (R8_MS_RO - 0.02) * sa])
        prev = g.seam(f"r9_furrow_{k}", prev, gid, width=0.006, depth=0.003,
                      slot="limestone")
    r9_replace["spare_millstone"] = prev

    # --- 38. BRONZE MILLWRIGHT KEYSTONE PLAQUE: GRADUATION TICKS + EMBOSSED "1884" --------------
    r9_key_z = g.let("r9_keystone_z", R5_Z_ARCH + R5_RMID)
    r9_key_front = g.let("r9_keystone_front", -L2 - BUTT - R5_RING_D - 0.0005)
    g.box("r9_keystone_plate_r", [0.17, 0.004, 0.13],
          [door_x, r9_key_front - 0.002, r9_key_z])
    g.text("r9_keystone_text", "r9_keystone_plate_r",
           at=[door_x, r9_key_front - 0.005, r9_key_z + 0.022],
           text="1884", size=0.050, direction=[1, 0, 0], align="centre",
           profile="bead", height=0.004, slot="bronze", reach=0.25)
    g.guide("r9_keystone_tick_curve",
            [door_x - 0.060, r9_key_front - 0.005, r9_key_z - 0.045],
            [door_x + 0.060, r9_key_front - 0.005, r9_key_z - 0.045])
    r9_key_detail = g.ticks("r9_keystone_ticks", "r9_keystone_text", "r9_keystone_tick_curve",
                            count=12, major=3, length=0.010, majorLength=0.020,
                            width=0.002, depth=0.002, slot="bronze")
    parts.append(r9_key_detail)

    # --- 39. TWIN CHAMFERED LIMESTONE CORNER WHEEL-GUARD BOLLARDS (ABWEISSTEINE) ---------------
    # Grounded at z = 0; inner (+Y) face 0.5 mm clear of the plinth front face.
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        bx = sx * W2
        by = -L2 - 0.14 - 0.14 - BUTT
        chamfered_post(g, f"r9_guard_bollard_{tag}", bx, by, 0.0, 0.58,
                       0.14, 0.035, "limestone", parts)

    # --- 40. TRADITIONAL OAK DOWEL PEGS + FORGED-IRON SHUTTER / DOOR RIVETS ----------------------
    def r9_fasten(tag, surface, pts, head, radius, height, slot):
        g.points(f"{tag}_pts", pts)
        return g.fasteners(tag, surface, f"{tag}_pts", head=head,
                           radius=radius, height=height, slot=slot, reach=0.25)

    # 40a. Oak pegs on the four upper chamfered corner posts (two per post).
    post_a_r9 = 0.13
    for tag_x, sx, xe in (("w", -1.0, Wu_min), ("e", 1.0, Wu_max)):
        pcx = xe + sx * (BUTT + post_a_r9)
        for tag_y, sy in (("f", -1.0), ("b", 1.0)):
            pcy = sy * (Lu2 + BUTT + post_a_r9)
            if tag_x == "w":
                pts = [[pcx - post_a_r9 - 0.0015, pcy, z_hi + dz]
                       for dz in (0.25, 0.55)]
            else:
                pts = [[pcx + post_a_r9 + 0.0015, pcy, z_hi + dz]
                       for dz in (0.25, 0.55)]
            r9_replace[f"ucorner_{tag_x}{tag_y}"] = r9_fasten(
                f"r9_pegs_ucorner_{tag_x}{tag_y}", f"ucorner_{tag_x}{tag_y}",
                pts, "hex", 0.011, 0.005, "timber")

    # 40b. Oak pegs at both ends of every upper diagonal brace (front / west / east).
    z_br0_r9, z_br1_r9 = z_hi + 0.13, z_eave - 0.30
    for i, (xa, xb) in enumerate(((-3.15, -2.46), (-1.47, -0.76),
                                  (0.61, 1.34), (2.32, 3.00))):
        pts = [[xa + (xb - xa) * t, y_bf - r_brace - 0.0015,
                z_br0_r9 + (z_br1_r9 - z_br0_r9) * t] for t in (0.12, 0.88)]
        r9_replace[f"br_f{i}"] = r9_fasten(
            f"r9_pegs_brf{i}", f"br_f{i}", pts, "cap", 0.010, 0.005, "timber")
    for i, (ya, yb) in enumerate(((-3.30, -2.10), (-1.00, 1.00), (2.10, 3.30))):
        pts = [[x_bw - r_brace - 0.0015, ya + (yb - ya) * t,
                z_br0_r9 + (z_br1_r9 - z_br0_r9) * t] for t in (0.12, 0.88)]
        r9_replace[f"br_w{i}"] = r9_fasten(
            f"r9_pegs_brw{i}", f"br_w{i}", pts, "cap", 0.010, 0.005, "timber")
    for i, (ya, yb) in enumerate(((-3.30, -2.18), (-1.12, 1.12), (2.18, 3.30))):
        pts = [[x_be + r_brace + 0.0015, ya + (yb - ya) * t,
                z_br0_r9 + (z_br1_r9 - z_br0_r9) * t] for t in (0.12, 0.88)]
        r9_replace[f"br_e{i}"] = r9_fasten(
            f"r9_pegs_bre{i}", f"br_e{i}", pts, "cap", 0.010, 0.005, "timber")

    # 40c. One peg on each of the twelve carved timber jetty corbels.
    z_cor_mid = (z_cor_hi0 + z_cor_hi1) * 0.5
    for i, xf in enumerate((-0.75, -0.25, 0.25, 0.75)):
        cx = W2 * xf
        r9_replace[f"corb_f{i}_hi"] = r9_fasten(
            f"r9_peg_corbf{i}", f"corb_f{i}_hi",
            [[cx, -L2 - 0.202, z_cor_mid]], "hex", 0.009, 0.004, "timber")
        r9_replace[f"corb_r{i}_hi"] = r9_fasten(
            f"r9_peg_corbr{i}", f"corb_r{i}_hi",
            [[cx, L2 + 0.202, z_cor_mid]], "hex", 0.009, 0.004, "timber")
    for i, yf in enumerate((-0.75, -0.25, 0.25, 0.75)):
        cy = L2 * yf
        r9_replace[f"corb_w{i}_hi"] = r9_fasten(
            f"r9_peg_corbw{i}", f"corb_w{i}_hi",
            [[-W2 - 0.202, cy, z_cor_mid]], "hex", 0.009, 0.004, "timber")

    # 40d. Oak pegs on the exposed gable purlin ends (five per gable).
    for tag, sy in (("f", -1.0), ("b", 1.0)):
        py_out = sy * (Lu2 + gable_oh - 0.10)
        for k in (-2, -1, 0, 1, 2):
            px = Wu_cx + k * (Wu_half * 0.55 * 0.5)
            pz = r4_ridge_z - abs(k) * (0.55 * gable_rise * 0.5) - rt - 0.21
            node = f"r4_purlin_{tag}{k}_m"
            r9_replace[node] = r9_fasten(
                f"r9_peg_purlin_{tag}_{k}", node,
                [[px, py_out + sy * (r4_purlin_r + 0.0015), pz]],
                "hex", 0.008, 0.004, "timber")

    # 40e. Oak pegs on the flume trestle posts and the tailrace footbridge newels.
    for i, ty in enumerate((0.90, ty2)):
        node = f"trestle_post{i}"
        r9_replace[node] = r9_fasten(
            f"r9_pegs_trestle{i}", node,
            [[x_curb + 0.1115, ty, z_curb_top + dz] for dz in (0.15, 0.35)],
            "hex", 0.009, 0.004, "timber")
    for tag, pxx, z_base in (("near", 3.20, 0.52 + BUTT), ("far", x_curb, 0.56 + BUTT)):
        node = f"r8_bridge_post_{tag}"
        r9_replace[node] = r9_fasten(
            f"r9_pegs_bridge_{tag}", node,
            [[pxx, r8_post_y - r8_post_a * 0.5 - 0.0015, z_base + dz]
             for dz in (0.25, 0.55)], "hex", 0.008, 0.004, "timber")

    # 40f. Forged-iron rivets on all 8 pairs of open-shutter hinge straps (3 per strap).
    for w in windows:
        if w["lower"]:
            continue
        tag, axis, n, face = w["tag"], w["axis"], w["normal"], w["face"]
        z_bot, ow, oh = w["z_bot"], w["ow"], w["oh"]
        centre = w["cx"] if axis == "y" else w["cy"]
        zc, sh_h = z_bot + oh * 0.5, oh - R5_SH_H_INSET
        proj_centre = face + n * (R5_SH_PROJ * 0.5 + BUTT)
        for s, side in ((-1, "l"), (1, "r")):
            hinge = centre + s * (ow * 0.5 + BUTT)
            lc = hinge + s * R5_SH_T * 0.5
            leaf_in = lc - s * (R5_SH_T * 0.5 + BUTT + R5_SH_STRAP_T * 0.5)
            rface = leaf_in - s * (R5_SH_STRAP_T * 0.5 + 0.0015)
            for k, dz in enumerate((-sh_h * 0.32, sh_h * 0.32)):
                node = f"r5_sh_strap_{tag}{side}{k}"
                if axis == "y":
                    pts = [[rface, face + n * 0.085 + d, zc + dz]
                           for d in (-0.050, 0.0, 0.050)]
                else:
                    pts = [[face + n * 0.085 + d, rface, zc + dz]
                           for d in (-0.050, 0.0, 0.050)]
                r9_replace[node] = r9_fasten(
                    f"r9_rivets_sh_{tag}{side}{k}", node, pts,
                    "rivet", 0.006, 0.003, "painted-iron")

    # 40g. Forged-iron rivets on both mill-door strap hinges (4 per strap).
    for i, dz in enumerate((-0.52, 0.52)):
        node = f"r5_door_strap{i}"
        strap_y = R5_BATTEN_FRONT - BUTT - 0.008 - 0.008 - 0.0015
        pts = [[door_x + 0.02 + d, strap_y, R5_DOOR_ZC + dz]
               for d in (-0.45, -0.15, 0.15, 0.45)]
        r9_replace[node] = r9_fasten(
            f"r9_rivets_doorstrap{i}", node, pts,
            "rivet", 0.007, 0.004, "painted-iron")

    # =============================================================================================
    # ROUND 10 ADDITIONS — FINAL MASTER CONVERGENCE: INTERIOR MILLSTONE GRINDING BED, FLUME SPOUT,
    #                     WINDOW-BOX PLANTERS & REAR BENCH/WOODPILE
    # =============================================================================================
    # Every new solid is a clean convex solid (or a single closed octagonal lathe ring / tapered
    # closed surface), BUTT-seated at 0.5 mm on its host.  All grinding-bed node names deliberately
    # avoid "wheel"/"waterwheel" so `mujoco_bell_test` keeps probing mill_waterwheel alone
    # (freeSpin, 0 contacts).  The flume spout and its iron band stay at z >= 3.28 m, > 400 mm
    # clear above mill_waterwheel's crown at z = 2.84 m.  Zero clips, zero buried/duplicate solids.

    # --- 41. INTERIOR MILLSTONE GRINDING BED (MAHLGANG + TIMBER GRAIN HOPPER) ----------------------
    r10_bx = 0.65
    r10_by = 0.0
    r10_floor = plinth_h + BUTT                 # interior lower floor top + butt (0.5205)

    # 41a. Dressed limestone bedstone (r = 0.58) seated on the interior lower floor.
    g.n("r10_bedstone_raw", "cylinder", radius=0.58, depth=0.18, sides=32, cap="quad")
    g.xf("r10_bedstone", "r10_bedstone_raw", t=[r10_bx, r10_by, r10_floor + 0.09])
    g.mat("r10_bedstone_m", "r10_bedstone", "limestone")
    parts.append("r10_bedstone_m")

    # 41b. Limestone runner stone, BUTT-seated on the bedstone.
    r10_runner_z = r10_floor + 0.18 + BUTT
    g.n("r10_runner_raw", "cylinder", radius=0.58, depth=0.16, sides=32, cap="quad")
    g.xf("r10_runner", "r10_runner_raw", t=[r10_bx, r10_by, r10_runner_z + 0.08])
    g.mat("r10_runner_m", "r10_runner", "limestone")
    parts.append("r10_runner_m")

    # 41c. Octagonal timber vat curb around the stones (octagon inradius 0.610 > stone r 0.58).
    r10_vat_sec = [[0.66, -0.215], [0.76, -0.215], [0.76, 0.215], [0.66, 0.215]]
    g.annulus("r10_vat_curb_cage", r10_vat_sec, sides=8)
    g.xf("r10_vat_curb", "r10_vat_curb_cage", t=[r10_bx, r10_by, r10_floor + 0.215])
    g.mat("r10_vat_curb_m", "r10_vat_curb", "timber")
    parts.append("r10_vat_curb_m")

    # 41d. Four-legged timber hopper horse, BUTT-seated on the vat curb crown (45-degree corners).
    r10_vat_top = r10_floor + 0.43 + BUTT
    r10_leg_off = 0.495
    r10_leg_top = 1.62
    for tag, sx, sy in (("ff", -1.0, -1.0), ("fr", -1.0, 1.0),
                        ("rf", 1.0, -1.0), ("rr", 1.0, 1.0)):
        chamfered_post(g, f"r10_hopper_leg_{tag}", r10_bx + sx * r10_leg_off,
                       r10_by + sy * r10_leg_off, r10_vat_top, r10_leg_top,
                       0.040, 0.011, "timber", parts)
    # Square frame tying the four legs at the hopper-seat height.
    r10_frame_z = 1.56
    for tag, yy in (("f", -r10_leg_off), ("b", r10_leg_off)):
        g.box(f"r10_hopper_frame_x{tag}_r", [2 * r10_leg_off - 0.08, 0.06, 0.06],
              [r10_bx, r10_by + yy, r10_frame_z])
        g.mat(f"r10_hopper_frame_x{tag}", f"r10_hopper_frame_x{tag}_r", "timber")
        parts.append(f"r10_hopper_frame_x{tag}")
    for tag, xx in (("l", -r10_leg_off), ("r", r10_leg_off)):
        g.box(f"r10_hopper_frame_y{tag}_r", [0.06, 2 * r10_leg_off - 0.08, 0.06],
              [r10_bx + xx, r10_by, r10_frame_z])
        g.mat(f"r10_hopper_frame_y{tag}", f"r10_hopper_frame_y{tag}_r", "timber")
        parts.append(f"r10_hopper_frame_y{tag}")

    # 41e. Tapered inverted-frustum octagonal timber grain hopper (Mühltrichter), rim resting on
    #      the frame crown; the 0.10 m spout hangs directly over the runner stone.
    r10_hopper_sec = [[0.085, 1.05 - BUTT], [0.10, 1.05 - BUTT], [0.50, 1.59 - BUTT], [0.485, 1.59 - BUTT]]
    g.annulus("r10_grain_hopper_cage", r10_hopper_sec, sides=8)
    g.xf("r10_grain_hopper", "r10_grain_hopper_cage", t=[r10_bx, r10_by, 0])
    g.mat("r10_grain_hopper_m", "r10_grain_hopper", "timber")
    parts.append("r10_grain_hopper_m")

    # --- 42. OVERSHOT FLUME END-SPOUT LIP (flume_spout) -------------------------------------------
    # Tapered timber delivery lip at the south discharge mouth (y = 0.20 -> 0.04).  All geometry
    # stays at z >= 3.28 m: > 400 mm clear above mill_waterwheel's crown at z = 2.84 m.
    r10_sp_x0 = g.let("r10_spout_x0", x_flume - 0.23)
    r10_sp_x1 = g.let("r10_spout_x1", x_flume + 0.23)
    r10_mx0 = g.let("r10_spout_mx0", x_flume - 0.17)
    r10_mx1 = g.let("r10_spout_mx1", x_flume + 0.17)
    r10_spout_vs = [
        [r10_mx0, 0.04, z_flume - 0.028],
        [r10_mx1, 0.04, z_flume - 0.028],
        [r10_mx1, 0.04, z_flume + 0.002],
        [r10_mx0, 0.04, z_flume + 0.002],
        [r10_sp_x0, flume_y0 - BUTT, z_flume - 0.025],
        [r10_sp_x1, flume_y0 - BUTT, z_flume - 0.025],
        [r10_sp_x1, flume_y0 - BUTT, z_flume + 0.028],
        [r10_sp_x0, flume_y0 - BUTT, z_flume + 0.028],
    ]
    r10_spout_fs = [[0, 1, 2, 3], [7, 6, 5, 4], [0, 4, 5, 1],
                    [1, 5, 6, 2], [2, 6, 7, 3], [3, 7, 4, 0]]
    g.n("r10_flume_spout", "surface", vertices=r10_spout_vs, faces=r10_spout_fs)
    g.mat("r10_flume_spout_m", "r10_flume_spout", "timber")
    parts.append("r10_flume_spout_m")

    # Forged-iron end-flange band wrapping the mouth (four BUTT-clear straps, z >= 3.28 m).
    r10_fl_y = 0.052
    g.box("r10_spout_flange_top_r", [0.34, 0.03, 0.012],
          [x_flume, r10_fl_y, z_flume + 0.002 + BUTT + 0.006])
    g.box("r10_spout_flange_bot_r", [0.34, 0.03, 0.012],
          [x_flume, r10_fl_y, z_flume - 0.028 - BUTT - 0.006])
    for tag, sgn in (("l", -1.0), ("r", 1.0)):
        g.box(f"r10_spout_flange_{tag}_r", [0.012, 0.03, 0.028],
              [x_flume + sgn * (0.17 + BUTT + 0.006), r10_fl_y, z_flume - 0.013])
    g.join("r10_flume_spout_flange", "r10_spout_flange_top_r", "r10_spout_flange_bot_r",
           "r10_spout_flange_l_r", "r10_spout_flange_r_r")
    g.mat("r10_flume_spout_flange_m", "r10_flume_spout_flange", "painted-iron")
    parts.append("r10_flume_spout_flange_m")

    # --- 43. UPPER FRONT TIMBER WINDOW-BOX PLANTERS + SACK-HOIST SAFETY RAIL -----------------------
    # Chamfered boxes sit below hi_fw1/hi_fw2 on the hi_front face (y = -Lu2), clear of the
    # 90-degree-open shutters (z >= 4.24) and the "MOULIN 1884" signboard (|x| <= 0.85 from Wu_cx).
    r10_planter_front = -Lu2 - BUTT - 0.28
    r10_planter_cy = r10_planter_front + 0.14
    for tag, wx in (("1", Wu_cx - 1.90), ("2", Wu_cx + 1.90)):
        filleted_box(g, f"r10_planter_box_{tag}", [1.00, 0.28, 0.22],
                     at=[wx, r10_planter_cy, z_hi + 0.72 - 0.155],
                     width=0.018, segments=2, mode="fwn")
        g.mat(f"r10_planter_box_{tag}_m", f"r10_planter_box_{tag}", "timber")
        parts.append(f"r10_planter_box_{tag}_m")
        # Dark recessed soil bed on the trough crown.
        g.box(f"r10_planter_soil_{tag}_r", [0.90, 0.20, 0.01],
              [wx, r10_planter_cy, z_hi + 0.72 - 0.040 + BUTT])
        g.mat(f"r10_planter_soil_{tag}", f"r10_planter_soil_{tag}_r", "black")
        parts.append(f"r10_planter_soil_{tag}")
        # Twin scrolled timber brackets BUTT-seated against hi_front.
        for k, bx in enumerate((-0.35, 0.35)):
            g.rod(f"r10_planter_bracket_{tag}{k}",
                  [wx + bx, -Lu2 - 0.010, z_hi + 0.355],
                  [wx + bx, r10_planter_front + 0.06, z_hi + 0.455 - 0.026 - BUTT],
                  0.026, sides=8, cap="ngon")
            g.mat(f"r10_planter_bracket_{tag}{k}_m", f"r10_planter_bracket_{tag}{k}", "timber")
            parts.append(f"r10_planter_bracket_{tag}{k}_m")

    # Horizontal timber safety rail across the hoist-door threshold.  It sits fully OUTSIDE the
    # hi_front wall face (y < -Lu2), so it is BUTT-clear of both the wall and hoist_door, and its
    # twin forged-iron wall brackets seat on the clean piers clear of the front diagonal braces.
    r10_hr_z = z_hi + 0.12
    r10_hr_y = -Lu2 - BUTT - 0.04
    g.box("r10_hoist_safety_rail_r", [1.20, 0.08, 0.08], [Wu_cx, r10_hr_y, r10_hr_z])
    g.mat("r10_hoist_safety_rail", "r10_hoist_safety_rail_r", "timber")
    parts.append("r10_hoist_safety_rail")
    for tag, sx in (("l", -1.0), ("r", 1.0)):
        bx = Wu_cx + sx * 0.90
        g.box(f"r10_hoist_bracket_plate_{tag}_r", [0.10, 0.02, 0.16],
              [bx, -Lu2 - BUTT - 0.01, r10_hr_z])
        g.mat(f"r10_hoist_bracket_plate_{tag}", f"r10_hoist_bracket_plate_{tag}_r", "painted-iron")
        parts.append(f"r10_hoist_bracket_plate_{tag}")
        # Horizontal arm reaches from the pier plate in under the rail end.  It sits in the clean
        # z band between the jetty crown and the diagonal-brace feet, so it clips neither.
        g.box(f"r10_hoist_bracket_ledge_{tag}_r", [0.35, 0.07, 0.05],
              [Wu_cx + sx * 0.675, r10_hr_y, r10_hr_z - 0.04 - 0.025])
        g.mat(f"r10_hoist_bracket_ledge_{tag}", f"r10_hoist_bracket_ledge_{tag}_r", "painted-iron")
        parts.append(f"r10_hoist_bracket_ledge_{tag}")

    # --- 44. REAR ALPINE TIMBER BENCH & STACKED SPLIT-LOG WOODPILE -------------------------------
    # Tucked on the grade just outside the rear plinth (y > L2 + 0.14) in the clean central bay
    # between the two rear windows; grounded at BUTT, clear of quoins and the rear-west rain barrel.
    r10_gz = 0.0 + BUTT
    r10_bench_y0 = L2 + 0.14 + BUTT
    for tag, lx in (("l", -0.70), ("r", 0.70)):
        for sub, ly in (("a", r10_bench_y0 + 0.04), ("b", r10_bench_y0 + 0.44)):
            g.box(f"r10_bench_leg_{tag}{sub}_r", [0.08, 0.08, 0.44], [lx, ly, r10_gz + 0.22])
            g.mat(f"r10_bench_leg_{tag}{sub}", f"r10_bench_leg_{tag}{sub}_r", "timber")
            parts.append(f"r10_bench_leg_{tag}{sub}")
    for i, ly in enumerate((r10_bench_y0 + 0.12, r10_bench_y0 + 0.262, r10_bench_y0 + 0.404)):
        filleted_box(g, f"r10_bench_seat{i}", [1.56, 0.14, 0.045],
                     at=[0.0, ly, r10_gz + 0.4625 + BUTT], width=0.012, segments=2, mode="fwn")
        g.mat(f"r10_bench_seat{i}_m", f"r10_bench_seat{i}", "timber")
        parts.append(f"r10_bench_seat{i}_m")
    g.box("r10_bench_stretcher_r", [1.318, 0.05, 0.06],
          [0.0, r10_bench_y0 + 0.44, r10_gz + 0.10])
    g.mat("r10_bench_stretcher", "r10_bench_stretcher_r", "timber")
    parts.append("r10_bench_stretcher")

    # Stacked split-log woodpile beside the bench (round logs along X, three bonded tiers).
    for row, (rz, count, dy0) in enumerate(((r10_gz + 0.065, 4, 0.065),
                                            (r10_gz + 0.197, 4, 0.065),
                                            (r10_gz + 0.329, 3, 0.065))):
        for k in range(count):
            ly = r10_bench_y0 + dy0 + k * 0.132
            g.rod(f"r10_log_{row}{k}", [0.95, ly, rz], [1.85, ly, rz],
                  0.065, sides=8, cap="ngon")
            g.mat(f"r10_log_{row}{k}_m", f"r10_log_{row}{k}", "timber")
            parts.append(f"r10_log_{row}{k}_m")

    # Swap every detailed raw part for its relief-baked successor (identical mesh, no duplicates).
    parts = [r9_replace.get(p, p) for p in parts]

    g.join("watermill", *parts)
    ports = {
        "base": port([0, 0, 0], [0, 0, -1], "footing"),
        "front": port([0, -L2, 0], [0, -1, 0], "facade"),
    }
    kit.module("alpine-watermill", controls, g, "watermill", ports)


def main():
    kit = Kit(OUT_ROOT, "recipes/site/coevolution", "site-coevolution")
    build_watermill(kit)
    kit.close()
    print("Built alpine-watermill (Gen 10 — FINAL MASTER: Interior Mahlgang, Flume Spout, Blumenkästen & Rear Bench)")


if __name__ == "__main__":
    main()

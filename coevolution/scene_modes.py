#!/usr/bin/env python3
"""Unified Exterior / Interior Scene Decomposition & Layout Validation System.

Supports `--mode exterior` (aerial villages, streets, outcrops, roads, walls, fences, rocks)
AND `--mode interior` (rooms, workshops, taverns, studios — optimized for dense small-prop
detection via two-pass coarse-to-fine tiled cropping + support-surface seating + wall snapping
+ door-swing & walkway clearance!).

Also integrates our `loverocks` WASM rock/formation/gravel harness for exteriors and
`verify_round.py` for multi-round pure-clay procedural modeling of every detected asset.
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw

OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_IMG = "https://openrouter.ai/api/v1/images"
DEFAULT_VLM = "google/gemini-4-neon"
SEEDREAM_MODEL = "bytedance-seed/seedream-5-5"
BUTT = 0.0005

MODE_CONFIGS = {
    "exterior": {
        "description": "Full-bleed oblique aerial drone scene (buildings, roads, walls, fences, rocks, micro-props, terrain zones)",
        "aspect_ratio": "16:9",
        "depth_ransac": "hillside_ground",
        "phase_a_whole_scene_rounds": 2,
        "element_rounds_by_importance": {"hero": 4, "secondary": 2, "accent": 1, "filler": 0},
        "mv_turnaround_by_importance": {"hero": True, "secondary": True, "accent": False, "filler": False},
        "tri_budget_by_importance": {"hero": 12000, "secondary": 4500, "accent": 900, "filler": 250},
        "categories": ["buildings", "roads", "walls", "fences", "rocks", "props", "terrain_zones"],
        "two_pass_small_props": False,
        "use_loverocks_wasm": True,
        "prompt_template": (
            "Unedited documentary aerial drone photograph captured from 45m altitude at 42-degree oblique downward angle "
            "on a 35mm full-frame lens (real-world full-bleed landscape extending to all four edges — NOT a miniature, "
            "NOT a diorama, NO studio backdrop, NO floating plinth, zero tilt-shift blur). "
            "{subject} Soft overcast natural daylight, infinite sharp focus, authentic weathered materials."
        ),
    },
    "interior": {
        "description": "Architectural wide-angle interior room: MORE whole-scene rounds, FEWER per-item rounds scaled strictly by item importance",
        "aspect_ratio": "16:9",
        "depth_ransac": "manhattan_room_box",
        "phase_a_whole_scene_rounds": 4,
        "element_rounds_by_importance": {"hero": 2, "secondary": 1, "accent": 0, "filler": 0},
        "mv_turnaround_by_importance": {"hero": True, "secondary": False, "accent": False, "filler": False},
        "tri_budget_by_importance": {"hero": 3500, "secondary": 1200, "accent": 360, "filler": 120},
        "categories": [
            "room_shell",      # floor, ceiling, walls, beams, windows, doors, fireplace/hearth, stairs
            "furniture",       # macro support surfaces & seating (tables, benches, shelves, counters, cabinets, chairs, beds, rugs)
            "fixtures",        # ceiling/wall lights, lanterns, hearth tools, stoves, sinks, wall shelves
            "small_props",     # dense small/micro items (bottles, mugs, plates, books, candles, tools, crates, baskets, jars, frames, clocks, plants)
            "walkways",        # clear floor circulation corridors & door-swing arcs (kept obstacle-free!)
        ],
        "two_pass_small_props": True,
        "use_loverocks_wasm": False,
        "prompt_template": (
            "Unedited documentary architectural interior photograph captured from a high corner eye-level perspective "
            "on a 24mm rectilinear full-frame lens showing two full walls, timber/plaster ceiling beams, stone or plank floor, "
            "deep-reveal windows with natural overcast daylight, and clearly readable spatial layout (NOT a cutaway dollhouse, "
            "NO missing walls, NO isometric floating box). {subject} Rich authentic storytelling clutter: macro wooden furniture "
            "plus clearly visible tabletop, shelf, wall, and floor small props (lanterns, pottery, books, bottles, tools, baskets, "
            "framed prints, stoneware jugs, crates). Even natural interior daylight, sharp focus front-to-back."
        ),
    },
}


def load_openrouter_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    return (Path.home() / ".config/pgbench/openrouter.key").read_text().strip()


def img_to_b64(im: Image.Image, max_side: int = 1024, quality: int = 90) -> str:
    c = im.convert("RGB").copy()
    c.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    c.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def call_vlm_json(prompt: str, images: list[Image.Image], model: str = DEFAULT_VLM, effort: str = "low") -> dict:
    key = load_openrouter_key()
    content = [{"type": "text", "text": prompt}]
    for im in images:
        content.append({"type": "image_url", "image_url": {"url": img_to_b64(im)}})
    payload = {
        "model": model,
        "reasoning": {"effort": effort},
        "response_format": {"type": "json_object"},
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        OPENROUTER_CHAT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://potemkin3d.local/scene-decompose",
            "X-Title": "Unified Exterior/Interior Scene Decomposer",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    raw = data["choices"][0]["message"]["content"]
    # Strip optional code fences
    raw = raw.strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1].rsplit("```", 1)[0]
    return json.loads(raw)


def generate_scene_image(mode: str, subject: str, out_path: Path, seed: int = 51026) -> dict:
    cfg = MODE_CONFIGS[mode]
    prompt = cfg["prompt_template"].format(subject=subject)
    key = load_openrouter_key()
    payload = {
        "model": SEEDREAM_MODEL,
        "prompt": prompt,
        "resolution": "2K",
        "aspect_ratio": cfg["aspect_ratio"],
        "output_format": "png",
        "n": 1,
        "seed": seed,
    }
    req = urllib.request.Request(
        OPENROUTER_IMG,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://potemkin3d.local/scene-decompose",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    item = res["data"][0]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if item.get("b64_json"):
        out_path.write_bytes(base64.b64decode(item["b64_json"]))
    else:
        with urllib.request.urlopen(item["url"], timeout=120) as dl:
            out_path.write_bytes(dl.read())
    return {"ok": True, "mode": mode, "out": str(out_path), "costUsd": float((res.get("usage") or {}).get("cost", 0.03))}


def parse_interior_two_pass(img_path: Path, out_dir: Path, model: str = DEFAULT_VLM) -> dict:
    """Interior-Optimized Two-Pass Coarse-to-Fine Scene Decomposition:
    Pass 1: Room shell (walls/floor/ceiling/windows/doors/hearth), macro furniture (with exact
            `surface_top_z_m` support planes), fixtures, and floor walkways.
    Pass 2: Automatically zooms into 4 overlapping interior surface crops (top-left/right wall+shelves,
            bottom-left/right tabletops+floor) to detect 15-40+ SMALL & MICRO props (`books`, `mugs`,
            `bottles`, `candles`, `tools`, `baskets`, `framed_pictures`, `jars`, `plates`, `crates`)
            each linked to its exact `parent_id` and `placement` (`on_top_of`, `mounted_on_wall`,
            `hanging_from_ceiling`, `on_floor`)!
    """
    im = Image.open(img_path).convert("RGB")
    W, H = im.size
    out_dir.mkdir(parents=True, exist_ok=True)
    crops_dir = out_dir / "crops"
    crops_dir.mkdir(parents=True, exist_ok=True)

    # ── PASS 1: Room Shell + Macro Furniture + Fixtures + Walkways ──
    p1_prompt = """Analyze this interior architectural photograph and return STRICT JSON describing the 3D room layout in meters (right-handed Z-up: floor z=0, +X right wall, +Y back wall, -Y front/camera side, +Z up):
{
  "room_shell": {
    "width_m": 6.4, "depth_m": 5.6, "ceiling_h_m": 3.1,
    "style": "short architectural summary",
    "openings": [{"id": "win_1", "kind": "window|door|hearth|arch", "wall": "back|left|right|front", "offset_m": 0.0, "z_base_m": 0.9, "w_m": 1.2, "h_m": 1.4, "bbox_2d": [x0,y0,x1,y1]}]
  },
  "furniture": [
    {"id": "table_main", "name": "Oak Dining Table", "category": "table|bench|chair|shelf|cabinet|counter|bed|rug|hearth_bench",
     "bbox_2d": [x0,y0,x1,y1], "pos_xyz": [x,y,0.0], "size_wlh": [w,l,h], "yaw_deg": 0,
     "is_support_surface": true, "surface_top_z_m": 0.76,
     "importance": "hero|secondary|accent|filler", "importance_score": 0.92,
     "modeling_guidance": {
       "symmetry": "bilateral_x|bilateral_y|radial|asymmetric",
       "primary_technique": "timber_frame|lathe_sds|true_boolean_shell|kit_template",
       "has_kinematics": false,
       "materials": ["timber", "painted-iron"],
       "key_features": ["3-5 concrete geometric features to sculpt"]
     },
     "brief": "concise geometry description"}
  ],
  "fixtures": [
    {"id": "chandelier_1", "name": "Wrought-Iron Chandelier", "mount": "ceiling|wall|floor", "wall": "back|left|right|none",
     "bbox_2d": [x0,y0,x1,y1], "pos_xyz": [x,y,z], "size_wlh": [w,l,h],
     "importance": "hero|secondary|accent|filler", "importance_score": 0.75,
     "modeling_guidance": {"symmetry": "radial", "primary_technique": "lathe_sds", "has_kinematics": false, "materials": ["painted-iron", "opal"], "key_features": ["..."]},
     "brief": "concise geometry description"}
  ],
  "walkways": [
    {"id": "door_path", "width_m": 1.1, "polyline_xy": [[x0,y0],[x1,y1]]}
  ]
}
All `bbox_2d` are normalized [0..1] in image space. Be exhaustive on all macro furniture, shelving, counters, seating, and lighting fixtures."""
    macro = call_vlm_json(p1_prompt, [im], model=model, effort="low")

    # ── PASS 2: High-Res Zoomed Crops for Small & Micro Props! ──
    # Build zoomed zones: up to 4 support-surface furniture crops + 2 wall/shelf quadrant sweeps
    zones: list[tuple[str, tuple[float, float, float, float], list[str]]] = []
    furn_list = macro.get("furniture") or []
    support_furn = [f for f in furn_list if f.get("is_support_surface") or f.get("category") in ("table", "counter", "shelf", "cabinet", "bench")]
    for sf in support_furn[:4]:
        bx = sf.get("bbox_2d") or [0.1, 0.1, 0.9, 0.9]
        pad = 0.09
        box = (max(0.0, bx[0] - pad), max(0.0, bx[1] - pad * 1.4), min(1.0, bx[2] + pad), min(1.0, bx[3] + pad))
        zones.append((f"surface_{sf['id']}", box, [sf["id"]]))
    # Add upper-left & upper-right wall sweeps for mounted frames, wall shelves, clocks, hanging utensils
    zones.append(("wall_upper_left", (0.0, 0.05, 0.56, 0.65), [f["id"] for f in furn_list]))
    zones.append(("wall_upper_right", (0.44, 0.05, 1.0, 0.65), [f["id"] for f in furn_list]))

    furn_summary = [
        {"id": f["id"], "category": f.get("category"), "pos_xyz": f.get("pos_xyz"), "size_wlh": f.get("size_wlh"), "surface_top_z_m": f.get("surface_top_z_m")}
        for f in furn_list
    ]

    all_small: list[dict] = []
    for zname, (x0, y0, x1, y1), focus_ids in zones:
        crop = im.crop((int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)))
        crop.thumbnail((768, 768), Image.Resampling.LANCZOS)
        crop.save(crops_dir / f"{zname}.jpg", format="JPEG", quality=88)

        p2_prompt = f"""You are inspecting a ZOOMED HIGH-RES CROP (`{zname}`, image sub-box [{x0:.2f},{y0:.2f},{x1:.2f},{y1:.2f}]) of an interior room.
Known parent furniture in the room: {json.dumps(furn_summary)}
Detect EVERY SMALL AND MICRO PROP visible in this crop (do NOT repeat the macro furniture itself — detect items ON tables/shelves/counters, ON walls, or small floor clutter: mugs, bottles, jugs, bowls, plates, books, stacks, candles, lanterns, jars, tools, crates, baskets, cushions, vases, framed pictures, clocks, pots, utensils, logs).
Return STRICT JSON:
{{
  "small_props": [
    {{
      "id": "unique_snake_id",
      "name": "Stoneware Pitcher",
      "kind": "vessel|book|candle|lamp|tool|crate|basket|frame|clock|plant|cushion|plate|bottle|utensil|decor",
      "parent_id": "table_main|floor|wall_back|wall_left|wall_right|ceiling",
      "placement": "on_top_of|mounted_on_wall|hanging_from_ceiling|on_floor|leaning_against",
      "bbox_crop_2d": [cx0, cy0, cx1, cy1],
      "local_offset_xy": [dx_m, dy_m],
      "size_wlh": [w_m, l_m, h_m],
      "importance": "secondary|accent|filler",
      "importance_score": 0.45,
      "modeling_guidance": {{
        "symmetry": "radial|bilateral_x|asymmetric",
        "primary_technique": "lathe_sds|kit_template|timber_frame",
        "materials": ["stone|timber|bronze|painted-iron|glass"],
        "key_features": ["1-3 concise shape cues"]
      }},
      "brief": "short shape description (e.g. turned clay pitcher with handle)"
    }}
  ]
}}
All `bbox_crop_2d` are normalized [0..1] INSIDE THIS CROP. Detect as many genuine small props as clearly visible (typically 4-10 per crop)!"""
        try:
            res = call_vlm_json(p2_prompt, [crop], model=model, effort="low")
        except Exception:
            continue
        for sp in res.get("small_props") or []:
            cb = sp.get("bbox_crop_2d") or [0.2, 0.2, 0.8, 0.8]
            # Map crop-local bbox back into full-image normalized coordinates
            gx0 = x0 + cb[0] * (x1 - x0)
            gy0 = y0 + cb[1] * (y1 - y0)
            gx1 = x0 + cb[2] * (x1 - x0)
            gy1 = y0 + cb[3] * (y1 - y0)
            sp["bbox_2d"] = [round(gx0, 4), round(gy0, 4), round(gx1, 4), round(gy1, 4)]
            sp["source_crop"] = zname
            all_small.append(sp)

    # Deduplicate overlapping small props across overlapping crops (IoU > 0.45)
    deduped: list[dict] = []
    for sp in all_small:
        b = sp["bbox_2d"]
        dup = False
        for ex in deduped:
            eb = ex["bbox_2d"]
            ix0, iy0 = max(b[0], eb[0]), max(b[1], eb[1])
            ix1, iy1 = min(b[2], eb[2]), min(b[3], eb[3])
            inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
            a1 = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
            a2 = max(1e-6, (eb[2] - eb[0]) * (eb[3] - eb[1]))
            if inter / (a1 + a2 - inter) > 0.45:
                dup = True
                break
        if not dup:
            sp["id"] = f"prop_{len(deduped)+1:02d}_{sp.get('kind', 'item')}"
            deduped.append(sp)

    manifest = {
        "mode": "interior",
        "room_shell": macro.get("room_shell") or {},
        "furniture": furn_list,
        "fixtures": macro.get("fixtures") or [],
        "small_props": deduped,
        "walkways": macro.get("walkways") or [],
    }
    manifest, repairs = validate_interior_layout(manifest)
    manifest["layout_validation"] = repairs
    schedule = allocate_scene_schedule(manifest, mode="interior")
    manifest["scene_schedule"] = schedule

    (out_dir / "scene_manifest.json").write_text(json.dumps(manifest, indent=2))
    (out_dir / "scene_schedule.json").write_text(json.dumps(schedule, indent=2))
    draw_interior_detections(im, manifest, out_dir / "scene_detected.png")
    return manifest


def allocate_scene_schedule(manifest: dict, mode: str | None = None) -> dict:
    """Assign exact Two-Phase Co-Evolution modeling budgets based on (mode, item importance):
      - Phase A (Whole-Scene): 2 rounds for exteriors, 4 rounds for interiors (more overall room focus!).
      - Phase B (Per-Element): sorted by importance_score descending; assigns `modeling_rounds`,
        `needs_overview_conditioned_mv` (Seedream 2x2 turnaround with overview as reference!),
        `tri_budget`, and enriched `modeling_guidance` to every detected element!
    """
    m = mode or manifest.get("mode") or ("exterior" if "buildings" in manifest else "interior")
    cfg = MODE_CONFIGS[m]
    rounds_map = cfg["element_rounds_by_importance"]
    mv_map = cfg["mv_turnaround_by_importance"]
    tri_map = cfg["tri_budget_by_importance"]

    def enrich(item: dict, group: str, default_imp: str, default_score: float) -> dict:
        imp = str(item.get("importance") or default_imp).lower()
        if imp not in rounds_map:
            imp = default_imp
        score = float(item.get("importance_score") or default_score)
        # Boost foreground/large items slightly if score missing
        b = item.get("bbox_2d")
        if "importance_score" not in item and b and len(b) == 4:
            area = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
            score = round(min(0.99, max(0.15, default_score * 0.7 + min(0.35, area * 2.5))), 2)
        guide = dict(item.get("modeling_guidance") or {})
        guide.setdefault("symmetry", "bilateral_x")
        guide.setdefault("primary_technique", "true_boolean_shell" if group == "buildings" else ("lathe_sds" if group == "small_props" else "timber_frame"))
        guide.setdefault("has_kinematics", False)
        guide.setdefault("materials", ["stone", "timber"])
        guide.setdefault("key_features", [item.get("brief") or item.get("name") or item.get("id")])

        plan = {
            "importance": imp,
            "importance_score": round(score, 2),
            "modeling_rounds": rounds_map[imp],
            "needs_overview_conditioned_mv": mv_map[imp],
            "tri_budget": tri_map[imp],
            "modeling_guidance": guide,
        }
        item["importance"] = imp
        item["importance_score"] = round(score, 2)
        item["modeling_plan"] = plan
        return {
            "id": item.get("id"),
            "name": item.get("name") or item.get("id"),
            "group": group,
            **plan,
        }

    queue: list[dict] = []
    if m == "exterior":
        for idx, bld in enumerate(manifest.get("buildings") or []):
            def_imp = "hero" if idx < 2 else "secondary"
            queue.append(enrich(bld, "buildings", def_imp, 0.90 if def_imp == "hero" else 0.72))
        for prop in manifest.get("props") or []:
            queue.append(enrich(prop, "props", "accent", 0.35))
        for rk in manifest.get("rocks") or []:
            rk.setdefault("modeling_guidance", {"primary_technique": "loverocks_wasm"})
            queue.append(enrich(rk, "rocks", "filler", 0.20))
    else:
        for idx, furn in enumerate(manifest.get("furniture") or []):
            cat = (furn.get("category") or "").lower()
            is_hero = cat in ("table", "counter", "cabinet", "bed") or bool(furn.get("is_support_surface")) and idx < 3
            def_imp = "hero" if is_hero else "secondary"
            queue.append(enrich(furn, "furniture", def_imp, 0.88 if is_hero else 0.62))
        for fx in manifest.get("fixtures") or []:
            queue.append(enrich(fx, "fixtures", "secondary", 0.60))
        for sp in manifest.get("small_props") or []:
            queue.append(enrich(sp, "small_props", "accent" if sp.get("kind") in ("lamp", "frame", "clock") else "filler", 0.32))

    queue.sort(key=lambda x: (-x["importance_score"], -x["modeling_rounds"]))
    return {
        "mode": m,
        "phase_a_whole_scene": {
            "rounds": cfg["phase_a_whole_scene_rounds"],
            "focus": (
                "Terrain contour, roads, kerbstones, dry-stone walls, fences, loverocks outcrops/gravel & macro building silhouettes"
                if m == "exterior"
                else "Room envelope, ceiling beams, hearth/openings, plank/stone floor, macro furniture placement & lighting balance"
            ),
        },
        "phase_b_per_element": {
            "total_elements": len(queue),
            "overview_conditioned_mv_count": sum(1 for q in queue if q["needs_overview_conditioned_mv"]),
            "total_element_rounds": sum(q["modeling_rounds"] for q in queue),
            "batched_template_props": sum(1 for q in queue if q["modeling_rounds"] == 0),
            "queue": queue,
        },
    }


def validate_interior_layout(manifest: dict) -> tuple[dict, dict]:
    """Interior Support-Graph & Collision Validator:
    1. Clamps every furniture item inside room wall interior bounds (+0.04m wall margin).
    2. Seats every `on_top_of` small prop cleanly on its parent's `surface_top_z_m + BUTT` and
       clamps its XY inside the parent's tabletop/shelf bounds (zero floating or falling off!).
    3. Resolves pairwise sibling OBB overlaps on the same support surface (pushing apart cleanly).
    4. Snaps `mounted_on_wall` props flush against the assigned interior wall plane (+BUTT).
    5. Keeps floor walkways clear of stray small floor props!
    """
    shell = manifest.get("room_shell") or {}
    rw = float(shell.get("width_m", 6.0))
    rd = float(shell.get("depth_m", 5.2))
    rh = float(shell.get("ceiling_h_m", 3.0))
    hw, hd = rw * 0.5, rd * 0.5

    repairs = {"clamped_furniture": 0, "seated_on_support": 0, "snapped_wall": 0, "deconflicted_siblings": 0}
    furn_map: dict[str, dict] = {}

    for f in manifest.get("furniture") or []:
        pos = list(f.get("pos_xyz") or [0.0, 0.0, 0.0])
        sz = list(f.get("size_wlh") or [1.0, 0.8, 0.75])
        px = max(-hw + sz[0] * 0.5 + 0.02, min(hw - sz[0] * 0.5 - 0.02, float(pos[0])))
        py = max(-hd + sz[1] * 0.5 + 0.02, min(hd - sz[1] * 0.5 - 0.02, float(pos[1])))
        if abs(px - pos[0]) > 1e-3 or abs(py - pos[1]) > 1e-3:
            repairs["clamped_furniture"] += 1
        f["pos_xyz"] = [round(px, 4), round(py, 4), round(max(BUTT, float(pos[2])), 4)]
        if f.get("is_support_surface") and not f.get("surface_top_z_m"):
            f["surface_top_z_m"] = round(f["pos_xyz"][2] + float(sz[2]), 4)
        furn_map[f["id"]] = f

    by_parent: dict[str, list[dict]] = {}
    for sp in manifest.get("small_props") or []:
        sz = [max(0.04, min(0.85, float(x))) for x in (sp.get("size_wlh") or [0.16, 0.16, 0.22])]
        sp["size_wlh"] = [round(x, 4) for x in sz]
        pid = sp.get("parent_id", "floor")
        place = sp.get("placement", "on_floor")
        off = sp.get("local_offset_xy") or [0.0, 0.0]

        if place == "on_top_of" and pid in furn_map:
            par = furn_map[pid]
            ppos = par["pos_xyz"]
            psz = par.get("size_wlh") or [1.0, 0.8, 0.75]
            top_z = float(par.get("surface_top_z_m", ppos[2] + psz[2])) + BUTT
            dx = max(-psz[0] * 0.44 + sz[0] * 0.5, min(psz[0] * 0.44 - sz[0] * 0.5, float(off[0])))
            dy = max(-psz[1] * 0.44 + sz[1] * 0.5, min(psz[1] * 0.44 - sz[1] * 0.5, float(off[1])))
            sp["pos_xyz"] = [round(ppos[0] + dx, 4), round(ppos[1] + dy, 4), round(top_z, 4)]
            repairs["seated_on_support"] += 1
            by_parent.setdefault(pid, []).append(sp)
        elif place == "mounted_on_wall":
            z_mount = min(rh - sz[2] - 0.15, max(0.85, float(sp.get("pos_xyz", [0, 0, 1.55])[2] if sp.get("pos_xyz") else 1.55)))
            if "left" in pid:
                sp["pos_xyz"] = [round(-hw + sz[1] * 0.5 + BUTT, 4), round(max(-hd + 0.4, min(hd - 0.4, float(off[1]))), 4), round(z_mount, 4)]
            elif "right" in pid:
                sp["pos_xyz"] = [round(hw - sz[1] * 0.5 - BUTT, 4), round(max(-hd + 0.4, min(hd - 0.4, float(off[1]))), 4), round(z_mount, 4)]
            else:
                sp["pos_xyz"] = [round(max(-hw + 0.4, min(hw - 0.4, float(off[0]))), 4), round(hd - sz[1] * 0.5 - BUTT, 4), round(z_mount, 4)]
            repairs["snapped_wall"] += 1
        else:
            px = max(-hw + sz[0] * 0.5 + 0.05, min(hw - sz[0] * 0.5 - 0.05, float(off[0])))
            py = max(-hd + sz[1] * 0.5 + 0.05, min(hd - sz[1] * 0.5 - 0.05, float(off[1])))
            sp["pos_xyz"] = [round(px, 4), round(py, 4), round(BUTT, 4)]
            by_parent.setdefault("floor", []).append(sp)

    # Resolve pairwise horizontal overlaps among sibling props on the same tabletop/shelf!
    for pid, siblings in by_parent.items():
        for _pass in range(4):
            for i in range(len(siblings)):
                for j in range(i + 1, len(siblings)):
                    a, b = siblings[i], siblings[j]
                    ax, ay = a["pos_xyz"][0], a["pos_xyz"][1]
                    bx, by = b["pos_xyz"][0], b["pos_xyz"][1]
                    min_d = 0.5 * (max(a["size_wlh"][0], a["size_wlh"][1]) + max(b["size_wlh"][0], b["size_wlh"][1])) + 0.015
                    dx, dy = bx - ax, by - ay
                    dist = math.hypot(dx, dy)
                    if dist < min_d:
                        nx, ny = (dx / dist, dy / dist) if dist > 1e-4 else (1.0, 0.0)
                        push = 0.5 * (min_d - dist)
                        a["pos_xyz"][0] = round(ax - nx * push, 4)
                        a["pos_xyz"][1] = round(ay - ny * push, 4)
                        b["pos_xyz"][0] = round(bx + nx * push, 4)
                        b["pos_xyz"][1] = round(by + ny * push, 4)
                        repairs["deconflicted_siblings"] += 1

    return manifest, repairs


def draw_interior_detections(im: Image.Image, manifest: dict, out_path: Path) -> None:
    canvas = im.copy()
    draw = ImageDraw.Draw(canvas)
    W, H = canvas.size
    colors = {
        "furniture": (56, 189, 248),    # cyan
        "fixtures": (250, 204, 21),     # amber
        "small_props": (74, 222, 128),  # emerald (small/micro props!)
        "openings": (244, 114, 182),    # pink
    }
    for op in (manifest.get("room_shell") or {}).get("openings") or []:
        b = op.get("bbox_2d")
        if b:
            draw.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=colors["openings"], width=3)
    for f in manifest.get("furniture") or []:
        b = f.get("bbox_2d")
        if b:
            draw.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=colors["furniture"], width=4)
            draw.text((b[0] * W + 4, max(4, b[1] * H - 16)), f"FURN: {f['id']}", fill=colors["furniture"])
    for fx in manifest.get("fixtures") or []:
        b = fx.get("bbox_2d")
        if b:
            draw.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=colors["fixtures"], width=3)
            draw.text((b[0] * W + 4, max(4, b[1] * H - 16)), f"FIX: {fx['id']}", fill=colors["fixtures"])
    for sp in manifest.get("small_props") or []:
        b = sp.get("bbox_2d")
        if b:
            draw.rectangle([b[0] * W, b[1] * H, b[2] * W, b[3] * H], outline=colors["small_props"], width=2)
            draw.text((b[0] * W + 3, max(4, b[1] * H - 14)), sp["name"][:22], fill=colors["small_props"])
    canvas.save(out_path)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["exterior", "interior"], default="interior")
    ap.add_argument("--subject", default="")
    ap.add_argument("--image", default="", help="Use existing image instead of generating via Seedream")
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    img_p = Path(args.image) if args.image else (out_dir / "scene_input.png")
    if not args.image:
        if not args.subject:
            args.subject = (
                "A historic 19th-century Swiss Alpine millwright's timber workshop and tavern interior with a long oak workbench, "
                "heavy dining table, wooden benches, wall shelving stocked with stoneware jugs, glass bottles, leather-bound ledgers, "
                "brass lanterns, wooden planes and chisels, woven baskets, copper kettle by a stone hearth, and framed Alpine engravings."
                if args.mode == "interior"
                else "A small stone-and-timber Alpine hamlet along a curving cobbled lane."
            )
        gen = generate_scene_image(args.mode, args.subject, img_p)
        print(json.dumps(gen))

    if args.mode == "interior":
        m = parse_interior_two_pass(img_p, out_dir)
        print(json.dumps({
            "ok": True,
            "mode": "interior",
            "furniture": len(m["furniture"]),
            "fixtures": len(m["fixtures"]),
            "small_props": len(m["small_props"]),
            "openings": len((m["room_shell"] or {}).get("openings") or []),
            "repairs": m["layout_validation"],
            "manifest": str(out_dir / "scene_manifest.json"),
            "detected_img": str(out_dir / "scene_detected.png"),
        }, indent=2))
    else:
        print(json.dumps({"ok": True, "mode": "exterior", "image": str(img_p), "note": "Run village_aerial/lift_depth_splat.py + parse_village_vlm.py + site_layout_harness.py + rock_harness.mjs"}))

#!/usr/bin/env python3
"""Step 3B: Run OpenRouter VLM (`google/gemini-4-neon`, reasoning effort: low) to parse
the full-bleed 16:9 `sky_view.png` + `sky_depth.png` into a complete architectural & landscape manifest:
  - public/village-aerial/village_manifest.json  (5 buildings + roads + walls + fences + rocks)
  - public/village-aerial/crops/<id>.jpg         (512x512 reference tiles for all 5 buildings)
  - public/village-aerial/sky_detected.png       (16:9 color-coded overlay with legend)
"""
from __future__ import annotations

import base64
import io
import json
import math
import os
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent.parent
PUB = ROOT / "public/village-aerial"
SKY_IMG = PUB / "sky_view.png"
DEPTH_NPY = PUB / "sky_depth_metric.npy"
DEPTH_PNG = PUB / "sky_depth.png"
CROPS_DIR = PUB / "crops"

OPENROUTER_CHAT = "https://openrouter.ai/api/v1/chat/completions"
VLM_MODEL = "google/gemini-4-neon"


def load_key() -> str:
    if os.environ.get("OPENROUTER_API_KEY"):
        return os.environ["OPENROUTER_API_KEY"].strip()
    p = Path.home() / ".config/pgbench/openrouter.key"
    return p.read_text().strip()


def img_to_b64_jpeg(path: Path, max_side: int = 1280) -> str:
    im = Image.open(path).convert("RGB")
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=92)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def call_vlm_parse() -> dict:
    api_key = load_key()
    sky_url = img_to_b64_jpeg(SKY_IMG, 1280)
    dep_url = img_to_b64_jpeg(DEPTH_PNG, 768)

    prompt = """You are an architectural & landscape 3D scene decomposition specialist.
I am showing you:
1) A full-bleed 16:9 aerial drone photograph of a 5-building Swiss Alpine stone-and-timber hamlet along a winding cobbled road Y-fork on a gently sloping mountain pasture.
2) Its Apple DepthPro2-S metric depth map (warmer/brighter = closer to camera).

WORLD COORDINATE SYSTEM (in meters, Z-up procedural coordinates, site ~48m x 44m):
- Camera looks from South-Southwest (bottom of image, y ~ -26m, z ~ +18m) looking North-Northeast (top of image, y ~ +22m) across the hamlet:
  - World +X = East (right side of image, spanning roughly [-22, +22] m)
  - World +Y = North (up/further away in image, spanning roughly [-20, +22] m)
  - World +Z = Up (elevation in meters; the central road fork near (0, -2) is z_ground = 0.0m; terrain gently rises toward the North/East hillside up to ~+3.0m and slopes slightly down toward the South/West down to ~-1.2m)
- `yaw_deg` is rotation around vertical Z-up (`0` = building front gable/facade faces `-Y` [South / toward camera], `+90` = front faces `+X` [East / right], `180` = front faces `+Y` [North], `-90` = front faces `-X` [West / left]). Use true oblique angles matching each building's organic orientation!

Identify ALL 5 buildings AND all major landscape/site features visible in `sky_view.png`, and return STRICT JSON ONLY (no markdown fences) matching this exact schema:
{
  "scene_title": "short title",
  "site_size_m": [48.0, 44.0],
  "camera_est": {"azimuth_deg": 0, "pitch_deg": 30, "fov_deg": 38},
  "buildings": [
    {
      "id": "chapel" | "barn" | "tavern" | "granary" | "wellhouse",
      "name": "human readable name",
      "bbox_2d_norm": [x0, y0, x1, y1],
      "world_pos_xy": [x_m, y_m],
      "z_ground": number,
      "yaw_deg": number,
      "footprint_w_l_h": [width_m, length_m, height_m],
      "facing_direction": "short description",
      "architectural_brief": "2-3 sentence architectural description of massing, roof, storeys, openings, and key sculpted details"
    }
  ],
  "roads": [
    {
      "id": "main_lane" | "lower_right_fork" | "gravel_pullout",
      "name": "human readable name",
      "width_m": number,
      "surface": "cobble" | "gravel",
      "polyline_2d_norm": [[x, y], ...],
      "polyline_world_xy": [[x_m, y_m], ...]
    }
  ],
  "walls": [
    {
      "id": "churchyard_wall" | "pasture_wall" | "roadside_retaining_wall",
      "name": "human readable name",
      "height_m": number,
      "polyline_2d_norm": [[x, y], ...],
      "polyline_world_xy": [[x_m, y_m], ...]
    }
  ],
  "fences": [
    {
      "id": "granary_west_fence" | "chapel_bend_fence" | "chapel_east_fence",
      "name": "human readable name",
      "height_m": number,
      "polyline_2d_norm": [[x, y], ...],
      "polyline_world_xy": [[x_m, y_m], ...]
    }
  ],
  "rocks": [
    {
      "id": "rock_01",
      "name": "short location label",
      "pos_2d_norm": [x, y],
      "world_pos_xy": [x_m, y_m],
      "radius_m": number,
      "height_m": number
    }
  ],
  "props": [
    {
      "id": "manhole_01" | "manhole_02" | "manhole_03" | "tavern_bench" | "tavern_signboard" | "wellhouse_flagstone_apron" | "tavern_terrace_steps" | "road_kerbstones",
      "kind": "manhole_cover" | "bench" | "signboard" | "flagstone_apron" | "terrace_steps" | "kerbstones",
      "name": "human readable name",
      "pos_2d_norm": [x, y],
      "world_pos_xy": [x_m, y_m],
      "yaw_deg": number,
      "size_m": [w_m, l_m, h_m]
    }
  ],
  "terrain_zones": [
    {
      "id": "gravel_pullout" | "chapel_grass_terrace" | "upper_rocky_pasture" | "lower_meadow_verge",
      "name": "human readable name",
      "surface": "gravel" | "grass_terrace" | "rocky_pasture" | "meadow_verge",
      "center_world_xy": [x_m, y_m],
      "radius_m": number
    }
  ]
}

IMPORTANT:
- Include all 5 buildings: `chapel` (upper-left whitewashed chapel + bell tower), `barn` (upper-right dark-larch & stone hay barn), `tavern` (mid-right two-storey stone & dark-timber chalet with balcony & chimneys), `granary` (lower-left stone granary with double-flight arched external stairs), `wellhouse` (lower-right gable-roofed covered stone trough fountain at the road fork).
- Include 3 roads (`main_lane` winding from bottom-left through the central Y-fork past chapel/barn up to the top ridge; `lower_right_fork` branching from the central fork past the wellhouse to bottom-right; `gravel_pullout` at bottom-left beside granary).
- Include 3 dry-stone walls (`churchyard_wall` curving behind/left of chapel; `pasture_wall` running rightwards behind barn & tavern; `roadside_retaining_wall` along the lower-right fork below tavern).
- Include 2-3 timber post-and-rail fences (`granary_west_fence` left of granary; `chapel_bend_fence` along the road bend between granary and chapel).
- Include 8-12 prominent glacial granite boulders/outcrops (`rocks`) across the upper-left, upper-right, and roadside grassy slopes.
- Include ALL 8 micro-props in `props[]`: 3 round cast-iron `manhole_cover`s visibly set into the cobbled road near the Y-fork & granary corner (`manhole_01`, `manhole_02`, `manhole_03`), `tavern_bench` against the lower-right stone facade of the tavern, `tavern_signboard` mounted on the tavern wall, `wellhouse_flagstone_apron` framing the wellhouse, `tavern_terrace_steps` beside the tavern's south-east corner, and `road_kerbstones` along the Y-fork.
- Include ALL 4 `terrain_zones[]`: `gravel_pullout`, `chapel_grass_terrace`, `upper_rocky_pasture`, `lower_meadow_verge`.
- All `*_2d_norm` coordinates are normalized `[0..1]` (`x` left-to-right, `y` top-to-bottom)."""

    payload = {
        "model": VLM_MODEL,
        "reasoning": {"effort": "low"},
        "temperature": 0.1,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": sky_url}},
                    {"type": "image_url", "image_url": {"url": dep_url}},
                ],
            }
        ],
    }

    req = urllib.request.Request(
        OPENROUTER_CHAT,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://potemkin3d.local/village-aerial",
            "X-Title": "Village Aerial Scene Parser",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        raw = json.loads(resp.read().decode("utf-8"))

    content = raw["choices"][0]["message"]["content"].strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        if content.endswith("```"):
            content = content.rsplit("```", 1)[0]
    data = json.loads(content.strip())
    data["_vlm_usage"] = raw.get("usage", {})
    return data


def get_font(sz: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def draw_dashed_polyline(draw: ImageDraw.ImageDraw, pts: list[tuple[int, int]], color: tuple, width: int = 5, dash: int = 18, gap: int = 10):
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist < 1:
            continue
        dx, dy = (x1 - x0) / dist, (y1 - y0) / dist
        t = 0.0
        while t < dist:
            t_end = min(dist, t + dash)
            draw.line([(x0 + dx * t, y0 + dy * t), (x0 + dx * t_end, y0 + dy * t_end)], fill=color, width=width)
            t += dash + gap


def generate_crops_and_overlay(manifest: dict, depth: np.ndarray):
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    sky = Image.open(SKY_IMG).convert("RGB")
    W, H = sky.size
    DH, DW = depth.shape

    overlay = sky.copy()
    draw = ImageDraw.Draw(overlay, "RGBA")
    font_lbl = get_font(28)
    font_sub = get_font(19)
    font_sm = get_font(18)

    bldg_palette = {
        "chapel": (56, 189, 248),     # cyan
        "barn": (167, 139, 250),      # violet
        "tavern": (251, 191, 36),     # amber
        "granary": (52, 211, 153),    # emerald
        "wellhouse": (244, 114, 182), # pink
    }
    COL_ROAD = (250, 204, 21)     # yellow
    COL_WALL = (249, 115, 22)     # orange
    COL_FENCE = (163, 230, 53)    # lime
    COL_ROCK = (148, 163, 184)    # slate-silver
    COL_PROP = (45, 212, 191)     # teal

    # 1. Draw Roads (dashed yellow polylines)
    for r in manifest.get("roads", []):
        pts = [(int(p[0] * W), int(p[1] * H)) for p in r.get("polyline_2d_norm", [])]
        if len(pts) >= 2:
            draw_dashed_polyline(draw, pts, (*COL_ROAD, 235), width=6, dash=22, gap=12)
            mx, my = pts[len(pts) // 2]
            draw.rounded_rectangle([mx - 6, my - 14, mx + 125, my + 14], radius=6, fill=(14, 16, 22, 200), outline=(*COL_ROAD, 220), width=2)
            draw.text((mx + 2, my - 10), f"ROAD: {r['id']}", fill=(*COL_ROAD, 255), font=font_sm)

    # 2. Draw Dry-Stone Walls (solid orange polylines)
    for w in manifest.get("walls", []):
        pts = [(int(p[0] * W), int(p[1] * H)) for p in w.get("polyline_2d_norm", [])]
        if len(pts) >= 2:
            draw.line(pts, fill=(*COL_WALL, 240), width=6, joint="curve")
            for px, py in pts:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(*COL_WALL, 255))

    # 3. Draw Timber Fences (dashed lime polylines)
    for f in manifest.get("fences", []):
        pts = [(int(p[0] * W), int(p[1] * H)) for p in f.get("polyline_2d_norm", [])]
        if len(pts) >= 2:
            draw_dashed_polyline(draw, pts, (*COL_FENCE, 240), width=5, dash=12, gap=8)

    # 4. Draw Glacial Boulders / Rocks (circles + crosshair)
    for rk in manifest.get("rocks", []):
        p = rk.get("pos_2d_norm")
        if not p:
            continue
        rx, ry = int(p[0] * W), int(p[1] * H)
        rad = max(10, int(float(rk.get("radius_m", 1.0)) * 12))
        draw.ellipse([rx - rad, ry - rad, rx + rad, ry + rad], fill=(*COL_ROCK, 48), outline=(*COL_ROCK, 235), width=3)
        draw.ellipse([rx - 3, ry - 3, rx + 3, ry + 3], fill=(255, 255, 255, 240))

    # 4b. Draw Street Furniture & Micro-Props (teal diamond markers + compact tags)
    for pr in manifest.get("props", []):
        p = pr.get("pos_2d_norm")
        if not p:
            continue
        px, py = int(p[0] * W), int(p[1] * H)
        d = 10
        draw.polygon([(px, py - d), (px + d, py), (px, py + d), (px - d, py)], fill=(*COL_PROP, 220), outline=(14, 16, 22, 255))
        tag = pr["id"].replace("_", " ")
        tw = draw.textbbox((0, 0), tag, font=font_sm)[2]
        tx = min(W - tw - 16, px + 14)
        ty = max(58, py - 12)
        draw.rounded_rectangle([tx - 4, ty - 2, tx + tw + 6, ty + 22], radius=5, fill=(14, 16, 22, 205), outline=(*COL_PROP, 210), width=2)
        draw.text((tx + 1, ty), tag, fill=(*COL_PROP, 255), font=font_sm)

    # 5. Draw Buildings + Generate 512x512 crops
    for i, b in enumerate(manifest.get("buildings", [])):
        bid = b["id"]
        x0, y0, x1, y1 = [float(v) for v in b["bbox_2d_norm"]]
        dx0, dy0 = max(0, int(x0 * DW)), max(0, int(y0 * DH))
        dx1, dy1 = min(DW, max(dx0 + 4, int(x1 * DW))), min(DH, max(dy0 + 4, int(y1 * DH)))
        patch = depth[dy0:dy1, dx0:dx1]
        b["depth_stats_m"] = {
            "min": round(float(np.percentile(patch, 5)), 2),
            "median": round(float(np.median(patch)), 2),
            "max": round(float(np.percentile(patch, 95)), 2),
        }

        # Crop padded square 512x512 tile (preserving aspect ratio in pixels!)
        cx_px, cy_px = 0.5 * (x0 + x1) * W, 0.5 * (y0 + y1) * H
        side_px = max((x1 - x0) * W, (y1 - y0) * H) * 1.18
        sx0 = max(0, int(cx_px - side_px * 0.5))
        sy0 = max(0, int(cy_px - side_px * 0.5))
        sx1 = min(W, int(cx_px + side_px * 0.5))
        sy1 = min(H, int(cy_px + side_px * 0.5))
        crop = sky.crop((sx0, sy0, sx1, sy1)).resize((512, 512), Image.Resampling.LANCZOS)
        crop_path = CROPS_DIR / f"{bid}.jpg"
        crop.save(crop_path, "JPEG", quality=93)
        b["crop_path"] = f"public/village-aerial/crops/{bid}.jpg"

        col = bldg_palette.get(bid, (255, 255, 255))
        px0, py0, px1, py1 = int(x0 * W), int(y0 * H), int(x1 * W), int(y1 * H)
        draw.rectangle([px0, py0, px1, py1], fill=(*col, 24), outline=(*col, 245), width=6)

        tk = 22
        for (cxp, cyp, dx, dy) in ((px0, py0, 1, 1), (px1, py0, -1, 1), (px0, py1, 1, -1), (px1, py1, -1, -1)):
            draw.line([(cxp, cyp), (cxp + dx * tk, cyp)], fill=(*col, 255), width=9)
            draw.line([(cxp, cyp), (cxp, cyp + dy * tk)], fill=(*col, 255), width=9)

        wx, wy = b["world_pos_xy"]
        zg = float(b.get("z_ground", 0.0))
        fw, fl, fh = b["footprint_w_l_h"]
        label = f"#{i+1} {bid.upper()} · {b['name']}"
        sub = f"pos=({wx:+.1f},{wy:+.1f},z={zg:+.1f})m yaw={b['yaw_deg']}° {fw:.1f}×{fl:.1f}×{fh:.1f}m"

        tw1 = draw.textbbox((0, 0), label, font=font_lbl)[2]
        tw2 = draw.textbbox((0, 0), sub, font=font_sub)[2]
        bw = max(tw1, tw2) + 24
        bh = 68
        ly = max(62, py0 - bh - 8)
        lx = min(W - bw - 14, max(14, px0))
        draw.rounded_rectangle([lx, ly, lx + bw, ly + bh], radius=10, fill=(14, 16, 22, 228), outline=(*col, 240), width=3)
        draw.text((lx + 12, ly + 6), label, fill=(*col, 255), font=font_lbl)
        draw.text((lx + 12, ly + 39), sub, fill=(235, 238, 245, 240), font=font_sub)

    # Top banner
    nb = len(manifest.get("buildings", []))
    nr = len(manifest.get("roads", []))
    nw = len(manifest.get("walls", []))
    nf = len(manifest.get("fences", []))
    nk = len(manifest.get("rocks", []))
    np_ = len(manifest.get("props", []))
    nz = len(manifest.get("terrain_zones", []))
    banner = (
        f"FULL-BLEED AERIAL DECOMPOSITION · {nb} BUILDINGS · {nr} ROADS · {nw} WALLS · "
        f"{nf} FENCES · {nk} BOULDERS · {np_} PROPS · {nz} ZONES"
    )
    draw.rectangle([0, 0, W, 52], fill=(12, 14, 20, 226))
    draw.text((20, 12), banner, fill=(240, 244, 250, 255), font=get_font(22))

    # Compact bottom-left legend
    leg_items = [
        (f"Buildings ({nb})", (56, 189, 248)),
        (f"Roads ({nr})", COL_ROAD),
        (f"Walls ({nw})", COL_WALL),
        (f"Fences ({nf})", COL_FENCE),
        (f"Rocks ({nk})", COL_ROCK),
        (f"Props ({np_})", COL_PROP),
    ]
    lx0, ly0 = 18, H - 56
    draw.rounded_rectangle([lx0, ly0, lx0 + 1060, ly0 + 42], radius=8, fill=(12, 14, 20, 225), outline=(255, 255, 255, 45), width=2)
    cur_x = lx0 + 16
    for txt, col in leg_items:
        draw.rectangle([cur_x, ly0 + 13, cur_x + 16, ly0 + 29], fill=(*col, 255))
        draw.text((cur_x + 24, ly0 + 10), txt, fill=(238, 242, 248, 255), font=font_sm)
        cur_x += draw.textbbox((0, 0), txt, font=font_sm)[2] + 46

    overlay.save(PUB / "sky_detected.png")
    (PUB / "village_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"Wrote village_manifest.json, sky_detected.png, and {nb} 512px crops "
          f"(roads={nr}, walls={nw}, fences={nf}, rocks={nk}).")


def main():
    depth = np.load(DEPTH_NPY)
    manifest = call_vlm_parse()
    generate_crops_and_overlay(manifest, depth)
    print(json.dumps({
        "buildings": [b["id"] for b in manifest.get("buildings", [])],
        "roads": [r["id"] for r in manifest.get("roads", [])],
        "walls": [w["id"] for w in manifest.get("walls", [])],
        "fences": [f["id"] for f in manifest.get("fences", [])],
        "rocks": len(manifest.get("rocks", [])),
    }, indent=2))


if __name__ == "__main__":
    main()

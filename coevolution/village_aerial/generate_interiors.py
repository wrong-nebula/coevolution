#!/usr/bin/env python3
"""Generate Seedream 5.5 interior photographs for all 4 walk-in Alpine Village buildings
(`chapel`, `tavern`, `granary`, `barn`) conditioned on `sky_view.png`, then run our
Two-Pass Coarse-to-Fine Interior Detector (`scene_modes.py`) on each to produce
`scene_manifest.json`, `scene_schedule.json`, and `scene_detected.png`!
"""
from __future__ import annotations

import base64
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "coevolution"))
import scene_modes as sm

PUB = ROOT / "public/village-aerial"
INTERIORS = PUB / "interiors"
OVERVIEW = PUB / "sky_view.png"

INTERIOR_SPECS = [
    {
        "id": "chapel",
        "name": "Whitewashed Alpine Stone Chapel Interior",
        "seed": 61001,
        "subject": (
            "Inside the small historic whitewashed Grisons Alpine stone chapel from this village: "
            "eye-level view from just inside the arched wooden entrance door looking down a stone-flagged central aisle "
            "flanked by two rows of simple weathered larch wooden pews (3 pews per side), recessed deep-reveal arched lancet windows "
            "along the thick whitewashed roughcast stone walls, a raised stone chancel step, a carved monolithic stone altar table "
            "with twin turned brass candlesticks and a wooden altar crucifix, a small timber corner pulpit on the left, "
            "wrought-iron wall sconce lanterns, and exposed dark alpine timber roof trusses above."
        ),
    },
    {
        "id": "tavern",
        "name": "Two-Storey Stone & Larch Alpine Tavern Interior",
        "seed": 61002,
        "subject": (
            "Inside the ground floor of the historic 19th-century Swiss Alpine stone-and-larch chalet tavern from this village: "
            "eye-level view from inside the doorway showing wide worn timber plank flooring, heavy exposed dark larch ceiling beams, "
            "thick rough stone walls with deep recessed shuttered windows, a large open stone hearth fireplace with timber mantel, "
            "stacked firewood and hanging iron cauldron on the back wall, two sturdy solid oak tavern dining tables with wooden benches, "
            "a timber bar hutch cupboard along the right wall stocked with stoneware jugs, glass bottles, wooden tankards, candles, "
            "hanging wrought-iron wheel chandelier, copper pans, and framed Alpine engravings."
        ),
    },
    {
        "id": "granary",
        "name": "Stone Alpine Granary Storehouse Interior",
        "seed": 61003,
        "subject": (
            "Inside the historic rough-coursed stone Alpine granary storehouse from this village: "
            "eye-level view inside the sturdy stone chamber with heavy rough timber floor beams and plank ceiling, "
            "deep small recessed windows, large timber-plank grain storage bins along the left wall, "
            "staved oak barrels with iron hoops, stacked wooden storage crates and woven burlap flour sacks, "
            "a heavy wooden weighing table with an antique brass balance scale and wooden grain scoop, "
            "a sturdy wooden ladder leaning up to the loft opening, and hanging iron lantern."
        ),
    },
    {
        "id": "barn",
        "name": "Upper Larch-and-Stone Alpine Hay Barn Interior",
        "seed": 61004,
        "subject": (
            "Inside the historic stone-base and dark-larch Alpine mountain hay barn from this village: "
            "eye-level view from inside the wide double barn doors showing cobbled/packed-stone floor, sturdy square timber posts "
            "and diagonal knee braces supporting the dark larch hayloft gallery above, wooden livestock stall partitions and a timber "
            "hay manger along the left wall, a traditional wooden spoked-wheel handcart and oak barrels on the right, "
            "stacked weathered timber planks, rustic farm tools (wooden rake, pitchfork, hanging iron lantern) on the wall, "
            "and a wooden ladder climbing to the hayloft."
        ),
    },
]


def generate_conditioned_interior(spec: dict, out_img: Path) -> dict:
    from PIL import Image
    key = sm.load_openrouter_key()
    ov_im = Image.open(OVERVIEW).convert("RGB")
    refs = [{"type": "image_url", "image_url": {"url": sm.img_to_b64(ov_im, max_side=1024, quality=90)}}]
    crop_p = PUB / "crops" / f"{spec['id']}.jpg"
    if crop_p.exists():
        refs.append({"type": "image_url", "image_url": {"url": sm.img_to_b64(Image.open(crop_p).convert("RGB"), max_side=768, quality=90)}})

    prompt = (
        "Unedited documentary architectural interior photograph captured at human eye-level on a 24mm rectilinear full-frame lens "
        "(real-world interior space — NOT a cutaway dollhouse, NO missing walls, NO floating miniature). "
        "Match the exact regional Alpine stone masonry, weathered dark larch timber, window proportions, and historic character "
        "of the village building shown in the reference images. "
        + spec["subject"]
        + " Soft even natural interior daylight streaming through the deep recessed windows, sharp architectural detail front-to-back."
    )
    payload = {
        "model": sm.SEEDREAM_MODEL,
        "prompt": prompt,
        "resolution": "2K",
        "aspect_ratio": "16:9",
        "output_format": "png",
        "n": 1,
        "seed": spec["seed"],
        "input_references": refs,
    }
    last_err = None
    for attempt in range(1, 4):
        try:
            req = urllib.request.Request(
                sm.OPENROUTER_IMG,
                data=json.dumps(payload).encode("utf-8"),
                headers={
                    "Authorization": f"Bearer {key}",
                    "Content-Type": "application/json",
                    "HTTP-Referer": "https://potemkin3d.local/village-interiors",
                },
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=180) as resp:
                res = json.loads(resp.read().decode("utf-8"))
            item = res["data"][0]
            out_img.parent.mkdir(parents=True, exist_ok=True)
            if item.get("b64_json"):
                out_img.write_bytes(base64.b64decode(item["b64_json"]))
            else:
                with urllib.request.urlopen(item["url"], timeout=120) as dl:
                    out_img.write_bytes(dl.read())
            return {"ok": True, "costUsd": float((res.get("usage") or {}).get("cost", 0.03))}
        except Exception as e:
            last_err = e
    raise RuntimeError(f"Seedream failed for {spec['id']}: {last_err}")


def main() -> None:
    summary = []
    for spec in INTERIOR_SPECS:
        bid = spec["id"]
        bdir = INTERIORS / bid
        img_p = bdir / "scene_input.png"
        if img_p.exists() and img_p.stat().st_size > 100000:
            gen = {"ok": True, "costUsd": 0.0}
            print(f"\n▶ Reusing existing {img_p} — running two-pass interior detection...", flush=True)
        else:
            print(f"\n▶ Generating Seedream 5.5 interior for {bid} ({spec['name']})...", flush=True)
            gen = generate_conditioned_interior(spec, img_p)
            print(f"  Generated {img_p.name} (${gen['costUsd']:.3f}) — running two-pass interior detection...", flush=True)
        man = sm.parse_interior_two_pass(img_p, bdir)
        sched = man["scene_schedule"]
        row = {
            "id": bid,
            "name": spec["name"],
            "paintCostUsd": gen["costUsd"],
            "furniture": len(man["furniture"]),
            "fixtures": len(man["fixtures"]),
            "small_props": len(man["small_props"]),
            "hero_count": sched["phase_b_per_element"]["overview_conditioned_mv_count"],
            "repairs": man["layout_validation"],
        }
        summary.append(row)
        print(" ", json.dumps(row), flush=True)

    (INTERIORS / "interiors_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nALL 4 INTERIORS GENERATED & PARSED:")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

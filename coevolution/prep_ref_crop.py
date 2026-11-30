#!/usr/bin/env python3
"""Fix #5: Produce a single lightweight 768px JPEG quadrant reference crop for subagents.

Avoids loading full 2048x2048 PNGs (4+ MB -> thousands of vision tokens re-read on every turn!).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from PIL import Image

QUADRANTS = {
    "se": (0, 0),
    "sw": (1, 0),
    "nw": (0, 1),
    "ne": (1, 1),
    "front": (0, 0),
    "rear": (0, 1),
    "full": None,
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", required=True, help="Path to mv_grid_painted.png")
    ap.add_argument("--quad", default="se", choices=list(QUADRANTS.keys()))
    ap.add_argument("--size", type=int, default=768)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    im = Image.open(args.grid).convert("RGB")
    W, H = im.size
    q = QUADRANTS[args.quad]
    if q is not None:
        qx, qy = q
        hw, hh = W // 2, H // 2
        im = im.crop((qx * hw, qy * hh, (qx + 1) * hw, (qy + 1) * hh))
    im = im.resize((args.size, args.size), Image.Resampling.LANCZOS)
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_p, format="JPEG", quality=88, optimize=True)
    print(f"Saved {args.size}px ref ({out_p.stat().st_size // 1024} KB) -> {out_p}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Co-Evolution v3 — $0 synthetic "painted target" with exact 3D ground truth.

No already-painted `views/` survive on this machine, and painting costs money, so the v3 A/B
benchmark uses a stand-in that is free and — unlike a diffusion paint — has known geometry:

  blockout  = generation k   (clay + geo_pos/geo_nrm, captured by `capture_views_offline.mjs`)
  "painted" = generation k+n of the SAME asset seen through the SAME cameras, shaded here from
              its own G-buffers with a world-anchored procedural texture.

Because the texture is a function of world position it is multi-view consistent by construction,
and every structural difference between the two generations (porch canopy, quoins, sills, finial,
recessed glazing...) is a real protrusion/recess whose true metric size is in
`<id>_target_geo_pos.bin`.

This is NOT a diffusion-painted image: it has no per-view hallucination, no lighting drift and
simpler texture statistics. Numbers measured on it bound geometry recovery, not paint robustness.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

BG = np.array([174, 182, 191], dtype=np.float32) / 255.0   # same grey as the semantic-crease capture

# slot-name keyword -> (linear-ish albedo RGB, texture style)
SLOT_STYLES = [
    ("glass", ((0.16, 0.21, 0.27), "smooth")),
    ("chipped", ((0.60, 0.58, 0.54), "stone")),
    ("limestone", ((0.86, 0.84, 0.79), "plaster")),
    ("plaster", ((0.86, 0.84, 0.79), "plaster")),
    ("stone", ((0.55, 0.56, 0.57), "stone")),
    ("slate", ((0.36, 0.39, 0.43), "slab")),
    ("roof", ((0.36, 0.39, 0.43), "slab")),
    ("timber", ((0.40, 0.29, 0.20), "grain")),
    ("wood", ((0.40, 0.29, 0.20), "grain")),
    ("bronze", ((0.55, 0.42, 0.24), "smooth")),
    ("patina", ((0.33, 0.52, 0.46), "smooth")),
    ("painted-iron", ((0.42, 0.20, 0.17), "smooth")),
    ("iron", ((0.20, 0.22, 0.24), "smooth")),
    ("steel", ((0.45, 0.47, 0.50), "smooth")),
    ("black", ((0.10, 0.10, 0.11), "smooth")),
    ("opal", ((0.88, 0.86, 0.80), "smooth")),
]


def slot_style(name: str):
    n = name.lower()
    for key, style in SLOT_STYLES:
        if key in n:
            return style
    return ((0.70, 0.68, 0.64), "plaster")


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int) -> np.ndarray:
    h = (ix.astype(np.int64) * 73856093) ^ (iy.astype(np.int64) * 19349663) ^ (iz.astype(np.int64) * 83492791) ^ (seed * 2654435761)
    h = (h ^ (h >> 13)) * 1274126177
    h = h ^ (h >> 16)
    return ((h & 0xFFFFFF).astype(np.float64) / float(0xFFFFFF)).astype(np.float32)


def value_noise(p: np.ndarray, wavelength, seed: int) -> np.ndarray:
    """Trilinear value noise in [0, 1], a pure function of world position (multi-view consistent)."""
    q = p / np.asarray(wavelength, dtype=np.float64)
    i0 = np.floor(q).astype(np.int64)
    f = (q - i0).astype(np.float32)
    f = f * f * (3.0 - 2.0 * f)
    out = np.zeros(p.shape[:-1], dtype=np.float32)
    for dx in (0, 1):
        wx = f[..., 0] if dx else 1.0 - f[..., 0]
        for dy in (0, 1):
            wy = f[..., 1] if dy else 1.0 - f[..., 1]
            for dz in (0, 1):
                wz = f[..., 2] if dz else 1.0 - f[..., 2]
                out += wx * wy * wz * _hash3(i0[..., 0] + dx, i0[..., 1] + dy, i0[..., 2] + dz, seed)
    return out


def fbm(p: np.ndarray, base: float, seed: int, octaves: int = 3) -> np.ndarray:
    acc = np.zeros(p.shape[:-1], dtype=np.float32)
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        acc += amp * value_noise(p, base / (2.2 ** o), seed + o * 17)
        tot += amp
        amp *= 0.55
    return acc / tot


def shade_view(world: np.ndarray, normal: np.ndarray, slot: np.ndarray, mask: np.ndarray, slot_names: list[str]) -> np.ndarray:
    H, W = mask.shape
    rgb = np.zeros((H, W, 3), dtype=np.float32)
    n = normal / np.maximum(np.linalg.norm(normal, axis=-1, keepdims=True), 1e-6)
    up = np.clip(n[..., 1], -1, 1)
    vertical = np.abs(up) < 0.5
    key = np.array([0.45, 0.72, 0.52])
    key /= np.linalg.norm(key)
    light = 0.50 + 0.26 * np.clip(n @ key, 0, 1) + 0.20 * (up * 0.5 + 0.5)   # soft overcast, no cast shadows

    for sid, name in enumerate(slot_names, start=1):
        m = mask & (slot == sid)
        if not m.any():
            continue
        (alb, style) = slot_style(name)
        p = world[m].astype(np.float64)
        tone = np.ones(p.shape[0], dtype=np.float32)
        if style == "plaster":
            tone *= 0.90 + 0.16 * fbm(p, 0.9, 11) + 0.06 * (fbm(p, 0.06, 23, 2) - 0.5)
            # faint rain streaks: vertical bands, only on walls
            tone *= np.where(vertical[m], 0.97 + 0.05 * value_noise(p, (0.22, 3.0, 0.22), 31), 1.0)
        elif style == "stone":
            course = 0.30
            row = np.floor(p[:, 1] / course)
            joint_h = np.abs((p[:, 1] / course) - row - 0.5) > 0.46
            along = p[:, 0] + p[:, 2] + 0.5 * course * (row % 2)
            joint_v = np.abs((along / 0.55) - np.floor(along / 0.55) - 0.5) > 0.47
            block = _hash3(np.floor(along / 0.55), row, np.zeros_like(row), 41)
            tone *= (0.84 + 0.22 * block) * (0.94 + 0.10 * fbm(p, 0.12, 43, 2))
            tone *= np.where(vertical[m] & (joint_h | joint_v), 0.62, 1.0)
        elif style == "slab":
            rows = 0.26
            r = np.floor(p[:, 1] / rows)
            along = p[:, 0] - p[:, 2] + 0.19 * (r % 2)
            slab = _hash3(np.floor(along / 0.38), r, np.zeros_like(r), 53)
            tone *= (0.80 + 0.30 * slab) * (0.95 + 0.08 * fbm(p, 0.10, 59, 2))
            tone *= np.where(np.abs((p[:, 1] / rows) - r - 0.5) > 0.44, 0.70, 1.0)
        elif style == "grain":
            tone *= 0.82 + 0.30 * value_noise(p, (0.9, 0.035, 0.9), 61) + 0.08 * (fbm(p, 0.05, 67, 2) - 0.5)
        else:
            tone *= 0.94 + 0.10 * fbm(p, 0.25, 71, 2)
        rgb[m] = np.asarray(alb, dtype=np.float32)[None, :] * tone[:, None] * light[m][:, None]

    out = np.where(mask[..., None], np.clip(rgb, 0, 1), BG[None, None, :])
    return out


def load_bin(path: Path, G: int) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--size", type=int, default=1024, help="painted tile size (production tiles are 1024)")
    args = ap.parse_args()
    views_dir = Path(args.views_dir)
    manifest = json.loads((views_dir / "views.json").read_text())
    slot_names = manifest.get("targetSlotNames") or manifest.get("slotNames") or []

    for v in manifest["views"]:
        if "targetGeoPosBin" not in v:
            raise SystemExit(f"{v['id']}: no target capture; run capture_views_offline.mjs with --target-glb")
        G = int(v["gbuffSize"])
        pos = load_bin(views_dir / v["targetGeoPosBin"], G)
        nrm = load_bin(views_dir / v["targetGeoNrmBin"], G)
        slot = np.frombuffer((views_dir / v["targetGeoSlotBin"]).read_bytes(), dtype=np.uint8).reshape((G, G))[::-1]
        mask = nrm[..., 3] > 0.5
        img = shade_view(pos[..., :3], nrm[..., :3], slot, mask, slot_names)
        # sRGB-ish encode, then upsample to the production tile size
        im = Image.fromarray((np.clip(img, 0, 1) ** (1 / 1.15) * 255.0 + 0.5).astype(np.uint8))
        if args.size != G:
            im = im.resize((args.size, args.size), Image.Resampling.LANCZOS)
        im.save(views_dir / v["painted"])
        v["silhouetteIou"] = None

    manifest["painter"] = "offline-synthetic-target"
    manifest["syntheticPaint"] = {
        "source": "later-generation geometry shaded from its own G-buffers",
        "texture": "world-anchored procedural (multi-view consistent by construction)",
        "groundTruth": "<id>_target_geo_pos.bin / _target_geo_nrm.bin",
        "isDiffusionPaint": False,
    }
    manifest["paintCostUsd"] = 0
    (views_dir / "views.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({"ok": True, "views": len(manifest["views"]), "painter": manifest["painter"], "costUsd": 0.0}))


if __name__ == "__main__":
    main()

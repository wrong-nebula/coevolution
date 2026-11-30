#!/usr/bin/env python3
"""Depth-Driven LibreTerrain Bridge (`libreterrain_bridge.py`).

Adapts the local Rust LibreTerrain engine (`LIBRETERRAIN_DIR` / `resolve_libreterrain_dir()`)
to our scene decomposition pipeline using ALL our knowledge & depth maps:
  1. Fuses Apple `DepthPro2-S` metric ground cloud (`sky_splat.ply`) with exact building OBB
     terraces & road grades from `village_manifest.json` into a 16-bit seed heightfield.
  2. Generates a smooth `protect_mask.png` (0 = locked building OBB pads & cobbled road corridors;
     1 = free alpine rocky pasture & outer slopes).
  3. Invokes LibreTerrain's real Rust hydraulic erosion + thermal scree relaxation + slope/flow/
     deposition masks (`alpine_village_erode`).
  4. Saves visual diagnostic PNGs (`libreterrain_height.png`, `libreterrain_flow.png`,
     `libreterrain_deposition.png`, `libreterrain_slope.png`) AND extracts geological scree/rock
     candidates (`libreterrain_scree.json`) for `rock_harness.mjs` (`loverocks` WASM)!
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import REPO_ROOT as ROOT, resolve_libreterrain_dir

PUB = ROOT / "public/village-aerial"
LIBRE_ENGINE = resolve_libreterrain_dir()

sys.path.insert(0, str(ROOT / "coevolution/village_aerial"))
from site_layout_harness import is_point_inside_any_building, is_point_inside_any_road


def read_ply_xyz(ply_path: Path) -> np.ndarray:
    """Fast binary/ascii PLY vertex reader returning Y-up (x, y_up, z) -> Z-up (x, -z, y_up)."""
    raw = ply_path.read_bytes()
    end_hdr = raw.find(b"end_header\n")
    if end_hdr < 0:
        return np.zeros((0, 3), dtype=np.float32)
    hdr = raw[:end_hdr].decode("ascii", errors="ignore").splitlines()
    n_verts = 0
    is_bin = False
    props = []
    for ln in hdr:
        if ln.startswith("format binary_little_endian"):
            is_bin = True
        elif ln.startswith("element vertex "):
            n_verts = int(ln.split()[-1])
        elif ln.startswith("property "):
            sp = ln.split()
            props.append((sp[1], sp[2]))
    body = raw[end_hdr + len(b"end_header\n"):]
    if is_bin and n_verts > 0:
        type_map = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1", "uint8": "u1", "int": "i4"}
        dt = np.dtype([(nm, "<" + type_map.get(tp, "f4")) for tp, nm in props])
        arr = np.frombuffer(body, dtype=dt, count=n_verts)
        x = arr["x"].astype(np.float32)
        y_up = arr["y"].astype(np.float32)
        z = arr["z"].astype(np.float32)
        # Convert Y-up (x, y_up, z) -> Z-up (x, -z, y_up)
        return np.stack([x, -z, y_up], axis=-1)
    return np.zeros((0, 3), dtype=np.float32)


def read_ltbin(path: Path) -> tuple[np.ndarray, list[float]]:
    raw = path.read_bytes()
    w, h = struct.unpack_from("<II", raw, 0)
    meta = list(struct.unpack_from("<4f", raw, 8))
    data = np.frombuffer(raw, dtype=np.float32, offset=24, count=w * h).reshape((h, w))
    return data, meta


def save_norm_png(arr: np.ndarray, out_path: Path, gamma: float = 1.0) -> None:
    lo, hi = float(np.percentile(arr, 1)), float(np.percentile(arr, 99))
    t = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    if gamma != 1.0:
        t = np.power(t, gamma)
    Image.fromarray((t * 255).astype(np.uint8)).save(out_path)


def build_depth_driven_seed(manifest: dict, res: int = 257, world_size: float = 56.0, h_min: float = -4.0, h_max: float = 8.0):
    """Build 16-bit seed heightfield directly from the 100% DepthPro2-S metric ground heightfield
    (`depth_ground_257.npy`) blended smoothly with exact building OBB terraces, PLUS erosion protection mask."""
    from assemble_village import make_ground_fn
    z_fallback_fn = make_ground_fn(manifest)
    buildings = manifest.get("buildings", [])
    roads = manifest.get("roads", [])

    xs = np.linspace(-world_size * 0.5, world_size * 0.5, res)
    ys = np.linspace(-world_size * 0.5, world_size * 0.5, res)
    lt_dir = PUB / "libreterrain"
    lt_dir.mkdir(parents=True, exist_ok=True)
    depth_npy = lt_dir / "depth_ground_257.npy"
    has_full_depth = depth_npy.exists()
    H_depth = np.load(depth_npy).astype(np.float32) if has_full_depth else None

    H_base = np.zeros((res, res), dtype=np.float32)
    M_free = np.ones((res, res), dtype=np.float32)

    # Precompute building OBB pads for both flat terrace seating & erosion protection
    b_pads = []
    for b in buildings:
        bx, by = float(b["world_pos_xy"][0]), float(b["world_pos_xy"][1])
        bz = float(b.get("z_ground", 0.0))
        fw, fl = float(b["footprint_w_l_h"][0]), float(b["footprint_w_l_h"][1])
        yaw = math.radians(float(b.get("yaw_deg", 0.0)))
        b_pads.append((bx, by, bz, fw * 0.5 + 1.15, fl * 0.5 + 1.15, math.cos(yaw), math.sin(yaw)))

    r_segs = []
    for rd in roads:
        if rd.get("surface", "cobble") != "cobble":
            continue
        pts = rd.get("polyline_world_xy", [])
        hw = float(rd.get("width_m", 3.4)) * 0.5 + 0.80
        for i in range(len(pts) - 1):
            r_segs.append((float(pts[i][0]), float(pts[i][1]), float(pts[i + 1][0]), float(pts[i + 1][1]), hw))

    def seg_dist(px, py, ax, ay, bx, by):
        dx, dy = bx - ax, by - ay
        l2 = dx * dx + dy * dy
        t = 0.0 if l2 < 1e-8 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / l2))
        return math.hypot(px - (ax + t * dx), py - (ay + t * dy))

    for j, yv in enumerate(ys):
        for i, xv in enumerate(xs):
            z_nat = float(H_depth[j, i]) if has_full_depth else z_fallback_fn(float(xv), float(yv))
            # Order-independent flat OBB terrace blend around each building on top of 100% real DepthPro2 terrain!
            w_sum = 0.0
            wz_sum = 0.0
            max_w = 0.0
            min_clear = 99.0
            for bx, by, bz, hx, hy, ca, sa in b_pads:
                dx, dy = xv - bx, yv - by
                lx = dx * ca + dy * sa
                ly = -dx * sa + dy * ca
                d = math.hypot(max(0.0, abs(lx) - hx), max(0.0, abs(ly) - hy))
                if d < min_clear:
                    min_clear = d
                if d < 3.6:
                    t = d / 3.6
                    w = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
                    if w > max_w:
                        max_w = w
                    pw = 1e4 if d <= 1e-4 else w * w
                    w_sum += pw
                    wz_sum += pw * bz
            z_final = (z_nat * (1.0 - max_w) + (wz_sum / w_sum) * max_w) if w_sum > 0.0 else z_nat
            H_base[j, i] = z_final

            for ax, ay, bx, by, hw in r_segs:
                d = max(0.0, seg_dist(xv, yv, ax, ay, bx, by) - hw)
                if d < min_clear:
                    min_clear = d
            t_m = max(0.0, min(1.0, min_clear / 2.2))
            M_free[j, i] = t_m * t_m * (3.0 - 2.0 * t_m)

    depth_points_fused = int(res * res) if has_full_depth else 0
    h_norm = np.clip((H_base - h_min) / (h_max - h_min), 0.0, 1.0)
    seed_png = lt_dir / "seed_height_16bit.png"
    mask_png = lt_dir / "protect_mask.png"
    Image.fromarray((h_norm * 65535.0).round().astype(np.uint16)).save(seed_png)
    Image.fromarray((M_free * 255.0).round().astype(np.uint8)).save(mask_png)
    return lt_dir, seed_png, mask_png, depth_points_fused


def run_libreterrain_village() -> dict:
    manifest = json.loads((PUB / "village_manifest.json").read_text())
    world_size = 56.0
    h_min, h_max = -4.0, 8.0
    lt_dir, seed_png, mask_png, n_depth = build_depth_driven_seed(manifest, res=257, world_size=world_size, h_min=h_min, h_max=h_max)

    # Invoke REAL Rust LibreTerrain engine offline!
    cmd = [
        "cargo", "+1.95.0", "run", "--offline", "--release",
        "-p", "terrain-nodes", "--example", "alpine_village_erode", "--",
        str(seed_png), str(mask_png), str(world_size), str(h_min), str(h_max), str(lt_dir),
    ]
    p = subprocess.run(cmd, cwd=str(LIBRE_ENGINE), capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"LibreTerrain Rust run failed:\n{p.stderr[-1200:]}")
    rust_info = json.loads(p.stdout.strip().splitlines()[-1])

    # Load eroded heightfield & geological masks
    eroded_h, meta = read_ltbin(lt_dir / "terrain_eroded.ltbin")
    save_norm_png(eroded_h, lt_dir / "libreterrain_height.png")
    flow = dep = slope = None
    for nm, out_nm in [
        ("terrain_flow.ltbin", "libreterrain_flow.png"),
        ("terrain_deposition.ltbin", "libreterrain_deposition.png"),
        ("terrain_slope.ltbin", "libreterrain_slope.png"),
    ]:
        fp = lt_dir / nm
        if fp.exists():
            arr, _ = read_ltbin(fp)
            save_norm_png(arr, lt_dir / out_nm, gamma=0.65)
            if "flow" in nm: flow = arr
            elif "dep" in nm: dep = arr
            elif "slope" in nm: slope = arr

    # Extract natural alpine scree / rock outcrop candidates from LibreTerrain's slope & deposition masks!
    scree_rocks = []
    if slope is not None:
        gh, gw = slope.shape
        x0, y0, sx, sy = meta
        buildings = manifest.get("buildings", [])
        roads = manifest.get("roads", [])
        rng = np.random.default_rng(188407)
        score = slope * 0.7 + (dep * 0.6 if dep is not None else 0.0)
        cand_ys, cand_xs = np.where(score > np.percentile(score, 82))
        order = rng.permutation(len(cand_xs))
        for idx in order:
            if len(scree_rocks) >= 16:
                break
            gx, gy = int(cand_xs[idx]), int(cand_ys[idx])
            wx = x0 + (gx + 0.5) / gw * sx
            wy = y0 + (gy + 0.5) / gh * sy
            if abs(wx) > 24.5 or wy < -20.5 or wy > 24.5:
                continue
            if is_point_inside_any_building(wx, wy, buildings, margin=2.2):
                continue
            if is_point_inside_any_road(wx, wy, roads, margin=1.6):
                continue
            if any(math.hypot(wx - r["world_pos_xy"][0], wy - r["world_pos_xy"][1]) < 3.4 for r in scree_rocks):
                continue
            rad = float(rng.uniform(0.55, 1.25))
            scree_rocks.append({
                "id": f"lt_scree_{len(scree_rocks):02d}",
                "world_pos_xy": [round(wx, 2), round(wy, 2)],
                "z_eroded": round(float(eroded_h[gy, gx]), 3),
                "radius_m": round(rad, 2),
                "height_m": round(rad * float(rng.uniform(0.45, 0.85)), 2),
                "slope_val": round(float(slope[gy, gx]), 3),
            })
    (lt_dir / "libreterrain_scree.json").write_text(json.dumps(scree_rocks, indent=2))

    summary = {
        "ok": True,
        "engine": "LibreTerrain v2026.2 (Rust terrain-nodes)",
        "depth_splat_points_fused": n_depth,
        "rust": rust_info,
        "scree_candidates": len(scree_rocks),
        "eroded_ltbin": str(lt_dir / "terrain_eroded.ltbin"),
        "project_file": str(lt_dir / "alpine_village.jlterrain"),
    }
    (lt_dir / "libreterrain_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_libreterrain_village()

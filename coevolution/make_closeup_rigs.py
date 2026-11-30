#!/usr/bin/env python3
"""Co-Evolution v3: close-range, overlapping camera rigs for individual features ($0, local).

The four-corner turnaround rig sits ~20 m from the building with views 90 degrees apart, where
MapAnything's depth noise (tens of mm) hides 15 mm structure and nothing can be triangulated.
This writes, per target, a small convergent rig a few metres in front of the surface:

    4 cameras on a 2 x 2 patch (lateral +/- baseline/2, vertical +/- rise/2) at `--standoff` metres
    along the outward surface normal, all aimed at the target centre.

Targets come from
  --from proposals : `proposals.json` (center_yup + normal_zup of each proposal) — the production path
  --from gt        : the fixture's ground truth (largest truly displaced regions) — benchmark only

Output: one `<out-dir>/<target id>.json` rig for `capture_views_offline.mjs --rig-json`, plus `targets.json`.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapanything_camera as mc  # noqa: E402


def rig_for(center: np.ndarray, normal: np.ndarray, standoff: float, baseline: float, rise: float, fov: float, tid: str) -> list[dict]:
    up = np.array([0.0, 1.0, 0.0])
    n = np.asarray(normal, dtype=np.float64)
    if abs(n[1]) < 0.8:                       # wall-like: look at it horizontally
        n = np.array([n[0], 0.0, n[2]])
    n = n / max(1e-9, np.linalg.norm(n))
    t = np.cross(up, n)
    t = t / np.linalg.norm(t) if np.linalg.norm(t) > 1e-6 else np.array([1.0, 0.0, 0.0])
    u = np.cross(n, t)
    cams = []
    for name, sx, sy in (("ll", -1, -1), ("lr", 1, -1), ("ul", -1, 1), ("ur", 1, 1)):
        pos = center + n * standoff + t * (0.5 * baseline * sx) + u * (0.5 * rise * sy)
        pos[1] = max(pos[1], 0.45)            # stay above the ground plane
        cams.append({"id": f"{tid}-{name}", "label": f"{tid} close-range {name.upper()} ({standoff:.1f} m)",
                     "pos": [round(float(x), 4) for x in pos], "target": [round(float(x), 4) for x in center], "fov": fov})
    return cams


def gt_targets(views_dir: Path, n_targets: int, min_mm: float) -> list[dict]:
    """Largest connected regions where the painted truth is displaced from the blockout."""
    out = []
    for v in mc.load_manifest(views_dir)["views"]:
        g = mc.load_view_geometry(views_dir, v)
        t = mc.load_view_geometry(views_dir, v, "targetGeo")
        G = g["G"]
        K = mc.view_intrinsics(v, G, G)
        ray = mc.unproject_depth_to_cam_cv(np.ones((G, G)), K) @ mc.cam2world_cv(v)[:3, :3].T
        d_gt = (t["depth"] - g["depth"]) * np.sum(ray * g["normal_world"], axis=-1)
        moved = mc.erode_mask(g["mask"] & t["mask"], 2) & (np.abs(d_gt) * 1000.0 > min_mm) & (g["normal_world"][..., 1] < 0.6)
        seen = np.zeros_like(moved)
        for sy, sx in np.argwhere(moved):
            if seen[sy, sx]:
                continue
            q, comp = deque([(sy, sx)]), []
            seen[sy, sx] = True
            while q:
                y, x = q.popleft()
                comp.append((y, x))
                for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    yy, xx = y + dy, x + dx
                    if 0 <= yy < G and 0 <= xx < G and moved[yy, xx] and not seen[yy, xx]:
                        seen[yy, xx] = True
                        q.append((yy, xx))
            if len(comp) < 60:
                continue
            ys, xs = np.array(comp).T
            out.append({"px": len(comp), "view": v["id"], "center": np.median(t["world"][ys, xs], axis=0),
                        "normal": np.median(g["normal_world"][ys, xs], axis=0), "gtAbsMm": float(np.median(np.abs(d_gt[ys, xs])) * 1000.0)})
    out.sort(key=lambda r: -r["px"])
    picked: list[dict] = []
    for r in out:                              # one rig per physical feature (views overlap)
        if all(np.linalg.norm(r["center"] - p["center"]) > 1.5 for p in picked):
            picked.append(r)
        if len(picked) >= n_targets:
            break
    return picked


def proposal_targets(path: Path, n_targets: int) -> list[dict]:
    props = json.loads(path.read_text()).get("proposals", [])[:n_targets]
    return [{"id": p["id"], "center": np.array(p["center_yup"], dtype=np.float64), "normal": mc.zup_to_yup(np.array(p["normal_zup"], dtype=np.float64)), "zone": p.get("zone")} for p in props]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="source", choices=["proposals", "gt"], required=True)
    ap.add_argument("--views-dir", help="wide-rig views dir (for --from gt)")
    ap.add_argument("--proposals", help="proposals.json (for --from proposals)")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--targets", type=int, default=3)
    ap.add_argument("--standoff", type=float, default=3.0)
    ap.add_argument("--baseline", type=float, default=0.9)
    ap.add_argument("--rise", type=float, default=0.6)
    ap.add_argument("--fov", type=float, default=44.0)
    ap.add_argument("--min-mm", type=float, default=50.0)
    args = ap.parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    targets = gt_targets(Path(args.views_dir), args.targets, args.min_mm) if args.source == "gt" else proposal_targets(Path(args.proposals), args.targets)
    index = []
    for i, tg in enumerate(targets, start=1):
        tid = tg.get("id") or f"T{i:02d}"
        (out_dir / f"{tid}.json").write_text(json.dumps(rig_for(tg["center"], tg["normal"], args.standoff, args.baseline, args.rise, args.fov, tid), indent=1))
        index.append({"id": tid, "center_yup": [round(float(x), 3) for x in tg["center"]], "normal_yup": [round(float(x), 3) for x in tg["normal"]],
                      **{k: (round(tg[k], 1) if isinstance(tg[k], float) else tg[k]) for k in ("px", "view", "gtAbsMm", "zone") if k in tg}})
    (out_dir / "targets.json").write_text(json.dumps({"standoffM": args.standoff, "baselineM": args.baseline, "riseM": args.rise, "targets": index}, indent=1))
    print(json.dumps({"ok": True, "rigs": len(index), "standoffM": args.standoff, "targets": index}))


if __name__ == "__main__":
    main()

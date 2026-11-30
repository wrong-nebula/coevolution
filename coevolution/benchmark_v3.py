#!/usr/bin/env python3
"""Co-Evolution v3 — $0 offline A/B benchmark (v2 per-view depth vs v3 MapAnything).

Evaluates outputs that already exist on disk; it never runs a model itself, so it is cheap to re-run.
Fixture layout (see `capture_views_offline.mjs` + `make_offline_fixture.py`):

  <fixture>/gen0/views          v3 pose+depth run (legacy + v3 files), pose-only run stored as *_poseonly
  <fixture>/gen0/views_v2       same views, `local_neural_depth.py` (Depth-Anything-V2-Small) baseline
  <fixture>/gen0/views_halluc   same views with a synthetic artifact painted into ONE view (optional)

Sub-commands:
  make-halluc --views-dir V --out-dir H     paint the single-view artifact fixture
  eval --fixture <dir> [--out json]         compute every metric and print/write JSON

Ground truth comes from the later-generation geometry the "painted" tiles were rendered from
(`*_target_geo_pos.bin`), so depth and displacement errors are true errors, not proxy scores.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapanything_camera as mc  # noqa: E402

STRUCT_M = 0.015


# ----------------------------------------------------------------------------- hallucination fixture
def make_halluc(views_dir: Path, out_dir: Path, view_idx: int = 0) -> dict:
    """Copy the views and paint two fake features into ONE view only:
      A) inside the silhouette: a shaded 'box' on a flat wall (reads as a protruding plaque),
      B) outside the silhouette: a 'sign' sticking out past the building edge into the sky.
    Neither exists in any other view or in the ground-truth geometry."""
    if out_dir.exists():
        shutil.rmtree(out_dir)
    shutil.copytree(views_dir, out_dir, ignore=shutil.ignore_patterns("*_mapanything*", "mapanything*_meta.json", "*_moge_*", "*_metric_depth.npy"))
    man = mc.load_manifest(out_dir)
    v = man["views"][view_idx]
    g = mc.load_view_geometry(out_dir, v)
    tg = mc.load_view_geometry(out_dir, v, "targetGeo")
    G = g["G"]
    flat = mc.erode_mask(g["mask"] & tg["mask"] & (np.abs(tg["depth"] - g["depth"]) < 0.003), 14)
    # A: the largest flat, unchanged wall patch (vertical surface)
    wall = flat & (np.abs(g["normal_world"][..., 1]) < 0.3)
    ys, xs = np.where(wall)
    cy, cx = int(np.median(ys)), int(np.median(xs))
    best, box_a = -1, None
    for dy in range(-60, 61, 12):
        for dx in range(-60, 61, 12):
            y0, x0 = cy + dy - 18, cx + dx - 24
            if y0 < 0 or x0 < 0 or y0 + 36 >= G or x0 + 48 >= G:
                continue
            sc = int(wall[y0:y0 + 36, x0:x0 + 48].sum())
            if sc > best:
                best, box_a = sc, (x0, y0, x0 + 48, y0 + 36)
    # B: just right of the silhouette at mid height, on the background
    rows = np.where(g["mask"].any(axis=1))[0]
    ry = int(rows.min() + 0.45 * (rows.max() - rows.min()))
    union = g["mask"] | tg["mask"]
    rx = int(np.where(union[ry - 20:ry + 20].any(axis=0))[0].max())
    box_b = (rx + 2, ry - 16, min(G - 2, rx + 46), ry + 16)

    im = Image.open(out_dir / v["painted"]).convert("RGB")
    s = im.size[0] / G
    dr = ImageDraw.Draw(im)
    for (x0, y0, x1, y1), base in ((box_a, (150, 60, 52)), (box_b, (58, 96, 150))):
        X0, Y0, X1, Y1 = [int(round(t * s)) for t in (x0, y0, x1, y1)]
        d = int(6 * s)
        dr.polygon([(X0, Y0), (X1, Y0), (X1 + d, Y0 - d), (X0 + d, Y0 - d)], fill=tuple(min(255, int(c * 1.35)) for c in base))   # lit top face
        dr.polygon([(X1, Y0), (X1 + d, Y0 - d), (X1 + d, Y1 - d), (X1, Y1)], fill=tuple(int(c * 0.62) for c in base))             # shaded side face
        dr.rectangle([X0, Y0, X1, Y1], fill=base, outline=(20, 20, 24), width=max(1, int(s)))
        dr.rectangle([X0 + d, Y0 + d, X1 - d, Y1 - d], outline=tuple(int(c * 0.7) for c in base), width=max(1, int(s)))
        dr.polygon([(X0, Y1), (X1, Y1), (X1 + d, Y1 + d), (X0 + d, Y1 + d)], fill=(40, 42, 48))                                   # cast shadow
    im.save(out_dir / v["painted"])
    man["hallucination"] = {"view": v["id"], "viewIdx": view_idx, "insideBox": list(box_a), "outsideBox": list(box_b), "gbuffSize": G}
    (out_dir / "views.json").write_text(json.dumps(man, indent=2))
    return man["hallucination"]


# ----------------------------------------------------------------------------- loading
def load_depth(views_dir: Path, v: dict, method: str) -> tuple[np.ndarray, np.ndarray] | None:
    """(z, valid) at G for 'v2' (Depth-Anything `_metric_depth.npy`) or a MapAnything suffix ('' / '_poseonly')."""
    G = int(v["gbuffSize"])
    if method == "v2":
        p = views_dir / f"{v['id']}_metric_depth.npy"
        vp = views_dir / v["mogeValid"]
        if not p.is_file():
            return None
        z = np.load(p).astype(np.float64)
        valid = np.asarray(Image.open(vp).convert("L").resize((G, G), Image.Resampling.NEAREST)) > 127 if vp.is_file() else np.ones((G, G), bool)
        return z, valid & (z > 0.05) & (z < 59.0)
    base = views_dir / f"{v['id']}_mapanything{method}"
    if not Path(f"{base}_pts3d_zup.npy").is_file():
        return None
    pts = mc.zup_to_yup(np.load(f"{base}_pts3d_zup.npy").astype(np.float64))
    z = mc.world_to_cam_cv(pts, mc.world2cam_cv(v))[..., 2]
    conf = np.load(f"{base}_conf.npy")
    return z, conf > 0


def eval_method(views_dir: Path, views: list[dict], method: str) -> dict | None:
    loaded = [load_depth(views_dir, v, method) for v in views]
    if any(x is None for x in loaded):
        return None
    geos = [mc.load_view_geometry(views_dir, v) for v in views]
    tgts = [mc.load_view_geometry(views_dir, v, "targetGeo") for v in views]
    Ks = [mc.view_intrinsics(v, g["G"], g["G"]) for v, g in zip(views, geos)]
    unchanged_err, gt_err, d_err, tp = [], [], [], [0, 0, 0, 0]
    held_err = []
    from local_mapanything import holdout_blocks   # the exact blocks the v3 runs withheld from anchor + calibration
    gt_struct_err, off_err = [], []
    worlds = []
    for (z, valid), g, t, K, v in zip(loaded, geos, tgts, Ks, views):
        c2w = mc.cam2world_cv(v)
        worlds.append(mc.cam_cv_to_world(mc.unproject_depth_to_cam_cv(z, K), c2w))
        interior = mc.erode_mask(g["mask"], 4)
        same = interior & t["mask"] & (np.abs(t["depth"] - g["depth"]) < 0.002) & valid       # blockout == painted truth
        unchanged_err.append(np.abs(z - g["depth"])[same] * 1000.0)
        held_err.append(np.abs(z - g["depth"])[same & holdout_blocks(g["G"], 0.25)] * 1000.0)
        on_t = mc.erode_mask(t["mask"], 2) & valid
        gt_err.append(np.abs(z - t["depth"])[on_t] * 1000.0)
        off = on_t & ~g["mask"]                                                              # painted overhang pixels
        off_err.append(np.abs(z - t["depth"])[off] * 1000.0)
        # signed displacement along the blockout normal, truth vs prediction (same pixel, same ray)
        both = interior & mc.erode_mask(t["mask"], 2) & valid
        ray = mc.unproject_depth_to_cam_cv(np.ones_like(z), K) @ c2w[:3, :3].T
        cosn = np.sum(ray * g["normal_world"], axis=-1)
        d_gt = (t["depth"] - g["depth"]) * cosn
        d_pr = (z - g["depth"]) * cosn
        d_err.append(np.abs(d_pr - d_gt)[both] * 1000.0)
        gs, ps = (np.abs(d_gt) > STRUCT_M)[both], (np.abs(d_pr) > STRUCT_M)[both]
        gt_struct_err.append(np.abs(d_pr - d_gt)[both][gs] * 1000.0)
        tp[0] += int((gs & ps).sum()); tp[1] += int((~gs & ps).sum()); tp[2] += int((gs & ~ps).sum()); tp[3] += int((~gs & ~ps).sum())

    # cross-view 3D consistency on GROUND-TRUTH correspondences: the same physical point seen in A and B
    pair = []
    for a in range(len(views)):
        for b in range(len(views)):
            if a == b:
                continue
            ta, tb = tgts[a], tgts[b]
            G = tb["G"]
            m = mc.erode_mask(ta["mask"], 2) & loaded[a][1]
            u, vv, zz = mc.project_world_to_pixels(ta["world"][m], mc.world2cam_cv(views[b]), Ks[b])
            ins = (zz > 0.05) & (u >= 0) & (u < G) & (vv >= 0) & (vv < G)
            j, i = np.clip(np.floor(u).astype(int), 0, G - 1), np.clip(np.floor(vv).astype(int), 0, G - 1)
            vis = ins & tb["mask"][i, j] & (np.abs(zz - tb["depth"][i, j]) < 0.01) & loaded[b][1][i, j]
            if vis.sum() < 200:
                continue
            pa, pb = worlds[a][m][vis], worlds[b][i[vis], j[vis]]
            gt_gap = np.linalg.norm(ta["world"][m][vis] - tb["world"][i[vis], j[vis]], axis=-1)   # pixel-footprint floor
            pair.append(np.maximum(0.0, np.linalg.norm(pa - pb, axis=-1) - gt_gap) * 1000.0)
    cat = lambda xs: np.concatenate(xs) if xs and sum(len(x) for x in xs) else np.zeros(0)  # noqa: E731
    st = lambda x: {"mae": round(float(x.mean()), 2), "median": round(float(np.median(x)), 2), "p90": round(float(np.percentile(x, 90)), 2), "n": int(x.size)} if x.size else None  # noqa: E731
    prec = tp[0] / max(1, tp[0] + tp[1])
    rec = tp[0] / max(1, tp[0] + tp[2])
    return {
        "unchangedInteriorVsBlockoutMm": st(cat(unchanged_err)),
        "unchangedHeldOutVsBlockoutMm": st(cat(held_err)),
        "depthVsGroundTruthMm": st(cat(gt_err)),
        "overhangDepthVsGroundTruthMm": st(cat(off_err)),
        "displacementErrMm": st(cat(d_err)),
        "displacementErrOnStructuralMm": st(cat(gt_struct_err)),
        "structuralPixel": {"precision": round(prec, 3), "recall": round(rec, 3), "f1": round(2 * prec * rec / max(1e-9, prec + rec), 3), "gtStructuralPx": tp[0] + tp[2]},
        "crossView3dDisagreementMm": st(cat(pair)),
    }


def eval_halluc(fixture: Path, clean_dir: Path, suffix: str) -> dict | None:
    hd = fixture / "gen0" / "views_halluc"
    if not (hd / "views.json").is_file():
        return None
    man = mc.load_manifest(hd)
    h = man["hallucination"]
    v = man["views"][h["viewIdx"]]
    base = hd / f"{v['id']}_mapanything{suffix}"
    if not Path(f"{base}_conf.npy").is_file():
        return None
    conf, delta = np.load(f"{base}_conf.npy"), np.load(f"{base}_delta_m.npy")
    cbase = clean_dir / f"{v['id']}_mapanything{suffix}"
    conf_c, delta_c = np.load(f"{cbase}_conf.npy"), np.load(f"{cbase}_delta_m.npy")
    g = mc.load_view_geometry(hd, v)
    t = mc.load_view_geometry(hd, v, "targetGeo")
    out = {}
    for name, (x0, y0, x1, y1) in (("inside", h["insideBox"]), ("outside", h["outsideBox"])):
        sl = (slice(y0, y1), slice(x0, x1))
        out[name] = {
            "meanConf": round(float(conf[sl].mean()), 3), "meanConfCleanRun": round(float(conf_c[sl].mean()), 3),
            "meanAbsDeltaMm": round(float(np.abs(delta[sl]).mean()) * 1000.0, 1), "meanAbsDeltaCleanRunMm": round(float(np.abs(delta_c[sl]).mean()) * 1000.0, 1),
            "pxClaimedStructuralPct": round(100.0 * float(((np.abs(delta[sl]) > STRUCT_M) & (conf[sl] >= 0.5)).mean()), 1),
            "pxAboveConfThrPct": round(100.0 * float((conf[sl] >= 0.5).mean()), 1),
        }
    # genuine multi-view structure: true structural pixels of the painted target inside the blockout mask
    K = mc.view_intrinsics(v, g["G"], g["G"])
    ray = mc.unproject_depth_to_cam_cv(np.ones_like(g["depth"]), K) @ mc.cam2world_cv(v)[:3, :3].T
    d_gt = (t["depth"] - g["depth"]) * np.sum(ray * g["normal_world"], axis=-1)
    genuine = mc.erode_mask(g["mask"] & t["mask"], 3) & (np.abs(d_gt) > STRUCT_M)
    genuine_off = mc.erode_mask(t["mask"] & ~g["mask"], 1)
    out["genuineInsideMeanConf"] = round(float(conf[genuine].mean()), 3) if genuine.any() else None
    out["genuineOverhangMeanConf"] = round(float(conf[genuine_off].mean()), 3) if genuine_off.any() else None
    for k, ref in (("inside", out["genuineInsideMeanConf"]), ("outside", out["genuineOverhangMeanConf"])):
        out[k]["confDropVsGenuinePct"] = round(100.0 * (1.0 - out[k]["meanConf"] / ref), 1) if ref else None
    return out


def read_json(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def run_eval(fixture: Path) -> dict:
    vd = fixture / "gen0" / "views"
    v2d = fixture / "gen0" / "views_v2"
    views = mc.load_manifest(vd)["views"]
    rep = {"fixture": fixture.name, "painter": mc.load_manifest(vd).get("painter"), "cameraMath": (read_json(fixture / "camera_math_report.json") or {}).get("summary")}
    rep["methods"] = {
        "v2_depth_anything_v2_small": eval_method(v2d, mc.load_manifest(v2d)["views"], "v2") if (v2d / "views.json").is_file() else None,
        "v3_mapanything_pose_depth": eval_method(vd, views, ""),
        "v3_mapanything_pose_only": eval_method(vd, views, "_poseonly"),
    }
    rep["mapanythingMeta"] = {"pose_depth": read_json(vd / "mapanything_meta.json"), "pose_only": read_json(vd / "mapanything_poseonly_meta.json")}
    for m in rep["mapanythingMeta"].values():
        if m:
            m.pop("perView", None)
    rep["hallucination"] = {"pose_depth": eval_halluc(fixture, vd, ""), "pose_only": eval_halluc(fixture, vd, "_poseonly")}
    for name, sub in (("v3", "v3"), ("v2", "v2")):
        pj = read_json(fixture / "gen0" / sub / "proposals" / "proposals.json")
        hj = read_json(fixture / "gen0" / sub / "proposals" / "visual_hull.json")
        bj = read_json(fixture / "gen0" / sub / "bake" / "bake.manifest.json")
        rep[f"pipeline_{name}"] = None if pj is None else {
            "proposals": len(pj.get("proposals", [])), "tier1": pj.get("tier1Count"), "tier2": pj.get("tier2Count"),
            "suppressedHallucinationPct": pj.get("suppressedHallucinationPct"),
            "proposalSpecs": [{"id": p["id"], "zone": p["zone"][:48], "tier": p["tier"], "metricSpecs": p.get("metricSpecs"), "routingEvidence": p.get("routingEvidence")} for p in pj.get("proposals", [])],
            "hull": None if hj is None else {"source": hj.get("source", "silhouette"), "overhangVoxels": hj.get("totalOverhangVoxels"), "silhouetteOnlyOverhangVoxels": hj.get("silhouetteOnlyOverhangVoxels"),
                                             "overhangClusters": len(hj.get("overhangs", [])), "concavityClusters": len(hj.get("concavities", [])) if "concavities" in hj else None,
                                             "concavityVoxels": hj.get("totalConcavityVoxels"), "voxelStepM": hj.get("voxelStepM")},
            "bake": None if bj is None else {"baker": bj.get("baker"), "paintedPct": bj.get("paintedPct"), "mrfSeamEdges": bj.get("mrfSeamEdges"), "metricPom": bj.get("metricPom")},
        }
    return rep


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("make-halluc")
    a.add_argument("--views-dir", required=True)
    a.add_argument("--out-dir", required=True)
    b = sub.add_parser("eval")
    b.add_argument("--fixture", required=True)
    b.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.cmd == "make-halluc":
        print(json.dumps(make_halluc(Path(args.views_dir), Path(args.out_dir))))
    else:
        rep = run_eval(Path(args.fixture))
        if args.out:
            Path(args.out).write_text(json.dumps(rep, indent=2))
        print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

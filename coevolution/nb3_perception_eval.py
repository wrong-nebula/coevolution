#!/usr/bin/env python3
"""Score Nano Banana 3 promptable perception on NYPL crowd photos against the metric TSDF mesh
rendered from each photo's calibrated pose (first hit on Jolteon's BVH via `cage_ray_bake.RayScene`).

Five prompts per photo:
  seg            semantic segmentation, 8 classes (palette from `nb3_decoders.semantic_prompt`)
  depth_plain    metric depth, far-scene 10x Hilbert colormap
  depth_clear    same + "vehicles, people, trees and poles are transparent"
  normals_plain  camera-space surface normals (OpenGL frame)
  normals_clear  same + the occluder-removal clause
The mesh holds the building and the ground only, so on pixels that occluders hide in the photo it is
the ground truth for the *_clear prompts.

Image sources (`--backend`):
  gemini-app  images generated on gemini.google.com (Images tool) and saved by hand as
              <out>/<stem>/<task>.jpg; no API call. docs/nb3_perception was made this way.
  gemini-api  Google's `gemini-api` CLI ($GEMINI_API_BIN or on PATH; it reads its own key), 2K PNG.
  openrouter  OpenRouter /api/v1/images with $OPENROUTER_API_KEY.
Both API routes cache each answer in <task>.json. Neither has produced an image end to end yet:
both accounts were out of credit when this was written.

Per photo it writes report.json, and caches photo.png, gt.npz and decoded.npz (git-ignored).

    python3 coevolution/nb3_perception_eval.py --images 016_flk_51128487556.jpg 017_flk_51396225599.jpg
    python3 coevolution/nb3_figure.py 016_flk_51128487556 017_flk_51396225599
"""
from __future__ import annotations

import argparse
import base64
import io
import json
import os
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
from PIL import Image

import nb3_decoders as nb
from paths import REPO_ROOT, resolve_conductor_dir

DOCS_DIR = REPO_ROOT / "docs" / "nb3_perception"
TASKS = ("seg", "depth_plain", "depth_clear", "normals_plain", "normals_clear")
DEPTH_SCALE = 10.0  # far-scene 10x colormap preset
SKY_M = 400.0       # decoded depth past this means the model painted sky / "infinity" on a mesh pixel
SMOOTH_PX = 31      # box size for the smoothed-normal metric (the TSDF mesh is faceted at ~12 cm)

CLASSES = [
    "the main library building (white marble Beaux-Arts facade, including its columns, arches, steps, terraces and balustrades)",
    "other buildings and skyscrapers",
    "sky",
    "vehicles (buses, cars, taxis, trucks)",
    "people",
    "trees and other vegetation",
    "ground (road, sidewalk, plaza)",
    "street poles, traffic lights, signs, flags and other street furniture",
]
SHORT = ["library", "other bldg", "sky", "vehicles", "people", "trees", "ground", "poles/signs"]
OCCLUDERS = {4, 5, 6, 8}  # 1-based labels: vehicles, people, trees, poles

CLEAR = nb.clean("""
    Predict this as if every vehicle (buses, cars, taxis), every person, every tree and all foliage,
    and every street pole, traffic light and sign had completely disappeared. Treat all of them as
    fully transparent and predict the {what} of the building facade, steps and ground surfaces hidden
    behind them.
""")


def default_dirs() -> tuple[Path, Path]:
    """(photo dir, hero dir with the metric TSDF mesh and calibrated poses); env overrides."""
    runs = resolve_conductor_dir() / "kit" / "runs"
    img = os.environ.get("NB3_IMAGE_DIR") or runs / "landmark_tests" / "stage_a_metric_2dgs" / "nyc-public-library" / "images_native"
    hero = os.environ.get("NB3_HERO_DIR") or runs / "splat_hero_1440" / "nyc-public-library_hero_1440"
    return Path(img).expanduser(), Path(hero).expanduser()


def task_prompts() -> tuple[dict[str, str], list[dict]]:
    seg_prompt, legend = nb.semantic_prompt(CLASSES)
    return {
        "seg": seg_prompt,
        "depth_plain": nb.DEPTH_PROMPT_FAR10X,
        "depth_clear": nb.DEPTH_PROMPT_FAR10X + " " + CLEAR.format(what="depth"),
        "normals_plain": nb.NORMAL_PROMPT,
        "normals_clear": nb.NORMAL_PROMPT + " " + CLEAR.format(what="surface normals"),
    }, legend


# ----------------------------------------------------------------------------- image sources
def load_gemini_app(out_base: Path) -> dict:
    """Register an image saved from the Gemini app as <task>.jpg/.jpeg/.png/.webp."""
    meta_path = out_base.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        img = out_base.with_suffix(ext)
        if img.exists():
            im = Image.open(img)
            meta = {"file": img.name, "format": im.format, "size": list(im.size), "cost_usd": 0.0, "seconds": None,
                    "params": ["gemini.google.com app, Images tool, full-size download"], "source": "gemini-app"}
            meta_path.write_text(json.dumps(meta, indent=1))
            return meta
    raise FileNotFoundError(f"no Gemini-app image for {out_base.name} in {out_base.parent} "
                            "(save the full-size download there as <task>.jpg)")


NB3_2K_IMAGE_USD = 0.0504  # AI Studio pricing page: 1,680 output tokens x $30/M per 2K image (thinking extra)


def call_gemini_api(prompt: str, photo_path: Path, aspect: str, out_base: Path) -> dict:
    """Nano Banana 3 through Google's `gemini-api` CLI (Interactions API, lossless PNG, 2K, thinking high).
    The CLI reads its own credential (GEMINI_API_KEY or the OS keychain); this script never sees it."""
    meta_path = out_base.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    exe = os.environ.get("GEMINI_API_BIN") or shutil.which("gemini-api")
    if not exe:
        raise RuntimeError("gemini-api CLI not found: put it on PATH or set GEMINI_API_BIN")
    out_img = out_base.with_suffix(".png")
    cmd = [exe, "image", prompt, "-m", "gemini-nano-banana-3", "-i", str(photo_path),
           "--image-size", "2K", "--aspect-ratio", aspect, "--output-mime-type", "image/png",
           "--body", json.dumps({"generation_config": {"thinking_level": "high"}}),
           "--out", str(out_img), "-o", "json"]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if r.returncode != 0:
        raise RuntimeError(f"gemini-api exit {r.returncode}: {(r.stderr or r.stdout)[:800]}")
    info = json.loads(r.stdout)
    im = Image.open(info["path"])
    meta = {"file": Path(info["path"]).name, "format": im.format, "size": list(im.size),
            "cost_usd": NB3_2K_IMAGE_USD, "cost_is_estimate": True, "seconds": round(time.time() - t0, 1),
            "params": ["image_size=2K", f"aspect_ratio={aspect}", "mime=image/png", "thinking=high"],
            "response_id": info.get("response_id"), "status": info.get("status"), "prompt": prompt}
    meta_path.write_text(json.dumps(meta, indent=1))
    return meta


OPENROUTER_MODEL = "google/gemini-nano-banana-3"
OPENROUTER_ENDPOINT = "https://openrouter.ai/api/v1/images"


def call_openrouter(prompt: str, png: bytes, aspect: str, out_base: Path, seed: int = 7) -> dict:
    import requests

    meta_path = out_base.with_suffix(".json")
    if meta_path.exists():
        return json.loads(meta_path.read_text())
    key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if not key:
        raise RuntimeError("set OPENROUTER_API_KEY")
    ref = "data:image/png;base64," + base64.b64encode(png).decode()
    base = {"model": OPENROUTER_MODEL, "prompt": prompt, "n": 1,
            "input_references": [{"type": "image_url", "image_url": {"url": ref}}]}
    bodies = [
        {**base, "resolution": "2K", "aspect_ratio": aspect, "output_format": "png", "seed": seed},
        {**base, "resolution": "2K", "aspect_ratio": aspect, "output_format": "png"},
        {**base, "aspect_ratio": aspect},
    ]
    errors = []
    for body in bodies:
        t0 = time.time()
        r = requests.post(OPENROUTER_ENDPOINT, timeout=400, json=body, headers={
            "Authorization": f"Bearer {key}", "Content-Type": "application/json",
            "X-Title": "Co-Evolution NB3 perception trial"})
        if r.status_code in (400, 422):
            errors.append(f"{r.status_code}: {r.text[:300]}")
            continue
        if not r.ok:
            raise RuntimeError(f"HTTP {r.status_code}: {r.text[:500]}")
        j = r.json()
        item = (j.get("data") or [{}])[0]
        if item.get("b64_json"):
            raw = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            raw = requests.get(item["url"], timeout=120).content
        else:
            raise RuntimeError(f"no image in response: {json.dumps(j)[:500]}")
        im = Image.open(io.BytesIO(raw))
        ext = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}.get(im.format, ".bin")
        out_img = out_base.with_suffix(ext)
        out_img.write_bytes(raw)
        meta = {"file": out_img.name, "format": im.format, "size": list(im.size),
                "cost_usd": (j.get("usage") or {}).get("cost"), "seconds": round(time.time() - t0, 1),
                "params": [k for k in body if k not in ("model", "prompt", "input_references")],
                "rejected": errors, "usage": j.get("usage"), "prompt": prompt}
        meta_path.write_text(json.dumps(meta, indent=1))
        return meta
    raise RuntimeError("all request variants rejected: " + " | ".join(errors))


# ----------------------------------------------------------------------------- ground truth
def render_gt(mesh_path: Path, view: dict, W: int, H: int):
    """z-depth (m), OpenGL camera-space normals facing the camera, hit mask, ray backend."""
    import trimesh
    from cage_ray_bake import RayScene

    m = trimesh.load(mesh_path, process=False, force="mesh")
    rs = RayScene(np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64), backend="auto")
    K = np.array(view["K"], np.float64)
    c2w = np.array(view["c2w"], np.float64)  # OpenCV camera to world
    R, t = c2w[:3, :3], c2w[:3, 3]
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    dc /= np.linalg.norm(dc, axis=1, keepdims=True)
    dw = dc @ R.T
    prim, tt, _, _ = rs.first_hit(np.broadcast_to(t, dw.shape), dw, 2000.0)
    hit = prim >= 0
    z = np.where(hit, tt * dc[:, 2], np.nan)
    fn = np.asarray(m.face_normals)[np.clip(prim, 0, None)] @ R  # world -> OpenCV camera
    flip = (fn * dc).sum(1) > 0                                   # make normals face the camera
    fn[flip] *= -1
    n_gl = np.stack([fn[:, 0], -fn[:, 1], -fn[:, 2]], -1)          # OpenCV -> OpenGL
    n_gl[~hit] = np.nan
    return z.reshape(H, W), n_gl.reshape(H, W, 3), hit.reshape(H, W), rs.backend


# ----------------------------------------------------------------------------- metrics
def depth_stats(p: np.ndarray, g: np.ndarray, m: np.ndarray) -> dict:
    """Metric, median-scaled and robust scale+shift depth scores, next to a constant-depth baseline.

    Pixels the model painted as sky (> SKY_M) are counted in `pred_sky_frac` and left out: one such
    pixel decodes to kilometres and would drag a least-squares fit to a constant. The constant
    baseline (the ground truth's own median) matters on frontal views, where the mesh spans only
    a few metres around its median and any constant already scores delta1 ~ 1."""
    p, g = p[m], g[m]
    ok = np.isfinite(p) & np.isfinite(g) & (p > 0.05) & (g > 0.05)
    p, g = p[ok], g[ok]
    n_all = len(p)
    sky = p > SKY_M
    p, g = p[~sky], g[~sky]
    if len(p) < 50:
        return {"n": int(len(p))}

    def d1(x):
        return float(np.mean(np.maximum(x / g, g / x) < 1.25))

    def absrel(x):
        return float(np.mean(np.abs(x - g) / g))

    def mae(x):
        return float(np.median(np.abs(x - g)))

    s = float(np.median(g / p))
    keep = np.ones(len(p), bool)  # least squares, then refit twice on the 90% best residuals
    for _ in range(3):
        A = np.stack([p[keep], np.ones(int(keep.sum()))], 1)
        a, b = np.linalg.lstsq(A, g[keep], rcond=None)[0]
        r = np.abs(a * p + b - g)
        keep = r <= np.percentile(r, 90)
    pss = np.maximum(a * p + b, 1e-3)
    const = np.full_like(g, np.median(g))

    def rnd(v, k=3):
        return round(float(v), k)

    rank = np.corrcoef(np.argsort(np.argsort(p)), np.argsort(np.argsort(g)))[0, 1]
    return {"n": int(len(p)), "pred_sky_frac": rnd(sky.sum() / max(n_all, 1)),
            "gt_median_m": rnd(np.median(g), 2),
            "gt_p5_p95_m": [rnd(np.percentile(g, 5), 1), rnd(np.percentile(g, 95), 1)],
            "pred_median_m": rnd(np.median(p), 2), "scale_gt_over_pred": rnd(s),
            "metric_d1": rnd(d1(p)), "metric_absrel": rnd(absrel(p)),
            "scale_d1": rnd(d1(p * s)), "scale_absrel": rnd(absrel(p * s)), "scale_mae_m": rnd(mae(p * s), 2),
            "scaleshift_a_b": [rnd(a), rnd(b, 2)],
            "scaleshift_d1": rnd(d1(pss)), "scaleshift_absrel": rnd(absrel(pss)), "scaleshift_mae_m": rnd(mae(pss), 2),
            "const_baseline_d1": rnd(d1(const)), "const_baseline_absrel": rnd(absrel(const)),
            "const_baseline_mae_m": rnd(mae(const), 2), "spearman": rnd(rank)}


def smooth_normals(n: np.ndarray, valid: np.ndarray, k: int = SMOOTH_PX) -> np.ndarray:
    from scipy.ndimage import uniform_filter

    n = np.nan_to_num(n.astype(np.float32)) * valid[..., None]
    s = np.stack([uniform_filter(n[..., i], k) for i in range(3)], -1)
    return s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), 1e-6)


def normal_stats(p: np.ndarray, g: np.ndarray, m: np.ndarray, ps: np.ndarray, gs: np.ndarray) -> dict:
    """Angular errors per pixel and after SMOOTH_PX box smoothing (ps/gs), plus the angle between the
    region's mean predicted and mean ground-truth normal (orientation bias)."""
    ok = m & np.isfinite(g).all(-1)
    if ok.sum() < 50:
        return {"n": int(ok.sum())}

    def ang(a, b):
        return np.degrees(np.arccos(np.clip((a * b).sum(-1), -1, 1)))

    e, es = ang(p[ok], g[ok]), ang(ps[ok], gs[ok])
    mp, mg = p[ok].mean(0), g[ok].mean(0)
    bias = ang(mp / np.linalg.norm(mp), mg / np.linalg.norm(mg))

    def rnd(v, k=1):
        return round(float(v), k)

    return {"n": int(ok.sum()), "median_deg": rnd(np.median(e)), "mean_deg": rnd(e.mean()),
            "lt_11_25": rnd(np.mean(e < 11.25), 3), "lt_30": rnd(np.mean(e < 30), 3),
            "smoothed_median_deg": rnd(np.median(es)), "smoothed_lt_30": rnd(np.mean(es < 30), 3),
            "mean_orientation_bias_deg": rnd(bias)}


# ----------------------------------------------------------------------------- driver
def main() -> None:
    img_dir, hero_dir = default_dirs()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", nargs="+", default=["016_flk_51128487556.jpg", "017_flk_51396225599.jpg"])
    ap.add_argument("--out", type=Path, default=DOCS_DIR)
    ap.add_argument("--image-dir", type=Path, default=img_dir, help="native photos ($NB3_IMAGE_DIR)")
    ap.add_argument("--hero-dir", type=Path, default=hero_dir,
                    help="dir with the metric TSDF mesh and calibrated poses ($NB3_HERO_DIR)")
    ap.add_argument("--backend", choices=["gemini-app", "gemini-api", "openrouter"], default="gemini-app")
    ap.add_argument("--only", nargs="*", help="fetch only these tasks and skip scoring (e.g. seg)")
    args = ap.parse_args()
    mesh_path = args.hero_dir / "nyc-public-library_metric_tsdf_mesh.obj"
    poses = {v["name"]: v for v in json.loads((args.hero_dir / "calibrated_poses_metric.json").read_text())["views"]}
    tasks, legend = task_prompts()
    if args.only:
        tasks = {k: v for k, v in tasks.items() if k in args.only}
    report = {}
    for name in args.images:
        view = poses[name]
        W, H = view["W"], view["H"]
        g = np.gcd(W, H)
        aspect = {(3, 2): "3:2", (16, 9): "16:9", (4, 3): "4:3"}.get((W // g, H // g), "3:2")
        od = args.out / Path(name).stem
        od.mkdir(parents=True, exist_ok=True)
        photo = Image.open(args.image_dir / name).convert("RGB").resize((W, H), Image.Resampling.LANCZOS)
        photo.save(od / "photo.png")
        buf = io.BytesIO()
        photo.save(buf, format="PNG")

        metas = {}
        for k, prompt in tasks.items():
            if args.backend == "gemini-app":
                metas[k] = load_gemini_app(od / k)
            elif args.backend == "gemini-api":
                metas[k] = call_gemini_api(prompt, od / "photo.png", aspect, od / k)
            else:
                metas[k] = call_openrouter(prompt, buf.getvalue(), aspect, od / k)
            print(f"[{name}] {k}: {metas[k]['format']} {metas[k]['size']} ${metas[k]['cost_usd']}", flush=True)
        if args.only:
            continue

        def load(k):
            return np.asarray(Image.open(od / metas[k]["file"]).convert("RGB"))

        seg = nb.resize_nearest(nb.decode_palette(load("seg"), legend).astype(np.uint8), (W, H)).astype(np.int32)
        dp = nb.decode_hilbert_depth(nb.resize_nearest(load("depth_plain"), (W, H)), depth_scale=DEPTH_SCALE)[0]
        dcl = nb.decode_hilbert_depth(nb.resize_nearest(load("depth_clear"), (W, H)), depth_scale=DEPTH_SCALE)[0]
        npl = nb.decode_normals(nb.resize_nearest(load("normals_plain"), (W, H)))
        ncl = nb.decode_normals(nb.resize_nearest(load("normals_clear"), (W, H)))

        gt_cache = od / "gt.npz"
        if gt_cache.exists():
            z = np.load(gt_cache)
            gz, gn, hit, backend = z["depth"], z["normals"], z["hit"], str(z["backend"])
        else:
            t0 = time.time()
            gz, gn, hit, backend = render_gt(mesh_path, view, W, H)
            np.savez_compressed(gt_cache, depth=gz, normals=gn, hit=hit, backend=backend)
            print(f"   GT render ({backend}) {time.time() - t0:.1f}s, hit {hit.mean():.1%}")
        np.savez_compressed(od / "decoded.npz", seg=seg, depth_plain=dp, depth_clear=dcl,
                            normals_plain=npl, normals_clear=ncl)

        one = np.ones_like(hit)
        gn_s, npl_s, ncl_s = smooth_normals(gn, hit), smooth_normals(npl, one), smooth_normals(ncl, one)
        occ = np.isin(seg, list(OCCLUDERS))
        regions = {
            "all mesh pixels": hit,
            "visible building+ground": hit & ~occ & np.isin(seg, [1, 7]),
            "hidden behind occluders": hit & occ,
        }
        seg_frac = {SHORT[i]: round(float((seg == i + 1).mean()), 3) for i in range(len(SHORT))}
        seg_frac["unmatched"] = round(float((seg == 0).mean()), 3)
        rep = {"pose": {"W": W, "H": H, "fx": view["K"][0][0], "fy": view["K"][1][1],
                        "cam_to_origin_m": round(float(np.linalg.norm([row[3] for row in view["c2w"][:3]])), 1)},
               "calls": {k: {kk: metas[k].get(kk) for kk in ("format", "size", "cost_usd", "seconds", "params")}
                         for k in metas},
               "seg_fraction": seg_frac, "gt_backend": backend, "gt_hit_frac": round(float(hit.mean()), 3),
               "region_px": {r: int(m.sum()) for r, m in regions.items()},
               "depth": {r: {"plain": depth_stats(dp, gz, m), "clear": depth_stats(dcl, gz, m)}
                         for r, m in regions.items()},
               "normals": {r: {"plain": normal_stats(npl, gn, m, npl_s, gn_s),
                               "clear": normal_stats(ncl, gn, m, ncl_s, gn_s)} for r, m in regions.items()}}
        report[name] = rep
        (od / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        vis = rep["depth"]["visible building+ground"]
        hid = rep["depth"]["hidden behind occluders"]
        print(f"   depth median error after median scale, visible: plain {vis['plain'].get('scale_mae_m')} m, "
              f"removed {vis['clear'].get('scale_mae_m')} m (constant {vis['plain'].get('const_baseline_mae_m')} m); "
              f"hidden: plain {hid['plain'].get('scale_mae_m')} m, removed {hid['clear'].get('scale_mae_m')} m "
              f"(constant {hid['plain'].get('const_baseline_mae_m')} m)")
    total = sum((m.get("cost_usd") or 0) for r in report.values() for m in r["calls"].values())
    print(f"total image cost (incl. cached): ${total:.3f}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Co-Evolution v3: MapAnything multi-view metric depth, drop-in for `local_neural_depth.py` ($0, local).

  --mode views      all painted views jointly -> legacy files (`mogeNormal`, `mogeDepth`, `mogeValid`,
                    `<id>_metric_depth.npy`) + v3 files (`<id>_mapanything_pts3d_zup.npy`,
                    `_delta_m.npy`, `_conf.npy`, `mapanything_meta.json`)
  --mode guides     metric cross-section sculpting guides for the top proposals
  --mode pose-free  uncalibrated photo folder -> metric points, recovered views.json, confidence

Run with `.venv-mapanything/bin/python` (see `setup_mapanything_env.sh`). Facts this file relies on,
all checked against mapanything 1.1.4:
  * rays are built on an INTEGER pixel grid, so K needs `to_pixel_centre_origin` (half-pixel shift);
  * input poses are re-expressed relative to view 0 and outputs live in view 0's frame, NOT the
    input world. We therefore keep only the predicted depth and rebuild 3D with the exact K and
    exact cam2world from views.json;
  * on MPS, bf16 is unavailable, so upstream "amp" means fp16 autocast.
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")   # must precede `import torch`

import argparse
import contextlib
import ctypes
import json
import math
import shutil
import sys
import threading
import time
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapanything_camera as mc  # noqa: E402

HF_REPO = "facebook/map-anything-apache"
HF_REVISION = "00f9c245bbcb60522d1ed7f9e9d88462c6e3f38a"
STRUCT_THRESHOLD_M = 0.015


# ----------------------------------------------------------------------------- resources
def phys_footprint_bytes() -> int:
    """macOS 'Memory' column (resident + compressed + GPU-wired), via proc_pid_rusage."""
    try:
        buf = (ctypes.c_uint64 * 64)()
        if ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, ctypes.byref(buf)) == 0:
            return int(buf[2 + 7])      # 16-byte uuid, then 8th uint64 = ri_phys_footprint
    except Exception:
        pass
    import resource

    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


class Watchdog(threading.Thread):
    """Kills this process before it can exhaust RAM or disk (swap grows onto the system volume)."""

    def __init__(self, max_ram_gb: float, min_free_disk_gb: float):
        super().__init__(daemon=True)
        self.max_ram, self.min_disk = max_ram_gb * 1e9, min_free_disk_gb * 1e9
        self.peak = 0
        self.stage = "start"
        self.stages: dict[str, float] = {}

    def mark(self, stage: str):
        self.stages[stage] = round(phys_footprint_bytes() / 1e6, 1)
        self.stage = stage

    def run(self):
        while True:
            fp = phys_footprint_bytes()
            self.peak = max(self.peak, fp)
            free = shutil.disk_usage(str(Path.home())).free
            if fp > self.max_ram or free < self.min_disk:
                why = "ram" if fp > self.max_ram else "disk"
                print(json.dumps({"ok": False, "aborted": why, "stage": self.stage, "footprintMb": round(fp / 1e6), "freeDiskGb": round(free / 1e9, 2),
                                  "hint": "close other apps or raise --max-ram-gb / use --device cpu"}), flush=True)
                os._exit(3)
            time.sleep(0.5)


@contextlib.contextmanager
def skip_param_init():
    """Random init is overwritten by the checkpoint; skipping it keeps ~5 GB of pages uncommitted."""
    import torch.nn.init as init

    names = [n for n in dir(init) if n.endswith("_") and not n.startswith("_") and callable(getattr(init, n))]
    saved = {n: getattr(init, n) for n in names}
    for n in names:
        setattr(init, n, lambda tensor, *a, **k: tensor)
    try:
        yield
    finally:
        for n, f in saved.items():
            setattr(init, n, f)


def available_ram_gb() -> float:
    """RAM macOS can hand out without swapping: free + inactive + speculative + purgeable pages."""
    try:
        import subprocess

        out = subprocess.run(["vm_stat"], capture_output=True, text=True, timeout=10).stdout
        page = int(out.split("page size of")[1].split("bytes")[0])
        tot = 0
        for line in out.splitlines():
            if line.split(":")[0] in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable"):
                tot += int(line.split(":")[1].strip().rstrip("."))
        return tot * page / 1e9
    except Exception:
        return float("nan")


def pick_device(requested: str, mps_min_free_gb: float) -> tuple[str, str | None]:
    """MPS holds the 4.9 GB weights as anonymous memory; on CPU they stay memory-mapped (evictable
    without swap). With too little free RAM, MPS thrashes swap instead of finishing, so fall back."""
    import torch

    if requested != "auto":
        return requested, None
    if not torch.backends.mps.is_available():
        return "cpu", "MPS unavailable"
    free = available_ram_gb()
    if free == free and free < mps_min_free_gb:
        return "cpu", f"only {free:.1f} GB RAM reclaimable (< {mps_min_free_gb:.0f} GB wanted for MPS); using CPU with memory-mapped weights"
    return "mps", None


def load_model(device: str, wd: Watchdog, half: bool | str = False):
    """Memory-lean load: no torch-hub encoder weights, no committed random init, mmap'd checkpoint.

    `half=True` (MPS + fp16) converts the weights to float16 while moving them to the device: 2.5 GB
    instead of 4.9 GB of non-evictable memory, which is what lets MPS fit beside other apps on 16 GB.
    """
    import torch
    from huggingface_hub import snapshot_download
    from mapanything.models import MapAnything
    from safetensors.torch import load_file

    snap = Path(snapshot_download(HF_REPO, revision=HF_REVISION, allow_patterns=["config.json", "model.safetensors"]))
    cfg = json.loads((snap / "config.json").read_text())
    enc = dict(cfg.get("encoder_config") or {})
    enc["torch_hub_pretrained"] = False
    cfg["encoder_config"] = enc
    with skip_param_init(), warnings.catch_warnings(), contextlib.redirect_stdout(sys.stderr):
        warnings.simplefilter("ignore")
        model = MapAnything(**cfg)
    wd.mark("constructed")
    state = load_file(str(snap / "model.safetensors"))            # mmap-backed, zero-copy on CPU
    missing, unexpected = model.load_state_dict(state, strict=False, assign=True)
    # safetensors stores tensors shared by two module paths once (e.g. DPT `layer1_rn` is `layer_rn[0]`);
    # a key may only be "missing" if the very same tensor object was loaded under its other name.
    named = dict(model.named_parameters(remove_duplicate=False))
    named.update(dict(model.named_buffers(remove_duplicate=False)))
    loaded = {id(named[k]) for k in state if k in named}
    truly_missing = [k for k in missing if id(named.get(k)) not in loaded]
    if unexpected or truly_missing:
        raise RuntimeError(f"checkpoint/model mismatch: unexpected={list(unexpected)[:4]} missing={truly_missing[:4]}")
    del state
    wd.mark("weights_mapped")
    model = model.eval()
    if half == "encoder":
        # Only the DINOv2-g image encoder (the bulk of the weights) in float16; geometric encoders,
        # multi-view transformer and heads stay float32 (all-float16 breaks the model's metric scale).
        model = model.to(device)
        model.encoder.to(dtype=torch.float16)

        def _encoder_out_fp32(mod, args, out):
            # hand float32 features to the rest of the model so its fusion buffers are float32 throughout
            if hasattr(out, "features") and torch.is_tensor(out.features):
                out.features = out.features.float()
            if hasattr(out, "registers") and torch.is_tensor(getattr(out, "registers", None)):
                out.registers = out.registers.float()
            return out

        model.encoder.register_forward_hook(_encoder_out_fp32)
    else:
        model = model.to(device=device, dtype=torch.float16) if half else model.to(device)
    for p in model.parameters():
        p.requires_grad_(False)
    if half:
        # Some inputs stay float32 inside the model (e.g. normalised camera translations). On MPS a
        # float32 x float16 matmul does not raise: Metal aborts the process ("Destination NDArray and
        # Accumulator NDArray cannot have different datatype"). Cast every weighted layer's floating
        # inputs to that layer's weight dtype.
        def _to_weight_dtype(mod, args):
            w = getattr(mod, "weight", None)
            if not (torch.is_tensor(w) and w.is_floating_point()):
                return None
            return tuple(a.to(w.dtype) if torch.is_tensor(a) and a.is_floating_point() and a.dtype != w.dtype else a for a in args)

        for mod in model.modules():
            if not list(mod.children()) and torch.is_tensor(getattr(mod, "weight", None)):
                mod.register_forward_pre_hook(_to_weight_dtype)
    wd.mark("on_device")
    return model, torch


# ----------------------------------------------------------------------------- resampling
def _grid(dst: int, src: int) -> np.ndarray:
    """Source index-space coordinates of the destination pixel centres (corner-origin resize)."""
    return ((np.arange(dst, dtype=np.float32) + 0.5) * (src / dst) - 0.5)


def resample(arr: np.ndarray, dst: int, mode: str = "linear") -> np.ndarray:
    """Square resize with exact float bilinear weights (cv2.remap quantises weights to 1/32 px,
    which is ~0.4 mm of depth on a slanted wall at 20 m). Border pixels replicate."""
    src = arr.shape[0]
    xs = _grid(dst, src).astype(np.float64)
    if mode == "nearest":
        idx = np.clip(np.rint(xs).astype(int), 0, src - 1)
        return arr[np.ix_(idx, idx)].astype(np.float32)
    fl = np.floor(xs)
    x0 = np.clip(fl.astype(int), 0, src - 1)
    x1 = np.clip(fl.astype(int) + 1, 0, src - 1)
    w = xs - fl
    a = arr.astype(np.float64)
    rows = a[x0] * (1.0 - w)[:, None] + a[x1] * w[:, None]
    return (rows[:, x0] * (1.0 - w)[None, :] + rows[:, x1] * w[None, :]).astype(np.float32)


def resample_depth(depth: np.ndarray, valid: np.ndarray, dst: int) -> tuple[np.ndarray, np.ndarray]:
    """Validity-aware resize in inverse depth (exact on planes); invalid wherever any tap is invalid."""
    v = valid.astype(np.float32)
    inv = np.where(valid, 1.0 / np.maximum(depth, 1e-6), 0.0).astype(np.float32)
    w = resample(v, dst)
    num = resample(inv * v, dst)
    ok = w > 0.999
    out = np.where(ok, 1.0 / np.maximum(num / np.maximum(w, 1e-6), 1e-6), 0.0)
    return out.astype(np.float32), ok


def plasma_map(t: np.ndarray) -> np.ndarray:
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(0.05 + 1.45 * t - 0.52 * t * t, 0, 1)
    g = np.clip(-0.18 + 0.55 * t + 0.62 * t * t, 0, 1)
    b = np.clip(0.55 + 0.65 * t - 1.12 * t * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def diverging_map(d_m: np.ndarray, span_m: float) -> np.ndarray:
    """Signed displacement heatmap: blue = recess, white = flush, red = protrusion."""
    t = np.clip(d_m / span_m, -1.0, 1.0)[..., None]
    pos = np.array([0.86, 0.15, 0.12])
    neg = np.array([0.10, 0.32, 0.85])
    col = np.where(t >= 0, 1.0 - t * (1.0 - pos), 1.0 + t * (1.0 - neg))
    return (np.clip(col, 0, 1) * 255).astype(np.uint8)


def painted_foreground(rgb01: np.ndarray, geo_mask: np.ndarray) -> np.ndarray:
    """Same background test as v2 (`local_neural_depth.py`) + ground-shadow cut below the footprint."""
    bg = np.median(np.concatenate([rgb01[:16, :16].reshape(-1, 3), rgb01[:16, -16:].reshape(-1, 3)], axis=0), axis=0)
    fg = np.linalg.norm(rgb01 - bg[None, None, :], axis=-1) > 0.058
    ys = np.where(geo_mask.any(axis=1))[0]
    if len(ys):
        fg[min(fg.shape[0], int(ys.max()) + 3):, :] = False
    return fg


def holdout_blocks(G: int, frac: float, block: int = 24, seed: int = 7) -> np.ndarray:
    """Deterministic block mask of interior pixels withheld from the depth anchor (for a real held-out MAE)."""
    if frac <= 0:
        return np.zeros((G, G), dtype=bool)
    rng = np.random.default_rng(seed)
    n = int(math.ceil(G / block))
    return np.kron(rng.random((n, n)) < frac, np.ones((block, block), dtype=bool))[:G, :G]


def box_blur(val: np.ndarray, w: np.ndarray, r: int, passes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Normalised box blur (weights w); returns (blurred, support)."""
    num, den = (val * w).astype(np.float64), w.astype(np.float64)
    for _ in range(passes):
        for ax in (0, 1):
            res = []
            for arr in (num, den):
                c = np.cumsum(np.pad(arr, [(r + 1, r) if a == ax else (0, 0) for a in (0, 1)]), axis=ax)
                n = arr.shape[ax]
                res.append(np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=ax) - np.take(c, np.arange(0, n), axis=ax))
            num, den = res
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 1.0), den


def lf_lock(z: np.ndarray, ok: np.ndarray, geo_depth: np.ndarray, fit: np.ndarray, radius: int) -> np.ndarray:
    """Low-frequency lock to the blockout: divide out the SMOOTH part of z_pred / z_blockout.

    The network follows its depth anchor only loosely (a slowly varying ~0.5 % bias = ~10 cm at 20 m).
    That bias is smooth; real painted features are local. A robust normalised blur of the ratio over
    blockout pixels estimates the bias without absorbing local protrusions (they are re-weighted out),
    and is extended past the silhouette so overhang pixels get the correction of the wall they join.
    """
    fit = fit & ok
    if radius <= 0 or fit.sum() < 500:
        return z
    ratio = np.where(fit, z / np.maximum(geo_depth, 1e-6), 1.0)
    w = fit.astype(np.float64)
    for _ in range(3):
        c, _ = box_blur(ratio, w, radius)
        dev = np.abs(ratio / c - 1.0)
        sig = 1.4826 * float(np.median(dev[fit]))
        w = (fit & (dev < max(2.5 * sig, 0.0015))).astype(np.float64)
    c, den = box_blur(ratio, w, radius)
    wide, _ = box_blur(np.where(den > 0, c, 1.0), (den > 0).astype(np.float64), radius * 2)
    c = np.where(den > 0, c, wide)
    return np.where(ok, z / c, z).astype(np.float32)


# ----------------------------------------------------------------------------- multi-view consistency
def multiview_consistency(depths, valids, Ks, c2ws, abs_thr=0.04, rel_thr=0.004):
    """Occlusion-aware consistency with the EXACT calibration.

    For a pixel of view A with 3D point p, every other view B either
      supports it   (B's depth along p's ray agrees),
      is occluded   (B sees a nearer surface: no evidence either way), or
      contradicts it(B sees THROUGH p to something farther: p is free space in B).
    conf = support / (support + contradiction); pixels no other view can testify about get NaN.
    Returns (conf, support, contradiction, residual_m) per view; residual is the best agreeing |dz|.
    """
    out = []
    worlds = [mc.cam_cv_to_world(mc.unproject_depth_to_cam_cv(d.astype(np.float64), K), c2w) for d, K, c2w in zip(depths, Ks, c2ws)]
    for a in range(len(depths)):
        H, W = depths[a].shape
        sup = np.zeros((H, W), np.int16)
        con = np.zeros((H, W), np.int16)
        res = np.full((H, W), np.inf, np.float32)
        for b in range(len(depths)):
            if a == b:
                continue
            u, v, z = mc.project_world_to_pixels(worlds[a], np.linalg.inv(c2ws[b]), Ks[b])
            inside = valids[a] & (z > 0.05) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
            j = np.clip(np.floor(u).astype(int), 0, W - 1)
            i = np.clip(np.floor(v).astype(int), 0, H - 1)
            zb = depths[b][i, j]
            okb = valids[b][i, j] & inside
            thr = abs_thr + rel_thr * z
            dz = z - zb
            s = okb & (np.abs(dz) < thr)
            c = okb & (dz < -thr)                 # p is in front of what B observes -> B sees through p
            sup += s
            con += c
            res = np.where(s, np.minimum(res, np.abs(dz)), res)
        tot = sup + con
        conf = np.where(tot > 0, sup / np.maximum(tot, 1), np.nan).astype(np.float32)
        out.append((conf, sup, con, res))
    return out


# ----------------------------------------------------------------------------- views mode
def prepare_view(views_dir: Path, v: dict, S: int, conditioning: str, holdout_frac: float):
    g = mc.load_view_geometry(views_dir, v)
    G = g["G"]
    K_G = mc.view_intrinsics(v, G, G)
    K_S = mc.rescale_intrinsics(K_G, (G, G), (S, S))
    im = Image.open(views_dir / v["painted"]).convert("RGB")
    rgb_S = np.asarray(im.resize((S, S), Image.Resampling.LANCZOS), dtype=np.float32) / 255.0
    rgb_G = np.asarray(im.resize((G, G), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    interior = mc.erode_mask(g["mask"], 4) & (g["depth"] > 0.05)
    held = interior & holdout_blocks(G, holdout_frac)      # never shown to the network nor to any calibration
    anchor_G = interior & ~held
    anchor_S, anchor_ok = resample_depth(g["depth"].astype(np.float32), anchor_G, S)
    return {
        "v": v, "g": g, "G": G, "K_G": K_G, "K_ma": mc.to_pixel_centre_origin(K_S), "c2w": mc.cam2world_cv(v),
        "rgb_S": rgb_S, "rgb_G": rgb_G, "interior": interior, "held": held, "fit": anchor_G,
        "anchor_S": np.where(anchor_ok, anchor_S, 0.0).astype(np.float32),
    }


def run_inference(model, torch, preps, conditioning: str, precision: str, device: str, wd: Watchdog):
    from uniception.models.encoders.image_normalizations import IMAGE_NORMALIZATION_DICT

    norm_type = model.encoder.data_norm_type
    nm = IMAGE_NORMALIZATION_DICT[norm_type]
    mean, std = np.asarray(nm.mean, np.float32).reshape(3), np.asarray(nm.std, np.float32).reshape(3)
    views = []
    for p in preps:
        img = ((p["rgb_S"] - mean) / std).transpose(2, 0, 1)[None]
        view = {
            "img": torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)),
            "data_norm_type": [norm_type],
            "intrinsics": torch.from_numpy(p["K_ma"][None].astype(np.float32)),
            "camera_poses": torch.from_numpy(p["c2w"][None].astype(np.float32)),
            "is_metric_scale": torch.tensor([True]),
        }
        if conditioning == "pose+depth":
            view["depth_z"] = torch.from_numpy(p["anchor_S"][None].copy())    # (B, H, W); 0 = unconstrained
        views.append(view)

    use_amp = precision == "fp16"          # "fp16-pure": half weights, autocast off (pure fp16 matmuls)
    # Half-precision weights: MapAnything allocates its geometric-input buffers in the weights' dtype and
    # then index-copies our float32 rays/depths/poses into them ("Index put requires ... Half ... Float").
    # Cast the preprocessed inputs to the weights' dtype. fp16 depth spacing: 16 mm at 16-32 m, 2 mm at 2-4 m.
    import mapanything.models.mapanything.model as ma_model

    # inputs go to half only when ALL weights are half; with a half encoder alone the fusion buffers are float32
    weight_dtype = torch.float16 if {p.dtype for p in model.parameters()} == {torch.float16} else torch.float32
    orig_preprocess = ma_model.preprocess_input_views_for_inference
    if weight_dtype != torch.float32:
        def _preprocess_cast(vs):
            out = orig_preprocess(vs)
            for v in out:
                for k in ("img", "ray_directions_cam", "depth_along_ray", "camera_pose_quats", "camera_pose_trans"):
                    if k in v and torch.is_tensor(v[k]) and v[k].is_floating_point():
                        v[k] = v[k].to(weight_dtype)
            return out

        ma_model.preprocess_input_views_for_inference = _preprocess_cast
    # ...and the depth normaliser returns float32 whatever it is given; it feeds the other two
    # weights-dtype buffers (depth and its norm factor), so keep its outputs in the input's dtype.
    orig_norm_depth = ma_model.normalize_depth_using_non_zero_pixels
    if weight_dtype != torch.float32:
        def _norm_depth_cast(depth, *a, **k):
            out = orig_norm_depth(depth, *a, **k)
            cast = lambda t: t.to(depth.dtype) if torch.is_tensor(t) and t.is_floating_point() else t  # noqa: E731
            return tuple(cast(o) for o in out) if isinstance(out, tuple) else cast(out)

        ma_model.normalize_depth_using_non_zero_pixels = _norm_depth_cast
    fallback_notes: list[str] = []
    wd.mark("infer_start")
    t0 = time.time()
    try:
        with warnings.catch_warnings(record=True) as caught, torch.no_grad():
            warnings.simplefilter("always")
            preds = model.infer(
                views, memory_efficient_inference=True, minibatch_size=1,
                use_amp=use_amp, amp_dtype="fp16",
                apply_mask=True, mask_edges=True, use_multiview_confidence=True,
                ignore_depth_inputs=(conditioning != "pose+depth"),
            )
            if device == "mps":
                torch.mps.synchronize()
    finally:
        ma_model.preprocess_input_views_for_inference = orig_preprocess
        ma_model.normalize_depth_using_non_zero_pixels = orig_norm_depth
    infer_s = time.time() - t0
    wd.mark("infer_done")
    for w in caught:
        msg = str(w.message)
        if "MPS" in msg and "fall back" in msg:
            fallback_notes.append(msg.split("The operator")[-1].strip()[:90])
    outs = []
    for pr in preds:
        outs.append({
            "depth": pr["depth_z"][0, ..., 0].float().cpu().numpy(),
            "mask": pr["mask"][0, ..., 0].cpu().numpy().astype(bool),
            "nonamb": pr["non_ambiguous_mask"][0].cpu().numpy().astype(bool),
            "conf_native": pr["conf"][0].float().cpu().numpy(),
            "pose": pr["camera_poses"][0].float().cpu().numpy().astype(np.float64),
            "scale": float(pr["metric_scaling_factor"].flatten()[0]) if "metric_scaling_factor" in pr else None,
        })
    del preds
    return outs, infer_s, sorted(set(fallback_notes))


def pose_drift(outs, preps) -> dict:
    """How far MapAnything's own pose estimate lands from the exact input pose (view-0 frame removed)."""
    T = preps[0]["c2w"] @ np.linalg.inv(outs[0]["pose"])
    rot, trans = [], []
    for o, p in zip(outs[1:], preps[1:]):
        est = T @ o["pose"]
        dR = est[:3, :3].T @ p["c2w"][:3, :3]
        rot.append(math.degrees(math.acos(float(np.clip((np.trace(dR) - 1) / 2, -1, 1)))))
        trans.append(float(np.linalg.norm(est[:3, 3] - p["c2w"][:3, 3])) * 1000.0)
    return {"rotDegMax": round(max(rot), 4) if rot else 0.0, "transMmMax": round(max(trans), 2) if trans else 0.0}


def blockout_tree(preps):
    from scipy.spatial import cKDTree

    pts, nrm = [], []
    for p in preps:
        m = p["g"]["mask"]
        pts.append(p["g"]["world"][m][::2])
        nrm.append(p["g"]["normal_world"][m][::2])
    pts, nrm = np.concatenate(pts), np.concatenate(nrm)
    return cKDTree(pts), pts, nrm


def run_views_mode(args):
    views_dir = Path(args.views_dir)
    manifest = mc.load_manifest(views_dir)
    S = int(args.size)
    assert S % 14 == 0, "--size must be a multiple of the ViT patch size 14"
    t_all = time.time()
    wd = Watchdog(args.max_ram_gb, args.min_free_disk_gb)
    wd.start()
    device, auto_note = pick_device(args.device, args.mps_min_free_gb)
    # auto = fp32 everywhere: on MPS, fp16 (autocast and/or half weights) currently dies in MapAnything with
    # "Index put requires the source and destination dtypes match" and only wastes a load before the CPU rerun.
    precision = args.precision if args.precision != "auto" else "fp32"
    if device == "cpu":
        precision = "fp32"

    preps = [prepare_view(views_dir, v, S, args.conditioning, args.holdout_frac) for v in manifest["views"]]
    raw_path = views_dir / f"mapanything{args.out_suffix}_raw.npz"
    if args.reuse_raw and raw_path.is_file():
        # Re-run only the post-processing on cached network outputs (inference is minutes, this is seconds).
        raw = np.load(raw_path, allow_pickle=False)
        run_info = json.loads(str(raw["run_info"]))
        outs = [{"depth": raw["depth"][i], "mask": raw["mask"][i], "nonamb": raw["nonamb"][i], "conf_native": raw["conf_native"][i],
                 "pose": raw["pose"][i], "scale": run_info["scale"]} for i in range(len(preps))]
        load_s, infer_s, fallbacks = run_info["load_s"], run_info["infer_s"], run_info["fallbacks"]
        used_device, precision, device_note, mps_mb = run_info["device"], run_info["precision"], run_info["deviceNote"], run_info["mps_mb"]
        wd.peak = int(run_info["peak_ram_mb"] * 1e6)
        wd.stages = run_info["ramStagesMb"]
        raw_peak = wd.peak
    else:
        t0 = time.time()
        half = ("encoder" if precision == "fp16-encoder" else True) if (device == "mps" and precision in ("fp16", "fp16-pure", "fp16-encoder") and not args.fp32_weights) else False
        model, torch = load_model(device, wd, half=half)
        load_s = time.time() - t0
        used_device, device_note = device, auto_note
        if half:
            device_note = "; ".join(x for x in (auto_note, "weights held as float16 on MPS") if x)
        try:
            outs, infer_s, fallbacks = run_inference(model, torch, preps, args.conditioning, precision, device, wd)
        except (RuntimeError, NotImplementedError) as err:
            if device == "cpu" or args.no_cpu_fallback:
                raise
            device_note = f"{device}/{precision} failed ({str(err)[:160]}); re-ran on cpu/fp32"
            print(f"[local_mapanything] {device_note}", file=sys.stderr)
            del model
            import gc

            gc.collect()
            if hasattr(torch, "mps"):
                torch.mps.empty_cache()
            model, torch = load_model("cpu", wd)
            used_device, precision = "cpu", "fp32"
            outs, infer_s, fallbacks = run_inference(model, torch, preps, args.conditioning, precision, "cpu", wd)
        mps_mb = round(torch.mps.driver_allocated_memory() / 1e6, 1) if used_device == "mps" else 0.0
        del model
        raw_peak = wd.peak
        run_info = {"load_s": load_s, "infer_s": infer_s, "fallbacks": fallbacks, "device": used_device, "precision": precision, "deviceNote": device_note,
                    "mps_mb": mps_mb, "peak_ram_mb": round(wd.peak / 1e6, 1), "ramStagesMb": wd.stages, "scale": outs[0]["scale"]}
        np.savez_compressed(raw_path, depth=np.stack([o["depth"] for o in outs]), mask=np.stack([o["mask"] for o in outs]),
                            nonamb=np.stack([o["nonamb"] for o in outs]), conf_native=np.stack([o["conf_native"] for o in outs]),
                            pose=np.stack([o["pose"] for o in outs]), run_info=np.array(json.dumps(run_info)))
    drift = pose_drift(outs, preps)

    # ---- back to the G-buffer grid, rebuilt with the exact calibration ------------------------
    tree, bo_pts, bo_nrm = blockout_tree(preps)
    per = []
    for p, o in zip(preps, outs):
        G, g = p["G"], p["g"]
        pred_ok_S = o["mask"] & (o["depth"] > 0.05) & np.isfinite(o["depth"])
        z_pred, ok = resample_depth(o["depth"], pred_ok_S, G)
        nonamb = resample(o["nonamb"].astype(np.float32), G, "nearest") > 0.5
        conf_native = np.clip(resample(np.nan_to_num(o["conf_native"]), G), 0.0, 1.0)
        fg = painted_foreground(p["rgb_G"], g["mask"])
        z = np.where(ok, z_pred, np.where(g["mask"], g["depth"], 60.0)).astype(np.float32)
        per.append({"z": z, "ok": ok, "nonamb": nonamb, "conf_native": conf_native, "fg": fg})

    # Pose-only: the network returns consistent SHAPE but its metric scale is a prior, not a
    # triangulation (wide-baseline corner rigs give it little overlap). Lock ONE global scalar for
    # the whole scene against the blockout interior. Unlike v2's per-view affine fit (2 DoF x views)
    # this cannot bend or shear the reconstruction.
    raw_ratio, scale_lock = None, 1.0
    ratios = [(q["z"] / p["g"]["depth"])[p["fit"] & q["ok"]] for p, q in zip(preps, per)]
    ratios = np.concatenate(ratios) if sum(r.size for r in ratios) else np.zeros(0)
    if ratios.size:
        raw_ratio = float(np.median(ratios))
    if args.conditioning == "pose-only" and not args.no_scale_lock and raw_ratio and raw_ratio > 1e-3:
        scale_lock = 1.0 / raw_ratio
        for q in per:
            q["z"] = np.where(q["ok"], q["z"] * scale_lock, q["z"]).astype(np.float32)
    # The lock radius is PHYSICAL (default 0.5 m on the surface): a fixed pixel radius that is right at
    # a 20 m stand-off (16 px) shrinks to 7 cm at 3 m and starts erasing real features.
    lf_r = 0
    for p, q in zip(preps, per):
        q["z_raw"] = q["z"].copy()
        if args.lf_lock_px >= 0:
            lf_r = int(round(args.lf_lock_px * p["G"] / 512.0))
        else:
            z_med = float(np.median(p["g"]["depth"][p["interior"]])) if p["interior"].any() else 10.0
            lf_r = int(np.clip(round(args.lf_lock_m * p["K_G"][0, 0] / max(z_med, 0.1)), 4, p["G"] // 3))
        q["z"] = lf_lock(q["z"], q["ok"], p["g"]["depth"].astype(np.float32), p["fit"], lf_r)

    Ks = [p["K_G"] for p in preps]
    c2ws = [p["c2w"] for p in preps]
    cons = multiview_consistency([q["z"] for q in per], [q["ok"] & (q["fg"] | p["g"]["mask"]) for q, p in zip(per, preps)], Ks, c2ws,
                                 args.mv_abs_thresh, args.mv_rel_thresh)

    stats = {"interior_abs_mm": [], "interior_signed_mm": [], "residual_mm": [], "overhang_px": 0, "geo_px": 0, "sign_ok": [], "single_view_px": 0, "valid_px": 0,
             "held_delta_mm": [], "raw_abs_mm": []}
    views_meta = []
    for p, q, (conf_mv, sup, con, res) in zip(preps, per, cons):
        v, g, G = p["v"], p["g"], p["G"]
        geo_mask = g["mask"]
        world = mc.cam_cv_to_world(mc.unproject_depth_to_cam_cv(q["z"].astype(np.float64), p["K_G"]), p["c2w"])
        pts_zup = mc.yup_to_zup(world).astype(np.float32)

        # multi-view confidence: exact-calibration consistency; no witness -> single-view prior
        single = np.isnan(conf_mv)
        conf = np.where(single, args.single_view_prior, conf_mv)
        valid = q["ok"] & q["nonamb"] & (geo_mask | q["fg"])
        conf = np.where(valid, conf, 0.0).astype(np.float32)

        # signed metric displacement along the blockout normal (+ = protrusion, - = recess)
        delta = np.zeros((G, G), np.float32)
        on_geo = valid & geo_mask
        delta[on_geo] = np.sum((world[on_geo] - g["world"][on_geo]) * g["normal_world"][on_geo], axis=-1)
        off_geo = valid & ~geo_mask
        if off_geo.any():
            dist, idx = tree.query(world[off_geo], k=1)
            side = np.sum((world[off_geo] - bo_pts[idx]) * bo_nrm[idx], axis=-1)
            delta[off_geo] = np.where(side >= 0, 1.0, -1.0) * dist
        chk = on_geo & (np.abs(delta) > 0.002)
        if chk.any():
            stats["sign_ok"].append(float(np.mean(np.sign(delta[chk]) == np.sign(g["depth"][chk] - q["z"][chk]))))

        # crisp camera-space normals: edge-preserving bilateral on depth, then dP/du x dP/dv
        import cv2

        zf = cv2.bilateralFilter(q["z"], d=5, sigmaColor=float(0.004 * np.median(q["z"][valid]) if valid.any() else 0.05), sigmaSpace=1.6)
        n_gl = mc.normals_from_cam_points_gl(mc.cv_cam_to_gl_cam(mc.unproject_depth_to_cam_cv(zf.astype(np.float64), p["K_G"])))

        legacy_valid = geo_mask | ((conf > args.conf_thr) & q["nonamb"] & q["fg"] & q["ok"])
        if not args.no_legacy:
            Image.fromarray(np.clip((n_gl * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(views_dir / v["mogeNormal"])
            Image.fromarray(legacy_valid.astype(np.uint8) * 255).save(views_dir / v["mogeValid"])
            np.save(views_dir / f"{v['id']}_metric_depth.npy", zf.astype(np.float32))
            inv = 1.0 / np.maximum(q["z"], 1e-3)
            vals = inv[legacy_valid] if legacy_valid.any() else inv.reshape(-1)
            lo, hi = np.percentile(vals, 2), np.percentile(vals, 98)
            Image.fromarray(plasma_map((inv - lo) / max(1e-6, hi - lo))).save(views_dir / v["mogeDepth"])
        sfx = args.out_suffix
        np.save(views_dir / f"{v['id']}_mapanything{sfx}_pts3d_zup.npy", pts_zup)
        np.save(views_dir / f"{v['id']}_mapanything{sfx}_delta_m.npy", delta)
        np.save(views_dir / f"{v['id']}_mapanything{sfx}_conf.npy", conf)
        np.save(views_dir / f"{v['id']}_mapanything{sfx}_conf_native.npy", np.where(valid, q["conf_native"], 0.0).astype(np.float32))
        Image.fromarray(diverging_map(np.where(valid, delta, 0.0), 0.25)).save(views_dir / f"{v['id']}_mapanything{sfx}_delta.png")

        held = p["held"] & q["ok"]
        err = (q["z"] - g["depth"])[held] * 1000.0
        stats["held_delta_mm"].append(np.abs(delta[held & valid]) * 1000.0)
        stats["raw_abs_mm"].append(np.abs(q["z_raw"] - g["depth"])[held] * 1000.0)
        stats["interior_abs_mm"].append(np.abs(err))
        stats["interior_signed_mm"].append(err)
        stats["residual_mm"].append(res[np.isfinite(res) & valid] * 1000.0)
        stats["overhang_px"] += int((off_geo & (conf > args.conf_thr)).sum())
        stats["geo_px"] += int(geo_mask.sum())
        stats["single_view_px"] += int((single & valid).sum())
        stats["valid_px"] += int(valid.sum())
        views_meta.append({
            "id": v["id"],
            "validPct": round(100.0 * float(valid.mean()), 2),
            "heldOutInteriorMaeMm": round(float(np.abs(err).mean()), 2) if err.size else None,
            "heldOutInteriorMedianMm": round(float(np.median(np.abs(err))), 2) if err.size else None,
            "meanConfOnGeo": round(float(conf[on_geo].mean()), 3) if on_geo.any() else None,
            "meanConfNativeOnGeo": round(float(q["conf_native"][on_geo].mean()), 3) if on_geo.any() else None,
            "structuralPxPct": round(100.0 * float(((np.abs(delta) > STRUCT_THRESHOLD_M) & valid).sum() / max(1, valid.sum())), 2),
        })

    cat = lambda xs: np.concatenate(xs) if xs and sum(x.size for x in xs) else np.zeros(0)  # noqa: E731
    ia, isg, rs = cat(stats["interior_abs_mm"]), cat(stats["interior_signed_mm"]), cat(stats["residual_mm"])
    hd, ra = cat(stats["held_delta_mm"]), cat(stats["raw_abs_mm"])
    # The blockout is not the painted truth, so held-out |delta| mixes network noise with real paint
    # differences; its MEDIAN is dominated by the (majority) unchanged surface and is the noise floor.
    noise_floor = float(np.median(hd)) if hd.size else None
    meta = {
        "ok": True, "schema": "coevolution-v3-mapanything-1",
        "model": HF_REPO, "revision": HF_REVISION, "mapanythingVersion": _pkg_version(),
        "device": used_device, "precision": precision, "deviceNote": device_note, "mpsCpuFallbackOps": fallbacks,
        "conditioning": args.conditioning, "holdoutFrac": args.holdout_frac if args.conditioning == "pose+depth" else 1.0,
        "inputSize": S, "views": len(preps),
        "load_s": round(load_s, 2), "runtime_s": round(infer_s, 2), "total_s": round(time.time() - t_all, 2),
        "peak_ram_mb": round(raw_peak / 1e6, 1), "mps_driver_allocated_mb": mps_mb, "ramStagesMb": wd.stages,
        "interior_mae_mm": round(float(ia.mean()), 2) if ia.size else None,
        "interior_mae_before_lf_lock_mm": round(float(ra.mean()), 2) if ra.size else None,
        "lfLockPx": lf_r, "lfLockM": args.lf_lock_m if args.lf_lock_px < 0 else None,
        "metricNoiseFloorMm": round(noise_floor, 2) if noise_floor is not None else None,
        "metricNoiseP90Mm": round(float(np.percentile(hd, 90)), 2) if hd.size else None,
        "structuralThresholdMm": STRUCT_THRESHOLD_M * 1000.0,
        "structuralResolvable": bool(noise_floor is not None and 3.0 * noise_floor <= STRUCT_THRESHOLD_M * 1000.0),
        "interior_median_mm": round(float(np.median(ia)), 2) if ia.size else None,
        "interior_bias_mm": round(float(isg.mean()), 2) if isg.size else None,
        "multiview_reproj_err_mm": round(float(np.median(rs)), 2) if rs.size else None,
        "overhang_px_pct": round(100.0 * stats["overhang_px"] / max(1, stats["geo_px"]), 3),
        "singleViewOnlyPct": round(100.0 * stats["single_view_px"] / max(1, stats["valid_px"]), 2),
        "deltaSignAgreement": round(float(np.mean(stats["sign_ok"])), 4) if stats["sign_ok"] else None,
        "predictedPoseDrift": drift, "metricScalingFactor": outs[0]["scale"],
        "rawDepthScaleVsBlockout": round(raw_ratio, 4) if raw_ratio else None, "globalScaleLockApplied": round(scale_lock, 4),
        "confSource": "exact-calibration occlusion-aware multi-view depth consistency (native MapAnything conf saved as *_conf_native.npy)",
        "perView": views_meta, "costUsd": 0.0,
    }
    (views_dir / f"mapanything{args.out_suffix}_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("ok", "device", "precision", "conditioning", "views", "load_s", "runtime_s", "peak_ram_mb", "interior_mae_mm",
                                           "interior_mae_before_lf_lock_mm", "metricNoiseFloorMm", "structuralResolvable", "multiview_reproj_err_mm", "overhang_px_pct", "predictedPoseDrift", "costUsd")}))


def _pkg_version() -> str:
    try:
        from importlib.metadata import version

        return version("mapanything")
    except Exception:
        return "unknown"


# ----------------------------------------------------------------------------- guides mode
def get_font(sz: int):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, sz)
            except Exception:
                pass
    return ImageFont.load_default()


def cross_section(geo_zup: np.ndarray, ma_zup: np.ndarray, nrm_zup: np.ndarray, ok: np.ndarray, vertical: bool) -> dict | None:
    """One image row/column as a true metric 2D profile: (run along the wall [m], outward offset [m])."""
    if ok.sum() < 6:
        return None
    g, m, n = geo_zup[ok], ma_zup[ok], nrm_zup[ok]
    out = n.mean(axis=0)
    out[2] = 0.0 if not vertical else out[2]
    if np.linalg.norm(out) < 1e-6:
        out = n.mean(axis=0)
    out = out / max(1e-9, np.linalg.norm(out))
    if vertical:
        run_g, run_m = g[:, 2], m[:, 2]                      # elevation slice: height
    else:
        t = np.cross(np.array([0.0, 0.0, 1.0]), out)
        t = t / max(1e-9, np.linalg.norm(t))
        run_g, run_m = g @ t, m @ t                           # plan slice: along the facade
    off_g = (g - g.mean(axis=0)) @ out
    off_m = (m - g.mean(axis=0)) @ out
    d = off_m - np.interp(run_m, run_g[np.argsort(run_g)], off_g[np.argsort(run_g)])
    big = np.abs(d) > STRUCT_THRESHOLD_M
    slope = None
    if vertical and big.sum() >= 4 and np.ptp(run_m[big]) > 0.03:
        a = np.polyfit(run_m[big], off_m[big], 1)[0]          # outward metres per metre of height
        slope = round(abs(math.degrees(math.atan2(1.0, abs(a)))) if abs(a) > 1e-6 else 90.0, 1)   # angle from horizontal
    return {
        "run_g": run_g, "off_g": off_g, "run_m": run_m, "off_m": off_m,
        "maxProtrusionCm": round(float(max(0.0, d.max())) * 100.0, 1), "maxRecessCm": round(float(max(0.0, -d.min())) * 100.0, 1),
        "spanM": round(float(np.ptp(run_g)), 3), "slopeDeg": slope,
    }


def draw_profile(sec: dict | None, size: int, title: str, font) -> Image.Image:
    im = Image.new("RGB", (size, size), (18, 20, 26))
    dr = ImageDraw.Draw(im)
    dr.text((6, 4), title, fill=(200, 208, 220), font=font)
    if sec is None:
        dr.text((6, size // 2), "no metric profile (too few confident pixels)", fill=(150, 150, 150), font=font)
        return im
    runs = np.concatenate([sec["run_g"], sec["run_m"]])
    offs = np.concatenate([sec["off_g"], sec["off_m"]])
    r0, r1 = float(runs.min()), float(runs.max())
    o0, o1 = float(min(offs.min(), -0.05)), float(max(offs.max(), 0.05))
    pad = 26

    def xy(run, off):
        x = pad + (run - r0) / max(1e-6, r1 - r0) * (size - 2 * pad)
        y = size - pad - (off - o0) / max(1e-6, o1 - o0) * (size - 2 * pad - 16)
        return list(zip(x.tolist(), y.tolist()))

    for run, off, col, wdt in ((sec["run_g"], sec["off_g"], (130, 136, 148), 2), (sec["run_m"], sec["off_m"], (34, 211, 238), 2)):
        o = np.argsort(run)
        pts = xy(run[o], off[o])
        if len(pts) >= 2:
            dr.line(pts, fill=col, width=wdt)
    lab = f"+{sec['maxProtrusionCm']} cm / -{sec['maxRecessCm']} cm over {sec['spanM']} m"
    if sec.get("slopeDeg") is not None:
        lab += f" | slope {sec['slopeDeg']} deg"
    dr.text((6, size - 18), lab, fill=(251, 191, 36), font=font)
    dr.text((6, 17), "grey = Gen-k, cyan = painted", fill=(150, 156, 168), font=font)
    return im


def run_guides_mode(args):
    views_dir, props_dir = Path(args.views_dir), Path(args.proposals_dir)
    prop_path = props_dir / "proposals.json"
    prop_json = json.loads(prop_path.read_text())
    views = mc.load_manifest(views_dir)["views"]
    picked = (prop_json.get("proposals") or [])[: args.max_guides]
    fh, fs = get_font(15), get_font(11)
    cell, strips = 240, []
    for p in picked:
        pid = p["id"]
        v = views[p["best_view_idx"]]
        G = int(v.get("gbuffSize", 512))
        g = mc.load_view_geometry(views_dir, v)
        delta = np.load(views_dir / f"{v['id']}_mapanything_delta_m.npy")
        conf = np.load(views_dir / f"{v['id']}_mapanything_conf.npy")
        ma_zup = np.load(views_dir / f"{v['id']}_mapanything_pts3d_zup.npy").astype(np.float64)
        geo_zup, nrm_zup = mc.yup_to_zup(g["world"]), mc.yup_to_zup(g["normal_world"])
        u0, v0, u1, v1 = p["uv_box"]
        pad = 0.05
        side = max(0.22, u1 - u0 + 2 * pad, v1 - v0 + 2 * pad)
        cx, cy = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        cu0, cv0 = max(0.0, min(1.0 - side, cx - side * 0.5)), max(0.0, min(1.0 - side, cy - side * 0.5))
        box = (int(cu0 * G), int(cv0 * G), int(min(1.0, cu0 + side) * G), int(min(1.0, cv0 + side) * G))

        def crop(arr_or_path):
            im = Image.open(arr_or_path).convert("RGB") if isinstance(arr_or_path, (str, Path)) else Image.fromarray(arr_or_path)
            W, H = im.size
            return im.crop((box[0] * W // G, box[1] * H // G, box[2] * W // G, box[3] * H // G)).resize((cell, cell), Image.Resampling.LANCZOS)

        span = float(max(0.05, np.percentile(np.abs(delta[box[1]:box[3], box[0]:box[2]]), 98)))
        panels = [
            ("1. Gen-k Clay", crop(views_dir / v["clay"])),
            ("2. Painted Target", crop(views_dir / v["painted"])),
            (f"3. Metric delta (+/-{span * 100:.0f} cm)", crop(diverging_map(np.where(conf > 0, delta, 0.0), span))),
            ("4. Normals", crop(views_dir / v["mogeNormal"])),
        ]
        row, col = int(np.clip(cy * G, 0, G - 1)), int(np.clip(cx * G, 0, G - 1))
        okm = (conf > args.conf_thr) & g["mask"]
        sl_h = (slice(row, row + 1), slice(box[0], box[2]))
        sl_v = (slice(box[1], box[3]), slice(col, col + 1))
        sec_h = cross_section(geo_zup[sl_h].reshape(-1, 3), ma_zup[sl_h].reshape(-1, 3), nrm_zup[sl_h].reshape(-1, 3), okm[sl_h].reshape(-1), False)
        sec_v = cross_section(geo_zup[sl_v].reshape(-1, 3), ma_zup[sl_v].reshape(-1, 3), nrm_zup[sl_v].reshape(-1, 3), okm[sl_v].reshape(-1), True)
        panels += [("5. Plan slice", draw_profile(sec_h, cell, "plan: along facade vs outward", fs)), ("6. Elevation slice", draw_profile(sec_v, cell, "elevation: height vs outward", fs))]
        strip = Image.new("RGB", (len(panels) * (cell + 6) + 6, cell + 50), (14, 15, 19))
        dr = ImageDraw.Draw(strip)
        is_t2 = p.get("tier") == "TIER_2_STRUCTURAL_ORNAMENT"
        ms = p.get("metricSpecs") or {}
        dr.text((8, 6), f"{pid} · {p.get('zone', '')} · {'TIER 2 (3D CAD)' if is_t2 else 'TIER 1 (0x8007 + POM)'} · p90 |dd|={ms.get('p90_abs_delta_mm', '?')} mm", fill=(34, 211, 238) if is_t2 else (251, 191, 36), font=fh)
        for k, (lbl, im) in enumerate(panels):
            strip.paste(im, (6 + k * (cell + 6), 46))
            dr.text((12 + k * (cell + 6), 28), lbl, fill=(195, 202, 212), font=fs)
        p["guideStrip"] = f"{pid}_sculpt_guide.png"
        strip.save(props_dir / p["guideStrip"])
        p["metricCrossSections"] = {
            "plan": None if sec_h is None else {k: sec_h[k] for k in ("maxProtrusionCm", "maxRecessCm", "spanM")},
            "elevation": None if sec_v is None else {k: sec_v[k] for k in ("maxProtrusionCm", "maxRecessCm", "spanM", "slopeDeg")},
        }
        strips.append(strip)
    if strips:
        master = Image.new("RGB", (strips[0].size[0] + 16, sum(s.size[1] + 8 for s in strips) + 38), (10, 11, 14))
        ImageDraw.Draw(master).text((12, 10), "MAPANYTHING METRIC SCULPTING GUIDES · Clay | Paint | Signed metric delta | Normals | Plan slice | Elevation slice", fill=(242, 244, 248), font=fh)
        y = 38
        for s in strips:
            master.paste(s, (8, y))
            y += s.size[1] + 8
        master.save(props_dir / "element_guides_sheet.png")
        prop_json.setdefault("sheets", {})["elementGuides"] = "element_guides_sheet.png"
    prop_path.write_text(json.dumps(prop_json, indent=2))
    print(json.dumps({"ok": True, "guides": len(picked), "backend": "mapanything", "costUsd": 0.0}))


# ----------------------------------------------------------------------------- pose-free mode
def run_pose_free_mode(args):
    """Uncalibrated photos -> metric points + recovered cameras (reusable outside co-evolution)."""
    src, out_dir = Path(args.images_dir), Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp", ".heic"))
    if args.max_images:
        files = files[: args.max_images]
    assert len(files) >= 1, f"no images in {src}"
    wd = Watchdog(args.max_ram_gb, args.min_free_disk_gb)
    wd.start()
    device, _ = pick_device(args.device, args.mps_min_free_gb)
    precision = "fp32" if device == "cpu" else (args.precision if args.precision != "auto" else "fp16")
    from mapanything.utils.image import load_images

    views = load_images([str(f) for f in files])
    model, torch = load_model(device, wd)
    t0 = time.time()
    with torch.no_grad():
        preds = model.infer(views, memory_efficient_inference=True, minibatch_size=1, use_amp=(precision == "fp16"), amp_dtype="fp16",
                            apply_mask=True, mask_edges=True, use_multiview_confidence=len(files) > 1)
    infer_s = time.time() - t0
    pts = [p["pts3d"][0].float().cpu().numpy() for p in preds]            # view-0 OpenCV frame
    masks = [p["mask"][0, ..., 0].cpu().numpy().astype(bool) for p in preds]
    scale = 1.0
    if args.known_width_m:
        allp = np.concatenate([q[m] for q, m in zip(pts, masks)])
        c = allp - allp.mean(axis=0)
        axis = np.linalg.eigh(np.cov(c.T))[1][:, -1]                      # widest direction of the reconstruction
        ext = np.ptp(np.percentile(c @ axis, [2, 98]))
        scale = float(args.known_width_m / max(1e-6, ext))
    cv_to_yup = np.diag([1.0, -1.0, -1.0, 1.0])                           # view-0 OpenCV camera -> a Y-up world
    out_views = []
    for f, p, q, m in zip(files, preds, pts, masks):
        c2w = cv_to_yup @ p["camera_poses"][0].float().cpu().numpy().astype(np.float64)
        c2w[:3, 3] *= scale
        K = p["intrinsics"][0].float().cpu().numpy().astype(np.float64)
        H, W = q.shape[:2]
        world = (q.reshape(-1, 3) * scale) @ cv_to_yup[:3, :3].T
        vid = f.stem
        np.save(out_dir / f"{vid}_mapanything_pts3d_zup.npy", mc.yup_to_zup(world.reshape(H, W, 3)).astype(np.float32))
        np.save(out_dir / f"{vid}_mapanything_conf.npy", np.where(m, np.clip(p["conf"][0].float().cpu().numpy(), 0, 1), 0.0).astype(np.float32))
        view_gl = np.linalg.inv(c2w @ mc.GL_TO_CV)
        out_views.append({
            "id": vid, "image": f.name, "width": W, "height": H,
            "fov": round(2.0 * math.degrees(math.atan(0.5 * H / K[1, 1])), 4),
            "intrinsicsPixelCentreOrigin": K.tolist(), "cam2worldCv": c2w.tolist(),
            "viewMatrix": view_gl.reshape(-1, order="F").tolist(), "position": c2w[:3, 3].tolist(),
        })
    meta = {"ok": True, "mode": "pose-free", "model": HF_REPO, "revision": HF_REVISION, "device": device, "precision": precision, "images": len(files),
            "runtime_s": round(infer_s, 2), "peak_ram_mb": round(wd.peak / 1e6, 1), "scaleApplied": scale, "knownWidthM": args.known_width_m,
            "worldFrame": "Y-up, origin and heading of the first image's camera", "views": out_views, "costUsd": 0.0}
    (out_dir / "views.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: meta[k] for k in ("ok", "mode", "device", "images", "runtime_s", "peak_ram_mb", "scaleApplied")}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["views", "guides", "pose-free"], required=True)
    ap.add_argument("--views-dir")
    ap.add_argument("--proposals-dir")
    ap.add_argument("--images-dir")
    ap.add_argument("--out-dir")
    ap.add_argument("--max-guides", type=int, default=5)
    ap.add_argument("--max-images", type=int, default=0)
    ap.add_argument("--known-width-m", type=float, default=0.0)
    ap.add_argument("--conditioning", choices=["pose+depth", "pose-only"], default="pose+depth")
    ap.add_argument("--holdout-frac", type=float, default=0.25, help="pose+depth: share of interior blocks withheld from the depth anchor to measure a held-out MAE")
    ap.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    ap.add_argument("--precision", choices=["auto", "fp16", "fp16-pure", "fp16-encoder", "fp32"], default="auto",
                    help="auto/fp32 = correct. MPS experiments: fp16 and fp16-pure (all weights half) run ~4x faster but give a "
                         "wrong metric scale (~0.46x) and ~20 deg pose drift; fp16-encoder needs >11.7 GB")
    ap.add_argument("--size", type=int, default=518)
    ap.add_argument("--conf-thr", type=float, default=0.5)
    ap.add_argument("--single-view-prior", type=float, default=0.25, help="confidence for pixels no second view can confirm or contradict")
    ap.add_argument("--mv-abs-thresh", type=float, default=0.04)
    ap.add_argument("--mv-rel-thresh", type=float, default=0.004)
    ap.add_argument("--out-suffix", default="", help="e.g. _poseonly to keep two conditionings side by side")
    ap.add_argument("--lf-lock-m", type=float, default=0.5, help="radius on the surface, in metres, of the low-frequency lock to the blockout")
    ap.add_argument("--lf-lock-px", type=float, default=-1.0, help="override the lock radius in pixels at G=512 (0 disables the lock)")
    ap.add_argument("--reuse-raw", action="store_true", help="skip inference and re-run post-processing on mapanything<suffix>_raw.npz")
    ap.add_argument("--no-scale-lock", action="store_true", help="pose-only: keep the network's own metric scale instead of one global scalar fitted to the blockout")
    ap.add_argument("--no-legacy", action="store_true", help="do not overwrite mogeNormal/mogeDepth/mogeValid/_metric_depth.npy")
    ap.add_argument("--max-ram-gb", type=float, default=12.0)
    ap.add_argument("--mps-min-free-gb", type=float, default=10.0, help="--device auto picks MPS only with at least this much reclaimable RAM (fp32 on MPS peaks near 10 GB)")
    ap.add_argument("--no-cpu-fallback", action="store_true", help="fail instead of re-running on CPU when the requested device errors (for device tests)")
    ap.add_argument("--fp32-weights", action="store_true", help="MPS: keep float32 weights (4.9 GB) and use fp16 only for activations")
    ap.add_argument("--min-free-disk-gb", type=float, default=float(os.environ.get("COEVO_MIN_FREE_DISK_GB", 3.0)))
    args = ap.parse_args()
    if args.mode == "views":
        run_views_mode(args)
    elif args.mode == "guides":
        run_guides_mode(args)
    else:
        run_pose_free_mode(args)


if __name__ == "__main__":
    main()

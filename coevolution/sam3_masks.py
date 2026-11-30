#!/usr/bin/env python3
"""Local Meta SAM 3 architectural concept mask extractor for Co-Evolution ($0, local MPS/CPU).

Runs with `/Library/Frameworks/Python.framework/Versions/3.13/bin/python3` (same environment as
`planned-world/pw/perception.py`) using the fast mmap loader (`epure/sam3_loader.py` + `~/conductor/sam3.pt`).

Outputs a portable `.npz` directly readable by `instancerecon_volumes.load_external_masks()`:
  - `view_names`: str[V] view IDs from `views.json`
  - `masks_{vi}`: bool[K, H, W] per-view Appendix-B filtered instance masks resized to G-buffer / depth resolution
  - `scores_{vi}`: float32[K] SAM 3 confidence scores
  - `labels_{vi}`: str[K] semantic prompt labels
  - `is_structural_{vi}`: bool[K] True for base-structure prompts (`wall`, `roof`, `plinth`, `ground`)
  - `meta_json`: scalar str JSON metadata
"""
from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


from paths import resolve_conductor_dir, resolve_sam3_ckpt, resolve_sam3_loader, resolve_sam3_mapping

CONDUCTOR = resolve_conductor_dir()
SAM3_CKPT = str(resolve_sam3_ckpt())
SAM3_LOADER = str(resolve_sam3_loader())
SAM3_MAPPING = str(resolve_sam3_mapping())

# Domain-adaptive open-vocabulary prompt presets (no longer locked to European chapels!)
DOMAIN_PROMPTS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "architecture": (
        (
            "gable", "bell tower", "spire", "cross finial", "porch canopy",
            "doorway", "arched window", "window surround", "cornice", "stone quoin",
            "buttress", "chimney", "column", "arch", "staircase", "balcony", "waterwheel",
        ),
        ("roof", "wall", "plinth"),
    ),
    "mechanical": (
        (
            "cooling fin", "exhaust pipe", "flange", "intake louver", "gauge",
            "control panel", "valve", "bolt ring", "bracket", "bezel", "vent",
            "rotor", "housing", "antenna", "conduit",
        ),
        ("chassis", "frame", "base"),
    ),
    "interior": (
        (
            "alcove", "shelf", "table", "chair", "archway", "door", "window",
            "lantern", "fireplace", "beam", "pillar", "cabinet", "staircase",
            "railing", "fixture",
        ),
        ("wall", "floor", "ceiling"),
    ),
    "organic": (
        (
            "rock arch", "overhang", "boulder", "crag", "ledge", "cavern",
            "root", "trunk", "branch", "foliage", "ridge", "outcrop",
        ),
        ("ground", "terrain", "cliff"),
    ),
    "vehicle": (
        (
            "wheel", "fender", "bumper", "headlight", "windshield", "spoiler",
            "mirror", "sensor mast", "solar panel", "hatch", "exhaust", "rack",
            "grille", "antenna",
        ),
        ("chassis", "body", "hull"),
    ),
    "generic": (
        (
            "protrusion", "canopy", "bracket", "fin", "handle", "arch",
            "opening", "trim", "base", "crest", "panel", "fixture",
        ),
        ("body", "base", "wall"),
    ),
}

DEFAULT_ARCHITECTURAL_PROMPTS: tuple[str, ...] = DOMAIN_PROMPTS["architecture"][0]
DEFAULT_STRUCTURAL_PROMPTS: tuple[str, ...] = DOMAIN_PROMPTS["architecture"][1]

STRUCTURAL_LABELS: frozenset[str] = frozenset({
    "roof", "wall", "plinth", "ground", "floor", "ceiling", "sky", "facade",
    "chassis", "frame", "base", "terrain", "cliff", "body", "hull",
})


def resolve_domain_prompts(
    domain: str = "architecture",
    custom_prompts: str | list[str] | None = None,
    structural_prompts: str | list[str] | None = None,
) -> tuple[list[str], list[str]]:
    """Resolve non-structural and structural SAM 3 concept prompt lists for any asset domain."""
    base_ns, base_st = DOMAIN_PROMPTS.get(domain.lower().strip(), DOMAIN_PROMPTS["generic"])
    if custom_prompts:
        if isinstance(custom_prompts, str):
            ns = [p.strip() for p in custom_prompts.split(",") if p.strip()]
        else:
            ns = [str(p).strip() for p in custom_prompts if str(p).strip()]
    else:
        ns = list(base_ns)
    if structural_prompts:
        if isinstance(structural_prompts, str):
            st = [p.strip() for p in structural_prompts.split(",") if p.strip()]
        else:
            st = [str(p).strip() for p in structural_prompts if str(p).strip()]
    else:
        st = list(base_st)
    return ns, st

# Thin/open structures whose masks can bleed onto background surfaces seen through them
DEPTH_FILTERED_LABELS: frozenset[str] = frozenset({
    "column",
    "arch",
    "doorway",
    "wall",
})


def filter_instances_appendix_b(
    raw_instances: list[dict[str, Any]],
    score_thr: float = 0.4,
    min_area: int = 50,
    overlap_thr: float = 0.70,
    structural_labels: frozenset[str] = STRUCTURAL_LABELS,
    max_non_structural_area_frac: float = 0.24,
) -> list[dict[str, Any]]:
    """Appendix-B per-view instance filtering:
      1) keep detections with `score > score_thr` and `area >= min_area`
         (rejecting whole-building false positives on non-structural prompts exceeding
         `max_non_structural_area_frac` of image pixels);
      2) sort by score descending (tie-break by area descending, then prompt order);
      3) suppress any detection lying mostly (`> overlap_thr`) inside a higher-scoring mask,
         while preventing giant base-structure masks (`wall`, `roof`, `plinth`, `ground`) from
         swallowing smaller foreground architectural elements.
    """
    cands: list[tuple[float, int, int, dict[str, Any]]] = []
    for idx, inst in enumerate(raw_instances):
        sc = float(inst["score"])
        if sc <= score_thr:
            continue
        m = np.asarray(inst["mask"], dtype=bool)
        area = int(m.sum())
        if area < min_area:
            continue
        lbl = str(inst["label"])
        is_struct = bool(inst.get("is_structural", lbl in structural_labels))
        if (not is_struct) and max_non_structural_area_frac > 0.0 and m.size > 0:
            if area / float(m.size) > max_non_structural_area_frac:
                continue
        cands.append((
            sc,
            area,
            int(inst.get("prompt_idx", idx)),
            {
                "label": lbl,
                "score": sc,
                "mask": m,
                "is_structural": is_struct,
                "area": area,
            },
        ))

    # Deterministic strongest-score-first ordering
    cands.sort(key=lambda t: (-t[0], -t[1], t[2]))

    kept: list[tuple[int, dict[str, Any]]] = []
    for _sc, area, _pidx, rec in cands:
        m = rec["mask"]
        c_is_struct = bool(rec["is_structural"])
        suppressed = False
        for k_area, krec in kept:
            # Never allow a giant structural base mask to swallow a smaller foreground architectural element
            if (not c_is_struct) and krec["is_structural"] and (k_area > 1.5 * area):
                continue
            inter = int((m & krec["mask"]).sum())
            if inter / float(max(1, area)) > overlap_thr:
                suppressed = True
                break
        if not suppressed:
            kept.append((area, rec))

    return [rec for _, rec in kept]


def resolve_painted_image_path(views_dir: Path, view_entry: dict[str, Any]) -> Path:
    """Locate the painted view image for a `views.json` entry."""
    vid = str(view_entry["id"])
    candidates: list[Path] = []
    if view_entry.get("painted"):
        candidates.append(views_dir / str(view_entry["painted"]))
    for pat in (
        f"{vid}_klein.png",
        f"{vid}_paint.png",
        f"{vid}_seedream.png",
        f"{vid}.png",
        f"{vid}_klein.jpg",
        f"{vid}_paint.jpg",
        f"{vid}_seedream.jpg",
        f"{vid}.jpg",
    ):
        candidates.append(views_dir / pat)
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not find painted image for view '{vid}' in {views_dir} (tried {[c.name for c in candidates]})")


def resolve_target_hw(views_dir: Path, view_entry: dict[str, Any], override_size: int | None = None) -> tuple[int, int]:
    """Match G-buffer / `metric_depth` resolution (typically 512x512)."""
    if override_size is not None and override_size > 0:
        return int(override_size), int(override_size)
    vid = str(view_entry["id"])
    md_path = views_dir / f"{vid}_metric_depth.npy"
    if md_path.is_file():
        arr = np.load(md_path, mmap_mode="r")
        if arr.ndim == 2:
            return int(arr.shape[0]), int(arr.shape[1])
    G = int(view_entry.get("gbuffSize", 512))
    return G, G


def load_optional_depth(views_dir: Path, view_entry: dict[str, Any], target_hw: tuple[int, int]) -> np.ndarray | None:
    vid = str(view_entry["id"])
    md_path = views_dir / f"{vid}_metric_depth.npy"
    if not md_path.is_file():
        return None
    d = np.load(md_path).astype(np.float32)
    if d.ndim != 2:
        return None
    if tuple(d.shape) != target_hw:
        im = Image.fromarray(d, mode="F").resize((target_hw[1], target_hw[0]), Image.Resampling.NEAREST)
        d = np.asarray(im, dtype=np.float32)
    return d


class LocalSam3Runner:
    """Fast mmap SAM 3 concept detector using `epure/sam3_loader.py`."""

    def __init__(self, device: str | None = None):
        import torch

        if not Path(SAM3_CKPT).is_file():
            raise FileNotFoundError(f"SAM 3 checkpoint not found at {SAM3_CKPT}")
        if not Path(SAM3_LOADER).is_file():
            raise FileNotFoundError(f"SAM 3 loader not found at {SAM3_LOADER}")
        if not Path(SAM3_MAPPING).is_file():
            raise FileNotFoundError(f"SAM 3 key mapping script not found at {SAM3_MAPPING}")

        spec = importlib.util.spec_from_file_location("sam3_loader", SAM3_LOADER)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load spec for {SAM3_LOADER}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        self.torch = torch
        self.dev = torch.device(device or ("mps" if torch.backends.mps.is_available() else "cpu"))
        self.dtype = torch.float16 if self.dev.type in ("mps", "cuda") else torch.float32
        self.model, self.report = mod.load_sam3_image_model(SAM3_CKPT, SAM3_MAPPING, self.dev, dtype=self.dtype)
        self.proc = mod.load_sam3_processor()
        self._text_cache: dict[str, tuple[Any, Any]] = {}

    def _encode_text(self, phrase: str):
        if phrase not in self._text_cache:
            tok = self.proc.tokenizer(
                phrase,
                padding="max_length",
                max_length=32,
                truncation=True,
                return_tensors="pt",
            ).to(self.dev)
            with self.torch.no_grad():
                te = self.model.get_text_features(
                    input_ids=tok["input_ids"],
                    attention_mask=tok["attention_mask"],
                )
            self._text_cache[phrase] = (te, tok["attention_mask"])
        return self._text_cache[phrase]

    def segment_view(
        self,
        image: Image.Image,
        prompts: list[str],
        out_hw: tuple[int, int],
        score_thr: float = 0.4,
        min_area: int = 50,
        overlap_thr: float = 0.70,
        depth: np.ndarray | None = None,
        structural_labels: frozenset[str] = STRUCTURAL_LABELS,
    ) -> tuple[list[dict[str, Any]], dict[str, int]]:
        torch = self.torch
        H, W = int(out_hw[0]), int(out_hw[1])
        pix = self.proc(images=image, return_tensors="pt")
        with torch.no_grad():
            vis = self.model.get_vision_features(pixel_values=pix["pixel_values"].to(self.dev, self.dtype))

        raw_instances: list[dict[str, Any]] = []
        raw_counts: dict[str, int] = {}
        for pi, phrase in enumerate(prompts):
            te, am = self._encode_text(phrase)
            with torch.no_grad():
                out = self.model(vision_embeds=vis, text_embeds=te, attention_mask=am)
            res = self.proc.post_process_instance_segmentation(
                out,
                threshold=score_thr,
                mask_threshold=0.5,
                target_sizes=[(H, W)],
            )[0]
            masks = res["masks"].cpu().numpy().astype(bool) if len(res["masks"]) else np.zeros((0, H, W), dtype=bool)
            scores = res["scores"].float().cpu().numpy() if len(res["scores"]) else np.zeros((0,), dtype=np.float32)
            raw_counts[phrase] = int(len(masks))
            is_struct = phrase in structural_labels
            for m, sc in zip(masks, scores):
                if depth is not None and phrase in DEPTH_FILTERED_LABELS:
                    dm = depth[m & np.isfinite(depth) & (depth > 0.1)]
                    if len(dm) > 40:
                        front = float(np.percentile(dm, 35))
                        m = m & (depth <= front * 1.3 + 0.3)
                raw_instances.append({
                    "prompt_idx": pi,
                    "label": phrase,
                    "score": float(sc),
                    "mask": m.astype(bool, copy=False),
                    "is_structural": is_struct,
                })

        if self.dev.type == "mps":
            torch.mps.empty_cache()

        filtered = filter_instances_appendix_b(
            raw_instances,
            score_thr=score_thr,
            min_area=min_area,
            overlap_thr=overlap_thr,
            structural_labels=structural_labels,
        )
        return filtered, raw_counts

    def close(self) -> None:
        torch = self.torch
        dev_type = self.dev.type
        self._text_cache.clear()
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "proc"):
            del self.proc
        gc.collect()
        if dev_type == "mps":
            torch.mps.empty_cache()
        elif dev_type == "cuda":
            torch.cuda.empty_cache()


def save_sam3_masks_npz(
    out_path: Path,
    view_names: list[str],
    per_view_instances: list[list[dict[str, Any]]],
    per_view_hw: list[tuple[int, int]],
    meta: dict[str, Any],
) -> None:
    """Save portable `.npz` compatible with `instancerecon_volumes.load_external_masks()`."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, Any] = {
        "view_names": np.array(view_names, dtype=str),
        "meta_json": np.array(json.dumps(meta, indent=2), dtype=str),
    }
    for vi, (insts, (H, W)) in enumerate(zip(per_view_instances, per_view_hw)):
        if insts:
            masks_arr = np.stack([np.asarray(it["mask"], dtype=bool) for it in insts], axis=0)
            scores_arr = np.array([float(it["score"]) for it in insts], dtype=np.float32)
            labels_arr = np.array([str(it["label"]) for it in insts], dtype=str)
            struct_arr = np.array([bool(it.get("is_structural", False)) for it in insts], dtype=bool)
        else:
            masks_arr = np.zeros((0, H, W), dtype=bool)
            scores_arr = np.zeros((0,), dtype=np.float32)
            labels_arr = np.array([], dtype="<U1")
            struct_arr = np.zeros((0,), dtype=bool)
        arrays[f"masks_{vi}"] = masks_arr
        arrays[f"scores_{vi}"] = scores_arr
        arrays[f"labels_{vi}"] = labels_arr
        arrays[f"is_structural_{vi}"] = struct_arr
    np.savez_compressed(out_path, **arrays)


def parse_prompts(
    prompts_arg: str | None,
    include_structural: bool = True,
    domain: str = "architecture",
) -> list[str]:
    if prompts_arg:
        raw = [p.strip() for p in prompts_arg.split(",") if p.strip()]
        seen: set[str] = set()
        out: list[str] = []
        for p in raw:
            if p not in seen:
                seen.add(p)
                out.append(p)
        return out
    ns, st = resolve_domain_prompts(domain)
    prompts = list(ns)
    if include_structural:
        prompts.extend(st)
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser(description="Extract local Meta SAM 3 open-vocabulary instance masks to portable .npz ($0).")
    ap.add_argument("--views-dir", required=True, help="Directory containing views.json and painted view images")
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--domain", default="architecture", choices=sorted(DOMAIN_PROMPTS.keys()), help="Asset domain prompt preset (default: architecture)")
    ap.add_argument("--score-thr", type=float, default=0.4, help="Appendix-B minimum score threshold (default: 0.4)")
    ap.add_argument("--min-area", type=int, default=50, help="Appendix-B minimum mask area in pixels at target resolution (default: 50)")
    ap.add_argument("--overlap-thr", type=float, default=0.70, help="Appendix-B containment suppression threshold (default: 0.70)")
    ap.add_argument("--prompts", default=None, help="Optional comma-separated open-vocabulary prompts overriding the domain preset")
    ap.add_argument("--no-structural", action="store_true", help="Omit structural base prompts (roof, wall, plinth / chassis, body) from default prompt set")
    ap.add_argument("--size", type=int, default=None, help="Optional square output mask resolution override (default: match metric_depth / gbuffSize)")
    ap.add_argument("--device", default=None, help="Torch device override (default: mps if available else cpu)")
    ap.add_argument("--no-depth-filter", action="store_true", help="Disable metric_depth front-surface filtering on thin/open labels")
    args = ap.parse_args()

    t0 = time.perf_counter()
    views_dir = Path(args.views_dir)
    out_path = Path(args.out)
    manifest_path = views_dir / "views.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"views.json not found in {views_dir}")

    manifest = json.loads(manifest_path.read_text())
    views = manifest.get("views", [])
    if not views:
        raise ValueError(f"No views found in {manifest_path}")

    prompts = parse_prompts(args.prompts, include_structural=not args.no_structural, domain=args.domain)
    runner = LocalSam3Runner(device=args.device)
    t_load_s = time.perf_counter() - t0

    view_names: list[str] = []
    per_view_instances: list[list[dict[str, Any]]] = []
    per_view_hw: list[tuple[int, int]] = []
    per_view_summary: list[dict[str, Any]] = []

    try:
        for vi, v in enumerate(views):
            vid = str(v["id"])
            img_path = resolve_painted_image_path(views_dir, v)
            target_hw = resolve_target_hw(views_dir, v, override_size=args.size)
            depth = None if args.no_depth_filter else load_optional_depth(views_dir, v, target_hw)
            im = Image.open(img_path).convert("RGB")
            tv0 = time.perf_counter()
            insts, raw_counts = runner.segment_view(
                image=im,
                prompts=prompts,
                out_hw=target_hw,
                score_thr=float(args.score_thr),
                min_area=int(args.min_area),
                overlap_thr=float(args.overlap_thr),
                depth=depth,
            )
            dt_v = time.perf_counter() - tv0
            view_names.append(vid)
            per_view_instances.append(insts)
            per_view_hw.append(target_hw)

            label_hist: dict[str, int] = {}
            for it in insts:
                label_hist[it["label"]] = label_hist.get(it["label"], 0) + 1
            per_view_summary.append({
                "view_idx": vi,
                "view_id": vid,
                "image": img_path.name,
                "target_hw": [target_hw[0], target_hw[1]],
                "raw_total": int(sum(raw_counts.values())),
                "kept_total": int(len(insts)),
                "kept_non_structural": int(sum(1 for it in insts if not it["is_structural"])),
                "kept_structural": int(sum(1 for it in insts if it["is_structural"])),
                "labels": label_hist,
                "elapsed_s": round(dt_v, 3),
            })
    finally:
        runner.close()

    total_s = time.perf_counter() - t0
    meta = {
        "schema": "coevolution-sam3-masks-v1",
        "views_dir": str(views_dir),
        "checkpoint": SAM3_CKPT,
        "device": str(runner.dev),
        "prompts": prompts,
        "structural_labels": sorted(STRUCTURAL_LABELS),
        "score_thr": float(args.score_thr),
        "min_area": int(args.min_area),
        "overlap_thr": float(args.overlap_thr),
        "load_s": round(t_load_s, 3),
        "total_s": round(total_s, 3),
        "views": per_view_summary,
    }
    save_sam3_masks_npz(out_path, view_names, per_view_instances, per_view_hw, meta)

    print(json.dumps({
        "ok": True,
        "out": str(out_path),
        "views": len(view_names),
        "totalKeptMasks": sum(len(x) for x in per_view_instances),
        "totalNonStructural": sum(v["kept_non_structural"] for v in per_view_summary),
        "totalStructural": sum(v["kept_structural"] for v in per_view_summary),
        "loadSec": round(t_load_s, 2),
        "totalSec": round(total_s, 2),
        "perView": [
            {"id": v["view_id"], "kept": v["kept_total"], "labels": v["labels"]}
            for v in per_view_summary
        ],
    }, indent=2))


if __name__ == "__main__":
    main()

"""Quality-Gated Hybrid Co-Evolution -> Marso 4K I2M PBR Handoff.

Runs Co-Evolution (Gen 0 -> Gen N) in the warm Blender worker until geometry passes
deterministic watertight/vertex-manifold/self-intersection/connectivity/clipping readiness
gates (plus optional clay visual QA), then switches cleanly to the user's installed Marso
Blender extension:

  1. Isolates transparent/glazing parts (`Glass` Exclude & Restore) automatically.
  2. Joins opaque evolved meshes into an independent single-mesh working copy and runs
     deterministic App. E pre-flight validity checks (edge-manifold, vertex-manifold,
     BVHTree self-intersections, and same-normal coplanar overlaps).
  3. Unwraps contiguous UV islands (`angle_limit=66°`, `area_weight=0.0`,
     `correct_aspect=True`) with GTR-Mesh Sec. 3.7 / App. A.4 **Visibility-Weighted Texel
     Budgeting** (BVHTree canonical 13-view raycasting + ground-underside detection) and
     packs with `xatlas` when available else Blender 5.3 concave fraction packing.
  4. Bakes a semantic material-zone base-color atlas with `margin=16`, `margin_type='EXTEND'`
     pixel dilation AND (Sec. 3.3) a high-res scalar gloss/reflectance spatial mask `w(x)`
     stored in the alpha channel of `coevo_specular_mask.png`.
  5. Submits native Marso 3D Retexture (`mode='edit'`, `workflow='multiview'`,
     `auto_uv=False`, `enhance=''`) + 4K measured-data I2M PBR, and optionally wires the
     `w(x)` specular mask into the post-Marso shader so matte masonry stays crisp matte
     while metals retain sharp localized specular sheen inside coarse triangles.
  6. Restores reflective `Glass` glazing, exports final `.blend` & `.glb`, extracts
     all 4K PBR PNG maps, and renders matched Cycles AgX 2x2 + hero beauty shots.
"""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_GLASS_KEYWORDS = ("glass", "glazing", "window_pane", "window_band", "lantern_glass", "lens")


def _box_mean_2d(img: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(H*W) 2D box mean via integral image (pure NumPy, zero external deps)."""
    r = max(1, int(radius))
    p = np.pad(img.astype(np.float64), ((r, r), (r, r)), mode="edge")
    cs = np.pad(p, ((1, 0), (1, 0)), mode="constant").cumsum(axis=0).cumsum(axis=1)
    k = 2 * r + 1
    out = (cs[k:, k:] - cs[:-k, k:] - cs[k:, :-k] + cs[:-k, :-k]) / float(k * k)
    return out.astype(np.float32)


def apply_semantic_albedo_guard(
    sem_srgb: np.ndarray,
    mar_srgb: np.ndarray,
    *,
    dark_sem_thresh: float = 0.40,
    bright_drift_thresh: float = 0.11,
    desat_thresh: float = 0.06,
    warm_chroma_min: float = 0.075,
    max_blend: float = 0.88,
    target_gain: float = 0.82,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Universal, asset-agnostic 4-Mode Semantic Albedo Drift Guard (pure NumPy, sRGB [0, 1]).

    Compares Marso's multiview albedo against the Stage-2 semantic material-zone atlas
    (`coevo_basecolor_atlas.png`) and selectively corrects only severe projection drift:
      1. Recessed dark zones bleached/projected as pale stone (`sem_lum < dark_sem_thresh`
         and local Marso luminance jumped by `> bright_drift_thresh`).
      2. Medium-warm wood/timber surfaces bleached to pale grey-white on upward planes
         (`warm_chroma_min < sem_R - sem_B < 0.32` and local warmth dropped by `> desat_thresh`).
      3. Colored/warm mid-tone materials (e.g. FDE cerakote, terracotta, painted hulls) collapsed
         into dark charcoal/black (`sem_chr >= 0.08`, `sem_lum >= 0.36` with severe luminance
         drop AND chroma loss).
      4. Spurious chromatic hallucinations & projection bleed on neutral/achromatic surfaces
         (e.g. orange/rust/tan spots on matte black anodized metal, polymer, rubber, or steel):
         neutralizes spurious chroma while preserving achromatic metallic edge wear & micro-grain.

    Preserves Marso's high-frequency 4K surface grain & pores via additive luminance detail
    transfer while leaving well-matched surfaces untouched.
    """
    sem = np.asarray(sem_srgb, dtype=np.float32)
    mar = np.asarray(mar_srgb, dtype=np.float32)
    if sem.shape[:2] != mar.shape[:2]:
        # Nearest-neighbor upsample/resize in pure NumPy to keep semantic boundaries crisp
        th, tw = mar.shape[:2]
        sh, sw = sem.shape[:2]
        yi = np.clip((np.arange(th) * sh) // th, 0, sh - 1)
        xi = np.clip((np.arange(tw) * sw) // tw, 0, sw - 1)
        sem = sem[np.ix_(yi, xi)]

    sem_lum = 0.299 * sem[..., 0] + 0.587 * sem[..., 1] + 0.114 * sem[..., 2]
    mar_lum = 0.299 * mar[..., 0] + 0.587 * mar[..., 1] + 0.114 * mar[..., 2]
    sem_chr = sem.max(axis=-1) - sem.min(axis=-1)
    mar_chr = mar.max(axis=-1) - mar.min(axis=-1)
    valid_uv = sem_lum > 0.015

    # Resolution-invariant low-pass radius (~8px at 1024px, ~32px at 4096px)
    radius = max(4, int(round(mar.shape[1] / 128.0)))
    local_lum = _box_mean_2d(mar_lum, radius=radius)
    mar_hf = mar_lum - local_lum

    # Case 1: Recessed dark zone bleached/projected with pale surrounding material
    lum_jump = local_lum - sem_lum
    is_dark_zone = valid_uv & (sem_lum < dark_sem_thresh) & (sem_lum > 0.08)
    w_dark = np.clip((lum_jump - bright_drift_thresh) / 0.12, 0.0, 1.0) * is_dark_zone.astype(np.float32)

    # Case 2: Warm wood-like surface bleached to neutral pale grey/white
    sem_warm = sem[..., 0] - sem[..., 2]
    mar_warm_lf = _box_mean_2d(mar[..., 0] - mar[..., 2], radius=radius)
    chroma_drop = sem_warm - mar_warm_lf
    is_wood_like = (
        valid_uv
        & (sem_warm > warm_chroma_min)
        & (sem_warm < 0.32)
        & (sem_lum < 0.62)
        & (sem_lum > 0.25)
    )
    w_bleach = (
        np.clip((chroma_drop - desat_thresh) / 0.09, 0.0, 1.0)
        * np.clip((local_lum - 0.34) / 0.16, 0.0, 1.0)
        * is_wood_like.astype(np.float32)
    )

    # Case 3: Colored/warm mid-tone material collapsed into dark charcoal/grey
    mar_chr_lf = _box_mean_2d(mar_chr, radius=radius)
    is_colored_mid = valid_uv & (sem_chr >= 0.08) & (sem_lum >= 0.36) & (sem_lum <= 0.78)
    lum_drop = sem_lum - local_lum
    chr_loss = sem_chr - mar_chr_lf
    w_collapse = (
        np.clip((lum_drop - 0.12) / 0.12, 0.0, 1.0)
        * np.clip((chr_loss - 0.04) / 0.06, 0.0, 1.0)
        * is_colored_mid.astype(np.float32)
    )

    # Case 4: Spurious chromatic hallucination / projection bleed on neutral/achromatic surfaces
    # Preserves achromatic metallic edge wear (low chroma) while removing bright orange/rust/tan spots
    is_neutral = valid_uv & (sem_chr <= 0.06)
    w_chroma_bleed = (
        np.clip((mar_chr - sem_chr - 0.055) / 0.065, 0.0, 1.0)
        * is_neutral.astype(np.float32)
    )

    # First neutralize spurious chroma bleed on neutral surfaces (preserving luminance micro-detail!)
    if float(w_chroma_bleed.max()) > 0.01:
        sem_tint = sem / np.maximum(sem_lum[..., None], 0.08)
        # If the chromatic bleed also spiked brightness on a dark neutral surface, pull luminance back too
        bleed_lum = np.where(
            (sem_lum < dark_sem_thresh) & (mar_lum > sem_lum + 0.08),
            sem_lum * target_gain + mar_hf * 0.65,
            mar_lum,
        )
        neutral_rgb = np.clip(bleed_lum[..., None] * sem_tint, 0.0, 1.0)
        wc = np.clip(w_chroma_bleed, 0.0, 0.94)[..., None]
        mar_clean = np.clip(mar * (1.0 - wc) + neutral_rgb * wc, 0.0, 1.0)
    else:
        mar_clean = mar

    # Blend Cases 1, 2, 3 toward semantic target with additive 4K high-frequency detail transfer
    w_recolor = np.clip(np.maximum(np.maximum(w_dark, w_bleach), w_collapse), 0.0, max_blend)
    crevice_keep = np.clip((local_lum - 0.05) / 0.12, 0.30, 1.0)
    # Keep full strength for Case 3 collapse so collapsed FDE/painted parts restore evenly
    w_eff_scalar = np.maximum(np.maximum(w_dark, w_bleach) * crevice_keep, w_collapse * np.clip((local_lum - 0.02) / 0.06, 0.55, 1.0))
    w_eff = np.clip(w_eff_scalar, 0.0, max_blend)[..., None]

    base_target = sem * target_gain
    base_lum = np.maximum(
        0.05,
        0.299 * base_target[..., 0] + 0.587 * base_target[..., 1] + 0.114 * base_target[..., 2],
    )
    hf_scale = np.clip(base_lum / np.maximum(local_lum, 0.12), 0.55, 1.15)
    target_rgb = np.clip(base_target + (mar_hf * hf_scale)[..., None], 0.0, 1.0)

    out = np.clip(mar_clean * (1.0 - w_eff) + target_rgb * w_eff, 0.0, 1.0).astype(np.float32)
    any_mod = np.maximum(w_recolor, w_chroma_bleed) > 0.05
    stats = {
        "modified_pixel_pct": round(float(any_mod.mean() * 100.0), 2),
        "dark_recess_pct": round(float((w_dark > 0.05).mean() * 100.0), 2),
        "bleached_warm_pct": round(float((w_bleach > 0.05).mean() * 100.0), 2),
        "collapsed_color_pct": round(float((w_collapse > 0.05).mean() * 100.0), 2),
        "chroma_bleed_pct": round(float((w_chroma_bleed > 0.05).mean() * 100.0), 2),
        "mean_abs_delta": round(float(np.abs(out - mar).mean()), 5),
    }
    return out, stats


@dataclass
class HandoffReadiness:
    ready: bool
    score: float
    reasons: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def evaluate_handoff_readiness(
    audit: dict[str, Any],
    *,
    visual_passed: bool | None = None,
    min_objects: int = 12,
    min_tris: int = 6000,
    max_components: int = 1,
    max_severe_clips: int | None = None,
    max_self_intersections: int | None = None,
) -> HandoffReadiness:
    """Decide whether Co-Evolution geometry quality is high enough to switch to Marso 4K PBR."""
    objs = int(audit.get("objects", 0))
    wt = int(audit.get("watertight_objects", 0))
    tris = int(audit.get("tris", 0))
    comps = int(audit.get("connected_components", 99))
    clips = list(audit.get("severe_clips", []))
    self_ints = int(audit.get("self_intersections", 0))
    wt_ratio = (wt / objs) if objs > 0 else 0.0

    reasons: list[str] = []
    checks_passed = 0
    total_checks = (
        4
        + (1 if max_severe_clips is not None else 0)
        + (1 if max_self_intersections is not None else 0)
        + (1 if visual_passed is not None else 0)
    )

    if objs >= min_objects:
        checks_passed += 1
    else:
        reasons.append(f"object count {objs} < {min_objects}")

    if tris >= min_tris:
        checks_passed += 1
    else:
        reasons.append(f"triangle count {tris} < {min_tris}")

    if wt == objs and objs > 0:
        checks_passed += 1
    else:
        reasons.append(f"non-manifold meshes ({wt}/{objs} watertight)")

    if comps <= max_components:
        checks_passed += 1
    else:
        reasons.append(f"floating/disconnected islands (components={comps} > {max_components})")

    if max_severe_clips is not None:
        if len(clips) <= max_severe_clips:
            checks_passed += 1
        else:
            reasons.append(f"severe BVHTree clips ({len(clips)} > {max_severe_clips})")

    if max_self_intersections is not None:
        if self_ints <= max_self_intersections:
            checks_passed += 1
        else:
            reasons.append(f"self-intersections/coplanar overlaps ({self_ints} > {max_self_intersections})")

    if visual_passed is not None:
        if visual_passed:
            checks_passed += 1
        else:
            reasons.append("neutral-clay visual QA did not PASS")

    score = round(checks_passed / max(1, total_checks), 3)
    return HandoffReadiness(
        ready=(len(reasons) == 0),
        score=score,
        reasons=reasons,
        metrics={
            "objects": objs,
            "tris": tris,
            "watertight_ratio": round(wt_ratio, 4),
            "connected_components": comps,
            "severe_clips": len(clips),
            "self_intersections": self_ints,
            "visual_passed": visual_passed,
        },
    )


_BLENDER_HANDOFF_SCRIPT = r'''
import importlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import bpy
import bmesh
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree

cfg_path = Path(sys.argv[sys.argv.index("--") + 1])
cfg_in = json.loads(cfg_path.read_text())

coevo_dir = cfg_in.get("coevolution_dir")
if coevo_dir and str(coevo_dir) not in sys.path:
    sys.path.insert(0, str(coevo_dir))

from blender_worker import check_mesh_validity
from marso_handoff import apply_semantic_albedo_guard

try:
    import xatlas as _xatlas
except Exception:
    _xatlas = None

blend_in = Path(cfg_in["blend_path"]).resolve()
out_dir = Path(cfg_in["out_dir"]).resolve()
out_dir.mkdir(parents=True, exist_ok=True)
prompt = str(cfg_in["prompt"])
project_name = str(cfg_in["project_name"])
glass_kw = tuple(k.lower() for k in cfg_in.get("glass_keywords", []))
atlas_size = int(cfg_in.get("atlas_size", 2048))
uv_margin = float(cfg_in.get("uv_margin", 0.0025))
uv_angle_limit_deg = float(cfg_in.get("uv_angle_limit_deg", 66.0))
bake_margin_px = int(cfg_in.get("bake_margin_px", 16))
visibility_uv_budget = bool(cfg_in.get("visibility_uv_budget", True))
visibility_mode = str(cfg_in.get("visibility_mode", "auto") or "auto")
occluded_uv_scale = float(cfg_in.get("occluded_uv_scale", 0.06))
xatlas_padding_px = int(cfg_in.get("xatlas_padding_px", 0))
semantic_albedo_guard = bool(cfg_in.get("semantic_albedo_guard", True))
specular_mask_alpha = bool(cfg_in.get("specular_mask_alpha", True))
wire_specular_mask = bool(cfg_in.get("wire_specular_mask", True))
use_xatlas = bool(cfg_in.get("use_xatlas", True))
xatlas_python = str(cfg_in.get("xatlas_python", "") or "")
tile_size = int(cfg_in.get("tile_size", 448))
sheet_spp = int(cfg_in.get("sheet_samples", 24))
hero_size = int(cfg_in.get("hero_size", 1024))
hero_spp = int(cfg_in.get("hero_samples", 64))
dry_run = bool(cfg_in.get("dry_run", False))
result_json = Path(cfg_in["result_json"])


def _wait_job(cmds, mt, job_id: str, label: str, timeout_s: float = 1200.0) -> dict:
    final_snap = {}
    last_state = None
    t0 = time.perf_counter()

    def check() -> bool:
        nonlocal final_snap, last_state
        snap = cmds.execute("get_job", {"job_id": job_id})
        status = str(snap.get("status", "")).lower()
        stage = snap.get("stage") or snap.get("message") or ""
        prog = snap.get("progress")
        finalized = snap.get("finalized", True)
        key = (status, stage, prog, finalized)
        if key != last_state:
            dt = time.perf_counter() - t0
            print(f"  [Hybrid->Marso {label} +{dt:5.1f}s] status={status} stage={stage} prog={prog} fin={finalized}", flush=True)
            last_state = key
        if status in {"succeeded", "done", "completed", "failed", "error", "cancelled", "canceled"} and finalized:
            final_snap = snap
            return True
        return False

    if not mt.run_until(check, timeout_s=timeout_s):
        raise TimeoutError(f"Marso job {job_id} ({label}) timed out after {timeout_s}s")
    return final_snap


def _is_glass_object(obj) -> bool:
    nm = obj.name.lower()
    if any(k in nm for k in glass_kw):
        return True
    for mat in obj.data.materials:
        if mat and any(k in mat.name.lower() for k in glass_kw):
            return True
    return False


def _extract_uv_islands(bm, uv_layer):
    """Group BMesh faces into contiguous UV islands connected by shared UV edges."""
    bm.faces.ensure_lookup_table()
    n_faces = len(bm.faces)
    visited = [False] * n_faces
    islands = []
    for f in bm.faces:
        if visited[f.index]:
            continue
        island = []
        stack = [f]
        visited[f.index] = True
        while stack:
            cur = stack.pop()
            island.append(cur)
            for l in cur.loops:
                u0 = l[uv_layer].uv
                u1 = l.link_loop_next[uv_layer].uv
                for lf in l.edge.link_faces:
                    if visited[lf.index]:
                        continue
                    for ol in lf.loops:
                        if ol.edge == l.edge:
                            ou0 = ol[uv_layer].uv
                            ou1 = ol.link_loop_next[uv_layer].uv
                            if (
                                ((u0 - ou1).length_squared < 1e-10 and (u1 - ou0).length_squared < 1e-10)
                                or ((u0 - ou0).length_squared < 1e-10 and (u1 - ou1).length_squared < 1e-10)
                            ):
                                visited[lf.index] = True
                                stack.append(lf)
                                break
        islands.append(island)
    return islands


def _score_face_visibility(bm, mode: str = "auto"):
    """Universal multi-domain visibility scoring with automatic full-sphere vs ground-overhang detection.

    - `"auto"` classifies any asset geometrically from its flat bottom contact footprint:
      * If downward-facing flat faces (`n.z < -0.90`) within `max(0.004, 0.018 * ext_z)` of `z_min`
        cover `>= 22%` of the XY bounding footprint AND `max_dim >= 0.55m` -> `"ground_overhang"`
        (19-view rig with `-20 deg` overhang ring so vaulted arches, eaves & balconies get 100%
        texel density while flat ground-contact undersides are compressed).
      * Otherwise (weapons, drones, helmets, lanterns, handheld props) -> `"full_sphere"`
        (26-view spherical rig spanning `-88 deg` to `+88 deg` with zero ground masking so
        undersides retain 1.0x texel density).

    Returns `(face_vis, face_visible, effective_mode)`.
    """
    bm.normal_update()
    bm.faces.ensure_lookup_table()
    n_faces = len(bm.faces)
    if n_faces == 0 or len(bm.verts) == 0:
        return [], [], "full_sphere"

    coords = [v.co for v in bm.verts]
    mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    ext = mx - mn
    center = (mn + mx) * 0.5
    radius = max(0.05, ext.length * 0.5)
    z_min = mn.z
    cam_dist = radius * 3.0
    ray_eps = max(1e-5, radius * 2.5e-4)

    # Geometric flat-bottom footprint detector (scale-invariant, zero asset-specific hacks)
    xy_foot = max(1e-6, ext.x * ext.y)
    z_band = z_min + max(0.004, 0.018 * ext.z)
    bottom_flat_area = 0.0
    for f in bm.faces:
        if f.normal.z < -0.90 and f.calc_center_median().z <= z_band:
            bottom_flat_area += f.calc_area()
    bot_ratio = bottom_flat_area / xy_foot
    max_dim = max(ext.x, ext.y, ext.z)

    if mode == "auto":
        eff_mode = "ground_overhang" if (bot_ratio >= 0.22 and max_dim >= 0.55) else "full_sphere"
    elif mode in ("full_sphere", "ground_overhang"):
        eff_mode = mode
    else:
        eff_mode = "ground_overhang"

    cams = []
    if eff_mode == "full_sphere":
        # 26-view full-sphere rig: +45 (6), +14 (6), -14 (6), -45 (6), +88 (1), -88 (1)
        for ring_idx, elev_deg in enumerate((45.0, 14.0, -14.0, -45.0)):
            elev = math.radians(elev_deg)
            ce, se = math.cos(elev), math.sin(elev)
            phase = 30.0 * (ring_idx % 2)
            for k in range(6):
                az = math.radians(phase + k * 60.0)
                cams.append(center + Vector((ce * math.cos(az), ce * math.sin(az), se)) * cam_dist)
        cams.append(center + Vector((0.0, -0.04, 0.9992)).normalized() * cam_dist)
        cams.append(center + Vector((0.0, 0.04, -0.9992)).normalized() * cam_dist)
    else:
        # 19-view grounded + overhang rig: +42 (6), +12 (6), -20 (6), +88 (1)
        for ring_idx, elev_deg in enumerate((42.0, 12.0, -20.0)):
            elev = math.radians(elev_deg)
            ce, se = math.cos(elev), math.sin(elev)
            phase = 30.0 * (ring_idx % 2)
            for k in range(6):
                az = math.radians(phase + k * 60.0)
                cams.append(center + Vector((ce * math.cos(az), ce * math.sin(az), se)) * cam_dist)
        cams.append(center + Vector((0.0, -0.05, 0.9987)).normalized() * cam_dist)

    bvh = BVHTree.FromBMesh(bm)
    face_vis = [0.0] * n_faces
    face_visible = [False] * n_faces

    for f in bm.faces:
        n = f.normal
        c = f.calc_center_median()
        if n.length < 1e-8:
            continue
        # Only mask true flat ground-contact pads in ground_overhang mode (never elevated overhangs or 360 props)
        if eff_mode == "ground_overhang" and n.z < -0.90 and c.z <= z_band:
            continue
        origin = c + n * ray_eps
        score = 0.0
        seen = False
        for cp in cams:
            to_cam = cp - origin
            dist = to_cam.length
            if dist < 1e-6:
                continue
            dvec = to_cam / dist
            cos_t = n.dot(dvec)
            if cos_t <= 0.02:
                continue
            hit_loc, _, _, _ = bvh.ray_cast(origin, dvec, dist)
            if hit_loc is None:
                seen = True
                score += cos_t
        face_vis[f.index] = score
        face_visible[f.index] = seen

    return face_vis, face_visible, eff_mode


def _try_xatlas_unwrap(working, margin: float):
    """Overlap-free xatlas parameterization with pre-xatlas dual-split visibility packing.

    Uses the 10-domain Pareto-optimal configuration:
      - Auto-detected `full_sphere` vs `ground_overhang` visibility scoring
      - Pre-xatlas dual-split (`1.0` vs `occluded_uv_scale=0.04`)
      - Seam- & stretch-reducing ChartOptions (`max_cost=2.6`, `normal_deviation_weight=1.7`,
        `normal_seam_weight=4.5`, `straightness_weight=6.5`)
      - Adaptive 4K padding (`6px` <15k tris, `5px` 15k-40k tris, `4px` >40k tris)

    Returns `(used_xatlas, face_vis, face_visible, chart_count, packer_label, eff_vis_mode, used_pad_px)`.
    """
    if not use_xatlas:
        return False, None, None, 0, "", "auto", 0
    if _xatlas is None and not xatlas_python:
        return False, None, None, 0, "", "auto", 0
    try:
        bm = bmesh.new()
        bm.from_mesh(working.data)
        bmesh.ops.dissolve_degenerate(bm, dist=1e-5, edges=bm.edges[:])
        bmesh.ops.triangulate(bm, faces=bm.faces[:])
        bad_faces = [f for f in bm.faces if f.calc_area() < 1e-8 or f.normal.length < 0.5]
        if bad_faces:
            bmesh.ops.delete(bm, geom=bad_faces, context="FACES")
        loose_verts = [v for v in bm.verts if not v.link_faces]
        if loose_verts:
            bmesh.ops.delete(bm, geom=loose_verts, context="VERTS")
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
        bm.verts.index_update()
        bm.faces.index_update()
        bm.verts.ensure_lookup_table()
        bm.faces.ensure_lookup_table()
        verts = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float32)
        tris = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.uint32)
        if len(verts) == 0 or len(tris) == 0:
            bm.free()
            return False, None, None, 0, "", "auto", 0

        face_vis, face_visible, eff_vis_mode = _score_face_visibility(bm, mode=visibility_mode)
        vis_mask = np.array(
            [bool(face_visible[i]) and float(face_vis[i]) > 0.0 for i in range(len(tris))],
            dtype=bool,
        )
        do_dual_split = bool(visibility_uv_budget and vis_mask.any() and (~vis_mask).any())
        if xatlas_padding_px > 0:
            pad_px = max(4, min(32, int(xatlas_padding_px)))
        else:
            n_t = len(tris)
            pad_px = 6 if n_t < 15000 else (5 if n_t < 40000 else 4)

        def _pack_with_xatlas_module(xa_mod, v_arr, f_arr, v_mask, dual_split, occ_sc, pad):
            # Canonical scale normalization (radius -> 50.0) so xatlas C++ internal epsilon
            # never collapses micro-bevels or occluded triangles on sub-meter props to (0, 0) UVs.
            v_mn = v_arr.min(axis=0)
            v_mx = v_arr.max(axis=0)
            v_center = 0.5 * (v_mn + v_mx)
            v_rad = max(1e-4, float(np.linalg.norm(v_mx - v_mn) * 0.5))
            v_canon = ((v_arr - v_center) * (50.0 / v_rad)).astype(np.float32)

            atlas = xa_mod.Atlas()
            sub_face_ids = []
            if dual_split:
                groups = [(v_mask, 1.0), (~v_mask, float(occ_sc))]
            else:
                groups = [(np.ones(len(f_arr), dtype=bool), 1.0)]
            for mask, sc in groups:
                sf = f_arr[mask]
                if len(sf) == 0:
                    continue
                uniq, inv = np.unique(sf.reshape(-1), return_inverse=True)
                sv = (v_canon[uniq] * float(sc)).astype(np.float32)
                remapped = inv.reshape(-1, 3).astype(np.uint32)
                atlas.add_mesh(sv, remapped)
                sub_face_ids.append(np.nonzero(mask)[0].astype(np.int64))
            co = xa_mod.ChartOptions()
            co.max_cost = 2.6
            co.normal_deviation_weight = 1.7
            co.normal_seam_weight = 4.5
            co.straightness_weight = 6.5
            po = xa_mod.PackOptions()
            po.resolution = 4096
            po.padding = int(pad)
            po.bilinear = True
            po.rotate_charts = True
            po.rotate_charts_to_axis = True
            atlas.generate(chart_options=co, pack_options=po)

            out_uvs = np.zeros((len(f_arr), 3, 2), dtype=np.float32)
            atlas_dim = float(max(getattr(atlas, "width", 4096), getattr(atlas, "height", 4096), 4096))
            for mi, orig_ids in enumerate(sub_face_ids):
                _, sub_idx, sub_uv = atlas[mi]
                uv_f = sub_uv.astype(np.float32)
                if len(uv_f) > 0 and float(uv_f.max()) > 1.5:
                    uv_f = uv_f / atlas_dim
                out_uvs[orig_ids] = uv_f[sub_idx]
            return out_uvs, int(getattr(atlas, "chart_count", 0))

        if _xatlas is not None:
            tri_uvs, chart_count = _pack_with_xatlas_module(
                _xatlas, verts, tris, vis_mask, do_dual_split, occluded_uv_scale, pad_px
            )
        else:
            with tempfile.TemporaryDirectory(prefix="coevo_xatlas_") as xtd:
                npz_in = Path(xtd) / "in.npz"
                npz_out = Path(xtd) / "out.npz"
                np.savez(npz_in, verts=verts, faces=tris, vis_mask=vis_mask)
                helper = (
                    "import numpy as np, xatlas\n"
                    f"d = np.load({str(npz_in)!r})\n"
                    "v_arr, f_arr, v_mask = d['verts'], d['faces'], d['vis_mask']\n"
                    "v_mn, v_mx = v_arr.min(axis=0), v_arr.max(axis=0)\n"
                    "v_rad = max(1e-4, float(np.linalg.norm(v_mx - v_mn) * 0.5))\n"
                    "v_canon = ((v_arr - 0.5 * (v_mn + v_mx)) * (50.0 / v_rad)).astype(np.float32)\n"
                    f"dual_split = {do_dual_split!r}\n"
                    f"occ_sc = {float(occluded_uv_scale)!r}\n"
                    "a = xatlas.Atlas()\n"
                    "sub_face_ids = []\n"
                    "groups = [(v_mask, 1.0), (~v_mask, occ_sc)] if dual_split else [(np.ones(len(f_arr), dtype=bool), 1.0)]\n"
                    "for mask, sc in groups:\n"
                    "    sf = f_arr[mask]\n"
                    "    if len(sf) == 0: continue\n"
                    "    uniq, inv = np.unique(sf.reshape(-1), return_inverse=True)\n"
                    "    sv = (v_canon[uniq] * float(sc)).astype(np.float32)\n"
                    "    a.add_mesh(sv, inv.reshape(-1, 3).astype(np.uint32))\n"
                    "    sub_face_ids.append(np.nonzero(mask)[0].astype(np.int64))\n"
                    "co = xatlas.ChartOptions()\n"
                    "co.max_cost = 2.6\n"
                    "co.normal_deviation_weight = 1.7\n"
                    "co.normal_seam_weight = 4.5\n"
                    "co.straightness_weight = 6.5\n"
                    "po = xatlas.PackOptions()\n"
                    "po.resolution = 4096\n"
                    f"po.padding = {pad_px}\n"
                    "po.bilinear = True\n"
                    "po.rotate_charts = True\n"
                    "po.rotate_charts_to_axis = True\n"
                    "a.generate(chart_options=co, pack_options=po)\n"
                    "out_uvs = np.zeros((len(f_arr), 3, 2), dtype=np.float32)\n"
                    "dim = float(max(getattr(a, 'width', 4096), getattr(a, 'height', 4096), 4096))\n"
                    "for mi, orig_ids in enumerate(sub_face_ids):\n"
                    "    _, sub_idx, sub_uv = a[mi]\n"
                    "    uv_f = sub_uv.astype(np.float32)\n"
                    "    if len(uv_f) > 0 and float(uv_f.max()) > 1.5: uv_f = uv_f / dim\n"
                    "    out_uvs[orig_ids] = uv_f[sub_idx]\n"
                    f"np.savez({str(npz_out)!r}, tri_uvs=out_uvs, chart_count=np.array([int(getattr(a, 'chart_count', 0))], dtype=np.int32))\n"
                )
                proc = subprocess.run([xatlas_python, "-c", helper], capture_output=True, text=True, timeout=180)
                if proc.returncode != 0 or not npz_out.exists():
                    bm.free()
                    return False, None, None, 0, "", eff_vis_mode, pad_px
                res = np.load(npz_out)
                tri_uvs = res["tri_uvs"]
                chart_count = int(res["chart_count"][0])

        if len(tri_uvs) != len(tris):
            bm.free()
            return False, None, None, 0, "", eff_vis_mode, pad_px
        uv_layer = bm.loops.layers.uv.verify()
        for f_idx, f in enumerate(bm.faces):
            f_uvs = tri_uvs[f_idx]
            for l_i, loop in enumerate(f.loops):
                loop[uv_layer].uv = (float(f_uvs[l_i, 0]), float(f_uvs[l_i, 1]))
        bm.to_mesh(working.data)
        bm.free()
        working.data.validate(verbose=False)
        working.data.update()
        packer_lbl = "xatlas_dual_vis" if do_dual_split else "xatlas"
        return True, face_vis, face_visible, chart_count, packer_lbl, eff_vis_mode, pad_px
    except Exception:
        return False, None, None, 0, "", "auto", 0


def _pack_uv_islands_blender(margin: float) -> str:
    """Pack UV islands using Blender 5.3 convex packing with full UV selection & graceful fallbacks.

    Assumes total UV area has been pre-normalized to ~1.0 so `margin_method='ADD'`
    yields calibrated atlas-fraction padding without Blender 5.3's slow `FRACTION`
    iterative search overhead, and `shape_method='CONVEX'` prevents concave-cavity
    overlaps that trigger Marso's strict UV-overlap validator.
    """
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    packer = "blender_convex"
    add_margin = max(0.001, float(margin) * 1.4)
    try:
        bpy.ops.uv.pack_islands(
            shape_method="CONVEX",
            margin_method="ADD",
            rotate=True,
            rotate_method="CARDINAL",
            scale=True,
            margin=add_margin,
        )
    except Exception:
        try:
            bpy.ops.uv.pack_islands(
                shape_method="CONVEX",
                margin_method="SCALED",
                rotate=True,
                scale=True,
                margin=margin,
            )
            packer = "blender_convex_scaled"
        except Exception:
            bpy.ops.uv.pack_islands(margin=margin, rotate=True)
            packer = "blender_basic"
    bpy.ops.object.mode_set(mode="OBJECT")
    return packer


def _unwrap_and_budget_uvs(working) -> dict:
    """Contiguous island unwrap + GTR-Mesh pre-xatlas dual-split visibility packing (with Blender fallback)."""
    if not working.data.uv_layers:
        working.data.uv_layers.new(name="UVMap")

    bpy.ops.object.select_all(action="DESELECT")
    working.select_set(True)
    bpy.context.view_layer.objects.active = working

    used_xatlas, face_vis, face_visible, xatlas_charts, packer_name, eff_vis_mode, used_pad_px = _try_xatlas_unwrap(working, uv_margin)
    if used_xatlas:
        n_islands = xatlas_charts
    else:
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.smart_project(
            angle_limit=math.radians(uv_angle_limit_deg),
            island_margin=0.0,
            area_weight=0.0,
            correct_aspect=True,
            scale_to_bounds=False,
        )
        bpy.ops.uv.average_islands_scale()
        bpy.ops.object.mode_set(mode="OBJECT")

        bm = bmesh.new()
        bm.from_mesh(working.data)
        uv_layer = bm.loops.layers.uv.active
        face_vis, face_visible, eff_vis_mode = _score_face_visibility(bm, mode=visibility_mode)
        islands = _extract_uv_islands(bm, uv_layer)
        n_islands = len(islands)

        if visibility_uv_budget and len(islands) > 0:
            max_vis = max(face_vis) if face_vis else 1.0
            if max_vis < 1e-6:
                max_vis = 1.0
            for island in islands:
                isl_max_vis = max(face_vis[f.index] for f in island)
                isl_any_vis = any(face_visible[f.index] for f in island)
                if not isl_any_vis or isl_max_vis <= 0.0:
                    scale_f = max(0.05, min(0.20, occluded_uv_scale))
                else:
                    prom = min(1.0, isl_max_vis / max_vis)
                    scale_f = 0.65 + 0.35 * math.sqrt(prom)
                if abs(scale_f - 1.0) > 1e-4:
                    uv_sum = Vector((0.0, 0.0))
                    cnt = 0
                    for f in island:
                        for l in f.loops:
                            uv_sum += l[uv_layer].uv
                            cnt += 1
                    if cnt > 0:
                        cent = uv_sum / cnt
                        for f in island:
                            for l in f.loops:
                                l[uv_layer].uv = cent + (l[uv_layer].uv - cent) * scale_f

        tot_u_pre = 0.0
        for f in bm.faces:
            pts = [l[uv_layer].uv for l in f.loops]
            for i in range(1, len(pts) - 1):
                e1 = pts[i] - pts[0]
                e2 = pts[i + 1] - pts[0]
                tot_u_pre += abs(e1.x * e2.y - e1.y * e2.x) * 0.5
        if tot_u_pre > 1e-12:
            norm_s = 1.0 / math.sqrt(tot_u_pre)
            for f in bm.faces:
                for l in f.loops:
                    l[uv_layer].uv *= norm_s
        bm.to_mesh(working.data)
        working.data.update()
        bm.free()
        packer_name = _pack_uv_islands_blender(uv_margin)

    # Compute exact final UV coverage, underside preservation & effective 4K texel density metrics
    bm2 = bmesh.new()
    bm2.from_mesh(working.data)
    bm2.normal_update()
    bm2.faces.ensure_lookup_table()
    uv2 = bm2.loops.layers.uv.active
    tot_uv = 0.0
    vis_uv = 0.0
    under_uv = 0.0
    tot_3d = 0.0
    vis_3d = 0.0
    under_3d = 0.0
    vis_count = 0
    degenerate_uv_faces = 0
    for f in bm2.faces:
        a3 = f.calc_area()
        pts = [l[uv2].uv for l in f.loops]
        au = 0.0
        for i in range(1, len(pts) - 1):
            e1 = pts[i] - pts[0]
            e2 = pts[i + 1] - pts[0]
            au += abs(e1.x * e2.y - e1.y * e2.x) * 0.5
        if au <= 1e-12:
            degenerate_uv_faces += 1
        tot_uv += au
        tot_3d += a3
        if f.index < len(face_visible) and face_visible[f.index]:
            vis_uv += au
            vis_3d += a3
            vis_count += 1
            if f.normal.z < -0.25:
                under_uv += au
                under_3d += a3
    n_faces = len(bm2.faces)
    bm2.free()

    uv_coverage_pct = round(min(100.0, tot_uv * 100.0), 2)
    visible_uv_coverage_pct = round(min(100.0, vis_uv * 100.0), 2)
    visible_face_pct = round(100.0 * vis_3d / max(1e-9, tot_3d), 2) if tot_3d > 0 else 0.0
    occluded_face_pct = round(max(0.0, 100.0 - visible_face_pct), 2)
    target_res = 4096.0
    if vis_3d > 1e-9:
        effective_texel_density = round(math.sqrt((vis_uv * target_res * target_res) / vis_3d), 1)
    else:
        effective_texel_density = round(math.sqrt((tot_uv * target_res * target_res) / max(1e-9, tot_3d)), 1)
    if under_3d > 1e-9 and effective_texel_density > 1e-6:
        under_px_m = math.sqrt((under_uv * target_res * target_res) / under_3d)
        underside_texel_ratio = round(under_px_m / effective_texel_density, 3)
    else:
        underside_texel_ratio = 1.0
    mean_texel_density = round(math.sqrt((tot_uv * target_res * target_res) / max(1e-9, tot_3d)), 1)

    return {
        "uv_packer": packer_name,
        "visibility_mode": eff_vis_mode,
        "uv_islands": int(n_islands),
        "uv_margin": uv_margin,
        "xatlas_padding_px": int(used_pad_px if used_pad_px > 0 else xatlas_padding_px),
        "occluded_uv_scale": occluded_uv_scale,
        "uv_angle_limit_deg": uv_angle_limit_deg,
        "visibility_uv_budget": visibility_uv_budget,
        "uv_coverage_pct": uv_coverage_pct,
        "visible_uv_coverage_pct": visible_uv_coverage_pct,
        "visible_face_pct": visible_face_pct,
        "occluded_face_pct": occluded_face_pct,
        "visible_face_count_pct": round(100.0 * vis_count / max(1, n_faces), 2),
        "effective_texel_density_px_per_m": effective_texel_density,
        "underside_texel_ratio": underside_texel_ratio,
        "degenerate_uv_faces": int(degenerate_uv_faces),
        "mean_texel_density_px_per_m": mean_texel_density,
    }


def _bake_specular_mask(working, mask_path: Path) -> dict:
    """Bake GTR-Mesh Sec. 3.3 scalar gloss/reflectance spatial mask w(x) into RGBA alpha channel.

    Derives w(x) = clamp(0.50 * Metallic + 0.30 * Coat + 0.45 * (1 - Roughness)^1.4, 0, 1)
    directly from original Stage 2 Principled BSDF materials via Cycles EMIT baking with
    pixel dilation, and stores w(x) in both RGB and the Alpha channel of `coevo_specular_mask.png`.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 1
    scene.render.bake.margin = bake_margin_px
    try:
        scene.render.bake.margin_type = "EXTEND"
    except Exception:
        pass
    scene.render.bake.use_clear = True

    spec_img = bpy.data.images.new("CoEvo_Specular_Mask", width=atlas_size, height=atlas_size, alpha=True)
    try:
        spec_img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    spec_img.filepath_raw = str(mask_path)
    spec_img.file_format = "PNG"

    def _input_socket_or_value(nt, bsdf, name: str, default_val: float, created: list):
        if bsdf and name in bsdf.inputs:
            sock = bsdf.inputs[name]
            if sock.is_linked:
                return sock.links[0].from_socket
            val = float(sock.default_value)
        else:
            val = default_val
        vn = nt.nodes.new("ShaderNodeValue")
        vn.outputs[0].default_value = val
        created.append(vn)
        return vn.outputs[0]

    restore_records = []
    seen_mats = set()
    for mat in working.data.materials:
        if mat is None or mat.name in seen_mats:
            continue
        seen_mats.add(mat.name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL" and n.is_active_output), None)
        if out_n is None:
            out_n = next((n for n in nt.nodes if n.type == "OUTPUT_MATERIAL"), None)
        if out_n is None:
            out_n = nt.nodes.new("ShaderNodeOutputMaterial")

        orig_links = [lnk.from_socket for lnk in list(out_n.inputs["Surface"].links)]
        created_nodes = []

        s_met = _input_socket_or_value(nt, bsdf, "Metallic", 0.0, created_nodes)
        s_coat = _input_socket_or_value(nt, bsdf, "Coat Weight", 0.0, created_nodes)
        s_rgh = _input_socket_or_value(nt, bsdf, "Roughness", 0.65, created_nodes)

        # gloss = clamp(1.0 - Roughness, 0, 1)
        sub_n = nt.nodes.new("ShaderNodeMath")
        sub_n.operation = "SUBTRACT"
        sub_n.use_clamp = True
        sub_n.inputs[0].default_value = 1.0
        nt.links.new(s_rgh, sub_n.inputs[1])
        created_nodes.append(sub_n)

        # gloss_pow = gloss ** 1.4
        pow_n = nt.nodes.new("ShaderNodeMath")
        pow_n.operation = "POWER"
        pow_n.use_clamp = True
        nt.links.new(sub_n.outputs[0], pow_n.inputs[0])
        pow_n.inputs[1].default_value = 1.4
        created_nodes.append(pow_n)

        # term_gloss = 0.45 * gloss_pow
        mg_n = nt.nodes.new("ShaderNodeMath")
        mg_n.operation = "MULTIPLY"
        nt.links.new(pow_n.outputs[0], mg_n.inputs[0])
        mg_n.inputs[1].default_value = 0.45
        created_nodes.append(mg_n)

        # term_met = 0.50 * Metallic
        mm_n = nt.nodes.new("ShaderNodeMath")
        mm_n.operation = "MULTIPLY"
        nt.links.new(s_met, mm_n.inputs[0])
        mm_n.inputs[1].default_value = 0.50
        created_nodes.append(mm_n)

        # term_coat = 0.30 * Coat
        mc_n = nt.nodes.new("ShaderNodeMath")
        mc_n.operation = "MULTIPLY"
        nt.links.new(s_coat, mc_n.inputs[0])
        mc_n.inputs[1].default_value = 0.30
        created_nodes.append(mc_n)

        # sum1 = term_met + term_coat
        a1_n = nt.nodes.new("ShaderNodeMath")
        a1_n.operation = "ADD"
        nt.links.new(mm_n.outputs[0], a1_n.inputs[0])
        nt.links.new(mc_n.outputs[0], a1_n.inputs[1])
        created_nodes.append(a1_n)

        # w = clamp(sum1 + term_gloss, 0, 1)
        a2_n = nt.nodes.new("ShaderNodeMath")
        a2_n.operation = "ADD"
        a2_n.use_clamp = True
        nt.links.new(a1_n.outputs[0], a2_n.inputs[0])
        nt.links.new(mg_n.outputs[0], a2_n.inputs[1])
        created_nodes.append(a2_n)

        emit_n = nt.nodes.new("ShaderNodeEmission")
        emit_n.inputs["Strength"].default_value = 1.0
        nt.links.new(a2_n.outputs[0], emit_n.inputs["Color"])
        created_nodes.append(emit_n)

        for lnk in list(out_n.inputs["Surface"].links):
            nt.links.remove(lnk)
        nt.links.new(emit_n.outputs["Emission"], out_n.inputs["Surface"])

        tex_n = nt.nodes.new("ShaderNodeTexImage")
        tex_n.image = spec_img
        nt.nodes.active = tex_n
        created_nodes.append(tex_n)

        restore_records.append((nt, out_n, orig_links, created_nodes))

    bpy.ops.object.select_all(action="DESELECT")
    working.select_set(True)
    bpy.context.view_layer.objects.active = working
    bpy.ops.object.bake(type="EMIT")

    # Copy baked linear scalar w(x) from R into the Alpha channel so RGBA alpha holds w(x)
    buf = np.empty(len(spec_img.pixels), dtype=np.float32)
    spec_img.pixels.foreach_get(buf)
    rgba = buf.reshape(-1, 4)
    w_vals = np.clip(rgba[:, 0], 0.0, 1.0)
    rgba[:, 0] = w_vals
    rgba[:, 1] = w_vals
    rgba[:, 2] = w_vals
    rgba[:, 3] = w_vals
    spec_img.pixels.foreach_set(buf)

    prev_cm = scene.render.image_settings.color_mode
    scene.render.image_settings.color_mode = "RGBA"
    spec_img.save()
    scene.render.image_settings.color_mode = prev_cm

    # Restore original Stage 2 material graphs cleanly
    for nt, out_n, orig_links, created_nodes in restore_records:
        for lnk in list(out_n.inputs["Surface"].links):
            nt.links.remove(lnk)
        for from_sock in orig_links:
            nt.links.new(from_sock, out_n.inputs["Surface"])
        for n in created_nodes:
            try:
                nt.nodes.remove(n)
            except Exception:
                pass

    stats = {
        "min": round(float(w_vals.min()), 4),
        "max": round(float(w_vals.max()), 4),
        "mean": round(float(w_vals.mean()), 4),
        "p95": round(float(np.percentile(w_vals, 95)), 4),
    }
    bpy.data.images.remove(spec_img)
    return stats


def _wire_specular_mask_shader(mat, mask_path: Path) -> bool:
    """Wire `coevo_specular_mask.png` alpha w(x) into post-Marso Principled BSDF.

    Modulates `Specular IOR Level`, `Roughness`, and `Coat Weight` per texel so matte
    stone/brick/plaster stays crisp matte while brass/copper/iron keeps localized specular sheen.
    """
    if mat is None or not mat.use_nodes or not mask_path.exists():
        return False
    nt = mat.node_tree
    bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
    if bsdf is None:
        return False

    mask_img = bpy.data.images.load(str(mask_path), check_existing=True)
    try:
        mask_img.colorspace_settings.name = "Non-Color"
    except Exception:
        pass
    mask_n = nt.nodes.new("ShaderNodeTexImage")
    mask_n.name = "CoEvo_SpecularMask_Tex"
    mask_n.image = mask_img
    w_sock = mask_n.outputs["Alpha"]

    # 1. Specular IOR Level: map w in [0, 1] -> [0.12, 0.72]
    if "Specular IOR Level" in bsdf.inputs:
        mr_spec = nt.nodes.new("ShaderNodeMapRange")
        mr_spec.clamp = True
        mr_spec.inputs["From Min"].default_value = 0.0
        mr_spec.inputs["From Max"].default_value = 1.0
        mr_spec.inputs["To Min"].default_value = 0.12
        mr_spec.inputs["To Max"].default_value = 0.72
        nt.links.new(w_sock, mr_spec.inputs["Value"])
        nt.links.new(mr_spec.outputs["Result"], bsdf.inputs["Specular IOR Level"])

    # 2. Roughness: preserve Marso roughness where w >= 0.4, keep low-w matte zones >= 0.78
    if "Roughness" in bsdf.inputs:
        r_inp = bsdf.inputs["Roughness"]
        orig_r_sock = r_inp.links[0].from_socket if r_inp.is_linked else None
        orig_r_val = float(r_inp.default_value)

        matte_max = nt.nodes.new("ShaderNodeMath")
        matte_max.operation = "MAXIMUM"
        matte_max.inputs[1].default_value = 0.78
        if orig_r_sock is not None:
            nt.links.new(orig_r_sock, matte_max.inputs[0])
        else:
            matte_max.inputs[0].default_value = orig_r_val

        # blend factor = clamp(w * 2.5, 0, 1): 0 -> matte_max, 1 -> original Marso roughness
        mr_fac = nt.nodes.new("ShaderNodeMapRange")
        mr_fac.clamp = True
        mr_fac.inputs["From Min"].default_value = 0.0
        mr_fac.inputs["From Max"].default_value = 0.40
        mr_fac.inputs["To Min"].default_value = 0.0
        mr_fac.inputs["To Max"].default_value = 1.0
        nt.links.new(w_sock, mr_fac.inputs["Value"])

        mix_r = nt.nodes.new("ShaderNodeMix")
        mix_r.data_type = "FLOAT"
        mix_r.clamp_result = True
        nt.links.new(mr_fac.outputs["Result"], mix_r.inputs[0])
        nt.links.new(matte_max.outputs[0], mix_r.inputs[2])
        if orig_r_sock is not None:
            nt.links.new(orig_r_sock, mix_r.inputs[3])
        else:
            mix_r.inputs[3].default_value = orig_r_val
        nt.links.new(mix_r.outputs[0], r_inp)

    # 3. Coat Weight: localized sheen only for high-w glossy/metallic highlights (w in [0.65, 1.0] -> [0.0, 0.35])
    if "Coat Weight" in bsdf.inputs and not bsdf.inputs["Coat Weight"].is_linked:
        mr_coat = nt.nodes.new("ShaderNodeMapRange")
        mr_coat.clamp = True
        mr_coat.inputs["From Min"].default_value = 0.65
        mr_coat.inputs["From Max"].default_value = 1.0
        mr_coat.inputs["To Min"].default_value = 0.0
        mr_coat.inputs["To Max"].default_value = 0.35
        nt.links.new(w_sock, mr_coat.inputs["Value"])
        nt.links.new(mr_coat.outputs["Result"], bsdf.inputs["Coat Weight"])

    return True


def _render_studio(objs, out_sheet: Path, out_hero: Path) -> dict:
    t0 = time.perf_counter()
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    scene.render.use_persistent_data = True
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass
    scene.render.image_settings.file_format = "PNG"

    world = bpy.data.worlds.new("HybridStudioWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        if o.hide_render:
            continue
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
    center = (mn + mx) * 0.5
    radius = max(0.05, (mx - mn).length * 0.5)

    for o in list(scene.objects):
        if o.type in ("LIGHT", "CAMERA") or o.name == "__hybrid_shadow_ground":
            bpy.data.objects.remove(o, do_unlink=True)

    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=radius * 8.0, fill_type="NGON", location=(center.x, center.y, mn.z - max(0.001, radius * 0.004)))
    gnd = bpy.context.active_object
    gnd.name = "__hybrid_shadow_ground"
    gnd.is_shadow_catcher = True

    scale_e = (radius / 4.0) ** 2
    for lname, loc, energy, sz, col in [
        ("KeyLight_H", center + Vector((radius * 1.8, -radius * 2.2, radius * 2.0)), 1800 * scale_e, radius * 1.2, (1.0, 0.95, 0.88)),
        ("FillLight_H", center + Vector((-radius * 2.0, -radius * 1.4, radius * 1.0)), 650 * scale_e, radius * 1.6, (0.82, 0.90, 1.0)),
        ("RimLight_H", center + Vector((-radius * 1.0, radius * 2.4, radius * 1.8)), 1100 * scale_e, radius * 1.0, (0.95, 0.98, 1.0)),
    ]:
        ld = bpy.data.lights.new(lname, type="AREA")
        ld.energy = energy
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(lname, ld)
        scene.collection.objects.link(lo)
        lo.location = loc
        lo.rotation_euler = (center - loc).to_track_quat("-Z", "Y").to_euler()

    cam_d = bpy.data.cameras.new("Cam_H")
    cam_d.lens = 50.0
    cam_d.clip_start = max(0.001, radius * 0.01)
    cam_d.clip_end = max(100.0, radius * 50.0)
    cam_o = bpy.data.objects.new("Cam_H", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o

    dist = radius * 3.00

    def render_dir(vdir, fp: Path, size: int, spp: int):
        v = Vector(vdir).normalized()
        cam_o.location = center + v * dist
        cam_o.rotation_euler = (center - cam_o.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.resolution_x = size
        scene.render.resolution_y = size
        scene.cycles.samples = spp
        scene.render.filepath = str(fp)
        bpy.ops.render.render(write_still=True)

    views = [
        [0.62, -0.72, 0.34],
        [-0.62, -0.72, 0.34],
        [-0.62, 0.72, 0.36],
        [0.62, 0.72, 0.36],
    ]
    tile_paths = []
    for i, vd in enumerate(views):
        tp = out_sheet.parent / f"_htile_{i}.png"
        render_dir(vd, tp, tile_size, sheet_spp)
        tile_paths.append(tp)

    sheet_img = bpy.data.images.new("__hsheet", width=tile_size * 2, height=tile_size * 2, alpha=False)
    buf = [0.0] * (tile_size * 2 * tile_size * 2 * 4)
    placements = [(0, tile_size), (tile_size, tile_size), (0, 0), (tile_size, 0)]
    for tp, (ox, oy) in zip(tile_paths, placements):
        im = bpy.data.images.load(str(tp))
        px = list(im.pixels[:])
        for row in range(tile_size):
            s0 = row * tile_size * 4
            d0 = ((oy + row) * (tile_size * 2) + ox) * 4
            buf[d0:d0 + tile_size * 4] = px[s0:s0 + tile_size * 4]
        bpy.data.images.remove(im)
        tp.unlink(missing_ok=True)
    sheet_img.pixels[:] = buf
    sheet_img.filepath_raw = str(out_sheet)
    sheet_img.file_format = "PNG"
    sheet_img.save()
    bpy.data.images.remove(sheet_img)

    t_hero = time.perf_counter()
    cam_o.location = center + Vector((dist * 0.62, -dist * 0.72, dist * 0.36))
    cam_o.rotation_euler = (center - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = hero_size
    scene.render.resolution_y = hero_size
    scene.cycles.samples = hero_spp
    scene.render.filepath = str(out_hero)
    bpy.ops.render.render(write_still=True)
    return {
        "sheet_and_hero_sec": round(time.perf_counter() - t0, 3),
        "hero_sec": round(time.perf_counter() - t_hero, 3),
        "sheet_png": str(out_sheet),
        "hero_png": str(out_hero),
    }


def main():
    t_all = time.perf_counter()
    bpy.ops.wm.open_mainfile(filepath=str(blend_in))

    # Remove any non-geometry helpers
    for o in list(bpy.context.scene.objects):
        if o.type in ("LIGHT", "CAMERA"):
            bpy.data.objects.remove(o, do_unlink=True)

    # Convert curves/fonts to mesh cleanly
    for o in list(bpy.context.scene.objects):
        if o.type in ("CURVE", "FONT"):
            bpy.ops.object.select_all(action="DESELECT")
            o.select_set(True)
            bpy.context.view_layer.objects.active = o
            bpy.ops.object.convert(target="MESH")

    src_meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    opaque_src = []
    glass_src = []
    for o in src_meshes:
        if _is_glass_object(o):
            glass_src.append(o)
        else:
            opaque_src.append(o)

    # Move original evolved parts into preserved collections
    src_col = bpy.data.collections.new("CoEvo_Source_Opaque")
    glass_col = bpy.data.collections.new("Glass")
    work_col = bpy.data.collections.new("Marso_Working")
    bpy.context.scene.collection.children.link(src_col)
    bpy.context.scene.collection.children.link(glass_col)
    bpy.context.scene.collection.children.link(work_col)

    for o in opaque_src:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        src_col.objects.link(o)
    for o in glass_src:
        for c in list(o.users_collection):
            c.objects.unlink(o)
        glass_col.objects.link(o)

    t_prep = time.perf_counter()
    deps = bpy.context.evaluated_depsgraph_get()
    dups = []
    for o in opaque_src:
        ev = o.evaluated_get(deps)
        m_cp = bpy.data.meshes.new_from_object(ev)
        dup = bpy.data.objects.new(f"__w_{o.name}", m_cp)
        dup.matrix_world = o.matrix_world.copy()
        work_col.objects.link(dup)
        dups.append(dup)

    src_col.hide_viewport = True
    src_col.hide_render = True
    glass_col.hide_viewport = True
    glass_col.hide_render = True

    bpy.ops.object.select_all(action="DESELECT")
    for d in dups:
        d.select_set(True)
    bpy.context.view_layer.objects.active = dups[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(dups) > 1:
        bpy.ops.object.join()
    working = bpy.context.view_layer.objects.active
    working.name = "CoEvo_Working"

    # GTR-Mesh App. E deterministic pre-flight validity audit on joined working mesh
    bm_val = bmesh.new()
    bm_val.from_mesh(working.data)
    bmesh.ops.remove_doubles(bm_val, verts=bm_val.verts, dist=1e-4)
    preflight_validity = check_mesh_validity(bm_val)
    bm_val.free()

    # GTR-Mesh Sec. 3.7 / App. A.4 contiguous unwrap + visibility-weighted texel budgeting + packing
    uv_metrics = _unwrap_and_budget_uvs(working)

    # Bake 2K semantic base-color atlas from evolved Co-Evolution materials with pixel dilation
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 4
    scene.cycles.bake_type = "DIFFUSE"
    scene.render.bake.use_pass_direct = False
    scene.render.bake.use_pass_indirect = False
    scene.render.bake.use_pass_color = True
    scene.render.bake.margin = bake_margin_px
    try:
        scene.render.bake.margin_type = "EXTEND"
    except Exception:
        pass
    scene.render.bake.use_clear = True

    bake_img = bpy.data.images.new("CoEvo_BaseColor_Atlas", width=atlas_size, height=atlas_size, alpha=False)
    bake_path = out_dir / "coevo_basecolor_atlas.png"
    bake_img.filepath_raw = str(bake_path)
    bake_img.file_format = "PNG"

    fallback_mat = next((m for m in working.data.materials if m is not None), None)
    if fallback_mat is not None:
        for idx, mat in enumerate(list(working.data.materials)):
            if mat is None:
                working.data.materials[idx] = fallback_mat

    temp_nodes = []
    saved_metallics = []
    seen_bake_mats = set()
    for mat in working.data.materials:
        if mat is None or mat.name in seen_bake_mats:
            continue
        seen_bake_mats.add(mat.name)
        mat.use_nodes = True
        nt = mat.node_tree
        bsdf = nt.nodes.get("Principled BSDF")
        if bsdf and "Metallic" in bsdf.inputs:
            saved_metallics.append((bsdf, float(bsdf.inputs["Metallic"].default_value)))
            bsdf.inputs["Metallic"].default_value = 0.0
        tn = nt.nodes.new("ShaderNodeTexImage")
        tn.image = bake_img
        nt.nodes.active = tn
        temp_nodes.append((nt, tn))

    bpy.ops.object.select_all(action="DESELECT")
    working.select_set(True)
    bpy.context.view_layer.objects.active = working
    bpy.ops.object.bake(type="DIFFUSE")
    bake_img.save()
    for bsdf, mval in saved_metallics:
        bsdf.inputs["Metallic"].default_value = mval
    for nt, tn in temp_nodes:
        nt.nodes.remove(tn)

    # GTR-Mesh Sec. 3.3 spatial specular/gloss mask w(x) stored in alpha channel of coevo_specular_mask.png
    spec_mask_path = out_dir / "coevo_specular_mask.png"
    spec_mask_stats = None
    if specular_mask_alpha:
        spec_mask_stats = _bake_specular_mask(working, spec_mask_path)

    shared_mat = bpy.data.materials.new("CoEvo_Shared_Mat")
    shared_mat.use_nodes = True
    nt = shared_mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    tex_n = nt.nodes.new("ShaderNodeTexImage")
    tex_n.image = bpy.data.images.load(str(bake_path))
    nt.links.new(tex_n.outputs["Color"], bsdf.inputs["Base Color"])
    bsdf.inputs["Roughness"].default_value = 0.65

    working.data.materials.clear()
    working.data.materials.append(shared_mat)
    for p in working.data.polygons:
        p.material_index = 0

    prep_sec = round(time.perf_counter() - t_prep, 3)
    bpy.ops.wm.save_as_mainfile(filepath=str(out_dir / "hybrid_pre_marso.blend"))

    report = {
        "blend_in": str(blend_in),
        "opaque_parts_joined": len(opaque_src),
        "glass_parts_isolated": len(glass_src),
        "working_polys": len(working.data.polygons),
        "prep_and_uv_bake_sec": prep_sec,
        "atlas_png": str(bake_path),
        "bake_margin_px": bake_margin_px,
        "bake_margin_type": "EXTEND",
        "preflight_mesh_validity": preflight_validity,
        **uv_metrics,
        "specular_mask_alpha": specular_mask_alpha,
        "specular_mask_png": str(spec_mask_path) if specular_mask_alpha else None,
        "specular_mask_stats": spec_mask_stats,
        "specular_mask_wired": False,
        "dry_run": dry_run,
    }

    if dry_run:
        if specular_mask_alpha and wire_specular_mask:
            report["specular_mask_wired"] = _wire_specular_mask_shader(shared_mat, spec_mask_path)
        glass_col.hide_viewport = False
        glass_col.hide_render = False
        result_json.write_text(json.dumps(report, indent=2))
        print("HYBRID_HANDOFF_DRY_RUN_OK", flush=True)
        return

    marso_mod_name = next(
        (a.module for a in bpy.context.preferences.addons if "marso" in a.module.lower()),
        None,
    )
    if not marso_mod_name:
        raise RuntimeError("Marso Blender extension is not enabled in Blender preferences.")
    cmds = importlib.import_module(f"{marso_mod_name}.bridge.commands")
    mt = importlib.import_module(f"{marso_mod_name}.bridge.main_thread")
    ret_svc = importlib.import_module(f"{marso_mod_name}.services.retexture")
    mt.bind_main_thread()

    cfg = cmds.execute("get_configuration", {})
    chk = ret_svc.check_mesh(working, auto_uv=False)
    if chk.blocker:
        raise RuntimeError(f"Marso preflight blocker: {chk.blocker}")

    j_list = cmds.execute("list_studio_projects", {})
    _wait_job(cmds, mt, j_list["job_id"], "list_studio_projects", timeout_s=60.0)
    projects = (cmds.execute("save_to_state", {}).get("projects")) or []
    match = next((p for p in projects if p.get("name") == project_name), None)
    if match:
        cmds.execute("set_save_project", {"project_id": match["project_id"]})
    else:
        j_create = cmds.execute("create_studio_project", {"name": project_name})
        res_c = _wait_job(cmds, mt, j_create["job_id"], "create_studio_project", timeout_s=60.0)
        if res_c.get("status") != "succeeded":
            raise RuntimeError(f"create_studio_project failed: {res_c}")
    selected_proj = cmds.execute("save_to_state", {}).get("save_to")

    t_ret = time.perf_counter()
    j_ret = cmds.execute("retexture", {
        "object_name": working.name,
        "prompt": prompt,
        "enhance": "",
        "auto_uv": False,
        "reference_path": "",
        "scope": "target",
        "source": "upload",
        "mode": "edit",
        "workflow": "multiview",
        "result": "replace",
        "condition_image_path": "",
    })
    job_id = j_ret["job_id"]
    print(f"[Hybrid->Marso] retexture job_id={job_id}", flush=True)
    final_snap = _wait_job(cmds, mt, job_id, "retexture", timeout_s=1200.0)
    retex_sec = round(time.perf_counter() - t_ret, 3)
    status = str(final_snap.get("status", "")).lower()
    if status != "succeeded":
        raise RuntimeError(f"Marso retexture failed: {final_snap}")

    applied_maps = {}
    albedo_guard_stats = None
    mat0 = working.data.materials[0] if working.data.materials else None
    if mat0 and mat0.use_nodes:
        albedo_node = None
        albedo_dst = None
        for node in mat0.node_tree.nodes:
            if node.type == "TEX_IMAGE" and node.image is not None:
                img = node.image
                src_p = Path(bpy.path.abspath(img.filepath)) if img.filepath else None
                cs = img.colorspace_settings.name if hasattr(img, "colorspace_settings") else "?"
                if src_p and src_p.exists():
                    dst = out_dir / f"marso_{src_p.name}"
                    if dst.resolve() != src_p.resolve():
                        shutil.copy2(src_p, dst)
                    applied_maps[src_p.name] = {
                        "size": [img.size[0], img.size[1]],
                        "colorspace": cs,
                        "path": str(dst),
                    }
                    if "albedo" in src_p.name.lower() or "basecolor" in src_p.name.lower():
                        albedo_node = node
                        albedo_dst = dst

        if semantic_albedo_guard and albedo_node is not None and albedo_dst is not None and bake_path.exists():
            try:
                raw_copy = out_dir / "marso_albedo_raw.png"
                shutil.copy2(albedo_dst, raw_copy)
                sem_im = bpy.data.images.load(str(bake_path), check_existing=False)
                mar_im = bpy.data.images.load(str(raw_copy), check_existing=False)
                sw, sh = sem_im.size[0], sem_im.size[1]
                mw, mh = mar_im.size[0], mar_im.size[1]
                sem_px = np.empty(sw * sh * 4, dtype=np.float32)
                mar_px = np.empty(mw * mh * 4, dtype=np.float32)
                sem_im.pixels.foreach_get(sem_px)
                mar_im.pixels.foreach_get(mar_px)
                sem_rgb = sem_px.reshape((sh, sw, 4))[..., :3]
                mar_rgba = mar_px.reshape((mh, mw, 4))
                guarded_rgb, g_stats = apply_semantic_albedo_guard(sem_rgb, mar_rgba[..., :3])
                out_rgba = np.empty_like(mar_rgba)
                out_rgba[..., :3] = guarded_rgb
                out_rgba[..., 3] = mar_rgba[..., 3]
                mar_im.pixels.foreach_set(out_rgba.ravel())
                mar_im.filepath_raw = str(albedo_dst)
                mar_im.file_format = "PNG"
                mar_im.save()
                bpy.data.images.remove(sem_im)
                bpy.data.images.remove(mar_im)
                # Marso packs its downloaded textures into the .blend; calling .reload() on a
                # packed image silently ignores disk edits unless we replace/unpack it first!
                old_im = albedo_node.image
                old_cs = old_im.colorspace_settings.name if hasattr(old_im, "colorspace_settings") else "sRGB"
                guarded_im = bpy.data.images.load(str(albedo_dst), check_existing=False)
                guarded_im.name = "marso_albedo_guarded"
                try:
                    guarded_im.colorspace_settings.name = old_cs
                except Exception:
                    pass
                guarded_im.pack()
                albedo_node.image = guarded_im
                g_stats["raw_albedo_png"] = str(raw_copy)
                albedo_guard_stats = g_stats
            except Exception as exc:
                albedo_guard_stats = {"error": str(exc)}

        if specular_mask_alpha and wire_specular_mask:
            report["specular_mask_wired"] = _wire_specular_mask_shader(mat0, spec_mask_path)
    report["semantic_albedo_guard"] = semantic_albedo_guard
    report["semantic_albedo_guard_stats"] = albedo_guard_stats

    # Restore Glass collection with crisp reflective glazing
    glass_col.hide_viewport = False
    glass_col.hide_render = False
    for g in glass_src:
        g.modifiers.clear()
        for p in g.data.polygons:
            p.use_smooth = False
        if g.data.materials:
            gm = g.data.materials[0]
            gm.use_nodes = True
            bsdf = gm.node_tree.nodes.get("Principled BSDF")
            if bsdf:
                tw = bsdf.inputs["Transmission Weight"].default_value if "Transmission Weight" in bsdf.inputs else 0.0
                if tw > 0.2:
                    # Preserve clear transmissive architectural/lantern glazing (e.g. lighthouse Fresnel enclosure)
                    bsdf.inputs["Roughness"].default_value = 0.04
                    bsdf.inputs["IOR"].default_value = 1.50
                    if "Coat Weight" in bsdf.inputs:
                        bsdf.inputs["Coat Weight"].default_value = 0.75
                else:
                    bsdf.inputs["Base Color"].default_value = (0.015, 0.032, 0.048, 1.0)
                    bsdf.inputs["Roughness"].default_value = 0.05
                    bsdf.inputs["IOR"].default_value = 1.52
                    if "Coat Weight" in bsdf.inputs:
                        bsdf.inputs["Coat Weight"].default_value = 0.65

    final_blend = out_dir / "hybrid_final_marso.blend"
    final_glb = out_dir / "hybrid_final_marso.glb"
    bpy.ops.wm.save_as_mainfile(filepath=str(final_blend))

    bpy.ops.object.select_all(action="DESELECT")
    working.select_set(True)
    for g in glass_src:
        g.select_set(True)
    bpy.ops.export_scene.gltf(
        filepath=str(final_glb),
        export_format="GLB",
        use_selection=True,
        export_apply=True,
    )

    render_objs = [working] + glass_src
    r_stats = _render_studio(render_objs, out_dir / "hybrid_marso_final_2x2.png", out_dir / "hybrid_marso_hero.png")

    report.update({
        "marso_version": cfg.get("version"),
        "blender_version": cfg.get("blender_version"),
        "project": selected_proj,
        "retexture_job_id": job_id,
        "retexture_sec": retex_sec,
        "retexture_status": status,
        "applied_pbr_maps": applied_maps,
        "final_blend": str(final_blend),
        "final_glb": str(final_glb),
        "render_stats": r_stats,
        "total_handoff_sec": round(time.perf_counter() - t_all, 2),
    })
    result_json.write_text(json.dumps(report, indent=2, default=str))
    print("[Hybrid->Marso DONE]", flush=True)


if __name__ == "__main__":
    main()
'''


def handoff_blend_to_marso(
    blend_path: Path | str,
    out_dir: Path | str,
    *,
    prompt: str,
    project_name: str = "CoEvolution Hybrid — Marso PBR",
    blender_bin: Path | str | None = None,
    glass_keywords: tuple[str, ...] = DEFAULT_GLASS_KEYWORDS,
    atlas_size: int = 2048,
    uv_margin: float = 0.0025,
    uv_angle_limit_deg: float = 66.0,
    bake_margin_px: int = 16,
    visibility_uv_budget: bool = True,
    visibility_mode: str = "auto",
    occluded_uv_scale: float = 0.06,
    xatlas_padding_px: int = 0,
    semantic_albedo_guard: bool = True,
    specular_mask_alpha: bool = True,
    wire_specular_mask: bool = True,
    use_xatlas: bool = True,
    tile_size: int = 448,
    sheet_samples: int = 24,
    hero_size: int = 1024,
    hero_samples: int = 64,
    dry_run: bool = False,
    timeout_sec: float = 1500.0,
) -> dict[str, Any]:
    """Execute the Quality-Gated Co-Evolution -> Marso 4K I2M PBR handoff in headless Blender."""
    from blender_backend import find_blender_binary

    found_bin = find_blender_binary(blender_bin)
    if found_bin is None:
        raise FileNotFoundError("Blender binary not found for Marso handoff.")

    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)
    res_json = out_p / "marso_handoff_report.json"

    with tempfile.TemporaryDirectory(prefix="coevo_marso_handoff_") as td:
        td_p = Path(td)
        script_p = td_p / "run_handoff.py"
        cfg_p = td_p / "handoff_cfg.json"
        script_p.write_text(_BLENDER_HANDOFF_SCRIPT)
        cfg_p.write_text(json.dumps({
            "coevolution_dir": str(Path(__file__).resolve().parent),
            "blend_path": str(Path(blend_path).resolve()),
            "out_dir": str(out_p),
            "prompt": prompt,
            "project_name": project_name,
            "glass_keywords": list(glass_keywords),
            "atlas_size": int(atlas_size),
            "uv_margin": float(uv_margin),
            "uv_angle_limit_deg": float(uv_angle_limit_deg),
            "bake_margin_px": int(bake_margin_px),
            "visibility_uv_budget": bool(visibility_uv_budget),
            "visibility_mode": str(visibility_mode),
            "occluded_uv_scale": float(occluded_uv_scale),
            "xatlas_padding_px": int(xatlas_padding_px),
            "semantic_albedo_guard": bool(semantic_albedo_guard),
            "specular_mask_alpha": bool(specular_mask_alpha),
            "wire_specular_mask": bool(wire_specular_mask),
            "use_xatlas": bool(use_xatlas),
            "xatlas_python": str(sys.executable),
            "tile_size": int(tile_size),
            "sheet_samples": int(sheet_samples),
            "hero_size": int(hero_size),
            "hero_samples": int(hero_samples),
            "dry_run": bool(dry_run),
            "result_json": str(res_json),
        }))

        # NOTE: Do NOT pass --factory-startup so the user's enabled Marso extension & API key stay loaded!
        cmd = [str(found_bin), "--background", "--python-exit-code", "1", "--python", str(script_p), "--", str(cfg_p)]
        proc = subprocess.run(cmd, timeout=timeout_sec)
        if proc.returncode != 0:
            raise RuntimeError(f"Marso handoff failed with exit code {proc.returncode}")

    if not res_json.exists():
        raise RuntimeError(f"Marso handoff did not write report JSON at {res_json}")
    return json.loads(res_json.read_text())

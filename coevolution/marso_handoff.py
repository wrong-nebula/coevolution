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


def _masked_box_mean_2d(img: np.ndarray, mask: np.ndarray, radius: int) -> np.ndarray:
    """Exact O(H*W) mask-normalized 2D box mean via integral images (zero UV-gutter or cross-class bleed)."""
    w = mask.astype(np.float32)
    arr = img.astype(np.float32)
    num = _box_mean_2d(arr * w, radius=radius)
    den = _box_mean_2d(w, radius=radius)
    return np.where(den > 1e-5, num / np.maximum(den, 1e-5), arr).astype(np.float32)


def apply_semantic_albedo_guard(
    sem_srgb: np.ndarray,
    mar_srgb: np.ndarray,
    *,
    dark_sem_thresh: float = 0.45,
    bright_drift_thresh: float = 0.11,
    desat_thresh: float = 0.06,
    warm_chroma_min: float = 0.075,
    neutral_lum_drift_thresh: float = 0.22,
    max_blend: float = 0.88,
    target_gain: float = 0.84,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Universal, asset-agnostic 4-Mode Semantic Albedo Drift Guard (pure NumPy, sRGB [0, 1]).

    Compares Marso's multiview albedo against the Stage-2 semantic material-zone atlas
    (`coevo_basecolor_atlas.png`) and selectively corrects only severe projection drift:
      1. Recessed dark zones bleached/projected as pale stone/white (`sem_lum < dark_sem_thresh`
         and local Marso luminance jumped by `> bright_drift_thresh`).
      2. Medium-warm wood/timber surfaces bleached to pale grey-white on upward planes
         (`warm_chroma_min < sem_R - sem_B < 0.32` and local warmth dropped by `> desat_thresh`).
      3. Colored/saturated materials (e.g. FDE cerakote, terracotta, painted motorsport livery)
         with severe bidirectional chroma loss + luminance drift — whether collapsed into dark
         charcoal OR bleached/washed out to pale white/pink (`sem_chr >= 0.08`, `sem_lum >= 0.14`).
      4. Neutral/achromatic surface artifacts:
         - Spurious chromatic hallucinations & projection bleed (e.g. orange/rust/tan spots on
           matte black anodized metal, polymer, rubber, or steel), preserving achromatic edge wear.
         - Severe low-frequency luminance blotches (e.g. crushed-black projection oval on bright
           brushed aluminum or muddy grey smudge on clean white paint, `|local_lum - sem_lum| > 0.22`).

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
    # Mask-normalized so empty UV gutters and neighboring material classes never bleed into narrow islands
    radius = max(4, int(round(mar.shape[1] / 128.0)))
    local_lum = _masked_box_mean_2d(mar_lum, valid_uv, radius=radius)
    mar_hf = mar_lum - local_lum

    # Case 1: Recessed dark zone bleached/projected with pale surrounding material
    is_dark_zone = valid_uv & (sem_lum < dark_sem_thresh) & (sem_lum > 0.08)
    dark_lum_lf = _masked_box_mean_2d(mar_lum, is_dark_zone, radius=radius)
    lum_jump = dark_lum_lf - sem_lum
    w_dark = np.clip((lum_jump - bright_drift_thresh) / 0.12, 0.0, 1.0) * is_dark_zone.astype(np.float32)

    # Case 2: Warm wood-like surface bleached to neutral pale grey/white
    sem_warm = sem[..., 0] - sem[..., 2]
    is_wood_like = (
        valid_uv
        & (sem_warm > warm_chroma_min)
        & (sem_warm < 0.32)
        & (sem_lum < 0.62)
        & (sem_lum > 0.25)
    )
    mar_warm_lf = _masked_box_mean_2d(mar[..., 0] - mar[..., 2], is_wood_like, radius=radius)
    wood_lum_lf = _masked_box_mean_2d(mar_lum, is_wood_like, radius=radius)
    chroma_drop = sem_warm - mar_warm_lf
    w_bleach = (
        np.clip((chroma_drop - desat_thresh) / 0.09, 0.0, 1.0)
        * np.clip((wood_lum_lf - 0.34) / 0.16, 0.0, 1.0)
        * is_wood_like.astype(np.float32)
    )

    # Case 3: Colored/saturated material collapsed dark OR bleached/washed out to pale grey-white
    is_colored = valid_uv & (sem_chr >= 0.08) & (sem_lum >= 0.14) & (sem_lum <= 0.85)
    mar_chr_lf = _masked_box_mean_2d(mar_chr, is_colored, radius=radius)
    col_lum_lf = _masked_box_mean_2d(mar_lum, is_colored, radius=radius)
    lum_diff_abs = np.abs(sem_lum - col_lum_lf)
    chr_loss = sem_chr - mar_chr_lf
    w_collapse = (
        np.clip((lum_diff_abs - 0.12) / 0.12, 0.0, 1.0)
        * np.clip((chr_loss - 0.04) / 0.06, 0.0, 1.0)
        * is_colored.astype(np.float32)
    )

    # Case 4a: Spurious chromatic hallucination / projection bleed on neutral/achromatic surfaces
    # Preserves achromatic metallic edge wear (low chroma) while removing bright orange/rust/tan spots
    is_neutral = valid_uv & (sem_chr <= 0.06)
    w_chroma_bleed = (
        np.clip((mar_chr - sem_chr - 0.055) / 0.065, 0.0, 1.0)
        * is_neutral.astype(np.float32)
    )

    # Case 4b: Severe low-frequency luminance blotch on neutral surfaces (e.g. crushed-black
    # shadow oval baked onto bright aluminum, or dark charcoal pod projected bright white).
    # Use a wider darkening margin (0.38) on bright neutrals (sem_lum > 0.72) so gleaming
    # metallic silver rims/steel keep rich metallic contrast while true black blotches still heal.
    neu_lum_lf = _masked_box_mean_2d(mar_lum, is_neutral, radius=radius)
    bright_darken = (sem_lum > 0.72) & (neu_lum_lf < sem_lum)
    blotch_thresh = np.where(bright_darken, max(neutral_lum_drift_thresh, 0.38), neutral_lum_drift_thresh)
    neutral_lum_err = np.abs(neu_lum_lf - sem_lum)
    w_neutral_blotch = (
        np.clip((neutral_lum_err - blotch_thresh) / 0.16, 0.0, 1.0)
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

    # Blend Cases 1, 2, 3, 4b toward semantic target with additive 4K high-frequency detail transfer
    w_recolor = np.clip(
        np.maximum(np.maximum(w_dark, w_bleach), np.maximum(w_collapse, w_neutral_blotch)),
        0.0,
        max_blend,
    )
    crevice_keep = np.clip((local_lum - 0.05) / 0.12, 0.30, 1.0)
    # Keep strong recovery for Case 3 color drift & Case 4b severe blotches (even when crushed dark)
    w_strong = np.maximum(w_collapse, w_neutral_blotch) * np.clip((local_lum - 0.01) / 0.06, 0.72, 1.0)
    w_eff_scalar = np.maximum(np.maximum(w_dark, w_bleach) * crevice_keep, w_strong)
    w_eff = np.clip(w_eff_scalar, 0.0, max_blend)[..., None]

    # Use near-unity gain (0.94) on bright/saturated targets (>0.75 lum or >0.25 chroma) so crisp white paint,
    # brushed aluminum, and crimson livery stay vibrant while dark recesses stay rich (target_gain).
    eff_gain = np.where((sem_lum > 0.72) | (sem_chr > 0.22), 0.94, target_gain).astype(np.float32)
    base_target = sem * eff_gain[..., None]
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
        "neutral_blotch_pct": round(float((w_neutral_blotch > 0.05).mean() * 100.0), 2),
        "mean_abs_delta": round(float(np.abs(out - mar).mean()), 5),
    }
    return out, stats


def apply_semantic_pbr_guard(
    sem_metal: np.ndarray,
    sem_rough: np.ndarray,
    mar_metal: np.ndarray | None,
    mar_rough: np.ndarray | None,
    valid_mask: np.ndarray | None = None,
    *,
    dielectric_sem_max: float = 0.12,
    metal_sem_min: float = 0.72,
    matte_rough_min: float = 0.72,
    glossy_rough_max: float = 0.24,
    max_blend: float = 0.85,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    """Universal, asset-agnostic Semantic Metallic & Roughness Drift Guard (pure NumPy, Non-Color [0, 1]).

    Compares Marso's 4K metallic and roughness maps against Stage-2 semantic material-zone maps
    packed into `coevo_specular_mask.png` (R=Metallic, G=Roughness) and corrects only severe
    cross-class drift while preserving Marso's 4K high-frequency surface micro-detail:
      M1. Dielectric-to-Metal Bleed: neutralizes spurious high metallic (> 0.30) on dielectrics
          (rubber, polymer, wood, stone, painted bodywork with `sem_metal <= dielectric_sem_max`).
      M2. Metal-to-Dielectric Collapse: restores metallic response on bare/anodized metals
          (`sem_metal >= metal_sem_min`) when Marso collapses local metallic by > 0.28.
      R1. Matte Dielectric Gloss Drift: lifts roughness back toward `sem_rough` when matte
          dielectrics (`sem_metal <= dielectric_sem_max` and `sem_rough >= matte_rough_min`)
          drift glossy/wet (`sem_rough - mar_rough_lf > 0.22`).
      R2. Glossy/Polished Chalky Collapse: restores specular crispness on polished/chrome/gloss
          surfaces (`sem_rough <= glossy_rough_max`) when Marso drifts chalky matte by > 0.30.
    """
    def _resize_nn_2d(arr: np.ndarray, th: int, tw: int) -> np.ndarray:
        sh, sw = arr.shape[:2]
        if sh == th and sw == tw:
            return arr
        yi = np.clip((np.arange(th) * sh) // th, 0, sh - 1)
        xi = np.clip((np.arange(tw) * sw) // tw, 0, sw - 1)
        return arr[np.ix_(yi, xi)]

    ref_arr = mar_metal if mar_metal is not None else mar_rough
    if ref_arr is None:
        return None, None, {"skipped": True}

    th, tw = ref_arr.shape[:2]
    sm = _resize_nn_2d(np.asarray(sem_metal, dtype=np.float32), th, tw)
    sr = _resize_nn_2d(np.asarray(sem_rough, dtype=np.float32), th, tw)
    if valid_mask is None:
        valid = np.ones((th, tw), dtype=bool)
    else:
        valid = _resize_nn_2d(np.asarray(valid_mask, dtype=bool), th, tw)

    radius = max(4, int(round(tw / 128.0)))
    is_dielectric = valid & (sm <= dielectric_sem_max)
    is_metal = valid & (sm >= metal_sem_min)

    out_m = None
    metal_bleed_pct = 0.0
    metal_collapse_pct = 0.0
    mean_abs_m = 0.0
    if mar_metal is not None:
        mm = np.clip(np.asarray(mar_metal, dtype=np.float32), 0.0, 1.0)
        mm_lf_diel = _masked_box_mean_2d(mm, is_dielectric, radius=radius)
        mm_hf_diel = mm - mm_lf_diel
        mm_lf_met = _masked_box_mean_2d(mm, is_metal, radius=radius)
        mm_hf_met = mm - mm_lf_met

        # M1: Dielectric-to-metal bleed (catch both regional and spotty metallic spikes)
        bleed_excess = np.maximum(mm, mm_lf_diel) - sm
        w_m_bleed = np.clip((bleed_excess - 0.18) / 0.18, 0.0, 1.0) * is_dielectric.astype(np.float32)
        target_m_diel = np.clip(sm + mm_hf_diel * 0.25, 0.0, 1.0)

        # M2: Metal-to-dielectric collapse (class-masked so thin alloy spokes ignore neighboring rubber/gutters)
        collapse_drop = sm - mm_lf_met
        w_m_coll = np.clip((collapse_drop - 0.28) / 0.22, 0.0, 1.0) * is_metal.astype(np.float32)
        target_m_met = np.clip(sm * 0.94 + mm_hf_met * 0.65, 0.0, 1.0)

        wm1 = np.clip(w_m_bleed, 0.0, max_blend)
        wm2 = np.clip(w_m_coll, 0.0, max_blend)
        out_m = mm * (1.0 - wm1) + target_m_diel * wm1
        out_m = np.clip(out_m * (1.0 - wm2) + target_m_met * wm2, 0.0, 1.0).astype(np.float32)
        metal_bleed_pct = round(float((wm1 > 0.05).mean() * 100.0), 2)
        metal_collapse_pct = round(float((wm2 > 0.05).mean() * 100.0), 2)
        mean_abs_m = round(float(np.abs(out_m - mm).mean()), 5)

    out_r = None
    matte_gloss_pct = 0.0
    gloss_chalk_pct = 0.0
    mean_abs_r = 0.0
    if mar_rough is not None:
        mr = np.clip(np.asarray(mar_rough, dtype=np.float32), 0.0, 1.0)

        # R1: Matte dielectric drifted glossy/wet (class-masked against adjacent gloss/gutters)
        is_matte_diel = is_dielectric & (sr >= matte_rough_min)
        mr_lf_matte = _masked_box_mean_2d(mr, is_matte_diel, radius=radius)
        mr_hf_matte = mr - mr_lf_matte
        w_r_gloss = np.clip(((sr - mr_lf_matte) - 0.22) / 0.18, 0.0, 1.0) * is_matte_diel.astype(np.float32)
        target_r_matte = np.clip(sr * 0.96 + mr_hf_matte * 0.80, 0.0, 1.0)

        # R2: Glossy/polished surface collapsed chalky matte (class-masked)
        is_glossy = valid & (sr <= glossy_rough_max)
        mr_lf_gloss = _masked_box_mean_2d(mr, is_glossy, radius=radius)
        mr_hf_gloss = mr - mr_lf_gloss
        w_r_chalk = np.clip(((mr_lf_gloss - sr) - 0.30) / 0.22, 0.0, 1.0) * is_glossy.astype(np.float32)
        target_r_gloss = np.clip(sr * 1.12 + mr_hf_gloss * 0.70, 0.02, 1.0)

        wr1 = np.clip(w_r_gloss, 0.0, max_blend)
        wr2 = np.clip(w_r_chalk, 0.0, max_blend)
        out_r = mr * (1.0 - wr1) + target_r_matte * wr1
        out_r = np.clip(out_r * (1.0 - wr2) + target_r_gloss * wr2, 0.0, 1.0).astype(np.float32)
        matte_gloss_pct = round(float((wr1 > 0.05).mean() * 100.0), 2)
        gloss_chalk_pct = round(float((wr2 > 0.05).mean() * 100.0), 2)
        mean_abs_r = round(float(np.abs(out_r - mr).mean()), 5)

    stats = {
        "metal_bleed_pct": metal_bleed_pct,
        "metal_collapse_pct": metal_collapse_pct,
        "matte_gloss_drift_pct": matte_gloss_pct,
        "gloss_chalk_drift_pct": gloss_chalk_pct,
        "mean_abs_metal_delta": mean_abs_m,
        "mean_abs_rough_delta": mean_abs_r,
    }
    return out_m, out_r, stats


def evaluate_marso_material_drift(
    sem_srgb: np.ndarray,
    raw_srgb: np.ndarray,
    guarded_srgb: np.ndarray,
    *,
    sem_metal: np.ndarray | None = None,
    raw_metal: np.ndarray | None = None,
    guarded_metal: np.ndarray | None = None,
    sem_rough: np.ndarray | None = None,
    raw_rough: np.ndarray | None = None,
    guarded_rough: np.ndarray | None = None,
) -> dict[str, Any]:
    """Deterministic post-Marso material-drift QA verifier (pure NumPy, `$0`).

    Compares raw Marso 4K textures vs guarded textures against Stage-2 semantic atlases
    across valid UV texels and emits an automated pass/warn QA certificate (`marso_qa_report.json`).
    """
    def _nn_resize(arr: np.ndarray, th: int, tw: int) -> np.ndarray:
        sh, sw = arr.shape[:2]
        if sh == th and sw == tw:
            return arr
        yi = np.clip((np.arange(th) * sh) // th, 0, sh - 1)
        xi = np.clip((np.arange(tw) * sw) // tw, 0, sw - 1)
        return arr[np.ix_(yi, xi)]

    raw = np.clip(np.asarray(raw_srgb, dtype=np.float32), 0.0, 1.0)
    grd = np.clip(np.asarray(guarded_srgb, dtype=np.float32), 0.0, 1.0)
    th, tw = raw.shape[:2]
    sem = _nn_resize(np.clip(np.asarray(sem_srgb, dtype=np.float32), 0.0, 1.0), th, tw)

    sem_lum = 0.299 * sem[..., 0] + 0.587 * sem[..., 1] + 0.114 * sem[..., 2]
    sem_chr = sem.max(axis=-1) - sem.min(axis=-1)
    valid = sem_lum > 0.015
    n_valid = max(1, int(valid.sum()))
    radius = max(4, int(round(tw / 128.0)))

    def _albedo_metrics(img: np.ndarray) -> dict[str, float]:
        lum = 0.299 * img[..., 0] + 0.587 * img[..., 1] + 0.114 * img[..., 2]
        chr_ = img.max(axis=-1) - img.min(axis=-1)
        is_neu = valid & (sem_chr <= 0.06)
        is_col = valid & (sem_chr >= 0.08) & (sem_lum >= 0.14) & (sem_lum <= 0.85)
        col_lum_lf = _masked_box_mean_2d(lum, is_col, radius=radius)
        col_chr_lf = _masked_box_mean_2d(chr_, is_col, radius=radius)
        neu_lum_lf = _masked_box_mean_2d(lum, is_neu, radius=radius)
        chroma_bleed = is_neu & ((chr_ - sem_chr) > 0.10)
        color_drift = is_col & (np.abs(sem_lum - col_lum_lf) > 0.16) & ((sem_chr - col_chr_lf) > 0.07)
        bright_darken = (sem_lum > 0.72) & (neu_lum_lf < sem_lum)
        b_thr = np.where(bright_darken, 0.42, 0.28)
        neu_blotch = is_neu & (np.abs(neu_lum_lf - sem_lum) > b_thr)
        return {
            "lum_mae": round(float(np.abs(lum[valid] - sem_lum[valid]).mean()), 4),
            "chroma_bleed_pct": round(100.0 * float(chroma_bleed.sum()) / n_valid, 2),
            "color_drift_pct": round(100.0 * float(color_drift.sum()) / n_valid, 2),
            "neutral_blotch_pct": round(100.0 * float(neu_blotch.sum()) / n_valid, 2),
        }

    alb_raw = _albedo_metrics(raw)
    alb_grd = _albedo_metrics(grd)
    warnings: list[str] = []
    if alb_grd["chroma_bleed_pct"] > 3.5:
        warnings.append(f"residual neutral chroma bleed ({alb_grd['chroma_bleed_pct']}%)")
    if alb_grd["color_drift_pct"] > 5.0:
        warnings.append(f"residual colored material drift ({alb_grd['color_drift_pct']}%)")
    if alb_grd["neutral_blotch_pct"] > 6.0:
        warnings.append(f"residual neutral luminance blotch ({alb_grd['neutral_blotch_pct']}%)")

    pbr_report: dict[str, Any] = {}
    if sem_metal is not None and raw_metal is not None and guarded_metal is not None:
        sm = _nn_resize(np.asarray(sem_metal, dtype=np.float32), th, tw)
        rm = _nn_resize(np.asarray(raw_metal, dtype=np.float32), th, tw)
        gm = _nn_resize(np.asarray(guarded_metal, dtype=np.float32), th, tw)
        is_diel = valid & (sm <= 0.12)
        is_met = valid & (sm >= 0.72)
        raw_mb = round(100.0 * float((is_diel & ((rm - sm) > 0.28)).sum()) / n_valid, 2)
        grd_mb = round(100.0 * float((is_diel & ((gm - sm) > 0.28)).sum()) / n_valid, 2)
        raw_mc = round(100.0 * float((is_met & ((sm - _masked_box_mean_2d(rm, is_met, radius)) > 0.35)).sum()) / n_valid, 2)
        grd_mc = round(100.0 * float((is_met & ((sm - _masked_box_mean_2d(gm, is_met, radius)) > 0.35)).sum()) / n_valid, 2)
        pbr_report["metallic"] = {
            "raw_bleed_pct": raw_mb,
            "guarded_bleed_pct": grd_mb,
            "raw_collapse_pct": raw_mc,
            "guarded_collapse_pct": grd_mc,
        }
        if grd_mb > 3.5:
            warnings.append(f"residual dielectric-to-metal bleed ({grd_mb}%)")
        if grd_mc > 5.0:
            warnings.append(f"residual metal-to-dielectric collapse ({grd_mc}%)")

    if sem_rough is not None and raw_rough is not None and guarded_rough is not None:
        sr = _nn_resize(np.asarray(sem_rough, dtype=np.float32), th, tw)
        rr = _nn_resize(np.asarray(raw_rough, dtype=np.float32), th, tw)
        gr = _nn_resize(np.asarray(guarded_rough, dtype=np.float32), th, tw)
        is_matte = valid & (sr >= 0.72)
        if sem_metal is not None:
            is_matte = is_matte & (_nn_resize(np.asarray(sem_metal, dtype=np.float32), th, tw) <= 0.12)
        is_gloss = valid & (sr <= 0.24)
        raw_mg = round(100.0 * float((is_matte & ((sr - _masked_box_mean_2d(rr, is_matte, radius)) > 0.28)).sum()) / n_valid, 2)
        grd_mg = round(100.0 * float((is_matte & ((sr - _masked_box_mean_2d(gr, is_matte, radius)) > 0.28)).sum()) / n_valid, 2)
        raw_gc = round(100.0 * float((is_gloss & ((_masked_box_mean_2d(rr, is_gloss, radius) - sr) > 0.36)).sum()) / n_valid, 2)
        grd_gc = round(100.0 * float((is_gloss & ((_masked_box_mean_2d(gr, is_gloss, radius) - sr) > 0.36)).sum()) / n_valid, 2)
        pbr_report["roughness"] = {
            "raw_matte_gloss_pct": raw_mg,
            "guarded_matte_gloss_pct": grd_mg,
            "raw_gloss_chalk_pct": raw_gc,
            "guarded_gloss_chalk_pct": grd_gc,
        }
        if grd_mg > 6.0:
            warnings.append(f"residual matte-to-gloss drift ({grd_mg}%)")
        if grd_gc > 5.0:
            warnings.append(f"residual gloss-to-chalk drift ({grd_gc}%)")

    return {
        "passed": len(warnings) == 0,
        "warnings": warnings,
        "valid_uv_pct": round(100.0 * float(valid.mean()), 2),
        "albedo": {"raw": alb_raw, "guarded": alb_grd},
        "pbr": pbr_report,
    }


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
    max_poke_throughs: int | None = None,
    allow_open_shell: bool = False,
) -> HandoffReadiness:
    """Decide whether Co-Evolution geometry quality is high enough to switch to Marso 4K PBR."""
    objs = int(audit.get("objects", 0))
    wt = int(audit.get("watertight_objects", 0))
    clean_shells = int(audit.get("clean_shell_objects", wt))
    t_junctions = int(audit.get("t_junction_edges", 0))
    tris = int(audit.get("tris", 0))
    comps = int(audit.get("connected_components", 99))
    clips = list(audit.get("severe_clips", []))
    self_ints = int(audit.get("self_intersections", 0))
    poke_throughs = list(audit.get("severe_poke_throughs", []))
    wt_ratio = (wt / objs) if objs > 0 else 0.0

    reasons: list[str] = []
    checks_passed = 0
    total_checks = (
        4
        + (1 if max_severe_clips is not None else 0)
        + (1 if max_self_intersections is not None else 0)
        + (1 if max_poke_throughs is not None else 0)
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

    if allow_open_shell:
        if objs > 0 and t_junctions == 0 and clean_shells == objs:
            checks_passed += 1
        else:
            reasons.append(f"non-manifold T-junctions ({t_junctions} edges, {clean_shells}/{objs} clean shells)")
    elif wt == objs and objs > 0:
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

    if max_poke_throughs is not None:
        if len(poke_throughs) <= max_poke_throughs:
            checks_passed += 1
        else:
            pairs_str = ", ".join(f"{p.get('part_a')}<->{p.get('part_b')}" for p in poke_throughs[:4])
            reasons.append(f"cross-material poke-throughs ({len(poke_throughs)} > {max_poke_throughs}: {pairs_str})")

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
            "severe_poke_throughs": len(poke_throughs),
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
from marso_handoff import apply_semantic_albedo_guard, apply_semantic_pbr_guard, evaluate_marso_material_drift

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
cull_interior_faces = bool(cfg_in.get("cull_interior_faces", True))
occluded_uv_scale = float(cfg_in.get("occluded_uv_scale", 0.06))
xatlas_padding_px = int(cfg_in.get("xatlas_padding_px", 0))
semantic_albedo_guard = bool(cfg_in.get("semantic_albedo_guard", True))
semantic_pbr_guard = bool(cfg_in.get("semantic_pbr_guard", True))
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


def _cull_strictly_interior_faces(bm, face_vis, face_visible, eff_vis_mode: str):
    """Safely delete strictly buried interior faces enclosed inside overlapping watertight solids.

    Guarantees ZERO exterior holes and ZERO crevice damage via three simultaneous conditions:
      1. `not face_visible[f]` (unseen from every exterior camera in the 19/26-view rig).
      2. 9-ray outward-hemisphere backface-enclosure test: 0 rays escape to infinity AND >= 6/9
         rays hit the inner backface of an enclosing solid (`ray_dir.dot(hit_normal) > 0.05`).
         Air cavities (wheel wells, slots, rooms) hit opposing front-faces (`dot < 0`) and survive.
      3. 1-ring topological safety halo: never delete a face sharing any vertex with a visible face,
         and never delete flat ground-contact pads in `ground_overhang` mode.

    Returns `(face_vis_out, face_visible_out, culled_count, culled_area_pct)`.
    """
    bm.normal_update()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    if len(bm.faces) == 0 or len(bm.verts) == 0:
        return face_vis, face_visible, 0, 0.0

    coords = [v.co for v in bm.verts]
    mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    ext = mx - mn
    radius = max(0.05, ext.length * 0.5)
    ray_eps = max(1e-5, radius * 2.5e-4)
    z_band = mn.z + max(0.004, 0.018 * ext.z)

    bvh = BVHTree.FromBMesh(bm)
    buried = [False] * len(bm.faces)
    for f in bm.faces:
        if face_visible[f.index]:
            continue
        n = f.normal
        if n.length < 1e-8:
            continue
        c = f.calc_center_median()
        if eff_vis_mode == "ground_overhang" and n.z < -0.90 and c.z <= z_band:
            continue
        up = Vector((0.0, 0.0, 1.0)) if abs(n.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        t1 = n.cross(up).normalized()
        t2 = n.cross(t1).normalized()
        dirs = (
            n,
            (0.60 * n + 0.80 * t1).normalized(),
            (0.60 * n - 0.80 * t1).normalized(),
            (0.60 * n + 0.80 * t2).normalized(),
            (0.60 * n - 0.80 * t2).normalized(),
            (0.25 * n + 0.68 * t1 + 0.68 * t2).normalized(),
            (0.25 * n + 0.68 * t1 - 0.68 * t2).normalized(),
            (0.25 * n - 0.68 * t1 + 0.68 * t2).normalized(),
            (0.25 * n - 0.68 * t1 - 0.68 * t2).normalized(),
        )
        origin = c + n * ray_eps
        escaped = 0
        bf_hits = 0
        for d in dirs:
            hl, hn, _, _ = bvh.ray_cast(origin, d, radius * 4.0)
            if hl is None:
                escaped += 1
                break
            if hn is not None and d.dot(hn) > 0.05:
                bf_hits += 1
        if escaped == 0 and bf_hits >= 6:
            buried[f.index] = True

    tot_area = sum(f.calc_area() for f in bm.faces)
    to_delete = []
    del_set = set()
    culled_area = 0.0
    for f in bm.faces:
        if not buried[f.index]:
            continue
        if any(face_visible[nf.index] for v in f.verts for nf in v.link_faces):
            continue
        to_delete.append(f)
        del_set.add(f.index)
        culled_area += f.calc_area()

    if not to_delete:
        return face_vis, face_visible, 0, 0.0

    keep_vis = [face_vis[i] for i in range(len(bm.faces)) if i not in del_set]
    keep_visible = [face_visible[i] for i in range(len(bm.faces)) if i not in del_set]
    bmesh.ops.delete(bm, geom=to_delete, context="FACES")
    loose_v = [v for v in bm.verts if not v.link_faces]
    if loose_v:
        bmesh.ops.delete(bm, geom=loose_v, context="VERTS")
    bm.verts.index_update()
    bm.faces.index_update()
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()
    culled_pct = round(100.0 * culled_area / max(1e-9, tot_area), 2)
    return keep_vis, keep_visible, len(to_delete), culled_pct


def _try_xatlas_unwrap(working, margin: float):
    """Overlap-free xatlas parameterization with pre-xatlas dual-split visibility packing.

    Uses the 10-domain Pareto-optimal configuration:
      - Auto-detected `full_sphere` vs `ground_overhang` visibility scoring
      - Pre-xatlas dual-split (`1.0` vs `occluded_uv_scale=0.04`)
      - Seam- & stretch-reducing ChartOptions (`max_cost=2.6`, `normal_deviation_weight=1.7`,
        `normal_seam_weight=4.5`, `straightness_weight=6.5`)
      - Adaptive 4K padding (`6px` <15k tris, `5px` 15k-40k tris, `4px` >40k tris)

    Returns `(used_xatlas, face_vis, face_visible, chart_count, packer_label, eff_vis_mode, used_pad_px, culled_faces, culled_area_pct)`.
    """
    if not use_xatlas:
        return False, None, None, 0, "", "auto", 0, 0, 0.0
    if _xatlas is None and not xatlas_python:
        return False, None, None, 0, "", "auto", 0, 0, 0.0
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
        if len(bm.verts) == 0 or len(bm.faces) == 0:
            bm.free()
            return False, None, None, 0, "", "auto", 0, 0, 0.0

        face_vis, face_visible, eff_vis_mode = _score_face_visibility(bm, mode=visibility_mode)
        culled_faces = 0
        culled_area_pct = 0.0
        if cull_interior_faces and visibility_uv_budget:
            face_vis, face_visible, culled_faces, culled_area_pct = _cull_strictly_interior_faces(
                bm, face_vis, face_visible, eff_vis_mode
            )

        verts = np.array([[v.co.x, v.co.y, v.co.z] for v in bm.verts], dtype=np.float32)
        tris = np.array([[v.index for v in f.verts] for f in bm.faces], dtype=np.uint32)
        if len(verts) == 0 or len(tris) == 0:
            bm.free()
            return False, None, None, 0, "", "auto", 0, 0, 0.0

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
                    return False, None, None, 0, "", eff_vis_mode, pad_px, culled_faces, culled_area_pct
                res = np.load(npz_out)
                tri_uvs = res["tri_uvs"]
                chart_count = int(res["chart_count"][0])

        if len(tri_uvs) != len(tris):
            bm.free()
            return False, None, None, 0, "", eff_vis_mode, pad_px, culled_faces, culled_area_pct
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
        return True, face_vis, face_visible, chart_count, packer_lbl, eff_vis_mode, pad_px, culled_faces, culled_area_pct
    except Exception:
        return False, None, None, 0, "", "auto", 0, 0, 0.0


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

    used_xatlas, face_vis, face_visible, xatlas_charts, packer_name, eff_vis_mode, used_pad_px, culled_faces, culled_area_pct = _try_xatlas_unwrap(working, uv_margin)
    if used_xatlas:
        n_islands = xatlas_charts
    else:
        if cull_interior_faces and visibility_uv_budget:
            bm_c = bmesh.new()
            bm_c.from_mesh(working.data)
            bmesh.ops.triangulate(bm_c, faces=bm_c.faces[:])
            fv_c, fvis_c, em_c = _score_face_visibility(bm_c, mode=visibility_mode)
            _, _, culled_faces, culled_area_pct = _cull_strictly_interior_faces(bm_c, fv_c, fvis_c, em_c)
            if culled_faces > 0:
                bm_c.to_mesh(working.data)
                working.data.update()
            bm_c.free()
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
        "cull_interior_faces": cull_interior_faces,
        "culled_interior_faces": int(culled_faces),
        "culled_interior_area_pct": float(culled_area_pct),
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
    """Bake Stage-2 semantic PBR channels `(R=Metallic, G=Roughness, B=Coat)` + GTR-Mesh Sec. 3.3
    scalar gloss/reflectance spatial mask `w(x)` into the RGBA Alpha channel of `coevo_specular_mask.png`.

    Derives `w(x) = clamp(0.50 * Metallic + 0.30 * Coat + 0.45 * (1 - Roughness)^1.4, 0, 1)`
    in NumPy right after baking `(Metallic, Roughness, Coat)` via a single Cycles EMIT pass
    with `EXTEND` pixel dilation, keeping Alpha 100% compatible with `_wire_specular_mask_shader`
    while providing exact per-texel Stage-2 Metallic & Roughness targets for `apply_semantic_pbr_guard`.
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

        comb_n = nt.nodes.new("ShaderNodeCombineColor")
        comb_n.mode = "RGB"
        nt.links.new(s_met, comb_n.inputs["Red"])
        nt.links.new(s_rgh, comb_n.inputs["Green"])
        nt.links.new(s_coat, comb_n.inputs["Blue"])
        created_nodes.append(comb_n)

        emit_n = nt.nodes.new("ShaderNodeEmission")
        emit_n.inputs["Strength"].default_value = 1.0
        nt.links.new(comb_n.outputs["Color"], emit_n.inputs["Color"])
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

    # Pack R=Metallic, G=Roughness, B=Coat, and compute Alpha=w(x) in NumPy
    buf = np.empty(len(spec_img.pixels), dtype=np.float32)
    spec_img.pixels.foreach_get(buf)
    rgba = buf.reshape(-1, 4)
    m_vals = np.clip(rgba[:, 0], 0.0, 1.0)
    r_vals = np.clip(rgba[:, 1], 0.0, 1.0)
    c_vals = np.clip(rgba[:, 2], 0.0, 1.0)
    w_vals = np.clip(0.50 * m_vals + 0.30 * c_vals + 0.45 * np.power(np.clip(1.0 - r_vals, 0.0, 1.0), 1.4), 0.0, 1.0)
    # Prevent alpha==0 from discarding R/G/B semantic channels on ultra-matte (roughness==1.0) texels
    a_vals = np.where((m_vals + r_vals + c_vals) > 0.001, np.maximum(w_vals, 0.004), 0.0)
    rgba[:, 0] = m_vals
    rgba[:, 1] = r_vals
    rgba[:, 2] = c_vals
    rgba[:, 3] = a_vals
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
        "sem_metallic_mean": round(float(m_vals.mean()), 4),
        "sem_roughness_mean": round(float(r_vals.mean()), 4),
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


def _render_studio(objs, out_sheet: Path, out_hero: Path, eff_vis_mode: str = "ground_overhang") -> dict:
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
    lights_spec = [
        ("KeyLight_H", center + Vector((radius * 1.8, -radius * 2.2, radius * 2.0)), 1800 * scale_e, radius * 1.2, (1.0, 0.95, 0.88)),
        ("FillLight_H", center + Vector((-radius * 2.0, -radius * 1.4, radius * 1.0)), 650 * scale_e, radius * 1.6, (0.82, 0.90, 1.0)),
        ("RimLight_H", center + Vector((-radius * 1.0, radius * 2.4, radius * 1.8)), 1100 * scale_e, radius * 1.0, (0.95, 0.98, 1.0)),
        ("TopSoftbox_H", center + Vector((radius * 0.7, radius * 2.1, radius * 2.1)), 700 * scale_e, radius * 2.2, (0.96, 0.98, 1.0)),
    ]
    if eff_vis_mode == "full_sphere":
        lights_spec.append(
            ("UnderBounce_H", center + Vector((radius * 0.4, -radius * 1.2, -radius * 2.0)), 650 * scale_e, radius * 2.0, (0.90, 0.93, 1.0))
        )
    for lname, loc, energy, sz, col in lights_spec:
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

    if eff_vis_mode == "full_sphere":
        views = [
            [0.58, -0.76, 0.30],
            [-0.58, -0.76, 0.30],
            [-0.58, 0.76, 0.32],
            [0.35, -0.78, -0.45],
        ]
    else:
        views = [
            [0.62, -0.72, 0.34],
            [-0.62, -0.72, 0.34],
            [-0.62, 0.72, 0.36],
            [0.62, 0.72, 0.22],
        ]
    tile_paths = []
    for i, vd in enumerate(views):
        gnd.hide_render = (eff_vis_mode == "full_sphere" and i == 3)
        tp = out_sheet.parent / f"_htile_{i}.png"
        render_dir(vd, tp, tile_size, sheet_spp)
        tile_paths.append(tp)
    gnd.hide_render = False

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
    pbr_guard_stats = None
    mat0 = working.data.materials[0] if working.data.materials else None
    if mat0 and mat0.use_nodes:
        albedo_node = None
        albedo_dst = None
        metallic_node = None
        metallic_dst = None
        roughness_node = None
        roughness_dst = None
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
                    nm_l = src_p.name.lower()
                    if "albedo" in nm_l or "basecolor" in nm_l:
                        albedo_node = node
                        albedo_dst = dst
                    elif "metallic" in nm_l or "metalness" in nm_l:
                        metallic_node = node
                        metallic_dst = dst
                    elif "roughness" in nm_l:
                        roughness_node = node
                        roughness_dst = dst

        def _swap_packed_image(tex_node, img_path: Path, new_name: str, default_cs: str):
            old_im = tex_node.image
            old_cs = old_im.colorspace_settings.name if hasattr(old_im, "colorspace_settings") else default_cs
            guarded_im = bpy.data.images.load(str(img_path), check_existing=False)
            guarded_im.name = new_name
            try:
                guarded_im.colorspace_settings.name = old_cs
            except Exception:
                pass
            guarded_im.pack()
            tex_node.image = guarded_im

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
                _swap_packed_image(albedo_node, albedo_dst, "marso_albedo_guarded", "sRGB")
                g_stats["raw_albedo_png"] = str(raw_copy)
                albedo_guard_stats = g_stats
            except Exception as exc:
                albedo_guard_stats = {"error": str(exc)}

        if (
            semantic_pbr_guard
            and specular_mask_alpha
            and spec_mask_path.exists()
            and (metallic_node is not None or roughness_node is not None)
        ):
            try:
                sp_im = bpy.data.images.load(str(spec_mask_path), check_existing=False)
                try:
                    sp_im.colorspace_settings.name = "Non-Color"
                    sp_im.alpha_mode = "NONE"
                except Exception:
                    pass
                spw, sph = sp_im.size[0], sp_im.size[1]
                sp_px = np.empty(spw * sph * 4, dtype=np.float32)
                sp_im.pixels.foreach_get(sp_px)
                sp_rgba = sp_px.reshape((sph, spw, 4))
                sem_m = sp_rgba[..., 0]
                sem_r = sp_rgba[..., 1]
                bpy.data.images.remove(sp_im)

                valid_uv_mask = None
                if bake_path.exists():
                    b_im = bpy.data.images.load(str(bake_path), check_existing=False)
                    bw, bh = b_im.size[0], b_im.size[1]
                    b_px = np.empty(bw * bh * 4, dtype=np.float32)
                    b_im.pixels.foreach_get(b_px)
                    b_rgb = b_px.reshape((bh, bw, 4))[..., :3]
                    valid_uv_mask = (0.299 * b_rgb[..., 0] + 0.587 * b_rgb[..., 1] + 0.114 * b_rgb[..., 2]) > 0.015
                    bpy.data.images.remove(b_im)

                mar_m_arr = None
                mar_m_rgba = None
                raw_m_copy = None
                if metallic_node is not None and metallic_dst is not None and metallic_dst.exists():
                    raw_m_copy = out_dir / "marso_metallic_raw.png"
                    shutil.copy2(metallic_dst, raw_m_copy)
                    mm_im = bpy.data.images.load(str(raw_m_copy), check_existing=False)
                    try:
                        mm_im.colorspace_settings.name = "Non-Color"
                    except Exception:
                        pass
                    mmw, mmh = mm_im.size[0], mm_im.size[1]
                    mm_px = np.empty(mmw * mmh * 4, dtype=np.float32)
                    mm_im.pixels.foreach_get(mm_px)
                    mar_m_rgba = mm_px.reshape((mmh, mmw, 4)).copy()
                    mar_m_arr = mar_m_rgba[..., 0]
                    bpy.data.images.remove(mm_im)

                mar_r_arr = None
                mar_r_rgba = None
                raw_r_copy = None
                if roughness_node is not None and roughness_dst is not None and roughness_dst.exists():
                    raw_r_copy = out_dir / "marso_roughness_raw.png"
                    shutil.copy2(roughness_dst, raw_r_copy)
                    mr_im = bpy.data.images.load(str(raw_r_copy), check_existing=False)
                    try:
                        mr_im.colorspace_settings.name = "Non-Color"
                    except Exception:
                        pass
                    mrw, mrh = mr_im.size[0], mr_im.size[1]
                    mr_px = np.empty(mrw * mrh * 4, dtype=np.float32)
                    mr_im.pixels.foreach_get(mr_px)
                    mar_r_rgba = mr_px.reshape((mrh, mrw, 4)).copy()
                    mar_r_arr = mar_r_rgba[..., 0]
                    bpy.data.images.remove(mr_im)

                guarded_m, guarded_r, p_stats = apply_semantic_pbr_guard(
                    sem_m, sem_r, mar_m_arr, mar_r_arr, valid_mask=valid_uv_mask
                )
                if guarded_m is not None and mar_m_rgba is not None and metallic_node is not None and metallic_dst is not None:
                    out_m_rgba = mar_m_rgba.copy()
                    out_m_rgba[..., 0] = guarded_m
                    out_m_rgba[..., 1] = guarded_m
                    out_m_rgba[..., 2] = guarded_m
                    w_im = bpy.data.images.new("__marso_m_guarded", width=out_m_rgba.shape[1], height=out_m_rgba.shape[0], alpha=False)
                    try:
                        w_im.colorspace_settings.name = "Non-Color"
                    except Exception:
                        pass
                    w_im.pixels.foreach_set(out_m_rgba.ravel())
                    w_im.filepath_raw = str(metallic_dst)
                    w_im.file_format = "PNG"
                    w_im.save()
                    bpy.data.images.remove(w_im)
                    _swap_packed_image(metallic_node, metallic_dst, "marso_metallic_guarded", "Non-Color")
                    p_stats["raw_metallic_png"] = str(raw_m_copy)

                if guarded_r is not None and mar_r_rgba is not None and roughness_node is not None and roughness_dst is not None:
                    out_r_rgba = mar_r_rgba.copy()
                    out_r_rgba[..., 0] = guarded_r
                    out_r_rgba[..., 1] = guarded_r
                    out_r_rgba[..., 2] = guarded_r
                    w_im = bpy.data.images.new("__marso_r_guarded", width=out_r_rgba.shape[1], height=out_r_rgba.shape[0], alpha=False)
                    try:
                        w_im.colorspace_settings.name = "Non-Color"
                    except Exception:
                        pass
                    w_im.pixels.foreach_set(out_r_rgba.ravel())
                    w_im.filepath_raw = str(roughness_dst)
                    w_im.file_format = "PNG"
                    w_im.save()
                    bpy.data.images.remove(w_im)
                    _swap_packed_image(roughness_node, roughness_dst, "marso_roughness_guarded", "Non-Color")
                    p_stats["raw_roughness_png"] = str(raw_r_copy)

                pbr_guard_stats = p_stats
            except Exception as exc:
                pbr_guard_stats = {"error": str(exc)}

        if specular_mask_alpha and wire_specular_mask:
            report["specular_mask_wired"] = _wire_specular_mask_shader(mat0, spec_mask_path)

    # Automated post-guard QA certificate (`marso_qa_report.json`)
    qa_report = None
    try:
        raw_alb_p = out_dir / "marso_albedo_raw.png"
        grd_alb_p = out_dir / "marso_albedo.png"
        if bake_path.exists() and raw_alb_p.exists() and grd_alb_p.exists():
            def _load_rgba_np(fp: Path, non_color: bool = False):
                im = bpy.data.images.load(str(fp), check_existing=False)
                if non_color:
                    try:
                        im.colorspace_settings.name = "Non-Color"
                        im.alpha_mode = "NONE"
                    except Exception:
                        pass
                w, h = im.size[0], im.size[1]
                buf = np.empty(w * h * 4, dtype=np.float32)
                im.pixels.foreach_get(buf)
                bpy.data.images.remove(im)
                return buf.reshape((h, w, 4))

            sem_a = _load_rgba_np(bake_path)[..., :3]
            raw_a = _load_rgba_np(raw_alb_p)[..., :3]
            grd_a = _load_rgba_np(grd_alb_p)[..., :3]
            kw_qa = {}
            if spec_mask_path.exists():
                sp_a = _load_rgba_np(spec_mask_path, non_color=True)
                if (out_dir / "marso_metallic_raw.png").exists() and (out_dir / "marso_metallic.png").exists():
                    kw_qa["sem_metal"] = sp_a[..., 0]
                    kw_qa["raw_metal"] = _load_rgba_np(out_dir / "marso_metallic_raw.png", non_color=True)[..., 0]
                    kw_qa["guarded_metal"] = _load_rgba_np(out_dir / "marso_metallic.png", non_color=True)[..., 0]
                if (out_dir / "marso_roughness_raw.png").exists() and (out_dir / "marso_roughness.png").exists():
                    kw_qa["sem_rough"] = sp_a[..., 1]
                    kw_qa["raw_rough"] = _load_rgba_np(out_dir / "marso_roughness_raw.png", non_color=True)[..., 0]
                    kw_qa["guarded_rough"] = _load_rgba_np(out_dir / "marso_roughness.png", non_color=True)[..., 0]
            qa_report = evaluate_marso_material_drift(sem_a, raw_a, grd_a, **kw_qa)
            (out_dir / "marso_qa_report.json").write_text(json.dumps(qa_report, indent=2))
    except Exception as exc:
        qa_report = {"error": str(exc)}

    report["semantic_albedo_guard"] = semantic_albedo_guard
    report["semantic_albedo_guard_stats"] = albedo_guard_stats
    report["semantic_pbr_guard"] = semantic_pbr_guard
    report["semantic_pbr_guard_stats"] = pbr_guard_stats
    report["post_guard_qa_report"] = qa_report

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
    r_stats = _render_studio(
        render_objs,
        out_dir / "hybrid_marso_final_2x2.png",
        out_dir / "hybrid_marso_hero.png",
        eff_vis_mode=str(uv_metrics.get("visibility_mode", "ground_overhang")),
    )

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
    cull_interior_faces: bool = True,
    occluded_uv_scale: float = 0.06,
    xatlas_padding_px: int = 0,
    semantic_albedo_guard: bool = True,
    semantic_pbr_guard: bool = True,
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
            "cull_interior_faces": bool(cull_interior_faces),
            "occluded_uv_scale": float(occluded_uv_scale),
            "xatlas_padding_px": int(xatlas_padding_px),
            "semantic_albedo_guard": bool(semantic_albedo_guard),
            "semantic_pbr_guard": bool(semantic_pbr_guard),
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


_BLENDER_REAPPLY_SCRIPT = r'''
import json
import sys
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
coevo_dir = cfg.get("coevolution_dir")
if coevo_dir and str(coevo_dir) not in sys.path:
    sys.path.insert(0, str(coevo_dir))

from marso_handoff import apply_semantic_albedo_guard, apply_semantic_pbr_guard, evaluate_marso_material_drift

out_dir = Path(cfg["out_dir"]).resolve()
blend_p = out_dir / "hybrid_final_marso.blend"
bpy.ops.wm.open_mainfile(filepath=str(blend_p))

def _load_rgba(fp: Path, non_color: bool = False):
    im = bpy.data.images.load(str(fp), check_existing=False)
    if non_color:
        try:
            im.colorspace_settings.name = "Non-Color"
            im.alpha_mode = "NONE"
        except Exception:
            pass
    w, h = im.size[0], im.size[1]
    buf = np.empty(w * h * 4, dtype=np.float32)
    im.pixels.foreach_get(buf)
    bpy.data.images.remove(im)
    return buf.reshape((h, w, 4))

def _save_rgba(arr: np.ndarray, fp: Path, non_color: bool = False):
    h, w = arr.shape[:2]
    im = bpy.data.images.new("__reapply_tmp", width=w, height=h, alpha=False)
    if non_color:
        try:
            im.colorspace_settings.name = "Non-Color"
        except Exception:
            pass
    im.pixels.foreach_set(np.clip(arr, 0.0, 1.0).astype(np.float32).ravel())
    im.filepath_raw = str(fp)
    im.file_format = "PNG"
    im.save()
    bpy.data.images.remove(im)

def _swap_packed(mat, keyword: str, fp: Path, new_name: str, default_cs: str):
    if mat is None or not mat.use_nodes:
        return False
    for n in mat.node_tree.nodes:
        if n.type == "TEX_IMAGE" and n.image is not None and keyword in (n.image.filepath + n.image.name).lower():
            old_cs = n.image.colorspace_settings.name if hasattr(n.image, "colorspace_settings") else default_cs
            fresh = bpy.data.images.load(str(fp), check_existing=False)
            fresh.name = new_name
            try:
                fresh.colorspace_settings.name = old_cs
            except Exception:
                pass
            fresh.pack()
            n.image = fresh
            return True
    return False

working = bpy.data.objects.get("CoEvo_Working")
mat0 = working.data.materials[0] if (working and working.data.materials) else None
sem_p = out_dir / "coevo_basecolor_atlas.png"
raw_alb_p = out_dir / "marso_albedo_raw.png"
alb_dst = out_dir / "marso_albedo.png"
spec_p = out_dir / "coevo_specular_mask.png"

sem_rgb = _load_rgba(sem_p)[..., :3]
raw_alb_rgba = _load_rgba(raw_alb_p)
alb_kwargs = dict(cfg.get("albedo_kwargs", {}))
grd_rgb, alb_stats = apply_semantic_albedo_guard(sem_rgb, raw_alb_rgba[..., :3], **alb_kwargs)
out_alb_rgba = raw_alb_rgba.copy()
out_alb_rgba[..., :3] = grd_rgb
_save_rgba(out_alb_rgba, alb_dst, non_color=False)
_swap_packed(mat0, "albedo", alb_dst, "marso_albedo_guarded", "sRGB")

pbr_stats = None
qa_kw = {}
if spec_p.exists():
    sp = _load_rgba(spec_p, non_color=True)
    sem_m, sem_r = sp[..., 0], sp[..., 1]
    valid_uv = (0.299 * sem_rgb[..., 0] + 0.587 * sem_rgb[..., 1] + 0.114 * sem_rgb[..., 2]) > 0.015
    raw_m_p = out_dir / "marso_metallic_raw.png"
    raw_r_p = out_dir / "marso_roughness_raw.png"
    raw_m_rgba = _load_rgba(raw_m_p, non_color=True) if raw_m_p.exists() else None
    raw_r_rgba = _load_rgba(raw_r_p, non_color=True) if raw_r_p.exists() else None
    if raw_m_rgba is not None or raw_r_rgba is not None:
        gm, gr, pbr_stats = apply_semantic_pbr_guard(
            sem_m,
            sem_r,
            raw_m_rgba[..., 0] if raw_m_rgba is not None else None,
            raw_r_rgba[..., 0] if raw_r_rgba is not None else None,
            valid_mask=valid_uv,
            **dict(cfg.get("pbr_kwargs", {})),
        )
        if gm is not None and raw_m_rgba is not None:
            om = raw_m_rgba.copy()
            om[..., 0] = om[..., 1] = om[..., 2] = gm
            _save_rgba(om, out_dir / "marso_metallic.png", non_color=True)
            _swap_packed(mat0, "metallic", out_dir / "marso_metallic.png", "marso_metallic_guarded", "Non-Color")
            qa_kw.update({"sem_metal": sem_m, "raw_metal": raw_m_rgba[..., 0], "guarded_metal": gm})
        if gr is not None and raw_r_rgba is not None:
            orr = raw_r_rgba.copy()
            orr[..., 0] = orr[..., 1] = orr[..., 2] = gr
            _save_rgba(orr, out_dir / "marso_roughness.png", non_color=True)
            _swap_packed(mat0, "roughness", out_dir / "marso_roughness.png", "marso_roughness_guarded", "Non-Color")
            qa_kw.update({"sem_rough": sem_r, "raw_rough": raw_r_rgba[..., 0], "guarded_rough": gr})

qa_report = evaluate_marso_material_drift(sem_rgb, raw_alb_rgba[..., :3], grd_rgb, **qa_kw)
(out_dir / "marso_qa_report.json").write_text(json.dumps(qa_report, indent=2))

bpy.ops.wm.save_as_mainfile(filepath=str(blend_p))
gcol = bpy.data.collections.get("Glass")
glass_objs = list(gcol.objects) if gcol is not None else []
bpy.ops.object.select_all(action="DESELECT")
if working:
    working.select_set(True)
for g in glass_objs:
    g.select_set(True)
bpy.ops.export_scene.gltf(
    filepath=str(out_dir / "hybrid_final_marso.glb"),
    export_format="GLB",
    use_selection=True,
    export_apply=True,
)

if cfg.get("rerender", True) and working is not None:
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "AgX"
    scene.render.image_settings.file_format = "PNG"
    objs = [working] + glass_objs
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in objs:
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
        ("TopSoftbox_H", center + Vector((radius * 0.7, radius * 2.1, radius * 2.1)), 750 * scale_e, radius * 2.2, (0.96, 0.98, 1.0)),
        ("UnderBounce_H", center + Vector((radius * 0.4, -radius * 1.2, -radius * 2.0)), 650 * scale_e, radius * 2.0, (0.90, 0.93, 1.0)),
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
    cam_o = bpy.data.objects.new("Cam_H", cam_d)
    scene.collection.objects.link(cam_o)
    scene.camera = cam_o
    hero_sz = int(cfg.get("hero_size", 1024))
    hero_spp = int(cfg.get("hero_samples", 64))
    cam_o.location = center + Vector((0.60, -0.74, 0.32)).normalized() * (radius * 2.75)
    cam_o.rotation_euler = (center - cam_o.location).to_track_quat("-Z", "Y").to_euler()
    scene.render.resolution_x = hero_sz
    scene.render.resolution_y = hero_sz
    scene.cycles.samples = hero_spp
    scene.render.filepath = str(out_dir / "hybrid_marso_hero.png")
    bpy.ops.render.render(write_still=True)

Path(cfg["result_json"]).write_text(json.dumps({
    "albedo_guard_stats": alb_stats,
    "pbr_guard_stats": pbr_stats,
    "post_guard_qa_report": qa_report,
    "rerendered": bool(cfg.get("rerender", True)),
}, indent=2))
'''


def reapply_marso_guards(
    out_dir: Path | str,
    *,
    blender_bin: Path | str | None = None,
    rerender: bool = True,
    textures_only: bool = False,
    hero_size: int = 1024,
    hero_samples: int = 64,
    albedo_kwargs: dict[str, Any] | None = None,
    pbr_kwargs: dict[str, Any] | None = None,
    timeout_sec: float = 600.0,
) -> dict[str, Any]:
    """Re-run Semantic Albedo & PBR Guards on saved `marso_*_raw.png` at `$0` Marso API cost.

    When `textures_only=True`, runs purely in Python/PIL without launching Blender and emits
    updated PNGs + `marso_qa_report.json`. Otherwise also swaps packed images inside
    `hybrid_final_marso.blend`, re-exports `hybrid_final_marso.glb`, and optionally re-renders.
    """
    out_p = Path(out_dir).resolve()
    sem_p = out_p / "coevo_basecolor_atlas.png"
    raw_alb_p = out_p / "marso_albedo_raw.png"
    if not sem_p.exists() or not raw_alb_p.exists():
        raise FileNotFoundError(f"Expected {sem_p.name} and {raw_alb_p.name} in {out_p}")

    if textures_only:
        from PIL import Image

        sem_rgb = np.asarray(Image.open(sem_p).convert("RGB"), dtype=np.float32) / 255.0
        raw_rgb = np.asarray(Image.open(raw_alb_p).convert("RGB"), dtype=np.float32) / 255.0
        grd_rgb, alb_stats = apply_semantic_albedo_guard(sem_rgb, raw_rgb, **(albedo_kwargs or {}))
        Image.fromarray(np.clip(np.round(grd_rgb * 255.0), 0, 255).astype(np.uint8)).save(out_p / "marso_albedo.png")

        pbr_stats = None
        qa_kw: dict[str, Any] = {}
        spec_p = out_p / "coevo_specular_mask.png"
        if spec_p.exists():
            sp = np.asarray(Image.open(spec_p).convert("RGBA"), dtype=np.float32) / 255.0
            sem_m, sem_r = sp[..., 0], sp[..., 1]
            valid_uv = (0.299 * sem_rgb[..., 0] + 0.587 * sem_rgb[..., 1] + 0.114 * sem_rgb[..., 2]) > 0.015
            raw_m_p = out_p / "marso_metallic_raw.png"
            raw_r_p = out_p / "marso_roughness_raw.png"
            rm = (np.asarray(Image.open(raw_m_p).convert("L"), dtype=np.float32) / 255.0) if raw_m_p.exists() else None
            rr = (np.asarray(Image.open(raw_r_p).convert("L"), dtype=np.float32) / 255.0) if raw_r_p.exists() else None
            if rm is not None or rr is not None:
                gm, gr, pbr_stats = apply_semantic_pbr_guard(sem_m, sem_r, rm, rr, valid_mask=valid_uv, **(pbr_kwargs or {}))
                if gm is not None:
                    Image.fromarray(np.clip(np.round(gm * 255.0), 0, 255).astype(np.uint8)).save(out_p / "marso_metallic.png")
                    qa_kw.update({"sem_metal": sem_m, "raw_metal": rm, "guarded_metal": gm})
                if gr is not None:
                    Image.fromarray(np.clip(np.round(gr * 255.0), 0, 255).astype(np.uint8)).save(out_p / "marso_roughness.png")
                    qa_kw.update({"sem_rough": sem_r, "raw_rough": rr, "guarded_rough": gr})

        qa_report = evaluate_marso_material_drift(sem_rgb, raw_rgb, grd_rgb, **qa_kw)
        (out_p / "marso_qa_report.json").write_text(json.dumps(qa_report, indent=2))
        return {
            "albedo_guard_stats": alb_stats,
            "pbr_guard_stats": pbr_stats,
            "post_guard_qa_report": qa_report,
            "rerendered": False,
        }

    from blender_backend import find_blender_binary

    found_bin = find_blender_binary(blender_bin)
    if found_bin is None:
        raise FileNotFoundError("Blender binary not found for reapply_marso_guards.")
    with tempfile.TemporaryDirectory(prefix="coevo_reapply_guard_") as td:
        td_p = Path(td)
        script_p = td_p / "reapply.py"
        cfg_p = td_p / "cfg.json"
        res_p = td_p / "res.json"
        script_p.write_text(_BLENDER_REAPPLY_SCRIPT)
        cfg_p.write_text(json.dumps({
            "coevolution_dir": str(Path(__file__).resolve().parent),
            "out_dir": str(out_p),
            "rerender": bool(rerender),
            "hero_size": int(hero_size),
            "hero_samples": int(hero_samples),
            "albedo_kwargs": dict(albedo_kwargs or {}),
            "pbr_kwargs": dict(pbr_kwargs or {}),
            "result_json": str(res_p),
        }))
        proc = subprocess.run(
            [str(found_bin), "--background", "--python-exit-code", "1", "--python", str(script_p), "--", str(cfg_p)],
            timeout=timeout_sec,
        )
        if proc.returncode != 0 or not res_p.exists():
            raise RuntimeError(f"reapply_marso_guards failed (exit={proc.returncode})")
        return json.loads(res_p.read_text())


_BLENDER_STAGE2_AUDIT_SCRIPT = r'''
import json
import sys
import time
from collections import Counter
from pathlib import Path

import bpy
import bmesh
from mathutils import Vector
from mathutils.bvhtree import BVHTree

cfg = json.loads(Path(sys.argv[sys.argv.index("--") + 1]).read_text())
coevo_dir = cfg.get("coevolution_dir")
if coevo_dir and str(coevo_dir) not in sys.path:
    sys.path.insert(0, str(coevo_dir))

from blender_worker import check_mesh_validity

t0 = time.perf_counter()
bpy.ops.wm.open_mainfile(filepath=str(Path(cfg["blend_path"]).resolve()))

deps = bpy.context.evaluated_depsgraph_get()
glass_kw = tuple(k.lower() for k in cfg.get("glass_keywords", []))
pierce_dot_thr = float(cfg.get("pierce_normal_dot", -0.55))
deep_area_frac_thr = float(cfg.get("deep_area_frac", 0.30))

parts = []
g_mn = Vector((1e9, 1e9, 1e9))
g_mx = Vector((-1e9, -1e9, -1e9))
total_tris = 0
watertight_objects = 0
clean_shell_objects = 0
non_manifold_edges = 0
boundary_edges = 0
t_junction_edges = 0

for obj in sorted((o for o in bpy.context.scene.objects if o.type == "MESH"), key=lambda o: o.name):
    if obj.hide_render or obj.hide_viewport:
        continue
    ev = obj.evaluated_get(deps)
    mesh = bpy.data.meshes.new_from_object(ev)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.transform(bm, matrix=obj.matrix_world, verts=bm.verts[:])
    bmesh.ops.triangulate(bm, faces=bm.faces[:])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.normal_update()
    bm.faces.index_update()
    bm.faces.ensure_lookup_table()
    if len(bm.faces) == 0 or len(bm.verts) == 0:
        bm.free()
        bpy.data.meshes.remove(mesh)
        continue

    val = check_mesh_validity(bm)
    total_tris += len(bm.faces)
    obj_boundary = sum(1 for e in bm.edges if len(e.link_faces) == 1)
    obj_tjunc = sum(1 for e in bm.edges if len(e.link_faces) > 2)
    boundary_edges += obj_boundary
    t_junction_edges += obj_tjunc
    if val["is_edge_manifold"] and val["is_vertex_manifold"]:
        watertight_objects += 1
    if obj_tjunc == 0:
        clean_shell_objects += 1
    non_manifold_edges += int(val["non_manifold_edges"])

    coords = [v.co for v in bm.verts]
    mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    g_mn = Vector((min(g_mn.x, mn.x), min(g_mn.y, mn.y), min(g_mn.z, mn.z)))
    g_mx = Vector((max(g_mx.x, mx.x), max(g_mx.y, mx.y), max(g_mx.z, mx.z)))

    mat_names = [m.name if m else "__none__" for m in obj.data.materials]
    tot_area = sum(f.calc_area() for f in bm.faces)
    is_glass = any(k in obj.name.lower() for k in glass_kw) or any(
        any(k in mn_.lower() for k in glass_kw) for mn_ in mat_names
    )
    parts.append({
        "name": obj.name,
        "bm": bm,
        "bvh": BVHTree.FromBMesh(bm),
        "mn": mn,
        "mx": mx,
        "mat_names": mat_names,
        "tot_area": max(1e-9, tot_area),
        "is_glass": is_glass,
        "tmp_mesh": mesh,
    })

asset_radius = max(0.05, (g_mx - g_mn).length * 0.5) if parts else 0.5
min_seam_pierce = max(0.03, 0.04 * asset_radius)
min_seam_deep = max(0.06, 0.12 * asset_radius)


def _min_hit_normal_dot(bm, face_ids) -> float:
    if len(face_ids) < 2:
        return 1.0
    ids = sorted(face_ids)
    step = max(1, len(ids) // 48)
    sample = [bm.faces[i].normal for i in ids[::step] if bm.faces[i].normal.length > 0.5]
    if len(sample) < 2:
        return 1.0
    mn_dot = 1.0
    for i in range(len(sample)):
        ni = sample[i]
        for j in range(i + 1, len(sample)):
            d = float(ni.dot(sample[j]))
            if d < mn_dot:
                mn_dot = d
                if mn_dot < -0.95:
                    return mn_dot
    return mn_dot


def _dominant_mat(bm, face_ids, mat_names) -> str:
    if not mat_names:
        return "__none__"
    c = Counter()
    for i in face_ids:
        mi = bm.faces[i].material_index
        c[mat_names[mi] if 0 <= mi < len(mat_names) else "__none__"] += 1
    return c.most_common(1)[0][0] if c else "__none__"


severe_poke_throughs = []
contact_joins = []

for i in range(len(parts)):
    pa = parts[i]
    for j in range(i + 1, len(parts)):
        pb = parts[j]
        # Fast AABB reject
        if (
            pa["mx"].x < pb["mn"].x or pb["mx"].x < pa["mn"].x
            or pa["mx"].y < pb["mn"].y or pb["mx"].y < pa["mn"].y
            or pa["mx"].z < pb["mn"].z or pb["mx"].z < pa["mn"].z
        ):
            continue
        pairs = pa["bvh"].overlap(pb["bvh"])
        if not pairs:
            continue
        ua = {a for a, _ in pairs}
        ub = {b for _, b in pairs}
        mat_a = _dominant_mat(pa["bm"], ua, pa["mat_names"])
        mat_b = _dominant_mat(pb["bm"], ub, pb["mat_names"])
        same_mat = (mat_a == mat_b)

        pts = [pa["bm"].faces[a].calc_center_median() for a in ua] + [pb["bm"].faces[b].calc_center_median() for b in ub]
        s_mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
        s_mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
        seam_extent = float((s_mx - s_mn).length)

        dot_a = _min_hit_normal_dot(pa["bm"], ua)
        dot_b = _min_hit_normal_dot(pb["bm"], ub)
        two_sided_a = dot_a < pierce_dot_thr
        two_sided_b = dot_b < pierce_dot_thr

        area_a = sum(pa["bm"].faces[a].calc_area() for a in ua) / pa["tot_area"]
        area_b = sum(pb["bm"].faces[b].calc_area() for b in ub) / pb["tot_area"]
        max_area_frac = max(area_a, area_b)

        rec = {
            "part_a": pa["name"],
            "part_b": pb["name"],
            "mat_a": mat_a,
            "mat_b": mat_b,
            "same_material": same_mat,
            "overlap_pairs": len(pairs),
            "hit_tris_a": len(ua),
            "hit_tris_b": len(ub),
            "seam_extent_m": round(seam_extent, 4),
            "min_normal_dot_a": round(dot_a, 3),
            "min_normal_dot_b": round(dot_b, 3),
            "two_sided_pierce": bool(two_sided_a and two_sided_b),
            "max_hit_area_frac": round(max_area_frac, 4),
        }
        is_severe = (
            (not same_mat)
            and (
                (rec["two_sided_pierce"] and min(len(ua), len(ub)) >= 6 and seam_extent >= min_seam_pierce)
                or (max_area_frac >= deep_area_frac_thr and seam_extent >= min_seam_deep and dot_a < 0.50 and dot_b < 0.50)
            )
        )
        if is_severe:
            severe_poke_throughs.append(rec)
        else:
            contact_joins.append(rec)

for p in parts:
    p["bm"].free()
    bpy.data.meshes.remove(p["tmp_mesh"])

out = {
    "blend_path": str(Path(cfg["blend_path"]).resolve()),
    "objects": len(parts),
    "watertight_objects": watertight_objects,
    "clean_shell_objects": clean_shell_objects,
    "non_manifold_edges": non_manifold_edges,
    "boundary_edges": boundary_edges,
    "t_junction_edges": t_junction_edges,
    "tris": total_tris,
    "connected_components": 1 if parts else 0,
    "asset_radius_m": round(asset_radius, 4),
    "severe_poke_throughs": severe_poke_throughs,
    "contact_joins": contact_joins,
    "passed": (watertight_objects == len(parts) and len(parts) > 0 and len(severe_poke_throughs) == 0),
    "passed_open_shell": (clean_shell_objects == len(parts) and len(parts) > 0 and t_junction_edges == 0 and len(severe_poke_throughs) == 0),
    "audit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
}
Path(cfg["result_json"]).write_text(json.dumps(out, indent=2))
'''


def audit_stage2_poke_through(
    blend_path: Path | str,
    *,
    blender_bin: Path | str | None = None,
    glass_keywords: tuple[str, ...] = DEFAULT_GLASS_KEYWORDS,
    pierce_normal_dot: float = -0.55,
    deep_area_frac: float = 0.30,
    timeout_sec: float = 180.0,
) -> dict[str, Any]:
    """Deterministic `$0` Stage-2 pre-Marso cross-material poke-through & manifold audit.

    Distinguishes clean one-sided resting/mounting contact (`contact_joins`) from genuine
    two-sided shell piercing (e.g. a leather cushion sliced through by a thin curved plywood
    shell, or a tire poking through a fender) before spending a Marso 4K PBR call.
    """
    from blender_backend import find_blender_binary

    found_bin = find_blender_binary(blender_bin)
    if found_bin is None:
        raise FileNotFoundError("Blender binary not found for audit_stage2_poke_through.")

    with tempfile.TemporaryDirectory(prefix="coevo_stage2_audit_") as td:
        td_p = Path(td)
        script_p = td_p / "stage2_audit.py"
        cfg_p = td_p / "cfg.json"
        res_p = td_p / "res.json"
        script_p.write_text(_BLENDER_STAGE2_AUDIT_SCRIPT)
        cfg_p.write_text(json.dumps({
            "coevolution_dir": str(Path(__file__).resolve().parent),
            "blend_path": str(Path(blend_path).resolve()),
            "glass_keywords": list(glass_keywords),
            "pierce_normal_dot": float(pierce_normal_dot),
            "deep_area_frac": float(deep_area_frac),
            "result_json": str(res_p),
        }))
        proc = subprocess.run(
            [str(found_bin), "--background", "--factory-startup", "--python-exit-code", "1", "--python", str(script_p), "--", str(cfg_p)],
            timeout=timeout_sec,
        )
        if proc.returncode != 0 or not res_p.exists():
            raise RuntimeError(f"audit_stage2_poke_through failed (exit={proc.returncode})")
        return json.loads(res_p.read_text())

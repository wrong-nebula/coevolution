#!/usr/bin/env python3
"""Upgrade #2: Production Potemkin Baker v2 (Visibility-Packed UVs + Per-Slot Guard +
MRF Single-Winner View Cuts + Screened-Poisson Stitch + Intrinsic Delighting + Geometric AO + 0x8007 Relief).

Eliminates EVERY flaw of naive weighted-average projection:
  1. Visibility-Weighted UV Repacking: shrinks unseen interior backsides/undersides to 0.22x
     so exterior player-visible surfaces get ~1.7x-2.2x higher texels/metre!
  2. Strict Per-Material-Slot Masking (`geo_slot.bin`): never lets roof slate bleed onto
     plaster walls or timber beams bleed onto stone!
  3. MRF Single-Winner View Assignment (ICM Potts regularization): picks ONE crispest view
     per UV patch with smooth contiguous seam contours — ZERO double-vision ghosting!
  4. Screened-Poisson Seamless Stitch (Jacobi solver across MRF seam boundaries): removes
     any exposure/color step across view boundaries while preserving 100% of sharp interior grain!
  5. Intrinsic Directional Delighting: regresses out baked directional shading against the
     3D surface normal basis [1, nx, ny, nz] per material slot so Three.js relighting is clean!
  6. Geometric Cavity AO + Fused 0x8007 SDF Surface Details in height/normal/ORM + projected.glb!
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image

from bake_generation import parse_glb, rasterize_atlas_gbuff, dilate_atlas, eval_0x8007_relief, write_projected_glb
import mapanything_metrics as mm  # v3; a no-op when the *_mapanything_*.npy maps are absent
import paint_registration as preg  # paint-to-blockout registration (replaces the silhouette-IoU weighting)
from scipy import ndimage, sparse
from scipy.sparse.linalg import cg as sparse_cg, spsolve as sparse_spsolve

try:
    import xatlas
except ImportError:  # pragma: no cover - graceful fallback to planar packing
    xatlas = None


# Physical material profile registry (overrideable via --material-map <json>).
# Unmatched slots fall back to generic intrinsic-albedo roughness/metallic estimation.
MATERIAL_PROFILES: dict[str, dict] = {
    "default": {
        "roughness": 0.80,
        "metallic": 0.0,
        "fallback_rgb": (0.52, 0.50, 0.47),
        "landmark_prior": 0.0,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": (),
    },
    "metal_painted": {
        "roughness": 0.50,
        "metallic": 0.40,
        "fallback_rgb": (0.30, 0.33, 0.36),
        "landmark_prior": 0.52,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("painted_metal", "painted_iron", "painted_steel"),
    },
    "metal_dark": {
        "roughness": 0.48,
        "metallic": 0.62,
        "fallback_rgb": (0.23, 0.28, 0.34),
        "landmark_prior": 0.52,
        "guard_sky_bleed": True,
        "shadow_floor": 0.11,
        "albedo_clamp": ((0.14, 0.17, 0.21), (0.34, 0.39, 0.45)),
        "flat_unseen": False,
        "aliases": ("iron", "steel", "metal", "alloy"),
    },
    "metal_warm": {
        "roughness": 0.42,
        "metallic": 0.78,
        "fallback_rgb": (0.56, 0.44, 0.28),
        "landmark_prior": 0.52,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("bronze", "brass", "copper", "gold"),
    },
    "glass": {
        "roughness": 0.14,
        "metallic": 0.22,
        "fallback_rgb": (0.32, 0.38, 0.42),
        "landmark_prior": 0.52,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("glass", "glazing", "window"),
    },
    "emissive": {
        "roughness": 0.24,
        "metallic": 0.12,
        "fallback_rgb": (0.15, 0.44, 0.58),
        "landmark_prior": 0.52,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": True,
        "aliases": ("emissive", "beacon", "sign", "screen", "lamp", "light", "glow"),
    },
    "roof_mineral": {
        "roughness": 0.82,
        "metallic": 0.0,
        "fallback_rgb": (0.28, 0.31, 0.35),
        "landmark_prior": 0.0,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("slate", "tile", "shingle"),
    },
    "wood": {
        "roughness": 0.72,
        "metallic": 0.0,
        "fallback_rgb": (0.42, 0.33, 0.24),
        "landmark_prior": 0.0,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("timber", "wood", "oak", "plank"),
    },
    "architectural_trim": {
        "roughness": 0.65,
        "metallic": 0.08,
        "fallback_rgb": (0.46, 0.44, 0.41),
        "landmark_prior": 0.52,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("trim", "frame", "door", "mullion"),
    },
    "masonry": {
        "roughness": 0.84,
        "metallic": 0.0,
        "fallback_rgb": (0.54, 0.51, 0.47),
        "landmark_prior": 0.0,
        "guard_sky_bleed": False,
        "shadow_floor": None,
        "albedo_clamp": None,
        "flat_unseen": False,
        "aliases": ("stone", "brick", "plaster", "stucco", "concrete", "limestone", "masonry"),
    },
}


def load_material_map(path: str | Path | None) -> dict[str, dict | str]:
    """Load optional `--material-map <json>` slot-to-profile metadata overrides."""
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    raw = json.loads(p.read_text())
    if isinstance(raw, dict) and "slots" in raw and isinstance(raw["slots"], dict):
        raw = raw["slots"]
    return {str(k).lower(): v for k, v in raw.items()} if isinstance(raw, dict) else {}


def resolve_material_profile(slot_name: str, material_map: dict | None = None) -> tuple[dict, bool]:
    """Resolve a slot name to `(profile_dict, matched_explicitly)`.

    Precedence:
      1. Explicit override in `material_map` (profile name or dict of field overrides).
      2. Exact profile key in `MATERIAL_PROFILES`.
      3. Physical material alias match (e.g. `painted` + metal -> `metal_painted`).
      4. Default fallback `(MATERIAL_PROFILES["default"], False)` -> caller may use intrinsic PBR estimation.
    """
    s = slot_name.strip().lower()
    if material_map:
        ov = material_map.get(s) or material_map.get(slot_name)
        if isinstance(ov, str) and ov in MATERIAL_PROFILES:
            return dict(MATERIAL_PROFILES[ov]), True
        if isinstance(ov, dict):
            base_name = str(ov.get("profile", "default"))
            prof = dict(MATERIAL_PROFILES.get(base_name, MATERIAL_PROFILES["default"]))
            for k, v in ov.items():
                if k != "profile":
                    prof[k] = v
            return prof, True

    if s in MATERIAL_PROFILES and s != "default":
        return dict(MATERIAL_PROFILES[s]), True

    # Painted metal takes priority over bare metal
    if "painted" in s and any(k in s for k in MATERIAL_PROFILES["metal_dark"]["aliases"]):
        return dict(MATERIAL_PROFILES["metal_painted"]), True

    for pname, prof in MATERIAL_PROFILES.items():
        if pname == "default":
            continue
        if any(alias in s for alias in prof.get("aliases", ())):
            return dict(prof), True

    return dict(MATERIAL_PROFILES["default"]), False


def estimate_pbr_from_albedo(albedo_rgb: np.ndarray, mask: np.ndarray) -> tuple[float, float]:
    """Generic intrinsic-albedo roughness & metallic estimation fallback for unknown material slots."""
    if not mask.any():
        return 0.80, 0.0
    rgb = albedo_rgb[mask].astype(np.float32)
    lum_map = (0.299 * albedo_rgb[..., 0] + 0.587 * albedo_rgb[..., 1] + 0.114 * albedo_rgb[..., 2]).astype(np.float32)
    lum = lum_map[mask]
    sat = np.max(rgb, axis=-1) - np.min(rgb, axis=-1)
    # High-frequency surface micro-contrast correlates with macroscopic roughness
    smooth_lum = ndimage.gaussian_filter(lum_map, 2.0)
    hf = np.abs(lum_map - smooth_lum)[mask]
    rough = float(np.clip(0.56 + 3.4 * float(np.mean(hf)) + 0.12 * float(np.std(lum)), 0.38, 0.90))
    # Conservative dielectric prior: only dark, low-saturation, smooth surfaces get mild metallic hint
    mean_lum = float(np.mean(lum))
    mean_sat = float(np.mean(sat))
    metal = float(np.clip((0.36 - mean_lum) * 0.9 * max(0.0, 1.0 - mean_sat * 4.5) * max(0.0, 1.0 - rough), 0.0, 0.25))
    return round(rough, 3), round(metal, 3)


def edge_guard_map(geo_mask: np.ndarray, geo_depth: np.ndarray, inner_px: float = 1.0, ramp_px: float = 4.0, floor: float = 0.03) -> np.ndarray:
    """Per-pixel projection trust near geometry discontinuities (silhouette and occlusion edges).

    A pixel within a few G-buffer pixels of an edge may carry backdrop or the occluding surface's colour
    after any residual misregistration, so its weight ramps from `floor` at the edge to 1 at `inner_px + ramp_px`.
    Views that see the same texel away from an edge then win the MRF there."""
    edge = geo_mask & ~ndimage.binary_erosion(geo_mask, structure=np.ones((3, 3), bool), border_value=0)
    d = np.where(geo_mask, geo_depth, np.inf)
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        nb = np.roll(d, (dy, dx), axis=(0, 1))
        edge |= geo_mask & np.isfinite(nb) & (np.abs(nb - d) > 0.03 * np.minimum(nb, d))
    dist = ndimage.distance_transform_edt(~edge)
    return np.clip((dist - inner_px) / ramp_px, floor, 1.0).astype(np.float32)


def material_detail(img: np.ndarray, valid: np.ndarray, size: int = 96, seed: int = 7) -> np.ndarray | None:
    """High-pass texture of one fully painted square of this material, to tile over filled texels so they
    carry the material's grain (plaster, stone, slate) instead of a flat colour. None if no such square."""
    H, W = valid.shape
    integral = valid.astype(np.int32).cumsum(0).cumsum(1)
    rng = np.random.default_rng(seed)
    ys_, xs_ = np.nonzero(valid)
    if len(ys_) < size * size:
        return None
    for _ in range(400):
        k = rng.integers(len(ys_))
        y0, x0 = int(ys_[k]) - size // 2, int(xs_[k]) - size // 2
        if y0 < 1 or x0 < 1 or y0 + size >= H or x0 + size >= W:
            continue
        full = integral[y0 + size - 1, x0 + size - 1] - integral[y0 - 1, x0 + size - 1] - integral[y0 + size - 1, x0 - 1] + integral[y0 - 1, x0 - 1]
        if full == size * size:
            patch = img[y0:y0 + size, x0:x0 + size].astype(np.float32)
            return patch - ndimage.gaussian_filter(patch, (6, 6, 0))
    return None


def push_pull_fill(img: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Fill invalid pixels from a weighted image pyramid of the valid ones (smooth, colour-continuous)."""
    levels = [(img * valid[..., None], valid.astype(np.float32))]
    while levels[-1][1].shape[0] > 1 and levels[-1][1].shape[1] > 1:
        c, w = levels[-1]
        H2, W2 = c.shape[0] // 2 * 2, c.shape[1] // 2 * 2
        c2 = c[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2, 3).sum(axis=(1, 3))
        w2 = w[:H2, :W2].reshape(H2 // 2, 2, W2 // 2, 2).sum(axis=(1, 3))
        levels.append((c2, w2))
    c, w = levels[-1]
    cur = c / np.maximum(w, 1e-9)[..., None]
    for c, w in reversed(levels[:-1]):
        # bilinear (not nearest) upsampling: nearest left visible square blocks in large filled areas
        up = ndimage.zoom(cur, (c.shape[0] / cur.shape[0], c.shape[1] / cur.shape[1], 1), order=1, mode="nearest", grid_mode=True)
        up = up[: c.shape[0], : c.shape[1]]
        if up.shape[:2] != c.shape[:2]:
            up = np.pad(up, ((0, c.shape[0] - up.shape[0]), (0, c.shape[1] - up.shape[1]), (0, 0)), mode="edge")
        own = c / np.maximum(w, 1e-9)[..., None]
        a = np.clip(w, 0.0, 1.0)[..., None]
        cur = a * own + (1.0 - a) * up
    return cur.astype(np.float32)


def masked_box_blur(val: np.ndarray, w: np.ndarray, radius: int, passes: int = 2) -> np.ndarray:
    """Normalised (coverage-aware) box blur: low-pass inside UV islands without bleeding across gutters."""
    num, den = (val * w).astype(np.float64), w.astype(np.float64)
    for _ in range(passes):
        for ax in (0, 1):
            for arr_i, arr in enumerate((num, den)):
                c = np.cumsum(np.pad(arr, [(radius + 1, radius) if a == ax else (0, 0) for a in (0, 1)]), axis=ax)
                n = arr.shape[ax]
                hi = np.take(c, np.arange(2 * radius + 1, 2 * radius + 1 + n), axis=ax)
                lo = np.take(c, np.arange(0, n), axis=ax)
                if arr_i == 0:
                    num = hi - lo
                else:
                    den = hi - lo
    return np.where(den > 1e-9, num / np.maximum(den, 1e-9), 0.0).astype(np.float32)


def mark_seen_triangles(tris: list[dict], views: list[dict], views_dir: Path) -> np.ndarray:
    """Fast visibility test per triangle centroid against all calibrated camera depth buffers."""
    M = len(tris)
    if M == 0:
        return np.zeros(0, dtype=bool)
    centers = np.array([t["p"].mean(axis=0) for t in tris], dtype=np.float64)
    normals = np.array([t["fn"] for t in tris], dtype=np.float64)
    ch = np.concatenate([centers, np.ones((M, 1))], axis=1)
    seen = np.zeros(M, dtype=bool)

    for v in views:
        V = np.array(v["viewMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        P = np.array(v["projectionMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        cam_pos = np.array(v["position"], dtype=np.float64)
        G = int(v.get("gbuffSize", 512))
        geo_pos_v = np.frombuffer((views_dir / v["geoPosBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]

        clip = ch @ (P @ V).T
        w = clip[:, 3]
        ndc = clip[:, :3] / np.maximum(w[:, None], 1e-6)
        u = ndc[:, 0] * 0.5 + 0.5
        vv = 0.5 - ndc[:, 1] * 0.5
        in_f = (w > 0.1) & (u > 0.01) & (u < 0.99) & (vv > 0.01) & (vv < 0.99)
        idx = np.where(in_f)[0]
        if not len(idx):
            continue
        gx = np.clip((u[idx] * (G - 1)).astype(np.int32), 0, G - 1)
        gy = np.clip((vv[idx] * (G - 1)).astype(np.int32), 0, G - 1)
        buf_d = geo_pos_v[gy, gx, 3]
        td = -(ch[idx] @ V.T)[:, 2]
        to_cam = cam_pos[None, :] - centers[idx]
        to_cam /= np.maximum(np.linalg.norm(to_cam, axis=-1, keepdims=True), 1e-6)
        cos_a = np.sum(normals[idx] * to_cam, axis=-1)
        vis = (buf_d > 0.1) & (np.abs(td - buf_d) < 0.22) & (cos_a > 0.12)
        seen[idx[vis]] = True
    return seen


def pack_visibility_weighted_charts(tris: list[dict], seen: np.ndarray, atlas_size: int = 2048, pad_px: int = 4):
    """Potemkin --layout seen: shrink unseen interior charts to 0.22x so exterior faces gain ~1.8x texel density!"""
    groups: dict[tuple, list[int]] = {}
    for ti, tr in enumerate(tris):
        fn = tr["fn"]
        qn = (int(round(fn[0] * 6)), int(round(fn[1] * 6)), int(round(fn[2] * 6)))
        d = float(np.dot(tr["p"][0], fn))
        qd = int(round(d * 16))
        groups.setdefault((tr["part_id"], bool(seen[ti]), qn, qd), []).append(ti)

    charts = []
    for (_, is_seen, _, _), tids in groups.items():
        avg_n = np.sum([tris[i]["fn"] * tris[i]["area"] for i in tids], axis=0)
        avg_n /= max(1e-12, float(np.linalg.norm(avg_n)))
        up = np.array([0.0, 1.0, 0.0]) if abs(avg_n[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
        tx = np.cross(up, avg_n)
        tx /= max(1e-12, float(np.linalg.norm(tx)))
        ty = np.cross(avg_n, tx)

        pts = np.concatenate([tris[i]["p"] for i in tids], axis=0)
        us, vs = pts @ tx, pts @ ty
        u0, u1 = float(us.min()), float(us.max())
        v0, v1 = float(vs.min()), float(vs.max())
        w_m, h_m = max(1e-3, u1 - u0), max(1e-3, v1 - v0)
        rot90 = h_m > w_m * 1.4
        scale_mul = 1.0 if is_seen else 0.22
        charts.append({
            "tids": tids, "tx": tx, "ty": ty, "u0": u0, "v0": v0,
            "w_m": (h_m if rot90 else w_m) * scale_mul,
            "h_m": (w_m if rot90 else h_m) * scale_mul,
            "rot90": rot90, "scale_mul": scale_mul, "seen": is_seen,
        })

    charts.sort(key=lambda c: (-c["h_m"], -c["w_m"]))

    def try_pack(px_per_m: float):
        x, y, row_h = pad_px, pad_px, 0
        out = []
        for c in charts:
            cw = max(2, int(math.ceil(c["w_m"] * px_per_m)))
            ch = max(2, int(math.ceil(c["h_m"] * px_per_m)))
            if cw + 2 * pad_px > atlas_size or ch + 2 * pad_px > atlas_size:
                return None
            if x + cw + pad_px > atlas_size:
                x = pad_px
                y += row_h + pad_px
                row_h = 0
            if y + ch + pad_px > atlas_size:
                return None
            out.append((x, y, cw, ch))
            x += cw + pad_px
            if ch > row_h:
                row_h = ch
        return out

    lo, hi = 2.0, 900.0
    best_s, best_p = lo, None
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        p = try_pack(mid)
        if p is not None:
            best_s, best_p = mid, p
            lo = mid
        else:
            hi = mid
    assert best_p is not None, "Visibility-weighted UV pack failed"

    for c, (px, py, cw, ch) in zip(charts, best_p):
        tx, ty, u0, v0, rot90, sm = c["tx"], c["ty"], c["u0"], c["v0"], c["rot90"], c["scale_mul"]
        for ti in c["tids"]:
            p = tris[ti]["p"]
            lu = ((p @ tx) - u0) * sm
            lv = ((p @ ty) - v0) * sm
            if rot90:
                lu, lv = lv, lu
            u = (px + lu * best_s) / atlas_size
            v = (py + lv * best_s) / atlas_size
            tris[ti]["uv"] = np.stack([u, v], axis=-1)
    return best_s


def unwrap_mesh_xatlas(
    verts_or_mesh,
    faces: np.ndarray | None = None,
    *,
    normals: np.ndarray | None = None,
    atlas_size: int = 2048,
    pad_px: int = 4,
    seen: np.ndarray | None = None,
) -> dict:
    """Conformal UV unwrapping using `xatlas`.

    Supports both:
      - `unwrap_mesh_xatlas(verts, faces)` where `verts` is `(V, 3)` and `faces` is `(F, 3)`.
      - `unwrap_mesh_xatlas(mesh)` where `mesh` is a list of baker triangle dicts (`opaque_tris`),
        a dict with `vertices`/`faces`, or an object with `.vertices`/`.faces`.
    """
    if xatlas is None:
        raise ImportError("xatlas is not installed in the current Python environment")

    tris_list = None
    if faces is None:
        if isinstance(verts_or_mesh, list):
            tris_list = verts_or_mesh
            if len(tris_list) == 0:
                return {
                    "vmapping": np.zeros(0, dtype=np.uint32),
                    "indices": np.zeros((0, 3), dtype=np.uint32),
                    "uvs": np.zeros((0, 2), dtype=np.float32),
                    "tri_uvs": np.zeros((0, 3, 2), dtype=np.float32),
                    "width": atlas_size,
                    "height": atlas_size,
                    "chart_count": 0,
                    "px_per_m": 0.0,
                    "utilization": 0.0,
                }
            # Weld coincident vertices within each (part_id, slot, seen) group so xatlas gets connected
            # manifold shells while preserving strict material-slot isolation and optional visibility scaling.
            vert_map: dict[tuple, int] = {}
            verts_buf: list[np.ndarray] = []
            faces_buf: list[tuple[int, int, int]] = []
            for ti, tr in enumerate(tris_list):
                is_seen = bool(seen[ti]) if (seen is not None and len(seen) == len(tris_list)) else True
                s_mul = 1.0 if is_seen else 0.35
                gkey = (tr.get("part_id", "part"), tr.get("slot", "default"), is_seen)
                fidx = []
                for p in tr["p"]:
                    qkey = (gkey, int(round(float(p[0]) * 1e5)), int(round(float(p[1]) * 1e5)), int(round(float(p[2]) * 1e5)))
                    vi = vert_map.get(qkey)
                    if vi is None:
                        vi = len(verts_buf)
                        vert_map[qkey] = vi
                        verts_buf.append(np.asarray(p, dtype=np.float32) * s_mul)
                    fidx.append(vi)
                faces_buf.append((fidx[0], fidx[1], fidx[2]))
            verts_arr = np.asarray(verts_buf, dtype=np.float32)
            faces_arr = np.asarray(faces_buf, dtype=np.uint32)
        elif isinstance(verts_or_mesh, dict):
            verts_arr = np.asarray(verts_or_mesh["vertices"], dtype=np.float32)
            faces_arr = np.asarray(verts_or_mesh["faces"], dtype=np.uint32)
        elif hasattr(verts_or_mesh, "vertices") and hasattr(verts_or_mesh, "faces"):
            verts_arr = np.asarray(verts_or_mesh.vertices, dtype=np.float32)
            faces_arr = np.asarray(verts_or_mesh.faces, dtype=np.uint32)
        else:
            raise TypeError("Expected (verts, faces) or a mesh (tris list / dict / object with .vertices and .faces)")
    else:
        verts_arr = np.asarray(verts_or_mesh, dtype=np.float32)
        faces_arr = np.asarray(faces, dtype=np.uint32)

    verts_arr = np.ascontiguousarray(verts_arr.reshape(-1, 3), dtype=np.float32)
    faces_arr = np.ascontiguousarray(faces_arr.reshape(-1, 3), dtype=np.uint32)

    atlas = xatlas.Atlas()
    if normals is not None:
        n_arr = np.ascontiguousarray(np.asarray(normals, dtype=np.float32).reshape(-1, 3))
        atlas.add_mesh(verts_arr, faces_arr, n_arr)
    else:
        atlas.add_mesh(verts_arr, faces_arr)

    chart_opts = xatlas.ChartOptions()
    pack_opts = xatlas.PackOptions()
    pack_opts.resolution = int(atlas_size)
    pack_opts.padding = int(pad_px)
    pack_opts.bilinear = True
    pack_opts.rotate_charts = True
    atlas.generate(chart_options=chart_opts, pack_options=pack_opts)

    vmapping, indices, uvs = atlas.get_mesh(0)
    uvs = np.asarray(uvs, dtype=np.float32).copy()
    indices = np.asarray(indices, dtype=np.uint32).reshape(-1, 3)

    # Convert xatlas UVs (normalized to atlas.width x atlas.height) into isotropic square [0, 1]^2 atlas coords
    aw = max(1, int(atlas.width))
    ah = max(1, int(atlas.height))
    max_dim = max(aw, ah)
    uvs[:, 0] = np.clip(uvs[:, 0] * (aw / float(max_dim)), 0.0, 1.0)
    uvs[:, 1] = np.clip(uvs[:, 1] * (ah / float(max_dim)), 0.0, 1.0)
    tri_uvs = uvs[indices]

    tpu = float(getattr(atlas, "texels_per_unit", 0.0) or 0.0)
    if tpu > 1e-6:
        px_per_m = tpu * (float(atlas_size) / float(max_dim))
    else:
        # Fallback estimate from UV area vs 3D area
        p0 = verts_arr[faces_arr[:, 0]]
        a3d = 0.5 * np.linalg.norm(np.cross(verts_arr[faces_arr[:, 1]] - p0, verts_arr[faces_arr[:, 2]] - p0), axis=-1)
        uv0 = tri_uvs[:, 0]
        e1, e2 = tri_uvs[:, 1] - uv0, tri_uvs[:, 2] - uv0
        a2d = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) * (atlas_size * atlas_size)
        px_per_m = float(np.sqrt(max(1e-6, float(a2d.sum()) / max(1e-9, float(a3d.sum())))))

    util_raw = getattr(atlas, "utilization", None)
    if isinstance(util_raw, (int, float)):
        utilization = float(util_raw)
    elif util_raw is not None and len(util_raw) > 0:
        utilization = float(util_raw[0])
    else:
        utilization = 0.0

    if tris_list is not None:
        for ti in range(len(tris_list)):
            tris_list[ti]["uv"] = tri_uvs[ti].astype(np.float64)

    return {
        "vmapping": vmapping,
        "indices": indices,
        "uvs": uvs,
        "tri_uvs": tri_uvs,
        "width": aw,
        "height": ah,
        "chart_count": int(atlas.chart_count),
        "px_per_m": float(px_per_m),
        "utilization": utilization,
    }


def preserve_existing_uvs(tris: list[dict], atlas_size: int = 2048) -> float:
    """Validate and preserve pre-authored TEXCOORD_0 UVs (e.g. from Blender seam-aware unwrap).

    Returns estimated texel density in pixels per meter. Raises ValueError if any triangle
    is missing `uv` or if total UV area is degenerate.
    """
    if not tris:
        return 0.0
    total_a3d = 0.0
    total_auv = 0.0
    for tr in tris:
        uv = tr.get("uv")
        if uv is None:
            raise ValueError("Input GLB is missing TEXCOORD_0 on one or more opaque triangles")
        uv_arr = np.asarray(uv, dtype=np.float32)
        if uv_arr.shape != (3, 2) or not np.all(np.isfinite(uv_arr)):
            raise ValueError("Invalid non-finite TEXCOORD_0 UV coordinates")
        uv_arr = np.clip(uv_arr, 0.0, 1.0)
        tr["uv"] = uv_arr
        e1 = uv_arr[1] - uv_arr[0]
        e2 = uv_arr[2] - uv_arr[0]
        auv = 0.5 * abs(float(e1[0] * e2[1] - e1[1] * e2[0]))
        total_auv += auv
        total_a3d += float(tr["area"])
    if total_auv <= 1e-8:
        raise ValueError("Preserved TEXCOORD_0 UVs have zero surface area")
    return float(math.sqrt(total_auv / max(total_a3d, 1e-8)) * float(atlas_size))


def pack_xatlas_charts(tris: list[dict], seen: np.ndarray | None = None, atlas_size: int = 2048, pad_px: int = 4) -> float:
    """Conformal `xatlas` UV pack for baker triangle list, with graceful fallback to planar shelf-packing."""
    if xatlas is None:
        return pack_visibility_weighted_charts(tris, seen if seen is not None else np.ones(len(tris), dtype=bool), atlas_size, pad_px)
    res = unwrap_mesh_xatlas(tris, atlas_size=atlas_size, pad_px=pad_px, seen=seen)
    return float(res["px_per_m"])


def mrf_smooth_labels(weights: np.ndarray, rgbs: np.ndarray, cov: np.ndarray, iters: int = 8) -> np.ndarray:
    """Fast vectorized ICM Markov Random Field view-label solver on 512x512 proxy grid -> clean single-winner seams!"""
    # weights: (V, S, S), rgbs: (V, S, S, 3), cov: (S, S) bool
    V, H, W = weights.shape
    labels = np.argmax(weights, axis=0).astype(np.int16)
    has_any = weights.max(axis=0) > 1e-6
    labels[~has_any] = -1

    # Unary cost: -log(normalized_weight + eps)
    w_max = np.maximum(weights.max(axis=0, keepdims=True), 1e-6)
    unary = -np.log(np.clip(weights / w_max, 1e-4, 1.0))  # (V, H, W)

    # Checkerboard red-black ICM iterations -> rapid global seam smoothing!
    yy, xx = np.indices((H, W))
    parities = [((yy + xx) & 1) == 0, ((yy + xx) & 1) == 1]

    for _ in range(iters):
        for pm in parities:
            active = pm & has_any
            # Pairwise Potts penalty = sum over 4 neighbors with different label, weighted by (0.45 + 2.0 * rgb_diff)
            best_cost = np.full((H, W), 1e9, dtype=np.float32)
            best_lbl = labels.copy()
            for v in range(V):
                cost = unary[v].copy()
                # Neighbors: up, down, left, right
                for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    nb_lbl = np.roll(labels, (dy, dx), axis=(0, 1))
                    nb_valid = (nb_lbl >= 0) & np.roll(has_any, (dy, dx), axis=(0, 1))
                    diff_lbl = nb_valid & (nb_lbl != v)
                    if diff_lbl.any():
                        # Discrepancy between candidate view v and neighbor's current RGB -> cuts snap to matching mortar/edges!
                        nb_rgb = np.roll(rgbs[v], (dy, dx), axis=(0, 1))
                        c_dist = np.linalg.norm(rgbs[v] - nb_rgb, axis=-1)
                        cost += np.where(diff_lbl, 0.65 + 1.8 * c_dist, 0.0)
                better = active & (weights[v] > 1e-6) & (cost < best_cost)
                best_cost[better] = cost[better]
                best_lbl[better] = v
            labels[active] = best_lbl[active]
    return labels


def _srgb_to_linear(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.04045, x / 12.92, np.power((x + 0.055) / 1.055, 2.4))


def _linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(x, 1.0 / 2.4) - 0.055)


def solve_screened_poisson_float32(
    atlas_rgb: np.ndarray,
    label_map: np.ndarray,
    valid_mask: np.ndarray,
    alpha: float = 0.08,
    *,
    linear_light: bool = True,
    rtol: float = 1e-5,
    maxiter: int = 500,
) -> np.ndarray:
    """Exact sparse linear Screened-Poisson seam blender in linear float32/float64 (zero 8-bit quantization).

    Solves the 5-point discrete Screened-Poisson system per channel over valid pixels:
        (alpha * I + L) u = alpha * f + div(g_seam_zero)
    Equivalently, for offset delta = u - f:
        (alpha * I + L) delta = sum_{q in N(p), label[p] != label[q]} (f_q - f_p)
    where gradients across seam boundaries are zeroed while interior same-view gradients are preserved 100% verbatim.
    Uses `scipy.sparse.linalg.spsolve` on small domains and Jacobi-preconditioned `cg` on large atlases.
    """
    H, W = valid_mask.shape
    f_in = np.asarray(atlas_rgb, dtype=np.float32)
    valid = np.asarray(valid_mask, dtype=bool) & (np.asarray(label_map) >= 0)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return f_in.copy()

    # Check whether any seam edges exist among valid 4-connected neighbors
    h_valid = valid[:, :-1] & valid[:, 1:]
    v_valid = valid[:-1, :] & valid[1:, :]
    h_seam = h_valid & (label_map[:, :-1] != label_map[:, 1:])
    v_seam = v_valid & (label_map[:-1, :] != label_map[1:, :])
    if not (h_seam.any() or v_seam.any()):
        return f_in.copy()

    # Compact 0..N-1 indexing over valid texels (natural Neumann boundary at UV chart gutters)
    vid = np.full((H, W), -1, dtype=np.int32)
    vid[valid] = np.arange(n_valid, dtype=np.int32)

    u_h = vid[:, :-1][h_valid]
    v_h = vid[:, 1:][h_valid]
    u_v = vid[:-1, :][v_valid]
    v_v = vid[1:, :][v_valid]

    rows = np.concatenate([u_h, v_h, u_v, v_v])
    cols = np.concatenate([v_h, u_h, v_v, u_v])
    off_vals = np.full(len(rows), -1.0, dtype=np.float64)
    deg = np.bincount(rows, minlength=n_valid).astype(np.float64)
    diag_idx = np.arange(n_valid, dtype=np.int32)
    diag_vals = deg + float(alpha)

    A = sparse.csr_matrix(
        (np.concatenate([off_vals, diag_vals]), (np.concatenate([rows, diag_idx]), np.concatenate([cols, diag_idx]))),
        shape=(n_valid, n_valid),
        dtype=np.float64,
    )

    # Convert to linear light (float64 for exact sparse solve, zero quantization)
    f_lin = _srgb_to_linear(f_in.astype(np.float64)) if linear_light else f_in.astype(np.float64)
    f_flat = f_lin[valid]  # (N, C)
    if f_flat.ndim == 1:
        f_flat = f_flat[:, None]
    n_ch = f_flat.shape[1]

    # Build RHS: sum over seam neighbors (f_q - f_p)
    rhs = np.zeros((n_valid, n_ch), dtype=np.float64)
    if h_seam.any():
        uhs = vid[:, :-1][h_seam]
        vhs = vid[:, 1:][h_seam]
        diff = f_flat[vhs] - f_flat[uhs]
        np.add.at(rhs, uhs, diff)
        np.add.at(rhs, vhs, -diff)
    if v_seam.any():
        uvs = vid[:-1, :][v_seam]
        vvs = vid[1:, :][v_seam]
        diff = f_flat[vvs] - f_flat[uvs]
        np.add.at(rhs, uvs, diff)
        np.add.at(rhs, vvs, -diff)

    if n_valid <= 25_000:
        delta_flat = sparse_spsolve(A.tocsc(), rhs)
        if delta_flat.ndim == 1:
            delta_flat = delta_flat[:, None]
    else:
        M_inv = sparse.diags(1.0 / np.maximum(diag_vals, 1e-12), format="csr")
        delta_flat = np.zeros_like(rhs)
        for ch in range(n_ch):
            sol_c, _ = sparse_cg(A, rhs[:, ch], M=M_inv, rtol=rtol, maxiter=maxiter)
            delta_flat[:, ch] = sol_c

    u_flat = np.clip(f_flat + delta_flat, 0.0, 1.0)
    out = f_in.copy()
    if linear_light:
        u_out = _linear_to_srgb(u_flat).astype(np.float32)
    else:
        u_out = u_flat.astype(np.float32)
    out[valid] = u_out[:, 0] if f_in.ndim == 2 else u_out
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def blend_atlas_screened_poisson_float32(
    atlas_rgb: np.ndarray,
    label_map: np.ndarray,
    valid_mask: np.ndarray,
    alpha: float = 0.08,
) -> np.ndarray:
    """Zero out gradients across view-label seam boundaries and solve exact Screened-Poisson per channel in float32 linear space."""
    return solve_screened_poisson_float32(atlas_rgb, label_map, valid_mask, alpha=alpha, linear_light=True)


def screened_poisson_stitch(
    albedo: np.ndarray,
    labels: np.ndarray,
    cov: np.ndarray,
    view_rgbs: np.ndarray | None = None,
    iters: int = 36,
    solver: str = "sparse",
    alpha: float = 0.08,
) -> np.ndarray:
    """Screened-Poisson seam stitcher: exact float32 sparse solver (`solver='sparse'`) or legacy 512² Jacobi (`solver='jacobi'`)."""
    if solver != "jacobi":
        return blend_atlas_screened_poisson_float32(albedo, labels, cov, alpha=alpha)

    # Legacy 1/4-res 512x512 36-iter 8-bit Jacobi path (kept for A/B comparison via --poisson-solver jacobi)
    H, W = cov.shape
    S = 512
    step = max(1, H // S)
    alb_s = albedo[::step, ::step].astype(np.float32)
    lbl_s = labels[::step, ::step]
    cov_s = cov[::step, ::step] & (lbl_s >= 0)
    hs, ws = cov_s.shape

    delta = np.zeros((hs, ws, 3), dtype=np.float32)
    screen_lambda = 0.035

    for _ in range(iters):
        acc = np.zeros_like(delta)
        cnt = np.full((hs, ws), screen_lambda, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nb_cov = np.roll(cov_s, (dy, dx), axis=(0, 1))
            nb_lbl = np.roll(lbl_s, (dy, dx), axis=(0, 1))
            nb_del = np.roll(delta, (dy, dx), axis=(0, 1))
            nb_alb = np.roll(alb_s, (dy, dx), axis=(0, 1))
            valid_e = cov_s & nb_cov
            is_seam = valid_e & (nb_lbl != lbl_s)
            target = np.where(is_seam[..., None], nb_del + 0.5 * (nb_alb - alb_s), nb_del)
            acc += np.where(valid_e[..., None], target, 0.0)
            cnt += valid_e.astype(np.float32)
        delta = np.where(cov_s[..., None], acc / cnt[..., None], 0.0)

    delta_clip = np.clip(delta, -0.25, 0.25)
    d_img = Image.fromarray(np.clip((delta_clip * 2.0 + 0.5) * 255.0, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR)
    d_hi = (np.asarray(d_img, dtype=np.float32) / 255.0 - 0.5) * 0.5
    return np.clip(albedo + d_hi * cov[..., None], 0.0, 1.0)


def intrinsic_delight(albedo: np.ndarray, nrm_map: np.ndarray, cov_map: np.ndarray, slot_map: np.ndarray, n_slots: int) -> tuple[np.ndarray, float]:
    """Potemkin uv-refine intrinsic delighting: regress out baked directional shading against [1, nx, ny, nz] per slot."""
    out = albedo.copy()
    corr_before = []
    for sid in range(n_slots):
        m = (cov_map > 0) & (slot_map == sid)
        if m.sum() < 400:
            continue
        rgb = out[m]
        lum = 0.299 * rgb[:, 0] + 0.587 * rgb[:, 1] + 0.114 * rgb[:, 2]
        log_l = np.log(np.maximum(lum, 0.02))
        n = nrm_map[m]
        # Only delight when slot actually spans multiple face orientations (e.g. walls/roofs)
        if np.std(n, axis=0).sum() < 0.15:
            continue
        A = np.concatenate([np.ones((len(n), 1), dtype=np.float32), n], axis=1)
        coef, _, _, _ = np.linalg.lstsq(A, log_l, rcond=None)
        pred_dir = n @ coef[1:]  # directional shading component (zero-mean shift)
        pred_dir -= np.mean(pred_dir)
        # Strength 0.72 removes harsh baked sun/sky gradients without washing out true material contrast
        gain = np.exp(-0.72 * np.clip(pred_dir, -0.45, 0.45))
        corr_before.append(float(np.std(pred_dir)))
        out[m] = np.clip(rgb * gain[:, None], 0.0, 1.0)
    return out, (round(float(np.mean(corr_before)), 3) if corr_before else 0.0)


def _measure_seam_step(albedo: np.ndarray, assigned_lbl: np.ndarray, painted_mask: np.ndarray) -> float:
    """Mean RGB L2 step across MRF label seam boundaries (lower = smoother view transitions)."""
    h_seam = (assigned_lbl[:, 1:] != assigned_lbl[:, :-1]) & painted_mask[:, 1:] & painted_mask[:, :-1]
    v_seam = (assigned_lbl[1:, :] != assigned_lbl[:-1, :]) & painted_mask[1:, :] & painted_mask[:-1, :]
    diffs = []
    if h_seam.any():
        diffs.append(np.linalg.norm(albedo[:, 1:][h_seam] - albedo[:, :-1][h_seam], axis=-1))
    if v_seam.any():
        diffs.append(np.linalg.norm(albedo[1:, :][v_seam] - albedo[:-1, :][v_seam], axis=-1))
    if not diffs:
        return 0.0
    return round(float(np.mean(np.concatenate(diffs))), 4)


def fuse_worldtrace_field_landmark(
    landmark_albedo: np.ndarray,
    assigned_lbl: np.ndarray,
    painted_mask: np.ndarray,
    per_view_samples: list,
    view_admitted: list[bool],
    ys: np.ndarray,
    xs: np.ndarray,
    tslots: np.ndarray,
    nrm_map: np.ndarray,
    slot_map: np.ndarray,
    slot_names: list[str],
    mrf_rgb: np.ndarray,
    *,
    poisson_solver: str = "sparse",
    poisson_alpha: float = 0.08,
    material_map: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """WorldTrace Combined `Field + Landmark` UV Projection:
    - Landmark writer: verbatim MRF single-winner + Screened-Poisson low-frequency seam stitch
      (100% sharp on high-frequency lettering, mullions, normal creases, and cross-view disagreements).
    - Field writer: canonical per-slot lighting-normalized multi-view weighted average across
      admitted overlapping views (suppresses per-view noise & directional shading seams on smooth walls/roofs).
    - Per-texel Salience Gate α_landmark ∈ [0, 1] routes detail/disagreement texels to verbatim Landmark
      and smooth multi-view redundant texels to canonical Field.
    """
    H, W = painted_mask.shape
    seam_before = _measure_seam_step(landmark_albedo, assigned_lbl, painted_mask)

    # 1. Compute canonical per-slot global median RGB across all admitted view samples
    n_slots = max(1, len(slot_names))
    slot_global_med = np.full((n_slots, 3), 0.5, dtype=np.float32)
    slot_samples_all: list[list[np.ndarray]] = [[] for _ in range(n_slots)]
    for vi, samp in enumerate(per_view_samples):
        if samp is None or not view_admitted[vi]:
            continue
        idx_v, cols, _ = samp
        s_v = tslots[idx_v]
        for sid in range(n_slots):
            m = s_v == sid
            if m.sum() >= 60:
                slot_samples_all[sid].append(cols[m][:: max(1, int(m.sum() // 2000))])
    for sid in range(n_slots):
        if slot_samples_all[sid]:
            slot_global_med[sid] = np.median(np.concatenate(slot_samples_all[sid], axis=0), axis=0)

    # 2. Accumulate canonical lighting-normalized Field average & cross-view RGB std across admitted views
    field_num = np.zeros((H, W, 3), dtype=np.float32)
    field_sq = np.zeros((H, W, 3), dtype=np.float32)
    field_den = np.zeros((H, W), dtype=np.float32)
    view_cnt = np.zeros((H, W), dtype=np.uint8)

    for vi, samp in enumerate(per_view_samples):
        if samp is None or not view_admitted[vi]:
            continue
        idx_v, cols, w = samp
        ay, ax = ys[idx_v], xs[idx_v]
        s_v = tslots[idx_v]
        norm_cols = cols.copy()
        for sid in range(n_slots):
            m = s_v == sid
            if m.sum() >= 120:
                v_med = np.median(cols[m], axis=0)
                gain = np.clip(slot_global_med[sid] / np.maximum(v_med, 0.04), 0.75, 1.35)
                norm_cols[m] = np.clip(cols[m] * gain[None, :], 0.0, 1.0)
        field_num[ay, ax] += norm_cols * w[:, None]
        field_sq[ay, ax] += (norm_cols * norm_cols) * w[:, None]
        field_den[ay, ax] += w
        view_cnt[ay, ax] += 1

    has_multi = painted_mask & (view_cnt >= 2) & (field_den > 1e-6)
    field_albedo = landmark_albedo.copy()
    view_std = np.zeros((H, W), dtype=np.float32)
    if has_multi.any():
        mu = field_num[has_multi] / field_den[has_multi, None]
        ex2 = field_sq[has_multi] / field_den[has_multi, None]
        var = np.maximum(0.0, ex2 - mu * mu)
        field_albedo[has_multi] = np.clip(mu, 0.0, 1.0)
        view_std[has_multi] = np.sqrt(np.sum(var, axis=-1))

    # 3. Compute per-texel Salience Gate α_landmark ∈ [0, 1] on pre-stitch Landmark RGB
    lum = (0.299 * landmark_albedo[..., 0] + 0.587 * landmark_albedo[..., 1] + 0.114 * landmark_albedo[..., 2]).astype(np.float32)
    photo_gx = np.zeros((H, W), dtype=np.float32)
    photo_gy = np.zeros((H, W), dtype=np.float32)
    photo_gx[:, 1:-1] = np.abs(lum[:, 2:] - lum[:, :-2]) * 0.5
    photo_gy[1:-1, :] = np.abs(lum[2:, :] - lum[:-2, :]) * 0.5
    photo_grad = np.sqrt(photo_gx * photo_gx + photo_gy * photo_gy)

    nrm_gx = np.zeros((H, W), dtype=np.float32)
    nrm_gy = np.zeros((H, W), dtype=np.float32)
    nrm_gx[:, 1:-1] = np.linalg.norm(nrm_map[:, 2:, :] - nrm_map[:, :-2, :], axis=-1) * 0.5
    nrm_gy[1:-1, :] = np.linalg.norm(nrm_map[2:, :, :] - nrm_map[:-2, :, :], axis=-1) * 0.5
    nrm_crease = np.sqrt(nrm_gx * nrm_gx + nrm_gy * nrm_gy)

    # Slot-based Landmark prior from resolved material profiles (signage, emissives, metalwork, trims stay crisp!)
    slot_prior = np.zeros((H, W), dtype=np.float32)
    for sid, sname in enumerate(slot_names):
        prof, _ = resolve_material_profile(sname, material_map)
        lp = float(prof.get("landmark_prior", 0.0))
        if lp > 0.0:
            slot_prior[slot_map == sid] = lp

    salience = 2.4 * photo_grad + 0.85 * nrm_crease + 3.2 * view_std + slot_prior
    t = np.clip((salience - 0.14) / (0.42 - 0.14), 0.0, 1.0)
    alpha_lm = t * t * (3.0 - 2.0 * t)
    # Smoothly feather the Field blend weight along `has_multi` edges (3x3 box pass) so
    # multi-view -> single-view transitions inside a chart never introduce a 1-texel cliff.
    field_w = np.where(has_multi, 1.0 - alpha_lm, 0.0).astype(np.float32)
    if has_multi.any():
        pad_fw = np.pad(field_w, 1, mode="edge")
        fw_blur = (
            pad_fw[:-2, :-2] + pad_fw[:-2, 1:-1] + pad_fw[:-2, 2:]
            + pad_fw[1:-1, :-2] + pad_fw[1:-1, 1:-1] + pad_fw[1:-1, 2:]
            + pad_fw[2:, :-2] + pad_fw[2:, 1:-1] + pad_fw[2:, 2:]
        ) / 9.0
        field_w = np.where(has_multi, np.minimum(field_w, fw_blur), 0.0).astype(np.float32)
    alpha_lm = (1.0 - field_w).astype(np.float32)

    albedo_pre_stitch = np.where(
        painted_mask[..., None],
        alpha_lm[..., None] * landmark_albedo + field_w[..., None] * field_albedo,
        landmark_albedo,
    )

    # 4. Run Screened-Poisson seam stitch AFTER Field+Landmark fusion so every MRF label boundary
    # (including Landmark <-> Field transitions) receives exact linear-light gradient continuity
    # in a single solve with zero post-stitch tone-step regression.
    albedo_fused = screened_poisson_stitch(
        albedo_pre_stitch,
        assigned_lbl,
        painted_mask,
        mrf_rgb,
        iters=36,
        solver=poisson_solver,
        alpha=poisson_alpha,
    )

    seam_after = _measure_seam_step(albedo_fused, assigned_lbl, painted_mask)

    # Measure high-frequency Laplacian sharpness retention on Landmark texels (1.0 = zero ghosting!)
    lm_sel = painted_mask & (alpha_lm >= 0.75)
    sharp_ret = 1.0
    if lm_sel[1:-1, 1:-1].sum() > 200:
        lap_ref = np.abs(4.0 * lum[1:-1, 1:-1] - lum[:-2, 1:-1] - lum[2:, 1:-1] - lum[1:-1, :-2] - lum[1:-1, 2:])
        lum_f = (0.299 * albedo_fused[..., 0] + 0.587 * albedo_fused[..., 1] + 0.114 * albedo_fused[..., 2]).astype(np.float32)
        lap_fus = np.abs(4.0 * lum_f[1:-1, 1:-1] - lum_f[:-2, 1:-1] - lum_f[2:, 1:-1] - lum_f[1:-1, :-2] - lum_f[1:-1, 2:])
        m_in = lm_sel[1:-1, 1:-1]
        ref_e = float(np.mean(lap_ref[m_in]))
        fus_e = float(np.mean(lap_fus[m_in]))
        sharp_ret = round(float(fus_e / max(ref_e, 1e-6)), 3)

    painted_cnt = max(1, int(painted_mask.sum()))
    field_pct = round(float(((1.0 - alpha_lm)[painted_mask]).mean() * 100.0), 1)
    landmark_pct = round(100.0 - field_pct, 1)
    multi_pct = round(float(has_multi.sum() * 100.0 / painted_cnt), 1)

    stats = {
        "landmarkTexelPct": landmark_pct,
        "fieldTexelPct": field_pct,
        "multiViewOverlapPct": multi_pct,
        "seamStepBefore": seam_before,
        "seamStepAfter": seam_after,
        "landmarkSharpnessRetention": sharp_ret,
    }
    return np.clip(albedo_fused, 0.0, 1.0), alpha_lm, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--details", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--atlas", type=int, default=2048)
    ap.add_argument("--bison-gate", action="store_true", help="Run on-the-fly baseten/bison-1 admission gate if views.json lacks bisonAdmission")
    ap.add_argument("--no-field-fusion", action="store_true", help="Disable WorldTrace Field+Landmark fusion (pure MRF Landmark ablation)")
    ap.add_argument("--no-edge-guard", action="store_true", help="do not down-weight projections near silhouette/occlusion edges")
    ap.add_argument("--no-view-color-match", action="store_true", help="do not match each view's colour to the cross-view consensus per material")
    ap.add_argument("--no-consistency", action="store_true", help="keep projections where the views disagree (ghosts of painted features the geometry lacks)")
    ap.add_argument("--consistency-thr", type=float, default=0.30, help="RGB distance between views' local colour above which a texel counts as inconsistent")
    ap.add_argument("--flat-fill", action="store_true", help="fill unseen texels with one median colour per material (old behaviour)")
    ap.add_argument("--legacy-silhouette", action="store_true", help="old weighting and bbox snap from the backdrop-threshold silhouette IoU (A/B only)")
    ap.add_argument("--no-mapanything", action="store_true", help="ignore MapAnything maps even when present (exact v2 bake)")
    ap.add_argument("--ma-conf-floor", type=float, default=0.03, help="v3: weight multiplier kept for unconfirmed pixels so texels only they see still get paint")
    ap.add_argument("--micro-grain-mm", type=float, default=0.8, help="v3: peak luminance micro-grain folded into the metric height")
    ap.add_argument("--bake-glass", action="store_true", help="Bake glass slot triangles into the opaque UV atlas with glossy PBR sheen")
    ap.add_argument(
        "--uv-mode",
        choices=("xatlas", "planar", "preserve"),
        default="xatlas",
        help="UV unwrapping mode: conformal xatlas (default), legacy planar shelf-packing, or preserve existing GLB TEXCOORD_0 (e.g. Blender seam-aware unwrap)",
    )
    ap.add_argument("--external-ao", default=None, help="Optional UV0-aligned cavity AO PNG (e.g. Cycles-baked in Blender) to fuse into orm.png")
    ap.add_argument("--external-normal", default=None, help="Optional UV0-aligned tangent-space normal PNG (e.g. Cycles-baked in Blender) to whiteout-blend with relief normals")
    ap.add_argument("--poisson-solver", choices=("sparse", "jacobi"), default="sparse", help="Screened-Poisson seam solver: exact float32 sparse linear (default) or legacy 512² 8-bit Jacobi")
    ap.add_argument("--material-map", default=None, help="Optional JSON file mapping material slot names to MATERIAL_PROFILES names or PBR override dicts")
    args = ap.parse_args()

    material_map = load_material_map(args.material_map)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    views_dir = Path(args.views_dir)

    manifest = json.loads((views_dir / "views.json").read_text())
    views = manifest["views"]
    view_slot_names = [s.lower() for s in manifest.get("slotNames", [])]

    # Optional on-the-fly baseten/bison-1 pre-projection admission gate if requested and not already present
    if args.bison_gate:
        try:
            from bison_gate import evaluate_painted_view_admission
            for v in views:
                if not v.get("bisonAdmission"):
                    clay_p = views_dir / v["clay"]
                    paint_p = views_dir / v["painted"]
                    if clay_p.exists() and paint_p.exists():
                        v["bisonAdmission"] = evaluate_painted_view_admission(
                            clay_p, paint_p, view_id=v["id"], asset_name=views_dir.parent.parent.name,
                        )
        except Exception as e:
            print(f"[bake_v2 bison-gate warn] {e}")

    opaque_tris, glass_tris = parse_glb(Path(args.glb))
    if args.bake_glass and glass_tris:
        opaque_tris = opaque_tris + glass_tris
        glass_tris = []
    seen_tris = mark_seen_triangles(opaque_tris, views, views_dir)
    uv_mode_used = args.uv_mode
    if args.uv_mode == "preserve":
        try:
            px_per_m = preserve_existing_uvs(opaque_tris, args.atlas)
        except Exception as e:
            print(f"[bake_v2 preserve-uv fallback -> xatlas] {e}")
            if xatlas is not None:
                try:
                    uv_mode_used = "xatlas"
                    px_per_m = pack_xatlas_charts(opaque_tris, seen_tris, args.atlas)
                except Exception as e2:
                    print(f"[bake_v2 xatlas fallback -> planar] {e2}")
                    uv_mode_used = "planar"
                    px_per_m = pack_visibility_weighted_charts(opaque_tris, seen_tris, args.atlas)
            else:
                uv_mode_used = "planar"
                px_per_m = pack_visibility_weighted_charts(opaque_tris, seen_tris, args.atlas)
    elif args.uv_mode == "xatlas" and xatlas is not None:
        try:
            px_per_m = pack_xatlas_charts(opaque_tris, seen_tris, args.atlas)
        except Exception as e:
            print(f"[bake_v2 xatlas fallback -> planar] {e}")
            uv_mode_used = "planar"
            px_per_m = pack_visibility_weighted_charts(opaque_tris, seen_tris, args.atlas)
    else:
        uv_mode_used = "planar"
        px_per_m = pack_visibility_weighted_charts(opaque_tris, seen_tris, args.atlas)
    pos_map, nrm_map, cov_map, slot_map, slot_names = rasterize_atlas_gbuff(opaque_tris, args.atlas)
    slot_profiles = [resolve_material_profile(sname, material_map) for sname in slot_names]

    ys, xs = np.where(cov_map > 0)
    wp = pos_map[ys, xs]
    wn = nrm_map[ys, xs]
    tslots = slot_map[ys, xs]
    wp_h = np.concatenate([wp, np.ones((len(wp), 1), dtype=np.float32)], axis=1)

    V_cnt = len(views)
    # Proxy 512x512 grid for MRF single-winner label solve + per-view sampled RGB/weights
    S = 512
    step = max(1, args.atlas // S)
    mrf_w = np.zeros((V_cnt, args.atlas // step, args.atlas // step), dtype=np.float32)
    mrf_rgb = np.zeros((V_cnt, args.atlas // step, args.atlas // step, 3), dtype=np.float32)

    per_view_samples = []  # store (idx_v, cols, weight) for full-res MRF winner + Field fusion!
    # v3 accumulators (stay empty/zero when no MapAnything maps exist)
    ma_used_views = 0
    ma_noise_mm = None
    ma_h_num = np.zeros((args.atlas, args.atlas), dtype=np.float64)
    ma_h_den = np.zeros((args.atlas, args.atlas), dtype=np.float64)
    ov_shape = (args.atlas // step, args.atlas // step)
    ov = {k: [np.zeros(ov_shape, np.float64), np.zeros(ov_shape + (3,), np.float64), np.zeros(ov_shape + (3,), np.float64), np.zeros(ov_shape, np.int16)] for k in ("raw", "gated")}
    view_ious = []
    view_regs = []
    view_admitted = []
    admitted_ids = []
    rejected_ids = []

    for vi, v in enumerate(views):
        bison_adm = v.get("bisonAdmission") or {}
        is_adm = not (bison_adm.get("ok") and bison_adm.get("admitted") is False)
        bison_w_mul = float(bison_adm.get("viewWeightMul", 1.0)) if bison_adm.get("ok") else 1.0
        bison_w_mul = float(np.clip(bison_w_mul, 0.02, 1.25))
        view_admitted.append(is_adm)
        if is_adm:
            admitted_ids.append(v["id"])
        else:
            rejected_ids.append(v["id"])
        V = np.array(v["viewMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        P = np.array(v["projectionMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        VP = P @ V
        cam_pos = np.array(v["position"], dtype=np.float64)

        G = int(v.get("gbuffSize", 512))
        geo_pos_v = np.frombuffer((views_dir / v["geoPosBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_nrm_v = np.frombuffer((views_dir / v["geoNrmBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_mask_v = geo_nrm_v[..., 3] > 0.5
        has_slot_bin = bool(v.get("geoSlotBin")) and (views_dir / v["geoSlotBin"]).exists()
        geo_slot_v = (
            np.frombuffer((views_dir / v["geoSlotBin"]).read_bytes(), dtype=np.uint8).reshape((G, G))[::-1]
            if has_slot_bin
            else None
        )

        im = Image.open(views_dir / v["painted"]).convert("RGB")
        iw, ih = im.size
        arr = np.asarray(im, dtype=np.float32) / 255.0

        arr_g = np.asarray(im.resize((G, G), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        sky_col = np.median(np.concatenate([arr_g[:16, :16].reshape(-1, 3), arr_g[:16, -16:].reshape(-1, 3)], axis=0), axis=0)
        mv_path = views_dir / v.get("mogeValid", "")
        if mv_path.is_file():
            fg_g = (np.asarray(Image.open(mv_path).convert("L").resize((G, G), Image.Resampling.NEAREST)) > 127)
        else:
            flr_col = np.median(np.concatenate([arr_g[-16:, :16].reshape(-1, 3), arr_g[-16:, -16:].reshape(-1, 3)], axis=0), axis=0)
            d_sky = np.linalg.norm(arr_g - sky_col[None, None, :], axis=-1)
            d_flr = np.linalg.norm(arr_g - flr_col[None, None, :], axis=-1)
            fg_g = np.minimum(d_sky, d_flr) > 0.065
        ys_g = np.where(geo_mask_v.any(axis=1))[0]
        if len(ys_g):
            fg_g[min(G, int(ys_g.max()) + 4):, :] = False
        sil_iou = float((geo_mask_v & fg_g).sum()) / max(1, int((geo_mask_v | fg_g).sum()))
        view_ious.append(round(sil_iou, 3))
        bg_col = sky_col

        H_uv_snap = np.eye(3, dtype=np.float64)
        if args.legacy_silhouette:
            # Bounded Silhouette-BBox Shift/Scale registration (snaps <= 6% drift dead-center!)
            u_scale, v_scale, u_shift, v_shift = 1.0, 1.0, 0.0, 0.0
            gy_i, gx_i = np.where(geo_mask_v)
            fy_i, fx_i = np.where(fg_g)
            if len(gx_i) > 100 and len(fx_i) > 100 and sil_iou >= 0.65:
                gx0, gx1, gy0, gy1 = float(gx_i.min()), float(gx_i.max()), float(gy_i.min()), float(gy_i.max())
                fx0, fx1, fy0, fy1 = float(fx_i.min()), float(fx_i.max()), float(fy_i.min()), float(fy_i.max())
                sx = np.clip((fx1 - fx0) / max(1.0, gx1 - gx0), 0.93, 1.07)
                sy = np.clip((fy1 - fy0) / max(1.0, gy1 - gy0), 0.93, 1.07)
                gcx, gcy = 0.5 * (gx0 + gx1) / G, 0.5 * (gy0 + gy1) / G
                fcx, fcy = 0.5 * (fx0 + fx1) / G, 0.5 * (fy0 + fy1) / G
                if abs(fcx - gcx) < 0.06 and abs(fcy - gcy) < 0.06:
                    u_scale, v_scale = float(sx), float(sy)
                    u_shift, v_shift = float(fcx - gcx * sx), float(fcy - gcy * sy)
            H_uv_snap = np.array([[u_scale, 0.0, u_shift], [0.0, v_scale, v_shift], [0.0, 0.0, 1.0]], dtype=np.float64)
            view_conf = ((sil_iou ** 5) if sil_iou >= 0.68 else (0.02 * (sil_iou ** 3))) * bison_w_mul
            view_regs.append(None)
        else:
            # Paint-to-blockout registration: multi-stage homography/similarity + oriented-edge chamfer.
            reg = preg.score_image(im, geo_mask_v, geo_pos_v[..., 3].astype(np.float64))
            H_uv_snap, snapped = preg.snap_homography(reg, G)
            view_conf = preg.view_weight(reg) * bison_w_mul
            view_regs.append(
                {k: reg.get(k) for k in ("measurable", "score", "aligned", "dx", "dy", "s", "rot_deg", "method")}
                | {"snapped": snapped, "weight": round(view_conf, 4)}
            )

        clip = wp_h @ VP.T
        w_clip = clip[:, 3]
        ndc = clip[:, :3] / np.maximum(w_clip[:, None], 1e-6)
        u_img = ndc[:, 0] * 0.5 + 0.5
        v_img = 0.5 - ndc[:, 1] * 0.5
        in_f = (w_clip > 0.1) & (u_img > 0.015) & (u_img < 0.985) & (v_img > 0.015) & (v_img < 0.985)
        if not in_f.any():
            per_view_samples.append(None)
            continue

        idx_f = np.where(in_f)[0]
        gx = np.clip((u_img[idx_f] * (G - 1)).astype(np.int32), 0, G - 1)
        gy = np.clip((v_img[idx_f] * (G - 1)).astype(np.int32), 0, G - 1)
        buf_d = geo_pos_v[gy, gx, 3]
        td = -(wp_h[idx_f] @ V.T)[:, 2]
        vis = (buf_d > 0.1) & (np.abs(td - buf_d) < 0.14)

        # Upgrade #2: Per-Material-Slot Guard (zero slate-on-plaster bleed across edges!)
        if geo_slot_v is not None and view_slot_names:
            px_sid = geo_slot_v[gy, gx]
            slot_ok = np.ones(len(idx_f), dtype=bool)
            for s_idx, sname in enumerate(slot_names):
                sname_l = sname.lower()
                if sname_l in view_slot_names:
                    expected_id = view_slot_names.index(sname_l) + 1
                    m_s = tslots[idx_f] == s_idx
                    slot_ok[m_s] = (px_sid[m_s] == expected_id)
            vis &= slot_ok

        if not vis.any():
            per_view_samples.append(None)
            continue
        idx_v = idx_f[vis]

        to_cam = cam_pos[None, :] - wp[idx_v]
        dist = np.linalg.norm(to_cam, axis=-1)
        to_cam /= np.maximum(dist[:, None], 1e-6)
        cos_a = np.sum(wn[idx_v] * to_cam, axis=-1)
        front = cos_a > 0.22
        if not front.any():
            per_view_samples.append(None)
            continue
        idx_v = idx_v[front]
        cos_a = cos_a[front]
        dist = dist[front]

        uv_denom = H_uv_snap[2, 0] * u_img[idx_v] + H_uv_snap[2, 1] * v_img[idx_v] + H_uv_snap[2, 2]
        uv_denom = np.where(np.abs(uv_denom) < 1e-6, 1e-6, uv_denom)
        u_reg = np.clip((H_uv_snap[0, 0] * u_img[idx_v] + H_uv_snap[0, 1] * v_img[idx_v] + H_uv_snap[0, 2]) / uv_denom, 0.0, 1.0)
        v_reg = np.clip((H_uv_snap[1, 0] * u_img[idx_v] + H_uv_snap[1, 1] * v_img[idx_v] + H_uv_snap[1, 2]) / uv_denom, 0.0, 1.0)
        px = np.clip(np.round(u_reg * (iw - 1)).astype(np.int32), 0, iw - 1)
        py = np.clip(np.round(v_reg * (ih - 1)).astype(np.int32), 0, ih - 1)
        cols = arr[py, px]

        not_sky = np.linalg.norm(cols - bg_col[None, :], axis=-1) > 0.055
        # Guard dark metallic slots (per MATERIAL_PROFILES / --material-map) against grazing-angle studio backdrop bleed
        is_dark_metal = np.zeros(len(idx_v), dtype=bool)
        for sid, (prof, _) in enumerate(slot_profiles):
            if prof.get("guard_sky_bleed"):
                is_dark_metal |= (tslots[idx_v] == sid)
        if is_dark_metal.any():
            lum_c = 0.299 * cols[:, 0] + 0.587 * cols[:, 1] + 0.114 * cols[:, 2]
            sat_c = np.max(cols, axis=-1) - np.min(cols, axis=-1)
            not_sky &= ~(is_dark_metal & (lum_c > 0.55) & (sat_c < 0.11))
        if not not_sky.any():
            per_view_samples.append(None)
            continue
        idx_v = idx_v[not_sky]
        cols = cols[not_sky]
        weight = (view_conf * (cos_a[not_sky] ** 3.0) / np.maximum(dist[not_sky], 1.0)).astype(np.float32)
        if not args.no_edge_guard:
            eg = edge_guard_map(geo_mask_v, geo_pos_v[..., 3].astype(np.float64))
            egx = np.clip((u_img[idx_v] * (G - 1)).astype(np.int32), 0, G - 1)
            egy = np.clip((v_img[idx_v] * (G - 1)).astype(np.int32), 0, G - 1)
            weight = (weight * eg[egy, egx]).astype(np.float32)

        # v3: gate the projection weight by multi-view confidence (kills occlusion-boundary bleed), and
        # carry the per-pixel metric displacement into UV space with those same weights.
        weight_raw = weight
        ma = None if args.no_mapanything else mm.load_view_maps(views_dir, v)
        if ma is not None:
            ma_used_views += 1
            ma_noise_mm = ma.get("noise_floor_mm")
            gxv = np.clip((u_img[idx_v] * (G - 1)).astype(np.int32), 0, G - 1)
            gyv = np.clip((v_img[idx_v] * (G - 1)).astype(np.int32), 0, G - 1)
            ma_conf = ma["conf"][gyv, gxv]
            weight = (weight * np.maximum(ma_conf, args.ma_conf_floor)).astype(np.float32)
            dlt = ma["delta"][gyv, gxv]
            relief = (np.abs(dlt) * 1000.0 <= mm.POM_MAX_MM) & (ma_conf > 0)     # structural offsets are CAD, not relief
            np.add.at(ma_h_num, (ys[idx_v][relief], xs[idx_v][relief]), (weight[relief] * dlt[relief]).astype(np.float64))
            np.add.at(ma_h_den, (ys[idx_v][relief], xs[idx_v][relief]), weight[relief].astype(np.float64))
            osy = np.clip(ys[idx_v] // step, 0, ov_shape[0] - 1)
            osx = np.clip(xs[idx_v] // step, 0, ov_shape[1] - 1)
            for key, w_k in (("raw", weight_raw), ("gated", weight)):
                acc = ov[key]
                np.add.at(acc[0], (osy, osx), w_k)
                np.add.at(acc[1], (osy, osx), w_k[:, None] * cols)
                np.add.at(acc[2], (osy, osx), w_k[:, None] * cols * cols)
                seen_here = np.zeros(ov_shape, bool)
                seen_here[osy, osx] = True
                acc[3] += seen_here

        per_view_samples.append((idx_v, cols, weight))
        # Accumulate into 512x512 MRF proxy grid
        sy = np.clip(ys[idx_v] // step, 0, mrf_w.shape[1] - 1)
        sx = np.clip(xs[idx_v] // step, 0, mrf_w.shape[2] - 1)
        mrf_w[vi, sy, sx] = np.maximum(mrf_w[vi, sy, sx], weight)
        mrf_rgb[vi, sy, sx] = cols

    # Per-view, per-material colour matching: on texels several views see, scale each view's colour to
    # the cross-view median so neighbouring MRF regions from different views do not form a patchwork.
    view_gains = {}
    if not args.no_view_color_match:
        slot_s = slot_map[::step, ::step][: mrf_w.shape[1], : mrf_w.shape[2]]
        seen_s = mrf_w > 0
        multi = seen_s.sum(axis=0) >= 2
        for sid in range(len(slot_names)):
            cells = multi & (slot_s == sid)
            if cells.sum() < 50:
                continue
            stack = np.where(seen_s[:, cells][..., None], mrf_rgb[:, cells], np.nan)           # (V, N, 3)
            target = np.nanmedian(stack, axis=0)
            for vi in range(V_cnt):
                ok = seen_s[vi, cells]
                if ok.sum() < 30:
                    continue
                vc, tc = mrf_rgb[vi, cells][ok], target[ok]
                gain = np.clip(np.median(tc, axis=0) / np.maximum(np.median(vc, axis=0), 1e-3), 0.8, 1.25).astype(np.float32)
                view_gains[(vi, sid)] = gain
        if view_gains:
            for vi, samp in enumerate(per_view_samples):
                if samp is None:
                    continue
                idx_v, cols, w = samp
                tsl = tslots[idx_v]
                for sid in range(len(slot_names)):
                    g_ = view_gains.get((vi, sid))
                    if g_ is not None:
                        m_ = tsl == sid
                        cols[m_] = np.clip(cols[m_] * g_[None, :], 0.0, 1.0)
                sy = np.clip(ys[idx_v] // step, 0, mrf_w.shape[1] - 1)
                sx = np.clip(xs[idx_v] // step, 0, mrf_w.shape[2] - 1)
                mrf_rgb[vi, sy, sx] = cols

    # Multi-view photo-consistency: a painted feature the geometry lacks (e.g. a porch canopy before the
    # sculptor has built it) lands on different texels in each view, so the views disagree there; real
    # surface texture agrees. Compare views' locally averaged colour per texel cell: with >= 3 views drop
    # the outliers, with 2 views drop both (the texel is then filled from consistent neighbours).
    consistency = None
    if not args.no_consistency:
        seen_s = mrf_w > 0
        blurred = np.full(mrf_rgb.shape, np.nan, dtype=np.float32)
        for vi in range(V_cnt):
            wv = seen_s[vi].astype(np.float32)
            if wv.sum() == 0:
                continue
            den = ndimage.gaussian_filter(wv, 1.5)
            num = np.stack([ndimage.gaussian_filter(mrf_rgb[vi, ..., c] * wv, 1.5) for c in range(3)], axis=-1)
            blurred[vi] = np.where((den > 0.3)[..., None] & seen_s[vi][..., None], num / np.maximum(den, 1e-6)[..., None], np.nan)
        cnt = seen_s.sum(axis=0)
        med = np.nanmedian(np.where(seen_s[..., None], blurred, np.nan), axis=0) if V_cnt else None
        dev = np.linalg.norm(blurred - med[None], axis=-1)                              # (V, H, W), nan where unseen
        reject = np.zeros_like(seen_s)
        three = cnt >= 3
        reject |= seen_s & three[None] & (np.nan_to_num(dev, nan=0.0) > args.consistency_thr)
        if V_cnt >= 2:
            # exactly two views: the pair's distance is twice each one's distance to their mean
            two = cnt == 2
            pair_bad = two & (np.nanmax(np.where(seen_s, np.nan_to_num(dev, nan=0.0), np.nan), axis=0) * 2.0 > args.consistency_thr)
            reject |= seen_s & pair_bad[None]
        # widen each view's rejected area by one cell: a ghost's faint outline sits just below the threshold
        reject = np.stack([ndimage.binary_dilation(reject[vi], iterations=1) & seen_s[vi] for vi in range(V_cnt)])
        mrf_w[reject] = 0.0
        for vi, samp in enumerate(per_view_samples):
            if samp is None:
                continue
            idx_v, cols, w = samp
            sy = np.clip(ys[idx_v] // step, 0, mrf_w.shape[1] - 1)
            sx = np.clip(xs[idx_v] // step, 0, mrf_w.shape[2] - 1)
            keep = ~reject[vi, sy, sx]
            per_view_samples[vi] = (idx_v[keep], cols[keep], w[keep]) if keep.any() else None
        multi = cnt >= 2
        consistency = {
            "thresholdRgb": args.consistency_thr,
            "multiViewCells": int(multi.sum()),
            "rejectedViewSamplesPct": round(100.0 * float(reject.sum()) / max(1, int(seen_s.sum())), 2),
            "cellsLeftUnpaintedPct": round(100.0 * float((multi & ~(mrf_w > 0).any(axis=0)).sum()) / max(1, int(multi.sum())), 2),
        }

    # Solve MRF Single-Winner View Labels on 512x512 grid, then gather FULL-RES pixels from the winning view!
    labels_s = mrf_smooth_labels(mrf_w, mrf_rgb, cov_map[::step, ::step] > 0, iters=8)
    # Nearest upsample MRF labels to native atlas resolution
    labels_hi = np.repeat(np.repeat(labels_s, step, axis=0), step, axis=1)[: args.atlas, : args.atlas]

    albedo = np.zeros((args.atlas, args.atlas, 3), dtype=np.float32)
    best_w = np.zeros((args.atlas, args.atlas), dtype=np.float32)
    assigned_lbl = np.full((args.atlas, args.atlas), -1, dtype=np.int16)

    # First pass: take exact MRF winning view pixel wherever available (100% crisp, zero ghosting!)
    for vi, samp in enumerate(per_view_samples):
        if samp is None:
            continue
        idx_v, cols, w = samp
        ay, ax = ys[idx_v], xs[idx_v]
        is_win = labels_hi[ay, ax] == vi
        if is_win.any():
            albedo[ay[is_win], ax[is_win]] = cols[is_win]
            best_w[ay[is_win], ax[is_win]] = w[is_win]
            assigned_lbl[ay[is_win], ax[is_win]] = vi

    # Second pass: fill any pixel where the MRF winner didn't have a valid sample using best remaining view
    for vi, samp in enumerate(per_view_samples):
        if samp is None:
            continue
        idx_v, cols, w = samp
        ay, ax = ys[idx_v], xs[idx_v]
        better = (assigned_lbl[ay, ax] < 0) & (w > best_w[ay, ax])
        if better.any():
            albedo[ay[better], ax[better]] = cols[better]
            best_w[ay[better], ax[better]] = w[better]
            assigned_lbl[ay[better], ax[better]] = vi

    painted_mask = assigned_lbl >= 0
    painted_pct = float(painted_mask[ys, xs].mean() * 100.0) if len(ys) else 0.0

    # WorldTrace Combined `Field + Landmark` UV Projection + Screened-Poisson Stitch!
    # Smooth redundant multi-view areas -> canonical lighting-normalized Field average;
    # High-salience details / creases / signage / cross-view disagreements -> verbatim MRF Landmark!
    if args.no_field_fusion:
        seam_before = _measure_seam_step(albedo, assigned_lbl, painted_mask)
        albedo = screened_poisson_stitch(albedo, assigned_lbl, painted_mask, mrf_rgb, iters=36, solver=args.poisson_solver)
        seam_after = _measure_seam_step(albedo, assigned_lbl, painted_mask)
        wt_stats = {
            "landmarkTexelPct": 100.0,
            "fieldTexelPct": 0.0,
            "multiViewOverlapPct": 0.0,
            "seamStepBefore": seam_before,
            "seamStepAfter": seam_after,
            "landmarkSharpnessRetention": 1.0,
        }
        alpha_lm = np.ones((args.atlas, args.atlas), dtype=np.float32)
    else:
        albedo, alpha_lm, wt_stats = fuse_worldtrace_field_landmark(
            albedo,
            assigned_lbl,
            painted_mask,
            per_view_samples,
            view_admitted,
            ys,
            xs,
            tslots,
            nrm_map,
            slot_map,
            slot_names,
            mrf_rgb,
            poisson_solver=args.poisson_solver,
            material_map=material_map,
        )
        # Compact 512px diagnostic mask (Gold = Verbatim Landmark, Teal = Canonical Field, Charcoal = Unpainted)
        mask_rgb = np.zeros((args.atlas, args.atlas, 3), dtype=np.uint8)
        a_p = alpha_lm[painted_mask]
        mask_rgb[painted_mask, 0] = np.clip((0.12 + 0.85 * a_p) * 255.0, 0, 255).astype(np.uint8)
        mask_rgb[painted_mask, 1] = np.clip((0.62 + 0.22 * a_p) * 255.0, 0, 255).astype(np.uint8)
        mask_rgb[painted_mask, 2] = np.clip((0.68 * (1.0 - a_p) + 0.14) * 255.0, 0, 255).astype(np.uint8)
        Image.fromarray(mask_rgb).resize((512, 512), Image.Resampling.BILINEAR).save(out_dir / "landmark_field_mask.png")

    # Intrinsic Directional Delighting (strips baked directional shadows so Three.js relighting is crisp!)
    albedo, delight_std = intrinsic_delight(albedo, nrm_map, painted_mask.astype(np.uint8), slot_map, len(slot_names))

    # Lift crushed-black shadows on profiles that specify a shadow_floor (e.g. dark bare metals)
    for sid, (prof, _) in enumerate(slot_profiles):
        s_floor = prof.get("shadow_floor")
        if s_floor is not None:
            fl = float(s_floor)
            m = (slot_map == sid) & painted_mask
            if m.any():
                albedo[m] = np.clip(fl + (1.0 - fl) * albedo[m], fl, 1.0)

    # Fill unseen interior/occluded texels using resolved material profile + push-pull pyramid
    for sid, (prof, _) in enumerate(slot_profiles):
        sm = (slot_map[ys, xs] == sid)
        unp = sm & (~painted_mask[ys, xs])
        if unp.any():
            ps = sm & painted_mask[ys, xs]
            fallback_rgb = np.array(prof.get("fallback_rgb", (0.52, 0.50, 0.47)), dtype=np.float32)
            flat_unseen = bool(prof.get("flat_unseen", False))
            if flat_unseen:
                fc = fallback_rgb
            elif ps.any():
                fc = np.median(albedo[ys[ps], xs[ps]], axis=0)
                clamp_bounds = prof.get("albedo_clamp")
                if clamp_bounds is not None:
                    fc = np.clip(fc, clamp_bounds[0], clamp_bounds[1]).astype(np.float32)
            else:
                fc = fallback_rgb
            if args.flat_fill or not ps.any() or flat_unseen:
                albedo[ys[unp], xs[unp]] = fc
            else:
                # colour-continuous fill from this material's painted texels (atlas pyramid), shaded darker
                # where the surface faces down (soffits, undersides), instead of one flat median colour
                slot_valid = (slot_map == sid) & painted_mask & (cov_map > 0)
                # robust source: clamp this material's colours to its 10th-90th percentile so leftover shadow
                # or ghost texels next to a hole do not smear a dark halo into the fill
                src_cols = albedo[slot_valid]
                lo_c, hi_c = np.percentile(src_cols, 10, axis=0), np.percentile(src_cols, 90, axis=0)
                robust = albedo.copy()
                robust[slot_valid] = np.clip(src_cols, lo_c, hi_c)
                filled = push_pull_fill(robust, slot_valid)
                ny = nrm_map[ys[unp], xs[unp], 1]
                shade = (0.74 + 0.26 * np.clip(ny + 1.0, 0.0, 1.0))[:, None]
                val = filled[ys[unp], xs[unp]] * shade
                det = material_detail(albedo, slot_valid)
                if det is not None:
                    P_ = det.shape[0]
                    val = val + 0.85 * det[ys[unp] % P_, xs[unp] % P_]
                albedo[ys[unp], xs[unp]] = np.clip(val, 0.0, 1.0)

    albedo_u8 = np.clip(albedo * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(dilate_atlas(albedo_u8, cov_map > 0, iters=8)).save(out_dir / "albedo.png")

    # Fused Height + 0x8007 SDF Surface Details + Sobel Tangent Normal
    lum = (0.299 * albedo[..., 0] + 0.587 * albedo[..., 1] + 0.114 * albedo[..., 2]).astype(np.float32)
    details_list = []
    if args.details and Path(args.details).exists():
        details_list = json.loads(Path(args.details).read_text()).get("details", [])
    sdf_relief = eval_0x8007_relief(details_list, pos_map, nrm_map, cov_map)
    sdf_norm = np.clip(sdf_relief / 0.015, -1.0, 1.0) * 0.45
    height_f = np.clip(0.5 + (lum - 0.5) * 0.42 + sdf_norm, 0.0, 1.0)
    height_padded = dilate_atlas((height_f * 255.0).astype(np.uint8), cov_map > 0, iters=6)
    metric_pom = None
    if ma_used_views:
        # v3 Metric POM: (low/mid-frequency multi-view metric relief) + (exact 0x8007 SDF relief)
        # + (sub-millimetre luminance grain), all in metres. Mesh vertices are never displaced.
        cov = cov_map > 0
        has = (ma_h_den > 0) & cov
        raw_m = np.where(has, ma_h_num / np.maximum(ma_h_den, 1e-12), 0.0).astype(np.float32)
        r_px = max(1, int(round(0.03 * px_per_m)))          # ~3 cm low-pass: drops ViT patch noise, blends view seams
        ma_low_m = masked_box_blur(raw_m, has.astype(np.float32), r_px)
        ma_low_m = np.where(cov, np.clip(ma_low_m, -mm.POM_MAX_MM / 1000.0, mm.POM_MAX_MM / 1000.0), 0.0)
        relief_ok = mm.relief_usable(ma_noise_mm)
        if not relief_ok:
            # The run's own held-out noise floor is as large as the relief we would bake: baking it would
            # emboss depth noise into the surface. Keep the metric height (SDF + grain), drop this term.
            ma_low_m = np.zeros_like(ma_low_m)
        grain_m = (lum - masked_box_blur(lum, cov.astype(np.float32), max(2, r_px))) * (2.0 * args.micro_grain_mm / 1000.0)
        grain_m = np.clip(grain_m, -args.micro_grain_mm / 1000.0, args.micro_grain_mm / 1000.0)
        height_m = np.where(cov, ma_low_m + sdf_relief + grain_m, 0.0).astype(np.float32)
        h_lo, h_hi = float(height_m[cov].min()), float(height_m[cov].max())
        h_span = max(1e-6, h_hi - h_lo)
        height_n = np.where(cov, (height_m - h_lo) / h_span, 0.0)
        height_padded = dilate_atlas((height_n * 255.0).astype(np.uint8), cov, iters=6)
        h16 = dilate_atlas((height_n * 65535.0).astype(np.float32), cov, iters=6)
        Image.fromarray(np.clip(h16 + 0.5, 0, 65535).astype(np.uint16)).save(out_dir / "height.png")     # 16-bit, linear, metres via manifest
        np.save(out_dir / "height_metric_m.npy", height_m)
        hm = dilate_atlas(height_m, cov, iters=6).astype(np.float32)
        gxm, gym = np.zeros_like(hm), np.zeros_like(hm)
        gxm[:, 1:-1] = (hm[:, 2:] - hm[:, :-2]) * 0.5 * px_per_m       # true slope: metres of height per metre of surface
        gym[1:-1, :] = (hm[2:, :] - hm[:-2, :]) * 0.5 * px_per_m
        n_metric = np.stack([-gxm, -gym, np.ones_like(hm)], axis=-1)
        n_metric /= np.maximum(np.linalg.norm(n_metric, axis=-1, keepdims=True), 1e-6)
        lbl_edge_x = (assigned_lbl[:, 1:] != assigned_lbl[:, :-1]) & painted_mask[:, 1:] & painted_mask[:, :-1]
        same_x = (assigned_lbl[:, 1:] == assigned_lbl[:, :-1]) & painted_mask[:, 1:] & painted_mask[:, :-1]
        step_x = np.abs(height_m[:, 1:] - height_m[:, :-1]) * 1000.0
        metric_pom = {
            "heightFile": "height.png", "heightEncoding": "uint16 linear", "heightScaleM": round(h_span, 6), "heightBiasM": round(h_lo, 6),
            "heightMetricNpy": "height_metric_m.npy", "pomMaxMm": mm.POM_MAX_MM, "microGrainMm": args.micro_grain_mm, "lowPassRadiusPx": r_px,
            "viewsWithMetricDepth": ma_used_views, "confFloor": args.ma_conf_floor,
            "metricNoiseFloorMm": ma_noise_mm, "multiViewReliefBaked": bool(relief_ok),
            "multiViewReliefNote": None if relief_ok else f"skipped: depth noise floor {ma_noise_mm} mm exceeds the usable limit of {mm.POM_MAX_MM / 4.0} mm for <= {mm.POM_MAX_MM} mm relief",
            "reliefCoveragePct": round(100.0 * float(has.sum()) / max(1, int(cov.sum())), 2),
            "reliefRmsMm": round(float(np.sqrt(np.mean(ma_low_m[cov] ** 2))) * 1000.0, 3),
            "seamHeightStepMm": round(float(step_x[lbl_edge_x].mean()), 4) if lbl_edge_x.any() else None,
            "interiorHeightStepMm": round(float(step_x[same_x].mean()), 4) if same_x.any() else None,
            "verticesDisplaced": False,
        }
        for key in ("raw", "gated"):
            w_s, c_s, c2_s, n_s = ov[key]
            multi = (n_s >= 2) & (w_s > 0)
            if multi.any():
                mean = c_s[multi] / w_s[multi][:, None]
                var = np.maximum(c2_s[multi] / w_s[multi][:, None] - mean * mean, 0.0)
                rms = float(np.sqrt(var.mean()))
                metric_pom[f"overlapRms_{key}"] = round(rms, 5)
                metric_pom[f"overlapPsnrDb_{key}"] = round(20.0 * math.log10(1.0 / max(rms, 1e-6)), 2)
                metric_pom["overlapTexels"] = int(multi.sum())
    else:
        Image.fromarray(height_padded).save(out_dir / "height.png")

    hf = height_padded.astype(np.float32) / 255.0
    gx, gy = np.zeros_like(hf), np.zeros_like(hf)
    gx[:, 1:-1] = (hf[:, 2:] - hf[:, :-2]) * 3.0
    gy[1:-1, :] = (hf[2:, :] - hf[:-2, :]) * 3.0
    n_vec = np.stack([-gx, -gy, np.ones_like(hf)], axis=-1)
    n_vec /= np.maximum(np.linalg.norm(n_vec, axis=-1, keepdims=True), 1e-6)
    if metric_pom is not None:
        n_vec = n_metric     # v3: normals from the metric height field at its true physical slope
    used_ext_normal = False
    if args.external_normal and Path(args.external_normal).is_file():
        ext_im = Image.open(args.external_normal).convert("RGB").resize((args.atlas, args.atlas), Image.Resampling.BILINEAR)
        ext_n = np.asarray(ext_im, dtype=np.float32) / 255.0 * 2.0 - 1.0
        ext_n /= np.maximum(np.linalg.norm(ext_n, axis=-1, keepdims=True), 1e-6)
        # Whiteout tangent-space blend: preserves Cycles baked bevel/subsurf shading + Sobel paint micro-relief
        blended = np.stack([
            ext_n[..., 0] + n_vec[..., 0],
            ext_n[..., 1] + n_vec[..., 1],
            ext_n[..., 2] * n_vec[..., 2],
        ], axis=-1)
        blended /= np.maximum(np.linalg.norm(blended, axis=-1, keepdims=True), 1e-6)
        n_vec = blended
        used_ext_normal = True
    Image.fromarray(np.clip((n_vec * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(out_dir / "normal.png")

    # Geometric hemisphere/cavity AO (sky openness from world normal + height-based plinth/eave darkening + SDF recesses)
    sky_ao = np.clip(0.68 + 0.28 * nrm_map[..., 1], 0.45, 1.0)
    sdf_ao = np.clip(1.0 + np.minimum(sdf_norm, 0.0) * 1.1, 0.45, 1.0)
    ao = np.clip(sky_ao * sdf_ao * (0.88 + 0.24 * height_f), 0.35, 1.0)
    used_ext_ao = False
    if args.external_ao and Path(args.external_ao).is_file():
        ext_ao_im = Image.open(args.external_ao).convert("L").resize((args.atlas, args.atlas), Image.Resampling.BILINEAR)
        ext_ao = np.asarray(ext_ao_im, dtype=np.float32) / 255.0
        ao = np.clip(ext_ao * sdf_ao, 0.20, 1.0)
        used_ext_ao = True
    rough = np.full((args.atlas, args.atlas), 0.80, dtype=np.float32)
    metal = np.zeros((args.atlas, args.atlas), dtype=np.float32)
    for sid, (prof, matched) in enumerate(slot_profiles):
        m = slot_map == sid
        if not m.any():
            continue
        if matched:
            rough[m] = float(prof.get("roughness", 0.80))
            metal[m] = float(prof.get("metallic", 0.0))
        else:
            r_est, m_est = estimate_pbr_from_albedo(albedo, m & painted_mask)
            rough[m] = r_est
            metal[m] = m_est
    orm_u8 = dilate_atlas(np.clip(np.stack([ao, rough, metal], axis=-1) * 255.0, 0, 255).astype(np.uint8), cov_map > 0, iters=6)
    Image.fromarray(orm_u8).save(out_dir / "orm.png")

    write_projected_glb(opaque_tris, glass_tris, out_dir / "projected.glb")

    # Measure seam boundary ratio before/after for telemetry!
    seam_edges = int(((assigned_lbl[:, 1:] != assigned_lbl[:, :-1]) & painted_mask[:, 1:] & painted_mask[:, :-1]).sum())
    receipt = {
        "baker": "v2.5-worldtrace-field-landmark-bison" if not args.no_field_fusion else "v2-mrf-poisson-delight-seen",
        "atlas": args.atlas,
        "uvMode": uv_mode_used,
        "externalAo": used_ext_ao,
        "externalNormal": used_ext_normal,
        "poissonSolver": args.poisson_solver,
        "pxPerM": round(px_per_m, 1),
        "seenTriPct": round(float(seen_tris.mean() * 100.0), 1) if len(seen_tris) else 0.0,
        "opaqueTriangles": len(opaque_tris),
        "glassTriangles": len(glass_tris),
        "paintedPct": round(painted_pct, 2),
        "viewSilhouetteIous": view_ious,
        "viewWeighting": "legacy-silhouette-iou" if args.legacy_silhouette else "paint-registration",
        "edgeGuard": not args.no_edge_guard,
        "viewColorMatch": {"enabled": not args.no_view_color_match, "gains": {f"{vi}:{slot_names[sid]}": [round(float(x), 3) for x in g_] for (vi, sid), g_ in view_gains.items()}},
        "unseenFill": "flat-median" if args.flat_fill else "push-pull",
        "consistency": consistency,
        "viewRegistration": view_regs,
        "admittedViews": admitted_ids,
        "rejectedViews": rejected_ids,
        "mrfSeamEdges": seam_edges,
        "worldtraceFusion": wt_stats,
        "delightDirectionalStd": delight_std,
        "details0x8007Fused": len(details_list),
        "slots": slot_names,
        **({"depthBackend": "mapanything", "metricPom": metric_pom} if metric_pom is not None else {}),
    }
    (out_dir / "bake.manifest.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

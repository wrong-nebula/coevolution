#!/usr/bin/env python3
"""MuJoCo 4.0 Concave-Exact (CoACD) Surface Support-Graph + Multi-Body Gravity Auditor (`mujoco_support_audit.py`).

Uses CoACD convex decomposition + MuJoCo 4.0 C++ GJK/EPA exact mesh-to-mesh distance & 6-DOF
rigid-body dynamics to catch EVERY real structural disconnection, floating prop, lateral wall-graze,
or unanchored cantilever:
  1. Concave-exact CoACD decomposition for BOTH shell and interior meshes so concave arches, rooms,
     alcoves, hoops, and shelves never hide floating objects inside a single convex hull.
  2. Exact surface-to-surface contact graph distinguishing true vertical underneath support
     (upward contact normal `n_z >= 0.55` with CoM inside the 2D support polygon) from lateral
     wall-grazing (`n_z < 0.55`) and overhanging cantilevers.
  3. Real MuJoCo 4.0 6-DOF Free-Body Gravity Drop & Tipping Test against the CoACD-decomposed
     static shell and explicitly anchored/mounted parts — never skips unanchored wall-grazers!
  4. Metadata-driven part roles (`role`, `is_floor`, `anchored`, `mounted`, `anchor_type`,
     `support_parent`) with legacy `hoop|barrel|plinth` regex fallback only when no metadata is given.

Usage:
  .venv/bin/python coevolution/mujoco_support_audit.py \
    --shell path/to/shell.json \
    --interior path/to/interior.json
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import coacd
import mujoco
import numpy as np
import trimesh

try:
    from paths import resolve_model_bench_dir, resolve_mujoco_audit, resolve_style_python, REPO_ROOT
except ImportError:
    from coevolution.paths import resolve_model_bench_dir, resolve_mujoco_audit, resolve_style_python, REPO_ROOT

# Silence CoACD C++ stdout logging so CLI JSON output stays strictly machine-parseable.
coacd.set_log_level("error")

_MA_MOD: Any = None
_COACD_CACHE: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {}

ANCHORED_ROLES = frozenset({"floor", "wall", "structural", "mounted"})
STRUCTURAL_ANCHOR_TYPES = frozenset({
    "structural_bracket",
    "bracket",
    "bolted",
    "welded",
    "embedded",
    "cantilever_beam",
    "wall_anchor",
    "ceiling_anchor",
})
UPWARD_NORMAL_Z_MIN = 0.55


def _load_mujoco_audit() -> Any:
    """Lazily load optional external `mujoco_audit.py` harness via portable path resolvers."""
    global _MA_MOD
    if _MA_MOD is not None:
        return _MA_MOD
    mj_audit_path = resolve_mujoco_audit()
    if not mj_audit_path.exists():
        mj_audit_path = resolve_model_bench_dir() / "harness" / "mujoco_audit.py"
    if not mj_audit_path.exists():
        raise FileNotFoundError(
            f"External mujoco_audit.py not found at {mj_audit_path}. "
            "Set MJ_AUDIT or MODEL_BENCH_DIR, or call audit_scene_stability() directly with meshes."
        )
    harness_dir = str(mj_audit_path.parent)
    if harness_dir not in sys.path:
        sys.path.insert(0, harness_dir)
    spec = importlib.util.spec_from_file_location("mujoco_audit", mj_audit_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {mj_audit_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _MA_MOD = mod
    return mod


def export_parts(doc_path: Path) -> list[dict]:
    """Export parts from a procedural doc JSON via `pgm`, or load directly from a mesh file."""
    suffix = doc_path.suffix.lower()
    if suffix in {".obj", ".ply", ".stl", ".glb", ".gltf", ".off"}:
        loaded = trimesh.load(str(doc_path), force="scene")
        meshes: list[tuple[str, trimesh.Trimesh]] = []
        if isinstance(loaded, trimesh.Scene):
            for name, geom in loaded.geometry.items():
                if isinstance(geom, trimesh.Trimesh) and len(geom.faces) >= 4:
                    meshes.append((str(name), geom))
        elif isinstance(loaded, trimesh.Trimesh) and len(loaded.faces) >= 4:
            meshes.append((doc_path.stem, loaded))
        return _normalize_mesh_list(meshes, prefix=doc_path.stem)

    ma = _load_mujoco_audit()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        unbaked = ma.unbaked_doc_copy(doc_path, tdir)
        obj = tdir / "parts.obj"
        subprocess.run([str(ma.PGM), "export", str(unbaked), "--obj", str(obj)], check=True, capture_output=True)
        return ma.parse_obj_parts(obj)


# ---------------------------------------------------------------------------
# CoACD Concave Mesh Detection & Convex Decomposition (with memory + disk cache)
# ---------------------------------------------------------------------------


def _signed_volume(verts: np.ndarray, faces: np.ndarray) -> float:
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(np.sum(np.einsum("ij,ij->i", v0, np.cross(v1, v2))) / 6.0)


def _validate_hull(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Validate and sanitize a convex hull for MuJoCo compilation."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if v.ndim != 2 or v.shape[1] != 3 or f.ndim != 2 or f.shape[1] != 3:
        return None
    if len(v) < 4 or len(f) < 4:
        return None
    if not (np.all(np.isfinite(v)) and np.all((f >= 0) & (f < len(v)))):
        return None
    extents = v.max(axis=0) - v.min(axis=0)
    if np.any(extents < 1e-6):
        return None
    vol = _signed_volume(v, f)
    if abs(vol) < 1e-11:
        try:
            tm = trimesh.Trimesh(vertices=v, faces=f, process=True)
            ch = tm.convex_hull
            if len(ch.vertices) >= 4 and len(ch.faces) >= 4 and abs(float(ch.volume)) >= 1e-11:
                v = np.asarray(ch.vertices, dtype=np.float64)
                f = np.asarray(ch.faces, dtype=np.int32)
                vol = _signed_volume(v, f)
            else:
                return None
        except Exception:
            return None
    if vol < 0:
        f = f[:, [0, 2, 1]].copy()
    return v, f


def is_mesh_nonconvex(verts: np.ndarray, faces: np.ndarray, volume_ratio_thresh: float = 0.94) -> bool:
    """Return True if a triangle mesh is non-convex and needs CoACD convex decomposition."""
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if len(v) <= 4 or len(f) <= 4:
        return False

    mesh = trimesh.Trimesh(vertices=v, faces=f, process=False)
    try:
        ch = mesh.convex_hull
        ch_vol = abs(float(ch.volume))
    except Exception:
        return len(f) > 12

    m_vol = abs(float(mesh.volume))
    if ch_vol > 1e-12 and m_vol < volume_ratio_thresh * ch_vol:
        return True

    if len(f) > 12:
        try:
            merged = trimesh.Trimesh(vertices=v, faces=f, process=True)
            if not merged.is_watertight:
                return True
            if not merged.is_convex:
                if ch_vol > 1e-12 and m_vol < 0.995 * ch_vol:
                    return True
                # Check whether any vertex sits strictly inside the convex hull
                ch_m = merged.convex_hull
                if len(ch_m.faces) > 0 and len(merged.vertices) * len(ch_m.faces) <= 500_000:
                    p0 = ch_m.vertices[ch_m.faces[:, 0]]
                    fn = ch_m.face_normals
                    dists = np.einsum("ij,kj->ik", merged.vertices, fn) - np.einsum("kj,kj->k", p0, fn)[None, :]
                    max_d = dists.max(axis=1)
                    diag = float(np.linalg.norm(v.max(axis=0) - v.min(axis=0)))
                    if float(max_d.min()) < -max(1e-3, 0.005 * diag):
                        return True
        except Exception:
            return True

    return False


def _coacd_cache_key(
    verts: np.ndarray,
    faces: np.ndarray,
    threshold: float,
    max_convex_hull: int,
    max_tris_direct: int,
) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(verts, dtype=np.float32).tobytes())
    h.update(np.ascontiguousarray(faces, dtype=np.int32).tobytes())
    h.update(f"|{threshold:.5f}|{max_convex_hull}|{max_tris_direct}".encode("ascii"))
    return h.hexdigest()


def _load_cached_hulls(cache_dir: Path, key: str) -> list[tuple[np.ndarray, np.ndarray]] | None:
    p = cache_dir / f"coacd_{key[:24]}.npz"
    if not p.exists():
        return None
    try:
        with np.load(p, allow_pickle=False) as z:
            n = int(z["n_hulls"])
            return [(np.asarray(z[f"v_{i}"], dtype=np.float64), np.asarray(z[f"f_{i}"], dtype=np.int32)) for i in range(n)]
    except Exception:
        return None


def _save_cached_hulls(cache_dir: Path, key: str, hulls: list[tuple[np.ndarray, np.ndarray]]) -> None:
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        payload: dict[str, Any] = {"n_hulls": np.asarray(len(hulls), dtype=np.int32)}
        for i, (hv, hf) in enumerate(hulls):
            payload[f"v_{i}"] = np.asarray(hv, dtype=np.float32)
            payload[f"f_{i}"] = np.asarray(hf, dtype=np.int32)
        np.savez_compressed(cache_dir / f"coacd_{key[:24]}.npz", **payload)
    except Exception:
        pass


def _run_coacd_raw(
    verts: np.ndarray,
    faces: np.ndarray,
    threshold: float,
    max_convex_hull: int,
    max_tris_direct: int,
) -> list[tuple[np.ndarray, np.ndarray]]:
    # CoACD's `preprocess_mode="auto"` can abort the entire process (C++ SIGABRT /
    # std::logic_error) on watertight perforated walls/arches. Choose explicitly in Python:
    # watertight low/medium-poly meshes use `preprocess_mode="off"` (exact & ~10x faster);
    # open or high-poly meshes use `preprocess_mode="on"`.
    is_wt = False
    if len(faces) <= max_tris_direct:
        try:
            tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
            is_wt = bool(tm.is_watertight and tm.is_volume)
        except Exception:
            is_wt = False

    cm = coacd.Mesh(np.ascontiguousarray(verts, dtype=np.float64), np.ascontiguousarray(faces, dtype=np.int32))
    if len(faces) > max_tris_direct:
        raw = coacd.run_coacd(
            cm,
            threshold=threshold,
            max_convex_hull=max_convex_hull,
            preprocess_mode="on",
            preprocess_resolution=50,
            decimate=True,
            max_ch_vertex=128,
        )
    elif is_wt:
        raw = coacd.run_coacd(
            cm,
            threshold=threshold,
            max_convex_hull=max_convex_hull,
            preprocess_mode="off",
        )
    else:
        raw = coacd.run_coacd(
            cm,
            threshold=threshold,
            max_convex_hull=max_convex_hull,
            preprocess_mode="on",
            preprocess_resolution=50,
        )
    hulls: list[tuple[np.ndarray, np.ndarray]] = []
    for hv, hf in raw:
        vh = _validate_hull(hv, hf)
        if vh is not None:
            hulls.append(vh)
    return hulls


def decompose_mesh_coacd(
    verts: np.ndarray,
    faces: np.ndarray,
    threshold: float = 0.05,
    max_convex_hull: int = 24,
    max_tris_direct: int = 12000,
    cache_dir: Path | str | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Decompose a non-convex triangle mesh into MuJoCo-ready convex hulls using CoACD.

    Returns `[(verts, faces)]` untouched if the mesh is already convex. Otherwise decomposes
    concave/hollow geometry (arches, alcoves, rooms, hoops, shelves) into `<= max_convex_hull`
    exact convex hulls, caching results by SHA-256 mesh hash in memory and optional `cache_dir`.
    """
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int32)
    if len(v) < 4 or len(f) < 4:
        return [(v, f)]

    if not is_mesh_nonconvex(v, f):
        valid = _validate_hull(v, f)
        return [valid] if valid is not None else [(v, f)]

    key = _coacd_cache_key(v, f, threshold, max_convex_hull, max_tris_direct)
    if key in _COACD_CACHE:
        return _COACD_CACHE[key]

    resolved_cache_dir: Path | None = None
    if cache_dir is not None:
        resolved_cache_dir = Path(cache_dir)
    else:
        env_dir = os.environ.get("COACD_CACHE_DIR", "").strip()
        if env_dir:
            resolved_cache_dir = Path(env_dir)

    if resolved_cache_dir is not None:
        disk_hulls = _load_cached_hulls(resolved_cache_dir, key)
        if disk_hulls:
            _COACD_CACHE[key] = disk_hulls
            return disk_hulls

    hulls: list[tuple[np.ndarray, np.ndarray]] = []

    # Fast exact path for concatenated multi-solid meshes (e.g., floor + walls + roof boxes,
    # procedural buildings with 50-200 sub-parts, mechanical assemblies):
    # welding coincident GLB/OBJ vertices (`process=True`) before splitting connected components
    # preserves exact 0.0mm surface coordinates on convex solids while running CoACD on any
    # concave component (avoiding slow voxel remeshing and thin-slab inflation on unwelded GLBs).
    if len(f) <= max_tris_direct:
        try:
            mesh = trimesh.Trimesh(vertices=v, faces=f, process=True)
            raw_comps = mesh.split(only_watertight=False)
            valid_comps = [c for c in raw_comps if len(c.faces) >= 4 and abs(float(c.volume)) > 1e-10]
            max_comp_fast = max(max_convex_hull, 256)
            if 1 < len(valid_comps) <= max_comp_fast:
                comp_hulls: list[tuple[np.ndarray, np.ndarray]] = []
                n_concave = sum(
                    1 for c in valid_comps
                    if is_mesh_nonconvex(np.asarray(c.vertices, dtype=np.float64), np.asarray(c.faces, dtype=np.int32))
                )
                budget = max(2, max_convex_hull // max(1, n_concave)) if n_concave > 0 else 2
                for c in valid_comps:
                    cv = np.asarray(c.vertices, dtype=np.float64)
                    cf = np.asarray(c.faces, dtype=np.int32)
                    if is_mesh_nonconvex(cv, cf):
                        comp_hulls.extend(_run_coacd_raw(cv, cf, threshold, budget, max_tris_direct))
                    else:
                        vh = _validate_hull(cv, cf)
                        if vh is not None:
                            comp_hulls.append(vh)
                if comp_hulls and len(comp_hulls) <= max(max_convex_hull * 2, 256):
                    hulls = comp_hulls
        except Exception:
            hulls = []

    if not hulls:
        try:
            hulls = _run_coacd_raw(v, f, threshold, max_convex_hull, max_tris_direct)
        except Exception:
            hulls = []

    if not hulls:
        valid = _validate_hull(v, f)
        hulls = [valid] if valid is not None else [(v, f)]

    _COACD_CACHE[key] = hulls
    if resolved_cache_dir is not None:
        _save_cached_hulls(resolved_cache_dir, key, hulls)
    return hulls


# ---------------------------------------------------------------------------
# 2D Support Polygon & Center-of-Mass Overhang Geometry
# ---------------------------------------------------------------------------


def _point_to_segment_dist_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
    ab = b - a
    l2 = float(np.dot(ab, ab))
    if l2 <= 1e-18:
        return float(np.linalg.norm(p - a))
    t = max(0.0, min(1.0, float(np.dot(p - a, ab)) / l2))
    return float(np.linalg.norm(p - (a + t * ab)))


def _convex_hull_2d(pts: np.ndarray) -> np.ndarray:
    """Andrew's monotone chain 2D CCW convex hull."""
    if len(pts) <= 1:
        return pts
    # Deduplicate points within 0.05 mm
    uniq_map: dict[tuple[int, int], np.ndarray] = {}
    for pt in pts:
        k = (int(round(float(pt[0]) * 20000.0)), int(round(float(pt[1]) * 20000.0)))
        if k not in uniq_map:
            uniq_map[k] = pt
    ordered = sorted(uniq_map.values(), key=lambda p: (float(p[0]), float(p[1])))
    if len(ordered) <= 2:
        return np.asarray(ordered, dtype=np.float64)

    def cross(o: np.ndarray, a: np.ndarray, b: np.ndarray) -> float:
        return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))

    lower: list[np.ndarray] = []
    for p in ordered:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 1e-12:
            lower.pop()
        lower.append(p)
    upper: list[np.ndarray] = []
    for p in reversed(ordered):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 1e-12:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    return np.asarray(hull, dtype=np.float64)


def _point_in_support_polygon_2d(
    com_xy: np.ndarray,
    support_pts_xy: np.ndarray,
    tol_m: float = 0.005,
) -> tuple[bool, float]:
    """Check if 2D CoM lies inside (or within `tol_m` of) the 2D convex hull of support points.

    Returns `(is_supported, overhang_m)`.
    """
    if len(support_pts_xy) == 0:
        return False, float("inf")
    hull = _convex_hull_2d(np.asarray(support_pts_xy, dtype=np.float64))
    m = len(hull)
    if m == 1:
        d = float(np.linalg.norm(com_xy - hull[0]))
        return d <= tol_m, d
    if m == 2:
        d = _point_to_segment_dist_2d(com_xy, hull[0], hull[1])
        return d <= tol_m, d

    # Check CCW half-spaces
    inside = True
    for i in range(m):
        a = hull[i]
        b = hull[(i + 1) % m]
        c = float((b[0] - a[0]) * (com_xy[1] - a[1]) - (b[1] - a[1]) * (com_xy[0] - a[0]))
        if c < -1e-12:
            inside = False
            break
    if inside:
        return True, 0.0

    min_d = min(_point_to_segment_dist_2d(com_xy, hull[i], hull[(i + 1) % m]) for i in range(m))
    return min_d <= tol_m, min_d


# ---------------------------------------------------------------------------
# Mesh & Metadata Normalization
# ---------------------------------------------------------------------------


def _make_part_dict(
    name: str,
    verts: np.ndarray,
    tris: np.ndarray,
    *,
    density: float = 1000.0,
    material: str = "generic",
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    v = np.asarray(verts, dtype=np.float64)
    f = np.asarray(tris, dtype=np.int32)
    lo = v.min(axis=0)
    hi = v.max(axis=0)
    vol = abs(_signed_volume(v, f))
    com = v.mean(axis=0)
    try:
        tm = trimesh.Trimesh(vertices=v, faces=f, process=False)
        if tm.is_watertight and abs(float(tm.volume)) > 1e-11:
            com = np.asarray(tm.center_mass, dtype=np.float64)
            vol = abs(float(tm.volume))
    except Exception:
        pass
    if not np.all(np.isfinite(com)):
        com = 0.5 * (lo + hi)
    aabb_vol = float(np.prod(np.maximum(hi - lo, 1e-6)))
    meta_dict = dict(meta) if meta else {}
    dens = float(meta_dict.get("density", density))
    return {
        "name": name,
        "material": str(meta_dict.get("material", material)),
        "density": dens,
        "verts": v,
        "tris": f,
        "volume": vol,
        "aabb_fill": vol / aabb_vol,
        "mass": max(vol * dens, 1e-6),
        "lo": lo,
        "hi": hi,
        "centroid": v.mean(axis=0),
        "com": com,
        "hulls": None,
        "meta": meta_dict,
    }


def _normalize_mesh_list(
    meshes: Any,
    *,
    prefix: str,
    metadata: Any = None,
) -> list[dict[str, Any]]:
    """Normalize dict/list/single `trimesh.Trimesh`, `(verts, faces)`, or part dicts into part dicts."""
    if meshes is None:
        return []

    if isinstance(meshes, trimesh.Trimesh):
        items: list[tuple[str | None, Any]] = [(meshes.metadata.get("name"), meshes)]
    elif isinstance(meshes, dict) and "verts" in meshes and ("tris" in meshes or "faces" in meshes):
        items = [(meshes.get("name"), meshes)]
    elif isinstance(meshes, dict):
        items = [(str(k), v) for k, v in meshes.items()]
    elif isinstance(meshes, (list, tuple)):
        # Detect a bare `(verts, faces)` pair vs list of meshes
        if (
            len(meshes) == 2
            and isinstance(meshes[0], (np.ndarray, list))
            and isinstance(meshes[1], (np.ndarray, list))
            and np.asarray(meshes[0]).ndim == 2
            and np.asarray(meshes[1]).ndim == 2
        ):
            items = [(f"{prefix}_0", meshes)]
        else:
            items = []
            for idx, item in enumerate(meshes):
                if isinstance(item, tuple) and len(item) == 2 and isinstance(item[0], str):
                    items.append((item[0], item[1]))
                elif isinstance(item, tuple) and len(item) == 3 and isinstance(item[0], str):
                    items.append((item[0], (item[1], item[2])))
                else:
                    items.append((None, item))
    else:
        raise TypeError(f"Unsupported mesh container type: {type(meshes)!r}")

    meta_by_name: dict[str, dict[str, Any]] = {}
    meta_by_idx: dict[int, dict[str, Any]] = {}
    if isinstance(metadata, dict):
        for k, v in metadata.items():
            if isinstance(k, int) and isinstance(v, dict):
                meta_by_idx[k] = v
            elif isinstance(v, dict):
                meta_by_name[str(k)] = v
    elif isinstance(metadata, (list, tuple)):
        for idx, m in enumerate(metadata):
            if isinstance(m, dict):
                meta_by_idx[idx] = m
                if "name" in m:
                    meta_by_name[str(m["name"])] = m

    out: list[dict[str, Any]] = []
    for idx, (hint_name, item) in enumerate(items):
        if isinstance(item, dict) and "verts" in item:
            nm = str(hint_name or item.get("name") or f"{prefix}_{idx}")
            verts = np.asarray(item["verts"], dtype=np.float64)
            tris = np.asarray(item["tris"] if "tris" in item else item["faces"], dtype=np.int32)
            base_meta = dict(item.get("meta") or {})
            extra_meta = meta_by_name.get(nm) or meta_by_idx.get(idx) or {}
            merged_meta = {**base_meta, **extra_meta}
            part = _make_part_dict(
                nm,
                verts,
                tris,
                density=float(item.get("density", 1000.0)),
                material=str(item.get("material", "generic")),
                meta=merged_meta,
            )
            if item.get("hulls") is not None:
                part["hulls"] = item["hulls"]
            out.append(part)
        elif isinstance(item, trimesh.Trimesh):
            nm = str(hint_name or (item.metadata.get("name") if isinstance(item.metadata, dict) else None) or f"{prefix}_{idx}")
            base_meta = dict(item.metadata) if isinstance(item.metadata, dict) else {}
            extra_meta = meta_by_name.get(nm) or meta_by_idx.get(idx) or {}
            merged_meta = {**base_meta, **extra_meta}
            out.append(_make_part_dict(nm, item.vertices, item.faces, meta=merged_meta))
        elif isinstance(item, (tuple, list)) and len(item) == 2:
            nm = str(hint_name or f"{prefix}_{idx}")
            extra_meta = meta_by_name.get(nm) or meta_by_idx.get(idx) or {}
            out.append(_make_part_dict(nm, np.asarray(item[0]), np.asarray(item[1]), meta=extra_meta))
        else:
            raise TypeError(f"Unsupported mesh item at index {idx}: {type(item)!r}")
    return out


def _part_role(part: dict[str, Any]) -> str:
    meta = part.get("meta") or {}
    role = str(meta.get("role", "")).strip().lower()
    if role:
        return role
    if meta.get("is_floor"):
        return "floor"
    if meta.get("mounted") or str(meta.get("anchor_type", "")).strip().lower() in STRUCTURAL_ANCHOR_TYPES:
        return "mounted"
    if meta.get("anchored"):
        return "structural"
    return "free"


def _is_part_floor(part: dict[str, Any], allow_legacy_regex: bool) -> bool:
    meta = part.get("meta") or {}
    if meta.get("is_floor") is True:
        return True
    if str(meta.get("role", "")).strip().lower() == "floor":
        return True
    if allow_legacy_regex and "plinth" in part["name"].lower():
        return True
    return False


def _is_part_anchored(part: dict[str, Any]) -> bool:
    """Return True ONLY when explicit metadata marks this part as structurally anchored/mounted."""
    meta = part.get("meta") or {}
    if meta.get("is_floor") is True:
        return True
    if meta.get("anchored") is True:
        return True
    if meta.get("mounted") is True:
        return True
    if str(meta.get("role", "")).strip().lower() in ANCHORED_ROLES:
        return True
    anchor_type = str(meta.get("anchor_type", "")).strip().lower()
    if anchor_type in STRUCTURAL_ANCHOR_TYPES:
        return True
    return False


def _prepare_hulls(
    parts: list[dict[str, Any]],
    *,
    use_coacd: bool,
    threshold: float = 0.05,
    max_convex_hull: int = 24,
    max_tris_direct: int = 12000,
    cache_dir: Path | str | None = None,
) -> int:
    """Attach CoACD convex hulls (or raw single hull when `use_coacd=False`) to every part."""
    total_hulls = 0
    for p in parts:
        if use_coacd:
            if p.get("hulls") is None:
                p["hulls"] = decompose_mesh_coacd(
                    p["verts"],
                    p["tris"],
                    threshold=threshold,
                    max_convex_hull=max_convex_hull,
                    max_tris_direct=max_tris_direct,
                    cache_dir=cache_dir,
                )
        else:
            valid = _validate_hull(p["verts"], p["tris"])
            p["hulls"] = [valid] if valid is not None else [(p["verts"], p["tris"])]
        total_hulls += len(p["hulls"])
    return total_hulls


# ---------------------------------------------------------------------------
# MuJoCo Exact Multi-Hull GJK/EPA Contact & Distance Queries
# ---------------------------------------------------------------------------


def aabb_gap(a: dict, b: dict) -> float:
    d = np.maximum(0.0, np.maximum(a["lo"] - b["hi"], b["lo"] - a["hi"]))
    return float(np.linalg.norm(d))


def exact_pair_distance_mujoco(pa: dict, pb: dict, margin: float = 0.60) -> float:
    """Exact concave-aware surface-to-surface GJK/EPA signed distance between two parts using MuJoCo 4.0.
    Body B has a free joint so MuJoCo NEVER skips static-static collision!"""
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]

    hulls_a = pa.get("hulls") or [(pa["verts"], pa["tris"])]
    for hi, (vv, ff) in enumerate(hulls_a):
        mn = f"ma_{hi}"
        m = spec.add_mesh()
        m.name = mn
        m.uservert = vv.astype(np.float32).ravel().tolist()
        m.userface = ff.astype(np.int32).ravel().tolist()
        g = spec.worldbody.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = mn
        g.margin = margin
        g.gap = margin

    bb = spec.worldbody.add_body()
    bb.name = "bb"
    jb = bb.add_joint()
    jb.type = mujoco.mjtJoint.mjJNT_FREE

    hulls_b = pb.get("hulls") or [(pb["verts"], pb["tris"])]
    for hi, (vv, ff) in enumerate(hulls_b):
        mn = f"mb_{hi}"
        m = spec.add_mesh()
        m.name = mn
        m.uservert = vv.astype(np.float32).ravel().tolist()
        m.userface = ff.astype(np.int32).ravel().tolist()
        g = bb.add_geom()
        g.type = mujoco.mjtGeom.mjGEOM_MESH
        g.meshname = mn
        g.margin = margin
        g.gap = margin

    try:
        model = spec.compile()
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)
        if data.ncon > 0:
            return float(min(data.contact[i].dist for i in range(data.ncon)))
    except Exception:
        pass
    return aabb_gap(pa, pb)


def compute_all_contacts_detailed(
    int_parts: list[dict],
    sh_parts: list[dict],
    margin: float,
) -> tuple[
    dict[tuple[int, int], float],
    dict[int, tuple[str, float]],
    dict[int, list[dict[str, Any]]],
    dict[tuple[int, int], list[dict[str, Any]]],
]:
    """Single-model MuJoCo GJK/EPA contact pass using CoACD hulls for BOTH shell and interior parts.

    Returns:
      - `int_pairs`: min signed distance per interior-interior pair `(i, j)`
      - `sh_hits`: `(shell_name, min_dist)` per interior index `i`
      - `sh_contacts`: full list of contact records `{shell, shell_idx, hull_lo, hull_hi, dist, pos, normal}`
        where `normal` points FROM shell INTO interior part `i` (so `normal[2] >= 0.55` is upward support!)
      - `int_contacts`: full list of contact records `{dist, pos, normal_on_a}` for `(a, b)` with `a < b`
    """
    spec = mujoco.MjSpec()
    spec.option.gravity = [0, 0, 0]

    geom_to_int: dict[int, int] = {}
    geom_to_sh: dict[int, tuple[int, str, np.ndarray, np.ndarray]] = {}
    sh_hull_bounds: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    # Add shell parts as static worldbody geoms (every CoACD hull as its own geom!)
    for si, sp in enumerate(sh_parts):
        hulls = sp.get("hulls") or [(sp["verts"], sp["tris"])]
        for hi, (vv, ff) in enumerate(hulls):
            mn = f"sh_{si}_{hi}"
            m = spec.add_mesh()
            m.name = mn
            m.uservert = vv.astype(np.float32).ravel().tolist()
            m.userface = ff.astype(np.int32).ravel().tolist()
            g = spec.worldbody.add_geom()
            g.name = mn
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = mn
            g.margin = margin
            g.gap = margin
            sh_hull_bounds[mn] = (vv.min(axis=0), vv.max(axis=0))

    # Add every interior part on its own free body with ALL of its CoACD hulls attached!
    for ii, ip in enumerate(int_parts):
        c = 0.5 * (ip["lo"] + ip["hi"])
        b = spec.worldbody.add_body()
        b.name = f"bi_{ii}"
        b.pos = c.tolist()
        j = b.add_joint()
        j.type = mujoco.mjtJoint.mjJNT_FREE

        hulls = ip.get("hulls") or [(ip["verts"], ip["tris"])]
        for hi, (vv, ff) in enumerate(hulls):
            mn = f"in_{ii}_{hi}"
            m = spec.add_mesh()
            m.name = mn
            m.uservert = (vv - c).astype(np.float32).ravel().tolist()
            m.userface = ff.astype(np.int32).ravel().tolist()
            g = b.add_geom()
            g.name = mn
            g.type = mujoco.mjtGeom.mjGEOM_MESH
            g.meshname = mn
            g.margin = margin
            g.gap = margin

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    for gid in range(model.ngeom):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        if nm.startswith("in_"):
            geom_to_int[gid] = int(nm.split("_")[1])
        elif nm.startswith("sh_"):
            si = int(nm.split("_")[1])
            hlo, hhi = sh_hull_bounds[nm]
            geom_to_sh[gid] = (si, sh_parts[si]["name"], hlo, hhi)

    int_pairs: dict[tuple[int, int], float] = {}
    sh_hits: dict[int, tuple[str, float]] = {}
    sh_contacts: dict[int, list[dict[str, Any]]] = {}
    int_contacts: dict[tuple[int, int], list[dict[str, Any]]] = {}

    for ci in range(data.ncon):
        c = data.contact[ci]
        g1, g2 = int(c.geom1), int(c.geom2)
        d = float(c.dist)
        pos = np.asarray(c.pos, dtype=np.float64).copy()
        # MuJoCo convention: c.frame[:3] points from geom1 -> geom2.
        n12 = np.asarray(c.frame[:3], dtype=np.float64).copy()

        i1 = geom_to_int.get(g1)
        i2 = geom_to_int.get(g2)
        if i1 is not None and i2 is not None:
            if i1 == i2:
                continue
            if i1 < i2:
                k = (i1, i2)
                normal_on_a = -n12  # from i2 (geom2) -> i1 (geom1)
            else:
                k = (i2, i1)
                normal_on_a = n12  # from i1 (geom1) -> i2 (geom2)
            if k not in int_pairs or d < int_pairs[k]:
                int_pairs[k] = d
            int_contacts.setdefault(k, []).append({
                "dist": d,
                "pos": pos,
                "normal_on_a": normal_on_a,
            })
        elif i1 is not None and g2 in geom_to_sh:
            si, sn, hlo, hhi = geom_to_sh[g2]
            normal_on_part = -n12  # from shell (geom2) -> part i1 (geom1)
            if i1 not in sh_hits or d < sh_hits[i1][1]:
                sh_hits[i1] = (sn, d)
            sh_contacts.setdefault(i1, []).append({
                "shell": sn,
                "shell_idx": si,
                "hull_lo": hlo,
                "hull_hi": hhi,
                "dist": d,
                "pos": pos,
                "normal": normal_on_part,
            })
        elif i2 is not None and g1 in geom_to_sh:
            si, sn, hlo, hhi = geom_to_sh[g1]
            normal_on_part = n12  # from shell (geom1) -> part i2 (geom2)
            if i2 not in sh_hits or d < sh_hits[i2][1]:
                sh_hits[i2] = (sn, d)
            sh_contacts.setdefault(i2, []).append({
                "shell": sn,
                "shell_idx": si,
                "hull_lo": hlo,
                "hull_hi": hhi,
                "dist": d,
                "pos": pos,
                "normal": normal_on_part,
            })

    return int_pairs, sh_hits, sh_contacts, int_contacts


def compute_all_contacts_fast(
    int_parts: list[dict],
    sh_parts: list[dict],
    margin: float,
) -> tuple[dict[tuple[int, int], float], dict[int, tuple[str, float]]]:
    """Backward-compatible wrapper returning `(int_pairs, sh_hits)` with CoACD multi-hull contacts."""
    int_pairs, sh_hits, _, _ = compute_all_contacts_detailed(int_parts, sh_parts, margin)
    return int_pairs, sh_hits


# ---------------------------------------------------------------------------
# Conformal Ring Check (metadata-driven with legacy regex fallback)
# ---------------------------------------------------------------------------


def audit_conformal_rings(
    int_parts: list[dict],
    max_radial_gap_mm: float = 6.5,
    use_legacy_regex: bool = True,
) -> list[dict]:
    """Catch loose/polygonal 'hula-hoop' rings, hoops, collars & bands around revolved hosts.

    Uses explicit metadata (`is_ring`/`is_hoop` + optional `ring_host`) when provided, and only
    falls back to legacy `hoop|barrel` regex heuristics when `use_legacy_regex=True`.
    """
    ring_re = re.compile(r"(hoop|_hp\d|bhoop|rhoop|band|tire|collar)", re.I)
    host_re = re.compile(r"(barrel|bbar|bucket|gbucket|keg|churn|wheel|millstone|hub|body)", re.I)
    issues = []
    for rp in int_parts:
        rmeta = rp.get("meta") or {}
        is_ring = bool(rmeta.get("is_ring") or rmeta.get("is_hoop"))
        if not is_ring:
            if not use_legacy_regex or not ring_re.search(rp["name"]):
                continue
        explicit_host = rmeta.get("ring_host")
        r_lo, r_hi = rp["lo"], rp["hi"]
        rcx = 0.5 * (r_lo[0] + r_hi[0])
        rcy = 0.5 * (r_lo[1] + r_hi[1])
        rz0, rz1 = float(r_lo[2]), float(r_hi[2])

        best_host = None
        for hp in int_parts:
            if hp is rp:
                continue
            if explicit_host:
                if hp["name"] != explicit_host:
                    continue
            else:
                hmeta = hp.get("meta") or {}
                if not hmeta.get("is_ring_host"):
                    if not use_legacy_regex or not host_re.search(hp["name"]):
                        continue
            hcx = 0.5 * (hp["lo"][0] + hp["hi"][0])
            hcy = 0.5 * (hp["lo"][1] + hp["hi"][1])
            if math.hypot(hcx - rcx, hcy - rcy) < 0.06 and hp["lo"][2] <= rz0 + 0.02 and hp["hi"][2] >= rz1 - 0.02:
                best_host = hp
                break
        if best_host is None:
            continue

        rv = rp["verts"]
        r_rad = np.hypot(rv[:, 0] - rcx, rv[:, 1] - rcy)
        r_inner_thresh = float(np.percentile(r_rad, 45)) + 0.002
        inner_r = r_rad[r_rad <= r_inner_thresh]

        hv = best_host["verts"]
        z_pad = max(0.05, (rz1 - rz0) * 1.2)
        h_slice = hv[(hv[:, 2] >= rz0 - z_pad) & (hv[:, 2] <= rz1 + z_pad)]
        if len(h_slice) < 8:
            continue
        h_rad = np.hypot(h_slice[:, 0] - rcx, h_slice[:, 1] - rcy)
        host_r = float(np.percentile(h_rad, 92))
        max_ring_inner_r = float(np.max(inner_r))
        radial_gap_mm = (max_ring_inner_r - host_r) * 1000.0
        inner_pts = rv[r_rad <= r_inner_thresh]
        angs = np.round(np.degrees(np.arctan2(inner_pts[:, 1] - rcy, inner_pts[:, 0] - rcx)) / 3.0)
        n_sides_est = len(np.unique(angs))

        if radial_gap_mm > max_radial_gap_mm or n_sides_est < 16:
            issues.append({
                "ring": rp["name"],
                "host": best_host["name"],
                "max_radial_gap_mm": round(radial_gap_mm, 1),
                "ring_sides": int(n_sides_est),
                "reason": (
                    f"loose/polygonal hoop: {n_sides_est} sides & {radial_gap_mm:.1f}mm radial air gap "
                    f"(must be >=16 sides and <={max_radial_gap_mm}mm conformal fit!)"
                ),
            })
    return issues


# ---------------------------------------------------------------------------
# Vertical Support vs Lateral Wall-Graze / Cantilever Classification
# ---------------------------------------------------------------------------


def _evaluate_support_contacts(
    part: dict[str, Any],
    contacts: list[dict[str, Any]],
    max_gap_m: float,
) -> dict[str, Any]:
    """Classify a part's contacts against static supporters (shell + anchored parts).

    Distinguishes:
      - `vertical_support`: `n_z >= 0.55` AND CoM lies inside 2D support polygon
      - `cantilever_overhang`: `n_z >= 0.55` BUT CoM overhangs past the support footprint
      - `lateral_wall_graze`: contact within `max_gap_m` BUT `max_normal_z < 0.55` (wall/ceiling)
      - `floating`: no contact within `max_gap_m`
    """
    near = [c for c in contacts if c["dist"] <= max_gap_m]
    if not near:
        return {
            "kind": "floating",
            "supported": False,
            "min_dist": min((c["dist"] for c in contacts), default=float("inf")),
            "max_normal_z": None,
            "overhang_m": float("inf"),
            "nearest_supporter": None,
        }

    best_c = min(near, key=lambda c: c["dist"])
    max_nz = max(float(c["normal"][2]) for c in near)
    upward = [c for c in near if float(c["normal"][2]) >= UPWARD_NORMAL_Z_MIN]

    if not upward:
        return {
            "kind": "lateral_wall_graze",
            "supported": False,
            "min_dist": float(best_c["dist"]),
            "max_normal_z": max_nz,
            "overhang_m": float("inf"),
            "nearest_supporter": best_c["shell"],
        }

    # Collect 2D XY contact footprint from all upward-supporting contacts
    pts_xy: list[np.ndarray] = [c["pos"][:2] for c in upward]

    # When separated by a small air gap (0 < dist <= max_gap_m), MuJoCo GJK emits a single
    # closest witness point instead of the full face-face manifold. Augment with bottom vertices
    # of the part that lie directly above the contacting supporter hull's XY footprint so flat
    # seated parts with a 1-3 mm air gap aren't falsely flagged while overhanging cantilevers are.
    min_up_dist = min(float(c["dist"]) for c in upward)
    if len(pts_xy) < 3 and min_up_dist > 0.0:
        verts = part["verts"]
        z_cut = float(part["lo"][2]) + min_up_dist + 0.005
        bot_verts = verts[verts[:, 2] <= z_cut]
        if len(bot_verts) > 0:
            for c in upward:
                hlo = c.get("hull_lo")
                hhi = c.get("hull_hi")
                if hlo is not None and hhi is not None:
                    mask = (
                        (bot_verts[:, 0] >= hlo[0] - 0.002)
                        & (bot_verts[:, 0] <= hhi[0] + 0.002)
                        & (bot_verts[:, 1] >= hlo[1] - 0.002)
                        & (bot_verts[:, 1] <= hhi[1] + 0.002)
                    )
                    for bv in bot_verts[mask]:
                        pts_xy.append(bv[:2])

    com_xy = np.asarray(part["com"][:2], dtype=np.float64)
    in_poly, overhang_m = _point_in_support_polygon_2d(com_xy, np.asarray(pts_xy, dtype=np.float64), tol_m=0.005)
    best_up = min(upward, key=lambda c: c["dist"])

    if in_poly:
        return {
            "kind": "vertical_support",
            "supported": True,
            "min_dist": float(best_up["dist"]),
            "max_normal_z": max_nz,
            "overhang_m": 0.0,
            "nearest_supporter": best_up["shell"],
        }

    return {
        "kind": "cantilever_overhang",
        "supported": False,
        "min_dist": float(best_up["dist"]),
        "max_normal_z": max_nz,
        "overhang_m": float(overhang_m),
        "nearest_supporter": best_up["shell"],
    }


# ---------------------------------------------------------------------------
# Standalone Public Physics Audit API (trimesh + coacd + mujoco, zero model-bench dep)
# ---------------------------------------------------------------------------


def audit_scene_stability(
    shell_meshes: Any,
    part_meshes: Any,
    part_metadata: Any = None,
    use_coacd: bool = True,
    drop_duration_s: float = 0.6,
    disp_tol_m: float = 0.015,
    rot_tol_deg: float = 8.0,
    max_gap_mm: float = 10.0,
    drop_test: bool = True,
    cache_dir: Path | str | None = None,
    scene_label: str = "scene",
) -> dict[str, Any]:
    """Standalone CoACD + MuJoCo 4.0 structural support & gravity-stability auditor.

    Works directly with `trimesh.Trimesh`, `(verts, faces)`, or part dicts — zero external
    `model-bench` dependency required!

    Args:
        shell_meshes: Static environment/shell mesh(es) (alcove, room, building shell, or None).
        part_meshes: Interior / scene object mesh(es) to audit.
        part_metadata: Optional per-part metadata (dict by name/index or list of dicts) supporting
            `role` (`"floor"|"wall"|"structural"|"mounted"|"free"`), `is_floor`, `anchored`,
            `mounted`, `anchor_type` (e.g. `"structural_bracket"`), `support_parent`, `density`.
            When `None`, legacy `hoop|barrel|plinth` regex heuristics are used as fallback.
        use_coacd: Decompose non-convex shell and interior meshes with CoACD (default `True`).
        drop_duration_s: MuJoCo 6-DOF gravity simulation duration in seconds (default `0.6`).
        disp_tol_m: Max allowed body center displacement in meters (default `0.015` = 15 mm).
        rot_tol_deg: Max allowed body rotation in degrees (default `8.0`).
        max_gap_mm: Max contact gap in mm for surface-graph connectivity (default `10.0`).
        drop_test: Whether to run the MuJoCo gravity drop & tipping simulation (default `True`).
        cache_dir: Optional directory for persistent CoACD convex hull caching.
        scene_label: Label included in the `"interior"` field of the JSON report.
    """
    use_legacy_regex = part_metadata is None
    sh_parts = _normalize_mesh_list(shell_meshes, prefix="shell", metadata=part_metadata if isinstance(part_metadata, dict) else None)
    int_parts = _normalize_mesh_list(part_meshes, prefix="part", metadata=part_metadata)

    n_int = len(int_parts)
    if n_int == 0:
        return {
            "passed": True,
            "interior": scene_label,
            "total_parts": 0,
            "supported_parts": 0,
            "floating_count": 0,
            "drop_failure_count": 0,
            "ring_fit_issue_count": 0,
            "lateral_grazing_count": 0,
            "cantilever_overhang_count": 0,
            "use_coacd": use_coacd,
            "coacd_hull_counts": {"shell": 0, "parts": 0},
            "max_disp_mm": 0.0,
            "max_rot_deg": 0.0,
            "floating_parts": [],
            "drop_failures": [],
            "ring_fit_issues": [],
            "part_reports": [],
        }

    # 1. CoACD convex decomposition for BOTH concave shell and concave interior meshes
    sh_hull_count = _prepare_hulls(sh_parts, use_coacd=use_coacd, cache_dir=cache_dir)
    int_hull_count = _prepare_hulls(int_parts, use_coacd=use_coacd, cache_dir=cache_dir)

    max_gap_m = max_gap_mm / 1000.0

    # Determine explicit floor elevation without inventing phantom floors under floating parts!
    explicit_floor_parts = [p for p in sh_parts if _is_part_floor(p, allow_legacy_regex=use_legacy_regex)]
    explicit_int_floors = [p for p in int_parts if _is_part_floor(p, allow_legacy_regex=False)]
    has_explicit_floor_plane = False
    floor_z: float | None = None

    if explicit_floor_parts:
        floor_z = float(max(p["hi"][2] for p in explicit_floor_parts))
        has_explicit_floor_plane = True
    elif explicit_int_floors:
        floor_z = float(max(p["hi"][2] for p in explicit_int_floors))
        has_explicit_floor_plane = False
    elif not sh_parts:
        # Standalone assembly with no shell -> ground plane at lowest part bottom
        floor_z = float(min(p["lo"][2] for p in int_parts))
        has_explicit_floor_plane = True
    else:
        # Shell exists (e.g., concave alcove) without separate floor metadata:
        # rely on exact CoACD shell contacts; safety floor plane stays far below shell bottom.
        floor_z = None
        has_explicit_floor_plane = False

    # 2. Single fast concave-exact MuJoCo GJK/EPA contact pass (CoACD hulls on shell + interior!)
    contact_margin = max(0.04, max_gap_m * 2.0)
    int_pairs, sh_hits, sh_contacts, int_contacts = compute_all_contacts_detailed(
        int_parts, sh_parts, margin=contact_margin
    )

    is_anchored = [_is_part_anchored(p) for p in int_parts]
    roles = [_part_role(p) for p in int_parts]

    # Build adjacency graph among free interior parts (anchored interior parts act as static supporters!)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n_int)]
    anchored_support_contacts: dict[int, list[dict[str, Any]]] = {i: list(sh_contacts.get(i, [])) for i in range(n_int)}

    for (i, j), d in int_pairs.items():
        if d > max_gap_m:
            continue
        if is_anchored[i] and not is_anchored[j]:
            for c in int_contacts.get((i, j), []):
                anchored_support_contacts[j].append({
                    "shell": int_parts[i]["name"],
                    "shell_idx": -1 - i,
                    "hull_lo": int_parts[i]["lo"],
                    "hull_hi": int_parts[i]["hi"],
                    "dist": c["dist"],
                    "pos": c["pos"],
                    "normal": -c["normal_on_a"],  # from anchored i -> free j
                })
        elif is_anchored[j] and not is_anchored[i]:
            for c in int_contacts.get((i, j), []):
                anchored_support_contacts[i].append({
                    "shell": int_parts[j]["name"],
                    "shell_idx": -1 - j,
                    "hull_lo": int_parts[j]["lo"],
                    "hull_hi": int_parts[j]["hi"],
                    "dist": c["dist"],
                    "pos": c["pos"],
                    "normal": c["normal_on_a"],  # from anchored j -> free i
                })
        elif not is_anchored[i] and not is_anchored[j]:
            adj[i].append((j, d))
            adj[j].append((i, d))

    # 3. Classify static support for every interior part (vertical support vs lateral wall-graze vs cantilever!)
    grounded = [False] * n_int
    ground_reason = [""] * n_int
    support_eval: list[dict[str, Any]] = [{} for _ in range(n_int)]

    for i, pi in enumerate(int_parts):
        if is_anchored[i]:
            grounded[i] = True
            ground_reason[i] = f"anchored:{roles[i]}"
            support_eval[i] = {
                "kind": "anchored",
                "supported": True,
                "min_dist": 0.0,
                "max_normal_z": 1.0,
                "overhang_m": 0.0,
                "nearest_supporter": roles[i],
            }
            continue

        ev = _evaluate_support_contacts(pi, anchored_support_contacts[i], max_gap_m)
        support_eval[i] = ev

        if ev["supported"]:
            grounded[i] = True
            ground_reason[i] = f"vertical:{ev['nearest_supporter']}({ev['min_dist'] * 1000:.1f}mm)"
        elif has_explicit_floor_plane and floor_z is not None and float(pi["lo"][2]) <= floor_z + max_gap_m + 0.002:
            grounded[i] = True
            ground_reason[i] = f"floor(z={floor_z:.3f})"
            support_eval[i] = {
                "kind": "vertical_support",
                "supported": True,
                "min_dist": max(0.0, float(pi["lo"][2]) - floor_z),
                "max_normal_z": 1.0,
                "overhang_m": 0.0,
                "nearest_supporter": f"floor(z={floor_z:.3f})",
            }
        elif ev["kind"] == "lateral_wall_graze":
            ground_reason[i] = f"lateral_wall_graze:{ev['nearest_supporter']}(nz={ev['max_normal_z']:.2f})"
        elif ev["kind"] == "cantilever_overhang":
            ground_reason[i] = (
                f"cantilever_overhang:{ev['nearest_supporter']}(overhang={ev['overhang_m'] * 1000:.1f}mm)"
            )

        # Optional explicit `support_parent` metadata validation
        sp_name = (pi.get("meta") or {}).get("support_parent")
        if sp_name and grounded[i]:
            # Verify the part actually contacts its declared support_parent if it isn't anchored
            matched_parent = any(
                c["shell"] == sp_name and c["dist"] <= max_gap_m
                for c in anchored_support_contacts[i]
            ) or any(
                int_parts[nbr]["name"] == sp_name
                for nbr, _ in adj[i]
            )
            if not matched_parent and not (has_explicit_floor_plane and sp_name == "floor"):
                # Keep grounded if truly resting on another vertical surface, but record note
                support_eval[i]["support_parent_mismatch"] = str(sp_name)

    # BFS propagate support across touching free-part structural joints
    supported = list(grounded)
    q = deque(i for i in range(n_int) if grounded[i])
    while q:
        u = q.popleft()
        for v, d in adj[u]:
            if not supported[v]:
                supported[v] = True
                ground_reason[v] = f"via:{int_parts[u]['name']}({d * 1000:.1f}mm)"
                q.append(v)

    # 4. Diagnose every unsupported / floating / lateral-grazing / cantilevered part with exact GJK distance
    floating: list[dict[str, Any]] = []
    lateral_grazing_count = 0
    cantilever_overhang_count = 0

    for i, pi in enumerate(int_parts):
        if supported[i]:
            continue
        ev = support_eval[i]
        kind = ev.get("kind", "floating")
        if kind == "lateral_wall_graze":
            lateral_grazing_count += 1
        elif kind == "cantilever_overhang":
            cantilever_overhang_count += 1

        best_d = 1e9
        best_nm = "none"
        cands = []
        for j, pj in enumerate(int_parts):
            if i == j:
                continue
            cands.append((aabb_gap(pi, pj), pj["name"], pj))
        for sp in sh_parts:
            cands.append((aabb_gap(pi, sp), f"shell:{sp['name']}", sp))
        cands.sort(key=lambda x: x[0])
        for ag, nm, pt in cands[:6]:
            if ag > best_d:
                break
            d = exact_pair_distance_mujoco(pi, pt, margin=max(0.6, ag + 0.25))
            if d < best_d:
                best_d = d
                best_nm = nm

        entry: dict[str, Any] = {
            "part": pi["name"],
            "issue": kind,
            "lo": [round(float(x), 3) for x in pi["lo"]],
            "hi": [round(float(x), 3) for x in pi["hi"]],
            "nearest": best_nm,
            "gap_mm": round(best_d * 1000.0, 1),
        }
        if ev.get("max_normal_z") is not None:
            entry["max_normal_z"] = round(float(ev["max_normal_z"]), 3)
        if math.isfinite(ev.get("overhang_m", float("inf"))):
            entry["overhang_mm"] = round(float(ev["overhang_m"]) * 1000.0, 1)
        floating.append(entry)

    # 5. Real MuJoCo 4.0 6-DOF Gravity Drop & Torque/Tipping Test on EVERY non-anchored cluster!
    #    NEVER skips wall-grazing (`shell:`) or cantilevered clusters!
    drop_failures: list[dict[str, Any]] = []
    part_disp_mm: dict[int, float] = {}
    part_rot_deg: dict[int, float] = {}
    max_disp_mm = 0.0
    max_rot_deg = 0.0

    if drop_test and n_int > 0:
        vis = [False] * n_int
        clusters: list[list[int]] = []
        for i in range(n_int):
            if is_anchored[i] or vis[i]:
                continue
            comp = []
            dq = deque([i])
            vis[i] = True
            while dq:
                u = dq.popleft()
                comp.append(u)
                for v, _ in adj[u]:
                    if not is_anchored[v] and not vis[v]:
                        vis[v] = True
                        dq.append(v)
            clusters.append(comp)

        if clusters:
            spec = mujoco.MjSpec()
            spec.option.gravity = [0.0, 0.0, -9.81]
            dt = 0.004
            spec.option.timestep = dt

            # Static worldbody geoms: ALL CoACD-decomposed shell meshes
            for si, sp in enumerate(sh_parts):
                hulls = sp.get("hulls") or [(sp["verts"], sp["tris"])]
                for hi, (vv, ff) in enumerate(hulls):
                    mn = f"dsh_{si}_{hi}"
                    m = spec.add_mesh()
                    m.name = mn
                    m.uservert = vv.astype(np.float32).ravel().tolist()
                    m.userface = ff.astype(np.int32).ravel().tolist()
                    g = spec.worldbody.add_geom()
                    g.name = mn
                    g.type = mujoco.mjtGeom.mjGEOM_MESH
                    g.meshname = mn
                    g.friction = [0.6, 0.005, 0.0001]

            # Static worldbody geoms: ALL explicitly anchored/mounted interior parts
            for ai, ap in enumerate(int_parts):
                if not is_anchored[ai]:
                    continue
                hulls = ap.get("hulls") or [(ap["verts"], ap["tris"])]
                for hi, (vv, ff) in enumerate(hulls):
                    mn = f"dan_{ai}_{hi}"
                    m = spec.add_mesh()
                    m.name = mn
                    m.uservert = vv.astype(np.float32).ravel().tolist()
                    m.userface = ff.astype(np.int32).ravel().tolist()
                    g = spec.worldbody.add_geom()
                    g.name = mn
                    g.type = mujoco.mjtGeom.mjGEOM_MESH
                    g.meshname = mn
                    g.friction = [0.6, 0.005, 0.0001]

            # Floor plane: ONLY when standalone (no shell) or explicit floor plane;
            # otherwise add a deep safety catch plane far below shell bottom so falling parts stay finite.
            if has_explicit_floor_plane and floor_z is not None:
                fg = spec.worldbody.add_geom()
                fg.name = "floor_plane"
                fg.type = mujoco.mjtGeom.mjGEOM_PLANE
                fg.pos = [0.0, 0.0, floor_z]
                fg.size = [50.0, 50.0, 0.1]
                fg.friction = [0.6, 0.005, 0.0001]
            else:
                all_lo_z = [float(p["lo"][2]) for p in (sh_parts + int_parts)]
                catch_z = min(all_lo_z) - 5.0
                fg = spec.worldbody.add_geom()
                fg.name = "safety_catch_plane"
                fg.type = mujoco.mjtGeom.mjGEOM_PLANE
                fg.pos = [0.0, 0.0, catch_z]
                fg.size = [50.0, 50.0, 0.1]

            # Free bodies: EVERY non-anchored connected cluster (with all CoACD hulls!)
            tracked: list[tuple[int, str, list[int], list[str], str]] = []
            for ci, comp in enumerate(clusters):
                pts = [int_parts[idx] for idx in comp]
                c_lo = np.min([p["lo"] for p in pts], axis=0)
                c_hi = np.max([p["hi"] for p in pts], axis=0)
                center = 0.5 * (c_lo + c_hi)

                body = spec.worldbody.add_body()
                body.name = f"cl_{ci}"
                body.pos = center.tolist()
                j = body.add_joint()
                j.type = mujoco.mjtJoint.mjJNT_FREE

                for pi_i, pt in enumerate(pts):
                    hulls = pt.get("hulls") or [(pt["verts"], pt["tris"])]
                    for hi, (vv, ff) in enumerate(hulls):
                        mname = f"cm_{ci}_{pi_i}_{hi}"
                        m = spec.add_mesh()
                        m.name = mname
                        m.uservert = (vv - center).astype(np.float32).ravel().tolist()
                        m.userface = ff.astype(np.int32).ravel().tolist()
                        g = body.add_geom()
                        g.type = mujoco.mjtGeom.mjGEOM_MESH
                        g.meshname = mname
                        g.density = float(pt["density"])
                        g.friction = [0.6, 0.005, 0.0001]

                # Determine dominant cluster support kind for diagnostics
                kinds = [support_eval[idx].get("kind", "floating") for idx in comp]
                if "vertical_support" in kinds:
                    cluster_kind = "vertical_support"
                elif "cantilever_overhang" in kinds:
                    cluster_kind = "cantilever_overhang"
                elif "lateral_wall_graze" in kinds:
                    cluster_kind = "lateral_wall_graze"
                else:
                    cluster_kind = "floating"

                tracked.append((ci, f"cl_{ci}", comp, [pt["name"] for pt in pts[:4]], cluster_kind))

            model = spec.compile()
            data = mujoco.MjData(model)
            mujoco.mj_forward(model, data)

            init_states: dict[str, tuple[np.ndarray, np.ndarray]] = {}
            for _, bname, _, _, _ in tracked:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                init_states[bname] = (data.xpos[bid].copy(), data.xquat[bid].copy())

            n_steps = max(1, int(round(drop_duration_s / dt)))
            for _ in range(n_steps):
                mujoco.mj_step(model, data)

            for ci, bname, comp, sample_names, cluster_kind in tracked:
                bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
                init_pos, init_quat = init_states[bname]
                cur_pos = data.xpos[bid]
                cur_quat = data.xquat[bid]

                drop_m = float(init_pos[2] - cur_pos[2])
                disp_m = float(np.linalg.norm(cur_pos - init_pos))
                qdot = min(1.0, abs(float(np.dot(init_quat, cur_quat))))
                tilt_deg = math.degrees(2.0 * math.acos(qdot))

                drop_mm = drop_m * 1000.0
                disp_mm = disp_m * 1000.0
                max_disp_mm = max(max_disp_mm, disp_mm)
                max_rot_deg = max(max_rot_deg, tilt_deg)
                for idx in comp:
                    part_disp_mm[idx] = disp_mm
                    part_rot_deg[idx] = tilt_deg

                if disp_m > disp_tol_m or tilt_deg > rot_tol_deg:
                    drop_failures.append({
                        "cluster": sample_names,
                        "parts": len(comp),
                        "support_kind": cluster_kind,
                        "drop_mm": round(drop_mm, 1),
                        "disp_mm": round(disp_mm, 1),
                        "disp_m": round(disp_m, 4),
                        "tilt_deg": round(tilt_deg, 1),
                        "rot_deg": round(tilt_deg, 1),
                    })

    ring_fit_issues = audit_conformal_rings(int_parts, use_legacy_regex=use_legacy_regex)
    floating.sort(key=lambda x: -x["gap_mm"])

    part_reports: list[dict[str, Any]] = []
    for i, pi in enumerate(int_parts):
        ev = support_eval[i]
        d_mm = part_disp_mm.get(i, 0.0)
        r_deg = part_rot_deg.get(i, 0.0)
        p_passed = bool(supported[i]) and (d_mm <= disp_tol_m * 1000.0) and (r_deg <= rot_tol_deg)
        rep: dict[str, Any] = {
            "name": pi["name"],
            "role": roles[i],
            "anchored": is_anchored[i],
            "support_kind": ev.get("kind", "floating"),
            "grounded": grounded[i],
            "supported": supported[i],
            "ground_reason": ground_reason[i],
            "disp_mm": round(d_mm, 2),
            "rot_deg": round(r_deg, 2),
            "passed": p_passed,
        }
        if ev.get("max_normal_z") is not None:
            rep["max_normal_z"] = round(float(ev["max_normal_z"]), 3)
        if math.isfinite(ev.get("overhang_m", float("inf"))):
            rep["overhang_mm"] = round(float(ev["overhang_m"]) * 1000.0, 1)
        part_reports.append(rep)

    passed = (len(floating) == 0) and (len(drop_failures) == 0) and (len(ring_fit_issues) == 0)
    return {
        "passed": passed,
        "interior": scene_label,
        "total_parts": n_int,
        "supported_parts": sum(supported),
        "floating_count": len(floating),
        "drop_failure_count": len(drop_failures),
        "ring_fit_issue_count": len(ring_fit_issues),
        "lateral_grazing_count": lateral_grazing_count,
        "cantilever_overhang_count": cantilever_overhang_count,
        "use_coacd": use_coacd,
        "coacd_hull_counts": {"shell": sh_hull_count, "parts": int_hull_count},
        "max_disp_mm": round(max_disp_mm, 2),
        "max_rot_deg": round(max_rot_deg, 2),
        "floating_parts": floating[:25],
        "drop_failures": drop_failures[:12],
        "ring_fit_issues": ring_fit_issues[:16],
        "part_reports": part_reports,
    }


def audit_support(
    shell_doc: Path | None,
    interior_doc: Path,
    max_gap_mm: float = 10.0,
    drop_test: bool = True,
    *,
    use_coacd: bool = True,
    part_metadata: Any = None,
    drop_duration_s: float = 0.6,
    disp_tol_m: float = 0.015,
    rot_tol_deg: float = 8.0,
) -> dict[str, Any]:
    """File-based CLI entry point preserving the full JSON output contract."""
    int_parts = export_parts(interior_doc)
    sh_parts = export_parts(shell_doc) if (shell_doc and shell_doc.exists()) else []
    return audit_scene_stability(
        shell_meshes=sh_parts,
        part_meshes=int_parts,
        part_metadata=part_metadata,
        use_coacd=use_coacd,
        drop_duration_s=drop_duration_s,
        disp_tol_m=disp_tol_m,
        rot_tol_deg=rot_tol_deg,
        max_gap_mm=max_gap_mm,
        drop_test=drop_test,
        scene_label=str(interior_doc.name),
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shell", default="")
    ap.add_argument("--interior", required=True)
    ap.add_argument("--max-gap-mm", type=float, default=10.0)
    ap.add_argument("--no-drop", action="store_true")
    ap.add_argument("--no-coacd", action="store_true")
    ap.add_argument("--metadata", default="", help="Optional JSON file with per-part metadata")
    ap.add_argument("--drop-duration", type=float, default=0.6)
    ap.add_argument("--disp-tol-mm", type=float, default=15.0)
    ap.add_argument("--rot-tol-deg", type=float, default=8.0)
    args = ap.parse_args()

    meta = None
    if args.metadata:
        meta = json.loads(Path(args.metadata).read_text(encoding="utf-8"))

    res = audit_support(
        Path(args.shell).resolve() if args.shell else None,
        Path(args.interior).resolve(),
        max_gap_mm=args.max_gap_mm,
        drop_test=not args.no_drop,
        use_coacd=not args.no_coacd,
        part_metadata=meta,
        drop_duration_s=args.drop_duration,
        disp_tol_m=args.disp_tol_mm / 1000.0,
        rot_tol_deg=args.rot_tol_deg,
    )
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["passed"] else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Ambient occlusion of a mesh, ray traced onto its own UV atlas ($0 CPU, Jolteon's BVH).

PROTOTYPE. What `cinema-mesh` baked in Blender's Cycles (bake type AO, no selected-to-active),
with the same estimator: at each texel centre, of `rays` cosine-weighted directions about the
smooth normal, the share that leaves the surface (is above its face) and meets nothing within
`distance_m`. 1 is open, 0 enclosed; Cycles' default reach is 10 m.

  - Smooth normals are the angle-weighted normals of position-welded vertices, as Blender shades
    a smooth mesh; `normals="face"` aims the hemisphere along each face instead.
  - Directions are a Fibonacci lattice in the unit square, shifted per texel by a hash of its
    index (Cranley-Patterson rotation), so 16 rays are stratified rather than random, and the
    bake is the same on every run and engine.
  - On Jolteon the rasteriser and the rays (any-hit queries) run in the native shim on every
    core; elsewhere NumPy builds the same rays for Embree (one core) or the NumPy engine.
  - Island-border texels without a centre sample get one at the nearest point of the nearest
    triangle (`conservative`), and every texel outside the charts takes the nearest baked
    value, like the normal bake (`cage_atlas_bake`).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from cage_atlas_bake import BORDER_INSET, _NativeRaster, _python_chunks, fill_empty_texels, rasterize_uv_border
from cage_ray_bake import RayScene, cage_vertex_normals, weld_by_position
from mesh_repair_guard import _validate_mesh_arrays

SLOW_BACKEND_RAYS = 1_000_000      # above this many rays the NumPy ray engine is refused
GOLDEN = np.float32(0.618034)      # the lattice's second coordinate steps by 1 / golden ratio


@dataclass
class AOBakeResult:
    """`ao_map` [R, R] uint8 (255 = open; linear, "Non-Color"), `coverage` [R, R] (texels on a chart)."""

    ao_map: np.ndarray
    coverage: np.ndarray
    stats: dict[str, Any] = field(default_factory=dict)

    def save(self, path: str | Path) -> Path:
        from PIL import Image

        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.ao_map).save(out)
        return out


def hash32(x: np.ndarray | int) -> np.ndarray:
    """lowbias32 (C. Wellons) on uint32, wrapping: the twin of the shim's `hash32`."""
    h = np.array(x, dtype=np.uint32, copy=True)
    h ^= h >> np.uint32(16)
    h *= np.uint32(0x7FEB352D)
    h ^= h >> np.uint32(15)
    h *= np.uint32(0x846CA68B)
    h ^= h >> np.uint32(16)
    return h


def ao_shift(key: np.ndarray, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """The lattice shift of each sample `key`: two float32 numbers in [0, 1)."""
    s = hash32(np.uint32((int(seed) + 0x9E3779B9) & 0xFFFFFFFF))
    h1 = hash32(np.asarray(key, dtype=np.uint32) ^ s)
    h2 = hash32(h1 ^ np.uint32(0x68E31DA4))
    scale = np.float32(1.0 / 16_777_216.0)
    return (h1 >> np.uint32(8)).astype(np.float32) * scale, (h2 >> np.uint32(8)).astype(np.float32) * scale


def ao_direction(normal: np.ndarray, o1: np.ndarray, o2: np.ndarray, k: int, rays: int) -> np.ndarray:
    """Direction `k` of `rays` about each unit `normal` [n, 3] (float32), as the shim's `jr_ao` makes it.

    Lattice point `((k + 0.5) / rays, k * GOLDEN)` shifted by `(o1, o2)` mod 1, mapped to the
    cosine-weighted hemisphere (Malley), in the basis of Duff et al. 2017.
    """
    n = np.asarray(normal, dtype=np.float32)
    f = np.float32
    u1 = (f(k) + f(0.5)) / f(rays) + o1
    u1 = u1 - np.floor(u1)
    u2 = f(k) * GOLDEN + o2
    u2 = u2 - np.floor(u2)
    r = np.sqrt(u1)
    phi = f(2.0 * np.pi) * u2
    sign = np.where(n[:, 2] >= 0, f(1.0), f(-1.0))
    a = f(-1.0) / (sign + n[:, 2])
    b = n[:, 0] * n[:, 1] * a
    t = np.column_stack([f(1.0) + sign * n[:, 0] * n[:, 0] * a, sign * b, -sign * n[:, 0]])
    bt = np.column_stack([b, sign + n[:, 1] * n[:, 1] * a, -n[:, 1]])
    up = np.sqrt(np.maximum(f(1.0) - u1, f(0.0)))
    return t * (r * np.cos(phi))[:, None] + bt * (r * np.sin(phi))[:, None] + n * up[:, None]


def bake_ambient_occlusion(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    *,
    atlas_size: int = 2048,
    rays: int = 16,
    distance_m: float = 10.0,
    normals: str = "smooth",
    conservative: bool = True,
    seed: int = 0,
    backend: str = "auto",
    threads: int = 0,
    band_samples: int = 2_000_000,
) -> AOBakeResult:
    """Ambient occlusion of a mesh on its own atlas: `rays` per texel, reach `distance_m` (world units).

    `uvs` [V, 2] are v-up and indexed like `verts`. The mesh occludes itself only. `backend` as
    `RayScene`'s; "numpy" must be asked for by name above `SLOW_BACKEND_RAYS` rays.
    """
    if normals not in ("smooth", "face"):
        raise ValueError(f"Unknown normals {normals!r}")
    if int(rays) < 1:
        raise ValueError("rays must be at least 1")
    if not float(distance_m) > 0.0:
        raise ValueError("distance_m must be positive")
    t_begin = time.perf_counter()
    R, K, D = int(atlas_size), int(rays), float(distance_m)
    v, f = _validate_mesh_arrays(verts, faces)
    uv = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    if len(uv) != len(v):
        raise ValueError("uvs must have one row per vertex")

    scene = RayScene(v, f, backend=backend, threads=threads)
    face_n = scene.face_normals.astype(np.float64)
    if normals == "smooth" and len(v):
        welded = weld_by_position(v, 1e-6 * scene.diag)
        corner_n = cage_vertex_normals(v, f, welded)[welded][f]                    # [F, 3, 3]
    else:
        corner_n = np.repeat(face_n[:, None, :], 3, axis=1)
    eps = 1e-5 * scene.diag
    native = scene.backend == "jolteon"
    raster = _NativeRaster(scene._lib, scene.threads, uv, f, R, 1) if native and len(f) else None
    if native:
        import ctypes

        centre, scale = scene.frame
        corners32 = np.ascontiguousarray(((v - centre) / scale)[f], dtype=np.float32)
        dirs32 = np.ascontiguousarray(corner_n, dtype=np.float32)
        face32 = np.ascontiguousarray(face_n, dtype=np.float32)
        P = ctypes.POINTER
        f32p, i32p, u32p = P(ctypes.c_float), P(ctypes.c_int32), P(ctypes.c_uint32)

    ao = np.ones(R * R, dtype=np.float32)
    covered = np.zeros(R * R, dtype=bool)
    seconds = {"raster": 0.0, "rays": 0.0}
    t_setup = time.perf_counter() - t_begin

    def refuse_slow(n_texels: int) -> None:
        if scene.backend == "numpy" and backend != "numpy" and n_texels * K > SLOW_BACKEND_RAYS:
            raise RuntimeError(
                f"An AO bake of {n_texels * K:,} rays needs a native ray engine: a Jolteon checkout beside this "
                "repository (or $JOLTEON_SRC) with cargo, or `pip install embreex`. "
                "Pass backend='numpy' to run it on the slow engine anyway."
            )

    def shade(texel: np.ndarray, face: np.ndarray, w01: np.ndarray) -> np.ndarray:
        n = len(texel)
        if native:
            fc = np.ascontiguousarray(face, dtype=np.int32)
            w = np.ascontiguousarray(w01, dtype=np.float32)
            key = np.ascontiguousarray(texel, dtype=np.uint32)
            out = np.empty(n, dtype=np.float32)
            scene.rays_cast += int(scene._lib.jr_ao(
                scene._handle, n, fc.ctypes.data_as(i32p), w.ctypes.data_as(f32p), corners32.ctypes.data_as(f32p),
                dirs32.ctypes.data_as(f32p), face32.ctypes.data_as(f32p), key.ctypes.data_as(u32p),
                K, int(seed) & 0xFFFFFFFF, D / scale, eps / scale, out.ctypes.data_as(f32p), scene.threads,
            ))
            return out
        fi = np.asarray(face, dtype=np.int64)
        w = np.column_stack([w01, 1.0 - np.asarray(w01, dtype=np.float64).sum(axis=1)])
        point = np.einsum("nk,nkx->nx", w, v[f[fi]])
        ng = face_n[fi]
        nrm = np.einsum("nk,nkx->nx", w, corner_n[fi])
        length = np.linalg.norm(nrm, axis=1)
        flip = (length <= 1e-12) | ((nrm * ng).sum(axis=1) <= 0.0)
        nrm = np.where(flip[:, None], ng, nrm / np.maximum(length, 1e-300)[:, None])
        origin = point + ng * eps
        o1, o2 = ao_shift(np.asarray(texel, dtype=np.uint32), seed)
        open_count = np.zeros(n, dtype=np.int64)
        for k in range(K):
            d = ao_direction(nrm, o1, o2, k, K).astype(np.float64)
            up = (d * ng).sum(axis=1) > 0.0
            if up.any():
                hit, _, _, _ = scene.first_hit(origin[up], d[up] / np.linalg.norm(d[up], axis=1, keepdims=True), D)
                open_count[np.flatnonzero(up)[hit < 0]] += 1
        out = (open_count / K).astype(np.float32)
        out[np.linalg.norm(ng, axis=1) == 0.0] = 1.0
        return out

    def run(chunks) -> int:
        count = 0
        while True:
            t0 = time.perf_counter()
            item = next(chunks, None)
            seconds["raster"] += time.perf_counter() - t0
            if item is None:
                return count
            texel, face, w01 = item
            t0 = time.perf_counter()
            ao[np.asarray(texel, dtype=np.int64)] = shade(texel, face, w01)
            covered[np.asarray(texel, dtype=np.int64)] = True
            seconds["rays"] += time.perf_counter() - t0
            count += len(texel)

    if raster is not None:
        samples = run(raster.chunks(band_samples))
    else:
        samples = run(_python_chunks(uv, f, R, 1, band_samples, refuse_slow) if len(f) else iter(()))
    border_texels = 0
    if conservative and len(f):
        t0 = time.perf_counter()
        tex, face, w01 = raster.border(covered) if raster is not None else rasterize_uv_border(uv, f, R, covered)
        w01 = (w01.astype(np.float64) * (1.0 - BORDER_INSET) + BORDER_INSET / 3.0).astype(np.float32)
        seconds["raster"] += time.perf_counter() - t0
        border_texels = len(tex)
        samples += run(iter([(tex, face, w01)] if len(tex) else []))

    t0 = time.perf_counter()
    coverage = covered.reshape(R, R)
    mean_ao = float(ao[covered].mean()) if covered.any() else 1.0
    filled = fill_empty_texels(ao.reshape(R, R, 1), coverage)[..., 0] if covered.any() else ao.reshape(R, R)
    ao_map = np.clip(np.rint(255.0 * filled), 0, 255).astype(np.uint8)
    t_fill = time.perf_counter() - t0
    stats: dict[str, Any] = {
        "atlas_size": R,
        "rays_per_texel": K,
        "distance_m": D,
        "normals": normals,
        "backend": scene.backend,
        "texels": int(samples),
        "border_texels": int(border_texels),
        "rays_traced": int(scene.rays_cast),
        "coverage_pct": round(100.0 * float(covered.mean()), 2),
        "mean_ao": round(mean_ao, 4),
        "seconds": {
            "setup": round(t_setup, 2), "raster": round(seconds["raster"], 2), "rays": round(seconds["rays"], 2),
            "fill": round(t_fill, 2), "total": round(time.perf_counter() - t_begin, 2),
        },
    }
    if scene.backend == "jolteon":
        import jolteon_rays

        stats.update(jolteon_rays.library_info())
    return AOBakeResult(ao_map=ao_map, coverage=coverage, stats=stats)

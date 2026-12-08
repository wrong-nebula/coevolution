#!/usr/bin/env python3
"""A UV atlas with chosen texel density per face, unwrapped and packed by xatlas ($0 CPU).

`cinema-mesh` gives its hero mesh's facade (the surface on the high poly) the full density, and
the solidify's inner wall and rims, which no camera saw, a fraction of it: `texel_scale` is that
linear factor per face. Faces of one scale go to xatlas as one or more meshes whose positions are
scaled by it, so their charts come out that much smaller, and all are packed into one atlas.

xatlas builds charts one mesh at a time, on as many threads as there are meshes, so each scale's
faces are also cut into spatial chunks of about `faces_per_chunk` (a grid over the mesh's two
longest axes). A chunk border is a seam, but xatlas cuts several thousand charts out of a mesh
like `cinema-mesh`'s anyway; on NYPL (110k triangles) chunks take it from 20 s to 8 s.

Also runs as a script, `uv_atlas_pack.py <in.npz> <out.npz>`, which is how the Blender step of
`cinema-mesh` calls it (Blender's own Python has no xatlas): in `verts`, `faces`, `texel_scale`,
`resolution`, `padding`; out `corner_uv` and `stats` (JSON).
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any

import numpy as np


def spatial_chunks(centres: np.ndarray, faces_per_chunk: int) -> list[np.ndarray]:
    """Indices of `centres` in about equal groups of up to ~`faces_per_chunk`, a grid over the two longest axes."""
    n = len(centres)
    k = max(1, int(np.ceil(n / max(int(faces_per_chunk), 1))))
    if k == 1:
        return [np.arange(n)]
    axes = np.argsort(np.ptp(centres, axis=0))[::-1]
    kx = max(1, int(round(np.sqrt(k))))
    ky = max(1, int(np.ceil(k / kx)))
    cut_x = np.quantile(centres[:, axes[0]], np.linspace(0.0, 1.0, kx + 1)[1:-1])
    column = np.searchsorted(cut_x, centres[:, axes[0]])
    out: list[np.ndarray] = []
    for i in range(kx):
        ids = np.flatnonzero(column == i)
        if not len(ids):
            continue
        cut_y = np.quantile(centres[ids, axes[1]], np.linspace(0.0, 1.0, ky + 1)[1:-1])
        row = np.searchsorted(cut_y, centres[ids, axes[1]])
        out.extend(ids[row == j] for j in range(ky) if (row == j).any())
    return out


def _uv_areas(corner_uv: np.ndarray) -> np.ndarray:
    t = corner_uv
    return 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))


def density_weighted_atlas(
    verts: np.ndarray,
    faces: np.ndarray,
    texel_scale: np.ndarray | None = None,
    *,
    resolution: int = 4096,
    padding: int = 8,
    faces_per_chunk: int = 6000,
) -> tuple[np.ndarray, dict[str, Any]]:
    """UVs per face corner `[F, 3, 2]` (float32, in [0, 1]) and stats.

    `texel_scale` [F] is each face's linear texel density relative to the others (1 = full);
    `padding` is in texels of an atlas of about `resolution`. Raises when xatlas needs more than
    one atlas page.
    """
    import xatlas

    t0 = time.perf_counter()
    v = np.asarray(verts, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    scale = np.ones(len(f)) if texel_scale is None else np.asarray(texel_scale, dtype=np.float64).reshape(-1)
    if len(scale) != len(f):
        raise ValueError("texel_scale must have one entry per face")
    if len(f) == 0:
        return np.zeros((0, 3, 2), dtype=np.float32), {"method": "xatlas_density_weighted", "charts": 0}
    if not (np.isfinite(scale).all() and (scale > 0).all()):
        raise ValueError("texel_scale must be positive")
    if f.min() < 0 or f.max() >= len(v):
        raise ValueError("faces index past the vertices")

    centre = v.mean(axis=0)
    centres = v[f].mean(axis=1)
    levels = np.unique(np.round(scale, 6))
    parts: list[np.ndarray] = []                         # face ids of each xatlas mesh
    atlas = xatlas.Atlas()
    used_of: list[np.ndarray] = []
    for level in levels:
        ids = np.flatnonzero(np.round(scale, 6) == level)
        for chunk in spatial_chunks(centres[ids], faces_per_chunk):
            fs = ids[chunk]
            used, local = np.unique(f[fs], return_inverse=True)
            atlas.add_mesh(((v[used] - centre) * level).astype(np.float32), local.reshape(-1, 3).astype(np.uint32))
            parts.append(fs)
            used_of.append(used)
    po = xatlas.PackOptions()
    po.resolution = int(resolution)
    po.padding = int(padding)
    atlas.generate(pack_options=po)
    if atlas.atlas_count != 1:
        raise RuntimeError(f"xatlas packed the charts into {atlas.atlas_count} atlases, not one")

    corner_uv = np.zeros((len(f), 3, 2), dtype=np.float32)
    for i, (fs, used) in enumerate(zip(parts, used_of)):
        vmap, index, uv = atlas[i]
        if len(index) != len(fs) or not np.array_equal(used[np.asarray(vmap)[index]], f[fs]):
            raise RuntimeError("xatlas changed the faces or their corner order")
        corner_uv[fs] = np.asarray(uv, dtype=np.float32)[index]

    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    uv_area = _uv_areas(corner_uv.astype(np.float64))
    R = int(resolution)
    density = {}
    for level in levels:
        m = np.round(scale, 6) == level
        density[f"{level:g}"] = round(float(np.sqrt(uv_area[m].sum() * R * R / max(area[m].sum(), 1e-12))), 2)
    stats = {
        "method": "xatlas_density_weighted",
        "charts": int(atlas.chart_count),
        "xatlas_meshes": len(parts),
        "xatlas_size_px": [int(atlas.width), int(atlas.height)],
        "xatlas_utilization": round(float(atlas.utilization), 4),
        "uv_area_pct": round(100.0 * float(uv_area.sum()), 2),
        "texels_per_m_by_scale": density,
        "faces_by_scale": {f"{level:g}": int((np.round(scale, 6) == level).sum()) for level in levels},
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return corner_uv, stats


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print("usage: uv_atlas_pack.py <in.npz> <out.npz>", file=sys.stderr)
        return 2
    with np.load(argv[0]) as z:
        corner_uv, stats = density_weighted_atlas(
            z["verts"], z["faces"], z["texel_scale"] if "texel_scale" in z else None,
            resolution=int(z["resolution"]) if "resolution" in z else 4096,
            padding=int(z["padding"]) if "padding" in z else 8,
        )
    np.savez(argv[1], corner_uv=corner_uv, stats=json.dumps(stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

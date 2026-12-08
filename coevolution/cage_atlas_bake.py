#!/usr/bin/env python3
"""Per-texel high-to-low atlas bake on the cage-ray baker: tangent-space normals and colour ($0 CPU).

PROTOTYPE. Takes a UV-unwrapped low poly and a high poly and writes, for every texel of the
low poly's atlas, what the high poly looks like there:

  1. `rasterize_uv`: which low-poly triangle, at which barycentrics, each texel's sample lies
     on (row 0 of the map is v = 1).
  2. `cage_ray_bake.CageBaker`: the high-poly surface each sample reads (per-component winding
     vote, measured ray distance, other-part exclusion; Jolteon's BVH when it is there).
  3. The high poly's shading normal at the hit, written in the low poly's tangent space
     (`tangent_basis`: MikkTSpace-style per-corner tangents, per-fragment decode as Blender and
     Cycles do it, OpenGL +Y), and the high poly's vertex colour when it has one.
  4. `supersample`^2 samples per texel, averaged over those that hit the high poly (a texel
     none of whose samples hit stays flat); texels outside the charts then take the nearest
     baked texel's value. On Jolteon steps 1-3 run in the native shim, on every core.

Assumes a smooth-shaded low poly (angle-weighted normals of position-welded vertices), which is
how `cinema-mesh` shades its hero mesh. The tangents follow the MikkTSpace recipe but are not
checked bit for bit against the reference implementation.

  5. Conservative borders (`conservative=True`): a texel a triangle overlaps but none of whose
     samples landed in a triangle gets one sample at the triangle's point nearest to its
     centre, so bilinear and mip reads across island edges see baked data, not fill.
  6. High-poly textures (`HighPolyTextures`, `load_textured_mesh`): at each hit the high poly's
     UVs are interpolated and its maps sampled (bilinear, repeat, sRGB maps in linear light,
     one image per material). A "normal" map is applied in the high poly's own tangent frame
     before the result is written in the low poly's; every other map is baked to its own atlas.

Ambient occlusion is `atlas_ao_bake.py` (the low poly's own, ray traced on the same atlas machinery).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from cage_ray_bake import CageBaker, cage_vertex_normals, weld_by_position
from mesh_repair_guard import _validate_mesh_arrays

RASTER_PAIRS = 3_000_000       # texel x triangle tests per batch of the rasteriser
SLOW_BACKEND_SAMPLES = 300_000 # above this many samples the NumPy ray engine is refused
BORDER_INSET = 1e-4            # border samples move this share of the way to their triangle's centroid


# ---------------------------------------------------------------------------
# UV rasteriser
# ---------------------------------------------------------------------------


def rasterize_uv(
    uvs: np.ndarray, faces: np.ndarray, size: int, offset: tuple[float, float] = (0.5, 0.5)
) -> tuple[np.ndarray, np.ndarray]:
    """Which triangle each texel's sample lies on: `(face [R, R] int32 or -1, bary [R, R, 2] float32)`.

    The sample of texel (column c, row r) sits at `u = (c + ox) / R`, `v = 1 - (r + oy) / R`
    with `offset = (ox, oy)` inside the texel, so row 0 is the top of the map. `bary` holds the
    weights of the triangle's first two corners. A sample on an edge two triangles share goes
    to one of them; both give the same surface point.
    """
    uv = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    R = int(size)
    ox, oy = float(offset[0]), float(offset[1])
    face_map = np.full((R, R), -1, dtype=np.int32)
    bary_map = np.zeros((R, R, 2), dtype=np.float32)
    if len(f) == 0:
        return face_map, bary_map

    tx = (uv[:, 0] * R)[f]                       # [F, 3] in texels, x to the right
    ty = ((1.0 - uv[:, 1]) * R)[f]               # y down
    c0 = np.maximum(np.ceil(tx.min(axis=1) - ox), 0).astype(np.int64)
    c1 = np.minimum(np.floor(tx.max(axis=1) - ox), R - 1).astype(np.int64)
    r0 = np.maximum(np.ceil(ty.min(axis=1) - oy), 0).astype(np.int64)
    r1 = np.minimum(np.floor(ty.max(axis=1) - oy), R - 1).astype(np.int64)
    denom = (ty[:, 1] - ty[:, 2]) * (tx[:, 0] - tx[:, 2]) + (tx[:, 2] - tx[:, 1]) * (ty[:, 0] - ty[:, 2])
    extent = np.maximum(c1 - c0, r1 - r0) + 1
    usable = (c1 >= c0) & (r1 >= r0) & (np.abs(denom) > 1e-14)
    # Triangles are handled together with others of about their size: a class of side K
    # tests K x K texels around each of its triangles at once.
    side = np.where(usable, 1 << np.ceil(np.log2(np.maximum(extent, 1))).astype(np.int64), 0)

    for K in np.unique(side[usable]):
        K = int(K)
        ids = np.flatnonzero(side == K)
        strip = max(1, min(K, RASTER_PAIRS // K))                # rows of the K x K window per pass
        batch = max(1, RASTER_PAIRS // (K * strip))
        steps = np.arange(K)
        for row_at in range(0, K, strip):
            dy = np.arange(row_at, min(K, row_at + strip))
            for s in range(0, len(ids), batch):
                t = ids[s:s + batch]
                cols = c0[t, None] + steps                        # [T, K]
                rows = r0[t, None] + dy                           # [T, H]
                X = (cols + ox)[:, None, :] - tx[t, 2][:, None, None]
                Y = (rows + oy)[:, :, None] - ty[t, 2][:, None, None]
                inv = (1.0 / denom[t])[:, None, None]
                w0 = ((ty[t, 1] - ty[t, 2])[:, None, None] * X + (tx[t, 2] - tx[t, 1])[:, None, None] * Y) * inv
                w1 = ((ty[t, 2] - ty[t, 0])[:, None, None] * X + (tx[t, 0] - tx[t, 2])[:, None, None] * Y) * inv
                inside = (w0 >= -1e-7) & (w1 >= -1e-7) & (w0 + w1 <= 1.0 + 1e-7)
                inside &= (cols <= c1[t, None])[:, None, :] & (rows <= r1[t, None])[:, :, None]
                ti, yi, xi = np.nonzero(inside)
                rr, cc = rows[ti, yi], cols[ti, xi]
                face_map[rr, cc] = t[ti]
                bary_map[rr, cc, 0] = w0[ti, yi, xi]
                bary_map[rr, cc, 1] = w1[ti, yi, xi]
    return face_map, bary_map


# ---------------------------------------------------------------------------
# Tangent space
# ---------------------------------------------------------------------------


def tangent_basis(
    verts: np.ndarray,
    faces: np.ndarray,
    uvs: np.ndarray,
    corner_normals: np.ndarray,
    face_normals: np.ndarray,
    welded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """MikkTSpace-style tangents: `(corner tangents [F, 3, 3], bitangent sign [F])`.

    Per triangle the direction of +u on the surface; at each corner it is laid into the plane
    of that corner's normal and added, weighted by the corner's angle, to the tangent of its
    group: the corners that share a position, a UV and a UV orientation. UVs are v-up, and the
    bitangent is `sign * cross(normal, tangent)` (+v), so the maps are OpenGL (+Y).
    """
    v, f = _validate_mesh_arrays(verts, faces)
    uv = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    n_faces = len(f)
    if n_faces == 0:
        return np.zeros((0, 3, 3)), np.zeros((0,))
    p = v[f]                                                           # [F, 3, xyz]
    t = uv[f]                                                          # [F, 3, uv]
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    du1, dv1 = t[:, 1, 0] - t[:, 0, 0], t[:, 1, 1] - t[:, 0, 1]
    du2, dv2 = t[:, 2, 0] - t[:, 0, 0], t[:, 2, 1] - t[:, 0, 1]
    det = du1 * dv2 - du2 * dv1
    safe = np.where(np.abs(det) > 1e-20, det, 1.0)
    along_u = (e1 * dv2[:, None] - e2 * dv1[:, None]) / safe[:, None]     # the same whichever corner comes first
    along_v = (e2 * du1[:, None] - e1 * du2[:, None]) / safe[:, None]
    mirrored = np.einsum("ij,ij->i", np.cross(face_normals, along_u), along_v) < 0.0
    sign = np.where(mirrored, -1.0, 1.0)
    has_uv = np.abs(det) > 1e-20

    uv_key = np.round(t * 1e6).astype(np.int64)                        # [F, 3, 2]
    keys = np.stack(
        [welded[f].reshape(-1), uv_key[..., 0].reshape(-1), uv_key[..., 1].reshape(-1), np.repeat(mirrored, 3).astype(np.int64)],
        axis=1,
    )
    _, group = np.unique(keys, axis=0, return_inverse=True)
    group = np.asarray(group).reshape(n_faces, 3)
    acc = np.zeros((int(group.max()) + 1, 3))
    for k in range(3):
        n_k = corner_normals[:, k]
        flat = along_u - n_k * np.einsum("ij,ij->i", along_u, n_k)[:, None]
        length = np.linalg.norm(flat, axis=1)
        ea = p[:, (k + 1) % 3] - p[:, k]
        eb = p[:, (k + 2) % 3] - p[:, k]
        la, lb = np.linalg.norm(ea, axis=1), np.linalg.norm(eb, axis=1)
        cos = np.einsum("ij,ij->i", ea, eb) / np.maximum(la * lb, 1e-300)
        angle = np.where((la > 0) & (lb > 0), np.arccos(np.clip(cos, -1.0, 1.0)), 0.0)
        weight = np.where(has_uv & (length > 1e-20), angle / np.maximum(length, 1e-300), 0.0)
        np.add.at(acc, group[:, k], flat * weight[:, None])
    tangents = acc[group]                                              # [F, 3, xyz]
    length = np.linalg.norm(tangents, axis=2, keepdims=True)
    # A corner no triangle gave a tangent (no UV area): any direction square to its normal.
    helper = np.where(np.abs(corner_normals[..., :1]) < 0.9, [1.0, 0.0, 0.0], [0.0, 1.0, 0.0])
    spare = np.cross(corner_normals, helper)
    spare /= np.maximum(np.linalg.norm(spare, axis=2, keepdims=True), 1e-300)
    tangents = np.where(length > 1e-12, tangents / np.maximum(length, 1e-300), spare)
    return tangents, sign


def encode_tangent_space(
    world_normals: np.ndarray, normal: np.ndarray, tangent: np.ndarray, sign: np.ndarray
) -> np.ndarray:
    """World normals as unit tangent-space vectors `[n, 3]`, the inverse of the per-fragment decode
    `normalize(x * T + y * B + z * N)` with `B = sign * cross(N, T)` and `N`, `T` as interpolated.

    Solves the 3 x 3 system exactly (the interpolated frame is not orthonormal), keeps the
    result in the outer hemisphere, and gives a flat normal where the frame has no volume.
    """
    n_w = np.asarray(world_normals, dtype=np.float64)
    bitangent = sign[:, None] * np.cross(normal, tangent)
    b_x_n = np.cross(bitangent, normal)
    det = np.einsum("ij,ij->i", tangent, b_x_n)
    ok = np.abs(det) > 1e-12
    inv = 1.0 / np.where(ok, det, 1.0)
    out = np.stack(
        [
            np.einsum("ij,ij->i", b_x_n, n_w) * inv,
            np.einsum("ij,ij->i", np.cross(normal, tangent), n_w) * inv,
            np.einsum("ij,ij->i", np.cross(tangent, bitangent), n_w) * inv,
        ],
        axis=1,
    )
    out[:, 2] = np.maximum(out[:, 2], 1e-4)
    out /= np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-300)
    out[~ok] = (0.0, 0.0, 1.0)
    return out


def decode_normal_map(image: np.ndarray) -> np.ndarray:
    """An 8-bit tangent-space normal map as unit vectors `[H, W, 3]`."""
    vec = np.asarray(image, dtype=np.float32)[..., :3] / 255.0 * 2.0 - 1.0
    return vec / np.maximum(np.linalg.norm(vec, axis=-1, keepdims=True), 1e-12)


# ---------------------------------------------------------------------------
# Fill
# ---------------------------------------------------------------------------


def nearest_valid_texel(valid: np.ndarray) -> np.ndarray | None:
    """For every texel the flat index of the nearest `valid` one (None when all or none are).

    One distance transform over the map: OpenCV's, nearest to within its 5 x 5 chamfer, or
    SciPy's exact one without OpenCV.
    """
    mask = np.asarray(valid, dtype=bool)
    if mask.all() or not mask.any():
        return None
    try:
        import cv2
    except ImportError:
        from scipy.ndimage import distance_transform_edt

        rows, cols = distance_transform_edt(~mask, return_distances=False, return_indices=True)
        return (rows * mask.shape[1] + cols).reshape(-1)
    _, labels = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    source = np.zeros(int(labels.max()) + 1, dtype=np.int64)
    source[labels[mask]] = np.flatnonzero(mask)
    return source[labels.reshape(-1)]


def fill_empty_texels(image: np.ndarray, valid: np.ndarray, source: np.ndarray | None = None) -> np.ndarray:
    """Every texel without a value takes the value of the nearest texel that has one.

    Around an island this is an extension of its border (what bilinear and mip sampling across
    a seam read, like Blender's EXTEND margin), and no texel is left empty for a small mip level
    to pull in. `source` is `nearest_valid_texel(valid)`, when several maps share the mask.
    """
    img = np.asarray(image, dtype=np.float32)
    if source is None:
        source = nearest_valid_texel(valid)
    if source is None:
        return img
    return img.reshape(-1, img.shape[-1])[source].reshape(img.shape)


# ---------------------------------------------------------------------------
# Conservative border rasterisation
# ---------------------------------------------------------------------------


def _edge_fn(ax, ay, bx, by, px, py):
    """Twice the signed area of (a, b, p), from the edge's smaller endpoint: exactly antisymmetric
    in (a, b), as the shim's `edge`."""
    swap = (ax > bx) | ((ax == bx) & (ay > by))
    sx, sy = np.where(swap, bx, ax), np.where(swap, by, ay)
    ex, ey = np.where(swap, ax, bx), np.where(swap, ay, by)
    val = (ex - sx) * (py - sy) - (ey - sy) * (px - sx)
    return np.where(swap, -val, val)


def rasterize_uv_border(
    uvs: np.ndarray, faces: np.ndarray, size: int, covered: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Conservative rasterisation of the island borders: `(texel, face, bary [n, 2])`, sorted by face.

    Every texel (flat index `row * size + col`) that a triangle overlaps but that is not
    `covered` yet gets one sample: the point of the triangle nearest to the texel's centre, on
    the nearest such triangle (the lowest face index on a tie). Overlap is the exact
    separating-axis test of the texel's square against the triangle. The NumPy twin of the
    shim's `jr_raster_border`.
    """
    uv = np.asarray(uvs, dtype=np.float64).reshape(-1, 2)
    f = np.asarray(faces, dtype=np.int64).reshape(-1, 3)
    R = int(size)
    cov = np.asarray(covered, dtype=bool).reshape(-1)
    empty = (np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros((0, 2), dtype=np.float32))
    if len(f) == 0:
        return empty
    tx = (uv[:, 0] * R)[f]
    ty = ((1.0 - uv[:, 1]) * R)[f]
    area = _edge_fn(tx[:, 1], ty[:, 1], tx[:, 2], ty[:, 2], tx[:, 0], ty[:, 0])
    sign = np.where(area > 0, 1.0, -1.0)
    lo_x, hi_x, lo_y, hi_y = tx.min(1), tx.max(1), ty.min(1), ty.max(1)
    c0 = np.clip(np.floor(lo_x), 0, R - 1).astype(np.int64)
    c1 = np.clip(np.ceil(hi_x) - 1, 0, R - 1).astype(np.int64)
    r0 = np.clip(np.floor(lo_y), 0, R - 1).astype(np.int64)
    r1 = np.clip(np.ceil(hi_y) - 1, 0, R - 1).astype(np.int64)
    usable = (np.abs(area) > 1e-14) & np.isfinite(area) & ~((hi_x <= 0) | (hi_y <= 0) | (lo_x >= R) | (lo_y >= R))
    edges = ((1, 2), (2, 0), (0, 1))
    reach = np.stack([0.5 * (np.abs(tx[:, b] - tx[:, a]) + np.abs(ty[:, b] - ty[:, a])) for a, b in edges], axis=1)
    extent = np.maximum(c1 - c0, r1 - r0) + 1
    side = np.where(usable, 1 << np.ceil(np.log2(np.maximum(extent, 1))).astype(np.int64), 0)

    found: list[tuple[np.ndarray, ...]] = []
    for K in np.unique(side[usable]):
        K = int(K)
        ids = np.flatnonzero(side == K)
        strip = max(1, min(K, RASTER_PAIRS // K))
        batch = max(1, RASTER_PAIRS // (K * strip))
        steps = np.arange(K)
        for row_at in range(0, K, strip):
            dy = np.arange(row_at, min(K, row_at + strip))
            for s in range(0, len(ids), batch):
                t = ids[s:s + batch]
                cols = c0[t, None] + steps                                     # [T, K]
                rows = r0[t, None] + dy                                        # [T, H]
                ok = (cols <= c1[t, None])[:, None, :] & (rows <= r1[t, None])[:, :, None]
                texel = np.minimum(rows, R - 1)[:, :, None] * R + np.minimum(cols, R - 1)[:, None, :]
                ok &= ~cov[texel]
                ti, yi, xi = np.nonzero(ok)
                if ti.size == 0:
                    continue
                tt = t[ti]
                px, py = cols[ti, xi] + 0.5, rows[ti, yi] + 0.5
                vx, vy, sg = tx[tt], ty[tt], sign[tt]
                e = np.stack([_edge_fn(vx[:, a], vy[:, a], vx[:, b], vy[:, b], px, py) * sg for a, b in edges], axis=1)
                hit = (e + reach[tt] > 0.0).all(axis=1)
                if not hit.any():
                    continue
                tt, px, py, vx, vy, e = tt[hit], px[hit], py[hit], vx[hit], vy[hit], e[hit]
                pos_area = (area[tt] * sign[tt])
                w0, w1 = e[:, 0] / pos_area, e[:, 1] / pos_area
                inside = (w0 >= 0) & (w1 >= 0) & (1.0 - w0 - w1 >= 0)
                d2 = np.where(inside, 0.0, np.inf)
                bw0, bw1 = np.where(inside, w0, 0.0), np.where(inside, w1, 0.0)
                best_edge = np.full(len(tt), np.inf)
                eb0, eb1 = np.zeros(len(tt)), np.zeros(len(tt))
                for a, b in ((0, 1), (1, 2), (2, 0)):
                    dx, dyy = vx[:, b] - vx[:, a], vy[:, b] - vy[:, a]
                    len2 = dx * dx + dyy * dyy
                    tp = np.where(len2 > 0, np.clip(((px - vx[:, a]) * dx + (py - vy[:, a]) * dyy) / np.where(len2 > 0, len2, 1.0), 0.0, 1.0), 0.0)
                    qx, qy = vx[:, a] + tp * dx - px, vy[:, a] + tp * dyy - py
                    dd = qx * qx + qy * qy
                    better = dd < best_edge
                    w = np.zeros((len(tt), 3))
                    w[:, a], w[:, b] = 1.0 - tp, tp
                    best_edge = np.where(better, dd, best_edge)
                    eb0, eb1 = np.where(better, w[:, 0], eb0), np.where(better, w[:, 1], eb1)
                d2 = np.where(inside, d2, best_edge)
                bw0, bw1 = np.where(inside, bw0, eb0), np.where(inside, bw1, eb1)
                tex = (py - 0.5).astype(np.int64) * R + (px - 0.5).astype(np.int64)
                found.append((tex, tt, d2, bw0, bw1))
    if not found:
        return empty
    tex, face, d2, w0, w1 = (np.concatenate(c) for c in zip(*found))
    order = np.lexsort((face, d2, tex))                                      # by texel, then distance, then face
    tex, face, w0, w1 = tex[order], face[order], w0[order], w1[order]
    first = np.unique(tex, return_index=True)[1]
    tex, face, w = tex[first], face[first], np.column_stack([w0[first], w1[first]]).astype(np.float32)
    by_face = np.argsort(face, kind="stable")
    return tex[by_face], face[by_face], w[by_face]


# ---------------------------------------------------------------------------
# High-poly textures
# ---------------------------------------------------------------------------


def _srgb_to_linear(c: np.ndarray) -> np.ndarray:
    c = np.asarray(c, dtype=np.float32)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _linear_to_srgb(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=np.float32), 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


_SRGB_LUT = _srgb_to_linear(np.arange(256, dtype=np.float32) / 255.0).astype(np.float32)


def sample_texture(image: np.ndarray, uv: np.ndarray, *, srgb: bool = False) -> np.ndarray:
    """Bilinear, repeat-wrapped samples of `image` ([H, W] or [H, W, C], row 0 = v 1) at `uv`
    (v up): float32 `[n, C]` in 0..1. With `srgb` the first three channels come back in linear
    light, each texel converted before it is filtered; a fourth (alpha) stays as stored."""
    img = np.asarray(image)
    if img.ndim == 2:
        img = img[:, :, None]
    H, W, C = img.shape
    u = np.asarray(uv, dtype=np.float64).reshape(-1, 2)
    x = u[:, 0] * W - 0.5
    y = (1.0 - u[:, 1]) * H - 0.5
    xf, yf = np.floor(x), np.floor(y)
    fx = (x - xf).astype(np.float32)[:, None]
    fy = (y - yf).astype(np.float32)[:, None]
    x0, y0 = xf.astype(np.int64) % W, yf.astype(np.int64) % H
    x1, y1 = (x0 + 1) % W, (y0 + 1) % H
    colour = min(C, 3)

    def read(rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        raw = img[rows, cols]
        if img.dtype == np.uint8:
            out = raw.astype(np.float32) * (1.0 / 255.0)
            if srgb:
                out[:, :colour] = _SRGB_LUT[raw[:, :colour]]
            return out
        if img.dtype == np.uint16:
            out = raw.astype(np.float32) * (1.0 / 65535.0)
        else:
            out = raw.astype(np.float32)
        if srgb:
            out[:, :colour] = _srgb_to_linear(np.clip(out[:, :colour], 0.0, 1.0))
        return out

    top = read(y0, x0) * (1.0 - fx) + read(y0, x1) * fx
    bottom = read(y1, x0) * (1.0 - fx) + read(y1, x1) * fx
    return top * (1.0 - fy) + bottom * fy


@dataclass
class HighPolyTextures:
    """The high poly's texture maps, sampled where each cage ray hits it.

    `maps[name][m]` is material `m`'s image for map `name` (None where it has none), `factors`
    an optional multiplier per material (glTF's *Factor), which is also the value where the
    material has no image. The map named "normal" is a tangent-space normal map, applied to the
    normal bake; every other map is baked to an atlas of its own. Maps named in `srgb` are
    filtered and averaged in linear light.
    """

    uvs: np.ndarray                                          # [V_hp, 2], v up, one row per high-poly vertex
    maps: dict[str, list[np.ndarray | None]]
    face_material: np.ndarray | None = None                  # [F_hp] material of each face (all 0 when None)
    factors: dict[str, list[Sequence[float] | None]] = field(default_factory=dict)
    srgb: frozenset[str] = frozenset({"base_color", "emissive"})
    normal_green_down: bool = False                          # "normal" map with DirectX (-Y) green


def _channels(image: np.ndarray | None) -> int:
    if image is None:
        return 0
    a = np.asarray(image)
    return 1 if a.ndim == 2 else int(a.shape[2])


def _fit_channels(values: np.ndarray, C: int) -> np.ndarray:
    """Grey to RGB(A), grey + alpha to RGBA, RGB to RGBA (alpha 1)."""
    c = values.shape[1]
    if c == C:
        return values
    if c == 1:
        return np.repeat(values, C, axis=1) if C < 4 else np.column_stack([np.repeat(values, 3, axis=1), np.ones(len(values), np.float32)])
    if c == 2:
        grey = np.repeat(values[:, :1], max(1, C - 1), axis=1)
        return np.column_stack([grey, values[:, 1:2]])[:, :C] if C >= 2 else values[:, :1]
    if c < C:
        return np.column_stack([values, np.ones((len(values), C - c), np.float32)])
    return values[:, :C]


class _PreparedTextures:
    """`HighPolyTextures` checked against the high-poly scene and ready to sample at hits."""

    def __init__(self, tex: HighPolyTextures, hp_faces: np.ndarray, n_verts: int):
        uv = np.asarray(tex.uvs, dtype=np.float64).reshape(-1, 2)
        if len(uv) != n_verts:
            raise ValueError("HighPolyTextures.uvs must have one row per high-poly vertex")
        self.corner_uv = uv[hp_faces]                                              # [F, 3, 2]
        fm = np.zeros(len(hp_faces), dtype=np.int64) if tex.face_material is None else np.asarray(tex.face_material, dtype=np.int64)
        if len(fm) != len(hp_faces):
            raise ValueError("HighPolyTextures.face_material must have one entry per high-poly face")
        self.face_material = fm
        n_mat = int(fm.max()) + 1 if len(fm) else 1
        self.images: dict[str, list[np.ndarray | None]] = {}
        self.factor: dict[str, list[np.ndarray | None]] = {}
        self.channels: dict[str, int] = {}
        for name, images in tex.maps.items():
            images = list(images) + [None] * max(0, n_mat - len(images))
            factors = list(tex.factors.get(name, [])) + [None] * max(0, n_mat - len(tex.factors.get(name, [])))
            if not any(im is not None for im in images):
                continue
            self.images[name] = [np.asarray(im) if im is not None else None for im in images]
            self.factor[name] = [np.asarray(fc, dtype=np.float32).reshape(-1) if fc is not None else None for fc in factors]
            C = max([_channels(im) for im in self.images[name]] + [len(fc) for fc in self.factor[name] if fc is not None])
            self.channels[name] = 3 if name == "normal" else max(1, min(4, C))
        self.srgb = frozenset(tex.srgb)
        self.green_down = bool(tex.normal_green_down)
        self.has_normal = "normal" in self.images
        self.baked = [n for n in self.images if n != "normal"]

    def sample(self, name: str, hit_face: np.ndarray, hit_w: np.ndarray) -> np.ndarray:
        """Map `name` at the hits (face, barycentrics): float32 `[n, C]`, linear for sRGB maps."""
        C = self.channels[name]
        uvh = np.einsum("hk,hkx->hx", hit_w.astype(np.float64), self.corner_uv[hit_face])
        mat = self.face_material[hit_face]
        out = np.ones((len(hit_face), C), dtype=np.float32)
        if name == "normal":
            out[:] = (0.5, 0.5, 1.0)
        srgb = name in self.srgb
        for m in np.unique(mat):
            sel = np.flatnonzero(mat == m)
            image = self.images[name][m] if m < len(self.images[name]) else None
            factor = self.factor[name][m] if m < len(self.factor[name]) else None
            if image is not None:
                out[sel] = _fit_channels(sample_texture(image, uvh[sel], srgb=srgb), C)
            if factor is not None and name != "normal":
                out[sel] *= _fit_channels(factor[None, :], C)[0] if len(factor) != C else factor
        return out


def load_textured_mesh(path: Path | str) -> dict[str, Any]:
    """A mesh with what it carries for baking: `verts`, `faces`, `vertex_colors` (0..1 sRGB, or None)
    and `textures` (`HighPolyTextures` or None).

    Reads every part of the file (glTF nodes with their transforms, OBJ material groups) the
    way `trimesh.load(..., force="mesh")` places them. glTF PBR materials give "base_color",
    "metallic_roughness" (glTF packing: G roughness, B metallic), "emissive", "occlusion" and
    "normal"; an OBJ material's diffuse map gives "base_color".
    """
    import trimesh
    from trimesh.visual.material import PBRMaterial, SimpleMaterial

    scene = trimesh.load(str(path), force="scene", process=False)
    parts = [g for g in scene.dump(concatenate=False) if isinstance(g, trimesh.Trimesh) and len(g.faces)]
    if not parts:
        raise ValueError(f"{path} holds no triangles")

    def image(im: Any) -> np.ndarray | None:
        if im is None:
            return None
        if hasattr(im, "mode") and im.mode not in ("L", "LA", "RGB", "RGBA", "I;16"):
            im = im.convert("RGBA")
        return np.asarray(im)

    def factor(x: Any, n: int) -> np.ndarray | None:
        if x is None:
            return None
        a = np.asarray(x, dtype=np.float64).reshape(-1)[:n]
        if np.asarray(x).dtype.kind in "ui" or a.max(initial=0.0) > 1.0:
            a = a / 255.0
        return a.astype(np.float32)

    verts, faces, uvs, colors, face_mat = [], [], [], [], []
    maps: dict[str, list[np.ndarray | None]] = {k: [] for k in ("base_color", "metallic_roughness", "emissive", "occlusion", "normal")}
    factors: dict[str, list[Any]] = {k: [] for k in maps}
    seen: dict[int, int] = {}
    any_uv, any_color, offset = False, False, 0
    for m in parts:
        v = np.asarray(m.vertices, dtype=np.float64)
        verts.append(v)
        faces.append(np.asarray(m.faces, dtype=np.int64) + offset)
        offset += len(v)
        vis = m.visual
        uv = getattr(vis, "uv", None) if getattr(vis, "kind", None) == "texture" else None
        if uv is not None and len(uv) == len(v):
            uvs.append(np.asarray(uv, dtype=np.float64))
            any_uv = True
        else:
            uvs.append(np.zeros((len(v), 2)))
            uv = None
        if getattr(vis, "kind", None) == "vertex":
            colors.append(np.asarray(vis.vertex_colors, dtype=np.float32)[:, :3] / 255.0)
            any_color = True
        else:
            colors.append(np.ones((len(v), 3), dtype=np.float32))
        mat = getattr(vis, "material", None) if uv is not None else None
        if mat is None:
            index = -1
        elif id(mat) in seen:
            index = seen[id(mat)]
        else:
            index = len(maps["base_color"])
            seen[id(mat)] = index
            entry: dict[str, tuple[Any, Any]] = {k: (None, None) for k in maps}
            if isinstance(mat, PBRMaterial):
                entry["base_color"] = (image(mat.baseColorTexture), factor(mat.baseColorFactor, 4))
                rough = 1.0 if mat.roughnessFactor is None else float(mat.roughnessFactor)
                metal = 1.0 if mat.metallicFactor is None else float(mat.metallicFactor)
                entry["metallic_roughness"] = (image(mat.metallicRoughnessTexture), np.array([1.0, rough, metal], np.float32))
                entry["emissive"] = (image(mat.emissiveTexture), factor(mat.emissiveFactor, 3))
                entry["occlusion"] = (image(mat.occlusionTexture), None)
                entry["normal"] = (image(mat.normalTexture), None)
            elif isinstance(mat, SimpleMaterial):
                im = image(getattr(mat, "image", None))
                entry["base_color"] = (im, None if im is not None else factor(getattr(mat, "diffuse", None), 4))
            for k, (im, fc) in entry.items():
                maps[k].append(im)
                factors[k].append(fc)
        face_mat.append(np.full(len(m.faces), index, dtype=np.int64))

    textures = None
    face_material = np.concatenate(face_mat)
    if any_uv and any(im is not None for ims in maps.values() for im in ims):
        n_mat = len(maps["base_color"])
        # Parts without a material read material n_mat: no image, no factor (white).
        face_material = np.where(face_material < 0, n_mat, face_material)
        textures = HighPolyTextures(
            uvs=np.concatenate(uvs),
            maps={k: v for k, v in maps.items() if any(im is not None for im in v)},
            face_material=face_material,
            factors={k: factors[k] for k in maps},
        )
    return {
        "verts": np.concatenate(verts),
        "faces": np.concatenate(faces),
        "vertex_colors": np.concatenate(colors) if any_color else None,
        "textures": textures,
    }


# ---------------------------------------------------------------------------
# The atlas bake
# ---------------------------------------------------------------------------


@dataclass
class AtlasBakeResult:
    normal_map: np.ndarray | None     # [R, R, 3] uint8 tangent-space normals, OpenGL +Y, row 0 = top (v = 1)
    color_map: np.ndarray | None      # [R, R, 3] uint8, when the high poly's vertex colours were given
    coverage: np.ndarray              # [R, R] bool: the texel lies in a chart (or touches one, with conservative borders)
    hit: np.ndarray                   # [R, R] bool: at least one of its samples found the high poly
    lp_faces: np.ndarray              # the low poly's faces with the winding the bake used
    stats: dict[str, Any] = field(default_factory=dict)
    maps: dict[str, np.ndarray] = field(default_factory=dict)   # the high poly's texture maps, uint8 [R, R(, C)]

    def save(self, out_dir: Path | str, prefix: str = "bake") -> dict[str, str]:
        from PIL import Image

        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        images: dict[str, np.ndarray] = {}
        if self.normal_map is not None:
            images["normal"] = self.normal_map
        if self.color_map is not None:
            images["color"] = self.color_map
        images.update(self.maps)
        images["hit_mask"] = (self.hit * 255).astype(np.uint8)
        written: dict[str, str] = {}
        for name, img in images.items():
            path = out / f"{prefix}_{name}.png"
            Image.fromarray(img).save(path)
            written[name] = str(path.resolve())
        return written


class _Sums:
    """Per-texel sums and sample counts, added to by the shim when it is loaded, else by NumPy."""

    def __init__(self, R: int, lib: Any = None):
        self.R, self.lib = R, lib
        self.n_samples = np.zeros(R * R, dtype=np.uint16)
        self.n_hits = np.zeros(R * R, dtype=np.uint16)
        self.sums: dict[str, np.ndarray] = {}

    def count(self, texel: np.ndarray, hit_face: np.ndarray) -> None:
        if self.lib is not None:
            import ctypes

            t = np.ascontiguousarray(texel, dtype=np.uint32)
            h = np.ascontiguousarray(hit_face, dtype=np.int32)
            u32p, i32p, u16p = (ctypes.POINTER(c) for c in (ctypes.c_uint32, ctypes.c_int32, ctypes.c_uint16))
            null = ctypes.cast(None, ctypes.POINTER(ctypes.c_float))
            self.lib.jr_accumulate(len(t), t.ctypes.data_as(u32p), null, 0, None, null, self.n_samples.ctypes.data_as(u16p))
            self.lib.jr_accumulate(len(t), t.ctypes.data_as(u32p), null, 0, h.ctypes.data_as(i32p), null, self.n_hits.ctypes.data_as(u16p))
        else:
            np.add.at(self.n_samples, texel, 1)
            np.add.at(self.n_hits, texel[hit_face >= 0], 1)

    def add(self, name: str, texel: np.ndarray, values: np.ndarray, mask: np.ndarray | None = None) -> None:
        """`sums[name][texel] += values`, for every sample or, with `mask`, where it is not negative."""
        values = np.ascontiguousarray(values, dtype=np.float32)
        C = values.shape[1]
        acc = self.sums.get(name)
        if acc is None:
            acc = self.sums[name] = np.zeros((self.R * self.R, C), dtype=np.float32)
        if self.lib is not None:
            import ctypes

            t = np.ascontiguousarray(texel, dtype=np.uint32)
            m = np.ascontiguousarray(mask, dtype=np.int32) if mask is not None else None
            f32p = ctypes.POINTER(ctypes.c_float)
            self.lib.jr_accumulate(
                len(t), t.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), values.ctypes.data_as(f32p), C,
                m.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)) if m is not None else None,
                acc.ctypes.data_as(f32p), ctypes.cast(None, ctypes.POINTER(ctypes.c_uint16)),
            )
        elif mask is not None:
            keep = np.asarray(mask) >= 0
            np.add.at(acc, np.asarray(texel)[keep], values[keep])
        else:
            np.add.at(acc, texel, values)


class _Shader:
    """What a hit writes: the tangent-space normal, the vertex colour and the texture maps."""

    def __init__(self, baker: CageBaker, lp_f: np.ndarray, corner_normals: np.ndarray, tangents: np.ndarray,
                 tangent_sign: np.ndarray, hp_vertex_normals: np.ndarray | None, colors: np.ndarray | None,
                 textures: _PreparedTextures | None, bake_normals: bool):
        hp = baker.hp_scene
        self.hp_faces = hp.faces
        self.hp_face_normals = hp.face_normals.astype(np.float32)
        self.hp_vertex_normals = hp_vertex_normals
        self.corner_normals = corner_normals.astype(np.float32)
        self.tangents = tangents.astype(np.float32)
        self.sign = tangent_sign
        self.colors = colors
        self.textures = textures
        self.bake_normals = bake_normals
        self.hp_tangents: np.ndarray | None = None
        self.hp_sign: np.ndarray | None = None
        if bake_normals and textures is not None and textures.has_normal:
            hv = hp.verts
            hw = weld_by_position(hv, 1e-6 * max(float(np.linalg.norm(hv.max(0) - hv.min(0))), 1e-12))
            vn = hp_vertex_normals if hp_vertex_normals is not None else None
            corner = vn[hp.faces].astype(np.float64) if vn is not None else np.repeat(hp.face_normals[:, None, :], 3, axis=1)
            uv_v = np.zeros((len(hv), 2))
            uv_v[hp.faces.reshape(-1)] = textures.corner_uv.reshape(-1, 2)
            self.hp_tangents, self.hp_sign = tangent_basis(hv, hp.faces, uv_v, corner, hp.face_normals, hw)
            self.hp_tangents = self.hp_tangents.astype(np.float32)

        self.native: dict[str, Any] | None = None

    @property
    def native_normals(self) -> bool:
        """Can the cage-ray call write the normals itself? Not when a high-poly normal map perturbs them."""
        return self.bake_normals and self.hp_tangents is None

    def use_native(self, lib: Any, threads: int) -> None:
        """Shade textured hits in the shim (`jr_shade_hits`), when every image is 8-bit."""
        tex = self.textures
        if tex is None:
            return
        import ctypes

        n_mat = int(tex.face_material.max()) + 1 if len(tex.face_material) else 1
        images: list[np.ndarray] = []
        index: dict[int, int] = {}

        def idx(img: np.ndarray | None) -> int:
            if img is None:
                return -1
            if id(img) not in index:
                a = np.ascontiguousarray(img)
                a = a[:, :, None] if a.ndim == 2 else a
                if a.dtype != np.uint8 or a.ndim != 3 or not 1 <= a.shape[2] <= 4:
                    raise TypeError("not an 8-bit image")
                index[id(img)] = len(images)
                images.append(a)
            return index[id(img)]

        try:
            normal_image = None
            if self.hp_tangents is not None:
                normal_image = np.array([idx(tex.images["normal"][k]) for k in range(n_mat)], dtype=np.int32)
            maps = list(tex.baked)
            map_image = np.array([[idx(tex.images[m][k]) for k in range(n_mat)] for m in maps], dtype=np.int32).reshape(-1)
        except TypeError:
            return                                                      # 16-bit or float images: NumPy shading
        map_factor = np.ones((max(len(maps), 1), n_mat, 4), dtype=np.float32)
        for i, m in enumerate(maps):
            C = tex.channels[m]
            for k in range(n_mat):
                fc = tex.factor[m][k]
                if fc is not None:
                    map_factor[i, k, :C] = _fit_channels(fc[None, :], C)[0] if len(fc) != C else fc
        self.native = {
            "lib": lib, "threads": threads, "n_mat": n_mat, "images": images, "maps": maps,
            "image_ptrs": (ctypes.c_void_p * max(len(images), 1))(*[im.ctypes.data for im in images]),
            "image_w": np.array([im.shape[1] for im in images] or [0], dtype=np.uint32),
            "image_h": np.array([im.shape[0] for im in images] or [0], dtype=np.uint32),
            "image_c": np.array([im.shape[2] for im in images] or [0], dtype=np.uint32),
            "normal_image": normal_image,
            "map_image": np.ascontiguousarray(map_image if map_image.size else np.full(1, -1, np.int32)),
            "map_srgb": np.array([m in tex.srgb for m in maps] or [0], dtype=np.uint32),
            "map_channels": np.array([tex.channels[m] for m in maps] or [0], dtype=np.uint32),
            "map_factor": np.ascontiguousarray(map_factor),
            "corner_uv": np.ascontiguousarray(tex.corner_uv, dtype=np.float64),
            "face_material": np.ascontiguousarray(tex.face_material, dtype=np.uint32),
            "corner_normals": np.ascontiguousarray(self.corner_normals, dtype=np.float32),
            "tangents": np.ascontiguousarray(self.tangents, dtype=np.float32),
            "sign": np.ascontiguousarray(self.sign, dtype=np.float32),
            "vertex_normals": np.ascontiguousarray(self.hp_vertex_normals, dtype=np.float32) if self.hp_vertex_normals is not None else None,
            "hp_tangents": np.ascontiguousarray(self.hp_tangents, dtype=np.float32) if self.hp_tangents is not None else None,
            "hp_sign": np.ascontiguousarray(self.hp_sign, dtype=np.float32) if self.hp_sign is not None else None,
        }

    def _shade_native(self, handle: Any, sums: _Sums, texel: np.ndarray, fi: np.ndarray, w: np.ndarray,
                      hit_face: np.ndarray, hit_u: np.ndarray, hit_v: np.ndarray, vec: np.ndarray | None) -> None:
        import ctypes

        nat, P = self.native, ctypes.POINTER
        f32p, f64p, i32p, u32p = P(ctypes.c_float), P(ctypes.c_double), P(ctypes.c_int32), P(ctypes.c_uint32)
        null = ctypes.cast(None, f32p)
        n = len(texel)
        lp_face = np.ascontiguousarray(fi, dtype=np.int32)
        lp_w = np.ascontiguousarray(w[:, :2], dtype=np.float32)
        hf = np.ascontiguousarray(hit_face, dtype=np.int32)
        hu, hv = np.ascontiguousarray(hit_u, dtype=np.float32), np.ascontiguousarray(hit_v, dtype=np.float32)
        want_vec = self.bake_normals and vec is None
        out_vec = np.zeros((n, 3), dtype=np.float32) if want_vec else None
        outs = [np.zeros((n, int(c)), dtype=np.float32) for c in nat["map_channels"][: len(nat["maps"])]]
        out_ptrs = (ctypes.c_void_p * max(len(outs), 1))(*[o.ctypes.data for o in outs])
        ptr = lambda a, t: a.ctypes.data_as(t) if a is not None else ctypes.cast(None, t)
        nat["lib"].jr_shade_hits(
            handle, n, lp_face.ctypes.data_as(i32p), lp_w.ctypes.data_as(f32p), hf.ctypes.data_as(i32p),
            hu.ctypes.data_as(f32p), hv.ctypes.data_as(f32p),
            nat["corner_normals"].ctypes.data_as(f32p), nat["tangents"].ctypes.data_as(f32p) if want_vec else null,
            nat["sign"].ctypes.data_as(f32p), ptr(nat["vertex_normals"], f32p),
            nat["corner_uv"].ctypes.data_as(f64p), nat["face_material"].ctypes.data_as(u32p),
            ptr(nat["hp_tangents"], f32p), ptr(nat["hp_sign"], f32p), 1 if self.textures.green_down else 0,
            nat["image_ptrs"], nat["image_w"].ctypes.data_as(u32p), nat["image_h"].ctypes.data_as(u32p),
            nat["image_c"].ctypes.data_as(u32p), nat["n_mat"],
            ptr(nat["normal_image"], i32p), len(nat["maps"]), nat["map_image"].ctypes.data_as(i32p),
            nat["map_srgb"].ctypes.data_as(u32p), nat["map_channels"].ctypes.data_as(u32p), nat["map_factor"].ctypes.data_as(f32p),
            ptr(out_vec, f32p), out_ptrs, nat["threads"],
        )
        sums.count(texel, hf)
        if self.bake_normals:
            sums.add("normal", texel, vec if vec is not None else out_vec, mask=hf)
        if self.colors is not None:
            hit = hf >= 0
            hw = np.column_stack([1.0 - hu[hit] - hv[hit], hu[hit], hv[hit]])
            sums.add("color", texel[hit], np.einsum("hk,hkc->hc", hw, self.colors[self.hp_faces[hf[hit]]]))
        for name, out in zip(nat["maps"], outs):
            sums.add("map:" + name, texel, out, mask=hf)

    def shade(self, sums: _Sums, texel: np.ndarray, fi: np.ndarray, w: np.ndarray, hit_face: np.ndarray,
              hit_u: np.ndarray, hit_v: np.ndarray, vec: np.ndarray | None = None, handle: Any = None) -> None:
        if self.native is not None and handle is not None:
            return self._shade_native(handle, sums, texel, fi, w, hit_face, hit_u, hit_v, vec)
        if vec is not None and self.textures is None and self.colors is None:
            sums.count(texel, hit_face)
            sums.add("normal", texel, vec, mask=np.asarray(hit_face, dtype=np.int32))
            return
        sums.count(texel, hit_face)
        hit = hit_face >= 0
        if not hit.any():
            return
        th = texel[hit]
        hf = hit_face[hit].astype(np.int64)
        hw = np.column_stack([1.0 - hit_u[hit] - hit_v[hit], hit_u[hit], hit_v[hit]]).astype(np.float32)
        if self.bake_normals:
            if vec is not None:
                sums.add("normal", th, vec[hit])
            else:
                geo = self.hp_face_normals[hf]
                if self.hp_vertex_normals is not None:
                    world = np.einsum("hk,hkx->hx", hw, self.hp_vertex_normals[self.hp_faces[hf]])
                    world /= np.maximum(np.linalg.norm(world, axis=1, keepdims=True), 1e-30)
                    turned = np.einsum("ij,ij->i", world, geo) <= 0.0
                    world[turned] = geo[turned]
                else:
                    world = geo.copy()
                if self.hp_tangents is not None:
                    tsn = self.textures.sample("normal", hf, hw) * 2.0 - 1.0
                    if self.textures.green_down:
                        tsn[:, 1] = -tsn[:, 1]
                    tsn /= np.maximum(np.linalg.norm(tsn, axis=1, keepdims=True), 1e-12)
                    T = np.einsum("hk,hkx->hx", hw, self.hp_tangents[hf])
                    B = self.hp_sign[hf][:, None].astype(np.float32) * np.cross(world, T)
                    world = tsn[:, :1] * T + tsn[:, 1:2] * B + tsn[:, 2:3] * world
                    world /= np.maximum(np.linalg.norm(world, axis=1, keepdims=True), 1e-30)
                fh, wh = fi[hit].astype(np.int64), w[hit]
                frame_n = np.einsum("hk,hkx->hx", wh, self.corner_normals[fh])
                frame_t = np.einsum("hk,hkx->hx", wh, self.tangents[fh])
                sums.add("normal", th, encode_tangent_space(world, frame_n.astype(np.float64), frame_t.astype(np.float64), self.sign[fh]))
        if self.colors is not None:
            sums.add("color", th, np.einsum("hk,hkc->hc", hw, self.colors[self.hp_faces[hf]]))
        if self.textures is not None:
            for name in self.textures.baked:
                sums.add("map:" + name, th, self.textures.sample(name, hf, hw))


def _python_chunks(
    uv: np.ndarray, faces: np.ndarray, R: int, S: int, band_samples: int, check: Any = None
) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The samples of the NumPy rasteriser, `S * S` per texel, in bands: `(texel, face, bary [n, 2])`.

    `check(n)` sees how many texels the first sub-sample covers before any band is made.
    """
    for sub in range(S * S):
        offset = ((sub % S + 0.5) / S, (sub // S + 0.5) / S)
        face_map, bary_map = rasterize_uv(uv, faces, R, offset)
        texels = np.flatnonzero(face_map.reshape(-1) >= 0)
        # Samples go to the ray engine triangle by triangle: rays next to each other in space
        # walk the same part of the BVH, which is several times faster than atlas order.
        texels = texels[np.argsort(face_map.reshape(-1)[texels], kind="stable")]
        if sub == 0 and check is not None:
            check(len(texels))
        faces_flat, bary_flat = face_map.reshape(-1), bary_map.reshape(-1, 2)
        for s in range(0, len(texels), int(band_samples)):
            ids = texels[s:s + int(band_samples)]
            yield ids, faces_flat[ids], bary_flat[ids]


class _NativeRaster:
    """The UV rasteriser of the shim: samples face by face (`chunks`) and border texels (`border`)."""

    def __init__(self, lib: Any, threads: int, uv: np.ndarray, faces: np.ndarray, R: int, S: int):
        import ctypes

        self.ct = ctypes
        self.f32p, self.i32p, self.u32p = (ctypes.POINTER(t) for t in (ctypes.c_float, ctypes.c_int32, ctypes.c_uint32))
        self.f64p, self.u64p = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint64)
        self.lib, self.threads, self.R, self.S = lib, threads, R, S
        self.n_faces = len(faces)
        self.tris = np.ascontiguousarray(np.stack([(uv[:, 0] * R)[faces], ((1.0 - uv[:, 1]) * R)[faces]], axis=2).reshape(self.n_faces, 6))
        counts = np.zeros(self.n_faces, dtype=np.uint32)
        self.total = int(self.lib.jr_raster_count(self.tris.ctypes.data_as(self.f64p), self.n_faces, R, S, counts.ctypes.data_as(self.u32p), self.threads))
        self.ends = np.cumsum(counts, dtype=np.uint64)
        self.starts = np.ascontiguousarray(self.ends - counts)

    def chunks(self, band_samples: int) -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """The samples, face by face, in bands of about `band_samples`: `(texel, face, bary [n, 2])`."""
        first = 0
        while first < self.n_faces:
            base = int(self.starts[first])
            last = max(int(np.searchsorted(self.ends, base + int(band_samples), side="right")), first + 1)
            n = int(self.ends[last - 1]) - base
            if n:
                texel = np.empty(n, dtype=np.uint32)
                face = np.empty(n, dtype=np.int32)
                w = np.empty((n, 2), dtype=np.float32)
                self.lib.jr_raster_fill(
                    self.tris.ctypes.data_as(self.f64p), first, last, self.R, self.S, self.starts.ctypes.data_as(self.u64p), base,
                    texel.ctypes.data_as(self.u32p), face.ctypes.data_as(self.i32p), w.ctypes.data_as(self.f32p), self.threads,
                )
                yield texel, face, w
            first = last

    def border(self, covered: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        R = self.R
        cov = np.ascontiguousarray(covered.reshape(-1), dtype=np.uint8)
        face = np.full(R * R, -1, dtype=np.int32)
        dist2 = np.full(R * R, np.inf, dtype=np.float64)
        w = np.zeros((R * R, 2), dtype=np.float32)
        self.lib.jr_raster_border(
            self.tris.ctypes.data_as(self.f64p), self.n_faces, R, cov.ctypes.data_as(self.ct.POINTER(self.ct.c_uint8)),
            face.ctypes.data_as(self.i32p), dist2.ctypes.data_as(self.f64p), w.ctypes.data_as(self.f32p),
        )
        tex = np.flatnonzero(face >= 0)
        order = np.argsort(face[tex], kind="stable")
        tex = tex[order]
        return tex, face[tex].astype(np.int64), w[tex]



class _NativeEngine(_NativeRaster):
    """Rasteriser, cage rays and (unless a high-poly normal map is in play) shading in the shim."""

    def __init__(self, baker: CageBaker, shader: _Shader, uv: np.ndarray, faces: np.ndarray, R: int, S: int):
        hp = baker.hp_scene
        super().__init__(hp._lib, hp.threads, uv, faces, R, S)
        self.baker, self.shader = baker, shader
        self.lean = baker.lean_arrays()
        self.sign32 = np.ascontiguousarray(shader.sign, dtype=np.float32)
        self.tangents32 = np.ascontiguousarray(shader.tangents)
        self.vn32 = np.ascontiguousarray(shader.hp_vertex_normals, dtype=np.float32) if shader.hp_vertex_normals is not None else None

    def cast(self, face: np.ndarray, w01: np.ndarray, distance: float, want_vec: bool):
        ct, baker, hp = self.ct, self.baker, self.baker.hp_scene
        low = baker.lp_scene if baker.exclude_other_parts else None
        n = len(face)
        face = np.ascontiguousarray(face, dtype=np.int32)
        w01 = np.ascontiguousarray(w01, dtype=np.float32)
        hit_face = np.empty(n, dtype=np.int32)
        hit_u, hit_v = np.empty(n, dtype=np.float32), np.empty(n, dtype=np.float32)
        vec = np.empty((n, 3), dtype=np.float32) if want_vec else None
        null = ct.cast(None, self.f32p)
        hp.rays_cast += int(self.lib.jr_atlas_shade(
            hp._handle, low._handle if low is not None else None, n,
            face.ctypes.data_as(self.i32p), w01.ctypes.data_as(self.f32p),
            self.lean["corners"].ctypes.data_as(self.f32p), self.lean["corner_dirs"].ctypes.data_as(self.f32p),
            self.lean["face_dirs"].ctypes.data_as(self.f32p),
            self.tangents32.ctypes.data_as(self.f32p) if want_vec else null, self.sign32.ctypes.data_as(self.f32p),
            self.vn32.ctypes.data_as(self.f32p) if self.vn32 is not None else null,
            1 if baker.cage_mode == "face" else 0,
            float(distance) / hp._scale, baker.inward_frac, baker.own_margin, baker.max_part_crossings,
            baker.max_backface_skips, baker.min_normal_dot, hp.eps / hp._scale,
            hit_face.ctypes.data_as(self.i32p), hit_u.ctypes.data_as(self.f32p), hit_v.ctypes.data_as(self.f32p),
            vec.ctypes.data_as(self.f32p) if want_vec else null, self.threads,
        ))
        return hit_face, hit_u, hit_v, vec


def bake_highpoly_to_atlas(
    lp_verts: np.ndarray,
    lp_faces: np.ndarray,
    lp_uvs: np.ndarray,
    hp_verts: np.ndarray,
    hp_faces: np.ndarray,
    *,
    atlas_size: int = 2048,
    supersample: int = 1,
    bake_normals: bool = True,
    hp_normals: str = "smooth",
    hp_vertex_colors: np.ndarray | None = None,
    colors_srgb: bool = True,
    hp_textures: HighPolyTextures | None = None,
    conservative: bool = True,
    ray_distance_m: float | None = None,
    backend: str = "auto",
    band_samples: int = 2_000_000,
    **baker_options: Any,
) -> AtlasBakeResult:
    """Bake a high poly onto the UV atlas of a low poly.

    `lp_uvs` [V, 2] are v-up and indexed like `lp_verts` (a vertex on a UV seam appears once
    per side). `hp_normals` is "smooth" (angle-weighted normals of position-welded vertices,
    interpolated) or "face". `hp_vertex_colors` [V_hp, 3+] in 0..1 are averaged in linear
    light when `colors_srgb`. `hp_textures` are the high poly's own maps (`load_textured_mesh`
    reads them from a file). `conservative` gives island-border texels a sample of their own
    (see `rasterize_uv_border`). `ray_distance_m=None` measures the cage distance. Further
    keywords go to `CageBaker` (`inward_frac`, `exclude_other_parts`, `fix_winding`, `cage_mode`, ...).
    """
    if hp_normals not in ("smooth", "face"):
        raise ValueError(f"Unknown hp_normals {hp_normals!r}")
    if supersample < 1:
        raise ValueError("supersample must be at least 1")
    t_begin = time.perf_counter()
    R, S = int(atlas_size), int(supersample)
    lp_v, lp_f = _validate_mesh_arrays(lp_verts, lp_faces)
    uv = np.asarray(lp_uvs, dtype=np.float64).reshape(-1, 2)
    if len(uv) != len(lp_v):
        raise ValueError("lp_uvs must have one row per low-poly vertex")
    distance = float(ray_distance_m) if ray_distance_m is not None else None
    if distance is not None and not distance > 0.0:
        raise ValueError("ray_distance_m must be positive")

    baker = CageBaker(lp_v, lp_f, hp_verts, hp_faces, backend=backend, **baker_options)
    hp_scene = baker.hp_scene
    corner_normals = baker.position_normals[baker.welded[lp_f]]          # [F, 3, xyz]
    tangents, tangent_sign = tangent_basis(lp_v, lp_f, uv, corner_normals, baker.lp_face_normals, baker.welded)
    textures = _PreparedTextures(hp_textures, hp_scene.faces, len(hp_scene.verts)) if hp_textures is not None else None
    if textures is not None and not textures.images:
        textures = None
    hp_vertex_normals: np.ndarray | None = None
    if bake_normals and hp_normals == "smooth":
        hv = hp_scene.verts
        hw = weld_by_position(hv, 1e-6 * max(float(np.linalg.norm(hv.max(0) - hv.min(0))), 1e-12))
        hp_vertex_normals = cage_vertex_normals(hv, hp_scene.faces, hw)[hw].astype(np.float32)
    colors: np.ndarray | None = None
    if hp_vertex_colors is not None:
        colors = np.asarray(hp_vertex_colors, dtype=np.float32)[:, :3]
        if len(colors) != len(hp_scene.verts):
            raise ValueError("hp_vertex_colors must have one row per high-poly vertex")
        if colors_srgb:
            colors = _srgb_to_linear(colors)
    shader = _Shader(baker, lp_f, corner_normals, tangents, tangent_sign, hp_vertex_normals, colors, textures, bake_normals)
    native = baker.backend == "jolteon"
    engine = _NativeEngine(baker, shader, uv, lp_f, R, S) if native else None
    if engine is not None:
        shader.use_native(engine.lib, engine.threads)
    sums = _Sums(R, engine.lib if engine is not None else None)
    t_setup = time.perf_counter() - t_begin
    seconds = {"raster": 0.0, "rays": 0.0, "shade": 0.0}

    def refuse_slow(n_texels: int) -> None:
        if hp_scene.backend == "numpy" and backend != "numpy" and n_texels * S * S > SLOW_BACKEND_SAMPLES:
            raise RuntimeError(
                f"An atlas bake of {n_texels * S * S:,} samples needs a native ray engine: a Jolteon checkout "
                "beside this repository (or $JOLTEON_SRC) with cargo, or `pip install embreex`. "
                "Pass backend='numpy' to run it on the slow engine anyway."
            )

    def python_chunks() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return _python_chunks(uv, lp_f, R, S, band_samples, refuse_slow)

    def cast(face: np.ndarray, w01: np.ndarray):
        if engine is not None:
            return engine.cast(face, w01, distance, shader.native_normals)
        w = np.column_stack([w01, 1.0 - w01.sum(axis=1)]).astype(np.float32)
        hit_face, hit_u, hit_v = baker.cast_lean(face.astype(np.int64), w, distance)
        return hit_face, hit_u, hit_v, None

    def run(chunks: Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> int:
        count = 0
        while True:
            t0 = time.perf_counter()
            item = next(chunks, None)
            seconds["raster"] += time.perf_counter() - t0
            if item is None:
                return count
            texel, face, w01 = item
            t0 = time.perf_counter()
            hit_face, hit_u, hit_v, vec = cast(face, w01)
            seconds["rays"] += time.perf_counter() - t0
            t0 = time.perf_counter()
            w = np.column_stack([w01, 1.0 - w01.sum(axis=1)]).astype(np.float32)
            shader.shade(sums, np.asarray(texel, dtype=np.int64), face, w, hit_face, hit_u, hit_v, vec,
                         handle=hp_scene._handle if engine is not None else None)
            seconds["shade"] += time.perf_counter() - t0
            count += len(face)

    def chunks() -> Iterator[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        return engine.chunks(band_samples) if engine is not None else python_chunks()

    if distance is None:
        # Measured on about 20000 of the samples, spread over the atlas.
        probe_f, probe_w = [], []
        if engine is not None:
            stride, at = max(1, engine.total // 20000), 0
            for _, face, w01 in chunks():
                pick = np.arange((-at) % stride, len(face), stride)
                probe_f.append(face[pick].astype(np.int64))
                probe_w.append(w01[pick])
                at += len(face)
        else:
            _, face, w01 = next(python_chunks(), (None, np.zeros(0, np.int64), np.zeros((0, 2), np.float32)))
            pick = np.unique(np.linspace(0, max(len(face) - 1, 0), min(len(face), 20000)).astype(np.int64)) if len(face) else np.zeros(0, np.int64)
            probe_f.append(face[pick].astype(np.int64))
            probe_w.append(w01[pick])
        pf = np.concatenate(probe_f) if probe_f else np.zeros(0, dtype=np.int64)
        pw = np.concatenate(probe_w) if probe_w else np.zeros((0, 2), dtype=np.float32)
        distance = baker.measure_distance(pf, np.column_stack([pw, 1.0 - pw.sum(axis=1)]))

    total = run(chunks())
    border_texels = 0
    if conservative:
        t0 = time.perf_counter()
        covered = sums.n_samples > 0
        tex, face, w01 = engine.border(covered) if engine is not None else rasterize_uv_border(uv, lp_f, R, covered)
        # A nearest point often lies on the triangle's edge, where a ray can meet two high-poly
        # faces at once; a hair inside, it meets one.
        w01 = (w01.astype(np.float64) * (1.0 - BORDER_INSET) + BORDER_INSET / 3.0).astype(np.float32)
        seconds["raster"] += time.perf_counter() - t0
        border_texels = len(tex)
        total += run(iter([(tex, face, w01)] if len(tex) else []))

    t0 = time.perf_counter()
    n_samples, n_hits = sums.n_samples, sums.n_hits
    coverage = (n_samples > 0).reshape(R, R)
    hit_map = (n_hits > 0).reshape(R, R)
    per_hit = np.maximum(n_hits, 1)[:, None]
    normal_map: np.ndarray | None = None
    if bake_normals:
        # The mean over the samples that found the high poly: a texel half on it reads the high
        # poly, not a blend of it and flat. A texel none of whose samples hit stays flat (the
        # low poly's own normal).
        mean = sums.sums.get("normal", np.zeros((R * R, 3), np.float32)) / per_hit
        mean[n_hits == 0] = (0.0, 0.0, 1.0)
        mean = fill_empty_texels(mean.reshape(R, R, 3), coverage)
        mean[..., 2] = np.maximum(mean[..., 2], 1e-4)
        mean /= np.maximum(np.linalg.norm(mean, axis=-1, keepdims=True), 1e-12)
        mean[~np.isfinite(mean).all(axis=-1)] = (0.0, 0.0, 1.0)
        normal_map = np.clip(np.rint(255.0 * (mean * 0.5 + 0.5)), 0, 255).astype(np.uint8)

    hit_source: list[np.ndarray | None] = []

    def finish(name: str, C: int, srgb: bool) -> np.ndarray:
        mean = sums.sums.get(name, np.zeros((R * R, C), np.float32)) / per_hit
        if not hit_source:
            hit_source.append(nearest_valid_texel(hit_map))
        mean = fill_empty_texels(mean.reshape(R, R, C), hit_map, hit_source[0])
        if srgb:
            mean = mean.copy()
            mean[..., :3] = _linear_to_srgb(mean[..., :3])
        img = np.clip(np.rint(255.0 * np.clip(mean, 0.0, 1.0)), 0, 255).astype(np.uint8)
        return img[..., 0] if C == 1 else img

    color_map = finish("color", 3, colors_srgb) if colors is not None else None
    maps: dict[str, np.ndarray] = {}
    if textures is not None:
        for name in textures.baked:
            maps[name] = finish("map:" + name, textures.channels[name], name in textures.srgb)
    t_fill = time.perf_counter() - t0

    elapsed = time.perf_counter() - t_begin
    covered_n = int(coverage.sum())
    stats: dict[str, Any] = {
        "atlas_size": R,
        "supersample": S,
        "samples": int(total),
        "rays_traced": int(baker.rays_cast),
        "backend": baker.backend,
        "ray_distance_m": round(float(distance), 6) if distance is not None else None,
        "ray_distance_auto": ray_distance_m is None,
        "coverage_pct": round(100.0 * covered_n / (R * R), 2),
        "hit_pct_of_covered": round(100.0 * float(hit_map.sum()) / max(covered_n, 1), 2),
        "conservative_borders": bool(conservative),
        "border_texels": int(border_texels),
        "hp_maps": sorted(maps),
        "hp_normal_map": bool(textures is not None and textures.has_normal and bake_normals),
        "texture_shading": None if textures is None else ("jolteon" if shader.native is not None else "numpy"),
        **baker.winding_stats(),
        "seconds": {
            "setup": round(t_setup, 2), "raster": round(seconds["raster"], 2), "rays": round(seconds["rays"], 2),
            "shade": round(seconds["shade"], 2), "fill": round(t_fill, 2), "total": round(elapsed, 2),
        },
    }
    if baker.backend == "jolteon":
        import jolteon_rays

        stats.update(jolteon_rays.library_info())
    return AtlasBakeResult(
        normal_map=normal_map, color_map=color_map, coverage=coverage, hit=hit_map, lp_faces=baker.lp_faces, stats=stats, maps=maps
    )

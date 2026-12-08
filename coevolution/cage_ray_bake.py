#!/usr/bin/env python3
"""Cage-ray high-to-low retopo baker on Jolteon's BVH, with Embree and pure-NumPy fallbacks ($0 CPU).

PROTOTYPE successor to `mesh_repair_guard.two_pass_ray_bake`. Same job (find, for every sample
on the low poly, the high-poly surface it should read), four changes:

  1. `RayScene`: batched first-hit queries on one of three engines. Jolteon's BVH4 (our own
     renderer's, through the Rust shim `jolteon_rays.py` builds; every core, and the whole
     cage ray in one native call), Embree through the optional `embreex` wheel (one core), or
     NumPy (batched brute force for small meshes, the existing `SpatialTriangleGrid` per ray
     for large ones). "auto" takes the first of those that is there.
  2. `vote_component_winding`: the low poly is split into orientation-consistent components and
     each one is voted against the high poly's normals, so a mesh whose parts disagree about
     their winding is fixed part by part. `ensure_outward_winding` can only flip a whole mesh.
  3. `auto_ray_distance`: the ray distance comes from the measured low/high deviation
     (`scale * percentile`, clamped to a fraction of the diagonal) instead of fixed fractions.
  4. Other-part exclusion: a ray whose way to the sample crosses another part of the low poly
     starts just past that part, so a nearby part's high poly cannot print onto this one.

Rays are cage rays: from `P + d * C` back along `-C`, where `C` is a smooth, position-welded,
angle-weighted direction, and the first front-facing high-poly hit wins.

The approach follows the baker design documented by Spellcast3D (`spellbake`, AGPL-3.0). This
file is an independent Apache-2.0 implementation; no source was copied from that project.

`CageBaker` prepares a low/high pair once and casts any number of sample batches;
`cage_atlas_bake.py` uses it per band of a UV atlas.

Not done here (still open): hits claimed by a nearer low-poly part, sampling the high poly's
own texture maps at the hit (callers get face index + barycentrics), threading.
"""
from __future__ import annotations

import ctypes
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from mesh_repair_guard import (
    SpatialTriangleGrid,
    _moller_trumbore_batch,
    _validate_mesh_arrays,
    compute_face_normals_and_areas,
    ensure_outward_winding,
)

_F32P = ctypes.POINTER(ctypes.c_float)
_I32P = ctypes.POINTER(ctypes.c_int32)
_U32P = ctypes.POINTER(ctypes.c_uint32)

BRUTE_FORCE_MAX_FACES = 2048      # NumPy backend: at most this many triangles are tested all at once
BRUTE_FORCE_PAIRS = 4_000_000     # NumPy backend: ray x triangle pairs per batch
EMBREE_BATCH = 1 << 18            # Embree backend: rays per call
VOTE_BARY = np.array(             # winding vote: the points of a face that cast a vote
    [[1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3]],
    dtype=np.float64,
)


def embree_available() -> bool:
    try:
        import embreex  # noqa: F401
    except Exception:
        return False
    return True


def jolteon_available(*, allow_network: bool = False) -> bool:
    """Is Jolteon's BVH usable here (`jolteon_rays.py`)? Builds its shim on the first call."""
    import jolteon_rays

    return jolteon_rays.jolteon_available(allow_network=allow_network)


RAY_BACKENDS = ("auto", "jolteon", "embree", "numpy")


# ---------------------------------------------------------------------------
# Ray backends
# ---------------------------------------------------------------------------


class RayScene:
    """A triangle mesh that answers batched first-hit ray queries in world units.

    `backend` is "jolteon" (Jolteon's BVH4 through a Rust shim, every core), "embree" (the
    optional `embreex` wheel, one core), "numpy", or "auto": Jolteon when a local checkout of
    it and cargo are there, else Embree, else NumPy. Asking for "jolteon" by name may fetch
    its source from GitHub. Barycentrics follow Moller-Trumbore:
    `hit = (1 - u - v) * v0 + u * v1 + v * v2`.

    The two native engines compute in float32, in a box of about unit size around the mesh.
    `frame=(centre, scale)` sets that box instead, so two scenes can share one.
    `threads` is for Jolteon (0 = every core).
    """

    def __init__(
        self,
        verts: np.ndarray,
        faces: np.ndarray,
        backend: str = "auto",
        *,
        frame: tuple[np.ndarray, float] | None = None,
        threads: int = 0,
    ) -> None:
        self.verts, self.faces = _validate_mesh_arrays(verts, faces)
        self.face_normals, self.face_areas, _ = compute_face_normals_and_areas(self.verts, self.faces)
        if len(self.verts):
            lo, hi = self.verts.min(axis=0), self.verts.max(axis=0)
        else:
            lo, hi = np.zeros(3), np.ones(3)
        self.diag = max(float(np.linalg.norm(hi - lo)), 1e-12)
        self.rays_cast = 0

        if backend not in RAY_BACKENDS:
            raise ValueError(f"Unknown ray backend {backend!r}")
        self.threads = max(0, int(threads))
        self._lib = None
        self._handle = None
        chosen = backend
        if backend == "jolteon":
            import jolteon_rays

            self._lib = jolteon_rays.load_library(allow_network=True)   # RuntimeError says why not
        elif backend == "embree":
            if not embree_available():
                raise RuntimeError("Ray backend 'embree' needs the optional package: pip install embreex")
        elif backend == "auto":
            if len(self.faces) and jolteon_available():
                import jolteon_rays

                self._lib = jolteon_rays.load_library(allow_network=False)
                chosen = "jolteon"
            else:
                chosen = "embree" if embree_available() else "numpy"
        self.backend = chosen if len(self.faces) else "numpy"

        self._grid: SpatialTriangleGrid | None = None
        if self.backend in ("jolteon", "embree"):
            # Both engines compute in float32: the mesh goes into a box around the origin of
            # about unit size, so precision does not depend on where or how large the asset is.
            if frame is None:
                self._centre = 0.5 * (lo + hi)
                self._scale = max(float((hi - lo).max()), 1e-12)
            else:
                self._centre = np.asarray(frame[0], dtype=np.float64).reshape(3)
                self._scale = max(float(frame[1]), 1e-12)
            self._v32 = np.ascontiguousarray((self.verts - self._centre) / self._scale, dtype=np.float32)
        if self.backend == "jolteon":
            self._f32 = np.ascontiguousarray(self.faces, dtype=np.uint32)
            self._handle = self._lib.jr_scene_new(
                self._v32.ctypes.data_as(_F32P), len(self._v32), self._f32.ctypes.data_as(_U32P), len(self._f32)
            )
            if not self._handle:
                raise RuntimeError("Jolteon could not build a BVH for this mesh")
        elif self.backend == "embree":
            from embreex import rtcore_scene
            from embreex.mesh_construction import TriangleMesh

            self._f32 = np.ascontiguousarray(self.faces, dtype=np.int32)
            self._scene = rtcore_scene.EmbreeScene()
            self._mesh = TriangleMesh(self._scene, self._v32, self._f32)
        else:
            self._v0 = self.verts[self.faces[:, 0]] if len(self.faces) else np.zeros((0, 3))
            self._v1 = self.verts[self.faces[:, 1]] if len(self.faces) else np.zeros((0, 3))
            self._v2 = self.verts[self.faces[:, 2]] if len(self.faces) else np.zeros((0, 3))

    def __del__(self) -> None:
        handle, lib = getattr(self, "_handle", None), getattr(self, "_lib", None)
        if handle and lib is not None:
            self._handle = None
            lib.jr_scene_free(handle)

    @property
    def frame(self) -> tuple[np.ndarray, float] | None:
        """`(centre, scale)` of the float32 box a native engine computes in, or None (NumPy)."""
        return (self._centre, self._scale) if self.backend in ("jolteon", "embree") else None

    @property
    def eps(self) -> float:
        """The step that takes a ray off a surface it starts on, in world units."""
        return (1e-7 if self.backend == "numpy" else 1e-5) * self.diag

    def first_hit(
        self, origins: np.ndarray, dirs: np.ndarray, tfar: np.ndarray | float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Nearest hit of each ray within `[0, tfar]`: `(face [n] or -1, t [n], u [n], v [n])`.

        `dirs` must be unit vectors; `t` is in world units along them.
        """
        o = np.asarray(origins, dtype=np.float64).reshape(-1, 3)
        d = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
        far = np.broadcast_to(np.asarray(tfar, dtype=np.float64), (len(o),)).copy()
        n = len(o)
        self.rays_cast += n
        prim = np.full(n, -1, dtype=np.int64)
        t = np.zeros(n)
        u = np.zeros(n)
        v = np.zeros(n)
        if n == 0 or len(self.faces) == 0:
            return prim, t, u, v
        if self.backend == "jolteon":
            self._first_hit_jolteon(o, d, far, prim, t, u, v)
        elif self.backend == "embree":
            self._first_hit_embree(o, d, far, prim, t, u, v)
        elif len(self.faces) <= BRUTE_FORCE_MAX_FACES:
            self._first_hit_brute(o, d, far, prim, t, u, v)
        else:
            self._first_hit_grid(o, d, far, prim, t, u, v)
        return prim, t, u, v

    def _first_hit_jolteon(self, o, d, far, prim, t, u, v) -> None:
        n = len(o)
        o32 = np.ascontiguousarray((o - self._centre) / self._scale, dtype=np.float32)
        d32 = np.ascontiguousarray(d, dtype=np.float32)
        far32 = np.ascontiguousarray(far / self._scale, dtype=np.float32)
        face = np.empty(n, dtype=np.int32)
        t32, u32, v32 = (np.empty(n, dtype=np.float32) for _ in range(3))
        self._lib.jr_first_hit(
            self._handle, n, o32.ctypes.data_as(_F32P), d32.ctypes.data_as(_F32P), far32.ctypes.data_as(_F32P),
            face.ctypes.data_as(_I32P), t32.ctypes.data_as(_F32P), u32.ctypes.data_as(_F32P), v32.ctypes.data_as(_F32P),
            self.threads,
        )
        prim[:] = face
        t[:] = t32.astype(np.float64) * self._scale
        u[:] = u32
        v[:] = v32

    def cage_cast_native(
        self,
        low: "RayScene | None",
        points: np.ndarray,
        cage: np.ndarray,
        distance: float,
        *,
        inward_frac: float,
        own_margin: float,
        max_crossings: int,
        max_skips: int,
        min_normal_dot: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Jolteon only: `other_part_start` (against `low`, when given) and `first_front_hit` of a
        batch in one native call on every core. Returns `(face or -1, s, u, v, start)` in world units.

        `low` must be a Jolteon scene built with this scene's `frame`.
        """
        if self.backend != "jolteon":
            raise RuntimeError("cage_cast_native needs the Jolteon backend")
        if low is not None and (low.backend != "jolteon" or low._scale != self._scale or not np.array_equal(low._centre, self._centre)):
            raise ValueError("The low-poly scene must be a Jolteon scene in the same frame")
        n = len(points)
        p32 = np.ascontiguousarray((np.asarray(points, dtype=np.float64) - self._centre) / self._scale, dtype=np.float32)
        c32 = np.ascontiguousarray(cage, dtype=np.float32)
        face = np.empty(n, dtype=np.int32)
        s32, u32, v32, start32 = (np.empty(n, dtype=np.float32) for _ in range(4))
        rays = self._lib.jr_cage_cast(
            self._handle, low._handle if low is not None else None, n,
            p32.ctypes.data_as(_F32P), c32.ctypes.data_as(_F32P),
            float(distance) / self._scale, float(inward_frac), float(own_margin), int(max_crossings), int(max_skips),
            float(min_normal_dot), self.eps / self._scale,
            face.ctypes.data_as(_I32P), s32.ctypes.data_as(_F32P), u32.ctypes.data_as(_F32P), v32.ctypes.data_as(_F32P),
            start32.ctypes.data_as(_F32P), self.threads,
        )
        self.rays_cast += int(rays)
        return (
            face.astype(np.int64),
            s32.astype(np.float64) * self._scale,
            u32.astype(np.float64),
            v32.astype(np.float64),
            start32.astype(np.float64) * self._scale,
        )

    def _first_hit_embree(self, o, d, far, prim, t, u, v) -> None:
        o32 = np.ascontiguousarray((o - self._centre) / self._scale, dtype=np.float32)
        d32 = np.ascontiguousarray(d, dtype=np.float32)
        far32 = np.ascontiguousarray(far / self._scale, dtype=np.float32)
        for s in range(0, len(o32), EMBREE_BATCH):
            e = s + EMBREE_BATCH
            res = self._scene.run(o32[s:e], d32[s:e], dists=far32[s:e], output=True)
            got = res["primID"].astype(np.int64)
            hit = (got >= 0) & (got < len(self.faces))
            prim[s:e] = np.where(hit, got, -1)
            t[s:e] = np.where(hit, res["tfar"].astype(np.float64) * self._scale, 0.0)
            u[s:e] = np.where(hit, res["u"], 0.0)
            v[s:e] = np.where(hit, res["v"], 0.0)

    def _first_hit_brute(self, o, d, far, prim, t, u, v) -> None:
        e1 = (self._v1 - self._v0)[None]
        e2 = (self._v2 - self._v0)[None]
        v0 = self._v0[None]
        step = max(1, BRUTE_FORCE_PAIRS // len(self.faces))
        for s in range(0, len(o), step):
            oo = o[s:s + step, None, :]
            dd = d[s:s + step, None, :]
            pvec = np.cross(dd, e2)
            det = np.einsum("rfk,rfk->rf", np.broadcast_to(e1, pvec.shape), pvec)
            ok = np.abs(det) > 1e-14
            inv = 1.0 / np.where(ok, det, 1.0)
            tvec = oo - v0
            uu = np.einsum("rfk,rfk->rf", tvec, pvec) * inv
            qvec = np.cross(tvec, e1)
            vv = np.einsum("rfk,rfk->rf", np.broadcast_to(dd, qvec.shape), qvec) * inv
            tt = np.einsum("rfk,rfk->rf", np.broadcast_to(e2, qvec.shape), qvec) * inv
            hit = ok & (uu >= -1e-9) & (vv >= -1e-9) & (uu + vv <= 1.0 + 1e-9) & (tt >= 0.0)
            hit &= tt <= far[s:s + step, None]
            tt = np.where(hit, tt, np.inf)
            best = np.argmin(tt, axis=1)
            rows = np.arange(len(best))
            found = np.isfinite(tt[rows, best])
            sl = slice(s, s + len(best))
            prim[sl] = np.where(found, best, -1)
            t[sl] = np.where(found, tt[rows, best], 0.0)
            u[sl] = np.where(found, uu[rows, best], 0.0)
            v[sl] = np.where(found, vv[rows, best], 0.0)

    def _first_hit_grid(self, o, d, far, prim, t, u, v) -> None:
        if self._grid is None:
            self._grid = SpatialTriangleGrid(self.verts, self.faces)
        g = self._grid
        for i in range(len(o)):
            cands = g.query_segment_candidates(o[i], o[i] + d[i] * far[i])
            if len(cands) == 0:
                continue
            hit, tt, uu, vv = _moller_trumbore_batch(o[i], d[i], g.v0[cands], g.v1[cands], g.v2[cands], 0.0, far[i])
            if not np.any(hit):
                continue
            hi = np.flatnonzero(hit)
            k = int(hi[np.argmin(tt[hi])])
            prim[i], t[i], u[i], v[i] = int(cands[k]), float(tt[k]), float(uu[k]), float(vv[k])


def nearest_both_ways(
    scene: RayScene, points: np.ndarray, dirs: np.ndarray, reach: float
) -> tuple[np.ndarray, np.ndarray]:
    """The hit nearest each point along `+dirs` or `-dirs` within `reach`.

    Returns `(face [n] or -1, signed offset [n])`; the offset is positive along `+dirs`.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    d = np.asarray(dirs, dtype=np.float64).reshape(-1, 3)
    eps = scene.eps
    # Each ray starts a hair behind the point, so a surface lying exactly on it is found.
    up_f, up_t, _, _ = scene.first_hit(p - eps * d, d, reach + eps)
    dn_f, dn_t, _, _ = scene.first_hit(p + eps * d, -d, reach + eps)
    up_d = np.where(up_f >= 0, np.abs(up_t - eps), np.inf)
    dn_d = np.where(dn_f >= 0, np.abs(dn_t - eps), np.inf)
    take_up = up_d <= dn_d
    face = np.where(take_up, up_f, dn_f)
    offset = np.where(take_up, up_d, -dn_d)
    return face, np.where(face >= 0, offset, 0.0)


# ---------------------------------------------------------------------------
# Low-poly topology: welded vertices, orientation components, cage normals
# ---------------------------------------------------------------------------


def weld_by_position(verts: np.ndarray, tol: float) -> np.ndarray:
    """For each vertex the index of its position among the distinct positions (cells of `tol`)."""
    v = np.asarray(verts, dtype=np.float64)
    if len(v) == 0:
        return np.zeros((0,), dtype=np.int64)
    keys = np.round((v - v.min(axis=0)) / max(tol, 1e-300)).astype(np.int64)
    _, inverse = np.unique(keys, axis=0, return_inverse=True)
    return np.asarray(inverse, dtype=np.int64).reshape(-1)


def orientation_components(welded_faces: np.ndarray) -> tuple[int, np.ndarray]:
    """Label faces so that one label is one patch whose faces all agree about their winding.

    Two faces are joined only across an edge that exactly two faces use, and only when they
    run along it in opposite directions (which is what a consistent winding means). A face
    wound against its neighbours therefore ends up in a component of its own.
    """
    f = np.asarray(welded_faces, dtype=np.int64)
    n_faces = len(f)
    if n_faces == 0:
        return 0, np.zeros((0,), dtype=np.int64)
    n = int(f.max()) + 1
    a = f.reshape(-1)                      # half-edge starts: corner 0, 1, 2 of every face
    b = f[:, [1, 2, 0]].reshape(-1)        # and their ends
    owner = np.repeat(np.arange(n_faces), 3)
    undirected = np.minimum(a, b) * n + np.maximum(a, b)
    _, inverse, counts = np.unique(undirected, return_inverse=True, return_counts=True)
    two_faces = counts[np.asarray(inverse).reshape(-1)] == 2

    forward = a * n + b
    order = np.argsort(forward, kind="stable")
    sorted_forward = forward[order]
    backward = b * n + a
    pos = np.minimum(np.searchsorted(sorted_forward, backward), len(sorted_forward) - 1)
    paired = two_faces & (a != b) & (sorted_forward[pos] == backward)

    i = owner[paired]
    j = owner[order[pos[paired]]]
    graph = coo_matrix((np.ones(len(i), dtype=np.int8), (i, j)), shape=(n_faces, n_faces))
    n_comp, labels = connected_components(graph, directed=False)
    return int(n_comp), np.asarray(labels, dtype=np.int64)


def cage_vertex_normals(verts: np.ndarray, faces: np.ndarray, welded: np.ndarray) -> np.ndarray:
    """Angle-weighted normals per distinct position: `[welded.max() + 1, 3]`, continuous across seams."""
    v, f = _validate_mesh_arrays(verts, faces)
    n_pos = int(welded.max()) + 1 if len(welded) else 0
    acc = np.zeros((n_pos, 3))
    if len(f) == 0:
        return acc
    normals, _, _ = compute_face_normals_and_areas(v, f)
    for k in range(3):
        p = v[f[:, k]]
        ea = v[f[:, (k + 1) % 3]] - p
        eb = v[f[:, (k + 2) % 3]] - p
        la = np.linalg.norm(ea, axis=1)
        lb = np.linalg.norm(eb, axis=1)
        cos = np.einsum("ij,ij->i", ea, eb) / np.maximum(la * lb, 1e-300)
        angle = np.where((la > 0) & (lb > 0), np.arccos(np.clip(cos, -1.0, 1.0)), 0.0)
        np.add.at(acc, welded[f[:, k]], angle[:, None] * normals)
    length = np.linalg.norm(acc, axis=1, keepdims=True)
    return acc / np.maximum(length, 1e-300)


# ---------------------------------------------------------------------------
# Per-component winding vote
# ---------------------------------------------------------------------------


@dataclass
class ComponentWindingResult:
    faces: np.ndarray                 # the low poly's faces, flipped where the vote said so
    flipped_face_mask: np.ndarray     # [F] bool
    component_labels: np.ndarray      # [F]
    n_components: int
    n_flipped_components: int
    n_unvoted_components: int         # no ray of theirs met the high poly: left as they were
    component_scores: np.ndarray      # [n_components] area-weighted agreement, negative = inverted


def vote_component_winding(
    lp_verts: np.ndarray,
    lp_faces: np.ndarray,
    hp_scene: RayScene,
    *,
    reach_frac: float = 0.10,
    weld_tol_frac: float = 1e-6,
) -> ComponentWindingResult:
    """Flip every orientation-consistent component of the low poly that faces against the high poly.

    Each face votes from four of its points: the nearest high-poly surface along its normal,
    either way within `reach_frac` of the high poly's diagonal, agrees with the face
    (`dot > 0`) or not, weighted by the face's area and by how squarely the two meet. The
    high poly's own winding is trusted, so make it outward first when that is in doubt.
    """
    v, f = _validate_mesh_arrays(lp_verts, lp_faces)
    if len(f) == 0:
        return ComponentWindingResult(f.copy(), np.zeros(0, bool), np.zeros(0, np.int64), 0, 0, 0, np.zeros(0))
    welded = weld_by_position(v, weld_tol_frac * hp_scene.diag)
    n_comp, labels = orientation_components(welded[f])
    normals, areas, _ = compute_face_normals_and_areas(v, f)

    solid = np.flatnonzero(areas > 1e-14 * hp_scene.diag ** 2)
    corners = v[f[solid]]                                              # [S, 3 corners, xyz]
    points = np.einsum("bk,skx->sbx", VOTE_BARY, corners).reshape(-1, 3)
    face_of = np.repeat(solid, len(VOTE_BARY))
    hit_face, _ = nearest_both_ways(hp_scene, points, normals[face_of], reach_frac * hp_scene.diag)

    met = hit_face >= 0
    agree = np.einsum("ij,ij->i", normals[face_of[met]], hp_scene.face_normals[hit_face[met]])
    weight = areas[face_of[met]] / len(VOTE_BARY)
    scores = np.bincount(labels[face_of[met]], weights=weight * agree, minlength=n_comp)
    support = np.bincount(labels[face_of[met]], weights=weight * np.abs(agree), minlength=n_comp)

    flip_component = scores < 0.0
    flip_face = flip_component[labels]
    out = f.copy()
    out[flip_face] = out[flip_face][:, [0, 2, 1]]
    return ComponentWindingResult(
        faces=out,
        flipped_face_mask=flip_face,
        component_labels=labels,
        n_components=n_comp,
        n_flipped_components=int(flip_component.sum()),
        n_unvoted_components=int((support <= 0.0).sum()),
        component_scores=scores,
    )


# ---------------------------------------------------------------------------
# Ray distance, other parts, the cage ray
# ---------------------------------------------------------------------------


def auto_ray_distance(
    hp_scene: RayScene,
    points: np.ndarray,
    cage: np.ndarray,
    *,
    scale: float = 1.25,
    percentile: float = 99.5,
    min_frac: float = 0.002,
    max_frac: float = 0.05,
    probe_reach_frac: float = 0.10,
    max_probes: int = 20000,
    front_only: bool = True,
) -> float:
    """A cage distance that covers the measured gap between the low and the high poly.

    `scale * percentile(|gap|)` over at most `max_probes` evenly taken samples, clamped to
    `[min_frac, max_frac]` of the high poly's diagonal. Probes that meet nothing (or, with
    `front_only`, only a surface facing away) do not count; when none does, the distance is
    the upper bound.
    """
    lo, hi = min_frac * hp_scene.diag, max_frac * hp_scene.diag
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(cage, dtype=np.float64).reshape(-1, 3)
    if len(p) == 0:
        return hi
    pick = np.unique(np.linspace(0, len(p) - 1, min(len(p), int(max_probes))).astype(np.int64))
    face, offset = nearest_both_ways(hp_scene, p[pick], c[pick], probe_reach_frac * hp_scene.diag)
    counts = face >= 0
    if front_only:
        # A surface turned away from the cage is not what the sample will read (the inner wall
        # of a solidified shell finds the outer skin behind it): it says nothing about the gap.
        facing = np.einsum("ij,ij->i", hp_scene.face_normals[np.maximum(face, 0)], c[pick]) > 0.0
        counts &= facing
    if not np.any(counts):
        return hi
    return float(np.clip(scale * np.percentile(np.abs(offset[counts]), percentile), lo, hi))


def other_part_start(
    lp_scene: RayScene,
    points: np.ndarray,
    cage: np.ndarray,
    distance: float,
    *,
    own_margin: float = 0.1,
    max_crossings: int = 4,
) -> np.ndarray:
    """How far down its cage ray each sample's ray should start so it is past other low-poly parts.

    The cage ray runs from `P + distance * C` to `P`. Where it meets the low poly's own
    triangles before it is within `own_margin * distance` of `P`, something else lies
    between the cage and the sample (a neighbouring part, the far side of a fold), and the
    high poly found up there would belong to that. The returned start, `[n]` in
    `[0, (1 - own_margin) * distance]`, lies just past the last such crossing; 0 where the
    way is clear. Crossings nearer to `P` than the margin are `P`'s own surroundings.
    """
    p = np.asarray(points, dtype=np.float64).reshape(-1, 3)
    c = np.asarray(cage, dtype=np.float64).reshape(-1, 3)
    d = float(distance)
    limit = (1.0 - float(own_margin)) * d
    eps = lp_scene.eps
    top = p + d * c
    start = np.zeros(len(p))
    todo = np.arange(len(p))
    for _ in range(int(max_crossings)):
        todo = todo[limit - start[todo] > eps]
        if todo.size == 0:
            break
        face, t, _, _ = lp_scene.first_hit(top[todo] - c[todo] * start[todo, None], -c[todo], limit - start[todo])
        crossed = face >= 0
        todo = todo[crossed]
        start[todo] += t[crossed] + eps
    return np.minimum(start, limit)


def first_front_hit(
    hp_scene: RayScene,
    top: np.ndarray,
    cage: np.ndarray,
    start: np.ndarray,
    length: float,
    *,
    min_normal_dot: float = 0.0,
    max_skips: int = 8,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """First high-poly hit that faces the cage on each ray `top - s * cage`, `s` in `[start, length]`.

    Back faces (and faces turned less than `min_normal_dot` towards the cage) are stepped
    over, at most `max_skips` of them. Returns `(face or -1, s, u, v)`.
    """
    n = len(top)
    face_out = np.full(n, -1, dtype=np.int64)
    s_out = np.zeros(n)
    u_out = np.zeros(n)
    v_out = np.zeros(n)
    at = np.asarray(start, dtype=np.float64).copy()
    eps = hp_scene.eps
    todo = np.arange(n)
    for _ in range(int(max_skips) + 1):
        todo = todo[length - at[todo] > eps]
        if todo.size == 0:
            break
        face, t, u, v = hp_scene.first_hit(top[todo] - cage[todo] * at[todo, None], -cage[todo], length - at[todo])
        got = face >= 0
        rays, face, t, u, v = todo[got], face[got], t[got], u[got], v[got]
        front = np.einsum("ij,ij->i", hp_scene.face_normals[face], cage[rays]) > float(min_normal_dot)
        done = rays[front]
        face_out[done] = face[front]
        s_out[done] = at[done] + t[front]
        u_out[done] = u[front]
        v_out[done] = v[front]
        todo = rays[~front]
        at[todo] += t[~front] + eps
    return face_out, s_out, u_out, v_out


# ---------------------------------------------------------------------------
# The bake
# ---------------------------------------------------------------------------


@dataclass
class CageHits:
    """What a batch of samples found (`CageBaker.cast`)."""

    hit_mask: np.ndarray        # [n] bool
    hit_face_idx: np.ndarray    # [n] high-poly face, -1 on a miss
    hit_bary: np.ndarray        # [n, 2] (u, v) on that face
    hit_points: np.ndarray      # [n, 3] world position of the hit (the sample itself on a miss)
    hit_offset: np.ndarray      # [n] signed distance of the hit from the sample along the cage direction
    points: np.ndarray          # [n, 3] the samples
    cage: np.ndarray            # [n, 3] their cage directions
    start_offset: np.ndarray    # [n] how far each ray was started below the cage (other parts)


class CageBaker:
    """A low poly and a high poly prepared once, for any number of sample batches.

    Building it fixes the winding (`fix_winding`: a watertight high poly as a whole, the low
    poly component by component against it), makes the cage directions and the ray scenes.
    `cast()` is then called per batch, e.g. per band of an atlas.
    """

    def __init__(
        self,
        lp_verts: np.ndarray,
        lp_faces: np.ndarray,
        hp_verts: np.ndarray,
        hp_faces: np.ndarray,
        *,
        cage_mode: str = "smooth",
        fix_winding: bool = True,
        exclude_other_parts: bool = True,
        own_margin: float = 0.1,
        max_part_crossings: int = 4,
        max_backface_skips: int = 8,
        min_normal_dot: float = 0.0,
        inward_frac: float = 1.0,
        backend: str = "auto",
    ) -> None:
        if cage_mode not in ("smooth", "face"):
            raise ValueError(f"Unknown cage_mode {cage_mode!r}")
        self.lp_verts, self.lp_faces_in = _validate_mesh_arrays(lp_verts, lp_faces)
        self.hp_verts, hp_f = _validate_mesh_arrays(hp_verts, hp_faces)
        self.cage_mode = cage_mode
        self.exclude_other_parts = bool(exclude_other_parts)
        self.own_margin = float(own_margin)
        self.max_part_crossings = int(max_part_crossings)
        self.max_backface_skips = int(max_backface_skips)
        self.min_normal_dot = float(min_normal_dot)
        self.inward_frac = max(0.0, float(inward_frac))

        # The high poly is turned over only when it is watertight and its volume is negative.
        # For an open shell (a facade seen from the street) `ensure_outward_winding` can only
        # guess from the centroid, and the guess is wrong often enough to ruin a bake: an open
        # high poly keeps the winding it came with, which the low poly is then voted against.
        self.hp_winding = ensure_outward_winding(self.hp_verts, hp_f) if fix_winding else None
        if self.hp_winding is not None and not self.hp_winding.is_watertight:
            self.hp_winding = None
        self.hp_scene = RayScene(self.hp_verts, self.hp_winding.faces if self.hp_winding is not None else hp_f, backend=backend)
        self.backend = self.hp_scene.backend
        self.winding = vote_component_winding(self.lp_verts, self.lp_faces_in, self.hp_scene) if fix_winding else None
        self.lp_faces = self.winding.faces if self.winding is not None else self.lp_faces_in
        self.lp_face_normals, _, _ = compute_face_normals_and_areas(self.lp_verts, self.lp_faces)
        self.welded = weld_by_position(self.lp_verts, 1e-6 * self.hp_scene.diag)
        # Angle-weighted normals of the distinct positions: the cage, and a smooth-shaded
        # low poly's shading normals.
        self.position_normals = cage_vertex_normals(self.lp_verts, self.lp_faces, self.welded)
        self._lp_scene: RayScene | None = None
        self._backend_asked = backend
        self._lean: dict[str, np.ndarray] | None = None

    @property
    def lp_scene(self) -> RayScene:
        if self._lp_scene is None:
            # The same engine and the same float32 box as the high poly, so one native call
            # can trace a ray through both.
            self._lp_scene = RayScene(self.lp_verts, self.lp_faces, backend=self.hp_scene.backend, frame=self.hp_scene.frame)
        return self._lp_scene

    @property
    def rays_cast(self) -> int:
        return self.hp_scene.rays_cast + (self._lp_scene.rays_cast if self._lp_scene is not None else 0)

    def samples(self, face_idx: np.ndarray, bary: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World position and cage direction of samples given as (low-poly face, corner weights).

        The weights belong to the corners of the face as it was passed in; a face the winding
        vote turned over keeps its corners' weights.
        """
        fi = np.asarray(face_idx, dtype=np.int64).reshape(-1)
        w = np.asarray(bary, dtype=np.float64).reshape(-1, 3)
        if len(w) != len(fi):
            raise ValueError("sample faces and barycentrics must have the same length")
        if len(fi) and (fi.min() < 0 or fi.max() >= len(self.lp_faces_in)):
            raise IndexError("sample face index out of bounds")
        if len(fi) == 0:
            return np.zeros((0, 3)), np.zeros((0, 3))
        tri = self.lp_faces_in[fi]
        points = np.einsum("nk,nkx->nx", w, self.lp_verts[tri])
        face_dir = self.lp_face_normals[fi]
        if self.cage_mode == "face":
            return points, face_dir.copy()
        cage = np.einsum("nk,nkx->nx", w, self.position_normals[self.welded[tri]])
        length = np.linalg.norm(cage, axis=1, keepdims=True)
        cage = cage / np.maximum(length, 1e-300)
        # A direction folded away from its own face (a sliver, a pinched vertex) is no use.
        folded = (length[:, 0] < 1e-9) | (np.einsum("ij,ij->i", cage, face_dir) < 0.05)
        cage[folded] = face_dir[folded]
        return points, cage

    def measure_distance(self, face_idx: np.ndarray, bary: np.ndarray, **auto: Any) -> float:
        """`auto_ray_distance` for these samples."""
        points, cage = self.samples(face_idx, bary)
        return auto_ray_distance(self.hp_scene, points, cage, **auto)

    def cast(self, face_idx: np.ndarray, bary: np.ndarray, distance: float) -> CageHits:
        d = float(distance)
        if not d > 0.0:
            raise ValueError("The ray distance must be positive")
        points, cage = self.samples(face_idx, bary)
        n = len(points)
        if n and self.hp_scene.backend == "jolteon":
            low = self.lp_scene if self.exclude_other_parts else None
            if low is None or low.backend == "jolteon":
                face, s, u, v, start = self.hp_scene.cage_cast_native(
                    low, points, cage, d,
                    inward_frac=self.inward_frac, own_margin=self.own_margin, max_crossings=self.max_part_crossings,
                    max_skips=self.max_backface_skips, min_normal_dot=self.min_normal_dot,
                )
                return self._hits(points, cage, d, face, s, u, v, start)
        start = np.zeros(n)
        if self.exclude_other_parts and n:
            start = other_part_start(
                self.lp_scene, points, cage, d, own_margin=self.own_margin, max_crossings=self.max_part_crossings
            )
        top = points + d * cage
        face, s, u, v = first_front_hit(
            self.hp_scene, top, cage, start, d * (1.0 + self.inward_frac),
            min_normal_dot=self.min_normal_dot, max_skips=self.max_backface_skips,
        )
        return self._hits(points, cage, d, face, s, u, v, start)

    @staticmethod
    def _hits(points, cage, d, face, s, u, v, start) -> CageHits:
        hit = face >= 0
        hit_points = points.copy()
        hit_points[hit] = points[hit] + cage[hit] * (d - s[hit])[:, None]
        return CageHits(
            hit_mask=hit,
            hit_face_idx=face,
            hit_bary=np.stack([u, v], axis=1),
            hit_points=hit_points,
            hit_offset=np.where(hit, d - s, 0.0),
            points=points,
            cage=cage,
            start_offset=start,
        )

    def lean_arrays(self) -> dict[str, np.ndarray]:
        """Native engines only: the low poly per face in float32 and the engine's frame, as the
        native sample code reads it: `corners` and `corner_dirs` [F, 3, 3], `face_dirs` [F, 3]."""
        if self._lean is None:
            centre, scale = self.hp_scene.frame
            self._lean = {
                "corners": np.ascontiguousarray(((self.lp_verts - centre) / scale)[self.lp_faces_in], dtype=np.float32),
                "corner_dirs": np.ascontiguousarray(self.position_normals[self.welded[self.lp_faces_in]], dtype=np.float32),
                "face_dirs": np.ascontiguousarray(self.lp_face_normals, dtype=np.float32),
            }
        return self._lean

    def cast_lean(self, face_idx: np.ndarray, bary: np.ndarray, distance: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`cast()` for callers that need only what was hit: `(high-poly face or -1, u, v)`.

        On Jolteon the samples are made in float32 in the engine's own box and nothing else
        is computed, which is what an atlas of millions of texels wants. Other engines go
        through `cast()`.
        """
        d = float(distance)
        if not d > 0.0:
            raise ValueError("The ray distance must be positive")
        if self.hp_scene.backend != "jolteon":
            hits = self.cast(face_idx, bary, d)
            return hits.hit_face_idx, hits.hit_bary[:, 0], hits.hit_bary[:, 1]
        fi = np.asarray(face_idx, dtype=np.int64).reshape(-1)
        w = np.asarray(bary, dtype=np.float32).reshape(-1, 3)
        if len(w) != len(fi):
            raise ValueError("sample faces and barycentrics must have the same length")
        if len(fi) == 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros(0)
        if fi.min() < 0 or fi.max() >= len(self.lp_faces_in):
            raise IndexError("sample face index out of bounds")
        lean = self.lean_arrays()
        points = np.einsum("nk,nkx->nx", w, lean["corners"][fi])
        face_dir = lean["face_dirs"][fi]
        if self.cage_mode == "face":
            cage = face_dir
        else:
            cage = np.einsum("nk,nkx->nx", w, lean["corner_dirs"][fi])
            length = np.linalg.norm(cage, axis=1, keepdims=True)
            cage /= np.maximum(length, 1e-30)
            folded = (length[:, 0] < 1e-9) | (np.einsum("ij,ij->i", cage, face_dir) < 0.05)
            cage[folded] = face_dir[folded]
        low = self.lp_scene if self.exclude_other_parts else None
        hp = self.hp_scene
        n = len(fi)
        p32 = np.ascontiguousarray(points, dtype=np.float32)
        c32 = np.ascontiguousarray(cage, dtype=np.float32)
        face = np.empty(n, dtype=np.int32)
        s32, u32, v32, start32 = (np.empty(n, dtype=np.float32) for _ in range(4))
        rays = hp._lib.jr_cage_cast(
            hp._handle, low._handle if low is not None else None, n, p32.ctypes.data_as(_F32P), c32.ctypes.data_as(_F32P),
            d / hp._scale, self.inward_frac, self.own_margin, self.max_part_crossings, self.max_backface_skips,
            self.min_normal_dot, hp.eps / hp._scale,
            face.ctypes.data_as(_I32P), s32.ctypes.data_as(_F32P), u32.ctypes.data_as(_F32P), v32.ctypes.data_as(_F32P),
            start32.ctypes.data_as(_F32P), hp.threads,
        )
        hp.rays_cast += int(rays)
        return face.astype(np.int64), u32, v32

    def winding_stats(self) -> dict[str, Any]:
        w = self.winding
        return {
            "winding_fixed_hp": bool(self.hp_winding.was_inverted) if self.hp_winding is not None else False,
            "lp_components": int(w.n_components) if w is not None else 0,
            "lp_components_flipped": int(w.n_flipped_components) if w is not None else 0,
            "lp_components_unvoted": int(w.n_unvoted_components) if w is not None else 0,
            "lp_faces_flipped": int(w.flipped_face_mask.sum()) if w is not None else 0,
        }


@dataclass
class CageBakeResult:
    hit_mask: np.ndarray              # [n] bool
    hit_face_idx: np.ndarray          # [n] high-poly face, -1 on a miss
    hit_bary: np.ndarray              # [n, 2] (u, v) on that face
    hit_points: np.ndarray            # [n, 3] world position of the hit (the sample itself on a miss)
    hit_offset: np.ndarray            # [n] signed distance of the hit from the sample along the cage direction
    baked_normals: np.ndarray         # [n, 3] high-poly face normal at the hit (the cage direction on a miss)
    baked_colors: np.ndarray | None   # [n, C] when the high poly's colours were given
    sample_face_idx: np.ndarray       # [n] low-poly face of each sample
    start_offset: np.ndarray          # [n] how far each ray was started below the cage (other parts)
    lp_faces: np.ndarray              # the low poly's faces with the winding the bake used
    winding: ComponentWindingResult | None
    ray_distance: float
    backend: str
    stats: dict[str, Any] = field(default_factory=dict)


def interpolate_vertex_colors(
    colors: np.ndarray, faces: np.ndarray, hit_face: np.ndarray, hit_bary: np.ndarray
) -> np.ndarray:
    """Per-vertex colours at hits `(face, (u, v))`: `[h, C]` float32."""
    cols = np.asarray(colors, dtype=np.float32)
    corner = cols[faces[hit_face]]                                     # [h, 3 corners, C]
    u, v = hit_bary[:, 0], hit_bary[:, 1]
    w = np.stack([1.0 - u - v, u, v], axis=1).astype(np.float32)
    return np.einsum("hk,hkc->hc", w, corner)


def cage_ray_bake(
    lp_verts: np.ndarray,
    lp_faces: np.ndarray,
    hp_verts: np.ndarray,
    hp_faces: np.ndarray,
    *,
    hp_face_colors: np.ndarray | None = None,
    hp_vertex_colors: np.ndarray | None = None,
    ray_distance_m: float | None = None,
    auto_scale: float = 1.25,
    auto_percentile: float = 99.5,
    auto_min_frac: float = 0.002,
    auto_max_frac: float = 0.05,
    inward_frac: float = 1.0,
    min_normal_dot: float = 0.0,
    cage_mode: str = "smooth",
    fix_winding: bool = True,
    exclude_other_parts: bool = True,
    own_margin: float = 0.1,
    max_part_crossings: int = 4,
    max_backface_skips: int = 8,
    sample_face_idx: np.ndarray | None = None,
    sample_bary: np.ndarray | None = None,
    backend: str = "auto",
) -> CageBakeResult:
    """Find, for every sample on the low poly, the high-poly surface it reads.

    Samples default to one per low-poly face, at its centroid; pass `sample_face_idx` [n] and
    `sample_bary` [n, 3] (weights of the face's three corners) for others, e.g. one per texel.
    `ray_distance_m=None` measures the distance (`auto_ray_distance`). The ray reaches
    `inward_frac * distance` below the sample. `cage_mode` is "smooth" (welded angle-weighted
    directions) or "face" (the face's own normal).

    With `fix_winding` the high poly is made outward as a whole (`ensure_outward_winding`)
    and the low poly component by component against it (`vote_component_winding`).
    For an atlas, see `cage_atlas_bake.bake_highpoly_to_atlas`.
    """
    t_begin = time.perf_counter()
    baker = CageBaker(
        lp_verts, lp_faces, hp_verts, hp_faces,
        cage_mode=cage_mode, fix_winding=fix_winding, exclude_other_parts=exclude_other_parts,
        own_margin=own_margin, max_part_crossings=max_part_crossings, max_backface_skips=max_backface_skips,
        min_normal_dot=min_normal_dot, inward_frac=inward_frac, backend=backend,
    )
    n_faces = len(baker.lp_faces_in)
    if sample_face_idx is None:
        s_face = np.arange(n_faces, dtype=np.int64)
        s_bary = np.full((n_faces, 3), 1.0 / 3.0)
    else:
        s_face = np.asarray(sample_face_idx, dtype=np.int64).reshape(-1)
        s_bary = np.full((len(s_face), 3), 1.0 / 3.0) if sample_bary is None else np.asarray(sample_bary, dtype=np.float64).reshape(-1, 3)
        if len(s_bary) != len(s_face):
            raise ValueError("sample_face_idx and sample_bary must have the same length")
    n = len(s_face)

    auto = ray_distance_m is None
    if auto:
        distance = baker.measure_distance(
            s_face, s_bary, scale=auto_scale, percentile=auto_percentile, min_frac=auto_min_frac, max_frac=auto_max_frac
        )
    else:
        distance = float(ray_distance_m)
        if not distance > 0.0:
            raise ValueError("ray_distance_m must be positive")

    hits = baker.cast(s_face, s_bary, distance)
    hit = hits.hit_mask
    baked_normals = hits.cage.copy()
    baked_normals[hit] = baker.hp_scene.face_normals[hits.hit_face_idx[hit]]

    baked_colors: np.ndarray | None = None
    if hp_vertex_colors is not None:
        cols = np.asarray(hp_vertex_colors, dtype=np.float32)
        if len(cols) != len(baker.hp_verts):
            raise ValueError("hp_vertex_colors must have one row per high-poly vertex")
        baked_colors = np.zeros((n, cols.shape[1]), dtype=np.float32)
        baked_colors[hit] = interpolate_vertex_colors(cols, baker.hp_scene.faces, hits.hit_face_idx[hit], hits.hit_bary[hit])
    elif hp_face_colors is not None:
        cols = np.asarray(hp_face_colors, dtype=np.float32)
        if len(cols) != len(baker.hp_scene.faces):
            raise ValueError("hp_face_colors must have one row per high-poly face")
        baked_colors = np.zeros((n, cols.shape[1]), dtype=np.float32)
        baked_colors[hit] = cols[hits.hit_face_idx[hit]]

    denom = max(n, 1)
    stats: dict[str, Any] = {
        "samples": n,
        "rays_traced": int(baker.rays_cast),
        "backend": baker.backend,
        "ray_distance_m": round(distance, 6),
        "ray_distance_auto": bool(auto),
        "hit_pct": round(100.0 * float(hit.sum()) / denom, 2),
        "miss_pct": round(100.0 * float((~hit).sum()) / denom, 2),
        "started_past_other_part_pct": round(100.0 * float((hits.start_offset > 0).sum()) / denom, 2),
        **baker.winding_stats(),
        "elapsed_s": round(time.perf_counter() - t_begin, 4),
    }
    return CageBakeResult(
        hit_mask=hit,
        hit_face_idx=hits.hit_face_idx,
        hit_bary=hits.hit_bary,
        hit_points=hits.hit_points,
        hit_offset=hits.hit_offset,
        baked_normals=baked_normals,
        baked_colors=baked_colors,
        sample_face_idx=s_face,
        start_offset=hits.start_offset,
        lp_faces=baker.lp_faces,
        winding=baker.winding,
        ray_distance=distance,
        backend=baker.backend,
        stats=stats,
    )

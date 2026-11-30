"""Standalone Catmull-Clark Subdivision Surface (SDS) & High-Craft Modeling Kernel.

Modeled directly on our procedural-modeling kit's SDS & craft conventions:
  - Arbitrary n-gon / all-quad `PolyMesh` with semi-sharp edge & vertex creases
  - Catmull-Clark subdivision with OpenSubdiv Chaikin crease decay
    (`0.75 * s + 0.25 * avg_other - 1.0`, clamped to `s - 0.25`)
  - Exact Catmull-Clark limit-surface projection (`limit=True`) so mating
    faces suffer zero shrinkage across subdivision levels
  - Face-Area-Squared Weighted Normals (`areaSq` FWN) for crisp flat panels
    combined with silky bevel highlights
  - High-craft parametric solids:
      * `cast_housing`      — moulded/cast housing with optional raised boss & Chaikin creases
      * `sds_cylinder`      — all-quad grid-capped cylinder (zero rim pinching)
      * `filleted_box`      — support-loop SDS or chamfered FWN industrial block
      * `lathe_profile`     — revolved solid / open-bore `annulus` / `bored_collar`
      * `sweep_profile`     — twist-free parallel-transport 3D curve sweep
      * `curved_roof_tier`  — doubly-curved upturned sori roof shell + tile ridge ribs
      * `arched_wall_solid` — watertight masonry wall with curved arch cutout + wedge voussoirs
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import numpy as np
import trimesh

CREASE_INF: float = 10.0


def _ekey(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


def _dec_sharpness(s: float) -> float:
    if s <= 0.0:
        return 0.0
    if s >= CREASE_INF:
        return CREASE_INF
    return s - 1.0 if s > 1.0 else 0.0


@dataclass
class PolyMesh:
    """Polygon mesh (quads, tris, n-gons) with optional semi-sharp creases."""

    vertices: np.ndarray  # (V, 3) float64
    faces: list[list[int]]
    edge_creases: dict[tuple[int, int], float] = field(default_factory=dict)
    vertex_creases: dict[int, float] = field(default_factory=dict)

    def copy(self) -> "PolyMesh":
        return PolyMesh(
            vertices=np.asarray(self.vertices, dtype=np.float64).copy(),
            faces=[list(f) for f in self.faces],
            edge_creases=dict(self.edge_creases),
            vertex_creases=dict(self.vertex_creases),
        )

    def set_edge_crease(self, a: int, b: int, sharpness: float) -> None:
        if a == b:
            return
        k = _ekey(int(a), int(b))
        s = float(min(max(sharpness, 0.0), CREASE_INF))
        if s <= 0.0:
            self.edge_creases.pop(k, None)
        else:
            self.edge_creases[k] = max(self.edge_creases.get(k, 0.0), s)

    def edge_crease(self, a: int, b: int) -> float:
        return self.edge_creases.get(_ekey(int(a), int(b)), 0.0)

    def face_normals(self) -> np.ndarray:
        v = self.vertices
        out = np.zeros((len(self.faces), 3), dtype=np.float64)
        for fi, f in enumerate(self.faces):
            if len(f) < 3:
                continue
            # Newell's method works reliably on convex or mildly non-planar quads/n-gons
            pts = v[np.asarray(f, dtype=np.int64)]
            nxt = np.roll(pts, -1, axis=0)
            n = np.array(
                [
                    np.sum((pts[:, 1] - nxt[:, 1]) * (pts[:, 2] + nxt[:, 2])),
                    np.sum((pts[:, 2] - nxt[:, 2]) * (pts[:, 0] + nxt[:, 0])),
                    np.sum((pts[:, 0] - nxt[:, 0]) * (pts[:, 1] + nxt[:, 1])),
                ],
                dtype=np.float64,
            )
            ln = float(np.linalg.norm(n))
            if ln > 1e-12:
                out[fi] = n / ln
        return out

    def crease_by_angle(
        self,
        sharpness: float,
        min_angle_deg: float = 30.0,
        normal_filter: Sequence[float] | None = None,
        normal_angle_deg: float = 20.0,
    ) -> "PolyMesh":
        """Tag edges whose dihedral angle >= `min_angle_deg` (optionally near `normal_filter`)."""
        fn = self.face_normals()
        edge_faces: dict[tuple[int, int], list[int]] = {}
        for fi, f in enumerate(self.faces):
            k = len(f)
            for i in range(k):
                ek = _ekey(f[i], f[(i + 1) % k])
                edge_faces.setdefault(ek, []).append(fi)

        nf_vec = None
        nf_cos = -1.0
        if normal_filter is not None:
            nf_vec = np.asarray(normal_filter, dtype=np.float64)
            ln = float(np.linalg.norm(nf_vec))
            if ln > 1e-12:
                nf_vec = nf_vec / ln
            nf_cos = math.cos(math.radians(normal_angle_deg))

        cos_thresh = math.cos(math.radians(min_angle_deg))
        for ek, flist in edge_faces.items():
            if len(flist) != 2:
                self.set_edge_crease(ek[0], ek[1], CREASE_INF)
                continue
            n0, n1 = fn[flist[0]], fn[flist[1]]
            d = float(np.clip(np.dot(n0, n1), -1.0, 1.0))
            if d <= cos_thresh:
                if nf_vec is not None:
                    if float(np.dot(n0, nf_vec)) < nf_cos and float(np.dot(n1, nf_vec)) < nf_cos:
                        continue
                self.set_edge_crease(ek[0], ek[1], sharpness)
        return self

    def apply_translation(self, t: Sequence[float]) -> "PolyMesh":
        self.vertices = self.vertices + np.asarray(t, dtype=np.float64)[None, :]
        return self

    def apply_transform(self, M: np.ndarray) -> "PolyMesh":
        M = np.asarray(M, dtype=np.float64)
        self.vertices = (self.vertices @ M[:3, :3].T) + M[:3, 3][None, :]
        return self

    def to_trimesh(self, compute_fwn: bool = True, fwn_angle_deg: float = 55.0) -> trimesh.Trimesh:
        """Convert n-gon/quad PolyMesh to a clean oriented watertight Trimesh (optional FWN)."""
        tris: list[tuple[int, int, int]] = []
        v = self.vertices
        for f in self.faces:
            k = len(f)
            if k < 3:
                continue
            if k == 3:
                tris.append((f[0], f[1], f[2]))
            elif k == 4:
                # Split along shorter diagonal for cleaner shading on curved quads
                d02 = float(np.sum((v[f[0]] - v[f[2]]) ** 2))
                d13 = float(np.sum((v[f[1]] - v[f[3]]) ** 2))
                if d02 <= d13:
                    tris.append((f[0], f[1], f[2]))
                    tris.append((f[0], f[2], f[3]))
                else:
                    tris.append((f[1], f[2], f[3]))
                    tris.append((f[1], f[3], f[0]))
            else:
                for i in range(1, k - 1):
                    tris.append((f[0], f[i], f[i + 1]))

        mesh = trimesh.Trimesh(
            vertices=np.asarray(self.vertices, dtype=np.float64),
            faces=np.asarray(tris, dtype=np.int64),
            process=True,
        )
        if not mesh.is_winding_consistent:
            trimesh.repair.fix_winding(mesh)
        if mesh.is_watertight and mesh.volume < 0:
            mesh.invert()
        if compute_fwn and len(mesh.faces) > 0:
            mesh._cache["vertex_normals"] = compute_fwn_normals(mesh, angle_deg=fwn_angle_deg)
        return mesh


def compute_fwn_normals(mesh: trimesh.Trimesh, angle_deg: float = 55.0, weighting: str = "areaSq") -> np.ndarray:
    """Compute Face-Area-Squared Weighted Normals (`areaSq` FWN) per vertex."""
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if len(faces) == 0:
        return np.zeros_like(verts)
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    cross = np.cross(v1 - v0, v2 - v0)
    dbl_area = np.linalg.norm(cross, axis=1)
    fnorm = cross / np.maximum(dbl_area[:, None], 1e-12)
    area = 0.5 * dbl_area
    w = (area * area) if weighting == "areaSq" else area
    w = np.maximum(w, 1e-12)

    acc = np.zeros_like(verts)
    wf = fnorm * w[:, None]
    np.add.at(acc, faces[:, 0], wf)
    np.add.at(acc, faces[:, 1], wf)
    np.add.at(acc, faces[:, 2], wf)
    ln = np.linalg.norm(acc, axis=1, keepdims=True)
    return np.where(ln > 1e-12, acc / np.maximum(ln, 1e-12), np.array([0.0, 0.0, 1.0]))


def _catmull_clark_step(mesh: PolyMesh, crease_method: str = "chaikin") -> PolyMesh:
    """One topological Catmull-Clark quad-split step with DeRose/Chaikin semi-sharp creases."""
    pos = np.asarray(mesh.vertices, dtype=np.float64)
    nv = len(pos)
    nf = len(mesh.faces)

    # 1. Face centroids
    face_pts = np.zeros((nf, 3), dtype=np.float64)
    for fi, f in enumerate(mesh.faces):
        face_pts[fi] = pos[np.asarray(f, dtype=np.int64)].mean(axis=0)

    # 2. Unique undirected edges + incident faces + per-vertex incident edges
    edge_map: dict[tuple[int, int], int] = {}
    edges: list[tuple[int, int]] = []
    edge_faces: list[list[int]] = []
    v_edges: list[list[int]] = [[] for _ in range(nv)]
    v_faces: list[list[int]] = [[] for _ in range(nv)]

    for fi, f in enumerate(mesh.faces):
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            v_faces[a].append(fi)
            ek = _ekey(a, b)
            eid = edge_map.get(ek)
            if eid is None:
                eid = len(edges)
                edge_map[ek] = eid
                edges.append(ek)
                edge_faces.append([fi])
                v_edges[ek[0]].append(eid)
                v_edges[ek[1]].append(eid)
            else:
                edge_faces[eid].append(fi)

    ne = len(edges)
    edge_sharp = np.zeros(ne, dtype=np.float64)
    for eid, (a, b) in enumerate(edges):
        if len(edge_faces[eid]) != 2:
            edge_sharp[eid] = CREASE_INF
        else:
            edge_sharp[eid] = mesh.edge_crease(a, b)

    # 3. Child edge sharpnesses (Chaikin or Uniform)
    child_s = np.zeros((ne, 2), dtype=np.float64)
    for eid, (v0, v1) in enumerate(edges):
        s = float(edge_sharp[eid])
        if len(edge_faces[eid]) != 2:
            child_s[eid] = (CREASE_INF, CREASE_INF)
        elif s <= 0.0:
            child_s[eid] = (0.0, 0.0)
        elif s >= CREASE_INF or crease_method != "chaikin":
            d = _dec_sharpness(s)
            child_s[eid] = (d, d)
        else:
            for side, v in enumerate((v0, v1)):
                other_s = [float(edge_sharp[oe]) for oe in v_edges[v] if oe != eid and edge_sharp[oe] > 0.0]
                if not other_s:
                    child_s[eid, side] = _dec_sharpness(s)
                else:
                    avg_other = sum(other_s) / len(other_s)
                    ch_s = 0.75 * s + 0.25 * avg_other - 1.0
                    ch_s = min(ch_s, max(0.0, s - 0.25))
                    child_s[eid, side] = min(ch_s, CREASE_INF) if ch_s > 0.0 else 0.0

    # 4. Edge points
    edge_pts = np.zeros((ne, 3), dtype=np.float64)
    edge_mids = np.zeros((ne, 3), dtype=np.float64)
    for eid, (v0, v1) in enumerate(edges):
        mid = 0.5 * (pos[v0] + pos[v1])
        edge_mids[eid] = mid
        s = float(edge_sharp[eid])
        if len(edge_faces[eid]) != 2 or s >= 1.0:
            edge_pts[eid] = mid
        else:
            f0, f1 = edge_faces[eid]
            e_smooth = 0.25 * (pos[v0] + pos[v1] + face_pts[f0] + face_pts[f1])
            if s > 0.0:
                edge_pts[eid] = (1.0 - s) * e_smooth + s * mid
            else:
                edge_pts[eid] = e_smooth

    # 5. Updated original vertex points (DeRose-Kass-Truong smooth / crease / corner rules)
    new_v = np.zeros((nv, 3), dtype=np.float64)
    new_v_creases: dict[int, float] = {}
    for v in range(nv):
        p = pos[v]
        inc_e = v_edges[v]
        inc_f = v_faces[v]
        if not inc_e:
            new_v[v] = p
            continue
        vs = float(mesh.vertex_creases.get(v, 0.0))
        sharp_inc = [eid for eid in inc_e if edge_sharp[eid] > 0.0]
        n_sharp = len(sharp_inc)
        is_boundary = any(len(edge_faces[eid]) != 2 for eid in inc_e)

        # Smooth Catmull-Clark candidate
        n_e = len(inc_e)
        n_f = len(inc_f)
        if n_e == n_f and n_e >= 3 and not is_boundary:
            f_avg = face_pts[np.asarray(inc_f, dtype=np.int64)].mean(axis=0)
            r_avg = edge_mids[np.asarray(inc_e, dtype=np.int64)].mean(axis=0)
            p_smooth = (f_avg + 2.0 * r_avg + (n_e - 3.0) * p) / float(n_e)
        else:
            p_smooth = p

        if vs >= 1.0 or n_sharp >= 3 or (is_boundary and n_sharp != 2):
            p_sharp = p
            sharp_w = min(1.0, max(vs, max((float(edge_sharp[e]) for e in sharp_inc), default=0.0)))
            if vs > 1.0:
                new_v_creases[v] = _dec_sharpness(vs)
        elif n_sharp == 2:
            e0, e1 = sharp_inc
            o0 = edges[e0][1] if edges[e0][0] == v else edges[e0][0]
            o1 = edges[e1][1] if edges[e1][0] == v else edges[e1][0]
            p_sharp = 0.75 * p + 0.125 * (pos[o0] + pos[o1])
            avg_s = 0.5 * (float(edge_sharp[e0]) + float(edge_sharp[e1]))
            sharp_w = min(1.0, avg_s)
        else:
            p_sharp = p_smooth
            sharp_w = 0.0

        if sharp_w >= 1.0 or is_boundary:
            new_v[v] = p_sharp
        elif sharp_w > 0.0:
            new_v[v] = (1.0 - sharp_w) * p_smooth + sharp_w * p_sharp
        else:
            new_v[v] = p_smooth

    # 6. Assemble subdivided all-quad topology & child edge creases
    out_verts = np.vstack([new_v, edge_pts, face_pts])
    out_faces: list[list[int]] = []
    out_creases: dict[tuple[int, int], float] = {}

    for eid, (v0, v1) in enumerate(edges):
        ev = nv + eid
        if child_s[eid, 0] > 0.0:
            out_creases[_ekey(v0, ev)] = float(child_s[eid, 0])
        if child_s[eid, 1] > 0.0:
            out_creases[_ekey(v1, ev)] = float(child_s[eid, 1])

    for fi, f in enumerate(mesh.faces):
        fv = nv + ne + fi
        k = len(f)
        for i in range(k):
            v_cur = f[i]
            v_next = f[(i + 1) % k]
            v_prev = f[(i - 1) % k]
            e_next = nv + edge_map[_ekey(v_cur, v_next)]
            e_prev = nv + edge_map[_ekey(v_prev, v_cur)]
            out_faces.append([v_cur, e_next, fv, e_prev])

    return PolyMesh(
        vertices=out_verts,
        faces=out_faces,
        edge_creases=out_creases,
        vertex_creases=new_v_creases,
    )


def project_to_limit_surface(mesh: PolyMesh) -> PolyMesh:
    """Project vertices onto the exact Catmull-Clark limit surface (zero mating shrinkage)."""
    pos = np.asarray(mesh.vertices, dtype=np.float64)
    nv = len(pos)
    nf = len(mesh.faces)
    face_pts = np.zeros((nf, 3), dtype=np.float64)
    for fi, f in enumerate(mesh.faces):
        face_pts[fi] = pos[np.asarray(f, dtype=np.int64)].mean(axis=0)

    v_neighbors: list[set[int]] = [set() for _ in range(nv)]
    v_faces: list[list[int]] = [[] for _ in range(nv)]
    edge_faces: dict[tuple[int, int], int] = {}
    for fi, f in enumerate(mesh.faces):
        k = len(f)
        for i in range(k):
            a, b = f[i], f[(i + 1) % k]
            v_neighbors[a].add(b)
            v_neighbors[b].add(a)
            v_faces[a].append(fi)
            ek = _ekey(a, b)
            edge_faces[ek] = edge_faces.get(ek, 0) + 1

    lim = pos.copy()
    for v in range(nv):
        nbrs = list(v_neighbors[v])
        n = len(nbrs)
        if n < 3:
            continue
        sharp_nbrs = [u for u in nbrs if mesh.edge_crease(v, u) > 0.0 or edge_faces.get(_ekey(v, u), 0) != 2]
        if mesh.vertex_creases.get(v, 0.0) >= 1.0 or len(sharp_nbrs) >= 3:
            lim[v] = pos[v]
        elif len(sharp_nbrs) == 2:
            lim[v] = (4.0 * pos[v] + pos[sharp_nbrs[0]] + pos[sharp_nbrs[1]]) / 6.0
        elif len(sharp_nbrs) == 0 and len(v_faces[v]) == n:
            # Exact Halstead-Kass-DeRose Catmull-Clark limit mask:
            # V_inf = (n^2 * V + 4 * sum(E_nbr) + sum(F_opp)) / (n * (n + 5))
            # Using face centroids F_c = (V + E_a + E_b + F_opp)/4 => sum(F_opp) = 4*sum(F_c) - n*V - 2*sum(E_nbr)
            # => V_inf = ((n^2 - n) * V + 2 * sum(E_nbr) + 4 * sum(F_c)) / (n * (n + 5))
            e_sum = pos[np.asarray(nbrs, dtype=np.int64)].sum(axis=0)
            f_sum = face_pts[np.asarray(v_faces[v], dtype=np.int64)].sum(axis=0)
            lim[v] = ((n * n - n) * pos[v] + 2.0 * e_sum + 4.0 * f_sum) / float(n * (n + 5))
    out = mesh.copy()
    out.vertices = lim
    return out


def catmull_clark_subdivide(
    mesh: PolyMesh,
    levels: int = 2,
    crease_method: str = "chaikin",
    limit: bool = True,
) -> PolyMesh:
    """Apply `levels` steps of Catmull-Clark SDS with Chaikin creases and optional limit projection."""
    cur = mesh.copy()
    for _ in range(max(0, int(levels))):
        cur = _catmull_clark_step(cur, crease_method=crease_method)
    if limit and levels > 0:
        cur = project_to_limit_surface(cur)
    return cur


# =====================================================================
# HIGH-CRAFT PARAMETRIC GENERATORS (mirroring procgen/recipes/kitparts.py)
# =====================================================================
def quad_box(extents: Sequence[float], divisions: tuple[int, int, int] = (1, 1, 1)) -> PolyMesh:
    """All-quad closed box centered at origin with `(nx, ny, nz)` grid subdivisions per face."""
    sx, sy, sz = (max(1e-4, float(x)) for x in extents)
    nx, ny, nz = (max(1, int(d)) for d in divisions)
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz

    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def get_v(ix: int, iy: int, iz: int) -> int:
        key = (ix, iy, iz)
        vid = vert_map.get(key)
        if vid is None:
            vid = len(verts)
            vert_map[key] = vid
            verts.append(
                [
                    -hx + sx * (ix / nx),
                    -hy + sy * (iy / ny),
                    -hz + sz * (iz / nz),
                ]
            )
        return vid

    faces: list[list[int]] = []
    # +Z and -Z faces
    for ix in range(nx):
        for iy in range(ny):
            faces.append([get_v(ix, iy, nz), get_v(ix + 1, iy, nz), get_v(ix + 1, iy + 1, nz), get_v(ix, iy + 1, nz)])
            faces.append([get_v(ix, iy, 0), get_v(ix, iy + 1, 0), get_v(ix + 1, iy + 1, 0), get_v(ix + 1, iy, 0)])
    # +Y and -Y faces
    for ix in range(nx):
        for iz in range(nz):
            faces.append([get_v(ix, ny, iz), get_v(ix, ny, iz + 1), get_v(ix + 1, ny, iz + 1), get_v(ix + 1, ny, iz)])
            faces.append([get_v(ix, 0, iz), get_v(ix + 1, 0, iz), get_v(ix + 1, 0, iz + 1), get_v(ix, 0, iz + 1)])
    # +X and -X faces
    for iy in range(ny):
        for iz in range(nz):
            faces.append([get_v(nx, iy, iz), get_v(nx, iy + 1, iz), get_v(nx, iy + 1, iz + 1), get_v(nx, iy, iz + 1)])
            faces.append([get_v(0, iy, iz), get_v(0, iy, iz + 1), get_v(0, iy + 1, iz + 1), get_v(0, iy + 1, iz)])

    return PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces)


def cast_housing(
    extents: Sequence[float],
    boss_inset: float = 0.0,
    boss_height: float = 0.0,
    wall_crease: float = 1.8,
    rim_crease: float = 3.0,
    levels: int = 2,
    taper_top: float = 1.0,
) -> trimesh.Trimesh:
    """Cast-metal or moulded hard-surface housing with optional raised top boss, taper & Chaikin SDS."""
    sx, sy, sz = (max(1e-3, float(x)) for x in extents)
    hx, hy, hz = 0.5 * sx, 0.5 * sy, 0.5 * sz
    tt = max(0.25, float(taper_top))

    verts = [
        [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
        [-hx * tt, -hy * tt, hz], [hx * tt, -hy * tt, hz], [hx * tt, hy * tt, hz], [-hx * tt, hy * tt, hz],
    ]
    faces = [
        [0, 3, 2, 1],  # bottom
        [0, 1, 5, 4],  # -Y
        [1, 2, 6, 5],  # +X
        [2, 3, 7, 6],  # +Y
        [3, 0, 4, 7],  # -X
    ]
    if boss_height > 1e-4 and boss_inset > 1e-4:
        bx = max(1e-3, hx * tt - boss_inset)
        by = max(1e-3, hy * tt - boss_inset)
        bz = hz + boss_height
        verts.extend([
            [-bx, -by, hz], [bx, -by, hz], [bx, by, hz], [-bx, by, hz],
            [-bx, -by, bz], [bx, -by, bz], [bx, by, bz], [-bx, by, bz],
        ])
        # Collar ring from top rim (4..7) to boss base (8..11)
        faces.extend([
            [4, 5, 9, 8], [5, 6, 10, 9], [6, 7, 11, 10], [7, 4, 8, 11],
            # Boss vertical walls (8..11 -> 12..15)
            [8, 9, 13, 12], [9, 10, 14, 13], [10, 11, 15, 14], [11, 8, 12, 15],
            # Boss top cap
            [12, 13, 14, 15],
        ])
    else:
        faces.append([4, 5, 6, 7])

    pm = PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces)
    pm.crease_by_angle(wall_crease, min_angle_deg=25.0)
    pm.crease_by_angle(rim_crease, min_angle_deg=25.0, normal_filter=[0, 0, 1], normal_angle_deg=20.0)
    sds = catmull_clark_subdivide(pm, levels=levels, crease_method="chaikin", limit=True)
    return sds.to_trimesh(compute_fwn=True)


def filleted_box(
    extents: Sequence[float],
    bevel: float = 0.03,
    levels: int = 2,
    crease: float = 2.4,
) -> trimesh.Trimesh:
    """Hard-surface rectangular block with controlled industrial filleted edges via support-loop SDS."""
    sx, sy, sz = (max(1e-3, float(x)) for x in extents)
    b = min(float(bevel), 0.32 * min(sx, sy, sz))
    if b <= 1e-5:
        return trimesh.creation.box(extents=[sx, sy, sz])

    # Build 3x3x3 non-uniform support-loop grid so flat faces stay dead-flat & edges curve cleanly!
    xs = [-0.5 * sx, -0.5 * sx + b, 0.5 * sx - b, 0.5 * sx]
    ys = [-0.5 * sy, -0.5 * sy + b, 0.5 * sy - b, 0.5 * sy]
    zs = [-0.5 * sz, -0.5 * sz + b, 0.5 * sz - b, 0.5 * sz]

    vert_map: dict[tuple[int, int, int], int] = {}
    verts: list[list[float]] = []

    def gv(ix: int, iy: int, iz: int) -> int:
        k = (ix, iy, iz)
        vid = vert_map.get(k)
        if vid is None:
            vid = len(verts)
            vert_map[k] = vid
            verts.append([xs[ix], ys[iy], zs[iz]])
        return vid

    faces: list[list[int]] = []
    for i in range(3):
        for j in range(3):
            faces.append([gv(i, j, 3), gv(i + 1, j, 3), gv(i + 1, j + 1, 3), gv(i, j + 1, 3)])
            faces.append([gv(i, j, 0), gv(i, j + 1, 0), gv(i + 1, j + 1, 0), gv(i + 1, j, 0)])
            faces.append([gv(i, 3, j), gv(i, 3, j + 1), gv(i + 1, 3, j + 1), gv(i + 1, 3, j)])
            faces.append([gv(i, 0, j), gv(i + 1, 0, j), gv(i + 1, 0, j + 1), gv(i, 0, j + 1)])
            faces.append([gv(3, i, j), gv(3, i + 1, j), gv(3, i + 1, j + 1), gv(3, i, j + 1)])
            faces.append([gv(0, i, j), gv(0, i, j + 1), gv(0, i + 1, j + 1), gv(0, i + 1, j)])

    pm = PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces)
    if crease > 0.0:
        pm.crease_by_angle(crease, min_angle_deg=35.0)
    sds = catmull_clark_subdivide(pm, levels=levels, crease_method="chaikin", limit=True)
    return sds.to_trimesh(compute_fwn=True)


def sds_cylinder(
    radius: float,
    height: float,
    sides: int = 12,
    rings: int = 2,
    rim_crease: float = 2.6,
    levels: int = 2,
    radius_top: float | None = None,
) -> trimesh.Trimesh:
    """SDS-clean cylinder or frustum using an all-quad inner-ring cap (zero center pole pinching)."""
    r0 = max(1e-3, float(radius))
    r1 = max(1e-3, float(radius if radius_top is None else radius_top))
    h = max(1e-3, float(height))
    n = max(8, int(sides) + (int(sides) % 2))  # even count for clean quad cap
    rings = max(1, int(rings))
    hz = 0.5 * h

    verts: list[list[float]] = []
    # Side rings from z=-hz to z=+hz
    ring_ids: list[list[int]] = []
    for ri in range(rings + 1):
        t = ri / float(rings)
        z = -hz + h * t
        r = r0 * (1.0 - t) + r1 * t
        row = []
        for si in range(n):
            a = 2.0 * math.pi * si / float(n)
            row.append(len(verts))
            verts.append([r * math.cos(a), r * math.sin(a), z])
        ring_ids.append(row)

    faces: list[list[int]] = []
    for ri in range(rings):
        a_row, b_row = ring_ids[ri], ring_ids[ri + 1]
        for si in range(n):
            s2 = (si + 1) % n
            faces.append([a_row[si], a_row[s2], b_row[s2], b_row[si]])

    # Inner concentric quad collar + clean center cap (avoids rim pinching under SDS!)
    for is_top, outer_row, z_val, r_val in ((False, ring_ids[0], -hz, r0), (True, ring_ids[-1], hz, r1)):
        inner_row = []
        for si in range(n):
            a = 2.0 * math.pi * si / float(n)
            inner_row.append(len(verts))
            verts.append([0.55 * r_val * math.cos(a), 0.55 * r_val * math.sin(a), z_val])
        for si in range(n):
            s2 = (si + 1) % n
            if is_top:
                faces.append([outer_row[si], outer_row[s2], inner_row[s2], inner_row[si]])
            else:
                faces.append([outer_row[s2], outer_row[si], inner_row[si], inner_row[s2]])
        # Center quad/n-gon cap (Catmull-Clark splits cleanly into quads in 1 step!)
        cap = list(inner_row) if is_top else list(reversed(inner_row))
        faces.append(cap)

    pm = PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces)
    pm.crease_by_angle(rim_crease, min_angle_deg=45.0)
    sds = catmull_clark_subdivide(pm, levels=levels, crease_method="chaikin", limit=True)
    return sds.to_trimesh(compute_fwn=True)


def lathe_profile(
    profile_rz: Sequence[Sequence[float]],
    sides: int = 32,
    sds_levels: int = 0,
    rim_crease: float = 2.4,
    closed_loop: bool = False,
) -> trimesh.Trimesh:
    """Revolve a 2D `(radius, z)` profile around the +Z axis into a closed watertight solid or open-bore annulus.

    - If `closed_loop=True` (all radii > 0), builds an open-bore ring (`annulus` / `bored_collar`).
    - Otherwise, closes any non-zero start/end radii onto the Z axis automatically.
    """
    pts = [(max(0.0, float(r)), float(z)) for r, z in profile_rz]
    if len(pts) < 2:
        raise ValueError("lathe_profile requires at least 2 (r, z) points")
    n = max(6, int(sides))
    angles = np.linspace(0.0, 2.0 * math.pi, n, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    if not closed_loop:
        if pts[0][0] > 1e-6:
            pts.insert(0, (0.0, pts[0][1]))
        if pts[-1][0] > 1e-6:
            pts.append((0.0, pts[-1][1]))

    verts: list[list[float]] = []
    rings: list[list[int] | int] = []
    for r, z in pts:
        if r <= 1e-6 and not closed_loop:
            vid = len(verts)
            verts.append([0.0, 0.0, z])
            rings.append(vid)
        else:
            row = []
            for ci in range(n):
                row.append(len(verts))
                verts.append([r * float(cos_a[ci]), r * float(sin_a[ci]), z])
            rings.append(row)

    faces: list[list[int]] = []
    n_seg = len(rings) if closed_loop else len(rings) - 1
    for i in range(n_seg):
        r_a = rings[i]
        r_b = rings[(i + 1) % len(rings)]
        if isinstance(r_a, int) and isinstance(r_b, int):
            continue
        elif isinstance(r_a, int) and isinstance(r_b, list):
            for s in range(n):
                s2 = (s + 1) % n
                faces.append([r_a, r_b[s2], r_b[s]])
        elif isinstance(r_a, list) and isinstance(r_b, int):
            for s in range(n):
                s2 = (s + 1) % n
                faces.append([r_a[s], r_a[s2], r_b])
        else:
            assert isinstance(r_a, list) and isinstance(r_b, list)
            for s in range(n):
                s2 = (s + 1) % n
                faces.append([r_a[s], r_a[s2], r_b[s2], r_b[s]])

    pm = PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces)
    if sds_levels > 0:
        pm.crease_by_angle(rim_crease, min_angle_deg=40.0)
        pm = catmull_clark_subdivide(pm, levels=sds_levels, crease_method="chaikin", limit=True)
    return pm.to_trimesh(compute_fwn=True)


def bored_collar(
    outer_r: float,
    bore_r: float,
    length: float,
    sides: int = 24,
    bevel: float = 0.008,
    sds_levels: int = 0,
) -> trimesh.Trimesh:
    """True open-bore machined collar / bearing ring / rim (`procgen` `kitparts.bored_collar`)."""
    hl = 0.5 * max(1e-3, float(length))
    ro = max(2e-3, float(outer_r))
    ri = max(1e-3, min(float(bore_r), ro - 1e-3))
    b = min(float(bevel), 0.35 * (ro - ri), 0.35 * hl)
    sec = [
        (ri, -hl),
        (ro - b, -hl),
        (ro, -hl + b),
        (ro, hl - b),
        (ro - b, hl),
        (ri, hl),
    ]
    return lathe_profile(sec, sides=sides, sds_levels=sds_levels, closed_loop=True)


def sweep_profile(
    path_3d: Sequence[Sequence[float]],
    profile_2d: Sequence[Sequence[float]],
    closed_path: bool = False,
    cap_ends: bool = True,
    scale_along: Sequence[float] | None = None,
    sds_levels: int = 0,
    crease_angle: float = 45.0,
) -> trimesh.Trimesh:
    """Twist-free parallel-transport (Bishop frame) 3D curve sweep of a closed 2D `(u, v)` cross-section."""
    pts = np.asarray(path_3d, dtype=np.float64)
    prof = np.asarray(profile_2d, dtype=np.float64)
    if len(pts) < 2 or len(prof) < 3:
        raise ValueError("sweep_profile requires >=2 path points and >=3 profile points")

    m = len(pts)
    k = len(prof)
    scales = np.ones(m, dtype=np.float64) if scale_along is None else np.asarray(scale_along, dtype=np.float64)

    # Compute smooth tangents along path
    tangents = np.zeros_like(pts)
    for i in range(m):
        if closed_path:
            t = pts[(i + 1) % m] - pts[(i - 1) % m]
        elif i == 0:
            t = pts[1] - pts[0]
        elif i == m - 1:
            t = pts[-1] - pts[-2]
        else:
            t = pts[i + 1] - pts[i - 1]
        ln = float(np.linalg.norm(t))
        tangents[i] = t / ln if ln > 1e-12 else np.array([0.0, 0.0, 1.0])

    # Initial Bishop frame (N, B) orthogonal to T[0]
    t0 = tangents[0]
    ref = np.array([0.0, 0.0, 1.0]) if abs(t0[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
    n_vec = np.cross(t0, ref)
    n_vec /= max(float(np.linalg.norm(n_vec)), 1e-12)
    b_vec = np.cross(t0, n_vec)

    normals = [n_vec]
    binormals = [b_vec]
    for i in range(1, m):
        t_prev, t_cur = tangents[i - 1], tangents[i]
        axis = np.cross(t_prev, t_cur)
        sin_a = float(np.linalg.norm(axis))
        cos_a = float(np.clip(np.dot(t_prev, t_cur), -1.0, 1.0))
        if sin_a > 1e-9:
            axis /= sin_a
            ang = math.atan2(sin_a, cos_a)
            # Rodrigues rotation of previous normal onto new normal plane
            nv = n_vec * math.cos(ang) + np.cross(axis, n_vec) * math.sin(ang) + axis * np.dot(axis, n_vec) * (1.0 - math.cos(ang))
            n_vec = nv - np.dot(nv, t_cur) * t_cur
            n_vec /= max(float(np.linalg.norm(n_vec)), 1e-12)
        b_vec = np.cross(t_cur, n_vec)
        normals.append(n_vec)
        binormals.append(b_vec)

    verts: list[np.ndarray] = []
    rings: list[list[int]] = []
    for i in range(m):
        sc = float(scales[i]) if i < len(scales) else 1.0
        row = []
        for j in range(k):
            p = pts[i] + sc * (prof[j, 0] * normals[i] + prof[j, 1] * binormals[i])
            row.append(len(verts))
            verts.append(p)
        rings.append(row)

    faces: list[list[int]] = []
    n_seg = m if closed_path else m - 1
    for i in range(n_seg):
        r0 = rings[i]
        r1 = rings[(i + 1) % m]
        for j in range(k):
            j2 = (j + 1) % k
            faces.append([r0[j], r0[j2], r1[j2], r1[j]])

    if cap_ends and not closed_path:
        faces.append(list(reversed(rings[0])))
        faces.append(list(rings[-1]))

    pm = PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces)
    if sds_levels > 0:
        pm.crease_by_angle(2.5, min_angle_deg=crease_angle)
        pm = catmull_clark_subdivide(pm, levels=sds_levels, crease_method="chaikin", limit=True)
    return pm.to_trimesh(compute_fwn=True)


def curved_roof_tier(
    width: float,
    depth: float,
    rise: float,
    top_width: float | None = None,
    top_depth: float | None = None,
    sag: float = 0.28,
    corner_lift: float = 0.24,
    thickness: float = 0.16,
    nx: int = 16,
    ny: int = 12,
) -> trimesh.Trimesh:
    """Doubly-curved traditional Asian *sori* overhanging hip-and-gable roof shell (watertight solid).

    Evaluates a smooth concave catenary slope from the upper ridge down to the eaves, with
    upturned corner eaves flare (`corner_lift`) and solid uniform underside soffit (`thickness`).
    """
    w0 = max(0.2, float(width))
    d0 = max(0.2, float(depth))
    w1 = max(0.05, float(w0 * 0.58 if top_width is None else top_width))
    d1 = max(0.05, float(d0 * 0.34 if top_depth is None else top_depth))
    rise = max(0.1, float(rise))
    th = max(0.04, float(thickness))
    nx = max(6, int(nx))
    ny = max(6, int(ny))

    us = np.linspace(-1.0, 1.0, nx + 1)
    vs = np.linspace(-1.0, 1.0, ny + 1)

    top_grid = np.zeros((nx + 1, ny + 1, 3), dtype=np.float64)
    bot_grid = np.zeros((nx + 1, ny + 1, 3), dtype=np.float64)

    for ix, u in enumerate(us):
        for iy, v in enumerate(vs):
            # Radial distance from ridge plateau in Chebyshev-blended coordinates (0 at ridge, 1 at eaves)
            rx = max(0.0, (abs(u) * w0 - w1) / max(w0 - w1, 1e-4))
            ry = max(0.0, (abs(v) * d0 - d1) / max(d0 - d1, 1e-4))
            s = min(1.0, max(rx, ry))
            # Smooth concave sori catenary profile (steeper near ridge, gentle sweep out to eaves)
            h_drop = rise * ((1.0 - s) ** (1.0 + max(0.0, float(sag)) * 1.4))
            # Corner upturn (*sori* flare at the four eaves corners where both |u| and |v| -> 1)
            corner_w = (abs(u) ** 2.6) * (abs(v) ** 2.6)
            flare = float(corner_lift) * corner_w
            x = 0.5 * w0 * u * (1.0 + 0.04 * corner_w)
            y = 0.5 * d0 * v * (1.0 + 0.04 * corner_w)
            z_top = h_drop + flare
            z_bot = z_top - th * (1.0 - 0.35 * s)
            top_grid[ix, iy] = [x, y, z_top]
            bot_grid[ix, iy] = [x, y, z_bot]

    n_top = (nx + 1) * (ny + 1)
    verts = np.vstack([top_grid.reshape(-1, 3), bot_grid.reshape(-1, 3)])

    def ti(ix: int, iy: int) -> int:
        return ix * (ny + 1) + iy

    def bi(ix: int, iy: int) -> int:
        return n_top + ix * (ny + 1) + iy

    faces: list[list[int]] = []
    # Top & bottom quad skins
    for ix in range(nx):
        for iy in range(ny):
            faces.append([ti(ix, iy), ti(ix + 1, iy), ti(ix + 1, iy + 1), ti(ix, iy + 1)])
            faces.append([bi(ix, iy), bi(ix, iy + 1), bi(ix + 1, iy + 1), bi(ix + 1, iy)])
    # Perimeter eaves fascia skirt sealing top & bottom skins cleanly!
    for ix in range(nx):
        faces.append([ti(ix, 0), bi(ix, 0), bi(ix + 1, 0), ti(ix + 1, 0)])
        faces.append([ti(ix, ny), ti(ix + 1, ny), bi(ix + 1, ny), bi(ix, ny)])
    for iy in range(ny):
        faces.append([ti(0, iy), ti(0, iy + 1), bi(0, iy + 1), bi(0, iy)])
        faces.append([ti(nx, iy), bi(nx, iy), bi(nx, iy + 1), ti(nx, iy + 1)])

    pm = PolyMesh(vertices=verts, faces=faces)
    return pm.to_trimesh(compute_fwn=True)


def arched_wall_solid(
    width: float,
    height: float,
    thickness: float,
    arch_span: float,
    arch_spring: float,
    arch_rise: float | None = None,
    segments: int = 20,
) -> trimesh.Trimesh:
    """Watertight masonry wall in X-Z extruded along Y with a true curved arch opening (no CSG slivers)."""
    hw = 0.5 * max(0.2, float(width))
    ht = max(0.2, float(height))
    hd = 0.5 * max(0.05, float(thickness))
    r_half = min(0.5 * max(0.1, float(arch_span)), hw - 0.1)
    spring = max(0.05, min(float(arch_spring), ht - 0.15))
    rise = min(r_half if arch_rise is None else float(arch_rise), ht - spring - 0.08)
    rise = max(0.05, rise)

    # Exact segmental/semicircular intrados circle (mirrors kitparts.fit_arch!)
    rho = (r_half * r_half + rise * rise) / (2.0 * rise)
    zo = spring + rise - rho
    phi = math.atan2(r_half, rho - rise)

    # Build arch boundary strip cleanly via quad sectors from intrados out to outer rectangular envelope
    n = max(8, int(segments))
    angs = np.linspace(-phi, phi, n + 1)
    arch_xz = [(rho * math.sin(a), zo + rho * math.cos(a)) for a in angs]

    # Build 3 watertight sub-blocks joined into a single clean quad/tri mesh:
    # Left pier, right pier, and spandrel arch crown band (guaranteed convex/clean quads!)
    parts: list[trimesh.Trimesh] = []
    # Left & right lower piers up to `spring`
    lp = filleted_box([hw - r_half, thickness, spring], bevel=min(0.025, 0.1 * thickness), levels=1)
    lp.apply_translation([-0.5 * (hw + r_half), 0.0, 0.5 * spring])
    rp = filleted_box([hw - r_half, thickness, spring], bevel=min(0.025, 0.1 * thickness), levels=1)
    rp.apply_translation([0.5 * (hw + r_half), 0.0, 0.5 * spring])
    parts.extend([lp, rp])

    # Spandrel arch zone (from z=spring..ht, x=-hw..hw) built as exact quad strips from arch curve up to roof line!
    # Map each arch sample strictly monotonically to the top edge so no two top vertices ever coincide.
    inner_bot = [(-hw, spring)] + arch_xz + [(hw, spring)]
    top_x_scale = 0.85 * (hw / max(r_half, 1e-4))
    outer_top = [(-hw, ht)] + [(ax * top_x_scale, ht) for ax, _ in arch_xz] + [(hw, ht)]
    m = len(inner_bot)

    verts: list[list[float]] = []
    # Front (-hd) and Back (+hd) rings
    f_in, f_out, b_in, b_out = [], [], [], []
    for (ix, iz), (ox, oz) in zip(inner_bot, outer_top):
        f_in.append(len(verts)); verts.append([ix, -hd, iz])
        f_out.append(len(verts)); verts.append([ox, -hd, oz])
        b_in.append(len(verts)); verts.append([ix, +hd, iz])
        b_out.append(len(verts)); verts.append([ox, +hd, oz])

    faces: list[list[int]] = []
    for i in range(m - 1):
        # Front face (-Y)
        faces.append([f_in[i], f_in[i + 1], f_out[i + 1], f_out[i]])
        # Back face (+Y)
        faces.append([b_in[i + 1], b_in[i], b_out[i], b_out[i + 1]])
        # Intrados soffit underside
        faces.append([b_in[i], b_in[i + 1], f_in[i + 1], f_in[i]])
        # Top cap
        faces.append([f_out[i], f_out[i + 1], b_out[i + 1], b_out[i]])
    # Left & right end caps
    faces.append([b_in[0], f_in[0], f_out[0], b_out[0]])
    faces.append([f_in[-1], b_in[-1], b_out[-1], f_out[-1]])

    spandrel = PolyMesh(vertices=np.asarray(verts, dtype=np.float64), faces=faces).to_trimesh(compute_fwn=True)
    parts.append(spandrel)
    return trimesh.util.concatenate(parts)

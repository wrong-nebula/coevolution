"""Universal pure-Python 3D sculpting backend (`manifold3d` + `trimesh`) with optional plugin hooks.

Breaks Co-Evolution's hard coupling to the external C++ `pgm` recipe binary so
any arbitrary `.glb`/`.obj`/`.ply` mesh (architecture, mechanical props,
concave interiors, organic rock, vehicles) can be sculpted autonomously on any
machine using watertight manifold CSG operations, TSDF isosurface grafting,
recessed cutouts, and normal-guided surface relief.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

try:
    import manifold3d as m3d
    HAS_MANIFOLD = True
except Exception:
    m3d = None  # type: ignore[assignment]
    HAS_MANIFOLD = False


def _to_trimesh(obj: trimesh.Trimesh | trimesh.Scene | Path | str) -> trimesh.Trimesh:
    if isinstance(obj, (str, Path)):
        loaded = trimesh.load(str(obj))
    else:
        loaded = obj
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.faces) > 0]
        if not geoms:
            raise ValueError("Loaded scene contains no triangle meshes")
        return trimesh.util.concatenate(geoms)
    if not isinstance(loaded, trimesh.Trimesh):
        raise TypeError(f"Expected Trimesh or Scene, got {type(loaded)}")
    return loaded.copy()


def _trimesh_to_manifold(mesh: trimesh.Trimesh) -> Any:
    if not HAS_MANIFOLD:
        raise RuntimeError("manifold3d is not installed; install with `pip install manifold3d`")
    m = mesh.copy()
    m.merge_vertices()
    m.remove_unreferenced_vertices()
    if not m.is_winding_consistent:
        trimesh.repair.fix_winding(m)
    if m.volume < 0:
        m.invert()
    mm = m3d.Mesh(
        vert_properties=np.asarray(m.vertices, dtype=np.float32),
        tri_verts=np.asarray(m.faces, dtype=np.uint32),
    )
    mm.merge()
    return m3d.Manifold(mm)


def _manifold_to_trimesh(mf: Any) -> trimesh.Trimesh:
    mm = mf.to_mesh()
    verts = np.asarray(mm.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mm.tri_verts, dtype=np.int64)
    out = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    if out.volume < 0:
        out.invert()
    return out


def make_primitive_mesh(op: dict[str, Any]) -> trimesh.Trimesh:
    """Build a watertight procedural primitive in Z-up coordinates from a typed spec."""
    shape = str(op.get("shape", "box")).lower().strip()
    center = np.asarray(op.get("center", [0.0, 0.0, 0.0]), dtype=np.float64)
    rot_deg = np.asarray(op.get("rotation_deg", [0.0, 0.0, 0.0]), dtype=np.float64)

    if shape == "box":
        ext = np.asarray(op.get("extents", [1.0, 1.0, 1.0]), dtype=np.float64)
        mesh = trimesh.creation.box(extents=np.maximum(ext, 1e-3))
    elif shape == "cylinder":
        r = max(1e-3, float(op.get("radius", 0.5)))
        h = max(1e-3, float(op.get("height", 1.0)))
        mesh = trimesh.creation.cylinder(radius=r, height=h, sections=int(op.get("sections", 24)))
    elif shape == "cone":
        r = max(1e-3, float(op.get("radius", 0.5)))
        h = max(1e-3, float(op.get("height", 1.0)))
        mesh = trimesh.creation.cone(radius=r, height=h, sections=int(op.get("sections", 24)))
        # Center cone around z=0
        mesh.apply_translation([0.0, 0.0, -0.5 * h])
    elif shape == "sphere":
        r = max(1e-3, float(op.get("radius", 0.5)))
        mesh = trimesh.creation.icosphere(subdivisions=int(op.get("subdivisions", 2)), radius=r)
    elif shape == "gable":
        # Watertight triangular prism roof/gable extruded along Y (pure NumPy, no shapely)
        w = max(1e-3, float(op.get("width", 2.0)))
        d = max(1e-3, float(op.get("depth", 2.0)))
        h = max(1e-3, float(op.get("height", 1.0)))
        hw, hd, hh = 0.5 * w, 0.5 * d, 0.5 * h
        verts = np.array([
            [-hw, -hd, -hh],  # 0: front-left bottom
            [+hw, -hd, -hh],  # 1: front-right bottom
            [0.0, -hd, +hh],  # 2: front ridge
            [-hw, +hd, -hh],  # 3: back-left bottom
            [+hw, +hd, -hh],  # 4: back-right bottom
            [0.0, +hd, +hh],  # 5: back ridge
        ], dtype=np.float64)
        faces = np.array([
            [0, 2, 1],  # front triangle (-Y)
            [3, 4, 5],  # back triangle (+Y)
            [0, 1, 4], [0, 4, 3],  # bottom (-Z)
            [1, 2, 5], [1, 5, 4],  # right slope
            [2, 0, 3], [2, 3, 5],  # left slope
        ], dtype=np.int64)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
        if mesh.volume < 0:
            mesh.invert()
    elif shape == "arch":
        # Box base + cylindrical semicircular top along Y
        w = max(1e-3, float(op.get("width", 1.2)))
        d = max(1e-3, float(op.get("depth", 0.6)))
        h = max(1e-3, float(op.get("height", 2.0)))
        r = 0.5 * w
        base_h = max(0.05, h - r)
        b = trimesh.creation.box(extents=[w, d, base_h])
        b.apply_translation([0.0, 0.0, -0.5 * h + 0.5 * base_h])
        c = trimesh.creation.cylinder(radius=r, height=d, sections=24)
        c.apply_transform(trimesh.transformations.rotation_matrix(math.pi / 2.0, [1, 0, 0]))
        c.apply_translation([0.0, 0.0, -0.5 * h + base_h])
        if HAS_MANIFOLD:
            mesh = _manifold_to_trimesh(_trimesh_to_manifold(b) + _trimesh_to_manifold(c))
        else:
            mesh = trimesh.util.concatenate([b, c])
    elif shape == "mesh":
        mesh = _to_trimesh(op["mesh_path"])
    else:
        raise ValueError(f"Unsupported primitive shape: {shape}")

    if np.any(np.abs(rot_deg) > 1e-6):
        rx, ry, rz = [math.radians(float(a)) for a in rot_deg]
        T = trimesh.transformations.euler_matrix(rx, ry, rz, axes="sxyz")
        mesh.apply_transform(T)
    mesh.apply_translation(center)
    return mesh


@dataclass
class SculptReport:
    operations_applied: int = 0
    operations_skipped: int = 0
    input_faces: int = 0
    output_faces: int = 0
    input_volume: float = 0.0
    output_volume: float = 0.0
    is_watertight: bool = False
    used_manifold: bool = False
    log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operationsApplied": self.operations_applied,
            "operationsSkipped": self.operations_skipped,
            "inputFaces": self.input_faces,
            "outputFaces": self.output_faces,
            "inputVolume": round(self.input_volume, 5),
            "outputVolume": round(self.output_volume, 5),
            "isWatertight": self.is_watertight,
            "usedManifold": self.used_manifold,
            "log": self.log,
        }


class UniversalManifoldSculptor:
    """Domain-agnostic watertight CSG & isosurface mesh-surgery backend for any `.glb`."""

    name = "universal-manifold3d"

    def apply_operations(
        self,
        base_mesh: trimesh.Trimesh | trimesh.Scene | Path | str,
        operations: list[dict[str, Any]],
    ) -> tuple[trimesh.Trimesh, SculptReport]:
        mesh = _to_trimesh(base_mesh)
        rep = SculptReport(
            input_faces=int(len(mesh.faces)),
            input_volume=float(abs(mesh.volume)) if mesh.is_volume else 0.0,
            used_manifold=HAS_MANIFOLD,
        )
        if not operations:
            rep.output_faces = rep.input_faces
            rep.output_volume = rep.input_volume
            rep.is_watertight = bool(mesh.is_watertight)
            return mesh, rep

        cur_mf = _trimesh_to_manifold(mesh) if HAS_MANIFOLD else None
        cur_mesh = mesh

        for idx, op in enumerate(operations):
            kind = str(op.get("op", "union")).lower().strip()
            try:
                if kind in ("union", "add", "difference", "carve", "intersect"):
                    if "mesh" in op and isinstance(op["mesh"], trimesh.Trimesh):
                        tool_mesh = op["mesh"].copy()
                    else:
                        tool_mesh = make_primitive_mesh(op)
                    if HAS_MANIFOLD and cur_mf is not None:
                        tool_mf = _trimesh_to_manifold(tool_mesh)
                        if kind in ("union", "add"):
                            cur_mf = cur_mf + tool_mf
                        elif kind in ("difference", "carve"):
                            cur_mf = cur_mf - tool_mf
                        else:
                            cur_mf = cur_mf ^ tool_mf
                    else:
                        if kind in ("union", "add"):
                            cur_mesh = trimesh.util.concatenate([cur_mesh, tool_mesh])
                        else:
                            raise RuntimeError(f"Boolean {kind} requires manifold3d")
                elif kind == "displace_region":
                    # Apply smooth Gaussian normal displacement inside an AABB or radius
                    if HAS_MANIFOLD and cur_mf is not None:
                        cur_mesh = _manifold_to_trimesh(cur_mf)
                    ctr = np.asarray(op["center"], dtype=np.float64)
                    radius = max(1e-3, float(op.get("radius", 0.5)))
                    amp = float(op.get("amplitude", 0.05))
                    v = cur_mesh.vertices.copy()
                    vn = cur_mesh.vertex_normals
                    dist2 = np.sum((v - ctr[None, :]) ** 2, axis=-1)
                    w = np.exp(-0.5 * dist2 / ((0.5 * radius) ** 2))
                    w[dist2 > radius * radius] = 0.0
                    v = v + vn * (w[:, None] * amp)
                    cur_mesh = trimesh.Trimesh(vertices=v, faces=cur_mesh.faces.copy(), process=True)
                    if HAS_MANIFOLD:
                        cur_mf = _trimesh_to_manifold(cur_mesh)
                else:
                    raise ValueError(f"Unknown sculpt op: {kind}")

                rep.operations_applied += 1
                rep.log.append({"index": idx, "op": kind, "status": "applied", "label": op.get("label", "")})
            except Exception as exc:
                rep.operations_skipped += 1
                rep.log.append({"index": idx, "op": kind, "status": "skipped", "error": str(exc)})

        if HAS_MANIFOLD and cur_mf is not None:
            cur_mesh = _manifold_to_trimesh(cur_mf)

        rep.output_faces = int(len(cur_mesh.faces))
        rep.output_volume = float(abs(cur_mesh.volume)) if cur_mesh.is_volume else 0.0
        rep.is_watertight = bool(cur_mesh.is_watertight)
        return cur_mesh, rep

    def graft_proposals_from_tsdf(
        self,
        base_mesh: trimesh.Trimesh | trimesh.Scene | Path | str,
        isosurface_meshes: list[trimesh.Trimesh],
        recess_boxes_zup: list[tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> tuple[trimesh.Trimesh, SculptReport]:
        """Graft extracted sub-voxel TSDF isosurface meshes onto any base mesh via watertight CSG."""
        ops: list[dict[str, Any]] = []
        for i, m in enumerate(isosurface_meshes):
            if len(m.faces) >= 4:
                ops.append({"op": "union", "mesh": m, "label": f"tsdf_iso_{i:02d}"})
        for j, (lo, hi) in enumerate(recess_boxes_zup or []):
            lo_a = np.asarray(lo, dtype=np.float64)
            hi_a = np.asarray(hi, dtype=np.float64)
            ext = np.maximum(hi_a - lo_a, 0.02)
            ops.append({
                "op": "carve",
                "shape": "box",
                "center": (0.5 * (lo_a + hi_a)).tolist(),
                "extents": ext.tolist(),
                "label": f"recess_{j:02d}",
            })
        return self.apply_operations(base_mesh, ops)


def export_sculpted_glb(mesh: trimesh.Trimesh, out_path: Path | str, metadata: dict[str, Any] | None = None) -> Path:
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out))
    if metadata is not None:
        out.with_suffix(".sculpt.json").write_text(json.dumps(metadata, indent=2))
    return out

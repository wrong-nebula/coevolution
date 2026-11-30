"""Curated Procedural Architectural & Industrial Detail Presets for Blender 5.x.

Provides 6 token-saving parametric presets (~20 tokens in JSON DSL) compiled natively
in Blender `bmesh` with watertight manifolds, beveled edges, and face-weighted normals:
  - `roof_tiles`     : Barrel-tile / standing-rib courses distributed along a sloped roof panel
  - `ashlar_courses` : Coursed beveled masonry ashlar blocks along a wall facade
  - `louver_slats`   : Angled ventilation louver blades framed inside a rectangular recess
  - `dentil_cornice` : Classical rhythmic dentil molding blocks + cornice crown along an eave
  - `standing_seam`  : Raised architectural sheet-metal standing seams along a roof/canopy panel
  - `rivet_strip`    : Domed mechanical rivet row along an armor plate or hull seam strip
"""
from __future__ import annotations

import math
from typing import Any

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector

PRESET_NAMES = (
    "roof_tiles",
    "ashlar_courses",
    "louver_slats",
    "dentil_cornice",
    "standing_seam",
    "rivet_strip",
)


def _add_box_to_bm(bm: bmesh.types.BMesh, center: tuple[float, float, float], size: tuple[float, float, float], rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    mat = Matrix.Translation(Vector(center)) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4() @ Matrix.Diagonal((size[0], size[1], size[2], 1.0))
    bmesh.ops.create_cube(bm, size=1.0, matrix=mat)


def _add_cyl_to_bm(bm: bmesh.types.BMesh, center: tuple[float, float, float], radius: float, depth: float, segs: int = 12, rot_euler: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> None:
    mat = Matrix.Translation(Vector(center)) @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=max(6, segs),
        radius1=radius,
        radius2=radius,
        depth=depth,
        matrix=mat,
    )


def _finalize_preset_object(
    name: str,
    bm: bmesh.types.BMesh,
    spec: dict[str, Any],
    mat,
    *,
    bevel: float = 0.0,
) -> bpy.types.Object:
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    c = spec.get("center") or spec.get("location") or [0.0, 0.0, 0.0]
    obj.location = Vector((float(c[0]), float(c[1]), float(c[2])))
    if "rotation_deg" in spec:
        r = spec["rotation_deg"]
        obj.rotation_euler = Euler((math.radians(float(r[0])), math.radians(float(r[1])), math.radians(float(r[2]))), "XYZ")
    elif "rotation_rad" in spec:
        r = spec["rotation_rad"]
        obj.rotation_euler = Euler((float(r[0]), float(r[1]), float(r[2])), "XYZ")
    if bevel > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel
        bev.segments = 2
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(35.0)
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    wn.keep_sharp = True
    wn.weight = 50
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def build_preset_object(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    """Build one of the 6 curated Blender procedural detail presets."""
    preset = str(spec.get("preset", "")).lower().strip()
    if preset not in PRESET_NAMES:
        raise ValueError(f"Unknown gn_preset '{preset}'. Available: {', '.join(PRESET_NAMES)}")

    bm = bmesh.new()

    if preset == "roof_tiles":
        width = float(spec.get("width", 2.4))
        depth = float(spec.get("depth", 1.6))
        pitch = max(0.06, float(spec.get("pitch", 0.22)))
        rib_r = float(spec.get("rib_radius", 0.032))
        base_t = float(spec.get("thickness", 0.06))
        _add_box_to_bm(bm, (0.0, 0.0, 0.0), (width, depth, base_t))
        n = max(2, min(40, int(round(width / pitch))))
        for i in range(n):
            u = -width * 0.48 + (width * 0.96) * (i / max(1, n - 1))
            _add_cyl_to_bm(
                bm,
                (u, 0.0, base_t * 0.5 + rib_r * 0.45),
                radius=rib_r,
                depth=depth * 0.99,
                segs=10,
                rot_euler=(math.pi * 0.5, 0.0, 0.0),
            )
        return _finalize_preset_object(name, bm, spec, mat, bevel=0.0)

    if preset == "standing_seam":
        width = float(spec.get("width", 2.4))
        depth = float(spec.get("depth", 1.6))
        pitch = max(0.08, float(spec.get("pitch", 0.30)))
        seam_h = float(spec.get("seam_height", 0.045))
        seam_w = float(spec.get("seam_width", 0.022))
        base_t = float(spec.get("thickness", 0.05))
        _add_box_to_bm(bm, (0.0, 0.0, 0.0), (width, depth, base_t))
        n = max(2, min(36, int(round(width / pitch)) + 1))
        for i in range(n):
            u = -width * 0.48 + (width * 0.96) * (i / max(1, n - 1))
            _add_box_to_bm(bm, (u, 0.0, base_t * 0.5 + seam_h * 0.48), (seam_w, depth * 0.99, seam_h))
        return _finalize_preset_object(name, bm, spec, mat, bevel=0.004)

    if preset == "ashlar_courses":
        width = float(spec.get("width", 2.6))
        height = float(spec.get("height", 1.8))
        thickness = float(spec.get("thickness", 0.16))
        rows = max(2, min(16, int(spec.get("rows", 6))))
        cols = max(2, min(16, int(spec.get("cols", 5))))
        relief = float(spec.get("relief", 0.024))
        gap = float(spec.get("gap", 0.014))
        _add_box_to_bm(bm, (0.0, 0.0, 0.0), (width, thickness, height))
        rh = height / rows
        cw = width / cols
        for r in range(rows):
            z = -height * 0.5 + (r + 0.5) * rh
            stagger = (0.5 * cw) if (r % 2 == 1) else 0.0
            for c in range(cols + (1 if stagger > 0 else 0)):
                x0 = -width * 0.5 + c * cw - stagger
                x1 = x0 + cw
                cx0 = max(-width * 0.5 + gap * 0.5, x0 + gap * 0.5)
                cx1 = min(width * 0.5 - gap * 0.5, x1 - gap * 0.5)
                if cx1 - cx0 < 0.04:
                    continue
                _add_box_to_bm(
                    bm,
                    ((cx0 + cx1) * 0.5, -thickness * 0.5 - relief * 0.42, z),
                    (cx1 - cx0, relief, max(0.02, rh - gap)),
                )
        return _finalize_preset_object(name, bm, spec, mat, bevel=0.006)

    if preset == "louver_slats":
        width = float(spec.get("width", 0.80))
        height = float(spec.get("height", 1.10))
        depth = float(spec.get("depth", 0.14))
        slats = max(3, min(24, int(spec.get("count", 8))))
        tilt_rad = math.radians(float(spec.get("tilt_deg", 32.0)))
        ft = float(spec.get("frame_thickness", 0.055))
        # Outer watertight 4-bar frame (slightly inset side jambs in Y to avoid coplanar pinch edges)
        _add_box_to_bm(bm, (0.0, 0.0, height * 0.5 - ft * 0.5), (width, depth, ft))
        _add_box_to_bm(bm, (0.0, 0.0, -height * 0.5 + ft * 0.5), (width, depth, ft))
        _add_box_to_bm(bm, (-width * 0.5 + ft * 0.5, 0.0, 0.0), (ft, depth * 0.94, height - ft * 1.4))
        _add_box_to_bm(bm, (width * 0.5 - ft * 0.5, 0.0, 0.0), (ft, depth * 0.94, height - ft * 1.4))
        inner_w = max(0.08, width - ft * 1.5)
        inner_h = max(0.10, height - ft * 2.0)
        slat_d = depth * 0.78
        slat_t = max(0.012, min(0.028, inner_h / (slats * 3.5)))
        for i in range(slats):
            z = -inner_h * 0.44 + inner_h * 0.88 * (i / max(1, slats - 1))
            _add_box_to_bm(bm, (0.0, 0.0, z), (inner_w, slat_d, slat_t), rot_euler=(tilt_rad, 0.0, 0.0))
        return _finalize_preset_object(name, bm, spec, mat, bevel=0.004)

    if preset == "dentil_cornice":
        length = float(spec.get("length", spec.get("width", 3.2)))
        depth = float(spec.get("depth", 0.24))
        height = float(spec.get("height", 0.22))
        count = max(4, min(40, int(spec.get("count", 16))))
        # Upper crown & cleanly embedded lower fascia band (avoid coplanar shared edges)
        _add_box_to_bm(bm, (0.0, 0.0, height * 0.30), (length, depth, height * 0.40))
        _add_box_to_bm(bm, (0.0, depth * 0.14, -height * 0.14), (length * 0.996, depth * 0.66, height * 0.56))
        pitch = length / count
        dw = pitch * 0.56
        for i in range(count):
            x = -length * 0.5 + (i + 0.5) * pitch
            _add_box_to_bm(bm, (x, -depth * 0.22, -height * 0.15), (dw, depth * 0.44, height * 0.44))
        return _finalize_preset_object(name, bm, spec, mat, bevel=0.006)

    # preset == "rivet_strip"
    length = float(spec.get("length", spec.get("width", 2.0)))
    strip_w = float(spec.get("strip_width", 0.10))
    strip_t = float(spec.get("thickness", 0.025))
    count = max(2, min(40, int(spec.get("count", 12))))
    rivet_r = float(spec.get("rivet_radius", min(strip_w * 0.26, 0.022)))
    _add_box_to_bm(bm, (0.0, 0.0, 0.0), (length, strip_w, strip_t))
    for i in range(count):
        x = -length * 0.46 + (length * 0.92) * (i / max(1, count - 1))
        _add_cyl_to_bm(bm, (x, 0.0, strip_t * 0.5 + rivet_r * 0.35), radius=rivet_r, depth=rivet_r * 0.9, segs=10)
    return _finalize_preset_object(name, bm, spec, mat, bevel=0.003)

"""Persistent headless Blender 5.x NDJSON worker for Co-Evolution.

Launched by `BlenderManifoldBackend`:
    blender --background --factory-startup --python blender_worker.py

Reads one JSON request per line on stdin and emits one sentinel-prefixed JSON
response per line on stdout (`__COEVO_JSON__:{...}`), keeping Blender warm
across generations so cold startup (~2.4s) is paid only once per session.

Supported commands:
  - `ping`: health & version check + Metal/CUDA/CPU Cycles capability probe
  - `reset_scene`: clear scene & register material palette
  - `build_scene`: build a full parametric scene from a compact declarative spec
  - `patch_scene`: delta-mutate named parts (`add` / `replace` / `delete` / `boolean_carve` / `boolean_union`)
  - `apply_operations`: drop-in compatible with `UniversalManifoldSculptor.apply_operations`
  - `audit_scene`: <50ms zero-token deterministic pre-VLM geometric gate
  - `export_glb`: export clean glTF 2.0 binary (`export_vertex_color="NONE"`, Y-up, split custom FWN)
  - `render_cycles`: Apple Silicon METAL GPU (with automatic CPU fallback) AgX beauty or 2x2 contact sheet
  - `shutdown`: clean exit
"""
from __future__ import annotations

import json
import math
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import bpy
import bmesh
from mathutils import Euler, Matrix, Vector
from mathutils.bvhtree import BVHTree
from mathutils.geometry import tessellate_polygon

_WORKER_DIR = str(Path(__file__).resolve().parent)
if _WORKER_DIR not in sys.path:
    sys.path.insert(0, _WORKER_DIR)
from blender_presets import build_preset_object

SENTINEL = "__COEVO_JSON__:"


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(SENTINEL + json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def _clear_scene() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)


def _srgb_to_linear(c: float) -> float:
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def _ensure_material(name: str, spec: dict[str, Any] | None = None):
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name=name)
        mat.use_nodes = True
    if spec is None:
        return mat
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    if bsdf is not None:
        rgba = spec.get("rgba") or spec.get("color") or [0.72, 0.72, 0.72, 1.0]
        if len(rgba) == 3:
            rgba = [rgba[0], rgba[1], rgba[2], 1.0]
        if max(rgba[:3]) > 1.0:
            rgba = [c / 255.0 for c in rgba[:3]] + [rgba[3] / 255.0 if rgba[3] > 1.0 else rgba[3]]
        lin = tuple(_srgb_to_linear(float(c)) for c in rgba[:3]) + (float(rgba[3]),)
        bsdf.inputs["Base Color"].default_value = lin
        bsdf.inputs["Metallic"].default_value = float(spec.get("metallic", 0.0))
        bsdf.inputs["Roughness"].default_value = float(spec.get("roughness", 0.52))
    return mat


def _assign_mat(obj, mat) -> None:
    if mat is None:
        return
    if obj.data.materials:
        obj.data.materials[0] = mat
    else:
        obj.data.materials.append(mat)


def _shade_smooth_weighted(obj) -> None:
    if obj.type != "MESH":
        return
    mesh = obj.data
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    wn = obj.modifiers.new("WeightedNormal", "WEIGHTED_NORMAL")
    wn.keep_sharp = True
    wn.weight = 50


def _bake_modifiers_to_mesh(obj) -> None:
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    eval_obj = obj.evaluated_get(deps)
    new_mesh = bpy.data.meshes.new_from_object(eval_obj)
    mats = list(obj.data.materials) if hasattr(obj.data, "materials") else []
    obj.modifiers.clear()
    old_data = obj.data
    if obj.type == "MESH":
        obj.data = new_mesh
    for m in mats:
        if m not in list(obj.data.materials):
            obj.data.materials.append(m)
    if isinstance(old_data, bpy.types.Mesh) and old_data.users == 0:
        bpy.data.meshes.remove(old_data)


def _rot_rad(spec: dict[str, Any]) -> tuple[float, float, float]:
    if "rotation_deg" in spec:
        r = spec["rotation_deg"]
        return (math.radians(float(r[0])), math.radians(float(r[1])), math.radians(float(r[2])))
    if "rotation_rad" in spec:
        r = spec["rotation_rad"]
        return (float(r[0]), float(r[1]), float(r[2]))
    return (0.0, 0.0, 0.0)


def _loc(spec: dict[str, Any]) -> tuple[float, float, float]:
    c = spec.get("center") or spec.get("location") or [0.0, 0.0, 0.0]
    return (float(c[0]), float(c[1]), float(c[2]))


def _create_beveled_box(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    ext = spec.get("extents") or spec.get("size") or [1.0, 1.0, 1.0]
    bevel = float(spec.get("bevel", 0.02))
    segments = int(spec.get("segments", 3))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector((float(ext[0]), float(ext[1]), float(ext[2]))), verts=bm.verts)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(_loc(spec))
    obj.rotation_euler = Euler(_rot_rad(spec), "XYZ")
    if bevel > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel
        bev.segments = max(1, segments)
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(30.0)
    _shade_smooth_weighted(obj)
    _assign_mat(obj, mat)
    return obj


def _create_gable_prism(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    """Watertight triangular gable-wall prism aligned flush underneath pitched roof slopes.

    `extents`: [thickness, span, peak_height] when `ridge_axis='x'` (gable wall sits in Y-Z plane,
    base along Y of width `span`, ridge peaking at +Z/2), or [span, thickness, peak_height] when
    `ridge_axis='y'`. `center` is the geometric midpoint of the bounding box (`z_base = center.z - h/2`,
    `z_peak = center.z + h/2`).
    """
    ext = spec.get("extents") or spec.get("size") or [0.2, 2.4, 0.9]
    ridge_axis = str(spec.get("ridge_axis", "x")).lower()
    bevel = float(spec.get("bevel", 0.008))
    hx = float(ext[0]) * 0.5
    hy = float(ext[1]) * 0.5
    hz = float(ext[2]) * 0.5
    bm = bmesh.new()
    if ridge_axis == "y":
        # Triangle in X-Z plane extruded along Y
        v0 = bm.verts.new((-hx, -hy, -hz))
        v1 = bm.verts.new((+hx, -hy, -hz))
        v2 = bm.verts.new((0.0, -hy, +hz))
        v3 = bm.verts.new((-hx, +hy, -hz))
        v4 = bm.verts.new((+hx, +hy, -hz))
        v5 = bm.verts.new((0.0, +hy, +hz))
        bm.faces.new((v0, v1, v2))
        bm.faces.new((v3, v5, v4))
        bm.faces.new((v0, v3, v4, v1))
        bm.faces.new((v0, v2, v5, v3))
        bm.faces.new((v1, v4, v5, v2))
    else:
        # Triangle in Y-Z plane extruded along X (default: ridge runs along X)
        v0 = bm.verts.new((-hx, -hy, -hz))
        v1 = bm.verts.new((-hx, +hy, -hz))
        v2 = bm.verts.new((-hx, 0.0, +hz))
        v3 = bm.verts.new((+hx, -hy, -hz))
        v4 = bm.verts.new((+hx, +hy, -hz))
        v5 = bm.verts.new((+hx, 0.0, +hz))
        bm.faces.new((v0, v2, v1))
        bm.faces.new((v3, v4, v5))
        bm.faces.new((v0, v1, v4, v3))
        bm.faces.new((v0, v3, v5, v2))
        bm.faces.new((v1, v2, v5, v4))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(_loc(spec))
    obj.rotation_euler = Euler(_rot_rad(spec), "XYZ")
    if bevel > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = min(bevel, min(hx, hy, hz) * 0.35)
        bev.segments = 2
        bev.limit_method = "ANGLE"
        bev.angle_limit = math.radians(30.0)
    _shade_smooth_weighted(obj)
    _assign_mat(obj, mat)
    return obj


def _create_cast_housing(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    ext = spec.get("extents") or spec.get("size") or [1.0, 1.0, 1.0]
    taper_top = float(spec.get("taper_top", 0.84))
    rake_front = float(spec.get("rake_front", 0.0))
    bevel = float(spec.get("bevel", 0.06))
    levels = int(spec.get("levels", 2))
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    for v in bm.verts:
        x = v.co.x * float(ext[0])
        y = v.co.y * float(ext[1])
        z = v.co.z * float(ext[2])
        if v.co.z > 0.0:
            x *= taper_top
            y *= max(0.5, min(1.0, taper_top + 0.06))
            if v.co.y < 0.0 and rake_front != 0.0:
                y += rake_front
        v.co = Vector((x, y, z))
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(_loc(spec))
    obj.rotation_euler = Euler(_rot_rad(spec), "XYZ")
    if bevel > 0.0:
        bev = obj.modifiers.new("Bevel", "BEVEL")
        bev.width = bevel
        bev.segments = 3
    if levels > 0:
        sub = obj.modifiers.new("Subsurf", "SUBSURF")
        sub.levels = min(3, levels)
        sub.render_levels = min(3, levels)
    _shade_smooth_weighted(obj)
    _assign_mat(obj, mat)
    return obj


def _create_lathe(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    prof = spec["profile_rz"]
    steps = int(spec.get("sides", spec.get("steps", 32)))
    bm = bmesh.new()
    verts = [bm.verts.new((float(r), 0.0, float(z))) for r, z in prof]
    edges = [bm.edges.new((verts[i], verts[i + 1])) for i in range(len(verts) - 1)]
    bmesh.ops.spin(
        bm,
        geom=verts + edges,
        cent=(0.0, 0.0, 0.0),
        axis=(0.0, 0.0, 1.0),
        angle=2.0 * math.pi,
        steps=max(6, steps),
        use_merge=True,
    )
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    obj.location = Vector(_loc(spec))
    obj.rotation_euler = Euler(_rot_rad(spec), "XYZ")
    _shade_smooth_weighted(obj)
    _assign_mat(obj, mat)
    return obj


def _create_bored_collar(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    outer_r = float(spec.get("outer_r", 0.30))
    inner_r = float(spec.get("bore_r", spec.get("inner_r", 0.18)))
    height = float(spec.get("length", spec.get("height", 0.20)))
    bevel = float(spec.get("bevel", 0.01))
    h = height * 0.5
    b = min(bevel, max(1e-4, (outer_r - inner_r) * 0.35), max(1e-4, h * 0.4))
    prof = [
        [inner_r + b, -h],
        [outer_r - b, -h],
        [outer_r, -h + b],
        [outer_r, h - b],
        [outer_r - b, h],
        [inner_r + b, h],
        [inner_r, h - b],
        [inner_r, -h + b],
        [inner_r + b, -h],
    ]
    sub_spec = dict(spec)
    sub_spec["profile_rz"] = prof
    return _create_lathe(name, sub_spec, mat)


def _create_sds_cylinder(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    r0 = float(spec.get("radius", 0.25))
    r1 = float(spec.get("radius_top", r0))
    h = float(spec.get("height", 1.0))
    bevel = float(spec.get("bevel", min(r0, r1, h) * 0.06))
    half_h = h * 0.5
    prof = [
        [0.0, -half_h],
        [max(1e-4, r0 - bevel), -half_h],
        [r0, -half_h + bevel],
        [r1, half_h - bevel],
        [max(1e-4, r1 - bevel), half_h],
        [0.0, half_h],
    ]
    sub_spec = dict(spec)
    sub_spec["profile_rz"] = prof
    sub_spec.setdefault("sides", int(spec.get("sides", 28)))
    return _create_lathe(name, sub_spec, mat)


def _create_curve_tube(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    points = spec.get("points") or spec.get("path_3d") or [[0, 0, 0], [0, 0, 1]]
    radius = float(spec.get("radius", 0.04))
    bevel_res = int(spec.get("bevel_res", 6))
    smooth = bool(spec.get("smooth", True))
    cdata = bpy.data.curves.new(name, type="CURVE")
    cdata.dimensions = "3D"
    cdata.bevel_depth = radius
    cdata.bevel_resolution = bevel_res
    cdata.use_fill_caps = True
    if smooth and len(points) >= 3:
        sp = cdata.splines.new("NURBS")
        sp.points.add(len(points) - 1)
        for i, p in enumerate(points):
            sp.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
        sp.use_endpoint_u = True
        sp.order_u = min(4, len(points))
        sp.resolution_u = int(spec.get("resolution_u", 16))
    else:
        sp = cdata.splines.new("POLY")
        sp.points.add(len(points) - 1)
        for i, p in enumerate(points):
            sp.points[i].co = (float(p[0]), float(p[1]), float(p[2]), 1.0)
    obj = bpy.data.objects.new(name, cdata)
    bpy.context.collection.objects.link(obj)
    if "center" in spec or "location" in spec:
        obj.location = Vector(_loc(spec))
    if "rotation_deg" in spec or "rotation_rad" in spec:
        obj.rotation_euler = Euler(_rot_rad(spec), "XYZ")
    _assign_mat(obj, mat)
    return obj


def _create_arched_wall(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    width = float(spec.get("width", 4.0))
    height = float(spec.get("height", 2.6))
    depth = float(spec.get("thickness", spec.get("depth", 1.0)))
    arch_span = float(spec.get("arch_span", width * 0.42))
    arch_spring = float(spec.get("arch_spring", height * 0.44))
    arch_rise = float(spec.get("arch_rise", arch_span * 0.42))
    loc = _loc(spec)
    wall = _create_beveled_box(
        name,
        {"extents": [width, depth, height], "center": [loc[0], loc[1], loc[2] + height * 0.5], "bevel": float(spec.get("bevel", 0.025)), "segments": 2},
        mat,
    )
    bm = bmesh.new()
    segs = int(spec.get("segments", 28))
    half_s = arch_span * 0.5
    front_v = [bm.verts.new((-half_s, -depth, -0.05)), bm.verts.new((half_s, -depth, -0.05))]
    for i in range(segs + 1):
        th = math.pi * (i / segs)
        front_v.append(bm.verts.new((half_s * math.cos(th), -depth, arch_spring + arch_rise * math.sin(th))))
    f = bm.faces.new(front_v)
    ret = bmesh.ops.extrude_face_region(bm, geom=[f])
    ext_v = [g for g in ret["geom"] if isinstance(g, bmesh.types.BMVert)]
    bmesh.ops.translate(bm, verts=ext_v, vec=(0.0, depth * 2.0, 0.0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    cmesh = bpy.data.meshes.new(f"{name}_cutter")
    bm.to_mesh(cmesh)
    bm.free()
    cutter = bpy.data.objects.new(f"{name}_cutter", cmesh)
    bpy.context.collection.objects.link(cutter)
    cutter.location = Vector(loc)
    bm_mod = wall.modifiers.new("ArchCut", "BOOLEAN")
    bm_mod.operation = "DIFFERENCE"
    bm_mod.solver = "EXACT"
    bm_mod.object = cutter
    _bake_modifiers_to_mesh(wall)
    _shade_smooth_weighted(wall)
    _assign_mat(wall, mat)
    bpy.data.objects.remove(cutter, do_unlink=True)
    return wall


def _create_sori_roof(name: str, spec: dict[str, Any], mat, mat_tile=None) -> list[bpy.types.Object]:
    width = float(spec.get("width", 7.0))
    depth = float(spec.get("depth", 4.6))
    rise = float(spec.get("rise", 1.1))
    top_w = float(spec.get("top_width", width * 0.45))
    top_d = float(spec.get("top_depth", depth * 0.35))
    sag = float(spec.get("sag", 0.35))
    corner_lift = float(spec.get("corner_lift", 0.38))
    thickness = float(spec.get("thickness", 0.20))
    nx = int(spec.get("nx", 28))
    ny = int(spec.get("ny", 20))
    cx, cy, z0 = _loc(spec)

    def eval_z(u: float, v: float) -> float:
        ax = max(0.0, (abs(u) - top_w * 0.5) / max(1e-5, width * 0.5 - top_w * 0.5))
        ay = max(0.0, (abs(v) - top_d * 0.5) / max(1e-5, depth * 0.5 - top_d * 0.5))
        t = min(1.0, max(ax, ay))
        z_slope = rise * ((1.0 - t) ** (1.0 + sag * 2.2))
        corner_t = min(1.0, (abs(u) / (width * 0.5)) * (abs(v) / (depth * 0.5)))
        z_flare = corner_lift * (corner_t ** 2.6)
        return z0 + z_slope + z_flare

    bm = bmesh.new()
    grid = []
    for iy in range(ny + 1):
        row = []
        v = -depth * 0.5 + depth * (iy / ny)
        for ix in range(nx + 1):
            u = -width * 0.5 + width * (ix / nx)
            row.append(bm.verts.new((cx + u, cy + v, eval_z(u, v))))
        grid.append(row)
    for iy in range(ny):
        for ix in range(nx):
            bm.faces.new((grid[iy][ix], grid[iy][ix + 1], grid[iy + 1][ix + 1], grid[iy + 1][ix]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thickness
    sol.offset = -1.0
    sol.use_even_offset = True
    sub = obj.modifiers.new("Subsurf", "SUBSURF")
    sub.levels = 1
    sub.render_levels = 1
    _shade_smooth_weighted(obj)
    _assign_mat(obj, mat)
    created = [obj]

    if bool(spec.get("kawara_ribs", True)):
        rib_mat = mat_tile or mat
        pitch = float(spec.get("rib_pitch", 0.34))
        n_y = max(10, int(width / pitch))
        for i in range(n_y):
            u = -width * 0.45 + (width * 0.90) * (i / max(1, n_y - 1))
            for sy in (-1.0, 1.0):
                pts = []
                for k in range(9):
                    frac = k / 8.0
                    v = sy * (top_d * 0.50 + (depth * 0.50 - top_d * 0.50) * frac)
                    if abs(u) > top_w * 0.5 + (width * 0.5 - top_w * 0.5) * frac + 0.04:
                        continue
                    pts.append([cx + u, cy + v, eval_z(u, v) + 0.025])
                if len(pts) >= 3:
                    created.append(_create_curve_tube(f"{name}__riby_{i}_{int(sy)}", {"points": pts, "radius": 0.032, "bevel_res": 4, "smooth": True}, rib_mat))
        n_x = max(8, int(depth / pitch))
        for i in range(n_x):
            v = -depth * 0.44 + (depth * 0.88) * (i / max(1, n_x - 1))
            for sx in (-1.0, 1.0):
                pts = []
                for k in range(9):
                    frac = k / 8.0
                    u = sx * (top_w * 0.50 + (width * 0.50 - top_w * 0.50) * frac)
                    if abs(v) > top_d * 0.5 + (depth * 0.5 - top_d * 0.5) * frac + 0.04:
                        continue
                    pts.append([cx + u, cy + v, eval_z(u, v) + 0.025])
                if len(pts) >= 3:
                    created.append(_create_curve_tube(f"{name}__ribx_{i}_{int(sx)}", {"points": pts, "radius": 0.032, "bevel_res": 4, "smooth": True}, rib_mat))
        for sx in (-1.0, 1.0):
            for sy in (-1.0, 1.0):
                hpts = []
                for k in range(10):
                    f = k / 9.0
                    u = sx * (top_w * 0.5 + (width * 0.505 - top_w * 0.5) * f)
                    v = sy * (top_d * 0.5 + (depth * 0.505 - top_d * 0.5) * f)
                    hpts.append([cx + u, cy + v, eval_z(u, v) + 0.055])
                created.append(_create_curve_tube(f"{name}__hip_{int(sx)}_{int(sy)}", {"points": hpts, "radius": 0.075, "bevel_res": 6, "smooth": True}, rib_mat))
    return created


def _create_fender_arch(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    cx, cy, cz = _loc(spec)
    r = float(spec.get("radius", 0.82))
    w = float(spec.get("width", 0.56))
    thick = float(spec.get("thickness", 0.065))
    arc_deg = float(spec.get("arc_deg", 128.0))
    segs = int(spec.get("segments", 14))
    bm = bmesh.new()
    v_in, v_out = [], []
    for k in range(segs + 1):
        a = math.radians(-arc_deg * 0.5 + arc_deg * (k / segs))
        yp = cy + r * math.sin(a)
        zp = cz + r * math.cos(a)
        v_in.append(bm.verts.new((cx - w * 0.5, yp, zp)))
        v_out.append(bm.verts.new((cx + w * 0.5, yp, zp)))
    for k in range(segs):
        bm.faces.new((v_in[k], v_out[k], v_out[k + 1], v_in[k + 1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.collection.objects.link(obj)
    sol = obj.modifiers.new("Solidify", "SOLIDIFY")
    sol.thickness = thick
    sol.offset = 0.0
    bev = obj.modifiers.new("Bevel", "BEVEL")
    bev.width = float(spec.get("bevel", 0.014))
    bev.segments = 2
    _shade_smooth_weighted(obj)
    _assign_mat(obj, mat)
    return obj


def _create_text_3d(name: str, spec: dict[str, Any], mat) -> bpy.types.Object:
    loc = _loc(spec)
    rot = _rot_rad(spec) if ("rotation_deg" in spec or "rotation_rad" in spec) else (math.pi * 0.5, 0.0, 0.0)
    bpy.ops.object.text_add(location=loc, rotation=rot)
    txt = bpy.context.active_object
    txt.name = name
    txt.data.body = str(spec.get("text", "TEXT"))
    txt.data.align_x = "CENTER"
    txt.data.align_y = "CENTER"
    txt.data.size = float(spec.get("size", 0.22))
    txt.data.extrude = float(spec.get("extrude", 0.012))
    txt.data.bevel_depth = float(spec.get("bevel", 0.003))
    _assign_mat(txt, mat)
    return txt


def _expand_symmetry_and_array(spec: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """Token-saving compact DSL expander: supports `mirror: "x"|"y"|"xy"` and `radial_array: {...}`."""
    base_id = str(spec.get("id") or spec.get("label") or f"part_{len(bpy.data.objects)}")
    items: list[tuple[str, dict[str, Any]]] = [(base_id, dict(spec))]

    # Radial array shorthand (e.g. 18 wheel tread lugs or 16 railing posts in 1 op!)
    ra = spec.get("radial_array")
    if isinstance(ra, dict):
        count = max(1, int(ra.get("count", 8)))
        radius = float(ra.get("radius", 1.0))
        axis = str(ra.get("axis", "z")).lower()
        pivot = ra.get("pivot") or spec.get("center") or [0.0, 0.0, 0.0]
        phase_deg = float(ra.get("phase_deg", 0.0))
        out = []
        for i in range(count):
            ang_deg = phase_deg + 360.0 * (i / count)
            ang = math.radians(ang_deg)
            s = dict(spec)
            s.pop("radial_array", None)
            px, py, pz = float(pivot[0]), float(pivot[1]), float(pivot[2])
            if axis == "z":
                s["center"] = [px + radius * math.cos(ang), py + radius * math.sin(ang), pz]
                r0 = list(spec.get("rotation_deg", [0.0, 0.0, 0.0]))
                s["rotation_deg"] = [r0[0], r0[1], r0[2] + ang_deg]
            elif axis == "x":
                s["center"] = [px, py + radius * math.sin(ang), pz + radius * math.cos(ang)]
                r0 = list(spec.get("rotation_deg", [0.0, 0.0, 0.0]))
                s["rotation_deg"] = [r0[0] - ang_deg, r0[1], r0[2]]
            else:
                s["center"] = [px + radius * math.cos(ang), py, pz + radius * math.sin(ang)]
                r0 = list(spec.get("rotation_deg", [0.0, 0.0, 0.0]))
                s["rotation_deg"] = [r0[0], r0[1] + ang_deg, r0[2]]
            out.append((f"{base_id}__ra{i}", s))
        items = out

    mirror = str(spec.get("mirror", "")).lower()
    if mirror:
        expanded = []
        for pid, s in items:
            expanded.append((pid, s))
            if "x" in mirror:
                sx = dict(s)
                if "center" in sx:
                    c = list(sx["center"])
                    c[0] = -float(c[0])
                    sx["center"] = c
                if "points" in sx:
                    sx["points"] = [[-float(p[0]), float(p[1]), float(p[2])] for p in sx["points"]]
                if "rotation_deg" in sx:
                    r = list(sx["rotation_deg"])
                    sx["rotation_deg"] = [r[0], -float(r[1]), -float(r[2])]
                expanded.append((f"{pid}__mx", sx))
        if "y" in mirror:
            y_exp = []
            for pid, s in expanded:
                y_exp.append((pid, s))
                sy = dict(s)
                if "center" in sy:
                    c = list(sy["center"])
                    c[1] = -float(c[1])
                    sy["center"] = c
                if "points" in sy:
                    sy["points"] = [[float(p[0]), -float(p[1]), float(p[2])] for p in sy["points"]]
                y_exp.append((f"{pid}__my", sy))
            expanded = y_exp
        items = expanded
    return items


def _build_part_spec(spec: dict[str, Any], materials: dict[str, Any]) -> list[bpy.types.Object]:
    created_all: list[bpy.types.Object] = []
    mat_name = str(spec.get("material", "default"))
    mat = materials.get(mat_name) or _ensure_material(mat_name)
    mat_tile = materials.get(str(spec.get("tile_material", ""))) if spec.get("tile_material") else None
    shape = str(spec.get("shape", "beveled_box")).lower()

    for pid, inst in _expand_symmetry_and_array(spec):
        if shape in ("beveled_box", "filleted_box", "box"):
            if shape == "box" and "bevel" not in inst:
                inst["bevel"] = 0.0
            created_all.append(_create_beveled_box(pid, inst, mat))
        elif shape in ("cast_housing", "subsurf_housing"):
            created_all.append(_create_cast_housing(pid, inst, mat))
        elif shape in ("lathe", "revolve"):
            created_all.append(_create_lathe(pid, inst, mat))
        elif shape == "bored_collar":
            created_all.append(_create_bored_collar(pid, inst, mat))
        elif shape in ("sds_cylinder", "cylinder", "cone"):
            if shape == "cone":
                inst.setdefault("radius_top", 1e-4)
            created_all.append(_create_sds_cylinder(pid, inst, mat))
        elif shape == "sphere":
            r = float(inst.get("radius", 0.5))
            segs = int(inst.get("sides", 24))
            prof = [[r * math.sin(math.pi * k / 16.0), -r * math.cos(math.pi * k / 16.0)] for k in range(17)]
            inst["profile_rz"] = prof
            inst["sides"] = segs
            created_all.append(_create_lathe(pid, inst, mat))
        elif shape in ("curve_tube", "sweep", "tube"):
            created_all.append(_create_curve_tube(pid, inst, mat))
        elif shape == "arched_wall":
            created_all.append(_create_arched_wall(pid, inst, mat))
        elif shape in ("sori_roof", "curved_roof"):
            created_all.extend(_create_sori_roof(pid, inst, mat, mat_tile=mat_tile))
        elif shape == "fender_arch":
            created_all.append(_create_fender_arch(pid, inst, mat))
        elif shape == "text_3d":
            created_all.append(_create_text_3d(pid, inst, mat))
        elif shape in ("gable_prism", "gable_wall", "triangular_prism"):
            created_all.append(_create_gable_prism(pid, inst, mat))
        elif shape in ("gn_preset", "preset"):
            created_all.append(build_preset_object(pid, inst, mat))
        else:
            raise ValueError(f"Unsupported Blender part shape: {shape}")
    return created_all


def _delete_part_by_prefix(part_id: str) -> int:
    removed = 0
    for obj in list(bpy.data.objects):
        if obj.name == part_id or obj.name.startswith(f"{part_id}__"):
            bpy.data.objects.remove(obj, do_unlink=True)
            removed += 1
    return removed


def _apply_boolean_on_target(target_name: str, op: str, cutter_spec: dict[str, Any], materials: dict[str, Any]) -> bool:
    target = bpy.data.objects.get(target_name)
    if target is None or target.type != "MESH":
        return False
    cutters = _build_part_spec(dict(cutter_spec, id=f"__bool_tmp_{int(time.time()*1e6)}"), materials)
    for cutter in cutters:
        if cutter.type != "MESH":
            bpy.ops.object.select_all(action="DESELECT")
            cutter.select_set(True)
            bpy.context.view_layer.objects.active = cutter
            bpy.ops.object.convert(target="MESH")
        mod = target.modifiers.new("BoolOp", "BOOLEAN")
        mod.operation = "DIFFERENCE" if op in ("carve", "difference", "boolean_carve") else "UNION"
        try:
            mod.solver = "MANIFOLD"
        except Exception:
            mod.solver = "EXACT"
        mod.object = cutter
        _bake_modifiers_to_mesh(target)
        bpy.data.objects.remove(cutter, do_unlink=True)
    _shade_smooth_weighted(target)
    return True


def _purge_orphans() -> None:
    try:
        bpy.data.orphans_purge(do_local_ids=True, do_linked_ids=True, do_recursive=True)
    except Exception:
        pass


def _convert_all_to_mesh() -> list[bpy.types.Object]:
    non_mesh = [o for o in bpy.context.scene.objects if o.type in ("CURVE", "FONT", "SURFACE")]
    if non_mesh:
        bpy.ops.object.select_all(action="DESELECT")
        for o in non_mesh:
            o.select_set(True)
        bpy.context.view_layer.objects.active = non_mesh[0]
        bpy.ops.object.convert(target="MESH")
    bpy.context.view_layer.update()
    return [o for o in bpy.context.scene.objects if o.type == "MESH"]


def _poly2d_sat_overlap(p1: list[tuple[float, float]], p2: list[tuple[float, float]], eps: float = 1e-4) -> bool:
    """Separating Axis Theorem strict interior overlap test for two convex 2D polygons."""
    for poly in (p1, p2):
        n = len(poly)
        for i in range(n):
            a = poly[i]
            b = poly[(i + 1) % n]
            ex, ey = b[0] - a[0], b[1] - a[1]
            ln = math.hypot(ex, ey)
            if ln < 1e-9:
                continue
            nx, ny = -ey / ln, ex / ln
            min1 = min(v[0] * nx + v[1] * ny for v in p1)
            max1 = max(v[0] * nx + v[1] * ny for v in p1)
            min2 = min(v[0] * nx + v[1] * ny for v in p2)
            max2 = max(v[0] * nx + v[1] * ny for v in p2)
            if max1 <= min2 + eps or max2 <= min1 + eps:
                return False
    return True


def _face_2d_convex_pieces(pts: list[tuple[float, float]]) -> list[list[tuple[float, float]]]:
    """Return convex 2D polygon pieces for a projected face (tessellates >4-gon faces cleanly)."""
    if len(pts) <= 3:
        return [pts]
    if len(pts) == 4:
        # Check if quad is convex via consistent cross-product sign
        signs = []
        for i in range(4):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % 4]
            cx, cy = pts[(i + 2) % 4]
            cr = (bx - ax) * (cy - by) - (by - ay) * (cx - bx)
            if abs(cr) > 1e-10:
                signs.append(cr > 0.0)
        if len(set(signs)) <= 1:
            return [pts]
    tris = tessellate_polygon([[Vector((p[0], p[1], 0.0)) for p in pts]])
    return [[pts[i0], pts[i1], pts[i2]] for (i0, i1, i2) in tris]


def _pieces_overlap_2d(
    pieces_a: list[list[tuple[float, float]]],
    pieces_b: list[list[tuple[float, float]]],
    eps: float = 1e-4,
) -> bool:
    for pa in pieces_a:
        for pb in pieces_b:
            if _poly2d_sat_overlap(pa, pb, eps=eps):
                return True
    return False


def _detect_coplanar_overlaps_from_faces(
    face_records: list[tuple[int, int, Vector, Vector, list[Vector]]],
    *,
    skip_pairs: set[tuple[int, int]] | None = None,
    eps: float = 1e-4,
) -> list[tuple[int, int, int, int]]:
    """Detect same-normal coplanar overlapping face pairs across a set of faces.

    Each item in `face_records` is `(owner_id, face_id, normal, center, world_vert_coords)`.
    Returns list of `(owner_a, face_a, owner_b, face_b)` overlapping coplanar pairs.
    """
    buckets: dict[tuple[float, float, float, float], list[tuple[int, int, list[Vector]]]] = {}
    for owner_id, face_id, n, center, coords in face_records:
        if n.length < 1e-8:
            continue
        d = n.dot(center)
        key = (round(n.x, 2), round(n.y, 2), round(n.z, 2), round(d, 3))
        buckets.setdefault(key, []).append((owner_id, face_id, coords))

    overlaps: list[tuple[int, int, int, int]] = []
    for key, flist in buckets.items():
        if len(flist) < 2:
            continue
        n = Vector((key[0], key[1], key[2]))
        if n.length < 1e-8:
            continue
        n.normalize()
        ref = Vector((1.0, 0.0, 0.0)) if abs(n.x) < 0.9 else Vector((0.0, 1.0, 0.0))
        u = n.cross(ref).normalized()
        v = n.cross(u).normalized()
        proj = []
        for owner_id, face_id, coords in flist:
            pts = [(co.dot(u), co.dot(v)) for co in coords]
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            proj.append((owner_id, face_id, pts, min(xs), max(xs), min(ys), max(ys), None))
        proj.sort(key=lambda item: item[3])
        m = len(proj)
        pieces_cache: list[list[list[tuple[float, float]]] | None] = [None] * m
        for a_idx in range(m):
            oa, fa, pa, ax0, ax1, ay0, ay1, _ = proj[a_idx]
            for b_idx in range(a_idx + 1, m):
                ob, fb, pb, bx0, bx1, by0, by1, _ = proj[b_idx]
                if bx0 >= ax1 - eps:
                    break
                if by1 <= ay0 + eps or ay1 <= by0 + eps:
                    continue
                if skip_pairs is not None and oa == ob:
                    pair_f = (fa, fb) if fa < fb else (fb, fa)
                    if pair_f in skip_pairs:
                        continue
                if pieces_cache[a_idx] is None:
                    pieces_cache[a_idx] = _face_2d_convex_pieces(pa)
                if pieces_cache[b_idx] is None:
                    pieces_cache[b_idx] = _face_2d_convex_pieces(pb)
                if _pieces_overlap_2d(pieces_cache[a_idx], pieces_cache[b_idx], eps=eps):  # type: ignore[arg-type]
                    overlaps.append((oa, fa, ob, fb))
    return overlaps


def check_mesh_validity(
    bm: bmesh.types.BMesh,
    *,
    bvh: BVHTree | None = None,
    check_coplanar: bool = True,
) -> dict[str, Any]:
    """Deterministic GTR-Mesh App. E validity check on a BMesh.

    Checks edge-manifoldness (watertightness), vertex-manifoldness (pinch vertices),
    non-adjacent BVHTree triangle self-intersections, and same-normal coplanar overlaps.
    """
    t0 = time.perf_counter()
    bm.normal_update()
    bm.verts.ensure_lookup_table()
    bm.edges.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    non_manifold_edges = sum(1 for e in bm.edges if not e.is_manifold)
    non_manifold_verts = sum(1 for v in bm.verts if not v.is_manifold)

    self_int_pairs: set[tuple[int, int]] = set()
    if len(bm.faces) > 0:
        tree = bvh if bvh is not None else BVHTree.FromBMesh(bm, epsilon=0.0)
        for i, j in tree.overlap(tree):
            if i >= j:
                continue
            fi = bm.faces[i]
            fj = bm.faces[j]
            if set(fi.verts) & set(fj.verts):
                continue
            self_int_pairs.add((i, j))

    coplanar_count = 0
    if check_coplanar and len(bm.faces) >= 2:
        face_recs = [
            (0, f.index, f.normal.copy(), f.calc_center_median(), [v.co.copy() for v in f.verts])
            for f in bm.faces
            if f.calc_area() >= 1e-7
        ]
        coplanar_hits = _detect_coplanar_overlaps_from_faces(face_recs, skip_pairs=self_int_pairs)
        coplanar_count = len(coplanar_hits)

    total_self_int = len(self_int_pairs) + coplanar_count
    return {
        "is_edge_manifold": non_manifold_edges == 0,
        "is_vertex_manifold": non_manifold_verts == 0,
        "non_manifold_edges": non_manifold_edges,
        "non_manifold_verts": non_manifold_verts,
        "bvh_self_intersections": len(self_int_pairs),
        "coplanar_overlaps": coplanar_count,
        "self_intersections": total_self_int,
        "audit_ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


def _check_scene_mesh_validity(object_name: str | None = None, merge_scene: bool = False) -> dict[str, Any]:
    """Run `check_mesh_validity` on a single object or the scene's evaluated meshes."""
    deps = bpy.context.evaluated_depsgraph_get()
    if object_name:
        o = bpy.data.objects.get(object_name)
        if o is None or o.type not in ("MESH", "CURVE", "FONT"):
            raise ValueError(f"Mesh object not found: {object_name}")
        targets = [o]
    else:
        targets = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE", "FONT")]

    if merge_scene or len(targets) == 1:
        bm_all = bmesh.new()
        for o in targets:
            ev = o.evaluated_get(deps)
            mesh = ev.to_mesh()
            bm_tmp = bmesh.new()
            bm_tmp.from_mesh(mesh)
            bm_tmp.transform(o.matrix_world)
            bmesh.ops.remove_doubles(bm_tmp, verts=bm_tmp.verts, dist=1e-4)
            tmp_m = bpy.data.meshes.new("__val_tmp")
            bm_tmp.to_mesh(tmp_m)
            bm_tmp.free()
            bm_all.from_mesh(tmp_m)
            bpy.data.meshes.remove(tmp_m)
            ev.to_mesh_clear()
        res = check_mesh_validity(bm_all)
        res["objects_checked"] = len(targets)
        res["merged"] = bool(merge_scene or len(targets) == 1)
        bm_all.free()
        return res

    per_obj = []
    tot_nme = tot_nmv = tot_bvh = tot_cop = 0
    for o in targets:
        ev = o.evaluated_get(deps)
        mesh = ev.to_mesh()
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bm.transform(o.matrix_world)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
        r = check_mesh_validity(bm)
        bm.free()
        ev.to_mesh_clear()
        tot_nme += r["non_manifold_edges"]
        tot_nmv += r["non_manifold_verts"]
        tot_bvh += r["bvh_self_intersections"]
        tot_cop += r["coplanar_overlaps"]
        if r["non_manifold_edges"] or r["non_manifold_verts"] or r["self_intersections"]:
            per_obj.append({"name": o.name, **r})
    return {
        "objects_checked": len(targets),
        "merged": False,
        "is_edge_manifold": tot_nme == 0,
        "is_vertex_manifold": tot_nmv == 0,
        "non_manifold_edges": tot_nme,
        "non_manifold_verts": tot_nmv,
        "bvh_self_intersections": tot_bvh,
        "coplanar_overlaps": tot_cop,
        "self_intersections": tot_bvh + tot_cop,
        "issues": per_obj[:16],
    }


def _audit_scene(
    *,
    check_clipping: bool = True,
    clip_depth_m: float = 0.08,
    strict_clipping: bool = False,
    strict_self_intersections: bool = False,
) -> dict[str, Any]:
    """<50ms deterministic pre-VLM geometric gate inside Blender.

    Audits edge-manifoldness (watertight), vertex-manifoldness (pinch vertices),
    intra-mesh & cross-object self-intersections / coplanar overlaps, inverted normals,
    floating islands, and BVHTree cross-part clipping.
    """
    t0 = time.perf_counter()
    deps = bpy.context.evaluated_depsgraph_get()
    objs = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE", "FONT")]
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    total_verts = 0
    total_tris = 0
    total_non_manifold_edges = 0
    total_non_manifold_verts = 0
    total_bvh_self_int = 0
    total_intra_coplanar = 0
    vertex_manifold_objs = 0
    non_manifold_objs = []
    mesh_validity_issues = []
    auto_fixed = []
    boxes = []
    bvhs: list[BVHTree | None] = []
    world_face_records: list[tuple[int, int, Vector, Vector, list[Vector]]] = []

    for obj_idx, o in enumerate(objs):
        ev = o.evaluated_get(deps)
        mesh = ev.to_mesh()
        mesh.calc_loop_triangles()
        total_verts += len(mesh.vertices)
        total_tris += len(mesh.loop_triangles)
        bm = bmesh.new()
        bm.from_mesh(mesh)
        bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)

        bad_edges = sum(1 for e in bm.edges if not e.is_manifold)
        if bad_edges == 0 and len(bm.faces) >= 4:
            # Zero-token auto-repair of inverted normals on closed meshes
            try:
                if bm.calc_volume(signed=True) < -1e-6 and o.type == "MESH" and len(o.modifiers) == 0:
                    bm_live = bmesh.new()
                    bm_live.from_mesh(o.data)
                    bmesh.ops.recalc_face_normals(bm_live, faces=bm_live.faces)
                    bm_live.to_mesh(o.data)
                    bm_live.free()
                    o.data.update()
                    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
                    auto_fixed.append(f"recalc_normals:{o.name}")
            except Exception:
                pass

        bm.transform(o.matrix_world)
        bm.normal_update()
        bvh = BVHTree.FromBMesh(bm, epsilon=0.0) if len(bm.faces) > 0 else None
        validity = check_mesh_validity(bm, bvh=bvh, check_coplanar=True)
        bvhs.append(bvh)

        total_non_manifold_edges += validity["non_manifold_edges"]
        total_non_manifold_verts += validity["non_manifold_verts"]
        total_bvh_self_int += validity["bvh_self_intersections"]
        total_intra_coplanar += validity["coplanar_overlaps"]
        if validity["non_manifold_verts"] == 0:
            vertex_manifold_objs += 1

        if validity["non_manifold_edges"] > 0:
            non_manifold_objs.append({
                "name": o.name,
                "non_manifold_edges": validity["non_manifold_edges"],
                "non_manifold_verts": validity["non_manifold_verts"],
            })
        if (
            validity["non_manifold_edges"] > 0
            or validity["non_manifold_verts"] > 0
            or validity["self_intersections"] > 0
        ):
            mesh_validity_issues.append({
                "name": o.name,
                "non_manifold_edges": validity["non_manifold_edges"],
                "non_manifold_verts": validity["non_manifold_verts"],
                "bvh_self_intersections": validity["bvh_self_intersections"],
                "coplanar_overlaps": validity["coplanar_overlaps"],
                "self_intersections": validity["self_intersections"],
            })

        # Collect world-space faces for fast cross-object same-normal coplanar overlap check
        if check_clipping and len(bm.faces) > 0:
            for f in bm.faces:
                if f.calc_area() >= 1e-7:
                    world_face_records.append((
                        obj_idx,
                        f.index,
                        f.normal.copy(),
                        f.calc_center_median(),
                        [v.co.copy() for v in f.verts],
                    ))

        bm.free()
        ev.to_mesh_clear()

        omin = Vector((1e9, 1e9, 1e9))
        omax = Vector((-1e9, -1e9, -1e9))
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            omin.x, omin.y, omin.z = min(omin.x, wc.x), min(omin.y, wc.y), min(omin.z, wc.z)
            omax.x, omax.y, omax.z = max(omax.x, wc.x), max(omax.y, wc.y), max(omax.z, wc.z)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
        boxes.append((o.name, omin, omax))

    # Fast AABB connectivity graph + exact BVHTree cross-part clipping detection
    n = len(boxes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    eps = 0.03
    clip_pairs = []
    severe_clips = []
    for i in range(n):
        nm_a, a0, a1 = boxes[i]
        base_a = nm_a.split("__")[0]
        for j in range(i + 1, n):
            nm_b, b0, b1 = boxes[j]
            if (a0.x - eps <= b1.x and a1.x + eps >= b0.x and
                a0.y - eps <= b1.y and a1.y + eps >= b0.y and
                a0.z - eps <= b1.z and a1.z + eps >= b0.z):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
                # Skip sibling instances from the same mirror/radial_array family
                if check_clipping and base_a != nm_b.split("__")[0] and bvhs[i] is not None and bvhs[j] is not None:
                    ox = min(a1.x, b1.x) - max(a0.x, b0.x)
                    oy = min(a1.y, b1.y) - max(a0.y, b0.y)
                    oz = min(a1.z, b1.z) - max(a0.z, b0.z)
                    min_ov = min(ox, oy, oz)
                    if min_ov > 0.006:
                        pairs = bvhs[i].overlap(bvhs[j])
                        if len(pairs) >= 4:
                            rec = {
                                "a": nm_a,
                                "b": nm_b,
                                "tri_pairs": len(pairs),
                                "min_overlap_m": round(float(min_ov), 3),
                            }
                            clip_pairs.append(rec)
                            if min_ov >= clip_depth_m:
                                severe_clips.append(rec)

    # Cross-object same-normal coplanar overlap detection (e.g. pier coping corners Z-fighting)
    cross_coplanar_counts: dict[tuple[int, int], int] = {}
    if check_clipping and len(world_face_records) >= 2:
        for oa, _fa, ob, _fb in _detect_coplanar_overlaps_from_faces(world_face_records):
            if oa != ob:
                key = (oa, ob) if oa < ob else (ob, oa)
                cross_coplanar_counts[key] = cross_coplanar_counts.get(key, 0) + 1
    coplanar_overlap_pairs = [
        {"a": boxes[i][0], "b": boxes[j][0], "face_pairs": cnt}
        for (i, j), cnt in sorted(cross_coplanar_counts.items(), key=lambda kv: kv[1], reverse=True)
    ]
    total_cross_coplanar = sum(cross_coplanar_counts.values())
    total_coplanar_overlaps = total_intra_coplanar + total_cross_coplanar
    total_self_intersections = total_bvh_self_int + total_coplanar_overlaps

    comps: dict[int, list[str]] = {}
    for i, (nm, _, _) in enumerate(boxes):
        comps.setdefault(find(i), []).append(nm)
    largest = max((len(v) for v in comps.values()), default=0)
    floating = [v for v in comps.values() if len(v) < largest] if len(comps) > 1 else []

    clip_pairs.sort(key=lambda r: (r["min_overlap_m"], r["tri_pairs"]), reverse=True)
    severe_clips.sort(key=lambda r: (r["min_overlap_m"], r["tri_pairs"]), reverse=True)

    passed = len(non_manifold_objs) == 0 and len(floating) == 0 and n > 0
    if strict_clipping and len(severe_clips) > 0:
        passed = False
    if strict_self_intersections and (total_self_intersections > 0 or total_non_manifold_verts > 0):
        passed = False

    return {
        "passed": passed,
        "objects": n,
        "verts": total_verts,
        "tris": total_tris,
        "bounds_zup": [[round(mn.x, 3), round(mn.y, 3), round(mn.z, 3)], [round(mx.x, 3), round(mx.y, 3), round(mx.z, 3)]] if n else [[0, 0, 0], [0, 0, 0]],
        "watertight_objects": n - len(non_manifold_objs),
        "vertex_manifold_objects": vertex_manifold_objs,
        "non_manifold_edges": total_non_manifold_edges,
        "non_manifold_verts": total_non_manifold_verts,
        "self_intersections": total_self_intersections,
        "bvh_self_intersections": total_bvh_self_int,
        "coplanar_overlaps": total_coplanar_overlaps,
        "coplanar_overlap_pairs": coplanar_overlap_pairs[:16],
        "mesh_validity_issues": mesh_validity_issues[:16],
        "non_manifold_objects": non_manifold_objs[:10],
        "connected_components": len(comps),
        "floating_islands": floating[:10],
        "clip_pairs": clip_pairs[:16],
        "severe_clips": severe_clips[:10],
        "auto_fixed": auto_fixed,
        "audit_ms": round((time.perf_counter() - t0) * 1000.0, 1),
    }


def _unwrap_uvs(angle_limit_deg: float = 52.0, island_margin: float = 0.008) -> dict[str, Any]:
    """Seam-aware Blender-native global UV unwrap across all scene meshes (for `--uv-mode preserve`)."""
    t0 = time.perf_counter()
    meshes = _convert_all_to_mesh()
    for obj in meshes:
        if obj.modifiers:
            _bake_modifiers_to_mesh(obj)
        if not obj.data.uv_layers:
            obj.data.uv_layers.new(name="UVMap")
    if not meshes:
        return {"objects": 0, "uv_sec": 0.0}

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = meshes[0]
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(
        angle_limit=math.radians(float(angle_limit_deg)),
        island_margin=float(island_margin),
        scale_to_bounds=False,
    )
    try:
        bpy.ops.uv.pack_islands(rotate=True, scale=True, margin=float(island_margin))
    except Exception:
        pass
    bpy.ops.object.mode_set(mode="OBJECT")
    return {
        "objects": len(meshes),
        "uv_sec": round(time.perf_counter() - t0, 3),
    }


def _bake_pbr_maps(
    out_dir: str,
    *,
    size: int = 1024,
    samples: int = 16,
    margin_px: int = 16,
    maps: list[str] | None = None,
    reuse_uv: bool = False,
) -> dict[str, Any]:
    """Bake Cycles raytraced cavity AO and tangent-space Normal maps onto the scene's UV0 atlas."""
    t0 = time.perf_counter()
    req_maps = [str(m).lower() for m in (maps or ["ao", "normal"])]
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    needs_uv = (not reuse_uv) or (not meshes) or any(not o.data.uv_layers for o in meshes)
    uv_info = _unwrap_uvs() if needs_uv else {"objects": len(meshes), "uv_sec": 0.0, "reused": True}
    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    if not meshes:
        return {"files": {}, "bake_sec": 0.0}

    scene = bpy.context.scene
    dev = _configure_cycles_device(scene)
    scene.cycles.samples = int(samples)
    scene.render.bake.margin = int(margin_px)
    scene.render.bake.use_clear = True

    # Ensure every mesh has a material with an active Image Texture bake target node
    baked_files: dict[str, str] = {}

    bpy.ops.object.select_all(action="DESELECT")
    for obj in meshes:
        obj.select_set(True)
        if not obj.data.materials:
            obj.data.materials.append(_ensure_material("__coevo_bake_default"))
    bpy.context.view_layer.objects.active = meshes[0]

    for mtype in req_maps:
        if mtype not in ("ao", "normal"):
            continue
        img = bpy.data.images.new(name=f"__coevo_bake_{mtype}", width=int(size), height=int(size), alpha=False)
        if mtype == "normal":
            try:
                img.colorspace_settings.name = "Non-Color"
            except Exception:
                pass
        temp_nodes = []
        seen_mats = set()
        for obj in meshes:
            for mat in obj.data.materials:
                if mat is None or mat.name in seen_mats:
                    continue
                seen_mats.add(mat.name)
                mat.use_nodes = True
                nt = mat.node_tree
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.image = img
                nt.nodes.active = tn
                temp_nodes.append((nt, tn))

        bake_kind = "AO" if mtype == "ao" else "NORMAL"
        bpy.ops.object.bake(type=bake_kind)
        fp = out_p / f"{mtype}.png"
        img.filepath_raw = str(fp)
        img.file_format = "PNG"
        img.save()
        baked_files[mtype] = str(fp)

        for nt, tn in temp_nodes:
            nt.nodes.remove(tn)
        bpy.data.images.remove(img)

    return {
        "device": dev,
        "size": int(size),
        "uv": uv_info,
        "files": baked_files,
        "bake_sec": round(time.perf_counter() - t0, 3),
    }


def _configure_cycles_device(scene, allow_gpu: bool | None = None) -> str:
    import os
    scene.render.engine = "CYCLES"
    use_gpu = allow_gpu if allow_gpu is not None else (os.environ.get("COEVOLUTION_CYCLES_GPU") == "1")
    if use_gpu:
        prefs = bpy.context.preferences.addons["cycles"].preferences
        for backend in ("OPTIX", "CUDA", "HIP", "METAL"):
            try:
                prefs.compute_device_type = backend
                prefs.get_devices()
                gpu_devs = [d for d in prefs.devices if d.type == backend]
                if gpu_devs:
                    for d in prefs.devices:
                        d.use = (d.type == backend)
                    scene.cycles.device = "GPU"
                    return backend
            except Exception:
                continue
    scene.cycles.device = "CPU"
    return "CPU"


def _get_state_digest() -> dict[str, Any]:
    """Return a compact (~12 tokens/part) tabular scene digest for low-token VLM delta sculpting."""
    objs = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE", "FONT")]
    rows = []
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        omin = Vector((1e9, 1e9, 1e9))
        omax = Vector((-1e9, -1e9, -1e9))
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            omin.x, omin.y, omin.z = min(omin.x, wc.x), min(omin.y, wc.y), min(omin.z, wc.z)
            omax.x, omax.y, omax.z = max(omax.x, wc.x), max(omax.y, wc.y), max(omax.z, wc.z)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
        mat_name = o.data.materials[0].name if getattr(o.data, "materials", None) and o.data.materials[0] else "default"
        rows.append(
            f"{o.name} | bmin=[{omin.x:.2f},{omin.y:.2f},{omin.z:.2f}] bmax=[{omax.x:.2f},{omax.y:.2f},{omax.z:.2f}] | {mat_name}"
        )
    header = f"PARTS (Z-up m, -Y front, count={len(objs)}, bounds=[{mn.x:.2f},{mn.y:.2f},{mn.z:.2f}]..[{mx.x:.2f},{mx.y:.2f},{mx.z:.2f}]):" if objs else "PARTS (empty):"
    return {
        "objects": len(objs),
        "bounds_zup": [[round(mn.x, 3), round(mn.y, 3), round(mn.z, 3)], [round(mx.x, 3), round(mx.y, 3), round(mx.z, 3)]] if objs else [[0, 0, 0], [0, 0, 0]],
        "digest": "\n".join([header] + rows[:48]),
    }


def _render_cycles(
    out_path: str,
    size: int = 960,
    samples: int = 48,
    views: list[list[float]] | None = None,
    clay_override: bool = False,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    scene = bpy.context.scene
    device_used = _configure_cycles_device(scene)
    scene.cycles.samples = int(samples)
    scene.cycles.use_adaptive_sampling = True
    scene.cycles.adaptive_threshold = 0.035
    scene.cycles.use_denoising = True
    try:
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.cycles.denoising_use_gpu = (device_used != "CPU")
    except Exception:
        pass
    scene.cycles.max_bounces = 6
    scene.cycles.diffuse_bounces = 3
    scene.cycles.glossy_bounces = 3
    scene.cycles.transmission_bounces = 4
    try:
        scene.render.use_persistent_data = True
    except Exception:
        pass
    scene.render.resolution_x = int(size)
    scene.render.resolution_y = int(size)
    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except Exception:
        pass

    objs = [o for o in bpy.context.scene.objects if o.type in ("MESH", "CURVE", "FONT")]
    mn = Vector((1e9, 1e9, 1e9))
    mx = Vector((-1e9, -1e9, -1e9))
    for o in objs:
        for c in o.bound_box:
            wc = o.matrix_world @ Vector(c)
            mn.x, mn.y, mn.z = min(mn.x, wc.x), min(mn.y, wc.y), min(mn.z, wc.z)
            mx.x, mx.y, mx.z = max(mx.x, wc.x), max(mx.y, wc.y), max(mx.z, wc.z)
    center = (mn + mx) * 0.5
    radius = max(0.5, (mx - mn).length * 0.5)

    # Temporary studio rig (removed after render so scene geometry stays pure!)
    tmp_objs = []
    world = bpy.data.worlds.new("__coevo_studio_world")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.08, 0.09, 0.11, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    bpy.ops.mesh.primitive_circle_add(vertices=64, radius=radius * 8.0, fill_type="NGON", location=(center.x, center.y, mn.z - 0.005))
    gnd = bpy.context.active_object
    gnd.is_shadow_catcher = True
    tmp_objs.append(gnd)

    def add_area(nm, loc, energy, sz, col):
        ld = bpy.data.lights.new(nm, type="AREA")
        ld.energy = energy
        ld.size = sz
        ld.color = col
        lo = bpy.data.objects.new(nm, ld)
        bpy.context.collection.objects.link(lo)
        lo.location = Vector(loc)
        lo.rotation_euler = (center - lo.location).to_track_quat("-Z", "Y").to_euler()
        tmp_objs.append(lo)

    scale_e = (radius / 4.0) ** 2
    add_area("__key", center + Vector((radius * 1.8, -radius * 2.2, radius * 2.0)), 1800 * scale_e, radius * 1.2, (1.0, 0.95, 0.88))
    add_area("__fill", center + Vector((-radius * 2.0, -radius * 1.4, radius * 1.0)), 650 * scale_e, radius * 1.6, (0.82, 0.90, 1.0))
    add_area("__rim", center + Vector((-radius * 1.0, radius * 2.4, radius * 1.8)), 1100 * scale_e, radius * 1.0, (0.95, 0.98, 1.0))

    cdata = bpy.data.cameras.new("__coevo_cam")
    cdata.lens = 50.0
    cobj = bpy.data.objects.new("__coevo_cam", cdata)
    bpy.context.collection.objects.link(cobj)
    scene.camera = cobj
    tmp_objs.append(cobj)

    clay_mat = None
    prev_override = scene.view_layers[0].material_override if scene.view_layers else None
    if clay_override and scene.view_layers:
        clay_mat = _ensure_material("__coevo_neutral_clay", {"rgba": [0.74, 0.72, 0.69, 1.0], "metallic": 0.0, "roughness": 0.60})
        scene.view_layers[0].material_override = clay_mat

    dist = radius * 2.85
    out_files = []
    if views:
        out_dir = Path(out_path)
        out_dir.mkdir(parents=True, exist_ok=True)
        for idx, vdir in enumerate(views):
            v = Vector((float(vdir[0]), float(vdir[1]), float(vdir[2]))).normalized()
            cobj.location = center + v * dist
            cobj.rotation_euler = (center - cobj.location).to_track_quat("-Z", "Y").to_euler()
            fp = out_dir / f"view_{idx}.png"
            scene.render.filepath = str(fp)
            bpy.ops.render.render(write_still=True)
            out_files.append(str(fp))
    else:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        cobj.location = center + Vector((dist * 0.62, -dist * 0.72, dist * 0.36))
        cobj.rotation_euler = (center - cobj.location).to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        out_files.append(str(out_path))

    if clay_override and scene.view_layers:
        scene.view_layers[0].material_override = prev_override
    if clay_mat is not None:
        bpy.data.materials.remove(clay_mat, do_unlink=True)
    for to in tmp_objs:
        bpy.data.objects.remove(to, do_unlink=True)
    bpy.data.worlds.remove(world, do_unlink=True)
    return {
        "device": device_used,
        "files": out_files,
        "render_sec": round(time.perf_counter() - t0, 3),
    }


def _export_glb(out_path: str) -> dict[str, Any]:
    t0 = time.perf_counter()
    meshes = _convert_all_to_mesh()
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.export_scene.gltf(
        filepath=str(out),
        export_format="GLB",
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_vertex_color="NONE",
        export_materials="EXPORT",
    )
    return {
        "path": str(out),
        "objects": len(meshes),
        "glb_kb": round(out.stat().st_size / 1024.0, 1),
        "export_sec": round(time.perf_counter() - t0, 3),
    }


def _handle_request(req: dict[str, Any], materials: dict[str, Any]) -> dict[str, Any]:
    cmd = str(req.get("cmd", ""))
    if cmd == "ping":
        dev = _configure_cycles_device(bpy.context.scene)
        return {"ok": True, "blender_version": bpy.app.version_string, "cycles_device": dev}

    if cmd == "reset_scene":
        _clear_scene()
        materials.clear()
        for mname, mspec in (req.get("materials") or {}).items():
            materials[mname] = _ensure_material(mname, mspec)
        return {"ok": True, "materials": list(materials.keys())}

    if cmd == "build_scene":
        t0 = time.perf_counter()
        _clear_scene()
        materials.clear()
        for mname, mspec in (req.get("materials") or {}).items():
            materials[mname] = _ensure_material(mname, mspec)
        count = 0
        for pspec in req.get("parts") or []:
            count += len(_build_part_spec(pspec, materials))
        for bop in req.get("booleans") or []:
            _apply_boolean_on_target(str(bop["target"]), str(bop.get("op", "carve")), bop["cutter"], materials)
        return {"ok": True, "objects_created": count, "build_sec": round(time.perf_counter() - t0, 3)}

    if cmd == "patch_scene":
        t0 = time.perf_counter()
        for mname, mspec in (req.get("materials") or {}).items():
            materials[mname] = _ensure_material(mname, mspec)
        removed = 0
        added = 0
        booleans_applied = 0
        for pid in req.get("delete") or []:
            removed += _delete_part_by_prefix(str(pid))
        for pspec in req.get("upsert") or []:
            pid = str(pspec.get("id") or pspec.get("label") or "")
            if pid:
                removed += _delete_part_by_prefix(pid)
            added += len(_build_part_spec(pspec, materials))
        for bop in req.get("booleans") or []:
            if _apply_boolean_on_target(str(bop["target"]), str(bop.get("op", "carve")), bop["cutter"], materials):
                booleans_applied += 1
        return {
            "ok": True,
            "removed": removed,
            "added": added,
            "booleans_applied": booleans_applied,
            "patch_sec": round(time.perf_counter() - t0, 3),
        }

    if cmd == "apply_operations":
        t0 = time.perf_counter()
        _clear_scene()
        materials.clear()
        base_glb = req.get("base_glb")
        if base_glb and Path(base_glb).exists():
            bpy.ops.import_scene.gltf(filepath=str(base_glb))
        applied = 0
        skipped = 0
        log = []
        for idx, op in enumerate(req.get("operations") or []):
            kind = str(op.get("op", "union")).lower()
            try:
                if kind in ("union", "add"):
                    _build_part_spec(dict(op, id=op.get("label") or f"op_{idx}"), materials)
                    applied += 1
                    log.append({"index": idx, "op": kind, "status": "applied", "label": op.get("label", "")})
                elif kind in ("carve", "difference"):
                    # Apply Boolean Difference against overlapping existing mesh objects
                    mesh_targets = [o.name for o in bpy.context.scene.objects if o.type == "MESH"]
                    hit = False
                    for tname in mesh_targets:
                        if _apply_boolean_on_target(tname, "carve", op, materials):
                            hit = True
                    applied += 1 if hit else 0
                    skipped += 0 if hit else 1
                    log.append({"index": idx, "op": kind, "status": "applied" if hit else "skipped", "label": op.get("label", "")})
                elif kind == "subdivide":
                    lvl = min(2, max(1, int(op.get("levels", 1))))
                    for o in bpy.context.scene.objects:
                        if o.type == "MESH":
                            sub = o.modifiers.new("Subsurf", "SUBSURF")
                            sub.levels = lvl
                            sub.render_levels = lvl
                            _bake_modifiers_to_mesh(o)
                    applied += 1
                    log.append({"index": idx, "op": kind, "status": "applied", "label": op.get("label", "")})
                elif kind == "smooth_fwn":
                    for o in bpy.context.scene.objects:
                        if o.type == "MESH":
                            _shade_smooth_weighted(o)
                    applied += 1
                    log.append({"index": idx, "op": kind, "status": "applied", "label": op.get("label", "")})
                else:
                    skipped += 1
                    log.append({"index": idx, "op": kind, "status": "skipped", "error": f"unsupported op {kind}"})
            except Exception as exc:
                skipped += 1
                log.append({"index": idx, "op": kind, "status": "skipped", "error": str(exc)})
        out_glb = req.get("out_glb")
        exp = _export_glb(str(out_glb)) if out_glb else {}
        return {
            "ok": True,
            "operations_applied": applied,
            "operations_skipped": skipped,
            "log": log,
            "export": exp,
            "elapsed_sec": round(time.perf_counter() - t0, 3),
        }

    if cmd == "audit_scene":
        return {
            "ok": True,
            **_audit_scene(
                check_clipping=bool(req.get("check_clipping", True)),
                clip_depth_m=float(req.get("clip_depth_m", 0.08)),
                strict_clipping=bool(req.get("strict_clipping", False)),
                strict_self_intersections=bool(req.get("strict_self_intersections", False)),
            ),
        }

    if cmd == "check_mesh_validity":
        return {
            "ok": True,
            **_check_scene_mesh_validity(
                object_name=req.get("object_name"),
                merge_scene=bool(req.get("merge_scene", False)),
            ),
        }

    if cmd == "get_state_digest":
        return {"ok": True, **_get_state_digest()}

    if cmd == "unwrap_uvs":
        return {
            "ok": True,
            **_unwrap_uvs(
                angle_limit_deg=float(req.get("angle_limit_deg", 52.0)),
                island_margin=float(req.get("island_margin", 0.008)),
            ),
        }

    if cmd == "bake_pbr_maps":
        return {
            "ok": True,
            **_bake_pbr_maps(
                str(req["out_dir"]),
                size=int(req.get("size", 1024)),
                samples=int(req.get("samples", 16)),
                margin_px=int(req.get("margin_px", 16)),
                maps=req.get("maps"),
                reuse_uv=bool(req.get("reuse_uv", False)),
            ),
        }

    if cmd == "save_snapshot":
        snap_path = Path(str(req["path"]))
        snap_path.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.wm.save_as_mainfile(filepath=str(snap_path), compress=True, copy=True)
        return {"ok": True, "path": str(snap_path)}

    if cmd == "restore_snapshot":
        snap_path = Path(str(req["path"]))
        if not snap_path.exists():
            return {"ok": False, "error": f"Snapshot not found: {snap_path}"}
        bpy.ops.wm.open_mainfile(filepath=str(snap_path))
        materials.clear()
        for m in bpy.data.materials:
            materials[m.name] = m
        return {"ok": True, "path": str(snap_path), "objects": len(bpy.context.scene.objects)}

    if cmd == "export_glb":
        return {"ok": True, **_export_glb(str(req["out_path"]))}

    if cmd == "render_cycles":
        return {
            "ok": True,
            **_render_cycles(
                str(req["out_path"]),
                size=int(req.get("size", 960)),
                samples=int(req.get("samples", 48)),
                views=req.get("views"),
                clay_override=bool(req.get("clay_override", False)),
            ),
        }

    if cmd == "shutdown":
        return {"ok": True, "shutdown": True}

    return {"ok": False, "error": f"Unknown command: {cmd}"}


def main() -> None:
    materials: dict[str, Any] = {}
    _emit({"ok": True, "ready": True, "blender_version": bpy.app.version_string})
    for raw in sys.stdin:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            resp = _handle_request(req, materials)
        except Exception as exc:
            resp = {"ok": False, "error": str(exc), "traceback": traceback.format_exc()[-1200:]}
        _emit(resp)
        if resp.get("shutdown"):
            break


if __name__ == "__main__":
    main()

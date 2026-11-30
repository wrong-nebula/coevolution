#!/usr/bin/env python3
"""Step 5A: Generate the full-bleed sloping Swiss Alpine hillside terrain + ALL VLM-detected
site features (curved cobbled Y-fork roads + kerbstones, dry-stone walls, timber fences,
glacial granite boulders, and micro-props) directly from `village_manifest.json`, AND assemble
all 5 evolved buildings at their exact `(x, y, z_ground, yaw)` coordinates into:
  - public/village-aerial/terrain.glb
  - public/village-aerial/village_assembled_gen0.glb
  - public/village-aerial/village_assembled_gen1.glb
  - public/village-aerial/village_assembled_gen2.glb
"""
from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from site_layout_harness import (
    filter_road_kerbstones,
    is_point_inside_any_building,
    is_point_inside_any_road,
    validate_and_clean_manifest,
)

ROOT = Path(__file__).resolve().parent.parent.parent
PUB = ROOT / "public/village-aerial"


class MeshBuilder:
    """Simple Y-up indexed triangle mesh builder grouped by material name."""

    def __init__(self):
        self.groups: dict[str, tuple[list[list[float]], list[list[int]]]] = {}

    def _grp(self, mat: str):
        if mat not in self.groups:
            self.groups[mat] = ([], [])
        return self.groups[mat]

    def add_quad(self, mat: str, p0, p1, p2, p3):
        verts, tris = self._grp(mat)
        i = len(verts)
        verts.extend([list(p0), list(p1), list(p2), list(p3)])
        tris.append([i, i + 1, i + 2])
        tris.append([i, i + 2, i + 3])

    def add_tri(self, mat: str, p0, p1, p2):
        verts, tris = self._grp(mat)
        i = len(verts)
        verts.extend([list(p0), list(p1), list(p2)])
        tris.append([i, i + 1, i + 2])

    def add_box(self, mat: str, center_xyz, size_xyz, yaw_rad: float = 0.0):
        """Add an oriented box in Z-up world coords (converted to Y-up inside)."""
        cx, cy, cz = center_xyz
        sx, sy, sz = size_xyz[0] * 0.5, size_xyz[1] * 0.5, size_xyz[2] * 0.5
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        local = [
            (-sx, -sy, -sz), (sx, -sy, -sz), (sx, sy, -sz), (-sx, sy, -sz),
            (-sx, -sy, sz), (sx, -sy, sz), (sx, sy, sz), (-sx, sy, sz),
        ]
        pts = []
        for lx, ly, lz in local:
            wx = cx + lx * ca - ly * sa
            wy = cy + lx * sa + ly * ca
            wz = cz + lz
            pts.append([wx, wz, -wy])  # Z-up -> Y-up
        faces = [
            (0, 3, 2, 1), (4, 5, 6, 7),
            (0, 1, 5, 4), (2, 3, 7, 6),
            (1, 2, 6, 5), (3, 0, 4, 7),
        ]
        for a, b, c, d in faces:
            self.add_quad(mat, pts[a], pts[b], pts[c], pts[d])

    def add_beam(self, mat: str, p0_xyz, p1_xyz, width: float, height: float):
        """Add a 3D oriented timber beam between two Z-up world endpoints."""
        x0, y0, z0 = p0_xyz
        x1, y1, z1 = p1_xyz
        dx, dy, dz = x1 - x0, y1 - y0, z1 - z0
        L = math.sqrt(dx * dx + dy * dy + dz * dz)
        if L < 1e-4:
            return
        tx, ty, tz = dx / L, dy / L, dz / L
        # Horizontal side vector perpendicular to beam and world Z
        hlen = math.hypot(tx, ty)
        if hlen > 1e-4:
            sx, sy, sz = -ty / hlen, tx / hlen, 0.0
        else:
            sx, sy, sz = 1.0, 0.0, 0.0
        # Local up vector perpendicular to tangent and side
        ux = sy * tz - sz * ty
        uy = sz * tx - sx * tz
        uz = sx * ty - sy * tx
        hw, hh = width * 0.5, height * 0.5
        def to_yup(x, y, z):
            return [x, z, -y]
        ring0 = [
            to_yup(x0 - sx * hw - ux * hh, y0 - sy * hw - uy * hh, z0 - sz * hw - uz * hh),
            to_yup(x0 + sx * hw - ux * hh, y0 + sy * hw - uy * hh, z0 + sz * hw - uz * hh),
            to_yup(x0 + sx * hw + ux * hh, y0 + sy * hw + uy * hh, z0 + sz * hw + uz * hh),
            to_yup(x0 - sx * hw + ux * hh, y0 - sy * hw + uy * hh, z0 - sz * hw + uz * hh),
        ]
        ring1 = [
            to_yup(x1 - sx * hw - ux * hh, y1 - sy * hw - uy * hh, z1 - sz * hw - uz * hh),
            to_yup(x1 + sx * hw - ux * hh, y1 + sy * hw - uy * hh, z1 + sz * hw - uz * hh),
            to_yup(x1 + sx * hw + ux * hh, y1 + sy * hw + uy * hh, z1 + sz * hw + uz * hh),
            to_yup(x1 - sx * hw + ux * hh, y1 - sy * hw + uy * hh, z1 - sz * hw + uz * hh),
        ]
        self.add_quad(mat, ring0[0], ring0[3], ring0[2], ring0[1])
        self.add_quad(mat, ring1[0], ring1[1], ring1[2], ring1[3])
        for k in range(4):
            kn = (k + 1) % 4
            self.add_quad(mat, ring0[k], ring0[kn], ring1[kn], ring1[k])

    def add_pyramid_cap(self, mat: str, cx: float, cy: float, z_base: float, w_base: float, h_cap: float, yaw_rad: float = 0.0):
        """Add a chamfered pyramidal post cap in Z-up world coords."""
        hw = w_base * 0.5
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        corners = []
        for lx, ly in ((-hw, -hw), (hw, -hw), (hw, hw), (-hw, hw)):
            wx = cx + lx * ca - ly * sa
            wy = cy + lx * sa + ly * ca
            corners.append([wx, z_base, -wy])
        apex = [cx, z_base + h_cap, -cy]
        self.add_quad(mat, corners[0], corners[3], corners[2], corners[1])
        for k in range(4):
            kn = (k + 1) % 4
            self.add_tri(mat, corners[k], corners[kn], apex)

    def add_cylinder_z(self, mat: str, cx: float, cy: float, z0: float, z1: float, radius: float, sides: int = 14):
        top_c = [cx, z1, -cy]
        bot_c = [cx, z0, -cy]
        ring_t, ring_b = [], []
        for k in range(sides):
            ang = 2.0 * math.pi * k / sides
            wx = cx + radius * math.cos(ang)
            wy = cy + radius * math.sin(ang)
            ring_t.append([wx, z1, -wy])
            ring_b.append([wx, z0, -wy])
        for k in range(sides):
            kn = (k + 1) % sides
            self.add_quad(mat, ring_b[k], ring_b[kn], ring_t[kn], ring_t[k])
            self.add_tri(mat, top_c, ring_t[k], ring_t[kn])
            self.add_tri(mat, bot_c, ring_b[kn], ring_b[k])

    def add_boulder(self, mat: str, cx: float, cy: float, cz: float, rx: float, ry: float, rz: float, seed: int):
        """Faceted organic glacial boulder (subdivided icosahedron with deterministic rock facets)."""
        phi = (1.0 + math.sqrt(5.0)) * 0.5
        base_v = np.array([
            [-1, phi, 0], [1, phi, 0], [-1, -phi, 0], [1, -phi, 0],
            [0, -1, phi], [0, 1, phi], [0, -1, -phi], [0, 1, -phi],
            [phi, 0, -1], [phi, 0, 1], [-phi, 0, -1], [-phi, 0, 1],
        ], dtype=np.float32)
        base_v /= np.linalg.norm(base_v, axis=1, keepdims=True)
        faces = [
            (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
            (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
            (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
            (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
        ]
        rng = np.random.default_rng(seed)
        scales = rng.uniform(0.76, 1.22, size=(len(base_v), 1))
        pts = base_v * scales
        # Flatten underside slightly so boulder seats naturally into pasture slope
        pts[:, 2] = np.where(pts[:, 2] < -0.3, pts[:, 2] * 0.65, pts[:, 2])
        yaw = float(rng.uniform(0, 2 * math.pi))
        ca, sa = math.cos(yaw), math.sin(yaw)
        wpts = []
        for vx, vy, vz in pts:
            lx, ly, lz = vx * rx, vy * ry, vz * rz
            wx = cx + lx * ca - ly * sa
            wy = cy + lx * sa + ly * ca
            wz = cz + lz
            wpts.append([wx, wz, -wy])
        for a, b, c in faces:
            self.add_tri(mat, wpts[a], wpts[b], wpts[c])

    def to_glb(self, out_path: Path) -> int:
        gltf = {
            "asset": {"version": "2.0", "generator": "village-aerial-terrain"},
            "scene": 0,
            "scenes": [{"name": "terrain", "nodes": []}],
            "nodes": [],
            "meshes": [],
            "materials": [],
            "accessors": [],
            "bufferViews": [],
        }
        bin_chunks: list[bytes] = []
        byte_cursor = 0
        total_tris = 0

        for mat_name, (verts, tris) in self.groups.items():
            if not tris:
                continue
            v_arr = np.asarray(verts, dtype=np.float32)
            t_arr = np.asarray(tris, dtype=np.uint32)
            # Compute smooth/flat per-vertex normals
            p0 = v_arr[t_arr[:, 0]]
            p1 = v_arr[t_arr[:, 1]]
            p2 = v_arr[t_arr[:, 2]]
            fn = np.cross(p1 - p0, p2 - p0)
            n_arr = np.zeros_like(v_arr)
            np.add.at(n_arr, t_arr[:, 0], fn)
            np.add.at(n_arr, t_arr[:, 1], fn)
            np.add.at(n_arr, t_arr[:, 2], fn)
            ln = np.linalg.norm(n_arr, axis=1, keepdims=True)
            n_arr = np.where(ln > 1e-8, n_arr / np.maximum(ln, 1e-8), np.array([0, 1, 0], dtype=np.float32))

            idx_bytes = t_arr.ravel().tobytes()
            pos_bytes = v_arr.ravel().tobytes()
            nrm_bytes = n_arr.ravel().tobytes()

            def push_bv(data: bytes, target: int) -> int:
                nonlocal byte_cursor
                idx = len(gltf["bufferViews"])
                gltf["bufferViews"].append({
                    "buffer": 0,
                    "byteOffset": byte_cursor,
                    "byteLength": len(data),
                    "target": target,
                })
                bin_chunks.append(data)
                byte_cursor += len(data)
                if byte_cursor % 4 != 0:
                    pad = 4 - (byte_cursor % 4)
                    bin_chunks.append(b"\x00" * pad)
                    byte_cursor += pad
                return idx

            bv_idx = push_bv(idx_bytes, 34963)
            bv_pos = push_bv(pos_bytes, 34962)
            bv_nrm = push_bv(nrm_bytes, 34962)

            acc_idx = len(gltf["accessors"])
            gltf["accessors"].append({
                "bufferView": bv_idx, "componentType": 5125, "count": int(t_arr.size), "type": "SCALAR",
            })
            acc_pos = len(gltf["accessors"])
            gltf["accessors"].append({
                "bufferView": bv_pos, "componentType": 5126, "count": len(v_arr), "type": "VEC3",
                "min": [float(x) for x in v_arr.min(axis=0)],
                "max": [float(x) for x in v_arr.max(axis=0)],
            })
            acc_nrm = len(gltf["accessors"])
            gltf["accessors"].append({
                "bufferView": bv_nrm, "componentType": 5126, "count": len(n_arr), "type": "VEC3",
            })

            mat_idx = len(gltf["materials"])
            gltf["materials"].append({
                "name": mat_name,
                "pbrMetallicRoughness": {"baseColorFactor": [0.85, 0.83, 0.79, 1.0], "metallicFactor": 0.02, "roughnessFactor": 0.88},
            })
            mesh_idx = len(gltf["meshes"])
            gltf["meshes"].append({
                "name": f"mesh_{mat_name}",
                "primitives": [{
                    "attributes": {"POSITION": acc_pos, "NORMAL": acc_nrm},
                    "indices": acc_idx,
                    "material": mat_idx,
                }],
            })
            node_idx = len(gltf["nodes"])
            gltf["nodes"].append({"name": mat_name, "mesh": mesh_idx})
            gltf["scenes"][0]["nodes"].append(node_idx)
            total_tris += len(tris)

        write_glb(out_path, gltf, bin_chunks)
        return total_tris


def make_ground_fn(manifest: dict):
    """LibreTerrain-eroded (DepthPro2-fused hydraulic + thermal) alpine hillside heightfield
    with order-independent OBB level terrace pads guaranteed 0.0 mm floating under all buildings!"""
    buildings = manifest.get("buildings", [])
    b_pads = []
    for b in buildings:
        bx, by = float(b["world_pos_xy"][0]), float(b["world_pos_xy"][1])
        bz = float(b.get("z_ground", 0.0))
        fw, fl = float(b["footprint_w_l_h"][0]), float(b["footprint_w_l_h"][1])
        yaw = math.radians(float(b.get("yaw_deg", 0.0)))
        b_pads.append((bx, by, bz, fw * 0.5 + 1.05, fl * 0.5 + 1.05, math.cos(yaw), math.sin(yaw)))

    # Load LibreTerrain eroded heightfield if available (`public/village-aerial/libreterrain/terrain_eroded.ltbin`)
    lt_path = PUB / "libreterrain" / "terrain_eroded.ltbin"
    lt_grid = None
    lt_meta = None
    if lt_path.exists():
        raw = lt_path.read_bytes()
        gw, gh = struct.unpack_from("<II", raw, 0)
        lt_meta = list(struct.unpack_from("<4f", raw, 8))  # [x0, y0, sx, sy]
        lt_grid = np.frombuffer(raw, dtype=np.float32, offset=24, count=gw * gh).reshape((gh, gw))

    def sample_lt(x: float, y: float) -> float:
        x0, y0, sx, sy = lt_meta
        gh, gw = lt_grid.shape
        u = max(0.0, min(gw - 1.0001, (x - x0) / sx * (gw - 1)))
        v = max(0.0, min(gh - 1.0001, (y - y0) / sy * (gh - 1)))
        i0, j0 = int(u), int(v)
        fu, fv = u - i0, v - j0
        h00 = float(lt_grid[j0, i0])
        h10 = float(lt_grid[j0, i0 + 1])
        h01 = float(lt_grid[j0 + 1, i0])
        h11 = float(lt_grid[j0 + 1, i0 + 1])
        return (h00 * (1 - fu) + h10 * fu) * (1 - fv) + (h01 * (1 - fu) + h11 * fu) * fv

    def z_fn(x: float, y: float) -> float:
        if lt_grid is not None:
            z_nat = sample_lt(x, y)
        else:
            base = 0.095 * (y + 3.0) + 0.028 * x
            undul = 0.20 * math.sin(0.11 * x + 0.08 * y) * math.cos(0.09 * y - 0.06 * x)
            z_nat = base + undul

        # Order-independent normalized OBB terrace enforcement (0.0 mm floating guarantee!)
        w_sum = 0.0
        wz_sum = 0.0
        max_w = 0.0
        blend_span = 3.6
        for bx, by, bz, hx, hy, ca, sa in b_pads:
            dx, dy = x - bx, y - by
            lx = dx * ca + dy * sa
            ly = -dx * sa + dy * ca
            ox = max(0.0, abs(lx) - hx)
            oy = max(0.0, abs(ly) - hy)
            d_obb = math.hypot(ox, oy)
            if d_obb < blend_span:
                t = d_obb / blend_span
                w = 1.0 - (3.0 * t * t - 2.0 * t * t * t)
                if w > max_w:
                    max_w = w
                pw = 1e4 if d_obb <= 1e-4 else w * w
                w_sum += pw
                wz_sum += pw * bz
        if w_sum > 0.0:
            z_pad = wz_sum / w_sum
            return z_nat * (1.0 - max_w) + z_pad * max_w
        return z_nat

    return z_fn


def audit_terrain_seating(manifest: dict, z_fn) -> list[dict]:
    """Verify 0.0 mm floating gap under all 4 corners + 4 edge midpoints of every building footprint."""
    results = []
    for b in manifest.get("buildings", []):
        bx, by = float(b["world_pos_xy"][0]), float(b["world_pos_xy"][1])
        bz = float(b.get("z_ground", 0.0))
        fw, fl = float(b["footprint_w_l_h"][0]), float(b["footprint_w_l_h"][1])
        yaw = math.radians(float(b.get("yaw_deg", 0.0)))
        ca, sa = math.cos(yaw), math.sin(yaw)
        hx, hy = fw * 0.5 + 0.25, fl * 0.5 + 0.25
        samples = [
            (-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy),
            (0.0, -hy), (0.0, hy), (-hx, 0.0), (hx, 0.0), (0.0, 0.0),
        ]
        max_gap = 0.0
        min_tz = 1e9
        for lx, ly in samples:
            wx = bx + lx * ca - ly * sa
            wy = by + lx * sa + ly * ca
            tz = z_fn(wx, wy)
            min_tz = min(min_tz, tz)
            max_gap = max(max_gap, bz - tz)
        results.append({
            "id": b["id"],
            "z_ground": round(bz, 4),
            "min_terrain_z": round(min_tz, 4),
            "max_air_gap_mm": round(max(0.0, max_gap) * 1000.0, 2),
        })
    return results


def sample_polyline(pts: list[list[float]], step: float = 0.85) -> list[tuple[float, float]]:
    if len(pts) < 2:
        return [(float(p[0]), float(p[1])) for p in pts]
    out: list[tuple[float, float]] = []
    for i in range(len(pts) - 1):
        x0, y0 = float(pts[i][0]), float(pts[i][1])
        x1, y1 = float(pts[i + 1][0]), float(pts[i + 1][1])
        dist = math.hypot(x1 - x0, y1 - y0)
        n = max(1, int(math.ceil(dist / step)))
        for k in range(n):
            t = k / n
            out.append((x0 + (x1 - x0) * t, y0 + (y1 - y0) * t))
    out.append((float(pts[-1][0]), float(pts[-1][1])))
    return out


def catmull_rom_polyline(pts: list[list[float]], step: float = 0.45) -> list[tuple[float, float]]:
    """Smooth C1 centripetal Catmull-Rom spline resampling — eliminates sharp polygonal road kinks!"""
    raw = [(float(p[0]), float(p[1])) for p in pts]
    if len(raw) < 3:
        return sample_polyline(pts, step=step)
    # Reflect phantom endpoints for natural end tangents
    ext = [
        (2 * raw[0][0] - raw[1][0], 2 * raw[0][1] - raw[1][1]),
        *raw,
        (2 * raw[-1][0] - raw[-2][0], 2 * raw[-1][1] - raw[-2][1]),
    ]
    out: list[tuple[float, float]] = []
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]
        seg_d = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        n = max(3, int(math.ceil(seg_d / step)))
        for k in range(n):
            t = k / n
            t2 = t * t
            t3 = t2 * t
            x = 0.5 * (
                (2.0 * p1[0])
                + (-p0[0] + p2[0]) * t
                + (2.0 * p0[0] - 5.0 * p1[0] + 4.0 * p2[0] - p3[0]) * t2
                + (-p0[0] + 3.0 * p1[0] - 3.0 * p2[0] + p3[0]) * t3
            )
            y = 0.5 * (
                (2.0 * p1[1])
                + (-p0[1] + p2[1]) * t
                + (2.0 * p0[1] - 5.0 * p1[1] + 4.0 * p2[1] - p3[1]) * t2
                + (-p0[1] + 3.0 * p1[1] - 3.0 * p2[1] + p3[1]) * t3
            )
            out.append((x, y))
    out.append(raw[-1])
    return out


def build_terrain_glb(manifest: dict, report: dict) -> tuple[Path, int]:
    mb = MeshBuilder()
    z_fn = make_ground_fn(manifest)
    all_roads = manifest.get("roads", [])

    # 1. Wide, natural sloping Alpine hillside terrain mesh (56m x 52m, crisp 0.58m terrace resolution!)
    nx, ny = 96, 92
    xs = np.linspace(-28.0, 28.0, nx)
    ys = np.linspace(-24.0, 28.0, ny)
    grid = [[(float(x), float(y), z_fn(float(x), float(y))) for x in xs] for y in ys]

    for j in range(ny - 1):
        for i in range(nx - 1):
            x00, y00, z00 = grid[j][i]
            x10, y10, z10 = grid[j][i + 1]
            x11, y11, z11 = grid[j + 1][i + 1]
            x01, y01, z01 = grid[j + 1][i]
            # Y-up conversion: (x, z, -y)
            mb.add_quad(
                "terrain_pasture",
                [x00, z00, -y00], [x10, z10, -y10], [x11, z11, -y11], [x01, z01, -y01],
            )

    # 1B. Deep stone retaining foundation skirts beneath every building (-0.90m into hillside -> 0.0mm floating!)
    seating = audit_terrain_seating(manifest, z_fn)
    print("Terrain seating audit (pre-skirt):", json.dumps(seating))
    for b in manifest.get("buildings", []):
        bx, by = float(b["world_pos_xy"][0]), float(b["world_pos_xy"][1])
        bz = float(b.get("z_ground", 0.0))
        fw, fl = float(b["footprint_w_l_h"][0]), float(b["footprint_w_l_h"][1])
        yaw = math.radians(float(b.get("yaw_deg", 0.0)))
        skirt_h = 0.90
        mb.add_box(
            "foundation_stone",
            [bx, by, bz - skirt_h * 0.5 + 0.015],
            [fw + 0.24, fl + 0.24, skirt_h],
            yaw_rad=yaw,
        )

    # 2. Silky Catmull-Rom Spline Crowned Cobbled Lanes + Continuous Bevelled Granite Curbs + Y-Fork Plaza Fan
    for rd in manifest.get("roads", []):
        pts = catmull_rom_polyline(rd.get("polyline_world_xy", []), step=0.42)
        if len(pts) < 2:
            continue
        base_hw = float(rd.get("width_m", 3.6)) * 0.5
        is_cobble = rd.get("surface", "cobble") == "cobble"
        mat_rd = "road_cobble" if is_cobble else "terrain_gravel"

        # 5-point crowned cross-section (center crown -> shoulders -> recessed cobble gutter channels!)
        # Widen slightly around the central village Y-fork (y in [-5.5, +4.5]) for an authentic open square!
        n_pts = len(pts)
        strips: list[list[tuple[float, float, float]]] = [[] for _ in range(5)]
        curb_l_in, curb_l_out, curb_r_in, curb_r_out = [], [], [], []
        fracs = [-1.0, -0.76, 0.0, 0.76, 1.0]
        lifts = [0.022, 0.056, 0.072, 0.056, 0.022] if is_cobble else [0.008, 0.028, 0.036, 0.028, 0.008]

        for idx, (px, py) in enumerate(pts):
            if idx == 0:
                tx, ty = pts[1][0] - px, pts[1][1] - py
            elif idx == n_pts - 1:
                tx, ty = px - pts[idx - 1][0], py - pts[idx - 1][1]
            else:
                tx, ty = pts[idx + 1][0] - pts[idx - 1][0], pts[idx + 1][1] - pts[idx - 1][1]
            tl = max(1e-6, math.hypot(tx, ty))
            nx_v, ny_v = -ty / tl, tx / tl

            # Subtle natural plaza flare near the central Y-fork (x ~ 0, y ~ -1.5)
            d_plaza = math.hypot(px - 0.0, py + 1.5)
            plaza_flare = 0.85 * math.exp(-((d_plaza / 4.8) ** 2)) if (is_cobble and rd.get("id") == "main_lane") else 0.0
            hw = base_hw + plaza_flare

            for si, (fr, lf) in enumerate(zip(fracs, lifts)):
                sx = px + nx_v * (hw * fr)
                sy = py + ny_v * (hw * fr)
                strips[si].append((sx, sy, z_fn(sx, sy) + lf))

            if is_cobble:
                # Continuous bevelled stone curb profile along left (+n) & right (-n) edges
                curb_w = 0.18
                lx0, ly0 = px + nx_v * hw, py + ny_v * hw
                lx1, ly1 = px + nx_v * (hw + curb_w), py + ny_v * (hw + curb_w)
                rx0, ry0 = px - nx_v * hw, py - ny_v * hw
                rx1, ry1 = px - nx_v * (hw + curb_w), py - ny_v * (hw + curb_w)
                curb_l_in.append((lx0, ly0, z_fn(lx0, ly0) + 0.088))
                curb_l_out.append((lx1, ly1, z_fn(lx1, ly1) + 0.068))
                curb_r_in.append((rx0, ry0, z_fn(rx0, ry0) + 0.088))
                curb_r_out.append((rx1, ry1, z_fn(rx1, ry1) + 0.068))

        # Emit smooth crowned road surface quads (4 lateral strips)
        for idx in range(n_pts - 1):
            for si in range(4):
                a0, a1 = strips[si][idx], strips[si][idx + 1]
                b0, b1 = strips[si + 1][idx], strips[si + 1][idx + 1]
                mb.add_quad(
                    mat_rd,
                    [b0[0], b0[2], -b0[1]], [a0[0], a0[2], -a0[1]],
                    [a1[0], a1[2], -a1[1]], [b1[0], b1[2], -b1[1]],
                )

        # Emit smooth continuous mitered stone curbs (skipping Y-fork intersection interior!)
        if is_cobble:
            for side_in, side_out, flip in ((curb_l_in, curb_l_out, False), (curb_r_in, curb_r_out, True)):
                raw_segs = [(side_in[i], side_in[i + 1], i) for i in range(n_pts - 1)]
                kept, trimmed = filter_road_kerbstones(
                    rd.get("id", "road"), [(a, b) for a, b, _ in raw_segs], all_roads, inset=0.05
                )
                report["trimmed_junction_kerbs"] = report.get("trimmed_junction_kerbs", 0) + trimmed
                kept_set = {(round(a[0], 3), round(a[1], 3), round(b[0], 3), round(b[1], 3)) for a, b in kept}
                for i in range(n_pts - 1):
                    ai, bi = side_in[i], side_in[i + 1]
                    if (round(ai[0], 3), round(ai[1], 3), round(bi[0], 3), round(bi[1], 3)) not in kept_set:
                        continue
                    ao, bo = side_out[i], side_out[i + 1]
                    ai_b = (ai[0], ai[1], ai[2] - 0.14)
                    bi_b = (bi[0], bi[1], bi[2] - 0.14)
                    ao_b = (ao[0], ao[1], ao[2] - 0.14)
                    bo_b = (bo[0], bo[1], bo[2] - 0.14)
                    def yp(p): return [p[0], p[2], -p[1]]
                    if not flip:
                        # Top bevelled face + inner road-facing kerb cheek + outer turf cheek
                        mb.add_quad("kerb_limestone", yp(ai), yp(ao), yp(bo), yp(bi))
                        mb.add_quad("kerb_limestone", yp(ai_b), yp(ai), yp(bi), yp(bi_b))
                        mb.add_quad("kerb_limestone", yp(ao), yp(ao_b), yp(bo_b), yp(bo))
                    else:
                        mb.add_quad("kerb_limestone", yp(ao), yp(ai), yp(bi), yp(bo))
                        mb.add_quad("kerb_limestone", yp(ai), yp(ai_b), yp(bi_b), yp(bi))
                        mb.add_quad("kerb_limestone", yp(ao_b), yp(ao), yp(bo), yp(bo_b))

    def add_flagstone_grid(
        mat: str,
        cx: float,
        cy: float,
        width: float,
        length: float,
        yaw_rad: float,
        seed: int,
        slab_w: float = 0.65,
        slab_l: float = 0.55,
        joint: float = 0.022,
        thickness: float = 0.10,
        z_lift: float = 0.015,
    ):
        """Lay a running-bond grid of individual cut-flagstone paving slabs seated onto z_fn."""
        rng_f = np.random.default_rng(seed)
        ca, sa = math.cos(yaw_rad), math.sin(yaw_rad)
        n_rows = max(2, int(round(length / slab_l)))
        dy = length / n_rows
        n_cols = max(2, int(round(width / slab_w)))
        dx = width / n_cols
        for ri in range(n_rows):
            ly = -length * 0.5 + (ri + 0.5) * dy
            stagger = (dx * 0.5) if (ri % 2 == 1) else 0.0
            # Partition [-width/2, +width/2] into crisp running-bond slabs
            x_edges = [-width * 0.5]
            x_cur = -width * 0.5 + (stagger if stagger > 0.12 else dx)
            while x_cur < width * 0.5 - 0.12:
                x_edges.append(x_cur)
                x_cur += dx
            x_edges.append(width * 0.5)
            for ci in range(len(x_edges) - 1):
                xa, xb = x_edges[ci], x_edges[ci + 1]
                sw = xb - xa
                if sw <= joint + 0.05:
                    continue
                lx = 0.5 * (xa + xb)
                wx = cx + lx * ca - ly * sa
                wy = cy + lx * sa + ly * ca
                gz = z_fn(wx, wy)
                h_jit = float(rng_f.uniform(-0.004, 0.004))
                mb.add_box(
                    mat,
                    [wx, wy, gz + z_lift + h_jit],
                    [sw - joint, dy - joint, thickness],
                    yaw_rad=yaw_rad,
                )

    # 2B. Individual cut-flagstone stepping aprons connecting the cobbled lane to Chapel & Tavern entrances
    for ai, (fx, fy, fw, fl, fyaw) in enumerate((
        (-5.1, 9.5, 2.2, 3.2, math.radians(58)),   # Chapel entry flagstone path
        (5.5, 1.8, 2.4, 2.8, math.radians(-55)),   # Tavern entry flagstone apron
    )):
        add_flagstone_grid(
            "kerb_limestone", fx, fy, fw, fl, fyaw,
            seed=6400 + ai * 73, slab_w=0.65, slab_l=0.55, joint=0.022, thickness=0.10, z_lift=0.012,
        )

    # 3. Individual Coursed Dry-Stone Masonry Walls from manifest["walls"]
    all_buildings = manifest.get("buildings", [])
    for wi, wl in enumerate(manifest.get("walls", [])):
        raw_pts = wl.get("polyline_world_xy", [])
        if len(raw_pts) < 2:
            continue
        wh = float(wl.get("height_m", 1.0))
        wt = 0.46
        embed = 0.22
        joint_x = 0.014
        joint_z = 0.014
        n_courses = 4 if wh >= 0.95 else 3
        course_h = (wh + embed - joint_z * (n_courses - 1)) / n_courses
        rng_w = np.random.default_rng(7100 + wi * 97)

        for idx in range(len(raw_pts) - 1):
            x0, y0 = float(raw_pts[idx][0]), float(raw_pts[idx][1])
            x1, y1 = float(raw_pts[idx + 1][0]), float(raw_pts[idx + 1][1])
            seg_l = math.hypot(x1 - x0, y1 - y0)
            if seg_l < 0.20:
                continue
            tx, ty = (x1 - x0) / seg_l, (y1 - y0) / seg_l
            nx, ny = -ty, tx
            ang = math.atan2(ty, tx)

            # 3–4 staggered horizontal courses of individual dry-stone blocks
            for ci in range(n_courses):
                s = 0.0
                first_stone = True
                while s < seg_l - 0.05:
                    rem = seg_l - s
                    if first_stone and (ci % 2 == 1) and rem > 0.55:
                        target_l = float(rng_w.uniform(0.24, 0.38))
                    else:
                        target_l = float(rng_w.uniform(0.42, 0.78))
                    first_stone = False
                    if rem - target_l < 0.24:
                        actual_l = rem
                    else:
                        actual_l = min(target_l, rem)
                    blk_l = max(0.16, actual_l - joint_x)
                    sm = s + actual_l * 0.5
                    mx, my = x0 + tx * sm, y0 + ty * sm
                    gz0 = z_fn(x0 + tx * s, y0 + ty * s)
                    gz1 = z_fn(x0 + tx * (s + actual_l), y0 + ty * (s + actual_l))
                    gz_mid = z_fn(mx, my)

                    n_off = float(rng_w.uniform(-0.025, 0.025))
                    blk_t = wt + float(rng_w.uniform(-0.018, 0.022))
                    h_jit = float(rng_w.uniform(-0.008, 0.008))

                    if ci == 0:
                        z_bot = min(gz0, gz1, gz_mid) - embed
                    else:
                        z_bot = gz_mid - embed + ci * (course_h + joint_z)
                    z_top = gz_mid - embed + (ci + 1) * course_h + ci * joint_z + h_jit
                    blk_h = max(0.12, z_top - z_bot)

                    if not is_point_inside_any_building(mx, my, all_buildings, margin=0.65):
                        mb.add_box(
                            "wall_limestone",
                            [mx + nx * n_off, my + ny * n_off, 0.5 * (z_bot + z_top)],
                            [blk_l, blk_t, blk_h],
                            yaw_rad=ang,
                        )
                    s += actual_l

            # Individual overhanging rough-dressed limestone coping capstones along the wall crest
            s = 0.0
            while s < seg_l - 0.05:
                rem = seg_l - s
                target_l = float(rng_w.uniform(0.50, 0.74))
                actual_l = rem if (rem - target_l < 0.28) else min(target_l, rem)
                cap_l = max(0.22, actual_l - 0.018)
                sm = s + actual_l * 0.5
                mx, my = x0 + tx * sm, y0 + ty * sm
                gz_mid = z_fn(mx, my)
                cap_w = wt + 0.08 + float(rng_w.uniform(-0.010, 0.012))
                cap_h = 0.09 + float(rng_w.uniform(-0.005, 0.005))
                cap_z = gz_mid + wh + cap_h * 0.5 + 0.006
                if not is_point_inside_any_building(mx, my, all_buildings, margin=0.65):
                    mb.add_box("wall_limestone", [mx, my, cap_z], [cap_l, cap_w, cap_h], yaw_rad=ang)
                s += actual_l

    # 4. Hand-Crafted Alpine Split-Rail Timber Fences from manifest["fences"]
    for fi, fn in enumerate(manifest.get("fences", [])):
        pts = sample_polyline(fn.get("polyline_world_xy", []), step=1.7)
        if len(pts) < 2:
            continue
        fh = float(fn.get("height_m", 0.95))
        rng_fn = np.random.default_rng(8200 + fi * 131)

        # Posts with stone collar footings, slight taper, and pyramidal caps
        for idx, (px, py) in enumerate(pts):
            if idx < len(pts) - 1:
                ang = math.atan2(pts[idx + 1][1] - py, pts[idx + 1][0] - px)
            else:
                ang = math.atan2(py - pts[idx - 1][1], px - pts[idx - 1][0])
            gz = z_fn(px, py)
            # Stone collar footing seated into z_fn
            mb.add_box("wall_limestone", [px, py, gz - 0.03], [0.24, 0.24, 0.22], yaw_rad=ang)
            # Slightly tapered timber post (0.13x0.13m lower shaft -> 0.118x0.118m upper shaft)
            z_bot = gz - 0.12
            z_mid = gz + fh * 0.55
            z_top = gz + fh
            mb.add_box("fence_timber", [px, py, 0.5 * (z_bot + z_mid)], [0.13, 0.13, z_mid - z_bot], yaw_rad=ang)
            mb.add_box("fence_timber", [px, py, 0.5 * (z_mid + z_top)], [0.118, 0.118, z_top - z_mid], yaw_rad=ang)
            # Chamfered pyramidal post cap
            mb.add_pyramid_cap("fence_timber", px, py, z_top, w_base=0.134, h_cap=0.055, yaw_rad=ang)

        # Double split-timber horizontal rails pinned across outer post face + diagonal end-braces
        n_bays = len(pts) - 1
        for idx in range(n_bays):
            x0, y0 = pts[idx]
            x1, y1 = pts[idx + 1]
            seg_l = math.hypot(x1 - x0, y1 - y0)
            if seg_l < 0.20:
                continue
            tx, ty = (x1 - x0) / seg_l, (y1 - y0) / seg_l
            nx, ny = -ty, tx
            gz0, gz1 = z_fn(x0, y0), z_fn(x1, y1)
            face_off = 0.082
            ov0 = 0.11 if idx == 0 else 0.04
            ov1 = 0.11 if idx == n_bays - 1 else 0.04

            for rail_frac in (0.80, 0.42):
                j0 = float(rng_fn.uniform(-0.016, 0.016))
                j1 = float(rng_fn.uniform(-0.016, 0.016))
                p0 = (
                    x0 - tx * ov0 + nx * face_off,
                    y0 - ty * ov0 + ny * face_off,
                    gz0 + fh * rail_frac + j0,
                )
                p1 = (
                    x1 + tx * ov1 + nx * face_off,
                    y1 + ty * ov1 + ny * face_off,
                    gz1 + fh * rail_frac + j1,
                )
                mb.add_beam("fence_timber", p0, p1, width=0.052, height=0.095)
                # Wooden peg heads pinning the rail to the post face
                ang = math.atan2(ty, tx)
                mb.add_box("fence_timber", [x0 + nx * (face_off + 0.022), y0 + ny * (face_off + 0.022), gz0 + fh * rail_frac + j0], [0.028, 0.024, 0.028], yaw_rad=ang)
                if idx == n_bays - 1:
                    mb.add_box("fence_timber", [x1 + nx * (face_off + 0.022), y1 + ny * (face_off + 0.022), gz1 + fh * rail_frac + j1], [0.028, 0.024, 0.028], yaw_rad=ang)

            # Diagonal timber end-braces on the first and last bay of each fence run
            if idx == 0:
                mb.add_beam(
                    "fence_timber",
                    (x0 + tx * 0.06, y0 + ty * 0.06, gz0 + 0.16),
                    (x1 - tx * 0.06, y1 - ty * 0.06, gz1 + fh * 0.78),
                    width=0.075,
                    height=0.075,
                )
            if idx == n_bays - 1:
                mb.add_beam(
                    "fence_timber",
                    (x0 + tx * 0.06, y0 + ty * 0.06, gz0 + fh * 0.78),
                    (x1 - tx * 0.06, y1 - ty * 0.06, gz1 + 0.16),
                    width=0.075,
                    height=0.075,
                )

    # 5. Boulders & big-gravel apron are generated via loverocks WASM harness (`build_loverocks_glb`)

    # 6. Street Furniture & Micro-Props from manifest["props"]
    for pr in manifest.get("props", []):
        kind = pr.get("kind", "")
        px, py = float(pr["world_pos_xy"][0]), float(pr["world_pos_xy"][1])
        yaw = math.radians(float(pr.get("yaw_deg", 0.0)))
        sz = pr.get("size_m", [0.8, 0.8, 0.1])
        gz = z_fn(px, py)
        if kind == "manhole_cover":
            r = max(0.32, float(sz[0]) * 0.5)
            mb.add_cylinder_z("prop_iron", px, py, gz + 0.04, gz + 0.085, r, sides=16)
        elif kind == "bench":
            bw, bd, bh = max(1.4, float(sz[0])), max(0.42, float(sz[1])), max(0.45, float(sz[2]))
            mb.add_box("prop_timber", [px, py, gz + bh], [bw, bd, 0.07], yaw_rad=yaw)
            mb.add_box("prop_timber", [px, py, gz + bh * 0.5], [0.10, bd * 0.85, bh], yaw_rad=yaw)
        elif kind == "signboard":
            mb.add_box("prop_timber", [px, py, gz + 2.3], [max(1.1, float(sz[0])), 0.08, 0.42], yaw_rad=yaw)
        elif kind == "flagstone_apron":
            add_flagstone_grid(
                "flagstone_limestone", px, py, max(4.4, float(sz[0])), max(4.4, float(sz[1])), yaw,
                seed=6800, slab_w=0.65, slab_l=0.55, joint=0.022, thickness=0.12, z_lift=0.025,
            )
        elif kind == "terrace_steps":
            sw, sl, sh = max(1.8, float(sz[0])), max(2.0, float(sz[1])), max(0.9, float(sz[2]))
            for si in range(5):
                frac = (si + 1) / 5.0
                off = (si - 2.0) * (sl / 5.0)
                ca, sa = math.cos(yaw), math.sin(yaw)
                sx_p = px + off * (-sa)
                sy_p = py + off * ca
                mb.add_box("wall_limestone", [sx_p, sy_p, gz + sh * frac * 0.5], [sw, sl / 5.0 - 0.01, sh * frac], yaw_rad=yaw)

    out_p = PUB / "terrain.glb"
    tris = mb.to_glb(out_p)
    print(f"Built sculpted alpine terrain.glb: tris={tris:,} "
          f"(roads={len(manifest.get('roads',[]))}, walls={len(manifest.get('walls',[]))}, "
          f"fences={len(manifest.get('fences',[]))}, rocks={len(manifest.get('rocks',[]))}, "
          f"props={len(manifest.get('props',[]))})")
    return out_p, tris


def read_glb(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    magic, version, length = struct.unpack_from("<III", raw, 0)
    assert magic == 0x46546C67 and version == 2
    j_len, j_type = struct.unpack_from("<II", raw, 12)
    assert j_type == 0x4E4F534A
    gltf = json.loads(raw[20 : 20 + j_len].decode("utf-8"))
    b_off = 20 + j_len
    b_len, b_type = struct.unpack_from("<II", raw, b_off)
    assert b_type == 0x004E4942
    bin_data = raw[b_off + 8 : b_off + 8 + b_len]
    return gltf, bin_data


def write_glb(out_path: Path, gltf: dict, bin_chunks: list[bytes]) -> None:
    bin_buf = bytearray()
    for ch in bin_chunks:
        bin_buf.extend(ch)
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
    gltf["buffers"] = [{"byteLength": len(bin_buf)}]
    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(j_bytes) % 4 != 0:
        j_bytes += b" "
    total_len = 12 + 8 + len(j_bytes) + 8 + len(bin_buf)
    header = struct.pack("<III", 0x46546C67, 2, total_len)
    j_hdr = struct.pack("<II", len(j_bytes), 0x4E4F534A)
    b_hdr = struct.pack("<II", len(bin_buf), 0x004E4942)
    out_path.write_bytes(header + j_hdr + j_bytes + b_hdr + bytes(bin_buf))


def yaw_quat_y(yaw_deg: float) -> list[float]:
    half = math.radians(yaw_deg) * 0.5
    return [0.0, round(math.sin(half), 6), 0.0, round(math.cos(half), 6)]


def build_loverocks_glb(manifest: dict) -> Path:
    """Generate dramatic Alpine geological outcrops (multi-rock loverocks formations),
    anchored boulders with companion scree clusters, dry-stone wall footing cobbles,
    and graded big-gravel turnout apron via wrong-nebula/loverocks WASM harness."""
    z_fn = make_ground_fn(manifest)
    roads = manifest.get("roads", [])
    buildings = manifest.get("buildings", [])
    walls = manifest.get("walls", [])
    rng = np.random.default_rng(202619)

    rock_kinds = ["granite", "split_boulder", "upright_slab", "schist", "granite", "conglomerate"]
    spec_rocks = []
    spec_formations = []

    # 1. Five dramatic multi-rock geological outcrops embedded deeply into the Alpine hillside slopes
    #    matching `sky_view.png`'s rocky upper-left & upper-right pastures + lower fork embankment!
    hero_outcrops = [
        ("outcrop_nw_ridge",   "alpine_outcrop",  (-18.8, 17.2), [1.55, 1.30, 1.15],  28, 1100),
        ("outcrop_w_slope",    "boulder_cluster", (-19.2,  4.8), [1.35, 1.15, 0.95],  74,  900),
        ("outcrop_ne_pasture", "cliff_buttress",  ( 17.8, 19.6), [1.65, 1.40, 1.20], 145, 1150),
        ("outcrop_e_terrace",  "alpine_outcrop",  ( 19.6,  7.4), [1.45, 1.25, 1.05], 215, 1000),
        ("outcrop_se_verge",   "talus_apron",     ( 13.8,-12.8), [1.25, 1.10, 0.85], 305,  850),
    ]
    for fid, preset, (fx, fy), fsc, fyaw, fbud in hero_outcrops:
        if is_point_inside_any_building(fx, fy, buildings, margin=2.2):
            continue
        if is_point_inside_any_road(fx, fy, roads, margin=1.8, surfaces=("cobble",)):
            continue
        fz = z_fn(fx, fy)
        spec_formations.append({
            "id": fid,
            "preset": preset,
            "seed": f"village-{fid}",
            "at": [round(fx, 3), round(fy, 3), round(fz - 0.24, 3)],  # deeply embedded into turf!
            "scale": fsc,
            "yaw_deg": fyaw,
            "budget": fbud,
        })

    # 2. All manifest hero boulders + 2-3 nested companion scree stones tucked around each boulder's base!
    for ri, rk in enumerate(manifest.get("rocks", [])):
        rx, ry = float(rk["world_pos_xy"][0]), float(rk["world_pos_xy"][1])
        if is_point_inside_any_building(rx, ry, buildings, margin=1.1):
            continue
        if is_point_inside_any_road(rx, ry, roads, margin=0.85, surfaces=("cobble",)):
            continue
        rad = float(rk.get("radius_m", 1.1))
        rh = float(rk.get("height_m", 0.75))
        gz = z_fn(rx, ry)
        spec_rocks.append({
            "id": rk.get("id", f"rock_{ri:02d}"),
            "kind": rock_kinds[ri % len(rock_kinds)],
            "seed": f"village-{rk.get('id', ri)}",
            "budget": 300,  # crisp Fjord fracture planes!
            "at": [round(rx, 3), round(ry, 3), round(gz - rh * 0.28, 3)],
            "scale": [round(rad * 1.95, 3), round(rad * 1.60, 3), round(rh * 1.10, 3)],
            "yaw_deg": float((ri * 53 + 17) % 360),
        })
        # Nested companion scree stones anchoring the boulder naturally into the pasture
        for ci in range(3):
            ang = (ri * 1.7 + ci * 2.15 + float(rng.uniform(-0.3, 0.3)))
            dist = rad * float(rng.uniform(0.75, 1.35))
            cx = rx + math.cos(ang) * dist
            cy = ry + math.sin(ang) * dist
            if is_point_inside_any_building(cx, cy, buildings, margin=0.6) or is_point_inside_any_road(cx, cy, roads, margin=0.5, surfaces=("cobble",)):
                continue
            cr = rad * float(rng.uniform(0.24, 0.44))
            ch = cr * float(rng.uniform(0.55, 0.85))
            cz = z_fn(cx, cy)
            spec_rocks.append({
                "id": f"rock_{ri:02d}_comp_{ci}",
                "kind": rock_kinds[(ri + ci + 1) % len(rock_kinds)],
                "seed": f"comp-{(ri + ci) % 6}",
                "budget": 96,
                "at": [round(cx, 3), round(cy, 3), round(cz - ch * 0.30, 3)],
                "scale": [round(cr * 1.9, 3), round(cr * 1.5, 3), round(ch, 3)],
                "yaw_deg": round(float(rng.uniform(0, 360)), 1),
            })

    # 3. LibreTerrain geological slope/deposition scree boulders (strictly on open pasture slopes!)
    lt_scree_p = PUB / "libreterrain" / "libreterrain_scree.json"
    if lt_scree_p.exists():
        for si, sr in enumerate(json.loads(lt_scree_p.read_text())):
            sx, sy = float(sr["world_pos_xy"][0]), float(sr["world_pos_xy"][1])
            if is_point_inside_any_building(sx, sy, buildings, margin=2.0):
                continue
            if is_point_inside_any_road(sx, sy, roads, margin=1.4, surfaces=("cobble",)):
                continue
            srad = float(sr["radius_m"])
            sh = float(sr["height_m"])
            sgz = z_fn(sx, sy)
            spec_rocks.append({
                "id": sr["id"],
                "kind": rock_kinds[(si + 2) % len(rock_kinds)],
                "seed": f"lt-scree-{si % 6}",
                "budget": 180,
                "at": [round(sx, 3), round(sy, 3), round(sgz - sh * 0.32, 3)],
                "scale": [round(srad * 1.85, 3), round(srad * 1.50, 3), round(sh * 0.95, 3)],
                "yaw_deg": float((si * 67 + 29) % 360),
            })

    # 4. Graded Big-Gravel & Cobble Talus Beds:
    #    (A) 75 graded cobbles across the lower-left `gravel_pullout` turnout
    #    (B) 42 weathered talus cobbles nestled along the footings of the dry-stone walls
    #    (C) 28 coarse verge cobbles framing outer bends of `main_lane`
    gravel_kinds = ["granite", "slate", "split_boulder", "conglomerate"]
    placed_gravel: list[tuple[float, float, float]] = []

    def try_add_gravel(gx: float, gy: float, r: float, tag: str) -> bool:
        if abs(gx) > 26.0 or gy < -22.5 or gy > 26.0:
            return False
        if is_point_inside_any_building(gx, gy, buildings, margin=0.55, extra_radius=r):
            return False
        if is_point_inside_any_road(gx, gy, roads, margin=0.45 + r, surfaces=("cobble",)):
            return False
        if any((gx - ox) ** 2 + (gy - oy) ** 2 < ((r + orad) * 0.85) ** 2 for ox, oy, orad in placed_gravel):
            return False
        placed_gravel.append((gx, gy, r))
        gi = len(placed_gravel) - 1
        gz = z_fn(gx, gy)
        flat = float(rng.uniform(0.48, 0.86))
        elong = float(rng.uniform(0.76, 1.26))
        spec_rocks.append({
            "id": f"{tag}_{gi:03d}",
            "kind": gravel_kinds[gi % len(gravel_kinds)],
            "seed": f"village-grv-{gi % 5}",
            "budget": 60,
            "at": [round(gx, 3), round(gy, 3), round(gz - r * 0.30, 3)],
            "scale": [round(r * 2.0 * elong, 3), round(r * 2.0, 3), round(r * 2.0 * flat, 3)],
            "yaw_deg": round(float(rng.uniform(0, 360)), 1),
        })
        return True

    # (A) Lower-left gravel pullout
    gravel_rd = next((r for r in roads if r.get("id") == "gravel_pullout"), None)
    if gravel_rd and len(gravel_rd.get("polyline_world_xy", [])) >= 2:
        pts = gravel_rd["polyline_world_xy"]
        hw = float(gravel_rd.get("width_m", 5.0)) * 0.5
        attempts = 0
        added = 0
        while added < 75 and attempts < 2200:
            attempts += 1
            seg = int(rng.integers(0, len(pts) - 1))
            t = float(rng.uniform(0.0, 1.0))
            ax, ay = float(pts[seg][0]), float(pts[seg][1])
            bx, by = float(pts[seg + 1][0]), float(pts[seg + 1][1])
            dx, dy = bx - ax, by - ay
            sl = max(1e-6, math.hypot(dx, dy))
            nx, ny = -dy / sl, dx / sl
            off = float(rng.uniform(-hw * 0.95, hw * 0.95))
            u = float(rng.uniform(0.0, 1.0))
            r = 0.085 + 0.165 * (u * u)
            if try_add_gravel(ax + dx * t + nx * off, ay + dy * t + ny * off, r, "gravel"):
                added += 1

    # (B) Dry-stone wall footing cobbles (grounds walls naturally into the alpine grass!)
    for wi, wl in enumerate(walls):
        wpts = sample_polyline(wl.get("polyline_world_xy", []), step=0.9)
        if len(wpts) < 2:
            continue
        for k in range(14):
            seg = int(rng.integers(0, len(wpts) - 1))
            ax, ay = wpts[seg]
            bx, by = wpts[seg + 1]
            dx, dy = bx - ax, by - ay
            sl = max(1e-6, math.hypot(dx, dy))
            nx, ny = -dy / sl, dx / sl
            side = -1.0 if (k % 2 == 0) else 1.0
            off = side * float(rng.uniform(0.32, 0.72))
            t = float(rng.uniform(0.0, 1.0))
            r = float(rng.uniform(0.11, 0.24))
            try_add_gravel(ax + dx * t + nx * off, ay + dy * t + ny * off, r, f"wallcob_{wi}")

    # (C) Outer road verge cobbles along `main_lane`
    main_rd = next((r for r in roads if r.get("id") == "main_lane"), None)
    if main_rd and len(main_rd.get("polyline_world_xy", [])) >= 2:
        mpts = catmull_rom_polyline(main_rd["polyline_world_xy"], step=0.8)
        mhw = float(main_rd.get("width_m", 3.6)) * 0.5
        for k in range(36):
            idx = int(rng.integers(1, len(mpts) - 1))
            px, py = mpts[idx]
            tx, ty = mpts[idx + 1][0] - mpts[idx - 1][0], mpts[idx + 1][1] - mpts[idx - 1][1]
            tl = max(1e-6, math.hypot(tx, ty))
            nx, ny = -ty / tl, tx / tl
            side = -1.0 if (k % 2 == 0) else 1.0
            off = side * (mhw + float(rng.uniform(0.55, 1.35)))
            r = float(rng.uniform(0.09, 0.21))
            try_add_gravel(px + nx * off, py + ny * off, r, "vergecob")

    spec_path = PUB / "rocks_spec.json"
    rocks_glb = PUB / "rocks.glb"
    spec_path.write_text(json.dumps({"rocks": spec_rocks, "formations": spec_formations}, indent=2))
    res = subprocess.run(
        [
            "node",
            str(ROOT / "coevolution/rock_harness.mjs"),
            "batch",
            "--spec",
            str(spec_path),
            "--out-glb",
            str(rocks_glb),
            "--clay",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    print(f"Built loverocks rocks.glb ({len(spec_formations)} formations + {len(spec_rocks)} boulders/cobbles): {res.stdout.strip()}")
    return rocks_glb


def merge_village_glb(terrain_glb: Path, rocks_glb: Path, manifest: dict, gen: int, out_path: Path) -> dict:
    """Merge terrain.glb + rocks.glb + all 5 buildings' gen{gen}.glb into a single clean Y-up GLB."""
    items: list[tuple[str, Path, list[float], float]] = [
        ("terrain", terrain_glb, [0.0, 0.0, 0.0], 0.0),
        ("rocks", rocks_glb, [0.0, 0.0, 0.0], 0.0),
    ]
    for b in manifest["buildings"]:
        bid = b["id"]
        wx, wy = float(b["world_pos_xy"][0]), float(b["world_pos_xy"][1])
        zg = float(b.get("z_ground", 0.0))
        yaw = float(b["yaw_deg"])
        # Exact Z-up (wx, wy, zg) -> Y-up (wx, zg, -wy); rot_z(yaw) == rot_y(yaw)!
        if gen == 4:
            shell_p = PUB / "buildings" / bid / "gen4_shell.glb"
            if not shell_p.exists():
                shell_p = PUB / "buildings" / bid / "gen3.glb"
            items.append((bid, shell_p, [wx, zg, -wy], yaw))
            int_p = PUB / "buildings" / bid / "interior.glb"
            if int_p.exists():
                items.append((f"{bid}_interior", int_p, [wx, zg, -wy], yaw))
        else:
            items.append((bid, PUB / "buildings" / bid / f"gen{gen}.glb", [wx, zg, -wy], yaw))

    merged = {
        "asset": {"version": "2.0", "generator": "village-aerial-assembler"},
        "scene": 0,
        "scenes": [{"name": f"village_gen{gen}", "nodes": []}],
        "nodes": [],
        "meshes": [],
        "materials": [],
        "accessors": [],
        "bufferViews": [],
    }
    bin_chunks: list[bytes] = []
    byte_cursor = 0
    total_tris = 0

    for name, gpath, trans, yaw_deg in items:
        g, bdata = read_glb(gpath)
        bv_base = len(merged["bufferViews"])
        acc_base = len(merged["accessors"])
        mat_base = len(merged["materials"])
        mesh_base = len(merged["meshes"])
        node_base = len(merged["nodes"])

        for bv in g.get("bufferViews", []):
            nbv = dict(bv)
            nbv["buffer"] = 0
            nbv["byteOffset"] = bv.get("byteOffset", 0) + byte_cursor
            merged["bufferViews"].append(nbv)
        bin_chunks.append(bdata)
        byte_cursor += len(bdata)
        if byte_cursor % 4 != 0:
            pad = 4 - (byte_cursor % 4)
            bin_chunks.append(b"\x00" * pad)
            byte_cursor += pad

        for acc in g.get("accessors", []):
            nacc = dict(acc)
            if "bufferView" in nacc:
                nacc["bufferView"] += bv_base
            merged["accessors"].append(nacc)

        for mat in g.get("materials", []):
            nmat = dict(mat)
            nmat["name"] = f"{name}_{mat.get('name', 'mat')}"
            merged["materials"].append(nmat)

        for m in g.get("meshes", []):
            nm = dict(m)
            nm["name"] = f"{name}_{m.get('name', 'mesh')}"
            prims = []
            for pr in m.get("primitives", []):
                npr = dict(pr)
                npr["attributes"] = {k: v + acc_base for k, v in pr["attributes"].items()}
                if "indices" in npr:
                    npr["indices"] += acc_base
                    total_tris += g["accessors"][pr["indices"]]["count"] // 3
                if "material" in npr:
                    npr["material"] += mat_base
                prims.append(npr)
            nm["primitives"] = prims
            merged["meshes"].append(nm)

        for nd in g.get("nodes", []):
            nnd = dict(nd)
            if "mesh" in nnd:
                nnd["mesh"] += mesh_base
            if "children" in nnd:
                nnd["children"] = [c + node_base for c in nnd["children"]]
            merged["nodes"].append(nnd)

        src_roots = g.get("scenes", [{}])[0].get("nodes", list(range(len(g.get("nodes", [])))))
        child_indices = [r + node_base for r in src_roots]

        parent_node = {
            "name": name,
            "translation": trans,
            "rotation": yaw_quat_y(yaw_deg),
            "children": child_indices,
        }
        p_idx = len(merged["nodes"])
        merged["nodes"].append(parent_node)
        merged["scenes"][0]["nodes"].append(p_idx)

    write_glb(out_path, merged, bin_chunks)
    return {
        "gen": gen,
        "glb": str(out_path.relative_to(ROOT)),
        "triangles": total_tris,
        "bytes": out_path.stat().st_size,
    }


def main():
    raw_manifest = json.loads((PUB / "village_manifest.json").read_text())
    manifest, report = validate_and_clean_manifest(raw_manifest, verge_margin=0.35, building_margin=0.35)
    terrain_glb, _ = build_terrain_glb(manifest, report)
    rocks_glb = build_loverocks_glb(manifest)
    print("SITE_LAYOUT_HARNESS_REPORT:", json.dumps(report, indent=2))
    (PUB / "site_layout_report.json").write_text(json.dumps(report, indent=2))
    summary = []
    for gen in (0, 1, 2, 3, 4):
        out_p = PUB / f"village_assembled_gen{gen}.glb"
        rec = merge_village_glb(terrain_glb, rocks_glb, manifest, gen, out_p)
        summary.append(rec)
        print(f"Assembled {out_p.name}: tris={rec['triangles']:,} ({rec['bytes']/1024:.1f} KB)")
    (PUB / "assembly_summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Export `village_assembled_gen4.glb` to OBJ and bake an exact IEEE-754 float16 3D Signed
Distance Field (`village_gen4.f16` + `village_gen4_sdf.json`) using wrong-nebula/Fast-SDF-AO
(`BAKE_SDF_BIN` / `resolve_bake_sdf_bin()`) for real-time SDF AO +
Diffuse Multi-Bounce GI in Three.js!
"""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

_COEVO_DIR = str(Path(__file__).resolve().parent.parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import REPO_ROOT as ROOT, resolve_bake_sdf_bin

PUB = ROOT / "public/village-aerial"
BAKE_SDF = resolve_bake_sdf_bin()


def glb_to_obj(glb_path: Path, obj_path: Path) -> tuple[list[float], list[float], int]:
    """Flatten a Y-up GLB (applying node transforms) to a clean triangle OBJ for bake-sdf."""
    raw = glb_path.read_bytes()
    jlen = struct.unpack_from("<I", raw, 12)[0]
    gltf = json.loads(raw[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen + 8
    bin_data = raw[bin_off:]

    bvs = gltf["bufferViews"]
    accs = gltf["accessors"]

    def read_acc(ai: int) -> np.ndarray:
        a = accs[ai]
        bv = bvs[a["bufferView"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        cnt = a["count"]
        ct = a["componentType"]
        dt = {5126: np.float32, 5125: np.uint32, 5123: np.uint16, 5121: np.uint8}[ct]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[a["type"]]
        arr = np.frombuffer(bin_data, dtype=dt, count=cnt * ncomp, offset=off)
        return arr.reshape((cnt, ncomp)) if ncomp > 1 else arr

    def node_mat(node: dict) -> np.ndarray:
        M = np.eye(4, dtype=np.float64)
        if "matrix" in node:
            return np.asarray(node["matrix"], dtype=np.float64).reshape((4, 4)).T
        if "scale" in node:
            sx, sy, sz = node["scale"]
            M = M @ np.diag([sx, sy, sz, 1.0])
        if "rotation" in node:
            x, y, z, w = node["rotation"]
            R = np.array([
                [1 - 2*(y*y + z*z), 2*(x*y - z*w),     2*(x*z + y*w),     0],
                [2*(x*y + z*w),     1 - 2*(x*x + z*z), 2*(y*z - x*w),     0],
                [2*(x*z - y*w),     2*(y*z + x*w),     1 - 2*(x*x + y*y), 0],
                [0, 0, 0, 1],
            ], dtype=np.float64)
            M = R @ M
        if "translation" in node:
            tx, ty, tz = node["translation"]
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [tx, ty, tz]
            M = T @ M
        return M

    nodes = gltf.get("nodes", [])
    meshes = gltf.get("meshes", [])
    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_base = 0

    def walk(ni: int, parent_m: np.ndarray):
        nonlocal v_base
        nd = nodes[ni]
        nm = (nd.get("name") or "").lower()
        wm = parent_m @ node_mat(nd)
        # Skip open single-sided road/gravel overlay sheets (their geometry is already on terrain_pasture,
        # and open single-sided sheets corrupt bake_sdf's column-ray winding parity!).
        if nm in ("road_cobble", "terrain_gravel", "terrain_pasture"):
            for ch in nd.get("children", []):
                walk(ch, wm)
            return
        if "mesh" in nd:
            for prim in meshes[nd["mesh"]].get("primitives", []):
                pos = read_acc(prim["attributes"]["POSITION"]).astype(np.float64)
                hp = np.concatenate([pos, np.ones((len(pos), 1))], axis=1)
                wp = (hp @ wm.T)[:, :3]
                if "indices" in prim:
                    idx = read_acc(prim["indices"]).astype(np.int64).reshape((-1, 3))
                else:
                    idx = np.arange(len(wp), dtype=np.int64).reshape((-1, 3))
                all_v.append(wp)
                all_f.append(idx + v_base + 1)
                v_base += len(wp)
        for ch in nd.get("children", []):
            walk(ch, wm)

    for root_n in gltf["scenes"][gltf.get("scene", 0)].get("nodes", []):
        walk(root_n, np.eye(4, dtype=np.float64))

    # Build a 100% CLOSED WATERTIGHT terrain solid box (top hillside surface + 4 vertical side skirts + flat bottom cap)
    # so bake_sdf's signed winding parity is 100% exact everywhere in the sky & interiors!
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from assemble_village import make_ground_fn
    manifest = json.loads((PUB / "village_manifest.json").read_text())
    z_fn = make_ground_fn(manifest)
    nx, nz_g = 64, 60
    xs = np.linspace(-28.0, 28.0, nx)
    ys_zup = np.linspace(-24.0, 28.0, nz_g)
    y_bot = -6.0

    # Top grid (Y-up: x, z_fn(x,y), -y) and bottom grid (Y-up: x, y_bot, -y)
    top_v = np.zeros((nz_g, nx, 3), dtype=np.float64)
    bot_v = np.zeros((nz_g, nx, 3), dtype=np.float64)
    for j, yz in enumerate(ys_zup):
        for i, xv in enumerate(xs):
            top_v[j, i] = [xv, z_fn(float(xv), float(yz)), -yz]
            bot_v[j, i] = [xv, y_bot, -yz]

    t_flat = top_v.reshape((-1, 3))
    b_flat = bot_v.reshape((-1, 3))
    n_grid = len(t_flat)
    top_base = v_base + 1
    bot_base = v_base + 1 + n_grid
    all_v.append(t_flat)
    all_v.append(b_flat)
    v_base += 2 * n_grid

    tf = []
    def tid(j, i): return top_base + j * nx + i
    def bid(j, i): return bot_base + j * nx + i
    for j in range(nz_g - 1):
        for i in range(nx - 1):
            # Top face (+Y outward normal in Y-up: z decreases as j increases!)
            tf.append([tid(j, i), tid(j, i + 1), tid(j + 1, i + 1)])
            tf.append([tid(j, i), tid(j + 1, i + 1), tid(j + 1, i)])
            # Bottom face (-Y outward normal)
            tf.append([bid(j, i), bid(j + 1, i + 1), bid(j, i + 1)])
            tf.append([bid(j, i), bid(j + 1, i), bid(j + 1, i + 1)])
    # 4 vertical perimeter skirt walls sealing the terrain slab watertight!
    for i in range(nx - 1):
        # South edge (j=0, +Z outward)
        tf.append([bid(0, i), bid(0, i + 1), tid(0, i + 1)])
        tf.append([bid(0, i), tid(0, i + 1), tid(0, i)])
        # North edge (j=nz_g-1, -Z outward)
        tf.append([bid(nz_g - 1, i + 1), bid(nz_g - 1, i), tid(nz_g - 1, i)])
        tf.append([bid(nz_g - 1, i + 1), tid(nz_g - 1, i), tid(nz_g - 1, i + 1)])
    for j in range(nz_g - 1):
        # West edge (i=0, -X outward)
        tf.append([bid(j + 1, 0), bid(j, 0), tid(j, 0)])
        tf.append([bid(j + 1, 0), tid(j, 0), tid(j + 1, 0)])
        # East edge (i=nx-1, +X outward)
        tf.append([bid(j, nx - 1), bid(j + 1, nx - 1), tid(j + 1, nx - 1)])
        tf.append([bid(j, nx - 1), tid(j + 1, nx - 1), tid(j, nx - 1)])
    all_f.append(np.asarray(tf, dtype=np.int64))

    V = np.concatenate(all_v, axis=0)
    F = np.concatenate(all_f, axis=0)
    lo = V.min(axis=0).tolist()
    hi = V.max(axis=0).tolist()

    with obj_path.open("w") as f:
        for x, y, z in V:
            f.write(f"v {x:.4f} {y:.4f} {z:.4f}\n")
        for a, b, c in F:
            f.write(f"f {a} {b} {c}\n")
    return lo, hi, len(F)


def main() -> None:
    glb = PUB / "village_assembled_gen4.glb"
    obj = Path("/tmp/village_gen4_sdf.obj")
    out_f16 = PUB / "village_gen4.f16"
    out_meta = PUB / "village_gen4_sdf.json"

    lo, hi, ntris = glb_to_obj(glb, obj)
    # Tight bounding volume around the walkable hamlet & interiors -> crisp ~0.17m isotropic voxels!
    b_lo = [-22.0, -2.5, -24.0]
    b_hi = [22.0, 13.5, 20.0]
    span = [round(b_hi[i] - b_lo[i], 2) for i in range(3)]
    dims = [256, 88, 256]  # 5.77M voxels -> ~0.17m resolution (2x sharper!), still <0.5s bake!

    print(f"Exported {ntris:,} tris -> {obj} | bounds lo={b_lo} span={span} dims={dims}", flush=True)
    subprocess.run(
        [
            "node", str(BAKE_SDF),
            "--obj", str(obj),
            "--lo", str(b_lo[0]), str(b_lo[1]), str(b_lo[2]),
            "--span", str(span[0]), str(span[1]), str(span[2]),
            "--res-xyz", str(dims[0]), str(dims[1]), str(dims[2]),
            "--clip", "2.5",
            "--f16",
            "--out", str(out_f16),
        ],
        check=True,
    )
    meta = {
        "file": "/village-aerial/village_gen4.f16",
        "format": "f16",
        "dims": dims,
        "min": b_lo,
        "span": span,
        "clip": 2.5,
        "triangles": ntris,
        "voxelSizeM": [round(span[i] / dims[i], 3) for i in range(3)],
    }
    out_meta.write_text(json.dumps(meta, indent=2))
    obj.unlink(missing_ok=True)
    print("Baked Fast-SDF-AO volume:", json.dumps(meta))


if __name__ == "__main__":
    main()

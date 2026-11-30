#!/usr/bin/env python3
"""Convert a procgen EMSH 1.x (.emesh) pack into:
  1. A clean Y-up glTF 2.0 binary (.glb) preserving material slots, normals, UVs, and part metadata.
  2. A companion JSON of all 0x8007 SDF surface details transformed into both Y-up and Z-up world coordinates.

This bridges procedural-modeling-cpp-9e41e9/procgen (OpenSubdiv SDS + FWN + 0x8007 details)
directly into Potemkin / Three.js without losing any detail metadata.
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
import numpy as np

K_MAGIC = 0x48534D45  # "EMSH"
K_INDEX32 = 1 << 0

SEC_MESHES = 1
SEC_SUBMESHES = 2
SEC_POSITIONS = 3
SEC_ATTRIBUTES = 4
SEC_INDICES = 5
SEC_BATCHES = 6
SEC_TRANSFORMS = 7
SEC_TOOL_METADATA = 0x8001
SEC_TOOL_DETAILS = 0x8007

SHAPE_NAMES = ["disc", "ring", "box", "segment", "polygon", "cross"]
PROFILE_NAMES = ["dome", "flat", "groove", "cone", "ramp"]


def decode_normal_u32(packed: np.ndarray) -> np.ndarray:
    nx = (packed & 1023).astype(np.float32) * (2.0 / 1023.0) - 1.0
    ny = ((packed >> 10) & 1023).astype(np.float32) * (2.0 / 1023.0) - 1.0
    nz = ((packed >> 20) & 1023).astype(np.float32) * (2.0 / 1023.0) - 1.0
    n = np.stack([nx, ny, nz], axis=-1)
    ln = np.linalg.norm(n, axis=-1, keepdims=True)
    return np.where(ln > 1e-6, n / np.maximum(ln, 1e-6), np.array([0.0, 1.0, 0.0], dtype=np.float32))


def yup_to_zup(v: np.ndarray) -> list[float]:
    # emesh Y-up: (x, y, z) = (x_zup, z_zup, -y_zup)  =>  z_up = (x, -z, y)
    return [round(float(v[0]), 5), round(float(-v[2]), 5), round(float(v[1]), 5)]


def parse_emesh(path: Path):
    data = path.read_bytes()
    magic, v_maj, v_min, flags, file_size, sec_count, sec_off = struct.unpack_from("<IHHIIII", data, 0)
    if magic != K_MAGIC:
        raise ValueError(f"Not an EMSH file: magic=0x{magic:08x}")
    mesh_count, submesh_count, vert_count, idx_count, batch_count, inst_count = struct.unpack_from("<6I", data, 24)
    bmin = struct.unpack_from("<3f", data, 48)
    bmax = struct.unpack_from("<3f", data, 60)

    sections = {}
    for i in range(sec_count):
        kind, codec, elem_size, offset, size, raw_size, count = struct.unpack_from("<IHHIIII", data, sec_off + i * 24)
        sections[kind] = (offset, size, count, elem_size)

    # Parse metadata JSON (0x8001)
    meta = {"slots": [], "meshes": [], "up": "y"}
    if SEC_TOOL_METADATA in sections:
        off, sz, _, _ = sections[SEC_TOOL_METADATA]
        meta = json.loads(data[off : off + sz].decode("utf-8"))

    slot_map = {int(s["id"]): s for s in meta.get("slots", [])}

    # Parse MeshDesc (72 bytes each)
    meshes = []
    off, _, count, _ = sections[SEC_MESHES]
    for i in range(count):
        base = off + i * 72
        (content_key,) = struct.unpack_from("<Q", data, base)
        lo = struct.unpack_from("<3f", data, base + 8)
        hi = struct.unpack_from("<3f", data, base + 20)
        uv_min = struct.unpack_from("<2f", data, base + 32)
        uv_scale = struct.unpack_from("<2f", data, base + 40)
        first_sub, part_cnt, lod_cnt, mflags = struct.unpack_from("<IBBH", data, base + 48)
        lod_dist = struct.unpack_from("<4f", data, base + 56)
        meshes.append({
            "index": i,
            "lo": np.array(lo, dtype=np.float32),
            "hi": np.array(hi, dtype=np.float32),
            "uv_min": np.array(uv_min, dtype=np.float32),
            "uv_scale": np.array(uv_scale, dtype=np.float32),
            "first_submesh": first_sub,
            "part_count": part_cnt,
            "lod_count": lod_cnt,
            "two_sided": bool(mflags & 2),
            "name": meta["meshes"][i]["name"] if i < len(meta.get("meshes", [])) else f"mesh_{i}",
        })

    # Parse SubmeshDesc (16 bytes each)
    submeshes = []
    off, _, count, _ = sections[SEC_SUBMESHES]
    for i in range(count):
        mat, first_idx, cnt, base_v = struct.unpack_from("<IIIi", data, off + i * 16)
        submeshes.append({"material": mat, "first_index": first_idx, "index_count": cnt, "base_vertex": base_v})

    # Parse Positions (u16 x 4) and Attributes (u32 normal, u16 u, u16 v)
    pos_off, _, pos_cnt, _ = sections[SEC_POSITIONS]
    raw_pos = np.frombuffer(data, dtype=np.uint16, count=pos_cnt * 4, offset=pos_off).reshape((pos_cnt, 4))

    attr_off, _, attr_cnt, _ = sections[SEC_ATTRIBUTES]
    attr_dtype = np.dtype([("normal", "<u4"), ("u", "<u2"), ("v", "<u2")])
    raw_attr = np.frombuffer(data, dtype=attr_dtype, count=attr_cnt, offset=attr_off)

    # Parse Indices (u16 or u32)
    idx_off, _, idx_cnt, idx_elem = sections[SEC_INDICES]
    idx_dtype = np.uint32 if (flags & K_INDEX32) or idx_elem == 4 else np.uint16
    raw_idx = np.frombuffer(data, dtype=idx_dtype, count=idx_cnt, offset=idx_off).astype(np.uint32)

    # Parse Batches (48 bytes)
    batches = []
    off, _, count, _ = sections[SEC_BATCHES]
    for i in range(count):
        m_idx, first_inst, inst_cnt, bflags = struct.unpack_from("<4I", data, off + i * 48)
        batches.append({"mesh": m_idx, "first_instance": first_inst, "instance_count": inst_cnt})

    # Parse Transforms (3x4 float32 row-major = 48 bytes)
    t_off, _, t_cnt, _ = sections[SEC_TRANSFORMS]
    raw_tf = np.frombuffer(data, dtype=np.float32, count=t_cnt * 12, offset=t_off).reshape((t_cnt, 3, 4))

    # Parse 0x8007 Details (80 bytes each)
    details_by_mesh: dict[int, list[dict]] = {}
    if SEC_TOOL_DETAILS in sections:
        d_off, _, d_cnt, _ = sections[SEC_TOOL_DETAILS]
        for i in range(d_cnt):
            base = d_off + i * 80
            m_idx, shape, profile, slot = struct.unpack_from("<IBBH", data, base)
            vals = struct.unpack_from("<17f", data, base + 8)
            details_by_mesh.setdefault(m_idx, []).append({
                "mesh": m_idx,
                "shape": SHAPE_NAMES[shape] if shape < len(SHAPE_NAMES) else str(shape),
                "profile": PROFILE_NAMES[profile] if profile < len(PROFILE_NAMES) else str(profile),
                "slot": slot_map.get(slot, {}).get("name") if slot != 0xFFFF else None,
                "origin": np.array(vals[0:3], dtype=np.float32),
                "normal": np.array(vals[3:6], dtype=np.float32),
                "tangent": np.array(vals[6:9], dtype=np.float32),
                "end": np.array(vals[9:12], dtype=np.float32),
                "sizeA": float(vals[12]),
                "sizeB": float(vals[13]),
                "sizeC": float(vals[14]),
                "height": float(vals[15]),
                "fillet": float(vals[16]),
            })

    return {
        "meta": meta,
        "slot_map": slot_map,
        "meshes": meshes,
        "submeshes": submeshes,
        "raw_pos": raw_pos,
        "raw_attr": raw_attr,
        "raw_idx": raw_idx,
        "batches": batches,
        "raw_tf": raw_tf,
        "details_by_mesh": details_by_mesh,
        "bounds": {"min": list(bmin), "max": list(bmax)},
    }


def material_props(slot_name: str, rgb: list[float]):
    s = slot_name.lower()
    metallic = 0.0
    roughness = 0.78
    alpha_mode = "OPAQUE"
    alpha = 1.0
    if "glass" in s or "glazing" in s:
        alpha_mode = "BLEND"
        alpha = 0.34
        roughness = 0.08
        metallic = 0.05
    elif any(k in s for k in ("iron", "steel", "bronze", "brass", "copper", "metal")):
        metallic = 0.78 if "painted" not in s and "green" not in s else 0.32
        roughness = 0.38 if metallic > 0.5 else 0.52
    elif any(k in s for k in ("slate", "tile", "terracotta")):
        roughness = 0.72
    elif any(k in s for k in ("wood", "timber", "oak", "plank")):
        roughness = 0.68
    elif any(k in s for k in ("canvas", "fabric", "awning", "cloth")):
        roughness = 0.92
    return {
        "name": slot_name,
        "pbrMetallicRoughness": {
            "baseColorFactor": [float(rgb[0]), float(rgb[1]), float(rgb[2]), alpha],
            "metallicFactor": metallic,
            "roughnessFactor": roughness,
        },
        "alphaMode": alpha_mode,
        "doubleSided": alpha_mode == "BLEND",
    }


def write_glb_and_details(parsed: dict, glb_out: Path, details_out: Path | None):
    meshes = parsed["meshes"]
    submeshes = parsed["submeshes"]
    raw_pos = parsed["raw_pos"]
    raw_attr = parsed["raw_attr"]
    raw_idx = parsed["raw_idx"]
    batches = parsed["batches"]
    raw_tf = parsed["raw_tf"]
    slot_map = parsed["slot_map"]
    details_by_mesh = parsed["details_by_mesh"]

    # Build glTF materials list from used slot IDs
    used_slots = sorted({submeshes[m["first_submesh"]]["material"] for m in meshes})
    slot_to_mat_idx = {}
    gltf_materials = []
    for sid in used_slots:
        info = slot_map.get(sid, {"name": f"slot_{sid}", "color": [0.65, 0.63, 0.60]})
        slot_to_mat_idx[sid] = len(gltf_materials)
        gltf_materials.append(material_props(info["name"], info.get("color", [0.65, 0.63, 0.60])))

    bin_chunks = bytearray()
    buffer_views = []
    accessors = []
    gltf_meshes = []
    gltf_nodes = []

    def append_buffer(arr: np.ndarray, target: int, acc_type: str, comp_type: int, with_minmax: bool = False) -> int:
        while len(bin_chunks) % 4 != 0:
            bin_chunks.append(0)
        b_off = len(bin_chunks)
        raw = arr.tobytes()
        bin_chunks.extend(raw)
        bv_idx = len(buffer_views)
        buffer_views.append({"buffer": 0, "byteOffset": b_off, "byteLength": len(raw), "target": target})
        acc = {
            "bufferView": bv_idx,
            "componentType": comp_type,
            "count": int(arr.shape[0]),
            "type": acc_type,
        }
        if with_minmax:
            acc["min"] = [float(x) for x in arr.min(axis=0)]
            acc["max"] = [float(x) for x in arr.max(axis=0)]
        acc_idx = len(accessors)
        accessors.append(acc)
        return acc_idx

    # Build one glTF mesh per EMSH mesh (LOD 0)
    mesh_vert_counts = {}
    for m_i, m in enumerate(meshes):
        sm = submeshes[m["first_submesh"]]
        idx_slice = raw_idx[sm["first_index"] : sm["first_index"] + sm["index_count"]]
        if len(idx_slice) == 0:
            gltf_meshes.append({"name": m["name"], "primitives": []})
            continue
        v_max = int(idx_slice.max()) + 1
        bv = sm["base_vertex"]
        qpos = raw_pos[bv : bv + v_max, :3].astype(np.float32) / 65535.0
        pos = m["lo"][None, :] + qpos * (m["hi"] - m["lo"])[None, :]
        nrm = decode_normal_u32(raw_attr["normal"][bv : bv + v_max])
        u = m["uv_min"][0] + (raw_attr["u"][bv : bv + v_max].astype(np.float32) / 65535.0) * m["uv_scale"][0]
        v = m["uv_min"][1] + (raw_attr["v"][bv : bv + v_max].astype(np.float32) / 65535.0) * m["uv_scale"][1]
        uv = np.stack([u, v], axis=-1).astype(np.float32)

        pos_acc = append_buffer(pos.astype(np.float32), 34962, "VEC3", 5126, with_minmax=True)
        nrm_acc = append_buffer(nrm.astype(np.float32), 34962, "VEC3", 5126)
        uv_acc = append_buffer(uv.astype(np.float32), 34962, "VEC2", 5126)
        idx_acc = append_buffer(idx_slice.astype(np.uint32), 34963, "SCALAR", 5125)

        mat_idx = slot_to_mat_idx[sm["material"]]
        if m["two_sided"]:
            gltf_materials[mat_idx]["doubleSided"] = True

        gltf_meshes.append({
            "name": m["name"] or f"mesh_{m_i}",
            "primitives": [{
                "attributes": {"POSITION": pos_acc, "NORMAL": nrm_acc, "TEXCOORD_0": uv_acc},
                "indices": idx_acc,
                "material": mat_idx,
            }],
        })
        mesh_vert_counts[m_i] = len(idx_slice) // 3

    world_details = []
    total_tris = 0
    for b in batches:
        m_i = b["mesh"]
        if not gltf_meshes[m_i]["primitives"]:
            continue
        sm = submeshes[meshes[m_i]["first_submesh"]]
        sname = slot_map.get(sm["material"], {}).get("name", f"slot_{sm['material']}")
        mname = meshes[m_i]["name"] or f"mesh_{m_i}"
        mesh_dets = details_by_mesh.get(m_i, [])

        for k in range(b["instance_count"]):
            tf = raw_tf[b["first_instance"] + k]  # 3x4 row-major
            M = np.eye(4, dtype=np.float32)
            M[:3, :4] = tf
            rot = M[:3, :3]
            tvec = M[:3, 3]
            # glTF node matrix is column-major
            col_major = [float(x) for x in M.T.reshape(-1)]
            node_idx = len(gltf_nodes)
            gltf_nodes.append({
                "name": f"{mname}_{k}" if b["instance_count"] > 1 else mname,
                "mesh": m_i,
                "matrix": col_major,
                "extras": {
                    "materialSlot": sname,
                    "prototypeId": f"mesh:{m_i}:{sname}",
                    "partId": f"{mname}:{sname}",
                    "source": mname,
                },
            })
            total_tris += mesh_vert_counts.get(m_i, 0)

            # Transform 0x8007 details into world space (Y-up and Z-up)
            if mesh_dets:
                inv_t = np.linalg.inv(rot).T
                scale_est = float(np.cbrt(max(1e-12, abs(np.linalg.det(rot)))))
                for d in mesh_dets:
                    wo = rot @ d["origin"] + tvec
                    we = rot @ d["end"] + tvec
                    wn = inv_t @ d["normal"]
                    wn = wn / max(1e-8, float(np.linalg.norm(wn)))
                    wt = rot @ d["tangent"]
                    wt = wt / max(1e-8, float(np.linalg.norm(wt)))
                    world_details.append({
                        "shape": d["shape"],
                        "profile": d["profile"],
                        "slot": d["slot"] or sname,
                        "part": mname,
                        "origin_yup": [round(float(x), 5) for x in wo],
                        "normal_yup": [round(float(x), 5) for x in wn],
                        "tangent_yup": [round(float(x), 5) for x in wt],
                        "end_yup": [round(float(x), 5) for x in we],
                        "origin_zup": yup_to_zup(wo),
                        "normal_zup": yup_to_zup(wn),
                        "sizeA": round(d["sizeA"] * scale_est, 5),
                        "sizeB": round(d["sizeB"] * scale_est, 5),
                        "sizeC": round(d["sizeC"] * scale_est, 5),
                        "height": round(d["height"] * scale_est, 5),
                        "fillet": round(d["fillet"] * scale_est, 5),
                    })

    while len(bin_chunks) % 4 != 0:
        bin_chunks.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "procgen-coevolution-emesh-to-glb"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(gltf_nodes)))}],
        "nodes": gltf_nodes,
        "meshes": gltf_meshes,
        "materials": gltf_materials,
        "accessors": accessors,
        "bufferViews": buffer_views,
        "buffers": [{"byteLength": len(bin_chunks)}],
    }

    j_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(j_bytes) % 4 != 0:
        j_bytes += b" "

    total_len = 12 + 8 + len(j_bytes) + 8 + len(bin_chunks)
    glb_out.parent.mkdir(parents=True, exist_ok=True)
    with glb_out.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, total_len))
        f.write(struct.pack("<II", len(j_bytes), 0x4E4F534A))
        f.write(j_bytes)
        f.write(struct.pack("<II", len(bin_chunks), 0x004E4942))
        f.write(bin_chunks)

    if details_out is not None:
        details_out.parent.mkdir(parents=True, exist_ok=True)
        details_out.write_text(json.dumps({
            "count": len(world_details),
            "bounds_yup": parsed["bounds"],
            "details": world_details,
        }, indent=2))

    return {
        "glb": str(glb_out),
        "meshes": len(gltf_meshes),
        "instances": len(gltf_nodes),
        "triangles": total_tris,
        "materials": [m["name"] for m in gltf_materials],
        "details_0x8007": len(world_details),
        "bounds_yup": parsed["bounds"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emesh", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--details", default=None)
    args = ap.parse_args()
    parsed = parse_emesh(Path(args.emesh))
    receipt = write_glb_and_details(parsed, Path(args.glb), Path(args.details) if args.details else None)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

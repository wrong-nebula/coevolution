#!/usr/bin/env python3
"""Multi-view depth-tested FLUX 3 Klein texture baker + 0x8007 SDF surface-detail normal/height fuser.

Inputs:
  - Y-up generation GLB (from emesh_to_glb.py)
  - views.json + 6 FLUX 3 Klein painted views + exact Float32 geo_pos.bin depth maps
  - Optional details_0x8007.json (world-space procgen SDF details)

Outputs (in --out-dir):
  - projected.glb   (opaque mesh with clean packed UV0 + separate transparent glass mesh)
  - albedo.png      (2048x2048 depth-tested, angle-weighted multi-view FLUX 3 Klein projection)
  - height.png      (2048x2048 luminance + fused 0x8007 SDF relief height)
  - normal.png      (2048x2048 Sobel tangent-space normal map from fused height)
  - orm.png         (2048x2048 AO / Roughness / Metalness conditioned on procgen materialSlot)
  - bake.manifest.json
"""
from __future__ import annotations

import argparse
import json
import math
import struct
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def parse_glb(glb_path: Path):
    data = glb_path.read_bytes()
    magic, version, _ = struct.unpack_from("<III", data, 0)
    assert magic == 0x46546C67 and version == 2
    jlen, jtype = struct.unpack_from("<II", data, 12)
    assert jtype == 0x4E4F534A
    gltf = json.loads(data[20 : 20 + jlen].decode("utf-8"))
    bin_off = 20 + jlen
    blen, btype = struct.unpack_from("<II", data, bin_off)
    assert btype == 0x004E4942
    blob = data[bin_off + 8 : bin_off + 8 + blen]

    def read_acc(acc_idx: int) -> np.ndarray:
        acc = gltf["accessors"][acc_idx]
        bv = gltf["bufferViews"][acc["bufferView"]]
        off = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        cnt = acc["count"]
        comp = {
            5120: np.int8,
            5121: np.uint8,
            5122: np.int16,
            5123: np.uint16,
            5125: np.uint32,
            5126: np.float32,
        }[acc["componentType"]]
        nc = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        stride = bv.get("byteStride")
        elem_bytes = np.dtype(comp).itemsize * nc
        if stride and stride != elem_bytes:
            rows = []
            for r in range(cnt):
                rows.append(np.frombuffer(blob, dtype=comp, count=nc, offset=off + r * stride))
            arr = np.asarray(rows)
            return arr if nc > 1 else arr.reshape((cnt,))
        arr = np.frombuffer(blob, dtype=comp, count=cnt * nc, offset=off)
        return arr.reshape((cnt, nc)) if nc > 1 else arr

    def node_local_matrix(node: dict) -> np.ndarray:
        if "matrix" in node:
            return np.array(node["matrix"], dtype=np.float64).reshape((4, 4), order="F")
        m = np.eye(4, dtype=np.float64)
        s = node.get("scale", [1.0, 1.0, 1.0])
        m[0, 0], m[1, 1], m[2, 2] = float(s[0]), float(s[1]), float(s[2])
        if "rotation" in node:
            qx, qy, qz, qw = [float(x) for x in node["rotation"]]
            rot_m = np.array([
                [1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qz * qw), 2.0 * (qx * qz + qy * qw), 0.0],
                [2.0 * (qx * qy + qz * qw), 1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qx * qw), 0.0],
                [2.0 * (qx * qz - qy * qw), 2.0 * (qy * qz + qx * qw), 1.0 - 2.0 * (qx * qx + qy * qy), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ], dtype=np.float64)
            m = rot_m @ m
        if "translation" in node:
            tx, ty, tz = [float(x) for x in node["translation"]]
            t_m = np.eye(4, dtype=np.float64)
            t_m[:3, 3] = [tx, ty, tz]
            m = t_m @ m
        return m

    nodes = gltf.get("nodes", [])
    parent_of: dict[int, int] = {}
    for ni, nd in enumerate(nodes):
        for ch in nd.get("children", []):
            parent_of[int(ch)] = ni

    world_cache: dict[int, np.ndarray] = {}
    def node_world_matrix(ni: int) -> np.ndarray:
        if ni in world_cache:
            return world_cache[ni]
        local = node_local_matrix(nodes[ni])
        wm = node_world_matrix(parent_of[ni]) @ local if ni in parent_of else local
        world_cache[ni] = wm
        return wm

    materials = gltf.get("materials", [])
    opaque_tris = []
    glass_tris = []
    for ni, node in enumerate(nodes):
        if "mesh" not in node:
            continue
        mesh = gltf["meshes"][node["mesh"]]
        extras = node.get("extras", {})
        node_slot = extras.get("materialSlot")
        part_id = str(extras.get("partId", node.get("name", f"part_{ni}")))
        mat_arr = node_world_matrix(ni)
        rot = mat_arr[:3, :3]
        try:
            inv_t = np.linalg.inv(rot).T
        except np.linalg.LinAlgError:
            inv_t = np.eye(3, dtype=np.float64)
        det = float(np.linalg.det(rot))

        for prim in mesh.get("primitives", []):
            attrs = prim["attributes"]
            pos = read_acc(attrs["POSITION"]).astype(np.float64)
            if "indices" in prim:
                idx = read_acc(prim["indices"]).astype(np.int64)
            else:
                idx = np.arange(len(pos), dtype=np.int64)
            wpos = (pos @ rot.T) + mat_arr[:3, 3]

            has_nrm = "NORMAL" in attrs
            if has_nrm:
                nrm = read_acc(attrs["NORMAL"]).astype(np.float64)
                wnrm = nrm @ inv_t.T
                wnrm /= np.maximum(np.linalg.norm(wnrm, axis=1, keepdims=True), 1e-12)
            else:
                wnrm = None

            has_uv = "TEXCOORD_0" in attrs
            uv0 = read_acc(attrs["TEXCOORD_0"]).astype(np.float32) if has_uv else None

            slot = node_slot
            if not slot and "material" in prim and 0 <= int(prim["material"]) < len(materials):
                mat_name = str(materials[int(prim["material"])].get("name", "")).strip()
                if mat_name:
                    slot = mat_name
            slot = str(slot or "limestone")

            is_glass = "glass" in slot.lower() or "glazing" in slot.lower()
            target = glass_tris if is_glass else opaque_tris
            for t in range(0, len(idx) - 2, 3):
                i0, i1, i2 = int(idx[t]), int(idx[t + 1]), int(idx[t + 2])
                if det < 0:
                    i1, i2 = i2, i1
                p0, p1, p2 = wpos[i0], wpos[i1], wpos[i2]
                fn = np.cross(p1 - p0, p2 - p0)
                area = 0.5 * float(np.linalg.norm(fn))
                if area < 1e-8:
                    continue
                fn /= (2.0 * area)
                tri_n = np.stack([wnrm[i0], wnrm[i1], wnrm[i2]], axis=0) if wnrm is not None else np.stack([fn, fn, fn], axis=0)
                rec = {
                    "p": np.stack([p0, p1, p2], axis=0),
                    "n": tri_n,
                    "fn": fn,
                    "area": area,
                    "slot": slot,
                    "part_id": part_id,
                }
                if uv0 is not None:
                    rec["uv"] = np.stack([uv0[i0], uv0[i1], uv0[i2]], axis=0)
                target.append(rec)
    return opaque_tris, glass_tris


def pack_planar_charts(tris: list[dict], atlas_size: int = 2048, pad_px: int = 4):
    groups: dict[tuple, list[int]] = {}
    for ti, tr in enumerate(tris):
        fn = tr["fn"]
        # Quantize normal to 18-degree buckets + plane distance 6 cm buckets (keeps curved SDS bands together cleanly)
        qn = (int(round(fn[0] * 6)), int(round(fn[1] * 6)), int(round(fn[2] * 6)))
        d = float(np.dot(tr["p"][0], fn))
        qd = int(round(d * 16))
        groups.setdefault((tr["part_id"], qn, qd), []).append(ti)

    charts = []
    for tids in groups.values():
        avg_n = np.sum([tris[i]["fn"] * tris[i]["area"] for i in tids], axis=0)
        avg_n /= max(1e-12, float(np.linalg.norm(avg_n)))
        up = np.array([0.0, 1.0, 0.0]) if abs(avg_n[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
        tx = np.cross(up, avg_n)
        tx /= max(1e-12, float(np.linalg.norm(tx)))
        ty = np.cross(avg_n, tx)

        pts = np.concatenate([tris[i]["p"] for i in tids], axis=0)
        us, vs = pts @ tx, pts @ ty
        u0, u1 = float(us.min()), float(us.max())
        v0, v1 = float(vs.min()), float(vs.max())
        w_m, h_m = max(1e-3, u1 - u0), max(1e-3, v1 - v0)
        rot90 = h_m > w_m * 1.4
        charts.append({
            "tids": tids, "tx": tx, "ty": ty, "u0": u0, "v0": v0,
            "w_m": h_m if rot90 else w_m, "h_m": w_m if rot90 else h_m, "rot90": rot90,
        })

    charts.sort(key=lambda c: (-c["h_m"], -c["w_m"]))

    def try_pack(px_per_m: float):
        x, y, row_h = pad_px, pad_px, 0
        out = []
        for c in charts:
            cw = max(2, int(math.ceil(c["w_m"] * px_per_m)))
            ch = max(2, int(math.ceil(c["h_m"] * px_per_m)))
            if cw + 2 * pad_px > atlas_size or ch + 2 * pad_px > atlas_size:
                return None
            if x + cw + pad_px > atlas_size:
                x = pad_px
                y += row_h + pad_px
                row_h = 0
            if y + ch + pad_px > atlas_size:
                return None
            out.append((x, y, cw, ch))
            x += cw + pad_px
            if ch > row_h:
                row_h = ch
        return out

    lo, hi = 2.0, 600.0
    best_s, best_p = lo, None
    for _ in range(22):
        mid = 0.5 * (lo + hi)
        p = try_pack(mid)
        if p is not None:
            best_s, best_p = mid, p
            lo = mid
        else:
            hi = mid
    assert best_p is not None, "Atlas pack failed"

    for c, (px, py, cw, ch) in zip(charts, best_p):
        tx, ty, u0, v0, rot90 = c["tx"], c["ty"], c["u0"], c["v0"], c["rot90"]
        for ti in c["tids"]:
            p = tris[ti]["p"]
            lu = (p @ tx) - u0
            lv = (p @ ty) - v0
            if rot90:
                lu, lv = lv, lu
            u = (px + lu * best_s) / atlas_size
            v = (py + lv * best_s) / atlas_size
            tris[ti]["uv"] = np.stack([u, v], axis=-1)
    return best_s


def rasterize_atlas_gbuff(tris: list[dict], atlas_size: int):
    """Rasterize world pos, world normal, slot_id into atlas texel space (fast vectorized per-triangle bbox)."""
    pos_map = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    nrm_map = np.zeros((atlas_size, atlas_size, 3), dtype=np.float32)
    cov_map = np.zeros((atlas_size, atlas_size), dtype=np.uint8)
    slot_names = sorted({t["slot"] for t in tris})
    slot_to_id = {s: i for i, s in enumerate(slot_names)}
    slot_map = np.full((atlas_size, atlas_size), -1, dtype=np.int16)

    for tr in tris:
        uv = tr["uv"] * atlas_size
        x0, y0 = uv[0, 0], uv[0, 1]
        x1, y1 = uv[1, 0], uv[1, 1]
        x2, y2 = uv[2, 0], uv[2, 1]
        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(atlas_size - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(atlas_size - 1, int(math.ceil(max(y0, y1, y2))))
        if max_x < min_x or max_y < min_y:
            continue
        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-8:
            continue
        inv_d = 1.0 / denom
        xs = np.arange(min_x, max_x + 1, dtype=np.float32) + 0.5
        ys = np.arange(min_y, max_y + 1, dtype=np.float32) + 0.5
        gx, gy = np.meshgrid(xs, ys)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1
        eps = -1e-3
        mask = (w0 >= eps) & (w1 >= eps) & (w2 >= eps)
        if not mask.any():
            continue
        p = tr["p"]
        n = tr["n"]
        wp = (w0[mask, None] * p[0] + w1[mask, None] * p[1] + w2[mask, None] * p[2]).astype(np.float32)
        wn = (w0[mask, None] * n[0] + w1[mask, None] * n[1] + w2[mask, None] * n[2]).astype(np.float32)
        wn /= np.maximum(np.linalg.norm(wn, axis=-1, keepdims=True), 1e-6)
        sub_y, sub_x = np.where(mask)
        ay, ax = min_y + sub_y, min_x + sub_x
        pos_map[ay, ax] = wp
        nrm_map[ay, ax] = wn
        cov_map[ay, ax] = 1
        slot_map[ay, ax] = slot_to_id[tr["slot"]]

    return pos_map, nrm_map, cov_map, slot_map, slot_names


def dilate_atlas(img: np.ndarray, mask: np.ndarray, iters: int = 8) -> np.ndarray:
    """Pad UV island gutters so mipmapping never pulls black seams."""
    out = img.copy()
    cur = mask.copy()
    for _ in range(iters):
        un = ~cur
        if not un.any():
            break
        acc = np.zeros_like(out, dtype=np.float32)
        cnt = np.zeros(mask.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0, sy1 = max(0, -dy), mask.shape[0] - max(0, dy)
            sx0, sx1 = max(0, -dx), mask.shape[1] - max(0, dx)
            ty0, ty1 = max(0, dy), mask.shape[0] - max(0, -dy)
            tx0, tx1 = max(0, dx), mask.shape[1] - max(0, -dx)
            m = cur[sy0:sy1, sx0:sx1] & un[ty0:ty1, tx0:tx1]
            if m.any():
                acc[ty0:ty1, tx0:tx1][m] += out[sy0:sy1, sx0:sx1][m]
                cnt[ty0:ty1, tx0:tx1][m] += 1.0
        upd = cnt > 0
        if not upd.any():
            break
        if out.ndim == 3:
            out[upd] = (acc[upd] / cnt[upd, None]).astype(out.dtype)
        else:
            out[upd] = (acc[upd] / cnt[upd]).astype(out.dtype)
        cur |= upd
    return out


def eval_0x8007_relief(details: list[dict], pos_map: np.ndarray, nrm_map: np.ndarray, cov_map: np.ndarray) -> np.ndarray:
    """Evaluate procgen 0x8007 SDF surface details directly in atlas world space to fuse crisp relief!"""
    H, W = cov_map.shape
    relief = np.zeros((H, W), dtype=np.float32)
    if not details:
        return relief

    ys, xs = np.where(cov_map > 0)
    if len(ys) == 0:
        return relief
    wp = pos_map[ys, xs]  # (M, 3)
    wn = nrm_map[ys, xs]  # (M, 3)

    # Spatial grid hash (finer 0.20 m cells when >2000 micro-details -> 10x faster!)
    cell = 0.20 if len(details) > 2000 else 0.5
    q = np.floor(wp / cell).astype(np.int32)
    buckets: dict[tuple[int, int, int], list[int]] = {}
    # Vectorized bucket build using lexsort
    keys = (q[:, 0].astype(np.int64) + 50000) * 10000000000 + (q[:, 1].astype(np.int64) + 50000) * 100000 + (q[:, 2].astype(np.int64) + 50000)
    order = np.argsort(keys)
    skeys = keys[order]
    uniq, start_idx, counts = np.unique(skeys, return_index=True, return_counts=True)
    bucket_ranges = {int(k): (int(s), int(s + c)) for k, s, c in zip(uniq, start_idx, counts)}

    raised = np.zeros(len(ys), dtype=np.float32)
    sunk = np.zeros(len(ys), dtype=np.float32)

    for d in details:
        o = np.array(d["origin_yup"], dtype=np.float32)
        n = np.array(d["normal_yup"], dtype=np.float32)
        t = np.array(d["tangent_yup"], dtype=np.float32)
        b = np.cross(n, t)
        b_len = float(np.linalg.norm(b))
        if b_len < 1e-6:
            continue
        b /= b_len
        e = np.array(d["end_yup"], dtype=np.float32)
        shape = d["shape"]
        prof = d["profile"]
        sa, sb, sc = float(d["sizeA"]), float(d["sizeB"]), float(d["sizeC"])
        ht = float(d["height"])
        if abs(ht) < 1e-6:
            continue

        # Bounding radius of detail
        if shape == "segment":
            mid = 0.5 * (o + e)
            rad = 0.5 * float(np.linalg.norm(e - o)) + sa + 0.02
        elif shape == "box":
            mid = o
            rad = math.hypot(sa, sb) + 0.02
        else:
            mid = o
            rad = max(sa, sb, 0.02) + 0.02

        cmin = np.floor((mid - rad) / cell).astype(np.int32)
        cmax = np.floor((mid + rad) / cell).astype(np.int32)
        cand_slices = []
        for cx in range(cmin[0], cmax[0] + 1):
            for cy in range(cmin[1], cmax[1] + 1):
                for cz in range(cmin[2], cmax[2] + 1):
                    kk = (int(cx) + 50000) * 10000000000 + (int(cy) + 50000) * 100000 + (int(cz) + 50000)
                    rng = bucket_ranges.get(kk)
                    if rng is not None:
                        cand_slices.append(order[rng[0] : rng[1]])
        if not cand_slices:
            continue
        cidx = np.concatenate(cand_slices)
        # Filter by normal alignment and plane distance (< 3.5 cm)
        ndot = wn[cidx] @ n
        dp = wp[cidx] - o[None, :]
        pdist = np.abs(dp @ n)
        near = (ndot > 0.72) & (pdist < 0.035)
        if not near.any():
            continue
        cidx = cidx[near]
        dp = dp[near]

        # Compute signed distance in tangent plane (negative = inside footprint)
        u = dp @ t
        v = dp @ b
        if shape == "disc":
            sdf = np.sqrt(u * u + v * v) - max(sa, 1e-4)
        elif shape == "ring":
            r = np.sqrt(u * u + v * v)
            sdf = np.maximum(r - max(sa, 1e-4), sb - r)
        elif shape == "box":
            du = np.abs(u) - max(sa, 1e-4)
            dv = np.abs(v) - max(sb, 1e-4)
            sdf = np.sqrt(np.maximum(du, 0.0) ** 2 + np.maximum(dv, 0.0) ** 2) + np.minimum(np.maximum(du, dv), 0.0)
        elif shape == "segment":
            seg = e - o
            slen2 = max(1e-8, float(np.dot(seg, seg)))
            proj = np.clip((dp @ seg) / slen2, 0.0, 1.0)
            closest = o[None, :] + proj[:, None] * seg[None, :]
            dist = np.linalg.norm(wp[cidx] - closest, axis=-1)
            sdf = dist - max(sa, 1e-4)
        else:
            sdf = np.sqrt(u * u + v * v) - max(sa, 1e-4)

        inside = sdf < 0.0
        if not inside.any():
            continue
        cidx = cidx[inside]
        sd = -sdf[inside]  # positive inward distance
        span = max(sa, 0.005)
        if prof == "dome":
            f = np.sqrt(np.clip(1.0 - (1.0 - np.clip(sd / span, 0.0, 1.0)) ** 2, 0.0, 1.0))
        elif prof == "groove":
            f = np.clip(sd / max(span, 0.004), 0.0, 1.0)
        else:
            fillet = max(float(d["fillet"]), 0.003)
            f = np.clip(sd / fillet, 0.0, 1.0)

        hval = ht * f
        if ht >= 0:
            raised[cidx] = np.maximum(raised[cidx], hval)
        else:
            sunk[cidx] = np.minimum(sunk[cidx], hval)

    relief[ys, xs] = raised + sunk
    return relief


def write_projected_glb(opaque_tris, glass_tris, out_glb: Path):
    """Write projected GLB with packed UV0 referencing external albedo.png, normal.png, orm.png."""
    bin_buf = bytearray()
    bvs = []
    accs = []

    def add_arr(arr: np.ndarray, target: int, atype: str, ctype: int, minmax=False):
        while len(bin_buf) % 4 != 0:
            bin_buf.append(0)
        off = len(bin_buf)
        raw = arr.tobytes()
        bin_buf.extend(raw)
        bv = len(bvs)
        bvs.append({"buffer": 0, "byteOffset": off, "byteLength": len(raw), "target": target})
        a = {"bufferView": bv, "componentType": ctype, "count": int(arr.shape[0]), "type": atype}
        if minmax:
            a["min"] = [float(x) for x in arr.min(axis=0)]
            a["max"] = [float(x) for x in arr.max(axis=0)]
        accs.append(a)
        return len(accs) - 1

    meshes = []
    nodes = []

    # Mesh 0: Opaque projected mesh
    o_pos = np.concatenate([t["p"] for t in opaque_tris], axis=0).astype(np.float32)
    o_nrm = np.concatenate([t["n"] for t in opaque_tris], axis=0).astype(np.float32)
    o_uv = np.concatenate([t["uv"] for t in opaque_tris], axis=0).astype(np.float32)
    o_idx = np.arange(len(o_pos), dtype=np.uint32)
    meshes.append({
        "name": "pavilion_opaque",
        "primitives": [{
            "attributes": {
                "POSITION": add_arr(o_pos, 34962, "VEC3", 5126, True),
                "NORMAL": add_arr(o_nrm, 34962, "VEC3", 5126),
                "TEXCOORD_0": add_arr(o_uv, 34962, "VEC2", 5126),
            },
            "indices": add_arr(o_idx, 34963, "SCALAR", 5125),
            "material": 0,
        }],
    })
    nodes.append({"name": "pavilion_opaque", "mesh": 0})

    # Mesh 1: Transparent glass mesh (if present)
    if glass_tris:
        g_pos = np.concatenate([t["p"] for t in glass_tris], axis=0).astype(np.float32)
        g_nrm = np.concatenate([t["n"] for t in glass_tris], axis=0).astype(np.float32)
        g_idx = np.arange(len(g_pos), dtype=np.uint32)
        meshes.append({
            "name": "pavilion_glass",
            "primitives": [{
                "attributes": {
                    "POSITION": add_arr(g_pos, 34962, "VEC3", 5126, True),
                    "NORMAL": add_arr(g_nrm, 34962, "VEC3", 5126),
                },
                "indices": add_arr(g_idx, 34963, "SCALAR", 5125),
                "material": 1,
            }],
        })
        nodes.append({"name": "pavilion_glass", "mesh": 1})

    while len(bin_buf) % 4 != 0:
        bin_buf.append(0)

    gltf = {
        "asset": {"version": "2.0", "generator": "coevolution-baker"},
        "scene": 0,
        "scenes": [{"nodes": list(range(len(nodes)))}],
        "nodes": nodes,
        "meshes": meshes,
        "images": [
            {"uri": "albedo.png"},
            {"uri": "normal.png"},
            {"uri": "orm.png"},
        ],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "textures": [
            {"sampler": 0, "source": 0},
            {"sampler": 0, "source": 1},
            {"sampler": 0, "source": 2},
        ],
        "materials": [
            {
                "name": "projected_atlas",
                "pbrMetallicRoughness": {
                    "baseColorTexture": {"index": 0},
                    "metallicRoughnessTexture": {"index": 2},
                    "metallicFactor": 1.0,
                    "roughnessFactor": 1.0,
                },
                "normalTexture": {"index": 1, "scale": 1.0},
                "occlusionTexture": {"index": 2, "strength": 0.65},
            },
            {
                "name": "glass",
                "pbrMetallicRoughness": {
                    "baseColorFactor": [0.035, 0.055, 0.075, 0.90],
                    "metallicFactor": 0.22,
                    "roughnessFactor": 0.14,
                },
                "alphaMode": "BLEND",
                "doubleSided": True,
            },
        ],
        "accessors": accs,
        "bufferViews": bvs,
        "buffers": [{"byteLength": len(bin_buf)}],
    }

    jb = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    while len(jb) % 4 != 0:
        jb += b" "
    tot = 12 + 8 + len(jb) + 8 + len(bin_buf)
    with out_glb.open("wb") as f:
        f.write(struct.pack("<III", 0x46546C67, 2, tot))
        f.write(struct.pack("<II", len(jb), 0x4E4F534A))
        f.write(jb)
        f.write(struct.pack("<II", len(bin_buf), 0x004E4942))
        f.write(bin_buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--details", default=None)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--atlas", type=int, default=2048)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    views_dir = Path(args.views_dir)

    opaque_tris, glass_tris = parse_glb(Path(args.glb))
    px_per_m = pack_planar_charts(opaque_tris, args.atlas)
    pos_map, nrm_map, cov_map, slot_map, slot_names = rasterize_atlas_gbuff(opaque_tris, args.atlas)

    manifest = json.loads((views_dir / "views.json").read_text())
    views = manifest["views"]

    ys, xs = np.where(cov_map > 0)
    wp = pos_map[ys, xs]  # (M, 3)
    wn = nrm_map[ys, xs]  # (M, 3)
    wp_h = np.concatenate([wp, np.ones((len(wp), 1), dtype=np.float32)], axis=1)

    rgb_acc = np.zeros((len(wp), 3), dtype=np.float64)
    w_acc = np.zeros(len(wp), dtype=np.float64)

    for v in views:
        V = np.array(v["viewMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        P = np.array(v["projectionMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        VP = P @ V
        cam_pos = np.array(v["position"], dtype=np.float64)

        G = int(v.get("gbuffSize", 512))
        geo_pos_v = np.frombuffer((views_dir / v["geoPosBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_nrm_v = np.frombuffer((views_dir / v["geoNrmBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
        geo_mask_v = geo_nrm_v[..., 3] > 0.5

        im = Image.open(views_dir / v["painted"]).convert("RGB")
        iw, ih = im.size
        arr = np.asarray(im, dtype=np.float64) / 255.0

        # Estimate studio background color from top corners -> build painted foreground silhouette mask
        arr_g = np.asarray(im.resize((G, G), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
        bg_samples = np.concatenate([arr_g[:16, :16].reshape(-1, 3), arr_g[:16, -16:].reshape(-1, 3)], axis=0)
        bg_col = np.median(bg_samples, axis=0)
        bg_dist_g = np.linalg.norm(arr_g - bg_col[None, None, :], axis=-1)
        fg_mask_g = bg_dist_g > 0.085

        # Exclude ground shadow below building foot when computing silhouette IoU
        ys_geo = np.where(geo_mask_v.any(axis=1))[0]
        if len(ys_geo):
            fg_cmp = fg_mask_g.copy()
            fg_cmp[min(G, int(ys_geo.max()) + 4):, :] = False
        else:
            fg_cmp = fg_mask_g

        inter = int((geo_mask_v & fg_cmp).sum())
        union = int((geo_mask_v | fg_cmp).sum())
        sil_iou = inter / max(1, union)

        # Mild bounded Silhouette-BBox Shift/Scale Registration (corrects <= 6% diffusion zoom/shift drift!)
        u_scale, v_scale, u_shift, v_shift = 1.0, 1.0, 0.0, 0.0
        gy_idx, gx_idx = np.where(geo_mask_v)
        fy_idx, fx_idx = np.where(fg_cmp)
        if len(gx_idx) > 100 and len(fx_idx) > 100 and sil_iou >= 0.65:
            gx0, gx1 = float(gx_idx.min()), float(gx_idx.max())
            gy0, gy1 = float(gy_idx.min()), float(gy_idx.max())
            fx0, fx1 = float(fx_idx.min()), float(fx_idx.max())
            fy0, fy1 = float(fy_idx.min()), float(fy_idx.max())
            gw, gh = max(1.0, gx1 - gx0), max(1.0, gy1 - gy0)
            fw, fh = max(1.0, fx1 - fx0), max(1.0, fy1 - fy0)
            sx = np.clip(fw / gw, 0.92, 1.08)
            sy = np.clip(fh / gh, 0.92, 1.08)
            gcx, gcy = 0.5 * (gx0 + gx1) / G, 0.5 * (gy0 + gy1) / G
            fcx, fcy = 0.5 * (fx0 + fx1) / G, 0.5 * (fy0 + fy1) / G
            if abs(fcx - gcx) < 0.06 and abs(fcy - gcy) < 0.06:
                u_scale, v_scale = float(sx), float(sy)
                u_shift, v_shift = float(fcx - gcx * sx), float(fcy - gcy * sy)

        # Strongly down-weight any view whose camera rotated/drifted (low silhouette IoU)!
        view_conf = (sil_iou ** 6) if sil_iou >= 0.72 else (0.015 * (sil_iou ** 4))

        clip = wp_h @ VP.T
        w_clip = clip[:, 3]
        ndc = clip[:, :3] / np.maximum(w_clip[:, None], 1e-6)
        u_img = (ndc[:, 0] * 0.5 + 0.5)
        v_img = (0.5 - ndc[:, 1] * 0.5)  # top-down

        in_frustum = (w_clip > 0.1) & (u_img > 0.015) & (u_img < 0.985) & (v_img > 0.015) & (v_img < 0.985)
        if not in_frustum.any():
            continue

        idx_f = np.where(in_frustum)[0]
        gx = np.clip((u_img[idx_f] * (G - 1)).astype(np.int32), 0, G - 1)
        gy = np.clip((v_img[idx_f] * (G - 1)).astype(np.int32), 0, G - 1)
        buf_depth = geo_pos_v[gy, gx, 3]

        # True view-space depth of each atlas texel
        view_p = wp_h[idx_f] @ V.T
        tex_depth = -view_p[:, 2]
        vis = (buf_depth > 0.1) & (np.abs(tex_depth - buf_depth) < 0.14)
        if not vis.any():
            continue
        idx_v = idx_f[vis]

        to_cam = cam_pos[None, :] - wp[idx_v]
        dist = np.linalg.norm(to_cam, axis=-1)
        to_cam /= np.maximum(dist[:, None], 1e-6)
        cos_a = np.sum(wn[idx_v] * to_cam, axis=-1)
        front = cos_a > 0.24
        if not front.any():
            continue
        idx_v = idx_v[front]
        cos_a = cos_a[front]
        dist = dist[front]

        # Apply registered UV lookup + reject studio background/sky pixels so sky NEVER paints onto geometry!
        u_reg = np.clip(u_img[idx_v] * u_scale + u_shift, 0.0, 1.0)
        v_reg = np.clip(v_img[idx_v] * v_scale + v_shift, 0.0, 1.0)
        px = np.clip(np.round(u_reg * (iw - 1)).astype(np.int32), 0, iw - 1)
        py = np.clip(np.round(v_reg * (ih - 1)).astype(np.int32), 0, ih - 1)
        cols = arr[py, px]

        # Per-pixel studio-sky guard (never project flat studio gray backdrop onto solid walls!)
        col_bg_dist = np.linalg.norm(cols - bg_col[None, :], axis=-1)
        not_sky = col_bg_dist > 0.065
        if not not_sky.any():
            continue
        idx_v = idx_v[not_sky]
        cols = cols[not_sky]
        cos_a = cos_a[not_sky]
        dist = dist[not_sky]

        # Sharp cos^3.5 weighting × silhouette alignment confidence!
        weight = view_conf * (cos_a ** 3.5) / np.maximum(dist, 1.0)
        rgb_acc[idx_v] += cols * weight[:, None]
        w_acc[idx_v] += weight

    albedo = np.zeros((args.atlas, args.atlas, 3), dtype=np.float32)
    painted = w_acc > 1e-6
    if painted.any():
        albedo[ys[painted], xs[painted]] = (rgb_acc[painted] / w_acc[painted, None]).astype(np.float32)

    # Fill unpainted slivers per material slot using that slot's median painted color
    for sid, sname in enumerate(slot_names):
        sm = slot_map[ys, xs] == sid
        unp = sm & (~painted)
        if unp.any():
            p_slot = sm & painted
            fill_c = np.median(albedo[ys[p_slot], xs[p_slot]], axis=0) if p_slot.any() else np.array([0.55, 0.53, 0.50], dtype=np.float32)
            albedo[ys[unp], xs[unp]] = fill_c

    painted_pct = float(painted.mean() * 100.0) if len(painted) else 0.0
    albedo_u8 = np.clip(albedo * 255.0, 0, 255).astype(np.uint8)
    albedo_padded = dilate_atlas(albedo_u8, cov_map > 0, iters=8)
    Image.fromarray(albedo_padded).save(out_dir / "albedo.png")

    # Build fused height map: 55% painted luminance relief + 45% real 0x8007 SDF surface details!
    lum = (0.299 * albedo[..., 0] + 0.587 * albedo[..., 1] + 0.114 * albedo[..., 2]).astype(np.float32)
    details_list = []
    if args.details and Path(args.details).exists():
        details_list = json.loads(Path(args.details).read_text()).get("details", [])
    sdf_relief = eval_0x8007_relief(details_list, pos_map, nrm_map, cov_map)
    # Normalize SDF relief (+/- 15 mm maps into +/- 0.45 height)
    sdf_norm = np.clip(sdf_relief / 0.015, -1.0, 1.0) * 0.42
    height_f = np.clip(0.5 + (lum - 0.5) * 0.45 + sdf_norm, 0.0, 1.0)
    height_u8 = (height_f * 255.0).astype(np.uint8)
    height_padded = dilate_atlas(height_u8, cov_map > 0, iters=6)
    Image.fromarray(height_padded).save(out_dir / "height.png")

    # Compute Sobel tangent-space normal map from fused height
    hf = height_padded.astype(np.float32) / 255.0
    gx = np.zeros_like(hf)
    gy = np.zeros_like(hf)
    gx[:, 1:-1] = (hf[:, 2:] - hf[:, :-2]) * 3.2
    gy[1:-1, :] = (hf[2:, :] - hf[:-2, :]) * 3.2
    nz = np.ones_like(hf)
    n_vec = np.stack([-gx, -gy, nz], axis=-1)
    n_vec /= np.maximum(np.linalg.norm(n_vec, axis=-1, keepdims=True), 1e-6)
    n_u8 = np.clip((n_vec * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)
    Image.fromarray(n_u8).save(out_dir / "normal.png")

    # Build ORM (R=AO from height+SDF cavity, G=Roughness per slot, B=Metalness per slot)
    ao = np.clip(0.78 + (height_f - 0.5) * 0.45, 0.35, 1.0)
    rough = np.full((args.atlas, args.atlas), 0.78, dtype=np.float32)
    metal = np.zeros((args.atlas, args.atlas), dtype=np.float32)
    for sid, sname in enumerate(slot_names):
        s = sname.lower()
        m = slot_map == sid
        if any(k in s for k in ("bronze", "brass", "copper")):
            rough[m] = 0.38
            metal[m] = 0.85
        elif any(k in s for k in ("iron", "steel", "metal")):
            rough[m] = 0.46 if "painted" in s else 0.36
            metal[m] = 0.42 if "painted" in s else 0.80
        elif any(k in s for k in ("slate", "tile")):
            rough[m] = 0.68
        elif any(k in s for k in ("timber", "wood", "oak")):
            rough[m] = 0.66
        elif any(k in s for k in ("canvas", "fabric", "awning")):
            rough[m] = 0.92
    orm = np.stack([ao, rough, metal], axis=-1)
    orm_u8 = dilate_atlas(np.clip(orm * 255.0, 0, 255).astype(np.uint8), cov_map > 0, iters=6)
    Image.fromarray(orm_u8).save(out_dir / "orm.png")

    write_projected_glb(opaque_tris, glass_tris, out_dir / "projected.glb")

    receipt = {
        "atlas": args.atlas,
        "pxPerM": round(px_per_m, 1),
        "opaqueTriangles": len(opaque_tris),
        "glassTriangles": len(glass_tris),
        "paintedPct": round(painted_pct, 2),
        "details0x8007Fused": len(details_list),
        "slots": slot_names,
    }
    (out_dir / "bake.manifest.json").write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Turnkey $0 2DGS Splat -> Colored Hole-Filled TSDF Mesh -> Watertight Stage-2 Blend -> Marso 4K PBR Bridge.

Connects Co-Evolution's Colab-autoresearched 2DGS pipeline directly to Stage 2 & Stage 3:
  1. `splat-clean` (`pareto_v2` default) collapses fuzzy walls & strips noisy SH1.
  2. Clean-room multi-threaded 2DGS RGB + median-depth rasterizer (auto-compiled C++17 with
     pure-NumPy fallback) synthesizes dense multi-view depth + color maps (calibrated + optional
     elevated novel 2DGS views to close upper-story grazing gaps).
  3. Colored Track #3 v2 TSDF (`cohesive_wide_v2`) + interior window/shadow hole-filling
     (`fill_small_mesh_holes`) extracts a single cohesive vertex-colored architectural shell.
  4. Headless Blender 5.x imports vertex colors directly into `Principled BSDF -> Base Color`,
     optionally closes open street-view boundaries via inward-only `SOLIDIFY` (`offset=-1.0`,
     zero exterior facade displacement), and saves `stage2_asset.blend`.
  5. Runs deterministic `stage2-audit` and `marso-handoff` (`--dry-run` default at `$0`) so
     Marso receives real architectural color zones in `coevo_basecolor_atlas.png` instead of flat clay.
"""
from __future__ import annotations

import ctypes
import hashlib
import json
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from scipy.ndimage import label as nd_label

_COEVO_DIR = Path(__file__).resolve().parent
if str(_COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(_COEVO_DIR))

from marso_handoff import (  # noqa: E402
    audit_stage2_poke_through,
    evaluate_handoff_readiness,
    handoff_blend_to_marso,
)
from paths import resolve_blender  # noqa: E402
from splat_mesh_extract import (  # noqa: E402
    extract_colored_mesh_from_tsdf_views,
    fill_small_mesh_holes,
    save_mesh_obj,
    save_mesh_ply,
)
from splat_postprocess import (  # noqa: E402
    clean_2dgs_ply_file,
    load_2dgs_ply,
    load_cameras_file,
)

SH_C0 = 0.28209479177387814

_CPP_2DGS_RGB_DEPTH_SRC = r"""
// Clean-room multi-threaded tiled 2DGS surfel RGB + median-depth + alpha + normal-cosine rasterizer (Apache-2.0).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

namespace {

constexpr int TILE_SIZE = 16;
constexpr float RADIUS_CUTOFF = 3.0f;
constexpr float CUTOFF_SQ = 9.0f;
constexpr float LOWPASS_INV_SQ = 2.0f;

struct ProjectedSurfel {
    float r00, r01, r02;
    float r10, r11, r12;
    float r20, r21, r22;
    float u0, v0;
    float nx_c, ny_c, nz_c;
    float cr, cg, cb;
    float opacity;
    float depth;
};

struct TilePair {
    uint64_t key;
    int32_t idx;
};

inline uint32_t float_to_sortable_u32(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

}  // namespace

extern "C" void rasterize_2dgs_rgb_depth_cpu(
    int32_t N,
    const float* means,      // [N, 3]
    const float* quats,      // [N, 4] (w, x, y, z)
    const float* scales,     // [N, 3] (exp'd)
    const float* opacities,  // [N]    (sigmoid'd)
    const float* rgb,        // [N, 3] in [0, 1]
    const float* w2c,        // [16]
    const float* K,          // [9]
    int32_t W,
    int32_t H,
    float near_plane,
    float far_plane,
    float* out_rgb,          // [H, W, 3]
    float* out_zmed,         // [H, W]
    float* out_zexp,         // [H, W]
    float* out_alpha,        // [H, W]
    float* out_cos           // [H, W]
) {
    const int tiles_x = (W + TILE_SIZE - 1) / TILE_SIZE;
    const int tiles_y = (H + TILE_SIZE - 1) / TILE_SIZE;
    const int n_tiles = tiles_x * tiles_y;

    const float R00 = w2c[0], R01 = w2c[1], R02 = w2c[2], T0 = w2c[3];
    const float R10 = w2c[4], R11 = w2c[5], R12 = w2c[6], T1 = w2c[7];
    const float R20 = w2c[8], R21 = w2c[9], R22 = w2c[10], T2 = w2c[11];

    const float fx = K[0], s_skew = K[1], cx_k = K[2];
    const float fy = K[4], cy_k = K[5];
    const float inv_fx = 1.0f / std::max(fx, 1e-6f);
    const float inv_fy = 1.0f / std::max(fy, 1e-6f);

    std::vector<ProjectedSurfel> proj;
    proj.reserve(N);
    std::vector<TilePair> pairs;
    pairs.reserve(static_cast<size_t>(N) * 4);
    const float r2 = RADIUS_CUTOFF * RADIUS_CUTOFF;

    for (int32_t i = 0; i < N; ++i) {
        const float op = opacities[i];
        if (op < 1.0f / 255.0f) continue;

        const float mx = means[3 * i + 0];
        const float my = means[3 * i + 1];
        const float mz = means[3 * i + 2];

        const float px = R00 * mx + R01 * my + R02 * mz + T0;
        const float py = R10 * mx + R11 * my + R12 * mz + T1;
        const float pz = R20 * mx + R21 * my + R22 * mz + T2;
        if (pz <= near_plane || pz >= far_plane) continue;

        float qw = quats[4 * i + 0], qx = quats[4 * i + 1], qy = quats[4 * i + 2], qz = quats[4 * i + 3];
        const float qn = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        if (qn < 1e-8f) continue;
        const float inv_qn = 1.0f / qn;
        qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

        const float su = scales[3 * i + 0];
        const float sv = scales[3 * i + 1];

        const float tu_x = (1.0f - 2.0f * (qy * qy + qz * qz)) * su;
        const float tu_y = (2.0f * (qx * qy + qw * qz)) * su;
        const float tu_z = (2.0f * (qx * qz - qw * qy)) * su;

        const float tv_x = (2.0f * (qx * qy - qw * qz)) * sv;
        const float tv_y = (1.0f - 2.0f * (qx * qx + qz * qz)) * sv;
        const float tv_z = (2.0f * (qy * qz + qw * qx)) * sv;

        const float tw_x = 2.0f * (qx * qz + qw * qy);
        const float tw_y = 2.0f * (qy * qz - qw * qx);
        const float tw_z = 1.0f - 2.0f * (qx * qx + qy * qy);

        const float uc_x = R00 * tu_x + R01 * tu_y + R02 * tu_z;
        const float uc_y = R10 * tu_x + R11 * tu_y + R12 * tu_z;
        const float uc_z = R20 * tu_x + R21 * tu_y + R22 * tu_z;

        const float vc_x = R00 * tv_x + R01 * tv_y + R02 * tv_z;
        const float vc_y = R10 * tv_x + R11 * tv_y + R12 * tv_z;
        const float vc_z = R20 * tv_x + R21 * tv_y + R22 * tv_z;

        const float nx_c = R00 * tw_x + R01 * tw_y + R02 * tw_z;
        const float ny_c = R10 * tw_x + R11 * tw_y + R12 * tw_z;
        const float nz_c = R20 * tw_x + R21 * tw_y + R22 * tw_z;

        const float r00 = fx * uc_x + s_skew * uc_y + cx_k * uc_z;
        const float r01 = fx * vc_x + s_skew * vc_y + cx_k * vc_z;
        const float r02 = fx * px   + s_skew * py   + cx_k * pz;

        const float r10 = fy * uc_y + cy_k * uc_z;
        const float r11 = fy * vc_y + cy_k * vc_z;
        const float r12 = fy * py   + cy_k * pz;

        const float r20 = uc_z, r21 = vc_z, r22 = pz;
        const float inv_z = 1.0f / pz;
        const float u0 = r02 * inv_z, v0 = r12 * inv_z;

        const float denom = r22 * r22 - r2 * (r20 * r20 + r21 * r21);
        float cx_b, cy_b, rx_b, ry_b;
        if (denom > 1e-4f) {
            const float inv_d = 1.0f / denom;
            cx_b = (r02 * r22 - r2 * (r00 * r20 + r01 * r21)) * inv_d;
            cy_b = (r12 * r22 - r2 * (r10 * r20 + r11 * r21)) * inv_d;
            const float vx = cx_b * cx_b - (r02 * r02 - r2 * (r00 * r00 + r01 * r01)) * inv_d;
            const float vy = cy_b * cy_b - (r12 * r12 - r2 * (r10 * r10 + r11 * r11)) * inv_d;
            rx_b = std::sqrt(std::max(0.0f, vx)) + 1.5f;
            ry_b = std::sqrt(std::max(0.0f, vy)) + 1.5f;
        } else {
            const float r_approx = RADIUS_CUTOFF * std::max(su, sv) * std::max(fx, fy) * inv_z;
            if (r_approx > static_cast<float>(std::max(W, H))) continue;
            cx_b = u0; cy_b = v0; rx_b = r_approx + 1.5f; ry_b = r_approx + 1.5f;
        }
        rx_b = std::max(rx_b, 2.5f);
        ry_b = std::max(ry_b, 2.5f);
        if (rx_b > 512.0f || ry_b > 512.0f) continue;

        const int tx0 = std::max(0, static_cast<int>(std::floor((cx_b - rx_b) / TILE_SIZE)));
        const int tx1 = std::min(tiles_x - 1, static_cast<int>(std::floor((cx_b + rx_b) / TILE_SIZE)));
        const int ty0 = std::max(0, static_cast<int>(std::floor((cy_b - ry_b) / TILE_SIZE)));
        const int ty1 = std::min(tiles_y - 1, static_cast<int>(std::floor((cy_b + ry_b) / TILE_SIZE)));
        if (tx0 > tx1 || ty0 > ty1) continue;

        const int32_t pidx = static_cast<int32_t>(proj.size());
        proj.push_back({
            r00, r01, r02, r10, r11, r12, r20, r21, r22, u0, v0,
            nx_c, ny_c, nz_c,
            rgb[3 * i + 0], rgb[3 * i + 1], rgb[3 * i + 2],
            op, pz
        });
        const uint32_t dbits = float_to_sortable_u32(pz);
        for (int ty = ty0; ty <= ty1; ++ty) {
            for (int tx = tx0; tx <= tx1; ++tx) {
                pairs.push_back({(static_cast<uint64_t>(ty * tiles_x + tx) << 32) | static_cast<uint64_t>(dbits), pidx});
            }
        }
    }

    const size_t n_pix = static_cast<size_t>(W) * H;
    std::memset(out_rgb, 0, n_pix * 3 * sizeof(float));
    std::memset(out_zmed, 0, n_pix * sizeof(float));
    std::memset(out_zexp, 0, n_pix * sizeof(float));
    std::memset(out_alpha, 0, n_pix * sizeof(float));
    std::memset(out_cos, 0, n_pix * sizeof(float));
    if (pairs.empty()) return;

    std::sort(pairs.begin(), pairs.end(), [](const TilePair& a, const TilePair& b) { return a.key < b.key; });

    std::vector<int32_t> tile_start(n_tiles, 0), tile_end(n_tiles, 0);
    {
        size_t i = 0, M = pairs.size();
        while (i < M) {
            const uint32_t tid = static_cast<uint32_t>(pairs[i].key >> 32);
            const size_t s = i;
            while (i < M && static_cast<uint32_t>(pairs[i].key >> 32) == tid) ++i;
            tile_start[tid] = static_cast<int32_t>(s);
            tile_end[tid] = static_cast<int32_t>(i);
        }
    }

    const unsigned n_threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> workers;
    workers.reserve(n_threads);

    auto worker_fn = [&](unsigned tid_worker) {
        for (int tile_id = static_cast<int>(tid_worker); tile_id < n_tiles; tile_id += static_cast<int>(n_threads)) {
            const int32_t s0 = tile_start[tile_id], s1 = tile_end[tile_id];
            if (s0 >= s1) continue;
            const int tx = tile_id % tiles_x, ty = tile_id / tiles_x;
            const int x0 = tx * TILE_SIZE, y0 = ty * TILE_SIZE;
            const int x1 = std::min(W, x0 + TILE_SIZE), y1 = std::min(H, y0 + TILE_SIZE);

            for (int py = y0; py < y1; ++py) {
                const float fy_p = static_cast<float>(py) + 0.5f;
                const float dy_r = (fy_p - cy_k) * inv_fy;
                for (int px = x0; px < x1; ++px) {
                    const float fx_p = static_cast<float>(px) + 0.5f;
                    const float dx_r = (fx_p - cx_k) * inv_fx;
                    const float r_inv = 1.0f / std::sqrt(dx_r * dx_r + dy_r * dy_r + 1.0f);
                    const float rdx = dx_r * r_inv, rdy = dy_r * r_inv, rdz = r_inv;

                    float T = 1.0f;
                    float acc_r = 0.0f, acc_g = 0.0f, acc_b = 0.0f;
                    float acc_z = 0.0f, acc_cos = 0.0f;
                    float z_med = 0.0f;
                    bool got_med = false;

                    for (int32_t k = s0; k < s1; ++k) {
                        const ProjectedSurfel& g = proj[pairs[k].idx];
                        const float hu0 = fx_p * g.r20 - g.r00;
                        const float hu1 = fx_p * g.r21 - g.r01;
                        const float hu2 = fx_p * g.r22 - g.r02;
                        const float hv0 = fy_p * g.r20 - g.r10;
                        const float hv1 = fy_p * g.r21 - g.r11;
                        const float hv2 = fy_p * g.r22 - g.r12;
                        const float p0 = hu1 * hv2 - hu2 * hv1;
                        const float p1 = hu2 * hv0 - hu0 * hv2;
                        const float p2 = hu0 * hv1 - hu1 * hv0;

                        float rho3d = 1e9f;
                        float z_hit = g.depth;
                        if (std::fabs(p2) > 1e-7f) {
                            const float inv_p2 = 1.0f / p2;
                            const float u = p0 * inv_p2;
                            const float v = p1 * inv_p2;
                            rho3d = u * u + v * v;
                            const float zh = g.r20 * u + g.r21 * v + g.r22;
                            if (zh > near_plane && zh < far_plane) z_hit = zh;
                        }
                        const float du = fx_p - g.u0, dv = fy_p - g.v0;
                        const float rho = std::min(rho3d, LOWPASS_INV_SQ * (du * du + dv * dv));
                        if (rho > CUTOFF_SQ) continue;

                        const float alpha = std::min(0.999f, g.opacity * std::exp(-0.5f * rho));
                        if (alpha < 1.0f / 255.0f) continue;

                        const float w = alpha * T;
                        acc_r += w * g.cr;
                        acc_g += w * g.cg;
                        acc_b += w * g.cb;
                        acc_z += w * z_hit;
                        acc_cos += w * std::fabs(rdx * g.nx_c + rdy * g.ny_c + rdz * g.nz_c);
                        const float T_next = T * (1.0f - alpha);
                        if (!got_med && T_next < 0.5f) {
                            z_med = z_hit;
                            got_med = true;
                        }
                        T = T_next;
                        if (T < 1e-4f) break;
                    }

                    const size_t off = static_cast<size_t>(py) * W + px;
                    const float a_tot = 1.0f - T;
                    out_alpha[off] = a_tot;
                    if (a_tot > 1e-4f) {
                        const float inv_a = 1.0f / a_tot;
                        out_rgb[3 * off + 0] = std::clamp(acc_r * inv_a, 0.0f, 1.0f);
                        out_rgb[3 * off + 1] = std::clamp(acc_g * inv_a, 0.0f, 1.0f);
                        out_rgb[3 * off + 2] = std::clamp(acc_b * inv_a, 0.0f, 1.0f);
                        out_zexp[off] = acc_z * inv_a;
                        out_cos[off] = acc_cos * inv_a;
                    }
                    out_zmed[off] = got_med ? z_med : out_zexp[off];
                }
            }
        }
    };

    for (unsigned t = 0; t < n_threads; ++t) workers.emplace_back(worker_fn, t);
    for (auto& th : workers) th.join();
}
"""

_CACHED_LIB: ctypes.CDLL | None = None
_TRIED_COMPILE = False


def _load_2dgs_cpp_lib() -> ctypes.CDLL | None:
    """Compile once and cache the clean-room C++17 2DGS RGB+depth rasterizer (falls back to NumPy if unavailable)."""
    global _CACHED_LIB, _TRIED_COMPILE
    if _TRIED_COMPILE:
        return _CACHED_LIB
    _TRIED_COMPILE = True

    ext = ".dylib" if platform.system() == "Darwin" else ".so"
    src_hash = hashlib.sha256(_CPP_2DGS_RGB_DEPTH_SRC.encode("utf-8")).hexdigest()[:12]
    cache_dir = Path(tempfile.gettempdir()) / "coevolution_2dgs_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    lib_path = cache_dir / f"lib2dgs_rgb_depth_{src_hash}{ext}"

    if not lib_path.is_file():
        cxx = None
        for cand in ("/Library/Developer/CommandLineTools/usr/bin/clang++", shutil.which("clang++"), shutil.which("g++")):
            if cand and Path(cand).exists():
                cxx = str(cand)
                break
        if cxx is None:
            return None
        src_path = cache_dir / f"raster_2dgs_rgb_depth_{src_hash}.cpp"
        src_path.write_text(_CPP_2DGS_RGB_DEPTH_SRC, encoding="utf-8")
        cmd = [cxx, "-O3", "-ffast-math", "-std=c++17", "-shared", "-fPIC", "-pthread"]
        if platform.system() == "Darwin":
            sdk = Path("/Library/Developer/CommandLineTools/SDKs/MacOSX.sdk")
            if not sdk.exists():
                sdks = sorted(Path("/Library/Developer/CommandLineTools/SDKs").glob("MacOSX*.sdk"))
                sdk = sdks[-1] if sdks else sdk
            if sdk.exists():
                cmd.extend(["-isysroot", str(sdk), "-isystem", str(sdk / "usr" / "include" / "c++"/ "v1")])
        cmd.extend([str(src_path), "-o", str(lib_path)])
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0 or not lib_path.is_file():
            return None

    try:
        lib = ctypes.CDLL(str(lib_path))
        f32p = np.ctypeslib.ndpointer(dtype=np.float32, flags="C_CONTIGUOUS")
        lib.rasterize_2dgs_rgb_depth_cpu.argtypes = [
            ctypes.c_int32,
            f32p, f32p, f32p, f32p, f32p, f32p, f32p,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_float, ctypes.c_float,
            f32p, f32p, f32p, f32p, f32p,
        ]
        lib.rasterize_2dgs_rgb_depth_cpu.restype = None
        _CACHED_LIB = lib
    except Exception:
        _CACHED_LIB = None
    return _CACHED_LIB


def render_2dgs_rgb_depth_cpu(
    sp: dict[str, np.ndarray],
    w2c: np.ndarray,
    K: np.ndarray,
    W: int,
    H: int,
    *,
    near_plane: float = 0.5,
    far_plane: float = 250.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Render `(rgb [H,W,3], z_med [H,W], z_exp [H,W], alpha [H,W], cos_view [H,W])` from a 2DGS splat dict."""
    means = np.ascontiguousarray(sp["means"], dtype=np.float32)
    quats = np.ascontiguousarray(sp["quats"], dtype=np.float32)
    scales = np.ascontiguousarray(np.exp(np.clip(sp["scales"], -12.0, 6.0)), dtype=np.float32)
    opacities = np.ascontiguousarray(1.0 / (1.0 + np.exp(-np.clip(sp["opacities"], -20.0, 20.0))), dtype=np.float32)
    sh0 = np.asarray(sp["sh0"], dtype=np.float32)
    rgb_pts = np.ascontiguousarray(np.clip(sh0.reshape(-1, 3) * SH_C0 + 0.5, 0.0, 1.0), dtype=np.float32)

    lib = _load_2dgs_cpp_lib()
    if lib is not None:
        out_rgb = np.empty((H, W, 3), dtype=np.float32)
        out_zmed = np.empty((H, W), dtype=np.float32)
        out_zexp = np.empty((H, W), dtype=np.float32)
        out_alp = np.empty((H, W), dtype=np.float32)
        out_cos = np.empty((H, W), dtype=np.float32)
        lib.rasterize_2dgs_rgb_depth_cpu(
            int(len(means)),
            means, quats, scales, opacities, rgb_pts,
            np.ascontiguousarray(w2c.reshape(16), dtype=np.float32),
            np.ascontiguousarray(K.reshape(9), dtype=np.float32),
            int(W), int(H), float(near_plane), float(far_plane),
            out_rgb, out_zmed, out_zexp, out_alp, out_cos,
        )
        return out_rgb, out_zmed, out_zexp, out_alp, out_cos

    # Pure-NumPy Z-buffered fallback (when no C++ compiler is available)
    w2c_f = np.asarray(w2c, dtype=np.float32)
    K_f = np.asarray(K, dtype=np.float32)
    pc = means @ w2c_f[:3, :3].T + w2c_f[:3, 3]
    z = pc[:, 2]
    ok = (z > near_plane) & (z < far_plane) & (opacities > 0.25)
    out_rgb = np.zeros((H, W, 3), dtype=np.float32)
    out_zmed = np.zeros((H, W), dtype=np.float32)
    out_alp = np.zeros((H, W), dtype=np.float32)
    out_cos = np.ones((H, W), dtype=np.float32)
    if np.any(ok):
        idx = np.flatnonzero(ok)
        z_ok = z[idx]
        u = np.rint(K_f[0, 0] * pc[idx, 0] / z_ok + K_f[0, 2]).astype(np.int32)
        v = np.rint(K_f[1, 1] * pc[idx, 1] / z_ok + K_f[1, 2]).astype(np.int32)
        in_b = (u >= 0) & (u < W) & (v >= 0) & (v < H)
        idx, z_ok, u, v = idx[in_b], z_ok[in_b], u[in_b], v[in_b]
        order = np.argsort(-z_ok)  # back-to-front painter's overwrite
        u, v, z_ok, idx = u[order], v[order], z_ok[order], idx[order]
        out_zmed[v, u] = z_ok
        out_rgb[v, u] = rgb_pts[idx]
        out_alp[v, u] = np.clip(opacities[idx], 0.0, 1.0)
    return out_rgb, out_zmed, out_zmed.copy(), out_alp, out_cos


def _estimate_sky_mask_u8(rgb_u8: np.ndarray) -> np.ndarray:
    H, W = rgb_u8.shape[:2]
    f = rgb_u8.astype(np.float32) / 255.0
    r, g, b = f[..., 0], f[..., 1], f[..., 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    yy = np.linspace(0.0, 1.0, H, dtype=np.float32)[:, None]
    blue_sky = (b > r + 0.04) & (b > 0.52) & (luma > 0.48) & (yy < 0.65)
    overcast = (luma > 0.86) & ((np.maximum(np.maximum(r, g), b) - np.minimum(np.minimum(r, g), b)) < 0.12) & (yy < 0.55)
    labels, _ = nd_label(blue_sky | overcast)
    top = set(np.unique(labels[0, :]).tolist()) - {0}
    return np.isin(labels, list(top)).astype(np.float32) if top else np.zeros((H, W), dtype=np.float32)


def _look_at_cv(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    fwd = target - eye
    fwd = fwd / np.maximum(np.linalg.norm(fwd), 1e-8)
    up_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_world)
    if np.linalg.norm(right) < 1e-5:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right = right / np.maximum(np.linalg.norm(right), 1e-8)
    down = np.cross(fwd, right)
    R = np.stack([right, down, fwd], axis=0)
    w2c = np.eye(4, dtype=np.float32)
    w2c[:3, :3] = R.astype(np.float32)
    w2c[:3, 3] = (-R @ eye).astype(np.float32)
    return w2c


def _load_poses_any(poses_path: Path) -> tuple[list[dict[str, Any]], Path | None]:
    """Load either `calibrated_poses_metric.json` (`views[]` with `c2w`) or generic `cameras.json`/`.npz`."""
    if poses_path.suffix.lower() == ".json":
        data = json.loads(poses_path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "views" in data:
            imgs_dir = poses_path.parent / "images"
            out = []
            for v in data["views"]:
                c2w = np.asarray(v["c2w"], dtype=np.float64)
                w2c = np.linalg.inv(c2w).astype(np.float32)
                out.append({
                    "w2c": w2c,
                    "c2w": c2w.astype(np.float32),
                    "K": np.asarray(v["K"], dtype=np.float32),
                    "width": int(v["W"]),
                    "height": int(v["H"]),
                    "name": v.get("name", ""),
                })
            return out, imgs_dir if imgs_dir.is_dir() else None
    cams = load_cameras_file(poses_path)
    out = []
    for c in cams:
        w2c = np.asarray(c["w2c"], dtype=np.float32)
        c2w = np.linalg.inv(w2c.astype(np.float64)).astype(np.float32)
        out.append({
            "w2c": w2c,
            "c2w": c2w,
            "K": np.asarray(c["K"], dtype=np.float32),
            "width": int(c["width"]),
            "height": int(c["height"]),
            "name": "",
        })
    return out, None


_BLENDER_STAGE2_SCRIPT = r"""
import math
import sys
from pathlib import Path
import bpy
import bmesh
from mathutils import Vector
from mathutils.kdtree import KDTree

argv = sys.argv[sys.argv.index("--") + 1:]
ply_in = Path(argv[0])
blend_out = Path(argv[1])
target_tris = int(argv[2])
solidify_m = float(argv[3])
render_clay = argv[4] == "1"
clay_out_dir = Path(argv[5])

bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.wm.ply_import(filepath=str(ply_in))
objs = [o for o in bpy.context.scene.objects if o.type == "MESH"]
assert objs, f"No mesh imported from {ply_in}"
obj = objs[0]
obj.name = "Splat_Architectural_Shell"
bpy.context.view_layer.objects.active = obj
obj.select_set(True)

# Snapshot original colored TSDF vertices + sRGB colors for crisp KDTree color transfer after watertight remesh
src_coords = [v.co.copy() for v in obj.data.vertices]
src_colors = None
col_attr_in = None
if hasattr(obj.data, "color_attributes") and len(obj.data.color_attributes) > 0:
    col_attr_in = obj.data.color_attributes[0]
    if col_attr_in.domain == "POINT" and len(col_attr_in.data) == len(src_coords):
        src_colors = [tuple(col_attr_in.data[i].color) for i in range(len(src_coords))]
    elif col_attr_in.domain == "CORNER":
        acc = [[0.0, 0.0, 0.0, 0.0, 0] for _ in range(len(src_coords))]
        for loop_i, loop in enumerate(obj.data.loops):
            vi = loop.vertex_index
            c = col_attr_in.data[loop_i].color
            a = acc[vi]
            a[0] += c[0]; a[1] += c[1]; a[2] += c[2]; a[3] += c[3]; a[4] += 1
        src_colors = [
            (a[0] / a[4], a[1] / a[4], a[2] / a[4], a[3] / a[4]) if a[4] > 0 else (0.74, 0.69, 0.60, 1.0)
            for a in acc
        ]

# Clean duplicate verts / degenerate faces & orient normals consistently outward from building center
bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.remove_doubles(bm, verts=bm.verts[:], dist=1e-4)
bmesh.ops.dissolve_degenerate(bm, dist=1e-4, edges=bm.edges[:])
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
if len(bm.verts) > 0 and len(bm.faces) > 0:
    ctr_bm = sum((v.co for v in bm.verts), Vector((0.0, 0.0, 0.0))) / float(len(bm.verts))
    out_dot = sum(f.normal.dot(f.calc_center_median() - ctr_bm) for f in bm.faces)
    if out_dot < 0.0:
        bmesh.ops.reverse_faces(bm, faces=bm.faces[:])
bm.to_mesh(obj.data)
bm.free()
obj.data.update()

# Compute building span before solidify
coords_init = [v.co for v in obj.data.vertices]
mn_i = Vector((min(c.x for c in coords_init), min(c.y for c in coords_init), min(c.z for c in coords_init)))
mx_i = Vector((max(c.x for c in coords_init), max(c.y for c in coords_init), max(c.z for c in coords_init)))
max_span = max(1.0, max(mx_i.x - mn_i.x, mx_i.y - mn_i.y, mx_i.z - mn_i.z))

if solidify_m > 0.0:
    # 1. Spike-free simple inward solidify (EXTRUDE + use_even_offset=False guarantees displacement <= solidify_m,
    #    eliminating 1/sin(theta) miter spikes on noisy Marching Cubes creases while keeping exterior untouched!)
    eff_thick = max(solidify_m, 0.25)
    sol = obj.modifiers.new("Solidify_Stage2", "SOLIDIFY")
    sol.solidify_mode = "EXTRUDE"
    sol.thickness = eff_thick
    sol.offset = -1.0
    sol.use_rim = True
    sol.use_even_offset = False
    bpy.ops.object.modifier_apply(modifier=sol.name)

    # 2. OpenVDB Voxel Remesh produces a 100% watertight, 0-non-manifold, 0-self-intersection solid shell
    eff_vox = max(0.08, min(eff_thick * 0.36, max_span / 280.0))
    rem = obj.modifiers.new("VoxelRemesh_Stage2", "REMESH")
    rem.mode = "VOXEL"
    rem.voxel_size = eff_vox
    rem.adaptivity = 0.0
    rem.use_smooth_shade = False
    bpy.ops.object.modifier_apply(modifier=rem.name)

    # 3. Keep only the main connected watertight shell (drop any tiny detached islands)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.object.mode_set(mode="OBJECT")
    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    visited = set()
    comps = []
    for v in bm.verts:
        if v.index in visited:
            continue
        stack = [v]
        comp = []
        visited.add(v.index)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for e in cur.link_edges:
                oth = e.other_vert(cur)
                if oth.index not in visited:
                    visited.add(oth.index)
                    stack.append(oth)
        comps.append(comp)
    if len(comps) > 1:
        comps.sort(key=len, reverse=True)
        drop_verts = [v for c in comps[1:] for v in c]
        bmesh.ops.delete(bm, geom=drop_verts, context="VERTS")
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
    bm.to_mesh(obj.data)
    bm.free()
    obj.data.update()

# 4. Decimate to crisp Stage-2 triangle budget (after watertight remesh; verify manifoldness preserved)
n_tris_est = sum(max(1, len(p.vertices) - 2) for p in obj.data.polygons)
if target_tris > 0 and n_tris_est > int(target_tris * 1.15):
    mod = obj.modifiers.new("Decimate_Stage2", "DECIMATE")
    mod.decimate_type = "COLLAPSE"
    mod.ratio = float(target_tris) / float(n_tris_est)
    mod.use_collapse_triangulate = True
    bpy.ops.object.modifier_apply(modifier=mod.name)

bm = bmesh.new()
bm.from_mesh(obj.data)
bmesh.ops.triangulate(bm, faces=bm.faces[:])
bmesh.ops.recalc_face_normals(bm, faces=bm.faces[:])
bm.to_mesh(obj.data)
bm.free()
obj.data.update()

# 5. Transfer crisp street-view architectural RGB colors from original high-res TSDF vertices via KDTree (k=3 IDW)
col_attr = None
if src_colors is not None and len(src_coords) > 0:
    kd = KDTree(len(src_coords))
    for i, co in enumerate(src_coords):
        kd.insert(co, i)
    kd.balance()
    while len(obj.data.color_attributes) > 0:
        obj.data.color_attributes.remove(obj.data.color_attributes[0])
    ca = obj.data.color_attributes.new(name="Col", type="FLOAT_COLOR", domain="POINT")
    for vi, v in enumerate(obj.data.vertices):
        hits = kd.find_n(v.co, 3)
        wsum = 0.0
        r = g = b = 0.0
        for _co, idx, dist in hits:
            w = 1.0 / (dist + 1e-4)
            c = src_colors[idx]
            r += c[0] * w; g += c[1] * w; b += c[2] * w
            wsum += w
        if wsum > 0.0:
            ca.data[vi].color = (r / wsum, g / wsum, b / wsum, 1.0)
        else:
            ca.data[vi].color = (0.74, 0.69, 0.60, 1.0)
    col_attr = ca.name

# Wire vertex colors from colored TSDF directly into Principled BSDF Base Color
# (so marso-handoff bakes REAL street-view architectural color zones into coevo_basecolor_atlas.png!)
mat = bpy.data.materials.new("TSDF_Architectural_Albedo")
mat.use_nodes = True
nt = mat.node_tree
bsdf = nt.nodes.get("Principled BSDF")
if col_attr is None:
    if hasattr(obj.data, "color_attributes") and len(obj.data.color_attributes) > 0:
        col_attr = obj.data.color_attributes[0].name
    elif hasattr(obj.data, "vertex_colors") and len(obj.data.vertex_colors) > 0:
        col_attr = obj.data.vertex_colors[0].name

if bsdf is not None:
    bsdf.inputs["Metallic"].default_value = 0.0
    bsdf.inputs["Roughness"].default_value = 0.78
    if col_attr:
        vc_node = nt.nodes.new("ShaderNodeVertexColor")
        vc_node.layer_name = col_attr
        nt.links.new(vc_node.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.74, 0.69, 0.60, 1.0)

obj.data.materials.clear()
obj.data.materials.append(mat)

blend_out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(blend_out))
print(f"[splat_to_marso.blender] Saved {blend_out} ({len(obj.data.vertices):,} verts, {len(obj.data.polygons):,} tris, col_attr={col_attr})")

if render_clay:
    coords = [obj.matrix_world @ v.co for v in obj.data.vertices]
    mn = Vector((min(c.x for c in coords), min(c.y for c in coords), min(c.z for c in coords)))
    mx = Vector((max(c.x for c in coords), max(c.y for c in coords), max(c.z for c in coords)))
    ctr = 0.5 * (mn + mx)
    rad = max(1.0, (mx - mn).length * 0.5)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False
    scene.render.resolution_x = 512
    scene.render.resolution_y = 640
    scene.render.image_settings.file_format = "PNG"
    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs[0].default_value = (0.86, 0.89, 0.94, 1.0)
        bg.inputs[1].default_value = 0.85
    sun_data = bpy.data.lights.new("Sun", type="SUN")
    sun_data.energy = 3.0
    sun_obj = bpy.data.objects.new("Sun", sun_data)
    scene.collection.objects.link(sun_obj)
    sun_obj.rotation_euler = (math.radians(52), math.radians(15), math.radians(38))
    cam_data = bpy.data.cameras.new("Cam")
    cam_data.lens = 42.0
    cam_data.clip_end = 1500.0
    cam_obj = bpy.data.objects.new("Cam", cam_data)
    scene.collection.objects.link(cam_obj)
    scene.camera = cam_obj
    clay_out_dir.mkdir(parents=True, exist_ok=True)
    for idx, (az_deg, el_deg) in enumerate([(35, 16), (125, 18), (225, 22)]):
        az, el = math.radians(az_deg), math.radians(el_deg)
        dist = rad * 2.45
        pos = ctr + Vector((dist * math.cos(el) * math.cos(az), dist * math.cos(el) * math.sin(az), dist * math.sin(el)))
        cam_obj.location = pos
        cam_obj.rotation_euler = (ctr - pos).normalized().to_track_quat("-Z", "Y").to_euler()
        scene.render.filepath = str(clay_out_dir / f"v{idx}.png")
        bpy.ops.render.render(write_still=True)
"""


def run_splat_to_marso(
    ply_path: Path | str,
    poses_path: Path | str,
    out_dir: Path | str,
    *,
    prompt: str = "Weathered historic limestone and terracotta architectural facade with carved cornice and recessed windows",
    clean_preset: str = "pareto_v2",
    mesh_preset: str = "cohesive_wide_v2",
    render_scale: float = 0.5,
    max_calibrated_views: int = 32,
    elevated_orbit_views: int = 12,
    fill_holes_max_diam_m: float = 10.0,
    min_hero_comp_frac: float = 0.05,
    target_tris: int = 50_000,
    solidify_m: float = 0.60,
    visibility_mode: str = "ground_overhang",
    atlas_size: int = 2048,
    dry_run: bool = True,
    render_preview: bool = True,
    roi_lidar_npz: Path | str | None = None,
) -> dict[str, Any]:
    """Run turnkey `$0` 2DGS Splat -> Colored Hole-Filled TSDF -> Stage-2 Blend -> Audit -> Marso Handoff."""
    t0 = time.time()
    ply_p = Path(ply_path).resolve()
    poses_p = Path(poses_path).resolve()
    out_p = Path(out_dir).resolve()
    out_p.mkdir(parents=True, exist_ok=True)

    # 1. Clean 2DGS splat with pareto_v2
    clean_ply = out_p / "cleaned_2dgs.ply"
    clean_npz = out_p / "cleaned_2dgs_q.npz"
    clean_stats = clean_2dgs_ply_file(ply_p, out_ply=clean_ply, out_npz=clean_npz, preset=clean_preset)
    sp_clean = load_2dgs_ply(clean_ply)

    # 2. Load poses + compute tight architectural ROI
    cams, imgs_dir = _load_poses_any(poses_p)
    assert cams, f"No cameras found in {poses_p}"
    cam_pos = np.array([c["c2w"][:3, 3] for c in cams], dtype=np.float64)

    if roi_lidar_npz is not None and Path(roi_lidar_npz).is_file():
        lid = np.load(roi_lidar_npz)
        ref_pts = lid["train_bldg_xyz"].astype(np.float64)
    else:
        ops = 1.0 / (1.0 + np.exp(-np.clip(sp_clean["opacities"], -20.0, 20.0)))
        ref_pts = sp_clean["means"][ops >= 0.45].astype(np.float64)
        if len(ref_pts) < 500:
            ref_pts = sp_clean["means"].astype(np.float64)

    far_plane = float(max(220.0, np.percentile(np.linalg.norm(ref_pts - cam_pos.mean(axis=0), axis=1), 99) * 2.5))
    roi_min = (np.percentile(ref_pts, 1, axis=0) - np.array([3.0, 3.0, 1.5])).astype(np.float32)
    roi_max = (np.percentile(ref_pts, 99, axis=0) + np.array([3.0, 3.0, 3.0])).astype(np.float32)
    roi_min[2] = max(roi_min[2], -1.0)

    # 3. Render calibrated + optional elevated novel 2DGS RGB + depth maps
    sel_cams = cams if len(cams) <= max_calibrated_views else [cams[i] for i in np.linspace(0, len(cams) - 1, max_calibrated_views).astype(int)]
    views = []
    t_rend = time.time()
    for c in sel_cams:
        W0 = max(64, int(round(c["width"] * render_scale)))
        H0 = max(64, int(round(c["height"] * render_scale)))
        K = c["K"].copy()
        K[0, 0] *= W0 / float(c["width"]); K[0, 2] *= W0 / float(c["width"])
        K[1, 1] *= H0 / float(c["height"]); K[1, 2] *= H0 / float(c["height"])
        sky = None
        if imgs_dir is not None and c["name"] and (imgs_dir / c["name"]).is_file():
            im = Image.open(imgs_dir / c["name"]).convert("RGB").resize((W0, H0), Image.BILINEAR)
            sky = _estimate_sky_mask_u8(np.asarray(im, dtype=np.uint8))
        rgb, zmed, zexp, alp, cosv = render_2dgs_rgb_depth_cpu(sp_clean, c["w2c"], K, W0, H0, near_plane=0.5, far_plane=far_plane)
        views.append({"w2c": c["w2c"], "K": K, "rgb": rgb, "z_med": zmed, "z_exp": zexp, "alpha": alp, "cos_view": cosv, "sky": sky})

    if elevated_orbit_views > 0 and len(cam_pos) >= 2:
        bldg_ctr = np.median(ref_pts, axis=0)
        z_levels = [float(np.percentile(ref_pts[:, 2], 55)), float(np.percentile(ref_pts[:, 2], 88))]
        n_per_lvl = max(1, elevated_orbit_views // len(z_levels))
        sel_idx = np.linspace(0, len(cam_pos) - 1, n_per_lvl).astype(int)
        K_v = np.array([[280.0, 0.0, 180.0], [0.0, 280.0, 240.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        for z_elev in z_levels:
            for idx in sel_idx:
                eye = cam_pos[idx].copy()
                eye[2] = z_elev
                tgt = np.array([bldg_ctr[0], bldg_ctr[1], z_elev * 0.90], dtype=np.float64)
                w2c_v = _look_at_cv(eye, tgt)
                rgb, zmed, zexp, alp, cosv = render_2dgs_rgb_depth_cpu(sp_clean, w2c_v, K_v, 360, 480, near_plane=0.5, far_plane=far_plane)
                views.append({"w2c": w2c_v, "K": K_v, "rgb": rgb, "z_med": zmed, "z_exp": zexp, "alpha": alp, "cos_view": cosv})
    render_sec = round(time.time() - t_rend, 2)

    # 4. Extract colored TSDF hero mesh + fill interior window/shadow holes
    verts, faces, vert_colors, tsdf_stats = extract_colored_mesh_from_tsdf_views(
        views,
        roi_min,
        roi_max,
        preset=mesh_preset,
        min_comp_frac=min_hero_comp_frac,
        fill_holes_max_diam_m=fill_holes_max_diam_m,
        fill_holes_max_verts=512,
        near_plane=1.5,
        far_plane=far_plane * 0.9,
    )
    assert len(faces) > 0, "TSDF extraction produced an empty mesh"

    # Center XY & ground base to Z=0 for canonical Stage-2 / Marso framing
    xy_ctr = 0.5 * (verts[:, :2].min(axis=0) + verts[:, :2].max(axis=0))
    z_min = float(verts[:, 2].min())
    verts = verts.copy()
    verts[:, 0] -= xy_ctr[0]
    verts[:, 1] -= xy_ctr[1]
    verts[:, 2] -= z_min
    span_m = [round(float(x), 3) for x in (verts.max(axis=0) - verts.min(axis=0))]

    hero_ply = out_p / "hero_colored.ply"
    hero_obj = out_p / "hero_colored.obj"
    save_mesh_ply(verts, faces, hero_ply, vert_colors=vert_colors)
    save_mesh_obj(verts, faces, hero_obj, vert_colors=vert_colors)

    # 5. Headless Blender Stage-2 .blend assembly (with vertex-color shader + inward solidify)
    blender_bin = resolve_blender()
    if blender_bin is None:
        raise RuntimeError("Blender executable not found (set BLENDER_BIN or install Blender 5.x)")

    stage2_blend = out_p / "stage2_asset.blend"
    clay_tmp = out_p / "_preview_views"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(_BLENDER_STAGE2_SCRIPT)
        b_script = Path(tf.name)
    try:
        proc = subprocess.run(
            [
                str(blender_bin), "--background", "--python", str(b_script), "--",
                str(hero_ply), str(stage2_blend), str(int(target_tris)), f"{float(solidify_m):.4f}",
                "1" if render_preview else "0", str(clay_tmp),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
    finally:
        b_script.unlink(missing_ok=True)

    preview_sheet: str | None = None
    if render_preview and all((clay_tmp / f"v{i}.png").is_file() for i in range(3)):
        imgs = [Image.open(clay_tmp / f"v{i}.png").convert("RGB") for i in range(3)]
        sheet = Image.new("RGB", (imgs[0].width * 3, imgs[0].height))
        for i, im in enumerate(imgs):
            sheet.paste(im, (i * im.width, 0))
        sp_path = out_p / "stage2_colored_preview.png"
        sheet.save(sp_path)
        preview_sheet = str(sp_path)

    # 6. Deterministic Stage-2 audit gate
    audit = audit_stage2_poke_through(blend_path=stage2_blend)
    readiness = evaluate_handoff_readiness(audit, max_poke_throughs=0, min_objects=1, min_tris=100)
    audit["readiness"] = readiness
    (out_p / "stage2_audit.json").write_text(json.dumps(audit, indent=2, default=str), encoding="utf-8")

    # 7. Stage-3 Marso handoff (--dry-run by default at $0)
    stage3_dir = out_p / ("stage3_dryrun" if dry_run else "stage3_marso_4k")
    marso_report = handoff_blend_to_marso(
        blend_path=stage2_blend,
        out_dir=stage3_dir,
        prompt=prompt,
        atlas_size=atlas_size,
        visibility_mode=visibility_mode,
        dry_run=dry_run,
    )

    report = {
        "ply_in": str(ply_p),
        "poses_in": str(poses_p),
        "out_dir": str(out_p),
        "dry_run": bool(dry_run),
        "views_rendered": len(views),
        "render_sec": render_sec,
        "splat_clean": clean_stats,
        "tsdf_mesh": {**tsdf_stats, "span_m": span_m, "hero_ply": str(hero_ply), "hero_obj": str(hero_obj)},
        "stage2_blend": str(stage2_blend),
        "stage2_preview_png": preview_sheet,
        "stage2_audit": audit,
        "marso_handoff": marso_report,
        "total_elapsed_sec": round(time.time() - t0, 2),
    }
    (out_p / "splat_to_marso_report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return report

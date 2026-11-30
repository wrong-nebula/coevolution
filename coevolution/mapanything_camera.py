#!/usr/bin/env python3
"""Co-Evolution v3 camera/coordinate contract shared by every MapAnything-facing script.

One place for the conversions between the capture harness (`src/coevolution/capture.ts`,
Three.js Y-up world + OpenGL camera) and MapAnything (OpenCV camera, cam2world poses), so the
parity test (`test_mapanything_camera_math.py`) exercises exactly the code the pipeline runs.

Frames
  world (Three.js)   : Y-up, metres.
  camera, OpenGL     : +X right, +Y up,   -Z forward   (`viewMatrix` maps world -> this).
  camera, OpenCV     : +X right, +Y down, +Z forward   (MapAnything `camera_poses` are cam2world).
  procgen            : Z-up, (x, y, z)_zup = (x, -z, y)_yup.

Pixels
  G-buffers are read bottom-up from WebGL and flipped `[::-1]` on load, so row 0 is the TOP row.
  Pixel (row i, col j) is sampled at its centre. `intrinsics_from_projection` returns K in the
  "corner-origin" convention where that centre sits at (u, v) = (j + 0.5, i + 0.5).
  Libraries that put the centre at integer coordinates (u, v) = (j, i) need
  `to_pixel_centre_origin(K)` (cx, cy shifted by -0.5).

numpy only: importable from the system interpreter, no torch.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

GL_TO_CV = np.diag([1.0, -1.0, -1.0, 1.0])


def load_manifest(views_dir: Path) -> dict:
    return json.loads((Path(views_dir) / "views.json").read_text())


def load_gbuffer(path: Path, size: int) -> np.ndarray:
    """float32 (G, G, 4), flipped so row 0 is the top image row."""
    arr = np.frombuffer(Path(path).read_bytes(), dtype=np.float32).reshape((size, size, 4))
    return arr[::-1].copy()


def load_view_geometry(views_dir: Path, v: dict, prefix: str = "geo") -> dict:
    """Blockout (`prefix="geo"`) or ground-truth target (`prefix="targetGeo"`) G-buffers of one view."""
    G = int(v.get("gbuffSize", 512))
    pos_key, nrm_key = f"{prefix}PosBin", f"{prefix}NrmBin"
    pos = load_gbuffer(Path(views_dir) / v[pos_key], G)
    nrm = load_gbuffer(Path(views_dir) / v[nrm_key], G)
    return {
        "G": G,
        "world": pos[..., :3].astype(np.float64),   # Three.js Y-up world XYZ
        "depth": pos[..., 3].astype(np.float64),    # positive view-space depth (= OpenCV z)
        "normal_world": nrm[..., :3].astype(np.float64),
        "mask": nrm[..., 3] > 0.5,
    }


def view_matrix_gl(v: dict) -> np.ndarray:
    """world (Y-up) -> OpenGL camera, 4x4 float64 (views.json stores column-major)."""
    return np.array(v["viewMatrix"], dtype=np.float64).reshape((4, 4), order="F")


def projection_matrix_gl(v: dict) -> np.ndarray:
    return np.array(v["projectionMatrix"], dtype=np.float64).reshape((4, 4), order="F")


def cam2world_cv(v: dict) -> np.ndarray:
    """OpenCV camera -> Three.js Y-up world, 4x4 float64 (MapAnything `camera_poses`)."""
    return np.linalg.inv(view_matrix_gl(v)) @ GL_TO_CV


def world2cam_cv(v: dict) -> np.ndarray:
    return GL_TO_CV @ view_matrix_gl(v)


def intrinsics_from_projection(P_gl: np.ndarray, width: int, height: int) -> np.ndarray:
    """Exact pinhole K from an OpenGL projection matrix (handles aspect != 1 and off-centre frusta).

    Corner-origin pixel convention: centre of pixel (row i, col j) is (u, v) = (j + 0.5, i + 0.5).
    """
    fx = 0.5 * width * P_gl[0, 0]
    fy = 0.5 * height * P_gl[1, 1]
    cx = 0.5 * width * (1.0 - P_gl[0, 2])
    cy = 0.5 * height * (1.0 + P_gl[1, 2])
    return np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)


def view_intrinsics(v: dict, width: int, height: int) -> np.ndarray:
    return intrinsics_from_projection(projection_matrix_gl(v), width, height)


def to_pixel_centre_origin(K: np.ndarray) -> np.ndarray:
    """Corner-origin K -> K for libraries whose pixel centres sit at integer coordinates."""
    K2 = K.copy()
    K2[0, 2] -= 0.5
    K2[1, 2] -= 0.5
    return K2


def rescale_intrinsics(K: np.ndarray, src_wh: tuple[int, int], dst_wh: tuple[int, int]) -> np.ndarray:
    """Corner-origin K for a plain resize from src (W, H) to dst (W, H); exact, no crop."""
    sx, sy = dst_wh[0] / src_wh[0], dst_wh[1] / src_wh[1]
    K2 = K.copy()
    K2[0, :] *= sx
    K2[1, :] *= sy
    return K2


def pixel_centres(height: int, width: int) -> tuple[np.ndarray, np.ndarray]:
    """(u, v) corner-origin coordinates of every pixel centre, each (H, W)."""
    u = np.arange(width, dtype=np.float64) + 0.5
    vv = np.arange(height, dtype=np.float64) + 0.5
    return np.meshgrid(u, vv)


def project_world_to_pixels(world: np.ndarray, w2c_cv: np.ndarray, K: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World points (..., 3) -> corner-origin (u, v) and OpenCV depth z."""
    R, t = w2c_cv[:3, :3], w2c_cv[:3, 3]
    cam = world @ R.T + t
    z = cam[..., 2]
    zs = np.where(np.abs(z) > 1e-12, z, 1e-12)
    u = K[0, 0] * cam[..., 0] / zs + K[0, 2]
    v = K[1, 1] * cam[..., 1] / zs + K[1, 2]
    return u, v, z


def unproject_depth_to_cam_cv(depth_z: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Z-depth map (H, W) -> OpenCV camera-space points (H, W, 3)."""
    H, W = depth_z.shape
    u, v = pixel_centres(H, W)
    x = (u - K[0, 2]) / K[0, 0] * depth_z
    y = (v - K[1, 2]) / K[1, 1] * depth_z
    return np.stack([x, y, depth_z], axis=-1)


def cam_cv_to_world(cam_pts: np.ndarray, c2w_cv: np.ndarray) -> np.ndarray:
    return cam_pts @ c2w_cv[:3, :3].T + c2w_cv[:3, 3]


def world_to_cam_cv(world: np.ndarray, w2c_cv: np.ndarray) -> np.ndarray:
    return world @ w2c_cv[:3, :3].T + w2c_cv[:3, 3]


def cv_cam_to_gl_cam(vec: np.ndarray) -> np.ndarray:
    """Vectors/points in OpenCV camera space -> OpenGL camera space (flip Y and Z)."""
    return vec * np.array([1.0, -1.0, -1.0])


def world_normals_to_gl_cam(normal_world: np.ndarray, v: dict) -> np.ndarray:
    """World normals -> OpenGL camera-space normals (the frame `mogeNormal` PNGs are encoded in)."""
    return normal_world @ view_matrix_gl(v)[:3, :3].T


def yup_to_zup(p: np.ndarray) -> np.ndarray:
    """Three.js Y-up (x, y, z) -> procgen Z-up (x, -z, y). Works for points and direction vectors."""
    return np.stack([p[..., 0], -p[..., 2], p[..., 1]], axis=-1)


def zup_to_yup(p: np.ndarray) -> np.ndarray:
    """procgen Z-up (x, y, z) -> Three.js Y-up (x, z, -y)."""
    return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)


def erode_mask(mask: np.ndarray, iterations: int = 4) -> np.ndarray:
    """4-neighbour erosion, identical to the interior fit mask in `local_neural_depth.py`."""
    out = mask.copy()
    for _ in range(iterations):
        nxt = out.copy()
        nxt[1:-1, 1:-1] &= out[:-2, 1:-1] & out[2:, 1:-1] & out[1:-1, :-2] & out[1:-1, 2:]
        nxt[0, :] = nxt[-1, :] = False
        nxt[:, 0] = nxt[:, -1] = False
        out = nxt
    return out


def normals_from_cam_points_gl(P_gl: np.ndarray) -> np.ndarray:
    """Camera-facing unit normals from an OpenGL camera-space point map via central differences.

    Same stencil and orientation rule as `local_neural_depth.depth_to_cam_normals`
    (dP/du x dP/dv with v pointing up, flipped to face the camera at +Z).
    """
    dP_du = np.zeros_like(P_gl)
    dP_dv = np.zeros_like(P_gl)
    dP_du[:, 1:-1] = P_gl[:, 2:] - P_gl[:, :-2]
    dP_dv[1:-1, :] = P_gl[:-2, :] - P_gl[2:, :]
    N = np.cross(dP_du, dP_dv)
    ln = np.linalg.norm(N, axis=-1, keepdims=True)
    N = np.where(ln > 1e-12, N / np.maximum(ln, 1e-12), np.array([0.0, 0.0, 1.0]))
    flip = N[..., 2] < 0
    N[flip] = -N[flip]
    return N

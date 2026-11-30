#!/usr/bin/env python3
"""Milestone 0 gate — camera/coordinate parity for Co-Evolution v3 (MapAnything).

Runs against a REAL capture (`views.json` + `*_geo_pos.bin` + `*_geo_nrm.bin` written by
`src/coevolution/capture.ts`) and proves the conversions in `mapanything_camera.py` are exact
before any neural inference touches them:

  1. reprojection : world XYZ -> OpenCV camera -> pixels lands on the pixel it was read from
  2. depth parity : OpenCV z == geo_pos[..., 3]
  3. unprojection : depth + K + cam2world reproduces the world XYZ
  4. normals      : OpenCV-path normals == OpenGL camera normals; finite-difference normals from
                    the unprojected point map agree with the rendered geometric normals
  5. camera axes  : cam2world translation == camera position, +Z looks at the target, +Y is down
  6. Y-up -> Z-up : (x, -z, y), right-handed, round-trips, height axis preserved
  7. intrinsics   : exact for aspect != 1 and off-centre frusta (synthetic)
  8. pixel centre : the half-pixel shift MapAnything's integer-centred ray grid needs
  9. cross-view   : surface points of one view reproject onto the same surface in the others

Usage:
  python3 coevolution/test_mapanything_camera_math.py --views-dir <views dir>   (prints a JSON report)
  pytest coevolution/test_mapanything_camera_math.py                            (COEVO_TEST_VIEWS_DIR or the default fixture)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import mapanything_camera as mc  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_VIEWS_DIR = ROOT / "public/coevolution-v3-fixture/chapel/gen0/views"

# Gates. The spec asks for < 0.5 px and < 1e-4 m; a half-pixel convention slip would sit exactly
# AT 0.5 px, so reprojection is held two orders tighter than the spec to make that slip fail loudly.
REPROJ_MEDIAN_PX = 0.02
REPROJ_P99_PX = 0.10
DEPTH_MAX_M = 1e-4
UNPROJ_MEDIAN_M = 1e-4
NORMAL_DOT_MIN = 0.999


def _views_dir() -> Path:
    return Path(os.environ.get("COEVO_TEST_VIEWS_DIR", DEFAULT_VIEWS_DIR))


def check_view(views_dir: Path, v: dict) -> dict:
    g = mc.load_view_geometry(views_dir, v)
    G, mask = g["G"], g["mask"]
    assert mask.sum() > 1000, f"{v['id']}: geometry mask is nearly empty"
    K = mc.view_intrinsics(v, G, G)
    c2w = mc.cam2world_cv(v)
    w2c = mc.world2cam_cv(v)
    u_c, v_c = mc.pixel_centres(G, G)

    # 1 + 2: reprojection and depth parity
    u, vv, z = mc.project_world_to_pixels(g["world"], w2c, K)
    err = np.hypot(u - u_c, vv - v_c)[mask]
    depth_err = np.abs(z - g["depth"])[mask]

    # 3: unprojection round trip
    world_rt = mc.cam_cv_to_world(mc.unproject_depth_to_cam_cv(g["depth"], K), c2w)
    unproj_err = np.linalg.norm(world_rt - g["world"], axis=-1)[mask]

    # 4a: normal frame parity (OpenCV path vs OpenGL view matrix), algebraic
    n_gl = mc.world_normals_to_gl_cam(g["normal_world"], v)
    n_via_cv = mc.cv_cam_to_gl_cam(g["normal_world"] @ w2c[:3, :3].T)
    # (rendered float32 normals are unit only to ~1e-7, so compare the vectors, then the unit dot)
    frame_max_abs = float(np.max(np.abs(n_gl - n_via_cv)[mask]))
    unit = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-12)  # noqa: E731
    frame_dot = np.sum(unit(n_gl) * unit(n_via_cv), axis=-1)[mask]
    n_gl = unit(n_gl)

    # 4b: data-driven normals — finite differences of the unprojected point map (GL camera space)
    # vs the rendered geometric normals, on flat interior pixels away from depth/normal creases.
    P_gl = mc.cv_cam_to_gl_cam(mc.unproject_depth_to_cam_cv(g["depth"], K))
    n_fd = mc.normals_from_cam_points_gl(P_gl)
    interior = mc.erode_mask(mask, 4)
    nw = g["normal_world"]
    flat = interior.copy()
    for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0)):
        flat &= np.sum(nw * np.roll(nw, (dy, dx), axis=(0, 1)), axis=-1) > 0.9999
    # facing the camera enough for a stable finite difference
    flat &= n_gl[..., 2] > 0.15
    fd_dot = np.sum(n_fd * n_gl, axis=-1)[flat]

    # 5: camera axes
    pos = np.array(v["position"], dtype=np.float64)
    tgt = np.array(v["target"], dtype=np.float64)
    fwd = (tgt - pos) / np.linalg.norm(tgt - pos)
    trans_err = float(np.linalg.norm(c2w[:3, 3] - pos))
    fwd_dot = float(c2w[:3, 2] @ fwd)
    down_world_y = float(c2w[1, 1])      # world-Y component of the camera +Y (down) axis
    right_handed = float(np.linalg.det(c2w[:3, :3]))

    rep = {
        "id": v["id"],
        "geoPixels": int(mask.sum()),
        "K": [round(float(x), 4) for x in (K[0, 0], K[1, 1], K[0, 2], K[1, 2])],
        "reprojMedianPx": float(np.median(err)),
        "reprojP99Px": float(np.percentile(err, 99)),
        "reprojMaxPx": float(err.max()),
        "depthMedianM": float(np.median(depth_err)),
        "depthMaxM": float(depth_err.max()),
        "unprojMedianM": float(np.median(unproj_err)),
        "unprojMaxM": float(unproj_err.max()),
        "normalFrameDotMin": float(frame_dot.min()),
        "normalFrameMaxAbsDiff": frame_max_abs,
        "normalFdPixels": int(flat.sum()),
        "normalFdDotMedian": float(np.median(fd_dot)) if fd_dot.size else float("nan"),
        "normalFdDotP05": float(np.percentile(fd_dot, 5)) if fd_dot.size else float("nan"),
        "camTranslationErrM": trans_err,
        "forwardDot": fwd_dot,
        "downAxisWorldY": down_world_y,
        "rotationDet": right_handed,
    }

    assert rep["reprojMedianPx"] < REPROJ_MEDIAN_PX, rep
    assert rep["reprojP99Px"] < REPROJ_P99_PX, rep
    assert rep["depthMaxM"] < DEPTH_MAX_M, rep
    assert rep["unprojMedianM"] < UNPROJ_MEDIAN_M, rep
    assert rep["normalFrameMaxAbsDiff"] < 1e-12, rep
    assert rep["normalFrameDotMin"] > NORMAL_DOT_MIN, rep
    assert flat.sum() > 500, f"{v['id']}: too few flat interior pixels for the normal check"
    assert rep["normalFdDotMedian"] > NORMAL_DOT_MIN, rep
    assert trans_err < 1e-4, rep
    assert fwd_dot > 0.99999, rep
    assert down_world_y < -0.5, rep          # camera upright: image-down points toward world -Y
    assert abs(right_handed - 1.0) < 1e-9, rep
    return rep


def check_half_pixel_sensitivity(views_dir: Path, v: dict) -> dict:
    """Projecting with the integer-centred K but comparing against corner-origin centres must be
    off by exactly half a pixel on each axis — proves the test would catch that convention slip."""
    g = mc.load_view_geometry(views_dir, v)
    G = g["G"]
    K_int = mc.to_pixel_centre_origin(mc.view_intrinsics(v, G, G))
    u_c, v_c = mc.pixel_centres(G, G)
    u, vv, _ = mc.project_world_to_pixels(g["world"], mc.world2cam_cv(v), K_int)
    du = float(np.median((u - u_c)[g["mask"]]))
    dv = float(np.median((vv - v_c)[g["mask"]]))
    assert abs(du + 0.5) < 1e-3 and abs(dv + 0.5) < 1e-3, (du, dv)
    # ...and with integer pixel indices it is exact again (this is MapAnything's ray grid).
    jj, ii = np.meshgrid(np.arange(G, dtype=np.float64), np.arange(G, dtype=np.float64))
    err = np.hypot(u - jj, vv - ii)[g["mask"]]
    assert float(np.median(err)) < REPROJ_MEDIAN_PX
    return {"shiftU": du, "shiftV": dv, "integerGridReprojMedianPx": float(np.median(err))}


def check_mapanything_ray_grid(views_dir: Path, v: dict) -> dict:
    """MapAnything builds rays as ((j - cx) / fx, (i - cy) / fy, 1) on an integer grid.
    With `to_pixel_centre_origin(K)` those rays must equal the exact rays through our pixel centres."""
    g = mc.load_view_geometry(views_dir, v)
    G = g["G"]
    K = mc.view_intrinsics(v, G, G)
    K_ma = mc.to_pixel_centre_origin(K)
    jj, ii = np.meshgrid(np.arange(G, dtype=np.float64), np.arange(G, dtype=np.float64))
    rays_ma = np.stack([(jj - K_ma[0, 2]) / K_ma[0, 0], (ii - K_ma[1, 2]) / K_ma[1, 1], np.ones_like(jj)], axis=-1)
    cam = mc.world_to_cam_cv(g["world"], mc.world2cam_cv(v))
    rays_true = cam / np.where(np.abs(cam[..., 2:3]) > 1e-9, cam[..., 2:3], 1.0)
    d = np.linalg.norm(rays_ma - rays_true, axis=-1)[g["mask"]]
    # express as millimetres of lateral error at the scene depth
    lateral_mm = d * g["depth"][g["mask"]] * 1000.0
    naive = np.stack([(jj - K[0, 2]) / K[0, 0], (ii - K[1, 2]) / K[1, 1], np.ones_like(jj)], axis=-1)
    naive_mm = np.linalg.norm(naive - rays_true, axis=-1)[g["mask"]] * g["depth"][g["mask"]] * 1000.0
    assert float(np.median(lateral_mm)) < 0.05, float(np.median(lateral_mm))
    return {
        "rayGridLateralErrMedianMm": float(np.median(lateral_mm)),
        "rayGridLateralErrMaxMm": float(lateral_mm.max()),
        "withoutHalfPixelShiftMedianMm": float(np.median(naive_mm)),
    }


def check_cross_view(views_dir: Path, views: list[dict]) -> list[dict]:
    """Surface points seen in view A must lie ON the surface view B rendered at the pixel they
    reproject to (where that surface is the same one, i.e. not occluded).

    The comparison is point-to-plane (|(p_A - p_B) . n_B|): a nearest-pixel lookup shifts p_B
    laterally by up to one G-buffer footprint on a slanted surface, which point-to-point distance
    would report as centimetres even when registration is exact.
    """
    geos = [mc.load_view_geometry(views_dir, v) for v in views]
    out = []
    for a in range(len(views)):
        for b in range(len(views)):
            if a == b:
                continue
            ga, gb = geos[a], geos[b]
            G = gb["G"]
            K = mc.view_intrinsics(views[b], G, G)
            pts = ga["world"][ga["mask"]]
            nrm_a = ga["normal_world"][ga["mask"]]
            u, vv, z = mc.project_world_to_pixels(pts, mc.world2cam_cv(views[b]), K)
            inside = (z > 0.05) & (u >= 0) & (u < G) & (vv >= 0) & (vv < G)
            if inside.sum() < 200:
                continue
            j = np.clip(np.floor(u[inside]).astype(int), 0, G - 1)
            i = np.clip(np.floor(vv[inside]).astype(int), 0, G - 1)
            n_b = gb["normal_world"][i, j]
            same_surface = gb["mask"][i, j] & (np.abs(z[inside] - gb["depth"][i, j]) < 0.05) & (np.sum(nrm_a[inside] * n_b, axis=-1) > 0.95)
            if same_surface.sum() < 200:
                continue
            diff = pts[inside][same_surface] - gb["world"][i, j][same_surface]
            plane_mm = np.abs(np.sum(diff * n_b[same_surface], axis=-1)) * 1000.0
            rec = {
                "pair": f"{views[a]['id']}->{views[b]['id']}",
                "coVisiblePixels": int(same_surface.sum()),
                "coVisibleFraction": float(same_surface.sum() / max(1, inside.sum())),
                "pointToPlaneMedianMm": float(np.median(plane_mm)),
                "pointToPlaneP95Mm": float(np.percentile(plane_mm, 95)),
                "pointToPointMedianMm": float(np.median(np.linalg.norm(diff, axis=-1)) * 1000.0),
            }
            if rec["coVisiblePixels"] >= 2000:
                assert rec["pointToPlaneMedianMm"] < 0.5, rec
                assert rec["pointToPlaneP95Mm"] < 2.0, rec
            out.append(rec)
    strong = [r for r in out if r["coVisiblePixels"] >= 2000]
    assert len(strong) >= len(views), f"only {len(strong)} strongly co-visible view pairs for a {len(views)}-view rig"
    return out


def check_axes_and_intrinsics() -> dict:
    """Synthetic checks that need no capture."""
    p = np.array([[1.0, 2.0, 3.0], [-4.0, 5.5, 0.25]])
    z = mc.yup_to_zup(p)
    assert np.allclose(z, [[1.0, -3.0, 2.0], [-4.0, -0.25, 5.5]])
    assert np.allclose(mc.zup_to_yup(z), p)
    M = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]])     # yup -> zup as a matrix
    assert np.allclose(p @ M.T, z) and abs(np.linalg.det(M) - 1.0) < 1e-12  # proper rotation
    assert np.allclose(mc.yup_to_zup(np.array([0.0, 1.0, 0.0])), [0.0, 0.0, 1.0])   # up stays up

    # Non-square, off-centre OpenGL frustum vs the pinhole K extracted from it.
    W, H, near, far = 640, 360, 0.1, 100.0
    l, r, b, t = -0.07, 0.05, -0.02, 0.045
    P = np.zeros((4, 4))
    P[0, 0] = 2 * near / (r - l)
    P[1, 1] = 2 * near / (t - b)
    P[0, 2] = (r + l) / (r - l)
    P[1, 2] = (t + b) / (t - b)
    P[2, 2] = -(far + near) / (far - near)
    P[2, 3] = -2 * far * near / (far - near)
    P[3, 2] = -1.0
    K = mc.intrinsics_from_projection(P, W, H)
    rng = np.random.default_rng(7)
    cam_gl = np.stack([rng.uniform(-3, 3, 500), rng.uniform(-2, 2, 500), -rng.uniform(2, 40, 500), np.ones(500)], axis=-1)
    clip = cam_gl @ P.T
    ndc = clip[:, :3] / clip[:, 3:4]
    u_gl = (ndc[:, 0] * 0.5 + 0.5) * W
    v_gl = (0.5 - ndc[:, 1] * 0.5) * H
    cam_cv = cam_gl[:, :3] * np.array([1.0, -1.0, -1.0])
    u_k = K[0, 0] * cam_cv[:, 0] / cam_cv[:, 2] + K[0, 2]
    v_k = K[1, 1] * cam_cv[:, 1] / cam_cv[:, 2] + K[1, 2]
    err = float(np.max(np.hypot(u_k - u_gl, v_k - v_gl)))
    assert err < 1e-9, err
    K2 = mc.rescale_intrinsics(K, (W, H), (W * 2, H * 3))
    assert math.isclose(K2[0, 2], K[0, 2] * 2) and math.isclose(K2[1, 1], K[1, 1] * 3)
    return {"offCentreFrustumMaxErrPx": err}


def run(views_dir: Path) -> dict:
    manifest = mc.load_manifest(views_dir)
    views = manifest["views"]
    report = {
        "viewsDir": str(views_dir),
        "painter": manifest.get("painter"),
        "views": [check_view(views_dir, v) for v in views],
        "halfPixel": check_half_pixel_sensitivity(views_dir, views[0]),
        "mapanythingRayGrid": check_mapanything_ray_grid(views_dir, views[0]),
        "crossView": check_cross_view(views_dir, views),
        "synthetic": check_axes_and_intrinsics(),
    }
    report["summary"] = {
        "reprojMedianPxWorst": max(r["reprojMedianPx"] for r in report["views"]),
        "reprojMaxPxWorst": max(r["reprojMaxPx"] for r in report["views"]),
        "depthMaxMWorst": max(r["depthMaxM"] for r in report["views"]),
        "unprojMaxMWorst": max(r["unprojMaxM"] for r in report["views"]),
        "normalFdDotMedianWorst": min(r["normalFdDotMedian"] for r in report["views"]),
        "crossViewPairs": len(report["crossView"]),
        "crossViewPointToPlaneMedianMmWorst": max(r["pointToPlaneMedianMm"] for r in report["crossView"] if r["coVisiblePixels"] >= 2000),
        "passed": True,
    }
    return report


# ---- pytest entry points -------------------------------------------------------------------
def _require_fixture():
    import pytest

    d = _views_dir()
    if not (d / "views.json").is_file():
        pytest.skip(f"no captured views at {d} (run coevolution/capture_views_offline.mjs)")
    return d


def test_axes_and_intrinsics_synthetic():
    check_axes_and_intrinsics()


def test_camera_parity_on_real_capture():
    d = _require_fixture()
    for v in mc.load_manifest(d)["views"]:
        check_view(d, v)


def test_half_pixel_convention():
    d = _require_fixture()
    v0 = mc.load_manifest(d)["views"][0]
    check_half_pixel_sensitivity(d, v0)
    check_mapanything_ray_grid(d, v0)


def test_cross_view_registration():
    d = _require_fixture()
    check_cross_view(d, mc.load_manifest(d)["views"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", default=str(_views_dir()))
    ap.add_argument("--json-out", default=None)
    a = ap.parse_args()
    rep = run(Path(a.views_dir))
    if a.json_out:
        Path(a.json_out).write_text(json.dumps(rep, indent=2))
    print(json.dumps({"summary": rep["summary"], "halfPixel": rep["halfPixel"], "mapanythingRayGrid": rep["mapanythingRayGrid"], "views": [{k: r[k] for k in ("id", "reprojMedianPx", "reprojMaxPx", "depthMaxM", "unprojMaxM", "normalFdDotMedian", "normalFdDotP05")} for r in rep["views"]]}, indent=1))

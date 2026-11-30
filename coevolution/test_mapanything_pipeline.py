#!/usr/bin/env python3
"""Unit tests for the v3 post-processing helpers (no model, no fixture; runs in seconds).

  .venv-mapanything/bin/python -m pytest coevolution/test_mapanything_pipeline.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import local_mapanything as lm  # noqa: E402
import mapanything_camera as mc  # noqa: E402
import mapanything_metrics as mm  # noqa: E402


def _plane_depth(n: int, K: np.ndarray, normal, d: float) -> np.ndarray:
    """Z-depth map of the plane normal . X = d seen by a pinhole camera."""
    u, v = mc.pixel_centres(n, n)
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], axis=-1)
    return d / (ray @ np.asarray(normal, dtype=np.float64))


def test_resample_depth_is_exact_on_a_slanted_plane():
    K_src = np.array([[640.0, 0, 259.0], [0, 640.0, 259.0], [0, 0, 1.0]])
    K_dst = mc.rescale_intrinsics(K_src, (518, 518), (512, 512))
    nrm = np.array([0.35, -0.2, 1.0])
    src = _plane_depth(518, K_src, nrm, 20.0).astype(np.float32)
    out, ok = lm.resample_depth(src, np.ones_like(src, bool), 512)
    want = _plane_depth(512, K_dst, nrm, 20.0)
    inner = ok.copy()
    inner[:2] = inner[-2:] = False
    inner[:, :2] = inner[:, -2:] = False
    assert np.abs(out - want)[inner].max() < 2e-4          # < 0.2 mm at 20 m


def test_resample_depth_never_blends_across_invalid_pixels():
    d = np.full((64, 64), 10.0, np.float32)
    valid = np.ones((64, 64), bool)
    d[:, 32:] = 0.0
    valid[:, 32:] = False
    out, ok = lm.resample_depth(d, valid, 96)
    assert np.allclose(out[ok], 10.0, atol=1e-4) and (out[~ok] == 0).all()


def test_lf_lock_removes_smooth_bias_but_keeps_a_local_feature():
    n = 256
    geo = np.full((n, n), 20.0, np.float32)
    yy, xx = np.mgrid[0:n, 0:n]
    bias = 1.0 + 0.006 * np.sin(xx / 90.0) * np.cos(yy / 70.0)          # ~12 cm smooth error at 20 m
    z = (geo * bias).astype(np.float32)
    z[100:116, 100:124] -= 0.30                                          # a real 30 cm protrusion
    ok = np.ones((n, n), bool)
    out = lm.lf_lock(z, ok, geo, ok.copy(), 16)
    flat = np.ones((n, n), bool)
    flat[84:132, 84:140] = False
    assert np.abs(out - geo)[flat].mean() < 0.01                         # bias gone (was ~0.07 m mean)
    assert np.abs(z - geo)[flat].mean() > 0.04
    assert (geo - out)[102:114, 102:122].mean() > 0.22                   # protrusion survives


def test_multiview_consistency_support_contradiction_and_occlusion():
    n = 96
    K = np.array([[110.0, 0, 48.0], [0, 110.0, 48.0], [0, 0, 1.0]])
    c2w_a = np.eye(4)
    c2w_b = np.eye(4)
    c2w_b[0, 3] = 0.6                                                    # same heading, shifted right
    wall = np.full((n, n), 5.0, np.float32)
    ok = np.ones((n, n), bool)
    agree = lm.multiview_consistency([wall, wall], [ok, ok], [K, K], [c2w_a, c2w_b])
    conf_a = agree[0][0]
    seen = ~np.isnan(conf_a)
    assert seen.mean() > 0.6 and np.nanmin(conf_a) == 1.0                # both views see the same wall

    ghost = wall.copy()
    ghost[40:56, 40:56] = 3.0                                            # A alone claims a box floating in front
    res = lm.multiview_consistency([ghost, wall], [ok, ok], [K, K], [c2w_a, c2w_b])
    assert np.nanmax(res[0][0][42:54, 42:54]) == 0.0                     # B sees through it -> contradicted

    behind = wall.copy()
    behind[40:56, 40:56] = 8.0                                           # A claims a hole; B's wall hides it
    res2 = lm.multiview_consistency([behind, wall], [ok, ok], [K, K], [c2w_a, c2w_b])
    assert np.isnan(res2[0][0][44:52, 44:52]).all()                      # occluded in B: no evidence either way


def test_routing_is_strict_at_15mm_only_when_15mm_is_resolvable():
    assert mm.resolvable_threshold_mm(None) == 15.0
    assert mm.resolvable_threshold_mm(2.0) == 15.0
    assert mm.resolvable_threshold_mm(30.0) == 90.0
    assert mm.route_tier(16.0, 2.0) == "TIER_2_STRUCTURAL_ORNAMENT"
    assert mm.route_tier(14.0, 2.0) == "TIER_1_SHALLOW_RELIEF"
    assert mm.route_tier(120.0, 30.0) == "TIER_2_STRUCTURAL_ORNAMENT"
    assert mm.route_tier(60.0, 30.0) is None                             # inside the noise band: undecidable
    assert mm.relief_usable(3.0) and not mm.relief_usable(30.0) and not mm.relief_usable(None)


def test_proposal_metric_specs_measure_a_known_canopy():
    G = 128
    conf = np.ones((G, G), np.float32)
    delta = np.zeros((G, G), np.float32)
    yy, xx = np.mgrid[0:G, 0:G]
    pts = np.stack([xx * 0.02, np.zeros_like(xx, float), (G - yy) * 0.02], axis=-1).astype(np.float32)   # wall in the X-Z plane
    box = (slice(40, 60), slice(30, 90))
    delta[box] = 0.40                                                    # 40 cm canopy, 1.2 m wide, 0.4 m tall
    pts[box][..., 1] = -0.40                                             # sticks out along -Y (the wall normal)
    maps = {"conf": conf, "delta": delta, "pts_zup": pts, "noise_floor_mm": 2.0}
    ms = mm.proposal_metric_specs(maps, [30 / G, 40 / G, 89 / G, 59 / G], [0.0, -1.0, 0.0], ground_z=0.0)
    assert ms["measured"] and ms["tier"] == "TIER_2_STRUCTURAL_ORNAMENT" and ms["is_protrusion"] and not ms["is_recess"]
    assert abs(ms["protrusion_m"] - 0.40) < 0.01 and abs(ms["width_m"] - 1.18) < 0.06 and abs(ms["height_m"] - 0.38) < 0.06
    assert abs(ms["z_base_m"] - (G - 59) * 0.02) < 0.05 and ms["multiview_conf"] == 1.0
    conf[:] = 0.2                                                        # nobody else confirms it
    assert mm.proposal_metric_specs(maps, [30 / G, 40 / G, 89 / G, 59 / G], [0.0, -1.0, 0.0], 0.0)["measured"] is False
    kept, n_before, n_supp = mm.gate_candidates(delta > 0.1, conf, 0.5)
    assert n_before == 1200 and n_supp == 1200 and not kept.any()

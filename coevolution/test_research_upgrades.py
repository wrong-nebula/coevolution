#!/usr/bin/env python3
"""Unit & adversarial audit-counterexample tests for Batch A & Batch B research upgrades ($0 CPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

COEVO_DIR = Path(__file__).resolve().parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))


def _make_box_mesh(bmin: tuple[float, float, float], bmax: tuple[float, float, float], invert: bool = False):
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ], dtype=np.int64)
    if invert:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def test_outward_winding_and_two_pass_ray_bake_eliminates_thin_wall_bleed():
    """Verify outward-winding guard, zero thin-wall bleed in two-pass bake, and AUD-04 index bounds check."""
    from mesh_repair_guard import (
        ensure_outward_winding,
        naive_single_pass_ray_bake,
        two_pass_ray_bake,
    )

    # AUD-04: negative or OOB face index raises IndexError immediately
    v_ok, f_ok = _make_box_mesh((0, 0, 0), (1, 1, 1))
    f_bad = f_ok.copy()
    f_bad[0, 2] = -1
    with pytest.raises(IndexError):
        ensure_outward_winding(v_ok, f_bad)

    # Thin wall / blade (4 cm thick along Y): front (-Y) is RED [1,0,0], back (+Y) is BLUE [0,0,1]
    hp_v, hp_f = _make_box_mesh((-1.0, -0.02, 0.0), (1.0, 0.02, 2.0), invert=False)
    hp_cols = np.full((len(hp_f), 3), 0.5, dtype=np.float32)
    hp_cols[4:6] = np.array([1.0, 0.0, 0.0], dtype=np.float32)  # -Y front
    hp_cols[6:8] = np.array([0.0, 0.0, 1.0], dtype=np.float32)  # +Y back

    # Low-poly box has inverted winding AND sits slightly recessed so naive long-ray hits opposite wall
    lp_v, lp_f_inv = _make_box_mesh((-1.0, -0.022, 0.0), (1.0, 0.022, 2.0), invert=True)

    naive = naive_single_pass_ray_bake(lp_v, lp_f_inv, hp_v, hp_f, hp_face_colors=hp_cols, ray_m=0.15)
    guarded = two_pass_ray_bake(
        lp_v, lp_f_inv, hp_v, hp_f, hp_face_colors=hp_cols,
        short_ray_m=0.015, long_ray_m=0.15, min_normal_dot=0.25,
    )
    assert guarded.winding_fixed_lp is True
    assert guarded.winding_fixed_hp is False
    # Front faces (indices 4, 5) MUST read pure RED [1, 0, 0] and back faces (6, 7) pure BLUE [0, 0, 1]
    assert guarded.baked_colors is not None
    assert np.allclose(guarded.baked_colors[4:6], [1.0, 0.0, 0.0], atol=1e-4)
    assert np.allclose(guarded.baked_colors[6:8], [0.0, 0.0, 1.0], atol=1e-4)
    # Naive inverted single-pass bleeds opposite side (front gets BLUE instead of RED)
    assert naive.baked_colors is not None
    assert not np.allclose(naive.baked_colors[4:6], [1.0, 0.0, 0.0], atol=0.1)


def test_dihedral_per_face_voting_cleans_speckle_and_preserves_90deg_crease():
    """Verify per-face voting removes flat-wall speckle with 0% discord while preserving sharp 90° creases."""
    from mesh_repair_guard import vote_part_masks_per_face

    # Build a 3x3 quad grid on front wall (y=0, normal=-Y -> class 0) meeting a roof ledge (z=3, normal=+Z -> class 1)
    verts = []
    faces = []
    # 4x4 grid on y=0, x in [0,3], z in [0,3]
    for iz in range(4):
        for ix in range(4):
            verts.append([float(ix), 0.0, float(iz)])
    for iz in range(3):
        for ix in range(3):
            a = iz * 4 + ix
            b = iz * 4 + ix + 1
            c = (iz + 1) * 4 + ix + 1
            d = (iz + 1) * 4 + ix
            faces.append([a, b, c])
            faces.append([a, c, d])
    n_wall_faces = len(faces)
    # Add 90-degree top roof strip (z=3, y in [0,1]) sharing top edge verts 12..15
    base_top = len(verts)
    for ix in range(4):
        verts.append([float(ix), 1.0, 3.0])
    for ix in range(3):
        a = 12 + ix
        b = 12 + ix + 1
        c = base_top + ix + 1
        d = base_top + ix
        faces.append([a, b, c])
        faces.append([a, c, d])

    verts_arr = np.asarray(verts, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    n_f = len(faces_arr)

    # Synthesize 3 views observing all faces; inject 1 isolated speckle face on the flat wall (face index 8 -> class 1)
    gt_labels = np.array([0] * n_wall_faces + [1] * (n_f - n_wall_faces), dtype=np.int64)
    noisy_labels = gt_labels.copy()
    noisy_labels[8] = 1  # isolated wrong class on middle of flat wall
    fid_grid = np.arange(n_f, dtype=np.int64).reshape(-1, 1)
    cams = [
        np.array([1.5, -5.0, 5.0]),
        np.array([0.0, -5.0, 4.5]),
        np.array([3.0, -5.0, 4.5]),
    ]
    res = vote_part_masks_per_face(
        verts_arr, faces_arr,
        view_face_ids=[fid_grid] * 3,
        view_masks=[noisy_labels.reshape(-1, 1)] * 3,
        view_cam_positions=cams,
        n_classes=2,
        smooth_passes=1,
        max_smooth_dihedral_deg=20.0,
    )
    assert res.texel_discord_rate_pct == 0.0
    assert res.smoothed_faces >= 1
    assert res.face_labels[8] == 0  # flat-wall speckle healed!
    # Roof faces (class 1) across 90° crease MUST remain class 1 (no bleed from wall!)
    assert np.all(res.face_labels[n_wall_faces:] == 1)


def test_trimask_repair_and_aud09_large_green_wall_zero_leak():
    """Reproduce exact AUD-09 counterexample (10m x 10m 2-tri GREEN wall) and prove 0 GREEN voxel leaks."""
    from mesh_repair_guard import (
        VOXEL_GREEN,
        VOXEL_YELLOW,
        ZONE_GREEN,
        TriMask3DRepair,
        apply_voxel_latent_guard,
        assign_trimask_zones,
        build_protected_voxel_mask,
    )

    # Giant 10m x 10m 2-triangle GREEN wall at y=0 + 1m x 1m RED patch at y=0.18m
    verts = np.array([
        [0.0, 0.0, 0.0], [10.0, 0.0, 0.0], [10.0, 0.0, 10.0], [0.0, 0.0, 10.0],  # GREEN wall
        [4.5, 0.18, 4.5], [5.5, 0.18, 4.5], [5.5, 0.18, 5.5], [4.5, 0.18, 5.5],  # RED patch
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
    ], dtype=np.int64)
    red_mask = np.array([False, False, False, False, True, True, True, True])

    asgn = assign_trimask_zones(verts, faces, red_mask, blend_margin_m=0.05)
    assert np.all(asgn.vert_zones[:4] == ZONE_GREEN)
    vmask = build_protected_voxel_mask(verts, faces, asgn, grid_res=64, dilate_yellow_voxels=1)
    # Deterministic barycentric rasterization marks ALL ~3,000+ voxels of the 10x10m GREEN wall (was only 130 under 64-cap!)
    assert vmask.stats["green_frozen_voxels"] > 3000
    # Zero frozen GREEN voxels may ever be marked YELLOW or have non-zero blend weight!
    assert int(np.sum(vmask.frozen_mask & (vmask.grid_zones == VOXEL_YELLOW))) == 0
    assert float(vmask.blend_weights[vmask.frozen_mask].max()) == 0.0
    assert np.all(vmask.grid_zones[vmask.frozen_mask] == VOXEL_GREEN)

    # Bit-exact 0.0 drift on both voxel latent guard and vertex TriMask3DRepair
    rng = np.random.default_rng(7)
    orig_lat = rng.normal(0.0, 1.0, (64, 64, 64)).astype(np.float32)
    prop_lat = orig_lat + 5.0
    out_lat, lat_drift = apply_voxel_latent_guard(orig_lat, prop_lat, vmask)
    assert lat_drift == 0.0
    assert np.array_equal(out_lat[vmask.frozen_mask], orig_lat[vmask.frozen_mask])

    rep = TriMask3DRepair(blend_margin_m=0.05).repair(verts, faces, verts + 2.5, red_mask)
    assert rep.bit_exact_zero_drift is True
    assert rep.green_max_drift_m == 0.0
    assert np.allclose(rep.verts[4:], verts[4:] + 2.5)


def test_coarse_to_fine_360_seed_screening():
    """Verify full-360° coarse screening finds exact rotated winning seed and saves >50% compute."""
    from mesh_repair_guard import screen_seeds_coarse_to_fine

    H, W = 32, 32
    yy, xx = np.mgrid[:H, :W]

    def _bar(az_deg: float, width_scale: float) -> np.ndarray:
        th = np.deg2rad(az_deg)
        xr = (xx - 16.0) * np.cos(th) + (yy - 16.0) * np.sin(th)
        yr = -(xx - 16.0) * np.sin(th) + (yy - 16.0) * np.cos(th)
        return (np.abs(xr) < 10.0 * width_scale) & (np.abs(yr) < 3.0)

    target = _bar(140.0, 1.0)
    seed_scales = {0: 0.4, 1: 0.6, 2: 1.0, 3: 0.5, 4: 0.7, 5: 0.3}
    hi_calls = []

    res = screen_seeds_coarse_to_fine(
        target,
        seed_ids=list(seed_scales.keys()),
        render_coarse_silhouette_fn=lambda sid, az: _bar(az, seed_scales[sid]),
        synthesize_highres_fn=lambda sid, az: (hi_calls.append((sid, az)), f"hi_{sid}_{az}")[1],
        azimuth_step_deg=10.0,
        coarse_cost_units=1.0,
        highres_cost_units=4.0,
    )
    assert res.winning_seed_id == 2
    assert res.winning_coarse_iou > 0.99
    assert len(hi_calls) == 1
    assert res.compute_saved_pct > 55.0


def test_nvidia_tight_aabbs_hermite_qef_and_cpp_sparse_qef():
    """Verify NVIDIA tight voxel/brick AABBs, NumPy Hermite QEF (0 NM edges), and C++17 sparse TSDF QEF."""
    from splat_mesh_extract import (
        compute_tight_brick_aabbs,
        compute_tight_voxel_aabbs,
        extract_hermite_qef_mesh,
    )
    from sparse_tsdf_cinema import extract_sparse_tsdf_mesh

    # Signed distance field of an axis-aligned box [-1.2, 1.2]^3 on a 24^3 grid
    N = 24
    coords = np.linspace(-2.4, 2.4, N, dtype=np.float64)
    gx, gy, gz = np.meshgrid(coords, coords, coords, indexing="ij")
    q = np.abs(np.stack([gx, gy, gz], axis=-1)) - 1.2
    phi = np.linalg.norm(np.maximum(q, 0.0), axis=-1) + np.minimum(np.max(q, axis=-1), 0.0)

    vox_res = compute_tight_voxel_aabbs(phi)
    brk_res = compute_tight_brick_aabbs(phi, brick_size=8)
    assert vox_res["mean_voxel_volume_shrink_pct"] > 45.0
    assert brk_res["brick_volume_cut_pct"] > 50.0

    obs = np.ones_like(phi, dtype=bool)
    verts_q, faces_q, stats_q = extract_hermite_qef_mesh(phi, obs, voxel_size=0.2, use_tight_aabb=True, reg_lambda=0.05)
    assert len(verts_q) > 200 and len(faces_q) > 400
    assert stats_q["use_tight_aabb"] is True
    # Verify strictly 0 non-manifold edges on closed box extraction
    edges = np.vstack([
        np.sort(faces_q[:, [0, 1]], axis=1),
        np.sort(faces_q[:, [1, 2]], axis=1),
        np.sort(faces_q[:, [2, 0]], axis=1),
    ])
    _, cnts = np.unique(edges[:, 0].astype(np.int64) * len(verts_q) + edges[:, 1].astype(np.int64), return_counts=True)
    assert int((cnts != 2).sum()) == 0

    # Exercise C++17 sparse TSDF QEF mode end-to-end on synthetic views of a vertical wall
    H, W = 64, 64
    K = np.array([[64.0, 0.0, 32.0], [0.0, 64.0, 32.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    us, vs = np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32))
    views = []
    for ang_deg in (-20.0, 0.0, 20.0):
        ang = np.deg2rad(ang_deg)
        cam_pos = np.array([4.0 * np.sin(ang), -4.0 * np.cos(ang), 1.0], dtype=np.float32)
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float32) - cam_pos
        fwd /= np.linalg.norm(fwd)
        right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        R = np.stack([right, down, fwd], axis=0)
        w2c = np.eye(4, dtype=np.float32); w2c[:3, :3] = R; w2c[:3, 3] = -R @ cam_pos
        rays_c = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
        rays_w = rays_c @ R
        t = (0.0 - cam_pos[1]) / np.where(np.abs(rays_w[..., 1]) > 1e-5, rays_w[..., 1], 1e-5)
        hit = cam_pos[None, None, :] + t[..., None] * rays_w
        valid = (t > 0.5) & (np.abs(hit[..., 0]) <= 1.2) & (hit[..., 2] >= 0.0) & (hit[..., 2] <= 2.0)
        views.append({
            "w2c": w2c, "K": K,
            "z_med": np.where(valid, t, 0.0).astype(np.float32),
            "alpha": np.where(valid, 1.0, 0.0).astype(np.float32),
        })
    cv, cf, _ow, cstats = extract_sparse_tsdf_mesh(
        views,
        np.array([-1.5, -0.5, -0.2], dtype=np.float32),
        np.array([1.5, 0.5, 2.2], dtype=np.float32),
        voxel_size=0.10,
        bilateral_normal_iters=0,
        use_qef=True,
        qef_reg=0.05,
    )
    assert cstats["use_qef"] is True
    assert len(cv) > 50 and len(cf) > 80


def test_tardigrade_event_log_and_aud07_anchor_bounded_pareto(tmp_path):
    """Verify AUD-07 anchor-bounded Pareto stops unbounded epsilon drift & AUD-08 replay determinism."""
    from pipeline import (
        ClosedLoopController,
        EventSourcedGovernanceLog,
        GateThresholds,
        RoundMetrics,
        replay_governance_log,
    )

    log_path = tmp_path / "gov.jsonl"
    ctrl = ClosedLoopController(
        GateThresholds(
            min_improvement_delta=0.01,
            plateau_patience=5,
            step_dinov2_tol=0.0025,
            max_cum_dinov2_drop=0.005,
            step_lidar_cm_tol=1.0,
            max_cum_lidar_cm_drift=1.8,
        ),
        event_log_path=log_path,
    )
    # Initial promotion anchor
    d0 = ctrl.evaluate_candidate(RoundMetrics(0, 0.50, extra={"dinov2_sim": 0.9000, "lidar_p50_cm": 50.0}))
    assert d0["accepted"] is True

    # AUD-07 adversarial sequence: each step nudges quality up +0.02 while eroding dinov2 -0.002 and lidar +0.8cm
    accepts = []
    for k in range(1, 6):
        dk = ctrl.evaluate_candidate(
            RoundMetrics(k, 0.50 + 0.02 * k, extra={"dinov2_sim": 0.9000 - 0.002 * k, "lidar_p50_cm": 50.0 + 0.8 * k})
        )
        accepts.append(dk["accepted"])
    # Steps 1..2 pass within anchor bounds (drop <= 0.005, drift <= 1.8cm), steps 3..5 MUST be rejected!
    assert accepts[:2] == [True, True]
    assert accepts[2:] == [False, False, False]

    ctrl.record_turn_cost(cost_usd=0.04, input_tokens=2000, output_tokens=300, cache_read_tokens=1500)
    rep1 = ctrl.finish("completed")
    loaded = EventSourcedGovernanceLog.load_jsonl(log_path)
    rep2 = loaded.replay()
    assert rep1["replayDigest"] == rep2["replayDigest"]
    assert rep2["invariantsOk"] is True
    assert rep2["acceptedCount"] == 3 and rep2["rollbackCount"] == 3
    assert rep2["cumCacheReadTokens"] == 1500

    # AUD-08: non-monotonic time or accepted hard-gate failure flags invariantsOk=False
    bad_replay = replay_governance_log([
        {"seq": 0, "type": "CandidateAccepted", "elapsed_s": 5.0, "payload": {"roundIdx": 1, "qualityScore": 0.9, "hardOk": False}},
        {"seq": 1, "type": "RunFinished", "elapsed_s": 2.0, "payload": {"status": "done"}},
    ])
    assert bad_replay["invariantsOk"] is False
    assert len(bad_replay["invariantViolations"]) == 2


def test_sound_ipr_critic_aud10_freehand_and_aud14_pgroup(tmp_path):
    """Verify AUD-10 sound AST stripping, AUD-18 1-call VLM guard, Freehand meter, AUD-14 pgroup kill, and CLI."""
    from cli import build_parser
    from ipr_critic import FreehandBudgetMeter, IPRCritic, run_subprocess_pgroup, strip_program_for_ipr

    # 1. CLI parsers for all new commands/flags
    parser = build_parser()
    a_cm = parser.parse_args(["cinema-mesh", "--ply", "a.ply", "--poses", "p.json", "--out-dir", "o", "--qef", "--qef-reg", "0.03"])
    assert a_cm.qef is True and a_cm.qef_reg == 0.03
    a_rg = parser.parse_args(["repair-guard", "--mesh", "m.glb", "--highpoly", "hp.obj"])
    assert a_rg.command == "repair-guard"
    a_ipr = parser.parse_args(["ipr-audit", "--script", "build.py", "--image", "sheet.png"])
    assert a_ipr.command == "ipr-audit"

    # 2. AUD-10 check A: `while False: ... else:` MUST preserve live `else:` block
    while_else_code = "def build(g):\n    while False:\n        pass\n    else:\n        fbox(g, 'wall', [4.0, 0.5, 3.0], [0.0, 0.0, 1.5])\n"
    st_we = strip_program_for_ipr(while_else_code)
    assert "fbox" in st_we["stripped_code"] and st_we["geometry_call_count"] == 1

    # 3. AUD-10 check B: countdown `range(5, 0, -1)` is NOT a zero-iter loop
    countdown_code = "def build(g):\n    for fl in range(5, 0, -1):\n        fbox(g, 'win', [1.0, 0.2, 1.5], [0.0, 0.0, fl])\n"
    st_cd = strip_program_for_ipr(countdown_code)
    assert st_cd["anomalies"]["zero_iter_loops"] == []

    # 4. AUD-10 check C: pure library module keeps all public helpers
    lib_code = "def helper_cornice(g):\n    fbox(g, 'c', [4.0, 0.6, 0.4], [0.0, 0.0, 5.0])\n\ndef helper_stoop(g):\n    fbox(g, 's', [2.0, 1.5, 1.0], [0.0, -1.0, 0.5])\n"
    st_lib = strip_program_for_ipr(lib_code)
    assert "helper_cornice" in st_lib["stripped_code"] and "helper_stoop" in st_lib["stripped_code"]
    assert st_lib["dead_functions_removed"] == 0

    # 5. AUD-10 check D: 1-step Parity Game bypass (`if 1 == 2:` + constant indirection) is CAUGHT!
    img_good = tmp_path / "good.png"
    arr = np.full((128, 128, 3), 235, dtype=np.uint8)
    arr[20:108, 28:100] = np.array([150, 125, 105], dtype=np.uint8)
    arr[30:98:12, 36:92:10] = np.array([40, 45, 55], dtype=np.uint8)
    Image.fromarray(arr).save(img_good)

    hack_code = (
        "def build(g):\n"
        "    if 1 == 2:\n"
        "        fbox(g, 'fake_facade', [10.0, 1.0, 10.0], [0.0, 0.0, 5.0])\n"
        "    z = 0.0\n"
        "    far = 999.0\n"
        "    _ = fbox(g, 'hack_stoop', [z, z, z], [far, far, far])\n"
    )
    vlm_counter = [0]
    def _bad_vlm(_code, _img):
        vlm_counter[0] += 1
        return {"raw": "unparseable_non_score"}

    critic = IPRCritic(vlm_callable=_bad_vlm)
    v_hack = critic.evaluate(hack_code, img_good)
    assert v_hack.accepted is False
    assert v_hack.vlm_calls == 1 and vlm_counter[0] == 1  # AUD-18: strictly 1 VLM call!
    assert len(v_hack.program_analysis["anomalies"]["zero_scale_primitives"]) >= 1
    assert len(v_hack.program_analysis["anomalies"]["off_camera_displacements"]) >= 1

    # Valid builder + matching executed mesh passes cleanly (including mutable receiver assignment)
    good_code = (
        "def build(g):\n"
        "    w = add_window(g, size=[1.2, 0.2, 1.8])\n"
        "    fbox(g, 'body', [10.0, 6.0, 12.0], [0.0, 0.0, 6.0])\n"
        "    fbox(g, 'cornice', [10.6, 6.6, 0.6], [0.0, 0.0, 12.3])\n"
        "    fbox(g, 'plinth', [10.4, 6.4, 1.2], [0.0, 0.0, 0.6])\n"
        "    fbox(g, 'stoop', [2.4, 1.6, 1.0], [0.0, -3.8, 0.5])\n"
    )
    v_good = IPRCritic().evaluate(good_code, img_good, executed_mesh_stats={"tris": 4200, "max_extent_m": 13.0})
    assert v_good.accepted is True
    assert v_good.program_analysis["anomalies"]["unattached_geometry_vars"] == []

    # 6. Freehand live budget meter
    meter = FreehandBudgetMeter(max_turns=3, max_cost_usd=0.25)
    b1 = meter.record_turn(input_tokens=4000, output_tokens=500, cache_read_tokens=2000, cost_usd=0.10)
    assert "[freehand] turn=1/3" in b1 and meter.budget_exhausted()[0] is False
    meter.record_turn(input_tokens=5000, output_tokens=600, cache_read_tokens=3000, cost_usd=0.16)
    assert meter.budget_exhausted()[0] is True

    # 7. AUD-14: process-group timeout kills pipe-holding child cleanly without hanging 30s
    res_pg = run_subprocess_pgroup("python3 -c 'import time; time.sleep(30)' & wait", shell=True, timeout_s=0.4, grace_s=0.4)
    assert res_pg["timed_out"] is True
    assert res_pg["elapsed_s"] < 3.0

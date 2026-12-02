"""Pure-CPU $0 unit tests for Colab-autoresearched 2DGS splat post-processing (`splat_postprocess.py`)."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from cli import build_parser
from splat_postprocess import (
    clean_2dgs_ply_file,
    load_2dgs_ply,
    measure_wall_thickness_p50,
    process_2dgs_splat,
    save_2dgs_ply,
)


def _make_synthetic_fuzzy_wall_splat(n_wall: int = 2400, n_corner: int = 400, seed: int = 42) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    # Fuzzy double-walled planar facade at y ~ 0 (realistic ~0.26 initial k=30 PCA thickness)
    wx = rng.uniform(0.0, 5.0, size=n_wall)
    wz = rng.uniform(0.0, 3.5, size=n_wall)
    wy = rng.normal(0.0, 0.045, size=n_wall)
    wall_xyz = np.stack([wx, wy, wz], axis=-1)

    # Perpendicular corner wing at x ~ 5.0, y in [0, 2.5]
    cy = rng.uniform(0.0, 2.5, size=n_corner)
    cz = rng.uniform(0.0, 3.5, size=n_corner)
    cx = 5.0 + rng.normal(0.0, 0.025, size=n_corner)
    corner_xyz = np.stack([cx, cy, cz], axis=-1)

    xyz = np.vstack([wall_xyz, corner_xyz]).astype(np.float32)
    n = len(xyz)
    sh0 = rng.uniform(-0.8, 0.8, size=(n, 1, 3)).astype(np.float32)
    shN = rng.normal(0.0, 0.35, size=(n, 3, 3)).astype(np.float32)
    op = rng.uniform(-1.5, 2.5, size=(n,)).astype(np.float32)
    sc = np.log(rng.uniform(0.04, 0.18, size=(n, 3))).astype(np.float32)
    qt = rng.normal(0.0, 1.0, size=(n, 4)).astype(np.float32)
    qt /= np.maximum(np.linalg.norm(qt, axis=-1, keepdims=True), 1e-8)
    return {"means": xyz, "sh0": sh0, "shN": shN, "opacities": op, "scales": sc, "quats": qt}


def test_splat_postprocess_pareto_recipe_and_ply_roundtrip(tmp_path: Path):
    """Verify Pareto v1 recipe tightens wall thickness, zeros noisy SH1, shrinks quantized MB, and round-trips PLY."""
    parser = build_parser()
    args = parser.parse_args(["splat-clean", "--ply", "in.ply", "--out-ply", "out.ply", "--preset", "pareto_v1"])
    assert args.command == "splat-clean" and args.preset == "pareto_v1"

    sp = _make_synthetic_fuzzy_wall_splat()
    in_ply = tmp_path / "raw_2dgs.ply"
    out_ply = tmp_path / "clean_2dgs.ply"
    out_npz = tmp_path / "clean_2dgs_q.npz"
    save_2dgs_ply(sp, in_ply)

    reloaded = load_2dgs_ply(in_ply)
    assert reloaded["means"].shape == sp["means"].shape
    assert reloaded["shN"].shape == (len(sp["means"]), 3, 3)

    stats = clean_2dgs_ply_file(in_ply, out_ply=out_ply, out_npz=out_npz, preset="pareto_v1")
    assert out_ply.is_file() and out_npz.is_file()
    # 1. Importance pruning (~12% removed)
    assert 85.0 <= stats["keep_pct"] <= 92.0
    # 2. 2-pass planar manifold snapping significantly collapses fuzzy wall thickness (>25% reduction!)
    assert stats["wall_thick_delta_pct"] < -25.0
    assert stats["wall_thick_after"] < stats["wall_thick_before"]
    # 3. SH1 zeroed + 6-bit Morton quantization slashes compressed .npz size by >25%
    assert stats["size_delta_pct"] < -25.0

    # Verify saved PLY has SH1 zeroed and valid normalized quaternions
    sp_out = load_2dgs_ply(out_ply)
    assert float(np.abs(sp_out["shN"]).max()) < 1e-6
    q_norms = np.linalg.norm(sp_out["quats"], axis=-1)
    assert float(np.abs(q_norms - 1.0).max()) < 1e-4

    # Verify quality_sharp preset keeps 100% of surfels while still tightening wall thickness & cutting MB
    cleaned_q, stats_q = process_2dgs_splat(sp, preset="quality_sharp")
    assert stats_q["keep_pct"] == 100.0
    assert stats_q["wall_thick_after"] < stats_q["wall_thick_before"]
    assert stats_q["size_delta_pct"] < -15.0
    assert measure_wall_thickness_p50(cleaned_q["means"], cleaned_q["opacities"]) < stats_q["wall_thick_before"]

    # Verify verified pareto_v2 & pareto_v2_compact presets (camera-free density-protected pruning +
    # relief-preserving max_snap_m=0.22m planar snapping) beat pareto_v1 on wall collapse and protect sparse corners
    cleaned_v2, stats_v2 = process_2dgs_splat(sp, preset="pareto_v2")
    assert 94.0 <= stats_v2["keep_pct"] <= 98.0
    assert stats_v2["wall_thick_after"] < stats["wall_thick_after"]
    assert stats_v2["size_delta_pct"] < -20.0

    cleaned_v2c, stats_v2c = process_2dgs_splat(sp, preset="pareto_v2_compact")
    assert 85.0 <= stats_v2c["keep_pct"] <= 92.0
    assert stats_v2c["wall_thick_delta_pct"] < -25.0
    assert stats_v2c["size_delta_pct"] < -25.0
    # Density-protected pareto_v2_compact must retain more sparse corner-wing surfels (x > 4.9) than pareto_v1
    n_corner_v1 = int((sp_out["means"][:, 0] > 4.9).sum())
    n_corner_v2c = int((cleaned_v2c["means"][:, 0] > 4.9).sum())
    assert n_corner_v2c >= n_corner_v1, f"Expected density_pow=1.0 to protect sparse corner wing: {n_corner_v2c} vs {n_corner_v1}"


def test_splat_train_recipes_and_guardrails(tmp_path: Path):
    """Verify Colab-autoresearched 2DGS training recipes, CLI export, and anti-pattern guardrails."""
    import json
    from cli import main as cli_main
    from splat_train_recipe import TRAIN_PRESETS, get_train_recipe

    # All built-in presets must pass validation with zero guardrail warnings
    for name in TRAIN_PRESETS:
        recipe = get_train_recipe(name)
        assert recipe.validate() == [], f"Preset {name} triggered unexpected warnings: {recipe.validate()}"

    # Verified Track #7-b 4-landmark default champion (`metric_lidar_v5`: v4 + pure 3-scale MS-SSIM at full 0.35->0.05 depth)
    v5 = get_train_recipe()
    assert v5.name == "metric_lidar_v5" and v5.use_ms_ssim is True
    assert v5.max_sh_deg == 0 and v5.lr_sched == "exp" and v5.sh0_lr == 3.5e-3
    assert v5.depth_w_early == 0.35 and v5.depth_w_late == 0.05 and v5.w_grad == 0.12
    assert v5.zbuf_dedup_seed_m == 0.15 and v5.midtrain_snap is True and v5.midtrain_snap_fracs == (0.40, 0.65, 0.82)
    assert v5.recommended_postprocess_preset == "pareto_v2"
    assert v5.validate() == []

    # Verified Track #5-b 4-landmark champion (`metric_lidar_v4`)
    v4 = get_train_recipe("metric_lidar_v4")
    assert v4.max_sh_deg == 0 and v4.lr_sched == "exp" and v4.sh0_lr == 3.5e-3
    assert v4.zbuf_dedup_seed_m == 0.15 and v4.midtrain_snap is True
    assert v4.midtrain_snap_fracs == (0.40, 0.65, 0.82)
    assert v4.recommended_postprocess_preset == "pareto_v2"
    assert v4.validate() == []

    # Verified Track #7 perceptual unification preset (`metric_lidar_v4_perceptual`)
    v4p = get_train_recipe("metric_lidar_v4_perceptual")
    assert v4p.max_sh_deg == 0 and v4p.use_ms_ssim is True and v4p.all_lr_tail is True
    assert v4p.zbuf_dedup_seed_m == 0.15 and v4p.midtrain_snap is True and v4p.midtrain_snap_fracs == (0.40, 0.65, 0.82)
    assert v4p.depth_w_early == 0.25 and v4p.depth_w_late == 0.02 and v4p.bila_gl == 8 and v4p.w_grad == 0.06
    assert v4p.validate() == []

    # Verified Track #6 perceptual & SH0-compact champion (`metric_lidar_v3_perceptual`)
    v3p = get_train_recipe("metric_lidar_v3_perceptual")
    assert v3p.max_sh_deg == 0 and v3p.use_ms_ssim is True and v3p.all_lr_tail is True
    assert v3p.depth_w_early == 0.22 and v3p.depth_w_late == 0.01 and v3p.bila_gl == 8 and v3p.op_decay_mul == 0.98
    assert v3p.validate() == []

    # Verified Track #5 4-landmark champion (`metric_lidar_v3`) & dedup-seed variant
    v3 = get_train_recipe("metric_lidar_v3")
    assert v3.midtrain_snap is True and v3.midtrain_snap_fracs == (0.48, 0.74)
    assert v3.recommended_postprocess_preset == "pareto_v2"
    assert v3.validate() == []

    v3d = get_train_recipe("metric_lidar_v3_dedup_seed")
    assert v3d.zbuf_dedup_seed_m == 0.15 and v3d.recommended_postprocess_preset == "pareto_v2"
    assert v3d.validate() == []

    # Verified Track #4 4-landmark champion (`metric_lidar_v2`)
    v2 = get_train_recipe("metric_lidar_v2")
    assert v2.dense_lidar_seed is True and v2.init_pca_normals is True
    assert v2.depth_w_early == 0.35 and v2.depth_w_late == 0.05 and v2.depth_gate == 4.5
    assert v2.soft_op_decay is True and v2.bila_freeze_frac == 0.12 and v2.fine_zbuf is True
    assert v2.validate() == []

    # Verified 5,500-step / 12,000-step metric LiDAR v1 parameters
    champ = get_train_recipe("metric_lidar_v1")
    assert champ.w_depth == 0.16
    assert champ.depth_beta == 0.12
    assert champ.depth_both is True
    assert champ.use_mcmc is False

    # Pure perceptual + compact SH0 winner parameters
    perc = get_train_recipe("perceptual_cosine_sh0")
    assert perc.max_sh_deg == 0
    assert perc.lr_sched == "cosine"
    assert perc.sh0_lr == 4.0e-3

    # Verify guardrails catch every empirically proven failure mode from the 21-exp Colab sweep
    bad_mcmc = get_train_recipe("metric_lidar_v1", use_mcmc=True)
    assert any("use_mcmc" in w for w in bad_mcmc.validate())

    bad_dist = get_train_recipe("metric_lidar_v1", w_dist=0.25, w_nrm=0.12)
    assert any("ribbon collapse" in w for w in bad_dist.validate())

    bad_exp_med = get_train_recipe("metric_lidar_v1", w_exp_med=0.12)
    assert any("w_exp_med" in w for w in bad_exp_med.validate())

    bad_bila = get_train_recipe("metric_lidar_v1", bila_lr=0.005, bila_tv_w=0.005)
    assert any("bilateral" in w for w in bad_bila.validate())

    bad_soft_cos = get_train_recipe("metric_lidar_v3", lr_sched="cosine")
    assert any("soft_op_decay" in w for w in bad_soft_cos.validate())

    # CLI JSON export round-trip
    out_json = tmp_path / "recipe.json"
    rc = cli_main(["splat-recipe", "--preset", "metric_lidar_sh0_cosine", "--out", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text())
    assert data["recipe"]["max_sh_deg"] == 0
    assert data["recipe"]["depth_both"] is True
    assert data["warnings"] == []


def test_splat_mesh_tsdf_extraction_and_cli(tmp_path: Path):
    """Verify Track #3 TSDF->Marching Cubes mesh extraction recovers an exact synthetic planar wall & exports OBJ."""
    from cli import main as cli_main
    from splat_mesh_extract import MESH_EXTRACT_PRESETS, extract_mesh_from_depth_npz, filter_small_components

    # Synthetic front-facing pinhole rig looking at a vertical wall at y = 0.0 (x in [-1.5, 1.5], z in [0.0, 2.5])
    H, W = 64, 64
    fx = fy = 70.0
    cx, cy = W / 2.0, H / 2.0
    K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float32)

    w2cs, Ks, z_meds, alphas, cos_views = [], [], [], [], []
    # OpenCV camera: +X right, +Y down, +Z forward (toward +Y world wall at y = 0 from camera at y = -4.0)
    R_w2c = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    for cam_x in (-1.2, -0.4, 0.4, 1.2):
        cam_pos = np.array([cam_x, -4.0, 1.25], dtype=np.float32)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = -R_w2c @ cam_pos
        # Exact constant depth = 4.0 m to wall plane y = 0.0
        z_med = np.full((H, W), 4.0, dtype=np.float32)
        alpha = np.full((H, W), 0.95, dtype=np.float32)
        cos_v = np.full((H, W), 0.98, dtype=np.float32)
        w2cs.append(w2c)
        Ks.append(K)
        z_meds.append(z_med)
        alphas.append(alpha)
        cos_views.append(cos_v)

    npz_path = tmp_path / "synth_depth.npz"
    np.savez_compressed(
        npz_path,
        w2c=np.stack(w2cs, axis=0),
        K=np.stack(Ks, axis=0),
        z_med=np.stack(z_meds, axis=0),
        alpha=np.stack(alphas, axis=0),
        cos_view=np.stack(cos_views, axis=0),
        roi_min=np.array([-1.6, -1.0, 0.0], dtype=np.float32),
        roi_max=np.array([1.6, 1.0, 2.5], dtype=np.float32),
    )

    out_obj = tmp_path / "wall.obj"
    stats = extract_mesh_from_depth_npz(npz_path, out_obj=out_obj, preset="cohesive_wide_v1", voxel_size=0.15)
    assert out_obj.is_file()
    assert stats["n_faces"] > 50
    assert stats["main_comp_pct"] >= 95.0

    # Parse extracted OBJ vertices and verify wall plane y ~ 0.0 within 1/3 voxel (< 0.05 m)!
    ys = [float(line.split()[2]) for line in out_obj.read_text().splitlines() if line.startswith("v ")]
    assert len(ys) == stats["n_verts"]
    assert float(np.median(np.abs(ys))) < 0.05

    # Verify cohesive_wide_v2 default preset (6v trunc + 1-pass 26-neighbor morphological gap closing)
    out_obj_v2 = tmp_path / "wall_v2.obj"
    stats_v2 = extract_mesh_from_depth_npz(npz_path, out_obj=out_obj_v2, preset="cohesive_wide_v2", voxel_size=0.15)
    assert out_obj_v2.is_file() and stats_v2["n_faces"] > 50 and stats_v2["main_comp_pct"] >= 95.0
    ys_v2 = [float(line.split()[2]) for line in out_obj_v2.read_text().splitlines() if line.startswith("v ")]
    assert float(np.median(np.abs(ys_v2))) < 0.05

    # Verify close_tsdf_small_gaps bridges a synthetic 1-voxel unobserved crack without altering observed voxels
    from splat_mesh_extract import close_tsdf_small_gaps
    vol_s = np.zeros((7, 7, 7), dtype=np.float32)
    vol_s[:, :3, :] = 0.5
    vol_s[:, 3, :] = 0.0
    vol_s[:, 4:, :] = -0.5
    vol_w = np.full((7, 7, 7), 3.0, dtype=np.float32)
    vol_w[3, 3, 3] = 0.0  # 1-voxel unobserved crack in the middle of the wall plane
    vol_s[3, 3, 3] = 1.0  # uninitialized sentinel
    tsdf_closed, obs_closed = close_tsdf_small_gaps(vol_s, vol_w, min_obs=1.4, min_nb=9, passes=1)
    assert bool(obs_closed[3, 3, 3]) is True
    assert abs(float(tsdf_closed[3, 3, 3])) < 1e-5
    assert float(tsdf_closed[2, 1, 2]) == 0.5  # observed voxels stay untouched

    # Verify precision_cos_v1 preset and CLI --list
    stats_cos = extract_mesh_from_depth_npz(npz_path, preset="precision_cos_v1", voxel_size=0.15)
    assert stats_cos["n_faces"] > 50
    assert set(MESH_EXTRACT_PRESETS) >= {"cohesive_wide_v2", "cohesive_wide_v1", "balanced_clean_v1", "precision_cos_v1", "baseline_tsdf"}
    assert cli_main(["splat-mesh", "--list"]) == 0

    # Verify small-component floater filter drops a tiny isolated triangle island
    v_big = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [9, 9, 9], [9.1, 9, 9], [9, 9.1, 9]], dtype=np.float32)
    f_big = np.array([[0, 1, 2], [1, 3, 2]] * 25 + [[4, 5, 6]], dtype=np.int32)
    v_f, f_f, n_c, m_f = filter_small_components(v_big, f_big, min_rel_frac=0.10, min_faces_floor=5)
    assert n_c == 1 and m_f == 1.0 and len(f_f) == 50 and len(v_f) == 4


def test_voxel_dda_first_hit_visibility_pruner_and_dedup_seeder(tmp_path: Path):
    """Verify clean-room 3D DDA first-hit ray query strips buried interior surfels and deduplicates seeds."""
    import json
    from cli import main as cli_main
    from splat_postprocess import (
        load_cameras_file,
        prune_interior_splats_dda,
        seed_deduplicated_surface_points,
        voxel_dda_first_hit,
    )

    # 1. Exact first-hit test: front point at y=0.0 occludes back point at y=1.5 along +Y ray
    pts_simple = np.array(
        [
            [0.0, 0.0, 1.0],   # front surface
            [0.0, 1.5, 1.0],   # buried behind front surface
            [2.0, 0.5, 1.0],   # separate visible column
        ],
        dtype=np.float32,
    )
    ray_o = np.array([[0.0, -3.0, 1.0], [2.0, -3.0, 1.0], [5.0, -3.0, 1.0]], dtype=np.float32)
    ray_d = np.array([[0.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    hi, ht, hc = voxel_dda_first_hit(pts_simple, ray_o, ray_d, voxel_size=0.1, hit_radius=0.08)
    assert hi[0] == 0 and abs(float(ht[0]) - 3.0) < 1e-4 and hc[0] >= 0
    assert hi[1] == 2 and abs(float(ht[1]) - 3.5) < 1e-4
    assert hi[2] == -1 and np.isinf(ht[2]) and hc[2] == -1

    # 2. Synthetic facade (y=0.0) + buried interior clutter (y in [0.9, 1.8]) observed by 4 front cameras
    rng = np.random.default_rng(123)
    gx, gz = np.meshgrid(np.linspace(-1.2, 1.2, 32), np.linspace(0.2, 2.2, 28), indexing="xy")
    front_xyz = np.stack([gx.ravel(), np.zeros(gx.size), gz.ravel()], axis=-1).astype(np.float32)
    # Add 2nd overlapping front layer (simulating multi-view unprojection duplication)
    front_dup = front_xyz + rng.normal(0.0, 0.008, size=front_xyz.shape).astype(np.float32)
    # Add deeply buried interior cloud behind the facade
    interior_xyz = np.stack(
        [
            rng.uniform(-1.0, 1.0, size=700),
            rng.uniform(0.9, 1.8, size=700),
            rng.uniform(0.4, 2.0, size=700),
        ],
        axis=-1,
    ).astype(np.float32)

    all_xyz = np.vstack([front_xyz, front_dup, interior_xyz])
    n_front = len(front_xyz) + len(front_dup)
    n_total = len(all_xyz)

    # OpenCV front-facing pinhole rig looking along +Y toward y=0 from y=-3.5
    H, W = 64, 64
    K = np.array([[70.0, 0.0, W / 2.0], [0.0, 70.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    R_w2c = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32)
    cameras = []
    for cx_pos in (-0.9, -0.3, 0.3, 0.9):
        cam_pos = np.array([cx_pos, -3.5, 1.2], dtype=np.float32)
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R_w2c
        w2c[:3, 3] = -R_w2c @ cam_pos
        cameras.append({"w2c": w2c.tolist(), "K": K.tolist(), "width": W, "height": H})

    keep_shell, dda_stats = prune_interior_splats_dda(all_xyz, cameras, voxel_size=0.10, ray_stride=1)
    front_kept_frac = float(keep_shell[:n_front].mean())
    interior_kept_frac = float(keep_shell[n_front:].mean())
    assert front_kept_frac > 0.95, f"Expected >95% front facade kept, got {front_kept_frac:.3f}"
    assert interior_kept_frac < 0.05, f"Expected <5% buried interior kept, got {interior_kept_frac:.3f}"
    assert dda_stats["n_hits"] > 0 and dda_stats["n_hit_cells"] > 0

    # 3. Single-layer deduplicated seeder collapses redundant overlapping front layers to <=1 pt/voxel
    priorities = np.linspace(0.1, 1.0, n_total, dtype=np.float32)
    seeded_pts, seed_idx, seed_stats = seed_deduplicated_surface_points(
        all_xyz, cameras, priorities=priorities, voxel_size=0.12, ray_stride=1
    )
    assert len(seeded_pts) == len(seed_idx) == seed_stats["n_hit_cells"]
    assert len(seeded_pts) < len(front_xyz)  # deduplicated below even 1x raw front layer
    assert float(np.median(np.abs(seeded_pts[:, 1]))) < 0.05  # strictly on front y~0 shell

    # 4. End-to-end process_2dgs_splat + cameras JSON/NPZ loaders + CLI splat-clean --cameras
    cam_json = tmp_path / "cameras.json"
    cam_json.write_text(json.dumps({"cameras": cameras}))
    loaded_json = load_cameras_file(cam_json)
    assert len(loaded_json) == 4

    cam_npz = tmp_path / "cameras.npz"
    np.savez_compressed(
        cam_npz,
        w2c=np.stack([np.asarray(c["w2c"], dtype=np.float32) for c in cameras], axis=0),
        K=np.stack([np.asarray(c["K"], dtype=np.float32) for c in cameras], axis=0),
        width=np.int32(W),
        height=np.int32(H),
    )
    assert len(load_cameras_file(cam_npz)) == 4

    sp_full = {
        "means": all_xyz,
        "sh0": rng.uniform(-0.5, 0.5, size=(n_total, 1, 3)).astype(np.float32),
        "shN": rng.normal(0.0, 0.25, size=(n_total, 3, 3)).astype(np.float32),
        "opacities": np.full((n_total,), 1.5, dtype=np.float32),
        "scales": np.full((n_total, 3), np.log(0.06), dtype=np.float32),
        "quats": np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (n_total, 1)),
    }
    in_ply = tmp_path / "with_interior.ply"
    out_ply = tmp_path / "dda_clean.ply"
    save_2dgs_ply(sp_full, in_ply)

    rc = cli_main([
        "splat-clean",
        "--ply", str(in_ply),
        "--out-ply", str(out_ply),
        "--preset", "quality_sharp",
        "--cameras", str(cam_json),
        "--dda-voxel-size", "0.10",
        "--dda-ray-stride", "1",
    ])
    assert rc == 0 and out_ply.is_file()
    cleaned_sp = load_2dgs_ply(out_ply)
    # Interior clutter removed, so output count drops substantially below n_total while staying near front shell
    assert len(cleaned_sp["means"]) < n_front + 50
    assert float(np.percentile(cleaned_sp["means"][:, 1], 95)) < 0.25


def test_two_pass_isotropic_visual_hull_and_soft_consensus():
    """Verify 2-pass AABB-tightened isotropic visual hull and >=5-view soft consensus robustness."""
    from cli import build_parser
    from visual_hull_3d import (
        carve_visual_hull_grid,
        compute_isotropic_grid_shape,
        extract_hull_volumes,
        run_two_pass_visual_hull,
    )

    # Verify CLI flags parse cleanly
    parser = build_parser()
    args = parser.parse_args([
        "hull", "--views-dir", "v", "--out-dir", "o",
        "--backend", "legacy", "--two-pass", "--coarse-grid", "32", "--consensus-ratio", "0.8",
    ])
    assert args.two_pass is True and args.coarse_grid == 32 and args.consensus_ratio == 0.8

    # 1. Isotropic grid shape allocates finer steps along longer axes within budget
    shape = compute_isotropic_grid_shape(
        np.array([0.0, 0.0, 0.0]),
        np.array([8.0, 2.0, 2.0]),
        target_voxels=32 ** 3,
    )
    assert shape[0] > shape[1] and abs(shape[1] - shape[2]) <= 1
    assert shape[0] * shape[1] * shape[2] <= int(32 ** 3 * 1.1)

    # 2. Build 6 calibrated Three.js-convention cameras orbiting a small Z-up box
    #    Base geometry: empty (gm=False), Painted overhang box: x in [-0.6, 0.6], y in [-0.6, 0.6], z in [0.6, 1.8]
    #    inside a large global box [-4, 4] x [-4, 4] x [0, 6].
    G = 96
    fov_deg = 45.0
    f = 1.0 / np.tan(np.deg2rad(fov_deg) * 0.5)
    near, far = 0.2, 50.0
    P = np.array(
        [
            [f, 0.0, 0.0, 0.0],
            [0.0, f, 0.0, 0.0],
            [0.0, 0.0, -(far + near) / (far - near), -(2.0 * far * near) / (far - near)],
            [0.0, 0.0, -1.0, 0.0],
        ],
        dtype=np.float32,
    )

    def _look_at_gl(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
        fwd = target - eye
        fwd = fwd / np.linalg.norm(fwd)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
        right = np.cross(fwd, up)
        right = right / np.linalg.norm(right)
        true_up = np.cross(right, fwd)
        V = np.eye(4, dtype=np.float32)
        V[0, :3] = right
        V[1, :3] = true_up
        V[2, :3] = -fwd
        V[:3, 3] = -V[:3, :3] @ eye
        return V

    # Dense sample points of the target Z-up box converted to Y-up (x, z, -y) to rasterize exact silhouettes
    bx, by, bz = np.meshgrid(
        np.linspace(-0.6, 0.6, 25),
        np.linspace(-0.6, 0.6, 25),
        np.linspace(0.6, 1.8, 25),
        indexing="ij",
    )
    box_yup = np.stack([bx.ravel(), bz.ravel(), -by.ravel(), np.ones(bx.size)], axis=-1).astype(np.float32)

    view_cache = []
    target_yup = np.array([0.0, 1.2, 0.0], dtype=np.float32)
    for k in range(6):
        ang = 2.0 * np.pi * k / 6.0
        eye = np.array([6.0 * np.cos(ang), 1.8, 6.0 * np.sin(ang)], dtype=np.float32)
        V = _look_at_gl(eye, target_yup)
        VP = P @ V
        clip = box_yup @ VP.T
        ndc = clip[:, :3] / clip[:, 3:4]
        u = ndc[:, 0] * 0.5 + 0.5
        v_im = 0.5 - ndc[:, 1] * 0.5
        px = np.clip((u * (G - 1)).astype(np.int32), 0, G - 1)
        py = np.clip((v_im * (G - 1)).astype(np.int32), 0, G - 1)
        fg = np.zeros((G, G), dtype=bool)
        fg[py, px] = True
        view_cache.append({
            "G": G,
            "geo_depth": np.full((G, G), 99.0, dtype=np.float32),
            "gm": np.zeros((G, G), dtype=bool),
            "fg": fg,
            "V": V,
            "VP": VP,
            "ma_depth": None,
            "ma_conf": None,
        })

    # Corrupt 1 of 6 views completely (all-False mask) to test soft consensus (>=0.80 survives 5/6 = 83.3%)
    corrupted_cache = [dict(vc) for vc in view_cache]
    corrupted_cache[0]["fg"] = np.zeros((G, G), dtype=bool)

    gzmin = np.array([-4.0, -4.0, 0.0], dtype=np.float32)
    gzmax = np.array([4.0, 4.0, 6.0], dtype=np.float32)

    strict_100 = carve_visual_hull_grid(corrupted_cache, gzmin, gzmax, grid_shape=(32, 32, 32), consensus_ratio=1.0)
    assert int(strict_100["excess_mask"].sum()) == 0  # strict 100% loses the object on 1 bad mask

    # Auto outlier-view rejection drops corrupted view 0, tightens clean-inlier consensus to 0.90,
    # and 2-pass + Pass-3 refinement achieves >2x (Pass 2) and >4x (Pass 3) finer voxels!
    two_pass = run_two_pass_visual_hull(
        corrupted_cache, gzmin, gzmax, grid=40, coarse_grid=28, pad_frac=0.18,
        refine_overhangs=True, refine_voxel_m=0.04,
    )
    assert two_pass["consensus_ratio"] == 0.90
    assert two_pass["two_pass_meta"]["outlierViews"]["rejected_indices"] == [0]
    assert two_pass["two_pass_meta"]["resolutionGainX"] > 2.0
    assert two_pass["two_pass_meta"]["pass3ResolutionGainX"] > 4.0
    vols = extract_hull_volumes(
        two_pass["excess_mask"],
        two_pass["xs"],
        two_pass["ys"],
        two_pass["zs"],
        two_pass["vox_vol"],
        "VH",
    )
    assert len(vols) == 1
    bmin = np.array(vols[0]["bbox_min_zup"])
    bmax = np.array(vols[0]["bbox_max_zup"])
    ctr = np.array(vols[0]["center_zup"])
    assert np.all(np.abs(bmin - np.array([-0.6, -0.6, 0.6])) < 0.28)
    assert np.all(np.abs(bmax - np.array([0.6, 0.6, 1.8])) < 0.28)
    assert float(np.linalg.norm(ctr - np.array([0.0, 0.0, 1.2]))) < 0.12

    # Also verify hybrid Z-buffer+DDA closes grazing-angle wing holes vs pure DDA
    from splat_postprocess import prune_interior_splats_dda
    rng = np.random.default_rng(9)
    # Grazing side wing at x=2.5, y in [0, 1.5], z in [0.2, 2.2] + buried core at y in [0.6, 1.8]
    wy = rng.uniform(0.0, 1.5, 600)
    wz = rng.uniform(0.2, 2.2, 600)
    wing = np.stack([np.full(600, 2.5), wy, wz], axis=-1).astype(np.float32)
    fx_p = rng.uniform(-2.5, 2.5, 1600)
    fz_p = rng.uniform(0.2, 2.2, 1600)
    front = np.stack([fx_p, np.zeros(1600), fz_p], axis=-1).astype(np.float32)
    buried = np.stack([rng.uniform(-2.0, 2.0, 800), rng.uniform(0.6, 1.8, 800), rng.uniform(0.4, 2.0, 800)], axis=-1).astype(np.float32)
    pts_g = np.vstack([front, wing, buried])
    K_g = np.array([[105.0, 0.0, 64.0], [0.0, 105.0, 64.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    cams_g = []
    for ang_deg in np.linspace(-35.0, 35.0, 6):
        ang = np.deg2rad(ang_deg)
        pos = np.array([6.5 * np.sin(ang), -6.5 * np.cos(ang), 1.2], dtype=np.float32)
        fwd = np.array([0.0, 0.4, 1.2], dtype=np.float32) - pos
        fwd /= np.linalg.norm(fwd)
        r = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float32))
        r /= np.linalg.norm(r)
        d = np.cross(fwd, r)
        R = np.stack([r, d, fwd], axis=0)
        w2c = np.eye(4, dtype=np.float32); w2c[:3, :3] = R; w2c[:3, 3] = -R @ pos
        cams_g.append({"w2c": w2c, "K": K_g, "width": 128, "height": 128})
    k_dda, _ = prune_interior_splats_dda(pts_g, cams_g, voxel_size=0.10, ray_stride=2, visibility_mode="dda")
    k_hyb, _ = prune_interior_splats_dda(pts_g, cams_g, voxel_size=0.10, ray_stride=2, visibility_mode="hybrid")
    wing_rec_dda = float(k_dda[1600:2200].mean())
    wing_rec_hyb = float(k_hyb[1600:2200].mean())
    buried_kept_dda = float(k_dda[2200:].mean())
    buried_kept_hyb = float(k_hyb[2200:].mean())
    assert wing_rec_hyb > wing_rec_dda and wing_rec_hyb > 0.93
    assert buried_kept_hyb < 0.08 and buried_kept_hyb < buried_kept_dda * 0.25

    # v3 check 1: opacity-weighted intra-voxel centroid snapping cuts noisy multi-layer plane error >2x!
    from splat_postprocess import seed_deduplicated_surface_points
    noisy_front = np.stack([
        rng.uniform(-2.0, 2.0, 4000),
        rng.normal(0.0, 0.045, 4000),
        rng.uniform(0.3, 2.1, 4000),
    ], axis=-1).astype(np.float32)
    prio_n = rng.uniform(0.3, 1.0, 4000).astype(np.float32)
    pts_raw_seed, _, _ = seed_deduplicated_surface_points(
        noisy_front, cams_g, priorities=prio_n, voxel_size=0.14, centroid_snap=False
    )
    pts_snap_seed, _, _ = seed_deduplicated_surface_points(
        noisy_front, cams_g, priorities=prio_n, voxel_size=0.14, centroid_snap=True
    )
    err_raw = float(np.median(np.abs(pts_raw_seed[:, 1])))
    err_snap = float(np.median(np.abs(pts_snap_seed[:, 1])))
    assert err_snap < err_raw * 0.50, f"Expected centroid_snap to cut plane error >2x: {err_raw:.4f} -> {err_snap:.4f}"

    # v3 check 2: sub-voxel Marching Cubes / Surface Nets visual hull mesh extraction
    from visual_hull_3d import extract_subvoxel_hull_mesh
    verts_vh, faces_vh, mstats_vh = extract_subvoxel_hull_mesh(two_pass, use_excess_only=True, taubin_iters=2)
    assert len(verts_vh) > 100 and len(faces_vh) > 200
    assert mstats_vh["n_verts"] == len(verts_vh) and mstats_vh["n_faces"] == len(faces_vh)
    v_ctr = verts_vh.mean(axis=0)
    assert float(np.linalg.norm(v_ctr - np.array([0.0, 0.0, 1.2]))) < 0.12


def test_colored_tsdf_hole_fill_and_splat_to_marso_cli(tmp_path):
    """Verify colored TSDF fusion, interior hole-filling (skipping silhouette), binary PLY, and splat-to-marso CLI."""
    from cli import build_parser
    from splat_mesh_extract import (
        extract_colored_mesh_from_tsdf_views,
        fill_small_mesh_holes,
        save_mesh_obj,
        save_mesh_ply,
    )
    from splat_to_marso import render_2dgs_rgb_depth_cpu

    # 1. CLI parsers for splat-mesh new flags + splat-to-marso turnkey command
    parser = build_parser()
    args_m = parser.parse_args([
        "splat-mesh", "--depth-npz", "d.npz", "--out-obj", "m.obj",
        "--out-ply", "m.ply", "--fill-holes-max-diam", "3.5",
    ])
    assert args_m.out_ply == "m.ply" and args_m.fill_holes_max_diam == 3.5

    args_s2m = parser.parse_args([
        "splat-to-marso", "--ply", "in.ply", "--poses", "poses.json",
        "--out-dir", "out", "--prompt", "Beaux-Arts terracotta facade",
    ])
    assert args_s2m.command == "splat-to-marso"
    assert args_s2m.live_marso is False
    assert args_s2m.mesh_preset == "cohesive_wide_v2"

    # 2. Interior hole-filling seals a 1x1 window cutout while skipping the outer 5x5 boundary loop
    xs = np.arange(6, dtype=np.float32)
    zs = np.arange(6, dtype=np.float32)
    verts_grid = np.array([[x, 0.0, z] for z in zs for x in xs], dtype=np.float32)
    vcols_grid = np.tile(np.array([[0.82, 0.55, 0.43]], dtype=np.float32), (len(verts_grid), 1))
    faces_grid = []
    for iz in range(5):
        for ix in range(5):
            if ix == 2 and iz == 2:
                continue  # 1m x 1m window cutout (diam = sqrt(2) = 1.414m)
            v00 = iz * 6 + ix
            v10 = iz * 6 + ix + 1
            v01 = (iz + 1) * 6 + ix
            v11 = (iz + 1) * 6 + ix + 1
            faces_grid.append([v00, v10, v11])
            faces_grid.append([v00, v11, v01])
    faces_grid = np.asarray(faces_grid, dtype=np.int32)
    vf, ff, cf, hstats = fill_small_mesh_holes(
        verts_grid, faces_grid, vert_colors=vcols_grid, max_loop_diam_m=2.5, max_loop_verts=32
    )
    assert hstats["loops_found"] == 2
    assert hstats["holes_filled"] == 1
    assert hstats["outer_loop_diam_m"] > 6.5
    assert len(ff) == len(faces_grid) + 4  # 4-edge loop -> centroid + 4 triangles
    assert cf is not None and cf.shape == (len(vf), 3)
    assert np.allclose(cf[-1], np.array([0.82, 0.55, 0.43], dtype=np.float32), atol=1e-4)

    # 3. Colored TSDF fusion recovers terracotta wall color & exports binary colored PLY + OBJ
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
        w2c = np.eye(4, dtype=np.float32)
        w2c[:3, :3] = R
        w2c[:3, 3] = -R @ cam_pos
        # Intersect rays with vertical wall y = 0, x in [-1.5, 1.5], z in [0.0, 2.0]
        rays_c = np.stack([(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones_like(us)], axis=-1)
        rays_w = rays_c @ R  # R^T @ ray_c
        t = (0.0 - cam_pos[1]) / np.where(np.abs(rays_w[..., 1]) > 1e-5, rays_w[..., 1], 1e-5)
        hit = cam_pos[None, None, :] + t[..., None] * rays_w
        valid = (t > 0.5) & (np.abs(hit[..., 0]) <= 1.5) & (hit[..., 2] >= 0.0) & (hit[..., 2] <= 2.0)
        depth = np.where(valid, t, 0.0).astype(np.float32)
        alpha = np.where(valid, 1.0, 0.0).astype(np.float32)
        rgb = np.zeros((H, W, 3), dtype=np.float32)
        rgb[valid] = np.array([0.82, 0.47, 0.35], dtype=np.float32)
        views.append({"z_med": depth, "alpha": alpha, "rgb": rgb, "K": K, "w2c": w2c})

    cv, cf_m, cc_m, cstats = extract_colored_mesh_from_tsdf_views(
        views,
        np.array([-1.7, -0.5, -0.1], dtype=np.float32),
        np.array([1.7, 0.5, 2.1], dtype=np.float32),
        preset="cohesive_wide_v2",
        voxel_size=0.08,
        trunc_voxels=5.0,
        fill_holes_max_diam_m=0.8,
    )
    assert len(cv) > 50 and len(cf_m) > 80
    assert cc_m is not None and cc_m.shape == (len(cv), 3)
    mean_rgb = cc_m.mean(axis=0)
    assert mean_rgb[0] > 0.70 and 0.35 < mean_rgb[1] < 0.60 and 0.25 < mean_rgb[2] < 0.48
    assert cstats["has_vertex_colors"] is True

    ply_out = tmp_path / "colored_wall.ply"
    obj_out = tmp_path / "colored_wall.obj"
    save_mesh_ply(cv, cf_m, ply_out, vert_colors=cc_m)
    save_mesh_obj(cv, cf_m, obj_out, vert_colors=cc_m)
    assert ply_out.exists() and ply_out.stat().st_size > 500
    assert b"property uchar red" in ply_out.read_bytes()[:400]
    first_v_line = [ln for ln in obj_out.read_text().splitlines() if ln.startswith("v ")][0]
    assert len(first_v_line.split()) == 7  # v x y z r g b

    # 4. Single-pass 2DGS RGB+depth rasterizer (C++17 or NumPy fallback) produces valid depth & terracotta RGB
    surf_pts = np.stack([
        np.repeat(np.linspace(-1.0, 1.0, 9), 9),
        np.zeros(81),
        np.tile(np.linspace(0.2, 1.8, 9), 9),
    ], axis=-1).astype(np.float32)
    # 2DGS normal is local +Z (column 2 of R); rotate local +Z to face -Y (toward camera at y=-4)
    # Rx(+90 deg): [w, x, y, z] = [cos(45), sin(45), 0, 0] -> R[:, 2] = [0, -1, 0]
    q_face = np.array([[np.sqrt(0.5), np.sqrt(0.5), 0.0, 0.0]], dtype=np.float32)
    sp_dict = {
        "means": surf_pts,
        "quats": np.tile(q_face, (len(surf_pts), 1)),
        "scales": np.log(np.tile(np.array([[0.22, 0.22, 0.01]], dtype=np.float32), (len(surf_pts), 1))),
        "opacities": np.full(len(surf_pts), 3.0, dtype=np.float32),  # sigmoid(3.0) = 0.953
        "sh0": np.tile(((np.array([[0.82, 0.48, 0.35]], dtype=np.float32) - 0.5) / 0.28209479177387814), (len(surf_pts), 1)),
    }
    rgb_r, z_med_r, _z_exp_r, alpha_r, _cos_r = render_2dgs_rgb_depth_cpu(
        sp_dict, views[1]["w2c"], views[1]["K"], W, H
    )
    valid_r = alpha_r > 0.5
    assert int(valid_r.sum()) > 200
    med_z = float(np.median(z_med_r[valid_r]))
    assert abs(med_z - 4.0) < 0.25
    med_r = float(np.median(rgb_r[valid_r, 0]))
    assert med_r > 0.72


def test_sparse_tsdf_cinema_cpp_and_4k_uv_baker(tmp_path):
    """Verify C++17 10 cm sparse block-hashed TSDF, bilateral normal denoiser, 4K UV baker & PBR synth."""
    import xatlas
    from PIL import Image
    from cli import build_parser
    from sparse_tsdf_cinema import (
        bake_4k_multiview_albedo,
        clean_architectural_shell,
        extract_sparse_tsdf_mesh,
        synthesize_4k_pbr_maps,
    )

    parser = build_parser()
    args = parser.parse_args([
        "cinema-mesh", "--ply", "a.ply", "--poses", "p.json", "--out-dir", "o",
        "--voxel-size", "0.10", "--atlas-size", "4096", "--complete-planar-facades", "--wing-max-len-m", "38.0",
    ])
    assert args.voxel_size == 0.10 and args.atlas_size == 4096 and args.complete_planar_facades is True and args.wing_max_len_m == 38.0
    args_aud = parser.parse_args(["stage2-audit", "--blend", "b.blend", "--allow-open-shell"])
    assert args_aud.allow_open_shell is True

    H, W = 96, 96
    K = np.array([[100.0, 0.0, 48.0], [0.0, 100.0, 48.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    yy, xx = np.meshgrid(np.arange(H), np.arange(W), indexing="ij")
    chk = (((xx // 8) + (yy // 8)) % 2).astype(np.float32)
    rgb = np.stack([0.84 - 0.45 * chk, 0.78 - 0.40 * chk, 0.70 - 0.35 * chk], axis=-1)
    views = []
    for cx in (-1.0, 0.0, 1.0):
        w2c = np.eye(4, dtype=np.float32)
        w2c[0, 3] = -cx
        views.append({
            "w2c": w2c,
            "K": K,
            "z_med": np.full((H, W), 5.0, dtype=np.float32),
            "alpha": np.ones((H, W), dtype=np.float32),
            "cos_view": np.ones((H, W), dtype=np.float32),
            "rgb": rgb,
        })

    v, f, ow, st = extract_sparse_tsdf_mesh(
        views, np.array([-3.0, -3.0, 3.0], np.float32), np.array([3.0, 3.0, 7.0], np.float32), voxel_size=0.10
    )
    assert len(f) > 150 and abs(float(np.median(v[:, 2])) - 5.0) < 0.08
    vc, fc, stc = clean_architectural_shell(v, f, ow, peel_rings=1, fill_holes_max_diam_m=0.0)
    assert len(fc) > 100 and stc["n_faces"] == len(fc)

    vm, idx, uvs = xatlas.parametrize(vc, fc.astype(np.uint32))
    alb_p = tmp_path / "albedo.png"
    bst = bake_4k_multiview_albedo(vc[vm], idx.astype(np.int32), uvs, views, alb_p, atlas_size=256)
    assert alb_p.is_file() and bst["rgb_hit_pct"] > 85.0

    # Verify RNM micro-normal + architectural roughness synthesis
    flat_nrm = tmp_path / "nrm_geom.png"
    flat_ao = tmp_path / "ao.png"
    Image.fromarray(np.full((256, 256, 3), [128, 128, 255], dtype=np.uint8)).save(flat_nrm)
    Image.fromarray(np.full((256, 256), 220, dtype=np.uint8), mode="L").save(flat_ao)
    pbr = synthesize_4k_pbr_maps(
        alb_p, flat_nrm, flat_ao,
        out_normal_png=tmp_path / "nrm_final.png",
        out_roughness_png=tmp_path / "rough_final.png",
    )
    assert Path(pbr["normal_png"]).is_file() and Path(pbr["roughness_png"]).is_file()
    assert 0.35 <= pbr["roughness_mean"] <= 0.90

    # Verify grazing-safe 1D Laplacian depth filter preserves oblique planar ramp while blocking cliff jumps
    oblique_z = 5.0 + 0.08 * (xx - W * 0.5)
    views_ob = [{**views[0], "z_med": oblique_z.astype(np.float32)}] * 3
    v_ob, f_ob, _ow_ob, _st_ob = extract_sparse_tsdf_mesh(
        views_ob, np.array([-3.0, -3.0, 1.0], np.float32), np.array([3.0, 3.0, 9.0], np.float32),
        voxel_size=0.12, depth_jump_thr=0.05,
    )
    assert len(f_ob) > 100

    # Verify planar facade wing completion handles non-planar / small synthetic splats gracefully without crashing
    from sparse_tsdf_cinema import synthesize_planar_facade_completion_views
    tiny_sp = {
        "means": np.zeros((200, 3), dtype=np.float32),
        "quats": np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32), (200, 1)),
        "scales": np.zeros((200, 3), dtype=np.float32),
        "opacities": np.full(200, 3.0, dtype=np.float32),
        "sh0": np.zeros((200, 3), dtype=np.float32),
    }
    v_out, comp_st = synthesize_planar_facade_completion_views(tiny_sp, tiny_sp["means"], views)
    assert len(v_out) == len(views) and comp_st["wings_completed"] == 0




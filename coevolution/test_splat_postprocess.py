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


def test_splat_train_recipes_and_guardrails(tmp_path: Path):
    """Verify Colab-autoresearched 2DGS training recipes, CLI export, and anti-pattern guardrails."""
    import json
    from cli import main as cli_main
    from splat_train_recipe import TRAIN_PRESETS, get_train_recipe

    # All built-in presets must pass validation with zero guardrail warnings
    for name in TRAIN_PRESETS:
        recipe = get_train_recipe(name)
        assert recipe.validate() == [], f"Preset {name} triggered unexpected warnings: {recipe.validate()}"

    # Verified Track #6 perceptual & SH0-compact champion (`metric_lidar_v3_perceptual`)
    v3 = get_train_recipe("metric_lidar_v3_perceptual")
    assert v3.max_sh_deg == 0 and v3.use_ms_ssim is True and v3.all_lr_tail is True
    assert v3.depth_w_early == 0.22 and v3.depth_w_late == 0.01 and v3.bila_gl == 8 and v3.op_decay_mul == 0.98
    assert v3.validate() == []

    # Verified Track #4 4-landmark champion (`metric_lidar_v2`, default)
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

    # Verify precision_cos_v1 preset and CLI --list
    stats_cos = extract_mesh_from_depth_npz(npz_path, preset="precision_cos_v1", voxel_size=0.15)
    assert stats_cos["n_faces"] > 50
    assert set(MESH_EXTRACT_PRESETS) >= {"cohesive_wide_v1", "balanced_clean_v1", "precision_cos_v1", "baseline_tsdf"}
    assert cli_main(["splat-mesh", "--list"]) == 0

    # Verify small-component floater filter drops a tiny isolated triangle island
    v_big = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [9, 9, 9], [9.1, 9, 9], [9, 9.1, 9]], dtype=np.float32)
    f_big = np.array([[0, 1, 2], [1, 3, 2]] * 25 + [[4, 5, 6]], dtype=np.int32)
    v_f, f_f, n_c, m_f = filter_small_components(v_big, f_big, min_rel_frac=0.10, min_faces_floor=5)
    assert n_c == 1 and m_f == 1.0 and len(f_f) == 50 and len(v_f) == 4

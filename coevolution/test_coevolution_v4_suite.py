"""Comprehensive v4 verification & property-based test suite ($0, pure CPU).

Covers:
  - Wave 1: Portability (zero hardcoded user paths / forbidden identities),
            `paths.py` / `paths.mjs` env overrides, dynamic `rock_harness.mjs`,
            multi-domain SAM 3 prompt registry, `WorldMemory` clearance checks.
  - Wave 2: InstanceRecon same-view over-segmentation merge, `min_solid_hits`,
            non-coarsening tiled fine TSDF, sub-voxel Marching Cubes isosurfaces,
            NBV camera planner, universal watertight `manifold3d` sculpting.
  - Wave 3: Multi-stage homography/rotation paint registration (< 1.0 px),
            `xatlas` conformal UV unwrapping, float32 sparse Screened-Poisson
            seam blending (>= 50% reduction vs 8-bit Jacobi), CoACD concave
            MuJoCo physics audit (100% defect catch rate).
  - Wave 4: Unified `ClosedLoopController` accept/rollback + plateau stopping,
            `run_offline_dag` end-to-end `certificate.json`, and 5-domain
            synthetic ground-truth scene builders.
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import trimesh
from hypothesis import given, settings
from hypothesis import strategies as st

COEVO_DIR = Path(__file__).resolve().parent
REPO_ROOT = COEVO_DIR.parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))


# ===========================================================================
# Wave 1: Portability, Paths, Identity Safety & Multi-Domain Prompts
# ===========================================================================

def test_zero_hardcoded_user_paths_or_forbidden_tokens():
    """No tracked code, doc, or config file may contain hardcoded macOS user paths or personal identifiers."""
    forbidden = (
        "/" + "Users/",
        "sam" + "uel" + "zel" + "ler",
        "zel" + "ler",
        "sam0010" + "1011",
    )
    skip_dirs = {
        ".git",
        "node_modules",
        ".venv",
        ".venv-mapanything",
        "dist",
        "__pycache__",
        ".pytest_cache",
        ".hypothesis",
    }
    offenders: list[str] = []
    for p in REPO_ROOT.rglob("*"):
        if any(part in skip_dirs for part in p.parts):
            continue
        if not p.is_file():
            continue
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".glb", ".bin", ".npz", ".pt"}:
            continue
        text = p.read_text(errors="ignore")
        low = text.lower()
        for tok in forbidden:
            if tok.lower() in low:
                offenders.append(f"{p.relative_to(REPO_ROOT)} contains {tok!r}")
    assert offenders == [], f"Found hardcoded user paths / forbidden tokens: {offenders[:10]}"


def test_paths_py_env_overrides(monkeypatch, tmp_path):
    import paths

    fake_pgm = tmp_path / "custom_pgm"
    fake_sam3 = tmp_path / "custom_sam3.pt"
    fake_lr = tmp_path / "custom_loverocks"
    monkeypatch.setenv("PGM_BIN", str(fake_pgm))
    monkeypatch.setenv("SAM3_CKPT", str(fake_sam3))
    monkeypatch.setenv("LOVEROCKS_DIR", str(fake_lr))

    assert paths.resolve_pgm_bin() == fake_pgm
    assert paths.resolve_sam3_ckpt() == fake_sam3
    assert paths.resolve_loverocks_dir() == fake_lr


def test_paths_mjs_env_overrides(tmp_path):
    env = dict(os.environ)
    env["PGM_BIN"] = str(tmp_path / "pgm_node")
    env["LOVEROCKS_DIR"] = str(tmp_path / "lr_node")
    proc = subprocess.run(
        [
            "node",
            "-e",
            "import { resolvePgmBin, resolveLoveRocksDir } from './coevolution/paths.mjs';"
            "console.log(JSON.stringify({pgm: resolvePgmBin(), lr: resolveLoveRocksDir()}));",
        ],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout.strip())
    assert out["pgm"] == str(tmp_path / "pgm_node")
    assert out["lr"] == str(tmp_path / "lr_node")


def test_rock_harness_catalog_runs_without_loverocks():
    env = dict(os.environ)
    env["LOVEROCKS_DIR"] = "/nonexistent/love-rocks-missing"
    proc = subprocess.run(
        ["node", "coevolution/rock_harness.mjs", "catalog"],
        cwd=str(REPO_ROOT),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"rock_harness catalog failed: {proc.stderr}"


@pytest.mark.parametrize(
    "domain",
    ["architecture", "mechanical", "concave_interior", "organic_rock", "vehicle", "generic"],
)
def test_sam3_domain_prompts_all_valid(domain: str):
    import sam3_masks

    ns, st_prompts = sam3_masks.resolve_domain_prompts(domain)
    assert len(ns) >= 4
    assert len(st_prompts) >= 1
    parsed = sam3_masks.parse_prompts(None, include_structural=True, domain=domain)
    assert set(ns).issubset(set(parsed))
    assert set(st_prompts).issubset(set(parsed))


def test_sam3_custom_prompts_dedup():
    import sam3_masks

    out = sam3_masks.parse_prompts("chimney, dormer, chimney, arch", include_structural=False)
    assert out == ["chimney", "dormer", "arch"]


def test_discover_proposals_camera_position_compat():
    """discover_proposals.py must read `position` (standard views.json) as well as fallback `cameraPosition`."""
    src = (COEVO_DIR / "discover_proposals.py").read_text()
    assert 'views[best_vi].get("position", views[best_vi].get("cameraPosition"' in src


# ===========================================================================
# Wave 2: InstanceRecon Precision, NBV Planner & Universal Manifold Sculpting
# ===========================================================================

def test_tsdf_isosurface_recovers_sphere_subvoxel():
    from instancerecon_volumes import extract_tsdf_isosurface_mesh

    r = 0.72
    xs = np.linspace(-1.2, 1.2, 49, dtype=np.float32)
    ys = np.linspace(-1.2, 1.2, 49, dtype=np.float32)
    zs = np.linspace(-1.2, 1.2, 49, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, ys, zs, indexing="ij")
    sdf = (np.sqrt(X * X + Y * Y + Z * Z) - r).astype(np.float32)
    w = np.ones_like(sdf, dtype=np.float32)

    iso = extract_tsdf_isosurface_mesh(sdf, w, xs, ys, zs, min_weight=0.25, iso_level=0.0, taubin_iters=0)
    assert iso["numVertices"] > 100
    assert iso["numFaces"] > 100
    radii = np.linalg.norm(iso["vertices_zup"], axis=1)
    mean_err_m = float(np.mean(np.abs(radii - r)))
    assert mean_err_m < 0.015, f"Expected sub-voxel accuracy < 1.5 cm, got {mean_err_m*100:.2f} cm"


def test_tsdf_isosurface_handles_empty_volume():
    from instancerecon_volumes import extract_tsdf_isosurface_mesh

    xs = np.linspace(0.0, 1.0, 12, dtype=np.float32)
    sdf = np.ones((12, 12, 12), dtype=np.float32)
    w = np.ones_like(sdf)
    iso = extract_tsdf_isosurface_mesh(sdf, w, xs, xs, xs)
    assert iso["numVertices"] == 0
    assert iso["numFaces"] == 0
    assert iso["mesh"] is None


@given(r=st.floats(min_value=0.35, max_value=0.95, allow_nan=False, allow_infinity=False))
@settings(max_examples=12, deadline=None)
def test_property_isosurface_sphere_radius(r: float):
    from instancerecon_volumes import extract_tsdf_isosurface_mesh

    xs = np.linspace(-1.3, 1.3, 33, dtype=np.float32)
    vox = float(xs[1] - xs[0])
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    sdf = (np.sqrt(X * X + Y * Y + Z * Z) - r).astype(np.float32)
    iso = extract_tsdf_isosurface_mesh(sdf, np.ones_like(sdf), xs, xs, xs, taubin_iters=0)
    assert iso["numVertices"] > 20
    mean_r = float(np.mean(np.linalg.norm(iso["vertices_zup"], axis=1)))
    assert abs(mean_r - r) < 0.5 * vox


def test_fine_tsdf_non_coarsening_chunk_subdivision():
    """Oversized AABB with allow_coarsen=False must subdivide instead of silently inflating voxel size."""
    from instancerecon_volumes import _refine_single_aabb_tsdf

    # Empty tile_ctx is sufficient to exercise chunking geometry without coarsening
    lo = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    hi = np.array([4.0, 0.4, 0.4], dtype=np.float32)  # 80 voxels at 0.05m -> exceeds max_dim=48
    res = _refine_single_aabb_tsdf(
        tile_ctx=[],
        color=0,
        bbox_min_zup=lo,
        bbox_max_zup=hi,
        fine_voxel_size=0.05,
        tile_voxels=16,
        trunc_voxels=3.0,
        geo_margin_m=0.04,
        sky_carve_weight=1.0,
        other_carve_weight=1.0,
        blockout_carve_weight=1.0,
        min_tsdf_weight=0.25,
        iso_level=0.08,
        max_dim=48,
        allow_coarsen=False,
    )
    assert res["resolutionDegraded"] is False
    assert abs(res["voxelSizeM"] - 0.05) < 1e-4
    assert res["chunksEvaluated"] >= 2


def test_fine_tsdf_allow_coarsen_flag():
    from instancerecon_volumes import _refine_single_aabb_tsdf

    lo = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    hi = np.array([4.0, 0.4, 0.4], dtype=np.float32)
    res = _refine_single_aabb_tsdf(
        tile_ctx=[],
        color=0,
        bbox_min_zup=lo,
        bbox_max_zup=hi,
        fine_voxel_size=0.05,
        tile_voxels=16,
        trunc_voxels=3.0,
        geo_margin_m=0.04,
        sky_carve_weight=1.0,
        other_carve_weight=1.0,
        blockout_carve_weight=1.0,
        min_tsdf_weight=0.25,
        iso_level=0.08,
        max_dim=48,
        allow_coarsen=True,
    )
    assert res["resolutionDegraded"] is True
    assert res["voxelSizeM"] > 0.05


def test_same_view_oversegmentation_merge_unions_masks():
    """Two overlapping same-view SAM3 fragments with the same label should merge and union masks."""
    from bench_multidomain_gt import _backproject_depth_to_world_yup, _camera_matrices_from_yup, _yup_grid_to_zup
    from instancerecon_volumes import ViewInput, extract_multiview_instances

    res = 48
    K, c2w_cv, w2c_cv = _camera_matrices_from_yup(np.array([0.0, 1.0, 5.0]), np.array([0.0, 1.0, 0.0]), 48.0, res)
    depth = np.full((res, res), 5.0, dtype=np.float32)
    conf = np.ones((res, res), dtype=np.float32)
    fg = np.ones((res, res), dtype=bool)
    geo_mask = np.zeros((res, res), dtype=bool)
    geo_depth = np.zeros((res, res), dtype=np.float32)
    pts_yup = _backproject_depth_to_world_yup(depth, fg, K, c2w_cv)
    pts_zup = _yup_grid_to_zup(pts_yup)
    v = ViewInput(
        view_id="v0",
        G=res,
        K=K,
        w2c_cv=w2c_cv,
        c2w_cv=c2w_cv,
        geo_pos_yup=np.zeros_like(pts_yup),
        geo_depth=geo_depth,
        geo_nrm_yup=np.zeros_like(pts_yup),
        geo_mask=geo_mask,
        fg_mask=fg,
        depth=depth,
        pts_zup=pts_zup,
        conf=conf,
    )

    m1 = np.zeros((res, res), dtype=bool)
    m1[12:30, 14:28] = True
    m2 = np.zeros((res, res), dtype=bool)
    m2[14:32, 16:30] = True

    ext = {
        "v0": [
            {"mask": m1, "label": "chimney", "score": 0.9, "is_structural": False},
            {"mask": m2, "label": "chimney", "score": 0.9, "is_structural": False},
        ]
    }
    grouped, stats = extract_multiview_instances([v], external_masks=ext, aabb_merge_iou=0.35)
    assert stats["numSameViewMerges"] >= 1
    assert len(grouped) == 1
    merged_mask = grouped[0].masks_by_view[0]
    assert np.array_equal(merged_mask, m1 | m2)


@given(
    x=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    y=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
    z=st.floats(min_value=-100.0, max_value=100.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=30)
def test_property_zup_yup_roundtrip(x: float, y: float, z: float):
    from nbv_planner import yup_to_zup, zup_to_yup

    v = np.array([x, y, z], dtype=np.float64)
    assert np.allclose(yup_to_zup(zup_to_yup(v)), v, atol=1e-12)
    assert np.allclose(zup_to_yup(yup_to_zup(v)), v, atol=1e-12)


@given(
    d1=st.floats(min_value=2.0, max_value=12.0, allow_nan=False, allow_infinity=False),
    d2=st.floats(min_value=13.0, max_value=40.0, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=20)
def test_property_nbv_noise_floor_monotonic(d1: float, d2: float):
    from nbv_planner import estimate_noise_floor_mm

    assert estimate_noise_floor_mm(d1) < estimate_noise_floor_mm(d2)


def test_nbv_planner_avoids_bbox_and_world_memory_occupied():
    from nbv_planner import plan_next_best_views, yup_to_zup

    class DummyWorldMem:
        def query_point(self, pt):
            # Block the entire +X half-space near the asset
            return "OCCUPIED" if pt[0] > 2.0 else "FREE"

    bmin = np.array([-1.5, -1.5, 0.0])
    bmax = np.array([1.5, 1.5, 3.0])
    existing = [{"id": "c1", "position": [0.0, 2.5, 8.0], "target": [0.0, 1.5, 0.0]}]
    cands = plan_next_best_views(
        existing_views=existing,
        asset_bbox_min_zup=bmin,
        asset_bbox_max_zup=bmax,
        world_memory=DummyWorldMem(),
        num_views=4,
    )
    assert len(cands) == 4
    for c in cands:
        pz = yup_to_zup(c.position_yup)
        assert pz[0] <= 2.0, f"NBV camera placed in OCCUPIED region: {pz}"
        assert pz[2] >= 0.35
        inside_pad = np.all((pz >= bmin - 0.59) & (pz <= bmax + 0.59))
        assert not inside_pad


def test_nbv_planner_targets_low_view_proposals():
    from nbv_planner import plan_next_best_views

    bmin = np.array([-2.0, -2.0, 0.0])
    bmax = np.array([2.0, 2.0, 3.0])
    props = [
        {"id": "P01", "semantic_label": "porch", "bbox_min_zup": [2.0, -0.5, 0.0], "bbox_max_zup": [2.8, 0.5, 2.0], "views_seen": ["v1"]},
        {"id": "P02", "semantic_label": "spire", "bbox_min_zup": [-0.5, -0.5, 3.0], "bbox_max_zup": [0.5, 0.5, 4.5], "views_seen": ["v1"]},
    ]
    cands = plan_next_best_views(
        existing_views=[],
        asset_bbox_min_zup=bmin,
        asset_bbox_max_zup=bmax,
        proposals=props,
        num_views=3,
    )
    assert len(cands) == 3
    targeted = {c.target_proposal_id for c in cands if c.target_proposal_id}
    assert "P01" in targeted or "P02" in targeted
    for c in cands:
        d = c.to_view_dict()
        assert {"id", "position", "target", "fov", "standoffM", "expectedNoiseFloorMm"}.issubset(d.keys())


@pytest.mark.parametrize("shape", ["box", "cylinder", "cone", "sphere", "gable", "arch"])
def test_sculpt_backend_all_primitives_watertight(shape: str):
    from sculpt_backend import make_primitive_mesh

    m = make_primitive_mesh({"shape": shape, "center": [0.5, -0.2, 1.0]})
    assert len(m.faces) >= 8
    assert m.is_watertight
    assert m.volume > 0.0


def test_sculpt_backend_union_and_carve_watertight():
    from sculpt_backend import UniversalManifoldSculptor

    base = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    sculptor = UniversalManifoldSculptor()
    added, rep1 = sculptor.apply_operations(base, [
        {"op": "union", "shape": "box", "center": [1.0, 0.0, 0.0], "extents": [1.0, 1.0, 1.0]},
    ])
    assert rep1.is_watertight
    assert rep1.output_volume > rep1.input_volume + 0.4

    carved, rep2 = sculptor.apply_operations(added, [
        {"op": "carve", "shape": "box", "center": [0.0, 0.0, 0.0], "extents": [1.0, 2.5, 1.0]},
    ])
    assert rep2.is_watertight
    assert rep2.output_volume < rep1.output_volume - 1.5
    assert carved.is_watertight


def test_sculpt_backend_graft_tsdf_isosurface(tmp_path):
    from instancerecon_volumes import extract_tsdf_isosurface_mesh
    from sculpt_backend import UniversalManifoldSculptor, export_sculpted_glb

    xs = np.linspace(-0.8, 0.8, 25, dtype=np.float32)
    X, Y, Z = np.meshgrid(xs, xs, xs, indexing="ij")
    sdf = (np.sqrt(X * X + Y * Y + Z * Z) - 0.5).astype(np.float32)
    iso = extract_tsdf_isosurface_mesh(sdf, np.ones_like(sdf), xs, xs, xs)
    iso_mesh = iso["mesh"]
    assert iso_mesh is not None
    iso_mesh.apply_translation([1.0, 0.0, 0.0])

    base = trimesh.creation.box(extents=[2.0, 2.0, 2.0])
    sculptor = UniversalManifoldSculptor()
    out, rep = sculptor.graft_proposals_from_tsdf(base, [iso_mesh])
    assert rep.operations_applied == 1
    assert rep.is_watertight
    assert rep.output_volume > rep.input_volume
    glb_p = export_sculpted_glb(out, tmp_path / "grafted.glb", rep.to_dict())
    assert glb_p.is_file()
    assert glb_p.with_suffix(".sculpt.json").is_file()


@given(
    dx=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    dy=st.floats(min_value=-0.4, max_value=0.4, allow_nan=False, allow_infinity=False),
    sx=st.floats(min_value=0.4, max_value=1.2, allow_nan=False, allow_infinity=False),
)
@settings(max_examples=12, deadline=None)
def test_property_manifold_union_volume_bounds(dx: float, dy: float, sx: float):
    from sculpt_backend import UniversalManifoldSculptor

    a = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    b_vol = sx * 0.8 * 0.8
    sculptor = UniversalManifoldSculptor()
    out, rep = sculptor.apply_operations(a, [
        {"op": "union", "shape": "box", "center": [dx, dy, 0.0], "extents": [sx, 0.8, 0.8]},
    ])
    assert rep.is_watertight
    assert out.volume >= max(1.0, b_vol) - 1e-3
    assert out.volume <= 1.0 + b_vol + 1e-3


# ===========================================================================
# Wave 3: Homography Registration, xatlas + Float32 Poisson, CoACD Physics
# ===========================================================================

def test_paint_registration_homography_subpixel():
    from bench_multidomain_gt import evaluate_registration_suite

    res = evaluate_registration_suite()
    assert res["accepted"] is True
    assert res["meanReprojErrPx"] < 1.0, f"Homography reprojection error too high: {res}"


def test_paint_registration_warp_helper_shapes():
    from paint_registration import warp_image_homography

    img = np.zeros((64, 80, 3), dtype=np.uint8)
    mask = np.ones((64, 80), dtype=bool)
    H = np.eye(3, dtype=np.float64)
    w_img = warp_image_homography(img, H)
    w_mask = warp_image_homography(mask, H)
    assert w_img.shape == img.shape
    assert w_mask.shape == mask.shape


def test_bake_xatlas_and_float32_poisson_seam_reduction():
    from bench_multidomain_gt import evaluate_baking_suite

    res = evaluate_baking_suite()
    assert res["xatlasVerts"] > 0
    assert res["seamReductionVsJacobiPct"] >= 50.0, f"Expected >=50% seam reduction, got {res}"
    assert res["pass"] is True


def test_bake_xatlas_uv_bounds_finite():
    from bake_v2_mrf_poisson import unwrap_mesh_xatlas

    m = trimesh.creation.box(extents=[2.0, 1.5, 3.0])
    out = unwrap_mesh_xatlas(np.asarray(m.vertices, dtype=np.float32), np.asarray(m.faces, dtype=np.int32))
    uvs = np.asarray(out["uvs"], dtype=np.float32)
    assert uvs.ndim == 2 and uvs.shape[1] == 2
    assert np.all(np.isfinite(uvs))
    assert float(uvs.min()) >= -1e-4 and float(uvs.max()) <= 1.0 + 1e-4


def test_mujoco_coacd_concave_interior_and_cantilever_catch():
    from bench_multidomain_gt import evaluate_physics_suite

    res = evaluate_physics_suite()
    assert res["seatedPassed"] is True, f"False positive on seated crate: {res}"
    assert res["floatingDefectCaught"] is True, f"Missed floating defect inside concave alcove: {res}"
    assert res["cantileverDefectCaught"] is True, f"Missed wall-grazing cantilever defect: {res}"
    assert res["defectCatchRatePct"] == 100.0


# ===========================================================================
# Wave 4: WorldMemory, Closed-Loop Controller, Unified DAG & 5-Domain GT
# ===========================================================================

def test_world_memory_clearance_enforcement(tmp_path):
    from world_memory import WorldMemory

    wm_data = {
        "morton_grid": {"cell_m": 0.25},
        "reserved_volumes": [
            {"id": "road:main", "lo": [-2.0, 4.0, 0.0], "hi": [2.0, 6.0, 3.0]},
        ],
        "bricks": [
            {"id": "chapel", "world_pos_zup": [0.0, 0.0, 0.0], "footprint_wlh": [3.0, 3.0, 3.0], "yaw_deg": 0.0},
            {"id": "barn", "world_pos_zup": [5.5, 0.0, 0.0], "footprint_wlh": [3.0, 3.0, 3.0], "yaw_deg": 0.0},
        ],
    }
    p = tmp_path / "world_memory.json"
    p.write_text(json.dumps(wm_data))
    wm = WorldMemory.load(p)

    # Self footprint must pass
    ok = wm.check_aabb((-1.5, -1.5, 0.0), (1.5, 1.5, 3.0), element_id="chapel")
    assert ok["passed"] is True

    # Overlap with RESERVED_CLEAR road must fail
    bad_road = wm.check_aabb((-0.5, 3.5, 0.0), (0.5, 4.8, 2.0), element_id="chapel")
    assert bad_road["passed"] is False
    assert "road:main" in bad_road["reserved_clear_violations"]

    # Overlap with other building must fail
    bad_barn = wm.check_aabb((3.8, -0.5, 0.0), (4.8, 0.5, 2.0), element_id="chapel")
    assert bad_barn["passed"] is False
    assert "building:barn" in bad_barn["occupied_collisions"]


def test_closed_loop_controller_accept_rollback_and_plateau():
    from pipeline import ClosedLoopController, GateThresholds, RoundMetrics

    ctrl = ClosedLoopController(GateThresholds(min_improvement_delta=0.05, plateau_patience=2))

    # Round 1: Clean baseline -> ACCEPT
    d1 = ctrl.evaluate_candidate(RoundMetrics(round_idx=1, quality_score=0.70), artifact="gen1")
    assert d1["action"] == "ACCEPT"
    assert ctrl.best_artifact == "gen1"

    # Round 2: Physics failure -> ROLLBACK (best stays gen1)
    d2 = ctrl.evaluate_candidate(RoundMetrics(round_idx=2, quality_score=0.95, mujoco_failed_parts=1), artifact="gen2")
    assert d2["action"] == "ROLLBACK"
    assert ctrl.best_artifact == "gen1"

    # Round 3: Clean strictly better -> ACCEPT (resets plateau counter)
    d3 = ctrl.evaluate_candidate(RoundMetrics(round_idx=3, quality_score=0.82), artifact="gen3")
    assert d3["action"] == "ACCEPT"
    assert ctrl.best_artifact == "gen3"
    assert ctrl.stagnant_rounds == 0

    # Round 4: Debiased pairwise visual regression -> ROLLBACK
    d4 = ctrl.evaluate_candidate(
        RoundMetrics(round_idx=4, quality_score=0.90),
        artifact="gen4",
        pairwise_fn=lambda _prev, _cand: {"winner": "previous", "confidence": 0.92},
    )
    assert d4["action"] == "ROLLBACK"
    assert ctrl.best_artifact == "gen3"

    # Round 5: Stagnant delta < 0.05 -> ROLLBACK + plateau reached!
    d5 = ctrl.evaluate_candidate(RoundMetrics(round_idx=5, quality_score=0.83), artifact="gen5")
    assert d5["action"] == "ROLLBACK"
    assert d5["stoppedEarly"] is True
    assert ctrl.best_artifact == "gen3"


@given(
    a=st.integers(min_value=0, max_value=1000),
    b=st.text(min_size=1, max_size=20),
)
@settings(max_examples=20)
def test_property_stage_cache_key_order_invariant(a: int, b: str):
    from pipeline import compute_stage_cache_key

    k1 = compute_stage_cache_key({"a": a, "b": b})
    k2 = compute_stage_cache_key({"b": b, "a": a})
    assert k1 == k2
    assert len(k1) == 16


def test_run_offline_dag_emits_certificate(tmp_path):
    from pipeline import run_offline_dag

    base_glb = tmp_path / "base.glb"
    trimesh.creation.box(extents=[2.0, 2.0, 2.0]).export(str(base_glb))
    out_dir = tmp_path / "out"
    cert = run_offline_dag(
        base_mesh_path=base_glb,
        out_dir=out_dir,
        sculpt_operations=[{"op": "union", "shape": "box", "center": [1.0, 0.0, 0.0], "extents": [0.8, 0.8, 1.2]}],
        run_nbv=True,
        nbv_count=4,
        domain="architecture",
    )
    assert cert["passed"] is True
    assert cert["costUsd"] == 0.0
    assert cert["nbvCount"] == 4
    assert cert["sculpt"]["isWatertight"] is True
    assert (out_dir / "certificate.json").is_file()
    assert (out_dir / "nbv_plan.json").is_file()
    assert (out_dir / "sculpted.glb").is_file()


@pytest.mark.parametrize(
    "domain",
    ["architecture", "mechanical", "concave_interior", "organic_rock", "vehicle"],
)
def test_multidomain_gt_scene_builders_watertight(domain: str):
    from bench_multidomain_gt import build_domain_scene

    scene = build_domain_scene(domain)
    assert scene["blockout"].is_watertight
    assert scene["gt_mesh"].is_watertight
    assert scene["sculpt_report"]["isWatertight"] is True
    assert len(scene["feature_meshes"]) >= 2


def test_sculpt_backend_displace_region():
    from sculpt_backend import UniversalManifoldSculptor

    sphere = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    sculptor = UniversalManifoldSculptor()
    out, rep = sculptor.apply_operations(sphere, [
        {"op": "displace_region", "center": [1.0, 0.0, 0.0], "radius": 0.6, "amplitude": 0.15},
    ])
    assert rep.operations_applied == 1
    assert out.bounds[1][0] > sphere.bounds[1][0] + 0.05


def test_sculpt_backend_unknown_op_records_skip():
    from sculpt_backend import UniversalManifoldSculptor

    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    sculptor = UniversalManifoldSculptor()
    _out, rep = sculptor.apply_operations(box, [{"op": "bogus_op"}])
    assert rep.operations_skipped == 1
    assert rep.operations_applied == 0


def test_nbv_planner_low_coverage_frontier_points():
    from nbv_planner import plan_next_best_views

    bmin = np.array([-2.0, -2.0, 0.0])
    bmax = np.array([2.0, 2.0, 3.0])
    rng = np.random.default_rng(11)
    # Cluster frontier points on the -Y back side
    frontier = rng.uniform([-1.5, -2.2, 0.5], [1.5, -1.8, 2.5], size=(40, 3))
    cands = plan_next_best_views(
        existing_views=[{"id": "front", "position": [0.0, 2.0, -8.0], "target": [0.0, 1.5, 0.0]}],
        asset_bbox_min_zup=bmin,
        asset_bbox_max_zup=bmax,
        low_coverage_points_zup=frontier,
        num_views=4,
    )
    assert len(cands) == 4
    assert any("frontier" in c.reason for c in cands)


def test_nbv_planner_enforces_angular_separation():
    from nbv_planner import _angular_separation_deg, plan_next_best_views, yup_to_zup

    bmin = np.array([-1.5, -1.5, 0.0])
    bmax = np.array([1.5, 1.5, 2.5])
    center = 0.5 * (bmin + bmax)
    cands = plan_next_best_views(
        existing_views=[],
        asset_bbox_min_zup=bmin,
        asset_bbox_max_zup=bmax,
        num_views=4,
        min_angular_sep_deg=35.0,
    )
    assert len(cands) == 4
    dirs = [yup_to_zup(c.position_yup) - center for c in cands]
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            assert _angular_separation_deg(dirs[i], dirs[j]) >= 34.9


def test_pipeline_dict_world_memory_clearance():
    from pipeline import check_world_memory_clearance

    box = trimesh.creation.box(extents=[1.0, 1.0, 1.0])
    wm = {
        "reserved_clear": [{"id": "path", "bbox_min": [0.2, -0.5, -0.5], "bbox_max": [2.0, 0.5, 0.5]}],
        "occupied": [{"id": "self", "bbox_min": [-0.5, -0.5, -0.5], "bbox_max": [0.5, 0.5, 0.5]}],
    }
    res = check_world_memory_clearance(box, wm, element_id="self")
    assert res["checked"] is True
    assert res["violations"] == 1
    assert res["details"][0]["type"] == "RESERVED_CLEAR"


def test_closed_loop_controller_clearance_and_separability_gates():
    from pipeline import ClosedLoopController, RoundMetrics

    ctrl = ClosedLoopController()
    bad_sep = ctrl.evaluate_candidate(RoundMetrics(round_idx=1, quality_score=0.9, separability=0.80))
    assert bad_sep["action"] == "ROLLBACK"
    bad_clr = ctrl.evaluate_candidate(RoundMetrics(round_idx=2, quality_score=0.9, clearance_violations=2))
    assert bad_clr["action"] == "ROLLBACK"
    bad_conc = ctrl.evaluate_candidate(RoundMetrics(round_idx=3, quality_score=0.9, false_concavities=1))
    assert bad_conc["action"] == "ROLLBACK"


def test_cli_doctor_reports_new_packages():
    proc = subprocess.run(
        [sys.executable, str(COEVO_DIR / "cli.py"), "doctor"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    info = json.loads(proc.stdout)
    pkgs = info["packages"]
    for k in ("numpy", "scipy", "cv2", "trimesh", "skimage", "xatlas", "manifold3d", "coacd", "mujoco", "hypothesis"):
        assert pkgs.get(k) is True, f"Expected {k} to be available in doctor output"


def test_cli_pipeline_command_smoke(tmp_path):
    base_glb = tmp_path / "cube.glb"
    trimesh.creation.box(extents=[2.0, 2.0, 2.0]).export(str(base_glb))
    out_dir = tmp_path / "cli_dag_out"
    proc = subprocess.run(
        [
            sys.executable,
            str(COEVO_DIR / "cli.py"),
            "pipeline",
            "--glb",
            str(base_glb),
            "--out-dir",
            str(out_dir),
            "--domain",
            "mechanical",
        ],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    cert = json.loads(proc.stdout)
    assert cert["passed"] is True
    assert cert["domain"] == "mechanical"
    assert (out_dir / "certificate.json").is_file()


def test_compute_chamfer_and_f1_exact_zero_on_identical_clouds():
    from bench_multidomain_gt import compute_chamfer_and_f1

    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    res = compute_chamfer_and_f1(pts, pts, threshold_m=0.05)
    assert res["chamferCm"] == 0.0
    assert res["f1"] == 1.0


def test_compute_chamfer_and_f1_shifted_cloud():
    from bench_multidomain_gt import compute_chamfer_and_f1

    pts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    shifted = pts + np.array([0.02, 0.0, 0.0])  # exactly 2.0 cm shift
    res = compute_chamfer_and_f1(shifted, pts, threshold_m=0.05)
    assert abs(res["chamferCm"] - 2.0) < 1e-3
    assert res["f1"] == 1.0


def test_instancerecon_min_solid_hits_filters_single_view_noise():
    """With min_solid_hits=2, a single-view depth spike visible from 2 views is rejected."""
    from instancerecon_volumes import (
        ColoringResult,
        Instance3D,
        ViewInput,
        fuse_colored_tsdf,
    )
    from bench_multidomain_gt import _backproject_depth_to_world_yup, _camera_matrices_from_yup, _yup_grid_to_zup

    res = 32
    K1, c2w1, w2c1 = _camera_matrices_from_yup(np.array([0.0, 1.0, 5.0]), np.array([0.0, 1.0, 0.0]), 45.0, res)
    K2, c2w2, w2c2 = _camera_matrices_from_yup(np.array([1.2, 1.0, 5.0]), np.array([0.0, 1.0, 0.0]), 45.0, res)

    # View 1 sees a bogus protruding mask at depth 3.5; View 2 sees sky (no mask) at the same 3D space
    m1 = np.zeros((res, res), dtype=bool)
    m1[12:20, 12:20] = True
    d1 = np.where(m1, 3.5, 0.0).astype(np.float32)
    c1 = np.where(m1, 0.9, 0.0).astype(np.float32)
    g_empty = np.zeros((res, res), dtype=bool)
    gd_empty = np.zeros((res, res), dtype=np.float32)
    z3 = np.zeros((res, res, 3), dtype=np.float32)

    pts1_zup = _yup_grid_to_zup(_backproject_depth_to_world_yup(d1, m1, K1, c2w1))
    v1 = ViewInput(view_id="v1", G=res, K=K1, w2c_cv=w2c1, c2w_cv=c2w1, geo_pos_yup=z3, geo_depth=gd_empty, geo_nrm_yup=z3, geo_mask=g_empty, fg_mask=m1, depth=d1, pts_zup=pts1_zup, conf=c1)
    v2 = ViewInput(view_id="v2", G=res, K=K2, w2c_cv=w2c2, c2w_cv=c2w2, geo_pos_yup=z3, geo_depth=gd_empty, geo_nrm_yup=z3, geo_mask=g_empty, fg_mask=g_empty, depth=gd_empty, pts_zup=z3, conf=gd_empty)

    inst = Instance3D(
        instance_id=1,
        kind="overhang",
        member_ids=[0],
        masks_by_view={0: m1},
        core_masks_by_view={0: m1},
        views_seen=["v1"],
        points_zup=np.array([[0.0, -1.5, 1.0]], dtype=np.float32),
        bbox_min_zup=np.array([-0.4, -2.0, 0.6], dtype=np.float32),
        bbox_max_zup=np.array([0.4, -1.0, 1.4], dtype=np.float32),
        center_zup=np.array([0.0, -1.5, 1.0], dtype=np.float32),
        mean_conf=0.9,
        match_scores=[],
    )
    coloring = ColoringResult(
        n_colors=4,
        colors={1: 0},
        edges=[],
        total_edge_weight=0,
        conflict_weight=0,
        separability=1.0,
        solver_used="exact",
        status="optimal",
        solve_ms=0.1,
    )
    zmin = np.array([-0.8, -2.5, 0.2], dtype=np.float32)
    zmax = np.array([0.8, -0.5, 1.8], dtype=np.float32)

    f1 = fuse_colored_tsdf([v1, v2], [inst], coloring, grid_n=24, zmin=zmin, zmax=zmax, min_solid_hits=1, sky_carve_weight=0.0)
    f2 = fuse_colored_tsdf([v1, v2], [inst], coloring, grid_n=24, zmin=zmin, zmax=zmax, min_solid_hits=2, sky_carve_weight=0.0)
    assert int(f2.overhang_mask_by_color[0].sum()) <= int(f1.overhang_mask_by_color[0].sum())
    assert int(f2.overhang_mask_by_color[0].sum()) == 0


def test_decompose_mesh_coacd_welds_unwelded_multi_solid_glb():
    """Unwelded multi-box GLB shells (split per-face vertices) must weld & split cleanly without slab inflation."""
    from mujoco_support_audit import audit_scene_stability, decompose_mesh_coacd

    floor = trimesh.creation.box(extents=[10.0, 10.0, 0.2])
    floor.apply_translation([0.0, 0.0, -0.1])  # top face at exact z = 0.0
    w_n = trimesh.creation.box(extents=[10.0, 0.6, 4.0]); w_n.apply_translation([0.0, 4.7, 2.0])
    w_s = trimesh.creation.box(extents=[10.0, 0.6, 4.0]); w_s.apply_translation([0.0, -4.7, 2.0])
    w_e = trimesh.creation.box(extents=[0.6, 8.8, 4.0]); w_e.apply_translation([4.7, 0.0, 2.0])
    w_w = trimesh.creation.box(extents=[0.6, 8.8, 4.0]); w_w.apply_translation([-4.7, 0.0, 2.0])
    combined = trimesh.util.concatenate([floor, w_n, w_s, w_e, w_w])

    # Deliberately unweld every triangle vertex (matching glTF per-corner UV/normal exports)
    unwelded_v = combined.vertices[combined.faces.reshape(-1)].astype(np.float64)
    unwelded_f = np.arange(len(unwelded_v), dtype=np.int32).reshape(-1, 3)
    raw_shell = trimesh.Trimesh(vertices=unwelded_v, faces=unwelded_f, process=False)
    assert not raw_shell.is_watertight

    hulls = decompose_mesh_coacd(unwelded_v, unwelded_f)
    assert len(hulls) == 5
    floor_hulls = [hv for hv, _ in hulls if hv[:, 0].min() <= 0.0 <= hv[:, 0].max() and hv[:, 1].min() <= 0.0 <= hv[:, 1].max()]
    assert len(floor_hulls) == 1
    assert abs(float(floor_hulls[0][:, 2].max()) - 0.0) < 1e-3

    seated = trimesh.creation.box(extents=[0.8, 0.8, 0.8]); seated.apply_translation([0.0, 0.0, 0.405])
    floating = trimesh.creation.box(extents=[0.6, 0.6, 0.6]); floating.apply_translation([1.8, 1.2, 2.0])
    res = audit_scene_stability(
        shell_meshes={"courtyard": raw_shell},
        part_meshes={"seated_crate": seated, "floating_crate": floating},
        part_metadata={"seated_crate": {"role": "free"}, "floating_crate": {"role": "free"}},
        use_coacd=True,
    )
    by_name = {p["name"]: p for p in res["part_reports"]}
    assert by_name["seated_crate"]["passed"] is True
    assert by_name["seated_crate"]["disp_mm"] < 15.0
    assert by_name["floating_crate"]["passed"] is False
    assert by_name["floating_crate"]["disp_mm"] > 500.0


def test_worldtrace_field_landmark_post_fusion_poisson_eliminates_seam_regression():
    """Post-fusion Screened-Poisson must cut seam jumps across Field<->Landmark MRF boundaries while keeping sharpness."""
    from bake_v2_mrf_poisson import fuse_worldtrace_field_landmark

    H = W = 64
    painted_mask = np.zeros((H, W), dtype=bool)
    painted_mask[4:60, 4:60] = True
    assigned_lbl = np.full((H, W), -1, dtype=np.int32)
    assigned_lbl[4:60, 4:32] = 0
    assigned_lbl[4:60, 32:60] = 1

    # View 0 (left) is brighter limestone with crisp high-frequency vertical mullions; View 1 (right) is darker
    yy, xx = np.mgrid[0:H, 0:W]
    mullion = (((xx % 6) == 0) & (xx < 26)).astype(np.float32) * 0.25
    v0_rgb = np.stack([
        np.full((H, W), 0.72, dtype=np.float32) - mullion,
        np.full((H, W), 0.68, dtype=np.float32) - mullion,
        np.full((H, W), 0.62, dtype=np.float32) - mullion,
    ], axis=-1)
    v1_rgb = np.stack([
        np.full((H, W), 0.48, dtype=np.float32),
        np.full((H, W), 0.45, dtype=np.float32),
        np.full((H, W), 0.42, dtype=np.float32),
    ], axis=-1)

    landmark_albedo = np.where((assigned_lbl == 0)[..., None], v0_rgb, np.where((assigned_lbl == 1)[..., None], v1_rgb, 0.0)).astype(np.float32)

    ys, xs = np.where(painted_mask)
    tslots = np.zeros(len(ys), dtype=np.int32)
    # Overlap region covers right half (xs >= 32) so MRF seam at x=31|32 is Landmark (1 view) <-> Field (2 views)!
    idx_v0 = np.where(xs < 56)[0]
    idx_v1 = np.where(xs >= 32)[0]
    per_view_samples = [
        (idx_v0, v0_rgb[ys[idx_v0], xs[idx_v0]], np.ones(len(idx_v0), dtype=np.float32)),
        (idx_v1, v1_rgb[ys[idx_v1], xs[idx_v1]], np.ones(len(idx_v1), dtype=np.float32)),
    ]
    nrm_map = np.zeros((H, W, 3), dtype=np.float32)
    nrm_map[..., 2] = 1.0
    slot_map = np.zeros((H, W), dtype=np.int32)
    mrf_rgb = np.zeros((2, H, W, 3), dtype=np.float32)

    fused, alpha_lm, stats = fuse_worldtrace_field_landmark(
        landmark_albedo,
        assigned_lbl,
        painted_mask,
        per_view_samples,
        [True, True],
        ys,
        xs,
        tslots,
        nrm_map,
        slot_map,
        ["limestone"],
        mrf_rgb,
        poisson_solver="sparse",
        poisson_alpha=0.06,
    )
    assert fused.shape == (H, W, 3)
    assert alpha_lm.shape == (H, W)
    assert stats["seamStepBefore"] > 0.25
    assert stats["seamStepAfter"] < stats["seamStepBefore"] * 0.45
    assert stats["landmarkSharpnessRetention"] >= 0.90
    assert stats["fieldTexelPct"] > 5.0


def test_parse_glb_without_normals_and_material_slot_fallback(tmp_path):
    """Regression: standard glTF 2.0 / trimesh GLBs omit optional NORMAL and store slots in material.name."""
    from bake_generation import parse_glb

    sc = trimesh.Scene()
    brass_box = trimesh.creation.box(extents=[1.0, 2.0, 1.0])
    brass_box.apply_translation([2.5, 1.0, 0.0])
    brass_box.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(name="brass", baseColorFactor=[0.8, 0.6, 0.2, 1.0])
    )
    glass_pane = trimesh.creation.box(extents=[0.1, 1.0, 1.0])
    glass_pane.visual = trimesh.visual.TextureVisuals(
        material=trimesh.visual.material.PBRMaterial(name="glass", baseColorFactor=[0.5, 0.8, 0.9, 0.4])
    )
    sc.add_geometry(brass_box, node_name="boiler_drum", geom_name="boiler_drum")
    sc.add_geometry(glass_pane, node_name="gauge_glass", geom_name="gauge_glass")
    glb_p = tmp_path / "no_normals.glb"
    sc.export(glb_p)

    opaque, glass = parse_glb(glb_p)
    assert len(opaque) == 12
    assert len(glass) == 12
    assert all(t["slot"] == "brass" for t in opaque)
    assert all(t["slot"] == "glass" for t in glass)
    for tri in opaque + glass:
        norms = np.linalg.norm(tri["n"], axis=1)
        assert np.allclose(norms, 1.0, atol=1e-5)
    xs = np.concatenate([t["p"][:, 0] for t in opaque])
    assert abs(float(xs.mean()) - 2.5) < 1e-4


def test_coacd_large_multicomponent_fast_path():
    """Regression: >64 watertight components (e.g., 71-part chapel) must stay on exact fast path."""
    import time
    from mujoco_support_audit import decompose_mesh_coacd

    boxes = []
    for i in range(75):
        b = trimesh.creation.box(extents=[0.35, 0.35, 0.5])
        b.apply_translation([(i % 15) * 0.6, (i // 15) * 0.6, 0.25])
        boxes.append(b)
    merged = trimesh.util.concatenate(boxes)
    t0 = time.perf_counter()
    hulls = decompose_mesh_coacd(np.asarray(merged.vertices), np.asarray(merged.faces))
    dt = time.perf_counter() - t0
    assert len(hulls) == 75
    assert dt < 2.0, f"Expected fast connected-component path (<2s), took {dt:.2f}s"


def test_coacd_watertight_perforated_wall_no_sigabrt():
    """Regression: watertight perforated walls must use preprocess_mode='off' to avoid CoACD C++ SIGABRT."""
    from mujoco_support_audit import decompose_mesh_coacd
    from sculpt_backend import UniversalManifoldSculptor

    wall = trimesh.creation.box(extents=[4.0, 0.48, 3.0])
    wall.apply_translation([0.0, 0.0, 1.5])
    sculptor = UniversalManifoldSculptor()
    perforated, rep = sculptor.apply_operations(
        wall,
        [{"op": "carve", "shape": "box", "center": [0.0, 0.0, 1.5], "extents": [1.4, 1.0, 1.2]}],
    )
    assert rep.operations_applied == 1
    assert rep.is_watertight
    hulls = decompose_mesh_coacd(np.asarray(perforated.vertices), np.asarray(perforated.faces))
    assert len(hulls) >= 2
    # Center of the carved window hole must remain strictly outside every convex hull
    center = np.array([0.0, 0.0, 1.5])
    for hv, hf in hulls:
        hm = trimesh.Trimesh(vertices=hv, faces=hf, process=True)
        v0 = hm.vertices[hm.faces[:, 0]]
        inside = bool(np.all(np.einsum("ij,ij->i", center[None, :] - v0, hm.face_normals) < -1e-3))
        assert not inside, "Window opening was blocked by a convex hull!"


# ===========================================================================
# Wave 5: High-Craft SDS / Chaikin Creases / Lathe / Sweep / Vision Sculptor
# ===========================================================================

def test_sds_catmull_clark_chaikin_creases_and_limit_surface():
    from sds_kernel import catmull_clark_subdivide, quad_box

    box_smooth = quad_box([2.0, 2.0, 2.0])
    sds_smooth = catmull_clark_subdivide(box_smooth, levels=2, crease_method="chaikin", limit=True).to_trimesh()
    assert sds_smooth.is_watertight
    assert sds_smooth.volume > 2.0

    box_sharp = quad_box([2.0, 2.0, 2.0])
    box_sharp.crease_by_angle(sharpness=4.0, min_angle_deg=45.0)
    sds_sharp = catmull_clark_subdivide(box_sharp, levels=2, crease_method="chaikin", limit=True).to_trimesh()
    assert sds_sharp.is_watertight
    # Creased Chaikin box retains nearly full 2x2x2=8.0 volume vs rounded smooth cube
    assert sds_sharp.volume > sds_smooth.volume * 1.4
    assert sds_sharp.volume > 7.4


@pytest.mark.parametrize(
    "spec",
    [
        {"shape": "cast_housing", "extents": [1.2, 1.0, 0.8], "boss_inset": 0.15, "boss_height": 0.18, "taper_top": 0.85, "levels": 2},
        {"shape": "filleted_box", "extents": [1.4, 0.9, 0.7], "bevel": 0.06, "levels": 2},
        {"shape": "sds_cylinder", "radius": 0.5, "radius_top": 0.35, "height": 1.2, "sides": 12, "levels": 2},
        {"shape": "lathe", "profile_rz": [[0.0, 0.0], [0.5, 0.0], [0.55, 0.2], [0.35, 0.5], [0.42, 0.7], [0.0, 0.8]], "sides": 24, "sds_levels": 1},
        {"shape": "bored_collar", "outer_r": 0.4, "bore_r": 0.22, "length": 0.16, "sides": 24, "bevel": 0.015},
        {"shape": "sweep", "path_3d": [[0, 0, 0], [0, 0.3, 0.5], [0, 0.8, 0.9], [0, 1.3, 1.0]], "profile_2d": [[-0.08, -0.06], [0.08, -0.06], [0.08, 0.06], [-0.08, 0.06]], "sds_levels": 1},
        {"shape": "curved_roof", "width": 3.6, "depth": 2.8, "rise": 0.85, "sag": 0.3, "corner_lift": 0.22, "thickness": 0.14},
        {"shape": "arched_wall", "width": 3.2, "height": 2.6, "thickness": 0.4, "arch_span": 1.4, "arch_spring": 1.2, "arch_rise": 0.65},
    ],
)
def test_sculpt_backend_high_craft_sds_primitives_watertight(spec: dict):
    from sculpt_backend import make_primitive_mesh

    m = make_primitive_mesh(spec)
    assert len(m.faces) >= 24
    assert m.is_watertight, f"Shape {spec['shape']} was not watertight!"
    assert m.volume > 0.0


def test_sculpt_backend_subdivide_and_fwn_ops():
    from sculpt_backend import UniversalManifoldSculptor

    base = trimesh.creation.box(extents=[1.5, 1.5, 1.5])
    sculptor = UniversalManifoldSculptor()
    out, rep = sculptor.apply_operations(
        base,
        [
            {"op": "union", "shape": "bored_collar", "center": [0.0, 0.0, 0.82], "outer_r": 0.5, "bore_r": 0.28, "length": 0.2},
            {"op": "subdivide", "levels": 1, "crease": 2.5},
            {"op": "smooth_fwn", "angle_deg": 55.0},
        ],
    )
    assert rep.operations_applied == 3
    assert rep.is_watertight
    assert len(out.faces) > len(base.faces) * 4


def test_vision_sculptor_json_extraction_and_dry_run_ops():
    from vision_sculptor import VisionManifoldSculptor, extract_json_payload, sanitize_operations

    raw = 'Here is the plan:\n```json\n{"rationale":"Add curved roof and collar","operations":[{"op":"union","shape":"curved_roof","center":[0,0,1.2],"width":3.0,"depth":2.4,"rise":0.6},{"op":"bogus","shape":"box"}]}\n```'
    parsed = extract_json_payload(raw)
    assert parsed["rationale"] == "Add curved roof and collar"
    clean = sanitize_operations(parsed["operations"])
    assert len(clean) == 1
    assert clean[0]["shape"] == "curved_roof"

    base = trimesh.creation.box(extents=[2.0, 1.6, 1.4])
    base.apply_translation([0.0, 0.0, 0.7])
    vs = VisionManifoldSculptor(model="offline-dry-run")
    res = vs.sculpt_mesh(
        base,
        prompt="traditional gatehouse with curved sori roof",
        precomputed_ops=[
            {"op": "union", "shape": "curved_roof", "center": [0.0, 0.0, 1.4], "width": 3.0, "depth": 2.4, "rise": 0.65, "corner_lift": 0.22},
            {"op": "union", "shape": "filleted_box", "center": [0.0, 0.0, 0.12], "extents": [2.4, 2.0, 0.24], "bevel": 0.03, "levels": 1},
        ],
    )
    assert res.report.operations_applied == 2
    assert res.report.is_watertight
    assert res.mesh.volume > base.volume + 0.3





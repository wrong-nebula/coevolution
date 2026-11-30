#!/usr/bin/env python3
"""Unit tests for InstanceRecon multi-view instance volumes & colored TSDF ($0 CPU).

  .venv-mapanything/bin/python -m pytest coevolution/test_instancerecon_volumes.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import instancerecon_volumes as ir  # noqa: E402
import mapanything_camera as mc  # noqa: E402


# --------------------------------------------------------------------------- Synthetic camera & ray-box helpers


def _look_at_w2c_cv(pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
    p = np.asarray(pos, dtype=np.float64)
    t = np.asarray(target, dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    z_ax = t - p
    z_ax /= np.linalg.norm(z_ax)
    x_ax = np.cross(z_ax, up)
    x_ax /= np.linalg.norm(x_ax)
    y_ax = np.cross(z_ax, x_ax)
    R = np.stack([x_ax, y_ax, z_ax], axis=0)
    w2c = np.eye(4, dtype=np.float64)
    w2c[:3, :3] = R
    w2c[:3, 3] = -R @ p
    return w2c


def _make_K(fov_deg: float, G: int) -> np.ndarray:
    f = (G * 0.5) / np.tan(np.deg2rad(fov_deg) * 0.5)
    return np.array([[f, 0.0, G * 0.5], [0.0, f, G * 0.5], [0.0, 0.0, 1.0]], dtype=np.float64)


def _raycast_boxes_yup(
    boxes_yup: list[tuple[np.ndarray, np.ndarray]],
    w2c: np.ndarray,
    K: np.ndarray,
    G: int = 128,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact analytic ray-AABB intersection for synthetic unit tests (returns depth, world_yup, nrm_yup, mask, box_id)."""
    c2w = np.linalg.inv(w2c)
    cam_origin = c2w[:3, 3]
    dirs_cam = mc.unproject_depth_to_cam_cv(np.ones((G, G), dtype=np.float64), K)
    dirs_w = dirs_cam @ c2w[:3, :3].T
    ray_len = np.linalg.norm(dirs_w, axis=-1, keepdims=True)
    # Note: dirs_cam has z=1, so t along dirs_w equals OpenCV Z-depth!
    inv_d = np.where(np.abs(dirs_w) > 1e-9, 1.0 / np.where(np.abs(dirs_w) > 1e-9, dirs_w, 1.0), 1e12)

    best_z = np.full((G, G), np.inf, dtype=np.float64)
    best_nrm = np.zeros((G, G, 3), dtype=np.float32)
    best_id = np.full((G, G), -1, dtype=np.int32)

    for bi, (bmin, bmax) in enumerate(boxes_yup):
        t0 = (bmin[None, None, :] - cam_origin[None, None, :]) * inv_d
        t1 = (bmax[None, None, :] - cam_origin[None, None, :]) * inv_d
        tmin = np.minimum(t0, t1)
        tmax = np.maximum(t0, t1)
        t_enter = np.max(tmin, axis=-1)
        t_exit = np.min(tmax, axis=-1)
        hit = (t_exit >= np.maximum(t_enter, 0.1)) & (t_enter < best_z) & (t_enter > 0.1)
        if not hit.any():
            continue
        best_z = np.where(hit, t_enter, best_z)
        best_id = np.where(hit, bi, best_id)
        # Approximate outward face normal from which axis entered last
        ax = np.argmax(tmin, axis=-1)
        nrm = np.zeros((G, G, 3), dtype=np.float32)
        for a in range(3):
            sel = hit & (ax == a)
            if sel.any():
                nrm[sel, a] = -np.sign(dirs_w[sel, a]).astype(np.float32)
        best_nrm = np.where(hit[..., None], nrm, best_nrm)

    mask = np.isfinite(best_z)
    depth = np.where(mask, best_z, 0.0).astype(np.float32)
    world_yup = (cam_origin[None, None, :] + dirs_w * np.where(mask, best_z, 0.0)[..., None]).astype(np.float32)
    world_yup[~mask] = 0.0
    return depth, world_yup, best_nrm, mask, best_id


def _make_synthetic_scene(
    extra_boxes_yup: list[tuple[np.ndarray, np.ndarray]],
    G: int = 128,
    noise_floor_mm: float = 10.0,
) -> tuple[list[ir.ViewInput], list[np.ndarray]]:
    """Build 4 calibrated views of a central blockout box + extra architectural overhang boxes."""
    blockout = (np.array([-2.0, 0.0, -2.0]), np.array([2.0, 4.0, 2.0]))
    all_boxes = [blockout] + list(extra_boxes_yup)
    cam_specs = [
        ("v0-se", (8.0, 4.0, 9.0), (0.0, 2.0, 0.0)),
        ("v1-sw", (-8.0, 4.0, 9.0), (0.0, 2.0, 0.0)),
        ("v2-nw", (-8.0, 4.0, -9.0), (0.0, 2.0, 0.0)),
        ("v3-ne", (8.0, 4.0, -9.0), (0.0, 2.0, 0.0)),
    ]
    K = _make_K(44.0, G)
    views: list[ir.ViewInput] = []
    box_ids_per_view: list[np.ndarray] = []
    for vid, pos, tgt in cam_specs:
        w2c = _look_at_w2c_cv(pos, tgt)
        c2w = np.linalg.inv(w2c)
        gd, gw, gn, gm, _ = _raycast_boxes_yup([blockout], w2c, K, G)
        td, tw, tn, tm, bid = _raycast_boxes_yup(all_boxes, w2c, K, G)
        pts_zup = mc.yup_to_zup(tw.astype(np.float64)).astype(np.float32)
        views.append(
            ir.ViewInput(
                view_id=vid,
                G=G,
                K=K,
                w2c_cv=w2c,
                c2w_cv=c2w,
                geo_pos_yup=gw,
                geo_depth=gd,
                geo_nrm_yup=gn,
                geo_mask=gm,
                fg_mask=tm,
                depth=np.where(tm, td, 60.0).astype(np.float32),
                pts_zup=pts_zup,
                conf=np.where(tm, 1.0, 0.0).astype(np.float32),
                noise_floor_mm=noise_floor_mm,
            )
        )
        box_ids_per_view.append(bid)
    return views, box_ids_per_view


# --------------------------------------------------------------------------- 1. Depth-jump & border hygiene


def test_depth_jump_excludes_step_edges_and_preserves_smooth_planes():
    H, W = 64, 64
    u = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    # Smooth slanted plane: depth varies smoothly by ~0.5% per pixel (< 5%)
    depth = np.broadcast_to(10.0 + 1.5 * u[None, :], (H, W)).copy()
    # Introduce a sharp 15% depth discontinuity at x = 32
    depth[:, 32:] += 2.0
    valid = np.ones((H, W), dtype=bool)

    dj = ir.compute_depth_jump_mask(depth, valid, rel_thresh=0.05)
    # Interior smooth regions must not be flagged
    assert not dj[2:-2, 2:30].any()
    assert not dj[2:-2, 34:-2].any()
    # Pixels straddling x=31..32 must be flagged
    assert dj[10:50, 31].all()
    assert dj[10:50, 32].all()


def test_strip_mask_border_leaves_1px_rim_unassigned():
    m = np.zeros((20, 20), dtype=bool)
    m[5:15, 5:15] = True
    core = ir.strip_mask_border(m, pixels=1)
    assert core.sum() == 8 * 8
    assert not core[5, 10]
    assert not core[14, 10]
    assert core[6:14, 6:14].all()


# --------------------------------------------------------------------------- 2. Multi-view lifting & matching


def test_multiview_lifting_and_matching_recovers_two_distinct_overhangs():
    # Two separate overhangs on opposite sides of the 4x4x4 blockout (Y-up coords)
    box_a = (np.array([2.0, 1.2, -0.7]), np.array([3.3, 2.8, 0.7]))   # East wing
    box_b = (np.array([-3.3, 1.2, -0.7]), np.array([-2.0, 2.8, 0.7])) # West wing
    views, _ = _make_synthetic_scene([box_a, box_b], G=128)

    instances, stats = ir.extract_multiview_instances(views, min_overhang_px=10)
    assert stats["numInstances3d"] == 2
    assert stats["multiViewInstances3d"] == 2
    # Each wing should be seen by at least 2 views, with max 1 mask per view
    for inst in instances:
        assert len(inst.views_seen) >= 2
        assert len(inst.masks_by_view) == len(set(inst.masks_by_view.keys()))
    xs = sorted(float(inst.center_zup[0]) for inst in instances)
    assert xs[0] < -2.0 and xs[1] > 2.0


def test_external_sam3_mask_hook_and_aabb_merge():
    # Single large turret box on top of the blockout; provide clean external masks per view
    turret = (np.array([-0.8, 4.0, -0.8]), np.array([0.8, 5.8, 0.8]))
    views, box_ids = _make_synthetic_scene([turret], G=128)

    ext_masks = {v.view_id: [bid == 1] for v, bid in zip(views, box_ids)}
    instances, stats = ir.extract_multiview_instances(views, external_masks=ext_masks, min_overhang_px=10)
    assert len(instances) == 1
    assert instances[0].kind == "external"
    assert len(instances[0].views_seen) == 4
    # Center in Z-up should match turret center (0, 0, 4.9) within 0.3m
    assert np.linalg.norm(instances[0].center_zup - np.array([0.0, 0.0, 4.9])) < 0.35

    # Now test Stage-2 AABB IoU merge explicitly: disable reprojection matching (match_thresh=1.1)
    # on two disjoint views of the same turret so only 3D AABB IoU > 0.4 merges them.
    ext_two_views = {views[0].view_id: [box_ids[0] == 1], views[2].view_id: [box_ids[2] == 1]}
    merged, st2 = ir.extract_multiview_instances(
        views,
        external_masks=ext_two_views,
        match_thresh=1.1,
        aabb_merge_iou=0.35,
        min_overhang_px=10,
    )
    assert st2["numAabbMerges"] == 1
    assert len(merged) == 1
    assert len(merged[0].views_seen) == 2


# --------------------------------------------------------------------------- 3. Proximity-weighted graph coloring


def _dummy_instance(iid: int, center: tuple[float, float, float], half: float = 0.25) -> ir.Instance3D:
    rng = np.random.default_rng(iid + 42)
    pts = (np.asarray(center, dtype=np.float32) + rng.uniform(-half, half, size=(200, 3))).astype(np.float32)
    return ir.Instance3D(
        instance_id=iid,
        kind="overhang",
        member_ids=[iid],
        masks_by_view={},
        core_masks_by_view={},
        views_seen=["v0"],
        points_zup=pts,
        bbox_min_zup=pts.min(axis=0),
        bbox_max_zup=pts.max(axis=0),
        center_zup=pts.mean(axis=0),
        mean_conf=1.0,
    )


def test_milp_coloring_exact_on_k4_and_weighted_k5():
    insts_k4 = [_dummy_instance(i, (i * 0.1, 0.0, 0.0)) for i in (1, 2, 3)]
    edges_k4 = [(0, 1, 50), (0, 2, 40), (0, 3, 30), (1, 2, 60), (1, 3, 25), (2, 3, 20)]
    res4 = ir.solve_volume_coloring(insts_k4, np.zeros((1, 3), np.float32), n_colors=4, precomputed_edges=edges_k4)
    assert res4.colors[0] == 0
    assert len(set(res4.colors.values())) == 4
    assert res4.conflict_weight == 0
    assert res4.separability == 1.0
    assert res4.status == "optimal"

    # Weighted K5 with N=4 colors: by pigeonhole principle at least 1 edge must share a color;
    # exact MILP MUST pick the unique minimum-weight edge (3, 4) with weight 7!
    insts_k5 = [_dummy_instance(i, (i * 0.1, 0.0, 0.0)) for i in (1, 2, 3, 4)]
    edges_k5 = [
        (0, 1, 100), (0, 2, 95), (0, 3, 90), (0, 4, 85),
        (1, 2, 80), (1, 3, 75), (1, 4, 70),
        (2, 3, 65), (2, 4, 60),
        (3, 4, 7),  # unique cheapest edge
    ]
    res5 = ir.solve_volume_coloring(insts_k5, np.zeros((1, 3), np.float32), n_colors=4, precomputed_edges=edges_k5)
    assert res5.colors[0] == 0
    assert res5.conflict_weight == 7
    assert res5.colors[3] == res5.colors[4]

    # Monotonicity across N = 1, 2, 3, 4
    conflicts = [
        ir.solve_volume_coloring(insts_k5, np.zeros((1, 3), np.float32), n_colors=nc, precomputed_edges=edges_k5).conflict_weight
        for nc in (1, 2, 3, 4)
    ]
    assert conflicts[0] >= conflicts[1] >= conflicts[2] >= conflicts[3] == 7


def test_build_proximity_graph_detects_close_and_ignores_distant():
    b_pts = np.array([[0.0, 0.0, 0.0]], dtype=np.float32)
    i1 = _dummy_instance(1, (0.3, 0.0, 0.0), half=0.15)
    i2 = _dummy_instance(2, (0.7, 0.0, 0.0), half=0.15)   # close to i1 (within 0.35m dilation)
    i3 = _dummy_instance(3, (4.0, 0.0, 0.0), half=0.15)   # far away
    edges, _ = ir.build_proximity_graph([i1, i2, i3], b_pts, voxel_size=0.10, dilation_radius_m=0.30)
    edge_pairs = {(u, v): w for u, v, w in edges}
    assert (1, 2) in edge_pairs and edge_pairs[(1, 2)] > 0
    assert (0, 3) not in edge_pairs and (1, 3) not in edge_pairs and (2, 3) not in edge_pairs


# --------------------------------------------------------------------------- 4. Per-volume TSDF carving & concavity suppression


def test_colored_tsdf_separates_adjacent_overhangs_via_other_volume_carving():
    # Two close protrusions on the East wall separated by a 0.50m vertical gap
    lower_wing = (np.array([2.0, 0.6, -0.8]), np.array([3.3, 1.7, 0.8]))
    upper_wing = (np.array([2.0, 2.2, -0.8]), np.array([3.3, 3.3, 0.8]))
    views, box_ids = _make_synthetic_scene([lower_wing, upper_wing], G=128)
    ext = {v.view_id: [bid == 1, bid == 2] for v, bid in zip(views, box_ids)}

    res = ir.run_instancerecon_pipeline(
        views, n_colors=4, grid_n=64, external_masks=ext, refine_local=False, min_overhang_px=10
    )
    assert res["coloring"].separability == 1.0
    assert res["coloring"].colors[1] != res["coloring"].colors[2]
    # Distinct colored volumes MUST stay separated into >= 2 VH clusters
    assert len(res["fusion"].overhangs) >= 2
    z_centers = sorted(h["center_zup"][2] for h in res["fusion"].overhangs[:2])
    assert z_centers[1] - z_centers[0] > 1.0
    assert res["fusion"].meta["totalConcavityVoxels"] == 0


def test_tsdf_suppresses_single_view_false_concavity_and_detects_multiview_recess():
    views, _ = _make_synthetic_scene([], G=128, noise_floor_mm=35.0)

    # Case A: Inject a large single-view depth error (+0.60m deeper) on a flat wall in view 0 ONLY
    noisy_views = []
    for vi, v in enumerate(views):
        d = v.depth.copy()
        if vi == 0:
            ys, xs = np.where(v.geo_mask)
            cy, cx = int(np.median(ys)), int(np.median(xs))
            d[cy - 10:cy + 10, cx - 10:cx + 10] += 0.60
        noisy_views.append(
            ir.ViewInput(
                **{**v.__dict__, "depth": d}
            )
        )
    res_noisy = ir.run_instancerecon_pipeline(noisy_views, n_colors=4, grid_n=56, refine_local=False)
    # Multi-view positive weighted TSDF must suppress single-ray false concavities completely!
    assert res_noisy["fusion"].meta["totalConcavityVoxels"] == 0

    # Case B: True multi-view recess carved on the front (+Z Y-up) face seen by BOTH v0-se and v1-sw
    # Replace the front half of the blockout with a recessed box (0.80m deeper on front face)
    recessed_block = (np.array([-2.0, 0.0, -2.0]), np.array([2.0, 4.0, 1.2]))
    recess_views = []
    for v in views:
        td, tw, tn, tm, _ = _raycast_boxes_yup([recessed_block], v.w2c_cv, v.K, v.G)
        recess_views.append(
            ir.ViewInput(
                **{
                    **v.__dict__,
                    "fg_mask": tm,
                    "depth": np.where(tm, td, 60.0).astype(np.float32),
                    "pts_zup": mc.yup_to_zup(tw.astype(np.float64)).astype(np.float32),
                    "conf": np.where(tm, 1.0, 0.0).astype(np.float32),
                }
            )
        )
    res_rec = ir.run_instancerecon_pipeline(recess_views, n_colors=4, grid_n=56, refine_local=False)
    assert res_rec["fusion"].meta["totalConcavityVoxels"] > 30
    assert len(res_rec["fusion"].concavities) >= 1


# --------------------------------------------------------------------------- 5. Shifted-seam local high-res tiled TSDF


def test_raised_cosine_window_is_exact_partition_of_unity():
    for T in (16, 32, 48):
        w = ir._raised_cosine_window_1d(T)
        half = T // 2
        # Overlapping half-stride tiles sum identically to 1.0 across the overlap region
        overlap_sum = w[half:] + w[:half]
        np.testing.assert_allclose(overlap_sum, np.ones(half, dtype=np.float32), atol=1e-6)


def test_shifted_seam_tiled_tsdf_matches_untiled_with_zero_seam_discontinuity():
    wing = (np.array([2.0, 1.0, -0.8]), np.array([3.2, 2.8, 0.8]))
    views, box_ids = _make_synthetic_scene([wing], G=128)
    ext = {v.view_id: [bid == 1] for v, bid in zip(views, box_ids)}
    res = ir.run_instancerecon_pipeline(views, n_colors=4, grid_n=48, external_masks=ext, refine_local=False)
    inst = res["instances"][0]
    col = res["coloring"].colors[inst.instance_id]
    lo = np.array([1.8, -1.0, 0.8], dtype=np.float32)
    hi = np.array([3.4, 1.0, 3.0], dtype=np.float32)

    # Multi-tile shifted-seam evaluation (T=16, stride=8 -> multiple overlapping tiles along every axis)
    tiled = ir.refine_shifted_seam_tsdf(
        views=views,
        instances=res["instances"],
        coloring=res["coloring"],
        color=col,
        bbox_min_zup=lo,
        bbox_max_zup=hi,
        fine_voxel_size=0.06,
        tile_voxels=16,
    )
    # Single un-tiled monolithic evaluation on the exact same fine voxel grid
    untiled = ir.refine_shifted_seam_tsdf(
        views=views,
        instances=res["instances"],
        coloring=res["coloring"],
        color=col,
        bbox_min_zup=lo,
        bbox_max_zup=hi,
        fine_voxel_size=0.06,
        tile_voxels=64,
    )
    assert tiled["tilesEvaluated"] >= 8
    assert untiled["tilesEvaluated"] == 1
    assert tiled["voxels"] > 100
    # Because every tile integrates the exact same deterministic per-voxel TSDF and raised-cosine
    # blending is an exact partition of unity, tiled vs untiled TSDF must match to floating-point precision!
    max_diff = float(np.max(np.abs(tiled["tsdf"] - untiled["tsdf"])))
    assert max_diff < 1e-4
    assert np.array_equal(tiled["mask"], untiled["mask"])


# --------------------------------------------------------------------------- 6. End-to-end JSON schema & recovery


def test_end_to_end_pipeline_schema_and_centroid_recovery():
    wing = (np.array([2.0, 1.0, -0.8]), np.array([3.4, 2.8, 0.8]))
    views, _ = _make_synthetic_scene([wing], G=128)
    res = ir.run_instancerecon_pipeline(views, n_colors=4, grid_n=56, refine_local=True, fine_voxel_size=0.06, tile_voxels=16)
    j = ir.to_visual_hull_json(res)
    assert j["source"] == "instancerecon-colored-tsdf"
    assert j["coloring"]["separability"] == 1.0
    assert len(j["overhangs"]) >= 1
    assert len(j["shiftedSeamRefined"]) >= 1
    # Wing center in Y-up is (2.7, 1.9, 0.0) -> Z-up is (2.7, 0.0, 1.9)
    ctr = np.array(j["overhangs"][0]["center_zup"])
    assert np.linalg.norm(ctr - np.array([2.7, 0.0, 1.9])) < 0.25


# --------------------------------------------------------------------------- 7. Cluster-AABB + thin-instance tiling & CLI


def test_local_aabb_union_merges_overlapping_and_recovers_coarse_missed_thin_trim():
    # Two distant wings on opposite sides of the blockout: wing_a (thick) and wing_b (thin, 8 cm thick)
    wing_a = (np.array([2.0, 1.0, -0.6]), np.array([3.2, 2.6, 0.6]))
    wing_b = (np.array([-3.0, 3.0, -0.06]), np.array([-2.1, 3.8, 0.06]))
    views, box_ids = _make_synthetic_scene([wing_a, wing_b], G=128)
    ext = {v.view_id: [bid == 1, bid == 2] for v, bid in zip(views, box_ids)}
    res = ir.run_instancerecon_pipeline(views, n_colors=1, grid_n=40, external_masks=ext, refine_local=False)

    # Simulate coarse grid completely missing thin wing_b by passing an empty coarse mask
    empty_coarse = np.zeros_like(res["fusion"].overhang_mask_by_color[0], dtype=bool)
    boxes = ir.collect_local_refinement_aabbs(
        color=0,
        instances=res["instances"],
        coloring=res["coloring"],
        active_coarse_mask=empty_coarse,
        coarse_zmin=res["fusion"].zmin,
        coarse_zmax=res["fusion"].zmax,
        fine_voxel_size=0.05,
        views=views,
    )
    # Distant instances must stay as 2 separate tight local AABBs (not one bloated scene-wide box)
    assert len(boxes) == 2
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            lo_a, hi_a = boxes[i]
            lo_b, hi_b = boxes[j]
            assert not (np.all(lo_a <= hi_b) and np.all(lo_b <= hi_a))

    # Step 4 local-AABB refinement must reconstruct fine voxels in BOTH wings despite empty coarse mask!
    ref = ir.refine_shifted_seam_tsdf(
        views=views,
        instances=res["instances"],
        coloring=res["coloring"],
        color=0,
        fine_voxel_size=0.05,
        tile_voxels=24,
        active_coarse_mask=empty_coarse,
        coarse_zmin=res["fusion"].zmin,
        coarse_zmax=res["fusion"].zmax,
    )
    assert ref["boxCount"] == 2
    assert len(ref["points_zup"]) > 80
    # Verify both wing_a (x > +1.8) and thin wing_b (x < -1.8) recovered fine 5 cm voxels
    assert bool((ref["points_zup"][:, 0] > 1.8).any())
    assert bool((ref["points_zup"][:, 0] < -1.8).any())


def test_merge_local_aabbs_merges_overlapping_only():
    b1 = (np.array([0.0, 0.0, 0.0], np.float32), np.array([1.0, 1.0, 1.0], np.float32))
    b2 = (np.array([0.8, 0.5, 0.5], np.float32), np.array([1.8, 1.5, 1.5], np.float32))
    b3 = (np.array([5.0, 5.0, 5.0], np.float32), np.array([6.0, 6.0, 6.0], np.float32))
    merged = ir._merge_local_aabbs([b1, b2, b3], merge_gap_m=0.0)
    assert len(merged) == 2
    extents = sorted([tuple(np.round(hi - lo, 2)) for lo, hi in merged])
    assert extents == [(1.0, 1.0, 1.0), (1.8, 1.5, 1.5)]


def test_load_external_masks_npz_and_json(tmp_path):
    wing = (np.array([2.0, 1.0, -0.6]), np.array([3.0, 2.4, 0.6]))
    views, box_ids = _make_synthetic_scene([wing], G=64)

    # 1. NPZ layout: per-view (K, H, W) mask stack
    npz_path = tmp_path / "sam3_masks.npz"
    np.savez(npz_path, **{v.view_id: (bid == 1)[None, ...].astype(np.uint8) for v, bid in zip(views, box_ids)})
    loaded_npz = ir.load_external_masks(npz_path, views)
    assert sum(len(ms) for ms in loaded_npz.values()) == len(views)
    assert np.array_equal(loaded_npz[views[0].view_id][0], box_ids[0] == 1)

    # 2. JSON layout: bbox + RLE entries
    import json
    m0 = np.zeros((64, 64), dtype=bool)
    m0[10:20, 15:25] = True
    json_path = tmp_path / "sam3_masks.json"
    json_path.write_text(json.dumps({
        "views": {
            views[0].view_id: [{"bbox": [15, 10, 25, 20]}],
            views[1].view_id: [{"rle": {"size": [64, 64], "counts": [0, 64, 64 * 63]}}],
        }
    }))
    loaded_json = ir.load_external_masks(json_path, views)
    assert len(loaded_json[views[0].view_id]) == 1
    assert np.array_equal(loaded_json[views[0].view_id][0], m0)
    assert len(loaded_json[views[1].view_id]) == 1
    assert int(loaded_json[views[1].view_id][0].sum()) == 64


def test_visual_hull_3d_cli_instancerecon_backend_schema(tmp_path):
    import json
    import subprocess

    repo_root = Path(__file__).resolve().parent.parent
    views_dir = repo_root / "public/coevolution-chapel-v3-klein/gen0/views"
    if not (views_dir / "views.json").is_file():
        return

    out_dir = tmp_path / "vh_instancerecon_out"
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "visual_hull_3d.py"),
        "--views-dir", str(views_dir),
        "--out-dir", str(out_dir),
        "--grid", "48",
        "--backend", "instancerecon",
        "--num-volumes", "4",
        "--fine-refine",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    stdout_obj = json.loads(proc.stdout.strip().splitlines()[-1])
    assert stdout_obj["ok"] is True
    assert stdout_obj["backend"] == "instancerecon"
    assert stdout_obj["numVolumes"] == 4
    assert stdout_obj["fineRefined"] is True

    vh_path = out_dir / "visual_hull.json"
    sheet_path = out_dir / "visual_hull_sheet.png"
    assert vh_path.is_file()
    assert sheet_path.is_file() and sheet_path.stat().st_size > 1000

    vh = json.loads(vh_path.read_text())
    # Exact downstream schema keys consumed by agent_sculptor.py, benchmark_v3.py, run_coevolution_v2/v3.mjs
    for key in (
        "source",
        "grid",
        "voxelStepM",
        "voxel_size_m",
        "totalOverhangVoxels",
        "overhangs",
        "concavities",
        "totalConcavityVoxels",
        "silhouetteOnlyOverhangVoxels",
        "depthToleranceM",
        "minResolvableRecessM",
        "stats",
        "instancerecon",
        "sheet",
    ):
        assert key in vh, f"Missing required key: {key}"

    assert vh["source"] == "instancerecon-colored-tsdf"
    assert vh["sheet"] == "visual_hull_sheet.png"
    assert vh["grid"] == 48
    assert isinstance(vh["overhangs"], list) and len(vh["overhangs"]) >= 1
    ov0 = vh["overhangs"][0]
    for ov_key in (
        "id", "voxels", "volumeM3", "bbox_min_zup", "bbox_max_zup",
        "center_zup", "extent_m", "estimatedSlopeDeg", "profile_2d",
    ):
        assert ov_key in ov0, f"Missing overhang key: {ov_key}"

    ir_meta = vh["instancerecon"]
    assert ir_meta["num_volumes"] == 4
    assert ir_meta["fine_refined"] is True
    assert "coloring_conflicts" in ir_meta
    assert "separability" in ir_meta
    assert 0.0 <= ir_meta["separability"] <= 1.0


def test_sam3_masks_appendix_b_filtering():
    import sam3_masks as sm

    H, W = 64, 64
    wall = np.zeros((H, W), dtype=bool)
    wall[4:60, 4:60] = True  # 3136 px (76.6% of image, structural)

    whole_bldg_fp = np.zeros((H, W), dtype=bool)
    whole_bldg_fp[6:58, 6:58] = True  # 2704 px (66% of image, non-structural false positive)

    door = np.zeros((H, W), dtype=bool)
    door[32:54, 24:40] = True  # 352 px inside wall

    door_dup = np.zeros((H, W), dtype=bool)
    door_dup[34:54, 25:39] = True  # 280 px (>90% inside door)

    tiny = np.zeros((H, W), dtype=bool)
    tiny[10:14, 10:14] = True  # 16 px (< min_area=50)

    low_score = np.zeros((H, W), dtype=bool)
    low_score[8:20, 8:20] = True  # 144 px, score <= 0.4

    raw = [
        {"label": "wall", "score": 0.95, "mask": wall, "is_structural": True, "prompt_idx": 0},
        {"label": "stone quoin", "score": 0.80, "mask": whole_bldg_fp, "is_structural": False, "prompt_idx": 1},
        {"label": "doorway", "score": 0.85, "mask": door, "is_structural": False, "prompt_idx": 2},
        {"label": "arch", "score": 0.70, "mask": door_dup, "is_structural": False, "prompt_idx": 3},
        {"label": "cross finial", "score": 0.90, "mask": tiny, "is_structural": False, "prompt_idx": 4},
        {"label": "gable", "score": 0.35, "mask": low_score, "is_structural": False, "prompt_idx": 5},
    ]
    kept = sm.filter_instances_appendix_b(raw, score_thr=0.4, min_area=50, overlap_thr=0.70, max_non_structural_area_frac=0.24)
    kept_labels = [k["label"] for k in kept]
    assert "wall" in kept_labels
    assert "doorway" in kept_labels, "Giant structural wall mask must not swallow foreground doorway"
    assert "stone quoin" not in kept_labels, "Whole-building non-structural false positive must be rejected"
    assert "arch" not in kept_labels, ">70% nested lower-scoring duplicate must be suppressed"
    assert "cross finial" not in kept_labels, "Mask below min_area must be rejected"
    assert "gable" not in kept_labels, "Mask at or below score_thr must be rejected"


def test_sam3_indexed_npz_semantic_label_propagation(tmp_path):
    import sam3_masks as sm

    wing_a = (np.array([2.0, 0.8, -0.7]), np.array([3.2, 2.5, 0.7]))
    wing_b = (np.array([-3.2, 1.0, -0.7]), np.array([-2.0, 2.7, 0.7]))
    views, box_ids = _make_synthetic_scene([wing_a, wing_b], G=64)

    per_view_insts = []
    per_view_hw = []
    for v, bid in zip(views, box_ids):
        insts = []
        m1 = bid == 1
        m2 = bid == 2
        if int(m1.sum()) >= 12:
            insts.append({"label": "porch canopy", "score": 0.91, "mask": m1, "is_structural": False})
        if int(m2.sum()) >= 12:
            insts.append({"label": "bell tower", "score": 0.88, "mask": m2, "is_structural": False})
        # Also include a structural base wall mask covering the blockout; must not swallow wings
        insts.append({"label": "wall", "score": 0.94, "mask": v.geo_mask.copy(), "is_structural": True})
        per_view_insts.append(insts)
        per_view_hw.append((v.G, v.G))

    npz_path = tmp_path / "sam3_indexed.npz"
    sm.save_sam3_masks_npz(
        npz_path,
        view_names=[v.view_id for v in views],
        per_view_instances=per_view_insts,
        per_view_hw=per_view_hw,
        meta={"schema": "coevolution-sam3-masks-v1"},
    )

    loaded = ir.load_external_masks(npz_path, views)
    assert all(isinstance(item, dict) and "mask" in item and "label" in item for ms in loaded.values() for item in ms)

    res = ir.run_instancerecon_pipeline(
        views=views,
        n_colors=4,
        grid_n=40,
        external_masks=loaded,
        refine_local=False,
    )
    inst_labels = {inst.label for inst in res["instances"] if inst.label}
    assert "porch canopy" in inst_labels
    assert "bell tower" in inst_labels

    vh = ir.to_visual_hull_json(res, sam3_masks_path=str(npz_path), external_masks_loaded=sum(len(x) for x in loaded.values()))
    ov_labels = {o.get("semantic_label", "") for o in vh["overhangs"]}
    assert "porch canopy" in ov_labels
    assert "bell tower" in ov_labels
    assert "porch canopy" in vh["instancerecon"]["discovered_semantic_labels"]
    assert "bell tower" in vh["instancerecon"]["discovered_semantic_labels"]
    assert all("semantic_label" in o and "instance_id" in o for o in vh["overhangs"])


def test_discover_proposals_instancerecon_cli_schema(tmp_path):
    import json
    import subprocess
    import sam3_masks as sm

    repo_root = Path(__file__).resolve().parent.parent
    views_dir = repo_root / "public/coevolution-chapel-v3-klein/gen0/views"
    if not (views_dir / "views.json").is_file():
        return

    # Build a tiny synthetic pure-CPU SAM 3 .npz over the chapel views (no SAM 3 checkpoint needed)
    ir_views = ir.load_views_from_dir(views_dir)
    per_view_insts = []
    per_view_hw = []
    for v in ir_views:
        ys, xs = np.where(v.geo_mask)
        y0, y1 = int(np.percentile(ys, 10)), int(np.percentile(ys, 40))
        x0, x1 = int(np.percentile(xs, 35)), int(np.percentile(xs, 65))
        m_upper = np.zeros((v.G, v.G), dtype=bool)
        m_upper[y0:y1, x0:x1] = v.fg_mask[y0:y1, x0:x1]

        y2, y3 = int(np.percentile(ys, 65)), int(np.percentile(ys, 90))
        m_lower = np.zeros((v.G, v.G), dtype=bool)
        m_lower[y2:y3, x0:x1] = v.fg_mask[y2:y3, x0:x1]
        per_view_insts.append([
            {"label": "bell tower", "score": 0.90, "mask": m_upper, "is_structural": False},
            {"label": "doorway", "score": 0.82, "mask": m_lower, "is_structural": False},
        ])
        per_view_hw.append((v.G, v.G))

    npz_path = tmp_path / "synth_sam3.npz"
    sm.save_sam3_masks_npz(
        npz_path,
        view_names=[v.view_id for v in ir_views],
        per_view_instances=per_view_insts,
        per_view_hw=per_view_hw,
        meta={"schema": "coevolution-sam3-masks-v1"},
    )

    out_ir = tmp_path / "props_ir"
    cmd_ir = [
        sys.executable,
        str(Path(__file__).resolve().parent / "discover_proposals.py"),
        "--views-dir", str(views_dir),
        "--out-dir", str(out_ir),
        "--clustering", "instancerecon",
        "--sam3-masks", str(npz_path),
        "--no-write-view-heats",
    ]
    subprocess.run(cmd_ir, capture_output=True, text=True, check=True)
    pj = json.loads((out_ir / "proposals.json").read_text())
    assert pj["clustering"] == "instancerecon"
    assert "instancerecon" in pj
    assert len(pj["proposals"]) >= 1
    assert (out_ir / "proposals_sheet.png").is_file()
    assert (out_ir / "residual_sheet.png").is_file()

    # Verify exact schema required by local_mapanything.py --mode guides & agent_sculptor.py
    required_prop_keys = (
        "id", "zone", "tier", "routing", "center_zup", "bbox_min_zup", "bbox_max_zup",
        "extent_m", "normal_zup", "center_yup", "bbox_min_yup", "bbox_max_yup",
        "mean_residual_deg", "p90_residual_deg", "overhang_ratio", "est_depth_to_width",
        "views_seen", "best_view", "best_view_idx", "uv_box", "crop", "point_count",
        "semantic_label", "instance_id", "volume_color",
    )
    for p in pj["proposals"]:
        for k in required_prop_keys:
            assert k in p, f"Missing proposal key: {k}"
        assert (out_ir / p["crop"]).is_file()
    labels_found = {p["semantic_label"] for p in pj["proposals"]}
    assert "bell tower" in labels_found or "doorway" in labels_found

    # Verify default legacy clustering remains backward compatible
    out_leg = tmp_path / "props_legacy"
    cmd_leg = [
        sys.executable,
        str(Path(__file__).resolve().parent / "discover_proposals.py"),
        "--views-dir", str(views_dir),
        "--out-dir", str(out_leg),
        "--no-write-view-heats",
    ]
    subprocess.run(cmd_leg, capture_output=True, text=True, check=True)
    pj_leg = json.loads((out_leg / "proposals.json").read_text())
    assert pj_leg["clustering"] == "legacy"
    assert len(pj_leg["proposals"]) >= 1

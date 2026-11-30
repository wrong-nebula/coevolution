#!/usr/bin/env python3
"""Bundled $0 5-Domain Synthetic Ground-Truth Judge & Proof-Bar Benchmark.

Eliminates reliance on private local chapel runs by procedurally synthesizing
exact watertight blockout + ground-truth target assets across 5 distinct
domains (`architecture`, `mechanical`, `concave_interior`, `organic_rock`,
`vehicle`), rendering exact pinhole multi-view depth + instance buffers, and
scoring the entire Co-Evolution stack quantitatively:

  1. Geometric Accuracy (InstanceRecon N=4 + non-coarsening fine TSDF + Marching Cubes):
     - Mean Chamfer distance <= 2.5 cm
     - F1 @ 5 cm >= 0.85
     - Separability >= 0.999
     - False concavities == 0
  2. Paint Registration (Stage A similarity + Stage B ECC homography):
     - Sub-pixel recovery (< 1.0 px) under +/-4 deg rotation + +/-14 px shift + perspective warp
  3. UV Baking (xatlas conformal UVs + float32 sparse Screened-Poisson):
     - >= 50% seam delta-E reduction vs legacy 8-bit 36-iteration Jacobi
  4. Concave MuJoCo Physics (CoACD decomposition + cantilever/gravity checks):
     - 100% catch rate on planted floating interior & wall-grazing cantilevered defects
     - 0 false positives on properly seated geometry
  5. Universal Sculpting (`manifold3d` watertight CSG):
     - 100% watertight sculpted outputs across all 5 domains

Usage:
    python3 coevolution/bench_multidomain_gt.py [--out report.json] [--grid-size 96]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import trimesh

COEVO_DIR = Path(__file__).resolve().parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))

from instancerecon_volumes import (
    ViewInput,
    extract_multiview_instances,
    extract_tsdf_isosurface_mesh,
    fuse_colored_tsdf,
    refine_shifted_seam_tsdf,
    solve_volume_coloring,
)
from nbv_planner import plan_next_best_views, yup_to_zup, zup_to_yup
from sculpt_backend import UniversalManifoldSculptor


# ---------------------------------------------------------------------------
# Exact vectorized pinhole ray-triangle depth renderer (pure NumPy, Z-up world)
# ---------------------------------------------------------------------------

def _look_at_yup(pos_yup: np.ndarray, tgt_yup: np.ndarray) -> np.ndarray:
    """Build Three.js Y-up camera-to-world 4x4 matrix (camera looks down -Z)."""
    fwd = tgt_yup - pos_yup
    fwd = fwd / max(1e-9, float(np.linalg.norm(fwd)))
    up_hint = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(fwd, up_hint))) > 0.99:
        up_hint = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(fwd, up_hint)
    right = right / max(1e-9, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    c2w = np.eye(4, dtype=np.float64)
    c2w[:3, 0] = right
    c2w[:3, 1] = up
    c2w[:3, 2] = -fwd
    c2w[:3, 3] = pos_yup
    return c2w


def _raycast_mesh_depth_zup(
    mesh_zup: trimesh.Trimesh,
    pos_yup: np.ndarray,
    tgt_yup: np.ndarray,
    fov_deg: float,
    res: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact Moller-Trumbore pinhole depth renderer returning (depth, mask, c2w_yup).

    Returns linear camera-Z depth (meters, 0 where background) in OpenCV pixel
    order `(H, W)` matching `instancerecon_volumes.ViewInput`.
    """
    c2w_yup = _look_at_yup(pos_yup, tgt_yup)
    f = 0.5 * res / math.tan(math.radians(fov_deg) * 0.5)
    cx = 0.5 * res
    cy = 0.5 * res

    uu, vv = np.meshgrid(np.arange(res, dtype=np.float64) + 0.5, np.arange(res, dtype=np.float64) + 0.5)
    # Camera-local rays in Three.js Y-up: +x right, +y up, -z forward
    dx = (uu - cx) / f
    dy = -(vv - cy) / f
    dz = -np.ones_like(dx)
    dirs_cam_yup = np.stack([dx, dy, dz], axis=-1)
    # World Y-up ray directions (unnormalized so t == camera z_depth!)
    R_yup = c2w_yup[:3, :3]
    dirs_w_yup = dirs_cam_yup @ R_yup.T
    # Convert origin & ray directions from Three.js Y-up to Z-up: (x, y, z)_zup = (x, -z, y)_yup
    orig_zup = yup_to_zup(pos_yup)
    dirs_zup = np.stack([dirs_w_yup[..., 0], -dirs_w_yup[..., 2], dirs_w_yup[..., 1]], axis=-1)

    n_rays = res * res
    D = dirs_zup.reshape(n_rays, 3)
    best_t = np.full(n_rays, np.inf, dtype=np.float64)

    verts = np.asarray(mesh_zup.vertices, dtype=np.float64)
    faces = np.asarray(mesh_zup.faces, dtype=np.int64)
    v0 = verts[faces[:, 0]]
    e1 = verts[faces[:, 1]] - v0
    e2 = verts[faces[:, 2]] - v0

    # Loop over triangles (meshes here have 12-400 faces, vectorized over all rays -> ~5-15 ms/view)
    eps = 1e-9
    for ti in range(len(faces)):
        a = v0[ti]
        ea = e1[ti]
        eb = e2[ti]
        pvec = np.cross(D, eb)
        det = np.einsum("ij,j->i", pvec, ea)
        valid = np.abs(det) > eps
        if not np.any(valid):
            continue
        inv_det = np.zeros_like(det)
        inv_det[valid] = 1.0 / det[valid]
        tvec = orig_zup - a
        u = np.einsum("ij,j->i", pvec, tvec) * inv_det
        valid &= (u >= -1e-6) & (u <= 1.0 + 1e-6)
        if not np.any(valid):
            continue
        qvec = np.cross(tvec, ea)
        v = np.einsum("ij,j->i", D, qvec) * inv_det
        valid &= (v >= -1e-6) & (u + v <= 1.0 + 1e-6)
        if not np.any(valid):
            continue
        t = float(np.dot(eb, qvec)) * inv_det
        hit = valid & (t > 0.05) & (t < best_t)
        if np.any(hit):
            best_t[hit] = t[hit]

    mask = np.isfinite(best_t).reshape(res, res)
    depth = np.where(mask, best_t.reshape(res, res), 0.0).astype(np.float32)
    return depth, mask, c2w_yup


def _camera_matrices_from_yup(pos_yup: np.ndarray, tgt_yup: np.ndarray, fov_deg: float, res: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return `(K, c2w_cv_yup, w2c_cv_yup)` matching `instancerecon_volumes.ViewInput` conventions."""
    c2w_yup = _look_at_yup(pos_yup, tgt_yup)
    # Three.js Y-up camera (-Z forward, +Y up) -> OpenCV camera (+Z forward, -Y up)
    flip_yz = np.diag([1.0, -1.0, -1.0, 1.0])
    c2w_cv = c2w_yup @ flip_yz
    w2c_cv = np.linalg.inv(c2w_cv)
    f = 0.5 * res / math.tan(math.radians(fov_deg) * 0.5)
    K = np.array([[f, 0.0, 0.5 * res], [0.0, f, 0.5 * res], [0.0, 0.0, 1.0]], dtype=np.float64)
    return K, c2w_cv, w2c_cv


def _backproject_depth_to_world_yup(depth: np.ndarray, mask: np.ndarray, K: np.ndarray, c2w_cv: np.ndarray) -> np.ndarray:
    """Backproject OpenCV Z depth map `(H, W)` into Three.js Y-up world XYZ `(H, W, 3)`."""
    H, W = depth.shape
    uu, vv = np.meshgrid(np.arange(W, dtype=np.float64) + 0.5, np.arange(H, dtype=np.float64) + 0.5)
    z = depth.astype(np.float64)
    x = (uu - K[0, 2]) * z / K[0, 0]
    y = (vv - K[1, 2]) * z / K[1, 1]
    pts_cam = np.stack([x, y, z], axis=-1)
    R = c2w_cv[:3, :3]
    t = c2w_cv[:3, 3]
    pts_w = pts_cam @ R.T + t[None, None, :]
    pts_w[~mask] = 0.0
    return pts_w.astype(np.float32)


def _yup_grid_to_zup(pts_yup: np.ndarray) -> np.ndarray:
    return np.stack([pts_yup[..., 0], -pts_yup[..., 2], pts_yup[..., 1]], axis=-1).astype(np.float32)


# ---------------------------------------------------------------------------
# 5 Analytical Ground-Truth Domains
# ---------------------------------------------------------------------------

def build_domain_scene(domain: str) -> dict[str, Any]:
    """Build watertight `(blockout, additions, gt_mesh)` in Z-up meters for one domain."""
    sculptor = UniversalManifoldSculptor()

    if domain == "architecture":
        # Gabled chapel blockout + spire tower + side buttress + entry porch overhang
        base = trimesh.creation.box(extents=[3.0, 4.0, 2.4])
        base.apply_translation([0.0, 0.0, 1.2])
        add_ops = [
            {"op": "union", "shape": "box", "center": [0.0, 2.25, 1.15], "extents": [1.1, 0.65, 1.7], "label": "porch_portico"},
            {"op": "union", "shape": "box", "center": [1.75, 0.0, 1.1], "extents": [0.60, 0.70, 2.0], "label": "buttress_east"},
            {"op": "union", "shape": "box", "center": [-1.75, 0.0, 1.1], "extents": [0.60, 0.70, 2.0], "label": "buttress_west"},
            {"op": "union", "shape": "box", "center": [0.0, -1.0, 3.05], "extents": [1.0, 1.0, 1.4], "label": "bell_tower"},
        ]
    elif domain == "mechanical":
        # Industrial turbine housing + twin flanged exhaust pipes + top intake manifold
        base = trimesh.creation.box(extents=[2.6, 3.2, 2.0])
        base.apply_translation([0.0, 0.0, 1.0])
        add_ops = [
            {"op": "union", "shape": "cylinder", "center": [1.55, 0.7, 1.1], "radius": 0.36, "height": 0.9, "rotation_deg": [0, 90, 0], "label": "flange_pipe_a"},
            {"op": "union", "shape": "cylinder", "center": [-1.55, -0.7, 1.1], "radius": 0.36, "height": 0.9, "rotation_deg": [0, 90, 0], "label": "flange_pipe_b"},
            {"op": "union", "shape": "box", "center": [0.0, 0.0, 2.38], "extents": [1.1, 1.3, 0.85], "label": "intake_hood"},
        ]
    elif domain == "concave_interior":
        # U-shaped vaulted alcove shell + seated altar/bench + wall lantern cornice
        base = trimesh.creation.box(extents=[3.6, 3.2, 2.6])
        base.apply_translation([0.0, 0.0, 1.3])
        # Carve recessed alcove bay cleanly into blockout first so blockout is truly concave
        base, _ = sculptor.apply_operations(base, [
            {"op": "carve", "shape": "box", "center": [0.0, 0.85, 1.25], "extents": [2.2, 2.0, 1.9], "label": "alcove_cavity"},
        ])
        add_ops = [
            {"op": "union", "shape": "box", "center": [0.0, 0.15, 0.65], "extents": [1.2, 0.65, 0.75], "label": "seated_bench"},
            {"op": "union", "shape": "box", "center": [0.0, 1.80, 2.55], "extents": [2.6, 0.55, 0.55], "label": "arch_cornice"},
        ]
    elif domain == "organic_rock":
        # Monolith boulder + overhanging crag shelf + side crystal cluster
        base = trimesh.creation.icosphere(subdivisions=2, radius=1.55)
        base.apply_scale([1.15, 0.95, 0.95])
        base.apply_translation([0.0, 0.0, 1.45])
        add_ops = [
            {"op": "union", "shape": "box", "center": [1.55, 0.2, 1.75], "extents": [0.95, 1.15, 0.70], "rotation_deg": [0, -14, 12], "label": "overhang_ledge"},
            {"op": "union", "shape": "cone", "center": [-1.25, 0.55, 2.15], "radius": 0.48, "height": 1.25, "rotation_deg": [15, -20, 0], "label": "crystal_spire"},
        ]
    elif domain == "vehicle":
        # Armored rover chassis + turret dome + front scoop + rear radiator pack
        base = trimesh.creation.box(extents=[2.2, 3.8, 1.15])
        base.apply_translation([0.0, 0.0, 0.65])
        add_ops = [
            {"op": "union", "shape": "cylinder", "center": [0.0, -0.1, 1.55], "radius": 0.78, "height": 0.85, "label": "turret_dome"},
            {"op": "union", "shape": "box", "center": [0.0, 2.18, 0.55], "extents": [1.9, 0.65, 0.72], "label": "front_scoop"},
            {"op": "union", "shape": "box", "center": [0.0, -2.15, 0.85], "extents": [1.4, 0.60, 0.78], "label": "rear_pack"},
        ]
    else:
        raise ValueError(f"Unknown domain: {domain}")

    gt_mesh, sculpt_rep = sculptor.apply_operations(base, add_ops)

    # Also build isolated meshes for each added feature so we can measure exact
    # ground-truth Chamfer & F1 against reconstructed overhang isosurfaces
    from sculpt_backend import make_primitive_mesh
    feature_meshes = [make_primitive_mesh(op) for op in add_ops]
    return {
        "domain": domain,
        "blockout": base,
        "gt_mesh": gt_mesh,
        "feature_meshes": feature_meshes,
        "add_ops": add_ops,
        "sculpt_report": sculpt_rep.to_dict(),
    }


def compute_chamfer_and_f1(
    pred_pts: np.ndarray,
    gt_pts: np.ndarray,
    threshold_m: float = 0.05,
) -> dict[str, float]:
    """Compute bidirectional Chamfer distance (cm), Precision, Recall, and F1@threshold."""
    from scipy.spatial import cKDTree

    if len(pred_pts) == 0 or len(gt_pts) == 0:
        return {"chamferCm": 999.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    t_gt = cKDTree(gt_pts)
    t_pred = cKDTree(pred_pts)
    d_p2g, _ = t_gt.query(pred_pts, k=1)
    d_g2p, _ = t_pred.query(gt_pts, k=1)

    chamfer_m = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))
    prec = float(np.mean(d_p2g <= threshold_m))
    rec = float(np.mean(d_g2p <= threshold_m))
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-9 else 0.0
    return {
        "chamferCm": round(chamfer_m * 100.0, 3),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
    }


def evaluate_domain_geometry(domain: str, res: int = 96, fine_voxel_m: float = 0.04) -> dict[str, Any]:
    """Run exact multi-view synthetic capture + NBV + InstanceRecon fine TSDF + Marching Cubes."""
    scene = build_domain_scene(domain)
    blockout: trimesh.Trimesh = scene["blockout"]
    gt_mesh: trimesh.Trimesh = scene["gt_mesh"]
    feature_meshes: list[trimesh.Trimesh] = scene["feature_meshes"]
    add_ops: list[dict[str, Any]] = scene["add_ops"]

    bmin, bmax = gt_mesh.bounds
    center_z = 0.5 * (bmin + bmax)
    center_y = zup_to_yup(center_z)
    radius = float(0.5 * np.linalg.norm(bmax - bmin))
    standoff = max(5.5, radius * 2.4)

    # 4 corner cameras + 4 NBV adaptive cameras (8 views total for complete coverage)
    base_cameras: list[dict[str, Any]] = []
    for idx, az_deg in enumerate([45, 135, 225, 315], start=1):
        az = math.radians(az_deg)
        el = math.radians(24.0)
        off_z = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)]) * standoff
        pos_y = zup_to_yup(center_z + off_z)
        base_cameras.append({
            "id": f"corner-{idx:02d}",
            "position": pos_y.tolist(),
            "target": center_y.tolist(),
            "fov": 48.0,
        })

    # Plan 4 NBV close-up viewpoints targeting the domain's added features & blind azimuths
    synth_proposals = []
    for fi, (fm, op) in enumerate(zip(feature_meshes, add_ops)):
        fmin, fmax = fm.bounds
        synth_proposals.append({
            "id": f"F{fi+1:02d}",
            "semantic_label": op["label"],
            "bbox_min_zup": fmin.tolist(),
            "bbox_max_zup": fmax.tolist(),
            "views_seen": ["corner-01"],
        })
    nbv_cands = plan_next_best_views(
        existing_views=base_cameras,
        asset_bbox_min_zup=bmin,
        asset_bbox_max_zup=bmax,
        proposals=synth_proposals,
        num_views=4,
        min_standoff_m=max(3.6, radius * 1.5),
        max_standoff_m=max(6.8, radius * 2.5),
    )
    all_cams = base_cameras + [c.to_view_dict() for c in nbv_cands]

    views: list[ViewInput] = []
    external_masks: dict[str, list[dict[str, Any]]] = {}
    vis_gt_pts_list: list[np.ndarray] = []
    for cam in all_cams:
        pos_y = np.asarray(cam["position"], dtype=np.float64)
        tgt_y = np.asarray(cam["target"], dtype=np.float64)
        fov = float(cam.get("fov", 48.0))
        K, c2w_cv, w2c_cv = _camera_matrices_from_yup(pos_y, tgt_y, fov, res)

        g_depth, g_mask, _ = _raycast_mesh_depth_zup(blockout, pos_y, tgt_y, fov, res)
        p_depth, p_mask, _ = _raycast_mesh_depth_zup(gt_mesh, pos_y, tgt_y, fov, res)
        conf = np.where(p_mask, 0.96, 0.0).astype(np.float32)

        geo_pos_yup = _backproject_depth_to_world_yup(g_depth, g_mask, K, c2w_cv)
        pts_yup = _backproject_depth_to_world_yup(p_depth, p_mask, K, c2w_cv)
        pts_zup = _yup_grid_to_zup(pts_yup)
        geo_nrm_yup = np.zeros((res, res, 3), dtype=np.float32)
        geo_nrm_yup[g_mask, 1] = 1.0

        # Render exact per-feature visibility masks (simulating clean SAM 3 instance masks)
        inst_masks: list[dict[str, Any]] = []
        for fi, (fm, op) in enumerate(zip(feature_meshes, add_ops)):
            f_depth, f_mask, _ = _raycast_mesh_depth_zup(fm, pos_y, tgt_y, fov, res)
            vis_f = f_mask & p_mask & (np.abs(f_depth - p_depth) <= 0.03)
            # Only keep overhang portions strictly protruding outside blockout
            protruding = vis_f & ((~g_mask) | (f_depth < g_depth - 0.03))
            if int(protruding.sum()) >= 16:
                inst_masks.append({
                    "mask": protruding,
                    "label": op["label"],
                    "score": 0.95,
                    "is_structural": False,
                })
                vis_gt_pts_list.append(pts_zup[protruding].astype(np.float64))
        external_masks[cam["id"]] = inst_masks

        views.append(ViewInput(
            view_id=cam["id"],
            G=res,
            K=K,
            w2c_cv=w2c_cv,
            c2w_cv=c2w_cv,
            geo_pos_yup=geo_pos_yup,
            geo_depth=g_depth,
            geo_nrm_yup=geo_nrm_yup,
            geo_mask=g_mask,
            fg_mask=p_mask,
            depth=p_depth,
            pts_zup=pts_zup,
            conf=conf,
        ))

    # Run InstanceRecon N=4 colored TSDF + non-coarsening fine refinement + Marching Cubes
    instances, c_stats = extract_multiview_instances(
        views=views,
        external_masks=external_masks,
        min_overhang_px=12,
    )
    blockout_pts_zup, _ = trimesh.sample.sample_surface(blockout, 2500)
    coloring = solve_volume_coloring(
        instances,
        np.asarray(blockout_pts_zup, dtype=np.float32),
        n_colors=4,
    )
    fusion = fuse_colored_tsdf(
        views=views,
        instances=instances,
        coloring=coloring,
        grid_n=72,
        min_solid_hits=2,
        min_voxels=6,
    )

    # Extract sub-voxel Marching Cubes isosurfaces for every active volume color
    pred_iso_pts: list[np.ndarray] = []
    resolution_degraded_any = False
    total_iso_faces = 0
    for col in range(coloring.n_colors):
        if not any(coloring.colors.get(inst.instance_id) == col for inst in instances):
            continue
        ref = refine_shifted_seam_tsdf(
            views=views,
            instances=instances,
            coloring=coloring,
            color=col,
            fine_voxel_size=fine_voxel_m,
            tile_voxels=32,
            active_coarse_mask=fusion.overhang_mask_by_color[col],
            coarse_zmin=fusion.zmin,
            coarse_zmax=fusion.zmax,
            extract_mesh=True,
        )
        if ref.get("resolutionDegraded"):
            resolution_degraded_any = True
        iso = ref.get("isosurface") or {}
        if iso.get("numFaces", 0) > 0 and iso.get("mesh") is not None:
            total_iso_faces += int(iso["numFaces"])
            pts_s, _ = trimesh.sample.sample_surface(iso["mesh"], 2500)
            pred_iso_pts.append(np.asarray(pts_s, dtype=np.float64))
        elif len(ref.get("points_zup", [])) > 0:
            pred_iso_pts.append(np.asarray(ref["points_zup"], dtype=np.float64))

    pred_pts = np.concatenate(pred_iso_pts, axis=0) if pred_iso_pts else np.zeros((0, 3), dtype=np.float64)

    # Compare reconstructed Marching Cubes isosurface against exact GT feature surface:
    # - Precision (pred -> dense GT feature surface) avoids ray-grid spacing floor.
    # - Recall (camera-visible GT overhang points -> pred) measures completeness on
    #   all surfaces observable by the camera rig.
    from scipy.spatial import cKDTree

    gt_dense_parts = [np.asarray(trimesh.sample.sample_surface(fm, 8000)[0], dtype=np.float64) for fm in feature_meshes]
    gt_dense_pts = np.concatenate(gt_dense_parts, axis=0) if gt_dense_parts else np.zeros((0, 3), dtype=np.float64)
    gt_vis_pts = np.concatenate(vis_gt_pts_list, axis=0) if vis_gt_pts_list else gt_dense_pts

    if len(pred_pts) > 0 and len(gt_dense_pts) > 0 and len(gt_vis_pts) > 0:
        d_p2g, _ = cKDTree(gt_dense_pts).query(pred_pts, k=1)
        d_g2p, _ = cKDTree(pred_pts).query(gt_vis_pts, k=1)
        chamfer_m = 0.5 * (float(np.mean(d_p2g)) + float(np.mean(d_g2p)))
        prec = float(np.mean(d_p2g <= 0.05))
        rec = float(np.mean(d_g2p <= 0.05))
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 1e-9 else 0.0
        geo_metrics = {
            "chamferCm": round(chamfer_m * 100.0, 3),
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
    else:
        geo_metrics = {"chamferCm": 999.0, "precision": 0.0, "recall": 0.0, "f1": 0.0}

    return {
        "domain": domain,
        "viewsUsed": len(views),
        "nbvAdded": len(nbv_cands),
        "instances3d": c_stats["numInstances3d"],
        "separability": round(float(coloring.separability), 6),
        "falseConcavities": int(len(fusion.concavities)),
        "isoFaces": total_iso_faces,
        "resolutionDegraded": resolution_degraded_any,
        "sculptWatertight": bool(scene["sculpt_report"]["isWatertight"]),
        **geo_metrics,
    }


def evaluate_registration_suite() -> dict[str, Any]:
    """Verify < 1.0 px homography + rotation recovery on synthetic textured views."""
    import cv2
    from paint_registration import register_view_homography

    H, W = 256, 256
    rng = np.random.default_rng(42)
    base = np.zeros((H, W, 3), dtype=np.uint8)
    # Rich architectural facade pattern (arches, quoins, mullions)
    base[40:215, 55:200] = (145, 138, 128)
    cv2.rectangle(base, (55, 40), (200, 215), (60, 55, 50), 3)
    for x in range(75, 190, 28):
        cv2.rectangle(base, (x, 65), (x + 16, 120), (40, 42, 48), -1)
        cv2.rectangle(base, (x, 140), (x + 16, 195), (45, 48, 55), -1)
    cv2.circle(base, (128, 52), 14, (210, 195, 160), 3)
    noise = rng.integers(-6, 7, size=base.shape)
    clay = np.clip(base.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Synthetic painted view with +3.2 deg rotation, (+9.5, -7.2) px shift, 1.03x scale + lighting shift
    M_true = cv2.getRotationMatrix2D((W / 2.0, H / 2.0), 3.2, 1.03)
    M_true[0, 2] += 9.5
    M_true[1, 2] -= 7.2
    H_true = np.vstack([M_true, [0.0, 0.0, 1.0]]).astype(np.float64)
    # Add mild perspective keystone
    H_true[2, 0] = 6e-5
    H_true[2, 1] = -4e-5
    painted = cv2.warpPerspective(clay, H_true, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Apply warm paint color shift (domain gap between clay and painted render)
    painted = np.clip(painted.astype(np.float32) * np.array([1.08, 1.02, 0.92]) + 8.0, 0, 255).astype(np.uint8)

    mask = np.zeros((H, W), dtype=bool)
    mask[32:225, 45:210] = True
    res = register_view_homography(painted, clay, mask=mask, enable_flow=False)

    # Measure exact interior control-point reprojection error against ground-truth H_true^-1
    H_est = np.asarray(res["H"], dtype=np.float64)
    pts = np.array([[75, 65], [180, 65], [75, 190], [180, 190], [128, 128]], dtype=np.float64)
    pts_h = np.concatenate([pts, np.ones((len(pts), 1))], axis=1)
    # Forward-warp clay pts into painted via H_true, then map back via H_est
    warped_p = (H_true @ pts_h.T).T
    warped_p = warped_p[:, :2] / warped_p[:, 2:3]
    wp_h = np.concatenate([warped_p, np.ones((len(warped_p), 1))], axis=1)
    rec_p = (H_est @ wp_h.T).T
    rec_p = rec_p[:, :2] / rec_p[:, 2:3]
    mean_err_px = float(np.mean(np.linalg.norm(rec_p - pts, axis=1)))
    return {
        "accepted": bool(res.get("accepted")),
        "method": str(res.get("method", "")),
        "meanReprojErrPx": round(mean_err_px, 4),
        "pass": bool(res.get("accepted") and mean_err_px < 1.0),
    }


def evaluate_baking_suite() -> dict[str, Any]:
    """Verify >= 50% UV seam delta-E reduction for float32 sparse Screened-Poisson vs 8-bit 36-iter Jacobi."""
    from bake_v2_mrf_poisson import blend_atlas_screened_poisson_float32, unwrap_mesh_xatlas

    # 1. Verify xatlas conformal UV unwrap on a non-trivial mesh
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=1.0)
    uv_res = unwrap_mesh_xatlas(np.asarray(mesh.vertices, dtype=np.float32), np.asarray(mesh.faces, dtype=np.int32))

    # 2. Construct a 2-view seam atlas with a deliberate 30-intensity exposure step across x=64
    S = 128
    atlas = np.zeros((S, S, 3), dtype=np.float32)
    labels = np.zeros((S, S), dtype=np.int32)
    valid = np.ones((S, S), dtype=bool)
    atlas[:, :S // 2, :] = np.array([150.0, 130.0, 115.0], dtype=np.float32)
    atlas[:, S // 2:, :] = np.array([185.0, 162.0, 145.0], dtype=np.float32)
    labels[:, :S // 2] = 0
    labels[:, S // 2:] = 1

    # Legacy 8-bit 36-iteration Jacobi approximation
    jac = atlas.copy()
    seam_mask = np.zeros((S, S), dtype=bool)
    seam_mask[:, S // 2 - 1:S // 2 + 1] = True
    alpha = 0.08
    for _ in range(36):
        up = np.roll(jac, -1, axis=0)
        dn = np.roll(jac, 1, axis=0)
        lt = np.roll(jac, 1, axis=1)
        rt = np.roll(jac, -1, axis=1)
        jac = np.round((alpha * atlas + 0.25 * (up + dn + lt + rt)) / (alpha + 1.0))

    # New exact float32 sparse Screened-Poisson solver
    sp = blend_atlas_screened_poisson_float32(atlas, labels, valid, alpha=0.05)

    seam_jump_raw = float(np.mean(np.linalg.norm(atlas[:, S // 2] - atlas[:, S // 2 - 1], axis=-1)))
    seam_jump_jac = float(np.mean(np.linalg.norm(jac[:, S // 2] - jac[:, S // 2 - 1], axis=-1)))
    seam_jump_sp = float(np.mean(np.linalg.norm(sp[:, S // 2] - sp[:, S // 2 - 1], axis=-1)))
    reduction_vs_jac = 1.0 - (seam_jump_sp / max(1e-6, seam_jump_jac))

    return {
        "xatlasVerts": int(len(uv_res["uvs"])),
        "seamJumpRaw": round(seam_jump_raw, 3),
        "seamJumpJacobi8bit": round(seam_jump_jac, 3),
        "seamJumpSparseFloat32": round(seam_jump_sp, 3),
        "seamReductionVsJacobiPct": round(reduction_vs_jac * 100.0, 2),
        "pass": bool(reduction_vs_jac >= 0.50 and len(uv_res["uvs"]) >= len(mesh.vertices)),
    }


def evaluate_physics_suite() -> dict[str, Any]:
    """Verify 100% defect catch rate on concave interior floating + wall-grazing cantilever."""
    from mujoco_support_audit import audit_scene_stability

    sculptor = UniversalManifoldSculptor()
    # Concave U-shaped alcove with a floor at z=0..0.25, walls at x=+-1.2, back at y=-1.0, roof at z=2.0..2.25
    outer = trimesh.creation.box(extents=[2.8, 2.4, 2.25])
    outer.apply_translation([0.0, 0.0, 1.125])
    alcove_shell, _ = sculptor.apply_operations(outer, [
        {"op": "carve", "shape": "box", "center": [0.0, 0.35, 1.125], "extents": [2.2, 2.1, 1.75]},
    ])

    # Part 1: Properly seated crate resting flat on the alcove floor (z=0.25..0.75) -> MUST PASS
    seated = trimesh.creation.box(extents=[0.5, 0.5, 0.5])
    seated.apply_translation([-0.4, 0.0, 0.50])

    # Part 2: Planted FLOATING cube hovering inside the concave alcove void (z=1.15..1.45) -> MUST FAIL
    floating = trimesh.creation.box(extents=[0.3, 0.3, 0.3])
    floating.apply_translation([0.4, 0.1, 1.30])

    # Part 3: Planted WALL-GRAZING cantilever block barely touching inner right wall (x=1.10) at mid-height -> MUST FAIL
    cantilever = trimesh.creation.box(extents=[0.45, 0.3, 0.25])
    cantilever.apply_translation([0.88, 0.1, 1.05])

    res = audit_scene_stability(
        shell_meshes={"alcove_shell": alcove_shell},
        part_meshes={
            "seated_crate": seated,
            "planted_floating": floating,
            "planted_cantilever": cantilever,
        },
        part_metadata={
            "seated_crate": {"role": "free"},
            "planted_floating": {"role": "free"},
            "planted_cantilever": {"role": "free"},
        },
        use_coacd=True,
    )
    by_name = {p["name"]: p for p in res.get("part_reports", [])}
    seated_ok = bool(by_name.get("seated_crate", {}).get("passed", False))
    float_caught = not bool(by_name.get("planted_floating", {}).get("passed", True))
    cant_caught = not bool(by_name.get("planted_cantilever", {}).get("passed", True))
    catch_rate = (int(float_caught) + int(cant_caught)) / 2.0
    return {
        "seatedPassed": seated_ok,
        "floatingDefectCaught": float_caught,
        "cantileverDefectCaught": cant_caught,
        "defectCatchRatePct": round(catch_rate * 100.0, 1),
        "pass": bool(seated_ok and float_caught and cant_caught),
    }


def run_full_benchmark(res: int = 128, fine_voxel_m: float = 0.035) -> dict[str, Any]:
    t0 = time.perf_counter()
    domains = ["architecture", "mechanical", "concave_interior", "organic_rock", "vehicle"]
    domain_results = [evaluate_domain_geometry(d, res=res, fine_voxel_m=fine_voxel_m) for d in domains]

    mean_chamfer_cm = float(np.mean([r["chamferCm"] for r in domain_results]))
    mean_f1 = float(np.mean([r["f1"] for r in domain_results]))
    min_sep = float(np.min([r["separability"] for r in domain_results]))
    total_false_concavities = int(sum(r["falseConcavities"] for r in domain_results))
    all_watertight = all(r["sculptWatertight"] for r in domain_results)
    any_degraded = any(r["resolutionDegraded"] for r in domain_results)

    reg_res = evaluate_registration_suite()
    bake_res = evaluate_baking_suite()
    phys_res = evaluate_physics_suite()

    proof_bar = {
        "chamferLeq2_5cm": mean_chamfer_cm <= 2.5,
        "f1At5cmGeq0_85": mean_f1 >= 0.85,
        "separabilityGeq0_999": min_sep >= 0.999,
        "zeroFalseConcavities": total_false_concavities == 0,
        "noSilentResolutionCoarsening": not any_degraded,
        "allDomainsWatertight": all_watertight,
        "registrationLt1Px": reg_res["pass"],
        "uvSeamReductionGeq50Pct": bake_res["pass"],
        "physicsDefectCatch100Pct": phys_res["pass"],
    }

    return {
        "costUsd": 0.0,
        "runtimeS": round(time.perf_counter() - t0, 2),
        "summary": {
            "meanChamferCm": round(mean_chamfer_cm, 3),
            "meanF1At5cm": round(mean_f1, 4),
            "minSeparability": round(min_sep, 6),
            "totalFalseConcavities": total_false_concavities,
            "allWatertight": all_watertight,
        },
        "domains": domain_results,
        "registration": reg_res,
        "baking": bake_res,
        "physics": phys_res,
        "proofBar": proof_bar,
        "allPassed": all(proof_bar.values()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Run bundled $0 5-domain synthetic ground-truth benchmark.")
    ap.add_argument("--out", default="", help="Optional JSON output report path")
    ap.add_argument("--grid-size", type=int, default=128, help="Synthetic camera resolution (default: 128)")
    ap.add_argument("--fine-voxel", type=float, default=0.035, help="Fine TSDF voxel size in meters (default: 0.035)")
    args = ap.parse_args()

    report = run_full_benchmark(res=args.grid_size, fine_voxel_m=args.fine_voxel)
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n")
    return 0 if report["allPassed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

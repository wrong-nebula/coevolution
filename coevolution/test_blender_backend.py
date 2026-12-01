"""Zero-cost tests for the persistent Blender 5.x worker backend & delta sculptor."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import trimesh

_COEVO_DIR = Path(__file__).resolve().parent
if str(_COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(_COEVO_DIR))

from blender_backend import BlenderManifoldBackend, create_sculpt_backend, find_blender_binary
from blender_delta_sculptor import _sanitize_delta_patch, _strip_cache_control
from bake_generation import parse_glb, rasterize_atlas_gbuff
from bake_v2_mrf_poisson import preserve_existing_uvs
from sculpt_backend import UniversalManifoldSculptor

HAS_BLENDER = find_blender_binary() is not None


def test_create_sculpt_backend_fallback_and_auto():
    fb = create_sculpt_backend(prefer="python")
    assert isinstance(fb, UniversalManifoldSculptor)
    auto = create_sculpt_backend(prefer="auto")
    if HAS_BLENDER:
        assert isinstance(auto, BlenderManifoldBackend)
        auto.close()
    else:
        assert isinstance(auto, UniversalManifoldSculptor)


def test_sanitize_delta_patch_clamps_limits():
    raw = {
        "rationale": "Test clamp",
        "upsert": [
            {
                "id": "ring",
                "shape": "sds_cylinder",
                "sides": 999,
                "levels": 9,
                "radial_array": {"count": 200, "radius": 1.0},
            }
        ],
    }
    clean = _sanitize_delta_patch(raw)
    assert clean["upsert"][0]["sides"] == 48
    assert clean["upsert"][0]["levels"] == 2
    assert clean["upsert"][0]["radial_array"]["count"] == 32


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_warm_blender_worker_delta_patch_audit_snapshot_and_glb(tmp_path: Path):
    with BlenderManifoldBackend() as bk:
        assert bk.blender_version

        # 1. Build base parametric scene with mirror & radial array
        res = bk.build_scene(
            materials={
                "stone": {"rgba": [0.72, 0.70, 0.65, 1.0], "roughness": 0.8},
                "brass": {"rgba": [0.78, 0.56, 0.22, 1.0], "metallic": 0.9, "roughness": 0.28},
            },
            parts=[
                {"id": "plinth", "shape": "beveled_box", "extents": [2.4, 2.4, 0.5], "center": [0, 0, 0.25], "bevel": 0.03, "material": "stone"},
                {"id": "tower", "shape": "sds_cylinder", "radius": 0.8, "radius_top": 0.65, "height": 2.4, "center": [0, 0, 1.65], "material": "stone"},
                {
                    "id": "corbel",
                    "shape": "beveled_box",
                    "extents": [0.14, 0.22, 0.22],
                    "material": "brass",
                    "radial_array": {"count": 8, "radius": 0.68, "axis": "z", "pivot": [0, 0, 2.75]},
                },
            ],
        )
        assert res["objects_created"] == 10

        # 2. Deterministic <50ms geo-gate passes on connected watertight scene
        audit0 = bk.audit_scene()
        assert audit0["passed"] is True
        assert audit0["watertight_objects"] == audit0["objects"]
        assert audit0["connected_components"] == 1

        # 3. Save snapshot before introducing deliberate floating defect
        snap = tmp_path / "gen0.blend"
        bk.save_snapshot(snap)
        assert snap.exists()

        # 4. Inject floating part -> geo-gate MUST catch it!
        bk.patch_scene(upsert=[
            {"id": "floater", "shape": "beveled_box", "extents": [0.2, 0.2, 0.2], "center": [3.0, 0.0, 3.0], "material": "brass"},
        ])
        audit_bad = bk.audit_scene()
        assert audit_bad["passed"] is False
        assert len(audit_bad["floating_islands"]) >= 1

        # 5. Transactional rollback restores clean state
        bk.restore_snapshot(snap)
        audit_restored = bk.audit_scene()
        assert audit_restored["passed"] is True
        assert audit_restored["objects"] == audit0["objects"]

        # 6. Boolean carve + compact digest + clean GLB export
        bk.patch_scene(booleans=[
            {"target": "tower", "op": "carve", "cutter": {"shape": "beveled_box", "extents": [0.4, 0.5, 0.7], "center": [0, -0.7, 1.2]}}
        ])
        dig = bk.get_state_digest()
        assert "plinth" in dig["digest"] and "tower" in dig["digest"]

        out_glb = tmp_path / "test_tower.glb"
        exp = bk.export_glb(out_glb)
        assert out_glb.exists() and exp["glb_kb"] > 1.0
        sc = trimesh.load(str(out_glb), force="scene")
        assert len(sc.geometry) >= 10


def test_strip_cache_control_fallback():
    msgs = [
        {"role": "system", "content": [{"type": "text", "text": "sys", "cache_control": {"type": "ephemeral"}}]},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAA"}, "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "go"},
            ],
        },
    ]
    cleaned = _strip_cache_control(msgs)
    assert "cache_control" not in cleaned[0]["content"][0]
    assert "cache_control" not in cleaned[1]["content"][0]
    assert cleaned[0]["content"][0]["text"] == "sys"
    # Original input left untouched
    assert "cache_control" in msgs[0]["content"][0]


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_blender_presets_bvhtree_clipping_and_preserve_uv_bake(tmp_path: Path):
    import numpy as np
    from PIL import Image

    with BlenderManifoldBackend() as bk:
        # 1. All 6 curated gn_preset architectural/industrial detail generators produce watertight geometry
        res = bk.build_scene(
            materials={
                "slate": {"rgba": [0.22, 0.25, 0.30, 1.0], "roughness": 0.72},
                "stone": {"rgba": [0.74, 0.70, 0.64, 1.0], "roughness": 0.84},
                "iron": {"rgba": [0.18, 0.20, 0.23, 1.0], "metallic": 0.85, "roughness": 0.4},
            },
            parts=[
                {"id": "base_slab", "shape": "beveled_box", "extents": [6.5, 2.2, 0.3], "center": [0.0, 0.0, 0.15], "material": "stone"},
                {"id": "p_roof", "shape": "gn_preset", "preset": "roof_tiles", "width": 1.0, "depth": 0.9, "pitch": 0.2, "center": [-2.5, 0.0, 0.33], "material": "slate"},
                {"id": "p_seam", "shape": "gn_preset", "preset": "standing_seam", "width": 1.0, "depth": 0.9, "pitch": 0.25, "center": [-1.5, 0.0, 0.33], "material": "iron"},
                {"id": "p_ashlar", "shape": "gn_preset", "preset": "ashlar_courses", "width": 1.0, "height": 0.8, "rows": 4, "cols": 3, "center": [-0.4, 0.0, 0.68], "material": "stone"},
                {"id": "p_louver", "shape": "gn_preset", "preset": "louver_slats", "width": 0.7, "height": 0.8, "count": 6, "center": [0.7, 0.0, 0.68], "material": "iron"},
                {"id": "p_dentil", "shape": "gn_preset", "preset": "dentil_cornice", "length": 1.0, "height": 0.22, "count": 8, "center": [1.7, 0.0, 0.40], "material": "stone"},
                {"id": "p_rivet", "shape": "gn_preset", "preset": "rivet_strip", "length": 1.0, "count": 8, "center": [2.7, 0.0, 0.31], "material": "iron"},
            ],
        )
        assert res["objects_created"] == 7
        audit_p = bk.audit_scene(check_clipping=True, strict_clipping=False)
        assert audit_p["passed"] is True
        assert audit_p["watertight_objects"] == 7
        assert audit_p["connected_components"] == 1

        # 2. BVHTree clipping gate catches deep unintended interpenetration
        bk.build_scene(
            materials={"stone": {"rgba": [0.7, 0.7, 0.68, 1.0], "roughness": 0.8}},
            parts=[
                {"id": "block_a", "shape": "beveled_box", "extents": [1.0, 1.0, 1.0], "center": [0.0, 0.0, 0.5], "material": "stone"},
                {"id": "block_b", "shape": "beveled_box", "extents": [1.0, 1.0, 1.0], "center": [0.4, 0.0, 0.5], "material": "stone"},
            ],
        )
        audit_clip = bk.audit_scene(check_clipping=True, clip_depth_m=0.08, strict_clipping=True)
        assert audit_clip["passed"] is False
        assert len(audit_clip["severe_clips"]) >= 1
        assert {audit_clip["severe_clips"][0]["a"], audit_clip["severe_clips"][0]["b"]} == {"block_a", "block_b"}

        # Moving block_b to flush 0.02m seating clears severe clipping while keeping connectivity!
        bk.patch_scene(upsert=[
            {"id": "block_b", "shape": "beveled_box", "extents": [1.0, 1.0, 1.0], "center": [0.98, 0.0, 0.5], "material": "stone"},
        ])
        audit_clean = bk.audit_scene(check_clipping=True, clip_depth_m=0.08, strict_clipping=True)
        assert audit_clean["passed"] is True
        assert audit_clean["severe_clips"] == []

        # 3. Blender-native UV unwrap + Cycles AO/Normal bake + GLB export -> preserve_existing_uvs alignment check
        uv_info = bk.unwrap_uvs(angle_limit_deg=52.0, island_margin=0.015)
        assert uv_info["objects"] == 2
        glb_path = tmp_path / "uv_baked.glb"
        bk.export_glb(glb_path)
        bake_res = bk.bake_pbr_maps(tmp_path / "bakes", size=128, samples=4, margin_px=4, maps=["ao", "normal"], reuse_uv=True)
        ao_path = Path(bake_res["files"]["ao"])
        nrm_path = Path(bake_res["files"]["normal"])
        assert ao_path.is_file() and nrm_path.is_file()

        opaque_tris, _ = parse_glb(glb_path)
        assert len(opaque_tris) > 0
        assert all("uv" in t for t in opaque_tris)
        px_per_m = preserve_existing_uvs(opaque_tris, atlas_size=128)
        assert px_per_m > 5.0

        # Verify Cycles-baked AO map and rasterized GLB TEXCOORD_0 coverage align in image space (no V-flip drift!)
        _, _, cov_map, _, _ = rasterize_atlas_gbuff(opaque_tris, 128)
        ao_arr = np.asarray(Image.open(ao_path).convert("L"), dtype=np.float32) / 255.0
        nrm_arr = np.asarray(Image.open(nrm_path).convert("RGB"), dtype=np.float32) / 255.0
        assert ao_arr.shape == (128, 128) and nrm_arr.shape == (128, 128, 3)
        covered_ao = float(ao_arr[cov_map > 0].mean())
        assert covered_ao > 0.35
        # Tangent-space normal map Z (blue channel) should be strongly positive (>0.7) on covered UV islands
        assert float(nrm_arr[cov_map > 0, 2].mean()) > 0.70

        # 4. End-to-end CLI invocation of bake_v2_mrf_poisson.py --uv-mode preserve + --external-ao + --external-normal
        import json
        import subprocess

        views_dir = tmp_path / "views"
        views_dir.mkdir()
        G = 64
        # Minimal calibrated synthetic front view looking at the box pair (Y-up in glTF: Z-up [0..1] -> Y-up [0..1])
        cam_pos = np.array([0.5, 0.5, 4.0], dtype=np.float64)
        target = np.array([0.5, 0.5, 0.0], dtype=np.float64)
        f = target - cam_pos
        f /= np.linalg.norm(f)
        s = np.cross(f, np.array([0.0, 1.0, 0.0]))
        s /= np.linalg.norm(s)
        u = np.cross(s, f)
        V = np.eye(4, dtype=np.float64)
        V[0, :3], V[1, :3], V[2, :3] = s, u, -f
        V[0, 3], V[1, 3], V[2, 3] = -np.dot(s, cam_pos), -np.dot(u, cam_pos), np.dot(f, cam_pos)
        fov = np.deg2rad(45.0)
        t_fov = 1.0 / np.tan(fov * 0.5)
        near, far = 0.1, 20.0
        P = np.zeros((4, 4), dtype=np.float64)
        P[0, 0] = t_fov
        P[1, 1] = t_fov
        P[2, 2] = -(far + near) / (far - near)
        P[2, 3] = -(2.0 * far * near) / (far - near)
        P[3, 2] = -1.0

        geo_pos = np.zeros((G, G, 4), dtype=np.float32)
        geo_nrm = np.zeros((G, G, 4), dtype=np.float32)
        geo_pos[16:48, 16:48, :3] = [0.5, 0.5, 0.5]
        geo_pos[16:48, 16:48, 3] = 1.0
        geo_nrm[16:48, 16:48, :3] = [0.0, 0.0, 1.0]
        geo_nrm[16:48, 16:48, 3] = 1.0
        (views_dir / "v0_pos.bin").write_bytes(geo_pos.tobytes())
        (views_dir / "v0_nrm.bin").write_bytes(geo_nrm.tobytes())
        paint_img = np.full((G, G, 3), [180, 165, 145], dtype=np.uint8)
        paint_img[:12, :] = [230, 238, 245]
        Image.fromarray(paint_img).save(views_dir / "v0_paint.png")
        manifest = {
            "slotNames": ["stone"],
            "views": [{
                "id": "v0",
                "position": cam_pos.tolist(),
                "viewMatrix": V.flatten(order="F").tolist(),
                "projectionMatrix": P.flatten(order="F").tolist(),
                "gbuffSize": G,
                "geoPosBin": "v0_pos.bin",
                "geoNrmBin": "v0_nrm.bin",
                "painted": "v0_paint.png",
            }],
        }
        (views_dir / "views.json").write_text(json.dumps(manifest))

        bake_out = tmp_path / "bake_out"
        proc = subprocess.run(
            [
                sys.executable,
                str(_COEVO_DIR / "bake_v2_mrf_poisson.py"),
                "--glb", str(glb_path),
                "--views-dir", str(views_dir),
                "--out-dir", str(bake_out),
                "--atlas", "128",
                "--uv-mode", "preserve",
                "--external-ao", str(ao_path),
                "--external-normal", str(nrm_path),
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        bm = json.loads((bake_out / "bake.manifest.json").read_text())
        assert bm["uvMode"] == "preserve"
        assert bm["externalAo"] is True
        assert bm["externalNormal"] is True
        assert (bake_out / "projected.glb").is_file()
        assert (bake_out / "orm.png").is_file()
        assert (bake_out / "normal.png").is_file()


def test_gable_prism_clay_override_and_marso_handoff_dry_run(tmp_path: Path):
    """Verify watertight gable_prism, clay_override sheet render, readiness gate, and Marso handoff dry-run."""
    from marso_handoff import evaluate_handoff_readiness, handoff_blend_to_marso

    # 1. Readiness gate logic
    bad = evaluate_handoff_readiness(
        {"objects": 8, "watertight_objects": 7, "tris": 2000, "connected_components": 2, "severe_clips": [1, 2]},
        visual_passed=False,
        max_severe_clips=0,
    )
    assert bad.ready is False
    assert len(bad.reasons) >= 4

    good = evaluate_handoff_readiness(
        {"objects": 24, "watertight_objects": 24, "tris": 18000, "connected_components": 1, "severe_clips": []},
        visual_passed=True,
        max_severe_clips=2,
    )
    assert good.ready is True
    assert good.score == 1.0

    # 2. Live Blender test: gable_prism + glass separation + clay_override + handoff_blend_to_marso(dry_run=True)
    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials={
                "brick": {"rgba": [0.55, 0.22, 0.16, 1.0], "metallic": 0.0, "roughness": 0.85},
                "green": {"rgba": [0.15, 0.28, 0.20, 1.0], "metallic": 0.0, "roughness": 0.60},
                "deep_glass": {"rgba": [0.06, 0.10, 0.14, 1.0], "metallic": 0.1, "roughness": 0.08},
            },
            parts=[
                {"id": "wall_base", "shape": "beveled_box", "extents": [2.4, 1.8, 1.4], "center": [0.0, 0.0, 0.7], "material": "brick"},
                {"id": "gable_end", "shape": "gable_prism", "extents": [0.16, 1.8, 0.8], "center": [1.12, 0.0, 1.8], "ridge_axis": "x", "material": "green"},
                {"id": "window_glass", "shape": "beveled_box", "extents": [1.2, 0.05, 0.6], "center": [0.0, -0.90, 0.9], "material": "deep_glass"},
            ],
        )
        audit = bk.audit_scene(check_clipping=True)
        assert audit["objects"] == 3
        assert audit["watertight_objects"] == 3
        assert audit["connected_components"] == 1

        clay_png = tmp_path / "clay_2x2.png"
        r = bk.render_contact_sheet(clay_png, tile_size=128, samples=4, clay_override=True)
        assert clay_png.is_file() and r["sheet_size"] == [256, 256]

        snap_blend = tmp_path / "hybrid_ready.blend"
        bk.save_snapshot(snap_blend)

    handoff_res = handoff_blend_to_marso(
        snap_blend,
        tmp_path / "marso_dry",
        prompt="test architectural signal box",
        atlas_size=256,
        dry_run=True,
    )
    assert handoff_res["opaque_parts_joined"] == 2
    assert handoff_res["glass_parts_isolated"] == 1
    assert Path(handoff_res["atlas_png"]).is_file()


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_mesh_validity_self_intersections_and_coplanar_overlaps():
    """Verify GTR-Mesh App. E deterministic watertight, vertex-manifold, self-intersection & coplanar overlap checks."""
    from marso_handoff import evaluate_handoff_readiness

    with BlenderManifoldBackend() as bk:
        # 1. Clean single watertight box -> 0 non-manifold edges/verts, 0 self-intersections, 0 coplanar overlaps
        bk.build_scene(
            materials={"stone": {"rgba": [0.72, 0.70, 0.65, 1.0], "roughness": 0.85}},
            parts=[
                {"id": "clean_box", "shape": "beveled_box", "extents": [1.2, 1.2, 1.0], "center": [0.0, 0.0, 0.5], "material": "stone"},
            ],
        )
        audit_clean = bk.audit_scene(check_clipping=True, strict_self_intersections=True)
        assert audit_clean["passed"] is True
        assert audit_clean["non_manifold_edges"] == 0
        assert audit_clean["non_manifold_verts"] == 0
        assert audit_clean["self_intersections"] == 0
        assert audit_clean["coplanar_overlaps"] == 0
        val_clean = bk.check_mesh_validity(merge_scene=True)
        assert val_clean["is_edge_manifold"] is True
        assert val_clean["is_vertex_manifold"] is True
        assert val_clean["self_intersections"] == 0
        assert val_clean["coplanar_overlaps"] == 0

        # 2. Overlapping pier coping bars sharing identical top/bottom planes -> caught as coplanar + BVH self-intersections!
        bk.build_scene(
            materials={"coping": {"rgba": [0.76, 0.74, 0.70, 1.0], "roughness": 0.82}},
            parts=[
                {"id": "coping_x", "shape": "beveled_box", "extents": [1.4, 0.24, 0.12], "center": [0.0, 0.0, 1.0], "bevel": 0.0, "material": "coping"},
                {"id": "coping_y", "shape": "beveled_box", "extents": [0.24, 1.4, 0.12], "center": [0.0, 0.0, 1.0], "bevel": 0.0, "material": "coping"},
            ],
        )
        audit_bad = bk.audit_scene(check_clipping=True, strict_self_intersections=True)
        assert audit_bad["passed"] is False
        assert audit_bad["coplanar_overlaps"] > 0
        assert audit_bad["self_intersections"] > 0
        assert len(audit_bad["coplanar_overlap_pairs"]) >= 1
        assert {audit_bad["coplanar_overlap_pairs"][0]["a"], audit_bad["coplanar_overlap_pairs"][0]["b"]} == {"coping_x", "coping_y"}

        val_merged = bk.check_mesh_validity(merge_scene=True)
        assert val_merged["non_manifold_edges"] == 0
        assert val_merged["non_manifold_verts"] == 0
        assert val_merged["bvh_self_intersections"] > 0
        assert val_merged["coplanar_overlaps"] > 0
        assert val_merged["self_intersections"] == val_merged["bvh_self_intersections"] + val_merged["coplanar_overlaps"]

        # 3. Separating coping_y to a clean butt joint (opposite normals touching, no overlap) clears overlaps!
        bk.patch_scene(upsert=[
            {"id": "coping_y", "shape": "beveled_box", "extents": [0.24, 1.4, 0.12], "center": [0.0, 0.82, 1.0], "bevel": 0.0, "material": "coping"},
        ])
        audit_fixed = bk.audit_scene(check_clipping=True, strict_self_intersections=True)
        assert audit_fixed["passed"] is True
        assert audit_fixed["coplanar_overlaps"] == 0
        assert audit_fixed["self_intersections"] == 0

    # 4. Handoff readiness gate honors optional max_self_intersections bound
    r_fail = evaluate_handoff_readiness(
        {"objects": 16, "watertight_objects": 16, "tris": 10000, "connected_components": 1, "self_intersections": 12},
        max_self_intersections=0,
    )
    assert r_fail.ready is False
    r_ok = evaluate_handoff_readiness(
        {"objects": 16, "watertight_objects": 16, "tris": 10000, "connected_components": 1, "self_intersections": 0},
        max_self_intersections=0,
    )
    assert r_ok.ready is True


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_gtr_mesh_visibility_uv_budget_and_specular_mask_dry_run(tmp_path: Path):
    """Verify visibility-weighted UV texel budgeting, contiguous packing, EXTEND dilation, and specular mask alpha."""
    import numpy as np
    from PIL import Image
    from marso_handoff import handoff_blend_to_marso

    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials={
                "matte_brick": {"rgba": [0.54, 0.24, 0.18, 1.0], "metallic": 0.0, "roughness": 0.88},
                "glossy_brass": {"rgba": [0.82, 0.62, 0.24, 1.0], "metallic": 0.95, "roughness": 0.18},
            },
            parts=[
                {"id": "outer_masonry", "shape": "beveled_box", "extents": [2.4, 2.4, 2.0], "center": [0.0, 0.0, 1.0], "material": "matte_brick"},
                # Completely occluded interior core (never seen by any canonical exterior camera)
                {"id": "occluded_core", "shape": "beveled_box", "extents": [1.8, 1.8, 1.5], "center": [0.0, 0.0, 1.0], "material": "matte_brick"},
                # High-metallic glossy hero cap on top
                {"id": "brass_cap", "shape": "beveled_box", "extents": [1.0, 1.0, 0.3], "center": [0.0, 0.0, 2.14], "material": "glossy_brass"},
            ],
        )
        snap = tmp_path / "vis_spec_scene.blend"
        bk.save_snapshot(snap)

    res_uniform = handoff_blend_to_marso(
        snap,
        tmp_path / "dry_uniform",
        prompt="test uniform uv",
        atlas_size=256,
        visibility_uv_budget=False,
        specular_mask_alpha=True,
        dry_run=True,
    )
    res_vis = handoff_blend_to_marso(
        snap,
        tmp_path / "dry_vis",
        prompt="test visibility budgeted uv",
        atlas_size=256,
        visibility_uv_budget=True,
        cull_interior_faces=False,
        specular_mask_alpha=True,
        dry_run=True,
    )

    # Visibility budgeting reallocates UV area from occluded interior + ground underside to visible exterior
    assert res_vis["visibility_uv_budget"] is True
    assert res_uniform["visibility_uv_budget"] is False
    assert res_vis["occluded_face_pct"] > 20.0
    assert res_vis["visible_face_pct"] > 30.0
    assert res_vis["uv_coverage_pct"] > 30.0
    assert res_vis["visible_uv_coverage_pct"] > res_uniform["visible_uv_coverage_pct"]
    assert res_vis["effective_texel_density_px_per_m"] > res_uniform["effective_texel_density_px_per_m"]

    # Contiguous island packing + EXTEND pixel dilation + pre-flight validity metadata
    assert res_vis["bake_margin_px"] == 16
    assert res_vis["bake_margin_type"] == "EXTEND"
    assert res_vis["uv_angle_limit_deg"] == 66.0
    pf = res_vis["preflight_mesh_validity"]
    assert pf["non_manifold_edges"] == 0
    assert pf["non_manifold_verts"] == 0
    assert "self_intersections" in pf and "coplanar_overlaps" in pf

    # Sec. 3.3 Spatial specular mask baked into RGBA alpha channel and wired into shader
    mask_p = Path(res_vis["specular_mask_png"])
    assert mask_p.is_file()
    assert res_vis["specular_mask_wired"] is True
    im = Image.open(mask_p)
    assert im.mode == "RGBA"
    arr = np.asarray(im)
    assert arr.shape == (256, 256, 4)
    alpha = arr[:, :, 3].astype(np.float32) / 255.0
    # Glossy brass regions produce high alpha (>0.65), matte brick regions stay low (<0.20)
    assert float(alpha.max()) > 0.65
    assert float(res_vis["specular_mask_stats"]["max"]) > 0.65
    assert float(res_vis["specular_mask_stats"]["min"]) < 0.20


def test_universal_semantic_albedo_drift_guard():
    """Verify asset-agnostic Semantic Albedo Drift Guard fixes dark-recess & bleached-wood drift with zero collateral damage."""
    import numpy as np
    from marso_handoff import apply_semantic_albedo_guard

    rng = np.random.default_rng(42)
    # 256x256 semantic atlas vs 512x512 Marso albedo (tests cross-resolution nearest resize too!)
    sem = np.zeros((256, 256, 3), dtype=np.float32)
    mar = np.zeros((512, 512, 3), dtype=np.float32)

    # Quadrant 1: Recessed dark oak door (sRGB ~0.34, 0.25, 0.18) mistakenly projected as pale stone (~0.66, 0.64, 0.60) + grain
    sem[:128, :128] = [0.34, 0.25, 0.18]
    grain_q1 = rng.normal(0.0, 0.04, size=(256, 256, 1)).astype(np.float32)
    mar[:256, :256] = np.clip(np.array([0.66, 0.64, 0.60], dtype=np.float32) + grain_q1, 0.0, 1.0)

    # Quadrant 2: Warm oak deck (sRGB ~0.58, 0.48, 0.36) bleached to neutral pale grey (~0.64, 0.63, 0.61) + grain
    sem[:128, 128:] = [0.58, 0.48, 0.36]
    grain_q2 = rng.normal(0.0, 0.03, size=(256, 256, 1)).astype(np.float32)
    mar[:256, 256:] = np.clip(np.array([0.64, 0.63, 0.61], dtype=np.float32) + grain_q2, 0.0, 1.0)

    # Quadrant 3: Well-matched terracotta brick (sRGB ~0.68, 0.38, 0.28) -> must stay untouched!
    sem[128:, :128] = [0.68, 0.38, 0.28]
    mar[256:, :256] = np.clip(np.array([0.66, 0.37, 0.27], dtype=np.float32) + rng.normal(0.0, 0.02, (256, 256, 1)), 0.0, 1.0)

    # Quadrant 4: Well-matched pale limestone (sRGB ~0.78, 0.75, 0.69) -> must stay untouched!
    sem[128:, 128:] = [0.78, 0.75, 0.69]
    mar[256:, 256:] = np.clip(np.array([0.76, 0.74, 0.68], dtype=np.float32) + rng.normal(0.0, 0.02, (256, 256, 1)), 0.0, 1.0)

    out, stats = apply_semantic_albedo_guard(sem, mar)
    assert out.shape == mar.shape
    assert stats["dark_recess_pct"] > 20.0
    assert stats["bleached_warm_pct"] > 20.0

    # Q1 dark door restored to rich dark oak (lum dropped sharply from 0.64 -> <0.35, warm R-B restored)
    q1 = out[:256, :256]
    q1_lum = float((0.299 * q1[..., 0] + 0.587 * q1[..., 1] + 0.114 * q1[..., 2]).mean())
    assert q1_lum < 0.35
    assert float((q1[..., 0] - q1[..., 2]).mean()) > 0.10

    # Q2 bleached oak deck restored to warm timber (R-B restored from 0.03 -> >0.14)
    q2 = out[:256, 256:]
    assert float((q2[..., 0] - q2[..., 2]).mean()) > 0.14

    # High-frequency grain preserved on corrected Q1 (Pearson corr >= 0.90)
    g_in = grain_q1[16:-16, 16:-16, 0].ravel()
    q1_l = (0.299 * q1[..., 0] + 0.587 * q1[..., 1] + 0.114 * q1[..., 2])[16:-16, 16:-16].ravel()
    q1_hf = q1_l - q1_l.mean()
    corr = float(np.dot(g_in - g_in.mean(), q1_hf) / (np.linalg.norm(g_in - g_in.mean()) * np.linalg.norm(q1_hf) + 1e-8))
    assert corr >= 0.90

    # Q3 & Q4 well-matched brick & limestone left untouched (< 0.002 drift)
    assert float(np.abs(out[256:, :256] - mar[256:, :256]).mean()) < 0.002
    assert float(np.abs(out[256:, 256:] - mar[256:, 256:]).mean()) < 0.002

    # Modes 3 & 4: Collapsed mid-tone FDE color -> dark charcoal, and spurious orange spot on neutral black steel
    sem2 = np.zeros((128, 128, 3), dtype=np.float32)
    mar2 = np.zeros((128, 128, 3), dtype=np.float32)
    # Left half: FDE cerakote (0.56, 0.50, 0.43) mistakenly collapsed to charcoal grey (0.24, 0.24, 0.23) + grain
    sem2[:, :64] = [0.56, 0.50, 0.43]
    mar2[:, :64] = np.clip(np.array([0.24, 0.24, 0.23], dtype=np.float32) + rng.normal(0.0, 0.02, (128, 64, 1)), 0.0, 1.0)
    # Right half: Matte black anodized aluminum (0.24, 0.24, 0.25) with a spurious bright orange hallucination spot
    # AND a clean silver metallic edge highlight (achromatic -> must survive!)
    sem2[:, 64:] = [0.24, 0.24, 0.25]
    mar2[:, 64:] = [0.22, 0.22, 0.23]
    mar2[30:55, 75:100] = [0.78, 0.38, 0.12]  # spurious orange/rust spot
    mar2[92:95, 70:120] = [0.48, 0.48, 0.49]  # clean achromatic silver metallic edge wear (3px bevel)

    out2, stats2 = apply_semantic_albedo_guard(sem2, mar2)
    assert stats2["collapsed_color_pct"] > 40.0
    assert stats2["chroma_bleed_pct"] > 2.0
    # Collapsed FDE restored to warm FDE luminance (> 0.38) & warmth (R-B > 0.07)
    fde_out = out2[:, :64]
    assert float((0.299 * fde_out[..., 0] + 0.587 * fde_out[..., 1] + 0.114 * fde_out[..., 2]).mean()) > 0.38
    assert float((fde_out[..., 0] - fde_out[..., 2]).mean()) > 0.07
    # Spurious orange spot chroma crushed (< 0.08), while achromatic metallic highlight luminance stays crisp (> 0.44)
    spot = out2[30:55, 75:100]
    assert float((spot.max(axis=-1) - spot.min(axis=-1)).mean()) < 0.08
    edge = out2[92:95, 70:120]
    assert float(edge.mean()) > 0.44

    # Bidirectional Mode 3 (bleached saturated crimson livery -> pale pink/white) & Mode 4b (crushed black blotch on bright aluminum)
    sem3 = np.zeros((128, 128, 3), dtype=np.float32)
    mar3 = np.zeros((128, 128, 3), dtype=np.float32)
    # Left half: Saturated crimson livery stripe (0.83, 0.31, 0.29 sRGB) washed out to pale pinkish-white (0.84, 0.78, 0.77)
    sem3[:, :64] = [0.83, 0.31, 0.29]
    mar3[:, :64] = np.clip(np.array([0.84, 0.78, 0.77], dtype=np.float32) + rng.normal(0.0, 0.02, (128, 64, 1)), 0.0, 1.0)
    # Right half: Bright brushed aluminum skidplate (0.83, 0.84, 0.85 sRGB) with a big crushed-black oval blotch (0.10, 0.10, 0.10)
    sem3[:, 64:] = [0.83, 0.84, 0.85]
    mar3[:, 64:] = np.clip(np.array([0.82, 0.83, 0.84], dtype=np.float32) + rng.normal(0.0, 0.015, (128, 64, 1)), 0.0, 1.0)
    mar3[32:96, 76:116] = 0.10

    out3, stats3 = apply_semantic_albedo_guard(sem3, mar3)
    assert stats3["collapsed_color_pct"] > 40.0
    assert stats3["neutral_blotch_pct"] > 10.0
    # Crimson livery chroma restored (R - B > 0.35)
    red_out = out3[:, :64]
    assert float((red_out[..., 0] - red_out[..., 2]).mean()) > 0.35
    # Crushed black blotch on aluminum restored to bright metal (> 0.62)
    alu_blotch = out3[40:88, 84:108]
    assert float(alu_blotch.mean()) > 0.62


def test_universal_semantic_pbr_drift_guard():
    """Verify Semantic Metallic & Roughness Drift Guard fixes all 4 cross-class drifts while preserving HF micro-detail."""
    import numpy as np
    from marso_handoff import apply_semantic_pbr_guard

    rng = np.random.default_rng(7)
    sem_m = np.zeros((128, 128), dtype=np.float32)
    sem_r = np.zeros((128, 128), dtype=np.float32)
    mar_m = np.zeros((256, 256), dtype=np.float32)
    mar_r = np.zeros((256, 256), dtype=np.float32)

    # Q1 (TL): Matte black rubber tire (M=0.0, R=0.88) drifted metallic (0.72) & wet glossy (0.25) + micro-noise
    sem_m[:64, :64] = 0.0
    sem_r[:64, :64] = 0.88
    hf_q1 = rng.normal(0.0, 0.03, (128, 128)).astype(np.float32)
    mar_m[:128, :128] = np.clip(0.72 + hf_q1, 0.0, 1.0)
    mar_r[:128, :128] = np.clip(0.25 + hf_q1, 0.0, 1.0)

    # Q2 (TR): Polished chrome/alloy wheel (M=0.95, R=0.16) collapsed to chalky dielectric (M=0.15, R=0.82)
    sem_m[:64, 64:] = 0.95
    sem_r[:64, 64:] = 0.16
    hf_q2 = rng.normal(0.0, 0.025, (128, 128)).astype(np.float32)
    mar_m[:128, 128:] = np.clip(0.15 + hf_q2, 0.0, 1.0)
    mar_r[:128, 128:] = np.clip(0.82 + hf_q2, 0.0, 1.0)

    # Q3 (BL): Well-matched satin anodized aluminum (M=0.85, R=0.38) -> must stay untouched!
    sem_m[64:, :64] = 0.85
    sem_r[64:, :64] = 0.38
    mar_m[128:, :128] = np.clip(0.82 + rng.normal(0.0, 0.02, (128, 128)), 0.0, 1.0)
    mar_r[128:, :128] = np.clip(0.42 + rng.normal(0.0, 0.02, (128, 128)), 0.0, 1.0)

    # Q4 (BR): Well-matched matte polymer (M=0.02, R=0.78) -> must stay untouched!
    sem_m[64:, 64:] = 0.02
    sem_r[64:, 64:] = 0.78
    mar_m[128:, 128:] = np.clip(0.05 + rng.normal(0.0, 0.01, (128, 128)), 0.0, 1.0)
    mar_r[128:, 128:] = np.clip(0.75 + rng.normal(0.0, 0.02, (128, 128)), 0.0, 1.0)

    out_m, out_r, stats = apply_semantic_pbr_guard(sem_m, sem_r, mar_m, mar_r)
    assert out_m.shape == mar_m.shape and out_r.shape == mar_r.shape
    assert stats["metal_bleed_pct"] > 20.0
    assert stats["metal_collapse_pct"] > 20.0
    assert stats["matte_gloss_drift_pct"] > 20.0
    assert stats["gloss_chalk_drift_pct"] > 20.0

    # Q1 rubber: metallic crushed (< 0.18) and matte roughness restored (> 0.72)
    assert float(out_m[:128, :128].mean()) < 0.18
    assert float(out_r[:128, :128].mean()) > 0.72
    # Q2 chrome: metallic restored (> 0.76) and glossy roughness restored (< 0.30)
    assert float(out_m[:128, 128:].mean()) > 0.76
    assert float(out_r[:128, 128:].mean()) < 0.30
    # Q3 & Q4 well-matched zones untouched (< 0.002 drift)
    assert float(np.abs(out_m[128:, :128] - mar_m[128:, :128]).mean()) < 0.002
    assert float(np.abs(out_r[128:, :128] - mar_r[128:, :128]).mean()) < 0.002
    assert float(np.abs(out_m[128:, 128:] - mar_m[128:, 128:]).mean()) < 0.002
    assert float(np.abs(out_r[128:, 128:] - mar_r[128:, 128:]).mean()) < 0.002


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_strictly_interior_face_culling_preserves_crevices_and_packs_pbr(tmp_path: Path):
    """Verify backface-enclosure culling deletes buried internal solids, preserves open crevices, and packs M/R/C/w RGBA."""
    import numpy as np
    from PIL import Image
    from marso_handoff import handoff_blend_to_marso

    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials={
                "rubber": {"rgba": [0.12, 0.12, 0.13, 1.0], "metallic": 0.0, "roughness": 0.90},
                "chrome": {"rgba": [0.85, 0.86, 0.88, 1.0], "metallic": 0.96, "roughness": 0.15},
            },
            parts=[
                # Outer solid with a buried inner core completely enclosed inside it
                {"id": "outer_body", "shape": "beveled_box", "extents": [2.2, 2.2, 1.8], "center": [0.0, 0.0, 0.9], "material": "rubber"},
                {"id": "buried_core", "shape": "beveled_box", "extents": [1.4, 1.4, 1.2], "center": [0.0, 0.0, 0.9], "material": "rubber"},
                # Open recessed U-channel alcove on top (exterior air cavity -> must NOT be culled!)
                {"id": "alcove_l", "shape": "beveled_box", "extents": [0.3, 1.2, 0.6], "center": [-0.55, 0.0, 2.1], "material": "chrome"},
                {"id": "alcove_r", "shape": "beveled_box", "extents": [0.3, 1.2, 0.6], "center": [0.55, 0.0, 2.1], "material": "chrome"},
                {"id": "alcove_back", "shape": "beveled_box", "extents": [0.8, 0.25, 0.6], "center": [0.0, 0.47, 2.1], "material": "chrome"},
            ],
        )
        snap = tmp_path / "cull_pbr_scene.blend"
        bk.save_snapshot(snap)

    res_no_cull = handoff_blend_to_marso(
        snap,
        tmp_path / "no_cull",
        prompt="no cull",
        atlas_size=256,
        visibility_uv_budget=True,
        cull_interior_faces=False,
        specular_mask_alpha=True,
        dry_run=True,
    )
    res_cull = handoff_blend_to_marso(
        snap,
        tmp_path / "with_cull",
        prompt="with cull",
        atlas_size=256,
        visibility_uv_budget=True,
        cull_interior_faces=True,
        specular_mask_alpha=True,
        dry_run=True,
    )

    assert res_no_cull["culled_interior_faces"] == 0
    assert res_cull["culled_interior_faces"] > 0
    assert res_cull["culled_interior_area_pct"] > 10.0
    assert res_cull["working_polys"] < res_no_cull["working_polys"]
    assert res_cull["visible_uv_coverage_pct"] >= res_no_cull["visible_uv_coverage_pct"] - 1.0
    assert res_cull["degenerate_uv_faces"] == 0

    # Verify RGBA packing: R=Metallic (~0.96 chrome, ~0.0 rubber), G=Roughness (~0.90 rubber, ~0.15 chrome), A=w(x)
    arr = np.asarray(Image.open(res_cull["specular_mask_png"])).astype(np.float32) / 255.0
    valid = arr[:, :, 3] > 0.002
    assert float(arr[:, :, 0][valid].max()) > 0.85   # chrome metallic in R
    assert float(arr[:, :, 0][valid].min()) < 0.08   # rubber dielectric in R
    assert float(arr[:, :, 1][valid].max()) > 0.80   # rubber roughness in G
    assert float(arr[:, :, 1][valid].min()) < 0.25   # chrome roughness in G


def test_post_marso_material_drift_verifier_and_cli(tmp_path: Path):
    """Verify evaluate_marso_material_drift, $0 reapply_marso_guards(textures_only=True), and CLI subcommands."""
    import numpy as np
    from PIL import Image
    from cli import build_parser
    from marso_handoff import (
        apply_semantic_albedo_guard,
        apply_semantic_pbr_guard,
        evaluate_marso_material_drift,
        reapply_marso_guards,
    )

    # 1. Verify CLI parser exposes marso-handoff and reapply-guard with expected flags
    parser = build_parser()
    a1 = parser.parse_args(["marso-handoff", "--blend", "in.blend", "--out-dir", "out", "--prompt", "test", "--dry-run"])
    assert a1.command == "marso-handoff" and a1.dry_run is True and a1.visibility_mode == "auto"
    a2 = parser.parse_args(["reapply-guard", "--out-dir", "out", "--textures-only", "--no-rerender"])
    assert a2.command == "reapply-guard" and a2.textures_only is True and a2.no_rerender is True

    # 2. Create synthetic raw Marso drift textures (chroma bleed + bleached crimson + metal bleed + matte gloss drift)
    sem = np.zeros((128, 128, 3), dtype=np.float32)
    raw = np.zeros((128, 128, 3), dtype=np.float32)
    sem[:, :64] = [0.24, 0.24, 0.25]  # neutral charcoal
    raw[:, :64] = [0.23, 0.23, 0.24]
    raw[20:60, 10:50] = [0.80, 0.35, 0.10]  # orange bleed
    sem[:, 64:] = [0.83, 0.31, 0.29]  # crimson livery
    raw[:, 64:] = [0.84, 0.78, 0.77]  # bleached white/pink

    sem_m = np.zeros((128, 128), dtype=np.float32)
    sem_r = np.full((128, 128), 0.88, dtype=np.float32)
    raw_m = np.full((128, 128), 0.70, dtype=np.float32)  # dielectric-to-metal bleed
    raw_r = np.full((128, 128), 0.22, dtype=np.float32)  # matte-to-gloss drift

    grd_alb, _ = apply_semantic_albedo_guard(sem, raw)
    grd_m, grd_r, _ = apply_semantic_pbr_guard(sem_m, sem_r, raw_m, raw_r)
    qa = evaluate_marso_material_drift(
        sem, raw, grd_alb,
        sem_metal=sem_m, raw_metal=raw_m, guarded_metal=grd_m,
        sem_rough=sem_r, raw_rough=raw_r, guarded_rough=grd_r,
    )
    assert qa["passed"] is True
    assert qa["albedo"]["raw"]["chroma_bleed_pct"] > 5.0
    assert qa["albedo"]["guarded"]["chroma_bleed_pct"] < 1.0
    assert qa["albedo"]["raw"]["color_drift_pct"] > 30.0
    assert qa["albedo"]["guarded"]["color_drift_pct"] < 2.0
    assert qa["pbr"]["metallic"]["raw_bleed_pct"] > 80.0
    assert qa["pbr"]["metallic"]["guarded_bleed_pct"] < 1.0
    assert qa["pbr"]["roughness"]["raw_matte_gloss_pct"] > 80.0
    assert qa["pbr"]["roughness"]["guarded_matte_gloss_pct"] < 1.0

    # 3. Verify reapply_marso_guards(textures_only=True) end-to-end on disk ($0, no Blender needed)
    stage3 = tmp_path / "stage3"
    stage3.mkdir()
    Image.fromarray((sem * 255).astype(np.uint8)).save(stage3 / "coevo_basecolor_atlas.png")
    Image.fromarray((raw * 255).astype(np.uint8)).save(stage3 / "marso_albedo_raw.png")
    sp_rgba = np.zeros((128, 128, 4), dtype=np.uint8)
    sp_rgba[..., 0] = (sem_m * 255).astype(np.uint8)
    sp_rgba[..., 1] = (sem_r * 255).astype(np.uint8)
    sp_rgba[..., 3] = 20
    Image.fromarray(sp_rgba, mode="RGBA").save(stage3 / "coevo_specular_mask.png")
    Image.fromarray((raw_m * 255).astype(np.uint8), mode="L").save(stage3 / "marso_metallic_raw.png")
    Image.fromarray((raw_r * 255).astype(np.uint8), mode="L").save(stage3 / "marso_roughness_raw.png")

    res = reapply_marso_guards(stage3, textures_only=True)
    assert res["post_guard_qa_report"]["passed"] is True
    assert (stage3 / "marso_albedo.png").is_file()
    assert (stage3 / "marso_metallic.png").is_file()
    assert (stage3 / "marso_roughness.png").is_file()
    assert (stage3 / "marso_qa_report.json").is_file()

    # 4. Verify mask-normalized low-pass filtering has ZERO gutter/cross-class bleed on narrow metal islands
    # Narrow 8px chrome spoke (M=0.95, R=0.16) surrounded by 4px empty black UV gutter + wide matte rubber (M=0.0, R=0.90)
    sem_m2 = np.zeros((128, 128), dtype=np.float32)
    sem_r2 = np.full((128, 128), 0.90, dtype=np.float32)
    valid2 = np.ones((128, 128), dtype=bool)
    valid2[56:72, :] = False  # empty UV gutter
    valid2[60:68, 20:108] = True  # narrow 8px chrome spoke inside the gutter
    sem_m2[60:68, 20:108] = 0.95
    sem_r2[60:68, 20:108] = 0.16
    # Marso already got the spoke right (M=0.92, R=0.18) and rubber right (M=0.02, R=0.88), gutter=0.0
    mar_m2 = np.full((128, 128), 0.02, dtype=np.float32)
    mar_r2 = np.full((128, 128), 0.88, dtype=np.float32)
    mar_m2[~valid2] = 0.0
    mar_r2[~valid2] = 0.0
    mar_m2[60:68, 20:108] = 0.92
    mar_r2[60:68, 20:108] = 0.18
    out_m2, out_r2, st2 = apply_semantic_pbr_guard(sem_m2, sem_r2, mar_m2, mar_r2, valid_mask=valid2)
    assert st2["metal_collapse_pct"] == 0.0
    assert st2["metal_bleed_pct"] == 0.0
    assert st2["matte_gloss_drift_pct"] == 0.0
    assert st2["gloss_chalk_drift_pct"] == 0.0
    assert float(np.abs(out_m2[60:68, 20:108] - 0.92).mean()) < 0.002


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_stage2_cross_material_poke_through_gate(tmp_path: Path):
    """Verify audit_stage2_poke_through catches two-sided shell piercing while passing clean one-sided resting contacts."""
    from cli import build_parser
    from marso_handoff import audit_stage2_poke_through, evaluate_handoff_readiness

    parser = build_parser()
    a = parser.parse_args(["stage2-audit", "--blend", "in.blend", "--max-poke-throughs", "0"])
    assert a.command == "stage2-audit" and a.max_poke_throughs == 0

    mats = {
        "walnut_shell": {"rgba": [0.22, 0.10, 0.04, 1.0], "metallic": 0.0, "roughness": 0.42},
        "cognac_leather": {"rgba": [0.52, 0.22, 0.08, 1.0], "metallic": 0.0, "roughness": 0.48},
        "rubber_mount": {"rgba": [0.08, 0.08, 0.08, 1.0], "metallic": 0.0, "roughness": 0.90},
    }

    # Case A: Clean resting contact — cushion sits cleanly on top (+Z) of thin walnut shell, cylinder mount touches rear (-Z)
    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials=mats,
            parts=[
                {"id": "walnut_panel", "shape": "beveled_box", "extents": [0.80, 0.60, 0.03], "center": [0.0, 0.0, 0.50], "material": "walnut_shell"},
                {"id": "clean_cushion", "shape": "beveled_box", "extents": [0.50, 0.40, 0.10], "center": [0.0, 0.0, 0.562], "material": "cognac_leather"},
                {"id": "clean_mount", "shape": "cylinder", "radius": 0.03, "height": 0.06, "segments": 16, "center": [0.0, 0.0, 0.458], "material": "rubber_mount"},
            ],
        )
        clean_blend = tmp_path / "clean_stage2.blend"
        bk.save_snapshot(clean_blend)

    clean_audit = audit_stage2_poke_through(clean_blend)
    assert clean_audit["passed"] is True
    assert len(clean_audit["severe_poke_throughs"]) == 0
    r_clean = evaluate_handoff_readiness(clean_audit, min_objects=1, min_tris=10, max_poke_throughs=0)
    assert r_clean.ready is True

    # Case B: Severe poke-through — leather armrest pierces CLEAN THROUGH both sides of the thin walnut shell!
    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials=mats,
            parts=[
                {"id": "walnut_panel", "shape": "beveled_box", "extents": [0.80, 0.60, 0.03], "center": [0.0, 0.0, 0.50], "material": "walnut_shell"},
                {"id": "piercing_armrest", "shape": "beveled_box", "extents": [0.22, 0.36, 0.14], "center": [0.10, 0.0, 0.50], "material": "cognac_leather"},
            ],
        )
        bad_blend = tmp_path / "pierced_stage2.blend"
        bk.save_snapshot(bad_blend)

    bad_audit = audit_stage2_poke_through(bad_blend)
    assert bad_audit["passed"] is False
    assert len(bad_audit["severe_poke_throughs"]) == 1
    pt = bad_audit["severe_poke_throughs"][0]
    assert pt["two_sided_pierce"] is True
    assert {pt["part_a"], pt["part_b"]} == {"walnut_panel", "piercing_armrest"}
    r_bad = evaluate_handoff_readiness(bad_audit, min_objects=1, min_tris=10, max_poke_throughs=0)
    assert r_bad.ready is False
    assert any("poke-through" in reason for reason in r_bad.reasons)


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_gtr_mesh_dual_split_xatlas_generalization_unseen_geometries(tmp_path: Path):
    """Prove pre-xatlas dual-split visibility packing generalizes across 3 unseen architectural topologies."""
    from marso_handoff import handoff_blend_to_marso

    unseen_scenes = [
        (
            "unseen_gatehouse",
            {
                "stone": {"rgba": [0.68, 0.65, 0.58, 1.0], "roughness": 0.85},
                "slate": {"rgba": [0.24, 0.27, 0.31, 1.0], "roughness": 0.72},
            },
            [
                {"id": "plinth", "shape": "beveled_box", "extents": [5.0, 3.2, 0.6], "center": [0.0, 0.0, 0.3], "material": "stone"},
                {"id": "tower_l", "shape": "beveled_box", "extents": [1.5, 2.4, 4.2], "center": [-1.5, 0.0, 2.7], "material": "stone"},
                {"id": "tower_r", "shape": "beveled_box", "extents": [1.5, 2.4, 4.2], "center": [1.5, 0.0, 2.7], "material": "stone"},
                {"id": "bridge", "shape": "beveled_box", "extents": [2.2, 2.2, 1.6], "center": [0.0, 0.0, 3.8], "material": "stone"},
                {"id": "inner_core_l", "shape": "beveled_box", "extents": [1.0, 1.8, 3.6], "center": [-1.5, 0.0, 2.6], "material": "stone"},
                {"id": "inner_core_r", "shape": "beveled_box", "extents": [1.0, 1.8, 3.6], "center": [1.5, 0.0, 2.6], "material": "stone"},
                {"id": "roof_cap", "shape": "gable_prism", "extents": [4.8, 2.6, 1.3], "center": [0.0, 0.0, 5.45], "ridge_axis": "x", "material": "slate"},
            ],
        ),
        (
            "unseen_bell_pavilion",
            {
                "marble": {"rgba": [0.80, 0.77, 0.72, 1.0], "roughness": 0.68},
                "copper": {"rgba": [0.28, 0.54, 0.46, 1.0], "metallic": 0.65, "roughness": 0.42},
            },
            [
                {"id": "step_base", "shape": "cylinder", "radius": 2.4, "height": 0.5, "segments": 8, "center": [0.0, 0.0, 0.25], "material": "marble"},
                {"id": "drum", "shape": "cylinder", "radius": 1.8, "height": 2.6, "segments": 8, "center": [0.0, 0.0, 1.8], "material": "marble"},
                {"id": "inner_drum", "shape": "cylinder", "radius": 1.3, "height": 2.2, "segments": 8, "center": [0.0, 0.0, 1.7], "material": "marble"},
                {"id": "inner_baffle", "shape": "beveled_box", "extents": [1.4, 1.4, 1.6], "center": [0.0, 0.0, 1.6], "material": "marble"},
                {"id": "cupola", "shape": "cylinder", "radius": 1.6, "height": 1.2, "segments": 16, "center": [0.0, 0.0, 3.7], "material": "copper"},
            ],
        ),
        (
            "unseen_windmill_silo",
            {
                "stucco": {"rgba": [0.76, 0.70, 0.58, 1.0], "roughness": 0.86},
                "timber": {"rgba": [0.36, 0.24, 0.15, 1.0], "roughness": 0.78},
            },
            [
                {"id": "silo_body", "shape": "cylinder", "radius": 1.7, "height": 5.2, "segments": 16, "center": [0.0, 0.0, 2.6], "material": "stucco"},
                {"id": "silo_inner_shaft", "shape": "cylinder", "radius": 1.2, "height": 4.6, "segments": 12, "center": [0.0, 0.0, 2.5], "material": "timber"},
                {"id": "granary_wing", "shape": "beveled_box", "extents": [2.8, 2.2, 2.4], "center": [2.2, 0.0, 1.2], "material": "stucco"},
                {"id": "granary_inner", "shape": "beveled_box", "extents": [2.2, 1.6, 1.8], "center": [2.2, 0.0, 1.1], "material": "timber"},
                {"id": "granary_roof", "shape": "gable_prism", "extents": [3.0, 2.4, 1.1], "center": [2.2, 0.0, 2.95], "ridge_axis": "x", "material": "timber"},
            ],
        ),
    ]

    for scene_name, mats, parts in unseen_scenes:
        with BlenderManifoldBackend() as bk:
            bk.build_scene(materials=mats, parts=parts)
            snap = tmp_path / f"{scene_name}.blend"
            bk.save_snapshot(snap)

        res_unif = handoff_blend_to_marso(
            snap,
            tmp_path / f"{scene_name}_unif",
            prompt=f"test {scene_name}",
            atlas_size=128,
            visibility_uv_budget=False,
            specular_mask_alpha=False,
            dry_run=True,
        )
        res_dual = handoff_blend_to_marso(
            snap,
            tmp_path / f"{scene_name}_dual",
            prompt=f"test {scene_name}",
            atlas_size=128,
            visibility_uv_budget=True,
            specular_mask_alpha=False,
            dry_run=True,
        )
        assert res_dual["uv_packer"] in ("xatlas_dual_vis", "blender_convex")
        assert res_dual["visible_uv_coverage_pct"] > res_unif["visible_uv_coverage_pct"] * 1.15, (
            f"{scene_name}: expected >15% visible UV boost, got {res_dual['visible_uv_coverage_pct']}% vs {res_unif['visible_uv_coverage_pct']}%"
        )
        assert res_dual["effective_texel_density_px_per_m"] > res_unif["effective_texel_density_px_per_m"], (
            f"{scene_name}: expected higher effective density, got {res_dual['effective_texel_density_px_per_m']} vs {res_unif['effective_texel_density_px_per_m']}"
        )
        assert res_dual["preflight_mesh_validity"]["non_manifold_edges"] == 0


@pytest.mark.skipif(not HAS_BLENDER, reason="Blender binary not installed")
def test_universal_visibility_auto_detection_full_sphere_and_overhang(tmp_path: Path):
    """Verify automatic full_sphere vs ground_overhang visibility detection preserves undersides on 360 props & overhangs."""
    from marso_handoff import handoff_blend_to_marso

    # 1. Handheld 360° prop (no large flat base footprint) -> auto-detects full_sphere with ~1.0x underside density
    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials={
                "steel": {"rgba": [0.14, 0.15, 0.16, 1.0], "metallic": 0.85, "roughness": 0.35},
                "polymer": {"rgba": [0.42, 0.36, 0.27, 1.0], "metallic": 0.0, "roughness": 0.72},
            },
            parts=[
                {"id": "receiver", "shape": "beveled_box", "extents": [0.36, 0.055, 0.095], "center": [0.0, 0.0, 0.12], "material": "steel"},
                {"id": "barrel_shroud", "shape": "beveled_box", "extents": [0.32, 0.046, 0.052], "center": [0.32, 0.0, 0.13], "material": "polymer"},
                {"id": "grip", "shape": "beveled_box", "extents": [0.042, 0.032, 0.11], "center": [-0.11, 0.0, 0.03], "material": "polymer"},
                {"id": "mag", "shape": "beveled_box", "extents": [0.062, 0.028, 0.13], "center": [0.05, 0.0, 0.02], "material": "polymer"},
                # Internal bolt/core hidden inside receiver
                {"id": "internal_bolt", "shape": "beveled_box", "extents": [0.22, 0.025, 0.04], "center": [0.0, 0.0, 0.12], "material": "steel"},
            ],
        )
        prop_blend = tmp_path / "handheld_prop.blend"
        bk.save_snapshot(prop_blend)

    res_prop = handoff_blend_to_marso(
        prop_blend,
        tmp_path / "prop_handoff",
        prompt="test handheld prop full sphere",
        atlas_size=128,
        visibility_uv_budget=True,
        visibility_mode="auto",
        specular_mask_alpha=False,
        dry_run=True,
    )
    assert res_prop["visibility_mode"] == "full_sphere"
    assert res_prop["underside_texel_ratio"] >= 0.90
    assert res_prop["visible_uv_coverage_pct"] >= 45.0
    assert res_prop["degenerate_uv_faces"] == 0
    assert res_prop["preflight_mesh_validity"]["non_manifold_edges"] == 0

    # 2. Grounded bridge with elevated soffit overhang -> auto-detects ground_overhang & keeps arch soffit at ~1.0x
    with BlenderManifoldBackend() as bk:
        bk.build_scene(
            materials={"stone": {"rgba": [0.64, 0.61, 0.56, 1.0], "roughness": 0.86}},
            parts=[
                {"id": "pier_l", "shape": "beveled_box", "extents": [1.2, 2.2, 1.8], "center": [-1.8, 0.0, 0.9], "material": "stone"},
                {"id": "pier_r", "shape": "beveled_box", "extents": [1.2, 2.2, 1.8], "center": [1.8, 0.0, 0.9], "material": "stone"},
                {"id": "bridge_deck", "shape": "beveled_box", "extents": [4.8, 2.2, 0.45], "center": [0.0, 0.0, 1.95], "material": "stone"},
                {"id": "pier_core_l", "shape": "beveled_box", "extents": [0.7, 1.4, 1.2], "center": [-1.8, 0.0, 0.8], "material": "stone"},
            ],
        )
        bridge_blend = tmp_path / "grounded_bridge.blend"
        bk.save_snapshot(bridge_blend)

    res_bridge = handoff_blend_to_marso(
        bridge_blend,
        tmp_path / "bridge_handoff",
        prompt="test grounded bridge overhang",
        atlas_size=128,
        visibility_uv_budget=True,
        visibility_mode="auto",
        specular_mask_alpha=False,
        dry_run=True,
    )
    assert res_bridge["visibility_mode"] == "ground_overhang"
    assert res_bridge["underside_texel_ratio"] >= 0.90
    assert res_bridge["visible_uv_coverage_pct"] >= 45.0
    assert res_bridge["degenerate_uv_faces"] == 0
    assert res_bridge["preflight_mesh_validity"]["non_manifold_edges"] == 0

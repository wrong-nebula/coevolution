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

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
from blender_delta_sculptor import _sanitize_delta_patch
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

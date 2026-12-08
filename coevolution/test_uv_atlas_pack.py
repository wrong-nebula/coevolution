#!/usr/bin/env python3
"""Tests for the density-weighted xatlas UV atlas (`uv_atlas_pack.py`) ($0 CPU)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

COEVO_DIR = Path(__file__).resolve().parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))

pytest.importorskip("xatlas")

from uv_atlas_pack import density_weighted_atlas, main, spatial_chunks  # noqa: E402


def _shell():
    """A sphere (the facade) and, inside it, a smaller one facing in (the solidify's inner wall)."""
    import trimesh

    outer = trimesh.creation.icosphere(subdivisions=4, radius=1.0)
    inner = trimesh.creation.icosphere(subdivisions=3, radius=0.8)
    v = np.vstack([outer.vertices, inner.vertices])
    f = np.vstack([outer.faces, inner.faces[:, ::-1] + len(outer.vertices)])
    back = np.r_[np.zeros(len(outer.faces), bool), np.ones(len(inner.faces), bool)]
    return np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64), back


def _density(v, f, cuv, mask):
    area = 0.5 * np.linalg.norm(np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]), axis=1)
    t = cuv.astype(np.float64)
    uva = 0.5 * np.abs((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1]) - (t[:, 2, 0] - t[:, 0, 0]) * (t[:, 1, 1] - t[:, 0, 1]))
    return np.sqrt(uva[mask].sum() / area[mask].sum()), uva


def test_spatial_chunks_split_every_face_once_into_even_groups():
    rng = np.random.default_rng(0)
    c = rng.random((10_000, 3)) * (10.0, 3.0, 1.0)
    parts = spatial_chunks(c, 1000)
    ids = np.concatenate(parts)
    assert len(ids) == len(c) and np.array_equal(np.sort(ids), np.arange(len(c)))
    sizes = np.array([len(p) for p in parts])
    assert len(parts) >= 9 and sizes.max() <= 1.3 * sizes.min()
    assert len(spatial_chunks(c[:500], 1000)) == 1


def test_weighted_atlas_packs_tight_without_overlaps_at_the_asked_densities():
    from cage_atlas_bake import rasterize_uv

    v, f, back = _shell()
    cuv, stats = density_weighted_atlas(v, f, np.where(back, 0.25, 1.0), resolution=512, padding=2, faces_per_chunk=1500)
    assert cuv.shape == (len(f), 3, 2) and cuv.dtype == np.float32
    assert cuv.min() >= 0.0 and cuv.max() <= 1.0
    assert stats["xatlas_meshes"] > 2 and stats["faces_by_scale"] == {"0.25": int(back.sum()), "1": int((~back).sum())}
    front, uva = _density(v, f, cuv, ~back)
    rear, _ = _density(v, f, cuv, back)
    assert rear / front == pytest.approx(0.25, rel=0.05)
    # No two triangles share UV space: rasterised (one owner per texel), they cover what their areas add up to.
    R = 1024
    face_map, _ = rasterize_uv(cuv.reshape(-1, 2), np.arange(3 * len(f)).reshape(-1, 3), R)
    assert (face_map >= 0).sum() == pytest.approx(uva.sum() * R * R, rel=0.03)
    assert stats["uv_area_pct"] > 40.0


def test_unweighted_atlas_and_argument_checks():
    v, f, back = _shell()
    cuv, stats = density_weighted_atlas(v, f, resolution=256, padding=2)
    a, _ = _density(v, f, cuv, ~back)
    b, _ = _density(v, f, cuv, back)
    assert a == pytest.approx(b, rel=0.05) and list(stats["texels_per_m_by_scale"]) == ["1"]
    with pytest.raises(ValueError):
        density_weighted_atlas(v, f, np.ones(len(f) - 1))
    with pytest.raises(ValueError):
        density_weighted_atlas(v, f, np.zeros(len(f)))
    with pytest.raises(ValueError):
        density_weighted_atlas(v, f + len(v))
    empty, _ = density_weighted_atlas(v, np.zeros((0, 3), np.int64))
    assert empty.shape == (0, 3, 2)


def test_script_round_trip_as_the_blender_step_calls_it(tmp_path):
    v, f, back = _shell()
    np.savez(tmp_path / "in.npz", verts=v, faces=f, texel_scale=np.where(back, 0.5, 1.0), resolution=256, padding=2)
    assert main([str(tmp_path / "in.npz"), str(tmp_path / "out.npz")]) == 0
    with np.load(tmp_path / "out.npz") as z:
        cuv, stats = z["corner_uv"], json.loads(str(z["stats"]))
    assert cuv.shape == (len(f), 3, 2) and stats["method"] == "xatlas_density_weighted"
    assert main([]) == 2


def test_cinema_mesh_takes_a_uv_packer():
    import cli
    from sparse_tsdf_cinema import run_sparse_tsdf_cinema

    parser = cli.build_parser()
    base = ["cinema-mesh", "--ply", "a.ply", "--poses", "p.json", "--out-dir", "o"]
    a = parser.parse_args(base)
    assert a.uv_packer == "xatlas" and a.back_texel_scale == 0.25
    assert parser.parse_args(base + ["--uv-packer", "smart-project"]).uv_packer == "smart-project"
    with pytest.raises(ValueError, match="uv_packer"):
        run_sparse_tsdf_cinema("a.ply", "p.json", "o", uv_packer="lightmap")
    with pytest.raises(ValueError, match="back_texel_scale"):
        run_sparse_tsdf_cinema("a.ply", "p.json", "o", back_texel_scale=0.0)

#!/usr/bin/env python3
"""Tests for the ray-traced ambient occlusion atlas bake (`atlas_ao_bake.py`) ($0 CPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

COEVO_DIR = Path(__file__).resolve().parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))

from atlas_ao_bake import ao_direction, ao_shift, bake_ambient_occlusion, hash32  # noqa: E402
from cage_ray_bake import embree_available, jolteon_available  # noqa: E402

BACKENDS = [
    "numpy",
    pytest.param("jolteon", marks=pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")),
    pytest.param("embree", marks=pytest.mark.skipif(not embree_available(), reason="embreex not installed")),
]
needs_jolteon = pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")


def _quad(z: float, half: float, u0: float, facing_down: bool):
    """A square at height `z`, its UVs in the half of the atlas from `u0` to `u0 + 0.5`."""
    v = np.array([[-half, -half, z], [half, -half, z], [half, half, z], [-half, half, z]], dtype=np.float64)
    f = np.array([[0, 2, 1], [0, 3, 2]]) if facing_down else np.array([[0, 1, 2], [0, 2, 3]])
    uv = np.column_stack([u0 + (v[:, 0] + half) / (2 * half) * 0.5, (v[:, 1] + half) / (2 * half)])
    return v, f, uv


def _floor_and_ceiling(height: float, half: float = 2.0):
    fv, ff, fuv = _quad(0.0, half, 0.0, False)
    cv, cf, cuv = _quad(height, half, 0.5, True)
    return np.vstack([fv, cv]), np.vstack([ff, cf + 4]), np.vstack([fuv, cuv])


def _middle(ao_map: np.ndarray, u0: float) -> np.ndarray:
    """The texels of the square's middle (|x|, |y| <= 1 of half size 2), in its half of the atlas."""
    R = ao_map.shape[0]
    cols = slice(int((u0 + 0.125) * R), int((u0 + 0.375) * R))
    return ao_map[int(0.25 * R):int(0.75 * R), cols].astype(np.float64) / 255.0


def test_hash_and_directions_are_unit_cosine_weighted_and_stratified():
    assert hash32(np.array([0, 1, 2], dtype=np.uint32)).tolist() == [0, 1753845952, 3507691905]
    o1, o2 = ao_shift(np.arange(4096, dtype=np.uint32), seed=0)
    assert 0.0 <= o1.min() and o1.max() < 1.0 and abs(float(o1.mean()) - 0.5) < 0.02 and abs(float(o2.mean()) - 0.5) < 0.02
    n = np.tile(np.array([[0.0, 0.0, 1.0]], dtype=np.float32), (len(o1), 1))
    n[::2] = (0.0, 0.0, -1.0)                                   # both branches of the basis
    K = 16
    d = np.stack([ao_direction(n, o1, o2, k, K) for k in range(K)], axis=1)     # [n, K, 3]
    assert np.allclose(np.linalg.norm(d, axis=-1), 1.0, atol=1e-5)
    cos = (d * n[:, None, :]).sum(-1)
    assert cos.min() >= 0.0
    # Cosine-weighted: sin^2 of the angle to the normal is uniform, and here one per stratum.
    s2 = np.sort(1.0 - cos ** 2, axis=1)
    assert np.all(np.floor(s2 * K) == np.arange(K))


@pytest.mark.parametrize("backend", BACKENDS)
def test_floor_under_a_ceiling_matches_the_closed_form(backend):
    # Under an endless ceiling at height h a ray at angle t to the normal meets it at h / cos t, so
    # with reach D a share 1 - (h / D)^2 of cosine-weighted rays is blocked: AO = (h / D)^2.
    v, f, uv = _floor_and_ceiling(0.5)
    res = bake_ambient_occlusion(v, f, uv, atlas_size=64, rays=16, distance_m=1.0, backend=backend)
    assert res.stats["backend"] == backend and res.coverage.all()
    for u0 in (0.0, 0.5):                                       # the floor, and the ceiling looking down
        ao = _middle(res.ao_map, u0)
        assert abs(ao.mean() - 0.25) < 0.01
        assert np.abs(ao - 0.25).max() <= 1.0 / 16 + 1.0 / 255   # stratified: off by one ray at most
    # Out of reach the ceiling does not occlude at all.
    far = bake_ambient_occlusion(v, f, uv, atlas_size=32, rays=8, distance_m=0.45, backend=backend)
    assert (far.ao_map == 255).all()


@needs_jolteon
@pytest.mark.parametrize("other", BACKENDS[::2])                       # numpy and embree
def test_native_bake_matches_the_python_one_ray_for_ray(other):
    import trimesh

    # A floor with a box on it, under a ceiling: contact shadows, open areas and corners.
    v, f, uv = _floor_and_ceiling(1.2, half=2.0)
    uv[:, 1] *= 0.85                                            # room for the box's chart at the top
    box = trimesh.creation.box(extents=(0.8, 0.6, 0.7))
    tri = np.asarray(box.faces)
    bv = (np.asarray(box.vertices) + (0.3, -0.2, 0.35))[tri.reshape(-1)]      # one chart per triangle,
    bf = np.arange(len(bv)).reshape(-1, 3) + len(v)                         # in a strip along the top
    corner = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
    buv = np.concatenate([((corner + (i, 0)) / (len(tri), 1)) * (1.0, 0.12) + (0.0, 0.87) for i in range(len(tri))])
    V, F, UV = np.vstack([v, bv]), np.vstack([f, bf]), np.vstack([uv, buv])
    kw = dict(atlas_size=96, rays=16, distance_m=2.0, seed=3)
    native = bake_ambient_occlusion(V, F, UV, backend="jolteon", **kw)
    python = bake_ambient_occlusion(V, F, UV, backend=other, **kw)
    assert (native.coverage == python.coverage).all()
    diff = np.abs(native.ao_map.astype(int) - python.ao_map.astype(int))[native.coverage]
    # The same directions: a texel differs only where a ray grazes an edge, by one ray.
    assert (diff > 1).mean() < 0.002 and diff.max() <= 255 // 16 + 1
    floor = native.ao_map[int(0.3 * 96):int(0.8 * 96), :48] / 255.0
    assert floor.min() < 0.5 < floor.max()                     # the box's contact shadow is there


@pytest.mark.parametrize("backend", BACKENDS)
def test_rays_below_the_face_count_as_occluded_on_bent_smooth_normals(backend):
    import trimesh

    # A lone cube occludes nothing, but its smooth normals lean over the edges and, as in Cycles,
    # directions that would go into the face count as blocked; aimed along the faces, all is open.
    box = trimesh.creation.box(extents=(1.0, 1.0, 1.0))
    v, f = np.asarray(box.vertices, dtype=np.float64), np.asarray(box.faces, dtype=np.int64)
    v, f = v[f.reshape(-1)], np.arange(3 * len(f)).reshape(-1, 3)        # one chart per triangle
    cells = int(np.ceil(np.sqrt(len(f))))
    corner = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9]])
    uv = np.concatenate([(corner + (i % cells, i // cells)) / cells for i in range(len(f))])
    smooth = bake_ambient_occlusion(v, f, uv, atlas_size=96, rays=16, distance_m=5.0, backend=backend)
    flat = bake_ambient_occlusion(v, f, uv, atlas_size=96, rays=16, distance_m=5.0, normals="face", backend=backend)
    assert (flat.ao_map[flat.coverage] == 255).all()
    on = smooth.ao_map[smooth.coverage].astype(float) / 255
    assert 0.5 < on.mean() < 0.95 and on.min() < 0.7


@needs_jolteon
def test_seeds_change_the_noise_not_the_answer_and_runs_repeat():
    import trimesh

    v, f, uv = _floor_and_ceiling(0.8)
    box = trimesh.creation.box(extents=(1.0, 1.0, 0.5))
    V = np.vstack([v, np.asarray(box.vertices) + (0.0, 0.0, 0.25)])
    F = np.vstack([f, np.asarray(box.faces) + len(v)])
    UV = np.vstack([uv, np.full((len(box.vertices), 2), 0.999)])          # the box: off the charts that count
    kw = dict(atlas_size=64, rays=8, distance_m=1.5, backend="jolteon")
    a = bake_ambient_occlusion(V, F, UV, seed=0, **kw).ao_map
    assert (a == bake_ambient_occlusion(V, F, UV, seed=0, **kw).ao_map).all()
    b = bake_ambient_occlusion(V, F, UV, seed=1, **kw).ao_map
    floor_a, floor_b = _middle(a, 0.0), _middle(b, 0.0)
    assert (floor_a != floor_b).any() and abs(floor_a.mean() - floor_b.mean()) < 0.02


def test_argument_checks_slow_engine_refusal_and_save(tmp_path, monkeypatch):
    v, f, uv = _floor_and_ceiling(0.5)
    with pytest.raises(ValueError):
        bake_ambient_occlusion(v, f, uv[:3], atlas_size=8, backend="numpy")
    with pytest.raises(ValueError):
        bake_ambient_occlusion(v, f, uv, atlas_size=8, rays=0, backend="numpy")
    with pytest.raises(ValueError):
        bake_ambient_occlusion(v, f, uv, atlas_size=8, distance_m=0.0, backend="numpy")
    with pytest.raises(ValueError):
        bake_ambient_occlusion(v, f, uv, atlas_size=8, normals="bent", backend="numpy")

    import atlas_ao_bake
    import cage_ray_bake as crb

    monkeypatch.setattr(crb, "jolteon_available", lambda **_: False)
    monkeypatch.setattr(crb, "embree_available", lambda: False)
    monkeypatch.setattr(atlas_ao_bake, "SLOW_BACKEND_RAYS", 100)
    with pytest.raises(RuntimeError, match="native ray engine"):
        bake_ambient_occlusion(v, f, uv, atlas_size=16)
    res = bake_ambient_occlusion(v, f, uv, atlas_size=16, backend="numpy")
    path = res.save(tmp_path / "ao.png")
    from PIL import Image

    assert np.array_equal(np.asarray(Image.open(path)), res.ao_map)


def test_cinema_mesh_takes_an_ao_baker():
    import cli
    from sparse_tsdf_cinema import run_sparse_tsdf_cinema

    parser = cli.build_parser()
    base = ["cinema-mesh", "--ply", "a.ply", "--poses", "p.json", "--out-dir", "o"]
    assert parser.parse_args(base).ao_baker == "auto"
    assert parser.parse_args(base + ["--ao-baker", "cycles"]).ao_baker == "cycles"
    with pytest.raises(ValueError, match="ao_baker"):
        run_sparse_tsdf_cinema("a.ply", "p.json", "o", ao_baker="eevee")

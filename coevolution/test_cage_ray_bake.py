#!/usr/bin/env python3
"""Tests for the prototype cage-ray baker (`cage_ray_bake.py`), on both ray backends ($0 CPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

COEVO_DIR = Path(__file__).resolve().parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))

from cage_ray_bake import (  # noqa: E402
    RayScene,
    auto_ray_distance,
    cage_ray_bake,
    embree_available,
    jolteon_available,
    orientation_components,
    vote_component_winding,
)
from mesh_repair_guard import compute_signed_volume, ensure_outward_winding  # noqa: E402

NATIVE_BACKENDS = [
    pytest.param("jolteon", marks=pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")),
    pytest.param("embree", marks=pytest.mark.skipif(not embree_available(), reason="embreex not installed")),
]
BACKENDS = ["numpy", *NATIVE_BACKENDS]

RED = np.array([1.0, 0.0, 0.0], dtype=np.float32)
GREEN = np.array([0.0, 1.0, 0.0], dtype=np.float32)
BLUE = np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _box(bmin, bmax, invert: bool = False):
    x0, y0, z0 = bmin
    x1, y1, z1 = bmax
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],  # -Z
        [4, 5, 6], [4, 6, 7],  # +Z
        [0, 1, 5], [0, 5, 4],  # -Y
        [2, 3, 7], [2, 7, 6],  # +Y
        [0, 4, 7], [0, 7, 3],  # -X
        [1, 2, 6], [1, 6, 5],  # +X
    ], dtype=np.int64)
    if invert:
        faces = faces[:, [0, 2, 1]]
    return verts, faces


def _join(*meshes):
    verts, faces, base = [], [], 0
    for v, f in meshes:
        verts.append(v)
        faces.append(f + base)
        base += len(v)
    return np.vstack(verts), np.vstack(faces)


def _icosphere(subdivisions: int, radius: float = 1.0):
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


@pytest.mark.parametrize("backend", BACKENDS)
def test_thin_wall_reads_its_own_side_with_measured_distance(backend):
    """The existing thin-wall case: an inverted low poly around a 4 cm blade, no distance given."""
    hp_v, hp_f = _box((-1.0, -0.02, 0.0), (1.0, 0.02, 2.0))
    hp_cols = np.full((len(hp_f), 3), 0.5, dtype=np.float32)
    hp_cols[4:6] = RED    # -Y front
    hp_cols[6:8] = BLUE   # +Y back
    lp_v, lp_f = _box((-1.0, -0.022, 0.0), (1.0, 0.022, 2.0), invert=True)

    res = cage_ray_bake(lp_v, lp_f, hp_v, hp_f, hp_face_colors=hp_cols, backend=backend)

    assert res.backend == backend
    assert res.stats["ray_distance_auto"] is True
    assert res.stats["lp_faces_flipped"] == len(lp_f)
    assert res.hit_mask.all()
    assert np.allclose(res.baked_colors[4:6], RED, atol=1e-4)
    assert np.allclose(res.baked_colors[6:8], BLUE, atol=1e-4)
    # The distance was measured: far below the wall's thickness, within the documented clamp.
    diag = float(np.linalg.norm(hp_v.max(axis=0) - hp_v.min(axis=0)))
    assert 0.002 * diag - 1e-9 <= res.ray_distance <= 0.04


@pytest.mark.parametrize("backend", BACKENDS)
def test_winding_is_voted_per_component(backend):
    """Two separate boxes, one inside out: a whole-mesh flip cannot fix both, the vote can."""
    good = _box((0, 0, 0), (1, 1, 1))
    bad = _box((3, 0, 0), (4, 1, 1), invert=True)
    lp_v, lp_f = _join(good, bad)
    hp_v, hp_f = _join(_box((0, 0, 0), (1, 1, 1)), _box((3, 0, 0), (4, 1, 1)))

    whole = ensure_outward_winding(lp_v, lp_f).faces
    assert compute_signed_volume(lp_v, whole[:12]) * compute_signed_volume(lp_v, whole[12:]) < 0  # still disagree

    vote = vote_component_winding(lp_v, lp_f, RayScene(hp_v, hp_f, backend=backend))
    assert vote.n_components == 2
    assert vote.n_flipped_components == 1
    assert vote.n_unvoted_components == 0
    assert not vote.flipped_face_mask[:12].any() and vote.flipped_face_mask[12:].all()
    assert compute_signed_volume(lp_v, vote.faces[:12]) == pytest.approx(1.0)
    assert compute_signed_volume(lp_v, vote.faces[12:]) == pytest.approx(1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_winding_vote_fixes_faces_flipped_inside_one_shell(backend):
    """One connected box with its +Z face wound inwards (what retopology tools leave behind)."""
    v, f = _box((0, 0, 0), (1, 1, 1))
    mixed = f.copy()
    mixed[2:4] = mixed[2:4][:, [0, 2, 1]]

    n_comp, labels = orientation_components(mixed)
    assert n_comp == 2
    assert labels[2] == labels[3] and labels[2] != labels[0]

    vote = vote_component_winding(v, mixed, RayScene(v, f, backend=backend))
    assert vote.flipped_face_mask.tolist() == [False, False, True, True] + [False] * 8
    assert compute_signed_volume(v, vote.faces) == pytest.approx(1.0)


@pytest.mark.parametrize("backend", BACKENDS)
def test_other_part_exclusion_stops_a_nearby_part_printing_through(backend):
    """Two stacked plates 5 cm apart and a cage distance of 30 cm: each plate must read itself."""
    plate_a = _box((0.0, 0.0, 0.00), (1.0, 1.0, 0.10))   # green
    plate_b = _box((0.0, 0.0, 0.15), (1.0, 1.0, 0.25))   # red
    v, f = _join(plate_a, plate_b)
    cols = np.vstack([np.tile(GREEN, (12, 1)), np.tile(RED, (12, 1))]).astype(np.float32)

    guarded = cage_ray_bake(v, f, v, f, hp_face_colors=cols, ray_distance_m=0.30, backend=backend)
    assert guarded.hit_mask.all()
    assert np.allclose(guarded.baked_colors[:12], GREEN, atol=1e-4)
    assert np.allclose(guarded.baked_colors[12:], RED, atol=1e-4)
    assert guarded.stats["started_past_other_part_pct"] > 0.0
    assert np.abs(guarded.hit_offset).max() < 1e-3   # every sample found the surface it lies on

    # Without it, plate A's top (+Z, faces 2 and 3) reads plate B, and B's underside reads A.
    naive = cage_ray_bake(v, f, v, f, hp_face_colors=cols, ray_distance_m=0.30, exclude_other_parts=False, backend=backend)
    assert np.allclose(naive.baked_colors[2:4], RED, atol=1e-4)
    assert np.allclose(naive.baked_colors[12:14], GREEN, atol=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
def test_auto_ray_distance_covers_the_gap_and_respects_its_clamp(backend):
    hp_v, hp_f = _icosphere(3, radius=1.0)
    scene = RayScene(hp_v, hp_f, backend=backend)
    lp_v, lp_f = _icosphere(1, radius=0.97)
    res = cage_ray_bake(lp_v, lp_f, hp_v, hp_f, backend=backend)
    # The low poly sits 3 cm (and its flat faces a little more) inside the high poly.
    assert res.hit_mask.all()
    assert 0.03 < res.ray_distance <= 0.05 * scene.diag + 1e-9
    assert (res.hit_offset > 0).all() and res.hit_offset.max() <= res.ray_distance + 1e-6

    # Nothing within reach: the upper bound. A gap below the lower bound: the lower bound.
    far_pts = np.array([[50.0, 0.0, 0.0]])
    assert auto_ray_distance(scene, far_pts, np.array([[1.0, 0.0, 0.0]])) == pytest.approx(0.05 * scene.diag)
    on_surface = hp_v[hp_f].mean(axis=1)
    assert auto_ray_distance(scene, on_surface, scene.face_normals) == pytest.approx(0.002 * scene.diag)


def test_vertex_colours_are_interpolated_at_the_hit():
    hp_v, hp_f = _icosphere(3)
    cols = (0.5 + 0.5 * hp_v).astype(np.float32)             # colour = position, so it is linear on a face
    lp_v, lp_f = _icosphere(1, radius=0.98)
    res = cage_ray_bake(lp_v, lp_f, hp_v, hp_f, hp_vertex_colors=cols, backend="numpy")
    assert res.hit_mask.all()
    assert np.allclose(res.baked_colors, 0.5 + 0.5 * res.hit_points, atol=1e-5)


def test_explicit_samples_and_argument_checks():
    v, f = _box((0, 0, 0), (1, 1, 1))
    face_idx = np.array([2, 2, 3])
    bary = np.array([[0.6, 0.2, 0.2], [0.2, 0.6, 0.2], [0.2, 0.2, 0.6]])
    res = cage_ray_bake(v, f, v, f, sample_face_idx=face_idx, sample_bary=bary, cage_mode="face", backend="numpy")
    assert res.hit_mask.all()
    assert np.allclose(res.hit_points[:, 2], 1.0)                     # all three lie on the +Z face
    assert np.allclose(res.baked_normals, [0.0, 0.0, 1.0])
    with pytest.raises(IndexError):
        cage_ray_bake(v, f, v, f, sample_face_idx=np.array([99]), backend="numpy")
    with pytest.raises(ValueError):
        cage_ray_bake(v, f, v, f, ray_distance_m=0.0, backend="numpy")
    with pytest.raises(ValueError):
        RayScene(v, f, backend="optix")


def test_numpy_grid_path_matches_brute_force(monkeypatch):
    """Meshes above the brute-force limit go ray by ray through the grid: same answers."""
    import cage_ray_bake as crb

    v, f = _icosphere(3)
    rng = np.random.default_rng(7)
    origins = rng.normal(size=(200, 3))
    origins = 3.0 * origins / np.linalg.norm(origins, axis=1, keepdims=True)
    dirs = -origins / 3.0 + 0.2 * rng.normal(size=(200, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    brute = RayScene(v, f, backend="numpy").first_hit(origins, dirs, 10.0)
    monkeypatch.setattr(crb, "BRUTE_FORCE_MAX_FACES", 0)
    grid = RayScene(v, f, backend="numpy").first_hit(origins, dirs, 10.0)
    assert (brute[0] >= 0).sum() > 100
    assert np.array_equal(brute[0], grid[0])
    assert np.allclose(brute[1], grid[1], atol=1e-9)


@pytest.mark.parametrize("backend", NATIVE_BACKENDS)
def test_native_backends_agree_with_numpy(backend):
    hp_v, hp_f = _icosphere(4)
    lp_v, lp_f = _icosphere(2, radius=0.99)
    a = cage_ray_bake(lp_v, lp_f, hp_v, hp_f, backend="numpy")
    b = cage_ray_bake(lp_v, lp_f, hp_v, hp_f, backend=backend)
    assert b.backend == backend
    assert a.hit_mask.all() and b.hit_mask.all()
    assert a.ray_distance == pytest.approx(b.ray_distance, rel=1e-3)
    # A ray through a shared edge may name either triangle; the place it hits is the same.
    assert np.allclose(a.hit_points, b.hit_points, atol=1e-4)
    assert (a.hit_face_idx == b.hit_face_idx).mean() > 0.98


def test_repair_guard_cli_accepts_the_cage_baker():
    import cli

    args = cli.build_parser().parse_args(
        ["repair-guard", "--mesh", "m.glb", "--highpoly", "hp.obj", "--baker", "cage", "--ray-backend", "jolteon"]
    )
    assert args.baker == "cage" and args.ray_backend == "jolteon"
    assert args.ray_distance_m == 0.0 and args.no_part_exclusion is False
    assert cli.build_parser().parse_args(["repair-guard", "--mesh", "m.glb"]).baker == "two-pass"


@pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")
def test_jolteon_first_hit_matches_numpy_and_is_what_auto_picks():
    import jolteon_rays

    v, f = _icosphere(3)
    v = 40.0 * v + np.array([1000.0, -2000.0, 300.0])       # a building-sized mesh far from the origin
    rng = np.random.default_rng(3)
    origins = rng.normal(size=(5000, 3))
    origins = v.mean(axis=0) + 120.0 * origins / np.linalg.norm(origins, axis=1, keepdims=True)
    dirs = v.mean(axis=0) - origins + 15.0 * rng.normal(size=(5000, 3))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)

    ref = RayScene(v, f, backend="numpy").first_hit(origins, dirs, 400.0)
    jol = RayScene(v, f, backend="jolteon")
    got = jol.first_hit(origins, dirs, 400.0)
    assert (ref[0] >= 0).sum() > 3000
    assert np.array_equal(ref[0] >= 0, got[0] >= 0)
    hit = ref[0] >= 0
    assert (ref[0][hit] == got[0][hit]).mean() > 0.995            # an edge-on ray may name the neighbour
    assert np.allclose(ref[1][hit], got[1][hit], atol=2e-3)          # float32 in a 80 m box
    same = hit & (ref[0] == got[0])
    assert np.allclose(ref[2][same], got[2][same], atol=2e-3) and np.allclose(ref[3][same], got[3][same], atol=2e-3)

    assert RayScene(v, f).backend == "jolteon"
    assert set(jolteon_rays.library_info()) == {"jolteon_source", "jolteon_rev"}
    with pytest.raises(ValueError):                                   # a low poly in another float32 box
        jol.cage_cast_native(RayScene(v[:, ::-1].copy(), f, backend="jolteon"), origins[:4], dirs[:4], 1.0,
                             inward_frac=1.0, own_margin=0.1, max_crossings=4, max_skips=8, min_normal_dot=0.0)

#!/usr/bin/env python3
"""Tests for the prototype per-texel high-to-low atlas bake (`cage_atlas_bake.py`) ($0 CPU)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

COEVO_DIR = Path(__file__).resolve().parent
if str(COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(COEVO_DIR))

from cage_atlas_bake import (  # noqa: E402
    HighPolyTextures,
    bake_highpoly_to_atlas,
    decode_normal_map,
    encode_tangent_space,
    fill_empty_texels,
    load_textured_mesh,
    rasterize_uv,
    rasterize_uv_border,
    sample_texture,
    tangent_basis,
)
from cage_ray_bake import CageBaker, embree_available, jolteon_available  # noqa: E402

BACKENDS = [
    "numpy",
    pytest.param("jolteon", marks=pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")),
    pytest.param("embree", marks=pytest.mark.skipif(not embree_available(), reason="embreex not installed")),
]

# A unit quad in the XY plane, facing +Z, with UV = (x, y).
QUAD_V = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]])
QUAD_F = np.array([[0, 1, 2], [0, 2, 3]])
QUAD_UV = QUAD_V[:, :2].copy()


def _icosphere(subdivisions: int, radius: float = 1.0):
    import trimesh

    m = trimesh.creation.icosphere(subdivisions=subdivisions, radius=radius)
    return np.asarray(m.vertices, dtype=np.float64), np.asarray(m.faces, dtype=np.int64)


def _unwrapped_icosphere(subdivisions: int, radius: float):
    import xatlas

    v, f = _icosphere(subdivisions, radius)
    vmap, idx, uvs = xatlas.parametrize(v.astype(np.float32), f.astype(np.uint32))
    return v[vmap], idx.astype(np.int64), np.asarray(uvs, dtype=np.float64)


def test_rasterize_uv_covers_every_texel_once_with_exact_barycentrics():
    R = 16
    face_map, bary_map = rasterize_uv(QUAD_UV, QUAD_F, R)
    assert (face_map >= 0).all()                                   # two triangles tile the whole map, no gap on the diagonal
    rows, cols = np.mgrid[0:R, 0:R]
    w = np.dstack([bary_map, 1.0 - bary_map.sum(axis=-1)])
    assert (w >= -1e-6).all()
    uv = np.einsum("rck,rckx->rcx", w, QUAD_UV[QUAD_F[face_map]])
    assert np.allclose(uv[..., 0], (cols + 0.5) / R, atol=1e-6)     # u runs with the columns
    assert np.allclose(uv[..., 1], 1.0 - (rows + 0.5) / R, atol=1e-6)   # row 0 is v = 1

    # A sub-texel offset moves the samples, not the texels.
    _, shifted = rasterize_uv(QUAD_UV, QUAD_F, R, offset=(0.25, 0.75))
    w2 = np.dstack([shifted, 1.0 - shifted.sum(axis=-1)])
    uv2 = np.einsum("rck,rckx->rcx", w2, QUAD_UV[QUAD_F[rasterize_uv(QUAD_UV, QUAD_F, R, offset=(0.25, 0.75))[0]]])
    assert np.allclose(uv2[..., 0], (cols + 0.25) / R, atol=1e-6)
    assert np.allclose(uv2[..., 1], 1.0 - (rows + 0.75) / R, atol=1e-6)

    # A triangle on half the map, and one far larger than the batch size handles in one pass.
    half, _ = rasterize_uv(QUAD_UV, QUAD_F[:1], R)
    assert R * R // 2 - R <= (half >= 0).sum() <= R * R // 2 + R
    import cage_atlas_bake as cab

    big_ref, _ = rasterize_uv(QUAD_UV, QUAD_F, 64)
    old = cab.RASTER_PAIRS
    cab.RASTER_PAIRS = 300                                          # forces strips of a few rows
    try:
        big, _ = rasterize_uv(QUAD_UV, QUAD_F, 64)
    finally:
        cab.RASTER_PAIRS = old
    assert (big >= 0).all() and (big_ref >= 0).all()


def test_tangent_basis_and_encoding_round_trip_including_mirrored_uvs():
    welded = np.arange(4)
    normals = np.tile([0.0, 0.0, 1.0], (2, 3, 1))
    face_n = np.tile([0.0, 0.0, 1.0], (2, 1))
    world = np.array([[0.3, -0.2, 0.9], [-0.5, 0.4, 0.7]])
    world /= np.linalg.norm(world, axis=1, keepdims=True)

    tangents, sign = tangent_basis(QUAD_V, QUAD_F, QUAD_UV, normals, face_n, welded)
    assert np.allclose(tangents, [1.0, 0.0, 0.0]) and np.allclose(sign, 1.0)
    enc = encode_tangent_space(world, normals[:, 0], tangents[:, 0], sign)
    assert np.allclose(enc, world, atol=1e-9)                       # T = +x, B = +y, N = +z: the identity

    mirrored_uv = QUAD_UV * [-1.0, 1.0] + [1.0, 0.0]                # u runs against x
    tangents, sign = tangent_basis(QUAD_V, QUAD_F, mirrored_uv, normals, face_n, welded)
    assert np.allclose(tangents, [-1.0, 0.0, 0.0]) and np.allclose(sign, -1.0)
    enc = encode_tangent_space(world, normals[:, 0], tangents[:, 0], sign)
    bitangent = sign[:, None] * np.cross(normals[:, 0], tangents[:, 0])
    back = enc[:, :1] * tangents[:, 0] + enc[:, 1:2] * bitangent + enc[:, 2:3] * normals[:, 0]
    assert np.allclose(bitangent, [0.0, 1.0, 0.0])                  # +v is still +y
    assert np.allclose(back, world, atol=1e-9)

    # A frame without volume gives a flat normal instead of garbage.
    flat = encode_tangent_space(world[:1], normals[:1, 0], normals[:1, 0], sign[:1])
    assert np.allclose(flat, [0.0, 0.0, 1.0])


def test_fill_empty_texels_takes_the_nearest_value():
    img = np.zeros((5, 5, 3), dtype=np.float32)
    valid = np.zeros((5, 5), dtype=bool)
    img[0, 0], valid[0, 0] = 1.0, True
    img[4, 4], valid[4, 4] = 3.0, True
    out = fill_empty_texels(img, valid)
    assert out[1, 1, 0] == 1.0 and out[3, 4, 0] == 3.0 and out[0, 1, 0] == 1.0
    assert np.array_equal(fill_empty_texels(img, np.zeros((5, 5), dtype=bool)), img)   # nothing to copy from


@pytest.mark.parametrize("backend", BACKENDS)
def test_tilted_plane_bakes_the_known_normal_and_colour_the_right_way_up(backend):
    """A flat quad under a plane tilted along x: one known tangent-space normal everywhere."""
    hp_v = np.array([[-1.0, -1.0, -0.05], [2.0, -1.0, 0.25], [2.0, 2.0, 0.25], [-1.0, 2.0, -0.05]])   # z = 0.1 x + 0.05
    hp_f = np.array([[0, 1, 2], [0, 2, 3]])
    cols = np.clip(np.column_stack([hp_v[:, 1], hp_v[:, 1], hp_v[:, 1]]), -1.0, 2.0) / 3.0 + 1.0 / 3.0   # brighter towards +y

    res = bake_highpoly_to_atlas(
        QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=32, supersample=2,
        hp_vertex_colors=cols, colors_srgb=False, ray_distance_m=0.3, backend=backend,
    )
    assert res.stats["backend"] == backend
    assert res.coverage.all() and res.hit.all()
    assert res.stats["samples"] == 32 * 32 * 4
    expect = np.array([-0.1, 0.0, 1.0]) / np.linalg.norm([-0.1, 0.0, 1.0])
    got = decode_normal_map(res.normal_map)
    assert np.allclose(got, expect, atol=0.01)
    assert (res.normal_map[..., 0] < 128).all() and (np.abs(res.normal_map[..., 1].astype(int) - 128) <= 1).all()
    # Colour grows with v, and v = 1 is the top row.
    assert res.color_map[0].mean() > res.color_map[-1].mean() + 40
    assert np.abs(res.color_map[:, 0].astype(int) - res.color_map[:, -1].astype(int)).max() <= 1


@pytest.mark.parametrize("backend", BACKENDS)
def test_sphere_bake_decodes_to_the_high_polys_normals(backend):
    """Bake a fine sphere onto a coarse one; decoded through the bake's frame it must be radial."""
    lp_v, lp_f, uv = _unwrapped_icosphere(1, radius=0.97)
    hp_v, hp_f = _icosphere(4)
    R = 96 if backend == "numpy" else 256
    res = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, atlas_size=R, backend=backend)
    assert res.stats["hit_pct_of_covered"] == 100.0 and res.stats["lp_faces_flipped"] == 0

    face_map, bary_map = rasterize_uv(uv, lp_f, R)
    baker = CageBaker(lp_v, lp_f, hp_v, hp_f, backend=backend)
    corner_n = baker.position_normals[baker.welded[lp_f]]
    tangents, sign = tangent_basis(lp_v, lp_f, uv, corner_n, baker.lp_face_normals, baker.welded)
    ok = face_map >= 0
    fi = face_map[ok]
    w = np.column_stack([bary_map[ok], 1.0 - bary_map[ok].sum(axis=1)])
    n = np.einsum("nk,nkx->nx", w, corner_n[fi])
    t = np.einsum("nk,nkx->nx", w, tangents[fi])
    b = sign[fi][:, None] * np.cross(n, t)
    d = decode_normal_map(res.normal_map)[ok]
    world = d[:, :1] * t + d[:, 1:2] * b + d[:, 2:3] * n
    world /= np.linalg.norm(world, axis=1, keepdims=True)
    p = np.einsum("nk,nkx->nx", w, lp_v[lp_f[fi]])
    radial = p / np.linalg.norm(p, axis=1, keepdims=True)
    angle = np.degrees(np.arccos(np.clip((world * radial).sum(axis=1), -1.0, 1.0)))
    assert np.median(angle) < 1.5 and np.percentile(angle, 99) < 4.0   # a 1280-face sphere's facets are ~3 degrees apart
    # The smooth shading normal of a sphere is already radial, so the map itself stays close to flat.
    assert np.degrees(np.arccos(np.clip(d[:, 2], -1.0, 1.0))).max() < 4.0


@pytest.mark.parametrize("backend", BACKENDS)
def test_a_texel_half_on_the_high_poly_reads_the_high_poly_not_a_blend(backend):
    """The mean is over the samples that hit: a texel whose samples are half on the high poly
    gets its normal, not one halfway to flat; a texel with no hit stays flat."""
    edge_x = 4.5 / 8                                       # splits the two sample columns of texel column 4
    hp_v = np.array([[-1.0, -1.0, -0.05], [edge_x, -1.0, 0.1 * edge_x + 0.05 - 0.1],
                     [edge_x, 2.0, 0.1 * edge_x + 0.05 - 0.1], [-1.0, 2.0, -0.05]])
    hp_v[:, 2] = 0.1 * hp_v[:, 0] + 0.05                   # z = 0.1 x + 0.05, as in the tilted-plane test
    hp_f = np.array([[0, 1, 2], [0, 2, 3]])
    res = bake_highpoly_to_atlas(
        QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=8, supersample=2, ray_distance_m=0.3, backend=backend,
    )
    tilted = np.array([-0.1, 0.0, 1.0]) / np.linalg.norm([-0.1, 0.0, 1.0])
    got = decode_normal_map(res.normal_map)
    assert np.allclose(got[:, :5], tilted, atol=0.01)       # column 4 included: half its samples hit
    assert np.allclose(got[:, 5:], [0.0, 0.0, 1.0], atol=0.01)
    assert res.hit[:, :5].all() and not res.hit[:, 5:].any()


@pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")
@pytest.mark.parametrize("other", BACKENDS[::2])                       # numpy and embree
def test_the_native_atlas_path_matches_the_python_path(other):
    """On Jolteon rasterising, shading and accumulation run in the shim; elsewhere in NumPy.
    The maps must agree but for 8-bit rounding and samples that lie exactly on a shared edge."""
    lp_v, lp_f, uv = _unwrapped_icosphere(1, radius=0.97)
    hp_v, hp_f = _icosphere(4)
    kw = dict(atlas_size=64, supersample=2, hp_vertex_colors=0.5 + 0.5 * hp_v, colors_srgb=False, ray_distance_m=0.1)
    native = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend="jolteon", **kw)
    python = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend=other, **kw)
    assert native.stats["backend"] == "jolteon" and python.stats["backend"] == other
    assert abs(native.stats["samples"] - python.stats["samples"]) <= 0.001 * python.stats["samples"]
    assert (native.coverage != python.coverage).mean() < 0.002
    both = native.hit & python.hit
    assert both.sum() > 0.95 * python.hit.sum()
    cos = (decode_normal_map(native.normal_map) * decode_normal_map(python.normal_map)).sum(axis=-1)[both]
    angle = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
    assert np.median(angle) < 0.2 and np.percentile(angle, 99) < 1.0
    diff = np.abs(native.color_map.astype(int) - python.color_map.astype(int))[both]
    assert np.percentile(diff, 99) <= 1 and diff.max() <= 3


def test_an_open_high_poly_keeps_its_winding_and_a_huge_bake_refuses_the_slow_engine(monkeypatch):
    # A facade-like open shell whose centroid heuristic would say "inside out": it must not be turned.
    hp_v = np.array([[-1.0, -1.0, 0.05], [2.0, -1.0, 0.05], [2.0, 2.0, 0.05], [-1.0, 2.0, 0.05]])
    hp_f = np.array([[0, 1, 2], [0, 2, 3]])
    baker = CageBaker(QUAD_V, QUAD_F, hp_v, hp_f, backend="numpy")
    assert baker.winding_stats()["winding_fixed_hp"] is False
    assert np.allclose(baker.hp_scene.face_normals, [0.0, 0.0, 1.0])

    import cage_atlas_bake as cab
    import cage_ray_bake as crb

    monkeypatch.setattr(crb, "jolteon_available", lambda **_: False)
    monkeypatch.setattr(crb, "embree_available", lambda: False)
    monkeypatch.setattr(cab, "SLOW_BACKEND_SAMPLES", 100)
    with pytest.raises(RuntimeError, match="native ray engine"):
        bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=32, ray_distance_m=0.3)
    # Asked for by name, the slow engine runs.
    res = bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=32, ray_distance_m=0.3, backend="numpy")
    assert res.hit.all() and np.allclose(decode_normal_map(res.normal_map), [0.0, 0.0, 1.0], atol=0.01)


def test_argument_checks_and_saved_maps(tmp_path):
    hp_v, hp_f = QUAD_V + [0.0, 0.0, 0.02], QUAD_F
    with pytest.raises(ValueError):
        bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV[:3], hp_v, hp_f, atlas_size=8, backend="numpy")
    with pytest.raises(ValueError):
        bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=8, hp_normals="bent", backend="numpy")
    with pytest.raises(ValueError):
        bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=8, supersample=0, backend="numpy")
    res = bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=8, ray_distance_m=0.1, backend="numpy")
    written = res.save(tmp_path, "t")
    assert set(written) == {"normal", "hit_mask"} and all(Path(p).exists() for p in written.values())


def test_cli_and_cinema_mesh_accept_the_cage_normal_baker():
    import cli

    parser = cli.build_parser()
    a = parser.parse_args(["cinema-mesh", "--ply", "a.ply", "--poses", "p.json", "--out-dir", "o", "--normal-baker", "cage"])
    assert a.normal_baker == "cage" and a.normal_supersample == 2
    assert parser.parse_args(["cinema-mesh", "--ply", "a.ply", "--poses", "p.json", "--out-dir", "o"]).normal_baker == "cycles"
    b = parser.parse_args(["hp-bake", "--lowpoly", "lp.glb", "--highpoly", "hp.ply", "--out-dir", "o", "--atlas", "4096"])
    assert b.command == "hp-bake" and b.atlas == 4096 and b.supersample == 2 and b.ray_backend == "auto"

    from sparse_tsdf_cinema import run_sparse_tsdf_cinema

    with pytest.raises(ValueError, match="normal_baker"):
        run_sparse_tsdf_cinema("a.ply", "p.json", "o", normal_baker="eevee")


# ---------------------------------------------------------------------------
# Conservative borders
# ---------------------------------------------------------------------------


def _native_border(uv, faces, R, covered):
    import ctypes

    import jolteon_rays

    lib = jolteon_rays.load_library(allow_network=False)
    tris = np.ascontiguousarray(np.stack([(uv[:, 0] * R)[faces], ((1.0 - uv[:, 1]) * R)[faces]], axis=2).reshape(len(faces), 6))
    face = np.full(R * R, -1, dtype=np.int32)
    dist2 = np.full(R * R, np.inf)
    w = np.zeros((R * R, 2), dtype=np.float32)
    cov = np.ascontiguousarray(covered.reshape(-1), dtype=np.uint8)
    P = ctypes.POINTER
    lib.jr_raster_border(tris.ctypes.data_as(P(ctypes.c_double)), len(faces), R, cov.ctypes.data_as(P(ctypes.c_uint8)),
                         face.ctypes.data_as(P(ctypes.c_int32)), dist2.ctypes.data_as(P(ctypes.c_double)), w.ctypes.data_as(P(ctypes.c_float)))
    tex = np.flatnonzero(face >= 0)
    return tex, face[tex], w[tex]


def test_border_texels_are_exactly_those_a_triangle_overlaps_without_a_sample():
    # A quad over UV [0.2, 0.8]^2 in an 8 px atlas: texel centres 2..5 lie inside, the ring 1..6 only overlaps.
    uv = 0.2 + 0.6 * QUAD_UV
    face_map, _ = rasterize_uv(uv, QUAD_F, 8)
    covered = face_map >= 0
    assert covered[2:6, 2:6].all() and covered.sum() == 16
    tex, face, w = rasterize_uv_border(uv, QUAD_F, 8, covered)
    ring = np.zeros((8, 8), dtype=bool)
    ring[1:7, 1:7] = True
    ring[2:6, 2:6] = False
    assert np.array_equal(np.sort(tex), np.flatnonzero(ring))
    assert (np.diff(face) >= 0).all()                                   # sorted by face, for the ray engine
    # The sample is the triangle's point nearest the texel centre: on the island's edge.
    pts = np.einsum("nk,nkx->nx", np.column_stack([w, 1.0 - w.sum(axis=1)]), uv[QUAD_F[face]])
    rows, cols = np.divmod(tex, 8)
    centre = np.column_stack([(cols + 0.5) / 8, 1.0 - (rows + 0.5) / 8])
    assert np.allclose(pts, np.clip(centre, 0.2, 0.8), atol=1e-6)


@pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")
def test_native_border_rasteriser_matches_numpy():
    _, lp_f, uv = _unwrapped_icosphere(2, radius=1.0)
    for R in (64, 257):
        face_map, _ = rasterize_uv(uv, lp_f, R)
        covered = face_map >= 0
        t_np, f_np, w_np = rasterize_uv_border(uv, lp_f, R, covered)
        t_rs, f_rs, w_rs = _native_border(uv, lp_f, R, covered)
        order = np.argsort(t_np)
        t_np, f_np, w_np = t_np[order], f_np[order], w_np[order]
        assert len(t_np) > 0 and np.array_equal(t_np, t_rs)
        assert (f_np == f_rs).mean() > 0.999
        same = f_np == f_rs
        assert np.allclose(w_np[same], w_rs[same], atol=1e-5)


@pytest.mark.parametrize("backend", BACKENDS)
def test_conservative_border_texels_read_the_island_edge_not_the_fill(backend):
    """Colour grows with x; the border column left of the island must read x = 0 (the island's
    edge), where the fill would copy its neighbour column's x = 0.1875."""
    uv = 0.2 + 0.6 * QUAD_UV
    hp_v = np.array([[-1.0, -1.0, 0.05], [2.0, -1.0, 0.05], [2.0, 2.0, 0.05], [-1.0, 2.0, 0.05]])
    hp_f = np.array([[0, 1, 2], [0, 2, 3]])
    cols = np.column_stack([(hp_v[:, 0] + 1.0) / 3.0] * 3)             # 0..1 over x in -1..2, linear in x
    kw = dict(atlas_size=8, ray_distance_m=0.3, backend=backend, hp_vertex_colors=cols, colors_srgb=False)
    plain = bake_highpoly_to_atlas(QUAD_V, QUAD_F, uv, hp_v, hp_f, conservative=False, **kw)
    cons = bake_highpoly_to_atlas(QUAD_V, QUAD_F, uv, hp_v, hp_f, **kw)
    assert plain.stats["border_texels"] == 0 and cons.stats["border_texels"] == 20
    assert not plain.coverage[3, 1] and cons.coverage[3, 1] and cons.hit[3, 1]
    expect_edge = 255 * (0.0 + 1.0) / 3.0                              # x = 0
    expect_col2 = 255 * (0.1875 + 1.0) / 3.0
    assert abs(int(cons.color_map[3, 1, 0]) - expect_edge) <= 1
    assert abs(int(plain.color_map[3, 1, 0]) - expect_col2) <= 1      # what the fill gave before


# ---------------------------------------------------------------------------
# High-poly textures
# ---------------------------------------------------------------------------


def test_sample_texture_is_bilinear_wraps_and_filters_srgb_in_linear_light():
    img = np.array([[[0, 0, 0], [255, 255, 255]]], dtype=np.uint8)        # 1 x 2: black | white
    mid = sample_texture(img, [[0.5, 0.5]])                                # between the two texel centres
    assert np.allclose(mid, 0.5, atol=1e-6)
    assert np.allclose(sample_texture(img, [[0.25, 0.5]]), 0.0) and np.allclose(sample_texture(img, [[0.75, 0.5]]), 1.0)
    assert np.allclose(sample_texture(img, [[1.25, 7.5]]), 0.0)            # repeat
    assert np.allclose(sample_texture(img, [[0.0, 0.5]]), 0.5)             # wraps across the edge
    lin = sample_texture(img, [[0.5, 0.5]], srgb=True)
    assert np.allclose(lin, 0.5, atol=1e-6)                                # linear mix of black and white is 0.5 ...
    grey = np.full((1, 2, 3), 128, dtype=np.uint8)
    assert np.allclose(sample_texture(grey, [[0.3, 0.5]], srgb=True), (128 / 255 + 0.055) ** 2.4 / 1.055 ** 2.4, atol=1e-5)
    rgba = np.zeros((2, 2, 4), dtype=np.uint8)
    rgba[..., 3] = 128
    assert np.allclose(sample_texture(rgba, [[0.5, 0.5]], srgb=True)[:, 3], 128 / 255)  # alpha is not converted


def _hp_plane(z=0.05):
    v = np.array([[-1.0, -1.0, z], [2.0, -1.0, z], [2.0, 2.0, z], [-1.0, 2.0, z]])
    return v, np.array([[0, 1, 2], [0, 2, 3]])


@pytest.mark.parametrize("backend", BACKENDS)
def test_base_color_texture_is_resampled_onto_the_atlas(backend):
    hp_v, hp_f = _hp_plane()
    hp_uv = hp_v[:, :2].copy()                                         # the same UVs as the low poly where they overlap
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, size=(16, 16, 3), dtype=np.uint8)
    tex = HighPolyTextures(uvs=hp_uv, maps={"base_color": [img]})
    res = bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, atlas_size=16, ray_distance_m=0.3,
                                 backend=backend, hp_textures=tex)
    assert res.stats["hp_maps"] == ["base_color"] and set(res.maps) == {"base_color"}
    rows, cols = np.mgrid[0:16, 0:16]
    centres = np.column_stack([((cols + 0.5) / 16).ravel(), (1.0 - (rows + 0.5) / 16).ravel()])
    expect = np.rint(255 * np.clip(_srgb_encode(sample_texture(img, centres, srgb=True)), 0, 1)).reshape(16, 16, 3)
    assert np.abs(res.maps["base_color"].astype(int) - expect).max() <= 1


def _srgb_encode(c):
    c = np.clip(c, 0.0, 1.0)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * c ** (1.0 / 2.4) - 0.055)


@pytest.mark.parametrize("backend", BACKENDS)
def test_high_poly_normal_map_goes_through_its_own_tangent_frame(backend):
    """A constant tangent-space normal (0.3, 0, 0.954) on a plane whose u runs along +y: in the
    world it leans towards +y, which is +v (green) in the low poly's frame."""
    hp_v, hp_f = _hp_plane()
    tsn = np.array([0.3, 0.0, np.sqrt(1 - 0.09)])
    nm = np.tile(np.rint((tsn * 0.5 + 0.5) * 255).astype(np.uint8), (4, 4, 1))
    straight = HighPolyTextures(uvs=hp_v[:, :2].copy(), maps={"normal": [nm]})
    turned = HighPolyTextures(uvs=np.column_stack([hp_v[:, 1], 1.0 - hp_v[:, 0]]), maps={"normal": [nm]})
    kw = dict(atlas_size=8, ray_distance_m=0.3, backend=backend)
    a = decode_normal_map(bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, hp_textures=straight, **kw).normal_map)
    res = bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, hp_textures=turned, **kw)
    b = decode_normal_map(res.normal_map)
    assert res.stats["hp_normal_map"] and res.maps == {}
    assert np.allclose(a, tsn, atol=0.012)
    assert np.allclose(b, [0.0, 0.3, tsn[2]], atol=0.012)
    green_down = HighPolyTextures(uvs=turned.uvs, maps={"normal": [nm]}, normal_green_down=True)
    c = decode_normal_map(bake_highpoly_to_atlas(QUAD_V, QUAD_F, QUAD_UV, hp_v, hp_f, hp_textures=green_down, **kw).normal_map)
    assert np.allclose(c, b, atol=0.012)                               # its green is 0: nothing to flip


@pytest.mark.parametrize("backend", BACKENDS)
def test_textured_glb_with_two_materials_through_the_loader_and_cli(tmp_path, backend):
    import trimesh
    from PIL import Image
    from trimesh.visual import TextureVisuals
    from trimesh.visual.material import PBRMaterial

    import cli

    # High poly: two halves of a plane, x < 0.5 with a red texture (and metallic-roughness), x > 0.5 blue by factor.
    def half(x0, x1, material):
        v = np.array([[x0, -1.0, 0.05], [x1, -1.0, 0.05], [x1, 2.0, 0.05], [x0, 2.0, 0.05]])
        m = trimesh.Trimesh(v, [[0, 1, 2], [0, 2, 3]], process=False)
        m.visual = TextureVisuals(uv=v[:, :2] * 0.25 + 0.5, material=material)
        return m

    red = Image.fromarray(np.full((4, 4, 3), (200, 20, 20), dtype=np.uint8))
    mr = Image.fromarray(np.full((4, 4, 3), (0, 128, 255), dtype=np.uint8))
    left = half(-1.0, 0.5, PBRMaterial(baseColorTexture=red, metallicRoughnessTexture=mr))
    right = half(0.5, 2.0, PBRMaterial(baseColorFactor=[0.1, 0.2, 0.9, 1.0]))
    hp_path = tmp_path / "hp.glb"
    trimesh.Scene([left, right]).export(hp_path)
    loaded = load_textured_mesh(hp_path)
    tex = loaded["textures"]
    assert tex is not None and set(tex.maps) == {"base_color", "metallic_roughness"}
    assert len(np.unique(tex.face_material)) == 2

    lp = trimesh.Trimesh(QUAD_V, QUAD_F, process=False)
    lp.visual = TextureVisuals(uv=QUAD_UV)
    lp_path = tmp_path / "lp.glb"
    lp.export(lp_path)
    out = tmp_path / "out"
    rc = cli.main(["hp-bake", "--lowpoly", str(lp_path), "--highpoly", str(hp_path), "--out-dir", str(out),
                   "--atlas", "16", "--supersample", "1", "--ray-distance-m", "0.3", "--ray-backend", backend])
    assert rc == 0
    base = np.asarray(Image.open(out / "bake_base_color.png").convert("RGBA"))
    assert np.abs(base[8, 2, :3].astype(int) - (200, 20, 20)).max() <= 2          # x = 0.16: red texture
    blue = np.rint(255 * _srgb_encode(np.array([0.1, 0.2, 0.9])))                    # the factor is linear
    assert np.abs(base[8, 13, :3].astype(int) - blue).max() <= 2                   # x = 0.84: blue factor
    mrm = np.asarray(Image.open(out / "bake_metallic_roughness.png").convert("RGB"))
    assert np.abs(mrm[8, 2].astype(int) - (0, 128, 255)).max() <= 1
    assert np.abs(mrm[8, 13].astype(int) - 255).max() <= 1                       # no texture, factors 1: white
    assert (out / "bake_normal.png").exists() and (out / "bake_hit_mask.png").exists()


@pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")
@pytest.mark.parametrize("other", BACKENDS[::2])                       # numpy and embree
def test_textured_high_poly_bakes_the_same_on_the_native_and_python_paths(other):
    from scipy.ndimage import gaussian_filter

    lp_v, lp_f, uv = _unwrapped_icosphere(1, radius=0.97)
    hp_v, hp_f, hp_uv = _unwrapped_icosphere(3, radius=1.0)
    # The high poly subdivides the low poly's sphere, so cage rays from low-poly edges would land
    # exactly on high-poly edges, where the engines may pick either face; across a UV seam of this
    # random (not seam-matched) texture that is another colour. Turned, no edges coincide.
    from scipy.spatial.transform import Rotation

    hp_v = hp_v @ Rotation.from_euler("xyz", [0.3, 0.7, 1.1]).as_matrix().T
    rng = np.random.default_rng(7)
    base = (255 * gaussian_filter(rng.random((64, 64, 3)), (3, 3, 0)) / 1.0).clip(0, 255).astype(np.uint8)
    tilt = gaussian_filter(rng.normal(size=(64, 64, 2)), (4, 4, 0)) * 3.0
    tsn = np.dstack([tilt, np.ones((64, 64))])
    tsn /= np.linalg.norm(tsn, axis=2, keepdims=True)
    nm = np.rint((tsn * 0.5 + 0.5) * 255).astype(np.uint8)
    tex = HighPolyTextures(uvs=hp_uv, maps={"base_color": [base], "normal": [nm]})
    kw = dict(atlas_size=64, supersample=2, ray_distance_m=0.1, hp_textures=tex)
    native = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend="jolteon", **kw)
    python = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend=other, **kw)
    assert native.stats["hp_normal_map"] and native.stats["hp_maps"] == ["base_color"]
    assert native.stats["texture_shading"] == "jolteon" and python.stats["texture_shading"] == "numpy"
    both = native.hit & python.hit
    assert both.sum() > 0.95 * python.hit.sum()
    cos = (decode_normal_map(native.normal_map) * decode_normal_map(python.normal_map)).sum(axis=-1)[both]
    assert np.percentile(np.degrees(np.arccos(np.clip(cos, -1, 1))), 99) < 1.0
    diff = np.abs(native.maps["base_color"].astype(int) - python.maps["base_color"].astype(int))[both]
    assert np.percentile(diff, 99) <= 1 and diff.max() <= 4
    # The normal map made a difference: the bake is not just the sphere's own normals.
    plain = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend="jolteon", **{**kw, "hp_textures": None})
    moved = (decode_normal_map(native.normal_map) * decode_normal_map(plain.normal_map)).sum(axis=-1)[both]
    assert np.degrees(np.arccos(np.clip(moved, -1, 1))).mean() > 5.0


@pytest.mark.skipif(not jolteon_available(), reason="no local Jolteon checkout or cargo")
def test_float_textures_fall_back_to_numpy_shading_with_the_same_result():
    lp_v, lp_f, uv = _unwrapped_icosphere(1, radius=0.97)
    hp_v, hp_f, hp_uv = _unwrapped_icosphere(2, radius=1.0)
    ramp = np.dstack([*np.meshgrid(np.linspace(0, 1, 32), np.linspace(1, 0, 32)), np.full((32, 32), 0.5)])
    kw = dict(atlas_size=32, ray_distance_m=0.1, bake_normals=False)
    as_float = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend="jolteon", **kw,
                                      hp_textures=HighPolyTextures(uvs=hp_uv, maps={"base_color": [ramp.astype(np.float32)]}, srgb=frozenset()))
    as_bytes = bake_highpoly_to_atlas(lp_v, lp_f, uv, hp_v, hp_f, backend="jolteon", **kw,
                                      hp_textures=HighPolyTextures(uvs=hp_uv, maps={"base_color": [np.rint(ramp * 255).astype(np.uint8)]}, srgb=frozenset()))
    assert as_float.stats["texture_shading"] == "numpy" and as_bytes.stats["texture_shading"] == "jolteon"
    diff = np.abs(as_float.maps["base_color"].astype(int) - as_bytes.maps["base_color"].astype(int))[as_float.hit]
    assert diff.max() <= 1

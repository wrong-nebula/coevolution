"""$0 checks for the pure helpers of nb3_cgi_eval: AO sampling, the normal-map colour contract given to
NB3, material decoding against the prompt's legend, and the registration used to score render-from-normals."""
from __future__ import annotations

import json

import numpy as np
import pytest

from nb3_cgi_eval import CGI_DIR, EMPTY_RGB, decode_materials, fft_shift, hemisphere_dirs, normals_png, warp


def test_hemisphere_dirs_are_cosine_weighted_unit_vectors():
    d = hemisphere_dirs(4096)
    assert np.allclose(np.linalg.norm(d, axis=1), 1, atol=1e-9)
    assert (d[:, 2] > 0).all()
    assert d[:, 2].mean() == pytest.approx(2 / 3, abs=0.01)  # E[cos theta] of a cosine-weighted hemisphere
    assert np.abs(d[:, :2].mean(0)).max() < 0.01


def test_normals_png_matches_prompt_contract():
    # camera axes = world axes (OpenCV: +z forward, +y down); a wall facing the camera has world normal -z
    nw = np.array([[0, 0, -1.0], [1, 0, 0], [0, -1, 0], [0, 0, -1.0]])
    hit = np.array([True, True, True, False])
    rgb = np.asarray(normals_png(nw, np.eye(3), hit, 1, 4))[0]
    assert tuple(rgb[0]) == (128, 128, 255)   # facing the camera: (0, 0, 1) in OpenGL
    assert tuple(rgb[1]) == (0, 128, 128)     # pointing right: nx = 1 -> R = 0
    assert tuple(rgb[2]) == (128, 255, 128)   # pointing up (OpenCV -y): ny = 1 -> G = 255
    assert tuple(rgb[3]) == EMPTY_RGB


def test_decode_materials_against_the_prompt_legend():
    legend = json.loads((CGI_DIR / "prompts.json").read_text())["material_legend"]
    pal = np.array([e["rgb"] for e in legend], np.int16)
    noisy = np.clip(pal + np.array([9, -7, 5], np.int16), 0, 255).astype(np.uint8)  # JPEG-like drift
    idx, dist = decode_materials(np.stack([pal.astype(np.uint8), noisy])[None], legend)
    assert (idx[0, 0] == np.arange(len(legend))).all()
    assert (idx[0, 1] == np.arange(len(legend))).all()
    assert dist[0, 0].max() == 0 and dist[0, 1].max() < 15


def test_registration_recovers_scale_and_shift():
    rng = np.random.default_rng(0)
    from scipy import ndimage
    a = ndimage.gaussian_filter(rng.random((96, 160)).astype(np.float32), 2)
    assert np.allclose(warp(a, 1, 1, 0, 0), a, atol=1e-5)
    b = warp(a, 1.0, 1.0, 7, -5)            # content moves 7 px right, 5 px up
    dy, dx = fft_shift(a, b)
    assert (dy, dx) == (-5, 7)

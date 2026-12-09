"""$0 checks for the Nano Banana 3 decoders and the depth scoring in nb3_perception_eval.

The expected values come from the prompts themselves (the metre stops of the depth colormaps, the
anchor colours of the normal map), so these tests catch a decoder drifting from its prompt."""
from __future__ import annotations

import numpy as np
import pytest

import nb3_decoders as nb
from nb3_perception_eval import CLASSES, depth_stats, task_prompts


def _px(*rgb):
    return np.array([rgb], np.uint8).reshape(1, 1, 3)


@pytest.mark.parametrize("rgb,metres", [
    ((0, 0, 0), 0.0),
    ((255, 0, 0), 0.80),     # red
    ((255, 128, 0), 1.28),   # orange, mid red -> yellow
    ((255, 255, 0), 1.83),   # yellow
    ((0, 255, 0), 3.23),     # green
    ((0, 255, 255), 5.28),   # cyan
    ((0, 0, 255), 8.71),     # blue
    ((128, 0, 255), 11.6),   # violet, mid blue -> magenta
    ((255, 0, 255), 16.5),   # magenta
])
@pytest.mark.parametrize("depth_scale", [1.0, 10.0])
def test_hilbert_depth_matches_prompt_stops(rgb, metres, depth_scale):
    d, w, off = nb.decode_hilbert_depth(_px(*rgb), depth_scale=depth_scale)
    assert off[0, 0] < 0.02
    assert d[0, 0] == pytest.approx(metres * depth_scale, rel=0.01, abs=1e-3)


def test_hilbert_depth_white_is_far_and_monotone():
    path = [(0, 0, 0), (255, 0, 0), (255, 255, 0), (0, 255, 0), (0, 255, 255), (0, 0, 255), (255, 0, 255), (255, 255, 255)]
    d = nb.decode_hilbert_depth(np.array([path], np.uint8), depth_scale=10.0)[0][0]
    assert np.all(np.diff(d) > 0)
    assert d[-1] > 1000.0  # white means infinity


def test_far_prompt_names_the_10x_stops():
    for stop in ("red at 8.0m", "orange at 12.8m", "violet at 116m", "magenta at 165m"):
        assert stop in nb.DEPTH_PROMPT_FAR10X


@pytest.mark.parametrize("rgb,n", [
    ((128, 128, 255), (0, 0, 1)),        # camera-facing
    ((255, 128, 128), (-1, 0, 0)),       # left-facing
    ((0, 128, 128), (1, 0, 0)),          # right-facing
    ((128, 255, 128), (0, 1, 0)),        # up
    ((128, 0, 128), (0, -1, 0)),         # down
    ((128, 218, 218), (0, 0.707, 0.707)),
    ((218, 128, 218), (-0.707, 0, 0.707)),
    ((37, 128, 218), (0.707, 0, 0.707)),
])
def test_normals_decode_prompt_anchors(rgb, n):
    got = nb.decode_normals(_px(*rgb))[0, 0]
    want = np.array(n, np.float32) / np.linalg.norm(n)
    assert np.degrees(np.arccos(np.clip(got @ want, -1, 1))) < 1.5


def test_segmentation_palette_is_the_one_the_stored_images_use():
    prompts, legend = task_prompts()
    assert "RGB(0, 128, 128)" in prompts["seg"]
    assert [tuple(e["color"]) for e in legend] == [
        (255, 0, 0), (128, 255, 255), (255, 255, 0), (255, 0, 255),
        (0, 255, 0), (0, 0, 255), (255, 128, 128), (0, 128, 128)]
    assert len(legend) == len(CLASSES)


def test_decode_palette_survives_jpeg_like_noise():
    _, legend = nb.semantic_prompt(CLASSES)
    pal = np.array([e["color"] for e in legend], np.int16)
    rng = np.random.default_rng(0)
    lab = rng.integers(0, len(pal), size=(40, 60))
    img = np.clip(pal[lab] + rng.integers(-25, 26, size=(40, 60, 3)), 0, 255).astype(np.uint8)
    assert np.array_equal(nb.decode_palette(img, legend), lab + 1)
    assert nb.decode_palette(_px(128, 128, 128), legend, max_dist=40)[0, 0] == 0


def test_depth_stats_ignores_sky_outliers_and_reports_constant_baseline():
    g = np.linspace(50.0, 70.0, 2000)
    p = g / 2.0
    p[::33] = 4.0e5  # ~3% painted as sky: one would drag a plain least-squares fit to a constant
    s = depth_stats(p, g, np.ones_like(g, bool))
    assert s["pred_sky_frac"] == pytest.approx(1 / 33, abs=0.002)
    assert s["scale_gt_over_pred"] == pytest.approx(2.0, rel=1e-3)
    assert s["scaleshift_a_b"][0] == pytest.approx(2.0, rel=1e-2)
    assert s["scaleshift_mae_m"] < 0.05 and s["scale_mae_m"] < 0.05
    assert s["const_baseline_mae_m"] > 4.0
    assert s["spearman"] == pytest.approx(1.0)

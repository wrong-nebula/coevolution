#!/usr/bin/env python3
"""Unit tests for paint_registration.py (synthetic, no fixtures; seconds).

  python3 -m pytest coevolution/test_paint_registration.py -q
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paint_registration as pr  # noqa: E402

G = 512
HOUSE = [(150, 420), (150, 230), (256, 130), (362, 230), (362, 420)]      # gable house, pixel coords at G


def house_mask(poly=HOUSE) -> np.ndarray:
    im = Image.new("L", (G, G), 0)
    ImageDraw.Draw(im).polygon(poly, fill=255)
    return np.asarray(im) > 127


def painted(dx: float = 0.0, s: float = 1.0, size: int = 1024, backdrop: str = "gradient", seed: int = 3) -> Image.Image:
    """A 'painted' tile: studio backdrop with a vertical gradient and vignette (what fooled the old IoU),
    a plaster facade with texture, windows and a darker roof, placed at shift dx / scale s about the centre."""
    k = size / G
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    if backdrop == "gradient":
        base = 0.62 + 0.20 * yy - 0.18 * ((xx - 0.5) ** 2 + (yy - 0.5) ** 2)
        bg = np.stack([base, base * 1.01, base * 1.04], axis=-1)
    else:
        bg = np.full((size, size, 3), 0.66, np.float32)
    im = Image.fromarray((np.clip(bg, 0, 1) * 255).astype(np.uint8))
    cx, cy = 256.0, 275.0

    def tf(p):
        return ((cx + s * (p[0] - cx) + dx) * k, (cy + s * (p[1] - cy)) * k)

    dr = ImageDraw.Draw(im)
    dr.polygon([tf(p) for p in HOUSE], fill=(224, 214, 196))
    dr.polygon([tf(p) for p in [(150, 230), (256, 130), (362, 230)]], fill=(92, 96, 104))   # roof flush with the silhouette
    for wx in (190, 290):
        a, b = tf((wx, 280)), tf((wx + 32, 340))
        dr.rectangle([a, b], fill=(60, 64, 72))
    arr = np.asarray(im).astype(np.float32)
    rng = np.random.default_rng(seed)
    arr += rng.normal(0, 4, arr.shape)                       # facade / photo grain
    return Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))


def test_registered_paint_scores_high_where_legacy_iou_fails():
    r = pr.score_image(painted(), house_mask())
    assert r["measurable"] and r["score"] >= 0.9 and r["aligned"] >= 0.9, r
    assert abs(r["dx"]) <= 2 and abs(r["dy"]) <= 2 and abs(r["s"] - 1.0) <= 0.015, r
    assert r["legacyIou"] < 0.7, r                                         # the backdrop gradient fools the old check


def test_shift_lowers_score_and_search_recovers_it():
    r = pr.score_image(painted(dx=10), house_mask())
    assert r["score"] < 0.6, r
    assert r["aligned"] >= 0.85 and abs(r["dx"] - 10) <= 1.5 and abs(r["dy"]) <= 2, r
    u_scale, u_shift, v_scale, v_shift, applied = pr.snap(r, G)
    assert applied and abs(u_scale - r["s"]) < 1e-9
    # a geometry pixel maps to where the paint put it
    gx = 150.0
    want = r["centre"][0] + r["s"] * (gx - r["centre"][0]) + r["dx"]
    assert abs((gx / G * u_scale + u_shift) * G - want) < 1e-6


def test_scale_is_found():
    r = pr.score_image(painted(s=1.04), house_mask())
    assert r["aligned"] >= 0.85 and abs(r["s"] - 1.04) <= 0.012, r


def test_gross_misregistration_is_rejected():
    r = pr.score_image(painted(dx=34), house_mask())            # beyond the +/- 16 px search
    assert r["aligned"] < pr.ACCEPT_ALIGNED, r
    tiles = [dict(r, id="a"), dict(pr.score_image(painted(), house_mask()), id="b")]
    assert pr.summarize(tiles)["accepted"] is False
    assert pr.view_weight(r) < pr.view_weight(tiles[1]) * 0.5


def test_blank_paint_scores_zero():
    r = pr.score_image(Image.new("RGB", (1024, 1024), (170, 170, 172)), house_mask())
    assert r["measurable"] and r["score"] == 0.0 and r["aligned"] == 0.0


def test_close_up_without_silhouette_is_not_judged():
    full = np.ones((G, G), bool)                                   # building fills the frame, no depth given
    r = pr.score_image(painted(), full)
    assert r["measurable"] is False and r["score"] is None
    assert pr.view_weight(r) == 1.0
    s = pr.summarize([dict(r, id="x")])
    assert s["accepted"] is True and s["measurableTiles"] == 0


def test_close_up_uses_occlusion_edges_when_depth_is_given():
    full = np.ones((G, G), bool)
    depth = np.full((G, G), 8.0)
    depth[100:300, 120:400] = 3.0                                 # a nearer block in front of the wall
    im = Image.new("RGB", (1024, 1024), (200, 196, 188))
    ImageDraw.Draw(im).rectangle([240, 200, 800, 600], fill=(120, 110, 96))
    r = pr.score_image(im, full, depth)
    assert r["measurable"] and r["aligned"] >= 0.8, r

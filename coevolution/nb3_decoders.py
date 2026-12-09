"""Nano Banana 3 perception prompts + RGB decoders.

Re-implemented from the prompt contracts and decoding math described in Google's
"Promptable Visual Perception" cookbook (segmentation palette, rounded-corner Hilbert
depth colormap with an inverse Barron power transform, XYZ->RGB surface normals).
"""
from __future__ import annotations

import math
import textwrap

import numpy as np
from PIL import Image


def clean(raw: str) -> str:
    return " ".join(textwrap.dedent(raw).split())


# ----------------------------------------------------------------------------- segmentation
def distinct_colors(k: int) -> list[tuple[int, int, int]]:
    """k well-separated non-black colours (farthest-point sampling on an RGB grid)."""
    s = 2
    while s**3 - 1 < k:
        s += 1
    vals = [int(round(i * 255.0 / (s - 1))) for i in range(s)]
    cands = [(r, g, b) for r in vals for g in vals for b in vals if (r, g, b) != (0, 0, 0)]
    sel = [(255, 0, 0)]
    dist = {c: min(math.dist(c, sel[0]), math.dist(c, (0, 0, 0))) for c in cands if c != sel[0]}
    while len(sel) < k:
        best = max(dist, key=lambda c: (dist[c], sum(x * x for x in c), c))
        sel.append(best)
        del dist[best]
        for c in dist:
            dist[c] = min(dist[c], math.dist(c, best))
    return sel


def semantic_prompt(classes: list[str]) -> tuple[str, list[dict]]:
    cols = distinct_colors(len(classes))
    legend = [{"label": c, "color": cols[i]} for i, c in enumerate(classes)]
    lines = [f"{e['label']}: RGB({e['color'][0]}, {e['color'][1]}, {e['color'][2]})" for e in legend]
    head = ("[TASK: SEMANTIC_SEGMENTATION] Generate a semantic segmentation map where each pixel is "
            "assigned one of the following RGB colors (do not use black (0, 0, 0) or any unlisted color):")
    return head + "\n" + "\n".join(lines), legend


def decode_palette(rgb: np.ndarray, legend: list[dict], max_dist: float = 140.0) -> np.ndarray:
    """Label map: 0 = unmatched, i+1 = legend[i]. Nearest palette colour within max_dist."""
    pal = np.array([e["color"] for e in legend], np.float32)
    px = rgb.reshape(-1, 3).astype(np.float32)
    d2 = (px**2).sum(1, keepdims=True) - 2 * px @ pal.T + (pal**2).sum(1)[None]
    idx = d2.argmin(1)
    ok = d2[np.arange(len(px)), idx] <= max_dist**2
    return np.where(ok, idx + 1, 0).reshape(rgb.shape[:2]).astype(np.int32)


# ----------------------------------------------------------------------------- depth
DEPTH_PROMPT_STREET = clean("""
    [TASK: MONOCULAR_METRIC_DEPTH] Produce a pixel-aligned metric depth map registered 1:1 to this
    image, using a continuous rainbow color gradient for true distance in meters: black at 0m, dark
    red at 0.38m, red at 0.80m, orange at 1.28m, yellow at 1.83m, yellow-green at 2.47m, green at
    3.23m, aquamarine at 4.14m, cyan at 5.28m, sky blue at 6.73m, blue at 8.71m, violet at 11.6m,
    magenta at 16.5m, pink at 27.4m, pale pink at 50m, and white at infinity. Calibrate foreground
    ground distance to camera geometry (close-ups ~0.5-2m, indoor rooms ~1.5-8m, large halls
    ~2.5-20m, outdoor streets starting around ~5-7m cyan/sky blue at the bottom border and receding
    to 30-80m+ pale pink and white sky) with sharp silhouettes and smooth planar gradients, zero
    textures, original colors, or shadows.
""")
DEPTH_PROMPT_FAR10X = clean("""
    [TASK: MONOCULAR_METRIC_DEPTH] Produce a metric depth visualization for this wide outdoor or
    aerial scene using strictly this continuous 10x-scaled rainbow color gradient in meters (do not
    use any other colormap): black at 0m, dark red at 3.8m, red at 8.0m, orange at 12.8m, yellow at
    18.3m, yellow-green at 24.7m, green at 32.3m, aquamarine at 41.4m, cyan at 52.8m, sky blue at
    67.3m, blue at 87.1m, violet at 116m, magenta at 165m, pink at 274m, pale pink at 500m, and white
    at infinity. Blend smoothly across receding terrain and structures without original colors,
    textures, or shadows.
""")

_CTRL = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 1, 1], [0, 0, 1], [1, 0, 1], [1, 1, 1]],
                 np.float32)


def _hilbert_geometry(r: float):
    c = _CTRL
    dirs = c[1:] - c[:-1]                        # 7 unit axis steps
    starts, ends = c[:-1].copy(), c[1:].copy()
    starts[1:] += r * dirs[1:]
    ends[:-1] -= r * dirs[:-1]
    seg = ends - starts
    seg_len = np.linalg.norm(seg, axis=-1)
    seg_dir = seg / np.maximum(seg_len[:, None], 1e-12)
    arc_u, arc_v = -dirs[1:], dirs[:-1]          # 6 quarter arcs at the inner corners
    arc_c = c[1:-1] - r * dirs[:-1] + r * dirs[1:]
    pieces = np.empty(13, np.float32)
    pieces[0] = seg_len[0]
    pieces[1::2] = 2.0 * r
    pieces[2::2] = seg_len[1:]
    cum = np.concatenate([[0.0], np.cumsum(pieces)[:-1]]).astype(np.float32)
    return starts, seg_len, seg_dir, arc_c, arc_u, arc_v, cum[0::2], cum[1::2]


def decode_hilbert_depth(rgb: np.ndarray, *, scale: float = 0.3, p: float = -3.0,
                         depth_scale: float = 1.0, corner_radius: float = 10.0 / 255.0):
    """Project RGB onto the rounded black->R->Y->G->C->B->M->W path, arc-length w in [0,1],
    then invert the Barron power transform to metres. Returns (depth_m, w, off_curve_dist)."""
    starts, seg_len, seg_dir, arc_c, arc_u, arc_v, cum_seg, cum_arc = _hilbert_geometry(corner_radius)
    h, w_ = rgb.shape[:2]
    flat = rgb.reshape(-1, 3).astype(np.uint32)
    packed = (flat[:, 0] << 16) | (flat[:, 1] << 8) | flat[:, 2]
    uniq, inv = np.unique(packed, return_inverse=True)
    pts = np.stack([(uniq >> 16) & 255, (uniq >> 8) & 255, uniq & 255], -1).astype(np.float32) / 255.0
    x = pts[:, None, :]
    t = np.clip(((x - starts) * seg_dir).sum(-1), 0.0, seg_len)
    d_seg = ((x - (starts + t[..., None] * seg_dir)) ** 2).sum(-1)
    dl = x - arc_c
    uu, vv = (dl * arc_u).sum(-1), (dl * arc_v).sum(-1)
    th = np.arctan2(vv, uu)
    inside = (th >= 0) & (th <= np.pi / 2)
    d0 = np.minimum(np.abs(th), np.abs(th - 2 * np.pi))
    d90 = np.minimum(np.abs(th - np.pi / 2), np.abs(th + 1.5 * np.pi))
    th = np.where(inside, th, np.where(d0 < d90, 0.0, np.pi / 2))
    proj = arc_c + (corner_radius * np.cos(th))[..., None] * arc_u + (corner_radius * np.sin(th))[..., None] * arc_v
    d_arc = ((x - proj) ** 2).sum(-1)
    w_seg = (cum_seg + t) / 7.0
    w_arc = (cum_arc + corner_radius * (1 + np.sin(th) - np.cos(th))) / 7.0
    alld = np.concatenate([d_seg, d_arc], -1)
    allw = np.concatenate([w_seg, w_arc], -1)
    k = alld.argmin(-1)
    wq = np.clip(allw[np.arange(len(pts)), k], 0.0, np.nextafter(np.float32(1), np.float32(0)))
    dist = np.sqrt(alld[np.arange(len(pts)), k])
    depth = (-p / scale) * ((1.0 - wq) ** (1.0 / (p + 1.0)) - 1.0) * depth_scale
    inv = inv.ravel()
    return (depth[inv].reshape(h, w_).astype(np.float32), wq[inv].reshape(h, w_).astype(np.float32),
            dist[inv].reshape(h, w_).astype(np.float32))


# ----------------------------------------------------------------------------- normals
NORMAL_PROMPT = clean("""
    [TASK: SURFACE_NORMAL_ESTIMATION] Generate a camera-space 3D surface normal map aligned 1:1 with
    every pixel of this image (+x right, +y up, +z toward viewer; R = (1 - nx)/2 * 255,
    G = (1 + ny)/2 * 255, B = (1 + nz)/2 * 255): camera-facing (+Z) is light blue (128, 128, 255),
    left-facing (-X) is pinkish red (255, 128, 128), right-facing (+X) is teal (0, 128, 128),
    upward-facing (+Y) is light green (128, 255, 128), downward-facing (-Y) is purple (128, 0, 128),
    tilted up+camera is pale cyan (128, 218, 218), tilted down+camera is indigo-violet
    (128, 37, 218), tilted left+camera is orchid pink (218, 128, 218), and tilted right+camera is
    medium blue (37, 128, 218). Preserve flat planes, smooth curved surfaces, thin structures, and
    sharp orientation boundaries while stripping away all lighting, shadows, and textures.
""")


def decode_normals(rgb: np.ndarray) -> np.ndarray:
    """OpenGL camera frame (+x right, +y up, +z toward viewer), unit length. R encodes -x."""
    v = rgb.astype(np.float32) / 255.0 * 2.0 - 1.0
    v /= np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-6)
    return np.stack([-v[..., 0], v[..., 1], v[..., 2]], -1)


def resize_nearest(arr: np.ndarray, wh: tuple[int, int]) -> np.ndarray:
    if arr.ndim == 2:
        return np.asarray(Image.fromarray(arr).resize(wh, Image.Resampling.NEAREST))
    return np.stack([np.asarray(Image.fromarray(arr[..., c]).resize(wh, Image.Resampling.NEAREST))
                     for c in range(arr.shape[-1])], -1)

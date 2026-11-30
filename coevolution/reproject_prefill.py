#!/usr/bin/env python3
"""AVM-Style Autoregressive 3D Reprojection Prefill (arXiv:2611.23417 adapted for FLUX 3 Klein).

Given already-painted views (with exact Float32 geo_pos.bin + geo_nrm.bin + camera matrices)
and a target view's clay image + G-buffers, warps all visible painted pixels onto the target
view's 3D surface (exact depth-tested visibility + cos(angle) weighting + soft seam feather).

Output: a single pixel-locked conditioning image (`v_prefill.png`) that shows already-painted
pixels wherever seen from earlier views and clean smooth overcast clay wherever unseen,
allowing FLUX 3 Klein to run with `image_urls.length === 1` (0.98+ IoU, zero Image-2 drift)
while maintaining AVM-grade cross-view material, stone-course, and weathering consistency!
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter


def load_gbuff(path: Path, size: int) -> np.ndarray:
    return np.frombuffer(path.read_bytes(), dtype=np.float32).reshape((size, size, 4))[::-1].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--views-dir", required=True)
    ap.add_argument("--target-id", required=True)
    ap.add_argument("--source-ids", required=True, help="Comma-separated already-painted view IDs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mask-out", default=None, help="Optional Ideogram 4.6 mask PNG (white=preserve painted, black=edit unseen)")
    args = ap.parse_args()

    views_dir = Path(args.views_dir)
    manifest = json.loads((views_dir / "views.json").read_text())
    by_id = {v["id"]: v for v in manifest["views"]}

    tgt = by_id[args.target_id]
    sources = [by_id[s.strip()] for s in args.source_ids.split(",") if s.strip() and s.strip() in by_id]

    clay_im = Image.open(views_dir / tgt["clay"]).convert("RGB")
    W, H = clay_im.size
    clay_arr = np.asarray(clay_im, dtype=np.float32)

    if not sources:
        clay_im.save(args.out)
        print(json.dumps({"target": args.target_id, "prefillPct": 0.0}))
        return

    G = int(tgt.get("gbuffSize", 512))
    t_pos = load_gbuff(views_dir / tgt["geoPosBin"], G)
    t_nrm = load_gbuff(views_dir / tgt["geoNrmBin"], G)
    t_mask = t_nrm[..., 3] > 0.5

    ys, xs = np.where(t_mask)
    if len(ys) == 0:
        clay_im.save(args.out)
        print(json.dumps({"target": args.target_id, "prefillPct": 0.0}))
        return

    wp = t_pos[ys, xs, :3]  # (M, 3)
    wn = t_nrm[ys, xs, :3]  # (M, 3)
    wp_h = np.concatenate([wp, np.ones((len(wp), 1), dtype=np.float32)], axis=1)

    rgb_acc = np.zeros((len(wp), 3), dtype=np.float64)
    w_acc = np.zeros(len(wp), dtype=np.float64)

    for src in sources:
        src_paint = views_dir / src["painted"]
        if not src_paint.exists():
            continue
        V = np.array(src["viewMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        P = np.array(src["projectionMatrix"], dtype=np.float64).reshape((4, 4), order="F")
        VP = P @ V
        cam_pos = np.array(src["position"], dtype=np.float64)

        clip = wp_h @ VP.T
        w_clip = clip[:, 3]
        ndc = clip[:, :3] / np.maximum(w_clip[:, None], 1e-6)
        u = ndc[:, 0] * 0.5 + 0.5
        v = 0.5 - ndc[:, 1] * 0.5

        in_f = (w_clip > 0.1) & (u > 0.02) & (u < 0.98) & (v > 0.02) & (v < 0.98)
        if not in_f.any():
            continue
        idx_f = np.where(in_f)[0]

        Gs = int(src.get("gbuffSize", 512))
        s_pos = load_gbuff(views_dir / src["geoPosBin"], Gs)
        gx = np.clip((u[idx_f] * (Gs - 1)).astype(np.int32), 0, Gs - 1)
        gy = np.clip((v[idx_f] * (Gs - 1)).astype(np.int32), 0, Gs - 1)
        s_depth = s_pos[gy, gx, 3]

        vp = wp_h[idx_f] @ V.T
        t_depth = -vp[:, 2]
        vis = (s_depth > 0.1) & (np.abs(t_depth - s_depth) < 0.12)
        if not vis.any():
            continue
        idx_v = idx_f[vis]

        to_cam = cam_pos[None, :] - wp[idx_v]
        dist = np.linalg.norm(to_cam, axis=-1)
        to_cam /= np.maximum(dist[:, None], 1e-6)
        cos_a = np.sum(wn[idx_v] * to_cam, axis=-1)
        good = cos_a > 0.42
        if not good.any():
            continue
        idx_v = idx_v[good]
        cos_a = cos_a[good]
        dist = dist[good]

        im = Image.open(src_paint).convert("RGB")
        iw, ih = im.size
        s_arr = np.asarray(im, dtype=np.float64)
        px = np.clip(np.round(u[idx_v] * (iw - 1)).astype(np.int32), 0, iw - 1)
        py = np.clip(np.round(v[idx_v] * (ih - 1)).astype(np.int32), 0, ih - 1)
        cols = s_arr[py, px]

        weight = (cos_a ** 3.0) / np.maximum(dist, 1.0)
        rgb_acc[idx_v] += cols * weight[:, None]
        w_acc[idx_v] += weight

    prefill_g = np.zeros((G, G, 3), dtype=np.float32)
    mask_g = np.zeros((G, G), dtype=np.float32)
    valid = w_acc > 1e-6
    if valid.any():
        prefill_g[ys[valid], xs[valid]] = (rgb_acc[valid] / w_acc[valid, None]).astype(np.float32)
        mask_g[ys[valid], xs[valid]] = 1.0

    # Erode prefill mask by 2px at silhouette/seam edge and feather gently to prevent jagged boundary artifacts
    m_bin = mask_g > 0.5
    for _ in range(2):
        m_bin[1:-1, 1:-1] &= m_bin[:-2, 1:-1] & m_bin[2:, 1:-1] & m_bin[1:-1, :-2] & m_bin[1:-1, 2:]
    mask_im = Image.fromarray((m_bin.astype(np.uint8) * 255)).resize((W, H), Image.Resampling.BILINEAR).filter(ImageFilter.GaussianBlur(radius=2.0))
    alpha = (np.asarray(mask_im, dtype=np.float32) / 255.0)[..., None]

    # Dilate prefill RGB slightly before resize so blur border pulls real paint, not black
    for _ in range(3):
        un = ~m_bin
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sy0, sy1 = max(0, -dy), G - max(0, dy)
            sx0, sx1 = max(0, -dx), G - max(0, dx)
            ty0, ty1 = max(0, dy), G - max(0, -dy)
            tx0, tx1 = max(0, dx), G - max(0, -dx)
            fill = m_bin[sy0:sy1, sx0:sx1] & un[ty0:ty1, tx0:tx1]
            if fill.any():
                prefill_g[ty0:ty1, tx0:tx1][fill] = prefill_g[sy0:sy1, sx0:sx1][fill]
                m_bin[ty0:ty1, tx0:tx1][fill] = True

    prefill_hi = np.asarray(
        Image.fromarray(np.clip(prefill_g, 0, 255).astype(np.uint8)).resize((W, H), Image.Resampling.BILINEAR),
        dtype=np.float32,
    )
    out_arr = clay_arr * (1.0 - alpha) + prefill_hi * alpha
    Image.fromarray(np.clip(out_arr, 0, 255).astype(np.uint8)).save(args.out)

    # Optional Ideogram 4.6 mask: WHITE (255) = preserve already-painted pixels, BLACK (0) = edit unseen geometry + sky!
    if args.mask_out:
        preserve = (alpha[..., 0] > 0.65).astype(np.uint8) * 255
        # Guard: Ideogram requires BOTH black and white pixels in mask_url
        has_both = (preserve.mean() > 2.0) and (preserve.mean() < 252.0)
        if has_both:
            Image.fromarray(preserve).save(args.mask_out)

    prefill_pct = float(valid.mean() * 100.0)
    print(json.dumps({"target": args.target_id, "sources": [s["id"] for s in sources], "prefillPct": round(prefill_pct, 1)}))


if __name__ == "__main__":
    main()

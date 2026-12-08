#!/usr/bin/env python3
"""Sheet for nb3_perception_eval.py: per photo, the photo, NB3 segmentation, mesh vs NB3 depth and
normals (plain and occluders removed) and the depth error after one median scale.

    python3 coevolution/nb3_figure.py 016_flk_51128487556 017_flk_51396225599
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LogNorm  # noqa: E402
from PIL import Image  # noqa: E402

import nb3_decoders as nb  # noqa: E402
from nb3_perception_eval import CLASSES, DOCS_DIR, OCCLUDERS  # noqa: E402

HB = "hidden behind occluders"


def normals_rgb(n: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    rgb = np.stack([(1 - n[..., 0]) / 2, (1 + n[..., 1]) / 2, (1 + n[..., 2]) / 2], -1)
    rgb = np.nan_to_num(rgb, nan=0.0)
    if valid is not None:
        rgb[~valid] = 0.12
    return np.clip(rgb, 0, 1)


def make_sheet(out_root: Path, stems: list[str], dest: Path) -> Path:
    cols = 5
    fig, axes = plt.subplots(2 * len(stems), cols, figsize=(cols * 4.4, len(stems) * 2 * 3.3), dpi=130)
    axes = np.atleast_2d(axes)
    _, legend = nb.semantic_prompt(CLASSES)
    pal = np.array([[0, 0, 0]] + [e["color"] for e in legend], np.float32) / 255
    lo, hi = 15, 200
    norm = LogNorm(lo, hi)
    for i, stem in enumerate(stems):
        od = out_root / stem
        rep = json.loads((od / "report.json").read_text())
        photo = np.asarray(Image.open(od / "photo.png").convert("RGB"))
        gt, dec = np.load(od / "gt.npz"), np.load(od / "decoded.npz")
        hit, seg = gt["hit"], dec["seg"]
        hidden = hit & np.isin(seg, list(OCCLUDERS))
        dp, dn = rep["depth"], rep["normals"]

        def dshow(ax, d, title):
            dd = np.where(np.isfinite(d), np.clip(d, lo, hi), np.nan)
            ax.set_facecolor("#1e1e1e")
            im = ax.imshow(dd, cmap="turbo_r", norm=norm, interpolation="nearest")
            ax.set_title(title, fontsize=9)
            return im

        def dtitle(label, key):
            h = dp[HB][key]
            return (f"NB3 depth, {label}\nhidden px: ×{h.get('scale_gt_over_pred', '-')} → median err "
                    f"{h.get('scale_mae_m', '-')} m (constant guess {h.get('const_baseline_mae_m', '-')} m)")

        def ntitle(label, key):
            h = dn[HB][key]
            return (f"NB3 normals, {label}\nhidden px median err {h.get('median_deg', '-')}°, "
                    f"{h.get('smoothed_median_deg', '-')}° smoothed")

        r0, r1 = axes[2 * i], axes[2 * i + 1]
        r0[0].imshow(photo)
        r0[0].set_title(f"{stem}\nfx={rep['pose']['fx']:.0f}px, mesh depth p50 {np.nanmedian(gt['depth']):.0f} m", fontsize=9)
        r0[1].imshow(0.35 * photo / 255 + 0.65 * pal[seg])
        r0[1].contour(hidden, levels=[0.5], colors="white", linewidths=0.6)
        r0[1].set_title("NB3 segmentation (white = mesh pixels hidden by occluders)", fontsize=9)
        dshow(r0[2], gt["depth"], "Mesh depth from calibrated pose (GT)")
        dshow(r0[3], dec["depth_plain"], dtitle("plain", "plain"))
        im = dshow(r0[4], dec["depth_clear"], dtitle("occluders removed", "clear"))
        cb = fig.colorbar(im, ax=r0[4], fraction=0.035, pad=0.01)
        cb.set_label("m (NB3 unscaled)", fontsize=8)
        cb.ax.tick_params(labelsize=7)

        r1[0].imshow(normals_rgb(gt["normals"], hit))
        r1[0].set_title("Mesh normals (GT, 12 cm TSDF)", fontsize=9)
        r1[1].imshow(normals_rgb(dec["normals_plain"]))
        r1[1].set_title(ntitle("plain", "plain"), fontsize=9)
        r1[2].imshow(normals_rgb(dec["normals_clear"]))
        r1[2].set_title(ntitle("occluders removed", "clear"), fontsize=9)
        e = None
        for j, key in enumerate(["plain", "clear"]):
            d = dec[f"depth_{key}"]
            s = dp["all mesh pixels"][key].get("scale_gt_over_pred", 1.0)
            err = np.where(hit, np.abs(np.log(np.maximum(d * s, 1e-3) / gt["depth"])), np.nan)
            r1[3 + j].set_facecolor("#1e1e1e")
            e = r1[3 + j].imshow(err, cmap="magma", vmin=0, vmax=0.5, interpolation="nearest")
            r1[3 + j].set_title(f"|log error| after median scale ×{s} ({'plain' if j == 0 else 'removed'})", fontsize=9)
        cb = fig.colorbar(e, ax=r1[4], fraction=0.035, pad=0.01)
        cb.ax.tick_params(labelsize=7)
        for a in list(r0) + list(r1):
            a.set_xticks([])
            a.set_yticks([])
    fig.tight_layout()
    dest.parent.mkdir(parents=True, exist_ok=True)
    kw = {"pil_kwargs": {"quality": 88}} if dest.suffix.lower() in (".jpg", ".jpeg") else {}
    fig.savefig(dest, dpi=130, **kw)
    plt.close(fig)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stems", nargs="+")
    ap.add_argument("--out-dir", type=Path, default=DOCS_DIR, help="where nb3_perception_eval.py wrote its outputs")
    ap.add_argument("--dest", type=Path, default=DOCS_DIR / "nb3_vs_mesh.jpg")
    args = ap.parse_args()
    print(make_sheet(args.out_dir, args.stems, args.dest))


if __name__ == "__main__":
    main()

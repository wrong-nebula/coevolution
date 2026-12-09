#!/usr/bin/env python3
"""CGI/3D prompt battery for Nano Banana 3 on the NYPL photos 016 and 017, scored against the calibrated
metric TSDF mesh (Jolteon BVH via `cage_ray_bake.RayScene`). Follows nb3_perception_eval.py, whose
per-photo caches (photo.png, gt.npz, decoded.npz) it reads.

Prompts (docs/nb3_perception/cgi/prompts.json), images generated on gemini.google.com and saved as
docs/nb3_perception/cgi/<016|017>/<task>.jpg:
  albedo, shading, ao       intrinsic decomposition and ambient occlusion
  materials                 8-class physical material map (legend in prompts.json)
  elevation                 orthographic front elevation with occluders removed
  novel_view                30 degree orbit of the 017 camera (no image came back)
  render_from_normals       photo rendered from the mesh's normal map (input: refs/017_*_mesh_normals.png)

Subcommands:
  refs    mesh references: ray-traced AO (2/5/10 m), normal renders, 017->016 correspondences,
          orthographic front render, novel-view target renders (minutes on Jolteon's BVH)
  score   albedo cross-view consistency, AO vs mesh AO, materials vs NB3 semantics, elevation fit,
          render-from-normals vs the real photo; one JSON each
  figure  contact sheet nb3_cgi.jpg

    python3 coevolution/nb3_cgi_eval.py all
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage, optimize
from scipy.stats import spearmanr

from nb3_perception_eval import DOCS_DIR, SHORT, default_dirs

CGI_DIR = DOCS_DIR / "cgi"
REFS = CGI_DIR / "refs"
STEMS = {"016": "016_flk_51128487556", "017": "017_flk_51396225599"}
SIZES = {"016": (1440, 960), "017": (1440, 810)}  # phase-1 working resolution (photo.png, gt.npz)
MESH = "nyc-public-library_metric_tsdf_mesh.obj"
MATERIALS = ["stone", "glass", "metal", "wood", "fabric/people", "vegetation", "paving", "sky"]
EMPTY_RGB = (40, 40, 40)  # empty pixels of the normal render ("dark gray" in the prompt)

# Read off the 016 elevation (px), the mesh's orthographic depth (m) and the 017 photo by hand; see the README.
ELEVATION_HAND = {
    "center_arch_height_over_width": {"nb3_016_elevation": 2.35, "mesh": 2.02, "photo_017": 2.10},
    "left_arch_height_over_width": {"mesh": 2.35, "photo_017": 2.28},
    "center_arch_height_over_column_pair_spacing": {"nb3_016_elevation": 1.29, "mesh": 1.07, "photo_017": 1.23},
    "outer_columns_over_pair_spacing": {"nb3_016_elevation": 2.75, "photo_017": 2.81},
    "nb3_px": {"center_arch_opening": [1193, 1302], "apex_y": 815, "threshold_y": 1071,
               "pair_centers": [1147, 1346], "outer_columns": [973, 1520]},
    "mesh_m": {"center_opening_width": 5.4, "left_right_opening_width": [4.55, 4.6], "springing_z": 12.3,
               "apex_z": 15.0, "floor_z": 4.1, "pair_centers_u": [-4.9, 5.25]},
    "caveat": "016 shows only the left half; NB3 mirrored the right half. Mesh lacks the central pediment and is "
              "12 cm TSDF; photo 017 may be keystone-corrected.",
}


# ----------------------------------------------------------------------------- shared helpers
def phase1(sub: str, name: str):
    """A phase-1 cache of nb3_perception_eval.py for photo `sub` ('016'/'017')."""
    p = DOCS_DIR / STEMS[sub] / name
    if not p.exists():
        raise SystemExit(f"{p} missing: run nb3_perception_eval.py on {STEMS[sub]}.jpg first")
    return np.load(p) if p.suffix == ".npz" else p


def load_rgb(p: Path, wh: tuple[int, int] | None = None) -> np.ndarray:
    im = Image.open(p).convert("RGB")
    if wh:
        im = im.resize(wh, Image.Resampling.LANCZOS)
    return np.asarray(im, np.float32) / 255


def load_gray(p: Path, wh: tuple[int, int]) -> np.ndarray:
    return np.asarray(Image.open(p).convert("L").resize(wh, Image.Resampling.LANCZOS), np.float32) / 255


def corr(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    return float(np.corrcoef(a[m], b[m])[0, 1])


def edges(a: np.ndarray, s: float) -> np.ndarray:
    """Sobel gradient magnitude after a Gaussian blur; RGB channels add in quadrature."""
    if a.ndim == 3:
        return np.sqrt(sum(edges(a[..., c], s) ** 2 for c in range(a.shape[2])))
    b = ndimage.gaussian_filter(a, s)
    return np.hypot(ndimage.sobel(b, 0), ndimage.sobel(b, 1))


def hemisphere_dirs(n_dirs: int) -> np.ndarray:
    """Cosine-weighted stratified directions around +z (Fibonacci spiral on the unit disc, lifted)."""
    i = np.arange(n_dirs) + 0.5
    r = np.sqrt(i / n_dirs)
    phi = i * np.pi * (3 - np.sqrt(5))
    x, y = r * np.cos(phi), r * np.sin(phi)
    return np.stack([x, y, np.sqrt(np.maximum(0, 1 - x * x - y * y))], -1)


def normals_png(nw: np.ndarray, R: np.ndarray, hit: np.ndarray, H: int, W: int) -> Image.Image:
    """World normals -> the prompt's colours: OpenGL camera space, R=(1-nx)/2, G=(1+ny)/2, B=(1+nz)/2."""
    nc = nw @ R
    ngl = np.stack([nc[:, 0], -nc[:, 1], -nc[:, 2]], -1)
    rgb = np.stack([(1 - ngl[:, 0]) / 2, (1 + ngl[:, 1]) / 2, (1 + ngl[:, 2]) / 2], -1)
    rgb = (np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8)
    rgb[~hit] = EMPTY_RGB
    return Image.fromarray(rgb.reshape(H, W, 3))


def decode_materials(rgb: np.ndarray, legend: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Nearest legend colour per pixel: (class index, distance in 0-255 RGB units)."""
    pal = np.array([entry["rgb"] for entry in legend], np.float32)
    d = np.linalg.norm(rgb.astype(np.float32)[..., None, :] - pal, axis=-1)
    return d.argmin(-1), d.min(-1)


def warp(a: np.ndarray, sx: float, sy: float, tx: float, ty: float) -> np.ndarray:
    """Axis-aligned scale about the image centre, then shift (px); bilinear, edge-clamped."""
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2, h / 2
    src = [(yy - cy - ty) / sy + cy, (xx - cx - tx) / sx + cx]
    if a.ndim == 3:
        return np.stack([ndimage.map_coordinates(a[..., c], src, order=1, mode="nearest") for c in range(a.shape[2])], -1)
    return ndimage.map_coordinates(a, src, order=1, mode="nearest")


def fft_shift(a: np.ndarray, b: np.ndarray) -> tuple[int, int]:
    """(dy, dx) that best moves `a` onto `b` (peak of the circular cross-correlation)."""
    A, B = np.fft.rfft2(a - a.mean()), np.fft.rfft2(b - b.mean())
    c = np.fft.irfft2(B * np.conj(A), s=a.shape)
    dy, dx = np.unravel_index(np.argmax(c), c.shape)
    return (int(dy - a.shape[0]) if dy > a.shape[0] // 2 else int(dy),
            int(dx - a.shape[1]) if dx > a.shape[1] // 2 else int(dx))


def resize(a: np.ndarray, w: int, h: int) -> np.ndarray:
    if a.ndim == 3:
        return np.stack([resize(a[..., c], w, h) for c in range(a.shape[2])], -1)
    return np.asarray(Image.fromarray(a.astype(np.float32), mode="F").resize((w, h), Image.BILINEAR), np.float32)


# ----------------------------------------------------------------------------- mesh references
def cam_rays(view: dict):
    W, H = view["W"], view["H"]
    K = np.array(view["K"], np.float64)
    c2w = np.array(view["c2w"], np.float64)
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    dc = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u)], -1).reshape(-1, 3)
    dc /= np.linalg.norm(dc, axis=1, keepdims=True)
    return dc, K, c2w[:3, :3], c2w[:3, 3], W, H


def first_hit(rs, fn, R, t, dc):
    """Hit mask, hit points, camera-facing world normals and z-depth for rays dc (camera frame)."""
    dw = dc @ R.T
    prim, tt, _, _ = rs.first_hit(np.broadcast_to(t, dw.shape).copy(), np.ascontiguousarray(dw), 2000.0)
    hit = prim >= 0
    nw = fn[np.clip(prim, 0, None)].copy()
    nw[(nw * dw).sum(1) > 0] *= -1
    return hit, t + dw * tt[:, None], nw, np.where(hit, tt * dc[:, 2], np.nan), dw


def build_refs() -> None:
    import trimesh
    from cage_ray_bake import RayScene

    REFS.mkdir(parents=True, exist_ok=True)
    _, hero = default_dirs()
    views = json.loads((hero / "calibrated_poses_metric.json").read_text())["views"]
    poses = {v["name"]: v for v in views}
    m = trimesh.load(hero / MESH, process=False, force="mesh")
    V, F = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
    rs = RayScene(V, F, backend="auto")
    fn = np.asarray(m.face_normals)
    print("ray backend", rs.backend)

    # -- per photo: AO from every mesh pixel (stride 2, 32 cosine rays, 0.10 m offset) and the normal render
    geo = {}
    for sub, stem in STEMS.items():
        dc, K, R, t, W, H = cam_rays(poses[stem + ".jpg"])
        hit, P, nw, z, _ = first_hit(rs, fn, R, t, dc)
        geo[sub] = dict(P=P, hit=hit, z=z, R=R, t=t, K=K, W=W, H=H, nw=nw)
        t0, stride, n_dirs = time.time(), 2, 32
        yy, xx = np.mgrid[0:H:stride, 0:W:stride]
        sel = (yy * W + xx).ravel()
        sel = sel[hit[sel]]
        n = nw[sel]
        a = np.where(np.abs(n[:, 2:3]) < 0.9, np.array([[0, 0, 1.0]]), np.array([[1.0, 0, 0]]))
        tx = np.cross(a, n)
        tx /= np.linalg.norm(tx, axis=1, keepdims=True)
        ty = np.cross(n, tx)
        rot = (np.sin(sel * 12.9898) * 43758.5453) % 1.0 * 2 * np.pi  # per-pixel hash rotation of the spiral
        c, s = np.cos(rot)[:, None], np.sin(rot)[:, None]
        tx, ty = c * tx + s * ty, -s * tx + c * ty
        hd = hemisphere_dirs(n_dirs)
        dirs = hd[None, :, 0:1] * tx[:, None] + hd[None, :, 1:2] * ty[:, None] + hd[None, :, 2:3] * n[:, None]
        orig = (P[sel] + 0.10 * n)[:, None, :].repeat(n_dirs, 1)
        prim2, t2, _, _ = rs.first_hit(orig.reshape(-1, 3), dirs.reshape(-1, 3), 10.0)
        prim2, t2 = prim2.reshape(-1, n_dirs), t2.reshape(-1, n_dirs)
        aos = {}
        for reach in (2.0, 5.0, 10.0):
            full = np.full(H * W, np.nan, np.float32)
            full[sel] = 1 - ((prim2 >= 0) & (t2 <= reach)).mean(1)
            img = full.reshape(H, W)
            img = img[(np.arange(H) // stride) * stride][:, (np.arange(W) // stride) * stride]
            aos[f"ao{int(reach)}"] = np.where(hit.reshape(H, W), img, np.nan)
        print(sub, f"AO {len(sel) * n_dirs / 1e6:.1f} M rays in {time.time() - t0:.1f}s")
        np.savez_compressed(REFS / f"{stem}_ao.npz", **aos)
        normals_png(nw, R, hit, H, W).save(REFS / f"{stem}_mesh_normals.png")

    # -- 017 -> 016 correspondences: visible in both (depth test 0.30 m) and facing 016 (cos > 0.25)
    a, b = geo["017"], geo["016"]
    idx = np.flatnonzero(a["hit"])
    X = a["P"][idx]
    Xc = (X - b["t"]) @ b["R"]
    zc = Xc[:, 2]
    uu = b["K"][0, 0] * Xc[:, 0] / zc + b["K"][0, 2]
    vv = b["K"][1, 1] * Xc[:, 1] / zc + b["K"][1, 2]
    ok = (zc > 0) & (uu >= 0) & (uu < b["W"]) & (vv >= 0) & (vv < b["H"])
    ui, vi = np.where(ok, uu, 0).astype(int), np.where(ok, vv, 0).astype(int)
    zb = b["z"][vi * b["W"] + ui]
    vis = ok & np.isfinite(zb) & (np.abs(zb - zc) < 0.30)
    db = X - b["t"]
    db /= np.linalg.norm(db, axis=1, keepdims=True)
    vis &= -(a["nw"][idx] * db).sum(1) > 0.25
    np.savez_compressed(REFS / "corr_017_to_016.npz", idx017=idx[vis], x016=ui[vis], y016=vi[vis])
    print("017 mesh px", len(idx), "visible in 016:", int(vis.sum()))

    # -- orthographic front elevation: up = +z, facade normal = dominant horizontal face normal facing 016
    fa, fc, up = np.asarray(m.area_faces), V[F].mean(1), np.array([0, 0, 1.0])
    cam016 = np.array(poses[STEMS["016"] + ".jpg"]["c2w"])[:3, 3]
    hor = np.abs(fn[:, 2]) < 0.2
    az = np.arctan2(fn[hor, 1], fn[hor, 0])
    hist, e = np.histogram(az, bins=360, range=(-np.pi, np.pi), weights=fa[hor])
    hist = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7) / 7, "valid")
    for k in np.argsort(hist)[::-1]:
        ang = (e[k] + e[k + 1]) / 2
        nf = np.array([np.cos(ang), np.sin(ang), 0])
        if nf @ (cam016 - fc[hor].mean(0)) > 0:
            break
    par = hor & (fn @ nf > np.cos(np.radians(10)))
    nf = (fn[par] * fa[par, None]).sum(0)
    nf[2] = 0
    nf /= np.linalg.norm(nf)
    hx = np.cross(up, nf)  # facade horizontal; image right when looking along -nf
    h, e = np.histogram(fc[par] @ nf, bins=400, weights=fa[par])
    wall = (e[np.argmax(h)] + e[np.argmax(h) + 1]) / 2
    near = par & (np.abs(fc @ nf - wall) < 6)
    u0, u1 = np.percentile(fc[near] @ hx, [0.5, 99.5])
    z0, z1 = np.percentile(fc[near, 2], [0.5, 99.8])
    res, pad = 0.05, 4.0
    us = np.arange(u0 - pad, u1 + pad, res)
    zs = np.arange(z1 + pad, z0 - 2, -res)
    UU, ZZ = np.meshgrid(us, zs)
    depth = {}
    for front in (8.0, 30.0):  # rays start this far in front of the wall plane (skips street furniture)
        o = (wall + front) * nf[None] + UU.reshape(-1, 1) * hx[None] + ZZ.reshape(-1, 1) * up[None]
        prim, tt, _, _ = rs.first_hit(o, np.ascontiguousarray(np.broadcast_to(-nf, o.shape)), 200.0)
        hit = prim >= 0
        depth[front] = np.where(hit, tt - front, np.nan).reshape(UU.shape)  # > 0 = behind the wall plane
        n = fn[np.clip(prim, 0, None)].copy()
        n[(n @ -nf) > 0] *= -1
        L = -0.45 * hx + 0.55 * up + 0.7 * nf
        L /= np.linalg.norm(L)
        img = np.where(hit, np.clip(n @ L, 0, 1) * 0.8 + 0.2, 1.0).reshape(UU.shape)
        Image.fromarray((img * 255).astype(np.uint8)).save(REFS / f"ortho_front{int(front)}.png")
    np.savez_compressed(REFS / "ortho.npz", depth8=depth[8.0], depth30=depth[30.0], us=us, zs=zs, nf=nf, hx=hx, wall=wall)
    print(f"facade normal {nf.round(3)}, width {u1 - u0:.1f} m, ortho {len(us)}x{len(zs)} px @ {res} m")

    # -- novel view targets: orbit the 017 camera +/-30 deg about the vertical through the portico centre
    pivot = wall * nf + 0.17 * hx + np.array([0, 0, 12.0])
    v17 = poses[STEMS["017"] + ".jpg"]
    dc, K, R0, t0, W, H = cam_rays(v17)
    ends = {"pivot": pivot, "portico_left": wall * nf - 17.5 * hx + np.array([0, 0, 12.0]),
            "portico_right": wall * nf + 18.3 * hx + np.array([0, 0, 12.0])}

    def project(R, t):
        out = {}
        for k, P in ends.items():
            Xc = (P - t) @ R
            out[k] = [float(K[0, 0] * Xc[0] / Xc[2] + K[0, 2]), float(K[1, 1] * Xc[1] / Xc[2] + K[1, 2])]
        return out

    nv = {"pivot": pivot.tolist(), "orig": project(R0, t0)}
    for sgn, name in ((+1, "nv_ccw30"), (-1, "nv_cw30")):
        c, s = np.cos(sgn * np.radians(30)), np.sin(sgn * np.radians(30))
        Rz = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        t, R = pivot + Rz @ (t0 - pivot), Rz @ R0
        hit, _, nw, _, _ = first_hit(rs, fn, R, t, dc)
        normals_png(nw, R, hit, H, W).save(REFS / f"{name}_normals.png")
        nv[name] = project(R, t)
        nv[name]["camera_moves_toward"] = "camera right" if (t - t0) @ R0[:, 0] > 0 else "camera left"
        near_ = sorted((np.linalg.norm(np.array(v["c2w"])[:3, 3] - t)
                        + 0.5 * np.degrees(np.arccos(np.clip(np.array(v["c2w"])[:3, 2] @ R[:, 2], -1, 1))), v["name"])
                       for v in views)
        nv[name]["nearest_photos"] = [n for _, n in near_[:3]]
    (REFS / "novel_view_ref.json").write_text(json.dumps(nv, indent=1))


# ----------------------------------------------------------------------------- scores
def score_albedo() -> dict:
    """NB3 albedo vs the raw photos on facade points seen in both 017 and 016 (per-image channel gains)."""
    sa, sb = phase1("017", "decoded.npz")["seg"], phase1("016", "decoded.npz")["seg"]
    c = np.load(REFS / "corr_017_to_016.npz")
    i, x, y = c["idx017"], c["x016"], c["y016"]
    keep = (sa.reshape(-1)[i] == 1) & (sb[y, x] == 1)
    out = {}
    for name, (pa, pb) in {"photo": (phase1("017", "photo.png"), phase1("016", "photo.png")),
                           "albedo": (CGI_DIR / "017/albedo.jpg", CGI_DIR / "016/albedo.jpg")}.items():
        a, b = load_rgb(pa, SIZES["017"]), load_rgb(pb, SIZES["016"])
        res = {}
        for sig in (2, 4, 8):
            fa = np.stack([ndimage.gaussian_filter(a[..., k], sig) for k in range(3)], -1).reshape(-1, 3)[i][keep]
            fb = np.stack([ndimage.gaussian_filter(b[..., k], sig * 2.2) for k in range(3)], -1)[y, x][keep]
            fa, fb = fa / np.median(fa, 0), fb / np.median(fb, 0)
            la, lb = fa.mean(1), fb.mean(1)
            lr = np.log(np.maximum(la, 1e-3) / np.maximum(lb, 1e-3))
            ca = fa / np.maximum(fa.sum(1, keepdims=True), 1e-6)
            cb = fb / np.maximum(fb.sum(1, keepdims=True), 1e-6)
            res[f"blur{sig}"] = {
                "lum_corr": round(float(np.corrcoef(la, lb)[0, 1]), 3),
                "lum_log_ratio_mad": round(float(np.median(np.abs(lr - np.median(lr)))), 4),
                "chroma_diff_median": round(float(np.median(np.abs(ca - cb).sum(1))), 4),
                "lum_contrast_017": round(float(np.std(np.log(np.maximum(la, 1e-3)))), 3),
                "lum_contrast_016": round(float(np.std(np.log(np.maximum(lb, 1e-3)))), 3)}
        out[name] = res
    out["n_points"] = int(keep.sum())
    return out


def score_ao() -> dict:
    """Spearman of NB3 AO / shading / albedo / photo luminance vs mesh AO on library+ground mesh pixels."""
    res = {}
    for sub, maps in (("016", ["ao", "albedo", "photo"]), ("017", ["ao", "shading", "albedo", "photo"])):
        wh = SIZES[sub]
        seg = phase1(sub, "decoded.npz")["seg"]
        ao = np.load(REFS / f"{STEMS[sub]}_ao.npz")
        vis = np.isin(seg, [1, 7]) & np.isfinite(ao["ao5"])
        r = {}
        for name in maps:
            p = phase1(sub, "photo.png") if name == "photo" else CGI_DIR / sub / f"{name}.jpg"
            g = load_gray(p, wh)
            row = {}
            for sig in (0, 4, 12):
                gb = ndimage.gaussian_filter(g, sig) if sig else g
                for k in ("ao2", "ao5", "ao10"):
                    a = np.nan_to_num(ao[k], nan=1.0)
                    ab = ndimage.gaussian_filter(a, sig) if sig else a
                    row[f"{k}_blur{sig}"] = round(float(spearmanr(gb[vis], ab[vis])[0]), 3)
            r[name] = row
        if sub == "017":
            ph = load_rgb(phase1(sub, "photo.png"))
            al = load_rgb(CGI_DIR / "017/albedo.jpg", wh)
            rec = al * load_gray(CGI_DIR / "017/shading.jpg", wh)[..., None]
            m = np.isin(seg, [1, 7])
            s = np.median(ph[m]) / max(np.median(rec[m]), 1e-6)
            r["recompose_albedo_x_shading"] = {
                "gain": round(float(s), 3),
                "lum_corr_vs_photo": round(corr((rec * s).mean(-1), ph.mean(-1), m), 3),
                "albedo_alone_lum_corr": round(corr(al.mean(-1), ph.mean(-1), m), 3),
                "mae": round(float(np.abs(rec * s - ph)[m].mean()), 4),
                "albedo_alone_mae": round(float(np.abs(al * np.median(ph[m]) / np.median(al[m]) - ph)[m].mean()), 4)}
        res[sub] = {"n_px": int(vis.sum()), **r}
    return res


def score_materials() -> dict:
    """Decode the 017 material map and cross-check it against NB3's own semantic map and the mesh footprint."""
    legend = json.loads((CGI_DIR / "prompts.json").read_text())["material_legend"]
    seg = phase1("017", "decoded.npz")["seg"]
    H, W = seg.shape
    hit = phase1("017", "gt.npz")["hit"].reshape(H, W).astype(bool)
    rgb = np.asarray(Image.open(CGI_DIR / "017/materials.jpg").convert("RGB").resize((W, H), Image.NEAREST))
    mat, dmin = decode_materials(rgb, legend)
    np.save(CGI_DIR / "017/materials_decoded.npy", mat.astype(np.uint8))
    pal = np.array([entry["rgb"] for entry in legend], np.uint8)
    Image.fromarray(pal[mat]).save(CGI_DIR / "017/materials_decoded.png")
    frac = lambda sel, i: float((mat[sel] == i).mean())  # noqa: E731
    conf = {}
    for c in range(1, len(SHORT) + 1):
        sel = seg == c
        if sel.sum() < 500:
            continue
        conf[SHORT[c - 1]] = {"px_frac": round(float(sel.mean()), 3),
                              **{MATERIALS[i]: round(frac(sel, i), 2) for i in range(len(MATERIALS)) if frac(sel, i) >= 0.02}}
    return {"size": [W, H],
            "palette_fit_px_frac_within_40": round(float((dmin < 40).mean()), 3),
            "median_dist_to_palette": round(float(np.median(dmin)), 1),
            "material_frac": {MATERIALS[i]: round(float((mat == i).mean()), 3) for i in range(len(MATERIALS))},
            "semantic_to_material": conf,
            "on_mesh_material": {MATERIALS[i]: round(frac(hit, i), 3) for i in range(len(MATERIALS)) if frac(hit, i) >= 0.01},
            "sky_material_on_mesh_px_frac": round(frac(hit, 7), 4)}


def score_elevation() -> dict:
    """Fit the 016 elevation to the mesh's orthographic depth on the portico: x = cx + sx*u, y = cy - sy*z,
    score = -corr(luminance, depth) (openings are dark and deep). sy/sx != 1 would mean distorted proportions."""
    d = np.load(REFS / "ortho.npz")
    D, us, zs = d["depth8"], d["us"], d["zs"]
    E = load_gray(CGI_DIR / "016/elevation.jpg", Image.open(CGI_DIR / "016/elevation.jpg").size)
    wu = (us > -18) & (us < 18.5) & (np.arange(len(us)) % 2 == 0)
    wz = (zs > 3.6) & (zs < 27.5) & (np.arange(len(zs)) % 2 == 0)
    U, Z = np.meshgrid(us[wu], zs[wz])
    out = {}
    for blur_m in (0.15, 0.3, 0.6):
        s = blur_m / 0.05
        valid = np.isfinite(D)
        Dm = ndimage.gaussian_filter(np.where(valid, D, np.nanmedian(D)), s)
        sub, vsub = Dm[np.ix_(wz, wu)], valid[np.ix_(wz, wu)]
        eb = ndimage.gaussian_filter(E, s * 21 * 0.05)

        def c(p):
            L = ndimage.map_coordinates(eb, [(p[3] - p[1] * Z).ravel(), (p[2] + p[0] * U).ravel()], order=1,
                                        mode="nearest").reshape(U.shape)
            return np.corrcoef(L[vsub], sub[vsub])[0, 1]

        nm = dict(method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-6, maxiter=4000))
        best = min((optimize.minimize(c, [sx0, sy0, 1247 - 0.17 * sx0, 1070 + 4.5 * sy0], **nm)
                    for sx0 in (19, 23) for sy0 in (19, 25)), key=lambda r: r.fun)
        iso = min((optimize.minimize(lambda q: c([q[0], q[0], q[1], q[2]]), [s0, 1247 - 0.17 * s0, 1070 + 4.5 * s0], **nm)
                   for s0 in (19, 22, 25)), key=lambda r: r.fun)
        out[f"blur{blur_m}m"] = {"sx": round(float(best.x[0]), 2), "sy": round(float(best.x[1]), 2),
                                 "aspect_sy_over_sx": round(float(best.x[1] / best.x[0]), 3), "corr": round(float(-best.fun), 3),
                                 "iso_scale": round(float(iso.x[0]), 2), "iso_corr": round(float(-iso.fun), 3)}
        print("elevation", blur_m, out[f"blur{blur_m}m"])
    out["hand_measured"] = ELEVATION_HAND
    return out


def score_render_from_normals() -> dict:
    """NB3's photo rendered from the 017 mesh normal map: edges vs its input, then each image registered to
    the real photo (scale grid + FFT shift on edges) since the mesh's 017 calibration is ~20 px off the photo."""
    W, H = SIZES["017"]
    nb3 = load_rgb(CGI_DIR / "017/render_from_normals.jpg", (W, H)).mean(-1)
    photo = load_rgb(phase1("017", "photo.png"), (W, H)).mean(-1)
    nrm = load_rgb(REFS / f"{STEMS['017']}_mesh_normals.png", (W, H))
    mask = ndimage.binary_dilation(phase1("017", "gt.npz")["hit"].reshape(H, W).astype(bool), iterations=10)
    res = {}
    for s in (1.5, 3.0, 6.0):
        en, eN = edges(nb3, s), edges(nrm, s)
        best = max((corr(ndimage.shift(en, (dy, dx), order=1, mode="nearest"), eN, mask), dy, dx)
                   for dy in range(-12, 13, 2) for dx in range(-12, 13, 2))
        res[f"blur{s}"] = {"nb3_vs_normals": round(corr(en, eN, mask), 3),
                           "nb3_vs_normals_best_shift": [round(best[0], 3), best[1], best[2]],
                           "nb3_vs_photo_unregistered": round(corr(en, edges(photo, s), mask), 3),
                           "normals_vs_photo_unregistered": round(corr(eN, edges(photo, s), mask), 3)}

    def register(src, s):
        qw, qh = W // 4, H // 4
        sq, pq, mq = resize(src, qw, qh), resize(photo, qw, qh), resize(mask.astype(np.float32), qw, qh)
        ep = edges(pq, s / 2)
        best = None
        for sx in np.arange(0.92, 1.141, 0.02):
            for sy in np.arange(0.92, 1.321, 0.02):
                wm = warp(mq, sx, sy, 0, 0) > 0.5
                dy, dx = fft_shift(edges(warp(sq, sx, sy, 0, 0), s / 2) * wm, ep * ndimage.binary_dilation(wm, iterations=8))
                m2 = warp(mq, sx, sy, dx, dy) > 0.5
                if m2.sum() < 500:
                    continue
                c = corr(edges(warp(sq, sx, sy, dx, dy), s / 2), ep, m2)
                if best is None or c > best[0]:
                    best = (c, sx, sy, dx * 4, dy * 4)
        _, sx, sy, tx, ty = best
        p = (sx, sy, tx / 2, ty / 2)  # half-resolution scoring
        hw, hh = W // 2, H // 2
        m = warp(resize(mask.astype(np.float32), hw, hh), *p) > 0.5
        ws, ph = warp(resize(src, hw, hh), *p), resize(photo, hw, hh)
        lum = ws if ws.ndim == 2 else ws.mean(-1)
        return {"edge_corr": round(corr(edges(ws, s), edges(ph, s), m), 3), "sx": round(float(sx), 3), "sy": round(float(sy), 3),
                "tx_px1440": int(tx), "ty_px1440": int(ty), "quarter_res_corr": round(float(best[0]), 3),
                "lum_corr": round(corr(ndimage.gaussian_filter(lum, s), ndimage.gaussian_filter(ph, s), m), 3)}, p

    reg = {}
    hw, hh = W // 2, H // 2
    mh, ph = resize(mask.astype(np.float32), hw, hh), resize(photo, hw, hh)
    for s in (2.0, 4.0):
        rn, pn = register(nb3, s)
        rN, pN = register(nrm, s)
        m_n, m_N = warp(mh, *pn) > 0.5, warp(mh, *pN) > 0.5
        reg[f"half_res_blur{s}"] = {
            "nb3": rn, "normals_baseline": rN,
            "normals_under_nb3_warp_edge_corr": round(corr(edges(warp(resize(nrm, hw, hh), *pn), s), edges(ph, s), m_n), 3),
            "nb3_under_normals_warp_edge_corr": round(corr(edges(warp(resize(nb3, hw, hh), *pN), s), edges(ph, s), m_N), 3),
            "nb3_unwarped_edge_corr": round(corr(edges(resize(nb3, hw, hh), s), edges(ph, s), mh > 0.5), 3)}
        print("render_from_normals", s, json.dumps(reg[f"half_res_blur{s}"]))
    res["registered"] = reg
    return res


SCORES = {"albedo_consistency": score_albedo, "ao_scores": score_ao, "materials_scores": score_materials,
          "elevation_scores": score_elevation, "r2n_scores": score_render_from_normals}


# ----------------------------------------------------------------------------- figure
def make_sheet(dest: Path = CGI_DIR / "nb3_cgi.jpg", tw: int = 480) -> None:
    img_dir, _ = default_dirs()
    S = {k: json.loads((CGI_DIR / f"{k}.json").read_text()) for k in SCORES}
    ao, mat, alb, el, r2n = S["ao_scores"], S["materials_scores"], S["albedo_consistency"], S["elevation_scores"], S["r2n_scores"]
    try:
        F = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 17)
        FS = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 14)
    except OSError:
        F = FS = ImageFont.load_default()

    def tile(src, label, sub=""):
        im = (Image.open(src) if isinstance(src, Path) else src).convert("RGB")
        im = im.resize((tw, int(tw * im.height / im.width)), Image.LANCZOS)
        t = Image.new("RGB", (tw, im.height + 44), "white")
        t.paste(im, (0, 44))
        d = ImageDraw.Draw(t)
        d.text((4, 2), label, fill="black", font=F)
        d.text((4, 23), sub, fill=(90, 90, 90), font=FS)
        return t

    def ao_img(sub):
        a = np.load(REFS / f"{STEMS[sub]}_ao.npz")["ao10"]
        g = np.clip(np.nan_to_num((a - 0.3) / 0.7, nan=0), 0, 1)
        rgb = np.stack([g * 255] * 3, -1).astype(np.uint8)
        rgb[~np.isfinite(a)] = (200, 225, 255)
        return Image.fromarray(rgb)

    photo17 = Image.open(phase1("017", "photo.png")).convert("RGB")
    overlay = Image.blend(photo17, Image.open(CGI_DIR / "017/materials_decoded.png").convert("RGB").resize(photo17.size), 0.5)
    rho = lambda sub, k: f"{ao[sub][k]['ao10_blur12']:+.2f}"  # noqa: E731
    reg4 = r2n["registered"]["half_res_blur4.0"]
    C = CGI_DIR
    rows = [
        [tile(img_dir / f"{STEMS['017']}.jpg", "017 photo", "input"),
         tile(C / "017/albedo.jpg", "NB3 albedo", f"x-view log-ratio MAD {alb['photo']['blur4']['lum_log_ratio_mad']:.3f} -> {alb['albedo']['blur4']['lum_log_ratio_mad']:.3f}"),
         tile(C / "017/shading.jpg", "NB3 shading", f"albedo x shading vs photo r={ao['017']['recompose_albedo_x_shading']['lum_corr_vs_photo']:.2f}"),
         tile(C / "017/ao.jpg", "NB3 AO", f"vs mesh AO10 rho {rho('017', 'ao')} (photo {rho('017', 'photo')})"),
         tile(ao_img("017"), "mesh AO (10 m, 32 rays)", "12 cm TSDF, blue = off-mesh")],
        [tile(img_dir / f"{STEMS['016']}.jpg", "016 photo", "input"),
         tile(C / "016/albedo.jpg", "NB3 albedo", "same scoring as 017 (cross-view pairs)"),
         tile(C / "016/ao.jpg", "NB3 AO", f"vs mesh AO10 rho {rho('016', 'ao')} (photo {rho('016', 'photo')})"),
         tile(ao_img("016"), "mesh AO (10 m, 32 rays)", "12 cm TSDF, blue = off-mesh"),
         tile(C / "016/elevation.jpg", "NB3 orthographic elevation", "right half invented by symmetry")],
        [tile(overlay, "NB3 materials (017, 50% over photo)",
              f"library->stone {mat['semantic_to_material']['library']['stone']:.0%}, trees->veg {mat['semantic_to_material']['trees']['vegetation']:.0%}"),
         tile(C / "017/elevation_screen.png", "NB3 'elevation' of 017", "clean plate, not rectified (screen grab)"),
         tile(REFS / "ortho_front8.png", "mesh orthographic front", f"uniform fit to 016 elevation r={el['blur0.3m']['iso_corr']:.2f}"),
         tile(REFS / f"{STEMS['017']}_mesh_normals.png", "mesh normals (017 camera)", "input for render-from-normals"),
         tile(C / "017/render_from_normals.jpg", "NB3 render from mesh normals",
              f"edges vs photo r={reg4['nb3']['edge_corr']:.2f} (bare normals {reg4['normals_under_nb3_warp_edge_corr']:.2f})")],
    ]
    W = tw * 5 + 6 * 8
    H = sum(max(t.height for t in row) for row in rows) + 8 * (len(rows) + 1)
    sheet = Image.new("RGB", (W, H), (235, 235, 235))
    y = 8
    for row in rows:
        x = 8
        for t in row:
            sheet.paste(t, (x, y))
            x += tw + 8
        y += max(t.height for t in row) + 8
    sheet.save(dest, quality=87)
    print("wrote", dest, sheet.size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", nargs="?", default="all", choices=["refs", "score", "figure", "all"])
    ap.add_argument("--only", nargs="*", choices=list(SCORES), help="score only these")
    a = ap.parse_args()
    if a.step in ("refs", "all"):
        build_refs()
    if a.step in ("score", "all"):
        for name in a.only or SCORES:
            (CGI_DIR / f"{name}.json").write_text(json.dumps(SCORES[name](), indent=1) + "\n")
            print("wrote", CGI_DIR / f"{name}.json")
    if a.step in ("figure", "all"):
        make_sheet()


if __name__ == "__main__":
    main()

#!/usr/bin/env node
/**
 * High-Resolution Element Depth + Normal Sculpting Guides
 *
 * Once `discover_proposals.py` selects the top 3D proposals (P01..P06), this stage:
 *   1. Tightly crops each picked element from its best 1024px FLUX 3 Klein view (+ matching Clay).
 *   2. Runs fal `microsoft/moge-2` (vitl-normal) directly on the zoomed element crop so the
 *      model devotes 100% of its resolution to that single bracket / awning / quoin / cupola / surround,
 *      yielding crystal-clear Element Depth Pass + Element Normal Pass guides!
 *   3. Composes a 4-panel Sculpting Guide PNG per element:
 *        [ Gen-k Clay | FLUX 3 Klein Crop | Element Depth Pass (Relief) | Element Normal Pass (Slopes) ]
 *      plus a combined Element Sculpting Guide Sheet fed directly to the OpenRouter modeling agent
 *      and streamed live into the Web Observatory.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { fal } from '@fal-ai/client';
import { loadEnv } from 'vite';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const MOGE_ENDPOINT = 'microsoft/moge-2';
const PRICE_MOGE = 0.01;

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) args[k] = true;
      else {
        args[k] = next;
        i++;
      }
    }
  }
  return args;
}

function toDataUrl(filePath) {
  return `data:image/png;base64,${fs.readFileSync(filePath).toString('base64')}`;
}

async function downloadTo(url, outPath) {
  const res = await fetch(url);
  if (!res.ok) throw new Error(`HTTP ${res.status} downloading ${url}`);
  fs.writeFileSync(outPath, Buffer.from(await res.arrayBuffer()));
}

async function main() {
  const args = parseArgs(process.argv);
  const viewsDir = path.resolve(args['views-dir']);
  const propsDir = path.resolve(args['proposals-dir']);
  const statePath = args.state ? path.resolve(args.state) : null;
  const genIdx = Number(args.gen ?? 0);
  const maxGuides = Number(args['max-guides'] ?? 5);

  const key = process.env.FAL_KEY || loadEnv('development', ROOT, 'FAL_').FAL_KEY;
  if (!key) throw new Error('FAL_KEY missing');
  fal.config({ credentials: key });

  const propPath = path.join(propsDir, 'proposals.json');
  const propJson = JSON.parse(fs.readFileSync(propPath, 'utf8'));
  const viewsJson = JSON.parse(fs.readFileSync(path.join(viewsDir, 'views.json'), 'utf8'));
  const picked = (propJson.proposals || []).slice(0, maxGuides);

  if (!picked.length) {
    console.log(JSON.stringify({ ok: true, guides: 0, costUsd: 0 }));
    return;
  }

  function bumpState(fn) {
    if (!statePath || !fs.existsSync(statePath)) return;
    try {
      const st = JSON.parse(fs.readFileSync(statePath, 'utf8'));
      fn(st);
      st.updatedAt = new Date().toISOString();
      fs.writeFileSync(statePath, JSON.stringify(st, null, 2));
    } catch {}
  }

  bumpState((st) => {
    st.activeStage = `Gen ${genIdx}: Generating zoomed Depth + Normal sculpting guides for ${picked.length} picked elements`;
  });

  // Step 1: Extract high-res tight crops (768px) for each picked element via Python PIL
  const cropSpec = picked.map((p) => {
    const v = viewsJson.views[p.best_view_idx];
    return {
      id: p.id,
      uv_box: p.uv_box,
      klein: path.join(viewsDir, v.painted),
      clay: path.join(viewsDir, v.clay),
      outRgb: path.join(propsDir, `${p.id}_crop_rgb.png`),
      outClay: path.join(propsDir, `${p.id}_crop_clay.png`),
      fov: v.fov,
    };
  });

  const pyCrop = `
import json, sys
from PIL import Image
specs = json.loads(sys.argv[1])
for s in specs:
    u0, v0, u1, v1 = s["uv_box"]
    pad = 0.045
    cu0, cv0 = max(0.0, u0 - pad), max(0.0, v0 - pad)
    cu1, cv1 = min(1.0, u1 + pad), min(1.0, v1 + pad)
    # Keep tight square-ish crop >= 0.20 of frame so MoGe-2 devotes full resolution to this element!
    side = max(0.20, cu1 - cu0, cv1 - cv0)
    cx, cy = 0.5 * (cu0 + cu1), 0.5 * (cv0 + cv1)
    cu0 = max(0.0, min(1.0 - side, cx - side * 0.5))
    cv0 = max(0.0, min(1.0 - side, cy - side * 0.5))
    cu1, cv1 = min(1.0, cu0 + side), min(1.0, cv0 + side)
    for src, dst in ((s["klein"], s["outRgb"]), (s["clay"], s["outClay"])):
        im = Image.open(src).convert("RGB")
        W, H = im.size
        cr = im.crop((int(cu0*W), int(cv0*H), max(int(cu0*W)+32, int(cu1*W)), max(int(cv0*H)+32, int(cv1*H))))
        cr.resize((768, 768), Image.Resampling.LANCZOS).save(dst)
`;
  execFileSync('python3', ['-c', pyCrop, JSON.stringify(cropSpec)]);

  // Step 2: Run MoGe-2 (vitl-normal) in parallel on each zoomed element crop -> Depth + Normal Pass!
  let cost = 0;
  let idx = 0;
  await Promise.all(
    Array.from({ length: 3 }, async () => {
      while (idx < picked.length) {
        const i = idx++;
        const p = picked[i];
        const s = cropSpec[i];
        const t0 = Date.now();
        const r = await fal.subscribe(MOGE_ENDPOINT, {
          input: {
            image_url: toDataUrl(s.outRgb),
            model: 'vitl-normal',
            fov_x: 36,
            export_glb: false,
            export_ply: false,
            apply_mask: true,
          },
          logs: false,
        });
        const d = r.data || {};
        const nUrl = d.normal_map?.url;
        const zUrl = d.depth_map?.url ?? d.depth?.url ?? d.depth_vis?.url ?? d.depth_image?.url;
        const nOut = path.join(propsDir, `${p.id}_guide_normal.png`);
        const zOut = path.join(propsDir, `${p.id}_guide_depth.png`);
        const dl = [];
        if (nUrl) dl.push(downloadTo(nUrl, nOut));
        if (zUrl) dl.push(downloadTo(zUrl, zOut));
        await Promise.all(dl);
        cost += PRICE_MOGE;
        console.log(
          `  [Element Guide] ${p.id} (${p.zone}) -> ${nUrl ? 'normal' : ''}${zUrl ? '+depth' : ''} in ${((Date.now() - t0) / 1000).toFixed(1)}s`,
        );

        p.guideRgb = `${p.id}_crop_rgb.png`;
        p.guideClay = `${p.id}_crop_clay.png`;
        if (nUrl) p.guideNormal = `${p.id}_guide_normal.png`;
        if (zUrl) p.guideDepth = `${p.id}_guide_depth.png`;
        p.guideStrip = `${p.id}_sculpt_guide.png`;

        bumpState((st) => {
          st.costUsd.fal = +(st.costUsd.fal + PRICE_MOGE).toFixed(4);
        });
      }
    }),
  );

  // Step 3: Compose crisp 4-panel Sculpting Guide per element + combined Master Sculpting Guide Sheet
  // If MoGe-2 didn't return a separate depth image, also integrate the zoomed normal map via fast Poisson/gradient depth proxy so depth pass is ALWAYS present!
  const pyCompose = `
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont

props_dir = Path(sys.argv[1])
picked = json.loads(sys.argv[2])

def get_font(sz):
    for fp in ("/System/Library/Fonts/Helvetica.ttc", "/System/Library/Fonts/SFNS.ttf"):
        if Path(fp).exists():
            try: return ImageFont.truetype(fp, sz)
            except Exception: pass
    return ImageFont.load_default()

def plasma_map(t):
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(0.05 + 1.45 * t - 0.52 * t * t, 0, 1)
    g = np.clip(-0.18 + 0.55 * t + 0.62 * t * t, 0, 1)
    b = np.clip(0.55 + 0.65 * t - 1.12 * t * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

def synth_depth_from_normal(n_path: Path, out_path: Path):
    # Frankot-Chellappa FFT integration of zoomed normal map -> crisp relative relief depth pass!
    im = Image.open(n_path).convert("RGB").resize((384, 384), Image.Resampling.BILINEAR)
    n = np.asarray(im, dtype=np.float32) / 255.0 * 2.0 - 1.0
    nz = np.where(np.abs(n[..., 2]) < 0.15, 0.15, n[..., 2])
    p = -n[..., 0] / nz
    q = -n[..., 1] / nz
    H, W = p.shape
    wx = np.fft.fftfreq(W)[None, :] * 2.0 * np.pi
    wy = np.fft.fftfreq(H)[:, None] * 2.0 * np.pi
    denom = wx * wx + wy * wy
    denom[0, 0] = 1.0
    P = np.fft.fft2(p)
    Q = np.fft.fft2(q)
    Z = (-1j * wx * P - 1j * wy * Q) / denom
    Z[0, 0] = 0.0
    z = np.real(np.fft.ifft2(Z))
    lo, hi = np.percentile(z, 3), np.percentile(z, 97)
    zn = np.clip((z - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    Image.fromarray(plasma_map(zn)).resize((768, 768), Image.Resampling.BICUBIC).save(out_path)
    return float(hi - lo)

font_h = get_font(15)
font_s = get_font(12)
cell = 240
strips = []

for p in picked:
    pid = p["id"]
    clay_p = props_dir / f"{pid}_crop_clay.png"
    rgb_p = props_dir / f"{pid}_crop_rgb.png"
    nrm_p = props_dir / f"{pid}_guide_normal.png"
    dep_p = props_dir / f"{pid}_guide_depth.png"
    if not dep_p.exists() and nrm_p.exists():
        synth_depth_from_normal(nrm_p, dep_p)
        p["guideDepth"] = dep_p.name
        p["depthSource"] = "frankot-chellappa-from-moge-normal"
    else:
        p["depthSource"] = "moge-2-metric-depth"

    # Normalize depth image to vivid readable magma/plasma if grayscale
    if dep_p.exists():
        dim = Image.open(dep_p)
        if dim.mode in ("L", "I;16", "I", "F"):
            arr = np.asarray(dim, dtype=np.float32)
            lo, hi = np.percentile(arr, 2), np.percentile(arr, 98)
            zn = np.clip((arr - lo) / max(1e-5, hi - lo), 0.0, 1.0)
            Image.fromarray(plasma_map(zn)).save(dep_p)

    panels = [
        ("1. Gen-k Clay", clay_p),
        ("2. FLUX 3 Klein Target", rgb_p),
        ("3. Element Depth Pass", dep_p),
        ("4. Element Normal Pass", nrm_p),
    ]
    strip = Image.new("RGB", (cell * 4 + 18, cell + 50), (14, 15, 19))
    dr = ImageDraw.Draw(strip)
    is_t2 = p["tier"] == "TIER_2_STRUCTURAL_ORNAMENT"
    col = (34, 211, 238) if is_t2 else (251, 191, 36)
    dr.text((8, 6), f"{pid} · {p['zone']} · {'TIER 2 (3D/SDS)' if is_t2 else 'TIER 1 (0x8007)'} · Δθ={p['mean_residual_deg']}° · z-up={p['center_zup']}", fill=col, font=font_h)
    for k, (lbl, pth) in enumerate(panels):
        ox = k * (cell + 6)
        if pth.exists():
            im = Image.open(pth).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
            strip.paste(im, (ox, 46))
        dr.text((ox + 6, 28), lbl, fill=(195, 202, 212), font=font_s)
    strip_out = props_dir / f"{pid}_sculpt_guide.png"
    strip.save(strip_out)
    strips.append(strip)

# Stack all element strips into one master Element Sculpting Guide Sheet!
if strips:
    sw = strips[0].size[0]
    sh = sum(im.size[1] + 8 for im in strips) + 38
    master = Image.new("RGB", (sw + 16, sh), (10, 11, 14))
    md = ImageDraw.Draw(master)
    md.text((12, 10), "ZOOMED ELEMENT SCULPTING GUIDES · Clay | FLUX 3 Klein Paint | Metric Depth Pass | Surface Normal Pass", fill=(242, 244, 248), font=font_h)
    y = 38
    for im in strips:
        master.paste(im, (8, y))
        y += im.size[1] + 8
    master.save(props_dir / "element_guides_sheet.png")

print(json.dumps(picked))
`;
  const updatedPicked = JSON.parse(execFileSync('python3', ['-c', pyCompose, propsDir, JSON.stringify(picked)], { encoding: 'utf8' }));

  // Merge guide metadata back into proposals.json
  const byId = Object.fromEntries(updatedPicked.map((p) => [p.id, p]));
  propJson.proposals = propJson.proposals.map((p) => byId[p.id] ?? p);
  propJson.sheets = { ...(propJson.sheets || {}), elementGuides: 'element_guides_sheet.png' };
  fs.writeFileSync(propPath, JSON.stringify(propJson, null, 2));

  console.log(JSON.stringify({ ok: true, guides: picked.length, costUsd: +cost.toFixed(4) }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Two-Phase Scene Co-Evolution · Phase B: Overview-Conditioned Per-Element View Regeneration!
 *
 * After Phase A (Whole-Scene rounds 0..2 lock terrain, roads, walls, fences, rocks & macro massing),
 * Phase B isolates EACH individual element (e.g. `chapel`, `tavern`, `granary`, `barn`, `wellhouse`,
 * or an interior hero piece like `workbench`, `dining_table`, `hearth`) and regenerates a crisp
 * 2×2 Synchronized Multi-View Turnaround conditioned on:
 *   1. Image 1: The isolated element's 2×2 `semantic-crease` 3D clay turnaround (exact geometry/angles!)
 *   2. Image 2: The WHOLE-SCENE overview image (`sky_view.png` or `scene_input.png` — locks palette & style!)
 *   3. Image 3 (optional): The element's cropped close-up from the overview (`crops/<id>.jpg`)
 *
 * Then runs Apple `DepthPro2-S` MPS ($0) + `discover_proposals.py` + `visual_hull_3d.py` +
 * `768px` per-view reference crops (`*_ref768.jpg`) so the per-element sculpting loop can refine
 * that building/asset across multiple rounds without ever carrying the rest of the scene in context!
 *
 * Usage:
 *   node coevolution/scene_element_paint.mjs \
 *     --glb public/village-aerial/buildings/tavern/gen3.glb \
 *     --overview public/village-aerial/sky_view.png \
 *     --crop public/village-aerial/crops/tavern.jpg \
 *     --name "Two-Storey Stone and Larch Alpine Tavern" \
 *     --out-dir public/village-aerial/elements/tavern \
 *     [--mode exterior|interior] [--skip-depth]
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OPENROUTER_IMG_ENDPOINT = 'https://openrouter.ai/api/v1/images';
const SEEDREAM_MODEL = 'bytedance-seed/seedream-5-5';

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) args[k] = true;
      else { args[k] = next; i++; }
    }
  }
  return args;
}

function loadOpenRouterKey() {
  if (process.env.OPENROUTER_API_KEY) return process.env.OPENROUTER_API_KEY.trim();
  const p = path.join(process.env.HOME || '', '.config/pgbench/openrouter.key');
  if (fs.existsSync(p)) return fs.readFileSync(p, 'utf8').trim();
  throw new Error('OpenRouter API key not found');
}

function imgToDataUrl(imgPath, maxSide = 1280) {
  const tmpJpg = `${imgPath}.ref.tmp.jpg`;
  execFileSync('python3', [
    '-c',
    `from PIL import Image; im=Image.open(${JSON.stringify(imgPath)}).convert('RGB'); im.thumbnail((${maxSide},${maxSide}), Image.Resampling.LANCZOS); im.save(${JSON.stringify(tmpJpg)}, 'JPEG', quality=92)`,
  ]);
  const url = `data:image/jpeg;base64,${fs.readFileSync(tmpJpg).toString('base64')}`;
  try { fs.unlinkSync(tmpJpg); } catch {}
  return url;
}

/** Auto-compute a balanced 4-corner 360° camera rig directly from the isolated element's 3D AABB! */
function autoRigFromBounds(bounds) {
  const lo = bounds.min, hi = bounds.max;
  const cx = 0.5 * (lo[0] + hi[0]);
  const cy = 0.5 * (lo[1] + hi[1]);
  const cz = 0.5 * (lo[2] + hi[2]);
  const sx = hi[0] - lo[0], sy = hi[1] - lo[1], sz = hi[2] - lo[2];
  const radius = 0.5 * Math.hypot(sx, sy, sz);
  const fov = 44;
  const dist = (radius / Math.sin((fov * 0.5 * Math.PI) / 180)) * 1.18;
  const azRad = (42 * Math.PI) / 180;
  const elRad = (22 * Math.PI) / 180;
  const horiz = dist * Math.cos(elRad);
  const dy = dist * Math.sin(elRad);
  const dx = horiz * Math.sin(azRad);
  const dz = horiz * Math.cos(azRad);

  return [
    { id: 'v0-se', label: 'Front-Right 3/4', pos: [cx + dx, cy + dy, cz + dz], target: [cx, cy, cz], fov },
    { id: 'v1-sw', label: 'Front-Left 3/4',  pos: [cx - dx, cy + dy, cz + dz], target: [cx, cy, cz], fov },
    { id: 'v2-nw', label: 'Rear-Left 3/4',   pos: [cx - dx, cy + dy, cz - dz], target: [cx, cy, cz], fov },
    { id: 'v3-ne', label: 'Rear-Right 3/4',  pos: [cx + dx, cy + dy, cz - dz], target: [cx, cy, cz], fov },
  ];
}

async function main() {
  const args = parseArgs(process.argv);
  const glbPath = path.resolve(ROOT, args.glb);
  const overviewPath = path.resolve(ROOT, args.overview);
  const cropPath = args.crop ? path.resolve(ROOT, args.crop) : null;
  const outDir = path.resolve(ROOT, args['out-dir']);
  const elemName = args.name || path.basename(outDir);
  const sceneMode = args.mode || 'exterior';
  const seed = Number(args.seed || 77026);
  const skipDepth = Boolean(args['skip-depth']);

  fs.mkdirSync(outDir, { recursive: true });
  const relGlb = '/' + path.relative(path.join(ROOT, 'public'), glbPath).replace(/\\/g, '/');

  // 1. Capture 4 auto-framed 1024px semantic-crease views + Pos/Nrm/Slot G-buffers via running Vite server
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--use-angle=metal', '--enable-unsafe-swiftshader', '--ignore-gpu-blocklist'],
  });
  const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
  await page.goto('http://127.0.0.1:5188/coevolution-capture.html?size=1024', { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.coevoCapture?.ready), { timeout: 30000 });
  const { bounds } = await page.evaluate((u) => window.coevoCapture.loadGlb(u), relGlb);
  const rig = autoRigFromBounds(bounds);

  const views = [];
  for (const v of rig) {
    const cap = await page.evaluate((opts) => window.coevoCapture.captureView(opts), {
      pos: v.pos, target: v.target, fov: v.fov, size: 1024, style: 'semantic-crease',
    });
    const clayFile = `${v.id}_clay.png`;
    await page.screenshot({ path: path.join(outDir, clayFile), type: 'png' });
    fs.writeFileSync(path.join(outDir, `${v.id}_geo_pos.bin`), Buffer.from(cap.posBase64, 'base64'));
    fs.writeFileSync(path.join(outDir, `${v.id}_geo_nrm.bin`), Buffer.from(cap.nrmBase64, 'base64'));
    fs.writeFileSync(path.join(outDir, `${v.id}_geo_slot.bin`), Buffer.from(cap.slotBase64, 'base64'));
    views.push({
      id: v.id,
      label: v.label,
      position: v.pos,
      target: v.target,
      fov: v.fov,
      gbuffSize: cap.gbuffSize,
      clay: clayFile,
      painted: `${v.id}_klein.png`,
      mogeNormal: `${v.id}_moge_normal.png`,
      mogeDepth: `${v.id}_moge_depth.png`,
      mogeValid: `${v.id}_moge_valid.png`,
      geoPosBin: `${v.id}_geo_pos.bin`,
      geoNrmBin: `${v.id}_geo_nrm.bin`,
      geoSlotBin: `${v.id}_geo_slot.bin`,
      viewMatrix: cap.viewMatrix,
      projectionMatrix: cap.projectionMatrix,
    });
  }
  await browser.close();

  // 2. Tile the 4 isolated element views into 2048x2048 `mv_grid_input.png`
  const gridInPath = path.join(outDir, 'mv_grid_input.png');
  execFileSync('python3', [
    '-c',
    `from PIL import Image; import sys; imgs=[Image.open(p).convert('RGB') for p in sys.argv[1:5]]; out=Image.new('RGB',(2048,2048)); ` +
    `out.paste(imgs[0],(0,0)); out.paste(imgs[1],(1024,0)); out.paste(imgs[2],(0,1024)); out.paste(imgs[3],(1024,1024)); out.save(sys.argv[5])`,
    ...views.map((v) => path.join(outDir, v.clay)),
    gridInPath,
  ]);

  // 3. Call Seedream 5.5 conditioned on [2x2 Element Clay Turnaround, Full Scene Overview, Element Crop]!
  const inputRefs = [
    { type: 'image_url', image_url: { url: imgToDataUrl(gridInPath, 1536) } },
    { type: 'image_url', image_url: { url: imgToDataUrl(overviewPath, 1024) } },
  ];
  if (cropPath && fs.existsSync(cropPath)) {
    inputRefs.push({ type: 'image_url', image_url: { url: imgToDataUrl(cropPath, 768) } });
  }

  const prompt =
    `STRICT 2x2 FOUR-VIEW ARCHITECTURAL ASSET TURNAROUND CONDITIONED ON A SCENE OVERVIEW. ` +
    `Image 1 is the EXACT 2x2 four-angle 3D blockout grid of the isolated asset ("${elemName}"). ` +
    `Image 2 is the master ${sceneMode} scene overview photograph showing this asset in context${cropPath ? ', and Image 3 is a close-up crop of this exact asset from the overview' : ''}. ` +
    `Keep Image 1's EXACT 2x2 grid layout, EXACT 4 camera angles, EXACT silhouettes, and EXACT pixel positions — DO NOT merge panels, DO NOT rotate or zoom any panel! ` +
    `Transfer the EXACT architectural details, materials, weathering, roof/wall craftsmanship, openings, trim, and character of "${elemName}" from Image 2${cropPath ? ' & Image 3' : ''} consistently across ALL FOUR 360-degree views of Image 1 on a clean plain neutral overcast grey studio backdrop (no surrounding buildings, terrain, sky, or grass). ` +
    `Soft even overcast studio daylight, neutral documentary photography, zero harsh cast shadows, 100% consistent across all four angles.`;

  const apiKey = loadOpenRouterKey();
  const gridOutPath = path.join(outDir, 'mv_grid_painted.png');
  let json;
  let lastErr;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await fetch(OPENROUTER_IMG_ENDPOINT, {
        method: 'POST',
        signal: AbortSignal.timeout(180000),
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
          'HTTP-Referer': 'https://potemkin3d.local/scene-element-paint',
          'X-Title': 'Phase B Overview-Conditioned Element Turnaround',
        },
        body: JSON.stringify({
          model: SEEDREAM_MODEL,
          prompt,
          resolution: '2K',
          aspect_ratio: '1:1',
          output_format: 'png',
          n: 1,
          seed,
          input_references: inputRefs,
        }),
      });
      const text = await res.text();
      if (!res.ok) throw new Error(`Seedream HTTP ${res.status}: ${text.slice(0, 400)}`);
      json = JSON.parse(text);
      break;
    } catch (err) {
      lastErr = err;
      if (attempt < 3) await new Promise((r) => setTimeout(r, 3000 * attempt));
    }
  }
  if (!json) throw lastErr;
  const item = json.data?.[0];
  if (item?.b64_json) fs.writeFileSync(gridOutPath, Buffer.from(item.b64_json, 'base64'));
  else if (item?.url) fs.writeFileSync(gridOutPath, Buffer.from(await (await fetch(item.url)).arrayBuffer()));
  else throw new Error('No image returned from Seedream 5.5');
  const costUsd = Number(json.usage?.cost ?? 0.043);

  // 4. Split painted 2x2 grid into v0..v3 + lightweight 768px JPEG quadrant crops (*_ref768.jpg)
  execFileSync('python3', [
    '-c',
    `import json, sys; from PIL import Image; im=Image.open(sys.argv[1]).convert('RGB'); W,H=im.size; hw,hh=W//2,H//2; ` +
    `boxes=[(0,0,hw,hh),(hw,0,W,hh),(0,hh,hw,H),(hw,hh,W,H)]; views=json.loads(sys.argv[3]); ` +
    `[ (t:=im.crop(b).resize((1024,1024), Image.Resampling.LANCZOS), t.save(sys.argv[2]+'/'+v['id']+'_klein.png'), ` +
    `   t.resize((768,768), Image.Resampling.LANCZOS).save(sys.argv[2]+'/'+v['id']+'_ref768.jpg', format='JPEG', quality=88)) ` +
    `  for v,b in zip(views,boxes) ]`,
    gridOutPath, outDir, JSON.stringify(views),
  ]);

  fs.writeFileSync(path.join(outDir, 'views.json'), JSON.stringify({
    element: elemName,
    overviewRef: overviewPath,
    cropRef: cropPath,
    painter: 'seedream-5.5-overview-conditioned-2x2',
    paintCostUsd: costUsd,
    views,
  }, null, 2));

  // 5. Optional Apple DepthPro2-S MPS depth & normals ($0, low RAM!)
  let depthInfo = null;
  if (!skipDepth) {
    const dOut = execFileSync(
      'uv',
      ['run', '--with', 'git+https://github.com/apple-aiml-research/ml-depth-pro-2', 'python3', path.join(ROOT, 'coevolution/local_depthpro2.py'), '--mode', 'views', '--views-dir', outDir],
      { encoding: 'utf8', cwd: ROOT },
    );
    depthInfo = JSON.parse(dOut.trim().split('\n').pop());
  }

  console.log(JSON.stringify({
    ok: true,
    element: elemName,
    outDir,
    gridPainted: gridOutPath,
    refsUsed: inputRefs.length,
    costUsd,
    depth: depthInfo,
  }, null, 2));
}

main().catch((e) => { console.error(e); process.exit(1); });

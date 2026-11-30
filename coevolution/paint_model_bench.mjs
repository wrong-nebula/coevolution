#!/usr/bin/env node
/**
 * Paint-model bake-off for the 2x2 synchronized turnaround grid (PAID: one image call per model).
 *
 * Sends the SAME `mv_grid_input.png` and the SAME pipeline prompt to several image models on
 * OpenRouter's images endpoint, then scores every result the way the pipeline does:
 *   - paint-to-blockout registration per tile (paint_registration.py: oriented-edge chamfer as painted and
 *     after the best small shift/scale), plus the legacy backdrop-threshold silhouette IoU for comparison
 *   - bison-1 view admission (quality score, admit/reject, pose-drift probability), ~$0.0002 per tile
 *
 *   node coevolution/paint_model_bench.mjs --views-dir <views dir with clay tiles + G-buffers> \
 *        --rig chapel --models bytedance-seed/seedream-5-5,black-forest-labs/flux-3-image-klein [--seed 2026]
 *
 * Results: <views dir>/../paint_bench/<model>/{grid.png, <view>_tile.png} and paint_bench/results.json.
 * One try per model: single-sample numbers, not a distribution.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { evaluatePaintedViewAdmission } from './bison_gate.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ENDPOINT = 'https://openrouter.ai/api/v1/images';

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    if (!argv[i].startsWith('--')) continue;
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) out[argv[i].slice(2)] = true;
    else out[argv[i].slice(2)] = argv[++i];
  }
  return out;
}

function loadKey() {
  if (process.env.OPENROUTER_API_KEY?.trim()) return process.env.OPENROUTER_API_KEY.trim();
  const p = path.join(process.env.HOME || '', '.config/pgbench/openrouter.key');
  if (fs.existsSync(p)) return fs.readFileSync(p, 'utf8').trim();
  throw new Error('OpenRouter key not found (OPENROUTER_API_KEY or ~/.config/pgbench/openrouter.key)');
}

/** The exact production prompt: MV_PROMPTS[rig].discover from mv_grid_paint.mjs (that module runs main() on import). */
function pipelinePrompt(rig) {
  const src = fs.readFileSync(path.join(HERE, 'mv_grid_paint.mjs'), 'utf8');
  const start = src.indexOf('const MV_PROMPTS = {');
  let depth = 0;
  let end = -1;
  for (let i = src.indexOf('{', start); i < src.length; i++) {
    if (src[i] === '{') depth++;
    else if (src[i] === '}' && --depth === 0) {
      end = i + 1;
      break;
    }
  }
  const prompts = new Function(`return (${src.slice(src.indexOf('{', start), end)});`)();
  return (prompts[rig] || prompts.chapel).discover;
}

function jpegDataUrl(imgPath, maxDim, quality) {
  const tmp = path.join(path.dirname(imgPath), `.bench_ref_${process.pid}.jpg`);
  execFileSync('python3', ['-c', `from PIL import Image; im=Image.open(${JSON.stringify(imgPath)}).convert('RGB'); im.thumbnail((${maxDim},${maxDim}), Image.Resampling.LANCZOS); im.save(${JSON.stringify(tmp)}, 'JPEG', quality=${quality})`]);
  const url = `data:image/jpeg;base64,${fs.readFileSync(tmp).toString('base64')}`;
  fs.unlinkSync(tmp);
  return url;
}

async function paint(model, prompt, refUrl, seed, outPath) {
  const base = { model, prompt, n: 1, input_references: [{ type: 'image_url', image_url: { url: refUrl } }] };
  const bodies = [
    { ...base, resolution: '2K', aspect_ratio: '1:1', output_format: 'png', seed },
    { ...base, aspect_ratio: '1:1' },
    base,
  ];
  let lastErr = 'no attempt';
  for (const body of bodies) {
    const t0 = Date.now();
    const res = await fetch(ENDPOINT, {
      method: 'POST',
      signal: AbortSignal.timeout(170000),
      headers: { Authorization: `Bearer ${loadKey()}`, 'Content-Type': 'application/json', 'X-Title': 'Co-Evolution paint model bench' },
      body: JSON.stringify(body),
    });
    const text = await res.text();
    if (!res.ok) {
      lastErr = `HTTP ${res.status}: ${text.slice(0, 160)}`;
      if (res.status === 400 || res.status === 422) continue;   // retry with fewer optional parameters
      break;
    }
    const json = JSON.parse(text);
    const item = json.data?.[0];
    if (item?.b64_json) fs.writeFileSync(outPath, Buffer.from(item.b64_json, 'base64'));
    else if (item?.url) fs.writeFileSync(outPath, Buffer.from(await (await fetch(item.url)).arrayBuffer()));
    else {
      lastErr = `no image in response: ${text.slice(0, 120)}`;
      break;
    }
    return { ok: true, costUsd: Number(json.usage?.cost ?? NaN), seconds: (Date.now() - t0) / 1000, paramsUsed: Object.keys(body).filter((k) => !['model', 'prompt', 'input_references'].includes(k)) };
  }
  return { ok: false, error: lastErr };
}

const PY_SCORE = `
import json, sys
from pathlib import Path
from PIL import Image
sys.path.insert(0, sys.argv[5])
import paint_registration as pr
grid, out_dir, views_dir = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
views = json.loads(sys.argv[4])
im = Image.open(grid).convert('RGB')
W, H = im.size
hw, hh = W // 2, H // 2
tiles = []
for v, b in zip(views, [(0, 0, hw, hh), (hw, 0, W, hh), (0, hh, hw, H), (hw, hh, W, H)]):
    tile = im.crop(b).resize((1024, 1024), Image.Resampling.LANCZOS)
    tile.save(out_dir / (v['id'] + '_tile.png'))
    r = pr.score_image(tile, *pr.load_view_geometry(views_dir, v))
    r['id'] = v['id']
    tiles.append(r)
print(json.dumps({'size': [W, H], 'tiles': tiles, **pr.summarize(tiles)}))
`;

async function main() {
  const args = parseArgs(process.argv);
  const viewsDir = path.resolve(String(args['views-dir']));
  const models = String(args.models).split(',').map((s) => s.trim()).filter(Boolean);
  const rig = String(args.rig || 'chapel');
  const seed = Number(args.seed ?? 2026);
  const manifest = JSON.parse(fs.readFileSync(path.join(viewsDir, 'views.json'), 'utf8'));
  const prompt = pipelinePrompt(rig);
  const refUrl = jpegDataUrl(path.join(viewsDir, 'mv_grid_input.png'), 1536, 94);
  const benchDir = path.join(path.dirname(viewsDir), 'paint_bench');
  const results = [];
  for (const model of models) {
    const dir = path.join(benchDir, model.replace(/[^a-z0-9.-]+/gi, '_'));
    fs.mkdirSync(dir, { recursive: true });
    const gridPath = path.join(dir, 'grid.png');
    const r = { model, ...(await paint(model, prompt, refUrl, seed, gridPath).catch((e) => ({ ok: false, error: String(e.message).slice(0, 160) }))) };
    if (r.ok) {
      const sc = JSON.parse(execFileSync('python3', ['-c', PY_SCORE, gridPath, dir, viewsDir, JSON.stringify(manifest.views), HERE], { encoding: 'utf8' }).trim().split('\n').pop());
      r.outputSize = sc.size;
      r.tiles = sc.tiles;
      r.registration = { meanRegistration: sc.meanRegistration, meanAligned: sc.meanAligned, minAligned: sc.minAligned, accepted: sc.accepted };
      r.meanIou = sc.meanLegacyIou;   // legacy backdrop-threshold IoU, for comparison only
      if (!args['no-bison']) {
        const adm = await Promise.all(manifest.views.map((v) => evaluatePaintedViewAdmission({
          clayPath: path.join(viewsDir, v.clay), paintedPath: path.join(dir, `${v.id}_tile.png`), landmarkTilePath: null, viewId: v.id, assetName: rig,
        }).catch((e) => ({ ok: false, error: String(e.message).slice(0, 80) }))));
        const okA = adm.filter((a) => a?.ok);
        r.bison = {
          meanQuality: okA.length ? +(okA.reduce((s, a) => s + Number(a.qualityScore ?? 0), 0) / okA.length).toFixed(3) : null,
          admitted: okA.filter((a) => a.admitted !== false).length, judged: okA.length,
          maxPoseDrift: okA.length ? +Math.max(...okA.map((a) => Number(a.probabilities?.majorPoseDrift ?? 0))).toFixed(3) : null,
          costUsd: +adm.reduce((s, a) => s + Number(a?.costUsd || 0), 0).toFixed(5),
        };
      }
    }
    results.push(r);
    console.log(JSON.stringify({ model, ok: r.ok, registration: r.registration?.meanRegistration, aligned: r.registration?.meanAligned, accepted: r.registration?.accepted, legacyIou: r.meanIou, quality: r.bison?.meanQuality, admitted: r.bison ? `${r.bison.admitted}/${r.bison.judged}` : null, costUsd: r.costUsd, s: r.seconds && +r.seconds.toFixed(1), error: r.error }));
  }
  const total = results.reduce((s, r) => s + (Number.isFinite(r.costUsd) ? r.costUsd : 0) + (r.bison?.costUsd || 0), 0);
  fs.writeFileSync(path.join(benchDir, 'results.json'), JSON.stringify({ rig, seed, prompt: 'MV_PROMPTS[rig].discover', triesPerModel: 1, totalCostUsd: +total.toFixed(4), results }, null, 2));
  console.log(JSON.stringify({ ok: true, models: results.length, painted: results.filter((r) => r.ok).length, totalCostUsd: +total.toFixed(4) }));
}

main().catch((err) => {
  console.error(String(err?.stack || err).replace(/sk-or-[A-Za-z0-9-]+/g, '<key>'));
  process.exit(1);
});

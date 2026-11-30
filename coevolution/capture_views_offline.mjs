#!/usr/bin/env node
/**
 * Co-Evolution v3 — $0 offline views capture (no paint API, no network).
 *
 * Drives the SAME production capture harness as `mv_grid_paint.mjs`
 * (`coevolution-capture.html` -> `src/coevolution/capture.ts`) so the resulting
 * `views.json` + `*_geo_pos.bin` / `*_geo_nrm.bin` / `*_geo_slot.bin` are byte-for-byte the real
 * production contract — but never calls a painter.
 *
 *   --glb <blockout.glb>     Gen-k blockout geometry (clay + G-buffers, exactly like mv_grid_paint)
 *   --target-glb <later.glb> optional: a LATER generation of the same asset, captured through the
 *                            identical cameras as a `textured` beauty frame + its own G-buffers.
 *                            `make_offline_fixture.py` turns that into a synthetic "painted target"
 *                            with exact ground-truth 3D (used by the v3 A/B benchmark).
 *   --out-dir <views dir>    e.g. public/coevolution-v3-fixture/chapel/gen0/views
 *   --rig chapel|watermill   camera rig (same numbers as MV_RIGS in mv_grid_paint.mjs)
 *   --rig-json <file>        or any rig: [{ id, label, pos:[x,y,z], target:[x,y,z], fov }] in Three.js Y-up metres
 *                            (e.g. the close-range per-proposal rigs written by make_closeup_rigs.py)
 *
 * Writes `views.json` with the mv_grid_paint schema (`painter: "offline-capture"`, `paintCostUsd: 0`).
 * The `painted` tile (`<id>_klein.png`) is NOT written here.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');

// Kept numerically identical to MV_RIGS in mv_grid_paint.mjs (that module runs main() on import).
const RIGS = {
  chapel: [
    { id: 'v0-se', label: 'South-East 3/4 (Front)', pos: [12.0, 6.6, 15.6], target: [0.6, 5.4, -0.2], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Front)', pos: [-11.4, 6.4, 15.2], target: [0.4, 5.4, -0.2], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear)', pos: [-11.8, 6.4, -15.6], target: [0.4, 5.4, -0.2], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Rear)', pos: [12.8, 6.8, -16.8], target: [0.8, 5.6, -0.2], fov: 44 },
  ],
  watermill: [
    { id: 'v0-se', label: 'South-East 3/4 (Wheel & Front)', pos: [11.8, 5.6, 14.2], target: [0.7, 4.1, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Front & West)', pos: [-11.4, 5.6, 14.2], target: [0.2, 4.1, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear & West)', pos: [-11.4, 5.6, -14.2], target: [0.2, 4.1, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Wheel & Rear)', pos: [11.8, 5.6, -14.2], target: [0.7, 4.1, 0.0], fov: 44 },
  ],
};

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (!a.startsWith('--')) continue;
    const key = a.slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) out[key] = true;
    else {
      out[key] = next;
      i++;
    }
  }
  return out;
}

const LAUNCH_ARGS = ['--use-gl=angle', '--enable-webgl', '--ignore-gpu-blocklist', '--mute-audio'];

/**
 * Launch Chromium without ever downloading a browser: use Playwright's pinned build when it is
 * installed, else fall back to whatever Chromium build is already in the local Playwright cache
 * (or `COEVO_CHROMIUM_PATH`). Returns { browser, executable } so runs record what rendered them.
 */
async function launchBrowser() {
  const explicit = process.env.COEVO_CHROMIUM_PATH;
  if (explicit) return { browser: await chromium.launch({ headless: true, executablePath: explicit, args: LAUNCH_ARGS }), executable: explicit };
  try {
    return { browser: await chromium.launch({ headless: true, args: LAUNCH_ARGS }), executable: 'playwright-pinned' };
  } catch (err) {
    if (!/Executable doesn't exist/.test(String(err?.message))) throw err;
    const cache = path.join(process.env.HOME || '', 'Library/Caches/ms-playwright');
    const builds = fs.existsSync(cache) ? fs.readdirSync(cache) : [];
    const rank = (n) => Number(n.split('-').pop()) || 0;
    const candidates = [];
    for (const b of builds.filter((n) => n.startsWith('chromium_headless_shell-')).sort((a, c) => rank(c) - rank(a))) {
      candidates.push(path.join(cache, b, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell'));
    }
    for (const b of builds.filter((n) => /^chromium-\d+$/.test(n)).sort((a, c) => rank(c) - rank(a))) {
      candidates.push(path.join(cache, b, 'chrome-mac-arm64', 'Google Chrome for Testing.app', 'Contents', 'MacOS', 'Google Chrome for Testing'));
    }
    const exe = candidates.find((p) => fs.existsSync(p));
    if (!exe) throw err;
    console.error(`[capture_views_offline] Playwright's pinned Chromium is not installed; using cached build ${exe}`);
    return { browser: await chromium.launch({ headless: true, executablePath: exe, args: LAUNCH_ARGS }), executable: exe };
  }
}

async function main() {
  const args = parseArgs(process.argv);
  if (!args.glb || !args['out-dir']) {
    console.error('usage: capture_views_offline.mjs --glb <blockout.glb> --out-dir <views dir> [--target-glb <later.glb>] [--rig chapel]');
    process.exit(2);
  }
  const rigName = args['rig-json'] ? path.basename(String(args['rig-json']), '.json') : args.rig || 'chapel';
  const rig = args['rig-json'] ? JSON.parse(fs.readFileSync(path.resolve(String(args['rig-json'])), 'utf8')) : RIGS[rigName];
  if (!Array.isArray(rig) || !rig.length) throw new Error(`unknown or empty rig ${rigName} (built-in: ${Object.keys(RIGS).join(', ')})`);
  const outDir = path.resolve(args['out-dir']);
  fs.mkdirSync(outDir, { recursive: true });

  // The capture page can only load GLBs served from public/, so stage copies next to the views dir.
  const pubRoot = path.join(ROOT, 'public');
  const stageDir = path.dirname(outDir);
  if (!stageDir.startsWith(pubRoot + path.sep)) throw new Error(`--out-dir must live under ${pubRoot}`);
  const stage = (src, name) => {
    const dst = path.join(stageDir, name);
    if (path.resolve(src) !== dst) fs.copyFileSync(path.resolve(src), dst);
    return '/' + path.relative(pubRoot, dst).split(path.sep).join('/');
  };
  const blockoutUrl = stage(args.glb, 'model.glb');
  const targetUrl = args['target-glb'] ? stage(args['target-glb'], 'target.glb') : null;

  const server = await createServer({ root: ROOT, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false, watch: null } });
  await server.listen();
  const baseUrl = server.resolvedUrls.local[0];
  let browser;
  let browserExecutable;
  try {
    ({ browser, executable: browserExecutable } = await launchBrowser());
  } catch (err) {
    await server.close();
    throw err;
  }

  const views = [];
  let slotNames = [];
  let targetSlotNames = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
    await page.goto(`${baseUrl}coevolution-capture.html?size=1024`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => Boolean(window.coevoCapture?.ready), null, { timeout: 60000 });

    await page.evaluate((u) => window.coevoCapture.loadGlb(u), `${blockoutUrl}?t=${Date.now()}`);
    for (const cam of rig) {
      const res = await page.evaluate(
        (c) => window.coevoCapture.captureView({ pos: c.pos, target: c.target, fov: c.fov, size: 1024, style: 'semantic-crease' }),
        cam,
      );
      slotNames = res.slotNames || [];
      const v = {
        id: cam.id,
        label: cam.label,
        fov: cam.fov,
        position: cam.pos,
        target: cam.target,
        clay: `${cam.id}_clay.png`,
        geoPosBin: `${cam.id}_geo_pos.bin`,
        geoNrmBin: `${cam.id}_geo_nrm.bin`,
        geoSlotBin: `${cam.id}_geo_slot.bin`,
        gbuffSize: res.gbuffSize,
        painted: `${cam.id}_klein.png`,
        mogeNormal: `${cam.id}_moge_normal.png`,
        mogeDepth: `${cam.id}_moge_depth.png`,
        mogeValid: `${cam.id}_moge_valid.png`,
        viewMatrix: res.viewMatrix,
        projectionMatrix: res.projectionMatrix,
      };
      await page.screenshot({ path: path.join(outDir, v.clay) });
      fs.writeFileSync(path.join(outDir, v.geoPosBin), Buffer.from(res.posBase64, 'base64'));
      fs.writeFileSync(path.join(outDir, v.geoNrmBin), Buffer.from(res.nrmBase64, 'base64'));
      fs.writeFileSync(path.join(outDir, v.geoSlotBin), Buffer.from(res.slotBase64, 'base64'));
      views.push(v);
    }

    if (targetUrl) {
      await page.evaluate((u) => window.coevoCapture.loadGlb(u), `${targetUrl}?t=${Date.now()}`);
      for (let i = 0; i < rig.length; i++) {
        const cam = rig[i];
        const res = await page.evaluate(
          (c) => window.coevoCapture.captureView({ pos: c.pos, target: c.target, fov: c.fov, size: 1024, style: 'textured' }),
          cam,
        );
        targetSlotNames = res.slotNames || [];
        const v = views[i];
        // Same camera => matrices must be bit-identical to the blockout capture.
        const same = JSON.stringify(res.viewMatrix) === JSON.stringify(v.viewMatrix) && JSON.stringify(res.projectionMatrix) === JSON.stringify(v.projectionMatrix);
        if (!same) throw new Error(`target capture camera drifted from blockout capture for ${cam.id}`);
        v.targetTextured = `${cam.id}_target_textured.png`;
        v.targetGeoPosBin = `${cam.id}_target_geo_pos.bin`;
        v.targetGeoNrmBin = `${cam.id}_target_geo_nrm.bin`;
        v.targetGeoSlotBin = `${cam.id}_target_geo_slot.bin`;
        await page.screenshot({ path: path.join(outDir, v.targetTextured) });
        fs.writeFileSync(path.join(outDir, v.targetGeoPosBin), Buffer.from(res.posBase64, 'base64'));
        fs.writeFileSync(path.join(outDir, v.targetGeoNrmBin), Buffer.from(res.nrmBase64, 'base64'));
        fs.writeFileSync(path.join(outDir, v.targetGeoSlotBin), Buffer.from(res.slotBase64, 'base64'));
      }
    }
  } finally {
    await browser.close();
    await server.close();
  }

  fs.writeFileSync(
    path.join(outDir, 'views.json'),
    JSON.stringify(
      {
        gen: Number(args.gen ?? 0),
        mode: 'discover',
        painter: 'offline-capture',
        rig: rigName,
        captureBrowser: path.basename(path.dirname(path.dirname(browserExecutable))) || browserExecutable,
        slotNames,
        targetSlotNames: targetUrl ? targetSlotNames : undefined,
        paintCostUsd: 0,
        views,
      },
      null,
      2,
    ),
  );
  console.log(JSON.stringify({ ok: true, views: views.length, outDir, hasTarget: Boolean(targetUrl), costUsd: 0 }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

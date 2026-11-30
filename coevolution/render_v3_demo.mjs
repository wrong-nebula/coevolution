#!/usr/bin/env node
/**
 * Render the Co-Evolution v3 tech demo (`coevolution-v3-demo.html`) to an MP4, deterministically.
 *
 * Starts its own Vite server, opens the page in headless Chromium, steps `window.demoEngine.setTime(t)`
 * frame by frame and pipes JPEG frames into ffmpeg (1920x1080, 30 fps, H.264).
 *
 *   node coevolution/render_v3_demo.mjs --run /coevolution-chapel-v3-klein --out <file.mp4>
 *   node coevolution/render_v3_demo.mjs --run /coevolution-chapel-v3-klein --keyframes <dir>   (stills every 4 s)
 *
 * Prepare `<run>/demo/` first with `coevolution/make_v3_demo_assets.py`.
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';
import { createServer } from 'vite';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const FPS = 30;
const WIDTH = 1920;
const HEIGHT = 1080;
const LAUNCH_ARGS = ['--use-gl=angle', '--use-angle=metal', '--enable-webgl', '--ignore-gpu-blocklist', '--disable-dev-shm-usage', '--mute-audio'];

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

async function launchBrowser() {
  try {
    return await chromium.launch({ headless: true, args: LAUNCH_ARGS });
  } catch (err) {
    if (!/Executable doesn't exist/.test(String(err?.message))) throw err;
    const cache = path.join(process.env.HOME || '', 'Library/Caches/ms-playwright');
    const rank = (n) => Number(n.split('-').pop()) || 0;
    const exe = (fs.existsSync(cache) ? fs.readdirSync(cache) : [])
      .filter((n) => n.startsWith('chromium_headless_shell-'))
      .sort((a, b) => rank(b) - rank(a))
      .map((b) => path.join(cache, b, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell'))
      .find((p) => fs.existsSync(p));
    if (!exe) throw err;
    return chromium.launch({ headless: true, executablePath: exe, args: LAUNCH_ARGS });
  }
}

async function main() {
  const args = parseArgs(process.argv);
  const run = String(args.run || '/coevolution-chapel-v3-klein');
  const server = await createServer({ root: ROOT, logLevel: 'error', server: { port: 0, host: '127.0.0.1', hmr: false, watch: null } });
  await server.listen();
  const url = `${server.resolvedUrls.local[0]}coevolution-v3-demo.html?run=${encodeURIComponent(run)}`;
  const browser = await launchBrowser();
  try {
    const page = await (await browser.newContext({ viewport: { width: WIDTH, height: HEIGHT }, deviceScaleFactor: 1 })).newPage();
    page.on('pageerror', (e) => console.error('[pageerror]', e.message));
    await page.goto(url, { waitUntil: 'load', timeout: 180000 });
    await page.waitForFunction(() => Boolean(window.demoEngine?.ready || window.demoError), null, { timeout: 300000 });
    const err = await page.evaluate(() => window.demoError);
    if (err) throw new Error(`demo page failed to load: ${err}`);
    const duration = await page.evaluate(() => window.demoEngine.duration);
    console.log(`demo ready: ${duration.toFixed(1)} s`);

    if (args.keyframes) {
      const dir = path.resolve(String(args.keyframes));
      fs.mkdirSync(dir, { recursive: true });
      const times = args.times ? String(args.times).split(',').map(Number) : Array.from({ length: Math.ceil(duration / 4) }, (_, i) => +(i * 4 + 2).toFixed(1));
      for (const t of times) {
        await page.evaluate((tt) => window.demoEngine.setTime(tt), t);
        const out = path.join(dir, `kf_${String(t.toFixed(1)).padStart(5, '0')}.jpg`);
        await page.screenshot({ path: out, type: 'jpeg', quality: 88 });
      }
      console.log(JSON.stringify({ ok: true, keyframes: times.length, dir }));
      return;
    }

    const outMp4 = path.resolve(String(args.out || path.join(ROOT, 'public', run.replace(/^\/+/, ''), 'demo', 'coevolution_v3_demo.mp4')));
    fs.mkdirSync(path.dirname(outMp4), { recursive: true });
    const total = Math.round(duration * FPS);
    const ff = spawn('ffmpeg', ['-y', '-f', 'image2pipe', '-vcodec', 'mjpeg', '-r', String(FPS), '-i', '-', '-c:v', 'libx264', '-preset', 'medium', '-crf', '18', '-pix_fmt', 'yuv420p', '-movflags', '+faststart', outMp4], { stdio: ['pipe', 'ignore', 'pipe'] });
    let ffErr = '';
    ff.stderr.on('data', (d) => { ffErr += d.toString(); });
    const done = new Promise((resolve, reject) => {
      ff.on('close', (c) => (c === 0 ? resolve() : reject(new Error(`ffmpeg exited ${c}: ${ffErr.slice(-600)}`))));
      ff.on('error', reject);
    });
    const t0 = Date.now();
    for (let f = 0; f < total; f++) {
      await page.evaluate((tt) => window.demoEngine.setTime(tt), f / FPS);
      const buf = await page.screenshot({ type: 'jpeg', quality: 93 });
      if (!ff.stdin.write(buf)) await new Promise((r) => ff.stdin.once('drain', r));
      if ((f + 1) % 300 === 0 || f === total - 1) console.log(`  frame ${f + 1}/${total} · ${((Date.now() - t0) / 1000).toFixed(0)} s`);
    }
    ff.stdin.end();
    await done;
    console.log(JSON.stringify({ ok: true, out: outMp4, seconds: +duration.toFixed(1), frames: total, mb: +(fs.statSync(outMp4).size / 1048576).toFixed(1) }));
  } finally {
    await browser.close();
    await server.close();
  }
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

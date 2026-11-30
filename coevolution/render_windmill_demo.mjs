#!/usr/bin/env node
/**
 * Deterministic 1080p @ 30fps Pure-Clay Co-Evolution Tech Demo Video Renderer
 * Scene #6: Historic Octagonal Smock Windmill (Gemini 4 Neon Low, Gen 0 -> Gen 6)
 */
import { spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const args = process.argv.slice(2);
const keyframesOnly = args.includes('--keyframes');
const fps = 30;
const width = 1920;
const height = 1080;
const outMp4 = path.join(ROOT, 'public/coevolution-windmill-neon/smock_windmill_neon_clay_tech_demo.mp4');
const copyMp4 = path.resolve(ROOT, '..', 'smock_windmill_neon_clay_tech_demo.mp4');

async function main() {
  const browser = await chromium.launch({
    headless: true,
    args: [
      '--use-gl=angle',
      '--use-angle=metal',
      '--enable-unsafe-swiftshader',
      '--ignore-gpu-blocklist',
      '--disable-dev-shm-usage',
    ],
  });
  const context = await browser.newContext({ viewport: { width, height }, deviceScaleFactor: 1 });
  const page = await context.newPage();
  page.on('console', (m) => { if (m.type() === 'error') console.error('[browser error]', m.text()); });
  page.on('pageerror', (e) => console.error('[pageerror]', e.message));

  console.log('Opening http://127.0.0.1:5188/coevolution-windmill-demo.html ...');
  await page.goto('http://127.0.0.1:5188/coevolution-windmill-demo.html', { waitUntil: 'networkidle', timeout: 120000 });
  await page.waitForFunction(() => Boolean(window.demoEngine?.ready), { timeout: 120000 });
  const duration = await page.evaluate(() => window.demoEngine.duration);
  console.log(`Windmill demo engine ready! Duration = ${duration}s`);

  if (keyframesOnly) {
    const times = [1.2, 3.6, 9.4, 14.8, 19.2, 26.8, 32.0, 36.2];
    for (const t of times) {
      await page.evaluate((tt) => window.demoEngine.setTime(tt), t);
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => r(null))));
      const out = `/tmp/wm_demo_kf_${t.toFixed(1).replace('.', '_')}.jpg`;
      await page.screenshot({ path: out, type: 'jpeg', quality: 92 });
      console.log(`Saved ${out}`);
    }
    await browser.close();
    return;
  }

  const totalFrames = Math.round(duration * fps);
  console.log(`Encoding ${totalFrames} frames (${width}x${height} @ ${fps}fps) -> ${outMp4}`);

  const ff = spawn(
    'ffmpeg',
    [
      '-y',
      '-f', 'image2pipe',
      '-vcodec', 'mjpeg',
      '-r', String(fps),
      '-i', '-',
      '-vf', 'scale=in_range=full:out_range=tv,format=yuv420p',
      '-c:v', 'libx264',
      '-preset', 'fast',
      '-crf', '17',
      '-color_range', 'tv',
      '-colorspace', 'bt709',
      '-color_primaries', 'bt709',
      '-color_trc', 'bt709',
      '-movflags', '+faststart',
      outMp4,
    ],
    { stdio: ['pipe', 'ignore', 'pipe'] },
  );

  let ffErr = '';
  ff.stderr.on('data', (d) => { ffErr += d.toString(); });
  const ffDone = new Promise((resolve, reject) => {
    ff.on('close', (code) => (code === 0 ? resolve(null) : reject(new Error(`ffmpeg exited ${code}: ${ffErr.slice(-800)}`))));
    ff.on('error', reject);
  });

  const t0 = Date.now();
  for (let f = 0; f < totalFrames; f++) {
    const t = f / fps;
    await page.evaluate((tt) => window.demoEngine.setTime(tt), t);
    const buf = await page.screenshot({ type: 'jpeg', quality: 94 });
    if (!ff.stdin.write(buf)) {
      await new Promise((r) => ff.stdin.once('drain', r));
    }
    if ((f + 1) % 150 === 0 || f === totalFrames - 1) {
      const elapsed = ((Date.now() - t0) / 1000).toFixed(1);
      const pct = (((f + 1) / totalFrames) * 100).toFixed(0);
      console.log(`  [${pct}%] frame ${f + 1}/${totalFrames} (t=${t.toFixed(2)}s) · ${elapsed}s elapsed`);
    }
  }

  ff.stdin.end();
  await ffDone;
  await browser.close();

  fs.copyFileSync(outMp4, copyMp4);
  const stat = fs.statSync(outMp4);
  console.log(`DONE! ${(stat.size / 1024 / 1024).toFixed(2)} MB -> ${outMp4}`);
  console.log(`Copied -> ${copyMp4}`);
}

main().catch((err) => { console.error(err); process.exit(1); });

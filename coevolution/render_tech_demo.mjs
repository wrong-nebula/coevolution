#!/usr/bin/env node
/**
 * Deterministic 1080p @ 30fps Pure-Clay Co-Evolution Tech Demo Video Renderer.
 * Drives `/coevolution-demo.html` frame-by-frame via Playwright and pipes JPEG frames
 * straight into `ffmpeg` stdin (zero temp frame bloat, tiny memory footprint!).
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
const outMp4 = path.join(ROOT, 'public/coevolution-watermill-hy4/alpine_watermill_clay_tech_demo.mp4');
const copyMp4 = path.resolve(ROOT, '..', 'alpine_watermill_clay_tech_demo.mp4');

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
  page.on('console', (m) => {
    if (m.type() === 'error') console.error('[browser error]', m.text());
  });
  page.on('pageerror', (e) => console.error('[pageerror]', e.message));

  console.log('Opening http://127.0.0.1:5188/coevolution-demo.html ...');
  await page.goto('http://127.0.0.1:5188/coevolution-demo.html', { waitUntil: 'networkidle', timeout: 120000 });
  await page.waitForFunction(() => Boolean(window.demoEngine?.ready), { timeout: 120000 });
  const duration = await page.evaluate(() => window.demoEngine.duration);
  console.log(`Demo engine ready! Duration = ${duration}s`);

  if (keyframesOnly) {
    const times = [1.2, 3.6, 6.2, 9.4, 13.7, 28.4, 34.5, 39.2];
    for (const t of times) {
      await page.evaluate((tt) => window.demoEngine.setTime(tt), t);
      await page.evaluate(() => new Promise((r) => requestAnimationFrame(() => r(null))));
      const out = `/tmp/demo_kf_${t.toFixed(1).replace('.', '_')}.jpg`;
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
      '-c:v', 'libx264',
      '-preset', 'medium',
      '-crf', '17',
      '-pix_fmt', 'yuv420p',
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

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

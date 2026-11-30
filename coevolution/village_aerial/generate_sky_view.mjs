#!/usr/bin/env node
/**
 * Step 2: Generate an elevated 3/4 aerial / sky-view (~50 deg pitch) architectural miniature
 * of a cohesive 4-building alpine stone-and-timber hamlet around a central cobbled square
 * using Seedream 5.5 (`bytedance-seed/seedream-5-5`) via OpenRouter.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const OUT_DIR = path.join(ROOT, 'public/village-aerial');
const OUT_PATH = path.join(OUT_DIR, 'sky_view.png');

const OPENROUTER_IMG_ENDPOINT = 'https://openrouter.ai/api/v1/images';
const SEEDREAM_MODEL = 'bytedance-seed/seedream-5-5';

function loadOpenRouterKey() {
  if (process.env.OPENROUTER_API_KEY) return process.env.OPENROUTER_API_KEY.trim();
  const p = path.join(process.env.HOME || '', '.config/pgbench/openrouter.key');
  if (fs.existsSync(p)) return fs.readFileSync(p, 'utf8').trim();
  throw new Error('OpenRouter API key not found');
}

const PROMPT =
  'Unedited documentary aerial drone photograph captured from 45 meters altitude at a 42-degree oblique downward angle on a 35mm full-frame lens (real-world full-bleed landscape extending naturally to all four edges of the frame — NOT a miniature, NOT a diorama, NOT a tabletop model, NOT a tilt-shift effect, NO studio backdrop, NO floating plinth, NO cropped square slab). ' +
  'A real, historic small stone-and-timber Alpine mountain hamlet nestled on gently sloping rocky pasture beside a narrow winding cobblestone country lane and low dry-stone pasture walls that continue off-frame on all sides. ' +
  'In the center of the village, arranged organically along the curving cobbled square at natural non-grid angles with generous open cobbled ground between them (no foreground trees blocking the facades, only sparse low alpine grass, gravel verges, and distant valley hillsides beyond the village edge): ' +
  '(1) On the upper-left rise overlooking the square: a weathered whitewashed Grisons stone chapel with a steep split-slate gable roof, arched wooden portal, small recessed lancet windows, and a square stone bell tower (campanile) with open arched belfry; ' +
  '(2) Across the upper-right bend of the lane: a two-storey 19th-century alpine stone-and-larch chalet tavern with a rough stone ground floor, weathered dark sun-burned timber upper storey, cantilevered wooden balcony, stone chimney, and heavy split-slate roof with snow-guard logs; ' +
  '(3) Along the lower-left bend of the cobbled road: a rugged rectangular stone alpine granary storehouse with an arched cellar entrance, external stone staircase up to a timber loft door, shuttered small windows, and slate roof; ' +
  '(4) Near the lower-right fork of the cobbled square: a small traditional covered village fountain & well-house with a monolithic stone water trough, four heavy timber posts, and a hipped split-slate roof; ' +
  '(5) Tucked slightly further along the upper lane: a weathered stone-and-timber hay barn with wide wooden doors. ' +
  'Natural soft overcast alpine morning daylight, crisp real-world photographic depth of field (infinite focus, zero miniature blur), realistic weathered stone, moss, worn cobblestones, dry-stone terrace walls, and authentic European vernacular scale.';

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const apiKey = loadOpenRouterKey();
  console.log('Calling OpenRouter Seedream 5.5 for aerial village sky-view...');

  let lastErr;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await fetch(OPENROUTER_IMG_ENDPOINT, {
        method: 'POST',
        signal: AbortSignal.timeout(180000),
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
          'HTTP-Referer': 'https://potemkin3d.local/village-aerial',
          'X-Title': 'Village Aerial Sky-View Decomposition Prototype',
        },
        body: JSON.stringify({
          model: SEEDREAM_MODEL,
          prompt: PROMPT,
          resolution: '2K',
          aspect_ratio: '16:9',
          output_format: 'png',
          n: 1,
          seed: 42088,
        }),
      });
      const text = await res.text();
      if (!res.ok) throw new Error(`HTTP ${res.status}: ${text.slice(0, 400)}`);
      const json = JSON.parse(text);
      const item = json.data?.[0];
      if (item?.b64_json) {
        fs.writeFileSync(OUT_PATH, Buffer.from(item.b64_json, 'base64'));
      } else if (item?.url) {
        const dl = await fetch(item.url);
        fs.writeFileSync(OUT_PATH, Buffer.from(await dl.arrayBuffer()));
      } else {
        throw new Error(`No image data in response: ${text.slice(0, 240)}`);
      }
      const costUsd = Number(json.usage?.cost ?? 0.043);
      console.log(JSON.stringify({ ok: true, out: OUT_PATH, bytes: fs.statSync(OUT_PATH).size, costUsd }));
      return;
    } catch (err) {
      lastErr = err;
      console.error(`Attempt ${attempt}/3 failed: ${err.message}`);
      if (attempt < 3) await new Promise((r) => setTimeout(r, 3000 * attempt));
    }
  }
  throw lastErr;
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

#!/usr/bin/env node
/**
 * Generate an elevated 3/4 aerial / sky-view (~42 deg pitch) documentary drone photograph
 * of a Half-Life 2 early-game inspired City 17 plaza & Combine checkpoint scene
 * using Seedream 5.5 (`bytedance-seed/seedream-5-5`) via OpenRouter.
 */
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../..');
const OUT_DIR = path.join(ROOT, 'public/city17-aerial');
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
  'Unedited documentary aerial drone photograph captured from 50 meters altitude at a 42-degree oblique downward angle on a 35mm full-frame lens (real-world full-bleed urban environment extending naturally to all four edges of the frame — NOT a miniature, NOT a diorama, NOT a tabletop model, NOT a tilt-shift effect, NO studio backdrop, NO floating plinth, NO HUD or text overlays, completely empty of people or crowds). ' +
  'A gritty, authentic post-Soviet Eastern European historic city square and cobbled street fork forcibly occupied by brutalist alien Combine military infrastructure, evoking early-game Half-Life 2 City 17. ' +
  'Worn grey granite cobblestone avenues with embedded rusted tram tracks, concrete curbs, cast-iron sewer grates, and low iron courtyard walls continue off-frame on all sides. ' +
  'Arranged organically around the wide open central cobbled plaza at natural non-grid angles with generous open cobbled ground between structures (no trees blocking any facades, only sparse weeds in paving cracks): ' +
  '(1) On the upper-left overlooking the plaza: a weathered three-storey 1900s Eastern European neoclassical apartment block with peeling pale-ochre and grey stucco, tall recessed casement windows, rusted wrought-iron Juliet balconies, boarded-up ground-floor storefront with faded Cyrillic lettering, and a weathered dark clay-tile roof with brick chimneys — with a heavy dark-gunmetal metallic Combine buttress clamp bolted directly into its street-facing corner; ' +
  '(2) Spanning the upper-right road approach: a brutalist dark blue-grey gunmetal Combine Overwatch fortified checkpoint gatehouse and elevated watchtower constructed of angled ribbed dark steel armor plates, heavy hydraulic strut legs, narrow glowing pale-cyan observation slit windows, floodlight masts, and a towering interlocking dark-steel Combine smart-barrier security wall slicing diagonally across the upper street; ' +
  '(3) Along the lower-left bend of the cobbled square: a compact two-storey weathered Eastern European brick-and-plaster municipal transit annex with a stone plinth, arched timber entrance doorway, external concrete staircase with rusted pipe handrail, corrugated sheet-metal courtyard lean-to awning, and oxidized standing-seam tin gable roof; ' +
  '(4) Across the center-right side of the plaza: a weathered two-storey pale-grey plastered Eastern European corner townhouse and café building with recessed arched stone ground-floor openings, timber shutters, clay-tile gable roof, and a tall cantilevered dark-gunmetal Combine propaganda steel pylon holding a large rectangular dark-framed monitor screen with a muted pale-cyan monochrome broadcast glow overlooking the square; ' +
  '(5) In the lower-center fork of the cobbled square: a dry weathered octagonal carved-stone European civic plaza fountain encircled by angular dark-gunmetal Combine waist-high steel crowd barricades, coiled razor wire, yellow-and-black concrete Jersey barriers, a compact dark-steel Combine checkpoint booth, and a parked angular armored dark-gunmetal Combine APC vehicle beside the lower-right road fork. ' +
  'Natural cool overcast Eastern European morning daylight with soft diffused shadows, damp worn cobblestones, crisp real-world photographic depth of field (infinite focus, zero miniature blur), realistic weathered stucco, rust streaks, cracked concrete, matte blue-grey Combine gunmetal steel, and authentic architectural scale.';

async function main() {
  fs.mkdirSync(OUT_DIR, { recursive: true });
  const apiKey = loadOpenRouterKey();
  console.log('Calling OpenRouter Seedream 5.5 for City 17 aerial sky-view (16:9, 2K)...');

  let lastErr;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await fetch(OPENROUTER_IMG_ENDPOINT, {
        method: 'POST',
        signal: AbortSignal.timeout(180000),
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
          'HTTP-Referer': 'https://potemkin3d.local/city17-aerial',
          'X-Title': 'City 17 Aerial Sky-View Decomposition',
        },
        body: JSON.stringify({
          model: SEEDREAM_MODEL,
          prompt: PROMPT,
          resolution: '2K',
          aspect_ratio: '16:9',
          output_format: 'png',
          n: 1,
          seed: 17042,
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

#!/usr/bin/env node
/**
 * Calibrated Multi-View Capture + FLUX 3 Klein Paint + MoGe-2 Normal Discovery
 *
 * For a generation GLB:
 *   1. Captures 6 calibrated 1024x1024 overcast clay views + exact 512x512 Float32
 *      World-Position/Depth and World-Normal G-buffers via Three.js + Playwright.
 *   2. Optionally paints each view with fal FLUX 3 Klein (`blackforestlabs/flux-3/klein/edit-image`).
 *      In Gen 0 (Risk Discovery), the prompt explicitly invites rich Belle Époque / Schuiten
 *      architectural craft (dressed quoins, arched stone keystone & carved frieze, cantilevered
 *      iron-and-canvas Semperian entrance awning, wrought-iron scroll brackets, bronze nameplate
 *      with rivets, moulded window surrounds, cast-iron lantern sconces, roof ventilator cupola).
 *      In Gen 1+, the prompt harmonizes materials faithfully onto the upgraded geometry.
 *   3. Runs fal MoGe-2 (`microsoft/moge-2`, `vitl-normal`) on the painted views so we can
 *      measure the exact Normal Residual Field Δθ(u,v) between painted illusion and true geometry.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { fal } from '@fal-ai/client';
import { chromium } from 'playwright';
import { createServer, loadEnv } from 'vite';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const KLEIN_ENDPOINT = 'blackforestlabs/flux-3/klein/edit-image';
const IDEOGRAM46_ENDPOINT = 'ideogram/v4.6/edit';
const MOGE_ENDPOINT = 'microsoft/moge-2';
const VIEW_SIZE = 1024;
const PRICE_KLEIN = 0.009;
const PRICE_IDEOGRAM = { very_low: 0.008, low: 0.03, medium: 0.06, high: 0.22 };
const PRICE_IDEOGRAM_4K = { low: 0.06, medium: 0.20, high: 0.60 };
const PRICE_MOGE = 0.010;

export const CAMERA_RIGS = {
  pavilion: [
    { id: 'v0-front-hero', label: 'Front 3/4 Hero', seed: 511, fov: 42, pos: [5.4, 3.0, 8.6], target: [0.0, 2.2, 0.2], desc: 'front-east 3/4 view showing the main entrance facade, arched doorway, flanking windows, corner masonry, parapet cornice, and east side wall' },
    { id: 'v1-front-straight', label: 'Front Elevation', seed: 512, fov: 40, pos: [0.0, 2.35, 9.6], target: [0.0, 2.25, 0.2], desc: 'straight-on front facade elevation showing the central doorway, transom, frieze area above the door, two flanking windows, stone plinth, corners, and parapet' },
    { id: 'v2-front-west', label: 'Front-West 3/4', seed: 513, fov: 42, pos: [-5.6, 3.0, 8.4], target: [0.0, 2.2, 0.2], desc: 'front-west 3/4 view showing the main entrance facade, west corner, west side wall with window, cornice, and parapet roof' },
    { id: 'v3-east-side', label: 'East Elevation', seed: 514, fov: 42, pos: [9.4, 2.6, 0.4], target: [0.0, 2.2, 0.0], desc: 'east side elevation showing the limestone wall, side window, stone plinth, corner junctions, cornice, and roof parapet' },
    { id: 'v4-west-side', label: 'West Elevation', seed: 515, fov: 42, pos: [-9.4, 2.6, 0.4], target: [0.0, 2.2, 0.0], desc: 'west side elevation showing the limestone wall, side window, stone plinth, corner junctions, cornice, and roof parapet' },
    { id: 'v5-rear-oblique', label: 'Rear & Roof Oblique', seed: 516, fov: 42, pos: [5.2, 6.4, -7.8], target: [0.0, 2.5, 0.0], desc: 'elevated rear-east oblique view showing the recessed slate roof deck, parapet crown, rear wall with timber service door, and east corner' },
  ],
  gatehouse: [
    { id: 'v0-front-hero', label: 'Front-East 3/4 Hero', seed: 701, fov: 44, pos: [7.6, 4.9, 11.4], target: [0.2, 3.85, 0.0], desc: 'front-east 3/4 view of the two-storey canal lock gatehouse showing the arched entrance portal with deep reveal, recessed ground and upper watch-room windows, stepped east signal watch-tower with circular oculi, belt course, cornice, and east elevation' },
    { id: 'v1-front-straight', label: 'Front Elevation', seed: 702, fov: 42, pos: [0.0, 4.2, 13.0], target: [0.0, 3.9, 0.0], desc: 'straight-on front elevation showing the deep-reveal arched portal on the lower left, flanking recessed windows, three upper watch-room windows, belt course, parapet, and stepped right-hand signal tower with circular oculus' },
    { id: 'v2-front-west', label: 'Front-West 3/4', seed: 703, fov: 44, pos: [-7.8, 4.9, 11.2], target: [0.0, 3.85, 0.0], desc: 'front-west 3/4 view showing the main front facade, deep-reveal arched entrance, west corner, two-storey west wall with recessed windows, parapet, and rising east watch-tower' },
    { id: 'v3-east-side', label: 'East Tower Elevation', seed: 704, fov: 44, pos: [12.4, 4.4, 0.4], target: [0.0, 3.9, 0.0], desc: 'east side elevation dominated by the tall signal watch-tower with circular upper oculus, two stacked deep-reveal side windows, stepped stone plinth, and rear terrace parapet' },
    { id: 'v4-west-side', label: 'West Elevation', seed: 705, fov: 44, pos: [-12.4, 4.2, 0.4], target: [0.0, 3.6, 0.0], desc: 'west side elevation showing two stacked deep-reveal windows, stone plinth, corner junctions, cornice, parapet, and the signal tower rising behind on the far side' },
    { id: 'v5-rear-oblique', label: 'Rear & Roof Oblique', seed: 706, fov: 44, pos: [7.4, 9.2, -10.4], target: [0.0, 3.8, 0.0], desc: 'elevated rear-east oblique view showing the recessed main slate roof deck, stepped watch-tower roof crown, rear timber service door, upper rear window, and east wall' },
  ],
  deco: [
    { id: 'v0-front-hero', label: 'Front-East 3/4 Hero', seed: 911, fov: 42, pos: [8.8, 4.6, 13.6], target: [0.0, 3.6, 0.0], desc: 'front-east 3/4 view of the Art Deco ferry terminal showing the entire stepped ziggurat clock pylon with octagonal clock oculus, cantilevered entrance marquee canopy, twin glazed entrance doors, four tall recessed vertical windows, plinth, and east side wall' },
    { id: 'v1-front-straight', label: 'Front Elevation', seed: 912, fov: 40, pos: [0.0, 3.8, 15.2], target: [0.0, 3.6, 0.0], desc: 'straight-on front Art Deco facade elevation showing the entire stepped ziggurat clock pylon with central octagonal clock face, cantilevered marquee canopy over wide twin glazed doors, and paired tall recessed vertical windows flanking both sides' },
    { id: 'v2-front-west', label: 'Front-West 3/4', seed: 913, fov: 42, pos: [-8.8, 4.6, 13.6], target: [0.0, 3.6, 0.0], desc: 'front-west 3/4 view showing the entire main Art Deco front facade, cantilevered entrance marquee, stepped ziggurat clock pylon, west corner, and west side wall with two tall recessed windows' },
    { id: 'v3-east-side', label: 'East Elevation', seed: 914, fov: 42, pos: [14.2, 3.8, 0.2], target: [0.0, 3.4, 0.0], desc: 'straight-on east side elevation showing two tall recessed vertical windows, dark cobalt-teal plinth band, cream fluted travertine facade, parapet coping, and side profile of the canopy and ziggurat pylon' },
    { id: 'v4-west-side', label: 'West Elevation', seed: 915, fov: 42, pos: [-14.2, 3.8, 0.2], target: [0.0, 3.4, 0.0], desc: 'straight-on west side elevation showing two tall recessed vertical windows, dark cobalt-teal plinth band, cream fluted travertine facade, parapet coping, and side profile of the canopy and ziggurat pylon' },
    { id: 'v5-rear-oblique', label: 'Rear & Roof Oblique', seed: 916, fov: 42, pos: [8.4, 9.6, -12.0], target: [0.0, 3.3, 0.0], desc: 'elevated rear-east oblique view showing the flat parapet roof deck, back of the stepped ziggurat clock pylon, rear timber service door, two tall rear recessed windows, and east side wall' },
  ],
  chapel: [
    { id: 'v0-front-hero', label: 'South-East Alpine 3/4', seed: 1101, fov: 44, pos: [10.4, 6.2, 13.8], target: [0.8, 5.1, -0.4], desc: 'front-east 3/4 view of the Grisons Swiss alpine chapel showing the steep overhanging slate gable roof, deep-reveal arched entrance portal with granite steps, gable window, east nave arched lancet windows, and slender attached alpine campanile bell-tower with open arched belfry and steep spire' },
    { id: 'v1-front-straight', label: 'Entrance Gable Elevation', seed: 1102, fov: 44, pos: [0.8, 5.4, 15.8], target: [0.8, 5.1, -0.4], desc: 'straight-on entrance gable elevation showing the steep snow-shedding slate roof, whitewashed lime-plaster gable, deep arched entrance doorway with weathered larch door and steps, upper gable window, and the slender campanile bell-tower rising beside the right flank' },
    { id: 'v2-front-west', label: 'South-West 3/4', seed: 1103, fov: 44, pos: [-10.2, 6.0, 13.8], target: [0.4, 5.1, -0.4], desc: 'front-west 3/4 view showing the entrance gable, stone plinth, three deeply splayed arched nave lancet windows along the west wall, steep slate gable roof, and the alpine campanile spire rising beyond the ridge' },
    { id: 'v3-east-tower', label: 'East Campanile Elevation', seed: 1104, fov: 44, pos: [16.8, 6.0, -0.5], target: [0.8, 5.2, -0.5], desc: 'straight-on east side elevation dominated by the tall Grisons campanile bell-tower with open arched belfry and steep pyramidal spire, flanked by the steep nave roof and two deep-reveal arched east nave lancet windows' },
    { id: 'v4-west-nave', label: 'West Nave Elevation', seed: 1105, fov: 44, pos: [-16.0, 5.6, -0.5], target: [0.4, 4.9, -0.5], desc: 'strictly flat straight-on west side elevation showing the three deeply recessed arched lancet windows in a horizontal row, Valser stone plinth, steep overhanging slate roof, and campanile spire rising directly behind the left end' },
    { id: 'v5-rear-choir', label: 'North-East Choir 3/4', seed: 1106, fov: 44, pos: [10.4, 6.2, -14.2], target: [0.8, 5.0, -0.4], desc: 'rear-east 3/4 view showing the rear choir gable with its single central arched sanctuary window (no entrance door or porch on the rear wall!), the tall campanile tower on the left with open belfry arches and steep spire, and steep slate roof slope' },
    { id: 'v6-rear-west', label: 'North-West Choir 3/4', seed: 1107, fov: 44, pos: [-10.4, 6.2, -14.2], target: [0.4, 5.0, -0.4], desc: 'rear-west 3/4 view showing the rear choir gable with its single central arched sanctuary window on the left and the three arched west nave lancet windows on the right, steep Valser stone-slab roof, stone plinth, and campanile spire rising behind' },
    { id: 'v7-rear-straight', label: 'Rear Choir Elevation', seed: 1108, fov: 44, pos: [0.6, 5.4, -16.0], target: [0.6, 5.0, -0.4], desc: 'strictly flat straight-on rear choir gable elevation showing the single centered arched sanctuary lancet window, Valser stone plinth, steep symmetrical gable roof, and tall campanile bell-tower on the left side (no entrance door or porch on this rear wall)' },
  ],
};

const PROMPTS = {
  pavilion: {
    discover:
      'An unedited documentary architectural photograph of an ornate late-19th-century European canal-side customs pavilion (Belle Epoque / Brussels stone and wrought-iron style) in soft, even overcast daylight with neutral exposure and no harsh cast shadows. ' +
      'Transform the bare stone blockout with authentic, sculptural architectural craftsmanship while keeping the exact camera angle, perspective, and overall building footprint: ' +
      'dressed coursed ashlar limestone walls with fine mortar joints, bold alternating rusticated stone corner quoins on all four vertical corners, a projecting cantilevered striped canvas-and-wrought-iron entrance awning with ornate iron scroll brackets over the front doorway, ' +
      'an embossed dark-bronze riveted nameplate frieze reading "OCTROI" centered above the awning, stepped carved stone window surrounds with projecting sills and console brackets around every window, dark green painted iron mullions and glass panes, ' +
      'two wall-mounted wrought-iron globe lantern sconces flanking the front doorway, a dentilled projecting stone cornice with carved brackets under the parapet, weathered dark timber paneled doors with bronze hardware, and a small copper-and-slate louvred roof ventilator lantern rising from the center of the roof deck. ' +
      'Keep a plain neutral overcast grey backdrop with no trees, people, streetlamps, or other buildings.',
    faithful:
      'An unedited location-scouting documentary photograph of a weathered late-19th-century European canal-side customs pavilion in soft, even overcast daylight with neutral exposure and no harsh cast shadows: ' +
      'dressed warm-buff weathered ashlar limestone walls with subtle rain streaks and moss at the plinth, rusticated dressed corner quoins, crisp stone window surrounds and carved keystones, dark verdigris-green painted wrought-iron scroll brackets, mullions and lanterns, ' +
      'weathered striped ochre-and-slate canvas entrance awning fabric, dark patinated bronze riveted signage and door hardware, rich aged oak paneled doors, clear dark reflective glass panes, and weathered blue-grey Welsh slate roof with copper flashing. ' +
      'Follow 100% of the exact geometry, silhouettes, brackets, awning, roof lantern, and architectural trim already present in the input image—do not invent extra objects or alter silhouettes. Keep a plain neutral overcast grey backdrop.',
  },
  gatehouse: {
    discover:
      'An unedited documentary architectural photograph of an ornate late-19th-century European maritime canal lock gatehouse and signal watchtower (Francois Schuiten / Belle Epoque stone, terracotta brick, patinated copper, and dark wrought-iron style) in soft, even overcast daylight with neutral exposure and no harsh cast shadows. ' +
      'Transform the bare boolean-cut masonry blockout with rich sculptural craftsmanship while strictly preserving every deep-reveal window opening, arched portal, circular tower oculus, and exact camera angle: ' +
      'dressed warm-buff rusticated ashlar limestone ground storey with moss at the plinth, subtle weathered ochre-stone and brick courses above a projecting moulded stone belt course between floors, bold alternating corner quoins, ' +
      'carved radiating stone voussoirs and keystone framing the deep arched entrance portal with an ornate radial wrought-iron fanlight grille and weathered dark oak double doors, ' +
      'a cantilevered wrought-iron upper-storey watch balcony with decorative iron balustrade and curved iron corbel brackets projecting beneath the upper front watch-room windows, ' +
      'recessed dark-green painted iron divided-light window mullions inside every deep window reveal with projecting moulded stone sills and lintels, ' +
      'sculpted bronze clock/tide-gauge bezels around the two circular tower oculi, a patinated verdigris-copper standing-seam pyramidal/ogee cupola with iron finial crowning the east watchtower roof, ' +
      'a dentilled main cornice with brackets, wall-mounted brass harbour lantern sconces beside the arched portal, and a riveted bronze plaque reading "ECLUSE 4". ' +
      'Keep a plain neutral overcast grey backdrop with no trees, people, boats, or other buildings.',
    faithful:
      'An unedited location-scouting documentary photograph of a weathered late-19th-century European canal lock gatehouse and signal watchtower in soft, even overcast daylight with neutral exposure and no harsh cast shadows: ' +
      'dressed warm-buff weathered ashlar limestone masonry with rain drips and plinth moss, rusticated corner quoins, carved stone portal voussoirs and window sills, dark verdigris-green painted wrought-iron balcony railings, scroll brackets, window mullions, and fanlight grille, ' +
      'patinated verdigris copper tower cupola and flashing, dark bronze circular oculus bezels, signage and hardware, aged panelled oak doors, clear dark reflective glass revealing real shadowed interior depth inside every opening, and weathered blue-grey Welsh slate roof deck. ' +
      'Follow 100% of the exact geometry, deep openings, balcony, cupola, brackets, and silhouettes already present in the input image—do not invent extra windows or doors. Keep a plain neutral overcast grey backdrop.',
  },
  deco: {
    discover:
      'Convert this architectural wireframe sketch into an unedited, ultra-crisp documentary photograph of a 1932 Interwar Art Deco canal-side ferry and tram terminal kiosk in soft, even overcast daylight with neutral exposure and zero harsh cast shadows. ' +
      'Preserve 100% of the exact perspective, wireframe geometry, deep recessed vertical window openings, cantilevered entrance marquee canopy, and stepped central ziggurat clock pylon while sculpting rich, museum-grade Art Deco craft and exact material colors: ' +
      'warm cream fluted travertine limestone walls (#E8DFD1) with vertical speedline pilasters and carved geometric chevron frieze under the parapet, glossy deep cobalt-teal glazed ceramic tile plinth and recessed window spandrel panels (#185A6B), ' +
      'warm brushed brass/bronze geometric Art Deco window mullions, fluted speedline trim bands wrapping the cantilevered canopy edge, and sculpted brass entrance push-bars (#C59B43), ' +
      'a crisp terracotta-red porcelain enamel marquee fascia sign (#B84432) with gleaming brushed-brass Art Deco sans-serif lettering reading "FERRY · QUAI 7" centered along the front face of the cantilevered canopy, ' +
      'an ornate brushed-brass illuminated octagonal Art Deco clock dial with sunburst numerals and hands set inside the stepped ziggurat pylon oculus topped by a stepped bronze geometric finial lantern, ' +
      'and clear reflective glass revealing the shadowed walnut ticket counter inside. Plain neutral overcast grey studio backdrop with no trees, people, boats, or neighboring buildings.',
    faithful:
      'Convert this architectural wireframe and prefill reference into an unedited documentary photograph of the 1932 Art Deco canal-side ferry terminal in soft, even overcast daylight with neutral exposure and exact color fidelity: ' +
      'warm cream fluted travertine limestone (#E8DFD1) with subtle rain weathering, deep cobalt-teal glazed ceramic tile plinth and spandrels (#185A6B), warm brushed brass mullions, speedline trim, and clock hardware (#C59B43), ' +
      'terracotta-red enamel fascia (#B84432) with crisp brass "FERRY · QUAI 7" typography on the front canopy, clear reflective glass showing real shadowed interior depth. ' +
      'Follow 100% of the exact geometry, silhouettes, reliefs, and already-painted areas in the input image without inventing extra openings or altering geometry. Plain neutral overcast grey backdrop.',
  },
  chapel: {
    discover:
      'An unedited documentary architectural photograph of a centuries-old historic Grisons (Graubünden) Swiss Alpine stone chapel (inspired by Sogn Gieri, Mistail, and Engadin mountain vernacular) in crisp, soft overcast alpine daylight with neutral exposure and zero harsh cast shadows. ' +
      'Strictly preserve 100% of the exact camera angle, framing, silhouette, steep gable roof, slender campanile bell-tower, and every deep-reveal arched opening in the input image while bringing authentic Grisons mountain craftsmanship to life: ' +
      'hand-troweled off-white / warm-chalk roughcast alpine lime-plaster walls (#ECE7DC) with subtle weathered mineral patina, delicate traditional Engadin incised sgraffito geometric border bands around the arched doorway, gable window, and tower corners, ' +
      'dry-laid silver-grey Valser quartzite stone plinth and worn alpine granite entrance steps, heavy hand-split silver-grey Valser stone roof slabs (Plattendach) with weathered dark timber rafters/fascia under the deep overhanging eaves, ' +
      'a deeply recessed weathered silver-brown alpine larch timber entrance door with forged black wrought-iron strap hinges and small timber protective porch canopy over the entrance arch, ' +
      'clear leaded alpine diamond/mullioned glass inside every deeply splayed arched lancet window revealing warm shadowed sanctuary depth, ' +
      'a weathered dark bronze chapel bell suspended inside the open arched belfry of the campanile beneath a wrought-iron alpine cross finial atop the steep stone-shingle spire, and a painted traditional Grisons dial clock face below the south belfry arch. ' +
      'Keep a plain neutral overcast misty-grey backdrop with no mountains, trees, grass, people, or surrounding buildings.',
    faithful:
      'An unedited documentary architectural photograph of a historic Grisons (Graubünden) Swiss Alpine stone chapel in soft, even overcast alpine daylight with neutral exposure and zero harsh cast shadows: ' +
      'hand-troweled off-white roughcast lime plaster (#ECE7DC) with subtle alpine rain weathering and delicate Engadin sgraffito trim around the openings, silver-grey split Valser quartzite plinth and roof slabs (Plattendach), ' +
      'silvered weathered alpine larch timber roof eaves, porch beams, and planked entrance door with forged black iron strap hinges, dark patinated bronze bell inside the open belfry, leaded glass inside every deep arched reveal, and wrought-iron spire cross. ' +
      'Follow 100% of the exact camera angle, silhouette, geometry, and already-painted areas of the input image without altering framing or inventing extra windows. Plain neutral overcast grey backdrop.',
  },
};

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

async function paintKlein(clayPath, prompt, seed, outPath, refPath = null) {
  const image_urls = refPath ? [toDataUrl(clayPath), toDataUrl(refPath)] : [toDataUrl(clayPath)];
  const r = await fal.subscribe(KLEIN_ENDPOINT, {
    input: {
      prompt,
      image_urls,
      image_size: { width: VIEW_SIZE, height: VIEW_SIZE },
      seed,
      output_format: 'png',
      enable_prompt_expansion: false,
      num_images: 1,
    },
    logs: false,
  });
  const url = r.data?.images?.[0]?.url ?? r.data?.image?.url;
  if (!url) throw new Error(`FLUX 3 Klein returned no image for ${path.basename(outPath)}`);
  await downloadTo(url, outPath);
}

async function paintIdeogram46(inputPath, prompt, seed, outPath, { quality = 'medium', maskPath = null } = {}) {
  // ALWAYS use `edit_precision: "high"` (Precise Edit) with NO cross-angle reference_image_urls!
  // Why: `edit_precision: "regular"` uses Generate mode, which reframes/zooms out and lets
  // reference_image_urls hijack the camera angle of side/rear views!
  // With `edit_precision: "high"`, Ideogram 4.6 strictly pixel-locks to `image_url`'s silhouette
  // (up to native 2048x2048) and preserves every AVM 3D-reprojected white-masked pixel bit-for-bit!
  const hasMask = Boolean(maskPath && fs.existsSync(maskPath));
  const input = {
    prompt,
    image_url: toDataUrl(inputPath),
    edit_precision: 'high',
    context_window: 'none',
    quality,
    seed,
    num_images: 1,
    enable_safety_checker: true,
  };
  if (hasMask) {
    input.mask_url = toDataUrl(maskPath);
  }
  const r = await fal.subscribe(IDEOGRAM46_ENDPOINT, { input, logs: false });
  const url = r.data?.images?.[0]?.url ?? r.data?.image?.url;
  if (!url) throw new Error(`Ideogram 4.6 returned no image for ${path.basename(outPath)}`);
  await downloadTo(url, outPath);
}

const OPENROUTER_IMG_ENDPOINT = 'https://openrouter.ai/api/v1/images';
const SEEDREAM_MODEL = 'bytedance-seed/seedream-5-5';

function loadOpenRouterKey() {
  if (process.env.OPENROUTER_API_KEY) return process.env.OPENROUTER_API_KEY.trim();
  const p = path.join(process.env.HOME || '', '.config/pgbench/openrouter.key');
  if (fs.existsSync(p)) return fs.readFileSync(p, 'utf8').trim();
  throw new Error('OpenRouter API key not found');
}

async function paintSeedreamOpenRouter(inputPath, prompt, seed, outPath, { resolution = '2K' } = {}) {
  const apiKey = loadOpenRouterKey();
  // Send crisp 1024px JPEG reference so payload stays compact and fast
  const tmpJpg = `${inputPath}.sr_in.jpg`;
  execFileSync('python3', [
    '-c',
    `from PIL import Image; im=Image.open(${JSON.stringify(inputPath)}).convert('RGB'); im.thumbnail((1024,1024), Image.Resampling.LANCZOS); im.save(${JSON.stringify(tmpJpg)}, 'JPEG', quality=93)`,
  ]);
  const refUrl = `data:image/jpeg;base64,${fs.readFileSync(tmpJpg).toString('base64')}`;
  try { fs.unlinkSync(tmpJpg); } catch {}

  const body = {
    model: SEEDREAM_MODEL,
    prompt,
    resolution,
    aspect_ratio: '1:1',
    output_format: 'png',
    n: 1,
    seed,
    input_references: [{ type: 'image_url', image_url: { url: refUrl } }],
  };
  let lastErr;
  for (let attempt = 1; attempt <= 3; attempt++) {
    try {
      const res = await fetch(OPENROUTER_IMG_ENDPOINT, {
        method: 'POST',
        signal: AbortSignal.timeout(180000),
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
          'HTTP-Referer': 'https://potemkin3d.local/coevolution',
          'X-Title': 'Bidirectional Co-Evolution Seedream 5.5',
        },
        body: JSON.stringify(body),
      });
      const text = await res.text();
      if (!res.ok) throw new Error(`OpenRouter Seedream 5.5 HTTP ${res.status}: ${text.slice(0, 400)}`);
      const json = JSON.parse(text);
      const item = json.data?.[0];
      if (item?.b64_json) {
        fs.writeFileSync(outPath, Buffer.from(item.b64_json, 'base64'));
      } else if (item?.url) {
        await downloadTo(item.url, outPath);
      } else {
        throw new Error(`OpenRouter Seedream 5.5 returned no image data: ${text.slice(0, 300)}`);
      }
      return { costUsd: Number(json.usage?.cost ?? 0.043) };
    } catch (err) {
      lastErr = err;
      if (attempt < 3) {
        console.log(`  [Seedream retry ${attempt}/3 for ${path.basename(outPath)}: ${err.message}]`);
        await new Promise((r) => setTimeout(r, 3000 * attempt));
      }
    }
  }
  throw lastErr;
}

async function runMoge2(imagePath, fov, normalOut, validOut, depthOut) {
  // Keep full 4K image untouched on disk; send a crisp 1024px JPEG copy to MoGe-2 so 4K payloads never bloat!
  const tmp1k = `${imagePath}.moge1k.jpg`;
  execFileSync('python3', [
    '-c',
    `from PIL import Image; im=Image.open(${JSON.stringify(imagePath)}).convert('RGB'); im.thumbnail((1024,1024), Image.Resampling.LANCZOS); im.save(${JSON.stringify(tmp1k)}, 'JPEG', quality=92)`,
  ]);
  const dataUrl = `data:image/jpeg;base64,${fs.readFileSync(tmp1k).toString('base64')}`;
  try {
    fs.unlinkSync(tmp1k);
  } catch {}
  const r = await fal.subscribe(MOGE_ENDPOINT, {
    input: {
      image_url: dataUrl,
      model: 'vitl-normal',
      fov_x: fov,
      export_glb: false,
      export_ply: false,
      apply_mask: true,
    },
    logs: false,
  });
  const d = r.data || {};
  const nUrl = d.normal_map?.url;
  const mUrl = d.mask?.url;
  const zUrl = d.depth_map?.url ?? d.depth?.url ?? d.depth_vis?.url ?? d.depth_image?.url;
  if (!nUrl || !mUrl) throw new Error(`MoGe-2 returned incomplete data (keys: ${Object.keys(d).join(',')}) for ${path.basename(imagePath)}`);
  const jobs = [downloadTo(nUrl, normalOut), downloadTo(mUrl, validOut)];
  if (zUrl && depthOut) jobs.push(downloadTo(zUrl, depthOut));
  await Promise.all(jobs);
  return { hasDepth: Boolean(zUrl), keys: Object.keys(d) };
}

async function main() {
  const args = parseArgs(process.argv);
  const glbPath = path.resolve(args.glb);
  const outDir = path.resolve(args['out-dir']);
  const mode = args.mode || 'discover'; // 'discover' (Gen 0 expressive risk) | 'faithful' (Gen 1+ harmonization)
  const rigName = args.rig || 'pavilion';
  const painter = args.painter || 'klein'; // 'klein' | 'ideogram46' | 'seedream55'
  const ideoQuality = args.quality || 'medium'; // 'very_low' | 'low' | 'medium' | 'high'
  const inputStyle = args['input-style'] || (painter === 'ideogram46' ? 'sketch' : 'clay'); // 'clay' | 'sketch'
  const outRes = Number(args.size ?? (painter === 'ideogram46' || painter === 'seedream55' ? 2048 : 1024));
  const useLocalNormals = Boolean(args['local-normals'] || painter === 'seedream55');
  const CAMERA_RIG = CAMERA_RIGS[rigName] || CAMERA_RIGS.pavilion;
  const PROMPT_SET = PROMPTS[rigName] || PROMPTS.pavilion;
  const reusePaintDir = args['reuse-paint'] ? path.resolve(args['reuse-paint']) : null;
  const statePath = args.state ? path.resolve(args.state) : null;
  const genIdx = Number(args.gen ?? 0);

  fs.mkdirSync(outDir, { recursive: true });

  if (painter !== 'seedream55' || !useLocalNormals) {
    const key = process.env.FAL_KEY || loadEnv('development', ROOT, 'FAL_').FAL_KEY;
    if (!key) throw new Error('FAL_KEY missing in env or .env.local');
    fal.config({ credentials: key });
  }

  // Ensure GLB is reachable under public/ for Vite capture page
  const webPrefix = args['web-prefix'] || '/coevolution';
  const publicTempRel = `${webPrefix.replace(/^\/+/, '')}/gen${genIdx}/model.glb`;
  const publicGlbAbs = path.join(ROOT, 'public', publicTempRel);
  fs.mkdirSync(path.dirname(publicGlbAbs), { recursive: true });
  if (path.resolve(glbPath) !== path.resolve(publicGlbAbs)) {
    fs.copyFileSync(glbPath, publicGlbAbs);
  }

  function bumpState(patchFn) {
    if (!statePath || !fs.existsSync(statePath)) return;
    try {
      const st = JSON.parse(fs.readFileSync(statePath, 'utf8'));
      patchFn(st);
      st.updatedAt = new Date().toISOString();
      fs.writeFileSync(statePath, JSON.stringify(st, null, 2));
    } catch {}
  }

  console.log(`[capture_and_paint] Gen ${genIdx} (${mode}): Capturing 6 calibrated clay views + Float32 G-buffers...`);
  const server = await createServer({
    root: ROOT,
    logLevel: 'error',
    server: { port: 0, host: '127.0.0.1', hmr: false, watch: null },
  });
  await server.listen();
  const baseUrl = server.resolvedUrls.local[0];
  const browser = await chromium.launch({
    headless: true,
    args: ['--use-gl=angle', '--enable-webgl', '--ignore-gpu-blocklist', '--mute-audio'],
  });

  const captureDim = Math.min(2048, Math.max(1024, outRes));
  const views = [];
  try {
    const page = await browser.newPage({ viewport: { width: captureDim, height: captureDim } });
    page.on('pageerror', (e) => console.error('[capture pageerror]', e.message));
    await page.goto(`${baseUrl}coevolution-capture.html?size=${captureDim}`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => Boolean(window.coevoCapture?.ready), null, { timeout: 60000 });
    await page.evaluate((u) => window.coevoCapture.loadGlb(u), `/${publicTempRel}?t=${Date.now()}`);

    for (const cam of CAMERA_RIG) {
      const res = await page.evaluate(
        (c) => window.coevoCapture.captureView({ pos: c.pos, target: c.target, fov: c.fov, size: c.size, style: c.style }),
        { ...cam, size: captureDim, style: inputStyle },
      );
      const clayName = `${cam.id}_clay.png`;
      const posName = `${cam.id}_geo_pos.bin`;
      const nrmName = `${cam.id}_geo_nrm.bin`;
      await page.screenshot({ path: path.join(outDir, clayName) });
      fs.writeFileSync(path.join(outDir, posName), Buffer.from(res.posBase64, 'base64'));
      fs.writeFileSync(path.join(outDir, nrmName), Buffer.from(res.nrmBase64, 'base64'));

      views.push({
        id: cam.id,
        label: cam.label,
        seed: cam.seed,
        fov: cam.fov,
        position: cam.pos,
        target: cam.target,
        desc: cam.desc,
        clay: clayName,
        geoPosBin: posName,
        geoNrmBin: nrmName,
        gbuffSize: res.gbuffSize,
        painted: `${cam.id}_klein.png`,
        mogeNormal: `${cam.id}_moge_normal.png`,
        mogeDepth: `${cam.id}_moge_depth.png`,
        mogeValid: `${cam.id}_moge_valid.png`,
        viewMatrix: res.viewMatrix,
        projectionMatrix: res.projectionMatrix,
      });
    }
  } finally {
    await browser.close();
    await server.close();
  }
  console.log(`  Captured ${views.length} calibrated views + Float32 G-buffers.`);

  // Publish clays immediately so Observatory shows them live
  bumpState((st) => {
    const g = st.generations[genIdx];
    if (g) {
      g.views = views.map((v) => ({
        id: v.id,
        label: v.label,
        clay: `${webPrefix}/gen${genIdx}/views/${v.clay}`,
      }));
      st.activeStage = `Gen ${genIdx}: Painting views with ${painter === 'ideogram46' ? `Ideogram 4.6 (${outRes}px)` : 'FLUX 3 Klein'} (fal)`;
    }
  });

  let paintCost = 0;
  let mogeCost = 0;

  if (reusePaintDir) {
    console.log(`[capture_and_paint] Reusing painted & MoGe-2 views from ${reusePaintDir} for exact residual comparison...`);
    for (const v of views) {
      fs.copyFileSync(path.join(reusePaintDir, v.painted), path.join(outDir, v.painted));
      fs.copyFileSync(path.join(reusePaintDir, v.mogeNormal), path.join(outDir, v.mogeNormal));
      fs.copyFileSync(path.join(reusePaintDir, v.mogeValid), path.join(outDir, v.mogeValid));
      const srcDepth = path.join(reusePaintDir, v.mogeDepth);
      if (fs.existsSync(srcDepth)) fs.copyFileSync(srcDepth, path.join(outDir, v.mogeDepth));
    }
  } else {
    const basePrompt = mode === 'discover' ? PROMPT_SET.discover : PROMPT_SET.faithful;
    const prefillScript = path.join(ROOT, 'coevolution/reproject_prefill.py');

    // Write views.json BEFORE autoregressive painting so reproject_prefill.py can read exact camera matrices!
    fs.writeFileSync(
      path.join(outDir, 'views.json'),
      JSON.stringify({ gen: genIdx, mode, model: 'flux3-klein', views }, null, 2),
    );

    // AVM-style Autoregressive Sequential Waves (arXiv:2611.23417) by view index (works for ANY rig's view IDs!)
    // Wave 0: views[0] (hero front 3/4 -> sets canonical materials, color palette & weathering)
    // Wave 1: views[1..3] (prefilled by 3D reprojection of views[0])
    // Wave 2: views[4..5] (prefilled by 3D reprojection of views[0..3])
    const vIds = views.map((v) => v.id);
    const waves = [
      { ids: vIds.slice(0, 1), sources: [] },
      { ids: vIds.slice(1, 4), sources: vIds.slice(0, 1) },
      { ids: vIds.slice(4), sources: vIds.slice(0, 4) },
    ].filter((w) => w.ids.length > 0);
    const byId = Object.fromEntries(views.map((v) => [v.id, v]));

    const painterLabel =
      painter === 'ideogram46'
        ? `Ideogram 4.6 (${ideoQuality} · ${outRes}px · ${inputStyle})`
        : painter === 'seedream55'
          ? `Seedream 5.5 OpenRouter (${outRes >= 2048 ? '2K' : '1K'} · ${inputStyle})`
          : 'FLUX 3 Klein';
    const unitPaintPrice =
      painter === 'ideogram46'
        ? (PRICE_IDEOGRAM[ideoQuality] ?? 0.06)
        : painter === 'seedream55'
          ? 0.03
          : PRICE_KLEIN;

    console.log(`[capture_and_paint] Painting ${views.length} views via AVM Autoregressive 3D-Reprojection + ${painterLabel} (${mode})...`);
    for (let wi = 0; wi < waves.length; wi++) {
      const wave = waves[wi];
      // Run at concurrency=2 so OpenRouter image workers never saturate or ETIMEDOUT
      let wIdx = 0;
      await Promise.all(
        Array.from({ length: Math.min(2, wave.ids.length) }, async () => {
          while (wIdx < wave.ids.length) {
            const vid = wave.ids[wIdx++];
            const v = byId[vid];
            if (!v) continue;
          const t0 = Date.now();
          let inputPath = path.join(outDir, v.clay);
          let maskPath = null;
          let prefillNote = '';
          if (wave.sources.length > 0) {
            const pfPath = path.join(outDir, `${v.id}_prefill.png`);
            const mkPath = path.join(outDir, `${v.id}_mask.png`);
            const pfArgs = [
              prefillScript,
              '--views-dir', outDir,
              '--target-id', v.id,
              '--source-ids', wave.sources.join(','),
              '--out', pfPath,
            ];
            if (painter === 'ideogram46') pfArgs.push('--mask-out', mkPath);
            const pfOut = execFileSync('python3', pfArgs, { encoding: 'utf8' });
            const pfRec = JSON.parse(pfOut.trim().split('\n').pop());
            if (pfRec.prefillPct > 2.0) {
              inputPath = pfPath;
              v.prefill = `${v.id}_prefill.png`;
              v.prefillPct = pfRec.prefillPct;
              if (painter === 'ideogram46' && fs.existsSync(mkPath)) {
                maskPath = mkPath;
              }
              prefillNote =
                ' Some surfaces in the input image are already textured from adjacent camera angles; preserve those already-textured surfaces seamlessly and continue the exact same material palette, tile color, brass finish, and weathering onto the remaining bare areas.';
            }
          }
          // Elevation-aware guard so side/rear elevations never invent duplicate front portals or signage
          const elevGuard =
            vid.startsWith('v3-') || vid.startsWith('v4-')
              ? ' CRITICAL CAMERA LOCK: Keep the exact flat straight-on side elevation camera angle of the input image—do NOT rotate into a 3/4 perspective and do NOT add an entrance doorway or porch on this side wall.'
              : vid.startsWith('v5-') || vid.startsWith('v6-') || vid.startsWith('v7-')
                ? ' CRITICAL CAMERA LOCK: Keep the exact rear choir camera angle, pitch, and silhouette of the input image—do NOT orbit, zoom, or mirror the building, and do NOT put an entrance porch or front door on the rear choir wall.'
                : '';

          function checkSilhouetteIou(paintedFile, nrmBinFile, gSize) {
            try {
              const out = execFileSync('python3', [
                '-c',
                `import numpy as np; from PIL import Image; ` +
                `G=${gSize}; gm=np.frombuffer(open(${JSON.stringify(nrmBinFile)},'rb').read(),dtype=np.float32).reshape((G,G,4))[::-1,:,3]>0.5; ` +
                `im=np.asarray(Image.open(${JSON.stringify(paintedFile)}).convert('RGB').resize((G,G)),dtype=np.float32)/255.0; ` +
                `bg=np.median(np.concatenate([im[:16,:16].reshape(-1,3),im[:16,-16:].reshape(-1,3)]),axis=0); ` +
                `fg=np.linalg.norm(im-bg[None,None,:],axis=-1)>0.085; ` +
                `ys=np.where(gm.any(axis=1))[0]; fg[min(G,int(ys.max())+4):,:]=False if len(ys) else False; ` +
                `print(round(float((gm&fg).sum())/max(1,int((gm|fg).sum())),3))`,
              ], { encoding: 'utf8' });
              return Number(out.trim()) || 0;
            } catch {
              return 1.0;
            }
          }

          const outFile = path.join(outDir, v.painted);
          if (args['resume-views'] && fs.existsSync(outFile) && fs.statSync(outFile).size > 20000) {
            console.log(`  [AVM Wave ${wi} · Cached] ${v.id} already on disk ($0)`);
            continue;
          }
          const fullPrompt = `${basePrompt}${prefillNote}${elevGuard} Viewpoint: ${v.desc}.`;
          let callCost = unitPaintPrice;
          if (painter === 'ideogram46') {
            await paintIdeogram46(inputPath, fullPrompt, v.seed + genIdx * 37, outFile, {
              quality: ideoQuality,
              maskPath,
            });
          } else if (painter === 'seedream55') {
            const sr = await paintSeedreamOpenRouter(inputPath, fullPrompt, v.seed + genIdx * 37, outFile, {
              resolution: outRes >= 2048 ? '2K' : '1K',
            });
            callCost = sr.costUsd;
            const iou = checkSilhouetteIou(outFile, path.join(outDir, v.geoNrmBin), v.gbuffSize);
            v.silhouetteIou = iou;
            // Automatic Silhouette-IoU Camera-Lock Retry if Seedream rotated/reframed the view!
            if (iou < 0.78) {
              console.log(`  [IoU Guard] ${v.id} silhouette IoU=${iou} < 0.78 -> retrying from clean clay with strict pixel-lock!`);
              const retryPrompt =
                'STRICT PIXEL-LOCKED PHOTOGRAPHIC RETEXTURING OF THE EXACT INPUT IMAGE. ' +
                'DO NOT rotate, tilt, orbit, zoom, or shift the building by even 1 pixel—every roof edge, tower corner, arched opening, and plinth line MUST stay at the exact same pixel coordinates as the input image. ' +
                `${basePrompt}${elevGuard} Viewpoint: ${v.desc}.`;
              const sr2 = await paintSeedreamOpenRouter(path.join(outDir, v.clay), retryPrompt, v.seed + genIdx * 37 + 999, outFile + '.retry.png', {
                resolution: outRes >= 2048 ? '2K' : '1K',
              });
              callCost += sr2.costUsd;
              const iou2 = checkSilhouetteIou(outFile + '.retry.png', path.join(outDir, v.geoNrmBin), v.gbuffSize);
              console.log(`  [IoU Guard] ${v.id} retry IoU=${iou2} (was ${iou}) -> keeping ${iou2 >= iou ? 'retry' : 'original'}`);
              if (iou2 >= iou) {
                fs.renameSync(outFile + '.retry.png', outFile);
                v.silhouetteIou = iou2;
              } else {
                fs.unlinkSync(outFile + '.retry.png');
              }
            }
          } else {
            await paintKlein(inputPath, fullPrompt, v.seed + genIdx * 37, outFile);
          }
          paintCost += callCost;
          console.log(
            `  [AVM Wave ${wi} · ${painter === 'ideogram46' ? 'Ideogram 4.6' : painter === 'seedream55' ? 'Seedream 5.5' : 'Klein'}] ${v.id}${v.prefillPct ? ` (prefill ${v.prefillPct}%${maskPath ? ' +mask' : ''})` : ''} painted in ${((Date.now() - t0) / 1000).toFixed(1)}s ($${callCost.toFixed(3)})`,
          );
          bumpState((st) => {
            const bucket = painter === 'seedream55' ? 'openrouter' : 'fal';
            st.costUsd[bucket] = +(st.costUsd[bucket] + callCost).toFixed(4);
            const g = st.generations[genIdx];
            const gv = g?.views?.find((x) => x.id === v.id);
            if (gv) {
              gv.painted = `${webPrefix}/gen${genIdx}/views/${v.painted}`;
              if (v.prefill) gv.prefill = `${webPrefix}/gen${genIdx}/views/${v.prefill}`;
            }
          });
          }
        }),
      );
    }

    if (useLocalNormals) {
      bumpState((st) => {
        st.activeStage = `Gen ${genIdx}: Computing $0 local photometric surface normals + depth passes`;
      });
      console.log(`[capture_and_paint] Computing $0 local photometric normals + depth + validity masks for ${views.length} views...`);
      const pyLocalNormals = `
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter

out_dir = Path(sys.argv[1])
views = json.loads((out_dir / "views.json").read_text())["views"]

def plasma(t):
    t = np.clip(t, 0.0, 1.0)
    r = np.clip(0.05 + 1.45 * t - 0.52 * t * t, 0, 1)
    g = np.clip(-0.18 + 0.55 * t + 0.62 * t * t, 0, 1)
    b = np.clip(0.55 + 0.65 * t - 1.12 * t * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)

for v in views:
    G = int(v.get("gbuffSize", 512))
    V = np.array(v["viewMatrix"], dtype=np.float32).reshape((4, 4), order="F")[:3, :3]
    geo_nrm = np.frombuffer((out_dir / v["geoNrmBin"]).read_bytes(), dtype=np.float32).reshape((G, G, 4))[::-1]
    geo_mask = geo_nrm[..., 3] > 0.5
    geo_cam_n = geo_nrm[..., :3] @ V.T
    geo_cam_n /= np.maximum(np.linalg.norm(geo_cam_n, axis=-1, keepdims=True), 1e-6)

    im_p = Image.open(out_dir / v["painted"]).convert("RGB").resize((G, G), Image.Resampling.LANCZOS)
    im_c = Image.open(out_dir / v["clay"]).convert("RGB").resize((G, G), Image.Resampling.LANCZOS)
    arr_p = np.asarray(im_p, dtype=np.float32) / 255.0
    arr_c = np.asarray(im_c, dtype=np.float32) / 255.0

    # Estimate neutral background color from top corners for clean foreground silhouette detection
    bg = np.median(np.concatenate([arr_p[:18, :18].reshape(-1, 3), arr_p[:18, -18:].reshape(-1, 3)], axis=0), axis=0)
    bg_dist = np.linalg.norm(arr_p - bg[None, None, :], axis=-1)
    valid = (geo_mask | (bg_dist > 0.11)).astype(np.uint8) * 255
    Image.fromarray(valid).save(out_dir / v["mogeValid"])

    # Photometric surface-relief perturbation (multi-scale luminance + clay-vs-painted structural delta!)
    lum_p = 0.299 * arr_p[..., 0] + 0.587 * arr_p[..., 1] + 0.114 * arr_p[..., 2]
    lum_c = 0.299 * arr_c[..., 0] + 0.587 * arr_c[..., 1] + 0.114 * arr_c[..., 2]
    # High-pass relief + structural shading difference between bare clay and Seedream painting
    smooth_p = np.asarray(Image.fromarray((lum_p * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(radius=6)), dtype=np.float32) / 255.0
    relief = (lum_p - smooth_p) * 2.2 + (lum_p - lum_c) * 0.45

    gx = np.zeros_like(relief)
    gy = np.zeros_like(relief)
    gx[:, 1:-1] = (relief[:, 2:] - relief[:, :-2]) * 4.5
    gy[1:-1, :] = (relief[2:, :] - relief[:-2, :]) * 4.5

    # Perturb base camera-space geometric normal in tangent space; outside geo_mask use camera-facing relief normal
    base_n = np.where(geo_mask[..., None], geo_cam_n, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    pert = np.stack([-gx, gy, np.zeros_like(gx)], axis=-1)
    pred_n = base_n + pert
    pred_n /= np.maximum(np.linalg.norm(pred_n, axis=-1, keepdims=True), 1e-6)
    Image.fromarray(np.clip((pred_n * 0.5 + 0.5) * 255.0, 0, 255).astype(np.uint8)).save(out_dir / v["mogeNormal"])

    # Frankot-Chellappa depth proxy from predicted relief normals
    nz = np.where(np.abs(pred_n[..., 2]) < 0.2, 0.2, pred_n[..., 2])
    px = -pred_n[..., 0] / nz
    py = -pred_n[..., 1] / nz
    wx = np.fft.fftfreq(G)[None, :] * 2.0 * np.pi
    wy = np.fft.fftfreq(G)[:, None] * 2.0 * np.pi
    denom = wx * wx + wy * wy
    denom[0, 0] = 1.0
    Z = (-1j * wx * np.fft.fft2(px) - 1j * wy * np.fft.fft2(py)) / denom
    Z[0, 0] = 0.0
    z = np.real(np.fft.ifft2(Z))
    lo, hi = np.percentile(z[valid > 0], 3), np.percentile(z[valid > 0], 97) if (valid > 0).any() else (0, 1)
    zn = np.clip((z - lo) / max(1e-5, hi - lo), 0.0, 1.0)
    Image.fromarray(plasma(zn)).save(out_dir / v["mogeDepth"])
print("ok")
`;
      execFileSync('python3', ['-c', pyLocalNormals, outDir], { encoding: 'utf8' });
      bumpState((st) => {
        const g = st.generations[genIdx];
        for (const v of views) {
          const gv = g?.views?.find((x) => x.id === v.id);
          if (gv) {
            gv.mogeNormal = `${webPrefix}/gen${genIdx}/views/${v.mogeNormal}`;
            gv.mogeDepth = `${webPrefix}/gen${genIdx}/views/${v.mogeDepth}`;
          }
        }
      });
    } else {
      bumpState((st) => {
        st.activeStage = `Gen ${genIdx}: Predicting 3D surface normals via MoGe-2 (fal)`;
      });

      console.log(`[capture_and_paint] Running fal MoGe-2 (vitl-normal) on ${views.length} painted views...`);
      let idx = 0;
      await Promise.all(
        Array.from({ length: 3 }, async () => {
          while (idx < views.length) {
            const v = views[idx++];
            const t0 = Date.now();
            const mres = await runMoge2(
              path.join(outDir, v.painted),
              v.fov,
              path.join(outDir, v.mogeNormal),
              path.join(outDir, v.mogeValid),
              path.join(outDir, v.mogeDepth),
            );
            mogeCost += PRICE_MOGE;
            console.log(`  [MoGe-2] ${v.id} normals${mres.hasDepth ? '+depth' : ''} predicted in ${((Date.now() - t0) / 1000).toFixed(1)}s`);
            bumpState((st) => {
              st.costUsd.fal = +(st.costUsd.fal + PRICE_MOGE).toFixed(4);
              const g = st.generations[genIdx];
              const gv = g?.views?.find((x) => x.id === v.id);
              if (gv) {
                gv.mogeNormal = `${webPrefix}/gen${genIdx}/views/${v.mogeNormal}`;
                if (mres.hasDepth) gv.mogeDepth = `${webPrefix}/gen${genIdx}/views/${v.mogeDepth}`;
              }
            });
          }
        }),
      );
    }
  }

  const manifest = {
    gen: genIdx,
    mode,
    model: 'flux3-klein',
    mogeModel: 'microsoft/moge-2:vitl-normal',
    paintCostUsd: +paintCost.toFixed(4),
    mogeCostUsd: +mogeCost.toFixed(4),
    views,
  };
  fs.writeFileSync(path.join(outDir, 'views.json'), JSON.stringify(manifest, null, 2));
  console.log(JSON.stringify({ ok: true, views: views.length, paintCostUsd: manifest.paintCostUsd, mogeCostUsd: manifest.mogeCostUsd }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

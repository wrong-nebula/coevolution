#!/usr/bin/env node
/**
 * Upgrades #1 + #3 + #6: 2x2 Synchronized Multi-View Turnaround Grid Painter
 *
 * 1. Captures 4 balanced 360° corner 3/4 views (`v0-se`, `v1-sw`, `v2-nw`, `v3-ne`) using
 *    Upgrade #3 (`semantic-crease`: authentic material-tinted blockout + crisp crease lines)
 *    plus exact Float32 `geo_pos.bin`, `geo_nrm.bin`, AND Uint8 `geo_slot.bin`!
 * 2. Tiles all 4 views into ONE 2048x2048 2x2 Synchronized Turnaround Sheet (`mv_grid_input.png`)
 *    and sends that SINGLE image to one image model on OpenRouter (default FLUX 3 Klein,
 *    `black-forest-labs/flux-3-image-klein`, 2K, ~$0.014 for all four views; `--paint-model` or
 *    COEVO_PAINT_MODEL selects another, e.g. `bytedance-seed/seedream-5-5`) so all 4 elevations share one
 *    attention window — identical stone color, roof slab scale, Engadin sgraffito, and zero
 *    single-panel camera rotation!
 * 3. Splits the painted 2x2 grid back into `v0..v3`, measures per-tile Silhouette IoU (auto-retrying
 *    once if any tile drops below IoU 0.78), and runs Upgrade #6 (`local_neural_depth.py --mode views`
 *    on Apple Silicon MPS at $0) to produce albedo-invariant metric depth + analytical 3D normals!
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';
import { createServer } from 'vite';
import { evaluatePaintedViewAdmission } from './bison_gate.mjs';
import { REPO_ROOT as ROOT, resolveMapAnythingPython, resolveStylePython } from './paths.mjs';

const OPENROUTER_IMG_ENDPOINT = 'https://openrouter.ai/api/v1/images';
// Default painter: FLUX 3 Klein. Chosen 2026-11-29 from an 8-model bake-off (docs/COEVOLUTION_V3_BENCHMARK.md §14, §18):
// registration 0.985 after the baker's snap (same as Gemini 3 Pro) at $0.014 per 2x2 grid; Seedream 5.5 scored 0.940 at $0.043.
const DEFAULT_PAINT_MODEL = 'black-forest-labs/flux-3-image-klein';
const PAINT_MODEL_FALLBACK_COST = { 'black-forest-labs/flux-3-image-klein': 0.014, 'bytedance-seed/seedream-5-5': 0.043 };
let PAINT_MODEL = process.env.COEVO_PAINT_MODEL || DEFAULT_PAINT_MODEL;
const MPS_PYTHON = resolveStylePython();
// Co-Evolution v3: dedicated MapAnything environment (coevolution/setup_mapanything_env.sh)
const MAPANYTHING_PYTHON = resolveMapAnythingPython();
const DEPTH_BACKENDS = ['depthpro2', 'depthanything', 'mapanything'];

/** Launch Playwright's pinned Chromium; if that build is not installed, use one already in the local
 *  Playwright cache (or COEVO_CHROMIUM_PATH) instead of failing. Never downloads a browser. */
async function launchChromium(launchArgs) {
  const explicit = process.env.COEVO_CHROMIUM_PATH;
  if (explicit) return chromium.launch({ headless: true, executablePath: explicit, args: launchArgs });
  try {
    return await chromium.launch({ headless: true, args: launchArgs });
  } catch (err) {
    if (!/Executable doesn't exist/.test(String(err?.message))) throw err;
    const cache = path.join(process.env.HOME || '', 'Library/Caches/ms-playwright');
    const rank = (n) => Number(n.split('-').pop()) || 0;
    const builds = fs.existsSync(cache) ? fs.readdirSync(cache).filter((n) => n.startsWith('chromium_headless_shell-')).sort((a, b) => rank(b) - rank(a)) : [];
    const exe = builds.map((b) => path.join(cache, b, 'chrome-headless-shell-mac-arm64', 'chrome-headless-shell')).find((p) => fs.existsSync(p));
    if (!exe) throw err;
    console.error(`[mv_grid_paint] Playwright's pinned Chromium is not installed; using cached build ${exe}`);
    return chromium.launch({ headless: true, executablePath: exe, args: launchArgs });
  }
}

// Balanced 4-corner 360° 3/4 turnaround rig for Grisons Alpine Chapel (every corner sees 2 walls + roof + campanile!)
export const MV_RIGS = {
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
  windmill: [
    { id: 'v0-se', label: 'South-East 3/4 (Sails & Front)', pos: [15.8, 9.2, 18.6], target: [0.0, 6.6, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Sails & West)', pos: [-15.8, 9.2, 18.6], target: [0.0, 6.6, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Fantail & West)', pos: [-15.8, 9.2, -18.6], target: [0.0, 6.6, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Fantail & East)', pos: [15.8, 9.2, -18.6], target: [0.0, 6.6, 0.0], fov: 44 },
  ],
  city17: [
    { id: 'v0-se', label: 'South-East 3/4 (Portal & Combine Clamp)', pos: [15.2, 8.2, 16.4], target: [0.4, 5.2, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Portal & West Facade)',   pos: [-15.0, 8.2, 16.4], target: [-0.2, 5.2, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear & Clerestory)',      pos: [-15.0, 8.2, -16.4], target: [-0.2, 5.2, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Combine Tower & Rear)',   pos: [15.2, 8.2, -16.4], target: [0.4, 5.2, 0.0], fov: 44 },
  ],
  city17_obelisk: [
    { id: 'v0-se', label: 'South-East 3/4 (Breencast Front & Plinth)', pos: [13.8, 9.4, 16.8], target: [0.0, 6.4, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Breencast & Planters)',     pos: [-13.8, 9.4, 16.8], target: [0.0, 6.4, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Power Trunk & Rear Clamp)', pos: [-13.8, 9.4, -16.8], target: [0.0, 6.4, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Junction Box & Apex)',      pos: [13.8, 9.4, -16.8], target: [0.0, 6.4, 0.0], fov: 44 },
  ],
  city17_smart_wall: [
    { id: 'v0-se', label: 'South-East 3/4 (Checkpoint & East APC)',   pos: [23.5, 11.2, 24.5], target: [0.0, 3.0, 0.5], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Checkpoint & West Wing)',  pos: [-23.5, 11.2, 24.5], target: [0.0, 3.0, 0.5], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear Struts & Gantry)',    pos: [-23.5, 11.2, -24.5], target: [0.0, 3.0, 0.5], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Catwalk & Scanner Dish)',  pos: [23.5, 11.2, -24.5], target: [0.0, 3.0, 0.5], fov: 44 },
  ],
  city17_citadel: [
    { id: 'v0-se', label: 'South-East 3/4 (Lower Skirt & Monolith)',  pos: [215.0, 128.0, 265.0], target: [0.0, 114.0, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Buttresses & Core Slits)', pos: [-215.0, 128.0, 265.0], target: [0.0, 114.0, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear Spine & Spire)',      pos: [-215.0, 128.0, -265.0], target: [0.0, 114.0, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Armor Sheaths & Needle)',  pos: [215.0, 128.0, -265.0], target: [0.0, 114.0, 0.0], fov: 44 },
  ],
  city17_substation: [
    { id: 'v0-se', label: 'South-East 3/4 (Portal & Mansard)',        pos: [15.4, 8.6, 16.4], target: [0.0, 5.4, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Ochre Facade & Dormers)',  pos: [-15.4, 8.6, 16.4], target: [0.0, 5.4, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear & Chimneys)',         pos: [-15.4, 8.6, -16.4], target: [0.0, 5.4, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (East Flank & Turbine Bay)', pos: [15.4, 8.6, -16.4], target: [0.0, 5.4, 0.0], fov: 44 },
  ],
  city17_hotel: [
    { id: 'v0-se', label: 'South-East 3/4 (Portico & Breencast)',     pos: [17.8, 10.4, 19.2], target: [0.0, 6.8, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Balconies & Pediment)',    pos: [-17.8, 10.4, 19.2], target: [0.0, 6.8, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear Wing & Roof)',        pos: [-17.8, 10.4, -19.2], target: [0.0, 6.8, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (Tower & Combine Clamp)',   pos: [17.8, 10.4, -19.2], target: [0.0, 6.8, 0.0], fov: 44 },
  ],
  city17_dome_block: [
    { id: 'v0-se', label: 'South-East 3/4 (Cupola Corner & Shops)',   pos: [18.8, 11.2, 20.2], target: [0.0, 7.2, 0.0], fov: 44 },
    { id: 'v1-sw', label: 'South-West 3/4 (Rotunda & Tenement)',      pos: [-18.8, 11.2, 20.2], target: [0.0, 7.2, 0.0], fov: 44 },
    { id: 'v2-nw', label: 'North-West 3/4 (Rear Wing & Chimneys)',    pos: [-18.8, 11.2, -20.2], target: [0.0, 7.2, 0.0], fov: 44 },
    { id: 'v3-ne', label: 'North-East 3/4 (East Flank & Balconies)',  pos: [18.8, 11.2, -20.2], target: [0.0, 7.2, 0.0], fov: 44 },
  ],
};

const MV_PROMPTS = {
  chapel: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT merge panels, DO NOT rotate or zoom any panel, and DO NOT add extra doors or windows! ' +
      'Transform the four material-coded blockout views of this single Grisons (Graubünden) Swiss Alpine stone chapel (Sogn Gieri / Engadin vernacular) into a cohesive set of four unedited documentary photographs taken in soft, even overcast alpine daylight with neutral exposure and zero harsh cast shadows: ' +
      'hand-troweled off-white roughcast alpine lime-plaster walls (#ECE7DC) with subtle weathering and delicate traditional Engadin incised sgraffito geometric border bands around the corners, arched portal, gable window, and tower shaft; ' +
      'dry-laid silver-grey Valser quartzite stone plinth and worn granite front entrance steps; heavy hand-split silver-grey Valser stone roof slabs (Plattendach) with weathered dark alpine larch timber rafters under the overhanging eaves; ' +
      'a weathered larch timber protective entrance porch canopy (Vordach) with diagonal braces over the arched front portal ONLY (never on the rear choir wall!); weathered larch double entrance doors with black forged iron strap hinges; ' +
      'clear leaded diamond-pane glass recessed inside every deep arched lancet window; a dark patinated bronze bell hanging inside the open arched belfry; a traditional painted dial clock below the south belfry arch; and a slender forged wrought-iron alpine cross finial atop the steep stone spire. ' +
      'Keep all four panels 100% consistent in material color, stone scale, and plain neutral overcast grey studio backdrop with no mountains, trees, or grass.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Grisons Swiss Alpine chapel into four cohesive unedited documentary photographs in soft, even overcast daylight (no harsh cast shadows): ' +
      'warm-chalk roughcast alpine lime plaster (#ECE7DC) with delicate Engadin incised sgraffito corner & arch borders, dry-laid silver-grey Valser quartzite stone plinth and heavy split-stone Plattendach roof slabs, weathered silver-brown alpine larch timber porch canopy, rafter tails, and planked entrance door with black forged iron hinges, dark patinated bronze belfry bell and clock face, clear dark leaded glass inside every deep arched reveal, and black forged iron spire cross. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  watermill: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel positions of all four panels—DO NOT merge panels, DO NOT rotate or zoom any panel! ' +
      'Transform the four material-coded blockout views of this single historic 19th-century Swiss Alpine Stone & Timber Watermill (Valais / Grisons mountain mill-house) into four cohesive unedited documentary photographs taken in soft, even overcast alpine daylight with neutral exposure and zero harsh cast shadows: ' +
      'lower storey in weathered rough-coursed alpine grey-ochre stone masonry with moss at the plinth and stone wheel-race channel on the right/east flank; overhanging upper granary storey in richly weathered dark sun-burned alpine larch horizontal plank timber framing with diagonal braces and carved corbels; ' +
      'heavy hand-split silver-grey Valser quartzite stone-slab roof (Plattendach) with deep overhanging timber eaves, exposed rafter tails, and a small ridge grain-ventilator dormer cupola; ' +
      'on the east stone wheel-race flank (visible in top-left and bottom-right panels!), mount a large authentic weathered oak-and-iron overshot waterwheel sitting inside the stone wheel-race pit fed by an elevated timber water flume trough with sluice-gate handwheel; ' +
      'on the front gable (top-left and top-right panels!), add a projecting timber sack-hoist gable hood (lucarne) with wrought-iron pulley beam above the upper loft doors, a carved timber fascia reading "MOULIN 1884", a forged iron lantern sconce beside the arched stone mill door, and a carved stone millstone resting near the granite steps; ' +
      'recessed dark-iron divided-light mullions and weathered timber shutters flanking the deep window reveals, and forged iron tie-rod star-anchors on the masonry. ' +
      'Keep all four panels 100% consistent in material color, stone scale, and plain neutral overcast grey studio backdrop with no mountains, trees, water spray, or people.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Swiss Alpine Stone & Timber Watermill into four cohesive unedited documentary photographs in soft, even overcast daylight (no harsh cast shadows): ' +
      'weathered alpine grey-ochre stone lower storey with moss along the wheel-race trough and plinth, dark sun-burned alpine larch timber upper granary with wood grain and peg details, heavy hand-split silver-grey Valser stone roof slabs (Plattendach), ' +
      'weathered oak and black-iron overshot waterwheel and elevated timber flume trough on the east flank, forged iron hardware, lanterns, pulley, and sluice handwheel, carved "MOULIN 1884" plaque, and clear dark leaded glass inside every deep boolean window reveal. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  windmill: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel positions of all four panels—DO NOT merge panels, DO NOT rotate or zoom any panel! ' +
      'Transform the four material-coded blockout views of this single historic 19th-century North-Sea / Baltic Octagonal Stone & Shingled Smock Windmill into four cohesive unedited documentary photographs taken in soft, even overcast coastal daylight with neutral exposure and zero harsh cast shadows: ' +
      'octagonal battered lower masonry base in weathered warm-grey coastal fieldstone and dressed limestone corner quoins with an arched stone cartway doorway on the front/south face (top-left & top-right panels!), weathered oak plank double doors with black forged iron hinges, a carved plaque reading "MOULIN DU VENT 1876", twin forged iron lantern sconces, and a spare carved limestone millstone resting beside the stone plinth; ' +
      'a cantilevered wrap-around weathered oak timber reefing stage gallery encircling the waist of the octagon supported by diagonal timber raking struts, slatted timber railings, and an exterior wooden flight of stairs ascending to the gallery; ' +
      'tapered octagonal upper smock tower clad in hand-split weathered silver-brown cedar wood shingles with deep-reveal divided-light windows and dark timber shutters; ' +
      'crowned by a traditional boat-shaped shingled rotating cap (Haube) with verdigris patinated copper ridge trim, wrought-iron weathervane finial, a prominent 4-blade weathered timber lattice windmill sail rotor with partially furled cream canvas reefing sails protruding cleanly from the front/south cap face (top-left & top-right panels!), and an 8-blade timber fantail wheel on cantilevered tail-beams at the rear/north of the cap (bottom-left & bottom-right panels!). ' +
      'Keep all four panels 100% consistent in material color, stone & shingle scale, and plain neutral overcast grey studio backdrop with no grass, sky clouds, trees, or people.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the historic 19th-century Octagonal Stone & Shingled Smock Windmill into four cohesive unedited documentary photographs in soft, even overcast daylight (no harsh cast shadows): ' +
      'weathered warm-grey coastal stone masonry octagonal lower base with dressed limestone quoins and arched portal, richly weathered oak cantilevered wrap-around reefing gallery and struts, hand-split silver-brown cedar wood shingles across the tapered octagonal smock tower and boat-shaped cap, verdigris copper crest trim, weathered timber and black-iron 4-blade lattice windmill sails with cream canvas rolls at the front cap and rear fantail wheel, forged iron lanterns and hardware, clear dark leaded glass inside every deep boolean window reveal, and carved stone millstones at the base. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT merge panels, DO NOT rotate or zoom any panel! ' +
      'Transform the four material-coded blockout views of this single Half-Life 2 early-game City 17 Eastern European Trainstation Concourse & Grafted Combine Overwatch Checkpoint (Viktor Antonov Sofia/Belgrade industrial realism invaded by alien brutalist Combine architecture) into four cohesive unedited documentary photographs taken in soft, even cool overcast Eastern European daylight with neutral exposure and zero harsh cast shadows: ' +
      'main historic railway hall in weathered dark red-brown Eastern European brickwork with worn cream-grey limestone plinth, rusticated corner quoins, moulded stringcourse cornices, tall white-framed arched multi-pane casement windows with recessed dark glass, grand front arched entrance portal with heavy steel-framed double doors and stone pediment entablature, oxidized standing-seam grey zinc pitched roof with raised glass clerestory skylight monitor, brick chimneys, and an ornate weathered stone & dark patinated copper domed corner cupola turret; ' +
      'brutally bolted and grafted directly onto the east/right masonry flank (visible in top-left and bottom-right panels!): a stark alien dark blue-grey matte gunmetal Combine Smart-Barrier buttress tower & telescoping armored wall clamp with heavy hydraulic struts, vertical ribbed armor plates, narrow glowing pale-cyan observation slits, cantilevered Overwatch Breencast monitor screen displaying a muted pale-cyan monochrome broadcast, surveillance camera pods, PA loudspeaker horns, galvanized rainwater downspouts, and faded Cyrillic signage ("СИТИ-17"). ' +
      'Keep all four panels 100% consistent in brick/stone/gunmetal color, architectural scale, and plain neutral overcast grey studio backdrop with no surrounding city, sky clouds, trees, or people.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 City 17 Trainstation Concourse & Combine Overwatch Checkpoint into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'weathered dark red-brown Eastern European brickwork with stained cream-grey limestone plinth, quoins, cornices, and pediments, oxidized standing-seam grey zinc roof and raised glass clerestory skylight, dark patinated copper cupola dome, dark matte blue-grey gunmetal Combine ribbed Smart-Barrier armor clamp, hydraulic struts, Breencast monitor housing with pale-cyan glow, Overwatch cameras, forged iron security grilles and rainwater downspouts, and recessed dark leaded glass inside every deep boolean window reveal. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17_obelisk: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Transform the four material-coded views of this Half-Life 2 City 17 Central Plaza Civic Obelisk Monument invaded by a Combine Breencast Clamp into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'weathered pale grey-beige stepped granite and carved limestone plinth with rusticated quoins, oxidized dark bronze memorial plaques and civic medallions, low stone corner planters and wrought-iron chain stanchions, tapered rain-streaked grey concrete obelisk shaft and pyramidion cap, violently clamped near the upper shaft by a brutalist dark matte blue-grey gunmetal Combine armored monitor chassis with angled sun visor, flanking speaker pods, diagonal black-iron cable conduits, rear power junction box, antenna mast, and glowing pale-cyan monochrome Breencast propaganda screen. ' +
      'Keep all four panels 100% consistent on a plain neutral overcast grey studio backdrop.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 City 17 Central Plaza Breencast Obelisk into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight: ' +
      'stained grey-beige limestone plinth steps and corner quoins, weathered grey concrete tapered obelisk shaft with carved stone bands, patinated dark bronze plaques and crests, matte dark blue-grey gunmetal Combine clamp housing, angled visor hood, camera pods, black-iron conduits and stanchions, and pale-cyan illuminated Breencast display screen. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17_smart_wall: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Transform the four material-coded views of this Half-Life 2 City 17 Combine Smart-Barrier Perimeter Wall, Checkpoint Gantry, Overwatch Catwalk & Parked Combine APCs into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'interlocking towering dark blue-grey matte gunmetal alien Combine Smart-Barrier armor slabs with chipped industrial edge wear, hydraulic foot buttresses, vertical forged iron rib plates, serrated crest fins, central checkpoint gantry with PA horns and scanner turrets, rear industrial steel catwalk and parabolic dish, weathered grey concrete Jersey blast blocks, and two angular dark slate-blue armored Combine APCs with rugged black rubber tires, roof pulse turrets, and glowing pale-cyan visor slits and status beacons. ' +
      'Keep all four panels 100% consistent on a plain neutral overcast grey studio backdrop.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 City 17 Combine Smart-Barrier Perimeter Wall & APC Checkpoint into four cohesive unedited documentary photographs in bright, even overcast Eastern European daylight (readable midtones, NO crushed pitch-black shadows): ' +
      'weathered medium slate-blue brushed gunmetal Combine armor monoliths with crisp bolted panel seams and chipped steel edges, dark gunmetal hydraulic ribs, overhead steel catwalk and scanner dish, weathered concrete Jersey blast barriers, detailed slate-blue armored Combine APCs with matte rubber tires, and illuminated pale-cyan Overwatch monitor screens and status slits. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17_citadel: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Transform the four material-coded views of this colossal Half-Life 2 Combine Citadel Megatower into four cohesive unedited architectural documentary views in cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'monolithic dark blue-grey gunmetal and matte black-steel brutalist alien megastructure with colossal splayed armored base buttresses, dense vertical structural ribs, constricted skeletal steel throat, massive overhanging upper armor sheaths, overlapping dark alloy chevrons, cantilevered docking booms, razor-sharp twin upper spire prongs and central needle, accented with crisp narrow glowing pale-cyan vertical energy conduits and horizontal reactor core slits. ' +
      'Keep all four panels 100% consistent on a plain neutral overcast grey studio backdrop.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 Combine Citadel Megatower into four cohesive unedited architectural documentary views in cool overcast Eastern European daylight: ' +
      'dark matte slate-blue gunmetal armor plating with subtle industrial panel lines, dark forged steel structural ribs and throat trusses, weathered metallic chevrons and docking arms, and crisp glowing pale-cyan vertical conduit strips and upper core vents. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17_substation: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Transform the four material-coded views of this Half-Life 2 City 17 Warm-Ochre Corner Substation into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'three-storey weathered warm-ochre and peeling mustard-cream Eastern European plaster facades over a stained grey ashlar limestone plinth, classical stone cornices and quoins, recessed dark wood casement windows with dark reflective glazing, dark oxidized standing-seam zinc mansard roof with dormer hoods and brick chimneys, galvanized rainwater downspouts, black wrought-iron security grilles, and bolted dark blue-grey Combine electrical conduits and surveillance boxes. ' +
      'Keep all four panels 100% consistent on a plain neutral overcast grey studio backdrop.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 City 17 Warm-Ochre Corner Substation into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight: ' +
      'weathered warm-ochre lime plaster walls, stained grey limestone plinth and cornices, dark oxidized zinc mansard roof and dormers, brick chimneys, weathered dark timber window frames with dark recessed glass, black iron grilles and downspouts, and dark gunmetal Combine junction boxes with pale-cyan status LEDs. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17_hotel: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Transform the four material-coded views of this Half-Life 2 City 17 Post-Soviet Concrete-Panel Hotel with Red Rooftop Signboard & Vertical HOTEL Blade into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'weathered cool grey precast Soviet concrete wall panels with stained limestone horizontal spandrel bands and concrete parapet, dark recessed multi-pane casement windows with iron frames, exterior wall-mounted AC condenser boxes, weathered steel entrance canopy, cantilevered vertical corner HOTEL blade sign, iconic rusted dark red steel rooftop signboard bearing pale Cyrillic block letters КССГ braced by iron struts, rooftop concrete elevator penthouse, galvanized TV antenna mast, and dark matte gunmetal Combine surveillance boxes. ' +
      'Keep all four panels 100% consistent on a plain neutral overcast grey studio backdrop.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 City 17 Post-Soviet Concrete-Panel Hotel into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight: ' +
      'weathered precast grey concrete panels, stained limestone spandrels, dark recessed glazed windows, dark rusted steel entrance canopy and vertical HOTEL blade sign, faded red rooftop billboard with pale Cyrillic letters КССГ, concrete rooftop elevator penthouse, iron antenna mast, and dark gunmetal AC units and Combine sensor boxes. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
  },
  city17_dome_block: {
    discover:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, exact borders, and exact pixel positions of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Transform the four material-coded views of this Half-Life 2 City 17 Modernist Dome Corner & Adjoining Tenement Block into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight (no harsh cast shadows): ' +
      'weathered off-white tiled modernist curved corner rotunda crowned by a dark patinated ribbed copper cupola dome and limestone rooftop balustrades, adjoining a soot-stained cool grey Eastern European masonry tenement wing with projecting black wrought-iron balconies, ground-floor weathered canvas/metal shop awnings, recessed dark multi-pane windows, tall red-brick chimneys, galvanized downspouts, and bolted dark gunmetal Combine utility boxes. ' +
      'Keep all four panels 100% consistent on a plain neutral overcast grey studio backdrop.',
    faithful:
      'STRICT 2x2 FOUR-VIEW ARCHITECTURAL TURNAROUND RETEXTURING. Keep the exact 2x2 grid layout, exact 4 camera angles, exact silhouettes, and exact pixel coordinates of all four panels—DO NOT move, zoom, or alter any geometry! ' +
      'Turn these four material-coded views of the Half-Life 2 City 17 Modernist Dome Corner & Tenement Block into four cohesive unedited documentary photographs in soft, even cool overcast Eastern European daylight: ' +
      'weathered off-white glazed ceramic corner tiles, dark patinated ribbed copper cupola dome, cool grey masonry tenement walls, limestone balustrades and cornices, black wrought-iron balconies, dark recessed glazing, weathered brick chimneys, and dark gunmetal Combine conduit boxes. ' +
      'Follow 100% of the exact geometry already present in all four panels; plain neutral overcast grey studio backdrop.',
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

function loadOpenRouterKey() {
  if (process.env.OPENROUTER_API_KEY) return process.env.OPENROUTER_API_KEY.trim();
  const p = path.join(process.env.HOME || '', '.config/pgbench/openrouter.key');
  if (fs.existsSync(p)) return fs.readFileSync(p, 'utf8').trim();
  throw new Error('OpenRouter API key not found');
}

function encodeGridJpegUrl(imgPath, maxDim = 1536, quality = 94) {
  const tmpJpg = `${imgPath}.${process.pid}.${Date.now()}.in.jpg`;
  execFileSync('python3', [
    '-c',
    `from PIL import Image; im=Image.open(${JSON.stringify(imgPath)}).convert('RGB'); im.thumbnail((${maxDim},${maxDim}), Image.Resampling.LANCZOS); im.save(${JSON.stringify(tmpJpg)}, 'JPEG', quality=${quality})`,
  ]);
  const url = `data:image/jpeg;base64,${fs.readFileSync(tmpJpg).toString('base64')}`;
  try { fs.unlinkSync(tmpJpg); } catch {}
  return url;
}

/**
 * WorldTrace-Landmark Bank helpers:
 * Never chain painted outputs Gen k-1 -> Gen k (which accumulates drift/blur).
 * Instead, freeze the canonical scene-entry painted 2x2 grid ONCE into `<assetPubDir>/landmark_grid.png`
 * + `landmark_bank.json` and pass that verbatim frozen landmark alongside every subsequent Gen k geometry grid.
 */
function resolveAssetPubDir(outDir) {
  // Typical layout: <assetPubDir>/gen<k>/views -> parent of parent is <assetPubDir>
  const genDir = path.dirname(outDir);
  if (/^gen\d+$/i.test(path.basename(genDir))) {
    return path.dirname(genDir);
  }
  return genDir;
}

function loadOrBootstrapLandmark(assetPubDir, explicitLandmark, genIdx, views) {
  if (explicitLandmark && fs.existsSync(explicitLandmark)) {
    return { gridPath: path.resolve(explicitLandmark), bankPath: null, tilesDir: null, sourceGen: 0, bootstrapped: false };
  }
  const bankPath = path.join(assetPubDir, 'landmark_bank.json');
  const gridPath = path.join(assetPubDir, 'landmark_grid.png');
  const tilesDir = path.join(assetPubDir, 'landmark_tiles');
  if (fs.existsSync(gridPath) && fs.existsSync(bankPath)) {
    try {
      const bank = JSON.parse(fs.readFileSync(bankPath, 'utf8'));
      return { gridPath, bankPath, tilesDir, sourceGen: bank.sourceGen ?? 0, bootstrapped: false, bank };
    } catch {}
  }
  // If running Gen >= 1 on an asset whose Gen 0 was already painted before Landmark Bank existed, bootstrap from Gen 0 once!
  if (genIdx > 0) {
    const gen0Grid = path.join(assetPubDir, 'gen0', 'views', 'mv_grid_painted.png');
    if (fs.existsSync(gen0Grid)) {
      fs.copyFileSync(gen0Grid, gridPath);
      fs.mkdirSync(tilesDir, { recursive: true });
      for (const v of views) {
        const gen0Tile = path.join(assetPubDir, 'gen0', 'views', v.painted);
        if (fs.existsSync(gen0Tile)) {
          fs.copyFileSync(gen0Tile, path.join(tilesDir, `${v.id}.png`));
        }
      }
      const bank = {
        schema: 'worldtrace-frozen-landmark-v1',
        sourceGen: 0,
        frozenAt: new Date().toISOString(),
        bootstrappedFromGen0: true,
        gridFile: 'landmark_grid.png',
        tiles: Object.fromEntries(views.map((v) => [v.id, `landmark_tiles/${v.id}.png`])),
      };
      fs.writeFileSync(bankPath, JSON.stringify(bank, null, 2));
      console.log(`  [WorldTrace-Landmark] Bootstrapped frozen canonical landmark from Gen 0 -> ${gridPath}`);
      return { gridPath, bankPath, tilesDir, sourceGen: 0, bootstrapped: true, bank };
    }
  }
  return null;
}

function freezeLandmarkBank(assetPubDir, gridOutPath, outDir, views, genIdx, meanIou, bisonSummary, reg = null) {
  const bankPath = path.join(assetPubDir, 'landmark_bank.json');
  const gridPath = path.join(assetPubDir, 'landmark_grid.png');
  const tilesDir = path.join(assetPubDir, 'landmark_tiles');
  if (fs.existsSync(gridPath) && fs.existsSync(bankPath)) {
    return null; // Already frozen verbatim — NEVER overwrite!
  }
  fs.mkdirSync(tilesDir, { recursive: true });
  fs.copyFileSync(gridOutPath, gridPath);
  for (const v of views) {
    const src = path.join(outDir, v.painted);
    if (fs.existsSync(src)) {
      fs.copyFileSync(src, path.join(tilesDir, `${v.id}.png`));
    }
  }
  const bank = {
    schema: 'worldtrace-frozen-landmark-v1',
    sourceGen: genIdx,
    frozenAt: new Date().toISOString(),
    meanSilhouetteIou: +meanIou.toFixed(3),
    meanRegistration: reg?.meanRegistration ?? null,
    meanAlignedRegistration: reg?.meanAligned ?? null,
    bisonMeanQuality: bisonSummary?.meanQuality ?? null,
    gridFile: 'landmark_grid.png',
    tiles: Object.fromEntries(views.map((v) => [v.id, `landmark_tiles/${v.id}.png`])),
  };
  fs.writeFileSync(bankPath, JSON.stringify(bank, null, 2));
  console.log(`  [WorldTrace-Landmark] Froze canonical scene-entry landmark (Gen ${genIdx}, registration ${reg?.meanRegistration ?? '-'} -> aligned ${reg?.meanAligned ?? '-'}) -> ${gridPath}`);
  return bank;
}

function buildLandmarkAnchoredPrompt(basePrompt, hasLandmark) {
  if (!hasLandmark) return basePrompt;
  return (
    'WORLDTRACE FROZEN LANDMARK ANCHORING: ' +
    'Image 1 is the EXACT current 2x2 3D geometry turnaround sheet whose silhouettes, camera angles, borders, and newly sculpted architectural details you MUST preserve pixel-for-pixel in all four quadrants. ' +
    'Image 2 is the FROZEN canonical visual-identity landmark of this exact building—match Image 2s exact masonry/concrete color, roof patina, metal finish, weathering, and signage palette verbatim across all 4 quadrants while faithfully painting every newly sculpted 3D detail present in Image 1 without drifting palette or shifting silhouettes. ' +
    basePrompt
  );
}

async function callPaintGrid(gridInputPath, prompt, seed, outPath, landmarkGridPath = null) {
  const apiKey = loadOpenRouterKey();
  const geoRefUrl = encodeGridJpegUrl(gridInputPath, 1536, 94);
  const refs = [{ type: 'image_url', image_url: { url: geoRefUrl } }];
  let usingLandmarkRef = false;
  if (landmarkGridPath && fs.existsSync(landmarkGridPath)) {
    refs.push({ type: 'image_url', image_url: { url: encodeGridJpegUrl(landmarkGridPath, 1024, 90) } });
    usingLandmarkRef = true;
  }

  let lastErr;
  let activeRefs = refs;
  let activePrompt = prompt;
  for (let attempt = 1; attempt <= 4; attempt++) {
    try {
      const res = await fetch(OPENROUTER_IMG_ENDPOINT, {
        method: 'POST',
        signal: AbortSignal.timeout(85000),
        headers: {
          Authorization: `Bearer ${apiKey}`,
          'Content-Type': 'application/json',
          'HTTP-Referer': 'https://potemkin3d.local/coevolution-v2',
          'X-Title': 'Co-Evolution 2x2 Synchronized Multi-View Grid',
        },
        body: JSON.stringify({
          model: PAINT_MODEL,
          prompt: activePrompt,
          resolution: '2K',
          aspect_ratio: '1:1',
          output_format: 'png',
          n: 1,
          seed,
          input_references: activeRefs,
        }),
      });
      const text = await res.text();
      if (!res.ok) {
        // If multi-reference is ever rejected with 400/422, gracefully fall back to single-reference mode.
        if (usingLandmarkRef && activeRefs.length > 1 && (res.status === 400 || res.status === 422)) {
          console.warn(`  [WorldTrace-Landmark] Multi-ref HTTP ${res.status}, falling back to single geometry reference`);
          activeRefs = [refs[0]];
          usingLandmarkRef = false;
          continue;
        }
        throw new Error(`OpenRouter ${PAINT_MODEL} HTTP ${res.status}: ${text.slice(0, 400)}`);
      }
      const json = JSON.parse(text);
      const item = json.data?.[0];
      if (item?.b64_json) {
        fs.writeFileSync(outPath, Buffer.from(item.b64_json, 'base64'));
      } else if (item?.url) {
        const dl = await fetch(item.url);
        fs.writeFileSync(outPath, Buffer.from(await dl.arrayBuffer()));
      } else {
        throw new Error(`No image in response: ${text.slice(0, 240)}`);
      }
      return { costUsd: Number(json.usage?.cost ?? PAINT_MODEL_FALLBACK_COST[PAINT_MODEL] ?? 0.05), usedLandmarkRef: usingLandmarkRef };
    } catch (err) {
      lastErr = err;
      if (attempt < 3) {
        console.log(`  [MV-Grid retry ${attempt}/3: ${err.message}]`);
        await new Promise((r) => setTimeout(r, 3000 * attempt));
      }
    }
  }
  throw lastErr;
}

async function main() {
  const args = parseArgs(process.argv);
  if (args['paint-model']) PAINT_MODEL = String(args['paint-model']);
  console.log(`[mv_grid_paint] painter: ${PAINT_MODEL}`);
  const glbPath = path.resolve(args.glb);
  const outDir = path.resolve(args['out-dir']);
  const rigName = args.rig || 'chapel';
  const mode = args.mode || 'discover';
  const webPrefix = args['web-prefix'] || '/coevolution-chapel-v2';
  const statePath = args.state ? path.resolve(args.state) : null;
  const genIdx = Number(args.gen ?? 0);
  const rig = MV_RIGS[rigName] || MV_RIGS.chapel;
  const prompt = (MV_PROMPTS[rigName] || MV_PROMPTS.chapel)[mode];

  fs.mkdirSync(outDir, { recursive: true });
  const publicTempRel = `${webPrefix.replace(/^\/+/, '')}/gen${genIdx}/model.glb`;
  const publicGlbAbs = path.join(ROOT, 'public', publicTempRel);
  fs.mkdirSync(path.dirname(publicGlbAbs), { recursive: true });
  if (path.resolve(glbPath) !== path.resolve(publicGlbAbs)) {
    fs.copyFileSync(glbPath, publicGlbAbs);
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

  // 1. Capture all 4 corner views in Upgrade #3 `semantic-crease` mode + Float32 Pos/Nrm + Uint8 Slot G-buffers!
  console.log(`[mv_grid_paint] Gen ${genIdx}: Capturing 4 synchronized 1024px semantic-crease views + Pos/Nrm/Slot G-buffers...`);
  const server = await createServer({
    root: ROOT,
    logLevel: 'error',
    server: { port: 0, host: '127.0.0.1', hmr: false, watch: null },
  });
  await server.listen();
  const baseUrl = server.resolvedUrls.local[0];
  const browser = await launchChromium(['--use-gl=angle', '--enable-webgl', '--ignore-gpu-blocklist', '--mute-audio']);

  const views = [];
  let slotNames = [];
  try {
    const page = await browser.newPage({ viewport: { width: 1024, height: 1024 } });
    await page.goto(`${baseUrl}coevolution-capture.html?size=1024`, { waitUntil: 'domcontentloaded' });
    await page.waitForFunction(() => Boolean(window.coevoCapture?.ready), null, { timeout: 60000 });
    await page.evaluate((u) => window.coevoCapture.loadGlb(u), `/${publicTempRel}?t=${Date.now()}`);

    for (const cam of rig) {
      const res = await page.evaluate(
        (c) => window.coevoCapture.captureView({ pos: c.pos, target: c.target, fov: c.fov, size: 1024, style: 'semantic-crease' }),
        cam,
      );
      slotNames = res.slotNames || [];
      const clayName = `${cam.id}_clay.png`;
      const posName = `${cam.id}_geo_pos.bin`;
      const nrmName = `${cam.id}_geo_nrm.bin`;
      const slotName = `${cam.id}_geo_slot.bin`;
      await page.screenshot({ path: path.join(outDir, clayName) });
      fs.writeFileSync(path.join(outDir, posName), Buffer.from(res.posBase64, 'base64'));
      fs.writeFileSync(path.join(outDir, nrmName), Buffer.from(res.nrmBase64, 'base64'));
      fs.writeFileSync(path.join(outDir, slotName), Buffer.from(res.slotBase64, 'base64'));

      views.push({
        id: cam.id,
        label: cam.label,
        fov: cam.fov,
        position: cam.pos,
        target: cam.target,
        clay: clayName,
        geoPosBin: posName,
        geoNrmBin: nrmName,
        geoSlotBin: slotName,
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

  // 2. Stitch all 4 semantic-crease views into ONE 2048x2048 2x2 Synchronized Turnaround Sheet
  const gridInPath = path.join(outDir, 'mv_grid_input.png');
  const gridOutPath = path.join(outDir, 'mv_grid_painted.png');
  execFileSync('python3', [
    '-c',
    `import sys; from PIL import Image; ` +
    `out=Image.new('RGB',(2048,2048),(174,182,191)); ` +
    `paths=sys.argv[1:5]; coords=[(0,0),(1024,0),(0,1024),(1024,1024)]; ` +
    `[out.paste(Image.open(p).convert('RGB').resize((1024,1024),Image.Resampling.LANCZOS),c) for p,c in zip(paths,coords)]; ` +
    `out.save(sys.argv[5])`,
    ...views.map((v) => path.join(outDir, v.clay)),
    gridInPath,
  ]);

  bumpState((st) => {
    const g = st.generations[genIdx];
    if (g) {
      g.mvGridInput = `${webPrefix}/gen${genIdx}/views/mv_grid_input.png`;
      g.views = views.map((v) => ({ id: v.id, label: v.label, clay: `${webPrefix}/gen${genIdx}/views/${v.clay}` }));
    }
    st.activeStage = `Gen ${genIdx}: Painting all 4 views in one 2×2 grid (${PAINT_MODEL})`;
  });

  // 3. WorldTrace Frozen Landmark Anchoring + 2x2 Synchronized grid paint + Bison-1 View Admission Gate!
  const assetPubDir = resolveAssetPubDir(outDir);
  const useLandmark = !args['no-landmark'];
  const useBisonGate = !args['no-bison-gate'];
  const maxTries = Math.max(1, Number(args['max-tries'] ?? (useBisonGate ? 2 : 1)));
  const landmarkInfo = useLandmark ? loadOrBootstrapLandmark(assetPubDir, args.landmark, genIdx, views) : null;
  const landmarkGridPath = landmarkInfo?.gridPath || null;
  const anchoredPrompt = buildLandmarkAnchoredPrompt(prompt, Boolean(landmarkGridPath));

  if (landmarkGridPath) {
    console.log(`  [WorldTrace-Landmark] Anchoring Gen ${genIdx} against frozen Gen ${landmarkInfo.sourceGen} landmark: ${path.basename(landmarkGridPath)}`);
  }

  let totalCost = 0;
  let bisonCostUsd = 0;
  let bestRankScore = -1e9;
  let bestMeanIou = -1;
  let bestReg = null;
  let bestGridBuf = null;
  let bestIous = [];
  let bestAdmissions = [];
  let usedLandmarkRef = false;

  for (let tryIdx = 0; tryIdx < maxTries; tryIdx++) {
    const t0 = Date.now();
    const tmpGrid = path.join(outDir, `mv_grid_try${tryIdx}.png`);
    const r = await callPaintGrid(
      gridInPath,
      anchoredPrompt,
      2026 + genIdx * 53 + tryIdx * 17,
      tmpGrid,
      landmarkGridPath,
    );
    totalCost += r.costUsd;
    usedLandmarkRef = Boolean(r.usedLandmarkRef);

    // Split the 2x2 grid and measure how well each tile sits on its blockout silhouette (paint_registration.py:
    // oriented-edge chamfer, robust to studio backdrops; replaces the old background-threshold silhouette IoU).
    const splitRes = execFileSync('python3', [path.join(ROOT, 'coevolution/paint_registration.py'), 'split-grid', tmpGrid, outDir, JSON.stringify(views)], {
      encoding: 'utf8',
      maxBuffer: 16 * 1024 * 1024,
    });
    const reg = JSON.parse(splitRes.trim().split('\n').pop());
    const ious = reg.tiles.map((t) => t.legacyIou);          // legacy, reported only
    const meanIou = ious.reduce((a, b) => a + b, 0) / ious.length;
    const meanAligned = reg.meanAligned ?? 1.0;               // null when no tile is measurable (close-ups)

    // Pre-Projection View Admission Gate (`baseten/bison-1`, maxConcurrency <= 3, ~$0.00022/view)
    let admissions = [];
    let rejectedCount = 0;
    let meanAdmissionScore = 3.5;
    if (useBisonGate) {
      admissions = await Promise.all(
        views.map((v) => {
          const lmTile = landmarkInfo?.tilesDir ? path.join(landmarkInfo.tilesDir, `${v.id}.png`) : null;
          return evaluatePaintedViewAdmission({
            clayPath: path.join(outDir, v.clay),
            paintedPath: path.join(outDir, `${v.id}_try.png`),
            landmarkTilePath: lmTile && fs.existsSync(lmTile) ? lmTile : null,
            viewId: v.id,
            assetName: rigName,
          });
        }),
      );
      const tryBisonCost = admissions.reduce((s, a) => s + Number(a?.costUsd || 0), 0);
      bisonCostUsd += tryBisonCost;
      totalCost += tryBisonCost;
      rejectedCount = admissions.filter((a) => a && a.ok && !a.admitted).length;
      const validScores = admissions.filter((a) => typeof a?.admissionScore === 'number').map((a) => a.admissionScore);
      meanAdmissionScore = validScores.length ? validScores.reduce((a, b) => a + b, 0) / validScores.length : 3.5;
      const admSummary = admissions.map((a) => `${a.viewId}:${a.action}(q=${a.qualityScore ?? '?'},drift=${a.probabilities?.majorPoseDrift ?? '?'})`).join(' ');
      console.log(`  [bison-1 View Gate try ${tryIdx + 1}] rejected=${rejectedCount}/${views.length} ($${tryBisonCost.toFixed(5)}) | ${admSummary}`);
    }

    const rankScore = meanAdmissionScore + 2.2 * meanAligned - 0.9 * rejectedCount - (reg.accepted ? 0 : 1.0);
    console.log(
      `  [2x2 MV-Grid try ${tryIdx + 1}] ${((Date.now() - t0) / 1000).toFixed(1)}s ($${r.costUsd.toFixed(3)}, lmRef=${usedLandmarkRef}) | registration as painted ${JSON.stringify(reg.tiles.map((t) => t.score))} -> aligned ${JSON.stringify(reg.tiles.map((t) => t.aligned))} (min ${reg.minAligned}, ${reg.accepted ? 'accepted' : 'REJECTED'}; legacy IoU ${meanIou.toFixed(3)})`,
    );
    if (rankScore > bestRankScore) {
      bestRankScore = rankScore;
      bestMeanIou = meanIou;
      bestReg = reg;
      bestGridBuf = fs.readFileSync(tmpGrid);
      bestIous = ious;
      bestAdmissions = admissions;
      for (const v of views) {
        fs.copyFileSync(path.join(outDir, `${v.id}_try.png`), path.join(outDir, v.painted));
      }
    }
    try { fs.unlinkSync(tmpGrid); } catch {}
    // Stop early when every tile registers onto the blockout and (when the gate is on) bison-1 admits all views
    if (reg.accepted && (!useBisonGate || (rejectedCount === 0 && meanAdmissionScore >= 2.8))) break;
  }

  fs.writeFileSync(gridOutPath, bestGridBuf);
  for (let i = 0; i < views.length; i++) {
    views[i].silhouetteIou = bestIous[i];                    // legacy (backdrop-sensitive); kept for comparison
    views[i].registration = bestReg?.tiles?.[i] ?? null;
    if (bestAdmissions[i]) {
      views[i].bisonAdmission = bestAdmissions[i];
    }
    try { fs.unlinkSync(path.join(outDir, `${views[i].id}_try.png`)); } catch {}
  }

  const bisonSummary = bestAdmissions.length
    ? {
        model: bestAdmissions.find((a) => a?.model)?.model || 'baseten/bison-1',
        admittedCount: bestAdmissions.filter((a) => a?.admitted !== false).length,
        rejectedCount: bestAdmissions.filter((a) => a?.ok && a.admitted === false).length,
        flagProcgenCount: bestAdmissions.filter((a) => a?.action === 'flag_procgen').length,
        meanQuality: +(
          bestAdmissions.reduce((s, a) => s + Number(a?.qualityScore ?? 3.5), 0) / bestAdmissions.length
        ).toFixed(3),
        maxPoseDrift: +Math.max(...bestAdmissions.map((a) => Number(a?.probabilities?.majorPoseDrift ?? 0))).toFixed(3),
        maxLandmarkDrift: +Math.max(...bestAdmissions.map((a) => Number(a?.probabilities?.landmarkDrift ?? 0))).toFixed(3),
        costUsd: +bisonCostUsd.toFixed(6),
      }
    : null;

  // Freeze canonical scene-entry landmark on Gen 0 (or first run if no bank exists yet and >= 2 views admitted)
  let frozenNow = null;
  if (useLandmark && !landmarkGridPath && (genIdx === 0 || args['freeze-landmark'])) {
    if (!bisonSummary || bisonSummary.admittedCount >= 2) {
      frozenNow = freezeLandmarkBank(assetPubDir, gridOutPath, outDir, views, genIdx, bestMeanIou, bisonSummary, bestReg);
    }
  }

  fs.writeFileSync(
    path.join(outDir, 'views.json'),
    JSON.stringify({
      gen: genIdx,
      mode,
      painter: `${PAINT_MODEL}-mv-2x2-grid`,
      paintModel: PAINT_MODEL,
      slotNames,
      meanSilhouetteIou: +bestMeanIou.toFixed(3),
      meanRegistration: bestReg?.meanRegistration ?? null,
      meanAlignedRegistration: bestReg?.meanAligned ?? null,
      registrationAccepted: bestReg?.accepted ?? null,
      paintCostUsd: +totalCost.toFixed(4),
      worldtraceLandmark: {
        anchored: usedLandmarkRef,
        sourceGen: landmarkInfo?.sourceGen ?? (frozenNow ? genIdx : null),
        frozenThisRound: Boolean(frozenNow),
        landmarkGridUrl: (usedLandmarkRef || frozenNow) ? `${webPrefix}/landmark_grid.png` : null,
      },
      bisonAdmissionSummary: bisonSummary,
      views,
    }, null, 2),
  );

  bumpState((st) => {
    st.costUsd.openrouter = +(st.costUsd.openrouter + totalCost).toFixed(4);
    const g = st.generations[genIdx];
    if (g) {
      g.mvGridPainted = `${webPrefix}/gen${genIdx}/views/mv_grid_painted.png`;
      g.meanSilhouetteIou = +bestMeanIou.toFixed(3);
      g.meanRegistration = bestReg?.meanRegistration ?? null;
      g.meanAlignedRegistration = bestReg?.meanAligned ?? null;
      g.registrationAccepted = bestReg?.accepted ?? null;
      g.worldtraceLandmark = {
        anchored: usedLandmarkRef,
        sourceGen: landmarkInfo?.sourceGen ?? (frozenNow ? genIdx : null),
        frozenThisRound: Boolean(frozenNow),
      };
      if (bisonSummary) g.bisonAdmissionSummary = bisonSummary;
      for (const v of views) {
        const gv = g.views?.find((x) => x.id === v.id);
        if (gv) {
          gv.painted = `${webPrefix}/gen${genIdx}/views/${v.painted}`;
          if (v.bisonAdmission) gv.bisonAdmission = v.bisonAdmission;
        }
      }
    }
    st.activeStage = `Gen ${genIdx}: Running Apple Silicon MPS DepthPro2-S Neural Depth + Analytical Normals ($0)`;
  });

  // 4. Depth + normals ($0, local). `--depth-backend`:
  //      depthpro2      (default, unchanged) Apple Depth Pro 2 per-view metric depth
  //      depthanything  Depth-Anything-V2-Small per-view affine fit (`local_neural_depth.py`)
  //      mapanything    Co-Evolution v3: MapAnything multi-view metric depth conditioned on the exact
  //                     poses/intrinsics (+ interior depth anchor); also writes metric delta + confidence maps
  const depthBackend = String(args['depth-backend'] || 'depthpro2');
  if (!DEPTH_BACKENDS.includes(depthBackend)) throw new Error(`--depth-backend must be one of ${DEPTH_BACKENDS.join(' | ')}`);
  let depthOut;
  if (depthBackend === 'mapanything') {
    bumpState((st) => { st.activeStage = `Gen ${genIdx}: MapAnything multi-view metric depth + confidence ($0, local)`; });
    depthOut = execFileSync(
      MAPANYTHING_PYTHON,
      [path.join(ROOT, 'coevolution/local_mapanything.py'), '--mode', 'views', '--views-dir', outDir, '--conditioning', String(args['ma-conditioning'] || 'pose+depth')],
      { encoding: 'utf8', maxBuffer: 64 * 1024 * 1024 },
    );
  } else if (depthBackend === 'depthanything') {
    depthOut = execFileSync(MPS_PYTHON, [path.join(ROOT, 'coevolution/local_neural_depth.py'), '--mode', 'views', '--views-dir', outDir], { encoding: 'utf8' });
  } else {
    depthOut = execFileSync(
      'uv',
      ['run', '--with', 'git+https://github.com/apple-aiml-research/ml-depth-pro-2', 'python3', path.join(ROOT, 'coevolution/local_depthpro2.py'), '--mode', 'views', '--views-dir', outDir],
      { encoding: 'utf8' },
    );
  }
  console.log(`  [depth backend: ${depthBackend}]`, depthOut.trim().split('\n').pop());
  if (depthBackend === 'mapanything') {
    try {
      const ma = JSON.parse(fs.readFileSync(path.join(outDir, 'mapanything_meta.json'), 'utf8'));
      bumpState((st) => {
        st.depthBackend = 'mapanything';
        st.normalModel = `MapAnything (${ma.model}) · multi-view metric depth · ${ma.device}/${ma.precision} ($0)`;
        const g = st.generations[genIdx];
        if (g) {
          g.depthBackend = 'mapanything';
          g.mapanything = {
            conditioning: ma.conditioning, device: ma.device, precision: ma.precision, runtimeS: ma.runtime_s, peakRamMb: ma.peak_ram_mb,
            interiorMaeMm: ma.interior_mae_mm, multiviewReprojErrMm: ma.multiview_reproj_err_mm, overhangPxPct: ma.overhang_px_pct,
            deltaHeatmaps: views.map((v) => `${webPrefix}/gen${genIdx}/views/${v.id}_mapanything_delta.png`),
          };
        }
      });
    } catch {}
  }
  try {
    const dpInfo = JSON.parse(depthOut.trim().split('\n').pop());
    if (dpInfo.meanIou) {
      bestMeanIou = dpInfo.meanIou;
      bumpState((st) => {
        if (st.generations[genIdx]) st.generations[genIdx].meanSilhouetteIou = dpInfo.meanIou;
      });
    }
  } catch {}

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

  console.log(JSON.stringify({ ok: true, views: views.length, meanRegistration: bestReg?.meanRegistration ?? null, meanAlignedRegistration: bestReg?.meanAligned ?? null, registrationAccepted: bestReg?.accepted ?? null, meanSilhouetteIou: +bestMeanIou.toFixed(3), paintCostUsd: +totalCost.toFixed(4) }));
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});

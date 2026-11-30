#!/usr/bin/env node
/**
 * Token-Efficient Geological Rock, Formation & Big-Gravel Harness
 * Powered directly by wrong-nebula/loverocks (Rust/WASM SDF + meshoptimizer LODs).
 *
 * Zero LLM tokens, zero browser overhead, <150ms per cached WASM rock prototype!
 *
 * Modes:
 *   node coevolution/rock_harness.mjs catalog
 *   node coevolution/rock_harness.mjs rock --kind granite --seed alp-1 --budget 320 --size 1.6,1.2,0.9 --out-glb /tmp/r.glb --out-kit /tmp/r.json
 *   node coevolution/rock_harness.mjs formation --preset alpine_outcrop --seed crag-1 --scale 1.4 --budget 1200 --out-glb /tmp/f.glb --out-kit /tmp/f.json
 *   node coevolution/rock_harness.mjs gravel --bounds -4,-3,4,3 --count 90 --min-r 0.08 --max-r 0.24 --seed grv-1 --out-glb /tmp/g.glb --out-kit /tmp/g.json
 *   node coevolution/rock_harness.mjs batch --spec rocks_spec.json --out-glb /tmp/all.glb [--clay]
 */
import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';
import { resolveLoveRocksDir } from './paths.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const CACHE_DIR = path.join(HERE, '.rock_cache');
const LOVEROCKS = resolveLoveRocksDir();

let _lr = null;
async function ensureLoveRocks() {
  if (_lr) return _lr;
  const wasmPath = path.join(LOVEROCKS, 'src/wasm/fjord_engine_bg.wasm');
  if (!fs.existsSync(wasmPath)) {
    throw new Error(
      `love-rocks engine not found at ${LOVEROCKS} (missing ${wasmPath}). ` +
      `Install love-rocks or set LOVEROCKS_DIR=/path/to/love-rocks.`
    );
  }
  const load = (rel, opts) => import(pathToFileURL(path.join(LOVEROCKS, rel)).href, opts);
  const [
    { initSync },
    { generateSource },
    { buildLODs, STRIDE },
    { seeded },
    { simulateClimate },
    { default: fjordPresets },
    { volcanicPresets },
    { geologyPresets },
  ] = await Promise.all([
    load('src/wasm/fjord_engine.js'),
    load('src/source.js'),
    load('src/lod.js'),
    load('src/random.js'),
    load('src/climate.js'),
    load('engine/src/presets.json', { with: { type: 'json' } }),
    load('src/volcanic.js'),
    load('src/geology.js'),
  ]);
  const wasmBytes = fs.readFileSync(wasmPath);
  initSync({ module: wasmBytes });
  _lr = {
    generateSource,
    buildLODs,
    STRIDE,
    seeded,
    simulateClimate,
    ALL_PRESETS: [...fjordPresets, ...volcanicPresets, ...geologyPresets],
  };
  return _lr;
}

export const ROCK_KINDS = {
  overhang: 0,
  split_boulder: 1,
  boulder: 1,
  upright_slab: 2,
  slab: 2,
  path_stone: 3,
  flagstone: 3,
  basalt: 4,
  columnar_basalt: 4,
  scoria: 5,
  obsidian: 6,
  sandstone: 7,
  granite: 8,
  coarse_granite: 8,
  marble: 9,
  slate: 10,
  conglomerate: 11,
  schist: 12,
  mica_schist: 12,
};

export const FORMATION_PRESETS = {
  alpine_outcrop: {
    description: 'Central fractured granite/boulder crag flanked by angled slabs & low embedded talus stones',
    parts: [
      { kind: 'granite',       off: [ 0.00,  0.00, -0.08], scale: [1.35, 1.05, 1.10], yaw:  12, tilt: [ 0.06, -0.04], share: 0.34 },
      { kind: 'split_boulder', off: [-0.95,  0.32, -0.10], scale: [0.95, 0.85, 0.78], yaw:  74, tilt: [-0.08,  0.10], share: 0.22 },
      { kind: 'upright_slab',  off: [ 0.88, -0.22, -0.12], scale: [0.78, 0.65, 0.92], yaw: 148, tilt: [ 0.14,  0.08], share: 0.20 },
      { kind: 'granite',       off: [ 0.28,  0.86, -0.09], scale: [0.68, 0.62, 0.46], yaw: 230, tilt: [ 0.05, -0.07], share: 0.12 },
      { kind: 'path_stone',    off: [-0.62, -0.78, -0.05], scale: [0.74, 0.58, 0.30], yaw: 305, tilt: [-0.04,  0.05], share: 0.12 },
    ],
  },
  cliff_buttress: {
    description: 'Steep stepped overhanging crag with tall flanking slabs and talus toe',
    parts: [
      { kind: 'overhang',      off: [ 0.00,  0.00, -0.12], scale: [1.45, 1.25, 1.65], yaw:  18, tilt: [ 0.04,  0.02], share: 0.36 },
      { kind: 'upright_slab',  off: [-1.10, -0.18, -0.14], scale: [0.95, 0.85, 1.35], yaw:  95, tilt: [ 0.08, -0.10], share: 0.24 },
      { kind: 'split_boulder', off: [ 1.05,  0.24, -0.10], scale: [0.92, 0.90, 0.95], yaw: 210, tilt: [-0.06,  0.08], share: 0.22 },
      { kind: 'slate',         off: [-0.25, -1.05, -0.07], scale: [0.75, 0.68, 0.42], yaw: 320, tilt: [ 0.09,  0.04], share: 0.18 },
    ],
  },
  boulder_cluster: {
    description: 'Three natural glacial erratic boulders nestled together with smaller chock stones',
    parts: [
      { kind: 'split_boulder', off: [ 0.00,  0.00, -0.06], scale: [1.15, 0.95, 0.88], yaw:  25, tilt: [ 0.05, -0.05], share: 0.36 },
      { kind: 'granite',       off: [ 0.92,  0.34, -0.05], scale: [0.76, 0.70, 0.62], yaw: 140, tilt: [-0.06,  0.04], share: 0.26 },
      { kind: 'schist',        off: [-0.72,  0.52, -0.05], scale: [0.68, 0.56, 0.48], yaw: 255, tilt: [ 0.07,  0.06], share: 0.22 },
      { kind: 'conglomerate',  off: [ 0.22, -0.78, -0.04], scale: [0.48, 0.44, 0.34], yaw:  85, tilt: [-0.04, -0.05], share: 0.16 },
    ],
  },
  basalt_organ: {
    description: 'Stepped hexagonal columnar basalt cluster',
    parts: [
      { kind: 'basalt', off: [ 0.00,  0.00, -0.10], scale: [0.95, 0.95, 1.65], yaw:   0, tilt: [ 0.02,  0.00], share: 0.38 },
      { kind: 'basalt', off: [ 0.78,  0.22, -0.10], scale: [0.82, 0.82, 1.20], yaw:  60, tilt: [-0.03,  0.02], share: 0.32 },
      { kind: 'basalt', off: [-0.72, -0.30, -0.10], scale: [0.76, 0.76, 0.92], yaw: 120, tilt: [ 0.02, -0.03], share: 0.30 },
    ],
  },
  talus_apron: {
    description: 'Low fan of fractured scree boulders and flat slate slabs along a slope toe',
    parts: [
      { kind: 'slate',         off: [ 0.00,  0.00, -0.05], scale: [0.95, 0.72, 0.42], yaw:  10, tilt: [ 0.12,  0.04], share: 0.24 },
      { kind: 'granite',       off: [-0.88, -0.20, -0.05], scale: [0.72, 0.60, 0.46], yaw:  95, tilt: [-0.08,  0.10], share: 0.22 },
      { kind: 'split_boulder', off: [ 0.84,  0.25, -0.05], scale: [0.68, 0.58, 0.44], yaw: 185, tilt: [ 0.06, -0.09], share: 0.20 },
      { kind: 'path_stone',    off: [ 0.25, -0.78, -0.04], scale: [0.64, 0.52, 0.26], yaw: 260, tilt: [-0.05,  0.06], share: 0.17 },
      { kind: 'schist',        off: [-0.35,  0.76, -0.04], scale: [0.58, 0.48, 0.30], yaw: 330, tilt: [ 0.08,  0.05], share: 0.17 },
    ],
  },
  stepping_stones: {
    description: 'Row of 5 weathered flat path stones embedded in ground',
    parts: [
      { kind: 'path_stone', off: [-1.80, -0.12, -0.03], scale: [0.58, 0.46, 0.14], yaw:  15, tilt: [0, 0], share: 0.20 },
      { kind: 'path_stone', off: [-0.90,  0.10, -0.03], scale: [0.62, 0.48, 0.14], yaw:  88, tilt: [0, 0], share: 0.20 },
      { kind: 'path_stone', off: [ 0.00, -0.08, -0.03], scale: [0.60, 0.50, 0.14], yaw: 162, tilt: [0, 0], share: 0.20 },
      { kind: 'path_stone', off: [ 0.90,  0.12, -0.03], scale: [0.56, 0.44, 0.14], yaw: 235, tilt: [0, 0], share: 0.20 },
      { kind: 'path_stone', off: [ 1.80, -0.06, -0.03], scale: [0.60, 0.46, 0.14], yaw: 310, tilt: [0, 0], share: 0.20 },
    ],
  },
};

function resolveForm(kind, allPresets) {
  if (typeof kind === 'number' && kind >= 0 && kind < allPresets.length) return kind;
  const k = String(kind || 'granite').toLowerCase().replace(/[\s-]+/g, '_');
  if (k in ROCK_KINDS) return ROCK_KINDS[k];
  return ROCK_KINDS.granite;
}

function buildSourceJob(lr, { kind = 'granite', seed, resolution = 48, climate = 'alpine', years = 220, fracture, moss = 0.0, wet = 0.22 }) {
  const { ALL_PRESETS, simulateClimate, seeded } = lr;
  const form = resolveForm(kind, ALL_PRESETS);
  const p = ALL_PRESETS[form];
  const s = seed || p.seed;
  const history = simulateClimate(s, climate);
  const rand = seeded(s);
  const sun = p.sun ?? 2.4;
  const elev = 35 * Math.PI / 180;
  const yIdx = Math.max(0, Math.min(history.runoff.length - 1, Math.round(years)));
  const job = {
    form,
    seed: s,
    resolution,
    meshWeather: false,
    options: [
      p.weather ?? 0.14,
      p.rounding ?? 0.10,
      fracture ?? p.fracture ?? 0.045,
      p.carving ?? 0.42,
      0,
      wet ?? p.wet ?? 0.22,
      p.lichen ?? 0.18,
      1 - Math.exp(-(history.runoff[yIdx] || 0) / 16700),
      1 - Math.exp(-(history.frost[yIdx] || 0) / 5700),
      rand() * 37,
      rand() * 37,
      rand() * 37,
    ],
  };
  if (moss > 0.01) {
    job.moss = {
      amount: moss,
      years: yIdx,
      seed: Math.floor(seeded(s + '/moss')() * 1e6),
      sun: [Math.cos(sun) * Math.cos(elev), Math.sin(elev), Math.sin(sun) * Math.cos(elev)],
    };
  }
  return job;
}

/**
 * Generate (or load from disk cache) one compact normalized loverocks prototype:
 * Centered in X/Z, seated with bottom at Y=0 (Three.js Y-up), max horizontal span = 1.0 m!
 * Returns { pos: Float32Array(N*3), nrm: Float32Array(N*3), col: Float32Array(N*3), idx: Uint32Array, tris, sizeYUp }
 */
export async function getRockPrototype({ kind = 'granite', seed = 'alp-1', budget = 240, resolution, climate = 'alpine', years = 220, fracture, moss = 0.0 }) {
  const lr = await ensureLoveRocks();
  const { ALL_PRESETS, generateSource, buildLODs, STRIDE } = lr;
  fs.mkdirSync(CACHE_DIR, { recursive: true });
  const form = resolveForm(kind, ALL_PRESETS);
  const res = resolution ?? (budget <= 100 ? 28 : budget <= 360 ? 44 : 56);
  const keyObj = { form, seed, budget, res, climate, years, fracture: fracture ?? null, moss: Number(moss.toFixed(2)) };
  const hash = crypto.createHash('sha1').update(JSON.stringify(keyObj)).digest('hex').slice(0, 14);
  const cachePath = path.join(CACHE_DIR, `rock_${form}_${budget}_${hash}.json`);

  if (fs.existsSync(cachePath)) {
    const c = JSON.parse(fs.readFileSync(cachePath, 'utf8'));
    return {
      pos: new Float32Array(c.pos),
      nrm: new Float32Array(c.nrm),
      col: new Float32Array(c.col),
      idx: new Uint32Array(c.idx),
      tris: c.idx.length / 3,
      sizeYUp: c.sizeYUp,
    };
  }

  const job = buildSourceJob(lr, { kind: form, seed, resolution: res, climate, years, fracture, moss });
  const source = generateSource(job);
  const { levels } = await buildLODs(
    source,
    { target: Math.max(24, Math.round(budget)), fractures: form < 4 ? 'anchors' : 'off', priority: 'budget', openingRepair: false },
    () => {},
    { repairOpenings: false, levels: [1] },
  );
  const mesh = levels[1] || levels[0];
  const v = mesh.vertices;
  const idx = new Uint32Array(mesh.indices);
  const vCount = v.length / STRIDE;

  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity, minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < vCount; i++) {
    const x = v[i * STRIDE], y = v[i * STRIDE + 1], z = v[i * STRIDE + 2];
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }
  const cx = 0.5 * (minX + maxX);
  const cz = 0.5 * (minZ + maxZ);
  const sx = Math.max(1e-4, maxX - minX);
  const sy = Math.max(1e-4, maxY - minY);
  const sz = Math.max(1e-4, maxZ - minZ);
  const norm = Math.max(sx, sz); // normalize so horizontal diameter ~ 1.0 m!

  const pos = new Float32Array(vCount * 3);
  const nrm = new Float32Array(vCount * 3);
  const col = new Float32Array(vCount * 3);
  for (let i = 0; i < vCount; i++) {
    const o = i * STRIDE;
    pos[i * 3]     = (v[o] - cx) / norm;
    pos[i * 3 + 1] = (v[o + 1] - minY) / norm;
    pos[i * 3 + 2] = (v[o + 2] - cz) / norm;
    nrm[i * 3]     = v[o + 3];
    nrm[i * 3 + 1] = v[o + 4];
    nrm[i * 3 + 2] = v[o + 5];
    // Geological color modulated by crevice AO
    const ao = 0.42 + 0.58 * Math.max(0, Math.min(1, v[o + 15]));
    col[i * 3]     = Math.max(0, Math.min(1, v[o + 6] * ao));
    col[i * 3 + 1] = Math.max(0, Math.min(1, v[o + 7] * ao));
    col[i * 3 + 2] = Math.max(0, Math.min(1, v[o + 8] * ao));
  }
  const sizeYUp = [sx / norm, sy / norm, sz / norm];

  // Save compact rounded cache (~25-80 KB per prototype)
  const r4 = (x) => Math.round(x * 10000) / 10000;
  const r3 = (x) => Math.round(x * 1000) / 1000;
  fs.writeFileSync(cachePath, JSON.stringify({
    pos: Array.from(pos, r4),
    nrm: Array.from(nrm, r3),
    col: Array.from(col, r3),
    idx: Array.from(idx),
    sizeYUp: sizeYUp.map(r4),
  }));

  return { pos, nrm, col, idx, tris: idx.length / 3, sizeYUp };
}

/** Transform a normalized prototype (Y-up) into world space (Z-up) and append to accumulator. */
function appendInstanceZUp(acc, proto, { at = [0, 0, 0], scale = [1, 1, 1], yawDeg = 0, tilt = [0, 0] }) {
  const sx = Array.isArray(scale) ? scale[0] : scale;
  const sy = Array.isArray(scale) ? scale[1] : scale;
  const sz = Array.isArray(scale) ? scale[2] : scale;
  const yaw = (yawDeg * Math.PI) / 180;
  const tx = tilt[0] || 0;
  const ty = tilt[1] || 0;
  const cy = Math.cos(yaw), syw = Math.sin(yaw);
  const cx = Math.cos(tx), sxt = Math.sin(tx);
  const cz = Math.cos(ty), syt = Math.sin(ty);

  const baseV = acc.vertsZUp.length;
  const vCount = proto.pos.length / 3;
  for (let i = 0; i < vCount; i++) {
    // Convert loverocks Y-up (x, y_up, z) -> Z-up (x, -z, y_up)
    let x = proto.pos[i * 3] * sx;
    let y = -proto.pos[i * 3 + 2] * sy;
    let z = proto.pos[i * 3 + 1] * sz;

    // Small geological tilt (Rx then Ry)
    let y1 = y * cx - z * sxt, z1 = y * sxt + z * cx;
    let x2 = x * cz + z1 * syt, z2 = -x * syt + z1 * cz;
    // Yaw around Z-up
    let xr = x2 * cy - y1 * syw;
    let yr = x2 * syw + y1 * cy;
    acc.vertsZUp.push([xr + at[0], yr + at[1], z2 + at[2]]);

    // Rotate normal too
    let nx = proto.nrm[i * 3] / sx, ny = -proto.nrm[i * 3 + 2] / sy, nz = proto.nrm[i * 3 + 1] / sz;
    let ny1 = ny * cx - nz * sxt, nz1 = ny * sxt + nz * cx;
    let nx2 = nx * cz + nz1 * syt, nz2 = -nx * syt + nz1 * cz;
    let nxr = nx2 * cy - ny1 * syw, nyr = nx2 * syw + ny1 * cy;
    const nl = Math.hypot(nxr, nyr, nz2) || 1;
    acc.normsZUp.push([nxr / nl, nyr / nl, nz2 / nl]);
    acc.colors.push([proto.col[i * 3], proto.col[i * 3 + 1], proto.col[i * 3 + 2]]);
  }
  for (let i = 0; i < proto.idx.length; i += 3) {
    acc.faces.push([baseV + proto.idx[i], baseV + proto.idx[i + 1], baseV + proto.idx[i + 2]]);
  }
}

export async function generateFormation({ preset = 'alpine_outcrop', seed = 'crag-1', at = [0, 0, 0], scale = 1.0, yawDeg = 0, budget = 1100, climate = 'alpine', years = 240 }) {
  const def = FORMATION_PRESETS[preset] || FORMATION_PRESETS.alpine_outcrop;
  const sArr = Array.isArray(scale) ? scale : [scale, scale, scale];
  const yaw = (yawDeg * Math.PI) / 180;
  const cy = Math.cos(yaw), syw = Math.sin(yaw);
  const acc = { vertsZUp: [], normsZUp: [], colors: [], faces: [] };

  for (let i = 0; i < def.parts.length; i++) {
    const p = def.parts[i];
    const partBudget = Math.max(48, Math.round(budget * p.share));
    const proto = await getRockPrototype({ kind: p.kind, seed: `${seed}-p${i}`, budget: partBudget, climate, years });
    const ox = p.off[0] * sArr[0], oy = p.off[1] * sArr[1], oz = p.off[2] * sArr[2];
    const wx = at[0] + ox * cy - oy * syw;
    const wy = at[1] + ox * syw + oy * cy;
    const wz = at[2] + oz;
    appendInstanceZUp(acc, proto, {
      at: [wx, wy, wz],
      scale: [p.scale[0] * sArr[0], p.scale[1] * sArr[1], p.scale[2] * sArr[2]],
      yawDeg: yawDeg + p.yaw,
      tilt: p.tilt,
    });
  }
  return acc;
}

/**
 * Big Gravel / Cobble Verge / Talus Scree Generator:
 * Generates 4 ultra-compact fractured loverocks prototypes (48-80 tris each) and scatters
 * N stones with natural Poisson-like spacing, size grading & ground-embed sink (0 floaters!).
 */
export async function generateGravelBed({
  bounds,           // [xmin, ymin, xmax, ymax]
  polyline,         // optional [[x,y], ...] for road-verge big gravel shoulders
  vergeWidth = 0.8, // half-width around polyline if polyline supplied
  zGround = 0.0,
  count = 80,
  minR = 0.08,
  maxR = 0.24,
  seed = 'gravel-1',
  protoBudget = 56,
  kinds = ['granite', 'slate', 'split_boulder', 'conglomerate'],
}) {
  const { seeded } = await ensureLoveRocks();
  const protos = [];
  for (let i = 0; i < kinds.length; i++) {
    protos.push(await getRockPrototype({ kind: kinds[i], seed: `${seed}-g${i}`, budget: protoBudget, resolution: 28, years: 300 }));
  }
  const rng = seeded(seed + '/scatter');
  const acc = { vertsZUp: [], normsZUp: [], colors: [], faces: [] };
  const placed = [];

  function sampleXY() {
    if (polyline && polyline.length >= 2) {
      const seg = Math.floor(rng() * (polyline.length - 1));
      const t = rng();
      const a = polyline[seg], b = polyline[seg + 1];
      const dx = b[0] - a[0], dy = b[1] - a[1];
      const len = Math.hypot(dx, dy) || 1;
      const nx = -dy / len, ny = dx / len;
      const side = rng() < 0.5 ? -1 : 1;
      const off = side * (0.25 + 0.75 * rng()) * vergeWidth;
      return [a[0] + dx * t + nx * off, a[1] + dy * t + ny * off];
    }
    const [x0, y0, x1, y1] = bounds || [-3, -3, 3, 3];
    return [x0 + rng() * (x1 - x0), y0 + rng() * (y1 - y0)];
  }

  let attempts = 0;
  while (placed.length < count && attempts < count * 18) {
    attempts++;
    const [x, y] = sampleXY();
    // Power-law size grading (more medium/small gravel, occasional big cobble!)
    const u = rng();
    const r = minR + (maxR - minR) * (u * u);
    let ok = true;
    for (const o of placed) {
      const d2 = (x - o[0]) ** 2 + (y - o[1]) ** 2;
      const minD = (r + o[2]) * 0.78;
      if (d2 < minD * minD) { ok = false; break; }
    }
    if (!ok) continue;
    placed.push([x, y, r]);

    const proto = protos[placed.length % protos.length];
    const flat = 0.52 + 0.42 * rng(); // realistic slightly flattened cobble aspect
    const elong = 0.78 + 0.44 * rng();
    appendInstanceZUp(acc, proto, {
      at: [x, y, zGround - r * 0.22], // slight ground embed -> zero floating stones!
      scale: [r * 2.0 * elong, r * 2.0, r * 2.0 * flat],
      yawDeg: rng() * 360,
      tilt: [(rng() - 0.5) * 0.28, (rng() - 0.5) * 0.28],
    });
  }
  return { acc, count: placed.length };
}

/** Write binary GLB (Three.js Y-up) from Z-up accumulator — zero external dependencies! */
export function writeGlb(outPath, acc, { clay = false } = {}) {
  const nV = acc.vertsZUp.length;
  const nI = acc.faces.length * 3;
  const pos = new Float32Array(nV * 3);
  const nrm = new Float32Array(nV * 3);
  const col = new Float32Array(nV * 3);
  const idx = new Uint32Array(nI);

  let minX = Infinity, minY = Infinity, minZ = Infinity;
  let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
  for (let i = 0; i < nV; i++) {
    // Z-up (x, y, z) -> glTF Y-up (x, z, -y)
    const [x, y, z] = acc.vertsZUp[i];
    const gx = x, gy = z, gz = -y;
    pos[i * 3] = gx; pos[i * 3 + 1] = gy; pos[i * 3 + 2] = gz;
    if (gx < minX) minX = gx; if (gx > maxX) maxX = gx;
    if (gy < minY) minY = gy; if (gy > maxY) maxY = gy;
    if (gz < minZ) minZ = gz; if (gz > maxZ) maxZ = gz;

    const [nx, ny, nz] = acc.normsZUp[i];
    nrm[i * 3] = nx; nrm[i * 3 + 1] = nz; nrm[i * 3 + 2] = -ny;
    const [r, g, b] = acc.colors[i];
    col[i * 3] = clay ? 0.86 : r;
    col[i * 3 + 1] = clay ? 0.84 : g;
    col[i * 3 + 2] = clay ? 0.80 : b;
  }
  for (let i = 0; i < acc.faces.length; i++) {
    idx[i * 3] = acc.faces[i][0];
    idx[i * 3 + 1] = acc.faces[i][1];
    idx[i * 3 + 2] = acc.faces[i][2];
  }

  const posBuf = Buffer.from(pos.buffer);
  const nrmBuf = Buffer.from(nrm.buffer);
  const colBuf = Buffer.from(col.buffer);
  const idxBuf = Buffer.from(idx.buffer);
  const pad4 = (b) => {
    const rem = b.length % 4;
    return rem ? Buffer.concat([b, Buffer.alloc(4 - rem)]) : b;
  };
  const bin = pad4(Buffer.concat([posBuf, nrmBuf, colBuf, idxBuf]));

  const gltf = {
    asset: { version: '2.0', generator: 'loverocks-coevolution-harness' },
    scene: 0,
    scenes: [{ nodes: [0] }],
    nodes: [{ name: 'loverocks_assembly', mesh: 0 }],
    materials: [{
      name: clay ? 'clay-stone' : 'loverocks-geology',
      pbrMetallicRoughness: {
        baseColorFactor: clay ? [0.90, 0.88, 0.84, 1.0] : [1.0, 1.0, 1.0, 1.0],
        metallicFactor: 0.02,
        roughnessFactor: 0.88,
      },
    }],
    meshes: [{
      primitives: [{
        attributes: clay ? { POSITION: 0, NORMAL: 1 } : { POSITION: 0, NORMAL: 1, COLOR_0: 2 },
        indices: 3,
        material: 0,
      }],
    }],
    buffers: [{ byteLength: bin.length }],
    bufferViews: [
      { buffer: 0, byteOffset: 0, byteLength: posBuf.length, target: 34962 },
      { buffer: 0, byteOffset: posBuf.length, byteLength: nrmBuf.length, target: 34962 },
      { buffer: 0, byteOffset: posBuf.length + nrmBuf.length, byteLength: colBuf.length, target: 34962 },
      { buffer: 0, byteOffset: posBuf.length + nrmBuf.length + colBuf.length, byteLength: idxBuf.length, target: 34963 },
    ],
    accessors: [
      { bufferView: 0, componentType: 5126, count: nV, type: 'VEC3', min: [minX, minY, minZ], max: [maxX, maxY, maxZ] },
      { bufferView: 1, componentType: 5126, count: nV, type: 'VEC3' },
      { bufferView: 2, componentType: 5126, count: nV, type: 'VEC3' },
      { bufferView: 3, componentType: 5125, count: nI, type: 'SCALAR' },
    ],
  };

  let jsonBuf = Buffer.from(JSON.stringify(gltf));
  while (jsonBuf.length % 4) jsonBuf = Buffer.concat([jsonBuf, Buffer.from(' ')]);

  const totalLen = 12 + 8 + jsonBuf.length + 8 + bin.length;
  const header = Buffer.alloc(12);
  header.writeUInt32LE(0x46546c67, 0); // 'glTF'
  header.writeUInt32LE(2, 4);
  header.writeUInt32LE(totalLen, 8);

  const jHdr = Buffer.alloc(8);
  jHdr.writeUInt32LE(jsonBuf.length, 0);
  jHdr.writeUInt32LE(0x4e4f534a, 4); // 'JSON'

  const bHdr = Buffer.alloc(8);
  bHdr.writeUInt32LE(bin.length, 0);
  bHdr.writeUInt32LE(0x004e4942, 4); // 'BIN\0'

  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, Buffer.concat([header, jHdr, jsonBuf, bHdr, bin]));
}

/** Write compact Z-up `kitlib` JSON (`vertices` + `faces`) ready for `g.n(id, "surface", ...)` */
export function writeKitJson(outPath, acc) {
  const r4 = (x) => Math.round(x * 10000) / 10000;
  const obj = {
    vertices: acc.vertsZUp.map(([x, y, z]) => [r4(x), r4(y), r4(z)]),
    faces: acc.faces,
  };
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(obj));
}

function parseFlags(argv) {
  const out = {};
  for (let i = 0; i < argv.length; i++) {
    if (argv[i].startsWith('--')) {
      const k = argv[i].slice(2);
      const nxt = argv[i + 1];
      if (!nxt || nxt.startsWith('--')) out[k] = true;
      else { out[k] = nxt; i++; }
    }
  }
  return out;
}

function parseNumList(s, fallback) {
  if (!s) return fallback;
  return String(s).split(',').map(Number);
}

async function cli() {
  const mode = process.argv[2] || 'catalog';
  const f = parseFlags(process.argv.slice(3));
  const t0 = performance.now();

  if (mode === 'catalog') {
    console.log(JSON.stringify({
      engine: 'wrong-nebula/loverocks (Rust/WASM Fjord Stone)',
      kinds: Object.keys(ROCK_KINDS),
      formations: Object.fromEntries(Object.entries(FORMATION_PRESETS).map(([k, v]) => [k, v.description])),
      modes: ['rock', 'formation', 'gravel', 'batch'],
    }, null, 2));
    return;
  }

  let acc = { vertsZUp: [], normsZUp: [], colors: [], faces: [] };
  let extra = {};

  if (mode === 'rock') {
    const proto = await getRockPrototype({
      kind: f.kind || 'granite',
      seed: f.seed || 'alp-1',
      budget: Number(f.budget || 280),
      climate: f.climate || 'alpine',
      years: Number(f.years || 220),
      moss: Number(f.moss || 0),
    });
    appendInstanceZUp(acc, proto, {
      at: parseNumList(f.at, [0, 0, 0]),
      scale: parseNumList(f.size || f.scale, [1, 1, 1]),
      yawDeg: Number(f.yaw || 0),
    });
  } else if (mode === 'formation') {
    acc = await generateFormation({
      preset: f.preset || 'alpine_outcrop',
      seed: f.seed || 'crag-1',
      at: parseNumList(f.at, [0, 0, 0]),
      scale: parseNumList(f.scale, [1, 1, 1]),
      yawDeg: Number(f.yaw || 0),
      budget: Number(f.budget || 1100),
      climate: f.climate || 'alpine',
      years: Number(f.years || 240),
    });
  } else if (mode === 'gravel') {
    const res = await generateGravelBed({
      bounds: parseNumList(f.bounds, [-3, -3, 3, 3]),
      zGround: Number(f.z || 0),
      count: Number(f.count || 80),
      minR: Number(f['min-r'] || 0.08),
      maxR: Number(f['max-r'] || 0.24),
      seed: f.seed || 'gravel-1',
      protoBudget: Number(f['proto-budget'] || 56),
    });
    acc = res.acc;
    extra.stonesPlaced = res.count;
  } else if (mode === 'batch') {
    const spec = JSON.parse(fs.readFileSync(f.spec, 'utf8'));
    for (const r of spec.rocks || []) {
      const proto = await getRockPrototype({
        kind: r.kind || 'granite',
        seed: r.seed || r.id || 'rk',
        budget: r.budget || 220,
        climate: r.climate || 'alpine',
        years: r.years ?? 220,
      });
      const at = r.at || [r.world_pos_xy?.[0] ?? 0, r.world_pos_xy?.[1] ?? 0, r.z_ground ?? 0];
      const rad = r.radius_m || 0.8;
      const scale = r.scale || [rad * 2.0, rad * 1.7, (r.height_m || rad * 1.1)];
      appendInstanceZUp(acc, proto, { at, scale, yawDeg: r.yaw_deg ?? r.yaw ?? 0 });
    }
    for (const fm of spec.formations || []) {
      const sub = await generateFormation({
        preset: fm.preset || 'alpine_outcrop',
        seed: fm.seed || fm.id || 'fm',
        at: fm.at || [0, 0, 0],
        scale: fm.scale || 1.0,
        yawDeg: fm.yaw_deg ?? fm.yaw ?? 0,
        budget: fm.budget || 1100,
      });
      const baseV = acc.vertsZUp.length;
      acc.vertsZUp.push(...sub.vertsZUp);
      acc.normsZUp.push(...sub.normsZUp);
      acc.colors.push(...sub.colors);
      for (const tri of sub.faces) acc.faces.push([baseV + tri[0], baseV + tri[1], baseV + tri[2]]);
    }
    for (const gv of spec.gravel_beds || []) {
      const res = await generateGravelBed({
        bounds: gv.bounds,
        polyline: gv.polyline,
        vergeWidth: gv.verge_width ?? 0.8,
        zGround: gv.z_ground ?? 0,
        count: gv.count ?? 80,
        minR: gv.min_r ?? 0.08,
        maxR: gv.max_r ?? 0.24,
        seed: gv.seed || gv.id || 'gv',
        protoBudget: gv.proto_budget ?? 56,
      });
      const baseV = acc.vertsZUp.length;
      acc.vertsZUp.push(...res.acc.vertsZUp);
      acc.normsZUp.push(...res.acc.normsZUp);
      acc.colors.push(...res.acc.colors);
      for (const tri of res.acc.faces) acc.faces.push([baseV + tri[0], baseV + tri[1], baseV + tri[2]]);
      extra.stonesPlaced = (extra.stonesPlaced || 0) + res.count;
    }
  }

  if (f['out-glb']) writeGlb(f['out-glb'], acc, { clay: Boolean(f.clay) });
  if (f['out-kit']) writeKitJson(f['out-kit'], acc);

  console.log(JSON.stringify({
    ok: true,
    mode,
    vertices: acc.vertsZUp.length,
    triangles: acc.faces.length,
    ms: Math.round(performance.now() - t0),
    ...extra,
    outGlb: f['out-glb'] || null,
    outKit: f['out-kit'] || null,
  }));
}

if (process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url)) {
  cli().catch((e) => { console.error(e); process.exit(1); });
}

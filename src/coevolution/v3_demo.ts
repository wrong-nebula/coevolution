/**
 * Co-Evolution v3 tech demo: the loop on the chapel, from the blockout through every step.
 *
 * Generations that still have geometry on disk play live in 3D as clay with a light wireframe; textured
 * results are shown as the run's own static renders. When `demo.json` carries a `previous` block (an
 * earlier run whose 3D files are gone), its progression sheet and final stills close the video, labelled
 * as that run.
 *
 * Deterministic: everything on screen is a function of `setTime(t)`, so `coevolution/render_v3_demo.mjs`
 * can step it frame by frame. All numbers in captions come from `<run>/demo/demo.json`
 * (written by `coevolution/make_v3_demo_assets.py` from the runs' own state and manifests).
 *
 *   /coevolution-v3-demo.html?run=/coevolution-chapel-v3-klein
 */
import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

// `window.demoEngine` is declared by tech_demo.ts ({ ready, duration, setTime }); load errors go to `demoError`.
declare global {
  interface Window {
    demoError?: string;
  }
}

interface GenFacts {
  gen: number;
  triangles: number | null;
  details: number | null;
  physicsScore: number | null;
  bellFreeSpin: boolean | null;
  sculptTurns: number;
  sculptCostUsd: number;
  paintCostUsd: number;
  registration: number | null;
  registrationAligned: number | null;
  noiseFloorMm: number | null;
  proposals: number;
  tier1: number | null;
  tier2: number | null;
  hasTurns: boolean;
  hasXray: boolean;
  complete?: boolean;
  bellContacts?: number | null;
  bellRotationDeg?: number | null;
  clipCounts?: { buriedOrDuplicate?: number | null; crossMaterialClips?: number | null; sameMaterialClips?: number | null };
  hasPaint?: boolean;
  note?: string;
  turnFrames: { file: string; turn: number }[];
  codeAdded: string[];
}
interface DemoFacts {
  paintModel: string | null;
  totalCostUsd: number;
  gens: GenFacts[];
  gen0Registration: { id: string; score: number | null; aligned: number | null }[];
  hasDeltaGrid: boolean;
  cameras: { id: string; position: number[]; target: number[]; fov: number }[];
  timing: { totalMinutes?: number | null };
  sculptModel?: string;
  bakeFixedRow?: string;
  previous?: Previous;
}
interface PrevGen { gen: number; triangles: number | null; details: number | null; physicsScore: number | null; bellFreeSpin: boolean | null; sculptTurns: number; sculptCostUsd: number }
interface Previous {
  label: string;
  totalCostUsd: number;
  costLowerBound?: boolean;   // the run state missed some sculptor spend and that run's real total is unknown
  perGenSpendExact?: boolean;
  gens: PrevGen[];
  sheet?: { file: string; w: number; h: number; x0: number; step: number; cell: number; topY: number; botY: number };
  final?: { file: string; w: number; h: number; split: number };
}

const qs = new URLSearchParams(location.search);
const RUN = (qs.get('run') || '/coevolution-chapel-v3-klein').replace(/\/$/, '');
const W = window.innerWidth || 1920;
const H = window.innerHeight || 1080;

// ── renderer / scene ─────────────────────────────────────────────────────────
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(W, H, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.02;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
renderer.localClippingEnabled = true;
document.body.prepend(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#131519');
scene.fog = new THREE.Fog('#131519', 46, 90);
const camera = new THREE.PerspectiveCamera(36, W / H, 0.1, 300);

scene.add(new THREE.HemisphereLight('#eef2f8', '#24272d', 0.95));
const key = new THREE.DirectionalLight('#fff6ea', 2.1);
key.position.set(14, 24, 16);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
Object.assign(key.shadow.camera, { left: -14, right: 14, top: 18, bottom: -6, near: 1, far: 70 });
key.shadow.bias = -0.0004;
scene.add(key);
const rim = new THREE.DirectionalLight('#b8cde8', 0.9);
rim.position.set(-16, 12, -14);
scene.add(rim);

const floor = new THREE.Mesh(
  new THREE.CircleGeometry(40, 96).rotateX(-Math.PI / 2),
  new THREE.MeshStandardMaterial({ color: '#1b1e23', roughness: 0.96, metalness: 0 }),
);
floor.receiveShadow = true;
floor.position.y = -0.01;
scene.add(floor);

// scan ring that rides the clipping plane during a generation change
const ring = new THREE.Mesh(
  new THREE.RingGeometry(7.6, 7.75, 128).rotateX(-Math.PI / 2),
  new THREE.MeshBasicMaterial({ color: '#7dd3fc', transparent: true, opacity: 0, side: THREE.DoubleSide, depthWrite: false }),
);
scene.add(ring);

// clipping planes: `below` keeps y <= h (incoming model), `above` keeps y >= h (outgoing model)
const below = new THREE.Plane(new THREE.Vector3(0, -1, 0), 0);
const above = new THREE.Plane(new THREE.Vector3(0, 1, 0), 0);

function clayMaterial(orig: THREE.Material): THREE.MeshStandardMaterial {
  const n = (orig.name || '').toLowerCase();
  let color = '#d6d1c8';
  let rough = 0.9;
  let metal = 0.0;
  if (n.includes('glass')) return new THREE.MeshStandardMaterial({ color: '#56636f', roughness: 0.15, metalness: 0.1, transparent: true, opacity: 0.6 });
  if (n.includes('slate') || n.includes('roof')) color = '#7f858e';
  else if (n.includes('timber') || n.includes('wood')) color = '#a79684';
  else if (n.includes('iron') || n.includes('steel') || n.includes('black')) { color = '#6c7178'; rough = 0.5; metal = 0.4; }
  else if (n.includes('bronze') || n.includes('brass') || n.includes('copper')) { color = '#a0865e'; rough = 0.45; metal = 0.55; }
  else if (n.includes('chipped')) color = '#a9a49b';
  // pushed back a little so the wireframe drawn on top never z-fights with it
  return new THREE.MeshStandardMaterial({ color, roughness: rough, metalness: metal, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
}

interface ModelEntry { root: THREE.Object3D; mats: THREE.Material[] }
const clay: ModelEntry[] = [];
const loader = new GLTFLoader();

// clay with a subtle triangle wireframe: the mesh density each generation adds stays readable
async function loadModel(url: string): Promise<ModelEntry> {
  const gltf = await loader.loadAsync(url);
  const mats: THREE.Material[] = [];
  const wire = new THREE.LineBasicMaterial({ color: '#23262c', transparent: true, opacity: 0.2, depthWrite: false });
  wire.clippingPlanes = [];
  mats.push(wire);
  const meshes: THREE.Mesh[] = [];
  gltf.scene.traverse((o) => {
    if ((o as THREE.Mesh).isMesh) meshes.push(o as THREE.Mesh);
  });
  for (const m of meshes) {
    m.castShadow = true;
    m.receiveShadow = true;
    const src = Array.isArray(m.material) ? m.material : [m.material];
    const out = src.map((mat) => {
      const mm = clayMaterial(mat);
      mm.clippingPlanes = [];
      mats.push(mm);
      return mm;
    });
    m.material = Array.isArray(m.material) ? out : out[0];
    if (!out.some((mm) => mm.transparent)) m.add(new THREE.LineSegments(new THREE.WireframeGeometry(m.geometry), wire));
  }
  gltf.scene.visible = false;
  scene.add(gltf.scene);
  return { root: gltf.scene, mats };
}

function show(e: ModelEntry | undefined, clip: THREE.Plane | null) {
  if (!e) return;
  e.root.visible = true;
  for (const m of e.mats) {
    const want = clip ? [clip] : [];
    if (m.clippingPlanes?.length !== want.length || m.clippingPlanes[0] !== want[0]) {
      m.clippingPlanes = want;
      m.needsUpdate = true;
    }
  }
}

// camera rig frusta (the four calibrated capture cameras)
const rigGroup = new THREE.Group();
scene.add(rigGroup);
const rigMat = new THREE.LineBasicMaterial({ color: '#7dd3fc', transparent: true, opacity: 0 });
function buildRig(cams: DemoFacts['cameras']) {
  for (const c of cams) {
    const p = new THREE.Vector3(...(c.position as [number, number, number]));
    const tg = new THREE.Vector3(...(c.target as [number, number, number]));
    const f = tg.clone().sub(p).normalize();
    const r = new THREE.Vector3().crossVectors(f, new THREE.Vector3(0, 1, 0)).normalize();
    const u = new THREE.Vector3().crossVectors(r, f).normalize();
    const d = 3.0;
    const hh = Math.tan(THREE.MathUtils.degToRad(c.fov / 2)) * d;
    const cn = [[-1, -1], [1, -1], [1, 1], [-1, 1]].map(([a, b]) => p.clone().addScaledVector(f, d).addScaledVector(r, a * hh).addScaledVector(u, b * hh));
    const pts: THREE.Vector3[] = [];
    for (let i = 0; i < 4; i++) pts.push(p, cn[i], cn[i], cn[(i + 1) % 4]);
    const ray = [p, p.clone().addScaledVector(tg.clone().sub(p), 0.92)];
    rigGroup.add(new THREE.LineSegments(new THREE.BufferGeometry().setFromPoints([...pts, ...ray]), rigMat));
  }
}

// ── DOM overlays ─────────────────────────────────────────────────────────────
const $ = (id: string) => document.getElementById(id)!;
const capEl = $('caption'), capKicker = $('cap-kicker'), capTitle = $('cap-title'), fadeEl = $('fade'), hud = $('hud');
const panel = $('panel'), plabel = $('plabel'), inset = $('inset'), insetLabel = $('inset-label'), codeEl = $('code');
const dimEl = $('dim'), hlEl = $('hl');
// image slots are created here (filled per frame) so the page never ships empty <img> tags
function slot(parent: HTMLElement, alt: string): HTMLImageElement {
  const im = document.createElement('img');
  im.alt = alt;
  im.style.visibility = 'hidden';
  parent.insertBefore(im, parent.firstChild);
  return im;
}
const pb = slot(panel, 'painted result');
const pa = slot(panel, 'pipeline stage');
const insetImg = slot(inset, 'paint target');
const imgCache = new Map<string, HTMLImageElement>();
async function preload(url: string) {
  const im = new Image();
  im.src = url;
  try {
    await im.decode();
    imgCache.set(url, im);
  } catch {
    /* missing optional asset: its beat is skipped */
  }
}
function setImg(el: HTMLImageElement, url: string | null) {
  const want = url && imgCache.has(url) ? url : '';
  if (el.dataset.src !== want) {
    el.dataset.src = want;
    if (want) el.src = want;
    else el.removeAttribute('src');
    el.style.visibility = want ? 'visible' : 'hidden';
  }
}

// ── timeline ─────────────────────────────────────────────────────────────────
const clamp01 = (x: number) => Math.max(0, Math.min(1, x));
const smooth = (a: number, b: number, x: number) => { const t = clamp01((x - a) / (b - a)); return t * t * (3 - 2 * t); };
const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
const fmt = (n: number | null | undefined) => (n == null ? '–' : n.toLocaleString('en-US'));
const usd = (n: number) => `$${n.toFixed(n < 1 ? 3 : 2)}`;
const pct = (x: number | null | undefined) => (x == null ? '–' : `${Math.round(x * 100)}%`);

interface Beat { t0: number; t1: number; kicker: string; title: string }
interface PanelBeat {
  t0: number; t1: number; a: string; b?: string; wipe?: number[]; label: string; code?: string[]; frames?: { url: string; turn: number }[];
  wide?: boolean;                                              // full-width still at the image's own aspect; the 3D scene dims behind it
  hl?: (t: number) => [number, number, number, number] | null; // highlight box in image pixels
}
interface CamKey { t: number; az: number; el: number; dist: number }
let camKeys: CamKey[] = [{ t: 0, az: 30, el: 17, dist: 27 }];
let DURATION = 90;
let beats: Beat[] = [];
let panels: PanelBeat[] = [];
let insets: PanelBeat[] = [];
let genAt: (t: number) => { from: number; to: number; u: number } = () => ({ from: 0, to: 0, u: 1 });
let hudAt: (t: number) => string = () => '';
let rigAt: (t: number) => number = () => 0;
let modelTop = 13.5;

function buildTimeline(d: DemoFacts) {
  const g = d.gens;
  const last = g.length - 1;
  const g0 = g[0];
  const g1 = g[1];
  const prev = d.previous;
  const pLast = prev ? prev.gens.length - 1 : 0;
  const model = (d.paintModel || '').replace(/-mv-2x2-grid$/, '').split('/').pop() || 'painter';
  const modelName = model.includes('klein') ? 'FLUX 3 Klein' : model.includes('seedream') ? 'Seedream' : model;
  const runName = modelName.replace(/^FLUX 3 /, '');
  const reg = d.gen0Registration.filter((r) => r.score != null);
  const regAs = reg.length ? reg.reduce((s, r) => s + (r.score as number), 0) / reg.length : null;
  const regAl = reg.length ? reg.reduce((s, r) => s + (r.aligned as number), 0) / reg.length : null;
  const R = `${RUN}/demo`;
  const V0 = `${RUN}/gen0/views`;
  const g2 = (k: number) => String(k).padStart(2, '0');
  const clips = (x?: GenFacts) => {
    const c = x?.clipCounts;
    return c ? `${c.buriedOrDuplicate ?? '–'} buried · ${c.crossMaterialClips ?? '–'} cross-material clips · ${c.sameMaterialClips ?? '–'} same-material clips` : 'CoACD hulls audited';
  };

  // acts (seconds)
  const A = { title: 0, capture: 5.5, paint: 11.5, reg: 17.5, depth: 22.5, props: 28, bake: 33.5, sculpt: 38.5, phys: 47, stop: 51.5, prev: 56, fin: 0, end: 0 };
  const intro = 3.6;
  const per = 4.2;
  const showPrev = Boolean(prev?.sheet && imgCache.has(`${R}/${prev.sheet.file}`));
  const showFinal = Boolean(prev?.final && imgCache.has(`${R}/${prev.final.file}`));
  A.fin = showPrev ? A.prev + intro + per * Math.max(0, pLast - 1) : A.prev;
  A.end = A.fin + (showFinal ? 8 : 0);
  DURATION = A.end + 7;
  const stopped = g1 && !g1.complete;

  beats = [
    { t0: 0.6, t1: 5.2, kicker: 'Co-Evolution v3 · Grisons alpine chapel', title: `From a ${fmt(g0.triangles)}-triangle blockout, one generation at a time` },
    { t0: A.capture + 0.2, t1: A.paint - 0.2, kicker: 'Step 1 · calibrated capture', title: 'Four corner views with exact depth, normal and material buffers' },
    { t0: A.paint + 0.2, t1: A.reg - 0.2, kicker: `Step 2 · ${modelName}`, title: `All four views painted in one 2×2 grid · ${usd(g0.paintCostUsd)}` },
    { t0: A.reg + 0.2, t1: A.depth - 0.2, kicker: 'Step 3 · paint registration', title: `Silhouette on painted edges: ${pct(regAs)} as painted → ${pct(regAl)} after the snap` },
    { t0: A.depth + 0.2, t1: A.props - 0.2, kicker: 'Step 4 · MapAnything multi-view depth', title: `Painted surface vs blockout, in metres · noise floor ${g0.noiseFloorMm != null ? Math.round(g0.noiseFloorMm / 10) + ' cm' : '–'}` },
    { t0: A.props + 0.2, t1: A.bake - 0.2, kicker: 'Step 5 · design proposals', title: `${g0.proposals} proposals · ${g0.tier2 ?? 0} structural, ${g0.tier1 ?? 0} surface relief` },
    { t0: A.bake + 0.2, t1: A.sculpt - 0.2, kicker: 'Step 6 · bake', title: 'Registered, confidence-weighted projection onto the CAD mesh · seams matched, ghosts rejected' },
  ];
  if (g1) {
    beats.push(
      { t0: A.sculpt + 0.2, t1: A.sculpt + 4.6, kicker: `Step 7 · sculptor agent${d.sculptModel ? ' · ' + d.sculptModel : ''}`, title: `Edits the parametric kitlib code · ${g1.sculptTurns} turns · ${usd(g1.sculptCostUsd)}` },
      { t0: A.sculpt + 4.8, t1: A.phys - 0.2, kicker: `Gen 01 · ${fmt(g1.triangles)} triangles`, title: g1.note || `${fmt(g1.details)} surface details on the new geometry` },
      {
        t0: A.phys + 0.2, t1: A.stop - 0.2, kicker: `Step 8 · MuJoCo 4.0 + CoACD · ${g1.physicsScore ?? '–'} / 100`,
        title: g1.bellFreeSpin === false ? `No part clips another, but the bell is jammed: ${g1.bellContacts ?? '?'} contacts, it turns only ${g1.bellRotationDeg ?? '?'}°` : 'No part clips another · the bell swings free',
      },
    );
    if (stopped) beats.push({ t0: A.stop + 0.2, t1: A.prev - 0.4, kicker: `${runName} run · stopped after gen 1`, title: `Gen 1 was painted (${usd(g1.paintCostUsd)}), then the API account ran out of credit · ${usd(d.totalCostUsd)} spent` });
  }
  if (showPrev && prev) {
    beats.push({ t0: A.prev + 0.3, t1: A.prev + intro - 0.15, kicker: `${prev.label} · same loop`, title: `Generations 0 → ${pLast}, from that run's own renders · geometry above, paint below` });
    for (let k = 2; k <= pLast; k++) {
      const t0 = A.prev + intro + per * (k - 2);
      const pg = prev.gens[k];
      const spend = prev.perGenSpendExact ? ` · ${pg.sculptTurns} sculptor turns · ${usd(pg.sculptCostUsd)}` : '';
      beats.push({ t0: t0 + 0.6, t1: t0 + per - 0.15, kicker: `${prev.label} · gen ${g2(k)}`, title: `${fmt(pg.triangles)} triangles · ${fmt(pg.details)} relief details${spend} · physics ${pg.physicsScore ?? '–'}/100${pg.bellFreeSpin ? ' · bell swings free' : ''}` });
    }
  }
  if (showFinal && prev) {
    const pg = prev.gens[pLast];
    beats.push({ t0: A.fin + 0.4, t1: A.end - 0.3, kicker: `${prev.label} · gen ${g2(pLast)}`, title: `Final paint and its collision hulls · ${fmt(pg.triangles)} triangles · ${fmt(pg.details)} relief details · physics ${pg.physicsScore ?? '–'}/100` });
  }
  beats.push({
    t0: A.end + 0.3, t1: DURATION - 0.4, kicker: prev ? `Zero → gen ${pLast} · two runs, one loop` : `Zero → gen ${last}`,
    title: prev ? `${runName}: gen 0 → ${last} for ${usd(d.totalCostUsd)} · ${prev.label.replace(/^earlier /, '')}: gen 0 → ${pLast} for ${prev.costLowerBound ? 'at least ' : ''}${usd(prev.totalCostUsd)}` : `${usd(d.totalCostUsd)} of API calls · ${modelName} + MapAnything + kitlib`,
  });

  // the earlier run's sheet: one highlight box that slides from gens 0-1 to each later generation
  let hlSheet: PanelBeat['hl'];
  if (prev?.sheet) {
    const sh = prev.sheet;
    const box = (k0: number, k1: number): [number, number, number, number] => [sh.x0 + k0 * sh.step - 6, 4, (k1 - k0) * sh.step + sh.cell + 12, sh.botY + sh.cell + 6 - 4];
    const states: { t: number; r: [number, number, number, number] }[] = [{ t: A.prev, r: box(0, 1) }];
    for (let k = 2; k <= pLast; k++) states.push({ t: A.prev + intro + per * (k - 2), r: box(k, k) });
    hlSheet = (t) => {
      let i = 0;
      while (i < states.length - 1 && t >= states[i + 1].t) i++;
      if (i === 0) return states[0].r;
      const u = smooth(states[i].t, states[i].t + 0.7, t);
      return states[i - 1].r.map((v, j) => lerp(v, states[i].r[j], u)) as [number, number, number, number];
    };
  }

  const allPanels: PanelBeat[] = [
    { t0: A.capture + 0.8, t1: A.paint + 0.0, a: `${V0}/mv_grid_input.png`, label: 'semantic-crease captures · 4 calibrated cameras' },
    { t0: A.paint, t1: A.reg, a: `${V0}/mv_grid_input.png`, b: `${V0}/mv_grid_painted.png`, wipe: [A.paint + 0.4, A.paint + 2.4], label: `${modelName} · one call for four views` },
    { t0: A.reg, t1: A.depth, a: `${R}/gen0_registration.png`, label: 'red: silhouette as painted · green: after the snap' },
    { t0: A.depth, t1: A.props, a: `${R}/gen0_delta_grid.png`, label: 'red: paint stands proud of the blockout · blue: recessed' },
    { t0: A.props, t1: A.props + 2.9, a: `${RUN}/gen0/proposals/proposals_sheet.png`, label: 'proposals on the painted views' },
    { t0: A.props + 2.9, t1: A.bake - 0.1, a: `${RUN}/gen0/proposals/visual_hull_sheet.png`, label: 'depth-fused visual hull · cyan: painted volume missing from the blockout' },
    { t0: A.bake + 0.25, t1: A.sculpt - 0.15, a: `${R}/${d.bakeFixedRow || 'bake_fixed_row.png'}`, wide: true, label: 'gen 0 · baked texture on the CAD mesh · static renders' },
    { t0: A.sculpt, t1: A.sculpt + 4.3, a: 'code', code: g1?.codeAdded || [], label: 'gen 1 · the agent edits the kitlib CAD script' },
    { t0: A.sculpt + 4.3, t1: A.phys, a: 'frames', frames: (g1?.turnFrames || []).map((f) => ({ url: `${R}/${f.file}`, turn: f.turn })), label: 'sculptor preview' },
    { t0: A.phys, t1: stopped ? A.stop : A.prev - 0.3, a: `${R}/gen1_xray.png`, label: `collision hulls in MuJoCo · ${clips(g1)}` },
    ...(stopped ? [{ t0: A.stop, t1: A.prev - 0.3, a: `${RUN}/gen1/views/mv_grid_painted.png`, label: `gen 1 · ${runName} paint · not baked: the run stopped here` }] : []),
    ...(showPrev && prev?.sheet ? [{ t0: A.prev, t1: A.fin - 0.25, a: `${R}/${prev.sheet.file}`, wide: true, hl: hlSheet, label: `${prev.label} · static renders · top: geometry after each sculptor pass · bottom: its paint` }] : []),
    ...(showFinal && prev?.final ? [{ t0: A.fin, t1: A.end - 0.3, a: `${R}/${prev.final.file}`, wide: true, label: `${prev.label} · gen ${pLast} · painted 2×2 grid | collision hulls in MuJoCo` }] : []),
  ];
  panels = allPanels.filter((p) => (p.code ? p.code.length > 0 : p.frames ? p.frames.some((f) => imgCache.has(f.url)) : imgCache.has(p.a)));

  // camera: front three-quarter for the explanation, a slow orbit while the stills play, a last turn for the end card
  camKeys = [
    { t: 0, az: 26, el: 15, dist: 27.5 }, { t: A.capture, az: 36, el: 17, dist: 29 }, { t: A.reg, az: 40, el: 17, dist: 29 },
    { t: A.props, az: 30, el: 18, dist: 29 }, { t: A.bake, az: 24, el: 15, dist: 25 }, { t: A.sculpt, az: 34, el: 15, dist: 26 },
    { t: A.sculpt + 4.6, az: 30, el: 14, dist: 27 }, { t: A.phys, az: 18, el: 13, dist: 27 }, { t: A.stop, az: 8, el: 14, dist: 26 },
    { t: A.prev, az: -14, el: 15, dist: 26 }, { t: A.end, az: -70, el: 16, dist: 26 }, { t: DURATION, az: 28, el: 17, dist: 25.5 },
  ];
  insets = [];

  genAt = (t) => (t < A.sculpt + 4.6 || last < 1 ? { from: 0, to: 0, u: 1 } : { from: 0, to: 1, u: smooth(A.sculpt + 4.6, A.sculpt + 6.2, t) });
  hudAt = (t) => {
    if (prev && showPrev && t >= A.prev - 0.2 && t < A.end) {
      let k = 1;
      for (let j = 2; j <= pLast; j++) if (t >= A.prev + intro + per * (j - 2) + 0.35) k = j;
      if (t >= A.fin) k = pLast;
      return `<span>${prev.label.toUpperCase()}</span><span>GEN <b>${k}</b> / ${pLast}</span><span>TRIANGLES <b>${fmt(prev.gens[k].triangles)}</b></span>`;
    }
    if (prev && t >= A.end) return `<span>${runName.toUpperCase()} RUN <b>${usd(d.totalCostUsd)}</b></span><span>${prev.label.toUpperCase()} <b>${prev.costLowerBound ? '≥ ' : ''}${usd(prev.totalCostUsd)}</b></span>`;
    const s = genAt(t);
    const shownGen = t < A.sculpt + 4.6 ? 0 : s.u > 0.5 ? s.to : s.from;
    let cost = g[0].paintCostUsd;
    for (let k = 1; k <= shownGen; k++) cost += g[k].sculptCostUsd + g[k].paintCostUsd;
    return `<span>${runName.toUpperCase()} RUN</span><span>GEN <b>${shownGen}</b></span><span>API <b>${usd(cost)}</b></span><span>TRIANGLES <b>${fmt(g[shownGen].triangles)}</b></span>`;
  };
  rigAt = (t) => smooth(A.capture, A.capture + 1.2, t) * (1 - smooth(A.reg - 0.5, A.reg + 0.5, t));
}

// camera: slow continuous orbit, closer when a panel is up, pulled back for the montage
function cameraAt(t: number, panelVis: number) {
  let i = 0;
  while (i < camKeys.length - 2 && t > camKeys[i + 1].t) i++;
  const k0 = camKeys[i];
  const k1 = camKeys[Math.min(i + 1, camKeys.length - 1)];
  const u = k1.t > k0.t ? smooth(k0.t, k1.t, t) : 1;
  const az = THREE.MathUtils.degToRad(lerp(k0.az, k1.az, u));
  const el = THREE.MathUtils.degToRad(lerp(k0.el, k1.el, u));
  const dist = lerp(k0.dist, k1.dist, u);
  const target = new THREE.Vector3(0.8, modelTop * 0.42, -0.2);
  camera.position.set(target.x + dist * Math.cos(el) * Math.sin(az), target.y + dist * Math.sin(el), target.z + dist * Math.cos(el) * Math.cos(az));
  camera.lookAt(target);
  // slide the 3D view left while a panel occupies the right half
  camera.setViewOffset(W, H, Math.round(W * 0.21 * panelVis), 0, W, H);
  camera.updateProjectionMatrix();
}

function beatAlpha(t: number, t0: number, t1: number, edge = 0.35) {
  return smooth(t0, t0 + edge, t) * (1 - smooth(t1 - edge, t1, t));
}

function setTime(t: number) {
  // panel
  let pv = 0;
  const p = panels.find((x) => t >= x.t0 && t < x.t1);
  if (p) {
    const first = panels[0] === p || panels[panels.indexOf(p) - 1].t1 < p.t0 - 0.01;
    const lastP = panels.indexOf(p) === panels.length - 1 || panels[panels.indexOf(p) + 1].t0 > p.t1 + 0.01;
    pv = (first ? smooth(p.t0, p.t0 + 0.5, t) : 1) * (lastP ? 1 - smooth(p.t1 - 0.5, p.t1, t) : 1);
    if (p.code) {
      setImg(pa, null);
      setImg(pb, null);
      codeEl.style.display = 'block';
      const shown = Math.max(1, Math.ceil(p.code.length * smooth(p.t0 + 0.2, p.t1 - 0.9, t)));
      const esc = (s: string) => s.replace(/&/g, '&amp;').replace(/</g, '&lt;');
      const ind = Math.min(...p.code.filter((l) => l.trim()).map((l) => l.length - l.trimStart().length));
      codeEl.innerHTML = p.code.map((l) => l.slice(ind)).slice(0, shown).map((l) => `<span class="${l.trim().startsWith('#') ? 'cmt' : 'add'}">+ ${esc(l)}</span>`).join('\n');
    } else if (p.frames) {
      codeEl.style.display = 'none';
      const fr = p.frames.filter((f) => imgCache.has(f.url));
      const idx = Math.min(fr.length - 1, Math.floor(clamp01((t - p.t0) / (p.t1 - p.t0 - 0.4)) * fr.length));
      setImg(pa, fr[idx].url);
      setImg(pb, null);
    } else {
      codeEl.style.display = 'none';
      setImg(pa, p.a);
      setImg(pb, p.b || null);
    }
    const w = p.wipe ? smooth(p.wipe[0], p.wipe[1], t) : 0;
    pb.style.clipPath = `inset(0 ${(100 * (1 - w)).toFixed(2)}% 0 0)`;
    // inner crossfade when consecutive panels swap images
    const inA = smooth(p.t0, p.t0 + 0.35, t);
    pa.style.opacity = String(first ? 1 : inA);
    plabel.textContent = p.frames ? `${p.label} · turn ${p.frames.filter((f) => imgCache.has(f.url))[Math.min(p.frames.filter((f) => imgCache.has(f.url)).length - 1, Math.floor(clamp01((t - p.t0) / (p.t1 - p.t0 - 0.4)) * p.frames.filter((f) => imgCache.has(f.url)).length))].turn}` : p.label;
  }
  // wide stills take the full width at their own aspect; square panels sit on the right
  const wideIm = p?.wide ? imgCache.get(p.a) : undefined;
  if (wideIm) {
    const iw = wideIm.naturalWidth, ih = wideIm.naturalHeight;
    let w = W - 128, h = (w * ih) / iw;
    if (h > 760) { h = 760; w = (h * iw) / ih; }
    Object.assign(panel.style, { left: `${Math.round((W - w) / 2)}px`, right: 'auto', top: `${Math.max(80, Math.round((H - 170 - h) / 2))}px`, width: `${Math.round(w)}px`, height: `${Math.round(h)}px` });
    const r = p?.hl ? p.hl(t) : null;
    if (r) {
      const sc = w / iw;
      Object.assign(hlEl.style, { display: 'block', left: `${(r[0] * sc).toFixed(1)}px`, top: `${(r[1] * sc).toFixed(1)}px`, width: `${(r[2] * sc).toFixed(1)}px`, height: `${(r[3] * sc).toFixed(1)}px` });
    } else hlEl.style.display = 'none';
  } else {
    Object.assign(panel.style, { left: '', right: '', top: '', width: '', height: '' });
    hlEl.style.display = 'none';
  }
  panel.style.opacity = String(pv);
  panel.style.transform = wideIm ? `translateY(${(1 - pv) * 24}px)` : `translateX(${(1 - pv) * 40}px)`;
  dimEl.style.opacity = String(wideIm ? 0.86 * pv : 0);

  const ins = insets.find((x) => t >= x.t0 && t < x.t1);
  const iv = ins ? beatAlpha(t, ins.t0, ins.t1, 0.4) : 0;
  if (ins) {
    setImg(insetImg, ins.a);
    insetLabel.textContent = ins.label;
  }
  inset.style.opacity = String(iv);

  cameraAt(t, wideIm ? 0 : pv);

  // models
  for (const e of clay) e.root.visible = false;
  const s = genAt(t);
  const yMin = -0.2;
  const yMax = modelTop + 0.6;
  const h = lerp(yMin, yMax, s.u);
  below.constant = h;
  above.constant = -h;
  const outgoing = clay[s.from];
  const incoming = clay[s.to];
  if (s.u <= 0.0001) show(outgoing, null);
  else if (s.u >= 0.9999) show(incoming, null);
  else {
    show(outgoing, above);
    show(incoming, below);
  }
  ring.position.y = h;
  (ring.material as THREE.MeshBasicMaterial).opacity = s.u > 0.0001 && s.u < 0.9999 ? 0.85 * Math.sin(Math.PI * s.u) : 0;

  rigMat.opacity = 0.9 * rigAt(t);
  rigGroup.visible = rigMat.opacity > 0.001;

  // captions + HUD
  const b = beats.find((x) => t >= x.t0 && t <= x.t1);
  capEl.style.opacity = b ? String(beatAlpha(t, b.t0, b.t1, 0.3)) : '0';
  if (b) {
    capKicker.textContent = b.kicker;
    capTitle.textContent = b.title;
  }
  hud.innerHTML = hudAt(t);
  hud.style.opacity = String(smooth(5.0, 6.0, t) * (1 - smooth(DURATION - 1.2, DURATION - 0.4, t)));
  fadeEl.style.opacity = String(Math.max(1 - smooth(0, 0.8, t), smooth(DURATION - 0.9, DURATION, t)));

  renderer.render(scene, camera);
}

async function init() {
  const d: DemoFacts = await (await fetch(`${RUN}/demo/demo.json`)).json();
  buildRig(d.cameras);
  const last = d.gens.length - 1;
  for (let k = 0; k <= last; k++) clay.push(await loadModel(`${RUN}/gen${k}/model.glb`));
  const box = new THREE.Box3().setFromObject(clay[last].root);
  modelTop = box.max.y;
  const urls = [
    `${RUN}/gen0/views/mv_grid_input.png`, `${RUN}/gen0/views/mv_grid_painted.png`, `${RUN}/demo/gen0_registration.png`,
    `${RUN}/demo/gen0_delta_grid.png`, `${RUN}/gen0/proposals/proposals_sheet.png`, `${RUN}/gen0/proposals/visual_hull_sheet.png`,
    `${RUN}/demo/gen1_xray.png`, `${RUN}/gen1/views/mv_grid_painted.png`, `${RUN}/demo/${d.bakeFixedRow || 'bake_fixed_row.png'}`,
    ...(d.previous?.sheet ? [`${RUN}/demo/${d.previous.sheet.file}`] : []),
    ...(d.previous?.final ? [`${RUN}/demo/${d.previous.final.file}`] : []),
    ...(d.gens[1]?.turnFrames || []).map((f) => `${RUN}/demo/${f.file}`),
  ];
  await Promise.all(urls.map(preload));
  buildTimeline(d);
  // compile every material once so the first frames are not slower than the rest
  for (const e of clay) e.root.visible = true;
  renderer.compile(scene, camera);
  setTime(0);
  window.demoEngine = { ready: true, duration: DURATION, setTime };
}

init().catch((err) => {
  console.error(err);
  window.demoError = String(err?.message || err);
});

import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { loadFastSdfGi, type FastSdfGiController } from './fast_sdf_gi';

declare global {
  interface Window {
    demoEngine?: {
      ready: boolean;
      duration: number;
      setTime: (t: number) => void;
    };
  }
}

const BASE = '/village-aerial';
const DURATION = 55.0;

const W = window.innerWidth || 1920;
const H = window.innerHeight || 1080;

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  preserveDrawingBuffer: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(1);
renderer.setSize(W, H, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.06;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const BG_DAY = new THREE.Color('#d8dce2');
const BG_SPLAT = new THREE.Color('#13161b');
scene.background = BG_DAY.clone();
scene.fog = new THREE.Fog('#d8dce2', 52, 135);

const camera = new THREE.PerspectiveCamera(40, W / H, 0.12, 220);

const hemiLight = new THREE.HemisphereLight('#f2f6fc', '#b4aea4', 0.82);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight('#fff6e8', 1.85);
keyLight.position.set(22, 32, 18);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 4;
keyLight.shadow.camera.far = 110;
const sc = 26.0;
keyLight.shadow.camera.left = -sc;
keyLight.shadow.camera.right = sc;
keyLight.shadow.camera.top = sc;
keyLight.shadow.camera.bottom = -sc;
keyLight.shadow.bias = -0.00025;
keyLight.shadow.normalBias = 0.05;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight('#d4e3f6', 0.48);
fillLight.position.set(-24, 18, -16);
scene.add(fillLight);

const interiorLights: THREE.PointLight[] = [
  (() => { const l = new THREE.PointLight('#ffebd2', 1.85, 12, 1.5); l.position.set(-8.5, 4.4, -11.5); return l; })(),
  (() => { const l = new THREE.PointLight('#ffe2bd', 2.45, 12, 1.5); l.position.set(9.5, 3.0, -2.5); return l; })(),
  (() => { const l = new THREE.PointLight('#ffedd8', 1.95, 10, 1.5); l.position.set(-10.0, 2.0, 5.5); return l; })(),
  (() => { const l = new THREE.PointLight('#ffedd8', 2.15, 11, 1.5); l.position.set(7.5, 4.9, -16.0); return l; })(),
];
for (const il of interiorLights) scene.add(il);

// ── Shared Scan-Plane Uniforms ──
const scanUniforms = {
  uScanDir: { value: new THREE.Vector3(0, 1, 0) },
  uScanDist: { value: 999.0 },
  uScanBand: { value: 0.55 },
  uScanGlow: { value: 0.0 },
  uScanColor: { value: new THREE.Color('#7be0ff') },
};

function makeClayMat(color: string, clipSide: 'none' | 'keepNeg' | 'keepPos', isGlass = false): THREE.MeshStandardMaterial {
  const mat = isGlass
    ? new THREE.MeshStandardMaterial({
        color: '#465260',
        roughness: 0.22,
        metalness: 0.12,
        transparent: true,
        opacity: 0.42,
        side: THREE.DoubleSide,
      })
    : new THREE.MeshStandardMaterial({
        color,
        roughness: 0.87,
        metalness: 0.02,
      });

  if (clipSide !== 'none') {
    mat.customProgramCacheKey = () => `vil-scan-${clipSide}-${isGlass ? 'g' : 's'}`;
    mat.onBeforeCompile = (shader) => {
      Object.assign(shader.uniforms, scanUniforms);
      shader.vertexShader = shader.vertexShader
        .replace('#include <common>', '#include <common>\nvarying vec3 vVilWP;')
        .replace('#include <worldpos_vertex>', '#include <worldpos_vertex>\nvVilWP = (modelMatrix * vec4(transformed, 1.0)).xyz;');
      const cmp = clipSide === 'keepNeg' ? 'if (scanS > 0.0) discard;' : 'if (scanS < 0.0) discard;';
      shader.fragmentShader = shader.fragmentShader
        .replace(
          '#include <common>',
          `#include <common>
varying vec3 vVilWP;
uniform vec3 uScanDir;
uniform float uScanDist;
uniform float uScanBand;
uniform float uScanGlow;
uniform vec3 uScanColor;`,
        )
        .replace(
          '#include <opaque_fragment>',
          `float scanS = dot(vVilWP, uScanDir) - uScanDist;
${cmp}
if (uScanGlow > 0.001) {
  float band = exp(-pow(scanS / max(uScanBand, 0.02), 2.0));
  float razor = exp(-pow(scanS / 0.06, 2.0));
  outgoingLight += uScanColor * (band * 0.25 + razor * 1.15) * uScanGlow;
}
#include <opaque_fragment>`,
        );
    };
  }
  return mat;
}

interface ClaySet {
  main: THREE.MeshStandardMaterial;
  roof: THREE.MeshStandardMaterial;
  base: THREE.MeshStandardMaterial;
  road: THREE.MeshStandardMaterial;
  rock: THREE.MeshStandardMaterial;
  glass: THREE.MeshStandardMaterial;
}

function makeClaySet(clipSide: 'none' | 'keepNeg' | 'keepPos'): ClaySet {
  return {
    main: makeClayMat('#e9e4da', clipSide),
    roof: makeClayMat('#d2cdc4', clipSide),
    base: makeClayMat('#ddd8cf', clipSide),
    road: makeClayMat('#ccc7be', clipSide),
    rock: makeClayMat('#c5c0b7', clipSide),
    glass: makeClayMat('#465260', clipSide, true),
  };
}

const clayFull = makeClaySet('none');
const clayNeg = makeClaySet('keepNeg');
const clayPos = makeClaySet('keepPos');

function classifyMeshMat(mesh: THREE.Mesh): keyof ClaySet {
  const orig = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
  const nm = `${orig?.name || ''} ${mesh.name || ''}`.toLowerCase();
  if (nm.includes('glass') || nm.includes('glazing')) return 'glass';
  if (nm.includes('slate') || nm.includes('roof') || nm.includes('shingle')) return 'roof';
  if (nm.includes('road_cobble') || nm.includes('gravel') || nm.includes('kerb')) return 'road';
  if (nm.includes('rock') || nm.includes('loverocks') || nm.includes('boulder')) return 'rock';
  if (nm.includes('terrain') || nm.includes('pasture') || nm.includes('foundation')) return 'base';
  return 'main';
}

function applyClaySet(root: THREE.Object3D, set: ClaySet) {
  root.traverse((o) => {
    if (!(o as THREE.Mesh).isMesh) return;
    const m = o as THREE.Mesh;
    const k = (m.userData.clayKind as keyof ClaySet) || classifyMeshMat(m);
    m.userData.clayKind = k;
    m.material = set[k];
  });
}

// ── 2D Reference -> Detection Box Laser-Wipe Beats (Aerial + ALL 4 Interiors!) ──
interface RefBeat {
  id: string;
  rawUrl: string;
  detUrl: string;
  tStart: number;
  tWipe0: number;
  tWipe1: number;
  tFade0: number;
  tEnd: number;
}

const REF_BEATS: RefBeat[] = [
  {
    id: 'aerial',
    rawUrl: `${BASE}/sky_view.png`,
    detUrl: `${BASE}/sky_detected.png`,
    tStart: 0.0, tWipe0: 1.35, tWipe1: 2.50, tFade0: 3.10, tEnd: 3.85,
  },
  {
    id: 'chapel_int',
    rawUrl: `${BASE}/interiors/chapel/scene_input.png`,
    detUrl: `${BASE}/interiors/chapel/scene_detected.png`,
    tStart: 20.6, tWipe0: 21.35, tWipe1: 22.30, tFade0: 22.80, tEnd: 23.35,
  },
  {
    id: 'tavern_int',
    rawUrl: `${BASE}/interiors/tavern/scene_input.png`,
    detUrl: `${BASE}/interiors/tavern/scene_detected.png`,
    tStart: 29.2, tWipe0: 29.95, tWipe1: 30.85, tFade0: 31.35, tEnd: 31.90,
  },
  {
    id: 'granary_int',
    rawUrl: `${BASE}/interiors/granary/scene_input.png`,
    detUrl: `${BASE}/interiors/granary/scene_detected.png`,
    tStart: 37.2, tWipe0: 37.90, tWipe1: 38.75, tFade0: 39.20, tEnd: 39.70,
  },
  {
    id: 'barn_int',
    rawUrl: `${BASE}/interiors/barn/scene_input.png`,
    detUrl: `${BASE}/interiors/barn/scene_detected.png`,
    tStart: 43.3, tWipe0: 44.00, tWipe1: 44.85, tFade0: 45.30, tEnd: 45.80,
  },
];

// Preload all 10 2D images before ready=true so every single frame swap is 100% instantaneous!
function preloadImage(url: string): Promise<void> {
  return new Promise((resolve, reject) => {
    const im = new Image();
    im.onload = () => resolve();
    im.onerror = () => reject(new Error(`Failed to preload ${url}`));
    im.src = url;
  });
}

const gltfLoader = new GLTFLoader();
const plyLoader = new PLYLoader();
const genRoots: THREE.Group[] = [];
let splatPoints: THREE.Points | null = null;
let fastSdfGi: FastSdfGiController | null = null;

interface DoorEntry {
  id: string;
  building_id: string;
  base_yaw_rad: number;
  open_angle_rad: number;
  pivot: THREE.Group;
}
const doors: DoorEntry[] = [];
const doorsGroup = new THREE.Group();
scene.add(doorsGroup);

async function init() {
  // Preload all 2D reference & detection box sheets first
  await Promise.all(REF_BEATS.flatMap((b) => [preloadImage(b.rawUrl), preloadImage(b.detUrl)]));

  fastSdfGi = await loadFastSdfGi(`${BASE}/village_gen4_sdf.json`);
  for (const m of [clayFull.main, clayFull.roof, clayFull.base, clayFull.road, clayFull.rock]) {
    fastSdfGi.patchMaterial(m);
  }
  fastSdfGi.setSunDir(keyLight.position.clone().normalize());
  fastSdfGi.setEnabled(true);

  const plyGeo = await plyLoader.loadAsync(`${BASE}/sky_splat.ply`);
  splatPoints = new THREE.Points(
    plyGeo,
    new THREE.PointsMaterial({
      size: 0.24,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.96,
    }),
  );
  splatPoints.visible = false;
  scene.add(splatPoints);

  for (let g = 0; g <= 4; g++) {
    const gltf = await gltfLoader.loadAsync(`${BASE}/village_assembled_gen${g}.glb`);
    const grp = gltf.scene;
    grp.traverse((o) => {
      if (!(o as THREE.Mesh).isMesh) return;
      const m = o as THREE.Mesh;
      m.castShadow = true;
      m.receiveShadow = true;
      m.userData.clayKind = classifyMeshMat(m);
    });
    applyClaySet(grp, clayFull);
    grp.visible = false;
    scene.add(grp);
    genRoots.push(grp);
  }

  const dMan = await fetch(`${BASE}/doors_manifest.json`).then((r) => r.json());
  for (const d of dMan.doors) {
    const gltf = await gltfLoader.loadAsync(d.glb);
    const pivot = new THREE.Group();
    pivot.position.set(d.hinge_world_yup[0], d.hinge_world_yup[1], d.hinge_world_yup[2]);
    pivot.rotation.y = d.base_yaw_rad;
    gltf.scene.traverse((o) => {
      if (!(o as THREE.Mesh).isMesh) return;
      const m = o as THREE.Mesh;
      m.castShadow = true;
      m.receiveShadow = true;
      m.material = clayFull.main;
    });
    pivot.add(gltf.scene);
    doorsGroup.add(pivot);
    doors.push({
      id: d.id,
      building_id: d.building_id,
      base_yaw_rad: d.base_yaw_rad,
      open_angle_rad: d.open_angle_rad,
      pivot,
    });
  }
  doorsGroup.visible = false;

  setTime(0);
  window.demoEngine = { ready: true, duration: DURATION, setTime };
}

function clamp01(x: number) { return Math.max(0, Math.min(1, x)); }
function smoothstep(a: number, b: number, x: number) {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}
function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

interface ShotKey {
  t: number;
  pos: [number, number, number];
  tgt: [number, number, number];
  fov: number;
}

const SHOT_SEGMENTS: ShotKey[][] = [
  // Seg 0: 3D Depth Splats -> Exterior Evolution (Gen 0 -> Gen 4, 2.8s .. 20.6s)
  [
    { t: 2.8,  pos: [-1.8, 17.5, 27.5], tgt: [0.0, 1.8, -2.5],  fov: 38 },
    { t: 5.4,  pos: [-1.5, 20.0, 29.0], tgt: [0.5, 1.4, -2.5],  fov: 38 },
    { t: 9.0,  pos: [12.5, 16.5, 26.5], tgt: [0.2, 1.8, -2.0],  fov: 39 },
    { t: 12.8, pos: [-9.5, 12.2, 23.5], tgt: [0.6, 2.2, -2.5],  fov: 40 },
    { t: 16.8, pos: [-4.2,  5.6, 17.2], tgt: [1.0, 2.5, -4.0],  fov: 42 },
    { t: 20.5, pos: [ 1.2,  4.8, 10.5], tgt: [-3.5, 2.8, -6.5], fov: 44 },
  ],
  // Seg 1: Act 3A — Chapel (23.0s .. 29.1s: Door swings open -> glide inside past font & pews -> altar -> tilt up to trusses!)
  [
    { t: 22.8, pos: [-3.1, 3.25, -8.15], tgt: [-8.5, 3.05, -11.5], fov: 50 },
    { t: 25.0, pos: [-6.4, 3.22, -10.2], tgt: [-10.6, 2.95, -12.8], fov: 54 },
    { t: 27.2, pos: [-7.9, 3.20, -11.1], tgt: [-10.9, 2.90, -13.0], fov: 56 },
    { t: 29.1, pos: [-7.5, 3.25, -10.8], tgt: [-9.8, 5.55, -12.3],  fov: 60 },
  ],
  // Seg 2: Act 3B — Tavern (31.4s .. 37.1s: Door swings open -> tables -> stone hearth + cauldron + clock -> stocked hutch!)
  [
    { t: 31.3, pos: [3.4, 2.38,  0.10],  tgt: [8.6, 2.15, -3.4],  fov: 50 },
    { t: 33.4, pos: [6.8, 2.36, -2.20],  tgt: [10.6, 2.15, -4.6], fov: 55 },
    { t: 35.4, pos: [8.0, 2.38, -2.70],  tgt: [11.2, 2.20, -3.2], fov: 58 },
    { t: 37.1, pos: [7.8, 2.38, -2.40],  tgt: [10.2, 2.15, -0.4], fov: 58 },
  ],
  // Seg 3: Act 3C — Granary (39.2s .. 43.2s: West arch opens -> balance scale, scoop, sack-truck, 24-sided conformal barrels!)
  [
    { t: 39.1, pos: [-13.1, 1.28, 9.15], tgt: [-9.8, 1.00, 5.3],  fov: 50 },
    { t: 41.2, pos: [-10.7, 1.25, 6.25], tgt: [-8.6, 0.90, 4.3],  fov: 56 },
    { t: 43.2, pos: [-10.2, 1.28, 5.75], tgt: [-10.9, 0.72, 6.6], fov: 56 },
  ],
  // Seg 4: Act 3D — Barn (45.3s .. 49.3s: Paired double doors open -> spoked handcart, stalls, chopping block + axe, hayloft!)
  [
    { t: 45.2, pos: [5.25, 3.98, -9.9],  tgt: [7.5, 3.75, -16.0], fov: 52 },
    { t: 47.4, pos: [6.90, 3.95, -14.5], tgt: [7.9, 3.55, -18.8], fov: 58 },
    { t: 49.3, pos: [7.15, 4.05, -15.3], tgt: [8.6, 3.70, -17.5], fov: 60 },
  ],
  // Seg 5: Act 4 — Golden-Hour Fast-SDF-AO GI Grand Crane Finale (49.4s .. 55.0s)
  [
    { t: 49.4, pos: [-2.8,  7.5, 19.5], tgt: [0.5, 2.2, -3.5], fov: 40 },
    { t: 52.4, pos: [ 9.5, 16.5, 25.5], tgt: [0.2, 1.8, -2.5], fov: 38 },
    { t: 55.0, pos: [-1.5, 21.0, 30.0], tgt: [0.5, 1.4, -2.5], fov: 38 },
  ],
];

function evalShotCamera(t: number) {
  let seg = SHOT_SEGMENTS[0];
  for (const s of SHOT_SEGMENTS) {
    if (t >= s[0].t - 0.05) seg = s;
  }
  let i = 0;
  while (i < seg.length - 2 && t > seg[i + 1].t) i++;
  const a = seg[i];
  const b = seg[Math.min(seg.length - 1, i + 1)];
  const u = b.t > a.t ? smoothstep(a.t, b.t, t) : 0;
  camera.fov = lerp(a.fov, b.fov, u);
  camera.updateProjectionMatrix();
  camera.position.set(
    lerp(a.pos[0], b.pos[0], u),
    lerp(a.pos[1], b.pos[1], u),
    lerp(a.pos[2], b.pos[2], u),
  );
  camera.lookAt(
    lerp(a.tgt[0], b.tgt[0], u),
    lerp(a.tgt[1], b.tgt[1], u),
    lerp(a.tgt[2], b.tgt[2], u),
  );
  camera.updateMatrixWorld(true);
}

interface Trans { from: number; to: number; t0: number; t1: number; dir: [number, number, number]; d0: number; d1: number; }
const EXT_TRANS: Trans[] = [
  { from: 0, to: 1, t0: 7.1,  t1: 8.8,  dir: [0, 1, 0],  d0: -2.0,  d1: 11.5 },
  { from: 1, to: 2, t0: 10.6, t1: 12.2, dir: [1, 0, 0],  d0: -16.0, d1: 16.0 },
  { from: 2, to: 3, t0: 13.4, t1: 14.9, dir: [0, 1, 0],  d0: -1.5,  d1: 11.5 },
  { from: 3, to: 4, t0: 16.0, t1: 18.2, dir: [0, 0, -1], d0: -12.0, d1: 22.0 },
];

interface Cap { t0: number; t1: number; k: string; title: string; }
const CAPS: Cap[] = [
  { t0: 0.2,  t1: 1.4,  k: 'INPUT · SEEDREAM 5.5 DRONE PHOTOGRAPH',        title: 'Single 16:9 Aerial Village Overview' },
  { t0: 1.5,  t1: 3.3,  k: 'STEP 01 · FULL-SITE DECOMPOSITION',            title: '5 Buildings · Roads · Dry-Stone Walls · Fences · Rocks' },
  { t0: 3.5,  t1: 5.0,  k: 'STEP 02 · APPLE DEPTHPRO2-S',                  title: '65,853-Point 3D Metric Depth-Splat Scaffold' },
  { t0: 5.2,  t1: 7.0,  k: 'PHASE A · GEN 00 · WHOLE-SCENE MASSING',       title: 'LibreTerrain Hillside · Loverocks · Crowned Spline Path' },
  { t0: 7.2,  t1: 10.4, k: 'GEN 01 · HOLLOW SHELLS & BOOLEANS',            title: 'Through-Wall Arched Portals · Stairs · Overhanging Eaves' },
  { t0: 10.6, t1: 15.6, k: 'GEN 02 → 03 · ARCHITECTURAL CRAFT',            title: 'Bell Tower · Balconies · Shutters · Snow-Guards · Rocks' },
  { t0: 16.0, t1: 20.4, k: 'PHASE B · GEN 04 · 170,892 TRIS · FAST-SDF GI', title: 'Hand-Crafted Masonry · Clapboards · Board-and-Batten · Quoins' },

  { t0: 20.7, t1: 22.9, k: 'INTERIOR 01 · SEEDREAM + TWO-PASS DETECTION',  title: 'Chapel Nave · 27 Detected Elements (Pews, Altar, Pulpit)' },
  { t0: 23.2, t1: 28.9, k: 'INTERIOR 01 · ALPINE STONE CHAPEL · 100/100',  title: 'Hinged Portal · SDS Font · Altar · 5 Mitered King-Post Trusses' },

  { t0: 29.3, t1: 31.5, k: 'INTERIOR 02 · SEEDREAM + TWO-PASS DETECTION',  title: 'Chalet Tavern · 43 Detected Elements (32 Small Props)' },
  { t0: 31.8, t1: 36.9, k: 'INTERIOR 02 · CHALET TAVERN · 100/100',        title: 'Open Stone Hearth · 22 Hutch Props · Beer Keg · Chandelier' },

  { t0: 37.3, t1: 39.3, k: 'INTERIOR 03 · SEEDREAM + TWO-PASS DETECTION',  title: 'Stone Granary · 31 Detected Elements (Bins, Scale, Barrels)' },
  { t0: 39.5, t1: 43.0, k: 'INTERIOR 03 · STONE GRANARY · 100/100',        title: 'Conformal 24-Sided Barrels · Balance Scale · Cheese Rack' },

  { t0: 43.4, t1: 45.4, k: 'INTERIOR 04 · SEEDREAM + TWO-PASS DETECTION',  title: 'Alpine Hay Barn · 27 Detected Elements (Cart, Stalls, Loft)' },
  { t0: 45.6, t1: 49.1, k: 'INTERIOR 04 · ALPINE HAY BARN · 100/100',      title: 'Double Barn Doors · Spoked Cart · Stalls · Ox Yoke · Hayloft' },

  { t0: 49.6, t1: 54.6, k: 'WALKABLE PURE-CLAY VILLAGE · 170,892 TRIS',    title: '41,005 0x8007 Relief · 0 Clips · 0 Floating · Fast-SDF GI' },
];

const refWrap = document.getElementById('ref-wrap')!;
const refRaw = document.getElementById('ref-raw') as HTMLImageElement;
const refDet = document.getElementById('ref-det') as HTMLImageElement;
const refScan = document.getElementById('ref-scanline')!;
const capScrim = document.getElementById('cap-scrim')!;
const capEl = document.getElementById('caption')!;
const capK = document.getElementById('cap-kicker')!;
const capT = document.getElementById('cap-title')!;
const fadeEl = document.getElementById('fade')!;

let curBeatId = '';

function setSun(elDeg: number, azDeg = 39) {
  const el = (elDeg * Math.PI) / 180;
  const az = (azDeg * Math.PI) / 180;
  const d = 48;
  keyLight.position.set(d * Math.cos(el) * Math.sin(az), d * Math.sin(el), d * Math.cos(el) * Math.cos(az));
  fastSdfGi?.setSunDir(keyLight.position.clone().normalize());
}

function setTime(t: number) {
  // Captions + subtle invisible-edge scrim
  let activeCap: Cap | null = null;
  for (const c of CAPS) if (t >= c.t0 && t <= c.t1) { activeCap = c; break; }
  if (activeCap) {
    const op = smoothstep(activeCap.t0, activeCap.t0 + 0.22, t) * (1 - smoothstep(activeCap.t1 - 0.22, activeCap.t1, t));
    capEl.style.opacity = String(op);
    capScrim.style.opacity = String(op);
    capK.textContent = activeCap.k;
    capT.textContent = activeCap.title;
  } else {
    capEl.style.opacity = '0';
    capScrim.style.opacity = '0';
  }

  // Smooth fade-in, brief crisp dark cuts entering each new interior beat & finale, and fade-out
  let cutFade = Math.max(1 - smoothstep(0.0, 0.45, t), smoothstep(DURATION - 0.85, DURATION, t));
  for (const ct of [20.6, 29.2, 37.2, 43.3, 49.4]) {
    const dist = Math.abs(t - ct);
    if (dist < 0.20) cutFade = Math.max(cutFade, 1.0 - dist / 0.20);
  }
  fadeEl.style.opacity = String(cutFade);

  // Check if a 2D Reference -> Detection Box Laser Wipe Beat is active!
  let activeBeat: RefBeat | null = null;
  for (const b of REF_BEATS) {
    if (t >= b.tStart && t <= b.tEnd) { activeBeat = b; break; }
  }
  if (activeBeat) {
    if (curBeatId !== activeBeat.id) {
      curBeatId = activeBeat.id;
      refRaw.src = activeBeat.rawUrl;
      refDet.src = activeBeat.detUrl;
    }
    const kb = 1.0 + 0.035 * ((t - activeBeat.tStart) / Math.max(0.1, activeBeat.tEnd - activeBeat.tStart));
    refRaw.style.transform = `scale(${kb.toFixed(4)})`;
    refDet.style.transform = `scale(${kb.toFixed(4)})`;

    const wipeU = smoothstep(activeBeat.tWipe0, activeBeat.tWipe1, t);
    refDet.style.clipPath = `inset(0 ${((1 - wipeU) * 100).toFixed(2)}% 0 0)`;
    refScan.style.left = `${(wipeU * 100).toFixed(2)}%`;
    refScan.style.opacity = String(Math.sin(wipeU * Math.PI) * 0.95);
    const fadeOut = 1.0 - smoothstep(activeBeat.tFade0, activeBeat.tEnd, t);
    refWrap.style.opacity = String(fadeOut);
    refWrap.style.display = 'block';
  } else {
    refWrap.style.display = 'none';
  }

  evalShotCamera(t);

  // Background & Sun choreography
  const isSplatPhase = t >= 2.8 && t < 5.5;
  const bgBlend = isSplatPhase ? smoothstep(4.5, 5.5, t) : (t < 2.8 ? 0.0 : 1.0);
  (scene.background as THREE.Color).copy(BG_SPLAT).lerp(BG_DAY, bgBlend);
  (scene.fog as THREE.Fog).color.copy(scene.background as THREE.Color);

  if (t >= 49.4) {
    const su = smoothstep(49.5, 54.5, t);
    setSun(lerp(52, 20, su), lerp(35, 62, su));
  } else {
    setSun(44, 39);
  }

  for (const r of genRoots) r.visible = false;
  if (splatPoints) splatPoints.visible = false;
  doorsGroup.visible = false;
  scanUniforms.uScanGlow.value = 0.0;

  if (splatPoints && t >= 2.9 && t < 5.7) {
    splatPoints.visible = true;
    const sOp = smoothstep(3.0, 3.6, t) * (1.0 - smoothstep(4.8, 5.6, t));
    (splatPoints.material as THREE.PointsMaterial).opacity = sOp;
  }

  if (t >= 4.7 && t < 20.6) {
    let activeTr: Trans | null = null;
    for (const tr of EXT_TRANS) if (t >= tr.t0 && t <= tr.t1) { activeTr = tr; break; }
    if (activeTr) {
      const u = smoothstep(activeTr.t0, activeTr.t1, t);
      scanUniforms.uScanDir.value.set(...activeTr.dir).normalize();
      scanUniforms.uScanDist.value = lerp(activeTr.d0, activeTr.d1, u);
      scanUniforms.uScanGlow.value = Math.sin(u * Math.PI) * 0.92;
      genRoots[activeTr.from].visible = true;
      genRoots[activeTr.to].visible = true;
      applyClaySet(genRoots[activeTr.to], clayNeg);
      applyClaySet(genRoots[activeTr.from], clayPos);
      if (activeTr.to === 4) doorsGroup.visible = true;
    } else {
      let cur = 0;
      for (const tr of EXT_TRANS) if (t > tr.t1) cur = tr.to;
      genRoots[cur].visible = true;
      applyClaySet(genRoots[cur], clayFull);
      if (cur === 4) doorsGroup.visible = true;
    }
  } else if (t >= 20.6) {
    genRoots[4].visible = true;
    applyClaySet(genRoots[4], clayFull);
    doorsGroup.visible = true;
  }

  // Smooth hinged door openings synchronized right after each interior's detection wipe!
  for (const d of doors) {
    let openFrac = 0.0;
    if (d.building_id === 'chapel') openFrac = smoothstep(23.1, 24.3, t);
    else if (d.building_id === 'tavern') openFrac = smoothstep(31.6, 32.8, t);
    else if (d.building_id === 'granary') openFrac = smoothstep(39.4, 40.4, t);
    else if (d.building_id === 'barn') openFrac = smoothstep(45.5, 46.5, t);
    if (t >= 49.4) openFrac = 0.0;
    d.pivot.rotation.y = d.base_yaw_rad + d.open_angle_rad * openFrac;
  }

  renderer.render(scene, camera);
}

init().catch((err) => console.error('[village_demo] init failed:', err));

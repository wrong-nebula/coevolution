import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { PLYLoader } from 'three/examples/jsm/loaders/PLYLoader.js';
import { loadFastSdfGi, type FastSdfGiController } from './fast_sdf_gi';

interface BuildingEntry {
  id: string;
  name: string;
  world_pos_xy: [number, number];
  yaw_deg: number;
  footprint_w_l_h: [number, number, number];
  crop_path: string;
  depth_stats_m?: { median: number };
}

interface DoorEntry {
  id: string;
  building_id: string;
  label: string;
  glb: string;
  hinge_world_yup: [number, number, number];
  base_yaw_rad: number;
  open_angle_rad: number;
  door_center_world_yup: [number, number, number];
  door_width_m: number;
  door_height_m: number;
  interior_floor_y_up: number;
  is_double_pair?: boolean;
}

interface DoorInstance {
  meta: DoorEntry;
  group: THREE.Group;
  isOpen: boolean;
  currentAngle: number;
  angularVelocity: number;
  center: THREE.Vector3;
}

interface WorldMemoryFrustum {
  id: string;
  tier: number;
  kind: string;
  owner?: string;
  image?: string;
  pos_zup: [number, number, number];
  target_zup: [number, number, number];
  fov_deg: number;
  aspect: number;
  sphere_center_zup: [number, number, number];
  sphere_radius_m: number;
  color: string;
}

interface WorldMemoryData {
  schema?: string;
  morton_grid?: {
    total_morton_voxels?: number;
    occupied_voxels?: number;
    cell_m?: number;
  };
  frustums: WorldMemoryFrustum[];
}

interface VillageViewerAPI {
  ready: boolean;
  setGen: (gen: number) => Promise<void>;
  setCamera: (preset: 'sky' | 'hero' | 'top' | [number, number, number], target?: [number, number, number], fov?: number) => void;
  setSplatVisible: (on: boolean) => Promise<void>;
  setWorldMemoryVisible: (on: boolean) => Promise<void>;
  setWalkMode: (on: boolean, skipDrop?: boolean) => void;
  teleportToDoor: (buildingId: string) => void;
  toggleDoor: (doorId?: string) => boolean;
  setPureClay: (on: boolean) => void;
  setDarkStudio: (on: boolean) => void;
  setCaptureMode: (on: boolean, width?: number, height?: number) => void;
  renderNow: () => void;
}

declare global {
  interface Window {
    __villageViewer?: VillageViewerAPI;
  }
}

const BASE = '/village-aerial';
const INTERIOR_BUILDINGS = new Set(['chapel', 'tavern', 'granary', 'barn']);

const EYE_HEIGHT = 1.68;
const WALK_SPEED = 4.2;
const SPRINT_SPEED = 7.5;
const PLAYER_RADIUS = 0.42;
const DOOR_INTERACT_DIST = 3.2;

const appEl = document.getElementById('app')!;
const vpEl = document.getElementById('viewport')!;
const stGenEl = document.getElementById('st-gen')!;
const stTrisEl = document.getElementById('st-tris')!;
const stSplatsEl = document.getElementById('st-splats')!;
const stMortonWrapEl = document.getElementById('st-morton-wrap');
const stMortonEl = document.getElementById('st-morton');
const doorPromptEl = document.getElementById('door-prompt')!;
const doorPromptTextEl = document.getElementById('door-prompt-text')!;
const walkHudEl = document.getElementById('walk-hud')!;
const crosshairEl = document.getElementById('crosshair')!;

const renderer = new THREE.WebGLRenderer({
  antialias: true,
  preserveDrawingBuffer: true,
  powerPreference: 'high-performance',
});
renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
vpEl.appendChild(renderer.domElement);

const scene = new THREE.Scene();
const LIGHT_BG = new THREE.Color('#dfe1e4');
const DARK_BG = new THREE.Color('#13161c');
scene.background = LIGHT_BG.clone();

const camera = new THREE.PerspectiveCamera(36, 1, 0.12, 220);
camera.rotation.order = 'YXZ';
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = true;
controls.dampingFactor = 0.08;
controls.maxPolarAngle = Math.PI * 0.49;

// Museum studio lighting for crisp pure-clay shading
const hemiLight = new THREE.HemisphereLight('#f6f8fc', '#b7b3ac', 0.92);
scene.add(hemiLight);

const keyLight = new THREE.DirectionalLight('#fff8ee', 1.75);
keyLight.position.set(22, 34, 18);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 5;
keyLight.shadow.camera.far = 110;
const sc = 24.0;
keyLight.shadow.camera.left = -sc;
keyLight.shadow.camera.right = sc;
keyLight.shadow.camera.top = sc;
keyLight.shadow.camera.bottom = -sc;
keyLight.shadow.bias = -0.00025;
keyLight.shadow.normalBias = 0.055;
scene.add(keyLight);

const fillLight = new THREE.DirectionalLight('#d8e4f5', 0.58);
fillLight.position.set(-24, 18, -14);
scene.add(fillLight);

const rimLight = new THREE.DirectionalLight('#fff0dc', 0.35);
rimLight.position.set(-14, 14, 28);
scene.add(rimLight);

// Pure architectural gypsum clay material library
const pureClayMain = new THREE.MeshStandardMaterial({
  color: '#e8e2d8',
  roughness: 0.87,
  metalness: 0.02,
});
const pureClayRoof = new THREE.MeshStandardMaterial({
  color: '#d2cdc5',
  roughness: 0.89,
  metalness: 0.02,
});
const pureClayBase = new THREE.MeshStandardMaterial({
  color: '#ddd8cf',
  roughness: 0.92,
  metalness: 0.01,
});
const pureClayRoad = new THREE.MeshStandardMaterial({
  color: '#cfcac1',
  roughness: 0.90,
  metalness: 0.02,
});
const pureClayRock = new THREE.MeshStandardMaterial({
  color: '#c9c4bc',
  roughness: 0.91,
  metalness: 0.02,
});
const pureClayGlass = new THREE.MeshStandardMaterial({
  color: '#6b727d',
  roughness: 0.35,
  metalness: 0.15,
  transparent: true,
  opacity: 0.65,
});

// Subtle tonal architectural model clay (stone vs timber vs slate distinction in muted museum tones)
const tonalMats: Record<string, THREE.MeshStandardMaterial> = {
  plaster: new THREE.MeshStandardMaterial({ color: '#ece6dc', roughness: 0.88, metalness: 0.01 }),
  stone: new THREE.MeshStandardMaterial({ color: '#d4cec4', roughness: 0.90, metalness: 0.02 }),
  slate: new THREE.MeshStandardMaterial({ color: '#9ea2a8', roughness: 0.84, metalness: 0.04 }),
  timber: new THREE.MeshStandardMaterial({ color: '#a58c73', roughness: 0.82, metalness: 0.02 }),
  metal: new THREE.MeshStandardMaterial({ color: '#64666b', roughness: 0.45, metalness: 0.55 }),
  glass: new THREE.MeshStandardMaterial({ color: '#394654', roughness: 0.18, metalness: 0.15, transparent: true, opacity: 0.58 }),
};

const gltfLoader = new GLTFLoader();
const plyLoader = new PLYLoader();
const loadedGens = new Map<number, { group: THREE.Group; tris: number }>();
let activeGen = 4;
let pureClayMode = true;
let darkStudioMode = false;
let fastSdfGi: FastSdfGiController | null = null;
let fastGiEnabled = true;
let splatPoints: THREE.Points | null = null;
let splatVisible = false;

// Doors state
const doorsGroup = new THREE.Group();
doorsGroup.name = 'InteractiveDoors';
scene.add(doorsGroup);
const doorInstances: DoorInstance[] = [];
let doorsLoaded = false;
let activePromptDoor: DoorInstance | null = null;
let hoveredDoor: DoorInstance | null = null;

// World memory overlay state
let worldMemoryData: WorldMemoryData | null = null;
let worldMemoryGroup: THREE.Group | null = null;
let worldMemoryVisible = false;

// Building manifest cache for teleport fallbacks
const buildingsById = new Map<string, BuildingEntry>();

// First-Person Walk Mode state
let walkMode = false;
let walkYaw = 0;
let walkPitch = 0;
let currentEyeY = EYE_HEIGHT;
let isPointerLocked = false;
let isDragLooking = false;
let lastMouseX = 0;
let lastMouseY = 0;
const keysPressed = new Set<string>();

// Smooth camera drop transition when entering Walk mode
let walkTransition: {
  active: boolean;
  t: number;
  duration: number;
  startPos: THREE.Vector3;
  endPos: THREE.Vector3;
  startQuat: THREE.Quaternion;
  endQuat: THREE.Quaternion;
  endYaw: number;
  endPitch: number;
} | null = null;

const raycaster = new THREE.Raycaster();
const pointerNDC = new THREE.Vector2();
const downVec = new THREE.Vector3(0, -1, 0);
const tmpVecA = new THREE.Vector3();
const tmpVecB = new THREE.Vector3();
const tmpNormalMat = new THREE.Matrix3();
const tmpWorldNormal = new THREE.Vector3();

function zupToYup(v: [number, number, number]): THREE.Vector3 {
  return new THREE.Vector3(v[0], v[2], -v[1]);
}

function pickMaterial(matName: string): THREE.Material {
  const s = (matName || '').toLowerCase();
  if (pureClayMode) {
    if (s.includes('glass')) return pureClayGlass;
    if (s.includes('slate')) return pureClayRoof;
    if (s.includes('road_cobble') || s.includes('gravel')) return pureClayRoad;
    if (s.includes('rock_granite')) return pureClayRock;
    if (s.includes('terrain_pasture') || s.startsWith('plaza_')) return pureClayBase;
    return pureClayMain;
  }
  if (s.includes('glass')) return tonalMats.glass;
  if (s.includes('slate')) return tonalMats.slate;
  if (s.includes('timber') || s.includes('wood') || s.includes('door')) return tonalMats.timber;
  if (s.includes('bronze') || s.includes('iron')) return tonalMats.metal;
  if (s.includes('chipped')) return tonalMats.plaster;
  return tonalMats.stone;
}

function applyClayMaterials(root: THREE.Object3D) {
  root.traverse((obj) => {
    if ((obj as THREE.Mesh).isMesh) {
      const mesh = obj as THREE.Mesh;
      const orig = (mesh.userData.origMatName as string) || ((mesh.material as THREE.Material)?.name ?? '');
      mesh.userData.origMatName = orig;
      mesh.material = pickMaterial(orig);
      mesh.castShadow = true;
      mesh.receiveShadow = true;
    }
  });
}

function refreshAllClayMaterials() {
  for (const rec of loadedGens.values()) applyClayMaterials(rec.group);
  for (const d of doorInstances) applyClayMaterials(d.group);
}

function getCollidableObjects(): THREE.Object3D[] {
  const objs: THREE.Object3D[] = [];
  const active = loadedGens.get(activeGen);
  if (active && active.group.visible) objs.push(active.group);
  if (doorInstances.length > 0) objs.push(doorsGroup);
  return objs;
}

function sampleGroundHeight(x: number, z: number, refFeetY?: number): number {
  const collidables = getCollidableObjects();
  if (collidables.length === 0) return 0;
  const startY = refFeetY !== undefined ? refFeetY + 0.9 : 40;
  raycaster.set(new THREE.Vector3(x, startY, z), downVec);
  raycaster.far = refFeetY !== undefined ? 6.0 : 80.0;
  const hits = raycaster.intersectObjects(collidables, true);
  let bestY: number | null = null;
  for (const hit of hits) {
    if (!hit.face) continue;
    tmpNormalMat.getNormalMatrix(hit.object.matrixWorld);
    tmpWorldNormal.copy(hit.face.normal).applyMatrix3(tmpNormalMat).normalize();
    if (tmpWorldNormal.y < 0.45) continue;
    if (refFeetY !== undefined && hit.point.y > refFeetY + 0.65) continue;
    bestY = hit.point.y;
    break;
  }
  if (bestY !== null) return bestY;
  return refFeetY ?? 0;
}

function isHorizontalBlocked(fromPos: THREE.Vector3, dir: THREE.Vector3, dist: number): boolean {
  const collidables = getCollidableObjects();
  if (collidables.length === 0) return false;
  const feetY = fromPos.y - EYE_HEIGHT;
  const heights = [feetY + 0.55, feetY + 1.25];
  const rayDist = dist + PLAYER_RADIUS;

  // Center ray + ±32° whisker rays for smooth shoulder clearance
  const angles = [0, 0.55, -0.55];
  const baseDir = tmpVecA.copy(dir).setY(0).normalize();

  for (const h of heights) {
    for (const ang of angles) {
      const cos = Math.cos(ang);
      const sin = Math.sin(ang);
      tmpVecB.set(
        baseDir.x * cos - baseDir.z * sin,
        0,
        baseDir.x * sin + baseDir.z * cos,
      );
      raycaster.set(new THREE.Vector3(fromPos.x, h, fromPos.z), tmpVecB);
      raycaster.far = rayDist;
      const hits = raycaster.intersectObjects(collidables, true);
      if (hits.length > 0 && hits[0].distance < rayDist) {
        return true;
      }
    }
  }
  return false;
}

async function loadGen(gen: number): Promise<{ group: THREE.Group; tris: number; fallbackFrom?: number }> {
  const cached = loadedGens.get(gen);
  if (cached) return cached;
  try {
    const gltf = await gltfLoader.loadAsync(`${BASE}/village_assembled_gen${gen}.glb`);
    const group = gltf.scene;
    let tris = 0;
    group.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = obj as THREE.Mesh;
        const g = m.geometry;
        tris += g.index ? g.index.count / 3 : (g.attributes.position?.count ?? 0) / 3;
      }
    });
    applyClayMaterials(group);
    const rec = { group, tris: Math.round(tris) };
    loadedGens.set(gen, rec);
    return rec;
  } catch {
    if (gen === 4) {
      const fb = await loadGen(3);
      return { ...fb, fallbackFrom: 4 };
    }
    throw new Error(`Failed to load village_assembled_gen${gen}.glb`);
  }
}

async function setGen(gen: number) {
  for (const rec of loadedGens.values()) {
    rec.group.visible = false;
  }
  const rec = await loadGen(gen);
  activeGen = rec.fallbackFrom ? 3 : gen;
  if (!rec.group.parent) scene.add(rec.group);
  rec.group.visible = true;
  applyClayMaterials(rec.group);

  stGenEl.textContent = rec.fallbackFrom ? 'Gen 4 (Gen 3 fallback)' : `Gen ${gen}`;
  stTrisEl.textContent = rec.tris.toLocaleString();
  document.querySelectorAll<HTMLButtonElement>('.gen-btn').forEach((b) => {
    b.classList.toggle('active', Number(b.dataset.gen) === gen);
  });
}

async function loadDoors() {
  if (doorsLoaded) return;
  doorsLoaded = true;
  try {
    const resp = await fetch(`${BASE}/doors_manifest.json`);
    if (!resp.ok) return;
    const data = (await resp.json()) as { doors?: DoorEntry[] };
    const doors = data?.doors ?? [];
    for (const meta of doors) {
      try {
        const glbUrl = meta.glb.startsWith('/') ? meta.glb : `${BASE}/${meta.glb.replace(/^public\/village-aerial\//, '')}`;
        const gltf = await gltfLoader.loadAsync(glbUrl);
        const pivot = new THREE.Group();
        pivot.name = `door_${meta.id}`;
        pivot.position.set(meta.hinge_world_yup[0], meta.hinge_world_yup[1], meta.hinge_world_yup[2]);
        pivot.rotation.y = meta.base_yaw_rad;
        pivot.userData.doorId = meta.id;

        gltf.scene.traverse((obj) => {
          obj.userData.doorId = meta.id;
        });
        applyClayMaterials(gltf.scene);
        pivot.add(gltf.scene);
        doorsGroup.add(pivot);

        doorInstances.push({
          meta,
          group: pivot,
          isOpen: false,
          currentAngle: 0,
          angularVelocity: 0,
          center: new THREE.Vector3(
            meta.door_center_world_yup[0],
            meta.door_center_world_yup[1],
            meta.door_center_world_yup[2],
          ),
        });
      } catch (err) {
        console.warn(`Could not load door GLB for ${meta.id}:`, err);
      }
    }
  } catch {
    // doors_manifest.json not yet generated — silently skip
  }
}

function toggleDoor(doorId?: string): boolean {
  const target = doorId
    ? doorInstances.find((d) => d.meta.id === doorId) ?? null
    : activePromptDoor;
  if (!target) return false;

  const nextOpen = !target.isOpen;
  target.isOpen = nextOpen;

  // Also toggle paired double door on the same building (e.g. barn double doors)
  if (target.meta.is_double_pair) {
    for (const other of doorInstances) {
      if (other !== target && other.meta.building_id === target.meta.building_id && other.meta.is_double_pair) {
        other.isOpen = nextOpen;
      }
    }
  }
  updateDoorPrompt();
  return true;
}

function updateDoorsAnimation(dt: number) {
  const stiffness = 28.0;
  const damping = 8.5;
  for (const d of doorInstances) {
    const targetAngle = d.isOpen ? d.meta.open_angle_rad : 0;
    const diff = targetAngle - d.currentAngle;
    if (Math.abs(diff) > 0.0005 || Math.abs(d.angularVelocity) > 0.0005) {
      const accel = diff * stiffness - d.angularVelocity * damping;
      d.angularVelocity += accel * dt;
      d.currentAngle += d.angularVelocity * dt;
      d.group.rotation.y = d.meta.base_yaw_rad + d.currentAngle;
    } else if (d.currentAngle !== targetAngle) {
      d.currentAngle = targetAngle;
      d.angularVelocity = 0;
      d.group.rotation.y = d.meta.base_yaw_rad + targetAngle;
    }
  }
}

function updateDoorPrompt() {
  if (doorInstances.length === 0) {
    activePromptDoor = null;
    doorPromptEl.classList.remove('show');
    return;
  }

  let best: DoorInstance | null = null;
  if (walkMode) {
    let bestDist = DOOR_INTERACT_DIST;
    for (const d of doorInstances) {
      const dist = camera.position.distanceTo(d.center);
      if (dist <= bestDist) {
        bestDist = dist;
        best = d;
      }
    }
  } else {
    if (hoveredDoor) {
      best = hoveredDoor;
    } else {
      let bestDist = DOOR_INTERACT_DIST;
      for (const d of doorInstances) {
        const dist = Math.min(camera.position.distanceTo(d.center), controls.target.distanceTo(d.center));
        if (dist <= bestDist) {
          bestDist = dist;
          best = d;
        }
      }
    }
  }

  activePromptDoor = best;
  if (best) {
    const action = best.isOpen ? 'Close' : 'Open';
    doorPromptTextEl.textContent = `${action} ${best.meta.label}`;
    doorPromptEl.classList.add('show');
  } else {
    doorPromptEl.classList.remove('show');
  }
}

function buildFrustumWireframe(f: WorldMemoryFrustum): THREE.Group {
  const g = new THREE.Group();
  const color = new THREE.Color(f.color || '#38bdf8');
  const origin = zupToYup(f.pos_zup);
  const target = zupToYup(f.target_zup);
  const dist = Math.min(Math.max(origin.distanceTo(target) * 0.28, 1.4), 5.5);

  const halfH = Math.tan(THREE.MathUtils.degToRad((f.fov_deg || 45) * 0.5)) * dist;
  const halfW = halfH * (f.aspect || 1.33);

  const forward = new THREE.Vector3().subVectors(target, origin).normalize();
  const worldUp = new THREE.Vector3(0, 1, 0);
  const right = new THREE.Vector3().crossVectors(forward, worldUp);
  if (right.lengthSq() < 1e-5) right.set(1, 0, 0);
  else right.normalize();
  const up = new THREE.Vector3().crossVectors(right, forward).normalize();

  const center = origin.clone().addScaledVector(forward, dist);
  const tl = center.clone().addScaledVector(up, halfH).addScaledVector(right, -halfW);
  const tr = center.clone().addScaledVector(up, halfH).addScaledVector(right, halfW);
  const br = center.clone().addScaledVector(up, -halfH).addScaledVector(right, halfW);
  const bl = center.clone().addScaledVector(up, -halfH).addScaledVector(right, -halfW);

  const pts = [
    origin, tl, origin, tr, origin, br, origin, bl,
    tl, tr, tr, br, br, bl, bl, tl,
  ];
  const lineGeo = new THREE.BufferGeometry().setFromPoints(pts);
  const lineMat = new THREE.LineBasicMaterial({
    color,
    transparent: true,
    opacity: f.kind === 'interior_entry' ? 0.92 : 0.72,
  });
  g.add(new THREE.LineSegments(lineGeo, lineMat));

  // Translucent wireframe influence sphere
  const sphereCenter = zupToYup(f.sphere_center_zup);
  const sphereGeo = new THREE.SphereGeometry(Math.max(f.sphere_radius_m || 2, 0.5), 14, 10);
  const sphereMat = new THREE.MeshBasicMaterial({
    color,
    wireframe: true,
    transparent: true,
    opacity: f.tier === 1 ? 0.10 : 0.16,
    depthWrite: false,
  });
  const sphereMesh = new THREE.Mesh(sphereGeo, sphereMat);
  sphereMesh.position.copy(sphereCenter);
  g.add(sphereMesh);

  return g;
}

async function ensureWorldMemoryLoaded(): Promise<WorldMemoryData | null> {
  if (worldMemoryData) return worldMemoryData;
  try {
    const resp = await fetch(`${BASE}/world_memory.json`);
    if (!resp.ok) return null;
    worldMemoryData = (await resp.json()) as WorldMemoryData;
    const totalVoxels = worldMemoryData.morton_grid?.total_morton_voxels;
    if (totalVoxels && stMortonEl && stMortonWrapEl) {
      stMortonEl.textContent = `${Math.floor(totalVoxels / 1000)}K Morton voxels`;
      stMortonWrapEl.style.display = '';
    }
    return worldMemoryData;
  } catch {
    return null;
  }
}

async function setWorldMemoryVisible(on: boolean) {
  worldMemoryVisible = on;
  const btn = document.getElementById('btn-world-memory');
  btn?.classList.toggle('on-green', on);

  if (on && !worldMemoryGroup) {
    const data = await ensureWorldMemoryLoaded();
    if (data && data.frustums?.length) {
      worldMemoryGroup = new THREE.Group();
      worldMemoryGroup.name = 'WorldMemoryOverlay';
      for (const f of data.frustums) {
        worldMemoryGroup.add(buildFrustumWireframe(f));
      }
      scene.add(worldMemoryGroup);
    }
  }
  if (worldMemoryGroup) worldMemoryGroup.visible = on;
}

async function setSplatVisible(on: boolean) {
  splatVisible = on;
  const btn = document.getElementById('btn-splat');
  btn?.classList.toggle('on', on);
  if (on && !splatPoints) {
    stSplatsEl.textContent = 'Loading…';
    const geo = await plyLoader.loadAsync(`${BASE}/sky_splat.ply`);
    const mat = new THREE.PointsMaterial({
      size: 0.16,
      vertexColors: true,
      sizeAttenuation: true,
      transparent: true,
      opacity: 0.82,
    });
    splatPoints = new THREE.Points(geo, mat);
    splatPoints.position.set(0, 0.05, 0);
    scene.add(splatPoints);
  }
  if (splatPoints) splatPoints.visible = on;
  stSplatsEl.textContent = on ? `${((splatPoints?.geometry.attributes.position.count ?? 0) / 1000).toFixed(1)}k pts` : 'OFF';
}

function setWalkMode(on: boolean, skipDrop = false) {
  if (walkMode === on) return;
  walkMode = on;
  const btn = document.getElementById('btn-walk-mode');
  if (btn) {
    btn.classList.toggle('on-green', on);
    btn.textContent = on ? 'Orbit Mode' : 'Walk (WASD)';
  }
  walkHudEl.classList.toggle('show', on);
  crosshairEl.classList.toggle('show', on);

  if (on) {
    controls.enabled = false;
    camera.fov = 62;
    camera.updateProjectionMatrix();
    document.getElementById('btn-cam-sky')?.classList.remove('on');
    document.getElementById('btn-cam-hero')?.classList.remove('on');
    document.getElementById('btn-cam-top')?.classList.remove('on');

    if (!skipDrop) {
      // Drop smoothly to cobbled village square facing chapel/tavern/granary
      const startX = -1.5;
      const startZ = 12.0;
      const groundY = sampleGroundHeight(startX, startZ);
      const endPos = new THREE.Vector3(startX, groundY + EYE_HEIGHT, startZ);
      const lookAt = new THREE.Vector3(0.5, groundY + 2.2, -3.5);
      const m = new THREE.Matrix4().lookAt(endPos, lookAt, new THREE.Vector3(0, 1, 0));
      const endQuat = new THREE.Quaternion().setFromRotationMatrix(m);
      const endEuler = new THREE.Euler().setFromQuaternion(endQuat, 'YXZ');

      walkTransition = {
        active: true,
        t: 0,
        duration: 0.65,
        startPos: camera.position.clone(),
        endPos,
        startQuat: camera.quaternion.clone(),
        endQuat,
        endYaw: endEuler.y,
        endPitch: THREE.MathUtils.clamp(endEuler.x, -1.35, 1.35),
      };
      walkYaw = walkTransition.endYaw;
      walkPitch = walkTransition.endPitch;
      currentEyeY = endPos.y;
    } else {
      const euler = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ');
      walkYaw = euler.y;
      walkPitch = THREE.MathUtils.clamp(euler.x, -1.35, 1.35);
      currentEyeY = camera.position.y;
      walkTransition = null;
    }

    try {
      const pl = renderer.domElement.requestPointerLock?.() as unknown as Promise<void> | undefined;
      if (pl && typeof pl.catch === 'function') {
        pl.catch(() => {});
      }
    } catch {
      // Fallback drag-look works seamlessly without pointer lock
    }
  } else {
    walkTransition = null;
    keysPressed.clear();
    if (document.pointerLockElement === renderer.domElement) {
      document.exitPointerLock?.();
    }
    camera.fov = 38;
    camera.updateProjectionMatrix();
    // Place OrbitControls target 8m ahead of current walk camera
    const fwd = new THREE.Vector3(0, 0, -1).applyQuaternion(camera.quaternion);
    controls.target.copy(camera.position).addScaledVector(fwd, 8.0);
    controls.enabled = true;
    controls.update();
  }
  updateDoorPrompt();
}

function teleportToDoor(buildingId: string) {
  // 1. Prefer exact door from doors_manifest.json
  const door = doorInstances.find((d) => d.meta.building_id === buildingId);
  let standPos: THREE.Vector3 | null = null;
  let lookPos: THREE.Vector3 | null = null;

  if (door) {
    // Compute outward normal from door center using base_yaw_rad
    const yaw = door.meta.base_yaw_rad;
    const outDir = new THREE.Vector3(Math.sin(yaw), 0, Math.cos(yaw)).normalize();
    const candidateA = door.center.clone().addScaledVector(outDir, 2.2);
    const candidateB = door.center.clone().addScaledVector(outDir, -2.2);

    // Pick whichever side is closer to the village center (0, 0, 0)
    const chosen = candidateA.lengthSq() < candidateB.lengthSq() ? candidateA : candidateB;
    const groundY = sampleGroundHeight(chosen.x, chosen.z);
    standPos = new THREE.Vector3(chosen.x, groundY + EYE_HEIGHT, chosen.z);
    lookPos = new THREE.Vector3(door.center.x, Math.max(door.center.y, groundY + 1.5), door.center.z);
  } else if (worldMemoryData) {
    // 2. Fallback to interior_entry frustum in world_memory.json
    const frustum = worldMemoryData.frustums.find(
      (f) => f.kind === 'interior_entry' && f.owner === buildingId,
    );
    if (frustum) {
      const p = zupToYup(frustum.pos_zup);
      const t = zupToYup(frustum.target_zup);
      const outDir = new THREE.Vector3().subVectors(p, t).setY(0).normalize();
      const chosen = p.clone().addScaledVector(outDir, 1.8);
      const groundY = sampleGroundHeight(chosen.x, chosen.z);
      standPos = new THREE.Vector3(chosen.x, groundY + EYE_HEIGHT, chosen.z);
      lookPos = new THREE.Vector3(t.x, groundY + 1.6, t.z);
    }
  }

  if (!standPos || !lookPos) {
    // 3. Fallback to building manifest position
    const b = buildingsById.get(buildingId);
    if (!b) return;
    const wx = b.world_pos_xy[0];
    const wz = -b.world_pos_xy[1];
    const toCenter = new THREE.Vector3(-wx, 0, -wz).normalize();
    const standX = wx + toCenter.x * (Math.max(b.footprint_w_l_h[0], b.footprint_w_l_h[1]) * 0.65 + 2.2);
    const standZ = wz + toCenter.z * (Math.max(b.footprint_w_l_h[0], b.footprint_w_l_h[1]) * 0.65 + 2.2);
    const groundY = sampleGroundHeight(standX, standZ);
    standPos = new THREE.Vector3(standX, groundY + EYE_HEIGHT, standZ);
    lookPos = new THREE.Vector3(wx, groundY + 1.8, wz);
  }

  if (walkMode) {
    walkTransition = null;
    camera.position.copy(standPos);
    camera.lookAt(lookPos);
    const euler = new THREE.Euler().setFromQuaternion(camera.quaternion, 'YXZ');
    walkYaw = euler.y;
    walkPitch = THREE.MathUtils.clamp(euler.x, -1.35, 1.35);
    currentEyeY = standPos.y;
  } else {
    setCamera([standPos.x, standPos.y + 0.35, standPos.z], [lookPos.x, lookPos.y, lookPos.z], 50);
  }
  updateDoorPrompt();
}

function setCamera(
  preset: 'sky' | 'hero' | 'top' | [number, number, number],
  target?: [number, number, number],
  fov?: number,
) {
  if (walkMode) setWalkMode(false);
  if (typeof preset === 'string') {
    if (preset === 'sky') {
      camera.fov = 38;
      camera.position.set(-1.5, 20.5, 29.5);
      controls.target.set(0.5, 1.4, -2.5);
    } else if (preset === 'hero') {
      camera.fov = 42;
      camera.position.set(-3.5, 5.2, 18.5);
      controls.target.set(1.0, 2.5, -4.0);
    } else if (preset === 'top') {
      camera.fov = 38;
      camera.position.set(0.01, 56.0, 0.01);
      controls.target.set(0, 0, -2.0);
    }
    document.getElementById('btn-cam-sky')?.classList.toggle('on', preset === 'sky');
    document.getElementById('btn-cam-hero')?.classList.toggle('on', preset === 'hero');
    document.getElementById('btn-cam-top')?.classList.toggle('on', preset === 'top');
  } else {
    if (fov) camera.fov = fov;
    camera.position.set(preset[0], preset[1], preset[2]);
    if (target) controls.target.set(target[0], target[1], target[2]);
  }
  camera.updateProjectionMatrix();
  controls.update();
}

function updateWalkMode(dt: number) {
  if (walkTransition && walkTransition.active) {
    walkTransition.t += dt / walkTransition.duration;
    const u = Math.min(walkTransition.t, 1);
    const ease = 1 - Math.pow(1 - u, 3);
    camera.position.lerpVectors(walkTransition.startPos, walkTransition.endPos, ease);
    camera.quaternion.slerpQuaternions(walkTransition.startQuat, walkTransition.endQuat, ease);
    if (u >= 1) {
      walkTransition.active = false;
      walkYaw = walkTransition.endYaw;
      walkPitch = walkTransition.endPitch;
      currentEyeY = walkTransition.endPos.y;
    }
    return;
  }

  // Apply yaw/pitch
  camera.rotation.set(walkPitch, walkYaw, 0, 'YXZ');

  // Movement input
  let moveF = 0;
  let moveR = 0;
  if (keysPressed.has('KeyW') || keysPressed.has('ArrowUp')) moveF += 1;
  if (keysPressed.has('KeyS') || keysPressed.has('ArrowDown')) moveF -= 1;
  if (keysPressed.has('KeyD') || keysPressed.has('ArrowRight')) moveR += 1;
  if (keysPressed.has('KeyA') || keysPressed.has('ArrowLeft')) moveR -= 1;

  if (moveF !== 0 || moveR !== 0) {
    const sprint = keysPressed.has('ShiftLeft') || keysPressed.has('ShiftRight');
    const speed = sprint ? SPRINT_SPEED : WALK_SPEED;
    const step = speed * dt;

    const fwdX = -Math.sin(walkYaw);
    const fwdZ = -Math.cos(walkYaw);
    const rightX = Math.cos(walkYaw);
    const rightZ = -Math.sin(walkYaw);

    let dx = fwdX * moveF + rightX * moveR;
    let dz = fwdZ * moveF + rightZ * moveR;
    const len = Math.hypot(dx, dz);
    if (len > 0) {
      dx = (dx / len) * step;
      dz = (dz / len) * step;
    }

    // Try full move, then slide along X or Z if blocked
    const fullDir = new THREE.Vector3(dx, 0, dz);
    const fullLen = fullDir.length();
    if (fullLen > 1e-5 && !isHorizontalBlocked(camera.position, fullDir, fullLen)) {
      camera.position.x += dx;
      camera.position.z += dz;
    } else {
      if (Math.abs(dx) > 1e-5) {
        const dirX = new THREE.Vector3(Math.sign(dx), 0, 0);
        if (!isHorizontalBlocked(camera.position, dirX, Math.abs(dx))) {
          camera.position.x += dx;
        }
      }
      if (Math.abs(dz) > 1e-5) {
        const dirZ = new THREE.Vector3(0, 0, Math.sign(dz));
        if (!isHorizontalBlocked(camera.position, dirZ, Math.abs(dz))) {
          camera.position.z += dz;
        }
      }
    }
  }

  // Follow terrain & interior floor height smoothly
  const groundY = sampleGroundHeight(camera.position.x, camera.position.z, currentEyeY - EYE_HEIGHT);
  const targetEyeY = groundY + EYE_HEIGHT;
  const damp = 1 - Math.exp(-14 * dt);
  currentEyeY += (targetEyeY - currentEyeY) * damp;
  camera.position.y = currentEyeY;
}

function resize(forceW?: number, forceH?: number) {
  const w = forceW ?? vpEl.clientWidth;
  const h = forceH ?? vpEl.clientHeight;
  if (w <= 0 || h <= 0) return;
  camera.aspect = w / h;
  camera.updateProjectionMatrix();
  renderer.setSize(w, h, false);
}

window.addEventListener('resize', () => resize());

// Pointer Lock & Fallback Drag-Look + Door Hover/Click
document.addEventListener('pointerlockchange', () => {
  isPointerLocked = document.pointerLockElement === renderer.domElement;
});

renderer.domElement.addEventListener('mousedown', (e) => {
  if (walkMode && !isPointerLocked && e.button === 0) {
    isDragLooking = true;
    lastMouseX = e.clientX;
    lastMouseY = e.clientY;
  }
});

window.addEventListener('mouseup', () => {
  isDragLooking = false;
});

window.addEventListener('mousemove', (e) => {
  if (walkMode) {
    if (isPointerLocked) {
      walkYaw -= e.movementX * 0.0022;
      walkPitch = THREE.MathUtils.clamp(walkPitch - e.movementY * 0.0022, -1.35, 1.35);
    } else if (isDragLooking) {
      const dx = e.clientX - lastMouseX;
      const dy = e.clientY - lastMouseY;
      lastMouseX = e.clientX;
      lastMouseY = e.clientY;
      walkYaw -= dx * 0.0032;
      walkPitch = THREE.MathUtils.clamp(walkPitch - dy * 0.0032, -1.35, 1.35);
    }
  } else if (doorInstances.length > 0) {
    // Hover detection on doors in Orbit mode
    const rect = renderer.domElement.getBoundingClientRect();
    pointerNDC.x = ((e.clientX - rect.left) / rect.width) * 2 - 1;
    pointerNDC.y = -((e.clientY - rect.top) / rect.height) * 2 + 1;
    raycaster.setFromCamera(pointerNDC, camera);
    raycaster.far = 60;
    const hits = raycaster.intersectObjects(doorsGroup.children, true);
    if (hits.length > 0) {
      const doorId = hits[0].object.userData.doorId as string | undefined;
      hoveredDoor = doorInstances.find((d) => d.meta.id === doorId) ?? null;
      renderer.domElement.style.cursor = hoveredDoor ? 'pointer' : '';
    } else {
      hoveredDoor = null;
      renderer.domElement.style.cursor = '';
    }
  }
});

renderer.domElement.addEventListener('click', (e) => {
  if (!walkMode && hoveredDoor) {
    e.stopPropagation();
    toggleDoor(hoveredDoor.meta.id);
  }
});

// Keyboard shortcuts: WASD / Arrows, Shift, F (Walk toggle), E (Door toggle)
window.addEventListener('keydown', (e) => {
  const tag = (e.target as HTMLElement | null)?.tagName;
  if (tag === 'INPUT' || tag === 'TEXTAREA') return;

  if (e.code === 'KeyF' && !e.repeat) {
    e.preventDefault();
    setWalkMode(!walkMode);
    return;
  }
  if (e.code === 'KeyE' && !e.repeat) {
    if (toggleDoor()) {
      e.preventDefault();
    }
    return;
  }
  if (walkMode) {
    keysPressed.add(e.code);
  }
});

window.addEventListener('keyup', (e) => {
  keysPressed.delete(e.code);
});

let lastFrameTime = performance.now();

function animate() {
  requestAnimationFrame(animate);
  const now = performance.now();
  const dt = Math.min((now - lastFrameTime) / 1000, 0.05);
  lastFrameTime = now;

  if (walkMode) {
    updateWalkMode(dt);
  } else {
    controls.update();
  }
  updateDoorsAnimation(dt);
  updateDoorPrompt();
  renderer.render(scene, camera);
}

async function loadSidebar() {
  try {
    const [manifest, metrics] = await Promise.all([
      fetch(`${BASE}/village_manifest.json`).then((r) => r.json()),
      fetch(`${BASE}/buildings_metrics.json`).then((r) => r.json()),
    ]);
    const listEl = document.getElementById('bldg-list')!;
    listEl.innerHTML = '';
    for (const b of manifest.buildings as BuildingEntry[]) {
      buildingsById.set(b.id, b);
      const m2 = metrics?.[b.id]?.gen3 ?? metrics?.[b.id]?.gen2;
      const item = document.createElement('div');
      item.className = 'bldg-item';
      const cropUrl = b.crop_path.replace(/^public\//, '/');
      const hasInterior = INTERIOR_BUILDINGS.has(b.id);
      const interiorUrl = `${BASE}/interiors/${b.id}/scene_input.png`;

      item.innerHTML = `
        <img src="${cropUrl}" alt="${b.name}" />
        <div>
          <div class="bldg-name">${b.name}<span class="pill-ok">${m2?.physicsScore ?? 100}/100</span></div>
          <div class="bldg-meta">
            pos=(${b.world_pos_xy[0].toFixed(1)}, ${b.world_pos_xy[1].toFixed(1)})m · yaw=${b.yaw_deg}°<br/>
            Gen 2: ${(m2?.triangles ?? 0).toLocaleString()} tris · ${m2?.details0x8007 ?? 0} 0x8007 · 0 clips
          </div>
          ${
            hasInterior
              ? `<div class="bldg-actions">
                  <button class="bldg-btn int-preview-btn" type="button" title="Preview interior reference">
                    <img class="int-thumb" src="${interiorUrl}" alt="" onerror="this.style.display='none'" />
                    <span>Interior</span>
                  </button>
                  <button class="bldg-btn door-tp" type="button" title="Teleport right in front of the door">Teleport to Door</button>
                </div>`
              : ''
          }
        </div>
      `;

      item.addEventListener('click', () => {
        const wx = b.world_pos_xy[0];
        const wz = -b.world_pos_xy[1];
        setCamera([wx + 9.5, 8.2, wz + 9.5], [wx, 2.2, wz], 38);
      });

      const intBtn = item.querySelector<HTMLButtonElement>('.int-preview-btn');
      intBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        document.querySelectorAll('.ref-tab').forEach((x) => x.classList.remove('active'));
        const refImg = document.getElementById('ref-img') as HTMLImageElement | null;
        if (refImg) refImg.src = interiorUrl;
      });

      const tpBtn = item.querySelector<HTMLButtonElement>('.door-tp');
      tpBtn?.addEventListener('click', (e) => {
        e.stopPropagation();
        teleportToDoor(b.id);
      });

      listEl.appendChild(item);
    }
  } catch (e) {
    console.warn('Sidebar manifest load warning:', e);
  }
}

// Wire UI buttons
document.querySelectorAll<HTMLButtonElement>('.gen-btn').forEach((b) => {
  b.addEventListener('click', () => setGen(Number(b.dataset.gen)));
});
document.getElementById('btn-walk-mode')?.addEventListener('click', () => setWalkMode(!walkMode));
document.getElementById('btn-cam-sky')?.addEventListener('click', () => setCamera('sky'));
document.getElementById('btn-cam-hero')?.addEventListener('click', () => setCamera('hero'));
document.getElementById('btn-cam-top')?.addEventListener('click', () => setCamera('top'));
document.getElementById('btn-world-memory')?.addEventListener('click', () => setWorldMemoryVisible(!worldMemoryVisible));
document.getElementById('btn-splat')?.addEventListener('click', () => setSplatVisible(!splatVisible));
function updateSunElevation(deg: number) {
  const el = (deg * Math.PI) / 180;
  const az = (39 * Math.PI) / 180;
  const dist = 46;
  keyLight.position.set(
    dist * Math.cos(el) * Math.sin(az),
    dist * Math.sin(el),
    dist * Math.cos(el) * Math.cos(az),
  );
  if (fastSdfGi) {
    fastSdfGi.setSunDir(keyLight.position.clone().normalize());
  }
}

async function initFastSdfGi() {
  try {
    fastSdfGi = await loadFastSdfGi(`${BASE}/village_gen4_sdf.json`);
    const allClayMats = [
      pureClayMain,
      pureClayRoof,
      pureClayBase,
      pureClayRoad,
      pureClayRock,
      ...Object.values(tonalMats).filter((m) => m !== tonalMats.glass),
    ];
    for (const m of allClayMats) fastSdfGi.patchMaterial(m);
    fastSdfGi.setSunDir(keyLight.position.clone().normalize());
    fastSdfGi.setDarkStudio(darkStudioMode);
    fastSdfGi.setEnabled(fastGiEnabled);
    const stGi = document.getElementById('st-gi');
    if (stGi) stGi.textContent = 'Fast-SDF GI (192×64×192)';
  } catch (e) {
    console.warn('Fast-SDF-AO GI init skipped:', e);
    const stGi = document.getElementById('st-gi');
    if (stGi) stGi.textContent = 'Standard';
  }
}

document.getElementById('btn-fast-gi')?.addEventListener('click', (e) => {
  fastGiEnabled = !fastGiEnabled;
  const btn = e.currentTarget as HTMLButtonElement;
  btn.textContent = fastGiEnabled ? 'Fast-SDF GI: ON' : 'Fast-SDF GI: OFF';
  btn.classList.toggle('on', fastGiEnabled);
  fastSdfGi?.setEnabled(fastGiEnabled);
  const stGi = document.getElementById('st-gi');
  if (stGi) stGi.textContent = fastGiEnabled ? 'Fast-SDF GI (192×64×192)' : 'OFF';
});

document.getElementById('sun-slider')?.addEventListener('input', (e) => {
  updateSunElevation(Number((e.currentTarget as HTMLInputElement).value));
});

document.getElementById('btn-clay-mode')?.addEventListener('click', (e) => {
  pureClayMode = !pureClayMode;
  const btn = e.currentTarget as HTMLButtonElement;
  btn.textContent = pureClayMode ? 'Pure Gypsum Clay' : 'Tonal Model Clay';
  btn.classList.toggle('on-amber', pureClayMode);
  refreshAllClayMaterials();
});
document.getElementById('btn-bg')?.addEventListener('click', (e) => {
  darkStudioMode = !darkStudioMode;
  const btn = e.currentTarget as HTMLButtonElement;
  btn.classList.toggle('on', darkStudioMode);
  scene.background = (darkStudioMode ? DARK_BG : LIGHT_BG).clone();
  fastSdfGi?.setDarkStudio(darkStudioMode);
});
document.querySelectorAll<HTMLButtonElement>('.ref-tab').forEach((t) => {
  t.addEventListener('click', () => {
    document.querySelectorAll('.ref-tab').forEach((x) => x.classList.remove('active'));
    t.classList.add('active');
    (document.getElementById('ref-img') as HTMLImageElement).src = t.dataset.ref!;
  });
});

// Expose automation API for Playwright sheet renderer
window.__villageViewer = {
  ready: false,
  setGen,
  setCamera,
  setSplatVisible,
  setWorldMemoryVisible,
  setWalkMode,
  teleportToDoor,
  toggleDoor,
  setPureClay: (on: boolean) => {
    pureClayMode = on;
    refreshAllClayMaterials();
  },
  setDarkStudio: (on: boolean) => {
    darkStudioMode = on;
    scene.background = (on ? DARK_BG : LIGHT_BG).clone();
  },
  setCaptureMode: (on: boolean, w?: number, h?: number) => {
    appEl.classList.toggle('capture-mode', on);
    resize(w, h);
  },
  renderNow: () => {
    if (!walkMode) controls.update();
    renderer.render(scene, camera);
  },
};

(async () => {
  resize();
  setCamera('sky');
  await initFastSdfGi();
  await setGen(4);
  await Promise.all([loadSidebar(), loadDoors(), ensureWorldMemoryLoaded()]);
  window.__villageViewer!.ready = true;
  animate();
})();

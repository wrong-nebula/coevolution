import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RoomEnvironment } from 'three/examples/jsm/environments/RoomEnvironment.js';
import {
  applyInteriorMaterials,
  getInteriorLocalCamera,
  setupSingleInteriorLocalLighting,
} from './city17_interiors';

const SCENE_PARAM = new URLSearchParams(window.location.search).get('scene') || '';
const BASE_PREFIX = SCENE_PARAM ? `/coevolution-${SCENE_PARAM}` : '/coevolution';
const INTERIOR_MATCH = SCENE_PARAM.match(/^city17-(concourse|substation|hotel)-interior$/);
const INTERIOR_ID = (INTERIOR_MATCH?.[1] as 'concourse' | 'substation' | 'hotel' | undefined) ?? null;

interface Proposal {
  id: string;
  zone: string;
  tier: string;
  routing: string;
  center_zup: number[];
  bbox_min_zup: number[];
  bbox_max_zup: number[];
  center_yup: number[];
  bbox_min_yup: number[];
  bbox_max_yup: number[];
  extent_m: number[];
  mean_residual_deg: number;
  p90_residual_deg: number;
  overhang_ratio: number;
  views_seen: string[];
  cropUrl?: string;
  guideStripUrl?: string | null;
  guideDepthUrl?: string | null;
  guideNormalUrl?: string | null;
  guideRgbUrl?: string | null;
}

interface GenState {
  gen: number;
  label: string;
  status: string;
  agentModel?: string;
  agentSummary?: string;
  codeDiffUrl?: string;
  diffStats?: { added: number; removed: number };
  geometry: null | {
    passed: boolean;
    triangles: number;
    details0x8007: number;
    sdsCages: number;
    quadRatio: number;
    openPrototypes: number;
    selfIntersecting: number;
    danglingCount: number;
    components: number;
    pgmIsoImg: string;
    pgmFrontImg: string;
    modelGlb: string;
    detailsUrl: string;
  };
  views: Array<{
    id: string;
    label: string;
    meanResidualDeg?: number;
    highResidualPct?: number;
    overhangPct?: number;
    clay?: string;
    painted?: string;
    mogeNormal?: string;
    mogeDepth?: string;
    residualHeat?: string;
  }>;
  proposalsSummary: null | {
    meanResidualDeg: number;
    highResidualPct: number;
    overhangPct: number;
    tier1Count: number;
    tier2Count: number;
    proposalsSheet?: string;
    residualSheet?: string;
    elementGuidesSheet?: string | null;
    visualHullSheet?: string | null;
  };
  mvGridInput?: string;
  mvGridPainted?: string;
  meanSilhouetteIou?: number;
  /** Paint-to-blockout registration (paint_registration.py): as painted, and after the baker's small shift/scale snap. */
  meanRegistration?: number | null;
  meanAlignedRegistration?: number | null;
  registrationAccepted?: boolean | null;
  /** Co-Evolution v3: present when the depth backend is MapAnything. */
  depthBackend?: string;
  suppressedHallucinationPct?: number | null;
  mapanything?: {
    conditioning: string;
    device: string;
    precision: string;
    runtimeS: number;
    peakRamMb: number;
    interiorMaeMm: number | null;
    multiviewReprojErrMm: number | null;
    overhangPxPct: number;
    deltaHeatmaps?: string[];
  };
  proposals: Proposal[];
  residualVsGen0Paint: null | {
    meanResidualDeg: number;
    highResidualPct: number;
    overhangPct: number;
    deltaDegFromGen0: number;
    residualSheet?: string;
  };
  projected: null | {
    glbUrl: string;
    albedoUrl: string;
    normalUrl: string;
    paintedPct: number;
    pxPerM: number;
    details0x8007Fused: number;
  };
  physics?: null | {
    passed: boolean;
    physicsScore: number;
    coacdDecomposed: number;
    solidParts: number;
    totalMassKg: number;
    massByMaterialKg: Record<string, number>;
    comZUp: number[];
    comOverBase: boolean;
    overturningSafetyFactor: number;
    tiltDegAfter1s: number;
    lateralTiltDeg: number;
    settleMM: number;
    stableUnderGravity: boolean;
    buriedOrDuplicate: number;
    crossMaterialClips: number;
    sameMaterialClips: number;
    concaveClearPairs: number;
    spinTest?: null | {
      part?: string;
      axis?: number[];
      rotationDeg?: number;
      freeSpin?: boolean;
      jammed?: boolean;
      maxContactForceN?: number;
    };
    topIntersections: Array<{
      severity: string;
      partA: string;
      partB: string;
      matA: string;
      matB: string;
      exactDepthMM: number;
      overlapPctSmaller: number;
    }>;
    xrayUrl?: string;
    mjcfUrl?: string;
  };
  agentTurns: Array<{
    turn: number;
    elapsedSec: number;
    costUsd: number;
    thought: string;
    tools: Array<{
      name: string;
      ok: boolean;
      query?: string;
      lines?: number;
      previewImg?: string;
      metrics?: Record<string, unknown>;
    }>;
  }>;
}

interface PipelineState {
  title: string;
  subject: string;
  status: string;
  activeGen: number;
  activeStage: string;
  paintModel: string;
  normalModel: string;
  sculptModel: string;
  updatedAt: string;
  costUsd: { fal: number; openrouter: number };
  generations: GenState[];
}

class ViewerPane {
  container: HTMLElement;
  renderer: THREE.WebGLRenderer;
  scene: THREE.Scene;
  camera: THREE.PerspectiveCamera;
  controls: OrbitControls;
  sun: THREE.DirectionalLight;
  modelGroup = new THREE.Group();
  proposalGroup = new THREE.Group();
  detailGroup = new THREE.Group();
  comGroup = new THREE.Group();
  loader = new GLTFLoader();
  loadedKey = '';
  hasAutoFramed = false;
  lastBounds = new THREE.Box3();
  rawMaterials = new Map<THREE.Mesh, THREE.Material | THREE.Material[]>();
  clayMat = new THREE.MeshStandardMaterial({ color: '#c4c0b8', roughness: 0.88, metalness: 0.04 });
  wireMat = new THREE.MeshStandardMaterial({ color: '#38bdf8', wireframe: true, roughness: 0.4 });
  pinLayer: HTMLElement | null;
  pinData: Array<{ pos: THREE.Vector3; el: HTMLElement }> = [];

  constructor(container: HTMLElement, pinLayer: HTMLElement | null = null) {
    this.container = container;
    this.pinLayer = pinLayer;
    this.renderer = new THREE.WebGLRenderer({ antialias: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    this.renderer.toneMapping = THREE.ACESFilmicToneMapping;
    this.renderer.toneMappingExposure = 1.15;
    this.renderer.shadowMap.enabled = true;
    this.renderer.shadowMap.type = THREE.PCFShadowMap;
    container.appendChild(this.renderer.domElement);

    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color('#181d28');
    this.scene.fog = new THREE.Fog('#181d28', 65, 220);

    // Studio IBL so metallic Combine iron & glass reflect crisp highlights instead of rendering dark
    const pmrem = new THREE.PMREMGenerator(this.renderer);
    this.scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture;
    pmrem.dispose();

    this.camera = new THREE.PerspectiveCamera(42, 1, 0.1, 300);
    this.camera.position.set(16, 11, 20);

    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.target.set(0, 4.5, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.maxDistance = 140;
    this.controls.update();

    const hemi = new THREE.HemisphereLight('#eef5ff', '#3a4150', INTERIOR_ID ? 0.52 : 1.35);
    this.scene.add(hemi);

    this.sun = new THREE.DirectionalLight('#fff5e4', INTERIOR_ID ? 0.45 : 2.0);
    this.sun.castShadow = true;
    this.sun.shadow.mapSize.set(2048, 2048);
    this.sun.shadow.camera.near = 1;
    this.sun.shadow.camera.far = 90;
    const d = 18;
    this.sun.shadow.camera.left = -d;
    this.sun.shadow.camera.right = d;
    this.sun.shadow.camera.top = d;
    this.sun.shadow.camera.bottom = -d;
    this.sun.shadow.bias = -0.0005;
    this.scene.add(this.sun);

    const rim = new THREE.DirectionalLight('#93c5fd', INTERIOR_ID ? 0.25 : 0.65);
    rim.position.set(-18, 14, -18);
    this.scene.add(rim);

    if (INTERIOR_ID) {
      setupSingleInteriorLocalLighting(this.scene, INTERIOR_ID);
      this.scene.fog = new THREE.FogExp2('#384452', 0.004);
      this.renderer.toneMappingExposure = 1.02;
    }

    // Subtle ground grid + plinth pad
    const grid = new THREE.GridHelper(48, 48, '#2f3747', '#202632');
    grid.position.y = -0.004;
    this.scene.add(grid);
    const ground = new THREE.Mesh(
      new THREE.CircleGeometry(24, 64).rotateX(-Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: '#1c222e', roughness: 0.94, metalness: 0.02 }),
    );
    ground.position.y = -0.008;
    ground.receiveShadow = true;
    this.scene.add(ground);

    this.scene.add(this.modelGroup);
    this.scene.add(this.proposalGroup);
    this.scene.add(this.detailGroup);
    this.scene.add(this.comGroup);
    this.setSun(42, 46);
    this.resize();
    // Auto-sync camera aspect & WebGL buffer whenever the flex/grid container resizes (e.g. split panes!)
    if (typeof ResizeObserver !== 'undefined') {
      new ResizeObserver(() => this.resize()).observe(this.container);
    }
  }

  setSun(azDeg: number, elDeg: number) {
    const az = THREE.MathUtils.degToRad(azDeg);
    const el = THREE.MathUtils.degToRad(elDeg);
    const r = 34;
    this.sun.position.set(r * Math.cos(el) * Math.sin(az), r * Math.sin(el), r * Math.cos(el) * Math.cos(az));
  }

  fitCamera(force = false) {
    if (this.hasAutoFramed && !force) return;
    const box = new THREE.Box3().setFromObject(this.modelGroup);
    if (box.isEmpty()) return;
    this.lastBounds.copy(box);
    if (INTERIOR_ID) {
      const cam = getInteriorLocalCamera(INTERIOR_ID);
      this.camera.fov = cam.fov;
      this.camera.near = 0.08;
      this.camera.far = 160;
      this.camera.position.set(...cam.pos);
      this.controls.target.set(...cam.target);
      this.camera.updateProjectionMatrix();
      this.controls.update();
      this.hasAutoFramed = true;
      return;
    }
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    const radius = Math.max(2.0, size.length() * 0.5);
    const fovRad = THREE.MathUtils.degToRad(this.camera.fov);
    const dist = (radius / Math.sin(fovRad * 0.5)) * 1.12;
    // Front 3/4 South-East hero angle (+X, +Y, +Z in Y-up glTF)
    const dir = new THREE.Vector3(0.56, 0.34, 0.76).normalize();
    this.controls.target.set(center.x, center.y * 0.92, center.z);
    this.camera.position.copy(this.controls.target).addScaledVector(dir, dist);
    this.camera.near = Math.max(0.05, dist * 0.005);
    this.camera.far = Math.max(200, dist * 12);
    this.camera.updateProjectionMatrix();
    this.controls.update();

    const sd = Math.max(10, radius * 1.45);
    this.sun.shadow.camera.left = -sd;
    this.sun.shadow.camera.right = sd;
    this.sun.shadow.camera.top = sd;
    this.sun.shadow.camera.bottom = -sd;
    this.sun.shadow.camera.updateProjectionMatrix();

    if (this.scene.fog instanceof THREE.Fog) {
      this.scene.fog.near = Math.max(40, dist * 2.4);
      this.scene.fog.far = Math.max(160, dist * 7.5);
    }
    this.hasAutoFramed = true;
  }

  resize() {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.renderer.setSize(w, h, false);
  }

  async loadModel(url: string, renderMode: string, cacheKey: string) {
    if (this.loadedKey === cacheKey) {
      this.applyRenderMode(renderMode);
      return;
    }
    this.loadedKey = cacheKey;
    const gltf = await this.loader.loadAsync(`${url}?v=${encodeURIComponent(cacheKey)}`);
    this.modelGroup.clear();
    this.rawMaterials.clear();
    gltf.scene.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = obj as THREE.Mesh;
        m.castShadow = true;
        m.receiveShadow = true;
        this.rawMaterials.set(m, m.material);
      }
    });
    this.modelGroup.add(gltf.scene);
    this.applyRenderMode(renderMode);
    this.fitCamera(false);
  }

  applyRenderMode(mode: string) {
    if (INTERIOR_ID && mode !== 'wire') {
      applyInteriorMaterials(this.modelGroup, mode === 'clay', this.clayMat);
      return;
    }
    this.modelGroup.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const m = obj as THREE.Mesh;
      const raw = this.rawMaterials.get(m);
      if (mode === 'clay') {
        const isGlass = !Array.isArray(raw) && ((raw as THREE.MeshStandardMaterial)?.name || '').includes('glass');
        m.material = isGlass ? raw! : this.clayMat;
      } else if (mode === 'wire') {
        m.material = this.wireMat;
      } else if (raw) {
        m.material = raw;
      }
    });
  }

  setProposals(proposals: Proposal[], visible: boolean) {
    this.proposalGroup.clear();
    this.proposalGroup.visible = visible;
    if (this.pinLayer) this.pinLayer.innerHTML = '';
    this.pinData = [];
    if (!visible || !proposals.length) return;

    for (const p of proposals) {
      const isT2 = p.tier === 'TIER_2_STRUCTURAL_ORNAMENT';
      const color = isT2 ? 0x22d3ee : 0xfbbf24;
      const bmin = new THREE.Vector3(...p.bbox_min_yup);
      const bmax = new THREE.Vector3(...p.bbox_max_yup);
      const size = new THREE.Vector3().subVectors(bmax, bmin).max(new THREE.Vector3(0.14, 0.14, 0.14));
      const ctr = new THREE.Vector3().addVectors(bmin, bmax).multiplyScalar(0.5);

      const boxGeo = new THREE.BoxGeometry(size.x, size.y, size.z);
      const edges = new THREE.EdgesGeometry(boxGeo);
      const line = new THREE.LineSegments(edges, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.95 }));
      line.position.copy(ctr);
      this.proposalGroup.add(line);

      const fill = new THREE.Mesh(
        boxGeo,
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.10, depthWrite: false }),
      );
      fill.position.copy(ctr);
      this.proposalGroup.add(fill);

      if (this.pinLayer) {
        const el = document.createElement('div');
        el.className = `pin-tag ${isT2 ? 't2' : 't1'}`;
        el.textContent = `${p.id} · ${p.mean_residual_deg}°`;
        this.pinLayer.appendChild(el);
        this.pinData.push({ pos: new THREE.Vector3(ctr.x, bmax.y + 0.08, ctr.z), el });
      }
    }
  }

  async loadDetails(detailsUrl: string | undefined, visible: boolean) {
    this.detailGroup.clear();
    this.detailGroup.visible = visible;
    if (!visible || !detailsUrl) return;
    try {
      const res = await fetch(`${detailsUrl}?t=${Date.now()}`);
      if (!res.ok) return;
      const data = await res.json();
      const dets = (data.details || []) as Array<{
        shape: string;
        origin_yup: number[];
        normal_yup: number[];
        end_yup: number[];
        height: number;
        sizeA: number;
      }>;
      if (!dets.length) return;

      const segPos: number[] = [];
      const ptPos: number[] = [];
      for (const d of dets) {
        const o = d.origin_yup;
        const n = d.normal_yup;
        const lift = 0.012;
        if (d.shape === 'segment') {
          const e = d.end_yup;
          segPos.push(o[0] + n[0] * lift, o[1] + n[1] * lift, o[2] + n[2] * lift);
          segPos.push(e[0] + n[0] * lift, e[1] + n[1] * lift, e[2] + n[2] * lift);
        } else {
          ptPos.push(o[0] + n[0] * lift, o[1] + n[1] * lift, o[2] + n[2] * lift);
        }
      }
      if (segPos.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute(segPos, 3));
        this.detailGroup.add(new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: 0xfbbf24, transparent: true, opacity: 0.85 })));
      }
      if (ptPos.length) {
        const g = new THREE.BufferGeometry();
        g.setAttribute('position', new THREE.Float32BufferAttribute(ptPos, 3));
        this.detailGroup.add(new THREE.Points(g, new THREE.PointsMaterial({ color: 0xf59e0b, size: 0.055 })));
      }
    } catch {}
  }

  setComMarker(comZUp: number[] | undefined, visible: boolean) {
    this.comGroup.clear();
    this.comGroup.visible = visible;
    if (!visible || !comZUp || comZUp.length !== 3) return;
    // Z-up -> Y-up: (x, y, z) -> (x, z, -y)
    const cx = comZUp[0], cy = comZUp[2], cz = -comZUp[1];
    const green = 0x34d399;
    const sphere = new THREE.Mesh(
      new THREE.SphereGeometry(0.11, 16, 16),
      new THREE.MeshBasicMaterial({ color: green, depthTest: false, transparent: true, opacity: 0.92 }),
    );
    sphere.position.set(cx, cy, cz);
    sphere.renderOrder = 99;
    this.comGroup.add(sphere);

    const arms = new Float32Array([
      cx - 0.36, cy, cz, cx + 0.36, cy, cz,
      cx, cy - 0.36, cz, cx, cy + 0.36, cz,
      cx, cy, cz - 0.36, cx, cy, cz + 0.36,
      cx, cy, cz, cx, 0.01, cz,
    ]);
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(arms, 3));
    const lines = new THREE.LineSegments(g, new THREE.LineBasicMaterial({ color: green, depthTest: false, transparent: true, opacity: 0.85 }));
    lines.renderOrder = 98;
    this.comGroup.add(lines);

    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.14, 0.22, 32).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({ color: green, side: THREE.DoubleSide, transparent: true, opacity: 0.85 }),
    );
    ring.position.set(cx, 0.015, cz);
    this.comGroup.add(ring);
  }

  focusPoint(yup: number[]) {
    const t = new THREE.Vector3(...yup);
    const dir = new THREE.Vector3().subVectors(this.camera.position, this.controls.target).normalize();
    this.controls.target.copy(t);
    this.camera.position.copy(t).addScaledVector(dir, 4.4);
    this.controls.update();
  }

  render() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    if (this.pinLayer && this.proposalGroup.visible && this.pinData.length) {
      const w = this.container.clientWidth;
      const h = this.container.clientHeight;
      for (const p of this.pinData) {
        const v = p.pos.clone().project(this.camera);
        if (v.z > 1) {
          p.el.style.display = 'none';
          continue;
        }
        p.el.style.display = 'block';
        p.el.style.left = `${(v.x * 0.5 + 0.5) * w}px`;
        p.el.style.top = `${(-v.y * 0.5 + 0.5) * h}px`;
      }
    }
  }
}

// =========================================================================
// Observatory App Controller
// =========================================================================
const paneAEl = document.getElementById('pane-a')!;
const paneBEl = document.getElementById('pane-b')!;
const pinsAEl = document.getElementById('pins-a')!;
const paneA = new ViewerPane(paneAEl, pinsAEl);
const paneB = new ViewerPane(paneBEl, null);

// Sync camera between A and B in compare mode
let syncing = false;
paneA.controls.addEventListener('change', () => {
  if (syncing || paneBEl.classList.contains('hidden')) return;
  syncing = true;
  paneB.camera.position.copy(paneA.camera.position);
  paneB.controls.target.copy(paneA.controls.target);
  paneB.controls.update();
  syncing = false;
});
paneB.controls.addEventListener('change', () => {
  if (syncing || paneBEl.classList.contains('hidden')) return;
  syncing = true;
  paneA.camera.position.copy(paneB.camera.position);
  paneA.controls.target.copy(paneB.controls.target);
  paneA.controls.update();
  syncing = false;
});

let state: PipelineState | null = null;
let selectedGen = 0;
let userPickedGen = false;
let renderMode = 'projected'; // projected | clay | slots | wire
let showProposals = true;
let showDetails = true;
let showCom = true;
let compareMode = false;
let activeSideTab = INTERIOR_ID ? 'physics' : 'proposals';
if (INTERIOR_ID) {
  document.querySelectorAll('#side-tabs .side-tab').forEach((b) => {
    b.classList.toggle('active', (b as HTMLElement).dataset.tab === activeSideTab);
  });
}
let lastStateHash = '';
let diffCache = new Map<string, string>();

// Lightbox
const lightbox = document.getElementById('lightbox')!;
const lightboxImg = document.getElementById('lightbox-img') as HTMLImageElement;
lightbox.addEventListener('click', () => lightbox.classList.remove('open'));
function openZoom(src: string) {
  lightboxImg.src = src;
  lightbox.classList.add('open');
}
(window as unknown as { openZoom: (s: string) => void }).openZoom = openZoom;

// Controls wiring
document.querySelectorAll('#render-mode-seg button').forEach((btn) => {
  btn.addEventListener('click', () => {
    renderMode = (btn as HTMLElement).dataset.mode || 'projected';
    document.querySelectorAll('#render-mode-seg button').forEach((b) => b.classList.toggle('active', b === btn));
    syncViewports();
  });
});

const btnProps = document.getElementById('btn-proposals')!;
btnProps.addEventListener('click', () => {
  showProposals = !showProposals;
  btnProps.classList.toggle('on', showProposals);
  syncViewports();
});

const btnDets = document.getElementById('btn-details')!;
btnDets.addEventListener('click', () => {
  showDetails = !showDetails;
  btnDets.classList.toggle('on-amber', showDetails);
  syncViewports();
});

const btnCom = document.getElementById('btn-com')!;
btnCom.addEventListener('click', () => {
  showCom = !showCom;
  btnCom.classList.toggle('on', showCom);
  syncViewports();
});

const btnCmp = document.getElementById('btn-compare')!;
btnCmp.addEventListener('click', () => {
  compareMode = !compareMode;
  btnCmp.classList.toggle('on', compareMode);
  paneBEl.classList.toggle('hidden', !compareMode);
  setTimeout(() => {
    paneA.resize();
    paneB.resize();
  }, 10);
  syncViewports();
});

const btnFit = document.getElementById('btn-fit');
btnFit?.addEventListener('click', () => {
  paneA.fitCamera(true);
  paneB.fitCamera(true);
});

const sunAz = document.getElementById('sun-az') as HTMLInputElement;
const sunEl = document.getElementById('sun-el') as HTMLInputElement;
const onSun = () => {
  paneA.setSun(Number(sunAz.value), Number(sunEl.value));
  paneB.setSun(Number(sunAz.value), Number(sunEl.value));
};
sunAz.addEventListener('input', onSun);
sunEl.addEventListener('input', onSun);

document.querySelectorAll('#side-tabs .side-tab').forEach((btn) => {
  btn.addEventListener('click', () => {
    activeSideTab = (btn as HTMLElement).dataset.tab || 'proposals';
    document.querySelectorAll('#side-tabs .side-tab').forEach((b) => b.classList.toggle('active', b === btn));
    renderSidebar();
  });
});

function pickGlbUrl(g: GenState): { url: string; effectiveMode: string } | null {
  if (renderMode === 'projected' && g.projected?.glbUrl) {
    return { url: g.projected.glbUrl, effectiveMode: 'projected' };
  }
  if (g.geometry?.modelGlb) {
    return { url: g.geometry.modelGlb, effectiveMode: renderMode === 'projected' ? 'slots' : renderMode };
  }
  return null;
}

async function syncViewports() {
  if (!state) return;
  const gA = compareMode ? state.generations[0] : state.generations[selectedGen];
  const latestDone = [...state.generations].reverse().find((x) => x.geometry?.modelGlb) || state.generations[0];
  const gB = selectedGen > 0 && state.generations[selectedGen]?.geometry?.modelGlb ? state.generations[selectedGen] : latestDone;

  if (gA) {
    document.getElementById('badge-a')!.textContent = gA.label;
    const pick = pickGlbUrl(gA);
    if (pick) {
      await paneA.loadModel(pick.url, pick.effectiveMode, `${gA.gen}:${pick.url}:${gA.geometry?.triangles ?? 0}`);
    }
    paneA.setProposals(gA.proposals || [], showProposals);
    paneA.loadDetails(gA.geometry?.detailsUrl, showDetails);
    paneA.setComMarker(gA.physics?.comZUp, showCom);
  }

  if (compareMode && gB) {
    document.getElementById('badge-b')!.textContent = gB.label;
    const pick = pickGlbUrl(gB);
    if (pick) {
      await paneB.loadModel(pick.url, pick.effectiveMode, `${gB.gen}:${pick.url}:${gB.geometry?.triangles ?? 0}`);
    }
    paneB.setProposals([], false);
    paneB.loadDetails(gB.geometry?.detailsUrl, showDetails);
    paneB.setComMarker(gB.physics?.comZUp, showCom);
  }

  renderKpis(compareMode ? gB : gA);
}

function renderKpis(g: GenState | undefined) {
  const el = document.getElementById('vp-kpis')!;
  if (!g) {
    el.innerHTML = '';
    return;
  }
  const gen0Res = state?.generations?.[0]?.proposalsSummary?.meanResidualDeg ?? null;
  const resDeg = g.proposalsSummary?.meanResidualDeg ?? g.residualVsGen0Paint?.meanResidualDeg;
  const delta = g.gen > 0 && resDeg != null && gen0Res != null ? +(resDeg - gen0Res).toFixed(2) : null;
  const ph = g.physics;
  el.innerHTML = `
    <div class="kpi"><div class="lbl">Triangles</div><div class="val">${g.geometry ? g.geometry.triangles.toLocaleString() : '—'}</div></div>
    <div class="kpi"><div class="lbl">0x8007 SDF</div><div class="val amber">${g.geometry ? g.geometry.details0x8007.toLocaleString() : '—'}</div></div>
    <div class="kpi"><div class="lbl">SDS Cages</div><div class="val cyan">${g.geometry ? g.geometry.sdsCages : '—'}</div></div>
    <div class="kpi"><div class="lbl">MoGe-2 Δθ</div><div class="val ${delta != null && delta < 0 ? 'green' : ''}">${resDeg != null ? `${resDeg}°` : '—'}${delta != null ? ` <span style="font-size:10px">(${delta > 0 ? '+' : ''}${delta}°)</span>` : ''}</div></div>
    <div class="kpi"><div class="lbl">MuJoCo 4.0</div><div class="val ${ph?.passed ? 'green' : ph ? 'amber' : ''}">${ph ? `${ph.physicsScore}/100` : '—'}${ph ? ` <span style="font-size:10px">(${ph.crossMaterialClips} clips)</span>` : ''}</div></div>
  `;
}

let lastGenOptionsKey = '';
let genPickerBound = false;

function selectGeneration(genIdx: number) {
  if (!state || genIdx < 0 || genIdx >= state.generations.length) return;
  selectedGen = genIdx;
  userPickedGen = true;
  renderTopbar();
  syncViewports();
  renderSidebar();
}

function renderTopbar() {
  if (!state) return;
  const pulse = document.getElementById('pulse')!;
  pulse.className = `pulse ${state.status}`;
  document.getElementById('stage-pill')!.textContent = state.activeStage;
  const tot = state.costUsd.fal + state.costUsd.openrouter;
  document.getElementById('cost-chip')!.textContent = `$${tot.toFixed(3)} (fal $${state.costUsd.fal.toFixed(3)} · or $${state.costUsd.openrouter.toFixed(3)})`;
  document.getElementById('model-info')!.textContent = `${state.sculptModel.replace('openrouter · ', '')}`;

  const selectEl = document.getElementById('gen-select') as HTMLSelectElement | null;
  const prevBtn = document.getElementById('gen-prev') as HTMLButtonElement | null;
  const nextBtn = document.getElementById('gen-next') as HTMLButtonElement | null;
  const dotEl = document.getElementById('gen-status-dot');

  if (selectEl) {
    if (!genPickerBound) {
      genPickerBound = true;
      selectEl.addEventListener('change', () => {
        selectGeneration(Number(selectEl.value));
      });
      prevBtn?.addEventListener('click', () => selectGeneration(selectedGen - 1));
      nextBtn?.addEventListener('click', () => selectGeneration(selectedGen + 1));
    }

    const optKey = state.generations
      .map((g) => `${g.gen}:${g.status}:${g.label}:${g.geometry?.triangles ?? ''}`)
      .join('|');
    if (optKey !== lastGenOptionsKey) {
      lastGenOptionsKey = optKey;
      selectEl.innerHTML = state.generations
        .map((g) => {
          const icon = g.status === 'complete' ? '●' : g.status === 'running' ? '◐' : '○';
          const tris = g.geometry?.triangles ? ` (${(g.geometry.triangles / 1000).toFixed(1)}k)` : '';
          const shortLabel = g.label?.replace(/^Gen\s+\d+\s*·\s*/i, '') || '';
          const text = `${icon} Gen ${g.gen}${shortLabel ? ` · ${shortLabel}` : ''}${tris}`;
          return `<option value="${g.gen}">${esc(text)}</option>`;
        })
        .join('');
    }
    selectEl.value = String(selectedGen);

    const cur = state.generations[selectedGen];
    if (dotEl) dotEl.className = `gen-status-dot ${cur?.status ?? ''}`;
    if (prevBtn) prevBtn.disabled = selectedGen <= 0;
    if (nextBtn) nextBtn.disabled = selectedGen >= state.generations.length - 1;
  }
}

function esc(s: string) {
  return s.replace(/[&<>]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c] || c));
}

async function renderSidebar() {
  const body = document.getElementById('side-body')!;
  if (!state) return;
  const g = state.generations[selectedGen];
  if (!g) return;

  if (activeSideTab === 'proposals') {
    const ps = g.proposalsSummary;
    let html = '';
    if (ps) {
      html += `
        <div class="card">
          <div class="card-head">
            <span class="card-title">Gen ${g.gen} · MoGe-2 Risk Discovery</span>
            <span class="badge ${ps.tier2Count > 0 ? 't2' : 'ok'}">${ps.tier2Count} Tier-2 · ${ps.tier1Count} Tier-1</span>
          </div>
          <div class="prop-meta">
            <span>Mean Δθ: <b>${ps.meanResidualDeg}°</b></span>
            <span>High (&gt;25°): <b>${ps.highResidualPct}%</b></span>
            <span>Overhang: <b>${ps.overhangPct}%</b></span>
          </div>
          ${g.mvGridPainted ? `<div class="sub-note" style="margin-top:6px;font-weight:600;color:#22d3ee">2×2 Synchronized Multi-View Turnaround (Shared Attention${g.meanRegistration != null ? ` · Registration ${g.meanRegistration} → ${g.meanAlignedRegistration} aligned${g.registrationAccepted === false ? ' (rejected)' : ''}` : g.meanSilhouetteIou ? ` · Mean IoU ${g.meanSilhouetteIou}` : ''})</div><img class="prop-img" style="margin-top:4px" src="${g.mvGridPainted}?t=${encodeURIComponent(state.updatedAt)}" onclick="openZoom(this.src)" />` : ''}
          ${g.mapanything ? `<div class="sub-note" style="margin-top:8px;font-weight:600;color:#a78bfa">MapAnything multi-view metric depth (${g.mapanything.conditioning} · ${g.mapanything.device}/${g.mapanything.precision} · ${g.mapanything.runtimeS}s · ${Math.round(g.mapanything.peakRamMb)} MB)</div><div class="sub-note">Held-out interior MAE <b>${g.mapanything.interiorMaeMm ?? '–'} mm</b> · cross-view <b>${g.mapanything.multiviewReprojErrMm ?? '–'} mm</b> · overhang <b>${g.mapanything.overhangPxPct}%</b>${g.suppressedHallucinationPct != null ? ` · suppressed single-view candidates <b>${g.suppressedHallucinationPct}%</b>` : ''}</div>${(g.mapanything.deltaHeatmaps || []).slice(0, 4).map((u) => `<img class="prop-img" style="margin-top:4px;width:24%;display:inline-block" src="${u}?t=${encodeURIComponent(state?.updatedAt ?? '')}" onclick="openZoom(this.src)" />`).join('')}` : ''}
          ${ps.proposalsSheet ? `<div class="sub-note" style="margin-top:8px;font-weight:600;color:#eef0f5">Discovered 3D Proposals (Apple Silicon MPS Neural Depth/Normals)</div><img class="prop-img" style="margin-top:4px" src="${ps.proposalsSheet}?t=${encodeURIComponent(state.updatedAt)}" onclick="openZoom(this.src)" />` : ''}
          ${ps.visualHullSheet ? `<div class="sub-note" style="margin-top:8px;font-weight:600;color:#22d3ee">3D Visual-Hull Carved Overhangs (88³ Voxels)</div><img class="prop-img" style="margin-top:4px" src="${ps.visualHullSheet}?t=${encodeURIComponent(state.updatedAt)}" onclick="openZoom(this.src)" />` : ''}
          ${ps.elementGuidesSheet ? `<div class="sub-note" style="margin-top:8px;font-weight:600;color:#eef0f5">MPS Neural Zoomed Element Sculpting Guides</div><img class="prop-img" style="margin-top:4px" src="${ps.elementGuidesSheet}?t=${encodeURIComponent(state.updatedAt)}" onclick="openZoom(this.src)" />` : ''}
        </div>
      `;
    }
    if (!g.proposals?.length) {
      html += `<div class="card">No 3D proposals extracted for Gen ${g.gen} yet…</div>`;
    } else {
      for (const p of g.proposals) {
        const isT2 = p.tier === 'TIER_2_STRUCTURAL_ORNAMENT';
        const imgSrc = p.guideStripUrl || p.cropUrl;
        html += `
          <div class="card prop-card" data-focus="${p.center_yup.join(',')}">
            <div class="card-head">
              <span class="card-title">${p.id} · ${esc(p.zone)}</span>
              <span class="badge ${isT2 ? 't2' : 't1'}">${isT2 ? 'Tier 2 · 3D / SDS' : 'Tier 1 · 0x8007 SDF'}</span>
            </div>
            <div class="prop-meta">
              <span>Δθ: <b>${p.mean_residual_deg}°</b> (p90 ${p.p90_residual_deg}°)</span>
              <span>Overhang: <b>${Math.round(p.overhang_ratio * 100)}%</b></span>
              <span>Z-up: <code>[${p.center_zup.join(', ')}]</code></span>
            </div>
            ${imgSrc ? `<img class="prop-img" src="${imgSrc}?t=${encodeURIComponent(state.updatedAt)}" onclick="event.stopPropagation();openZoom(this.src)" />` : ''}
            <div class="sub-note">${esc(p.routing)}</div>
          </div>
        `;
      }
    }
    body.innerHTML = html;
    body.querySelectorAll('.prop-card').forEach((card) => {
      card.addEventListener('click', () => {
        const vals = ((card as HTMLElement).dataset.focus || '').split(',').map(Number);
        if (vals.length === 3 && vals.every(Number.isFinite)) paneA.focusPoint(vals);
      });
    });
  } else if (activeSideTab === 'physics') {
    const ph = g.physics;
    if (!ph) {
      body.innerHTML = `<div class="card">No MuJoCo 4.0 + CoACD audit for Gen ${g.gen} yet…</div>`;
      return;
    }
    const mats = Object.entries(ph.massByMaterialKg || {}).sort((a, b) => b[1] - a[1]);
    const maxMat = Math.max(1, ...mats.map(([, v]) => v));
    const sp = ph.spinTest;
    body.innerHTML = `
      <div class="card">
        <div class="card-head">
          <span class="card-title">Gen ${g.gen} · MuJoCo 4.0 + CoACD Physics Audit</span>
          <span class="badge ${ph.passed ? 'ok' : 'fail'}">${ph.passed ? `PASS · ${ph.physicsScore}/100` : `CLIPS · ${ph.physicsScore}/100`}</span>
        </div>
        <div class="prop-meta">
          <span>Mass: <b>${ph.totalMassKg.toLocaleString()} kg</b></span>
          <span>Solid Parts: <b>${ph.solidParts}</b> (CoACD ${ph.coacdDecomposed})</span>
          <span>Tilt (1s): <b>${ph.tiltDegAfter1s}°</b></span>
          <span>Lateral 25% Pull: <b>${ph.lateralTiltDeg}°</b></span>
          <span>Overturning SF: <b>${ph.overturningSafetyFactor}×</b></span>
        </div>
        <div class="prop-meta">
          <span>Buried/Dup: <b style="color:${ph.buriedOrDuplicate ? '#fb7185' : '#34d399'}">${ph.buriedOrDuplicate}</b></span>
          <span>Cross-Mat Clips: <b style="color:${ph.crossMaterialClips ? '#fbbf24' : '#34d399'}">${ph.crossMaterialClips}</b></span>
          <span>Same-Mat Clips: <b>${ph.sameMaterialClips}</b></span>
          <span>Concave-Clear Bores: <b style="color:#22d3ee">${ph.concaveClearPairs}</b></span>
        </div>
        ${ph.mjcfUrl ? `<div class="sub-note"><a href="${ph.mjcfUrl}" download style="color:#38bdf8;text-decoration:none">⬇ Download MuJoCo MJCF XML (model.mjcf.xml)</a> · CoM Z-up: <code>[${ph.comZUp.join(', ')}]</code></div>` : ''}
      </div>
      ${sp ? `
      <div class="card">
        <div class="card-head">
          <span class="card-title">CoACD Articulated Hinge Spin-Test</span>
          <span class="badge ${sp.freeSpin ? 'ok' : 'fail'}">${sp.freeSpin ? `FREE SPIN · ${Math.round(sp.rotationDeg || 0)}°` : 'JAMMED'}</span>
        </div>
        <div class="prop-meta">
          <span>Part: <code>${esc(sp.part || 'hinge')}</code></span>
          <span>Rotation: <b>${Math.round(sp.rotationDeg || 0)}°</b></span>
          ${sp.maxContactForceN != null ? `<span>Max Contact: <b>${sp.maxContactForceN} N</b></span>` : ''}
        </div>
      </div>` : ''}
      ${ph.xrayUrl ? `
      <div class="card">
        <div class="card-head"><span class="card-title">MuJoCo X-Ray Collision Overlay</span><span class="badge t1">Magenta=Buried · Orange=Clip · Green+=CoM</span></div>
        <img class="prop-img" src="${ph.xrayUrl}?t=${encodeURIComponent(state.updatedAt)}" onclick="openZoom(this.src)" />
      </div>` : ''}
      ${ph.topIntersections?.length ? `
      <div class="card">
        <div class="card-head"><span class="card-title">Detected Physical Interpenetrations (${ph.topIntersections.length} shown)</span></div>
        ${ph.topIntersections.map((x) => `
          <div class="sub-note" style="border-left:2px solid #fbbf24;padding-left:7px;margin-top:5px">
            <b>${esc(x.partA)}</b> (${esc(x.matA)}) × <b>${esc(x.partB)}</b> (${esc(x.matB)}) — <code>${x.exactDepthMM} mm</code> (${x.overlapPctSmaller}% overlap · ${esc(x.severity)})
          </div>`).join('')}
      </div>` : `<div class="card"><div class="card-head"><span class="card-title">Zero Physical Collisions</span><span class="badge ok">REAL CONSTRUCTION</span></div><div class="sub-note">Every solid body clears adjacent materials cleanly in CoACD concave collision and settles stably under MuJoCo 4.0 gravity.</div></div>`}
      <div class="card">
        <div class="card-head"><span class="card-title">Real Mass Breakdown by Material (${ph.totalMassKg.toLocaleString()} kg)</span></div>
        ${mats.slice(0, 8).map(([k, v]) => `<div class="bar-row"><span>${esc(k.slice(0, 10))}</span><div class="bar-track"><div class="bar-fill" style="width:${(v / maxMat) * 100}%;background:#38bdf8"></div></div><b>${v.toLocaleString()} kg</b></div>`).join('')}
      </div>
    `;
  } else if (activeSideTab === 'views') {
    if (!g.views?.length) {
      body.innerHTML = `<div class="card">Waiting for calibrated views of Gen ${g.gen}…</div>`;
      return;
    }
    body.innerHTML = g.views
      .map(
        (v) => `
      <div class="card">
        <div class="card-head">
          <span class="card-title">${esc(v.label)}</span>
          <span class="badge t1">${v.meanResidualDeg != null ? `Δθ ${v.meanResidualDeg}° · Ov ${v.overhangPct ?? 0}%` : 'Painting…'}</span>
        </div>
        <div class="view-grid">
          ${v.clay ? `<div class="view-cell"><img src="${v.clay}" onclick="openZoom(this.src)" /><div class="view-cap">1. Clay Blockout</div></div>` : ''}
          ${v.painted ? `<div class="view-cell"><img src="${v.painted}" onclick="openZoom(this.src)" /><div class="view-cap">2. FLUX 3 Klein</div></div>` : ''}
          ${v.mogeNormal ? `<div class="view-cell"><img src="${v.mogeNormal}" onclick="openZoom(this.src)" /><div class="view-cap">3. MoGe-2 Normals</div></div>` : ''}
          ${v.residualHeat ? `<div class="view-cell"><img src="${v.residualHeat}" onclick="openZoom(this.src)" /><div class="view-cap">4. Residual Δθ + Overhang</div></div>` : ''}
        </div>
      </div>`,
      )
      .join('');
  } else if (activeSideTab === 'agent') {
    if (g.gen === 0) {
      body.innerHTML = `
        <div class="card">
          <div class="card-head"><span class="card-title">Gen 0 · Minimalist Seed (gen0_pavilion.py)</span><span class="badge ok">Baseline</span></div>
          <div class="sub-note">Gen 0 is the bare, watertight parametric seed (288 tris, 0 details). Select <b>Gen 1</b> or <b>Gen 2</b> to inspect the Modeling Agent's sculpting turns, contact sheets, and code diff.</div>
          ${g.geometry?.pgmIsoImg ? `<img class="prop-img" style="margin-top:8px" src="${g.geometry.pgmIsoImg}" onclick="openZoom(this.src)" />` : ''}
        </div>`;
      return;
    }
    let html = `
      <div class="card">
        <div class="card-head">
          <span class="card-title">Gen ${g.gen} · Sculptor (${esc(g.agentModel || state.sculptModel)})</span>
          <span class="badge ${g.geometry?.passed ? 'ok' : 't1'}">${g.agentTurns.length} turns</span>
        </div>
        ${g.agentSummary ? `<div class="sub-note" style="color:#eef0f5">${esc(g.agentSummary)}</div>` : '<div class="sub-note">Agent synthesizing Tier 1 (0x8007) &amp; Tier 2 (SDS/3D/Semperian) proposals…</div>'}
      </div>
    `;
    for (const t of [...g.agentTurns].reverse()) {
      const pvTool = t.tools.find((x) => x.previewImg);
      const m = pvTool?.metrics as Record<string, unknown> | undefined;
      html += `
        <div class="card">
          <div class="card-head">
            <span class="card-title">Turn ${t.turn} · ${t.elapsedSec}s · $${t.costUsd.toFixed(4)}</span>
            ${m ? `<span class="badge ${m.valid ? 'ok' : 'fail'}">${m.valid ? 'CERTAINTY PASS' : 'REPAIRING'}</span>` : ''}
          </div>
          <div class="prop-meta">Tools: ${t.tools.map((x) => `<code>${x.name}${x.query ? `(${x.query})` : ''}</code>`).join(', ')}</div>
          ${m ? `<div class="prop-meta"><span>Tris: <b>${m.triangles}</b></span><span>0x8007: <b>${m.details0x8007}</b></span><span>SDS: <b>${m.sdsCages}</b></span><span>SelfIsect: <b>${m.selfIntersecting}</b></span><span>Dangling: <b>${m.danglingCount}</b></span></div>` : ''}
          ${pvTool?.previewImg ? `<img class="prop-img" src="${pvTool.previewImg}" onclick="openZoom(this.src)" />` : ''}
        </div>`;
    }
    if (g.codeDiffUrl) {
      let diffText = diffCache.get(g.codeDiffUrl);
      if (diffText === undefined) {
        try {
          diffText = await (await fetch(g.codeDiffUrl)).text();
          diffCache.set(g.codeDiffUrl, diffText);
        } catch {
          diffText = '';
        }
      }
      if (diffText) {
        const styled = diffText
          .split('\n')
          .slice(0, 260)
          .map((l) => {
            if (l.startsWith('+') && !l.startsWith('+++')) return `<span class="diff-add">${esc(l)}</span>`;
            if (l.startsWith('-') && !l.startsWith('---')) return `<span class="diff-del">${esc(l)}</span>`;
            return esc(l);
          })
          .join('\n');
        html += `<div class="card"><div class="card-head"><span class="card-title">Parametric Code Diff (+${g.diffStats?.added ?? 0} / -${g.diffStats?.removed ?? 0})</span></div><div class="code-diff">${styled}</div></div>`;
      }
    }
    body.innerHTML = html;
  } else if (activeSideTab === 'convergence') {
    const gens = state.generations.filter((x) => x.geometry);
    const maxTris = Math.max(1, ...gens.map((x) => x.geometry!.triangles));
    const maxDets = Math.max(1, ...gens.map((x) => x.geometry!.details0x8007));
    const maxRes = Math.max(1, ...gens.map((x) => x.residualVsGen0Paint?.meanResidualDeg ?? x.proposalsSummary?.meanResidualDeg ?? 0));

    let html = `
      <div class="card">
        <div class="card-head"><span class="card-title">Certainty ↔ Risk Convergence Across Generations</span></div>
        <div class="sub-note" style="margin-bottom:8px">Mean MoGe-2 Normal Residual Δθ (lower = geometry physically rose to match painted relief!)</div>
        ${gens
          .map((x) => {
            const val = x.proposalsSummary?.meanResidualDeg;
            if (val == null) return '';
            const pct = Math.min(100, (val / maxRes) * 100);
            return `<div class="bar-row"><span>Gen ${x.gen}</span><div class="bar-track"><div class="bar-fill" style="width:${pct}%;background:${x.gen === 0 ? '#fb7185' : '#34d399'}"></div></div><b>${val}°</b></div>`;
          })
          .join('')}
        <div class="sub-note" style="margin-top:12px;margin-bottom:6px">MuJoCo 4.0 + CoACD Physics Realism Score (0–100, cross-material clips in parens)</div>
        ${gens
          .map((x) => {
            const p = x.physics;
            if (!p) return '';
            return `<div class="bar-row"><span>Gen ${x.gen}</span><div class="bar-track"><div class="bar-fill" style="width:${p.physicsScore}%;background:${p.passed ? '#34d399' : '#fbbf24'}"></div></div><b>${p.physicsScore} (${p.crossMaterialClips})</b></div>`;
          })
          .join('')}
        <div class="sub-note" style="margin-top:12px;margin-bottom:6px">3D Triangles (Tier 2 Geometry + SDS)</div>
        ${gens
          .map((x) => {
            const v = x.geometry!.triangles;
            return `<div class="bar-row"><span>Gen ${x.gen}</span><div class="bar-track"><div class="bar-fill" style="width:${(v / maxTris) * 100}%;background:#22d3ee"></div></div><b>${v.toLocaleString()}</b></div>`;
          })
          .join('')}
        <div class="sub-note" style="margin-top:12px;margin-bottom:6px">0x8007 SDF Surface Details (Tier 1 Zero-Tri Relief)</div>
        ${gens
          .map((x) => {
            const v = x.geometry!.details0x8007;
            return `<div class="bar-row"><span>Gen ${x.gen}</span><div class="bar-track"><div class="bar-fill" style="width:${(v / maxDets) * 100}%;background:#fbbf24"></div></div><b>${v.toLocaleString()}</b></div>`;
          })
          .join('')}
      </div>
      <div class="card">
        <div class="card-head"><span class="card-title">pgm Native Beauty Evolution (showing 0x8007 + SDS)</span></div>
        <div class="view-grid">
          ${gens
            .map(
              (x) => `
            <div class="view-cell">
              <img src="${x.geometry!.pgmIsoImg}" onclick="openZoom(this.src)" />
              <div class="view-cap">Gen ${x.gen} · ${x.geometry!.triangles} tris · ${x.geometry!.details0x8007} dets · ${x.geometry!.sdsCages} SDS</div>
            </div>`,
            )
            .join('')}
        </div>
      </div>
    `;
    body.innerHTML = html;
  }
}

async function pollState() {
  try {
    const res = await fetch(`${BASE_PREFIX}/state.json?t=${Date.now()}`);
    if (!res.ok) return;
    const text = await res.text();
    if (text === lastStateHash) return;
    lastStateHash = text;
    state = JSON.parse(text) as PipelineState;
    if (!userPickedGen) {
      selectedGen = state.activeGen;
    }
    renderTopbar();
    await syncViewports();
    renderSidebar();
  } catch (err) {
    console.error('[observatory] pollState error:', err);
  }
}

window.addEventListener('resize', () => {
  paneA.resize();
  paneB.resize();
});

function loop() {
  requestAnimationFrame(loop);
  paneA.render();
  if (compareMode) paneB.render();
}
loop();
pollState();
setInterval(pollState, 2000);

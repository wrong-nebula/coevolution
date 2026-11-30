import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

declare global {
  interface Window {
    demoEngine?: {
      ready: boolean;
      duration: number;
      setTime: (t: number) => void;
    };
  }
}

const BASE = '/coevolution-watermill-hy4';
const DURATION = 43.0;

// ── Renderer (full-res studio clay with soft PCF shadows & ACES filmic tone) ──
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
renderer.localClippingEnabled = true;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#14161a');
scene.fog = new THREE.Fog('#14161a', 26, 58);

const camera = new THREE.PerspectiveCamera(38, W / H, 0.1, 140);

// ── Studio Architectural Clay Lighting Rig ──
const hemi = new THREE.HemisphereLight('#eef3fb', '#2a2d33', 0.92);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight('#fff8ed', 2.05);
keyLight.position.set(13, 21, 15);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 2;
keyLight.shadow.camera.far = 55;
const sd = 8.5;
keyLight.shadow.camera.left = -sd;
keyLight.shadow.camera.right = sd;
keyLight.shadow.camera.top = sd;
keyLight.shadow.camera.bottom = -sd;
keyLight.shadow.bias = -0.0004;
keyLight.shadow.normalBias = 0.02;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight('#b9d0ec', 0.85);
rimLight.position.set(-14, 13, -12);
scene.add(rimLight);

const bounceLight = new THREE.DirectionalLight('#f2e2ce', 0.35);
bounceLight.position.set(-8, 4, 14);
scene.add(bounceLight);

// ── Seamless Dark Architectural Studio Cyclorama Floor ──
const floorGeo = new THREE.CircleGeometry(42, 96);
floorGeo.rotateX(-Math.PI / 2);
const floorMat = new THREE.MeshStandardMaterial({
  color: '#1b1e24',
  roughness: 0.94,
  metalness: 0.02,
});
const floorMesh = new THREE.Mesh(floorGeo, floorMat);
floorMesh.position.y = -0.004;
floorMesh.receiveShadow = true;
scene.add(floorMesh);

// Subtle radial spotlight glow on studio floor beneath the watermill
const glowCanvas = document.createElement('canvas');
glowCanvas.width = 512;
glowCanvas.height = 512;
const gctx = glowCanvas.getContext('2d')!;
const grad = gctx.createRadialGradient(256, 256, 12, 256, 256, 250);
grad.addColorStop(0.0, 'rgba(235, 228, 215, 0.14)');
grad.addColorStop(0.45, 'rgba(180, 192, 210, 0.05)');
grad.addColorStop(1.0, 'rgba(20, 22, 26, 0.0)');
gctx.fillStyle = grad;
gctx.fillRect(0, 0, 512, 512);
const glowTex = new THREE.CanvasTexture(glowCanvas);
const glowDisk = new THREE.Mesh(
  new THREE.PlaneGeometry(24, 24),
  new THREE.MeshBasicMaterial({ map: glowTex, transparent: true, depthWrite: false }),
);
glowDisk.rotation.x = -Math.PI / 2;
glowDisk.position.set(0.5, -0.002, 0.0);
scene.add(glowDisk);

// ── Shared Uniforms for Custom Clay Tech-Demo Shaders ──
const sharedUniforms = {
  // World-space scan-plane transition: signed distance s = dot(worldPos, uScanDir) - uScanDist
  uScanDir: { value: new THREE.Vector3(1, 0, 0) },
  uScanDist: { value: 999.0 },
  uScanBand: { value: 0.24 },
  uScanGlow: { value: 0.0 },
  uScanColor: { value: new THREE.Color('#7be0ff') },

  // Calibrated v0-se projection matrices for Act 1 Technique Demonstration
  uProjVP: { value: new THREE.Matrix4() },
  uProjPaintTex: { value: null as THREE.Texture | null },
  uProjNormalTex: { value: null as THREE.Texture | null },
  uProjWipeX: { value: -2.0 },      // normalized screen-x of projection wipe in v0-se UV [0..1]
  uProjMode: { value: 0.0 },        // 0=clay, 1=paint, 2=normals, 3=residual heatmap
  uProjMix: { value: 0.0 },         // global strength [0..1]

  // Act 4 diagonal screen/world Baker v2 wipe
  uBakeWipeX: { value: -999.0 },
};

// Patch MeshStandardMaterial with world-space clipping/scan-line highlight & Act-1 projection overlay!
function makeStudioClayMaterial(opts: {
  clipSide: 'none' | 'keepNegative' | 'keepPositive';
  isGlass?: boolean;
  normalMap?: THREE.Texture | null;
  normalScale?: number;
  enableProjection?: boolean;
}): THREE.MeshStandardMaterial {
  if (opts.isGlass) {
    const gm = new THREE.MeshStandardMaterial({
      color: '#2a333d',
      roughness: 0.16,
      metalness: 0.08,
      transparent: true,
      opacity: 0.34,
      side: THREE.DoubleSide,
    });
    patchScanShader(gm, opts.clipSide, false);
    return gm;
  }
  const m = new THREE.MeshStandardMaterial({
    color: '#e8e4dc',
    roughness: 0.80,
    metalness: 0.02,
    normalMap: opts.normalMap ?? null,
    normalScale: new THREE.Vector2(opts.normalScale ?? 1.25, opts.normalScale ?? 1.25),
    side: THREE.FrontSide,
  });
  patchScanShader(m, opts.clipSide, !!opts.enableProjection);
  return m;
}

function patchScanShader(
  mat: THREE.MeshStandardMaterial,
  clipSide: 'none' | 'keepNegative' | 'keepPositive',
  enableProjection: boolean,
) {
  mat.customProgramCacheKey = () => `studio-clay-${clipSide}-${enableProjection ? 'proj' : 'noproj'}`;
  mat.onBeforeCompile = (shader) => {
    shader.uniforms.uScanDir = sharedUniforms.uScanDir;
    shader.uniforms.uScanDist = sharedUniforms.uScanDist;
    shader.uniforms.uScanBand = sharedUniforms.uScanBand;
    shader.uniforms.uScanGlow = sharedUniforms.uScanGlow;
    shader.uniforms.uScanColor = sharedUniforms.uScanColor;
    if (enableProjection) {
      shader.uniforms.uProjVP = sharedUniforms.uProjVP;
      shader.uniforms.uProjPaintTex = sharedUniforms.uProjPaintTex;
      shader.uniforms.uProjNormalTex = sharedUniforms.uProjNormalTex;
      shader.uniforms.uProjWipeX = sharedUniforms.uProjWipeX;
      shader.uniforms.uProjMode = sharedUniforms.uProjMode;
      shader.uniforms.uProjMix = sharedUniforms.uProjMix;
    }

    shader.vertexShader = shader.vertexShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vDemoWorldPos;
        varying vec3 vDemoWorldNormal;`,
      )
      .replace(
        '#include <worldpos_vertex>',
        `#include <worldpos_vertex>
        vec4 demoWP = modelMatrix * vec4(transformed, 1.0);
        vDemoWorldPos = demoWP.xyz;
        vDemoWorldNormal = normalize(mat3(modelMatrix) * objectNormal);`,
      );

    const clipSnippet =
      clipSide === 'keepNegative'
        ? `float scanS = dot(vDemoWorldPos, uScanDir) - uScanDist;
           if (scanS > 0.0) discard;`
        : clipSide === 'keepPositive'
          ? `float scanS = dot(vDemoWorldPos, uScanDir) - uScanDist;
             if (scanS < 0.0) discard;`
          : `float scanS = dot(vDemoWorldPos, uScanDir) - uScanDist;`;

    const projDecl = enableProjection
      ? `uniform mat4 uProjVP;
         uniform sampler2D uProjPaintTex;
         uniform sampler2D uProjNormalTex;
         uniform float uProjWipeX;
         uniform float uProjMode;
         uniform float uProjMix;`
      : '';

    const projApply = enableProjection
      ? `if (uProjMix > 0.001) {
           vec4 clipP = uProjVP * vec4(vDemoWorldPos, 1.0);
           vec2 puv = (clipP.xy / clipP.w) * 0.5 + 0.5;
           if (puv.x >= 0.0 && puv.x <= 1.0 && puv.y >= 0.0 && puv.y <= 1.0) {
             float wipeEdge = smoothstep(uProjWipeX - 0.025, uProjWipeX + 0.004, puv.x);
             float mask = (1.0 - wipeEdge) * uProjMix;
             float line = exp(-pow((puv.x - uProjWipeX) / 0.008, 2.0)) * uProjMix;
             vec3 paintCol = texture2D(uProjPaintTex, puv).rgb;
             vec3 nrmSample = texture2D(uProjNormalTex, puv).rgb;

             // Mode 1: Neural Multi-View Paint (already linear via SRGBColorSpace)
             vec3 m1 = paintCol * 0.96;
             // Mode 2: DepthPro2 Lifted Surface Normals (convert sRGB visual normal map -> linear before ACES)
             vec3 m2 = pow(max(nrmSample, vec3(0.0)), vec3(2.2)) * 0.95;
             // Mode 3: Analytical 3D Normal Residual Heatmap (sleek dark clay + amber-crimson hotspots)
             vec3 nNeural = normalize(nrmSample * 2.0 - 1.0);
             vec3 nGeo = normalize(vDemoWorldNormal);
             float angDiff = clamp(1.0 - abs(dot(nGeo, normalize(vec3(nNeural.x, nNeural.y, nNeural.z)))), 0.0, 1.0);
             float lum = dot(paintCol, vec3(0.299, 0.587, 0.114));
             float heat = clamp(angDiff * 1.35 + abs(lum - 0.52) * 0.45, 0.0, 1.0);
             vec3 clayBase = outgoingLight * 0.52;
             vec3 hotCol = mix(vec3(0.95, 0.48, 0.08), vec3(0.92, 0.12, 0.05), smoothstep(0.45, 0.85, heat));
             vec3 m3 = mix(clayBase, hotCol, smoothstep(0.28, 0.82, heat) * 0.88);

             vec3 targetCol = m1;
             if (uProjMode > 1.5 && uProjMode < 2.5) targetCol = m2;
             else if (uProjMode >= 2.5) targetCol = m3;

             outgoingLight = mix(outgoingLight, targetCol, mask);
             outgoingLight += vec3(0.55, 0.88, 1.0) * line * 1.15;
           }
         }`
      : '';

    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vDemoWorldPos;
        varying vec3 vDemoWorldNormal;
        uniform vec3 uScanDir;
        uniform float uScanDist;
        uniform float uScanBand;
        uniform float uScanGlow;
        uniform vec3 uScanColor;
        ${projDecl}`,
      )
      .replace(
        '#include <opaque_fragment>',
        `${clipSnippet}
        ${projApply}
        if (uScanGlow > 0.001) {
          float band = exp(-pow(scanS / max(uScanBand, 0.01), 2.0));
          float razor = exp(-pow(scanS / 0.032, 2.0));
          outgoingLight += uScanColor * (band * 0.28 + razor * 1.25) * uScanGlow;
        }
        #include <opaque_fragment>`,
      );
  };
}

// ── Split Geometry helper for Gen 10 Waterwheel Rotor (exact 34-part MuJoCo assembly) ──
const WHEEL_PIVOT = new THREE.Vector3(3.68, 1.62, 0.0); // Z-up [3.68, 0.0, 1.62] -> Three Y-up [3.68, 1.62, 0.0]

function isWaterwheelTriangle(cx: number, cy: number, cz: number): boolean {
  const r = Math.hypot(cy - WHEEL_PIVOT.y, cz - WHEEL_PIVOT.z);
  // Hub sits in x=[3.53, 3.83] with bore r_bore=0.0768 (drive_shaft is r<=0.075, keepers outside x=[3.53,3.83])
  if (cx >= 3.527 && cx <= 3.833 && r > 0.076 && r < 1.25) return true;
  // Shrouds, spokes, straps, 16 buckets, iron rim bands sit in x=[3.41, 3.95], r=[0.13, 1.25]
  if (cx >= 3.41 && cx <= 3.95 && r > 0.13 && r < 1.25) return true;
  return false;
}

function splitWaterwheelFromGroup(root: THREE.Object3D): { staticRoot: THREE.Group; wheelPivot: THREE.Group } {
  const staticRoot = new THREE.Group();
  const wheelPivot = new THREE.Group();
  wheelPivot.position.copy(WHEEL_PIVOT);

  root.updateMatrixWorld(true);
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const geom = mesh.geometry.index ? mesh.geometry.toNonIndexed() : mesh.geometry.clone();
    geom.applyMatrix4(mesh.matrixWorld);
    const pos = geom.getAttribute('position');
    const nrm = geom.getAttribute('normal');
    const uv = geom.getAttribute('uv');
    const triCount = pos.count / 3;

    const stPos: number[] = [], stNrm: number[] = [], stUv: number[] = [];
    const whPos: number[] = [], whNrm: number[] = [], whUv: number[] = [];

    for (let t = 0; t < triCount; t++) {
      const i0 = t * 3, i1 = i0 + 1, i2 = i0 + 2;
      const cx = (pos.getX(i0) + pos.getX(i1) + pos.getX(i2)) / 3;
      const cy = (pos.getY(i0) + pos.getY(i1) + pos.getY(i2)) / 3;
      const cz = (pos.getZ(i0) + pos.getZ(i1) + pos.getZ(i2)) / 3;
      const isW = isWaterwheelTriangle(cx, cy, cz);
      const dstP = isW ? whPos : stPos;
      const dstN = isW ? whNrm : stNrm;
      const dstU = isW ? whUv : stUv;
      for (const k of [i0, i1, i2]) {
        dstP.push(
          pos.getX(k) - (isW ? WHEEL_PIVOT.x : 0),
          pos.getY(k) - (isW ? WHEEL_PIVOT.y : 0),
          pos.getZ(k) - (isW ? WHEEL_PIVOT.z : 0),
        );
        if (nrm) dstN.push(nrm.getX(k), nrm.getY(k), nrm.getZ(k));
        if (uv) dstU.push(uv.getX(k), uv.getY(k));
      }
    }

    const buildMesh = (pArr: number[], nArr: number[], uArr: number[]) => {
      if (pArr.length === 0) return null;
      const g = new THREE.BufferGeometry();
      g.setAttribute('position', new THREE.Float32BufferAttribute(pArr, 3));
      if (nArr.length) g.setAttribute('normal', new THREE.Float32BufferAttribute(nArr, 3));
      else g.computeVertexNormals();
      if (uArr.length) g.setAttribute('uv', new THREE.Float32BufferAttribute(uArr, 2));
      const m = new THREE.Mesh(g, mesh.material);
      m.castShadow = true;
      m.receiveShadow = true;
      return m;
    };

    const sm = buildMesh(stPos, stNrm, stUv);
    if (sm) staticRoot.add(sm);
    const wm = buildMesh(whPos, whNrm, whUv);
    if (wm) wheelPivot.add(wm);
    geom.dispose();
  });

  staticRoot.add(wheelPivot);
  return { staticRoot, wheelPivot };
}

// ── Holographic 3D Overhang Ghost Material (for Act 1 Step 3: Residual & Overhang Discovery) ──
const ghostMat = new THREE.ShaderMaterial({
  uniforms: {
    uOpacity: { value: 0.0 },
    uColorA: { value: new THREE.Color('#38d5ff') },
    uColorB: { value: new THREE.Color('#ff9d3b') },
  },
  vertexShader: `
    varying vec3 vNormalV;
    varying vec3 vViewDir;
    varying vec3 vWorldPos;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldPos = wp.xyz;
      vec4 mv = viewMatrix * wp;
      vNormalV = normalize(normalMatrix * normal);
      vViewDir = normalize(-mv.xyz);
      gl_Position = projectionMatrix * mv;
    }
  `,
  fragmentShader: `
    uniform float uOpacity;
    uniform vec3 uColorA;
    uniform vec3 uColorB;
    varying vec3 vNormalV;
    varying vec3 vViewDir;
    varying vec3 vWorldPos;
    void main() {
      if (uOpacity <= 0.001) discard;
      // Show ONLY the discovered overhang geometry outside Gen 0's bare box (waterwheel/flume/lucarne/cupola/millstone)!
      bool inGen0Box = (vWorldPos.x > -3.15 && vWorldPos.x < 3.15 &&
                        vWorldPos.z > -3.65 && vWorldPos.z < 3.65 &&
                        vWorldPos.y > 0.15 && vWorldPos.y < 7.95);
      if (inGen0Box) discard;
      float fres = pow(1.0 - abs(dot(normalize(vNormalV), normalize(vViewDir))), 2.1);
      float scan = 0.65 + 0.35 * sin(vWorldPos.y * 16.0);
      vec3 col = mix(uColorA, uColorB, smoothstep(2.5, 4.5, vWorldPos.x));
      float alpha = (0.08 + 0.58 * fres) * scan * uOpacity;
      gl_FragColor = vec4(col * 0.95, alpha);
    }
  `,
  transparent: true,
  depthWrite: false,
  side: THREE.DoubleSide,
  blending: THREE.AdditiveBlending,
});

// ── Load All 11 Generations + Act 1 Textures + Act 4 4096px Baker v2 Master ──
const loader = new GLTFLoader();
const texLoader = new THREE.TextureLoader();

interface GenEntry {
  root: THREE.Object3D;
  matKeepNeg: THREE.MeshStandardMaterial;
  matKeepPos: THREE.MeshStandardMaterial;
  matFull: THREE.MeshStandardMaterial;
  glassFull: THREE.MeshStandardMaterial;
  glassNeg: THREE.MeshStandardMaterial;
  glassPos: THREE.MeshStandardMaterial;
  wheelPivot?: THREE.Group;
}

const gens: GenEntry[] = [];
let gen10BakedRoot: THREE.Group | null = null;
let gen10BakedWheelPivot: THREE.Group | null = null;
let ghostRoot: THREE.Group | null = null;
let gen0Wireframe: THREE.LineSegments | null = null;

function applyGenMaterials(
  root: THREE.Object3D,
  mode: 'full' | 'keepNeg' | 'keepPos',
  entry: GenEntry,
) {
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const isGlass = !!mesh.userData.isGlass;
    if (mode === 'full') mesh.material = isGlass ? entry.glassFull : entry.matFull;
    else if (mode === 'keepNeg') mesh.material = isGlass ? entry.glassNeg : entry.matKeepNeg;
    else mesh.material = isGlass ? entry.glassPos : entry.matKeepPos;
  });
}

function patchBakedWipeMaterial(mat: THREE.Material) {
  if (!(mat as THREE.MeshStandardMaterial).isMeshStandardMaterial) return;
  const sm = mat as THREE.MeshStandardMaterial;
  sm.customProgramCacheKey = () => 'baked-wipe-pos';
  sm.onBeforeCompile = (shader) => {
    shader.uniforms.uScanDir = sharedUniforms.uScanDir;
    shader.uniforms.uScanDist = sharedUniforms.uScanDist;
    shader.uniforms.uScanBand = sharedUniforms.uScanBand;
    shader.uniforms.uScanGlow = sharedUniforms.uScanGlow;
    shader.uniforms.uScanColor = sharedUniforms.uScanColor;
    shader.vertexShader = shader.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vDemoWorldPos;')
      .replace(
        '#include <worldpos_vertex>',
        '#include <worldpos_vertex>\nvDemoWorldPos = (modelMatrix * vec4(transformed, 1.0)).xyz;',
      );
    shader.fragmentShader = shader.fragmentShader
      .replace(
        '#include <common>',
        `#include <common>
        varying vec3 vDemoWorldPos;
        uniform vec3 uScanDir;
        uniform float uScanDist;
        uniform float uScanBand;
        uniform float uScanGlow;
        uniform vec3 uScanColor;`,
      )
      .replace(
        '#include <opaque_fragment>',
        `float scanS = dot(vDemoWorldPos, uScanDir) - uScanDist;
        if (scanS > 0.0) discard;
        if (uScanGlow > 0.001) {
          float razor = exp(-pow(scanS / 0.035, 2.0));
          outgoingLight += uScanColor * razor * 1.15 * uScanGlow;
        }
        #include <opaque_fragment>`,
      );
  };
}

async function init() {
  // 1. Load calibrated v0-se projection matrices from gen0/views/views.json
  const v0Resp = await fetch(`${BASE}/gen0/views/views.json`);
  const v0Json = await v0Resp.json();
  const v0se = v0Json.views.find((v: any) => v.id === 'v0-se') || v0Json.views[0];
  const viewM = new THREE.Matrix4().fromArray(v0se.viewMatrix);
  const projM = new THREE.Matrix4().fromArray(v0se.projectionMatrix);
  sharedUniforms.uProjVP.value.multiplyMatrices(projM, viewM);

  // 2. Load Act 1 Neural Paint & DepthPro2 Normals textures + Gen 9/10 0x8007 Relief Normal maps
  const [paintTex, nrmTex, gen9NrmTex, gen10NrmTex] = await Promise.all([
    texLoader.loadAsync(`${BASE}/gen0/views/v0-se_klein.png`),
    texLoader.loadAsync(`${BASE}/gen0/views/v0-se_moge_normal.png`),
    texLoader.loadAsync(`${BASE}/gen9/projected/normal.png`),
    texLoader.loadAsync(`${BASE}/gen10/projected/normal.png`),
  ]);
  paintTex.colorSpace = THREE.SRGBColorSpace;
  paintTex.flipY = true;
  nrmTex.flipY = true;
  gen9NrmTex.flipY = false;
  gen10NrmTex.flipY = false;
  sharedUniforms.uProjPaintTex.value = paintTex;
  sharedUniforms.uProjNormalTex.value = nrmTex;

  // 3. Load Gen 0..10 models (use projected.glb for Gen 9 & Gen 10 so our pure clay gets the 4,434 0x8007 relief UVs!)
  for (let g = 0; g <= 10; g++) {
    const url = g >= 9 ? `${BASE}/gen${g}/projected/projected.glb` : `${BASE}/gen${g}/model.glb`;
    const gltf = await loader.loadAsync(url);
    let root: THREE.Object3D = gltf.scene;
    let wheelPivot: THREE.Group | undefined;

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const orig = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
      const nm = (orig?.name || '').toLowerCase();
      mesh.userData.isGlass = nm.includes('glass') || nm.includes('glazing') || (orig as any)?.transparent === true;
    });

    if (g === 10) {
      // Split out the 34-part waterwheel so we can spin it cleanly in Act 3 & Act 4!
      const split = splitWaterwheelFromGroup(root);
      // Preserve glass flag on split meshes (waterwheel has no glass; check bounding or material)
      split.staticRoot.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) {
          const m = o as THREE.Mesh;
          const orig = Array.isArray(m.material) ? m.material[0] : m.material;
          m.userData.isGlass = (orig as any)?.transparent === true || ((orig?.name || '').toLowerCase().includes('glass'));
        }
      });
      root = split.staticRoot;
      wheelPivot = split.wheelPivot;
    }

    const reliefNrm = g === 9 ? gen9NrmTex : g === 10 ? gen10NrmTex : null;
    const enableProj = g === 0;
    const entry: GenEntry = {
      root,
      matFull: makeStudioClayMaterial({ clipSide: 'none', normalMap: reliefNrm, normalScale: 0.52, enableProjection: enableProj }),
      matKeepNeg: makeStudioClayMaterial({ clipSide: 'keepNegative', normalMap: reliefNrm, normalScale: 0.52, enableProjection: enableProj }),
      matKeepPos: makeStudioClayMaterial({ clipSide: 'keepPositive', normalMap: reliefNrm, normalScale: 0.52, enableProjection: enableProj }),
      glassFull: makeStudioClayMaterial({ clipSide: 'none', isGlass: true }),
      glassNeg: makeStudioClayMaterial({ clipSide: 'keepNegative', isGlass: true }),
      glassPos: makeStudioClayMaterial({ clipSide: 'keepPositive', isGlass: true }),
      wheelPivot,
    };

    applyGenMaterials(root, 'full', entry);
    root.visible = false;
    scene.add(root);
    gens.push(entry);

    // Build crisp subtle architectural crease lines on Gen 0 for opening reveal
    if (g === 0) {
      const edgeGeos: THREE.BufferGeometry[] = [];
      root.updateMatrixWorld(true);
      root.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const mesh = obj as THREE.Mesh;
          const eg = new THREE.EdgesGeometry(mesh.geometry, 22);
          eg.applyMatrix4(mesh.matrixWorld);
          edgeGeos.push(eg);
        }
      });
      // Merge edge positions
      const totalPos = edgeGeos.reduce((acc, eg) => acc + eg.getAttribute('position').count * 3, 0);
      const merged = new Float32Array(totalPos);
      let off = 0;
      for (const eg of edgeGeos) {
        const arr = eg.getAttribute('position').array as Float32Array;
        merged.set(arr, off);
        off += arr.length;
        eg.dispose();
      }
      const mGeo = new THREE.BufferGeometry();
      mGeo.setAttribute('position', new THREE.BufferAttribute(merged, 3));
      gen0Wireframe = new THREE.LineSegments(
        mGeo,
        new THREE.LineBasicMaterial({ color: '#8ad8ff', transparent: true, opacity: 0.0 }),
      );
      scene.add(gen0Wireframe);
    }

    // Build holographic overhang ghost from Gen 10's geometry for Act 1 Step 3!
    if (g === 10) {
      ghostRoot = new THREE.Group();
      root.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          const gm = new THREE.Mesh(m.geometry, ghostMat);
          gm.position.copy(m.position);
          if (m.parent === wheelPivot) gm.position.add(WHEEL_PIVOT);
          ghostRoot!.add(gm);
        }
      });
      ghostRoot.visible = false;
      scene.add(ghostRoot);
    }
  }

  // 4. Load Gen 10 4096px Baker v2 Master PBR model for Act 4 brief Clay <-> Textured Reveal
  const bakedGltf = await loader.loadAsync(`${BASE}/gen10/projected/projected.glb`);
  bakedGltf.scene.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    mats.forEach(patchBakedWipeMaterial);
  });
  const bakedSplit = splitWaterwheelFromGroup(bakedGltf.scene);
  gen10BakedRoot = bakedSplit.staticRoot;
  gen10BakedWheelPivot = bakedSplit.wheelPivot;
  gen10BakedRoot.visible = false;
  scene.add(gen10BakedRoot);

  setTime(0);
  window.demoEngine = { ready: true, duration: DURATION, setTime };
}

// ── Smooth Easing & Camera Track ──
function clamp01(x: number) { return Math.max(0, Math.min(1, x)); }
function smoothstep(a: number, b: number, x: number) {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}
function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

interface CamKey {
  t: number;
  az: number;     // degrees (0 = +Z front, 90 = +X east wheel, 180 = -Z rear, 270 = -X west)
  el: number;     // degrees above horizontal
  dist: number;   // meters from target
  tx: number;
  ty: number;
  tz: number;
  fov: number;
}

const CAM_KEYS: CamKey[] = [
  // Act 0: Gen 0 Clay Opening (generous studio framing — zero edge clipping!)
  { t: 0.0,  az: 34,   el: 17.5, dist: 20.6, tx: 0.55, ty: 4.30, tz: 0.0, fov: 38 },
  { t: 2.5,  az: 39.7, el: 13.5, dist: 20.2, tx: 0.65, ty: 4.30, tz: 0.0, fov: 38 },
  // Act 1: Technique Pass (stays gently breathing around v0-se so 3D projection is razor-sharp!)
  { t: 5.2,  az: 41.2, el: 14.0, dist: 20.0, tx: 0.65, ty: 4.30, tz: 0.0, fov: 38 },
  { t: 7.8,  az: 42.5, el: 14.5, dist: 19.8, tx: 0.65, ty: 4.30, tz: 0.0, fov: 38 },
  { t: 10.8, az: 50.0, el: 16.0, dist: 19.4, tx: 0.70, ty: 4.25, tz: 0.0, fov: 38 },
  // Act 2: Continuous Pure Clay Evolution (Gen 0 -> Gen 10)
  { t: 12.8, az: 54.0, el: 16.0, dist: 19.0, tx: 0.75, ty: 4.25, tz: 0.0, fov: 38 }, // Gen 1
  { t: 15.0, az: 52.0, el: 15.5, dist: 18.6, tx: 0.80, ty: 4.15, tz: 0.0, fov: 38 }, // Gen 2 Waterwheel
  { t: 17.0, az: 24.0, el: 16.5, dist: 18.8, tx: 0.45, ty: 4.30, tz: 0.1, fov: 38 }, // Gen 3 Lucarne + MOULIN 1884
  { t: 19.0, az: 16.0, el: 23.5, dist: 19.4, tx: 0.45, ty: 4.45, tz: 0.0, fov: 38 }, // Gen 4 Cupola + Roof
  { t: 21.0, az: 38.0, el: 16.0, dist: 18.8, tx: 0.55, ty: 4.25, tz: 0.0, fov: 38 }, // Gen 5 Mullions + Shutters + Portal
  { t: 23.0, az: 82.0, el: 15.5, dist: 18.8, tx: 0.85, ty: 4.10, tz: 0.0, fov: 38 }, // Gen 6 Sluice Gate + Valve Stand
  { t: 25.0, az: 148.0, el: 17.0, dist: 19.2, tx: 0.40, ty: 4.20, tz: 0.0, fov: 38 }, // Gen 7 Lanterns/Anchors/Gutter
  { t: 27.2, az: 242.0, el: 16.5, dist: 19.2, tx: 0.15, ty: 4.15, tz: 0.0, fov: 38 }, // Gen 8 Millstone, Barrel, Rear, Bridge
  { t: 29.4, az: 332.0, el: 20.0, dist: 19.0, tx: 0.35, ty: 4.30, tz: 0.0, fov: 38 }, // Gen 9 4,434 0x8007 Relief
  { t: 31.4, az: 398.0, el: 16.0, dist: 18.8, tx: 0.60, ty: 4.25, tz: 0.0, fov: 38 }, // Gen 10 Convergence
  // Act 3: MuJoCo 4.0 + CoACD Waterwheel Free-Spin Proof (close-up on East wheel!)
  { t: 33.2, az: 432.0, el: 10.5, dist: 9.8,  tx: 3.40, ty: 2.15, tz: 0.15, fov: 36 },
  { t: 36.2, az: 444.0, el: 11.5, dist: 10.0, tx: 3.40, ty: 2.15, tz: 0.15, fov: 36 },
  // Act 4: Hero Pullback -> Baker v2 Wipe -> Pure Clay Finale
  { t: 38.2, az: 400.0, el: 16.0, dist: 19.0, tx: 0.60, ty: 4.30, tz: 0.0, fov: 38 },
  { t: 43.0, az: 392.0, el: 16.5, dist: 19.4, tx: 0.60, ty: 4.30, tz: 0.0, fov: 38 },
];

function evalCamera(t: number) {
  let i = 0;
  while (i < CAM_KEYS.length - 2 && t > CAM_KEYS[i + 1].t) i++;
  const a = CAM_KEYS[i];
  const b = CAM_KEYS[i + 1];
  const u = smoothstep(a.t, b.t, t);
  const az = lerp(a.az, b.az, u) * Math.PI / 180;
  const el = lerp(a.el, b.el, u) * Math.PI / 180;
  const dist = lerp(a.dist, b.dist, u);
  const tx = lerp(a.tx, b.tx, u);
  const ty = lerp(a.ty, b.ty, u);
  const tz = lerp(a.tz, b.tz, u);
  camera.fov = lerp(a.fov, b.fov, u);
  camera.updateProjectionMatrix();

  const cosEl = Math.cos(el);
  camera.position.set(
    tx + dist * cosEl * Math.sin(az),
    ty + dist * Math.sin(el),
    tz + dist * cosEl * Math.cos(az),
  );
  camera.lookAt(tx, ty, tz);
  camera.updateMatrixWorld(true);
}

// ── Generation Transition Schedule ──
interface TransitionSpec {
  from: number;
  to: number;
  tStart: number;
  tEnd: number;
  dir: [number, number, number];
  minD: number;
  maxD: number;
}

const TRANSITIONS: TransitionSpec[] = [
  { from: 0, to: 1, tStart: 10.8, tEnd: 12.2, dir: [0, 1, 0],  minD: -0.2, maxD: 9.2 },
  { from: 1, to: 2, tStart: 12.9, tEnd: 14.3, dir: [1, 0, 0],  minD: 2.2,  maxD: 5.2 },
  { from: 2, to: 3, tStart: 15.1, tEnd: 16.3, dir: [0, -1, 0], minD: -9.0, maxD: -3.0 },
  { from: 3, to: 4, tStart: 17.1, tEnd: 18.4, dir: [0, 1, 0],  minD: 5.0,  maxD: 9.5 },
  { from: 4, to: 5, tStart: 19.1, tEnd: 20.4, dir: [1, 0.3, 0], minD: -3.8, maxD: 4.5 },
  { from: 5, to: 6, tStart: 21.1, tEnd: 22.4, dir: [0, 1, 0],  minD: 0.0,  maxD: 5.0 },
  { from: 6, to: 7, tStart: 23.1, tEnd: 24.4, dir: [-1, 0, 0], minD: -4.2, maxD: 4.2 },
  { from: 7, to: 8, tStart: 25.1, tEnd: 26.5, dir: [0, 1, 0],  minD: -0.2, maxD: 3.4 },
  { from: 8, to: 9, tStart: 27.3, tEnd: 28.7, dir: [0, -1, 0], minD: -9.2, maxD: 0.2 },
  { from: 9, to: 10, tStart: 29.5, tEnd: 30.8, dir: [0, 1, 0], minD: -0.2, maxD: 6.5 },
];

// ── Minimal Editorial Corner Labels (No UI boxes/chrome) ──
interface CaptionBeat {
  t0: number;
  t1: number;
  kicker: string;
  title: string;
}

const CAPTIONS: CaptionBeat[] = [
  { t0: 0.3,  t1: 2.4,  kicker: 'GEN 00 · 1,860 TRIS',                title: 'Parametric Clay Seed' },
  { t0: 2.6,  t1: 5.1,  kicker: 'STEP 01 · NEURAL IMAGINATION',       title: 'Synchronized Multi-View Painting' },
  { t0: 5.3,  t1: 7.7,  kicker: 'STEP 02 · DEPTHPRO2',                title: 'Metric Depth & 3D Surface Normals' },
  { t0: 7.9,  t1: 10.6, kicker: 'STEP 03 · 3D RESIDUAL & OVERHANG',   title: 'Normal Discrepancy & Visual-Hull Proposals' },
  { t0: 10.9, t1: 12.7, kicker: 'GEN 01 · 4,412 TRIS',                title: 'Corner Quoins · Timber Framing · East Flume' },
  { t0: 12.9, t1: 14.9, kicker: 'GEN 02 · 14,352 TRIS',               title: '34-Part Overshot Waterwheel · Open-Bore SDS Hub' },
  { t0: 15.1, t1: 16.9, kicker: 'GEN 03 · 18,200 TRIS',               title: 'Sack-Hoist Lucarne · SDS Iron Pulley · MOULIN 1884' },
  { t0: 17.1, t1: 18.9, kicker: 'GEN 04 · 21,076 TRIS',               title: 'Ridge Ventilator Cupola · Rafters · Snow-Guards' },
  { t0: 19.1, t1: 20.9, kicker: 'GEN 05 · 23,548 TRIS',               title: 'Divided-Light Mullions · Shutters · Portal Voussoirs' },
  { t0: 21.1, t1: 22.9, kicker: 'GEN 06 · 29,560 TRIS',               title: 'Flume Sluice-Gate · Cast Valve Stand & Handwheels' },
  { t0: 23.1, t1: 24.9, kicker: 'GEN 07 · 34,712 TRIS',               title: 'SDS Portal Lanterns · Wall Tie-Anchors · Patina Gutter' },
  { t0: 25.1, t1: 27.1, kicker: 'GEN 08 · 39,128 TRIS',               title: 'Carved Millstone · Tailrace Footbridge · Oak Barrel' },
  { t0: 27.3, t1: 29.3, kicker: 'GEN 09 · 4,434 0x8007 RELIEF DETAILS', title: 'Slate Shingles · Ashlar Coursing · Radial Furrows' },
  { t0: 29.5, t1: 31.3, kicker: 'GEN 10 · 41,288 TRIS · 0.21% OVERHANG', title: 'Interior Millstone · Flume Spout · Master Convergence' },
  { t0: 31.6, t1: 36.8, kicker: 'MUJOCO 4.0 + COACD · 100 / 100',     title: 'Articulated Waterwheel Free-Spin · 0 Contacts' },
  { t0: 37.8, t1: 40.7, kicker: 'POTEMKIN BAKER V2 · 4096 PX · IOU 0.943', title: 'Neural Projection Locked to Evolved Geometry' },
  { t0: 40.9, t1: 42.8, kicker: 'GEN 00 → GEN 10 · 100% PROCEDURAL CLAY', title: '41,288 Triangles · 4,434 Relief Details · 0 Clips' },
];

const capEl = document.getElementById('caption')!;
const capKicker = document.getElementById('cap-kicker')!;
const capTitle = document.getElementById('cap-title')!;
const fadeEl = document.getElementById('fade')!;

function updateCaption(t: number) {
  let active: CaptionBeat | null = null;
  for (const c of CAPTIONS) {
    if (t >= c.t0 && t <= c.t1) { active = c; break; }
  }
  if (!active) {
    capEl.style.opacity = '0';
    return;
  }
  const fadeIn = smoothstep(active.t0, active.t0 + 0.25, t);
  const fadeOut = 1.0 - smoothstep(active.t1 - 0.25, active.t1, t);
  capEl.style.opacity = String(fadeIn * fadeOut);
  capKicker.textContent = active.kicker;
  capTitle.textContent = active.title;
}

function setTime(t: number) {
  evalCamera(t);
  updateCaption(t);

  // Subtle fade-in / fade-out at start & end
  const fadeIn = 1.0 - smoothstep(0.0, 0.55, t);
  const fadeOut = smoothstep(DURATION - 0.75, DURATION, t);
  fadeEl.style.opacity = String(Math.max(fadeIn, fadeOut));

  // Reset all visibility & shader states
  for (const g of gens) g.root.visible = false;
  if (gen10BakedRoot) gen10BakedRoot.visible = false;
  if (ghostRoot) ghostRoot.visible = false;
  if (gen0Wireframe) (gen0Wireframe.material as THREE.LineBasicMaterial).opacity = 0;

  sharedUniforms.uScanGlow.value = 0.0;
  sharedUniforms.uProjMix.value = 0.0;
  sharedUniforms.uProjMode.value = 0.0;
  sharedUniforms.uProjWipeX.value = -2.0;

  // Waterwheel rotation angle (active from Act 3 onward!)
  let wheelAngle = 0.0;
  if (t >= 31.8) {
    const spinU = clamp01((t - 31.8) / 10.5);
    // Smooth acceleration into steady waterwheel rotation (~1.35 full turns!)
    const easeIn = smoothstep(31.8, 33.2, t);
    wheelAngle = -(spinU * Math.PI * 2.55) * (0.25 + 0.75 * easeIn);
  }
  if (gens[10]?.wheelPivot) gens[10].wheelPivot.rotation.x = wheelAngle;
  if (gen10BakedWheelPivot) gen10BakedWheelPivot.rotation.x = wheelAngle;

  // ── ACT 0 & ACT 1: Gen 0 + Technique Pass (0.0s – 10.8s) ──
  if (t < 10.8) {
    const g0 = gens[0];
    g0.root.visible = true;
    applyGenMaterials(g0.root, 'full', g0);

    // Subtle wireframe pulse at very opening
    if (gen0Wireframe && t < 2.2) {
      const wOp = (1.0 - smoothstep(0.6, 2.0, t)) * 0.28;
      (gen0Wireframe.material as THREE.LineBasicMaterial).opacity = wOp;
    }

    if (t >= 2.5 && t < 5.2) {
      // Step 1: Multi-View Neural Paint wipe across Gen 0 clay
      const p = smoothstep(2.6, 4.1, t);
      sharedUniforms.uProjMode.value = 1.0;
      sharedUniforms.uProjMix.value = 1.0;
      sharedUniforms.uProjWipeX.value = lerp(-0.05, 1.08, p);
    } else if (t >= 5.2 && t < 7.8) {
      // Step 2: DepthPro2 Normals wipe
      const p = smoothstep(5.3, 6.7, t);
      sharedUniforms.uProjMode.value = 2.0;
      sharedUniforms.uProjMix.value = 1.0;
      sharedUniforms.uProjWipeX.value = lerp(-0.05, 1.08, p);
    } else if (t >= 7.8) {
      // Step 3: Analytical 3D Normal Residual Heatmap + Holographic 3D Overhang Wireframe Ghost!
      const p = smoothstep(7.9, 9.0, t);
      const fadeEnd = 1.0 - smoothstep(10.3, 10.8, t);
      sharedUniforms.uProjMode.value = 3.0;
      sharedUniforms.uProjMix.value = fadeEnd;
      sharedUniforms.uProjWipeX.value = lerp(-0.05, 1.08, p);

      if (ghostRoot) {
        ghostRoot.visible = true;
        const gIn = smoothstep(8.2, 9.2, t);
        const gOut = 1.0 - smoothstep(10.35, 10.8, t);
        ghostMat.uniforms.uOpacity.value = gIn * gOut * 0.62;
      }
    }
    renderer.render(scene, camera);
    return;
  }

  // ── ACT 2: Continuous Pure Clay Evolution (10.8s – 31.4s) ──
  if (t < 31.4) {
    let activeTrans: TransitionSpec | null = null;
    for (const tr of TRANSITIONS) {
      if (t >= tr.tStart && t <= tr.tEnd) { activeTrans = tr; break; }
    }

    if (activeTrans) {
      const u = smoothstep(activeTrans.tStart, activeTrans.tEnd, t);
      const dir = new THREE.Vector3(...activeTrans.dir).normalize();
      sharedUniforms.uScanDir.value.copy(dir);
      sharedUniforms.uScanDist.value = lerp(activeTrans.minD, activeTrans.maxD, u);
      sharedUniforms.uScanBand.value = 0.26;
      // Crisp luminous alabaster-ice scanline edge
      const glowEnv = Math.sin(u * Math.PI);
      sharedUniforms.uScanGlow.value = glowEnv * 0.95;
      sharedUniforms.uScanColor.value.set('#96e4ff');

      const gFrom = gens[activeTrans.from];
      const gTo = gens[activeTrans.to];
      gFrom.root.visible = true;
      gTo.root.visible = true;
      // Incoming gen revealed behind the advancing scan plane (dot <= scanDist -> keepNeg!)
      applyGenMaterials(gTo.root, 'keepNeg', gTo);
      // Outgoing gen stays ahead of the advancing scan plane (dot >= scanDist -> keepPos!)
      applyGenMaterials(gFrom.root, 'keepPos', gFrom);
    } else {
      // Find latest completed gen
      let curGen = 0;
      for (const tr of TRANSITIONS) {
        if (t > tr.tEnd) curGen = tr.to;
      }
      const gCur = gens[curGen];
      gCur.root.visible = true;
      applyGenMaterials(gCur.root, 'full', gCur);
    }

    renderer.render(scene, camera);
    return;
  }

  // ── ACT 3: MuJoCo 4.0 + CoACD Articulated Waterwheel Free-Spin in Pure Clay (31.4s – 37.8s) ──
  if (t < 37.8) {
    const g10 = gens[10];
    g10.root.visible = true;
    applyGenMaterials(g10.root, 'full', g10);
    renderer.render(scene, camera);
    return;
  }

  // ── ACT 4: Diagonal Clay ↔ 4096px Baker v2 Master Wipe → Pure Clay Finale (37.8s – 43.0s) ──
  const g10 = gens[10];
  g10.root.visible = true;
  if (gen10BakedRoot && t >= 38.0 && t <= 42.2) {
    const dir = new THREE.Vector3(0.82, 0.25, 0.51).normalize();
    sharedUniforms.uScanDir.value.copy(dir);
    let wipeD = -7.0;
    let glow = 0.0;
    if (t < 39.8) {
      // Wipe IN Baker v2 4096px across pure clay
      const u = smoothstep(38.0, 39.6, t);
      wipeD = lerp(-6.5, 7.2, u);
      glow = Math.sin(u * Math.PI) * 0.9;
    } else if (t < 40.5) {
      // Brief 0.7s hold showing full converged 4096px master
      wipeD = 7.2;
      glow = 0.0;
    } else {
      // Wipe BACK to Pure Alabaster Clay with 4,434 0x8007 relief normals for the finale!
      const u = smoothstep(40.5, 42.0, t);
      wipeD = lerp(7.2, -6.5, u);
      glow = Math.sin(u * Math.PI) * 0.9;
    }
    sharedUniforms.uScanDist.value = wipeD;
    sharedUniforms.uScanGlow.value = glow;
    sharedUniforms.uScanColor.value.set('#ffe2a8');

    gen10BakedRoot.visible = true;
    applyGenMaterials(g10.root, 'keepPos', g10);
  } else {
    applyGenMaterials(g10.root, 'full', g10);
  }

  renderer.render(scene, camera);
}

init().catch((err) => {
  console.error('[tech_demo] init failed:', err);
});

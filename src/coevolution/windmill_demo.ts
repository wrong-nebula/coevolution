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

const BASE = '/coevolution-windmill-neon';
const DURATION = 40.0;

// ── Studio Renderer (1920x1080 Pure Matte Architectural Clay + Soft PCF Shadows) ──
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
scene.fog = new THREE.Fog('#14161a', 34, 76);

const camera = new THREE.PerspectiveCamera(38, W / H, 0.1, 180);

// ── Architectural Clay Studio Lighting Rig ──
const hemi = new THREE.HemisphereLight('#eef3fb', '#2a2d33', 0.92);
scene.add(hemi);

const keyLight = new THREE.DirectionalLight('#fff8ed', 2.08);
keyLight.position.set(16, 28, 19);
keyLight.castShadow = true;
keyLight.shadow.mapSize.set(2048, 2048);
keyLight.shadow.camera.near = 2;
keyLight.shadow.camera.far = 75;
const sd = 12.5;
keyLight.shadow.camera.left = -sd;
keyLight.shadow.camera.right = sd;
keyLight.shadow.camera.top = sd;
keyLight.shadow.camera.bottom = -sd;
keyLight.shadow.bias = -0.0004;
keyLight.shadow.normalBias = 0.02;
scene.add(keyLight);

const rimLight = new THREE.DirectionalLight('#b9d0ec', 0.88);
rimLight.position.set(-18, 18, -16);
scene.add(rimLight);

const bounceLight = new THREE.DirectionalLight('#f2e2ce', 0.36);
bounceLight.position.set(-10, 6, 18);
scene.add(bounceLight);

// ── Seamless Dark Architectural Studio Cyclorama Floor ──
const floorGeo = new THREE.CircleGeometry(56, 96);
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

const glowCanvas = document.createElement('canvas');
glowCanvas.width = 512;
glowCanvas.height = 512;
const gctx = glowCanvas.getContext('2d')!;
const grad = gctx.createRadialGradient(256, 256, 14, 256, 256, 250);
grad.addColorStop(0.0, 'rgba(235, 228, 215, 0.14)');
grad.addColorStop(0.45, 'rgba(180, 192, 210, 0.05)');
grad.addColorStop(1.0, 'rgba(20, 22, 26, 0.0)');
gctx.fillStyle = grad;
gctx.fillRect(0, 0, 512, 512);
const glowTex = new THREE.CanvasTexture(glowCanvas);
const glowDisk = new THREE.Mesh(
  new THREE.PlaneGeometry(30, 30),
  new THREE.MeshBasicMaterial({ map: glowTex, transparent: true, depthWrite: false }),
);
glowDisk.rotation.x = -Math.PI / 2;
glowDisk.position.set(0.3, -0.002, 0.0);
scene.add(glowDisk);

// ── Shared Uniforms ──
const sharedUniforms = {
  uScanDir: { value: new THREE.Vector3(0, 1, 0) },
  uScanDist: { value: 999.0 },
  uScanBand: { value: 0.34 },
  uScanGlow: { value: 0.0 },
  uScanColor: { value: new THREE.Color('#96e4ff') },

  uProjVP: { value: new THREE.Matrix4() },
  uProjPaintTex: { value: null as THREE.Texture | null },
  uProjNormalTex: { value: null as THREE.Texture | null },
  uProjWipeX: { value: -2.0 },
  uProjMode: { value: 0.0 },
  uProjMix: { value: 0.0 },
};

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
    normalScale: new THREE.Vector2(opts.normalScale ?? 0.55, opts.normalScale ?? 0.55),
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
  mat.customProgramCacheKey = () => `windmill-clay-${clipSide}-${enableProjection ? 'proj' : 'noproj'}`;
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

             vec3 m1 = paintCol * 0.96;
             vec3 m2 = pow(max(nrmSample, vec3(0.0)), vec3(2.2)) * 0.94;
             vec3 nNeural = normalize(nrmSample * 2.0 - 1.0);
             vec3 nGeo = normalize(vDemoWorldNormal);
             float angDiff = clamp(1.0 - abs(dot(nGeo, normalize(vec3(nNeural.x, nNeural.y, nNeural.z)))), 0.0, 1.0);
             float lum = dot(paintCol, vec3(0.299, 0.587, 0.114));
             float heat = clamp(angDiff * 1.35 + abs(lum - 0.50) * 0.45, 0.0, 1.0);
             vec3 clayBase = outgoingLight * 0.50;
             vec3 hotCol = mix(vec3(0.95, 0.48, 0.08), vec3(0.92, 0.12, 0.05), smoothstep(0.45, 0.85, heat));
             vec3 m3 = mix(clayBase, hotCol, smoothstep(0.26, 0.80, heat) * 0.88);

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
          float razor = exp(-pow(scanS / 0.036, 2.0));
          outgoingLight += uScanColor * (band * 0.28 + razor * 1.25) * uScanGlow;
        }
        #include <opaque_fragment>`,
      );
  };
}

// ── Split 61-part Windmill Sail Rotor from Gen 6 (exact MuJoCo Y-axis -> Three.js Z-axis pivot!) ──
// MuJoCo Z-up pivot: [0.0, -3.30, 10.691] -> Three.js Y-up: [0.0, 10.691, +3.30]!
const SAIL_PIVOT = new THREE.Vector3(0.0, 10.691, 3.30);

function isSailRotorTriangle(cx: number, cy: number, cz: number): boolean {
  const r = Math.hypot(cx - SAIL_PIVOT.x, cy - SAIL_PIVOT.y);
  // Poll head sits in z_three in [3.04, 3.56] with bore r_bore=0.1118 (windshaft r<=0.11)
  if (cz >= 3.035 && cz <= 3.57 && r > 0.111 && r < 4.55) return true;
  // Stocks, sail bars, leading windboards, rails & furled canvas sit in z_three >= 2.86, r >= 0.24
  if (cz >= 2.86 && cz <= 3.72 && r >= 0.24 && r < 4.55) return true;
  return false;
}

function splitSailRotorFromGroup(root: THREE.Object3D): { staticRoot: THREE.Group; sailPivot: THREE.Group } {
  const staticRoot = new THREE.Group();
  const sailPivot = new THREE.Group();
  sailPivot.position.copy(SAIL_PIVOT);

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
    const srPos: number[] = [], srNrm: number[] = [], srUv: number[] = [];

    for (let t = 0; t < triCount; t++) {
      const i0 = t * 3, i1 = i0 + 1, i2 = i0 + 2;
      const cx = (pos.getX(i0) + pos.getX(i1) + pos.getX(i2)) / 3;
      const cy = (pos.getY(i0) + pos.getY(i1) + pos.getY(i2)) / 3;
      const cz = (pos.getZ(i0) + pos.getZ(i1) + pos.getZ(i2)) / 3;
      const isS = isSailRotorTriangle(cx, cy, cz);
      const dstP = isS ? srPos : stPos;
      const dstN = isS ? srNrm : stNrm;
      const dstU = isS ? srUv : stUv;
      for (const k of [i0, i1, i2]) {
        dstP.push(
          pos.getX(k) - (isS ? SAIL_PIVOT.x : 0),
          pos.getY(k) - (isS ? SAIL_PIVOT.y : 0),
          pos.getZ(k) - (isS ? SAIL_PIVOT.z : 0),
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
    const wm = buildMesh(srPos, srNrm, srUv);
    if (wm) sailPivot.add(wm);
    geom.dispose();
  });

  staticRoot.add(sailPivot);
  return { staticRoot, sailPivot };
}

// ── Holographic 3D Overhang Ghost (Act 1 Step 3: Sails, Gallery, Stairs, Boat Cap & Fantail!) ──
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
      // Show ONLY discovered overhang geometry outside Gen 0's bare octagonal tower cylinder!
      float radXZ = length(vWorldPos.xz);
      float maxR = mix(3.15, 2.15, clamp((vWorldPos.y - 4.2) / 5.4, 0.0, 1.0));
      bool inGen0Tower = (radXZ < maxR && vWorldPos.y > 0.25 && vWorldPos.y < 11.4);
      if (inGen0Tower) discard;
      float fres = pow(1.0 - abs(dot(normalize(vNormalV), normalize(vViewDir))), 2.0);
      float scan = 0.65 + 0.35 * sin(vWorldPos.y * 12.0);
      vec3 col = mix(uColorA, uColorB, smoothstep(6.0, 12.0, vWorldPos.y));
      float alpha = (0.09 + 0.56 * fres) * scan * uOpacity;
      gl_FragColor = vec4(col * 0.95, alpha);
    }
  `,
  transparent: true,
  depthWrite: false,
  side: THREE.DoubleSide,
  blending: THREE.AdditiveBlending,
});

function patchBakedWipeMaterial(mat: THREE.Material) {
  if (!(mat as THREE.MeshStandardMaterial).isMeshStandardMaterial) return;
  const sm = mat as THREE.MeshStandardMaterial;
  sm.customProgramCacheKey = () => 'windmill-baked-wipe';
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
          float razor = exp(-pow(scanS / 0.04, 2.0));
          outgoingLight += uScanColor * razor * 1.15 * uScanGlow;
        }
        #include <opaque_fragment>`,
      );
  };
}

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
  sailPivot?: THREE.Group;
}

const gens: GenEntry[] = [];
let gen6BakedRoot: THREE.Group | null = null;
let gen6BakedSailPivot: THREE.Group | null = null;
let ghostRoot: THREE.Group | null = null;
let gen0Wireframe: THREE.LineSegments | null = null;

function applyGenMaterials(root: THREE.Object3D, mode: 'full' | 'keepNeg' | 'keepPos', entry: GenEntry) {
  root.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    const isGlass = !!mesh.userData.isGlass;
    if (mode === 'full') mesh.material = isGlass ? entry.glassFull : entry.matFull;
    else if (mode === 'keepNeg') mesh.material = isGlass ? entry.glassNeg : entry.matKeepNeg;
    else mesh.material = isGlass ? entry.glassPos : entry.matKeepPos;
  });
}

async function init() {
  const v0Resp = await fetch(`${BASE}/gen0/views/views.json`);
  const v0Json = await v0Resp.json();
  const v0se = v0Json.views.find((v: any) => v.id === 'v0-se') || v0Json.views[0];
  const viewM = new THREE.Matrix4().fromArray(v0se.viewMatrix);
  const projM = new THREE.Matrix4().fromArray(v0se.projectionMatrix);
  sharedUniforms.uProjVP.value.multiplyMatrices(projM, viewM);

  const [paintTex, nrmTex, gen6NrmTex] = await Promise.all([
    texLoader.loadAsync(`${BASE}/gen0/views/v0-se_klein.png`),
    texLoader.loadAsync(`${BASE}/gen0/views/v0-se_moge_normal.png`),
    texLoader.loadAsync(`${BASE}/gen6/projected/normal.png`),
  ]);
  paintTex.colorSpace = THREE.SRGBColorSpace;
  paintTex.flipY = true;
  nrmTex.flipY = true;
  gen6NrmTex.flipY = false;
  sharedUniforms.uProjPaintTex.value = paintTex;
  sharedUniforms.uProjNormalTex.value = nrmTex;

  for (let g = 0; g <= 6; g++) {
    // Use Gen 6 projected.glb for Gen 6 pure clay so ALL 35,369 0x8007 shingles & stone courses shine in clay!
    const url = g === 6 ? `${BASE}/gen6/projected/projected.glb` : `${BASE}/gen${g}/model.glb`;
    const gltf = await loader.loadAsync(url);
    let root: THREE.Object3D = gltf.scene;
    let sailPivot: THREE.Group | undefined;

    root.traverse((obj) => {
      if (!(obj as THREE.Mesh).isMesh) return;
      const mesh = obj as THREE.Mesh;
      mesh.castShadow = true;
      mesh.receiveShadow = true;
      const orig = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
      const nm = (orig?.name || '').toLowerCase();
      mesh.userData.isGlass = nm.includes('glass') || nm.includes('glazing') || (orig as any)?.transparent === true;
    });

    if (g === 6) {
      const split = splitSailRotorFromGroup(root);
      split.staticRoot.traverse((o) => {
        if ((o as THREE.Mesh).isMesh) {
          const m = o as THREE.Mesh;
          const orig = Array.isArray(m.material) ? m.material[0] : m.material;
          m.userData.isGlass = (orig as any)?.transparent === true || ((orig?.name || '').toLowerCase().includes('glass'));
        }
      });
      root = split.staticRoot;
      sailPivot = split.sailPivot;
    }

    const reliefNrm = g === 6 ? gen6NrmTex : null;
    const enableProj = g === 0;
    const entry: GenEntry = {
      root,
      matFull: makeStudioClayMaterial({ clipSide: 'none', normalMap: reliefNrm, normalScale: 0.58, enableProjection: enableProj }),
      matKeepNeg: makeStudioClayMaterial({ clipSide: 'keepNegative', normalMap: reliefNrm, normalScale: 0.58, enableProjection: enableProj }),
      matKeepPos: makeStudioClayMaterial({ clipSide: 'keepPositive', normalMap: reliefNrm, normalScale: 0.58, enableProjection: enableProj }),
      glassFull: makeStudioClayMaterial({ clipSide: 'none', isGlass: true }),
      glassNeg: makeStudioClayMaterial({ clipSide: 'keepNegative', isGlass: true }),
      glassPos: makeStudioClayMaterial({ clipSide: 'keepPositive', isGlass: true }),
      sailPivot,
    };

    applyGenMaterials(root, 'full', entry);
    root.visible = false;
    scene.add(root);
    gens.push(entry);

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

    if (g === 6) {
      ghostRoot = new THREE.Group();
      root.traverse((obj) => {
        if ((obj as THREE.Mesh).isMesh) {
          const m = obj as THREE.Mesh;
          const gm = new THREE.Mesh(m.geometry, ghostMat);
          gm.position.copy(m.position);
          if (m.parent === sailPivot) gm.position.add(SAIL_PIVOT);
          ghostRoot!.add(gm);
        }
      });
      ghostRoot.visible = false;
      scene.add(ghostRoot);
    }
  }

  const bakedGltf = await loader.loadAsync(`${BASE}/gen6/projected/projected.glb`);
  bakedGltf.scene.traverse((obj) => {
    if (!(obj as THREE.Mesh).isMesh) return;
    const mesh = obj as THREE.Mesh;
    mesh.castShadow = true;
    mesh.receiveShadow = true;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    mats.forEach(patchBakedWipeMaterial);
  });
  const bakedSplit = splitSailRotorFromGroup(bakedGltf.scene);
  gen6BakedRoot = bakedSplit.staticRoot;
  gen6BakedSailPivot = bakedSplit.sailPivot;
  gen6BakedRoot.visible = false;
  scene.add(gen6BakedRoot);

  setTime(0);
  window.demoEngine = { ready: true, duration: DURATION, setTime };
}

function clamp01(x: number) { return Math.max(0, Math.min(1, x)); }
function smoothstep(a: number, b: number, x: number) {
  const t = clamp01((x - a) / (b - a));
  return t * t * (3 - 2 * t);
}
function lerp(a: number, b: number, t: number) { return a + (b - a) * t; }

interface CamKey {
  t: number; az: number; el: number; dist: number; tx: number; ty: number; tz: number; fov: number;
}

// Generous tall-tower studio framing (zero clipping on 14.3m sails & stone plinth!)
const CAM_KEYS: CamKey[] = [
  { t: 0.0,  az: 35,   el: 16.0, dist: 28.5, tx: 0.30, ty: 6.7, tz: 0.0, fov: 38 },
  { t: 2.5,  az: 40.3, el: 12.0, dist: 28.0, tx: 0.20, ty: 6.7, tz: 0.0, fov: 38 },
  // Act 1: Technique Passes (aligned gently around v0-se!)
  { t: 5.2,  az: 41.2, el: 12.2, dist: 27.8, tx: 0.20, ty: 6.7, tz: 0.0, fov: 38 },
  { t: 7.8,  az: 42.5, el: 12.8, dist: 27.6, tx: 0.20, ty: 6.7, tz: 0.0, fov: 38 },
  { t: 10.8, az: 48.0, el: 14.5, dist: 27.2, tx: 0.35, ty: 6.6, tz: 0.0, fov: 38 },
  // Act 2: Continuous Pure Clay Evolution (Gen 0 -> Gen 6)
  { t: 13.4, az: 54.0,  el: 15.0, dist: 26.8, tx: 0.45, ty: 6.6, tz: 0.0, fov: 38 }, // Gen 1 Gallery & Stairs
  { t: 16.4, az: 34.0,  el: 14.0, dist: 27.4, tx: 0.20, ty: 7.0, tz: 0.0, fov: 38 }, // Gen 2 4-Blade Lattice Sails
  { t: 19.4, az: 148.0, el: 17.5, dist: 26.8, tx: 0.00, ty: 7.2, tz: 0.0, fov: 38 }, // Gen 3 Boat Cap & Rear Fantail
  { t: 22.4, az: 332.0, el: 13.5, dist: 25.8, tx: 0.00, ty: 6.3, tz: 0.0, fov: 38 }, // Gen 4 Portal, Plaque & Shutters
  { t: 25.4, az: 386.0, el: 14.5, dist: 26.2, tx: 0.25, ty: 6.4, tz: 0.0, fov: 38 }, // Gen 5 Lanterns, Millstones & Davit
  { t: 28.4, az: 400.0, el: 15.5, dist: 26.6, tx: 0.25, ty: 6.7, tz: 0.0, fov: 38 }, // Gen 6 35,369 0x8007 Shingle/Stone Relief
  // Act 3: MuJoCo 4.0 + CoACD Articulated 4-Blade Sail Rotor Free-Spin Proof (close-up on Cap & Sails!)
  { t: 30.6, az: 388.0, el: 8.5,  dist: 17.5, tx: 0.00, ty: 10.2, tz: 1.8, fov: 38 },
  { t: 33.8, az: 416.0, el: 10.5, dist: 18.0, tx: 0.00, ty: 10.2, tz: 1.8, fov: 38 },
  // Act 4: Hero Pullback -> 4096px Baker v2 Wipe -> Pure Clay Finale
  { t: 35.8, az: 398.0, el: 14.5, dist: 27.0, tx: 0.25, ty: 6.8, tz: 0.0, fov: 38 },
  { t: 40.0, az: 392.0, el: 15.0, dist: 27.5, tx: 0.25, ty: 6.8, tz: 0.0, fov: 38 },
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

interface TransitionSpec {
  from: number; to: number; tStart: number; tEnd: number;
  dir: [number, number, number]; minD: number; maxD: number;
}

const TRANSITIONS: TransitionSpec[] = [
  { from: 0, to: 1, tStart: 10.9, tEnd: 12.6, dir: [0, 1, 0],  minD: -0.2, maxD: 6.2 },
  { from: 1, to: 2, tStart: 13.7, tEnd: 15.5, dir: [0, 0, 1],  minD: 1.5,  maxD: 4.5 },
  { from: 2, to: 3, tStart: 16.7, tEnd: 18.4, dir: [0, 1, 0],  minD: 9.2,  maxD: 14.5 },
  { from: 3, to: 4, tStart: 19.7, tEnd: 21.4, dir: [0, 1, 0],  minD: 0.2,  maxD: 9.0 },
  { from: 4, to: 5, tStart: 22.7, tEnd: 24.4, dir: [0, 1, 0],  minD: -0.2, maxD: 6.8 },
  { from: 5, to: 6, tStart: 25.7, tEnd: 27.6, dir: [0, -1, 0], minD: -14.0, maxD: 0.2 },
];

interface CaptionBeat { t0: number; t1: number; kicker: string; title: string; }

const CAPTIONS: CaptionBeat[] = [
  { t0: 0.3,  t1: 2.4,  kicker: 'GEN 00 · 632 TRIS',                          title: 'Hollow Octagonal Clay Seed' },
  { t0: 2.6,  t1: 5.1,  kicker: 'STEP 01 · NEURAL IMAGINATION',               title: 'Synchronized Multi-View Painting' },
  { t0: 5.3,  t1: 7.7,  kicker: 'STEP 02 · DEPTHPRO2',                        title: 'Metric Depth & 3D Surface Normals' },
  { t0: 7.9,  t1: 10.6, kicker: 'STEP 03 · 3D RESIDUAL & OVERHANG',           title: 'Normal Discrepancy & Visual-Hull Proposals' },
  { t0: 10.9, t1: 13.3, kicker: 'GEN 01 · GEMINI 4 NEON LOW · 4,216 TRIS',    title: 'Reefing Gallery · 16 Raking Struts · Quoins · Stairs' },
  { t0: 13.6, t1: 16.3, kicker: 'GEN 02 · STEP 0 ANATOMY · 7,164 TRIS',       title: '61-Part 4-Blade Lattice Sails · Open-Bore SDS Hub' },
  { t0: 16.6, t1: 19.3, kicker: 'GEN 03 · 8,532 TRIS',                        title: 'Boat-Shaped Cap · Copper Crest · Rear 10-Blade Fantail' },
  { t0: 19.6, t1: 22.3, kicker: 'GEN 04 · 9,924 TRIS · 1.14% OVERHANG',       title: 'Divided-Light Mullions · Shutters · MOULIN DU VENT 1876' },
  { t0: 22.6, t1: 25.3, kicker: 'GEN 05 · 17,644 TRIS · 0.76% OVERHANG',      title: 'SDS Lanterns · Millstones · West Hoist Davit · Barrels' },
  { t0: 25.6, t1: 28.4, kicker: 'GEN 06 · 35,369 0x8007 RELIEF DETAILS',      title: 'Cedar Shingles · Stone Coursing · Interior Mahlgang' },
  { t0: 28.8, t1: 34.4, kicker: 'MUJOCO 4.0 + COACD · 100 / 100',             title: '61-Part Windmill Sail Rotor Free-Spin · 0 Contacts' },
  { t0: 35.4, t1: 38.0, kicker: 'POTEMKIN BAKER V2 · 4096 PX · 57.4 PX/M',    title: 'Neural Projection Locked to Evolved Geometry' },
  { t0: 38.2, t1: 39.8, kicker: 'GEMINI 4 NEON LOW · 6 ROUNDS · 6.7M TOKENS', title: '18,204 Triangles · 35,369 Relief Details · 0 Clips' },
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
  if (!active) { capEl.style.opacity = '0'; return; }
  const fadeIn = smoothstep(active.t0, active.t0 + 0.25, t);
  const fadeOut = 1.0 - smoothstep(active.t1 - 0.25, active.t1, t);
  capEl.style.opacity = String(fadeIn * fadeOut);
  capKicker.textContent = active.kicker;
  capTitle.textContent = active.title;
}

function setTime(t: number) {
  evalCamera(t);
  updateCaption(t);

  const fadeIn = 1.0 - smoothstep(0.0, 0.55, t);
  const fadeOut = smoothstep(DURATION - 0.75, DURATION, t);
  fadeEl.style.opacity = String(Math.max(fadeIn, fadeOut));

  for (const g of gens) g.root.visible = false;
  if (gen6BakedRoot) gen6BakedRoot.visible = false;
  if (ghostRoot) ghostRoot.visible = false;
  if (gen0Wireframe) (gen0Wireframe.material as THREE.LineBasicMaterial).opacity = 0;

  sharedUniforms.uScanGlow.value = 0.0;
  sharedUniforms.uProjMix.value = 0.0;
  sharedUniforms.uProjMode.value = 0.0;
  sharedUniforms.uProjWipeX.value = -2.0;

  // Smooth articulated 4-blade windmill sail rotation around Three.js Z axis (= MuJoCo Y windshaft!)
  let sailAngle = 0.0;
  if (t >= 28.8) {
    const spinU = clamp01((t - 28.8) / 11.2);
    const easeIn = smoothstep(28.8, 30.2, t);
    sailAngle = -(spinU * Math.PI * 2.15) * (0.25 + 0.75 * easeIn);
  }
  if (gens[6]?.sailPivot) gens[6].sailPivot.rotation.z = sailAngle;
  if (gen6BakedSailPivot) gen6BakedSailPivot.rotation.z = sailAngle;

  // ── ACT 0 & ACT 1: Gen 0 + Technique Passes (0.0s – 10.8s) ──
  if (t < 10.8) {
    const g0 = gens[0];
    g0.root.visible = true;
    applyGenMaterials(g0.root, 'full', g0);

    if (gen0Wireframe && t < 2.2) {
      (gen0Wireframe.material as THREE.LineBasicMaterial).opacity = (1.0 - smoothstep(0.6, 2.0, t)) * 0.28;
    }

    if (t >= 2.5 && t < 5.2) {
      const p = smoothstep(2.6, 4.1, t);
      sharedUniforms.uProjMode.value = 1.0;
      sharedUniforms.uProjMix.value = 1.0;
      sharedUniforms.uProjWipeX.value = lerp(-0.05, 1.08, p);
    } else if (t >= 5.2 && t < 7.8) {
      const p = smoothstep(5.3, 6.7, t);
      sharedUniforms.uProjMode.value = 2.0;
      sharedUniforms.uProjMix.value = 1.0;
      sharedUniforms.uProjWipeX.value = lerp(-0.05, 1.08, p);
    } else if (t >= 7.8) {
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

  // ── ACT 2: Continuous Pure Clay Evolution (10.8s – 28.6s) ──
  if (t < 28.6) {
    let activeTrans: TransitionSpec | null = null;
    for (const tr of TRANSITIONS) {
      if (t >= tr.tStart && t <= tr.tEnd) { activeTrans = tr; break; }
    }
    if (activeTrans) {
      const u = smoothstep(activeTrans.tStart, activeTrans.tEnd, t);
      const dir = new THREE.Vector3(...activeTrans.dir).normalize();
      sharedUniforms.uScanDir.value.copy(dir);
      sharedUniforms.uScanDist.value = lerp(activeTrans.minD, activeTrans.maxD, u);
      sharedUniforms.uScanBand.value = 0.34;
      sharedUniforms.uScanGlow.value = Math.sin(u * Math.PI) * 0.95;
      sharedUniforms.uScanColor.value.set('#96e4ff');

      const gFrom = gens[activeTrans.from];
      const gTo = gens[activeTrans.to];
      gFrom.root.visible = true;
      gTo.root.visible = true;
      applyGenMaterials(gTo.root, 'keepNeg', gTo);
      applyGenMaterials(gFrom.root, 'keepPos', gFrom);
    } else {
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

  // ── ACT 3: MuJoCo 4.0 + CoACD Articulated Sail Rotor Free-Spin Proof (28.6s – 35.2s) ──
  if (t < 35.2) {
    const g6 = gens[6];
    g6.root.visible = true;
    applyGenMaterials(g6.root, 'full', g6);
    renderer.render(scene, camera);
    return;
  }

  // ── ACT 4: Diagonal Clay ↔ 4096px Baker v2 Master Wipe → Pure Clay Finale (35.2s – 40.0s) ──
  const g6 = gens[6];
  g6.root.visible = true;
  if (gen6BakedRoot && t >= 35.4 && t <= 39.2) {
    const dir = new THREE.Vector3(0.45, 0.80, 0.39).normalize();
    sharedUniforms.uScanDir.value.copy(dir);
    let wipeD = -4.0;
    let glow = 0.0;
    if (t < 37.0) {
      const u = smoothstep(35.4, 36.9, t);
      wipeD = lerp(-2.5, 13.8, u);
      glow = Math.sin(u * Math.PI) * 0.92;
    } else if (t < 37.6) {
      wipeD = 13.8;
      glow = 0.0;
    } else {
      const u = smoothstep(37.6, 39.0, t);
      wipeD = lerp(13.8, -2.5, u);
      glow = Math.sin(u * Math.PI) * 0.92;
    }
    sharedUniforms.uScanDist.value = wipeD;
    sharedUniforms.uScanGlow.value = glow;
    sharedUniforms.uScanColor.value.set('#ffe2a8');

    gen6BakedRoot.visible = true;
    applyGenMaterials(g6.root, 'keepPos', g6);
  } else {
    applyGenMaterials(g6.root, 'full', g6);
  }

  renderer.render(scene, camera);
}

init().catch((err) => {
  console.error('[windmill_demo] init failed:', err);
});

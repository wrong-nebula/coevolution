import * as THREE from 'three';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';

declare global {
  interface Window {
    coevoCapture?: {
      ready: boolean;
      loadGlb: (url: string) => Promise<{ bounds: { min: number[]; max: number[] } }>;
      captureView: (opts: {
        pos: [number, number, number];
        target: [number, number, number];
        fov: number;
        size: number;
        style?: 'clay' | 'sketch' | 'semantic-crease';
      }) => Promise<{
        viewMatrix: number[];
        projectionMatrix: number[];
        posBase64: string;
        nrmBase64: string;
        slotBase64: string;
        slotNames: string[];
        gbuffSize: number;
      }>;
    };
  }
}

const qs = new URLSearchParams(window.location.search);
const size = Number(qs.get('size') || 1024);
const renderer = new THREE.WebGLRenderer({ antialias: true, preserveDrawingBuffer: true });
renderer.setPixelRatio(1);
renderer.setSize(size, size, false);
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 1.05;
renderer.shadowMap.enabled = true;
renderer.shadowMap.type = THREE.PCFSoftShadowMap;
document.body.appendChild(renderer.domElement);

const scene = new THREE.Scene();
scene.background = new THREE.Color('#9fa7b0');

// Soft overcast daylight rig (no harsh cast shadows, crisp readable geometry for FLUX 3 Klein)
const hemi = new THREE.HemisphereLight('#f2f6fb', '#7a8088', 1.45);
scene.add(hemi);
const key = new THREE.DirectionalLight('#fffbf4', 0.85);
key.position.set(10, 18, 12);
key.castShadow = true;
key.shadow.mapSize.set(2048, 2048);
key.shadow.camera.near = 1;
key.shadow.camera.far = 60;
const d = 8;
key.shadow.camera.left = -d;
key.shadow.camera.right = d;
key.shadow.camera.top = d;
key.shadow.camera.bottom = -d;
key.shadow.bias = -0.0005;
scene.add(key);
const fill = new THREE.DirectionalLight('#d8e4f0', 0.45);
fill.position.set(-12, 10, -8);
scene.add(fill);

// Subtle neutral ground disk for contact grounding (not included in geometry G-buffer!)
const groundGeo = new THREE.CircleGeometry(28, 64);
groundGeo.rotateX(-Math.PI / 2);
const groundMat = new THREE.MeshStandardMaterial({ color: '#8f969e', roughness: 0.95, metalness: 0.0 });
const groundMesh = new THREE.Mesh(groundGeo, groundMat);
groundMesh.position.y = -0.002;
groundMesh.receiveShadow = true;
scene.add(groundMesh);

const camera = new THREE.PerspectiveCamera(44, 1, 0.1, 120);
let currentRoot: THREE.Object3D | null = null;
let sketchLinesGroup: THREE.Group | null = null;
let creaseLinesGroup: THREE.Group | null = null;
let loadedSlotNames: string[] = [];
const loader = new GLTFLoader();
const sketchBaseMat = new THREE.MeshStandardMaterial({ color: '#edeae4', roughness: 0.96, metalness: 0.0 });
const sketchGlassMat = new THREE.MeshStandardMaterial({ color: '#c8d6df', roughness: 0.4, metalness: 0.05, transparent: true, opacity: 0.45, side: THREE.DoubleSide });
const sketchLineMat = new THREE.LineBasicMaterial({ color: '#1b1d22', transparent: true, opacity: 0.92 });
const creaseLineMat = new THREE.LineBasicMaterial({ color: '#262930', transparent: true, opacity: 0.36 });

// Semantic material-tinted conditioning materials (Upgrade #3: locks material boundaries cleanly!)
function makeSemanticMaterial(origMat: THREE.Material): THREE.MeshStandardMaterial {
  const name = (origMat.name || '').toLowerCase();
  if (name.includes('glass') || name.includes('glazing')) {
    return new THREE.MeshStandardMaterial({
      color: '#344352',
      roughness: 0.12,
      metalness: 0.08,
      transparent: true,
      opacity: 0.50,
      side: THREE.DoubleSide,
    });
  }
  let col = '#e5dfd3'; // warm chalk / lime plaster default
  let rough = 0.90;
  let metal = 0.02;
  if (name.includes('slate') || name.includes('roof')) { col = '#626973'; rough = 0.78; }
  else if (name.includes('timber') || name.includes('wood')) { col = '#7b5c42'; rough = 0.75; }
  else if (name.includes('bronze') || name.includes('brass')) { col = '#9c7844'; rough = 0.40; metal = 0.65; }
  else if (name.includes('copper')) { col = '#5a8a78'; rough = 0.45; metal = 0.55; }
  else if (name.includes('iron') || name.includes('steel') || name.includes('black')) { col = '#3d434a'; rough = 0.48; metal = 0.50; }
  else if (name.includes('limestone') && !name.includes('chipped')) { col = '#cfc8bc'; rough = 0.86; }
  return new THREE.MeshStandardMaterial({ color: col, roughness: rough, metalness: metal, side: THREE.FrontSide });
}

const slotRt = new THREE.WebGLRenderTarget(512, 512, {
  type: THREE.UnsignedByteType,
  format: THREE.RGBAFormat,
  minFilter: THREE.NearestFilter,
  magFilter: THREE.NearestFilter,
  depthBuffer: true,
});

function bytesToBase64(bytes: Uint8Array): string {
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

// Exact world-position + depth G-buffer material
const posMat = new THREE.ShaderMaterial({
  vertexShader: `
    varying vec3 vWorldPos;
    varying float vViewDepth;
    void main() {
      vec4 wp = modelMatrix * vec4(position, 1.0);
      vWorldPos = wp.xyz;
      vec4 vp = viewMatrix * wp;
      vViewDepth = -vp.z;
      gl_Position = projectionMatrix * vp;
    }
  `,
  fragmentShader: `
    varying vec3 vWorldPos;
    varying float vViewDepth;
    void main() {
      gl_FragColor = vec4(vWorldPos, vViewDepth);
    }
  `,
  side: THREE.DoubleSide,
});

// Exact world-normal + geometry-mask (a=1) G-buffer material
const nrmMat = new THREE.ShaderMaterial({
  vertexShader: `
    varying vec3 vWorldNormal;
    void main() {
      vWorldNormal = normalize(mat3(modelMatrix) * normal);
      gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
    }
  `,
  fragmentShader: `
    varying vec3 vWorldNormal;
    void main() {
      vec3 n = normalize(vWorldNormal);
      if (!gl_FrontFacing) n = -n;
      gl_FragColor = vec4(n, 1.0);
    }
  `,
  side: THREE.DoubleSide,
});

function float32ToBase64(arr: Float32Array): string {
  const bytes = new Uint8Array(arr.buffer, arr.byteOffset, arr.byteLength);
  let binary = '';
  const chunk = 0x8000;
  for (let i = 0; i < bytes.length; i += chunk) {
    binary += String.fromCharCode(...bytes.subarray(i, i + chunk));
  }
  return btoa(binary);
}

const gbuffSize = 512; // 512x512 Float32 exact G-buffer (~4 MB per buffer, instant transfer)
const posRt = new THREE.WebGLRenderTarget(gbuffSize, gbuffSize, {
  type: THREE.FloatType,
  format: THREE.RGBAFormat,
  minFilter: THREE.NearestFilter,
  magFilter: THREE.NearestFilter,
  depthBuffer: true,
});
const nrmRt = new THREE.WebGLRenderTarget(gbuffSize, gbuffSize, {
  type: THREE.FloatType,
  format: THREE.RGBAFormat,
  minFilter: THREE.NearestFilter,
  magFilter: THREE.NearestFilter,
  depthBuffer: true,
});

// Tinted clay materials so FLUX 3 Klein clearly reads glazing vs masonry vs timber vs iron
function makeClayMaterial(origMat: THREE.Material): THREE.MeshStandardMaterial {
  const name = (origMat.name || '').toLowerCase();
  if (name.includes('glass') || name.includes('glazing')) {
    return new THREE.MeshStandardMaterial({
      color: '#4f5d6b',
      roughness: 0.12,
      metalness: 0.1,
      transparent: true,
      opacity: 0.55,
      side: THREE.DoubleSide,
    });
  }
  let col = '#b8b5ae';
  if (name.includes('timber') || name.includes('wood')) col = '#9c9286';
  else if (name.includes('iron') || name.includes('steel') || name.includes('bronze') || name.includes('brass')) col = '#6f747a';
  else if (name.includes('slate') || name.includes('roof')) col = '#848992';
  else if (name.includes('canvas') || name.includes('fabric') || name.includes('awning')) col = '#c2bab0';
  return new THREE.MeshStandardMaterial({
    color: col,
    roughness: 0.88,
    metalness: 0.04,
    side: THREE.FrontSide,
  });
}

window.coevoCapture = {
  ready: true,
  async loadGlb(url: string) {
    if (currentRoot) {
      scene.remove(currentRoot);
      currentRoot = null;
    }
    if (sketchLinesGroup) {
      scene.remove(sketchLinesGroup);
      sketchLinesGroup = null;
    }
    if (creaseLinesGroup) {
      scene.remove(creaseLinesGroup);
      creaseLinesGroup = null;
    }
    const gltf = await loader.loadAsync(url);
    currentRoot = gltf.scene;
    currentRoot.updateMatrixWorld(true);
    sketchLinesGroup = new THREE.Group();
    sketchLinesGroup.visible = false;
    creaseLinesGroup = new THREE.Group();
    creaseLinesGroup.visible = false;
    const slotIndexMap = new Map<string, number>();
    loadedSlotNames = [];

    currentRoot.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const mesh = obj as THREE.Mesh;
        mesh.castShadow = true;
        mesh.receiveShadow = true;
        const orig = Array.isArray(mesh.material) ? mesh.material[0] : mesh.material;
        const slotName = (orig.name || 'default').toLowerCase();
        if (!slotIndexMap.has(slotName)) {
          slotIndexMap.set(slotName, loadedSlotNames.length + 1); // 1-based; 0 = background
          loadedSlotNames.push(slotName);
        }
        const sid = slotIndexMap.get(slotName)!;
        const isGlass = slotName.includes('glass') || slotName.includes('glazing');
        mesh.userData.clayMaterial = makeClayMaterial(orig);
        mesh.userData.sketchMaterial = isGlass ? sketchGlassMat : sketchBaseMat;
        mesh.userData.semanticMaterial = makeSemanticMaterial(orig);
        mesh.userData.slotIdMaterial = new THREE.MeshBasicMaterial({
          color: new THREE.Color(sid / 255, 0, 0),
          side: THREE.DoubleSide,
        });
        mesh.material = mesh.userData.clayMaterial;

        const edgesGeo = new THREE.EdgesGeometry(mesh.geometry, 18);
        const line = new THREE.LineSegments(edgesGeo, sketchLineMat);
        line.applyMatrix4(mesh.matrixWorld);
        sketchLinesGroup!.add(line);

        const creaseGeo = new THREE.EdgesGeometry(mesh.geometry, 24);
        const cline = new THREE.LineSegments(creaseGeo, creaseLineMat);
        cline.applyMatrix4(mesh.matrixWorld);
        creaseLinesGroup!.add(cline);
      }
    });
    scene.add(currentRoot);
    scene.add(sketchLinesGroup);
    scene.add(creaseLinesGroup);
    const box = new THREE.Box3().setFromObject(currentRoot);
    return {
      bounds: {
        min: [box.min.x, box.min.y, box.min.z],
        max: [box.max.x, box.max.y, box.max.z],
      },
    };
  },

  async captureView({ pos, target, fov, style = 'clay' }) {
    camera.fov = fov;
    camera.aspect = 1;
    camera.position.set(pos[0], pos[1], pos[2]);
    camera.lookAt(target[0], target[1], target[2]);
    camera.updateMatrixWorld(true);
    camera.updateProjectionMatrix();

    // 1. Render exact World Pos + Depth G-buffer (model only, no ground, no lines)
    groundMesh.visible = false;
    if (sketchLinesGroup) sketchLinesGroup.visible = false;
    if (creaseLinesGroup) creaseLinesGroup.visible = false;
    scene.background = null;
    const prevClear = new THREE.Color();
    renderer.getClearColor(prevClear);
    const prevAlpha = renderer.getClearAlpha();

    scene.overrideMaterial = posMat;
    renderer.setRenderTarget(posRt);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, true, true);
    renderer.render(scene, camera);
    const posBuf = new Float32Array(gbuffSize * gbuffSize * 4);
    renderer.readRenderTargetPixels(posRt, 0, 0, gbuffSize, gbuffSize, posBuf);

    // 2. Render exact World Normal + Mask G-buffer
    scene.overrideMaterial = nrmMat;
    renderer.setRenderTarget(nrmRt);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, true, true);
    renderer.render(scene, camera);
    const nrmBuf = new Float32Array(gbuffSize * gbuffSize * 4);
    renderer.readRenderTargetPixels(nrmRt, 0, 0, gbuffSize, gbuffSize, nrmBuf);

    // 3. Render exact Material-Slot ID G-buffer (Upgrade #2: zero cross-material projection bleed!)
    scene.overrideMaterial = null;
    currentRoot?.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = obj as THREE.Mesh;
        m.material = m.userData.slotIdMaterial;
      }
    });
    renderer.setRenderTarget(slotRt);
    renderer.setClearColor(0x000000, 0);
    renderer.clear(true, true, true);
    renderer.render(scene, camera);
    const slotRgba = new Uint8Array(gbuffSize * gbuffSize * 4);
    renderer.readRenderTargetPixels(slotRt, 0, 0, gbuffSize, gbuffSize, slotRgba);
    const slotIds = new Uint8Array(gbuffSize * gbuffSize);
    for (let i = 0; i < slotIds.length; i++) slotIds[i] = slotRgba[i * 4];

    // 4. Render requested conditioning frame (clay | sketch | semantic-crease)
    renderer.setRenderTarget(null);
    renderer.setClearColor(prevClear, prevAlpha);
    const isSketch = style === 'sketch';
    const isSemantic = style === 'semantic-crease';
    currentRoot?.traverse((obj) => {
      if ((obj as THREE.Mesh).isMesh) {
        const m = obj as THREE.Mesh;
        m.material = isSketch ? m.userData.sketchMaterial : isSemantic ? m.userData.semanticMaterial : m.userData.clayMaterial;
      }
    });
    if (sketchLinesGroup) sketchLinesGroup.visible = isSketch;
    if (creaseLinesGroup) creaseLinesGroup.visible = isSemantic;
    groundMesh.visible = !isSketch;
    scene.background = new THREE.Color(isSketch ? '#f4f2ec' : isSemantic ? '#aeb6bf' : '#9fa7b0');
    renderer.render(scene, camera);

    return {
      viewMatrix: Array.from(camera.matrixWorldInverse.elements),
      projectionMatrix: Array.from(camera.projectionMatrix.elements),
      posBase64: float32ToBase64(posBuf),
      nrmBase64: float32ToBase64(nrmBuf),
      slotBase64: bytesToBase64(slotIds),
      slotNames: loadedSlotNames,
      gbuffSize,
    };
  },
};

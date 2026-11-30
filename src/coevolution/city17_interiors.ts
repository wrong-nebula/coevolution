import * as THREE from 'three';

export interface InteriorSlotConfig {
  id: 'concourse' | 'substation' | 'hotel';
  baseUrl: string;
  sceneParam: string;
  fallbackUrl: string;
  pos: [number, number, number];
  yawDeg: number;
  scale: number;
}

export interface InteriorGenRecord {
  gen: number;
  label: string;
  status: string;
  geometry?: {
    passed?: boolean;
    triangles?: number;
    modelGlb?: string;
  };
  projected?: {
    passed?: boolean;
    glbUrl?: string;
  };
  physics?: {
    passed?: boolean;
    physicsScore?: number;
  };
}

export interface InteriorStateDoc {
  title?: string;
  activeGen?: number;
  generations?: InteriorGenRecord[];
}

export const INTERIOR_SLOTS: InteriorSlotConfig[] = [
  {
    id: 'concourse',
    baseUrl: '/coevolution-city17-concourse-interior',
    sceneParam: 'city17-concourse-interior',
    fallbackUrl: '/city17-aerial/interiors/concourse/interior.glb',
    pos: [0, 0, -25.8],
    yawDeg: 0,
    scale: 1.22,
  },
  {
    id: 'substation',
    baseUrl: '/coevolution-city17-substation-interior',
    sceneParam: 'city17-substation-interior',
    fallbackUrl: '/city17-aerial/interiors/substation/interior.glb',
    pos: [-18.5, 0, 5.0],
    yawDeg: 78,
    scale: 1.0,
  },
  {
    id: 'hotel',
    baseUrl: '/coevolution-city17-hotel-interior',
    sceneParam: 'city17-hotel-interior',
    fallbackUrl: '/city17-aerial/interiors/hotel/interior.glb',
    pos: [-15.5, 0, -11.5],
    yawDeg: 52,
    scale: 1.0,
  },
];

const interiorStateCache = new Map<string, InteriorStateDoc | null>();

export async function fetchInteriorState(slot: InteriorSlotConfig): Promise<InteriorStateDoc | null> {
  if (interiorStateCache.has(slot.id)) {
    return interiorStateCache.get(slot.id) ?? null;
  }
  try {
    const res = await fetch(`${slot.baseUrl}/state.json`);
    if (!res.ok) {
      interiorStateCache.set(slot.id, null);
      return null;
    }
    const doc = (await res.json()) as InteriorStateDoc;
    interiorStateCache.set(slot.id, doc);
    return doc;
  } catch {
    interiorStateCache.set(slot.id, null);
    return null;
  }
}

export async function resolveInteriorGenUrl(
  slot: InteriorSlotConfig,
  gen: number,
): Promise<{ url: string; record: InteriorGenRecord | null }> {
  const st = await fetchInteriorState(slot);
  const gens = (st?.generations || []).filter((g) => g.status === 'complete' && g.geometry?.modelGlb);
  if (gens.length > 0) {
    const exact = gens.find((g) => g.gen === gen);
    const chosen = exact || gens.filter((g) => g.gen <= gen).pop() || gens[gens.length - 1];
    if (chosen?.projected?.glbUrl) {
      return { url: chosen.projected.glbUrl, record: chosen };
    }
    if (chosen?.geometry?.modelGlb) {
      return { url: chosen.geometry.modelGlb, record: chosen };
    }
  }
  return { url: slot.fallbackUrl, record: null };
}

function seededRnd(seed: number) {
  let s = seed * 9973 + 17;
  return () => {
    s = (s * 16807) % 2147483647;
    return (s - 1) / 2147483646;
  };
}

function finalizeTex(canvas: HTMLCanvasElement, repeat = true, srgb = true): THREE.CanvasTexture {
  const tex = new THREE.CanvasTexture(canvas);
  if (srgb) tex.colorSpace = THREE.SRGBColorSpace;
  tex.wrapS = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.wrapT = repeat ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping;
  tex.anisotropy = 8;
  return tex;
}

function makeConcourseTileTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 512;
  bc.height = 512;
  const bctx = bc.getContext('2d')!;
  const rnd = seededRnd(101);

  ctx.fillStyle = '#474642';
  ctx.fillRect(0, 0, 512, 512);
  bctx.fillStyle = '#383838';
  bctx.fillRect(0, 0, 512, 512);

  const cells = 4;
  const step = 512 / cells;
  for (let r = 0; r < cells; r++) {
    for (let col = 0; col < cells; col++) {
      const x = col * step;
      const y = r * step;
      const v = 138 + Math.floor((rnd() - 0.5) * 18);
      ctx.fillStyle = `rgb(${v + 4}, ${v + 1}, ${v - 5})`;
      ctx.fillRect(x + 3, y + 3, step - 6, step - 6);
      bctx.fillStyle = '#d4d4d4';
      bctx.fillRect(x + 3, y + 3, step - 6, step - 6);

      for (let i = 0; i < 40; i++) {
        ctx.fillStyle = rnd() > 0.5 ? 'rgba(55,52,48,0.12)' : 'rgba(220,216,208,0.10)';
        ctx.fillRect(x + 4 + rnd() * (step - 10), y + 4 + rnd() * (step - 10), 2 + rnd() * 5, 2 + rnd() * 5);
      }
    }
  }
  // Dark-maroon diamond inlays at tile intersections (matching HL2 concourse floor!)
  for (let r = 0; r <= cells; r++) {
    for (let col = 0; col <= cells; col++) {
      const cx = col * step;
      const cy = r * step;
      const d = 17;
      ctx.save();
      ctx.translate(cx, cy);
      ctx.rotate(Math.PI * 0.25);
      ctx.fillStyle = '#5c2623';
      ctx.fillRect(-d, -d, d * 2, d * 2);
      ctx.strokeStyle = '#2d2825';
      ctx.lineWidth = 2;
      ctx.strokeRect(-d, -d, d * 2, d * 2);
      ctx.restore();
      bctx.save();
      bctx.translate(cx, cy);
      bctx.rotate(Math.PI * 0.25);
      bctx.fillStyle = '#a8a8a8';
      bctx.fillRect(-d + 1, -d + 1, d * 2 - 2, d * 2 - 2);
      bctx.restore();
    }
  }
  for (let i = 0; i < 90; i++) {
    ctx.fillStyle = `rgba(38,36,34,${0.03 + rnd() * 0.05})`;
    ctx.beginPath();
    ctx.arc(rnd() * 512, rnd() * 512, 10 + rnd() * 34, 0, Math.PI * 2);
    ctx.fill();
  }
  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeMosaicTileTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 512;
  bc.height = 512;
  const bctx = bc.getContext('2d')!;
  const rnd = seededRnd(202);

  ctx.fillStyle = '#48453f';
  ctx.fillRect(0, 0, 512, 512);
  bctx.fillStyle = '#3c3c3c';
  bctx.fillRect(0, 0, 512, 512);

  const n = 8;
  const s = 512 / n;
  const palette = ['#aba291', '#5a5f5d', '#8b775c', '#c2b9a7'];
  for (let r = 0; r < n; r++) {
    for (let col = 0; col < n; col++) {
      const idx = (r + col) % 2 === 0 ? (r % 2 === 0 ? 0 : 3) : col % 2 === 0 ? 1 : 2;
      const base = new THREE.Color(palette[idx]);
      base.offsetHSL(0, 0, (rnd() - 0.5) * 0.06);
      ctx.fillStyle = `#${base.getHexString()}`;
      ctx.fillRect(col * s + 2, r * s + 2, s - 4, s - 4);
      bctx.fillStyle = '#cccccc';
      bctx.fillRect(col * s + 2, r * s + 2, s - 4, s - 4);
    }
  }
  for (let i = 0; i < 120; i++) {
    ctx.fillStyle = `rgba(34,30,26,${0.04 + rnd() * 0.06})`;
    ctx.fillRect(rnd() * 512, rnd() * 512, 8 + rnd() * 28, 8 + rnd() * 28);
  }
  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeLimestoneAshlarTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 512;
  bc.height = 512;
  const bctx = bc.getContext('2d')!;
  const rnd = seededRnd(303);

  ctx.fillStyle = '#6e6a61';
  ctx.fillRect(0, 0, 512, 512);
  bctx.fillStyle = '#404040';
  bctx.fillRect(0, 0, 512, 512);

  const rows = 8;
  const cols = 4;
  const rh = 512 / rows;
  const cw = 512 / cols;
  for (let r = 0; r < rows; r++) {
    const ox = (r % 2) * (cw * 0.5);
    for (let col = -1; col <= cols; col++) {
      const v = 148 + Math.floor((rnd() - 0.5) * 18);
      ctx.fillStyle = `rgb(${v + 4}, ${v}, ${v - 8})`;
      ctx.fillRect(col * cw + ox + 2, r * rh + 2, cw - 4, rh - 4);
      bctx.fillStyle = '#cfcfcf';
      bctx.fillRect(col * cw + ox + 2, r * rh + 2, cw - 4, rh - 4);
    }
  }
  for (let i = 0; i < 150; i++) {
    ctx.fillStyle = `rgba(45,42,38,${0.04 + rnd() * 0.08})`;
    ctx.fillRect(rnd() * 512, rnd() * 512, 3 + rnd() * 14, 16 + rnd() * 64);
  }
  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeDadoPlasterTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 512;
  bc.height = 512;
  const bctx = bc.getContext('2d')!;
  const rnd = seededRnd(404);

  // Canvas y=0 is TOP (v=1), y=512 is BOTTOM (v=0): weathered cream upper, peeling Soviet olive-teal lower
  const grad = ctx.createLinearGradient(0, 0, 0, 512);
  grad.addColorStop(0.0, '#7c7668');
  grad.addColorStop(0.56, '#968e7c');
  grad.addColorStop(0.58, '#3f534c');
  grad.addColorStop(1.0, '#2b3a35');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 512);

  bctx.fillStyle = '#909090';
  bctx.fillRect(0, 0, 512, 512);

  for (let i = 0; i < 240; i++) {
    const x = rnd() * 512;
    const y = rnd() * 512;
    const w = 6 + rnd() * 26;
    const h = 8 + rnd() * 38;
    ctx.fillStyle = rnd() > 0.45 ? 'rgba(34,36,30,0.10)' : 'rgba(182,174,154,0.08)';
    ctx.fillRect(x, y, w, h);
    bctx.fillStyle = rnd() > 0.5 ? '#b4b4b4' : '#6c6c6c';
    bctx.fillRect(x, y, w * 0.5, h * 0.5);
  }
  ctx.fillStyle = '#2b231b';
  ctx.fillRect(0, 292, 512, 9);
  bctx.fillStyle = '#e8e8e8';
  bctx.fillRect(0, 292, 512, 9);

  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeIndustrialConcreteTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 512;
  bc.height = 512;
  const bctx = bc.getContext('2d')!;
  const rnd = seededRnd(505);

  ctx.fillStyle = '#575d5e';
  ctx.fillRect(0, 0, 512, 512);
  bctx.fillStyle = '#8a8a8a';
  bctx.fillRect(0, 0, 512, 512);

  ctx.strokeStyle = 'rgba(26,30,32,0.45)';
  ctx.lineWidth = 3;
  for (let y = 0; y < 512; y += 128) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke();
    bctx.fillStyle = '#383838'; bctx.fillRect(0, y, 512, 3);
    for (let x = 64; x < 512; x += 128) {
      ctx.fillStyle = '#252a2c';
      ctx.beginPath(); ctx.arc(x, y + 64, 4, 0, Math.PI * 2); ctx.fill();
      bctx.fillStyle = '#222222';
      bctx.beginPath(); ctx.arc(x, y + 64, 5, 0, Math.PI * 2); ctx.fill();
    }
  }
  for (let i = 0; i < 190; i++) {
    const x = rnd() * 512;
    const y = rnd() * 512;
    const pick = rnd();
    ctx.fillStyle = pick < 0.45
      ? 'rgba(32,68,64,0.13)'
      : pick < 0.70
        ? 'rgba(92,54,32,0.11)'
        : 'rgba(22,26,28,0.14)';
    ctx.fillRect(x, y, 3 + rnd() * 14, 18 + rnd() * 84);
  }
  // Crisp upright industrial Cyrillic stenciling ("КДСТ-17", "660V")
  ctx.fillStyle = 'rgba(202, 174, 72, 0.46)';
  ctx.font = 'bold 24px monospace';
  ctx.fillText('КДСТ-17', 26, 232);
  ctx.fillText('660V', 322, 366);

  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeFrostedWindowTex() {
  // Authentic dark-mullioned dusty industrial overcast window glass (never blown-out #FFF!)
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 384;
  const ctx = c.getContext('2d')!;
  const rnd = seededRnd(808);

  const grad = ctx.createLinearGradient(0, 0, 0, 384);
  grad.addColorStop(0.0, '#8ba3b8');
  grad.addColorStop(0.5, '#6e8496');
  grad.addColorStop(1.0, '#4f6270');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 256, 384);

  // Subtle condensation & Eastern European soot vignette on each pane
  for (let i = 0; i < 90; i++) {
    ctx.fillStyle = rnd() > 0.5 ? 'rgba(205,222,235,0.08)' : 'rgba(28,36,44,0.10)';
    ctx.fillRect(rnd() * 256, rnd() * 384, 6 + rnd() * 26, 12 + rnd() * 44);
  }

  // Dark wrought-iron outer frame & 3x4 industrial muntin grid!
  ctx.fillStyle = '#252b30';
  ctx.fillRect(0, 0, 256, 14);
  ctx.fillRect(0, 370, 256, 14);
  ctx.fillRect(0, 0, 14, 384);
  ctx.fillRect(242, 0, 14, 384);
  for (const x of [84, 168]) ctx.fillRect(x - 4, 0, 8, 384);
  for (const y of [96, 192, 288]) ctx.fillRect(0, y - 4, 256, 8);

  return finalizeTex(c, true, true);
}

function makeCatwalkGrateTex() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 256;
  bc.height = 256;
  const bctx = bc.getContext('2d')!;

  ctx.fillStyle = '#2a2f34';
  ctx.fillRect(0, 0, 256, 256);
  bctx.fillStyle = '#404040';
  bctx.fillRect(0, 0, 256, 256);

  ctx.fillStyle = '#4c545c';
  bctx.fillStyle = '#e0e0e0';
  for (let y = 0; y < 256; y += 32) {
    for (let x = 0; x < 256; x += 32) {
      for (const [ox, oy, ang] of [[8, 8, 0.78], [24, 24, -0.78]]) {
        ctx.save(); ctx.translate(x + ox, y + oy); ctx.rotate(ang);
        ctx.fillRect(-6, -2, 12, 4); ctx.restore();
        bctx.save(); bctx.translate(x + ox, y + oy); bctx.rotate(ang);
        bctx.fillRect(-6, -2, 12, 4); bctx.restore();
      }
    }
  }
  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeTurbineEnamelTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  const bc = document.createElement('canvas');
  bc.width = 512;
  bc.height = 512;
  const bctx = bc.getContext('2d')!;
  const rnd = seededRnd(606);

  ctx.fillStyle = '#2a6f69';
  ctx.fillRect(0, 0, 512, 512);
  bctx.fillStyle = '#888888';
  bctx.fillRect(0, 0, 512, 512);

  ctx.strokeStyle = 'rgba(18,44,42,0.55)';
  ctx.lineWidth = 3;
  for (let y = 0; y < 512; y += 128) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke();
    for (let x = 16; x < 512; x += 32) {
      ctx.fillStyle = '#1d4c48';
      ctx.beginPath(); ctx.arc(x, y + 12, 3.5, 0, Math.PI * 2); ctx.fill();
      bctx.fillStyle = '#dcdcdc';
      bctx.beginPath(); ctx.arc(x, y + 12, 4, 0, Math.PI * 2); bctx.fill();
    }
  }
  for (let i = 0; i < 140; i++) {
    ctx.fillStyle = rnd() > 0.35 ? 'rgba(18,28,28,0.16)' : 'rgba(130,180,172,0.10)';
    ctx.fillRect(rnd() * 512, rnd() * 512, 4 + rnd() * 14, 14 + rnd() * 64);
  }
  return { map: finalizeTex(c, true, true), bumpMap: finalizeTex(bc, true, false) };
}

function makeChainlinkTex() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.clearRect(0, 0, 256, 256);
  ctx.strokeStyle = '#757c84';
  ctx.lineWidth = 4.5;
  const step = 32;
  for (let i = -256; i <= 512; i += step) {
    ctx.beginPath(); ctx.moveTo(i, 0); ctx.lineTo(i + 256, 256); ctx.stroke();
    ctx.beginPath(); ctx.moveTo(i + 256, 0); ctx.lineTo(i, 256); ctx.stroke();
  }
  ctx.strokeStyle = '#a4adb6';
  ctx.lineWidth = 1.5;
  for (let i = -256; i <= 512; i += step) {
    ctx.beginPath(); ctx.moveTo(i + 1, 0); ctx.lineTo(i + 257, 256); ctx.stroke();
  }
  return finalizeTex(c, true, true);
}

function makeHazardStripeTex() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#c49b2c';
  ctx.fillRect(0, 0, 256, 256);
  ctx.fillStyle = '#232629';
  for (let i = -256; i < 512; i += 48) {
    ctx.beginPath();
    ctx.moveTo(i, 0);
    ctx.lineTo(i + 22, 0);
    ctx.lineTo(i + 22 + 256, 256);
    ctx.lineTo(i + 256, 256);
    ctx.closePath();
    ctx.fill();
  }
  ctx.fillStyle = 'rgba(30,28,24,0.22)';
  ctx.fillRect(0, 0, 256, 256);
  return finalizeTex(c, true, true);
}

function makeWoodPanelTex() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  const rnd = seededRnd(707);
  ctx.fillStyle = '#4e3726';
  ctx.fillRect(0, 0, 256, 256);
  for (let y = 0; y < 256; y += 3) {
    ctx.fillStyle = rnd() > 0.5 ? 'rgba(32,20,12,0.18)' : 'rgba(116,84,56,0.12)';
    ctx.fillRect(0, y, 256, 2 + rnd() * 3);
  }
  ctx.strokeStyle = 'rgba(24,14,8,0.45)';
  ctx.lineWidth = 3;
  ctx.strokeRect(10, 10, 236, 236);
  return finalizeTex(c, true, true);
}

function makeBreencastScreenTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 768;
  const ctx = c.getContext('2d')!;
  const grad = ctx.createLinearGradient(0, 0, 0, 768);
  grad.addColorStop(0, '#0a293c');
  grad.addColorStop(0.5, '#124b6b');
  grad.addColorStop(1, '#081f2e');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, 512, 768);

  const rg = ctx.createRadialGradient(256, 330, 30, 256, 330, 230);
  rg.addColorStop(0, 'rgba(130, 232, 255, 0.72)');
  rg.addColorStop(0.6, 'rgba(56, 189, 248, 0.26)');
  rg.addColorStop(1, 'rgba(10, 30, 46, 0)');
  ctx.fillStyle = rg;
  ctx.fillRect(0, 0, 512, 768);

  ctx.strokeStyle = 'rgba(155, 243, 255, 0.62)';
  ctx.lineWidth = 8;
  ctx.beginPath();
  ctx.arc(256, 320, 155, 0, Math.PI * 2);
  ctx.stroke();

  ctx.fillStyle = '#0d2638';
  ctx.beginPath();
  ctx.arc(256, 278, 66, 0, Math.PI * 2);
  ctx.fill();
  ctx.beginPath();
  ctx.ellipse(256, 455, 138, 120, 0, Math.PI, Math.PI * 2);
  ctx.fill();
  ctx.strokeStyle = '#9bf3ff';
  ctx.lineWidth = 5;
  ctx.strokeRect(216, 260, 32, 20);
  ctx.strokeRect(264, 260, 32, 20);

  ctx.fillStyle = '#9bf3ff';
  ctx.font = 'bold 44px monospace';
  ctx.textAlign = 'center';
  ctx.fillText('CITY 17', 256, 80);
  ctx.font = 'bold 26px monospace';
  ctx.fillStyle = '#d4f8ff';
  ctx.fillText('CITIZEN NOTICE', 256, 122);
  ctx.fillText('WELCOME TO CITY 17', 256, 610);
  ctx.font = '22px monospace';
  ctx.fillStyle = '#7dd3fc';
  ctx.fillText('SECTOR C // OVERWATCH', 256, 654);

  ctx.fillStyle = 'rgba(0, 12, 20, 0.26)';
  for (let y = 0; y < 768; y += 6) ctx.fillRect(0, y, 512, 2);
  ctx.strokeStyle = '#56ccf2';
  ctx.lineWidth = 10;
  ctx.strokeRect(14, 14, 484, 740);
  return finalizeTex(c, false, true);
}

function makeScheduleBoardTex() {
  const c = document.createElement('canvas');
  c.width = 768;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#101418';
  ctx.fillRect(0, 0, 768, 256);
  ctx.strokeStyle = '#68737e';
  ctx.lineWidth = 8;
  ctx.strokeRect(5, 5, 758, 246);

  ctx.fillStyle = '#f5d47a';
  ctx.font = 'bold 34px monospace';
  ctx.fillText('CITY 17 CENTRAL // DEPARTURES', 24, 48);
  ctx.fillStyle = '#5a6570';
  ctx.fillRect(20, 62, 728, 4);

  const rows = [
    ['01', 'NOVA PROSPEKT', '10:25', 'BOARDING', '#7dd3fc'],
    ['02', 'SECTOR C LABS', '10:40', 'RESTRICTED', '#fbbf24'],
    ['03', 'CANAL ROUTE 17', '11:05', 'DELAYED', '#f87171'],
    ['04', 'CITADEL EXPRESS', '11:30', 'OVERWATCH', '#7dd3fc'],
  ];
  ctx.font = 'bold 27px monospace';
  rows.forEach(([plat, dest, time, st, col], idx) => {
    const y = 104 + idx * 38;
    ctx.fillStyle = '#1b2229';
    ctx.fillRect(20, y - 26, 728, 32);
    ctx.fillStyle = '#f8f5ec';
    ctx.fillText(plat, 30, y);
    ctx.fillText(dest, 92, y);
    ctx.fillText(time, 412, y);
    ctx.fillStyle = col;
    ctx.fillText(st, 526, y);
  });
  return finalizeTex(c, false, true);
}

function makeOscilloscopeTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 320;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#071b22';
  ctx.fillRect(0, 0, 512, 320);

  ctx.strokeStyle = 'rgba(56, 189, 248, 0.24)';
  ctx.lineWidth = 1.5;
  for (let x = 0; x <= 512; x += 32) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, 320); ctx.stroke(); }
  for (let y = 0; y <= 320; y += 32) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(512, y); ctx.stroke(); }

  ctx.strokeStyle = '#67e8f9';
  ctx.lineWidth = 4.5;
  ctx.beginPath();
  for (let x = 20; x < 492; x += 4) {
    const y = 148 + Math.sin(x * 0.055) * 44 + Math.cos(x * 0.14) * 14;
    if (x === 20) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  ctx.fillStyle = '#9bf3ff';
  ctx.font = 'bold 24px monospace';
  ctx.fillText('HYDRO-GRID // 660V NOMINAL', 22, 38);
  ctx.font = 'bold 20px monospace';
  ctx.fillStyle = '#34d399';
  ctx.fillText('TURB-01: 98.4%   TURB-02: 97.9%', 22, 290);
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 6;
  ctx.strokeRect(6, 6, 500, 308);
  return finalizeTex(c, false, true);
}

function makeClockFaceTex() {
  const c = document.createElement('canvas');
  c.width = 512;
  c.height = 512;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#b9b09c';
  ctx.fillRect(0, 0, 512, 512);

  // Toned parchment vintage dial (never clips to white under warm lobby pendant!)
  const rg = ctx.createRadialGradient(256, 256, 50, 256, 256, 244);
  rg.addColorStop(0, '#cfc7b4');
  rg.addColorStop(0.82, '#b6ad98');
  rg.addColorStop(1, '#857c6a');
  ctx.fillStyle = rg;
  ctx.beginPath(); ctx.arc(256, 256, 244, 0, Math.PI * 2); ctx.fill();

  ctx.strokeStyle = '#111111';
  ctx.lineWidth = 22;
  ctx.beginPath(); ctx.arc(256, 256, 234, 0, Math.PI * 2); ctx.stroke();

  for (let h = 0; h < 12; h++) {
    const a = (h / 12) * Math.PI * 2 - Math.PI * 0.5;
    ctx.strokeStyle = '#0d0d0d';
    ctx.lineWidth = h % 3 === 0 ? 15 : 8;
    ctx.beginPath();
    ctx.moveTo(256 + Math.cos(a) * 176, 256 + Math.sin(a) * 176);
    ctx.lineTo(256 + Math.cos(a) * 218, 256 + Math.sin(a) * 218);
    ctx.stroke();
  }

  ctx.fillStyle = '#0c0c0c';
  ctx.font = 'bold 56px serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('12', 256, 104);
  ctx.fillText('3', 408, 256);
  ctx.fillText('6', 256, 408);
  ctx.fillText('9', 104, 256);

  // Heavy pitch-black hands showing 10:17
  ctx.strokeStyle = '#080808';
  ctx.lineCap = 'round';
  ctx.lineWidth = 20;
  ctx.beginPath(); ctx.moveTo(256, 256); ctx.lineTo(148, 188); ctx.stroke();
  ctx.lineWidth = 14;
  ctx.beginPath(); ctx.moveTo(256, 256); ctx.lineTo(394, 298); ctx.stroke();
  // Red second hand
  ctx.strokeStyle = '#991b1b';
  ctx.lineWidth = 7;
  ctx.beginPath(); ctx.moveTo(256, 256); ctx.lineTo(220, 108); ctx.stroke();
  ctx.fillStyle = '#080808';
  ctx.beginPath(); ctx.arc(256, 256, 18, 0, Math.PI * 2); ctx.fill();
  return finalizeTex(c, false, true);
}

function makeAmberCoilTex() {
  const c = document.createElement('canvas');
  c.width = 256;
  c.height = 256;
  const ctx = c.getContext('2d')!;
  ctx.fillStyle = '#231610';
  ctx.fillRect(0, 0, 256, 256);
  // Glowing ribbed induction-coil louvers inside dark steel bezel
  for (let y = 18; y < 238; y += 22) {
    const g = ctx.createLinearGradient(0, y, 0, y + 14);
    g.addColorStop(0.0, '#7c2d12');
    g.addColorStop(0.45, '#f59e0b');
    g.addColorStop(0.55, '#fbbf24');
    g.addColorStop(1.0, '#7c2d12');
    ctx.fillStyle = g;
    ctx.fillRect(20, y, 216, 13);
  }
  // Vertical cooling fins & dark steel frame
  ctx.fillStyle = 'rgba(20, 14, 12, 0.72)';
  for (const x of [72, 128, 184]) ctx.fillRect(x - 3, 16, 6, 224);
  ctx.strokeStyle = '#302420';
  ctx.lineWidth = 18;
  ctx.strokeRect(9, 9, 238, 238);
  return finalizeTex(c, false, true);
}

let cachedMats: Record<string, THREE.MeshStandardMaterial> | null = null;

export function getInteriorMaterials(): Record<string, THREE.MeshStandardMaterial> {
  if (cachedMats) return cachedMats;
  const concourseTile = makeConcourseTileTex();
  const mosaicTile = makeMosaicTileTex();
  const limestoneAshlar = makeLimestoneAshlarTex();
  const dadoPlaster = makeDadoPlasterTex();
  const indConcrete = makeIndustrialConcreteTex();
  const frostedWin = makeFrostedWindowTex();
  const catwalk = makeCatwalkGrateTex();
  const turbEnamel = makeTurbineEnamelTex();
  const chainlink = makeChainlinkTex();
  const hazard = makeHazardStripeTex();
  const woodPanel = makeWoodPanelTex();
  const breencast = makeBreencastScreenTex();
  const schedule = makeScheduleBoardTex();
  const osc = makeOscilloscopeTex();
  const clock = makeClockFaceTex();
  const amberCoil = makeAmberCoilTex();

  cachedMats = {
    concourse_tile: new THREE.MeshStandardMaterial({
      map: concourseTile.map,
      bumpMap: concourseTile.bumpMap,
      bumpScale: 0.03,
      roughness: 0.68,
      metalness: 0.06,
      envMapIntensity: 0.45,
    }),
    mosaic_tile: new THREE.MeshStandardMaterial({
      map: mosaicTile.map,
      bumpMap: mosaicTile.bumpMap,
      bumpScale: 0.025,
      roughness: 0.72,
      metalness: 0.05,
      envMapIntensity: 0.4,
    }),
    limestone_ashlar: new THREE.MeshStandardMaterial({
      map: limestoneAshlar.map,
      bumpMap: limestoneAshlar.bumpMap,
      bumpScale: 0.045,
      roughness: 0.88,
      metalness: 0.02,
      envMapIntensity: 0.32,
    }),
    limestone: new THREE.MeshStandardMaterial({
      map: limestoneAshlar.map,
      bumpMap: limestoneAshlar.bumpMap,
      bumpScale: 0.03,
      color: '#c6bfb2',
      roughness: 0.86,
      metalness: 0.02,
      envMapIntensity: 0.35,
    }),
    dado_plaster: new THREE.MeshStandardMaterial({
      map: dadoPlaster.map,
      bumpMap: dadoPlaster.bumpMap,
      bumpScale: 0.04,
      roughness: 0.90,
      metalness: 0.02,
      envMapIntensity: 0.28,
    }),
    industrial_concrete: new THREE.MeshStandardMaterial({
      map: indConcrete.map,
      bumpMap: indConcrete.bumpMap,
      bumpScale: 0.06,
      roughness: 0.88,
      metalness: 0.04,
      envMapIntensity: 0.30,
    }),
    catwalk_grate: new THREE.MeshStandardMaterial({
      map: catwalk.map,
      bumpMap: catwalk.bumpMap,
      bumpScale: 0.05,
      roughness: 0.46,
      metalness: 0.72,
      envMapIntensity: 0.70,
    }),
    turbine_enamel: new THREE.MeshStandardMaterial({
      map: turbEnamel.map,
      bumpMap: turbEnamel.bumpMap,
      bumpScale: 0.035,
      roughness: 0.34,
      metalness: 0.52,
      envMapIntensity: 0.82,
    }),
    chainlink_fence: new THREE.MeshStandardMaterial({
      map: chainlink,
      alphaTest: 0.42,
      transparent: true,
      side: THREE.DoubleSide,
      roughness: 0.48,
      metalness: 0.72,
      envMapIntensity: 0.65,
    }),
    hazard_stripe: new THREE.MeshStandardMaterial({
      map: hazard,
      roughness: 0.64,
      metalness: 0.22,
    }),
    wood_panel: new THREE.MeshStandardMaterial({
      map: woodPanel,
      roughness: 0.78,
      metalness: 0.04,
      envMapIntensity: 0.32,
    }),
    doormat: new THREE.MeshStandardMaterial({
      color: '#5a432d',
      roughness: 0.98,
      metalness: 0.0,
    }),
    brass: new THREE.MeshStandardMaterial({
      color: '#b7924c',
      roughness: 0.34,
      metalness: 0.82,
      envMapIntensity: 0.85,
    }),
    red_drum: new THREE.MeshStandardMaterial({
      color: '#8f2c24',
      roughness: 0.56,
      metalness: 0.28,
      envMapIntensity: 0.55,
    }),
    iron: new THREE.MeshStandardMaterial({
      color: '#343a42',
      roughness: 0.46,
      metalness: 0.70,
      envMapIntensity: 0.68,
    }),
    combine_steel: new THREE.MeshStandardMaterial({
      color: '#324150',
      roughness: 0.42,
      metalness: 0.68,
      envMapIntensity: 0.70,
    }),
    combine_glow: new THREE.MeshStandardMaterial({
      color: '#9bf3ff',
      emissive: '#38bdf8',
      emissiveIntensity: 2.2,
      roughness: 0.18,
      metalness: 0.10,
    }),
    breencast_screen: new THREE.MeshStandardMaterial({
      map: breencast,
      emissiveMap: breencast,
      emissive: '#9be7ff',
      emissiveIntensity: 1.45,
      roughness: 0.22,
      metalness: 0.12,
    }),
    schedule_board: new THREE.MeshStandardMaterial({
      map: schedule,
      emissiveMap: schedule,
      emissive: '#fff4d4',
      emissiveIntensity: 1.15,
      roughness: 0.34,
      metalness: 0.12,
    }),
    oscilloscope_screen: new THREE.MeshStandardMaterial({
      map: osc,
      emissiveMap: osc,
      emissive: '#67e8f9',
      emissiveIntensity: 1.40,
      roughness: 0.20,
      metalness: 0.12,
    }),
    clock_face: new THREE.MeshStandardMaterial({
      map: clock,
      color: '#c4bcb0',
      roughness: 0.88,
      metalness: 0.0,
      envMapIntensity: 0.15,
    }),
    frosted_daylight: new THREE.MeshStandardMaterial({
      map: frostedWin,
      emissiveMap: frostedWin,
      color: '#a3b8c8',
      emissive: '#6a869c',
      emissiveIntensity: 0.34,
      roughness: 0.34,
      metalness: 0.10,
      transparent: true,
      opacity: 0.92,
      side: THREE.DoubleSide,
    }),
    warm_lamp: new THREE.MeshStandardMaterial({
      color: '#fff4d2',
      emissive: '#ffca78',
      emissiveIntensity: 2.8,
      roughness: 0.15,
      metalness: 0.0,
    }),
    cool_fluoro: new THREE.MeshStandardMaterial({
      color: '#e6faff',
      emissive: '#a8ecff',
      emissiveIntensity: 2.6,
      roughness: 0.15,
      metalness: 0.0,
    }),
    amber_coil: new THREE.MeshStandardMaterial({
      map: amberCoil,
      emissiveMap: amberCoil,
      color: '#e59a42',
      emissive: '#ea580c',
      emissiveIntensity: 1.35,
      roughness: 0.34,
      metalness: 0.42,
    }),
  };
  return cachedMats;
}

/**
 * Computes upright, non-mirrored box-projected UVs in building-local Y-up space,
 * completely neutralizing any per-node PCA rotation applied by `pgm`.
 */
function applyBoxUVsInRootSpace(
  geom: THREE.BufferGeometry,
  relMat: THREE.Matrix4,
  nMat: THREE.Matrix3,
  tileU: number,
  tileV: number,
  wallAlignY = false,
) {
  const pos = geom.attributes.position;
  if (!pos) return;
  if (!geom.attributes.normal) geom.computeVertexNormals();
  const nrm = geom.attributes.normal;
  const uvs = new Float32Array(pos.count * 2);
  const invU = 1.0 / Math.max(tileU, 0.2);
  const invV = 1.0 / Math.max(tileV, 0.2);

  const p = new THREE.Vector3();
  const n = new THREE.Vector3();

  let minY = Infinity;
  let maxY = -Infinity;
  if (wallAlignY) {
    for (let i = 0; i < pos.count; i++) {
      p.fromBufferAttribute(pos, i).applyMatrix4(relMat);
      if (p.y < minY) minY = p.y;
      if (p.y > maxY) maxY = p.y;
    }
  }
  const spanY = Math.max(maxY - minY, 0.5);

  for (let i = 0; i < pos.count; i++) {
    p.fromBufferAttribute(pos, i).applyMatrix4(relMat);
    n.fromBufferAttribute(nrm, i).applyMatrix3(nMat).normalize();
    const ax = Math.abs(n.x);
    const ay = Math.abs(n.y);
    const az = Math.abs(n.z);
    let u = 0;
    let v = 0;
    if (ay >= ax && ay >= az) {
      u = p.x * invU;
      v = -p.z * invV;
    } else if (az >= ax) {
      // Viewer looking at +Z face sees +X to the right; looking at -Z face sees -X to the right
      u = (n.z >= 0 ? p.x : -p.x) * invU;
      v = wallAlignY ? (p.y - minY) / spanY : p.y * invV;
    } else {
      // Viewer looking at +X face sees -Z to the right; looking at -X face sees +Z to the right
      u = (n.x >= 0 ? -p.z : p.z) * invU;
      v = wallAlignY ? (p.y - minY) / spanY : p.y * invV;
    }
    uvs[i * 2] = u;
    uvs[i * 2 + 1] = v;
  }
  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
}

/**
 * Splits a multi-panel graphic mesh into connected components and projects upright [0..1]x[0..1]
 * UVs onto each display face in building-local Y-up space (never upside-down, mirrored, or squashed).
 */
function applyNormalizedGraphicUVsInRootSpace(
  geom: THREE.BufferGeometry,
  relMat: THREE.Matrix4,
  nMat: THREE.Matrix3,
) {
  const pos = geom.attributes.position;
  if (!pos) return;
  if (!geom.attributes.normal) geom.computeVertexNormals();
  const nrm = geom.attributes.normal;
  const count = pos.count;

  const worldPos: THREE.Vector3[] = new Array(count);
  const worldNrm: THREE.Vector3[] = new Array(count);
  for (let i = 0; i < count; i++) {
    worldPos[i] = new THREE.Vector3().fromBufferAttribute(pos, i).applyMatrix4(relMat);
    worldNrm[i] = new THREE.Vector3().fromBufferAttribute(nrm, i).applyMatrix3(nMat).normalize();
  }

  // Build vertex adjacency to find independent display panels (e.g., dual monitors + terminal)
  const adj: number[][] = Array.from({ length: count }, () => []);
  const idx = geom.index;
  if (idx) {
    const arr = idx.array;
    for (let t = 0; t + 2 < arr.length; t += 3) {
      const a = arr[t], b = arr[t + 1], c = arr[t + 2];
      adj[a].push(b, c);
      adj[b].push(a, c);
      adj[c].push(a, b);
    }
  } else {
    for (let t = 0; t + 2 < count; t += 3) {
      adj[t].push(t + 1, t + 2);
      adj[t + 1].push(t, t + 2);
      adj[t + 2].push(t, t + 1);
    }
  }

  const visited = new Uint8Array(count);
  const uvs = new Float32Array(count * 2);
  const upVec = new THREE.Vector3(0, 1, 0);

  for (let start = 0; start < count; start++) {
    if (visited[start]) continue;
    const comp: number[] = [];
    const stack = [start];
    visited[start] = 1;
    while (stack.length > 0) {
      const u = stack.pop()!;
      comp.push(u);
      for (const nb of adj[u]) {
        if (!visited[nb]) {
          visited[nb] = 1;
          stack.push(nb);
        }
      }
    }

    // Compute centroid & extents of this screen/window island in building-local space
    const centroid = new THREE.Vector3();
    let xMin = Infinity, xMax = -Infinity, zMin = Infinity, zMax = -Infinity;
    for (const vi of comp) {
      const wp = worldPos[vi];
      centroid.add(wp);
      if (wp.x < xMin) xMin = wp.x;
      if (wp.x > xMax) xMax = wp.x;
      if (wp.z < zMin) zMin = wp.z;
      if (wp.z > zMax) zMax = wp.z;
    }
    centroid.multiplyScalar(1 / Math.max(comp.length, 1));
    const spanX = xMax - xMin;
    const spanZ = zMax - zMin;

    // Detect whether this panel sits on an East/West wall (thin in X, wide in Z) or North/South wall (thin in Z, wide in X)!
    const faceN = new THREE.Vector3();
    if (spanZ > spanX * 2.2) {
      // East/West side wall window or display: inward normal points toward X = 0
      const targetX = centroid.x > 0 ? -1 : 1;
      for (const vi of comp) {
        const vn = worldNrm[vi];
        if (Math.abs(vn.y) < 0.7 && vn.x * targetX > 0.25) faceN.add(vn);
      }
      if (faceN.lengthSq() < 1e-4) faceN.set(targetX, 0, 0);
      else faceN.normalize();
    } else {
      // North/South or angled display: inward normal points toward viewer side (+Z, or -Z if near South wall z > 3.2)
      const targetZ = centroid.z > 3.2 ? -1 : 1;
      for (const vi of comp) {
        const vn = worldNrm[vi];
        if (Math.abs(vn.y) < 0.7 && vn.z * targetZ > 0.25) faceN.add(vn);
      }
      if (faceN.lengthSq() < 1e-4) faceN.set(0, 0, targetZ);
      else faceN.normalize();
    }

    // Exact upright screen basis: viewer looking along -faceN sees `right = up x faceN` to their right!
    const right = new THREE.Vector3().crossVectors(upVec, faceN);
    if (right.lengthSq() < 1e-4) right.set(1, 0, 0);
    right.normalize();
    const upAxis = new THREE.Vector3().crossVectors(faceN, right).normalize();

    let minU = Infinity, maxU = -Infinity;
    let minV = Infinity, maxV = -Infinity;
    const pu: number[] = new Array(comp.length);
    const pv: number[] = new Array(comp.length);
    for (let k = 0; k < comp.length; k++) {
      const p = worldPos[comp[k]];
      const du = p.dot(right);
      const dv = p.dot(upAxis);
      pu[k] = du;
      pv[k] = dv;
      if (du < minU) minU = du;
      if (du > maxU) maxU = du;
      if (dv < minV) minV = dv;
      if (dv > maxV) maxV = dv;
    }
    const spanU = Math.max(maxU - minU, 1e-3);
    const spanV = Math.max(maxV - minV, 1e-3);
    for (let k = 0; k < comp.length; k++) {
      const vi = comp[k];
      uvs[vi * 2] = (pu[k] - minU) / spanU;
      uvs[vi * 2 + 1] = (pv[k] - minV) / spanV;
    }
  }

  geom.setAttribute('uv', new THREE.BufferAttribute(uvs, 2));
}

const TILE_SCALE: Record<string, [number, number]> = {
  concourse_tile: [2.2, 2.2],
  mosaic_tile: [1.8, 1.8],
  limestone_ashlar: [2.6, 2.6],
  limestone: [2.6, 2.6],
  dado_plaster: [3.0, 3.0],
  industrial_concrete: [3.4, 3.4],
  catwalk_grate: [1.1, 1.1],
  turbine_enamel: [1.8, 1.8],
  chainlink_fence: [0.62, 0.62],
  hazard_stripe: [0.75, 0.75],
  wood_panel: [1.4, 1.4],
  frosted_daylight: [1.22, 1.78],
};

const GRAPHIC_SLOTS = new Set([
  'breencast_screen',
  'schedule_board',
  'oscilloscope_screen',
  'clock_face',
  'frosted_daylight',
  'amber_coil',
]);

export function applyInteriorMaterials(root: THREE.Object3D, pureClay: boolean, pureClayMat: THREE.Material) {
  const mats = getInteriorMaterials();
  root.updateMatrixWorld(true);
  const invRoot = root.matrixWorld.clone().invert();
  const relMat = new THREE.Matrix4();
  const nMat = new THREE.Matrix3();

  root.traverse((obj) => {
    const m = obj as THREE.Mesh;
    if (!m.isMesh) return;
    const mat0 = Array.isArray(m.material) ? m.material[0] : m.material;
    if (!m.userData.origMatName) {
      m.userData.origMatName = mat0?.name || m.name || '';
    }
    // Preserve Potemkin3D-baked PBR architecture meshes (embedded baseColor + normal + ORM)
    if (!m.userData.bakedPotemkinChecked) {
      m.userData.bakedPotemkinChecked = true;
      const std = mat0 as THREE.MeshStandardMaterial | undefined;
      if (std && (std.map || std.normalMap)) {
        std.envMapIntensity = 0.55;
        if (std.aoMap) std.aoMapIntensity = 0.72;
        m.userData.bakedPotemkinMat = std;
      }
    }
    if (m.userData.bakedPotemkinMat) {
      m.material = pureClay ? pureClayMat : m.userData.bakedPotemkinMat;
      m.castShadow = true;
      m.receiveShadow = true;
      return;
    }

    const k = String(m.userData.origMatName || '').toLowerCase();
    if (!m.userData.interiorUvApplied) {
      relMat.multiplyMatrices(invRoot, m.matrixWorld);
      nMat.getNormalMatrix(relMat);
      if (GRAPHIC_SLOTS.has(k)) {
        applyNormalizedGraphicUVsInRootSpace(m.geometry, relMat, nMat);
      } else if (k === 'dado_plaster') {
        applyBoxUVsInRootSpace(m.geometry, relMat, nMat, 3.0, 3.0, true);
      } else {
        const [tu, tv] = TILE_SCALE[k] ?? [2.0, 2.0];
        applyBoxUVsInRootSpace(m.geometry, relMat, nMat, tu, tv, false);
      }
      m.userData.interiorUvApplied = true;
    }

    if (pureClay) {
      m.material = k === 'frosted_daylight' ? mats.frosted_daylight : pureClayMat;
    } else {
      m.material = mats[k] || mats.industrial_concrete;
    }
    const isLight = k === 'warm_lamp' || k === 'cool_fluoro' || k === 'frosted_daylight' || k === 'chainlink_fence';
    m.castShadow = !isLight;
    m.receiveShadow = true;
  });
}

function localZUpToWorld(slot: InteriorSlotConfig, lx: number, ly: number, lz: number): THREE.Vector3 {
  const v = new THREE.Vector3(lx * slot.scale, lz * slot.scale, -ly * slot.scale);
  v.applyAxisAngle(new THREE.Vector3(0, 1, 0), THREE.MathUtils.degToRad(slot.yawDeg));
  v.add(new THREE.Vector3(...slot.pos));
  return v;
}

export function isCameraInsideHotel(worldPos: THREE.Vector3): boolean {
  const hs = INTERIOR_SLOTS.find((s) => s.id === 'hotel')!;
  const rel = worldPos.clone().sub(new THREE.Vector3(...hs.pos));
  rel.applyAxisAngle(new THREE.Vector3(0, 1, 0), -THREE.MathUtils.degToRad(hs.yawDeg));
  // Local glTF coords inside hotel footprint: X in [-5.3, +5.3], Y in [0, 3.8], Z in [-4.1, +4.1]
  return Math.abs(rel.x) < 5.3 && rel.y > 0.0 && rel.y < 3.8 && Math.abs(rel.z) < 4.1;
}

export function setupInteriorLighting(scene: THREE.Scene) {
  if (scene.getObjectByName('city17_interior_lights')) return;
  const grp = new THREE.Group();
  grp.name = 'city17_interior_lights';

  const byId = Object.fromEntries(INTERIOR_SLOTS.map((s) => [s.id, s])) as Record<InteriorSlotConfig['id'], InteriorSlotConfig>;

  const addPt = (slot: InteriorSlotConfig, lx: number, ly: number, lz: number, hex: string, intensity: number, dist: number, decay = 1.4) => {
    const l = new THREE.PointLight(hex, intensity, dist, decay);
    l.position.copy(localZUpToWorld(slot, lx, ly, lz));
    grp.add(l);
  };

  // 1. Concourse anchored lights: station pendant clusters + cyan Breencast spill + overcast window fill
  const cs = byId.concourse;
  addPt(cs, -1.30, -2.05, 4.85, '#ffe1b0', 22, 16, 1.35);
  addPt(cs, 1.30, 2.05, 4.85, '#d2e8f8', 22, 16, 1.35);
  addPt(cs, 2.35, 2.40, 3.65, '#48cae4', 24, 13, 1.35); // Breencast cyan spill
  addPt(cs, -3.20, 0.20, 2.40, '#b9d6ee', 14, 14, 1.4); // Overcast window fill
  addPt(cs, 3.40, -0.40, 2.45, '#b8f2ff', 12, 10, 1.45); // East security booth fluoro

  // 2. Substation anchored lights: high-bay turbine lamps + rich warm amber stator coil glow + cyan switchgear!
  const ss = byId.substation;
  addPt(ss, -2.02, 0.80, 5.95, '#c4f0f5', 28, 16, 1.35);
  addPt(ss, 2.02, 0.80, 5.95, '#c4f0f5', 28, 16, 1.35);
  addPt(ss, 0.0, -2.80, 4.20, '#96dbd6', 18, 14, 1.35);
  addPt(ss, -1.05, 2.90, 2.95, '#ff9830', 26, 9, 1.4);  // West turbine warm amber coil glow
  addPt(ss, 1.05, 2.90, 2.95, '#ff9830', 26, 9, 1.4);   // East turbine warm amber coil glow
  addPt(ss, 2.15, -2.90, 2.05, '#48cae4', 12, 7, 1.45); // Switchgear cyan oscilloscope glow

  // 3. Hotel lobby anchored lights: warm vintage hanging pendants + elevator cab sconce + soft side fill!
  const hs = byId.hotel;
  addPt(hs, 0.20, 2.15, 2.52, '#ffcb80', 16, 12, 1.45);  // Offset rear pendant (raking light, never blows out clock!)
  addPt(hs, 0.0, -1.25, 2.62, '#ffd699', 16, 12, 1.45);  // Vestibule pendant bulb
  addPt(hs, -1.50, 2.55, 2.22, '#ffb866', 12, 6.5, 1.45); // Warm brass elevator cab light
  addPt(hs, 2.85, 0.90, 2.30, '#ffe0ad', 10, 8, 1.45);  // Subtle fill on East doors, bicycle & crates

  scene.add(grp);
}

export function getInteriorLocalCamera(bid: 'concourse' | 'substation' | 'hotel'): {
  pos: [number, number, number];
  target: [number, number, number];
  fov: number;
} {
  // Local glTF Y-up coords: [lx, lz, -ly]
  if (bid === 'concourse') {
    return { pos: [0.15, 2.05, 3.25], target: [0.55, 2.85, -2.75], fov: 68 };
  }
  if (bid === 'substation') {
    return { pos: [-1.45, 2.55, 4.65], target: [0.55, 2.55, -1.55], fov: 74 };
  }
  return { pos: [0.05, 1.68, 3.55], target: [0.25, 1.52, -2.55], fov: 72 };
}

export function setupSingleInteriorLocalLighting(scene: THREE.Scene, bid: 'concourse' | 'substation' | 'hotel') {
  if (scene.getObjectByName('city17_single_interior_lights')) return;
  const grp = new THREE.Group();
  grp.name = 'city17_single_interior_lights';
  const addPt = (lx: number, ly: number, lz: number, hex: string, intensity: number, dist: number, decay = 1.4) => {
    const l = new THREE.PointLight(hex, intensity, dist, decay);
    l.position.set(lx, lz, -ly);
    grp.add(l);
  };
  if (bid === 'concourse') {
    addPt(-1.30, -2.05, 4.85, '#ffe1b0', 22, 16, 1.35);
    addPt(1.30, 2.05, 4.85, '#d2e8f8', 22, 16, 1.35);
    addPt(2.35, 2.40, 3.65, '#48cae4', 24, 13, 1.35);
    addPt(-3.20, 0.20, 2.40, '#b9d6ee', 14, 14, 1.4);
    addPt(3.40, -0.40, 2.45, '#b8f2ff', 12, 10, 1.45);
  } else if (bid === 'substation') {
    addPt(-2.02, 0.80, 5.95, '#c4f0f5', 28, 16, 1.35);
    addPt(2.02, 0.80, 5.95, '#c4f0f5', 28, 16, 1.35);
    addPt(0.0, -2.80, 4.20, '#96dbd6', 18, 14, 1.35);
    addPt(-1.05, 2.90, 2.95, '#ff9830', 26, 9, 1.4);
    addPt(1.05, 2.90, 2.95, '#ff9830', 26, 9, 1.4);
    addPt(2.15, -2.90, 2.05, '#48cae4', 12, 7, 1.45);
  } else {
    addPt(0.20, 2.15, 2.52, '#ffcb80', 16, 12, 1.45);
    addPt(0.0, -1.25, 2.62, '#ffd699', 16, 12, 1.45);
    addPt(-1.50, 2.55, 2.22, '#ffb866', 12, 6.5, 1.45);
    addPt(2.85, 0.90, 2.30, '#ffe0ad', 10, 8, 1.45);
  }
  scene.add(grp);
}

export function getInteriorCamera(bid: 'concourse' | 'substation' | 'hotel'): {
  pos: [number, number, number];
  target: [number, number, number];
  fov: number;
} {
  const slot = INTERIOR_SLOTS.find((s) => s.id === bid)!;
  if (bid === 'concourse') {
    // Wide unobstructed central-aisle framing: patterned floor & suitcases in foreground, chain-link checkpoint & portal,
    // bright readable split-flap departure board center-left, hanging cyan Breencast monitor 100% clear on right!
    const p = localZUpToWorld(slot, 0.15, -3.25, 2.05);
    const t = localZUpToWorld(slot, 0.55, 2.75, 2.85);
    return { pos: [p.x, p.y, p.z], target: [t.x, t.y, t.z], fov: 68 };
  }
  if (bid === 'substation') {
    // Slightly off-axis wide framing: descending steel stairs left, red fuel drum + 100% visible switchgear oscilloscope right,
    // angled view across twin colossal sea-green turbines showing ribbed generator drums + glowing amber stator coils, crane & trusses!
    const p = localZUpToWorld(slot, -1.45, -4.65, 2.55);
    const t = localZUpToWorld(slot, 0.55, 1.55, 2.55);
    return { pos: [p.x, p.y, p.z], target: [t.x, t.y, t.z], fov: 74 };
  }
  // Hotel tenement lobby: unobstructed entrance framing showing grounded timber stairs (left), full-height caged iron
  // elevator (center-left), crisp readable analog clock + offset pendant + ribbed radiator (center-north), doors + spoked bike + crates (right)!
  const p = localZUpToWorld(slot, 0.05, -3.55, 1.68);
  const t = localZUpToWorld(slot, 0.25, 2.55, 1.52);
  return { pos: [p.x, p.y, p.z], target: [t.x, t.y, t.z], fov: 72 };
}

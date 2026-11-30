/**
 * Calibrated OpenRouter System One Decision Gate ESM helper (`baseten/bison-1` primary)
 * for `mv_grid_paint.mjs` and `loopbench_runner.mjs`.
 *
 * Uses the verified `/api/alpha/decisions` schema (`state` + `questions` -> `data.answers`),
 * enforces `maxConcurrency <= 3` on `baseten/bison-1`, and uses defect-predicate framing.
 */
import { execFileSync } from 'node:child_process';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';

export const DECISIONS_URL = 'https://openrouter.ai/api/alpha/decisions';
export const DEFAULT_BISON_MODEL = 'baseten/bison-1';

const VIEW_SCORE_LEVELS = [
  '0 - Broken: major camera drift, collapsed/floating geometry, or severe artifacts',
  '1 - Weak: noticeable geometry mismatch, boxy/sparse massing, or harsh baked shadows',
  '2 - Acceptable: coherent silhouette with minor detail, alignment, or material flaws',
  '3 - Strong: crisp alignment, believable tectonic craft, and clean material patina',
  '4 - Exceptional: competition-grade silhouette, crisp details, zero visual flaws',
];

const semaphores = new Map();
function getSemaphore(model, limit = 3) {
  if (!semaphores.has(model)) {
    semaphores.set(model, { active: 0, limit, queue: [] });
  }
  return semaphores.get(model);
}

async function withSlot(model, limit, fn) {
  const sem = getSemaphore(model, limit);
  if (sem.active >= sem.limit) {
    await new Promise((r) => sem.queue.push(r));
  }
  sem.active++;
  try {
    return await fn();
  } finally {
    sem.active--;
    const next = sem.queue.shift();
    if (next) next();
  }
}

export function loadOpenRouterKey() {
  if (process.env.OPENROUTER_API_KEY?.trim()) return process.env.OPENROUTER_API_KEY.trim();
  const p = path.join(os.homedir(), '.config', 'pgbench', 'openrouter.key');
  if (fs.existsSync(p)) {
    const val = fs.readFileSync(p, 'utf8').trim();
    if (val) return val;
  }
  throw new Error('OpenRouter API key not found (set OPENROUTER_API_KEY or ~/.config/pgbench/openrouter.key)');
}

export function encodeDecisionImage(inputPath, maxDim = 768) {
  if (typeof inputPath === 'string' && inputPath.startsWith('data:image/')) return inputPath;
  if (!fs.existsSync(inputPath)) throw new Error(`Decision image not found: ${inputPath}`);
  const stat = fs.statSync(inputPath);
  const ext = path.extname(inputPath).toLowerCase();
  if (stat.size <= 240_000 && (ext === '.jpg' || ext === '.jpeg' || ext === '.png')) {
    const mime = ext === '.png' ? 'image/png' : 'image/jpeg';
    return `data:${mime};base64,${fs.readFileSync(inputPath).toString('base64')}`;
  }
  const tmpOut = path.join(
    os.tmpdir(),
    `coevo-bison-${process.pid}-${Date.now()}-${Math.random().toString(36).slice(2, 7)}.jpg`,
  );
  try {
    execFileSync(
      'sips',
      ['-s', 'format', 'jpeg', '-s', 'formatOptions', '86', '-Z', String(maxDim), inputPath, '--out', tmpOut],
      { stdio: ['ignore', 'ignore', 'ignore'], timeout: 15_000 },
    );
    if (fs.existsSync(tmpOut) && fs.statSync(tmpOut).size > 0) {
      return `data:image/jpeg;base64,${fs.readFileSync(tmpOut).toString('base64')}`;
    }
  } catch {
    // Fallback to raw encoding
  } finally {
    try { fs.unlinkSync(tmpOut); } catch {}
  }
  const mime = ext === '.jpg' || ext === '.jpeg' ? 'image/jpeg' : 'image/png';
  return `data:${mime};base64,${fs.readFileSync(inputPath).toString('base64')}`;
}

export function noulProb(ans, fallback = 0) {
  if (!ans || typeof ans !== 'object' || ans.type === 'refusal') return fallback;
  if (typeof ans.noul === 'number' && Number.isFinite(ans.noul)) return ans.noul;
  if (typeof ans.probability === 'number' && Number.isFinite(ans.probability)) return ans.probability;
  if (typeof ans.decision === 'boolean' && typeof ans.confidence === 'number' && Number.isFinite(ans.confidence)) {
    return ans.decision ? ans.confidence : 1 - ans.confidence;
  }
  const dist = ans.probabilities || ans.distribution;
  if (dist && typeof dist === 'object') {
    if (typeof dist.true === 'number') return dist.true;
    if (typeof dist.yes === 'number') return dist.yes;
  }
  return fallback;
}

export function expectedScore1To5(ans, levels = VIEW_SCORE_LEVELS, fallback = 3.5) {
  if (!ans || typeof ans !== 'object' || ans.type === 'refusal') return fallback;
  const probs = ans.probabilities;
  if (probs && typeof probs === 'object' && !Array.isArray(probs)) {
    const entries = Object.entries(probs).filter(([, v]) => typeof v === 'number' && Number.isFinite(v));
    const totalP = entries.reduce((s, [, v]) => s + v, 0);
    if (totalP > 0.01) {
      let exp0 = 0;
      let matched = false;
      for (let i = 0; i < levels.length; i++) {
        const p = probs[String(i)] ?? probs[levels[i]];
        if (typeof p === 'number' && Number.isFinite(p)) {
          exp0 += i * p;
          matched = true;
        }
      }
      if (!matched) exp0 = entries.reduce((s, [, v], i) => s + i * v, 0);
      return +(1 + exp0 / totalP).toFixed(3);
    }
  }
  if (typeof ans.score === 'number' && Number.isFinite(ans.score)) {
    return +(1 + ans.score).toFixed(3);
  }
  return fallback;
}

export async function callBisonDecisions({
  state,
  questions,
  model = DEFAULT_BISON_MODEL,
  apiKey,
  maxConcurrency = 3,
  maxRetries = 4,
  timeoutMs = 60_000,
}) {
  const key = apiKey || loadOpenRouterKey();
  return withSlot(model, maxConcurrency, async () => {
    const t0 = Date.now();
    let lastErr = null;
    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      const controller = new AbortController();
      const timer = setTimeout(() => controller.abort(), timeoutMs);
      try {
        const res = await fetch(DECISIONS_URL, {
          method: 'POST',
          headers: {
            Authorization: `Bearer ${key}`,
            'Content-Type': 'application/json',
            'HTTP-Referer': 'https://potemkin3d.local/coevolution-v2',
            'X-Title': 'Co-Evolution v2 Bison-1 View Gate',
          },
          body: JSON.stringify({ model, state, questions }),
          signal: controller.signal,
        });
        const text = await res.text();
        let data = null;
        try { data = JSON.parse(text); } catch {}
        if (res.status === 429 || res.status >= 500) {
          lastErr = new Error(`HTTP ${res.status}: ${(data?.error?.message || text).slice(0, 200)}`);
          if (attempt < maxRetries) {
            await new Promise((r) => setTimeout(r, Math.min(8000, 650 * (2 ** attempt) + Math.random() * 350)));
            continue;
          }
          throw lastErr;
        }
        if (!res.ok || !data) {
          throw new Error(`HTTP ${res.status}: ${(data?.error?.message || text).slice(0, 240)}`);
        }
        const answers = data.answers || data.decisions || data.results || {};
        const costUsd = typeof data?.usage?.cost === 'number' ? data.usage.cost : 0.00022;
        return {
          ok: true,
          model: data.model || model,
          ms: Date.now() - t0,
          costUsd,
          answers,
          usage: data.usage || {},
        };
      } catch (err) {
        lastErr = err;
        if (attempt < maxRetries && (err?.name === 'AbortError' || /429|502|503|504|ECONNRESET|fetch failed/i.test(String(err?.message || '')))) {
          await new Promise((r) => setTimeout(r, Math.min(8000, 650 * (2 ** attempt) + Math.random() * 300)));
          continue;
        }
        return { ok: false, model, ms: Date.now() - t0, costUsd: 0, error: String(err?.message || err), answers: {} };
      } finally {
        clearTimeout(timer);
      }
    }
    return { ok: false, model, ms: Date.now() - t0, costUsd: 0, error: String(lastErr?.message || lastErr), answers: {} };
  });
}

/**
 * Pre-projection `baseten/bison-1` view admission gate for 2x2 painted tiles.
 */
export async function evaluatePaintedViewAdmission({
  clayPath,
  paintedPath,
  landmarkTilePath = null,
  viewId = 'view',
  assetName = 'building',
  model = DEFAULT_BISON_MODEL,
  apiKey,
}) {
  const hasLm = Boolean(landmarkTilePath && fs.existsSync(landmarkTilePath));
  const state = [
    {
      type: 'text',
      text:
        `You are the pre-projection texture admission gate for 3D UV projection onto "${assetName}" (view "${viewId}").\n` +
        `Image 1 is the EXACT 3D geometry render (ground-truth camera pose and silhouette).\n` +
        `Image 2 is the AI-painted candidate that will be back-projected onto the 3D UV atlas.`,
    },
    { type: 'text', text: 'Image 1 — 3D Geometry Reference:' },
    { type: 'image_url', image_url: { url: encodeDecisionImage(clayPath, 768) } },
    { type: 'text', text: 'Image 2 — Painted Candidate View:' },
    { type: 'image_url', image_url: { url: encodeDecisionImage(paintedPath, 768) } },
  ];
  if (hasLm) {
    state.push({ type: 'text', text: 'Image 3 — Frozen Canonical Landmark Reference (expected material palette & identity):' });
    state.push({ type: 'image_url', image_url: { url: encodeDecisionImage(landmarkTilePath, 768) } });
  }

  const questions = {
    major_pose_drift: {
      type: 'noul',
      instructions: 'Did Image 2 noticeably shift, zoom, rotate, or distort the camera angle or building silhouette compared to Image 1? Judge ONLY 3D silhouette and camera alignment.',
      criteria: {
        true: 'Image 2 clearly shifted, zoomed, rotated, or warped the building outline, roofline, or opening placement relative to Image 1.',
        false: 'Image 2 matches the camera angle, perspective, building silhouette, and opening positions of Image 1.',
      },
    },
    hallucinated_geometry: {
      type: 'noul',
      instructions: 'Did Image 2 invent unwanted extra objects or structures not present in Image 1 (e.g. trees, people, cars, background buildings, or extra roofs)?',
      criteria: {
        true: 'Image 2 added significant extra objects, foliage, figures, or structures not present in Image 1.',
        false: 'Image 2 only painted realistic surface materials onto the existing geometry of Image 1 on a clean backdrop.',
      },
    },
    harsh_baked_shadows: {
      type: 'noul',
      instructions: 'Does Image 2 contain harsh directional sunlit cast shadows or blown-out highlights instead of soft even overcast illumination?',
      criteria: {
        true: 'Sharp hard-edged sunlit cast shadows or strong directional sun glare are baked across the facade.',
        false: 'Lighting is soft, diffused, and even overcast suitable for relightable 3D PBR albedo textures.',
      },
    },
    fake_painted_openings: {
      type: 'noul',
      instructions: 'Are major architectural openings (windows/doors) or deep overhangs painted flat onto blank slabs in Image 2 where real 3D geometry is missing in Image 1?',
      criteria: {
        true: 'Important openings or deep projections are painted flat onto blank walls and need real 3D geometry.',
        false: 'The 3D geometry in Image 1 already has physical relief/openings matching Image 2.',
      },
    },
    projection_quality: {
      type: 'score',
      instructions: 'Overall suitability of Image 2 for back-projection onto the 3D UV atlas (alignment, crispness, realistic patina, neutral lighting).',
      criteria: VIEW_SCORE_LEVELS,
    },
  };
  if (hasLm) {
    questions.landmark_drift_or_collapse = {
      type: 'noul',
      instructions: 'Did Image 2 drastically drift away from Image 3s canonical material palette, weathering style, or building identity?',
      criteria: {
        true: 'Image 2 dramatically changed the building material color palette, architectural style, or landmark identity compared to Image 3.',
        false: 'Image 2 stays visually consistent with Image 3s canonical palette, materials, and architectural identity.',
      },
    };
  }

  const resp = await callBisonDecisions({ state, questions, model, apiKey });
  if (!resp.ok) {
    return {
      ok: false,
      viewId,
      model,
      error: resp.error,
      admitted: true,
      action: 'admit_fallback',
      viewWeightMul: 1.0,
      costUsd: 0,
    };
  }

  const a = resp.answers || {};
  const poseDrift = +noulProb(a.major_pose_drift, 0).toFixed(3);
  const hallucinated = +noulProb(a.hallucinated_geometry, 0).toFixed(3);
  const harshShadow = +noulProb(a.harsh_baked_shadows, 0).toFixed(3);
  const fakeOpen = +noulProb(a.fake_painted_openings, 0).toFixed(3);
  const lmDrift = hasLm ? +noulProb(a.landmark_drift_or_collapse, 0).toFixed(3) : 0;
  const quality = expectedScore1To5(a.projection_quality, VIEW_SCORE_LEVELS, 3.5);

  const reasons = [];
  if (poseDrift >= 0.58) reasons.push(`major_pose_drift (${Math.round(poseDrift * 100)}%)`);
  if (hallucinated >= 0.65) reasons.push(`hallucinated_geometry (${Math.round(hallucinated * 100)}%)`);
  if (lmDrift >= 0.68) reasons.push(`landmark_drift_or_collapse (${Math.round(lmDrift * 100)}%)`);
  if (harshShadow >= 0.75) reasons.push(`harsh_baked_shadows (${Math.round(harshShadow * 100)}%)`);
  if (fakeOpen >= 0.68) reasons.push(`fake_painted_openings (${Math.round(fakeOpen * 100)}%)`);

  let action = 'admit';
  let admitted = true;
  let viewWeightMul = +Math.max(0.55, Math.min(1.15, (quality / 3.8) * (1 - 0.3 * poseDrift - 0.2 * lmDrift))).toFixed(3);

  if (poseDrift >= 0.58 || hallucinated >= 0.65 || quality < 2.6) {
    action = 'reject';
    admitted = false;
    viewWeightMul = 0.02;
  } else if (fakeOpen >= 0.68) {
    action = 'flag_procgen';
    admitted = true;
    viewWeightMul = +Math.max(0.45, Math.min(1.0, (quality / 4.0) * (1 - 0.35 * poseDrift))).toFixed(3);
  }

  const admissionScore = +(quality - 1.4 * poseDrift - 1.1 * hallucinated - 0.6 * lmDrift - 0.4 * harshShadow).toFixed(3);

  return {
    ok: true,
    viewId,
    model: resp.model,
    ms: resp.ms,
    costUsd: +resp.costUsd.toFixed(6),
    admitted,
    action,
    admissionScore,
    qualityScore: +quality.toFixed(3),
    viewWeightMul,
    probabilities: {
      majorPoseDrift: poseDrift,
      hallucinatedGeometry: hallucinated,
      harshBakedShadows: harshShadow,
      fakePaintedOpenings: fakeOpen,
      landmarkDrift: lmDrift,
    },
    reasons,
  };
}

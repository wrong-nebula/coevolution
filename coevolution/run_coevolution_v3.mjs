#!/usr/bin/env node
/**
 * Co-Evolution v3 — MapAnything multi-view metric proposals + Metric POM baker.
 *
 * v3 keeps the v2 loop and replaces its perception stages:
 *   per-view monocular depth            -> MapAnything multi-view metric depth, conditioned on the exact
 *                                          capture poses/intrinsics (+ optional interior depth anchor)
 *   normal-residual tier routing        -> routing by measured metric displacement (|p90 delta| > 15 mm = Tier 2 CAD)
 *   binary silhouette hull              -> depth-fused carving (hollows under overhangs, recesses)
 *   8-bit luminance height              -> multi-view confidence-gated bake + metric 16-bit POM height
 *
 * Two ways to run:
 *
 *   node coevolution/run_coevolution_v3.mjs --offline-views <views dir> [--glb <blockout.glb>] [--details <json>]
 *       $0. Runs every v3 perception stage on views that already exist (painted tiles + G-buffers),
 *       e.g. a previous run's `gen0/views` or a `capture_views_offline.mjs` fixture. No paint, no sculpt.
 *
 *   node coevolution/run_coevolution_v3.mjs --allow-paid-paint
 *       The full generational loop (`run_coevolution_v2.mjs --depth-backend mapanything`). This calls the
 *       paid painter and sculptor exactly like v2, so it refuses to start without the explicit flag.
 *
 * Options: --conditioning pose+depth|pose-only (default pose+depth), --skip-depth (reuse existing MapAnything maps),
 *          --out <dir> (offline outputs; default <views dir>/../v3), --max-proposals N, --device auto|mps|cpu
 */
import { spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMapAnythingPython, resolvePython, resolveSam3Ckpt } from './paths.mjs';

const PY = resolvePython();
const MAPANYTHING_PYTHON = resolveMapAnythingPython();

function parseArgs(argv) {
  const out = {};
  for (let i = 2; i < argv.length; i++) {
    if (!argv[i].startsWith('--')) continue;
    const key = argv[i].slice(2);
    const next = argv[i + 1];
    if (next === undefined || next.startsWith('--')) out[key] = true;
    else out[key] = argv[++i];
  }
  return out;
}

function run(cmd, args, label, opts = {}) {
  console.log(`\n▶ ${label}`);
  const t0 = Date.now();
  const r = spawnSync(cmd, args, { cwd: ROOT, encoding: 'utf8', maxBuffer: 256 * 1024 * 1024, env: { ...process.env, ...(opts.env || {}) } });
  if (r.status !== 0) {
    process.stderr.write((r.stderr || '').slice(-2000));
    throw new Error(`${label} failed (exit ${r.status})`);
  }
  const last = (r.stdout || '').trim().split('\n').pop() || '';
  console.log(`  ${last.slice(0, 400)}  [${((Date.now() - t0) / 1000).toFixed(1)}s]`);
  try {
    return JSON.parse(last);
  } catch {
    return { raw: last };
  }
}

function runOffline(args) {
  const viewsDir = path.resolve(String(args['offline-views']));
  if (!fs.existsSync(path.join(viewsDir, 'views.json'))) throw new Error(`no views.json in ${viewsDir}`);
  const outDir = path.resolve(String(args.out || path.join(path.dirname(viewsDir), 'v3')));
  const propsDir = path.join(outDir, 'proposals');
  const bakeDir = path.join(outDir, 'bake');
  fs.mkdirSync(propsDir, { recursive: true });
  const manifest = JSON.parse(fs.readFileSync(path.join(viewsDir, 'views.json'), 'utf8'));
  const missing = manifest.views.filter((v) => !fs.existsSync(path.join(viewsDir, v.painted)));
  if (missing.length) throw new Error(`painted tiles missing for ${missing.map((v) => v.id).join(', ')} — v3 offline mode never paints`);
  const conditioning = String(args.conditioning || 'pose+depth');
  const stages = {};

  if (!args['skip-depth']) {
    stages.depth = run(
      MAPANYTHING_PYTHON,
      [path.join(COEVO, 'local_mapanything.py'), '--mode', 'views', '--views-dir', viewsDir, '--conditioning', conditioning, '--device', String(args.device || 'auto')],
      `MapAnything multi-view metric depth (${conditioning}, $0)`,
    );
  }
  const sam3Path = args['sam3-masks'] ? path.resolve(String(args['sam3-masks'])) : null;
  if (args['auto-sam3'] && !sam3Path && fs.existsSync(resolveSam3Ckpt())) {
    const autoOut = path.join(outDir, 'sam3_masks.npz');
    const sam3Args = [path.join(COEVO, 'sam3_masks.py'), '--views-dir', viewsDir, '--out', autoOut];
    if (args.domain) sam3Args.push('--domain', String(args.domain));
    stages.sam3 = run(PY, sam3Args, 'Local Meta SAM 3 semantic mask extraction ($0)');
    args['sam3-masks'] = autoOut;
  }
  const activeSam3 = args['sam3-masks'] ? path.resolve(String(args['sam3-masks'])) : null;

  const propArgs = [
    path.join(COEVO, 'discover_proposals.py'),
    '--views-dir', viewsDir,
    '--out-dir', propsDir,
    '--clustering', String(args.clustering || 'instancerecon'),
    '--max-proposals', String(args['max-proposals'] || 8),
  ];
  if (activeSam3 && fs.existsSync(activeSam3)) propArgs.push('--sam3-masks', activeSam3);
  stages.proposals = run(
    PY,
    propArgs,
    `InstanceRecon 3D proposals (${args.clustering || 'instancerecon'}, confidence-gated)`,
  );

  const hullArgs = [
    path.join(COEVO, 'visual_hull_3d.py'),
    '--views-dir', viewsDir,
    '--out-dir', propsDir,
    '--backend', String(args.backend || 'instancerecon'),
    '--num-volumes', String(args['num-volumes'] || 4),
    '--grid', String(args.grid || 88),
  ];
  if (String(args.backend || 'instancerecon') === 'instancerecon' && !args['no-fine-refine']) {
    hullArgs.push('--fine-refine');
  }
  if (activeSam3 && fs.existsSync(activeSam3)) hullArgs.push('--sam3-masks', activeSam3);
  stages.hull = run(
    PY,
    hullArgs,
    `InstanceRecon N=${args['num-volumes'] || 4} colored TSDF + 5 cm shifted-seam hull`,
  );

  stages.guides = run(
    PY,
    [path.join(COEVO, 'local_mapanything.py'), '--mode', 'guides', '--views-dir', viewsDir, '--proposals-dir', propsDir, '--max-guides', '5'],
    'Metric cross-section sculpting guides',
  );
  if (args.glb) {
    fs.mkdirSync(bakeDir, { recursive: true });
    const bakeArgs = [path.join(COEVO, 'bake_v2_mrf_poisson.py'), '--glb', path.resolve(String(args.glb)), '--views-dir', viewsDir, '--out-dir', bakeDir, '--atlas', String(args.atlas || 2048)];
    if (args.details) bakeArgs.push('--details', path.resolve(String(args.details)));
    stages.bake = run(PY, bakeArgs, 'Confidence-gated xatlas + float32 Poisson bake + Metric POM height');
  }

  const meta = JSON.parse(fs.readFileSync(path.join(viewsDir, 'mapanything_meta.json'), 'utf8'));
  const props = JSON.parse(fs.readFileSync(path.join(propsDir, 'proposals.json'), 'utf8'));
  const hull = JSON.parse(fs.readFileSync(path.join(propsDir, 'visual_hull.json'), 'utf8'));
  const state = {
    title: 'Co-Evolution v3 (MapAnything multi-view metric) · offline perception pass',
    pipelineVersion: 'coevolution-v3-mapanything',
    depthBackend: 'mapanything',
    status: 'complete',
    updatedAt: new Date().toISOString(),
    costUsd: { paint: 0, sculpt: 0, total: 0 },
    viewsDir: path.relative(ROOT, viewsDir),
    painter: manifest.painter || null,
    mapanything: {
      model: meta.model, revision: meta.revision, device: meta.device, precision: meta.precision, conditioning: meta.conditioning,
      runtimeS: meta.runtime_s, peakRamMb: meta.peak_ram_mb, interiorMaeMm: meta.interior_mae_mm,
      multiviewReprojErrMm: meta.multiview_reproj_err_mm, overhangPxPct: meta.overhang_px_pct, deviceNote: meta.deviceNote,
    },
    suppressedHallucinationPct: props.suppressedHallucinationPct ?? null,
    tier1Count: props.tier1Count,
    tier2Count: props.tier2Count,
    metricProposals: (props.proposals || []).map((p) => ({ id: p.id, zone: p.zone, tier: p.tier, metricSpecs: p.metricSpecs || null, routingEvidence: p.routingEvidence || null })),
    hull: { source: hull.source || 'silhouette', overhangs: hull.overhangs.length, concavities: (hull.concavities || []).length, silhouetteOnlyOverhangVoxels: hull.silhouetteOnlyOverhangVoxels ?? null, totalOverhangVoxels: hull.totalOverhangVoxels },
    metricPom: stages.bake?.metricPom || null,
    sheets: { guides: 'proposals/element_guides_sheet.png', proposals: 'proposals/proposals_sheet.png', hull: 'proposals/visual_hull_sheet.png' },
  };
  fs.writeFileSync(path.join(outDir, 'state.json'), JSON.stringify(state, null, 2));
  console.log(JSON.stringify({ ok: true, mode: 'offline', outDir, tier1: state.tier1Count, tier2: state.tier2Count, suppressedHallucinationPct: state.suppressedHallucinationPct, costUsd: 0 }));
}

function main() {
  const args = parseArgs(process.argv);
  if (args['offline-views']) return runOffline(args);
  if (!args['allow-paid-paint']) {
    console.error(
      'run_coevolution_v3: the full loop calls the paid painter and sculptor (same as v2).\n' +
        '  $0 perception pass on existing views:  --offline-views <views dir> [--glb <blockout.glb>]\n' +
        '  full paid loop:                         --allow-paid-paint',
    );
    process.exit(2);
  }
  const r = spawnSync('node', [path.join(COEVO, 'run_coevolution_v2.mjs'), '--depth-backend', 'mapanything'], {
    cwd: ROOT,
    stdio: 'inherit',
    env: { ...process.env, COEVO_WEB_PREFIX: process.env.COEVO_WEB_PREFIX || '/coevolution-chapel-v3' },
  });
  process.exit(r.status ?? 1);
}

main();

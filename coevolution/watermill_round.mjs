#!/usr/bin/env node
/**
 * 10-Round Hy4-Flash-Free (`opencode/hy4-flash-free#high`, $0) Co-Evolution v2 Round Runner
 * Scene #5: Swiss Alpine Stone & Timber Watermill (`alpine-watermill`)
 *
 * Usage:
 *   node coevolution/watermill_round.mjs --gen 0              # Init Gen 0 + 2x2 Seedream Grid + MPS + Visual Hull + Baker v2
 *   node coevolution/watermill_round.mjs --gen K [--summary "..."]  # Verify & finalize Gen K sculpted by Hy4-Flash-Free
 */
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMujocoAudit, resolvePgmBin, resolveStylePython } from './paths.mjs';

const WEB_PREFIX = '/coevolution-watermill-hy4';
const PUB = path.join(ROOT, 'public/coevolution-watermill-hy4');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const BELL_TEST = path.join(COEVO, 'mujoco_bell_test.py');
const MPS_PYTHON = resolveStylePython();
const DOC_PATH = path.join(COEVO, 'workspace_watermill/recipes/site/coevolution/alpine-watermill.json');

const ROUND_LABELS = [
  'Gen 0 · True-Boolean Seed + Wheel-Race Pit',
  'Gen 1 · Timber Framing, Corbels, Quoins & Flume Trough',
  'Gen 2 · Articulated Free-Spinning Overshot Waterwheel (MuJoCo)',
  'Gen 3 · Sack-Hoist Lucarne Hood, Pulley & Loading Balcony',
  'Gen 4 · Ridge Grain-Ventilator Cupola, Eave Rafters & Snow-Guards',
  'Gen 5 · Deep-Reveal Mullions, Panelled Shutters & Stone Sills',
  'Gen 6 · Sluice-Gate Control Gear, SDS Handwheel & Stanchions',
  'Gen 7 · SDS Lantern Sconces, Wall Star-Anchors & Forged Hinges',
  'Gen 8 · Leaning Millstone, Footbridge Steps & "MOULIN 1884" Frieze',
  'Gen 9 · Fine 0x8007 Masonry, Timber Pegs, Rivets & Gauge Ticks',
  'Gen 10 · Master Convergence, Zero-Clip Audit & 4096px Final Bake',
];

function parseArgs(argv) {
  const args = {};
  for (let i = 2; i < argv.length; i++) {
    const a = argv[i];
    if (a.startsWith('--')) {
      const k = a.slice(2);
      const next = argv[i + 1];
      if (!next || next.startsWith('--')) args[k] = true;
      else {
        args[k] = next;
        i++;
      }
    }
  }
  return args;
}

function runSync(cmd, args, label) {
  console.log(`\n▶ ${label}`);
  const r = spawnSync(cmd, args, { cwd: ROOT, encoding: 'utf8', stdio: ['ignore', 'pipe', 'pipe'] });
  if (r.stdout) process.stdout.write(r.stdout);
  if (r.stderr) process.stderr.write(r.stderr);
  if (r.status !== 0) {
    throw new Error(`${label} failed (exit ${r.status}): ${(r.stderr || r.stdout || '').slice(-500)}`);
  }
  return r.stdout || '';
}

function updateState(fn) {
  const st = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
  fn(st);
  st.updatedAt = new Date().toISOString();
  fs.writeFileSync(STATE_PATH, JSON.stringify(st, null, 2));
}

function exportAndVerify(buildPy, genIdx) {
  const gPub = path.join(PUB, `gen${genIdx}`);
  fs.mkdirSync(gPub, { recursive: true });
  execFileSync('python3', [buildPy], { cwd: ROOT });

  const chk = JSON.parse(execFileSync(PGM_BIN, ['check', DOC_PATH, '--intersections'], { encoding: 'utf8' }));
  const aud = JSON.parse(execFileSync(PGM_BIN, ['audit', DOC_PATH, '--dangling'], { encoding: 'utf8' }));
  const swp = JSON.parse(execFileSync(PGM_BIN, ['sweep', DOC_PATH], { encoding: 'utf8' }));

  const emeshPath = path.join(COEVO, `workspace_watermill/gen${genIdx}.emesh`);
  const glbPath = path.join(gPub, 'model.glb');
  const detPath = path.join(gPub, 'details_0x8007.json');
  execFileSync(PGM_BIN, ['export', DOC_PATH, '--emesh', emeshPath], { encoding: 'utf8' });
  const glbRec = JSON.parse(
    execFileSync('python3', [path.join(COEVO, 'emesh_to_glb.py'), '--emesh', emeshPath, '--glb', glbPath, '--details', detPath], {
      encoding: 'utf8',
    }),
  );

  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', path.join(gPub, 'pgm_beauty_iso.png'), '--view', 'iso', '--pass', 'beauty', '--size', '768x768']);
  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', path.join(gPub, 'pgm_beauty_front.png'), '--yaw', '0', '--pitch', '10', '--pass', 'beauty', '--size', '768x768']);

  // Full MuJoCo 4.0 + CoACD audit + Articulated Waterwheel Spin-Test!
  const mjOut = execFileSync(
    'uv',
    [
      'run', '--with', 'mujoco', '--with', 'numpy', '--with', 'coacd', '--with', 'pillow',
      'python3', MJ_AUDIT, DOC_PATH,
      '--render-collisions', path.join(gPub, 'mujoco_xray.png'),
      '--export-mjcf', path.join(gPub, 'model.mjcf.xml'),
    ],
    { encoding: 'utf8', cwd: ROOT },
  );
  const mjRaw = JSON.parse(mjOut);
  const mj = Array.isArray(mjRaw) ? mjRaw[0] : mjRaw;

  try {
    const spinOut = execFileSync(
      'uv',
      ['run', '--with', 'mujoco', '--with', 'numpy', '--with', 'coacd', '--with', 'pillow', 'python3', BELL_TEST, DOC_PATH],
      { encoding: 'utf8', cwd: ROOT },
    );
    const sres = JSON.parse(spinOut.trim().split('\n').pop());
    if (sres.part) mj.spinTest = sres;
  } catch {}
  fs.writeFileSync(path.join(gPub, 'mujoco_audit.json'), JSON.stringify(mj, null, 2));

  return {
    glbPath,
    detPath,
    physics: {
      ...mj,
      xrayUrl: `${WEB_PREFIX}/gen${genIdx}/mujoco_xray.png`,
      mjcfUrl: `${WEB_PREFIX}/gen${genIdx}/model.mjcf.xml`,
    },
    geometry: {
      passed: Boolean(chk.passed && aud.passed && swp.passed),
      triangles: glbRec.triangles,
      meshes: glbRec.meshes,
      instances: glbRec.instances,
      details0x8007: glbRec.details_0x8007,
      sdsCages: chk.sds?.sdsCages ?? 0,
      quadRatio: +(chk.sds?.quadRatio ?? 0).toFixed(3),
      openPrototypes: chk.openPrototypes ?? 0,
      selfIntersecting: chk.selfIntersectingPrototypes ?? 0,
      danglingCount: aud.danglingCount ?? 0,
      components: aud.components ?? 0,
      materials: glbRec.materials,
      pgmIsoImg: `${WEB_PREFIX}/gen${genIdx}/pgm_beauty_iso.png`,
      pgmFrontImg: `${WEB_PREFIX}/gen${genIdx}/pgm_beauty_front.png`,
      modelGlb: `${WEB_PREFIX}/gen${genIdx}/model.glb`,
      detailsUrl: `${WEB_PREFIX}/gen${genIdx}/details_0x8007.json`,
    },
  };
}

function main() {
  const args = parseArgs(process.argv);
  const gen = Number(args.gen ?? 0);
  const summary = args.summary || '';
  const skipPaint = Boolean(args['skip-paint']);
  const totalRounds = 10;

  fs.mkdirSync(PUB, { recursive: true });
  if (gen === 0) {
    const initState = {
      title: '10-Round Hy4-Flash Free Marathon · Alpine Stone & Timber Watermill',
      subject: 'Swiss Alpine Stone & Timber Watermill (alpine-watermill) · opencode/hy4-flash-free ($0)',
      status: 'running',
      activeGen: 0,
      activeStage: 'Gen 0: Compiling true-boolean Alpine Watermill + 2×2 Seedream 5.5 Grid + MPS Depth + Visual Hull',
      paintModel: 'openrouter · Seedream 5.5 (2×2 Synchronized MV Grid)',
      normalModel: 'apple-silicon-mps · Depth-Anything-V2-Small ($0)',
      sculptModel: 'opencode/hy4-flash-free#high ($0 FREE!) + MuJoCo 4.0 CoACD',
      startedAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      costUsd: { fal: 0, openrouter: 0 },
      generations: Array.from({ length: totalRounds + 1 }, (_, i) => ({
        gen: i,
        label: ROUND_LABELS[i] || `Gen ${i}`,
        status: i === 0 ? 'running' : 'pending',
        geometry: null,
        physics: null,
        views: [],
        proposalsSummary: null,
        proposals: [],
        residualVsGen0Paint: null,
        projected: null,
        agentTurns: [],
        agentSummary: '',
      })),
    };
    fs.writeFileSync(STATE_PATH, JSON.stringify(initState, null, 2));
  } else {
    updateState((st) => {
      st.status = 'running';
      st.activeGen = gen;
      st.generations[gen].status = 'running';
      st.activeStage = `Gen ${gen}/10: Verifying Hy4-Flash build (pgm + MuJoCo 4.0 + Waterwheel Spin-Test)`;
    });
  }

  const buildPy = path.join(COEVO, `gen${gen}_watermill.py`);
  const gPub = path.join(PUB, `gen${gen}`);
  const gViews = path.join(gPub, 'views');
  const gProps = path.join(gPub, 'proposals');
  const gProj = path.join(gPub, 'projected');
  fs.mkdirSync(gPub, { recursive: true });
  fs.copyFileSync(buildPy, path.join(gPub, 'build.py'));

  // Write diff against previous generation!
  if (gen > 0) {
    const prevPy = path.join(COEVO, `gen${gen - 1}_watermill.py`);
    if (fs.existsSync(prevPy)) {
      const diffOut = execFileSync('python3', [
        '-c',
        `import difflib, sys; from pathlib import Path; ` +
        `a=Path(sys.argv[1]).read_text().splitlines(); b=Path(sys.argv[2]).read_text().splitlines(); ` +
        `print("\\n".join(difflib.unified_diff(a,b,fromfile=Path(sys.argv[1]).name,tofile=Path(sys.argv[2]).name,lineterm="",n=2)))`,
        prevPy, buildPy,
      ], { encoding: 'utf8' });
      fs.writeFileSync(path.join(gPub, 'code_diff.txt'), diffOut);
      const added = diffOut.split('\n').filter((l) => l.startsWith('+') && !l.startsWith('+++')).length;
      const removed = diffOut.split('\n').filter((l) => l.startsWith('-') && !l.startsWith('---')).length;
      updateState((st) => {
        st.generations[gen].codeDiffUrl = `${WEB_PREFIX}/gen${gen}/code_diff.txt`;
        st.generations[gen].diffStats = { added, removed };
        if (summary) st.generations[gen].agentSummary = summary;
        st.generations[gen].agentModel = 'opencode/hy4-flash-free#high ($0)';
      });
    }
  }

  const gExp = exportAndVerify(buildPy, gen);
  // Universal harness fix #3: auto-export exact 3D structural anchors, opening bboxes & forbidden kinematic zones!
  try {
    runSync('python3', [path.join(COEVO, 'export_anchors.py'), '--doc', DOC_PATH, '--out', path.join(gPub, 'anchors.json')], `Gen ${gen}/10 · Export Exact 3D Anchors`);
  } catch (e) {
    console.warn(`  [anchors warn] ${e.message}`);
  }
  updateState((st) => {
    st.generations[gen].geometry = gExp.geometry;
    st.generations[gen].physics = gExp.physics;
    st.activeStage = `Gen ${gen}/10: 2×2 Synchronized Seedream 5.5 Grid + Apple MPS Neural Depth`;
  });

  if (!skipPaint) {
    runSync(
      'node',
      [
        path.join(COEVO, 'mv_grid_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--rig', 'watermill',
        '--mode', gen === 0 ? 'discover' : 'faithful',
        '--web-prefix', WEB_PREFIX,
        '--gen', String(gen),
        '--state', STATE_PATH,
      ],
      `Gen ${gen}/10 · 2×2 Synchronized Seedream 5.5 Grid + Apple Silicon MPS Depth`,
    );

    runSync(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViews, '--out-dir', gProps, '--max-proposals', '8'],
      `Gen ${gen}/10 · Extract 3D Design Proposals`,
    );

    runSync(
      'python3',
      [path.join(COEVO, 'visual_hull_3d.py'), '--views-dir', gViews, '--out-dir', gProps, '--grid', '88'],
      `Gen ${gen}/10 · 3D Visual-Hull Overhang Carving`,
    );

    if (gen < totalRounds) {
      runSync(
        'uv',
        ['run', '--with', 'git+https://github.com/apple-aiml-research/ml-depth-pro-2', 'python3', path.join(COEVO, 'local_depthpro2.py'), '--mode', 'guides', '--views-dir', gViews, '--proposals-dir', gProps, '--max-guides', '4'],
        `Gen ${gen}/10 · Apple DepthPro2-B MPS Zoomed Element Guides ($0)`,
      );
    }

    const atlasSz = gen === totalRounds ? '4096' : '2048';
    const bakeOut = runSync(
      'python3',
      [
        path.join(COEVO, 'bake_v2_mrf_poisson.py'),
        '--glb', gExp.glbPath,
        '--views-dir', gViews,
        '--details', gExp.detPath,
        '--out-dir', gProj,
        '--atlas', atlasSz,
      ],
      `Gen ${gen}/10 · Potemkin Baker v2 (${atlasSz}px MRF + Screened-Poisson + Delighting)`,
    );
    const bakeJson = JSON.parse(bakeOut.trim().split('\n').pop());
    const propJson = JSON.parse(fs.readFileSync(path.join(gProps, 'proposals.json'), 'utf8'));

    updateState((st) => {
      const g = st.generations[gen];
      g.proposalsSummary = {
        meanResidualDeg: propJson.meanResidualDeg,
        highResidualPct: propJson.highResidualPct,
        overhangPct: propJson.overhangPct,
        tier1Count: propJson.tier1Count,
        tier2Count: propJson.tier2Count,
        proposalsSheet: `${WEB_PREFIX}/gen${gen}/proposals/proposals_sheet.png`,
        residualSheet: `${WEB_PREFIX}/gen${gen}/proposals/residual_sheet.png`,
        elementGuidesSheet: fs.existsSync(path.join(gProps, 'element_guides_sheet.png'))
          ? `${WEB_PREFIX}/gen${gen}/proposals/element_guides_sheet.png`
          : null,
        visualHullSheet: `${WEB_PREFIX}/gen${gen}/proposals/visual_hull_sheet.png`,
      };
      g.proposals = propJson.proposals.map((p) => ({
        ...p,
        cropUrl: `${WEB_PREFIX}/gen${gen}/proposals/${p.crop}`,
        guideStripUrl: p.guideStrip ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideStrip}` : null,
        guideDepthUrl: p.guideDepth ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideDepth}` : null,
        guideNormalUrl: p.guideNormal ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideNormal}` : null,
        guideRgbUrl: p.guideRgb ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideRgb}` : null,
      }));
      g.views = propJson.views.map((vm) => ({
        id: vm.id,
        label: vm.label,
        meanResidualDeg: vm.meanResidualDeg,
        highResidualPct: vm.highResidualPct,
        overhangPct: vm.overhangPct,
        clay: `${WEB_PREFIX}/gen${gen}/views/${vm.id}_clay.png`,
        painted: `${WEB_PREFIX}/gen${gen}/views/${vm.id}_klein.png`,
        mogeNormal: `${WEB_PREFIX}/gen${gen}/views/${vm.id}_moge_normal.png`,
        mogeDepth: `${WEB_PREFIX}/gen${gen}/views/${vm.id}_moge_depth.png`,
        residualHeat: `${WEB_PREFIX}/gen${gen}/views/${vm.id}_residual_heat.png`,
      }));
      g.projected = {
        ...bakeJson,
        glbUrl: `${WEB_PREFIX}/gen${gen}/projected/projected.glb`,
        albedoUrl: `${WEB_PREFIX}/gen${gen}/projected/albedo.png`,
        normalUrl: `${WEB_PREFIX}/gen${gen}/projected/normal.png`,
      };
      g.status = 'complete';
      if (gen === totalRounds) {
        st.status = 'complete';
        st.activeStage = `10-Round Hy4-Flash Free Marathon Complete! (${gExp.geometry.triangles.toLocaleString()} tris · ${gExp.geometry.details0x8007} dets · MuJoCo ${gExp.physics.physicsScore}/100)`;
      } else {
        st.activeStage = `Gen ${gen}/10 Complete — Launching Hy4-Flash-Free for Round ${gen + 1}/10`;
      }
    });
  }

  console.log(JSON.stringify({
    gen,
    geometry: {
      passed: gExp.geometry.passed,
      triangles: gExp.geometry.triangles,
      details0x8007: gExp.geometry.details0x8007,
      sdsCages: gExp.geometry.sdsCages,
      quadRatio: gExp.geometry.quadRatio,
    },
    physics: {
      passed: gExp.physics.passed,
      score: gExp.physics.physicsScore,
      clips: gExp.physics.crossMaterialClips,
      buried: gExp.physics.buriedOrDuplicate,
      sf: gExp.physics.overturningSafetyFactor,
      spin: gExp.physics.spinTest || null,
    },
  }));
}

main();

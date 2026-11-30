#!/usr/bin/env node
/**
 * 6-Round Gemini 4 Neon Low (`openrouter/google/gemini-4-neon#low`) Co-Evolution v2 Runner
 * Scene #6: Historic 19th-Century Octagonal Stone & Shingled Smock Windmill (`smock-windmill`)
 *
 * Usage:
 *   node coevolution/windmill_round.mjs --gen 0
 *   node coevolution/windmill_round.mjs --gen K [--summary "..."]
 */
import { execFileSync, spawnSync } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMujocoAudit, resolvePgmBin } from './paths.mjs';

const WEB_PREFIX = '/coevolution-windmill-neon';
const PUB = path.join(ROOT, 'public/coevolution-windmill-neon');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const BELL_TEST = path.join(COEVO, 'mujoco_bell_test.py');
const DOC_PATH = path.join(COEVO, 'workspace_windmill/recipes/site/coevolution/smock-windmill.json');

const ROUND_LABELS = [
  'Gen 0 · Hollow Octagonal Stone Base & Tapered Smock Seed',
  'Gen 1 · Cantilevered Reefing Gallery, 16 Struts, Quoins & Access Stairs',
  'Gen 2 · Articulated 4-Blade Lattice Windmill Sails (MuJoCo Free-Spin)',
  'Gen 3 · Chaikin SDS Boat-Shaped Cap, Copper Crest & Rear 8-Blade Fantail',
  'Gen 4 · Divided-Light Mullions, Shutters, Portal Voussoirs & "MOULIN DU VENT 1876"',
  'Gen 5 · SDS Portal Lanterns, Wall Anchors, Spare Millstones & Hoist Davit',
  'Gen 6 · 3,000+ 0x8007 Shingles/Stone Relief, Interior Mahlgang & 4096px Master Bake',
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

  const emeshPath = path.join(COEVO, `workspace_windmill/gen${genIdx}.emesh`);
  const glbPath = path.join(gPub, 'model.glb');
  const detPath = path.join(gPub, 'details_0x8007.json');
  const isoPng = path.join(gPub, 'pgm_beauty_iso.png');
  const frontPng = path.join(gPub, 'pgm_beauty_front.png');

  execFileSync(PGM_BIN, ['export', DOC_PATH, '--emesh', emeshPath], { cwd: ROOT });
  const glbRec = JSON.parse(
    execFileSync('python3', [path.join(COEVO, 'emesh_to_glb.py'), '--emesh', emeshPath, '--glb', glbPath, '--details', detPath], {
      encoding: 'utf8',
    }),
  );
  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', isoPng, '--view', 'iso', '--pass', 'beauty', '--size', '768x768']);
  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', frontPng, '--yaw', '0', '--pitch', '10', '--pass', 'beauty', '--size', '768x768']);

  // MuJoCo 4.0 + CoACD static physics + X-ray + MJCF
  const mjJsonPath = path.join(gPub, 'mujoco_audit.json');
  const xrayPng = path.join(gPub, 'mujoco_xray.png');
  const mjcfXml = path.join(gPub, 'model.mjcf.xml');
  const mjOut = execFileSync(
    'uv',
    ['run', '--with', 'mujoco', '--with', 'numpy', '--with', 'coacd', '--with', 'pillow', 'python3', MJ_AUDIT, DOC_PATH, '--fast', '--render-collisions', xrayPng, '--export-mjcf', mjcfXml],
    { encoding: 'utf8', cwd: ROOT },
  );
  fs.writeFileSync(mjJsonPath, mjOut);
  const mj = JSON.parse(mjOut);

  // Articulated MuJoCo 4.0 + CoACD Windmill Sail Rotor Free-Spin Test (Gen >= 2)
  let spinTest = null;
  if (genIdx >= 2) {
    try {
      const spOut = execFileSync(
        'uv',
        ['run', '--with', 'mujoco', '--with', 'numpy', '--with', 'coacd', '--with', 'pillow', 'python3', BELL_TEST, DOC_PATH],
        { encoding: 'utf8' },
      ).trim();
      const parsed = JSON.parse(spOut);
      if (parsed && !parsed.skipped) spinTest = parsed;
    } catch (err) {
      console.warn(`  [spin-test warn] ${err.message}`);
    }
  }

  return {
    glbPath,
    detPath,
    geometry: {
      passed: Boolean(chk.passed && aud.passed && swp.passed),
      triangles: glbRec.triangles,
      details0x8007: glbRec.details_0x8007 ?? glbRec.details ?? 0,
      sdsCages: chk.sds?.sdsCages || 0,
      quadRatio: Number((chk.sds?.quadRatio || 0).toFixed(3)),
      openPrototypes: chk.openPrototypes,
      selfIntersecting: chk.selfIntersectingPrototypes,
      danglingCount: aud.danglingCount,
      components: aud.components,
      pgmIsoImg: `${WEB_PREFIX}/gen${genIdx}/pgm_beauty_iso.png`,
      pgmFrontImg: `${WEB_PREFIX}/gen${genIdx}/pgm_beauty_front.png`,
      modelGlb: `${WEB_PREFIX}/gen${genIdx}/model.glb`,
      detailsUrl: `${WEB_PREFIX}/gen${genIdx}/details_0x8007.json`,
    },
    physics: {
      passed: Boolean(mj.passed),
      physicsScore: mj.physicsScore,
      totalMassKg: mj.totalMassKg,
      solidParts: mj.solidParts,
      buriedOrDuplicate: mj.buriedOrDuplicate,
      crossMaterialClips: mj.crossMaterialClips,
      sameMaterialClips: mj.sameMaterialClips,
      stableUnderGravity: mj.stableUnderGravity,
      settleMM: mj.settleMM,
      comMarginM: mj.comMarginM,
      overturningSafetyFactor: mj.overturningSafetyFactor,
      concaveClearPairs: mj.concaveClearPairs,
      spinTest,
      topIntersections: (mj.intersections || []).slice(0, 6),
      xrayUrl: fs.existsSync(xrayPng) ? `${WEB_PREFIX}/gen${genIdx}/mujoco_xray.png` : undefined,
      mjcfUrl: fs.existsSync(mjcfXml) ? `${WEB_PREFIX}/gen${genIdx}/model.mjcf.xml` : undefined,
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const gen = Number(args.gen ?? 0);
  const summary = typeof args.summary === 'string' ? args.summary : '';
  const skipPaint = Boolean(args['skip-paint']);
  const totalRounds = 6;

  fs.mkdirSync(PUB, { recursive: true });
  if (gen === 0 && !fs.existsSync(STATE_PATH)) {
    const initState = {
      title: 'Co-Evolution v2 · Octagonal Smock Windmill (Gemini 4 Neon Low)',
      subject: 'Historic 19th-Century Octagonal Stone & Shingled Smock Windmill (6-Round Gemini 4 Neon Low + Seedream 5.5 + Apple DepthPro2-S + MuJoCo 4.0)',
      status: 'running',
      activeGen: 0,
      activeStage: 'Gen 0: Compiling hollow true-boolean Octagonal Smock Windmill + 2×2 Seedream 5.5 Grid + Apple DepthPro2-S + Visual Hull',
      paintModel: 'openrouter · Seedream 5.5 (2×2 Synchronized MV Grid)',
      normalModel: 'apple-silicon-mps · Apple DepthPro2-S ($0)',
      sculptModel: 'openrouter/google/gemini-4-neon#low + MuJoCo 4.0 CoACD',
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
      st.activeStage = `Gen ${gen}/${totalRounds}: Verifying Gemini 4 Neon Low build (pgm + MuJoCo 4.0 + Sail Rotor Spin-Test)`;
    });
  }

  const buildPy = path.join(COEVO, `gen${gen}_windmill.py`);
  const gPub = path.join(PUB, `gen${gen}`);
  const gViews = path.join(gPub, 'views');
  const gProps = path.join(gPub, 'proposals');
  const gProj = path.join(gPub, 'projected');
  fs.mkdirSync(gPub, { recursive: true });
  fs.copyFileSync(buildPy, path.join(gPub, 'build.py'));

  if (gen > 0) {
    const prevPy = path.join(COEVO, `gen${gen - 1}_windmill.py`);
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
        st.generations[gen].agentModel = 'openrouter/google/gemini-4-neon#low';
      });
    }
  }

  const gExp = exportAndVerify(buildPy, gen);
  // Universal harness fix #3: auto-export exact 3D structural anchors, opening bboxes & forbidden kinematic zones!
  try {
    runSync('python3', [path.join(COEVO, 'export_anchors.py'), '--doc', DOC_PATH, '--out', path.join(gPub, 'anchors.json')], `Gen ${gen}/${totalRounds} · Export Exact 3D Anchors`);
  } catch (e) {
    console.warn(`  [anchors warn] ${e.message}`);
  }
  updateState((st) => {
    st.generations[gen].geometry = gExp.geometry;
    st.generations[gen].physics = gExp.physics;
    st.activeStage = `Gen ${gen}/${totalRounds}: 2×2 Synchronized Seedream 5.5 Grid + Apple DepthPro2-S MPS`;
  });

  if (!skipPaint) {
    runSync(
      'node',
      [
        path.join(COEVO, 'mv_grid_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--rig', 'windmill',
        '--mode', gen === 0 ? 'discover' : 'faithful',
        '--web-prefix', WEB_PREFIX,
        '--gen', String(gen),
      ],
      `Gen ${gen}/${totalRounds} · 2×2 Synchronized Seedream 5.5 Grid + Apple DepthPro2-S MPS`,
    );

    runSync(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViews, '--out-dir', gProps, '--max-proposals', '8'],
      `Gen ${gen}/${totalRounds} · Extract 3D Design Proposals`,
    );

    runSync(
      'python3',
      [path.join(COEVO, 'visual_hull_3d.py'), '--views-dir', gViews, '--out-dir', gProps, '--grid', '88'],
      `Gen ${gen}/${totalRounds} · 3D Visual-Hull Overhang Carving`,
    );

    if (gen < totalRounds) {
      runSync(
        'uv',
        ['run', '--with', 'git+https://github.com/apple-aiml-research/ml-depth-pro-2', 'python3', path.join(COEVO, 'local_depthpro2.py'), '--mode', 'guides', '--views-dir', gViews, '--proposals-dir', gProps, '--max-guides', '4'],
        `Gen ${gen}/${totalRounds} · Apple DepthPro2-S MPS Zoomed Element Guides ($0)`,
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
      `Gen ${gen}/${totalRounds} · Potemkin Baker v2 (${atlasSz}px MRF + Screened-Poisson + Delighting)`,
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
        st.activeStage = `6-Round Gemini 4 Neon Low Marathon Complete! (${gExp.geometry.triangles.toLocaleString()} tris · ${gExp.geometry.details0x8007} dets · MuJoCo ${gExp.physics.physicsScore}/100)`;
      } else {
        st.activeStage = `Gen ${gen}/${totalRounds} Complete — Launching Gemini 4 Neon Low for Round ${gen + 1}/${totalRounds}`;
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
      clips: gExp.physics.crossMaterialClips + gExp.physics.sameMaterialClips,
      buried: gExp.physics.buriedOrDuplicate,
      sf: gExp.physics.overturningSafetyFactor,
      spin: gExp.physics.spinTest,
    },
  }));
}

main().catch((e) => {
  console.error(e);
  process.exit(1);
});

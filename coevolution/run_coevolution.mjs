#!/usr/bin/env node
/**
 * Bidirectional "Paint-to-Geometry" Co-Evolution Orchestrator (David Pye + Semper)
 *
 * Runs Gen 0 (Bare Parametric Blockout) -> Gen 1 (Macro Structure + Semperian Canopy + 0x8007 Relief)
 * -> Gen 2 (Refined Sculptural Detail + Hardware + Final Re-Projection),
 * streaming EVERY artifact, image, metric, 3D proposal, and agent turn live to
 * `public/coevolution/state.json` so the Web Observatory displays live progress.
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolvePgmBin } from './paths.mjs';

const PUB = path.join(ROOT, 'public/coevolution');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const DOC_PATH = path.join(COEVO, 'workspace/recipes/site/coevolution/customs-pavilion.json');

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

function runCmd(cmd, args, label) {
  console.log(`\n▶ ${label}`);
  return new Promise((resolve, reject) => {
    const child = spawn(cmd, args, { cwd: ROOT, stdio: ['ignore', 'pipe', 'pipe'] });
    let stdout = '';
    let stderr = '';
    child.stdout.on('data', (d) => {
      const s = d.toString();
      stdout += s;
      process.stdout.write(s);
    });
    child.stderr.on('data', (d) => {
      const s = d.toString();
      stderr += s;
      process.stderr.write(s);
    });
    child.on('close', (code) => {
      if (code !== 0) reject(new Error(`${label} failed (exit ${code}): ${stderr.slice(-600)}`));
      else resolve(stdout);
    });
  });
}

function readState() {
  return JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
}

function writeState(st) {
  st.updatedAt = new Date().toISOString();
  fs.writeFileSync(STATE_PATH, JSON.stringify(st, null, 2));
}

function updateState(fn) {
  const st = readState();
  fn(st);
  writeState(st);
}

function exportAndVerify(buildPy, genIdx) {
  const gPub = path.join(PUB, `gen${genIdx}`);
  fs.mkdirSync(gPub, { recursive: true });
  execFileSync('python3', [buildPy], { cwd: ROOT });

  const chk = JSON.parse(execFileSync(PGM_BIN, ['check', DOC_PATH, '--intersections'], { encoding: 'utf8' }));
  const aud = JSON.parse(execFileSync(PGM_BIN, ['audit', DOC_PATH, '--dangling'], { encoding: 'utf8' }));
  const swp = JSON.parse(execFileSync(PGM_BIN, ['sweep', DOC_PATH], { encoding: 'utf8' }));

  const emeshPath = path.join(COEVO, `workspace/gen${genIdx}.emesh`);
  const glbPath = path.join(gPub, 'model.glb');
  const detPath = path.join(gPub, 'details_0x8007.json');
  execFileSync(PGM_BIN, ['export', DOC_PATH, '--emesh', emeshPath], { encoding: 'utf8' });
  const glbRec = JSON.parse(
    execFileSync('python3', [path.join(COEVO, 'emesh_to_glb.py'), '--emesh', emeshPath, '--glb', glbPath, '--details', detPath], {
      encoding: 'utf8',
    }),
  );

  // Also capture a crisp pgm beauty iso render (which shades 0x8007 SDF details natively!)
  const pgmRenderPath = path.join(gPub, 'pgm_beauty_iso.png');
  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', pgmRenderPath, '--view', 'iso', '--pass', 'beauty', '--size', '768x768']);
  const pgmFrontPath = path.join(gPub, 'pgm_beauty_front.png');
  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', pgmFrontPath, '--yaw', '0', '--pitch', '10', '--pass', 'beauty', '--size', '768x768']);

  return {
    glbPath,
    detPath,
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
      pgmIsoImg: `/coevolution/gen${genIdx}/pgm_beauty_iso.png`,
      pgmFrontImg: `/coevolution/gen${genIdx}/pgm_beauty_front.png`,
      modelGlb: `/coevolution/gen${genIdx}/model.glb`,
      detailsUrl: `/coevolution/gen${genIdx}/details_0x8007.json`,
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const modelKey = args.model || 'terra'; // 'terra' (openai/gpt-6.1-terra medium) or 'carbon' (google/gemini-4-carbon medium)
  const totalGens = Number(args.gens ?? 2); // 0 -> 1 -> 2
  const reuseGen0Paint = Boolean(args['reuse-gen0']);

  fs.mkdirSync(PUB, { recursive: true });
  const initState = {
    title: 'Bidirectional Paint-to-Geometry Co-Evolution (Certainty ↔ Risk)',
    subject: 'Canal-Side Customs Pavilion (customs-pavilion)',
    status: 'running',
    activeGen: 0,
    activeStage: 'Gen 0: Compiling minimalist parametric blockout (Workmanship of Certainty)',
    paintModel: 'fal · blackforestlabs/flux-3/klein/edit-image',
    normalModel: 'fal · microsoft/moge-2 (vitl-normal)',
    sculptModel: modelKey === 'carbon' ? 'openrouter · google/gemini-4-carbon (medium)' : 'openrouter · openai/gpt-6.1-terra (medium)',
    startedAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    costUsd: { fal: 0, openrouter: 0 },
    generations: Array.from({ length: totalGens + 1 }, (_, i) => ({
      gen: i,
      label:
        i === 0
          ? 'Gen 0 · Minimalist Blockout'
          : i === 1
            ? 'Gen 1 · Macro Sculpt & Semperian Canopy'
            : `Gen ${i} · Refined Relief, SDS & Hardware`,
      status: i === 0 ? 'running' : 'pending',
      geometry: null,
      views: [],
      proposalsSummary: null,
      proposals: [],
      residualVsGen0Paint: null,
      projected: null,
      agentTurns: [],
      agentSummary: '',
    })),
  };
  writeState(initState);

  // =========================================================================
  // GENERATION 0: Minimalist Blockout -> FLUX 3 Klein Risk Paint -> MoGe-2 -> 3D Proposals
  // =========================================================================
  const gen0Build = path.join(COEVO, 'gen0_pavilion.py');
  const gen0Pub = path.join(PUB, 'gen0');
  const gen0Views = path.join(gen0Pub, 'views');
  const gen0Props = path.join(gen0Pub, 'proposals');
  const gen0Proj = path.join(gen0Pub, 'projected');
  fs.mkdirSync(gen0Pub, { recursive: true });
  fs.copyFileSync(gen0Build, path.join(gen0Pub, 'build.py'));

  const g0Exp = exportAndVerify(gen0Build, 0);
  updateState((st) => {
    st.generations[0].geometry = g0Exp.geometry;
    st.activeStage = 'Gen 0: Capturing calibrated G-buffers & painting Risk views with FLUX 3 Klein';
  });

  if (reuseGen0Paint && fs.existsSync(path.join(gen0Views, 'views.json'))) {
    console.log('\n▶ Reusing cached Gen 0 FLUX 3 Klein + MoGe-2 views ($0 extra fal cost!)');
    updateState((st) => {
      st.costUsd.fal = 0.114;
    });
  } else {
    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', g0Exp.glbPath,
        '--out-dir', gen0Views,
        '--mode', 'discover',
        '--gen', '0',
        '--state', STATE_PATH,
      ],
      'Gen 0 · Capture G-buffers + Paint FLUX 3 Klein + Predict MoGe-2 Normals',
    );
  }

  updateState((st) => {
    st.activeStage = 'Gen 0: Flipping MoGe-2 normal residuals & overhangs into 3D Design Proposals';
  });
  if (reuseGen0Paint && fs.existsSync(path.join(gen0Props, 'element_guides_sheet.png')) && fs.existsSync(path.join(gen0Props, 'proposals.json'))) {
    console.log('\n▶ Reusing cached Gen 0 Proposals + Zoomed Element Depth/Normal Guides ($0 extra fal cost!)');
    updateState((st) => {
      st.costUsd.fal = +(st.costUsd.fal + 0.05).toFixed(4);
    });
  } else {
    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gen0Views, '--out-dir', gen0Props, '--max-proposals', '8'],
      'Gen 0 · Discover 3D Design Proposals (Tier 1 0x8007 vs Tier 2 3D/SDS/Semperian)',
    );

    // Run Zoomed Element Depth + Normal Sculpting Guides on the top picked elements!
    await runCmd(
      'node',
      [
        path.join(COEVO, 'element_guides.mjs'),
        '--views-dir', gen0Views,
        '--proposals-dir', gen0Props,
        '--gen', '0',
        '--max-guides', '5',
        '--state', STATE_PATH,
      ],
      'Gen 0 · Generate Zoomed Element Depth + Normal Sculpting Guides (MoGe-2)',
    );
  }

  const g0PropJson = JSON.parse(fs.readFileSync(path.join(gen0Props, 'proposals.json'), 'utf8'));
  updateState((st) => {
    const g = st.generations[0];
    g.proposalsSummary = {
      meanResidualDeg: g0PropJson.meanResidualDeg,
      highResidualPct: g0PropJson.highResidualPct,
      overhangPct: g0PropJson.overhangPct,
      tier1Count: g0PropJson.tier1Count,
      tier2Count: g0PropJson.tier2Count,
      proposalsSheet: '/coevolution/gen0/proposals/proposals_sheet.png',
      residualSheet: '/coevolution/gen0/proposals/residual_sheet.png',
      elementGuidesSheet: '/coevolution/gen0/proposals/element_guides_sheet.png',
    };
    g.proposals = g0PropJson.proposals.map((p) => ({
      ...p,
      cropUrl: `/coevolution/gen0/proposals/${p.crop}`,
      guideStripUrl: p.guideStrip ? `/coevolution/gen0/proposals/${p.guideStrip}` : null,
      guideDepthUrl: p.guideDepth ? `/coevolution/gen0/proposals/${p.guideDepth}` : null,
      guideNormalUrl: p.guideNormal ? `/coevolution/gen0/proposals/${p.guideNormal}` : null,
      guideRgbUrl: p.guideRgb ? `/coevolution/gen0/proposals/${p.guideRgb}` : null,
    }));
    g.views = g0PropJson.views.map((vm) => ({
      id: vm.id,
      label: vm.label,
      meanResidualDeg: vm.meanResidualDeg,
      highResidualPct: vm.highResidualPct,
      overhangPct: vm.overhangPct,
      clay: `/coevolution/gen0/views/${vm.id}_clay.png`,
      painted: `/coevolution/gen0/views/${vm.id}_klein.png`,
      mogeNormal: `/coevolution/gen0/views/${vm.id}_moge_normal.png`,
      mogeDepth: `/coevolution/gen0/views/${vm.id}_moge_depth.png`,
      residualHeat: `/coevolution/gen0/views/${vm.id}_residual_heat.png`,
    }));
    st.activeStage = 'Gen 0: Baking multi-view FLUX 3 Klein projected atlas';
  });

  const g0BakeOut = await runCmd(
    'python3',
    [
      path.join(COEVO, 'bake_generation.py'),
      '--glb', g0Exp.glbPath,
      '--views-dir', gen0Views,
      '--details', g0Exp.detPath,
      '--out-dir', gen0Proj,
      '--atlas', '2048',
    ],
    'Gen 0 · Bake Projected PBR Atlas',
  );
  const g0Bake = JSON.parse(g0BakeOut.trim().splitlines ? g0BakeOut : g0BakeOut.trim().split('\n').pop());
  updateState((st) => {
    st.generations[0].projected = {
      ...g0Bake,
      glbUrl: '/coevolution/gen0/projected/projected.glb',
      albedoUrl: '/coevolution/gen0/projected/albedo.png',
      normalUrl: '/coevolution/gen0/projected/normal.png',
    };
    st.generations[0].status = 'complete';
  });

  // =========================================================================
  // CO-EVOLUTION GENERATIONS 1 .. totalGens
  // =========================================================================
  let prevBuild = gen0Build;
  let prevPropsDir = gen0Props;

  for (let gen = 1; gen <= totalGens; gen++) {
    const gPub = path.join(PUB, `gen${gen}`);
    const gViews = path.join(gPub, 'views');
    const gViewsVs0 = path.join(gPub, 'views_vs_gen0');
    const gProps = path.join(gPub, 'proposals');
    const gPropsVs0 = path.join(gPub, 'proposals_vs_gen0');
    const gProj = path.join(gPub, 'projected');
    const gWork = path.join(COEVO, `workspace/gen${gen}_agent`);
    const outBuild = path.join(COEVO, `gen${gen}_pavilion.py`);
    fs.mkdirSync(gPub, { recursive: true });

    updateState((st) => {
      st.activeGen = gen;
      st.generations[gen].status = 'running';
      st.activeStage = `Gen ${gen}: Launching Modeling Agent (${modelKey}) to synthesize 3D proposals`;
    });

    const focusNote =
      gen === 1
        ? 'Focus on BIG, unmistakable architectural & sculptural upgrades directly answering the discovered 3D proposals: (1) dressed alternating corner quoins (`g.corner_quoins`), (2) stepped window surrounds with sills & mullions (`g.window_surround` + `g.sash_window`), (3) projecting Semperian cantilevered entrance awning/canopy with wrought-iron scroll brackets over the front door, (4) projecting dentilled cornice brackets under the parapet, (5) copper-and-slate louvred roof ventilator lantern (`g.louvred_lantern`) rising from the roof deck, (6) Chaikin SDS (`limit=1`) globe lantern sconces flanking the front doorway, (7) panelled front timber door, AND (8) `0x8007` SDF surface details (`G.courses` ashlar masonry joints on walls + riveted bronze `OCTROI` nameplate plaque above the entrance).'
        : 'This is Generation 2 (fine craft & residual closure pass). Inspect the remaining MoGe-2 normal residuals & visual crops from Gen 1: tighten silhouette fidelity, add sculpted Chaikin SDS (`limit=1`) architectural accents (e.g. arched keystone/medallion, turned finial on the roof lantern, richer ironwork scrollwork/brackets, door hardware/knockers, stepped plinth moulding), enrich `0x8007` SDF surface details (fine rivet rows on iron/bronze plates, window/plinth grooves, rear/side masonry courses), and ensure zero self-intersections and 100% sweep/audit cleanliness.';

    await runCmd(
      'python3',
      [
        path.join(COEVO, 'agent_sculptor.py'),
        '--seed-build', prevBuild,
        '--out-build', outBuild,
        '--proposals-dir', prevPropsDir,
        '--work-dir', gWork,
        '--public-dir', gPub,
        '--state', STATE_PATH,
        '--gen', String(gen),
        '--model', modelKey,
        '--max-turns', gen === 1 ? '28' : '22',
        '--focus-note', focusNote,
      ],
      `Gen ${gen} · Agent Sculptor (${modelKey})`,
    );
    const agentRes = JSON.parse(fs.readFileSync(path.join(gWork, 'agent_result.json'), 'utf8'));
    if (!agentRes.ok) {
      throw new Error(`Gen ${gen} Agent Sculptor did not produce a valid upgraded build (turns=${agentRes.turns})`);
    }

    const gExp = exportAndVerify(outBuild, gen);
    updateState((st) => {
      st.generations[gen].geometry = gExp.geometry;
      st.activeStage = `Gen ${gen}: Measuring MoGe-2 normal residual drop against Gen 0 target`;
    });

    // 1. Direct apples-to-apples residual check: Gen N geometry against Gen 0's EXACT FLUX 3 Klein + MoGe-2 targets!
    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViewsVs0,
        '--reuse-paint', gen0Views,
        '--gen', String(gen),
      ],
      `Gen ${gen} · Re-capture G-buffers & compare against Gen 0 Risk Target`,
    );
    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViewsVs0, '--out-dir', gPropsVs0, '--max-proposals', '6'],
      `Gen ${gen} · Measure Apples-to-Apples Normal Residual Convergence`,
    );
    const vs0Json = JSON.parse(fs.readFileSync(path.join(gPropsVs0, 'proposals.json'), 'utf8'));
    updateState((st) => {
      st.generations[gen].residualVsGen0Paint = {
        meanResidualDeg: vs0Json.meanResidualDeg,
        highResidualPct: vs0Json.highResidualPct,
        overhangPct: vs0Json.overhangPct,
        deltaDegFromGen0: +(vs0Json.meanResidualDeg - g0PropJson.meanResidualDeg).toFixed(2),
        residualSheet: `/coevolution/gen${gen}/proposals_vs_gen0/residual_sheet.png`,
      };
      st.activeStage = `Gen ${gen}: Painting fresh faithful FLUX 3 Klein pass onto upgraded Gen ${gen} geometry`;
    });

    // 2. Fresh FLUX 3 Klein faithful re-projection + MoGe-2 analysis on the upgraded Gen N geometry!
    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--mode', 'faithful',
        '--gen', String(gen),
        '--state', STATE_PATH,
      ],
      `Gen ${gen} · Paint Faithful FLUX 3 Klein Pass + MoGe-2 Verification`,
    );

    updateState((st) => {
      st.activeStage = `Gen ${gen}: Extracting residual proposals & baking 2048px PBR + 0x8007 atlas`;
    });
    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViews, '--out-dir', gProps, '--max-proposals', '6'],
      `Gen ${gen} · Analyze Fresh MoGe-2 Residuals`,
    );
    if (gen < totalGens) {
      await runCmd(
        'node',
        [
          path.join(COEVO, 'element_guides.mjs'),
          '--views-dir', gViews,
          '--proposals-dir', gProps,
          '--gen', String(gen),
          '--max-guides', '4',
          '--state', STATE_PATH,
        ],
        `Gen ${gen} · Generate Zoomed Element Depth + Normal Sculpting Guides`,
      );
    }
    const gPropJson = JSON.parse(fs.readFileSync(path.join(gProps, 'proposals.json'), 'utf8'));

    const gBakeOut = await runCmd(
      'python3',
      [
        path.join(COEVO, 'bake_generation.py'),
        '--glb', gExp.glbPath,
        '--views-dir', gViews,
        '--details', gExp.detPath,
        '--out-dir', gProj,
        '--atlas', '2048',
      ],
      `Gen ${gen} · Bake Projected PBR + 0x8007 Fused Atlas`,
    );
    const gBake = JSON.parse(gBakeOut.trim().split('\n').pop());

    updateState((st) => {
      const g = st.generations[gen];
      g.proposalsSummary = {
        meanResidualDeg: gPropJson.meanResidualDeg,
        highResidualPct: gPropJson.highResidualPct,
        overhangPct: gPropJson.overhangPct,
        tier1Count: gPropJson.tier1Count,
        tier2Count: gPropJson.tier2Count,
        proposalsSheet: `/coevolution/gen${gen}/proposals/proposals_sheet.png`,
        residualSheet: `/coevolution/gen${gen}/proposals/residual_sheet.png`,
        elementGuidesSheet: fs.existsSync(path.join(gProps, 'element_guides_sheet.png'))
          ? `/coevolution/gen${gen}/proposals/element_guides_sheet.png`
          : null,
      };
      g.proposals = gPropJson.proposals.map((p) => ({
        ...p,
        cropUrl: `/coevolution/gen${gen}/proposals/${p.crop}`,
        guideStripUrl: p.guideStrip ? `/coevolution/gen${gen}/proposals/${p.guideStrip}` : null,
        guideDepthUrl: p.guideDepth ? `/coevolution/gen${gen}/proposals/${p.guideDepth}` : null,
        guideNormalUrl: p.guideNormal ? `/coevolution/gen${gen}/proposals/${p.guideNormal}` : null,
        guideRgbUrl: p.guideRgb ? `/coevolution/gen${gen}/proposals/${p.guideRgb}` : null,
      }));
      g.views = gPropJson.views.map((vm) => ({
        id: vm.id,
        label: vm.label,
        meanResidualDeg: vm.meanResidualDeg,
        highResidualPct: vm.highResidualPct,
        overhangPct: vm.overhangPct,
        clay: `/coevolution/gen${gen}/views/${vm.id}_clay.png`,
        painted: `/coevolution/gen${gen}/views/${vm.id}_klein.png`,
        mogeNormal: `/coevolution/gen${gen}/views/${vm.id}_moge_normal.png`,
        mogeDepth: `/coevolution/gen${gen}/views/${vm.id}_moge_depth.png`,
        residualHeat: `/coevolution/gen${gen}/views/${vm.id}_residual_heat.png`,
      }));
      g.projected = {
        ...gBake,
        glbUrl: `/coevolution/gen${gen}/projected/projected.glb`,
        albedoUrl: `/coevolution/gen${gen}/projected/albedo.png`,
        normalUrl: `/coevolution/gen${gen}/projected/normal.png`,
      };
      g.status = 'complete';
    });

    prevBuild = outBuild;
    prevPropsDir = gProps;
  }

  updateState((st) => {
    st.status = 'complete';
    st.activeStage = 'Co-Evolution Complete — Explore Gen 0 ↔ Gen 1 ↔ Gen 2 in 3D!';
  });
  console.log('\n✅ Bidirectional Co-Evolution complete! Open http://127.0.0.1:5188/coevolution.html');
}

main().catch((err) => {
  console.error('\n❌ Co-Evolution error:', err);
  try {
    updateState((st) => {
      st.status = 'error';
      st.activeStage = `Error: ${err.message}`;
    });
  } catch {}
  process.exit(1);
});

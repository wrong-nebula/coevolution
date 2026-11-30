#!/usr/bin/env node
/**
 * Bidirectional Paint-to-Geometry Co-Evolution v2 (ALL 7 UPGRADES INTEGRATED!)
 *
 *   #1  2x2 Synchronized Multi-View Turnaround Grid (shared attention, 4x cheaper, 0 camera drift)
 *   #2  Potemkin Baker v2 (Visibility-Weighted UVs + Per-Material-Slot Mask + MRF Single-Winner
 *       Cuts + Screened-Poisson Stitch + Intrinsic Delighting + Geometric Cavity AO + 0x8007 Relief)
 *   #3  Semantic Material-Tinted + Wireframe-Crease Conditioning (`semantic-crease` + `geo_slot.bin`)
 *   #4  True 3D Visual-Hull Overhang Carving (`88^3` voxels) + Orthographic 2D Profile Extraction
 *   #5  Live Target-Locked Preview Comparison Strip + `nace-ai/drex-max` Visual Gate inside `preview`
 *   #6  Local Apple Silicon MPS `Depth-Anything-V2-Small-hf` Neural Depth + Analytical 3D Normals ($0)
 *   #7  MuJoCo 4.0 + CoACD Zero-Clip + Articulated Swinging Belfry Bell Hinge Test (`FREE SWING`)
 *
 * Streams live to `http://127.0.0.1:5188/coevolution.html?scene=chapel-v2`.
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import {
  COEVO_DIR as COEVO,
  REPO_ROOT as ROOT,
  resolveMapAnythingPython,
  resolveMujocoAudit,
  resolvePgmBin,
  resolveStylePython,
} from './paths.mjs';

// `COEVO_WEB_PREFIX` lets the v3 entrypoint publish beside (not over) an existing v2 run.
const WEB_PREFIX = process.env.COEVO_WEB_PREFIX || '/coevolution-chapel-v2';
const PUB = path.join(ROOT, 'public', WEB_PREFIX.replace(/^\/+/, ''));
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const BELL_TEST = path.join(COEVO, 'mujoco_bell_test.py');
const MPS_PYTHON = resolveStylePython();
const DOC_REL = 'workspace_chapel/recipes/site/coevolution/grisons-chapel.json';
const DOC_PATH = path.join(COEVO, DOC_REL);

// Optional `--depth-backend depthpro2|depthanything|mapanything`. Omitted => exactly the v2 behaviour.
const DEPTH_BACKEND = (() => {
  const i = process.argv.indexOf('--depth-backend');
  return i > 0 ? process.argv[i + 1] : null;
})();
const DEPTH_ARGS = DEPTH_BACKEND ? ['--depth-backend', DEPTH_BACKEND] : [];
const IS_V3 = DEPTH_BACKEND === 'mapanything';
// v3 runs write their own build scripts, meshes and agent workspaces (v3_gen*), never over the tracked v2_gen* files.
const RUN_TAG = IS_V3 ? process.env.COEVO_RUN_TAG || 'v3' : 'v2';   // COEVO_RUN_TAG keeps parallel v3 runs' build files apart
const PAINT_MODEL = process.env.COEVO_PAINT_MODEL || 'black-forest-labs/flux-3-image-klein';
// Optional per-generation sculptor spend cap (COEVO_SCULPT_MAX_USD); unset => unchanged v2 behaviour.
const SCULPT_CAP_ARGS = process.env.COEVO_SCULPT_MAX_USD ? ['--max-cost-usd', String(process.env.COEVO_SCULPT_MAX_USD)] : [];
const MAPANYTHING_PYTHON = resolveMapAnythingPython();
const GUIDES_PY = IS_V3 ? MAPANYTHING_PYTHON : MPS_PYTHON;
const GUIDES_SCRIPT = IS_V3 ? 'local_mapanything.py' : 'local_neural_depth.py';

/** Generic brief for generations >= 3 (the gen-1/gen-2 briefs request specific features that exist by then). */
function laterFocusNote(gen) {
  return (
    `CO-EVOLUTION GENERATION ${gen} — RESIDUAL CLOSURE AND CRAFT REFINEMENT (GRISONS ALPINE CHAPEL):\n` +
    'Keep ALL 12 true `meshBoolean` arched openings, the hollow nave, `physicsScore == 100` (0 clips) and `spinTest.freeSpin == True` on `chapel-bell`. ' +
    'Do not remove or simplify anything earlier generations built.\n' +
    'Work from the attached proposals, largest first: close the remaining differences between the painted target views and the current geometry. ' +
    'Use a proposal\'s `metricSpecs` numbers only when `above_noise_floor` is true; otherwise they are inside the depth noise band, so size the element from the painted views and existing datums instead.\n' +
    'Prefer refinement over new elements: reveal and sill depths, eave and verge overhangs, ridge and cornice profiles, roof slab courses, door and window surrounds, plinth courses; ' +
    'use 0x8007 surface details for anything shallower than a few centimetres.\n' +
    'Call `physics_check(xray=True, export_mjcf=True)` and verify `passed == True` and `spinTest.freeSpin == True` before calling `finish`.'
  );
}

/** v3: copy MapAnything proposal metrics into the Observatory state (no-op on v2 runs). */
function recordV3ProposalMetrics(genIdx, propsDir) {
  if (!IS_V3) return;
  try {
    const pj = JSON.parse(fs.readFileSync(path.join(propsDir, 'proposals.json'), 'utf8'));
    updateState((st) => {
      st.pipelineVersion = 'coevolution-v3-mapanything';
      const g = st.generations[genIdx];
      if (!g) return;
      g.suppressedHallucinationPct = pj.suppressedHallucinationPct ?? null;
      g.metricProposals = (pj.proposals || []).map((p) => ({ id: p.id, tier: p.tier, zone: p.zone, metricSpecs: p.metricSpecs || null }));
      g.metricGuideSheet = pj.sheets?.elementGuides ? `${WEB_PREFIX}/gen${genIdx}/proposals/${pj.sheets.elementGuides}` : null;
    });
  } catch {}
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

  const emeshPath = path.join(COEVO, `workspace_chapel/${RUN_TAG}_gen${genIdx}.emesh`);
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

  // Upgrade #7: Full MuJoCo 4.0 + CoACD audit + Articulated Belfry Bell Hinge Swing Test!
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
    const bellOut = execFileSync(
      'uv',
      ['run', '--with', 'mujoco', '--with', 'numpy', '--with', 'coacd', '--with', 'pillow', 'python3', BELL_TEST, DOC_PATH],
      { encoding: 'utf8', cwd: ROOT },
    );
    const bres = JSON.parse(bellOut.trim().split('\n').pop());
    if (bres.part) mj.spinTest = bres;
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

async function main() {
  // COEVO_TOTAL_GENS (default 2) and COEVO_RESUME_FROM_GEN (continue an existing run at that generation).
  const totalGens = Number(process.env.COEVO_TOTAL_GENS || 2);
  const resumeFrom = Number(process.env.COEVO_RESUME_FROM_GEN || 0);
  fs.mkdirSync(PUB, { recursive: true });

  const initState = {
    title: 'Co-Evolution v2 (All 7 Upgrades) · Grisons Swiss Alpine Chapel',
    subject: 'Grisons Alpine Chapel · 2×2 MV-Grid + MPS Depth-Anything-V2 + Visual Hull + MRF/Poisson + MuJoCo Bell Hinge',
    status: 'running',
    activeGen: 0,
    activeStage: `Gen 0: Semantic-Crease 2×2 Synchronized Grid (${PAINT_MODEL}) + Depth + 3D Visual Hull`,
    paintModel: `openrouter · ${PAINT_MODEL} (2×2 shared-attention multi-view grid)`,
    normalModel: 'apple-silicon-mps · Depth-Anything-V2-Small ($0)',
    sculptModel: 'openrouter · Terra (medium) + Target-Locked Preview + drex-max + MuJoCo 4.0 Bell Swing',
    startedAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    costUsd: { fal: 0, openrouter: 0 },
    generations: Array.from({ length: totalGens + 1 }, (_, i) => ({
      gen: i,
      label:
        i === 0
          ? 'Gen 0 · True-Boolean Seed + 2×2 MV-Grid + Visual Hull'
          : i === 1
            ? 'Gen 1 · Visual-Hull Porch, Free-Swinging SDS Bell & Engadin Sgraffito'
            : `Gen ${i} · Fine Alpine Craft, Lantern Sconce & Final MRF/Poisson Bake`,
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
  if (IS_V3) {
    initState.title = 'Co-Evolution v3 (MapAnything multi-view metric) · Grisons Swiss Alpine Chapel';
    initState.subject = 'Grisons Alpine Chapel · 2×2 MV-Grid + MapAnything metric depth/confidence + depth-fused hull + Metric POM bake';
    initState.normalModel = 'MapAnything (facebook/map-anything-apache) · multi-view metric depth ($0)';
    initState.pipelineVersion = 'coevolution-v3-mapanything';
    initState.depthBackend = 'mapanything';
  }
  if (resumeFrom > 0) {
    // Extend the existing run instead of starting over: keep its generations, add the new ones.
    const st = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
    for (let i = st.generations.length; i <= totalGens; i++) st.generations.push(initState.generations[i]);
    st.status = 'running';
    st.updatedAt = new Date().toISOString();
    fs.writeFileSync(STATE_PATH, JSON.stringify(st, null, 2));
  } else {
    fs.writeFileSync(STATE_PATH, JSON.stringify(initState, null, 2));
  }

  // =========================================================================
  // GEN 0: Semantic-Crease 2x2 Synchronized Grid -> MPS Neural Depth -> 3D Visual Hull -> Baker v2
  // =========================================================================
  const gen0Build = path.join(COEVO, 'gen0_grisons_chapel.py');
  const gen0Pub = path.join(PUB, 'gen0');
  const gen0Views = path.join(gen0Pub, 'views');
  const gen0Props = path.join(gen0Pub, 'proposals');
  const gen0Proj = path.join(gen0Pub, 'projected');
  if (resumeFrom <= 0) {
  fs.mkdirSync(gen0Pub, { recursive: true });
  fs.copyFileSync(gen0Build, path.join(gen0Pub, 'build.py'));

  const g0Exp = exportAndVerify(gen0Build, 0);
  updateState((st) => {
    st.generations[0].geometry = g0Exp.geometry;
    st.generations[0].physics = g0Exp.physics;
  });

  await runCmd(
    'node',
    [
      path.join(COEVO, 'mv_grid_paint.mjs'),
      '--glb', g0Exp.glbPath,
      '--out-dir', gen0Views,
      '--rig', 'chapel',
      '--mode', 'discover',
      '--web-prefix', WEB_PREFIX,
      '--gen', '0',
      '--state', STATE_PATH,
      ...DEPTH_ARGS,
    ],
    `Gen 0 · Semantic-Crease 2×2 MV-Grid (${PAINT_MODEL}) + Depth`,
  );

  await runCmd(
    'python3',
    [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gen0Views, '--out-dir', gen0Props, '--max-proposals', '8'],
    'Gen 0 · Extract 3D Design Proposals from MPS Neural Normals',
  );

  await runCmd(
    'python3',
    [path.join(COEVO, 'visual_hull_3d.py'), '--views-dir', gen0Views, '--out-dir', gen0Props, '--grid', '88'],
    'Gen 0 · Upgrade #4: 3D Visual-Hull Overhang Carving (88³ voxels) + Profile Extraction',
  );

  await runCmd(
    GUIDES_PY,
    [path.join(COEVO, GUIDES_SCRIPT), '--mode', 'guides', '--views-dir', gen0Views, '--proposals-dir', gen0Props, '--max-guides', '5'],
    'Gen 0 · Upgrade #6: Apple Silicon MPS Zoomed Element Depth + Normal Sculpting Guides ($0)',
  );

  recordV3ProposalMetrics(0, gen0Props);
  const g0PropJson = JSON.parse(fs.readFileSync(path.join(gen0Props, 'proposals.json'), 'utf8'));
  const g0BakeOut = await runCmd(
    'python3',
    [
      path.join(COEVO, 'bake_v2_mrf_poisson.py'),
      '--glb', g0Exp.glbPath,
      '--views-dir', gen0Views,
      '--details', g0Exp.detPath,
      '--out-dir', gen0Proj,
      '--atlas', '2048',
    ],
    'Gen 0 · Upgrade #2: Potemkin Baker v2 (Visibility UVs + Per-Slot + MRF + Screened-Poisson + Delighting)',
  );
  const g0Bake = JSON.parse(g0BakeOut.trim().split('\n').pop());

  updateState((st) => {
    const g = st.generations[0];
    g.proposalsSummary = {
      meanResidualDeg: g0PropJson.meanResidualDeg,
      highResidualPct: g0PropJson.highResidualPct,
      overhangPct: g0PropJson.overhangPct,
      tier1Count: g0PropJson.tier1Count,
      tier2Count: g0PropJson.tier2Count,
      proposalsSheet: `${WEB_PREFIX}/gen0/proposals/proposals_sheet.png`,
      residualSheet: `${WEB_PREFIX}/gen0/proposals/residual_sheet.png`,
      elementGuidesSheet: `${WEB_PREFIX}/gen0/proposals/element_guides_sheet.png`,
      visualHullSheet: `${WEB_PREFIX}/gen0/proposals/visual_hull_sheet.png`,
    };
    g.proposals = g0PropJson.proposals.map((p) => ({
      ...p,
      cropUrl: `${WEB_PREFIX}/gen0/proposals/${p.crop}`,
      guideStripUrl: p.guideStrip ? `${WEB_PREFIX}/gen0/proposals/${p.guideStrip}` : null,
      guideDepthUrl: p.guideDepth ? `${WEB_PREFIX}/gen0/proposals/${p.guideDepth}` : null,
      guideNormalUrl: p.guideNormal ? `${WEB_PREFIX}/gen0/proposals/${p.guideNormal}` : null,
      guideRgbUrl: p.guideRgb ? `${WEB_PREFIX}/gen0/proposals/${p.guideRgb}` : null,
    }));
    g.views = g0PropJson.views.map((vm) => ({
      id: vm.id,
      label: vm.label,
      meanResidualDeg: vm.meanResidualDeg,
      highResidualPct: vm.highResidualPct,
      overhangPct: vm.overhangPct,
      clay: `${WEB_PREFIX}/gen0/views/${vm.id}_clay.png`,
      painted: `${WEB_PREFIX}/gen0/views/${vm.id}_klein.png`,
      mogeNormal: `${WEB_PREFIX}/gen0/views/${vm.id}_moge_normal.png`,
      mogeDepth: `${WEB_PREFIX}/gen0/views/${vm.id}_moge_depth.png`,
      residualHeat: `${WEB_PREFIX}/gen0/views/${vm.id}_residual_heat.png`,
    }));
    g.projected = {
      ...g0Bake,
      glbUrl: `${WEB_PREFIX}/gen0/projected/projected.glb`,
      albedoUrl: `${WEB_PREFIX}/gen0/projected/albedo.png`,
      normalUrl: `${WEB_PREFIX}/gen0/projected/normal.png`,
    };
    g.status = 'complete';
  });

  }

  // =========================================================================
  // CO-EVOLUTION GENERATIONS 1 .. 2
  // =========================================================================
  let prevBuild = gen0Build;
  let prevPropsDir = gen0Props;
  let prevXray = path.join(gen0Pub, 'mujoco_xray.png');
  let prevPhys = path.join(gen0Pub, 'mujoco_audit.json');
  let prevTargetV0 = path.join(gen0Views, 'v0-se_klein.png');

  if (resumeFrom > 0) {
    const pg = resumeFrom - 1;
    const pPub = path.join(PUB, `gen${pg}`);
    prevBuild = pg === 0 ? gen0Build : path.join(COEVO, `${RUN_TAG}_gen${pg}_grisons_chapel.py`);
    prevPropsDir = path.join(pPub, 'proposals');
    prevXray = path.join(pPub, 'mujoco_xray.png');
    prevPhys = path.join(pPub, 'mujoco_audit.json');
    prevTargetV0 = path.join(pPub, 'views', 'v0-se_klein.png');
    if (!fs.existsSync(prevBuild)) throw new Error(`cannot resume: ${prevBuild} not found`);
    // The earlier run treated generation pg as its last one and skipped its sculpting guides.
    const pj = JSON.parse(fs.readFileSync(path.join(prevPropsDir, 'proposals.json'), 'utf8'));
    if (!pj.sheets?.elementGuides) {
      await runCmd(
        GUIDES_PY,
        [path.join(COEVO, GUIDES_SCRIPT), '--mode', 'guides', '--views-dir', path.join(pPub, 'views'), '--proposals-dir', prevPropsDir, '--max-guides', '4'],
        `Gen ${pg} · Sculpting guides (resume)`,
      );
    }
  }

  for (let gen = resumeFrom > 0 ? resumeFrom : 1; gen <= totalGens; gen++) {
    const gPub = path.join(PUB, `gen${gen}`);
    const gViews = path.join(gPub, 'views');
    const gProps = path.join(gPub, 'proposals');
    const gProj = path.join(gPub, 'projected');
    const gWork = path.join(COEVO, `workspace_chapel/${RUN_TAG}_gen${gen}_agent`);
    const outBuild = path.join(COEVO, `${RUN_TAG}_gen${gen}_grisons_chapel.py`);
    fs.mkdirSync(gPub, { recursive: true });

    updateState((st) => {
      st.activeGen = gen;
      st.generations[gen].status = 'running';
      st.activeStage = `Gen ${gen}: Terra + Visual-Hull + Target-Locked Preview + MuJoCo Bell Swing Test`;
    });

    const focusNote =
      gen === 1
        ? 'CO-EVOLUTION v2 GENERATION 1 — GRISONS ALPINE CHAPEL (ALL 7 UPGRADES ACTIVE!):\n' +
          'CRITICAL: KEEP ALL 12 TRUE `meshBoolean` ARCHED OPENINGS AND REAL HOLLOW NAVE INTERIOR INTACT! Maintain `physicsScore == 100`, `buried == 0`, `crossMaterialClips == 0`!\n' +
          'Synthesize these features using the attached 3D Visual-Hull exact overhang coordinates + MPS Neural Depth/Normal Guides:\n' +
          '1. **Weathered Larch Timber Entrance Porch Canopy (`Vordach`)**: Sheltering the front arched portal (`-Y` ONLY!), with Valser slate sloped roof cap + chamfered diagonal timber braces seated cleanly against `front_wall`.\n' +
          '2. **ARTICULATED FREE-SWINGING CHAIKIN SDS BRONZE CHAPEL BELL (`chapel-bell`) INSIDE THE OPEN BELFRY**:\n' +
          '   - Build a transverse timber bell yoke beam (`bell-yoke`) spanning across the upper belfry (`x` axis, e.g. at `z = bel_z + 1.15`).\n' +
          '   - Suspend a turned Chaikin SDS (`limit=1`) bronze bell (`chapel-bell`, ~0.42 m diameter, ~0.46 m tall) cleanly **BELOW** the yoke with a **1.8–2.4 mm air gap** between the bell crown and the yoke underside (and >= 0.25 m clearance from all 4 belfry walls & belfry floor!) so it satisfies BOTH `pgm audit` (`<= 3 mm` contact -> `components=1`) AND **passes MuJoCo 4.0 CoACD Belfry Bell Hinge Swing Test (`freeSpin: true`, swing arc >= 25°, `maxContacts: 0`)!!**\n' +
          '3. **Forged Wrought-Iron Alpine Spire Cross & Turned Bronze Orb** crowning the spire tip (`z = z_sp0 + sp_h`).\n' +
          '4. **Exposed Alpine Timber Roof Rafter Tails / Purlin Ends** beneath the overhanging gable eaves + Valser slate ridge cap beam.\n' +
          '5. **Deep-Reveal Valser Stone Lancet Sills + Glass-Clear Iron Mullions** (`gap >= 0.003 m` in front of recessed arched glass -> 0 MuJoCo clips!).\n' +
          '6. **Authentic Engadin `0x8007` Incised Sgraffito & Tower Clock**: Incised corner & arch sgraffito borders, tower dial clock markings/hands below the south belfry arch, and forged iron strap hinges + rivets on the larch entrance door!\n' +
          'Call `physics_check(xray=True, export_mjcf=True)` and verify BOTH `passed == True` (100/100, 0 clips) AND `spinTest.freeSpin == True` before calling `finish`!'
        : gen >= 3
        ? laterFocusNote(gen)
        : 'CO-EVOLUTION v2 GENERATION 2 — FINE GRISONS ALPINE CRAFT & FINAL RESIDUAL CLOSURE:\n' +
          'Keep ALL 12 boolean openings, `physicsScore == 100` (0 clips), AND `spinTest.freeSpin == True` on `chapel-bell`!\n' +
          'Add: (1) Sculpted **forged wrought-iron & SDS glass alpine entrance lantern sconce** beside the front portal, (2) **chamfered Valser stone buttress quoins** anchoring the nave & campanile corners, (3) **sculpted gilded bronze clock dial ring & relief hands** cleanly seated on the south tower face (0 clips!), (4) **timber belfry acoustic sill boards** & enriched `0x8007` Engadin sgraffito + stone plinth tooling. Verify `preview` + `physics_check(xray=True)` green before `finish`!';

    // COEVO_RESUME_SKIP_SCULPT=1: when resuming at this generation and its sculptor already finished
    // (agent_result.json ok, build script present), reuse that result instead of paying for it again.
    const reuseSculpt =
      process.env.COEVO_RESUME_SKIP_SCULPT === '1' && gen === resumeFrom && fs.existsSync(outBuild) &&
      fs.existsSync(path.join(gWork, 'agent_result.json')) && JSON.parse(fs.readFileSync(path.join(gWork, 'agent_result.json'), 'utf8')).ok;
    if (reuseSculpt) console.log(`\n▶ Gen ${gen} · reusing the finished sculptor result (${outBuild})`);
    else await runCmd(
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
        '--model', 'terra',
        '--max-turns', gen === 1 ? '30' : '22',
        ...SCULPT_CAP_ARGS,
        '--mujoco',
        '--prev-xray', prevXray,
        '--prev-physics', prevPhys,
        '--target-v0', prevTargetV0,
        '--doc-rel', DOC_REL,
        '--web-prefix', WEB_PREFIX,
        '--focus-note', focusNote,
      ],
      `Gen ${gen} · Upgrade #5/#7: Terra + Target-Locked Preview + drex-max + MuJoCo Bell Swing Gate`,
    );

    const agentRes = JSON.parse(fs.readFileSync(path.join(gWork, 'agent_result.json'), 'utf8'));
    if (!agentRes.ok) throw new Error(`Gen ${gen} Agent Sculptor failed`);

    const gExp = exportAndVerify(outBuild, gen);
    updateState((st) => {
      st.generations[gen].geometry = gExp.geometry;
      st.generations[gen].physics = gExp.physics;
    });

    await runCmd(
      'node',
      [
        path.join(COEVO, 'mv_grid_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--rig', 'chapel',
        '--mode', 'faithful',
        '--web-prefix', WEB_PREFIX,
        '--gen', String(gen),
        '--state', STATE_PATH,
        ...DEPTH_ARGS,
      ],
      `Gen ${gen} · 2×2 Synchronized Grid (${PAINT_MODEL}) + Depth`,
    );

    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViews, '--out-dir', gProps, '--max-proposals', '6'],
      `Gen ${gen} · Measure MPS Neural Normal Residual Convergence`,
    );

    await runCmd(
      'python3',
      [path.join(COEVO, 'visual_hull_3d.py'), '--views-dir', gViews, '--out-dir', gProps, '--grid', '88'],
      `Gen ${gen} · 3D Visual-Hull Residual Verification`,
    );

    if (gen < totalGens) {
      await runCmd(
        GUIDES_PY,
        [path.join(COEVO, GUIDES_SCRIPT), '--mode', 'guides', '--views-dir', gViews, '--proposals-dir', gProps, '--max-guides', '4'],
        `Gen ${gen} · MPS Neural Zoomed Element Guides ($0)`,
      );
    }

    recordV3ProposalMetrics(gen, gProps);
    const gPropJson = JSON.parse(fs.readFileSync(path.join(gProps, 'proposals.json'), 'utf8'));
    const gBakeOut = await runCmd(
      'python3',
      [
        path.join(COEVO, 'bake_v2_mrf_poisson.py'),
        '--glb', gExp.glbPath,
        '--views-dir', gViews,
        '--details', gExp.detPath,
        '--out-dir', gProj,
        '--atlas', gen === totalGens ? '4096' : '2048',
      ],
      `Gen ${gen} · Upgrade #2: Potemkin Baker v2 (Visibility UVs + MRF + Screened-Poisson + Delighting)`,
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
        proposalsSheet: `${WEB_PREFIX}/gen${gen}/proposals/proposals_sheet.png`,
        residualSheet: `${WEB_PREFIX}/gen${gen}/proposals/residual_sheet.png`,
        elementGuidesSheet: fs.existsSync(path.join(gProps, 'element_guides_sheet.png'))
          ? `${WEB_PREFIX}/gen${gen}/proposals/element_guides_sheet.png`
          : null,
        visualHullSheet: `${WEB_PREFIX}/gen${gen}/proposals/visual_hull_sheet.png`,
      };
      g.proposals = gPropJson.proposals.map((p) => ({
        ...p,
        cropUrl: `${WEB_PREFIX}/gen${gen}/proposals/${p.crop}`,
        guideStripUrl: p.guideStrip ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideStrip}` : null,
        guideDepthUrl: p.guideDepth ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideDepth}` : null,
        guideNormalUrl: p.guideNormal ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideNormal}` : null,
        guideRgbUrl: p.guideRgb ? `${WEB_PREFIX}/gen${gen}/proposals/${p.guideRgb}` : null,
      }));
      g.views = gPropJson.views.map((vm) => ({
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
        ...gBake,
        glbUrl: `${WEB_PREFIX}/gen${gen}/projected/projected.glb`,
        albedoUrl: `${WEB_PREFIX}/gen${gen}/projected/albedo.png`,
        normalUrl: `${WEB_PREFIX}/gen${gen}/projected/normal.png`,
      };
      g.status = 'complete';
    });

    prevBuild = outBuild;
    prevPropsDir = gProps;
    prevXray = path.join(gPub, 'mujoco_xray.png');
    prevPhys = path.join(gPub, 'mujoco_audit.json');
    prevTargetV0 = path.join(gViews, 'v0-se_klein.png');
  }

  updateState((st) => {
    st.status = 'complete';
    st.activeStage = 'Co-Evolution v2 Complete (All 7 Upgrades) — Inspect 360° Back & Front + MuJoCo Bell Swing!';
  });
  console.log('\n✅ Co-Evolution v2 (All 7 Upgrades) complete!');
}

main().catch((err) => {
  console.error('\n❌ Co-Evolution v2 error:', err);
  try {
    updateState((st) => {
      st.status = 'error';
      st.activeStage = `Error: ${err.message}`;
    });
  } catch {}
  process.exit(1);
});

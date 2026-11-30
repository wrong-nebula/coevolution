#!/usr/bin/env node
/**
 * Bidirectional Paint-to-Geometry + MuJoCo 4.0 CoACD Co-Evolution
 * Building #2: 2-Storey Canal Lock-House & Signal Watchtower (`lock-gatehouse`)
 *
 * Key upgrades fused from start to finish:
 *   1. TRUE `meshBoolean` (`difference`) through-wall window, arched portal, and circular
 *      tower oculus openings (42 cm deep masonry reveals + real hollow 2-storey interior!).
 *   2. AVM-Style Autoregressive 3D Reprojection Prefill (`Wave 0 -> Wave 1 -> Wave 2`,
 *      single-image pixel lock `image_urls.length === 1`) for FLUX 3 Klein.
 *   3. Zoomed Element Depth + Normal Sculpting Guides (`microsoft/moge-2:vitl-normal`)
 *      per picked 3D residual cluster.
 *   4. Active MuJoCo 4.0 + CoACD Physics Gate on EVERY generation (`buried=0`,
 *      `crossMaterialClips=0`, `physicsScore >= 96`, real mass, gravity settling,
 *      CoACD concave-clear reveals, X-ray collision overlay & MJCF XML export).
 *
 * Archives the previous pavilion run under `public/coevolution/archive-pavilion/`
 * and streams Gen 0 -> Gen 1 -> Gen 2 live to `http://127.0.0.1:5188/coevolution.html`.
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMujocoAudit, resolvePgmBin } from './paths.mjs';

const PUB = path.join(ROOT, 'public/coevolution');
const ARCHIVE_PAV = path.join(ROOT, 'public/coevolution-pavilion-archive');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const DOC_REL = 'workspace_gatehouse/recipes/site/coevolution/lock-gatehouse.json';
const DOC_PATH = path.join(COEVO, DOC_REL);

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

  const emeshPath = path.join(COEVO, `workspace_gatehouse/gen${genIdx}.emesh`);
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

  // Full MuJoCo 4.0 + CoACD audit + X-ray + MJCF XML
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
  fs.writeFileSync(path.join(gPub, 'mujoco_audit.json'), mjOut);
  const mjRaw = JSON.parse(mjOut);
  const mj = Array.isArray(mjRaw) ? mjRaw[0] : mjRaw;

  return {
    glbPath,
    detPath,
    physics: {
      ...mj,
      xrayUrl: `/coevolution/gen${genIdx}/mujoco_xray.png`,
      mjcfUrl: `/coevolution/gen${genIdx}/model.mjcf.xml`,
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
      pgmIsoImg: `/coevolution/gen${genIdx}/pgm_beauty_iso.png`,
      pgmFrontImg: `/coevolution/gen${genIdx}/pgm_beauty_front.png`,
      modelGlb: `/coevolution/gen${genIdx}/model.glb`,
      detailsUrl: `/coevolution/gen${genIdx}/details_0x8007.json`,
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const modelKey = args.model || 'terra';
  const totalGens = Number(args.gens ?? 2);

  // Archive previous pavilion run cleanly once if not yet archived
  if (fs.existsSync(STATE_PATH) && !fs.existsSync(ARCHIVE_PAV)) {
    const oldSt = JSON.parse(fs.readFileSync(STATE_PATH, 'utf8'));
    if ((oldSt.subject || '').includes('customs-pavilion')) {
      fs.renameSync(PUB, ARCHIVE_PAV);
      console.log(`Archived previous customs-pavilion run to ${ARCHIVE_PAV}`);
    }
  }
  fs.mkdirSync(PUB, { recursive: true });

  const initState = {
    title: 'Certainty ↔ Risk ↔ MuJoCo Physics · True-Boolean Lock Gatehouse',
    subject: '2-Storey Canal Lock-House & Signal Watchtower (lock-gatehouse)',
    status: 'running',
    activeGen: 0,
    activeStage: 'Gen 0: Compiling 2-storey true-boolean lock-gatehouse + MuJoCo 4.0 baseline',
    paintModel: 'fal · FLUX 3 Klein (AVM Autoregressive 3D Prefill)',
    normalModel: 'fal · microsoft/moge-2 (vitl-normal + depth)',
    sculptModel: `openrouter · ${modelKey === 'carbon' ? 'google/gemini-4-carbon' : 'openai/gpt-6.1-terra'} (medium) + MuJoCo 4.0`,
    startedAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    costUsd: { fal: 0, openrouter: 0 },
    generations: Array.from({ length: totalGens + 1 }, (_, i) => ({
      gen: i,
      label:
        i === 0
          ? 'Gen 0 · True-Boolean Blockout (14 Cutouts)'
          : i === 1
            ? 'Gen 1 · Balcony, Cupola, Voussoirs & MuJoCo Zero-Clip'
            : `Gen ${i} · SDS Lanterns, Articulated Hardware & Fine Craft`,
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

  // =========================================================================
  // GEN 0: True-Boolean 2-Storey Lock-Gatehouse -> AVM FLUX 3 Klein -> MoGe-2 -> Element Guides
  // =========================================================================
  const gen0Build = path.join(COEVO, 'gen0_gatehouse.py');
  const gen0Pub = path.join(PUB, 'gen0');
  const gen0Views = path.join(gen0Pub, 'views');
  const gen0Props = path.join(gen0Pub, 'proposals');
  const gen0Proj = path.join(gen0Pub, 'projected');
  fs.mkdirSync(gen0Pub, { recursive: true });
  fs.copyFileSync(gen0Build, path.join(gen0Pub, 'build.py'));

  const g0Exp = exportAndVerify(gen0Build, 0);
  updateState((st) => {
    st.generations[0].geometry = g0Exp.geometry;
    st.generations[0].physics = g0Exp.physics;
    st.activeStage = 'Gen 0: AVM Autoregressive FLUX 3 Klein Risk Painting + MoGe-2 Normal/Depth';
  });

  await runCmd(
    'node',
    [
      path.join(COEVO, 'capture_and_paint.mjs'),
      '--glb', g0Exp.glbPath,
      '--out-dir', gen0Views,
      '--mode', 'discover',
      '--rig', 'gatehouse',
      '--gen', '0',
      '--state', STATE_PATH,
    ],
    'Gen 0 · AVM Autoregressive FLUX 3 Klein + MoGe-2 Normals/Depth',
  );

  await runCmd(
    'python3',
    [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gen0Views, '--out-dir', gen0Props, '--max-proposals', '8'],
    'Gen 0 · Flip MoGe-2 Residuals + Overhangs into 3D Design Proposals',
  );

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
    'Gen 0 · Zoomed Element Depth + Normal Sculpting Guides',
  );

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
  const g0Bake = JSON.parse(g0BakeOut.trim().split('\n').pop());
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
  // CO-EVOLUTION GENERATIONS 1 .. totalGens (with MuJoCo 4.0 CoACD Gate!)
  // =========================================================================
  let prevBuild = gen0Build;
  let prevPropsDir = gen0Props;
  let prevXray = path.join(gen0Pub, 'mujoco_xray.png');
  let prevPhys = path.join(gen0Pub, 'mujoco_audit.json');

  for (let gen = 1; gen <= totalGens; gen++) {
    const gPub = path.join(PUB, `gen${gen}`);
    const gViews = path.join(gPub, 'views');
    const gProps = path.join(gPub, 'proposals');
    const gProj = path.join(gPub, 'projected');
    const gWork = path.join(COEVO, `workspace_gatehouse/gen${gen}_agent`);
    const outBuild = path.join(COEVO, `gen${gen}_gatehouse.py`);
    fs.mkdirSync(gPub, { recursive: true });

    updateState((st) => {
      st.activeGen = gen;
      st.generations[gen].status = 'running';
      st.activeStage = `Gen ${gen}: Terra + MuJoCo 4.0 CoACD sculpting true-boolean lock-gatehouse`;
    });

    const focusNote =
      gen === 1
        ? 'GENERATION 1 — TRUE-BOOLEAN 2-STOREY LOCK-GATEHOUSE + MUJOCO 4.0 ZERO-CLIP:\n' +
          'CRITICAL RULE: KEEP ALL 14 TRUE `meshBoolean` THROUGH-WALL OPENINGS (`front_wall_cut`, `rear_wall_cut`, `west_wall_cut`, `east_wall_cut`, `tw_f_cut`, `tw_e_cut`) AND THEIR HOLLOW INTERIOR INTACT! Never cover over window openings with flat boxes!\n' +
          'Synthesize these unmistakable architectural & sculptural upgrades directly answering the FLUX 3 Klein Risk Painting + Zoomed Depth/Normal Guides while keeping `physicsScore >= 96`, `buried = 0`, `crossMaterialClips = 0`:\n' +
          '1. **Patinated Copper Watchtower Cupola + SDS Finial**: Crown the stepped East watchtower roof (`tw_roof`) with a chamfered/pyramidal or curved Chaikin SDS (`limit=1`) patinated copper cupola (`copper` slot) + turned bronze spire finial.\n' +
          '2. **Cantilevered Wrought-Iron Upper Watch Balcony**: Spanning beneath the left+center upper front watch-room windows (`z ≈ z_mid + 0.14`, projecting ~0.85 m in `-Y`), with a dark iron deck plate, curved/diagonal wrought-iron corbel brackets seated cleanly on the front wall, and vertical balustrade posts + top rail (separated by `BUTT = 0.0005` so zero self-intersections and zero cross-clips!).\n' +
          '3. **Projecting Moulded Stone Belt Course & 4-Sided Dentilled Main Cornice**: A continuous stone belt course at `z_mid` separating ground and upper floors + chamfered FWN cornice dentils around the main cornice.\n' +
          '4. **Alternating Dressed Corner Quoins**: On all four main corners AND the rising East watchtower corners (`g.corner_quoins` or custom butt-clear quoin blocks clear of all boolean openings!).\n' +
          '5. **Deep-Reveal Window Craft (ZERO Glass Clips!)**: Inside the existing 42 cm deep boolean window openings, add projecting moulded stone sills + lintels outside the reveal, AND clean divided-light painted-iron muntins seated **in front of** (not clipping through!) the recessed glass panes (`gap >= 0.003 m` between iron muntins and glass!).\n' +
          '6. **Arched Entrance Portal Craft**: Radiating stone arch ring/voussoirs + keystone framing the front face of `cut_portal` (clear of the opening!) + a radial wrought-iron fanlight grille inside the upper arch reveal + panelled oak double entrance doors (front-seated hardware only, zero clips!).\n' +
          '7. **Bronze Circular Tower Oculus Bezels**: Moulded circular bronze rings (`g.annulus`!) framing the outside of both circular boolean tower oculi (`tw_f_cut` & `tw_e_cut`) with `0x8007` radial clock/tide-gauge ticks (`G.ticks` or `G.rivets`)!\n' +
          '8. **`0x8007` SDF Surface Details**: Ashlar masonry courses (`G.courses` + `G.seam`) on the walls, plus an embossed bronze `"ECLUSE 4"` nameplate with rivets!\n' +
          'Remember: call `write_file` in one clean pass, then `preview`, then `physics_check(xray=True, export_mjcf=True)` until `crossMaterialClips == 0` and `passed == True`!'
        : 'GENERATION 2 — FINE CRAFT, SDS LANTERNS, ARTICULATED HARDWARE & RESIDUAL CLOSURE:\n' +
          'Keep ALL 14 true boolean openings AND `physicsScore >= 96`, `buried = 0`, `crossMaterialClips = 0`!\n' +
          'Inspect Gen 1 remaining MoGe-2 residuals & zoomed Depth/Normal guides and elevate fine craft:\n' +
          '1. **Chaikin SDS (`limit=1`) Wall-Mounted Brass Harbour Lantern Sconces** flanking the arched entrance portal (flared copper hood + turned SDS glass globe + scrolled iron bracket, zero clips!).\n' +
          '2. **Articulated Open-Bore SDS Bronze Door Ring-Knocker (`door-knocker-ring`)** on the entrance door (using `g.annulus` + `g.subdivide(..., limit=1, limit_normals=1)` with `1.8 mm` air gap to its bronze lug so it passes BOTH `pgm audit <= 3 mm` AND MuJoCo CoACD free spin!).\n' +
          '3. **Sculpted Window Hoods / Pediments & Console Brackets** over the ground & upper front windows.\n' +
          '4. **Wrought-Iron Parapet Roof Cresting** along the main roof parapet + enriched `0x8007` details (plinth tooling, balcony bracket rivets, tower bezel clock ticks, rear wall courses).\n' +
          'Verify 100% green `preview` AND `physics_check(xray=True, export_mjcf=True)` (`passed == True`, `crossMaterialClips == 0`) before calling `finish`!';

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
        '--max-turns', gen === 1 ? '32' : '24',
        '--mujoco',
        '--prev-xray', prevXray,
        '--prev-physics', prevPhys,
        '--doc-rel', DOC_REL,
        '--focus-note', focusNote,
      ],
      `Gen ${gen} · Agent Sculptor (${modelKey} + MuJoCo 4.0 CoACD Gate)`,
    );

    const agentRes = JSON.parse(fs.readFileSync(path.join(gWork, 'agent_result.json'), 'utf8'));
    if (!agentRes.ok) {
      throw new Error(`Gen ${gen} Agent Sculptor did not produce a valid build`);
    }

    const gExp = exportAndVerify(outBuild, gen);
    updateState((st) => {
      st.generations[gen].geometry = gExp.geometry;
      st.generations[gen].physics = gExp.physics;
      st.activeStage = `Gen ${gen}: AVM Autoregressive FLUX 3 Klein Re-Projection + MoGe-2 Convergence`;
    });

    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--mode', 'faithful',
        '--rig', 'gatehouse',
        '--gen', String(gen),
        '--state', STATE_PATH,
      ],
      `Gen ${gen} · AVM Autoregressive FLUX 3 Klein + MoGe-2 Verification`,
    );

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
        `Gen ${gen} · Generate Zoomed Element Depth + Normal Guides`,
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
      `Gen ${gen} · Bake 2048px Projected PBR + 0x8007 Atlas`,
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
    prevXray = path.join(gPub, 'mujoco_xray.png');
    prevPhys = path.join(gPub, 'mujoco_audit.json');
  }

  updateState((st) => {
    st.status = 'complete';
    st.activeStage = 'Lock-Gatehouse Co-Evolution Complete — Explore Gen 0 ↔ Gen 1 ↔ Gen 2 + MuJoCo Physics!';
  });
  console.log('\n✅ True-Boolean Lock-Gatehouse Co-Evolution complete!');
}

main().catch((err) => {
  console.error('\n❌ Gatehouse Co-Evolution error:', err);
  try {
    updateState((st) => {
      st.status = 'error';
      st.activeStage = `Error: ${err.message}`;
    });
  } catch {}
  process.exit(1);
});

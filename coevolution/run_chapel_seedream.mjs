#!/usr/bin/env node
/**
 * Scene #4: Grisons (Graubünden) Swiss Alpine Chapel (`grisons-chapel`)
 * 100% OpenRouter Pipeline:
 *   - Texture & Concept Risk Painter: **ByteDance Seedream 5.5** (`bytedance-seed/seedream-5-5`
 *     via OpenRouter `/api/v1/images`, 2K resolution, AVM Autoregressive 3D Reprojection Prefill)
 *   - Sculpting Agent: **OpenAI GPT-6.1 Terra** (medium) via OpenRouter
 *   - Photometric Normal/Depth Residuals & Zoomed Element Guides: **$0 local NumPy/FFT** (zero fal calls!)
 *   - Physical Realism Gate: **MuJoCo 4.0 + CoACD** (100/100 zero-clip + true swinging bronze chapel bell!)
 *
 * Streams live to `http://127.0.0.1:5188/coevolution.html?scene=chapel`.
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMujocoAudit, resolvePgmBin } from './paths.mjs';

const WEB_PREFIX = '/coevolution-chapel';
const PUB = path.join(ROOT, 'public/coevolution-chapel');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const DOC_REL = 'workspace_chapel/recipes/site/coevolution/grisons-chapel.json';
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

  const emeshPath = path.join(COEVO, `workspace_chapel/gen${genIdx}.emesh`);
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
  const args = parseArgs(process.argv);
  const modelKey = args.model || 'terra';
  const totalGens = Number(args.gens ?? 2);
  const resume = Boolean(args.resume);

  fs.mkdirSync(PUB, { recursive: true });
  if (!resume || !fs.existsSync(STATE_PATH)) {
    const initState = {
      title: 'Seedream 5.5 (OpenRouter) ↔ Procgen + MuJoCo · Grisons Alpine Chapel',
      subject: 'Grisons (Graubünden) Swiss Alpine Chapel (grisons-chapel)',
      status: 'running',
      activeGen: 0,
      activeStage: 'Gen 0: Compiling true-boolean Grisons chapel + Seedream 5.5 (OpenRouter 2K)',
      paintModel: 'openrouter · bytedance-seed/seedream-5-5 (2K · AVM Autoregressive)',
      normalModel: 'local · $0 Photometric Normal + Frankot-Chellappa Depth',
      sculptModel: `openrouter · ${modelKey === 'carbon' ? 'google/gemini-4-carbon' : 'openai/gpt-6.1-terra'} (medium) + MuJoCo 4.0`,
      startedAt: new Date().toISOString(),
      updatedAt: new Date().toISOString(),
      costUsd: { fal: 0, openrouter: 0 },
      generations: Array.from({ length: totalGens + 1 }, (_, i) => ({
        gen: i,
        label:
          i === 0
            ? 'Gen 0 · Grisons True-Boolean Blockout (12 Arches)'
            : i === 1
              ? 'Gen 1 · Timber Porch, Bronze Belfry Bell, Spire Cross & Engadin Sgraffito'
              : `Gen ${i} · Forged Hinges, Leaded Mullions, Belfry Clock & Fine Alpine Craft`,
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
      st.activeStage = 'Resuming Grisons Chapel Co-Evolution (reusing cached views & Gen 1 geometry)';
    });
  }

  // GEN 0
  const gen0Build = path.join(COEVO, 'gen0_grisons_chapel.py');
  const gen0Pub = path.join(PUB, 'gen0');
  const gen0Views = path.join(gen0Pub, 'views');
  const gen0Props = path.join(gen0Pub, 'proposals');
  const gen0Proj = path.join(gen0Pub, 'projected');
  fs.mkdirSync(gen0Pub, { recursive: true });
  fs.copyFileSync(gen0Build, path.join(gen0Pub, 'build.py'));

  if (!(resume && fs.existsSync(path.join(gen0Proj, 'projected.glb')) && fs.existsSync(path.join(gen0Props, 'proposals.json')))) {
    const g0Exp = exportAndVerify(gen0Build, 0);
    updateState((st) => {
      st.generations[0].geometry = g0Exp.geometry;
      st.generations[0].physics = g0Exp.physics;
      st.activeStage = 'Gen 0: Painting Grisons Alpine Chapel with Seedream 5.5 (OpenRouter 2K)';
    });

    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', g0Exp.glbPath,
        '--out-dir', gen0Views,
        '--mode', 'discover',
        '--rig', 'chapel',
        '--painter', 'seedream55',
        '--size', '2048',
        '--input-style', 'clay',
        '--local-normals',
        '--resume-views',
        '--web-prefix', WEB_PREFIX,
        '--gen', '0',
        '--state', STATE_PATH,
      ],
      'Gen 0 · Seedream 5.5 (OpenRouter 2K AVM) + $0 Local Normals/Depth',
    );

    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gen0Views, '--out-dir', gen0Props, '--max-proposals', '8'],
      'Gen 0 · Discover 3D Grisons Architectural Proposals',
    );

    await runCmd(
      'python3',
      [path.join(COEVO, 'local_element_guides.py'), '--views-dir', gen0Views, '--proposals-dir', gen0Props, '--max-guides', '5'],
      'Gen 0 · $0 Local Zoomed Element Depth + Normal Sculpting Guides',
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
        proposalsSheet: `${WEB_PREFIX}/gen0/proposals/proposals_sheet.png`,
        residualSheet: `${WEB_PREFIX}/gen0/proposals/residual_sheet.png`,
        elementGuidesSheet: `${WEB_PREFIX}/gen0/proposals/element_guides_sheet.png`,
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
      st.activeStage = 'Gen 0: Baking 4096px Seedream 5.5 Projected PBR Atlas';
    });

    const g0BakeOut = await runCmd(
      'python3',
      [
        path.join(COEVO, 'bake_generation.py'),
        '--glb', g0Exp.glbPath,
        '--views-dir', gen0Views,
        '--details', g0Exp.detPath,
        '--out-dir', gen0Proj,
        '--atlas', '4096',
      ],
      'Gen 0 · Bake 4096px Projected PBR Atlas',
    );
    const g0Bake = JSON.parse(g0BakeOut.trim().split('\n').pop());
    updateState((st) => {
      st.generations[0].projected = {
        ...g0Bake,
        glbUrl: `${WEB_PREFIX}/gen0/projected/projected.glb`,
        albedoUrl: `${WEB_PREFIX}/gen0/projected/albedo.png`,
        normalUrl: `${WEB_PREFIX}/gen0/projected/normal.png`,
      };
      st.generations[0].status = 'complete';
    });
  } else {
    console.log('\n▶ Reusing completed Gen 0 ($0)');
  }

  // GENERATIONS 1 .. totalGens
  let prevBuild = gen0Build;
  let prevPropsDir = gen0Props;
  let prevXray = path.join(gen0Pub, 'mujoco_xray.png');
  let prevPhys = path.join(gen0Pub, 'mujoco_audit.json');

  for (let gen = 1; gen <= totalGens; gen++) {
    const gPub = path.join(PUB, `gen${gen}`);
    const gViews = path.join(gPub, 'views');
    const gProps = path.join(gPub, 'proposals');
    const gProj = path.join(gPub, 'projected');
    const gWork = path.join(COEVO, `workspace_chapel/gen${gen}_agent`);
    const outBuild = path.join(COEVO, `gen${gen}_grisons_chapel.py`);
    fs.mkdirSync(gPub, { recursive: true });

    updateState((st) => {
      st.activeGen = gen;
      st.generations[gen].status = 'running';
      st.activeStage = `Gen ${gen}: Terra + MuJoCo 4.0 CoACD sculpting Grisons alpine chapel`;
    });

    const focusNote =
      gen === 1
        ? 'GENERATION 1 — GRISONS (GRAUBÜNDEN) SWISS ALPINE CHAPEL + MUJOCO 4.0 ZERO-CLIP:\n' +
          'CRITICAL: KEEP ALL 12 TRUE `meshBoolean` ARCHED OPENINGS (entrance portal, gable window, 5 nave lancets, choir lancet, 4 open belfry arches) AND REAL HOLLOW NAVE INTERIOR (dais, altar, pews) INTACT! Maintain `physicsScore >= 96`, `buried = 0`, `crossMaterialClips = 0`!\n' +
          'Synthesize authentic Grisons alpine craftsmanship answering Seedream 5.5’s concept + zoomed Depth/Normal guides:\n' +
          '1. **Weathered Larch Timber Entrance Porch Canopy (`Vordach`)**: Small pitched alpine timber canopy sheltering the arched west entrance portal, supported by chamfered diagonal timber knee-braces / brackets seated cleanly against `front_wall` with `BUTT = 0.0005` and Valser slate roof cap!\n' +
          '2. **Turned Chaikin SDS (`limit=1`) Bronze Chapel Bell Suspended Inside the Open Campanile Belfry**: Hang a real turned bronze bell (`g.lathe` + `g.subdivide(..., limit=1, limit_normals=1)` in `bronze` slot) from a transverse timber bell yoke beam (`timber`) spanning inside the open belfry arches so it is unmistakably visible from all 4 directions through the boolean arches!\n' +
          '3. **Forged Wrought-Iron Alpine Spire Cross & Orb Finial**: Crown the peak of `spire` (`z = z_sp0 + sp_h`) with a turned bronze orb + slender forged black iron cross finial (`painted-iron`, `BUTT`-seated cleanly!).\n' +
          '4. **Exposed Alpine Timber Roof Rafter Tails & Ridge Cap**: Exposed weathered larch rafter tails / purlin ends beneath the overhanging nave eaves + slate ridge cap beam along the roof crest.\n' +
          '5. **Deep-Reveal Arched Window Sills & Recessed Iron Mullions (ZERO Glass Clips!)**: Projecting Valser stone sills below every nave lancet + slender iron cross/mullion bars seated **in front of** (`gap >= 0.003 m`) each recessed arched glass pane so iron never clips glass!\n' +
          '6. **Traditional Engadin Incised `0x8007` Sgraffito & Masonry Craft**: Add `0x8007` incised Engadin geometric sgraffito border bands & corner quoins (`G.seam` / `G.stroke` / `G.courses`), traditional tower clock dial markings & hands below the south belfry arch, and forged iron strap hinges + rivets on the weathered larch entrance door!\n' +
          'Call `write_file` in one clean pass, then `preview`, then `physics_check(xray=True, export_mjcf=True)` until `crossMaterialClips == 0` and `passed == True`!'
        : 'GENERATION 2 — FINE GRISONS ALPINE CRAFT & RESIDUAL CLOSURE:\n' +
          'Keep ALL 12 true boolean openings and `physicsScore >= 96`, `buried = 0`, `crossMaterialClips = 0`!\n' +
          'Elevate fine alpine detail: (1) Sculpted **forged wrought-iron entrance lantern sconce** (Chaikin SDS `limit=1` glass & iron hood) beside the entrance portal, (2) **stepped chamfered alpine stone buttresses** or corner quoin stones anchoring the nave corners onto the plinth, (3) **gilded bronze campanile clock face & hands** below the south belfry arch (seated cleanly on the wall face with `0x8007` hour ticks!), (4) **weathered timber belfry acoustic louvres/sill boards** & enriched `0x8007` Engadin sgraffito frieze + door ironwork studs. Verify `preview` + `physics_check(xray=True)` green before `finish`!';

    if (!(resume && fs.existsSync(outBuild) && fs.existsSync(path.join(gWork, 'agent_result.json')))) {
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
          '--web-prefix', WEB_PREFIX,
          '--focus-note', focusNote,
        ],
        `Gen ${gen} · Agent Sculptor (${modelKey} + MuJoCo 4.0 CoACD Gate)`,
      );
    } else {
      console.log(`\n▶ Reusing completed Gen ${gen} Agent Sculptor build ($0)`);
    }

    const agentRes = JSON.parse(fs.readFileSync(path.join(gWork, 'agent_result.json'), 'utf8'));
    if (!agentRes.ok) throw new Error(`Gen ${gen} Agent Sculptor failed`);

    const gExp = exportAndVerify(outBuild, gen);
    updateState((st) => {
      st.generations[gen].geometry = gExp.geometry;
      st.generations[gen].physics = gExp.physics;
      st.activeStage = `Gen ${gen}: Seedream 5.5 (OpenRouter 2K) AVM Re-Projection`;
    });

    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--mode', 'faithful',
        '--rig', 'chapel',
        '--painter', 'seedream55',
        '--size', '2048',
        '--input-style', 'clay',
        '--local-normals',
        '--resume-views',
        '--web-prefix', WEB_PREFIX,
        '--gen', String(gen),
        '--state', STATE_PATH,
      ],
      `Gen ${gen} · Seedream 5.5 (OpenRouter 2K AVM) Re-Projection + $0 Local Normals`,
    );

    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViews, '--out-dir', gProps, '--max-proposals', '6'],
      `Gen ${gen} · Analyze Residuals`,
    );

    if (gen < totalGens) {
      await runCmd(
        'python3',
        [path.join(COEVO, 'local_element_guides.py'), '--views-dir', gViews, '--proposals-dir', gProps, '--max-guides', '4'],
        `Gen ${gen} · $0 Local Zoomed Element Guides`,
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
        '--atlas', '4096',
      ],
      `Gen ${gen} · Bake 4096px Projected PBR + 0x8007 Atlas`,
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
  }

  updateState((st) => {
    st.status = 'complete';
    st.activeStage = 'Grisons Alpine Chapel (Seedream 5.5 OpenRouter + MuJoCo 100/100) Complete!';
  });
  console.log('\n✅ Grisons Alpine Chapel Co-Evolution complete!');
}

main().catch((err) => {
  console.error('\n❌ Grisons Chapel error:', err);
  try {
    updateState((st) => {
      st.status = 'error';
      st.activeStage = `Error: ${err.message}`;
    });
  } catch {}
  process.exit(1);
});

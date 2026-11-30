#!/usr/bin/env node
/**
 * Scene #3: Interwar Art Deco Ferry & Tram Terminal (`deco-ferry-terminal`)
 * Powered by **Ideogram 4.6 (`ideogram/v4.6/edit`)** via fal!
 *
 * Showcases every Ideogram 4.6 breakthrough inside our Bidirectional Co-Evolution loop:
 *   1. **Wireframe / Architectural Sketch-to-Image (`--input-style sketch`)**: feeds crisp
 *      `EdgesGeometry` technical ink lines + drafting clay into Ideogram 4.6 on Wave 0!
 *   2. **Exact Hex Color, Material & Typography Accuracy**: Cream fluted travertine (#E8DFD1),
 *      Deep Cobalt-Teal glazed ceramic tile (#185A6B), Warm Brushed Brass (#C59B43),
 *      Terracotta enamel fascia (#B84432) reading "FERRY · QUAI 7".
 *   3. **Masked AVM Autoregressive Precise Edit (`edit_precision: "high"` + `mask_url` +
 *      `reference_image_urls: [v0]`)**: Waves 1 & 2 preserve 3D-reprojected painted pixels
 *      bit-for-bit while painting unseen wireframe faces in exact color harmony!
 *   4. **Native 2K (or 4K hero via `--size 4096`)**: crisp texture & signage resolution.
 *   5. **True-Boolean Openings + MoGe-2 Zoomed Element Depth/Normal Guides + Terra + MuJoCo 4.0 CoACD**!
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMujocoAudit, resolvePgmBin } from './paths.mjs';

const WEB_PREFIX = '/coevolution-deco';
const PUB = path.join(ROOT, 'public/coevolution-deco');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const DOC_REL = 'workspace_deco/recipes/site/coevolution/deco-ferry-terminal.json';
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

  const emeshPath = path.join(COEVO, `workspace_deco/gen${genIdx}.emesh`);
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
      xrayUrl: `/coevolution-deco/gen${genIdx}/mujoco_xray.png`,
      mjcfUrl: `/coevolution-deco/gen${genIdx}/model.mjcf.xml`,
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
      pgmIsoImg: `/coevolution-deco/gen${genIdx}/pgm_beauty_iso.png`,
      pgmFrontImg: `/coevolution-deco/gen${genIdx}/pgm_beauty_front.png`,
      modelGlb: `/coevolution-deco/gen${genIdx}/model.glb`,
      detailsUrl: `/coevolution-deco/gen${genIdx}/details_0x8007.json`,
    },
  };
}

async function main() {
  const args = parseArgs(process.argv);
  const modelKey = args.model || 'terra';
  const quality = args.quality || 'medium'; // Precise Edit at native 2048x2048 ($0.06/view!)
  const size = String(args.size || '2048');
  const atlasSize = String(args.atlas || '4096'); // Bake full 4096x4096 PBR atlas from 6x 2048px pixel-locked Ideogram 4.6 views!
  const totalGens = Number(args.gens ?? 2);

  fs.mkdirSync(PUB, { recursive: true });

  const initState = {
    title: 'Ideogram 4.6 Wireframe-to-Image ↔ Procgen + MuJoCo Co-Evolution',
    subject: '1932 Art Deco Ferry & Tram Terminal (deco-ferry-terminal)',
    status: 'running',
    activeGen: 0,
    activeStage: `Gen 0: Compiling true-boolean Art Deco terminal + Ideogram 4.6 (${quality} · ${size}px sketch-to-image)`,
    paintModel: `fal · ideogram/v4.6/edit (${quality} · ${size}px · wireframe-to-image + masked AVM)`,
    normalModel: 'fal · microsoft/moge-2 (vitl-normal + depth)',
    sculptModel: `openrouter · ${modelKey === 'carbon' ? 'google/gemini-4-carbon' : 'openai/gpt-6.1-terra'} (medium) + MuJoCo 4.0`,
    startedAt: new Date().toISOString(),
    updatedAt: new Date().toISOString(),
    costUsd: { fal: 0, openrouter: 0 },
    generations: Array.from({ length: totalGens + 1 }, (_, i) => ({
      gen: i,
      label:
        i === 0
          ? 'Gen 0 · True-Boolean Art Deco Wireframe Seed'
          : i === 1
            ? 'Gen 1 · Fluted Pilasters, Brass Speedlines, Sunburst Clock & Deco Mullions'
            : `Gen ${i} · SDS Finial Lantern, Push-Bars, Chevron Frieze & Fine Craft`,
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

  // GEN 0
  const gen0Build = path.join(COEVO, 'gen0_deco_terminal.py');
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
    st.activeStage = `Gen 0: Wireframe-to-Image painting with Ideogram 4.6 (${quality} · ${size}px) + Masked AVM Prefill`;
  });

  await runCmd(
    'node',
    [
      path.join(COEVO, 'capture_and_paint.mjs'),
      '--glb', g0Exp.glbPath,
      '--out-dir', gen0Views,
      '--mode', 'discover',
      '--rig', 'deco',
      '--painter', 'ideogram46',
      '--quality', quality,
      '--size', size,
      '--input-style', 'sketch',
      '--web-prefix', WEB_PREFIX,
      '--gen', '0',
      '--state', STATE_PATH,
    ],
    `Gen 0 · Ideogram 4.6 Wireframe-to-Image (${quality} · ${size}px) + MoGe-2`,
  );

  await runCmd(
    'python3',
    [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gen0Views, '--out-dir', gen0Props, '--max-proposals', '8'],
    'Gen 0 · Flip MoGe-2 Residuals into 3D Art Deco Proposals',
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
      proposalsSheet: '/coevolution-deco/gen0/proposals/proposals_sheet.png',
      residualSheet: '/coevolution-deco/gen0/proposals/residual_sheet.png',
      elementGuidesSheet: '/coevolution-deco/gen0/proposals/element_guides_sheet.png',
    };
    g.proposals = g0PropJson.proposals.map((p) => ({
      ...p,
      cropUrl: `/coevolution-deco/gen0/proposals/${p.crop}`,
      guideStripUrl: p.guideStrip ? `/coevolution-deco/gen0/proposals/${p.guideStrip}` : null,
      guideDepthUrl: p.guideDepth ? `/coevolution-deco/gen0/proposals/${p.guideDepth}` : null,
      guideNormalUrl: p.guideNormal ? `/coevolution-deco/gen0/proposals/${p.guideNormal}` : null,
      guideRgbUrl: p.guideRgb ? `/coevolution-deco/gen0/proposals/${p.guideRgb}` : null,
    }));
    g.views = g0PropJson.views.map((vm) => ({
      id: vm.id,
      label: vm.label,
      meanResidualDeg: vm.meanResidualDeg,
      highResidualPct: vm.highResidualPct,
      overhangPct: vm.overhangPct,
      clay: `/coevolution-deco/gen0/views/${vm.id}_clay.png`,
      painted: `/coevolution-deco/gen0/views/${vm.id}_klein.png`,
      mogeNormal: `/coevolution-deco/gen0/views/${vm.id}_moge_normal.png`,
      mogeDepth: `/coevolution-deco/gen0/views/${vm.id}_moge_depth.png`,
      residualHeat: `/coevolution-deco/gen0/views/${vm.id}_residual_heat.png`,
    }));
    st.activeStage = 'Gen 0: Baking 2048px Ideogram 4.6 Projected PBR Atlas';
  });

  const g0BakeOut = await runCmd(
    'python3',
    [
      path.join(COEVO, 'bake_generation.py'),
      '--glb', g0Exp.glbPath,
      '--views-dir', gen0Views,
      '--details', g0Exp.detPath,
      '--out-dir', gen0Proj,
      '--atlas', atlasSize,
    ],
    `Gen 0 · Bake ${atlasSize}px Projected PBR Atlas`,
  );
  const g0Bake = JSON.parse(g0BakeOut.trim().split('\n').pop());
  updateState((st) => {
    st.generations[0].projected = {
      ...g0Bake,
      glbUrl: '/coevolution-deco/gen0/projected/projected.glb',
      albedoUrl: '/coevolution-deco/gen0/projected/albedo.png',
      normalUrl: '/coevolution-deco/gen0/projected/normal.png',
    };
    st.generations[0].status = 'complete';
  });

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
    const gWork = path.join(COEVO, `workspace_deco/gen${gen}_agent`);
    const outBuild = path.join(COEVO, `gen${gen}_deco_terminal.py`);
    fs.mkdirSync(gPub, { recursive: true });

    updateState((st) => {
      st.activeGen = gen;
      st.generations[gen].status = 'running';
      st.activeStage = `Gen ${gen}: Terra + MuJoCo 4.0 CoACD sculpting Art Deco terminal`;
    });

    const focusNote =
      gen === 1
        ? 'GENERATION 1 — 1932 ART DECO FERRY TERMINAL + MUJOCO 4.0 ZERO-CLIP:\n' +
          'CRITICAL: KEEP ALL 13 TRUE `meshBoolean` OPENINGS (`front_cut`, `west_cut`, `east_cut`, `rear_cut`, `zig_cut`) AND HOLLOW INTERIOR + TICKET COUNTER INTACT! Maintain `physicsScore >= 96`, `buried=0`, `crossMaterialClips=0`!\n' +
          'Sculpt bold, crisp Art Deco geometry answering Ideogram 4.6’s painting + zoomed Depth/Normal guides:\n' +
          '1. **Fluted Vertical Art Deco Pilasters & Stepped Corner Fins** framing the vertical window piers and corners (FWN chamfered ribs with `BUTT = 0.0005` separation).\n' +
          '2. **Brushed-Brass Speedline Marquee Trim + Canopy Fascia Signboard (`"FERRY QUAI 7"`)**: Wrap the cantilevered canopy edges with triple horizontal stepped brass speedline bands (`bronze` slot) + diagonal tension tie-rods anchoring canopy corners back to the front wall + embossed `0x8007` `"FERRY QUAI 7"` lettering and rivets on the front fascia!\n' +
          '3. **Sunburst Art Deco Brass Clock Bezel + Stepped Ziggurat Crown Finial**: Frame the octagonal boolean clock cutout with a sculpted octagonal brass bezel, radial hour-tick `0x8007` details, clock hands cleanly in front of `clk_glass` (`gap >= 0.003 m` -> 0 clips!), and crown the ziggurat pylon with a stepped Chaikin SDS (`limit=1`) brass & glass beacon finial lantern!\n' +
          '4. **Geometric Art Deco Window Mullions (ZERO Glass Clips!)**: Inside the 38 cm deep boolean window reveals, add recessed geometric brass transom/mullion bars seated **in front of** (`gap >= 0.003 m`) the recessed glass panes + projecting stepped stone sills & teal tile spandrel panels (`painted-iron` / `copper` slot).\n' +
          '5. **0x8007 SDF Art Deco Frieze & Stone Coursing**: Geometric chevron/fluted frieze grooves along the upper entablature (`G.seam`/`G.stroke`) + clean travertine block courses (`G.courses`) + brass canopy rivets!\n' +
          'Call `write_file` in one clean pass, then `preview`, then `physics_check(xray=True, export_mjcf=True)` until `crossMaterialClips == 0` and `passed == True`!'
        : 'GENERATION 2 — ART DECO HERO DETAILS, SDS SCONCES & RESIDUAL CLOSURE:\n' +
          'Keep ALL boolean openings intact and `physicsScore >= 96`, `buried=0`, `crossMaterialClips=0`!\n' +
          'Add: (1) Pair of **Chaikin SDS (`limit=1`) frosted-glass & fluted-brass Art Deco wall torchere sconces** flanking the twin entrance doors, (2) sculpted **brass vertical entrance door push-bars** cleanly offset in front of the door glazing (`>= 3 mm` gap), (3) **stepped parapet coping ribs & side-wall speedlines**, (4) richer `0x8007` chevron frieze & plinth joint tooling. Verify `preview` + `physics_check(xray=True)` green before `finish`!';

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

    const agentRes = JSON.parse(fs.readFileSync(path.join(gWork, 'agent_result.json'), 'utf8'));
    if (!agentRes.ok) throw new Error(`Gen ${gen} Agent Sculptor failed`);

    const gExp = exportAndVerify(outBuild, gen);
    updateState((st) => {
      st.generations[gen].geometry = gExp.geometry;
      st.generations[gen].physics = gExp.physics;
      st.activeStage = `Gen ${gen}: Ideogram 4.6 (${quality} · ${size}px) Masked AVM Re-Projection + MoGe-2`;
    });

    await runCmd(
      'node',
      [
        path.join(COEVO, 'capture_and_paint.mjs'),
        '--glb', gExp.glbPath,
        '--out-dir', gViews,
        '--mode', 'faithful',
        '--rig', 'deco',
        '--painter', 'ideogram46',
        '--quality', quality,
        '--size', size,
        '--input-style', 'sketch',
        '--web-prefix', WEB_PREFIX,
        '--gen', String(gen),
        '--state', STATE_PATH,
      ],
      `Gen ${gen} · Ideogram 4.6 Masked AVM Re-Projection (${quality} · ${size}px) + MoGe-2`,
    );

    await runCmd(
      'python3',
      [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gViews, '--out-dir', gProps, '--max-proposals', '6'],
      `Gen ${gen} · Analyze MoGe-2 Residuals`,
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
        `Gen ${gen} · Zoomed Element Depth + Normal Guides`,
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
        '--atlas', atlasSize,
      ],
      `Gen ${gen} · Bake ${atlasSize}px Projected PBR + 0x8007 Atlas`,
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
        proposalsSheet: `/coevolution-deco/gen${gen}/proposals/proposals_sheet.png`,
        residualSheet: `/coevolution-deco/gen${gen}/proposals/residual_sheet.png`,
        elementGuidesSheet: fs.existsSync(path.join(gProps, 'element_guides_sheet.png'))
          ? `/coevolution-deco/gen${gen}/proposals/element_guides_sheet.png`
          : null,
      };
      g.proposals = gPropJson.proposals.map((p) => ({
        ...p,
        cropUrl: `/coevolution-deco/gen${gen}/proposals/${p.crop}`,
        guideStripUrl: p.guideStrip ? `/coevolution-deco/gen${gen}/proposals/${p.guideStrip}` : null,
        guideDepthUrl: p.guideDepth ? `/coevolution-deco/gen${gen}/proposals/${p.guideDepth}` : null,
        guideNormalUrl: p.guideNormal ? `/coevolution-deco/gen${gen}/proposals/${p.guideNormal}` : null,
        guideRgbUrl: p.guideRgb ? `/coevolution-deco/gen${gen}/proposals/${p.guideRgb}` : null,
      }));
      g.views = gPropJson.views.map((vm) => ({
        id: vm.id,
        label: vm.label,
        meanResidualDeg: vm.meanResidualDeg,
        highResidualPct: vm.highResidualPct,
        overhangPct: vm.overhangPct,
        clay: `/coevolution-deco/gen${gen}/views/${vm.id}_clay.png`,
        painted: `/coevolution-deco/gen${gen}/views/${vm.id}_klein.png`,
        mogeNormal: `/coevolution-deco/gen${gen}/views/${vm.id}_moge_normal.png`,
        mogeDepth: `/coevolution-deco/gen${gen}/views/${vm.id}_moge_depth.png`,
        residualHeat: `/coevolution-deco/gen${gen}/views/${vm.id}_residual_heat.png`,
      }));
      g.projected = {
        ...gBake,
        glbUrl: `/coevolution-deco/gen${gen}/projected/projected.glb`,
        albedoUrl: `/coevolution-deco/gen${gen}/projected/albedo.png`,
        normalUrl: `/coevolution-deco/gen${gen}/projected/normal.png`,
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
    st.activeStage = `Ideogram 4.6 (${quality} · ${size}px) Art Deco Co-Evolution Complete!`;
  });
  console.log('\n✅ Ideogram 4.6 Art Deco Co-Evolution complete!');
}

main().catch((err) => {
  console.error('\n❌ Ideogram 4.6 Co-Evolution error:', err);
  try {
    updateState((st) => {
      st.status = 'error';
      st.activeStage = `Error: ${err.message}`;
    });
  } catch {}
  process.exit(1);
});

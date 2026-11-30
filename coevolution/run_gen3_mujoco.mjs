#!/usr/bin/env node
/**
 * Gen 3 · MuJoCo 4.0 + CoACD Physics-Verified Sculptural Push
 *
 * 1. Attaches the already-computed MuJoCo 4.0 + CoACD physics audits for Gen 0, Gen 1, Gen 2
 *    into `public/coevolution/state.json` so the live Observatory shows their X-rays & clip counts immediately.
 * 2. Generates Zoomed Element Depth + Normal Guides for Gen 2's remaining residuals (window pediments,
 *    upper cornice crown, corner quoins, side elevations).
 * 3. Runs `agent_sculptor.py --mujoco` (Gen 3, openai/gpt-6.1-terra medium, 28 turns) with:
 *      - Gen 2's `proposals_sheet.png`, `residual_sheet.png`, `element_guides_sheet.png`,
 *      - Gen 2's `mujoco_xray.png` + exact 34 cross-material clip report,
 *      - Active `physics_check(xray=True, export_mjcf=True)` tool + hard MuJoCo PASS gate!
 *    Task: ELIMINATE ALL 34 cross-material clips (0 buried, 0 crossClips, physicsScore >= 96)
 *    AND push Gen 3 craft dramatically further:
 *      - Sculpted triangular stone window pediments + deeper console brackets on all 4 windows
 *      - Full 4-sided FWN cornice dentils (adding East & West sides!)
 *      - Wrought-iron decorative parapet roof cresting / balustrade around the crown
 *      - Articulated Chaikin SDS (`limit=1`) open-bore bronze door ring-knocker mounted on a
 *        `bored_collar` bracket with 4 mm clearance -> triggers & passes MuJoCo's CoACD Hinge Spin-Test!
 *      - Stepped plinth water-table cap & enriched `0x8007` details
 * 4. Exports Gen 3 -> runs full CoACD MuJoCo 4.0 audit + X-ray + MJCF -> AVM Autoregressive
 *    FLUX 3 Klein re-projection + MoGe-2 convergence check -> bakes 2048px PBR + 0x8007 atlas!
 */
import { execFileSync, spawn } from 'node:child_process';
import fs from 'node:fs';
import path from 'node:path';
import { COEVO_DIR as COEVO, REPO_ROOT as ROOT, resolveMujocoAudit, resolvePgmBin } from './paths.mjs';

const PUB = path.join(ROOT, 'public/coevolution');
const STATE_PATH = path.join(PUB, 'state.json');
const PGM_BIN = resolvePgmBin();
const MJ_AUDIT = resolveMujocoAudit();
const DOC_PATH = path.join(COEVO, 'workspace/recipes/site/coevolution/customs-pavilion.json');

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

function attachPhysicsToGen(st, genIdx) {
  const pPath = path.join(PUB, `gen${genIdx}/mujoco_audit.json`);
  if (!fs.existsSync(pPath)) return;
  const raw = JSON.parse(fs.readFileSync(pPath, 'utf8'));
  const d = Array.isArray(raw) ? raw[0] : raw;
  st.generations[genIdx].physics = {
    ...d,
    xrayUrl: `/coevolution/gen${genIdx}/mujoco_xray.png`,
    mjcfUrl: `/coevolution/gen${genIdx}/model.mjcf.xml`,
  };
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

  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', path.join(gPub, 'pgm_beauty_iso.png'), '--view', 'iso', '--pass', 'beauty', '--size', '768x768']);
  execFileSync(PGM_BIN, ['render', DOC_PATH, '--out', path.join(gPub, 'pgm_beauty_front.png'), '--yaw', '0', '--pitch', '10', '--pass', 'beauty', '--size', '768x768']);

  // Run full MuJoCo 4.0 + CoACD audit + X-ray + MJCF export!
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
  // 1. Attach existing MuJoCo audits to Gen 0, 1, 2 and append Gen 3 slot
  updateState((st) => {
    for (const i of [0, 1, 2]) attachPhysicsToGen(st, i);
    st.status = 'running';
    st.activeGen = 3;
    st.activeStage = 'Gen 3: Generating zoomed Element Depth/Normal guides for Gen 2 residuals';
    if (st.generations.length <= 3) {
      st.generations.push({
        gen: 3,
        label: 'Gen 3 · MuJoCo Zero-Clip + Hero Pediments, Cresting & SDS Knocker',
        status: 'running',
        geometry: null,
        physics: null,
        views: [],
        proposalsSummary: null,
        proposals: [],
        residualVsGen0Paint: null,
        projected: null,
        agentTurns: [],
        agentSummary: '',
      });
    } else {
      st.generations[3].status = 'running';
      st.generations[3].agentTurns = [];
    }
  });

  const gen2Views = path.join(PUB, 'gen2/views');
  const gen2Props = path.join(PUB, 'gen2/proposals');
  const gen2Xray = path.join(PUB, 'gen2/mujoco_xray.png');
  const gen2Phys = path.join(PUB, 'gen2/mujoco_audit.json');

  // 2. Generate Zoomed Element Depth + Normal guides for Gen 2's top 4 remaining residuals (skip if cached!)
  if (!fs.existsSync(path.join(gen2Props, 'element_guides_sheet.png'))) {
    await runCmd(
      'node',
      [
        path.join(COEVO, 'element_guides.mjs'),
        '--views-dir', gen2Views,
        '--proposals-dir', gen2Props,
        '--gen', '2',
        '--max-guides', '4',
        '--state', STATE_PATH,
      ],
      'Gen 2 -> 3 · Generate Zoomed Element Depth + Normal Guides',
    );
  } else {
    console.log('\n▶ Reusing cached Gen 2 -> 3 Zoomed Element Depth + Normal Guides ($0 extra fal cost!)');
  }

  // 3. Launch Terra with FULL MuJoCo 4.0 + CoACD physics gate + aggressive Gen 3 architectural push!
  const gen3Pub = path.join(PUB, 'gen3');
  const gen3Views = path.join(gen3Pub, 'views');
  const gen3Props = path.join(gen3Pub, 'proposals');
  const gen3Proj = path.join(gen3Pub, 'projected');
  const gen3Work = path.join(COEVO, 'workspace/gen3_agent');
  const gen2Build = path.join(COEVO, 'gen2_pavilion.py');
  const gen3Build = path.join(COEVO, 'gen3_pavilion.py');
  fs.mkdirSync(gen3Pub, { recursive: true });

  const focusNote =
    'GENERATION 3 — MUJOCO 4.0 + COACD ZERO-CLIP CONSTRUCTION + HERO ARCHITECTURAL PUSH:\n' +
    'You MUST achieve BOTH (A) 100% real physical construction in MuJoCo 4.0 (`buried=0`, `crossMaterialClips=0`, `physicsScore >= 96`, `passed=True`) AND (B) bold, unmistakable Gen-3 sculptural upgrades:\n' +
    '1. **FIX ALL 34 MUJOCO CROSS-MATERIAL CLIPS** (shown in orange on the attached Gen-2 X-ray!):\n' +
    '   - Replace `g.sash_window(...)` (whose iron muntins clip 8 mm through its single glass slab) with a clean custom `build_clean_sash_window(...)` helper where the outer iron frame + 2x2 muntin bars sit cleanly IN FRONT OF a recessed glass backing pane (`gap >= 0.003 m` in Y/X between iron muntins and glass, so iron & glass NEVER intersect!).\n' +
    '   - Replace `g.panelled_door(...)` (whose rear bronze handle `front-door-lev-b` pokes 9 mm into `front-wall`) with a clean custom front-seated panelled entrance door assembly (moulded limestone doorway frame + recessed dark timber double-leaf door with raised bevelled stiles/rails/panels + front-only bronze escutcheon plate, zero hardware poking into the masonry wall!).\n' +
    '2. **ADD ARTICULATED OPEN-BORE SDS BRONZE DOOR RING-KNOCKER (`door-knocker-ring`)** — triggers MuJoCo CoACD Hinge Spin-Test!:\n' +
    '   - Mount a sculpted bronze backplate + `bored_collar` (or open ring-lug bracket) on the front door leaf, and hang a Chaikin SDS (`limit=1`) open-bore torus/ring named `door-knocker-ring` (outer_r=0.055, tube_r=0.011, using `g.annulus` + `g.subdivide(..., limit=1, limit_normals=1)`) hanging cleanly in front of the door with **1.5–2.2 mm air gap** (`<= 3 mm` so `pgm audit` keeps `components=1`, yet `> 0 mm` so MuJoCo spins it freely with zero collision!).\n' +
    '3. **HERO GEN-3 ARCHITECTURAL UPGRADES** answering Gen 2 remaining MoGe-2 residuals (`P01..P06`):\n' +
    '   - **Sculpted triangular stone window pediments** (two bevelled raking cornice slopes separated by `BUTT = 0.0005` at the apex + central carved keystone seated with `BUTT` gap so `selfIntersecting == 0`!) crowning the 2 front windows AND moulded hoods on both side windows!\n' +
    '   - **Full 4-sided cornice dentil brackets** (add East & West side dentils matching front & rear!).\n' +
    '   - **Wrought-iron decorative parapet roof cresting / balustrade** (slim vertical iron posts + segmented top rail between posts with `BUTT = 0.0005` end gaps so `selfIntersecting == 0` and zero corner overlap!).\n' +
    '   - **Richer Chaikin SDS (`limit=1`) entrance lantern sconces** (flared copper hoods + turned SDS glass globes + scrolled wall brackets seated cleanly with `BUTT = 0.0005` and zero clip against the wall or awning!).\n' +
    '   - **Stepped plinth water-table cap** + enriched `0x8007` details (ashlar courses on all 4 walls, `OCTROI` bronze lettering + rivets, plinth tooling).\n' +
    'IMPORTANT: Call `preview` right after your first `write_file`, fix any `selfIntersecting` or `components > 1` IMMEDIATELY using `BUTT = 0.0005` clearances, then call `physics_check(xray=True, export_mjcf=True)` and verify `crossMaterialClips == 0`, `buriedOrDuplicate == 0`, and `passed == True` before calling `finish`!';

  await runCmd(
    'python3',
    [
      path.join(COEVO, 'agent_sculptor.py'),
      '--seed-build', gen2Build,
      '--out-build', gen3Build,
      '--proposals-dir', gen2Props,
      '--work-dir', gen3Work,
      '--public-dir', gen3Pub,
      '--state', STATE_PATH,
      '--gen', '3',
      '--model', 'terra',
      '--max-turns', '32',
      '--mujoco',
      '--prev-xray', gen2Xray,
      '--prev-physics', gen2Phys,
      '--focus-note', focusNote,
    ],
    'Gen 3 · Agent Sculptor (Terra + MuJoCo 4.0 CoACD Physics Gate)',
  );

  const agentRes = JSON.parse(fs.readFileSync(path.join(gen3Work, 'agent_result.json'), 'utf8'));
  if (!agentRes.ok) {
    throw new Error(`Gen 3 Agent Sculptor failed to produce a valid build`);
  }

  // 4. Export Gen 3 + Full MuJoCo 4.0 CoACD Audit
  const g3Exp = exportAndVerify(gen3Build, 3);
  updateState((st) => {
    st.generations[3].geometry = g3Exp.geometry;
    st.generations[3].physics = g3Exp.physics;
    st.activeStage = 'Gen 3: Painting AVM Autoregressive FLUX 3 Klein Pass + MoGe-2 Convergence Check';
  });

  // 5. AVM Autoregressive FLUX 3 Klein Pass + MoGe-2 on Gen 3
  await runCmd(
    'node',
    [
      path.join(COEVO, 'capture_and_paint.mjs'),
      '--glb', g3Exp.glbPath,
      '--out-dir', gen3Views,
      '--mode', 'faithful',
      '--gen', '3',
      '--state', STATE_PATH,
    ],
    'Gen 3 · AVM Autoregressive FLUX 3 Klein + MoGe-2 Verification',
  );

  await runCmd(
    'python3',
    [path.join(COEVO, 'discover_proposals.py'), '--views-dir', gen3Views, '--out-dir', gen3Props, '--max-proposals', '6'],
    'Gen 3 · Measure Final MoGe-2 Residual Convergence',
  );
  const g3PropJson = JSON.parse(fs.readFileSync(path.join(gen3Props, 'proposals.json'), 'utf8'));

  const g3BakeOut = await runCmd(
    'python3',
    [
      path.join(COEVO, 'bake_generation.py'),
      '--glb', g3Exp.glbPath,
      '--views-dir', gen3Views,
      '--details', g3Exp.detPath,
      '--out-dir', gen3Proj,
      '--atlas', '2048',
    ],
    'Gen 3 · Bake 2048px Projected PBR + 0x8007 Fused Atlas',
  );
  const g3Bake = JSON.parse(g3BakeOut.trim().split('\n').pop());

  updateState((st) => {
    const g = st.generations[3];
    g.proposalsSummary = {
      meanResidualDeg: g3PropJson.meanResidualDeg,
      highResidualPct: g3PropJson.highResidualPct,
      overhangPct: g3PropJson.overhangPct,
      tier1Count: g3PropJson.tier1Count,
      tier2Count: g3PropJson.tier2Count,
      proposalsSheet: '/coevolution/gen3/proposals/proposals_sheet.png',
      residualSheet: '/coevolution/gen3/proposals/residual_sheet.png',
    };
    g.proposals = g3PropJson.proposals.map((p) => ({
      ...p,
      cropUrl: `/coevolution/gen3/proposals/${p.crop}`,
    }));
    g.views = g3PropJson.views.map((vm) => ({
      id: vm.id,
      label: vm.label,
      meanResidualDeg: vm.meanResidualDeg,
      highResidualPct: vm.highResidualPct,
      overhangPct: vm.overhangPct,
      clay: `/coevolution/gen3/views/${vm.id}_clay.png`,
      painted: `/coevolution/gen3/views/${vm.id}_klein.png`,
      mogeNormal: `/coevolution/gen3/views/${vm.id}_moge_normal.png`,
      mogeDepth: `/coevolution/gen3/views/${vm.id}_moge_depth.png`,
      residualHeat: `/coevolution/gen3/views/${vm.id}_residual_heat.png`,
    }));
    g.projected = {
      ...g3Bake,
      glbUrl: '/coevolution/gen3/projected/projected.glb',
      albedoUrl: '/coevolution/gen3/projected/albedo.png',
      normalUrl: '/coevolution/gen3/projected/normal.png',
    };
    g.status = 'complete';
    st.status = 'complete';
    st.activeStage = `Gen 3 Complete — MuJoCo ${g3Exp.physics.physicsScore}/100 (${g3Exp.physics.crossMaterialClips} clips) · MoGe-2 Δθ ${g3PropJson.meanResidualDeg}°`;
  });

  console.log('\n✅ Gen 3 + MuJoCo 4.0 CoACD complete!');
}

main().catch((err) => {
  console.error('\n❌ Gen 3 error:', err);
  try {
    updateState((st) => {
      st.status = 'error';
      st.activeStage = `Gen 3 Error: ${err.message}`;
    });
  } catch {}
  process.exit(1);
});

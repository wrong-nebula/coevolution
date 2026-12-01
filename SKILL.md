---
name: coevolution
description: Use Co-Evolution for bidirectional paint-to-geometry 3D architecture — InstanceRecon N=4 colored TSDF visual hull extraction, local Meta SAM 3 semantic proposal discovery, calibrated MapAnything metric depth, MuJoCo structural support audits, and multi-view MRF+Poisson UV baking.
---

# Co-Evolution Agent Skill

Use this skill whenever the user asks to "use coevolution", extract 3D architectural overhangs/proposals from calibrated multi-view images, run InstanceRecon N=4 colored TSDF carving, or evolve a coarse 3D blockout from painted views.

## Step 1: Bootstrap & Diagnose (`$0`)

If Co-Evolution is not cloned yet:
```bash
git clone https://github.com/wrong-nebula/coevolution.git
cd coevolution
pip install -r requirements.txt
```

Always start by checking available local backends and running the fast CPU test & benchmark suites:
```bash
python3 coevolution/cli.py doctor
python3 coevolution/cli.py test
python3 coevolution/cli.py bench
```

## Step 2: Pick the Right Workflow

### A. Extract Clean 3D Overhangs & Semantic Proposals from Calibrated Views (`$0`)
Given a `<views_dir>` containing `views.json`, painted RGB views, and G-buffer depth/position files:

```bash
# Optional (recommended when sam3CheckpointPresent is true in `doctor`):
python3 coevolution/cli.py sam3 \
  --views-dir <views_dir> \
  --out <out_dir>/sam3_masks.npz

# 1. N=4 colored TSDF + 5 cm shifted-seam visual hull extraction
python3 coevolution/cli.py hull \
  --views-dir <views_dir> \
  --out-dir <out_dir>/vh \
  --sam3-masks <out_dir>/sam3_masks.npz   # omit if SAM 3 checkpoint unavailable

# 2. Grounded 3D sculpting proposals (proposals.json + contact sheet)
python3 coevolution/cli.py proposals \
  --views-dir <views_dir> \
  --out-dir <out_dir>/proposals \
  --sam3-masks <out_dir>/sam3_masks.npz   # omit if SAM 3 checkpoint unavailable
```

Read `<out_dir>/vh/visual_hull.json` (look at `overhangs`, `refined_overhangs`, `coloring.separability`, and `concavities`) and `<out_dir>/proposals/proposals.json`.

### B. Full `$0` Offline v3 Perception + Sculpting Guides + Optional Bake
Requires MapAnything venv (`bash coevolution/setup_mapanything_env.sh` if `mapanythingVenvPresent` is false, or pass `--skip-depth` if depth maps already exist):
```bash
python3 coevolution/cli.py offline-v3 \
  --views-dir <views_dir> \
  --out-dir <out_dir>/v3 \
  --glb <optional_blockout.glb>
```

### C. Direct Python Integration (Importable Module)
To embed InstanceRecon N=4 coloring + TSDF carving inside another Python project without invoking subprocesses, import from `coevolution/instancerecon_volumes.py`:
- `extract_multiview_instances`
- `solve_volume_coloring` (exact SciPy HiGHS MILP)
- `fuse_colored_tsdf`
- `refine_shifted_seam_tsdf`
- `run_instancerecon_visual_hull`

### D. Stage 3 Blender 5.x → Marso 4K PBR Handoff & `$0` Guard Verification
Given a watertight Stage 2 `.blend` asset (with optional `Glass` collection):
```bash
# 0. $0 Stage-2 watertight + cross-material poke-through gate
python3 coevolution/cli.py stage2-audit --blend <stage2.blend> --max-poke-throughs 0

# 1. $0 local preflight (interior culling + xatlas_dual_vis + 2K semantic & PBR mask bake)
python3 coevolution/cli.py marso-handoff \
  --blend <stage2.blend> --out-dir <out_dir>/stage3_4k \
  --prompt "<craft material prompt>" --dry-run

# 2. Full live Marso 4K PBR retexture + semantic albedo & PBR drift guards + marso_qa_report.json
python3 coevolution/cli.py marso-handoff \
  --blend <stage2.blend> --out-dir <out_dir>/stage3_4k \
  --prompt "<craft material prompt>"

# 3. Re-tune/re-apply drift guards on saved marso_*_raw.png at $0 API cost
python3 coevolution/cli.py reapply-guard --out-dir <out_dir>/stage3_4k
```

### E. Guarded Paid Generational Sculpting Loop
Only run paid multi-view painting or LLM mesh sculpting when the user explicitly requests paid API generation and provides `FAL_KEY` / `OPENROUTER_API_KEY`:
```bash
node coevolution/run_coevolution_v3.mjs --allow-paid-paint
```

## Non-Negotiable Rules

1. **Default to `$0` offline stages** until the user explicitly authorizes paid API calls.
2. **Preserve the whole-building SAM 3 FP guard:** never exceed `max_non_structural_area_frac=0.24` or remove the `>75% geo_mask` mask filter.
3. **Check `coloring.separability`** in `visual_hull.json` — healthy runs achieve `>= 0.99` with `0` false concavities.
4. **Coordinate system:** Python geometry/voxels are **Z-up**; Three.js exports are **Y-up** (`bbox_*_yup`).
5. **Texturing-only requests:** If the user only needs multi-view PBR texture baking onto an already-finished mesh, point them to [`wrong-nebula/potemkin3D`](https://github.com/wrong-nebula/potemkin3D).

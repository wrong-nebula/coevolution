#!/usr/bin/env python3
"""OpenRouter Bidirectional Co-Evolution Modeling Agent ("Workmanship of Certainty").

Uses `google/gemini-4-carbon` (effort=medium) or `openai/gpt-6.1-terra` (effort=medium)
via OpenRouter's chat completions API with typed procgen tools:
  - read_file, edit_file, write_file, lookup_helper
  - preview (runs Python builder -> pgm check --intersections, pgm audit --dangling,
    pgm sweep -> exports .emesh -> renders 2x2 contact sheet via pgm render!)
  - render (extra angle or wire-cage inspection)
  - finish (enforces strict zero-defect Certainty Gate: 0 open, 0 self-intersections, 0 dangling!)

Streams EVERY turn, preview image, verification receipt, and diff live into `state.json`
so the browser Observatory displays the agent sculpting in real time.
"""
from __future__ import annotations

import argparse
import base64
import difflib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from PIL import Image, ImageDraw

_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_mujoco_audit, resolve_pgm_bin, resolve_procgen_recipes

RECIPES_DIR = resolve_procgen_recipes()
PROCGEN_ROOT = RECIPES_DIR.parent
PGM_BIN = Path(os.environ["PGBENCH_PGM"]) if os.environ.get("PGBENCH_PGM") and not os.environ.get("PGM_BIN") else resolve_pgm_bin()
MUJOCO_AUDIT = resolve_mujoco_audit()
BELL_TEST = Path(__file__).resolve().parent / "mujoco_bell_test.py"

MUJOCO_SYSTEM_ADDON = """
### Physical Realism & MuJoCo 4.0 + CoACD Verification (ACTIVE — NON-NEGOTIABLE)
Passing `pgm check` only checks same-material self-intersections; **MuJoCo 4.0 + CoACD** checks real cross-material solid interpenetration, gravity settling, overturning safety, and kinematic joint clearance!
- **Goal**: `physicsScore >= 96/100`, `passed = True`, `buriedOrDuplicate = 0`, `crossMaterialClips = 0`, `sameMaterialClips = 0`, `tilt < 1.0 deg`, `SF >= 1.5`.
- **Common cross-material clip traps to ELIMINATE**:
  1. Never let iron mullions/transoms pass THROUGH a single monolithic glass pane! Instead, either place individual separate glass sub-panes inside each muntin grid cell (with 1–2 mm clearance from muntins/rails), OR recess the glass pane cleanly behind the muntin lattice (`y_glass` offset by `> muntin_depth/2 + glass_thick/2 + 0.002`) so iron and glass have ZERO solid overlap!
  2. Never let rear door hardware (back-side handles/escutcheons from `panelled_door`) poke into a solid masonry wall! Either build an explicit clean entrance door assembly with front-only hardware (or frame a true masonry doorway recess with jambs + lintel + recessed back panel so nothing ever pokes into solid limestone!).
  3. For any articulated/rotating hardware (e.g. a bronze `door-knocker-ring` / hinged ring on the front door), build it with real open-bore clearance (`3–6 mm` gap between ring and bracket/wall) using `kitparts.bored_collar` or `g.annulus` + Chaikin SDS `limit=1` so MuJoCo's CoACD hinge spin-test passes with free rotation and zero jamming!
- Call `physics_check(xray=True, export_mjcf=True)` before `finish` — inspect the X-ray collision overlay (magenta = buried, orange = cross-material clip, green `+` = CoM) and iterate until `crossMaterialClips == 0` and `buriedOrDuplicate == 0`!
"""

PHYSICS_TOOL = {
    "type": "function",
    "function": {
        "name": "physics_check",
        "description": "Run full MuJoCo 4.0 + CoACD concave-exact physical verification: cross-material/buried solid overlap detection, real material mass (kg), gravity settling, overturning safety factor, CoACD hinge spin-test (for rings/knockers/sheaves/wheels), X-ray collision overlay PNG, and MJCF XML export.",
        "parameters": {
            "type": "object",
            "properties": {
                "xray": {"type": "boolean", "description": "Render and inspect the X-ray collision PNG (magenta=buried, orange=cross-clip, green+=CoM)"},
                "export_mjcf": {"type": "boolean", "description": "Export MuJoCo MJCF XML"},
            },
        },
    },
}

MODELS = {
    "carbon": ("google/gemini-4-carbon", "medium"),
    "terra": ("openai/gpt-6.1-terra", "medium"),
}

SYSTEM_PROMPT = """You are an expert procedural architectural modeler executing the "Workmanship of Certainty" half of a Bidirectional Paint-to-Geometry Co-Evolution loop (David Pye + Gottfried Semper).

Potemkin painted the previous generation's bare blockout with FLUX 3 Klein, and MoGe-2 measured the 3D normal residuals and silhouette overhangs where the painter invented real sculptural form, relief, cladding, and ornament.
Your job is to upgrade `build.py` (a `procgen` `kitlib` Python module) so that the **3D geometry and `0x8007` SDF surface details rise to meet the painter's inventions** while remaining 100% parametric, watertight, zero-self-intersection, and contact-audited!

### Coordinate Frame & Kitlib Rules (CRITICAL)
- **Z is UP** (`z = 0` is ground), **`-Y` is FRONT**, **`+Y` is BACK**, **`-X` is LEFT/WEST**, **`+X` is RIGHT/EAST**. Units: metres.
- **0.5 mm Butt-Clearance Invariant (`BUTT = 0.0005`)**: Adjacent solids MUST NOT overlap (or `pgm check --intersections` fails when baked in the same material slot) and MUST sit within `0.5 mm .. 2.5 mm` of their supporting surface (or `pgm audit --dangling` fails!).
- **Symbolic `X` expressions**: `W = C("width")`, `D = C("depth")`, `H = C("height")`. NEVER use Python `if`/`min`/`max`/`abs`/`math.*` on `X`! Use `kitlib` `mn`, `mx`, `absx`, `sin`, `cos`, `sqrt`, `iff`. Always use `g.let(name, expr)` for shared derived values.
- **Two-Tier Pye / Semper Routing**:
  1. **TIER 1 (`0x8007` SDF Surface Details — zero extra triangles!)**:
     Apply **AFTER** `g.box`/`g.subdivide`/`g.chamfer` (mesh rebuilders drop upstream details):
     - Ashlar stone courses on walls: `g.courses("fr_c", at=[0, -D2 - 0.02, z_body + body_h*0.5], r=[90, 0, 0], size=[W - 0.6, body_h - 0.1], course=0.38, block=0.76)` then `g.seam("front_wall_d", "front_wall", "fr_c", width=0.012, depth=0.005, reach=0.25)`! (Check curve plane orientation with `r=[90,0,0]` for `-Y`/`+Y` walls and `r=[90,0,90]` for `-X`/`+X` walls!)
     - Rivet rows & bolts: `g.guide("riv_line", p0, p1)` -> `g.rivets(id, host, "riv_line", pitch=0.08, radius=0.009, height=0.005, reach=0.25)` or `g.fasteners(...)`.
     - Embossed inscriptions/plaques: `g.text(id, host, at=[x, y, z], text="OCTROI", size=0.18, direction=[1, 0, 0], profile="bead", height=0.006, slot="bronze", reach=0.25)` OR `from kittype import sign_board, inscribe`! (Note: `g.text` `at` is vertical mid-cap-height, and its projection finds the nearest face within `reach=0.25`!)
  2. **TIER 2 (Real 3D Watertight Geometry — SDS + FWN + `kitlib_arch` + Semperian Cladding)**:
     - **Dressed Corner Quoins (`kitlib_arch`)**: `g.corner_quoins("quoins", W, D, body_h, z_base=z_body, slot="limestone", gap=BUTT)` — verified 1-line helper! (Use `lookup_helper("corner_quoins")` to check exact signature!)
     - **Stepped Window Surrounds & Sashes (`kitlib_arch`)**: `g.window_surround(...)`, `g.sash_window(...)`, `g.louvred_lantern(...)`, `g.panelled_door(...)`, `g.box_on(...)`! ALWAYS inspect exact signatures with `lookup_helper` before calling!
     - **Semperian Cantilevered Entrance Awning / Canopy (`patch` + `thickness` or sloped curved ribs + scalloped valance + iron scroll brackets)**:
       Build a projecting awning over the front doorway (`y < -D2`, e.g. projecting `0.95 m` forward with curved/sloped canopy profile in `"canvas"` or `"copper"` slot, supported by paired wrought-iron diagonal/curved scroll brackets seated cleanly against the front wall at `y = -D2 - BUTT`!).
     - **OpenSubdiv Chaikin SDS (`limit=1, limit_normals=1`) for sculptural lanterns, finials, carved keystones & brackets**:
       `g.n("raw", "cylinder", radius=0.11, height=0.26, sides=12, cap="quad")` -> `g.crease("cr", "raw", sharpness=2.4, min_angle=35)` -> `g.subdivide("lantern_globe", "cr", levels=2, creaseMethod="chaikin", limit=1, limit_normals=1, lodLevels=[2, 1, 0])`!
     - **FWN Machined/Dressed Cornice Brackets (Dentils / Corbels)**: `g.chamfer(..., width=0.012, segments=2, profile=0.5, clampOverlap=1)` -> `g.smooth(..., angle=55, weighting="areaSq")`, arrayed along the cornice underside with `g.array(...)`.

### Workflow (BE FAST & DECISIVE)
1. Call `read_file` on `build.py` and `lookup_helper` in ONE batched turn for the helpers you want (`corner_quoins`, `window_surround`, `sash_window`, `louvred_lantern`, `panelled_door`).
2. Use `write_file` to write the complete upgraded `build.py` in **ONE** clean pass (keep `OUT_ROOT` and `kit.module("customs-pavilion", ...)` intact!), then call `preview` immediately! Do NOT drip-feed 8 tiny `edit_file` calls before your first `preview`.
3. Fix any `pgm check` / `pgm audit` / `pgm sweep` or visual issues shown in `preview`, verify 100% green (`valid=True`), and call `finish`!
"""

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read `build.py` (or a snippet of a procgen recipe helper).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Use 'build.py' for the active builder"},
                    "offset": {"type": "integer"},
                    "limit": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Overwrite `build.py` completely with upgraded Python code.",
            "parameters": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                },
                "required": ["content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique string in `build.py`.",
            "parameters": {
                "type": "object",
                "properties": {
                    "old": {"type": "string"},
                    "new": {"type": "string"},
                },
                "required": ["old", "new"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_helper",
            "description": "Search procgen's kitlib/kitlib_arch/kitparts/kittype helpers by keyword and return exact Python function signatures and docstrings.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "preview",
            "description": "Run `build.py`, verify with `pgm check --intersections`, `pgm audit --dangling`, `pgm sweep`, count `0x8007` details & SDS cages, and render a 2x2 contact sheet (front-iso beauty, opposite beauty, front-ortho clay, wireframe/parts).",
            "parameters": {
                "type": "object",
                "properties": {
                    "wire_cage": {"type": "boolean", "description": "Overlay SDS wire cages on iso view"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Complete this co-evolution generation once `preview` passes all checks (check, audit, sweep).",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "Concise bullet summary of Tier 1 (0x8007) and Tier 2 (3D/SDS/Semperian) features synthesized."},
                },
                "required": ["summary"],
            },
        },
    },
]


def load_openrouter_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PGBENCH_OPENROUTER_KEY")
    if k:
        return k.strip()
    p = Path.home() / ".config" / "pgbench" / "openrouter.key"
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("OpenRouter key not found in OPENROUTER_API_KEY or ~/.config/pgbench/openrouter.key")


def img_to_data_url(path: Path, max_side: int = 1024) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    import io
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}"


def lookup_helpers(query: str) -> str:
    q = query.lower().strip()
    hits = []
    for fname in ("kitlib.py", "kitlib_arch.py", "kitparts.py", "kittype.py", "kitlib_masonry.py", "kitlib_ornament.py"):
        fpath = RECIPES_DIR / fname
        if not fpath.exists():
            continue
        lines = fpath.read_text().splitlines()
        for i, line in enumerate(lines):
            if line.lstrip().startswith("def ") and q in line.lower():
                block = "\n".join(lines[i : min(len(lines), i + 18)])
                hits.append(f"=== {fname}:{i+1} ===\n{block}")
            elif q in line.lower() and len(hits) < 4 and "def " in "\n".join(lines[max(0, i-3):i+1]):
                pass
    if not hits:
        # Fallback grep across helper files
        for fname in ("kitlib_arch.py", "kitparts.py", "kittype.py", "kitlib.py"):
            fpath = RECIPES_DIR / fname
            if not fpath.exists():
                continue
            for i, line in enumerate(fpath.read_text().splitlines()):
                if q in line.lower():
                    hits.append(f"{fname}:{i+1}: {line.strip()}")
                    if len(hits) >= 24:
                        break
    return "\n\n".join(hits[:10]) if hits else f"No helpers matching '{query}'."


def run_pgm(*args) -> dict:
    p = subprocess.run([str(PGM_BIN), *map(str, args)], capture_output=True, text=True, timeout=120)
    out = (p.stdout + "\n" + p.stderr).strip()
    for line in reversed(out.splitlines()):
        line = line.strip()
        if line.startswith("{") and line.endswith("}"):
            try:
                return json.loads(line)
            except Exception:
                pass
    return {"passed": False, "error": out[-800:]}


def make_contact_sheet(doc_path: Path, out_dir: Path, wire_cage: bool = False) -> Path | None:
    views = [
        ("iso_beauty", ["--view", "iso", "--pass", "beauty", *(["--wire-cage"] if wire_cage else [])]),
        ("front_beauty", ["--yaw", "0", "--pitch", "12", "--pass", "beauty"]),
        ("opp_beauty", ["--view", "opposite", "--pass", "beauty"]),
        ("front_clay", ["--yaw", "-22", "--pitch", "14", "--pass", "clay"]),
    ]
    imgs = []
    for name, flags in views:
        p = out_dir / f"pv_{name}.png"
        if p.exists():
            p.unlink()
        run_pgm("render", doc_path, "--out", p, "--size", "512x512", *flags)
        if p.exists():
            imgs.append((name, Image.open(p).convert("RGB")))
    if not imgs:
        return None
    sheet = Image.new("RGB", (1024, 1024), (20, 22, 26))
    draw = ImageDraw.Draw(sheet)
    coords = [(0, 0), (512, 0), (0, 512), (512, 512)]
    for (name, im), (ox, oy) in zip(imgs, coords):
        sheet.paste(im.resize((512, 512), Image.Resampling.LANCZOS), (ox, oy))
        draw.rectangle([ox, oy, ox + 170, oy + 22], fill=(16, 18, 22))
        draw.text((ox + 6, oy + 4), name, fill=(235, 238, 242))
    out_png = out_dir / "contact_sheet.png"
    sheet.save(out_png)
    return out_png


def call_openrouter(api_key: str, model_id: str, effort: str, messages: list, tools: list) -> dict:
    payload = {
        "model": model_id,
        "messages": messages,
        "tools": tools,
        "tool_choice": "auto",
        "max_tokens": 8192,
        "reasoning": {"effort": effort},
    }
    last_err = None
    for attempt in range(1, 3):
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://potemkin3d.local/coevolution",
                "X-Title": "Bidirectional Co-Evolution Sculptor",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=240) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            print(f"    [retry {attempt}/2 after {type(e).__name__}: {e}]")
            time.sleep(3)
    raise last_err


def run_group(cmd: list[str], timeout: float) -> subprocess.CompletedProcess:
    """subprocess.run that also kills grandchildren on timeout. `uv run` does not pass the kill on to the
    Python it launched, so a plain timeout left MuJoCo/CoACD simulations running and starving the machine."""
    import signal

    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
    try:
        out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        out, err = proc.communicate()
        raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
    return subprocess.CompletedProcess(cmd, proc.returncode, out, err)


def run_mujoco_audit(doc_path: Path, fast: bool = False, xray_out: Path | None = None, mjcf_out: Path | None = None) -> dict:
    cmd = [
        "uv", "run", "--with", "mujoco", "--with", "numpy", "--with", "coacd", "--with", "pillow",
        "python3", str(MUJOCO_AUDIT), str(doc_path),
    ]
    if fast:
        cmd.append("--fast")
    if xray_out is not None:
        cmd.extend(["--render-collisions", str(xray_out)])
    if mjcf_out is not None:
        cmd.extend(["--export-mjcf", str(mjcf_out)])
    try:
        p = run_group(cmd, timeout=180)
    except subprocess.TimeoutExpired:
        return {"passed": False, "error": "MuJoCo audit timed out after 180 s"}
    out = (p.stdout or "").strip()
    try:
        data = json.loads(out)
        res = data[0] if isinstance(data, list) else data
    except Exception:
        return {"passed": False, "error": (p.stderr or out)[-800:]}
    # Upgrade #7: Also run CoACD Articulated Belfry Bell / Mechanism Hinge Swing Test on full physics checks!
    if not fast and BELL_TEST.exists() and not res.get("spinTest"):
        try:
            bp = run_group(
                ["uv", "run", "--with", "mujoco", "--with", "numpy", "--with", "coacd", "--with", "pillow",
                 "python3", str(BELL_TEST), str(doc_path)],
                timeout=90,
            )
            bres = json.loads((bp.stdout or "").strip().splitlines()[-1])
            if bres.get("part"):
                res["spinTest"] = bres
        except Exception:
            pass
    return res


def run_bison_gate(
    api_key: str,
    contact_sheet: Path,
    brief_short: str,
    landmark_path: Path | None = None,
) -> dict | None:
    """Calibrated `baseten/bison-1` visual quality & defect check via OpenRouter `/api/alpha/decisions`."""
    try:
        from bison_gate import evaluate_sculptor_sheet

        return evaluate_sculptor_sheet(
            contact_sheet,
            brief_short,
            landmark_path=landmark_path,
            api_key=api_key,
        )
    except Exception:
        return None


# Backwards-compatible alias
run_drex_gate = run_bison_gate


def make_target_comparison_strip(target_v0: Path, doc_path: Path, out_path: Path) -> Path | None:
    """Upgrade #5: Side-by-side pixel-comparable strip [Painted Target v0 | Candidate pgm Beauty v0]."""
    if not target_v0.exists():
        return None
    cand_p = out_path.parent / "pv_target_match.png"
    if cand_p.exists():
        cand_p.unlink()
    run_pgm("render", doc_path, "--out", cand_p, "--yaw", "37", "--pitch", "18", "--pass", "beauty", "--size", "512x512")
    if not cand_p.exists():
        return None
    t_im = Image.open(target_v0).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    c_im = Image.open(cand_p).convert("RGB").resize((512, 512), Image.Resampling.LANCZOS)
    strip = Image.new("RGB", (1032, 540), (16, 18, 22))
    strip.paste(t_im, (0, 28))
    strip.paste(c_im, (520, 28))
    dr = ImageDraw.Draw(strip)
    dr.text((8, 6), "TARGET PAINT (Seedream 5.5 v0) — Match silhouette, overhangs, bell & craft", fill=(34, 211, 238))
    dr.text((528, 6), "YOUR CURRENT CANDIDATE (pgm Beauty matched angle)", fill=(251, 191, 36))
    strip.save(out_path)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed-build", required=True, help="Previous generation build.py")
    ap.add_argument("--out-build", required=True, help="Output upgraded build.py")
    ap.add_argument("--proposals-dir", required=True, help="Directory with proposals.json & visual sheets")
    ap.add_argument("--work-dir", required=True, help="Scratch dir for previews & workspace")
    ap.add_argument("--public-dir", required=True, help="Public web dir for live Observatory previews")
    ap.add_argument("--state", required=True, help="Path to public/coevolution/state.json")
    ap.add_argument("--gen", type=int, required=True)
    ap.add_argument("--model", choices=["carbon", "terra"], default="terra")
    ap.add_argument("--max-turns", type=int, default=28)
    ap.add_argument("--max-cost-usd", type=float, default=0.0, help="stop after the turn that reaches this OpenRouter spend (0 = no cap); keeps the last valid build")
    ap.add_argument("--focus-note", default="")
    ap.add_argument("--mujoco", action="store_true", help="Enable MuJoCo 4.0 + CoACD physics tool & gating")
    ap.add_argument("--prev-xray", default="", help="Optional previous generation mujoco_xray.png to show agent")
    ap.add_argument("--prev-physics", default="", help="Optional previous generation mujoco_audit.json summary")
    ap.add_argument("--doc-rel", default="workspace/recipes/site/coevolution/customs-pavilion.json", help="Relative path from build_py dir to output doc JSON")
    ap.add_argument("--web-prefix", default="/coevolution", help="URL prefix for Observatory assets")
    ap.add_argument("--target-v0", default="", help="Optional painted v0 image for Upgrade #5 live Target-vs-Candidate preview comparison")
    args = ap.parse_args()
    web_prefix = args.web_prefix.rstrip("/")
    target_v0_path = Path(args.target_v0) if args.target_v0 else None

    api_key = load_openrouter_key()
    model_id, effort = MODELS[args.model]
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    pub_dir = Path(args.public_dir)
    pub_dir.mkdir(parents=True, exist_ok=True)
    prop_dir = Path(args.proposals_dir)
    state_path = Path(args.state)

    build_py = Path(args.out_build)
    seed_code = Path(args.seed_build).read_text()
    build_py.write_text(seed_code)
    doc_path = build_py.resolve().parent / args.doc_rel
    emesh_tmp = work_dir / "check.emesh"

    prop_data = json.loads((prop_dir / "proposals.json").read_text())
    views = prop_data.get("views") or []
    proposals_brief = []
    for p in prop_data.get("proposals", []):
        proposals_brief.append({
            "id": p["id"],
            "zone": p["zone"],
            "tier": p["tier"],
            "routing": p["routing"],
            "center_zup": p["center_zup"],
            "bbox_min_zup": p["bbox_min_zup"],
            "bbox_max_zup": p["bbox_max_zup"],
            "extent_m": p["extent_m"],
            "normal_zup": p["normal_zup"],
            "mean_residual_deg": p["mean_residual_deg"],
            "overhang_ratio": p["overhang_ratio"],
        })
        # v3: exact multi-view metric measurements (absent on v2 runs)
        ms = p.get("metricSpecs")
        if ms is not None:
            keys = ("protrusion_m", "recess_m", "width_m", "depth_m", "height_m", "z_base_m", "z_top_m", "clearance_above_ground_m",
                    "slope_deg", "multiview_conf", "p90_abs_delta_mm", "is_protrusion", "is_recess", "above_noise_floor", "resolvable_threshold_mm")
            proposals_brief[-1]["metricSpecs"] = {k: ms.get(k) for k in keys} if ms.get("measured") else {"measured": False, "multiview_conf": ms.get("multiview_conf")}

    metric_note = ""
    if any("metricSpecs" in b for b in proposals_brief):
        metric_note = (
            "### Metric specs (MapAnything multi-view metric depth, metres, procgen Z-up)\n"
            "Each proposal's `metricSpecs` was MEASURED in 3D across the calibrated views, not estimated from one image. "
            "Derive your `g.let(...)` datums directly from those numbers: `protrusion_m` / `recess_m` (distance along the wall normal), "
            "`width_m`, `height_m`, `z_base_m` (elevation of the underside), `clearance_above_ground_m`, and `slope_deg` for roof / bracket pitch. "
            "Example: `g.let('porch_proj', 0.62)`, `g.let('porch_w', 1.84)`, `g.let('porch_z', 2.31)`.\n"
            "TIER_2 proposals (|p90 delta| > 15 mm) must become real parametric kitlib CAD geometry at those dimensions (never displaced vertices). "
            "TIER_1 proposals (<= 15 mm) stay 0x8007 SDF details; the baker also folds their relief into the Metric POM height map. "
            "A proposal with `measured: false` or `multiview_conf` < 0.5 is unconfirmed single-view paint: do not build geometry for it. "
            "When `above_noise_floor` is false the displacement is smaller than `resolvable_threshold_mm` (3x this run's depth noise): "
            "treat its numbers as rough estimates, not measurements.\n\n"
        )

    def bump_state(fn):
        if not state_path.exists():
            return
        try:
            st = json.loads(state_path.read_text())
            fn(st)
            st["updatedAt"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            state_path.write_text(json.dumps(st, indent=2))
        except Exception:
            pass

    bump_state(lambda st: (
        st.__setitem__("activeStage", f"Gen {args.gen}: Sculpting upgraded geometry ({model_id} · {effort})"),
        st["generations"][args.gen].__setitem__("agentModel", f"{model_id} ({effort})"),
        st["generations"][args.gen].setdefault("agentTurns", []),
    ))

    # Prepare visual user prompt with annotated Proposal Sheet + Residual Sheet + top 4 crops
    user_parts = [
        {
            "type": "text",
            "text": (
                f"## Co-Evolution Generation {args.gen} Task\n"
                f"Previous generation mean MoGe-2 normal residual: **{prop_data['meanResidualDeg']}°** "
                f"(High-residual >25°: **{prop_data['highResidualPct']}%**, Silhouette overhang: **{prop_data['overhangPct']}%**).\n\n"
                f"### Discovered 3D Design Proposals (exact `procgen` Z-up coordinates)\n"
                f"```json\n{json.dumps(proposals_brief, indent=2)}\n```\n\n"
                f"{metric_note}"
                f"{args.focus_note}\n\n"
                f"### Visual Evidence Attached\n"
                f"1. `proposals_sheet.png`: All {len(views)} FLUX 3 Klein painted views with numbered 3D proposal boxes (Cyan = Tier 2 3D Geometry, Amber = Tier 1 0x8007 Relief).\n"
                f"2. `residual_sheet.png`: MoGe-2 normal residual heatmap (red/yellow = high interior relief, electric cyan = painted silhouette overhang).\n"
                f"3. `element_guides_sheet.png` + individual **Zoomed 4-Panel Element Sculpting Guides** (`[Gen-{args.gen-1} Clay | FLUX 3 Klein Target | Zoomed Depth Pass | Zoomed Normal Pass]`) — use the Depth Pass to read exact protrusion/recess thickness and overhang depth, and the Normal Pass to read bevel angles, curved slopes, brackets, and crisp edges!\n\n"
                f"### Requirements\n"
                f"- Synthesize **BOTH Tier 1 (`0x8007` SDF surface details) AND Tier 2 (real 3D watertight geometry + OpenSubdiv Chaikin SDS `limit=1`)** directly matching the FLUX 3 Klein concept, discovered 3D zones, and zoomed Depth + Normal Element Guides!\n"
                f"- Keep all 3 controls (`width`, `depth`, `height`) symbolic and sweep-safe (`pgm sweep` must pass 0 failures).\n"
                f"- Must pass `pgm check --intersections` (0 open, 0 self-intersections), `pgm audit --dangling` (1 component, 0 dangling), `pgm sweep`, AND (when MuJoCo is active) `physics_check(xray=True)` (`buried=0`, `crossMaterialClips=0`, `passed=True`) before calling `finish`.\n"
                f"Start by reading `build.py` and looking up any `kitlib_arch` / `kitparts` helpers you want to use."
            ),
        },
        {"type": "image_url", "image_url": {"url": img_to_data_url(prop_dir / "proposals_sheet.png", 1024)}},
        {"type": "image_url", "image_url": {"url": img_to_data_url(prop_dir / "residual_sheet.png", 1024)}},
    ]
    master_guides = prop_dir / "element_guides_sheet.png"
    if master_guides.exists():
        user_parts.append({"type": "image_url", "image_url": {"url": img_to_data_url(master_guides, 1024)}})
    # Upgrade #4: Attach exact 3D Visual-Hull Overhang bounds + orthographic profile curves!
    vh_json_p = prop_dir / "visual_hull.json"
    vh_sheet_p = prop_dir / "visual_hull_sheet.png"
    if vh_json_p.exists():
        vh_data = json.loads(vh_json_p.read_text())
        if vh_data.get("overhangs"):
            user_parts.append({
                "type": "text",
                "text": (
                    "### Exact 3D Visual-Hull Carved Overhang Volumes (Upgrade #4 — Z-up metres, ±4 cm accuracy)\n"
                    "Use these exact multi-view-carved 3D bounding boxes, roof slope angles, and 2D side-profile polylines "
                    "to dimension projecting canopies, finials, brackets, and overhangs:\n"
                    f"```json\n{json.dumps(vh_data['overhangs'][:4], indent=2)}\n```\n"
                ),
            })
    if vh_sheet_p.exists():
        user_parts.append({"type": "image_url", "image_url": {"url": img_to_data_url(vh_sheet_p, 896)}})
    if args.prev_physics and Path(args.prev_physics).exists():
        prev_mj = json.loads(Path(args.prev_physics).read_text())
        user_parts.append({
            "type": "text",
            "text": (
                f"### Previous Generation MuJoCo 4.0 + CoACD Physics Audit (FIX ALL ORANGE CROSS-CLIPS!)\n"
                f"- `physicsScore`: **{prev_mj.get('physicsScore')}/100**, `passed`: **{prev_mj.get('passed')}**\n"
                f"- `buriedOrDuplicate`: **{prev_mj.get('buriedOrDuplicate')}**, `crossMaterialClips`: **{prev_mj.get('crossMaterialClips')}**, `sameMaterialClips`: **{prev_mj.get('sameMaterialClips')}**\n"
                f"- `totalMassKg`: **{prev_mj.get('totalMassKg')} kg**, `tilt`: **{prev_mj.get('tiltDegAfter1s')}°**, `SF`: **{prev_mj.get('overturningSafetyFactor')}**\n"
                f"- Worst clipping pairs:\n```json\n{json.dumps(prev_mj.get('topIntersections', [])[:10], indent=2)}\n```\n"
            ),
        })
    if args.prev_xray and Path(args.prev_xray).exists():
        user_parts.append({"type": "image_url", "image_url": {"url": img_to_data_url(Path(args.prev_xray), 896)}})

    active_system = SYSTEM_PROMPT + (MUJOCO_SYSTEM_ADDON if args.mujoco else "")
    active_tools = TOOLS + ([PHYSICS_TOOL] if args.mujoco else [])

    messages = [
        {"role": "system", "content": active_system},
        {"role": "user", "content": user_parts},
    ]

    last_valid_code = seed_code
    last_valid_metrics = None
    last_physics = None
    total_cost = 0.0
    stopped_by_cost_cap = False
    final_summary = ""
    finished = False

    for turn in range(1, args.max_turns + 1):
        t0 = time.time()
        print(f"  [Agent Gen {args.gen} · turn {turn}/{args.max_turns}] Calling {model_id} ({effort})...")
        resp = call_openrouter(api_key, model_id, effort, messages, active_tools)
        usage = resp.get("usage", {})
        turn_cost = float(usage.get("cost") or 0.0)
        total_cost += turn_cost
        msg = resp["choices"][0]["message"]
        messages.append(msg)
        tool_calls = msg.get("tool_calls") or []
        assistant_text = (msg.get("content") or "").strip()

        if not tool_calls:
            print(f"    (no tool calls, text len={len(assistant_text)})")
            # a text-only turn is billed too: log it so state.json's spend matches OpenRouter's
            bump_state(lambda st: (
                st["costUsd"].__setitem__("openrouter", round(st["costUsd"]["openrouter"] + turn_cost, 4)),
                st["generations"][args.gen]["agentTurns"].append(
                    {"turn": turn, "elapsedSec": round(time.time() - t0, 1), "costUsd": round(turn_cost, 4), "thought": assistant_text[:400], "tools": []}
                ),
            ))
            if last_valid_metrics and last_valid_metrics["valid"] and turn >= 3:
                final_summary = assistant_text
                break
            messages.append({"role": "user", "content": "Please continue using your tools (`edit_file`/`write_file`, `preview`, and `finish` once valid)."})
            continue

        pending_images = []
        turn_log = {
            "turn": turn,
            "elapsedSec": round(time.time() - t0, 1),
            "costUsd": round(turn_cost, 4),
            "thought": assistant_text[:400],
            "tools": [],
        }

        for tc in tool_calls:
            fn = tc["function"]["name"]
            try:
                fargs = json.loads(tc["function"].get("arguments") or "{}")
            except Exception:
                fargs = {}
            print(f"    -> tool: {fn}({list(fargs.keys())})")

            if fn == "read_file":
                req_p = fargs.get("path", "build.py")
                target = build_py if req_p in ("build.py", build_py.name) else (RECIPES_DIR / Path(req_p).name)
                if not target.exists():
                    out_txt = f"File not found: {req_p}"
                else:
                    lines = target.read_text().splitlines()
                    off = max(1, int(fargs.get("offset", 1))) - 1
                    lim = int(fargs.get("limit", 260))
                    out_txt = "\n".join(f"{i+1}: {l}" for i, l in enumerate(lines[off : off + lim], start=off))
                turn_log["tools"].append({"name": fn, "ok": True})

            elif fn == "lookup_helper":
                out_txt = lookup_helpers(fargs.get("query", ""))
                turn_log["tools"].append({"name": fn, "query": fargs.get("query", ""), "ok": True})

            elif fn == "write_file":
                build_py.write_text(fargs["content"])
                out_txt = f"Wrote {len(fargs['content'].splitlines())} lines to build.py."
                turn_log["tools"].append({"name": fn, "lines": len(fargs["content"].splitlines()), "ok": True})

            elif fn == "edit_file":
                cur = build_py.read_text()
                old, new = fargs.get("old", ""), fargs.get("new", "")
                cnt = cur.count(old)
                if cnt == 1:
                    build_py.write_text(cur.replace(old, new, 1))
                    out_txt = "Edited build.py successfully."
                    turn_log["tools"].append({"name": fn, "ok": True})
                else:
                    out_txt = f"edit_file failed: old string matched {cnt} times (must match exactly once)."
                    turn_log["tools"].append({"name": fn, "ok": False})

            elif fn == "preview":
                # Execute build.py
                proc = subprocess.run(["python3", str(build_py)], capture_output=True, text=True, timeout=60)
                if proc.returncode != 0 or not doc_path.exists():
                    out_txt = f"BUILD FAILED (rc={proc.returncode}):\n{(proc.stdout + proc.stderr)[-1200:]}"
                    turn_log["tools"].append({"name": fn, "ok": False, "error": "build failed"})
                else:
                    chk = run_pgm("check", doc_path, "--intersections")
                    aud = run_pgm("audit", doc_path, "--dangling")
                    swp = run_pgm("sweep", doc_path)
                    exp = run_pgm("export", doc_path, "--emesh", emesh_tmp)
                    valid = bool(chk.get("passed")) and bool(aud.get("passed")) and bool(swp.get("passed"))
                    em = exp.get("emesh", {})
                    sds = chk.get("sds", {})
                    tris = int(em.get("placedTriangles", 0))
                    dets = int(em.get("details", 0))
                    # Fallback count details from emesh binary if pgm export omits key
                    if dets == 0 and emesh_tmp.exists():
                        import struct as _st
                        b = emesh_tmp.read_bytes()
                        sc, so = _st.unpack_from("<II", b, 16)
                        for si in range(sc):
                            k, _, _, _, _, _, cnt = _st.unpack_from("<IHHIIII", b, so + si * 24)
                            if k == 0x8007:
                                dets = cnt
                    metrics = {
                        "valid": valid,
                        "checkPassed": bool(chk.get("passed")),
                        "auditPassed": bool(aud.get("passed")),
                        "sweepPassed": bool(swp.get("passed")),
                        "triangles": tris,
                        "details0x8007": dets,
                        "sdsCages": int(sds.get("sdsCages", 0)),
                        "quadRatio": round(float(sds.get("quadRatio", 0.0)), 3),
                        "openPrototypes": int(chk.get("openPrototypes", 0)),
                        "selfIntersecting": int(chk.get("selfIntersectingPrototypes", 0)),
                        "danglingCount": int(aud.get("danglingCount", 0)),
                        "components": int(aud.get("components", 0)),
                    }
                    sheet_p = make_contact_sheet(doc_path, work_dir, wire_cage=bool(fargs.get("wire_cage", False)))
                    pub_sheet_url = None
                    if sheet_p is not None and sheet_p.exists():
                        pub_sheet_name = f"agent_turn_{turn:02d}.png"
                        shutil.copyfile(sheet_p, pub_dir / pub_sheet_name)
                        pub_sheet_url = f"{web_prefix}/gen{args.gen}/{pub_sheet_name}"
                        pending_images.append((f"Turn {turn} preview (valid={valid}, tris={tris}, 0x8007={dets}, sdsCages={metrics['sdsCages']})", sheet_p))
                        # Upgrade #5: Also generate side-by-side Target Paint vs Candidate comparison strip!
                        if target_v0_path and target_v0_path.exists():
                            cmp_p = make_target_comparison_strip(target_v0_path, doc_path, work_dir / f"cmp_t{turn:02d}.png")
                            if cmp_p is not None and cmp_p.exists():
                                pending_images.append((f"Turn {turn} Target-vs-Candidate alignment check", cmp_p))
                        if valid:
                            lm_grid = pub_dir.parent / "landmark_grid.png"
                            bison = run_bison_gate(
                                api_key,
                                sheet_p,
                                "architectural kit module",
                                landmark_path=lm_grid if lm_grid.exists() else None,
                            )
                            if bison:
                                metrics["bisonGate"] = bison
                                metrics["bisonVerdict"] = bison["verdict"]
                                metrics["drexVerdict"] = bison["verdict"]
                                metrics["bisonQualityScore"] = bison["qualityScore"]
                                metrics["bisonFloatingOrClipped"] = bison["floatingOrClipped"]
                                metrics["bisonBoxyOrSparse"] = bison["boxyOrSparse"]
                                metrics["bisonLandmarkDrift"] = bison["landmarkDrift"]
                                # the quality gate is an OpenRouter call: bill it to this turn
                                bison_cost = float(bison.get("costUsd", 0.0))
                                total_cost += bison_cost
                                turn_cost += bison_cost
                                turn_log["costUsd"] = round(turn_cost, 4)

                    if valid:
                        last_valid_code = build_py.read_text()
                        last_valid_metrics = metrics
                        if args.mujoco:
                            mj_fast = run_mujoco_audit(doc_path, fast=True)
                            last_physics = mj_fast
                            metrics["physicsScore"] = mj_fast.get("physicsScore")
                            metrics["crossClips"] = mj_fast.get("crossMaterialClips")
                            metrics["buried"] = mj_fast.get("buriedOrDuplicate")

                    err_bits = []
                    if not chk.get("passed"):
                        err_bits.append(f"check issues: {json.dumps(chk.get('issues', chk.get('error')))[:500]}")
                    if not aud.get("passed"):
                        err_bits.append(f"audit issues: detached={json.dumps(aud.get('detached', []))[:300]} dangling={json.dumps(aud.get('dangling', []))[:300]}")
                    if not swp.get("passed"):
                        err_bits.append(f"sweep failures: {json.dumps(swp.get('failures', []))[:400]}")

                    mj_line = ""
                    if args.mujoco and valid and last_physics:
                        mj_line = (
                            f"\n  MUJOCO FAST PHYSICS: score={last_physics.get('physicsScore')}/100 "
                            f"passed={last_physics.get('passed')} mass={last_physics.get('totalMassKg')}kg "
                            f"buried={last_physics.get('buriedOrDuplicate')} crossClips={last_physics.get('crossMaterialClips')} "
                            f"sameClips={last_physics.get('sameMaterialClips')} tilt={last_physics.get('tiltDegAfter1s')}deg "
                            f"SF={last_physics.get('overturningSafetyFactor')}\n"
                            f"  topClips={json.dumps(last_physics.get('topIntersections', [])[:5])}"
                        )

                    bison_line = ""
                    if metrics.get("bisonGate"):
                        bg = metrics["bisonGate"]
                        bison_line = (
                            f"\n  BISON-1 VISUAL GATE ({bg.get('model')}): verdict={bg.get('verdict')} "
                            f"quality={bg.get('qualityScore')}/5.0 floating={bg.get('floatingOrClipped')} "
                            f"boxy={bg.get('boxyOrSparse')} fakeOpenings={bg.get('fakePaintedOpenings')} "
                            f"landmarkDrift={bg.get('landmarkDrift')}"
                        )

                    out_txt = (
                        f"PREVIEW RECEIPT (valid={valid}):\n"
                        f"  triangles={tris}, 0x8007_details={dets}, sdsCages={metrics['sdsCages']}, quadRatio={metrics['quadRatio']}\n"
                        f"  check={metrics['checkPassed']} (open={metrics['openPrototypes']}, selfIsect={metrics['selfIntersecting']})\n"
                        f"  audit={metrics['auditPassed']} (components={metrics['components']}, dangling={metrics['danglingCount']})\n"
                        f"  sweep={metrics['sweepPassed']}\n"
                        + ("\n".join(err_bits) if err_bits else "ALL CERTAINTY GATES PASSED!")
                        + mj_line
                        + bison_line
                    )
                    turn_log["tools"].append({
                        "name": fn,
                        "ok": valid,
                        "metrics": metrics,
                        **({"previewImg": pub_sheet_url} if pub_sheet_url else {}),
                    })

            elif fn == "physics_check":
                proc = subprocess.run(["python3", str(build_py)], capture_output=True, text=True, timeout=60)
                if proc.returncode != 0 or not doc_path.exists():
                    out_txt = f"physics_check build failed:\n{(proc.stdout + proc.stderr)[-800:]}"
                    turn_log["tools"].append({"name": fn, "ok": False})
                else:
                    xray_p = work_dir / f"mujoco_xray_t{turn:02d}.png"
                    mjcf_p = (pub_dir / "model.mjcf.xml") if fargs.get("export_mjcf", True) else None
                    mj = run_mujoco_audit(doc_path, fast=False, xray_out=xray_p if fargs.get("xray", True) else None, mjcf_out=mjcf_p)
                    last_physics = mj
                    pub_xray_url = None
                    if xray_p.exists():
                        pub_xray_name = f"mujoco_xray_t{turn:02d}.png"
                        shutil.copyfile(xray_p, pub_dir / pub_xray_name)
                        pub_xray_url = f"{web_prefix}/gen{args.gen}/{pub_xray_name}"
                        pending_images.append((f"Turn {turn} MuJoCo 4.0 + CoACD X-Ray (score={mj.get('physicsScore')}/100, buried={mj.get('buriedOrDuplicate')}, crossClips={mj.get('crossMaterialClips')})", xray_p))
                    out_txt = "MUJOCO 4.0 + CoACD PHYSICS CHECK:\n" + json.dumps(mj, indent=2)[:2800]
                    turn_log["tools"].append({
                        "name": fn,
                        "ok": bool(mj.get("passed")),
                        "metrics": {
                            "valid": bool(mj.get("passed")),
                            "physicsScore": mj.get("physicsScore"),
                            "buried": mj.get("buriedOrDuplicate"),
                            "crossClips": mj.get("crossMaterialClips"),
                            "sameClips": mj.get("sameMaterialClips"),
                            "massKg": mj.get("totalMassKg"),
                            "spin": mj.get("spinTest"),
                        },
                        **({"previewImg": pub_xray_url} if pub_xray_url else {}),
                    })

            elif fn == "finish":
                if not last_valid_metrics or not last_valid_metrics["valid"]:
                    out_txt = "REFUSED: Your latest build has NOT passed `preview` (check + audit + sweep). Fix all issues and call `preview` first."
                    turn_log["tools"].append({"name": fn, "ok": False})
                elif args.mujoco and (not last_physics or not last_physics.get("passed")):
                    out_txt = (
                        f"REFUSED: MuJoCo 4.0 physics gate has NOT passed yet "
                        f"(score={last_physics.get('physicsScore') if last_physics else None}, "
                        f"buried={last_physics.get('buriedOrDuplicate') if last_physics else None}, "
                        f"crossClips={last_physics.get('crossMaterialClips') if last_physics else None}). "
                        f"Fix all cross-material clips / buried parts and verify with `physics_check(xray=True)` first!"
                    )
                    turn_log["tools"].append({"name": fn, "ok": False})
                else:
                    final_summary = fargs.get("summary", "")
                    finished = True
                    out_txt = "ACCEPTED: Generation complete (Certainty + MuJoCo Physics passed)."
                    turn_log["tools"].append({"name": fn, "ok": True})
            else:
                out_txt = f"Unknown tool: {fn}"

            messages.append({"role": "tool", "tool_call_id": tc["id"], "content": out_txt})

        # Push pending preview images as a follow-up user turn so vision model sees its own geometry
        if pending_images and not finished:
            img_content = []
            for cap, pth in pending_images:
                img_content.append({"type": "text", "text": cap})
                img_content.append({"type": "image_url", "image_url": {"url": img_to_data_url(pth, 896)}})
            messages.append({"role": "user", "content": img_content})

        # Stream live turn update to Observatory state.json!
        bump_state(lambda st: (
            st["costUsd"].__setitem__("openrouter", round(st["costUsd"]["openrouter"] + turn_cost, 4)),
            st["generations"][args.gen]["agentTurns"].append(turn_log),
        ))

        if finished:
            break
        if args.max_cost_usd and total_cost >= args.max_cost_usd:
            stopped_by_cost_cap = True
            print(f"    [cost cap] ${total_cost:.4f} >= ${args.max_cost_usd:.2f}; stopping and keeping the last valid build")
            break

    # If agent edited build.py on its final turn without calling preview, run one final verification check!
    if not last_valid_metrics:
        proc = subprocess.run(["python3", str(build_py)], capture_output=True, text=True, timeout=60)
        if proc.returncode == 0 and doc_path.exists():
            chk = run_pgm("check", doc_path, "--intersections")
            aud = run_pgm("audit", doc_path, "--dangling")
            swp = run_pgm("sweep", doc_path)
            if bool(chk.get("passed")) and bool(aud.get("passed")) and bool(swp.get("passed")):
                exp = run_pgm("export", doc_path, "--emesh", emesh_tmp)
                em = exp.get("emesh", {})
                sds = chk.get("sds", {})
                last_valid_code = build_py.read_text()
                last_valid_metrics = {
                    "valid": True,
                    "checkPassed": True,
                    "auditPassed": True,
                    "sweepPassed": True,
                    "triangles": int(em.get("placedTriangles", 0)),
                    "details0x8007": int(em.get("details", 0)),
                    "sdsCages": int(sds.get("sdsCages", 0)),
                }

    # Save the final edited attempt before any rollback so near-passes are never lost!
    (work_dir / "last_attempt_build.py").write_text(build_py.read_text())

    # Guarantee we leave build.py on the last strictly valid snapshot!
    build_py.write_text(last_valid_code)
    subprocess.run(["python3", str(build_py)], check=True, capture_output=True)

    # Save unified diff between seed_build and upgraded out_build for the Observatory!
    diff_lines = list(difflib.unified_diff(
        seed_code.splitlines(),
        last_valid_code.splitlines(),
        fromfile=f"gen{args.gen - 1}_build.py",
        tofile=f"gen{args.gen}_build.py",
        lineterm="",
        n=2,
    ))
    diff_txt = "\n".join(diff_lines)
    (pub_dir / "code_diff.txt").write_text(diff_txt)
    (pub_dir / "build.py").write_text(last_valid_code)

    result = {
        "ok": bool(last_valid_metrics and last_valid_metrics["valid"]),
        "model": model_id,
        "effort": effort,
        "turns": turn,
        "costUsd": round(total_cost, 4),
        "stoppedByCostCap": stopped_by_cost_cap,
        "metrics": last_valid_metrics,
        "summary": final_summary,
        "addedLines": sum(1 for l in diff_lines if l.startswith("+") and not l.startswith("+++")),
        "removedLines": sum(1 for l in diff_lines if l.startswith("-") and not l.startswith("---")),
    }
    (work_dir / "agent_result.json").write_text(json.dumps(result, indent=2))
    bump_state(lambda st: (
        st["generations"][args.gen].__setitem__("agentSummary", final_summary),
        st["generations"][args.gen].__setitem__("codeDiffUrl", f"{web_prefix}/gen{args.gen}/code_diff.txt"),
        st["generations"][args.gen].__setitem__("diffStats", {"added": result["addedLines"], "removed": result["removedLines"]}),
    ))
    print(json.dumps(result))


if __name__ == "__main__":
    main()

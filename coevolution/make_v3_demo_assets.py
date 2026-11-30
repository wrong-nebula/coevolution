#!/usr/bin/env python3
"""Prepare the assets and timeline facts for the Co-Evolution v3 tech-demo video ($0, local).

Reads a finished run (`public/<prefix>/state.json` + per-generation folders) and writes
`public/<prefix>/demo/`:
  demo.json                 per-generation facts the page captions use (all numbers come from the run)
  gen0_registration.png     2x2: blockout silhouette over each painted view, as painted (red) and after the snap (green)
  gen0_delta_grid.png       2x2 MapAnything signed metric displacement maps
  genN_turns.png            sculptor preview strip for each generation (from agent_turn_*.png)

  python3 coevolution/make_v3_demo_assets.py --run public/coevolution-chapel-v3-klein [--log <timestamped run log>]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paint_registration as pr  # noqa: E402


def font(size: int):
    for fp in ("/System/Library/Fonts/SFNS.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        if Path(fp).exists():
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


# MuJoCo X-ray renders are 960x720 with the model centred and a legend strip at the bottom
XRAY_SQUARE = (182, 70, 782, 670)


def xray_square(src: Path):
    """Square crop of a MuJoCo X-ray around the model (drops the empty margins and the legend strip)."""
    im = Image.open(src).convert("RGB")
    return im.crop(XRAY_SQUARE) if im.size == (960, 720) else im


def read_json(p: Path):
    return json.loads(p.read_text()) if p.is_file() else None


def registration_grid(views_dir: Path, out: Path, size: int = 1024) -> list[dict]:
    views = json.loads((views_dir / "views.json").read_text())["views"]
    cell = size // 2
    sheet = Image.new("RGB", (size, size), (18, 19, 23))
    regs = []
    for i, v in enumerate(views[:4]):
        mask, depth = pr.load_view_geometry(views_dir, v)
        reg = pr.score_image(views_dir / v["painted"], mask, depth)
        regs.append({"id": v["id"], **{k: reg.get(k) for k in ("score", "aligned", "dx", "dy", "s")}})
        P, _, _ = pr.geometry_contours(mask, depth)
        im = Image.open(views_dir / v["painted"]).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS)
        dr = ImageDraw.Draw(im)
        k = cell / mask.shape[0]
        c = np.array(reg.get("centre") or [mask.shape[0] / 2] * 2)
        Q = c + reg["s"] * (P - c) + np.array([reg["dx"], reg["dy"]]) if reg.get("measurable") else P
        for pts, col in ((P, (248, 92, 84)), (Q, (64, 222, 128))):
            for x, y in pts:
                dr.rectangle([x * k - 0.6, y * k - 0.6, x * k + 0.6, y * k + 0.6], fill=col)
        sheet.paste(im, ((i % 2) * cell, (i // 2) * cell))
    sheet.save(out)
    return regs


def delta_grid(views_dir: Path, out: Path, size: int = 1024) -> bool:
    views = json.loads((views_dir / "views.json").read_text())["views"][:4]
    paths = [views_dir / f"{v['id']}_mapanything_delta.png" for v in views]
    if not all(p.is_file() for p in paths):
        return False
    cell = size // 2
    sheet = Image.new("RGB", (size, size), (18, 19, 23))
    for i, p in enumerate(paths):
        sheet.paste(Image.open(p).convert("RGB").resize((cell, cell), Image.Resampling.LANCZOS), ((i % 2) * cell, (i // 2) * cell))
    sheet.save(out)
    return True


def turns_strip(gen_dir: Path, out: Path, n: int = 6, cell: int = 420) -> int:
    turns = sorted(gen_dir.glob("agent_turn_*.png"), key=lambda p: int(re.findall(r"\d+", p.stem)[-1]))
    if not turns:
        return 0
    pick = [turns[round(i * (len(turns) - 1) / max(1, n - 1))] for i in range(min(n, len(turns)))]
    pick = list(dict.fromkeys(pick))
    sheet = Image.new("RGB", (cell * 3, cell * ((len(pick) + 2) // 3)), (18, 19, 23))
    f = font(22)
    for i, p in enumerate(pick):
        im = Image.open(p).convert("RGB")
        im.thumbnail((cell, cell))
        tile = Image.new("RGB", (cell, cell), (18, 19, 23))
        tile.paste(im, ((cell - im.width) // 2, (cell - im.height) // 2))
        ImageDraw.Draw(tile).text((12, 10), f"turn {int(re.findall(r'[0-9]+', p.stem)[-1])}", fill=(236, 232, 224), font=f)
        sheet.paste(tile, ((i % 3) * cell, (i // 3) * cell))
    sheet.save(out)
    return len(turns)


def turn_frames(gen_dir: Path, out_dir: Path, gen: int, size: int = 768) -> list[dict]:
    """Top-left quadrant (iso view with wireframe) of each sculptor preview, for a flipbook."""
    frames = []
    for p in sorted(gen_dir.glob("agent_turn_*.png"), key=lambda q: int(re.findall(r"\d+", q.stem)[-1])):
        im = Image.open(p).convert("RGB")
        w, h = im.size
        crop = im.crop((0, int(h * 0.025), w // 2, h // 2)).resize((size, int(size * (h / 2 - h * 0.025) / (w / 2))), Image.Resampling.LANCZOS)
        name = f"gen{gen}_turn_{int(re.findall(r'[0-9]+', p.stem)[-1]):02d}.png"
        crop.save(out_dir / name)
        frames.append({"file": name, "turn": int(re.findall(r"[0-9]+", p.stem)[-1])})
    return frames


def code_added(gen_dir: Path, n: int = 18, width: int = 96) -> list[str]:
    """First added lines of the sculptor's code diff (what it actually wrote)."""
    f = gen_dir / "code_diff.txt"
    if not f.is_file():
        return []
    out = []
    for ln in f.read_text(errors="ignore").splitlines():
        if ln.startswith("+") and not ln.startswith("+++"):
            body = ln[1:].rstrip()
            if body.strip():
                out.append(body[:width])
        if len(out) >= n:
            break
    return out


def stage_times(log: Path | None) -> dict:
    """Wall-clock per generation from a run log whose lines start with HH:MM:SS (run_coevolution_v3 | timestamp)."""
    if not log or not log.is_file():
        return {}
    first, last, gen_start = None, None, {}
    for line in log.read_text(errors="ignore").splitlines():
        m = re.match(r"(\d\d):(\d\d):(\d\d) (.*)", line)
        if not m:
            continue
        t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
        if first is None:
            first = t
        while t < (last or t) - 6 * 3600:       # past midnight
            t += 86400
        last = t
        g = re.search(r"▶ Gen (\d+)", m.group(4))
        if g and int(g.group(1)) not in gen_start:
            gen_start[int(g.group(1))] = t - first
    return {"totalMinutes": round((last - first) / 60.0, 1) if first is not None else None, "genStartMinutes": {str(k): round(v / 60.0, 1) for k, v in sorted(gen_start.items())}}


def sculptor_reports(log: Path | None) -> dict[int, dict]:
    """Per generation, the sculptor's own final report from the run log ({"ok": .., "turns": N, "costUsd": X}).

    Before the agent_sculptor fix, state.json missed the text-only last turn and the quality-gate calls, so
    the report is the better spend figure for runs from before it.
    """
    if not log or not log.is_file():
        return {}
    out, gen = {}, None
    for line in log.read_text(errors="ignore").splitlines():
        m = re.search(r"\[Agent Gen (\d+) ", line)
        if m:
            gen = int(m.group(1))
            continue
        i = line.find('{"ok": ')
        if gen is None or i < 0 or '"turns"' not in line:
            continue
        try:
            rep = json.loads(line[i:])
        except ValueError:
            continue
        if "costUsd" in rep:
            out[gen] = {"turns": int(rep.get("turns") or 0), "costUsd": float(rep["costUsd"])}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="public/<prefix> folder of a finished run")
    ap.add_argument("--log", default=None)
    ap.add_argument("--previous-state", default=None, help="state.json of an earlier run whose 3D models are gone")
    ap.add_argument("--previous-sheet", default=None, help="that run's gen 0..N progression sheet (geometry row over paint row)")
    ap.add_argument("--previous-grid", default=None, help="that run's final painted 2x2 grid")
    ap.add_argument("--previous-xray", default=None, help="that run's final MuJoCo collision X-ray, shown beside the final grid")
    ap.add_argument("--previous-label", default="earlier Seedream run")
    ap.add_argument("--previous-total-usd", type=float, default=None, help="that run's real spend, if known (its state.json undercounts)")
    ap.add_argument("--bake-fix-sheet", default=None, help="before/after bake comparison sheet; its last row is shown")
    args = ap.parse_args()
    run = Path(args.run)
    out = run / "demo"
    out.mkdir(exist_ok=True)
    st = json.loads((run / "state.json").read_text())

    gens = []
    total_paint = 0.0
    reports = sculptor_reports(Path(args.log) if args.log else None)
    unlogged = 0.0                      # sculptor spend the run state missed
    for i, g in enumerate(st["generations"]):
        gd = run / f"gen{i}"
        if not (gd / "model.glb").is_file():
            break                       # generations with geometry, in order (the last may be unfinished)
        geo, phys = g.get("geometry") or {}, g.get("physics") or {}
        views = read_json(gd / "views" / "views.json") or {}
        meta = read_json(gd / "views" / "mapanything_meta.json") or {}
        props = read_json(gd / "proposals" / "proposals.json") or {}
        bake = read_json(gd / "projected" / "bake.manifest.json") or {}
        turns = g.get("agentTurns") or []
        sculpt_cost = round(sum(float(t.get("costUsd") or 0) for t in turns), 4)
        n_logged = len(turns)
        if i in reports and reports[i]["costUsd"] > sculpt_cost:
            unlogged += reports[i]["costUsd"] - sculpt_cost
            sculpt_cost = round(reports[i]["costUsd"], 4)
            n_logged = max(n_logged, reports[i]["turns"])
        paint_cost = float(views.get("paintCostUsd") or 0)
        total_paint += paint_cost
        n_turns = turns_strip(gd, out / f"gen{i}_turns.png") if i > 0 else 0
        gens.append({
            "gen": i,
            "triangles": geo.get("triangles"), "details": geo.get("details0x8007"), "materials": len(geo.get("materials") or []),
            "physicsScore": phys.get("physicsScore"), "bellFreeSpin": (phys.get("spinTest") or {}).get("freeSpin"),
            "sculptTurns": n_logged or n_turns, "sculptCostUsd": sculpt_cost, "paintCostUsd": round(paint_cost, 4),
            "paintModel": views.get("paintModel") or views.get("painter"),
            "registration": views.get("meanRegistration"), "registrationAligned": views.get("meanAlignedRegistration"),
            "noiseFloorMm": meta.get("metricNoiseFloorMm"), "depthRuntimeS": meta.get("runtime_s"), "depthDevice": meta.get("device"),
            "proposals": len(props.get("proposals") or []), "tier1": props.get("tier1Count"), "tier2": props.get("tier2Count"),
            "suppressedPct": props.get("suppressedHallucinationPct"), "meanResidualDeg": props.get("meanResidualDeg"),
            "overlapPsnrDb": (bake.get("metricPom") or {}).get("overlapPsnrDb_gated"), "atlas": bake.get("atlas"),
            "hasTurns": (out / f"gen{i}_turns.png").is_file(),
            "hasXray": (gd / "mujoco_xray.png").is_file(),
            "clipCounts": {k: (read_json(gd / "mujoco_audit.json") or {}).get(k) for k in ("buriedOrDuplicate", "crossMaterialClips", "sameMaterialClips")},
            "bellRotationDeg": (phys.get("spinTest") or {}).get("rotationDeg"),
            "complete": g.get("status") == "complete",
            "bellContacts": (phys.get("spinTest") or {}).get("maxContacts"),
            "hasPaint": (gd / "views" / "mv_grid_painted.png").is_file(),
            "summary": (g.get("agentSummary") or "")[:400],
            "turnFrames": turn_frames(gd, out, i) if i > 0 else [],
            "codeAdded": code_added(gd) if i > 0 else [],
        })
    regs = registration_grid(run / "gen0" / "views", out / "gen0_registration.png")
    has_delta = delta_grid(run / "gen0" / "views", out / "gen0_delta_grid.png")
    v0 = read_json(run / "gen0" / "views" / "views.json") or {}
    demo = {
        "title": st.get("title"), "paintModel": v0.get("paintModel") or v0.get("painter"),
        "costUsd": st.get("costUsd"), "totalCostUsd": round(float((st.get("costUsd") or {}).get("openrouter") or 0) + unlogged, 4),
        "stateCostUsd": round(float((st.get("costUsd") or {}).get("openrouter") or 0), 4),
        "gens": gens, "gen0Registration": regs, "hasDeltaGrid": has_delta,
        "cameras": [{"id": v["id"], "position": v["position"], "target": v["target"], "fov": v["fov"]} for v in v0.get("views", [])],
        "timing": stage_times(Path(args.log) if args.log else None),
    }
    for i in range(len(demo["gens"])):
        if (run / f"gen{i}" / "mujoco_xray.png").is_file():
            xray_square(run / f"gen{i}" / "mujoco_xray.png").save(out / f"gen{i}_xray.png")
    if args.previous_state and Path(args.previous_state).is_file():
        ps = json.loads(Path(args.previous_state).read_text())
        # without that run's log its state total is a lower bound (see sculptor_reports); per-generation
        # sculptor spend from its state is never exact
        state_total = round(float((ps.get("costUsd") or {}).get("openrouter") or 0), 4)
        prev = {"label": args.previous_label, "totalCostUsd": args.previous_total_usd or state_total, "stateCostUsd": state_total,
                "costLowerBound": args.previous_total_usd is None, "perGenSpendExact": False, "gens": []}
        for i, g in enumerate(ps.get("generations", [])):
            ge, ph, turns = g.get("geometry") or {}, g.get("physics") or {}, g.get("agentTurns") or []
            prev["gens"].append({"gen": i, "triangles": ge.get("triangles"), "details": ge.get("details0x8007"), "physicsScore": ph.get("physicsScore"),
                                 "bellFreeSpin": (ph.get("spinTest") or {}).get("freeSpin"), "sculptTurns": len(turns),
                                 "sculptCostUsd": round(sum(float(t.get("costUsd") or 0) for t in turns), 4)})
        if args.previous_sheet:
            im = Image.open(args.previous_sheet).convert("RGB")
            im.save(out / "prev_progression.png")
            prev["sheet"] = {"file": "prev_progression.png", "w": im.width, "h": im.height, "x0": 10, "step": 340, "cell": 330, "topY": 28, "botY": 370}
        if args.previous_grid:
            grid = Image.open(args.previous_grid).convert("RGB")
            grid.save(out / "prev_final_grid.png")
            prev["finalGrid"] = "prev_final_grid.png"
            if args.previous_xray and Path(args.previous_xray).is_file():
                # one wide still: final painted grid | collision X-ray, both 1000 px tall
                xr = xray_square(Path(args.previous_xray))
                gh = 1000
                grid = grid.resize((round(grid.width * gh / grid.height), gh), Image.LANCZOS)
                xr = xr.resize((round(xr.width * gh / xr.height), gh), Image.LANCZOS)
                gap = 24
                comp = Image.new("RGB", (grid.width + gap + xr.width, gh), (24, 26, 31))
                comp.paste(grid, (0, 0))
                comp.paste(xr, (grid.width + gap, 0))
                comp.save(out / "prev_final.png")
                prev["final"] = {"file": "prev_final.png", "w": comp.width, "h": comp.height, "split": grid.width + gap // 2}
        demo["previous"] = prev
    if args.bake_fix_sheet and Path(args.bake_fix_sheet).is_file():
        im = Image.open(args.bake_fix_sheet).convert("RGB")
        # last row of the sheet, without its text label
        im.crop((0, im.height - 412 - 10, im.width, im.height - 10)).save(out / "bake_fixed_row.png")
        demo["bakeFixedRow"] = "bake_fixed_row.png"
    (out / "demo.json").write_text(json.dumps(demo, indent=2))
    print(json.dumps({"ok": True, "gens": len(gens), "out": str(out), "totalCostUsd": demo["totalCostUsd"], "timing": demo["timing"]}))


if __name__ == "__main__":
    main()

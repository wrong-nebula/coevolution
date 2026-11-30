#!/usr/bin/env python3
"""Fix #3: Export Exact 3D Collision-Free Anchor Coordinates & Forbidden Clearance Volumes.

Zero-dependency pure-Python OBJ bbox extractor (<0.2s): reads the compiled gen(K-1) recipe
via `pgm export --obj` and emits a compact JSON anchor sheet so sculpting agents (especially
Hy4 Flash) never burn 20+ trial-and-error turns probing wall planes, window bboxes, or
rotating-rotor clearance envelopes.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_pgm_bin

PGM = resolve_pgm_bin()


def r3(arr) -> list[float]:
    return [round(float(x), 4) for x in arr]


def parse_obj_bboxes(obj_path: Path) -> list[dict]:
    """Fast pure-Python OBJ per-object AABB parser (Z-up coordinates from pgm export --obj)."""
    verts: list[tuple[float, float, float]] = []
    part_vids: dict[str, set[int]] = {}
    cur = "default"
    for line in obj_path.read_text(errors="ignore").splitlines():
        if line.startswith("v "):
            sp = line.split()
            verts.append((float(sp[1]), float(sp[2]), float(sp[3])))
        elif line.startswith(("o ", "g ")):
            cur = line[2:].strip() or "default"
        elif line.startswith("f "):
            s = part_vids.setdefault(cur, set())
            for tok in line.split()[1:]:
                vi = int(tok.split("/")[0])
                s.add(vi - 1 if vi > 0 else len(verts) + vi)
    parts = []
    for nm, vids in part_vids.items():
        if not vids:
            continue
        xs = [verts[i][0] for i in vids]
        ys = [verts[i][1] for i in vids]
        zs = [verts[i][2] for i in vids]
        parts.append({"name": nm, "lo": [min(xs), min(ys), min(zs)], "hi": [max(xs), max(ys), max(zs)]})
    return parts


def unbaked_copy(doc: Path, tmp_dir: Path) -> Path:
    raw = json.loads(doc.read_text())
    nodes = {n["id"]: n for n in raw.get("nodes", []) if isinstance(n, dict) and "id" in n}
    cur = nodes.get(raw.get("output"))
    if cur and cur.get("type") == "bake" and cur.get("inputs"):
        raw["output"] = cur["inputs"][0]
        if "moduleImports" in raw and isinstance(raw["moduleImports"], list):
            base = doc.parent
            raw["moduleImports"] = [
                str((base / p).resolve()) if not Path(p).is_absolute() else p
                for p in raw["moduleImports"]
            ]
        out = tmp_dir / doc.name
        out.write_text(json.dumps(raw))
        return out
    return doc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--doc", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    doc = Path(args.doc).resolve()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        unbaked = unbaked_copy(doc, tdir)
        obj = tdir / "parts.obj"
        subprocess.run([str(PGM), "export", str(unbaked), "--obj", str(obj)], check=True, capture_output=True)
        parts = parse_obj_bboxes(obj)

    if not parts:
        raise RuntimeError("No parts exported from recipe")

    lo_all = [min(p["lo"][i] for p in parts) for i in range(3)]
    hi_all = [max(p["hi"][i] for p in parts) for i in range(3)]

    structural = {}
    openings_glass = []
    rotor_parts = []

    for pt in parts:
        nm = pt["name"]
        nl = nm.lower()
        entry = {"name": nm, "lo": r3(pt["lo"]), "hi": r3(pt["hi"])}
        if re.search(r"(gl_|glass|door|portal_door|hoist_door)", nl):
            openings_glass.append(entry)
        if re.search(r"(waterwheel|windmill_sail|sail_rotor|poll_head)", nl) and not re.search(r"(shaft|axle|bearing|collar|keeper)", nl):
            rotor_parts.append(pt)
        if re.search(r"(plinth|base_shell|gal_curb|smock_shell|cap_curb|cap_body|roof_|lo_front|lo_rear|lo_west|lo_east|hi_front|flume_bottom|windshaft|drive_shaft|bearing)", nl):
            structural[nm] = {"lo": r3(pt["lo"]), "hi": r3(pt["hi"])}

    forbidden = []
    if rotor_parts:
        r_lo = [min(p["lo"][i] for p in rotor_parts) for i in range(3)]
        r_hi = [max(p["hi"][i] for p in rotor_parts) for i in range(3)]
        cx, cy, cz = (0.5 * (r_lo[i] + r_hi[i]) for i in range(3))
        is_sail = any("sail" in p["name"].lower() for p in rotor_parts)
        if is_sail:
            rad = max(r_hi[0] - cx, r_hi[2] - cz) + 0.05
            forbidden.append({
                "kind": "swept_cylinder_Y_axis",
                "note": "DO NOT place any static solid inside this spinning sail rotor swept disk!",
                "center_xz": [round(cx, 4), round(cz, 4)],
                "y_band": [round(r_lo[1] - 0.04, 4), round(r_hi[1] + 0.04, 4)],
                "swept_radius_m": round(rad, 4),
            })
        else:
            rad = max(r_hi[1] - cy, r_hi[2] - cz) + 0.05
            forbidden.append({
                "kind": "swept_cylinder_X_axis",
                "note": "DO NOT place any static solid inside this spinning waterwheel swept disk!",
                "center_yz": [round(cy, 4), round(cz, 4)],
                "x_band": [round(r_lo[0] - 0.04, 4), round(r_hi[0] + 0.04, 4)],
                "swept_radius_m": round(rad, 4),
            })

    out_obj = {
        "butt_clearance_m": 0.0005,
        "audit_max_gap_m": 0.003,
        "kinematic_bore_clearance_m": 0.0018,
        "bounds_zup": {"lo": r3(lo_all), "hi": r3(hi_all)},
        "solid_part_count": len(parts),
        "key_structural_anchors": structural,
        "glass_and_door_bboxes": openings_glass[:24],
        "forbidden_kinematic_zones": forbidden,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(out_obj, indent=2))
    print(f"Wrote compact anchors ({out_p.stat().st_size} B, {len(structural)} structural, {len(openings_glass)} openings, {len(forbidden)} forbidden) -> {out_p}")


if __name__ == "__main__":
    main()

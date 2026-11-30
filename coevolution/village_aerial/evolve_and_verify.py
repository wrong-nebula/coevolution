#!/usr/bin/env python3
"""Step 4: Sequentially build, verify (pgm check/audit/sweep + MuJoCo 4.0 CoACD --fast),
and export Gen 0 -> Gen 1 -> Gen 2 GLBs for all 4 village buildings.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

_COEVO_DIR = str(Path(__file__).resolve().parent.parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import REPO_ROOT as ROOT, resolve_mujoco_audit, resolve_pgm_bin

VDIR = Path(__file__).resolve().parent
PUB = ROOT / "public/village-aerial"
PGM = resolve_pgm_bin()
MJ_AUDIT = resolve_mujoco_audit()
EMESH_TO_GLB = ROOT / "coevolution/emesh_to_glb.py"

BUILDINGS = [
    ("chapel", "build_chapel.py", "workspace_chapel", "recipes/village/chapel/village-chapel.json"),
    ("barn", "build_barn.py", "workspace_barn", "recipes/village/barn/village-barn.json"),
    ("tavern", "build_tavern.py", "workspace_tavern", "recipes/village/tavern/village-tavern.json"),
    ("granary", "build_granary.py", "workspace_granary", "recipes/village/granary/village-granary.json"),
    ("wellhouse", "build_wellhouse.py", "workspace_wellhouse", "recipes/village/wellhouse/village-wellhouse.json"),
]


def run(cmd: list[str]) -> tuple[int, str, str]:
    p = subprocess.run(cmd, cwd=str(ROOT), capture_output=True, text=True)
    return p.returncode, p.stdout.strip(), p.stderr.strip()


def run_one(bid: str, script: str, ws: str, rel_doc: str, gen: int, run_mujoco: bool) -> dict:
    script_p = VDIR / script
    doc_p = VDIR / ws / f"gen{gen}" / rel_doc
    out_dir = PUB / "buildings" / bid
    out_dir.mkdir(parents=True, exist_ok=True)

    rc, out, err = run(["python3", str(script_p), "--gen", str(gen)])
    if rc != 0:
        raise RuntimeError(f"[{bid} gen{gen}] BUILD FAIL:\n{err or out}")

    rc, out, err = run([str(PGM), "check", str(doc_p), "--intersections"])
    chk = json.loads(out)
    if not chk.get("passed"):
        issues = chk.get("issues") or []
        raise RuntimeError(f"[{bid} gen{gen}] PGM CHECK FAIL: err={chk.get('error')} issues={json.dumps(issues[:5])}")

    rc, out, err = run([str(PGM), "audit", str(doc_p), "--dangling"])
    aud = json.loads(out)
    if not aud.get("passed"):
        raise RuntimeError(f"[{bid} gen{gen}] PGM AUDIT FAIL: {json.dumps(aud)[:600]}")

    rc, out, err = run([str(PGM), "sweep", str(doc_p)])
    swp = json.loads(out)
    if not swp.get("passed"):
        raise RuntimeError(f"[{bid} gen{gen}] PGM SWEEP FAIL: {json.dumps(swp.get('failures'))[:500]}")

    mj = None
    if run_mujoco:
        rc, out, err = run([
            "uv", "run", "--with", "mujoco", "--with", "numpy", "--with", "coacd", "--with", "pillow",
            "python3", str(MJ_AUDIT), str(doc_p), "--fast",
        ])
        if rc != 0 and not out:
            raise RuntimeError(f"[{bid} gen{gen}] MUJOCO FAIL: {err}")
        mj_raw = json.loads(out)
        mj = mj_raw[0] if isinstance(mj_raw, list) else mj_raw
        clips = int(mj.get("crossMaterialClips", 0)) + int(mj.get("sameMaterialClips", 0))
        buried = int(mj.get("buriedOrDuplicate", 0))
        if not mj.get("passed") or float(mj.get("physicsScore", 0)) < 100.0 or clips > 0 or buried > 0:
            top = (mj.get("topIntersections") or mj.get("intersections") or [])[:6]
            raise RuntimeError(
                f"[{bid} gen{gen}] MUJOCO CLIP FAIL: score={mj.get('physicsScore')} "
                f"cross={mj.get('crossMaterialClips')} same={mj.get('sameMaterialClips')} buried={buried}\n"
                f"  top={json.dumps(top)}"
            )

    emesh_p = VDIR / ws / f"gen{gen}" / f"{bid}_gen{gen}.emesh"
    glb_p = out_dir / f"gen{gen}.glb"
    det_p = out_dir / f"gen{gen}_details_0x8007.json"
    rc, out, err = run([str(PGM), "export", str(doc_p), "--emesh", str(emesh_p)])
    if rc != 0:
        raise RuntimeError(f"[{bid} gen{gen}] EXPORT FAIL: {err or out}")
    rc, out, err = run(["python3", str(EMESH_TO_GLB), "--emesh", str(emesh_p), "--glb", str(glb_p), "--details", str(det_p)])
    if rc != 0:
        raise RuntimeError(f"[{bid} gen{gen}] GLB FAIL: {err or out}")
    glb_rec = json.loads(out)

    det_cnt = len(json.loads(det_p.read_text()).get("details", [])) if det_p.exists() else 0
    rec = {
        "id": bid,
        "gen": gen,
        "glb": str(glb_p.relative_to(ROOT)),
        "triangles": glb_rec.get("triangles", 0),
        "vertices": glb_rec.get("vertices", 0),
        "details0x8007": det_cnt,
        "prototypes": chk.get("prototypes", 0),
        "islands": aud.get("islands", 0),
        "sweepCases": swp.get("cases", 0),
        "physicsScore": mj.get("physicsScore") if mj else None,
        "clips": (int(mj.get("crossMaterialClips", 0)) + int(mj.get("sameMaterialClips", 0))) if mj else None,
        "safetyFactor": mj.get("overturningSafetyFactor") if mj else None,
    }
    print(f"  PASS {bid:10s} gen{gen}: tris={rec['triangles']:5d} details0x8007={rec['details0x8007']:3d} "
          f"islands={rec['islands']} sweep={rec['sweepCases']} phys={rec['physicsScore']} clips={rec['clips']}")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="Comma-separated building ids to run")
    ap.add_argument("--gens", default="0,1,2,3", help="Comma-separated generations to build")
    args = ap.parse_args()
    only = set(x.strip() for x in args.only.split(",") if x.strip()) if args.only else None
    gens = [int(x.strip()) for x in args.gens.split(",") if x.strip()]

    metrics_p = PUB / "buildings_metrics.json"
    all_metrics = json.loads(metrics_p.read_text()) if metrics_p.exists() else {}

    for bid, script, ws, rel_doc in BUILDINGS:
        if only and bid not in only:
            continue
        all_metrics.setdefault(bid, {})
        for gen in gens:
            rec = run_one(bid, script, ws, rel_doc, gen, run_mujoco=(gen >= 2))
            all_metrics[bid][f"gen{gen}"] = rec

    metrics_p.write_text(json.dumps(all_metrics, indent=2))
    print(f"\nSaved metrics -> {metrics_p}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Step 0 'Anatomy Spec' Pre-Pass wrapper for Bidirectional Co-Evolution v2.

Calls `model-bench/harness/anatomy_spec.py` (`generate_anatomy_spec` + `validate_anatomy_spec`)
with the active 2x2 Synchronized Seedream 5.5 turnaround + Apple Silicon MPS Depth/Normal guides
+ exact 3D coordinate datums from the current generation, emitting a mechanically validated
`ANATOMY_SPEC.json` (open-bore clearance budget `r_bore = r_shaft + 0.0018 m`, 70/30 FWN-vs-SDS
plan, Tier-2 secondary mechanicals, kinematic clearances, and post-SDS 0x8007 details)
for `opencode/hy4-flash-free#high` to implement cleanly on the first try!
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)
from paths import resolve_anatomy_spec

HARNESS_DIR = resolve_anatomy_spec().parent
if str(HARNESS_DIR) not in sys.path:
    sys.path.insert(0, str(HARNESS_DIR))

import anatomy_spec as aspec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--module", required=True)
    ap.add_argument("--brief", required=True)
    ap.add_argument("--images", nargs="*", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="google/gemini-4-hydrogen")
    ap.add_argument("--effort", default="low")
    args = ap.parse_args()

    imgs = [Path(p) for p in args.images if Path(p).exists()]
    res = aspec.generate_anatomy_spec(
        brief=args.brief,
        module=args.module,
        images=imgs,
        model=args.model,
        effort=args.effort,
    )
    spec = res.get("spec") if isinstance(res, dict) and "spec" in res else res
    warnings = res.get("warnings") if isinstance(res, dict) and "warnings" in res else aspec.validate_anatomy_spec(spec)
    cost = res.get("cost_usd", 0.0) if isinstance(res, dict) else 0.0

    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps({"spec": spec, "warnings": warnings, "cost_usd": cost, "model": args.model}, indent=2))
    print(json.dumps({
        "ok": isinstance(spec, dict) and bool(spec.get("parts")),
        "parts": len((spec or {}).get("parts", [])),
        "tier2": len((spec or {}).get("tier2_secondary_mechanicals", [])),
        "warnings": len(warnings),
        "cost_usd": round(float(cost), 4),
        "out": str(out_p),
    }))


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Token-Efficient `kitlib` Rock, Formation & Big-Gravel Helper (backed by wrong-nebula/loverocks WASM).

Instead of an LLM spending 10,000+ tokens hand-coding crude polygonal rocks, ANY sculpting agent
(`Hy4 Flash`, `Neon Low`, `Claude`, `GPT-5`) adds geologically accurate fractured boulders,
multi-rock outcrops, or big gravel beds in ONE line (~25 tokens):

    from rock_kit import add_rock, add_formation, add_gravel_bed
    add_rock(g, parts, "boulder_nw", kind="granite", at=(-4.2, 3.1, 0.0), size=(1.6, 1.2, 0.9), budget=280, seed="alp-1")
    add_formation(g, parts, "crag_e", preset="alpine_outcrop", at=(7.0, 4.5, 0.0), scale=1.3, budget=900, seed="alp-2")
    add_gravel_bed(g, parts, "pullout", bounds=(-8, -8, -3, -4), count=70, radius_range=(0.09, 0.24), seed="alp-3")

Meshes are cached in `coevolution/.rock_cache/` so repeated builds & `verify_round.py` gates run in <10 ms.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

COEVO_DIR = Path(__file__).resolve().parent
ROCK_HARNESS = COEVO_DIR / "rock_harness.mjs"
CACHE_DIR = COEVO_DIR / ".rock_cache"

ROCK_KIT_CHEATSHEET = """### Token-Efficient Geological Rocks & Big Gravel (`rock_kit.py`, powered by loverocks WASM)
NEVER hand-code rock vertices/faces! Import from `rock_kit`:
  `add_rock(g, parts, id, kind="granite|split_boulder|overhang|upright_slab|path_stone|basalt|slate|sandstone|schist|conglomerate", at=(x,y,z), size=(sx,sy,sz), yaw=0, budget=240, seed="s1", slot="stone")`
  `add_formation(g, parts, id, preset="alpine_outcrop|cliff_buttress|boulder_cluster|basalt_organ|talus_apron|stepping_stones", at=(x,y,z), scale=1.0, yaw=0, budget=950, seed="f1", slot="stone")`
  `add_gravel_bed(g, parts, id, bounds=(x0,y0,x1,y1), z=0.0, count=75, radius_range=(0.08, 0.24), proto_budget=52, seed="g1", slot="chipped-limestone")`
"""


def _run_harness_cached(cache_key: dict, cli_args: list[str]) -> dict:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    h = hashlib.sha1(json.dumps(cache_key, sort_keys=True).encode()).hexdigest()[:14]
    kit_json = CACHE_DIR / f"kit_{cache_key['mode']}_{h}.json"
    if not kit_json.exists():
        cmd = ["node", str(ROCK_HARNESS), *cli_args, "--out-kit", str(kit_json)]
        p = subprocess.run(cmd, capture_output=True, text=True)
        if p.returncode != 0:
            raise RuntimeError(f"rock_harness failed: {p.stderr or p.stdout}")
    return json.loads(kit_json.read_text())


def _emit_surface(g, parts: list[str], node_id: str, mesh_data: dict, slot: str) -> str:
    raw_id = f"{node_id}_raw"
    mat_id = f"{node_id}_m"
    g.n(raw_id, "surface", vertices=mesh_data["vertices"], faces=mesh_data["faces"])
    g.mat(mat_id, raw_id, slot)
    parts.append(mat_id)
    return mat_id


def add_rock(
    g,
    parts: list[str],
    node_id: str,
    *,
    kind: str = "granite",
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    size: tuple[float, float, float] = (1.2, 1.0, 0.8),
    yaw: float = 0.0,
    budget: int = 240,
    seed: str = "alp-1",
    climate: str = "alpine",
    years: int = 220,
    slot: str = "stone",
) -> str:
    key = dict(mode="rock", kind=kind, at=at, size=size, yaw=yaw, budget=budget, seed=seed, climate=climate, years=years)
    mesh = _run_harness_cached(key, [
        "rock",
        "--kind", kind,
        "--seed", seed,
        "--at", ",".join(str(x) for x in at),
        "--size", ",".join(str(x) for x in size),
        "--yaw", str(yaw),
        "--budget", str(budget),
        "--climate", climate,
        "--years", str(years),
    ])
    return _emit_surface(g, parts, node_id, mesh, slot)


def add_formation(
    g,
    parts: list[str],
    node_id: str,
    *,
    preset: str = "alpine_outcrop",
    at: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float | tuple[float, float, float] = 1.0,
    yaw: float = 0.0,
    budget: int = 950,
    seed: str = "crag-1",
    climate: str = "alpine",
    years: int = 240,
    slot: str = "stone",
) -> str:
    s_str = ",".join(str(x) for x in scale) if isinstance(scale, (list, tuple)) else f"{scale},{scale},{scale}"
    key = dict(mode="formation", preset=preset, at=at, scale=s_str, yaw=yaw, budget=budget, seed=seed, climate=climate, years=years)
    mesh = _run_harness_cached(key, [
        "formation",
        "--preset", preset,
        "--seed", seed,
        "--at", ",".join(str(x) for x in at),
        "--scale", s_str,
        "--yaw", str(yaw),
        "--budget", str(budget),
        "--climate", climate,
        "--years", str(years),
    ])
    return _emit_surface(g, parts, node_id, mesh, slot)


def add_gravel_bed(
    g,
    parts: list[str],
    node_id: str,
    *,
    bounds: tuple[float, float, float, float] = (-3.0, -3.0, 3.0, 3.0),
    z: float = 0.0,
    count: int = 75,
    radius_range: tuple[float, float] = (0.08, 0.24),
    proto_budget: int = 52,
    seed: str = "gravel-1",
    slot: str = "chipped-limestone",
) -> str:
    key = dict(mode="gravel", bounds=bounds, z=z, count=count, radius_range=radius_range, proto_budget=proto_budget, seed=seed)
    mesh = _run_harness_cached(key, [
        "gravel",
        "--bounds", ",".join(str(x) for x in bounds),
        "--z", str(z),
        "--count", str(count),
        "--min-r", str(radius_range[0]),
        "--max-r", str(radius_range[1]),
        "--proto-budget", str(proto_budget),
        "--seed", seed,
    ])
    return _emit_surface(g, parts, node_id, mesh, slot)

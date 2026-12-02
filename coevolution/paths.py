"""Centralized portable path & optional external-plugin resolver for Co-Evolution.

Zero hardcoded user home paths. Every external tool (`pgm`, `model-bench`,
`sam3.pt`, `love-rocks`, `bake-sdf`, `libreterrain`) is resolved via environment
variables with clean relative/optional fallbacks so a fresh `git clone` works
standalone on any machine.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

COEVO_DIR = Path(__file__).resolve().parent
REPO_ROOT = COEVO_DIR.parent


def _env_path(var: str, default: Path | None = None) -> Path | None:
    val = os.environ.get(var, "").strip()
    if val:
        return Path(val).expanduser()
    return default


def resolve_conductor_dir() -> Path:
    return _env_path("CONDUCTOR_DIR", Path.home() / "conductor") or (Path.home() / "conductor")


def resolve_python() -> str:
    """Preferred Python interpreter for Co-Evolution stages."""
    env_py = os.environ.get("COEVOLUTION_PYTHON", "").strip()
    if env_py and Path(env_py).exists():
        return env_py
    local_venv = REPO_ROOT / ".venv" / "bin" / "python"
    if local_venv.exists():
        return str(local_venv)
    return sys.executable


def resolve_mapanything_python() -> str:
    env_py = os.environ.get("MAPANYTHING_PYTHON", "").strip()
    if env_py and Path(env_py).exists():
        return env_py
    venv_py = REPO_ROOT / ".venv-mapanything" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return resolve_python()


def resolve_pgm_bin() -> Path:
    """Optional external C++ `pgm` procedural engine binary."""
    p = _env_path("PGM_BIN")
    if p is not None:
        return p
    which = shutil.which("pgm")
    if which:
        return Path(which)
    return resolve_conductor_dir() / "procedural kit" / "procedural-modeling-cpp-9e41e9" / "procgen" / "build-release" / "pgm"


def resolve_procgen_recipes() -> Path:
    """Optional external `kitlib` / procgen recipes directory."""
    p = _env_path("PROCGEN_RECIPES")
    if p is not None:
        return p
    return resolve_conductor_dir() / "procedural kit" / "procedural-modeling-cpp-9e41e9" / "procgen" / "recipes"


def resolve_model_bench_dir() -> Path:
    p = _env_path("MODEL_BENCH_DIR")
    if p is not None:
        return p
    return resolve_conductor_dir() / "procedural kit" / "model-bench"


def resolve_mujoco_audit() -> Path:
    p = _env_path("MJ_AUDIT")
    if p is not None:
        return p
    return resolve_model_bench_dir() / "harness" / "mujoco_audit.py"


def resolve_anatomy_spec() -> Path:
    p = _env_path("ANATOMY_SPEC")
    if p is not None:
        return p
    return resolve_model_bench_dir() / "harness" / "anatomy_spec.py"


def resolve_style_python() -> Path:
    p = _env_path("STYLE_PYTHON")
    if p is not None:
        return p
    local_venv = REPO_ROOT / ".venv" / "bin" / "python"
    if local_venv.exists():
        return local_venv
    return resolve_model_bench_dir() / ".venv-style" / "bin" / "python"


def resolve_sam3_ckpt() -> Path:
    p = _env_path("SAM3_CKPT")
    if p is not None:
        return p
    return resolve_conductor_dir() / "sam3.pt"


def resolve_sam3_loader() -> Path:
    p = _env_path("SAM3_LOADER")
    if p is not None:
        return p
    return resolve_conductor_dir() / "newimgmodeler" / "epure" / "sam3_loader.py"


def resolve_sam3_mapping() -> Path:
    p = _env_path("SAM3_MAPPING")
    if p is not None:
        return p
    return resolve_conductor_dir() / "newimgmodeler" / "cache" / "third_party" / "transformers_convert_sam3_to_hf.py"


def resolve_bake_sdf_bin() -> Path:
    p = _env_path("BAKE_SDF_BIN")
    if p is not None:
        return p
    return resolve_conductor_dir() / "DP-NNS AO" / "repo" / "bin" / "bake-sdf.mjs"


def resolve_libreterrain_dir() -> Path:
    p = _env_path("LIBRETERRAIN_DIR")
    if p is not None:
        return p
    return resolve_conductor_dir() / "voxel engine" / "tools" / "libreterrain"


def resolve_loverocks_dir() -> Path:
    p = _env_path("LOVEROCKS_DIR")
    if p is not None:
        return p
    return resolve_conductor_dir() / "love-rocks"


def resolve_output_root() -> Path:
    p = _env_path("COEVOLUTION_OUT_ROOT")
    if p is not None:
        return p
    return REPO_ROOT / "public"


def resolve_blender() -> str:
    """Resolve headless Blender executable path (env -> PATH -> macOS app bundle)."""
    env_b = os.environ.get("BLENDER_BIN", "").strip()
    if env_b and Path(env_b).exists():
        return env_b
    which = shutil.which("blender")
    if which:
        return which
    mac_app = Path("/Applications/Blender.app/Contents/MacOS/Blender")
    if mac_app.exists():
        return str(mac_app)
    return "blender"

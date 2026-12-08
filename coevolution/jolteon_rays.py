#!/usr/bin/env python3
"""Jolteon's BVH4 as a ray engine for the cage baker: builds a small Rust shim once, loads it with ctypes.

The shim (`native/jolteon_rays/lib.rs`, C ABI) wraps the `jolteon-bvh` crate of
https://github.com/wrong-nebula/jolteon (MIT): a 4-wide SIMD BVH with watertight triangles.
It answers batched first-hit queries and runs the whole cage ray of a batch of samples (other-part
start + first front-facing hit) on every core in one call.

Where Jolteon's source comes from, in this order:
  1. `$JOLTEON_SRC` (a checkout of the repository),
  2. a checkout beside this repository (`../jolteon`),
  3. GitHub, at the pinned commit `JOLTEON_REV` (cargo fetches it; needs the network once).

The library is built with `cargo build --release` into a cache folder under the system's temp
folder, keyed by the shim's source and Jolteon's commit, so a build happens once per version.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
from pathlib import Path

JOLTEON_GIT = "https://github.com/wrong-nebula/jolteon"
JOLTEON_REV = "bc350ee8da991b3a6e64d9fa1ccbf979cdfe035d"
SHIM_SOURCE = Path(__file__).resolve().parent / "native" / "jolteon_rays" / "lib.rs"
CRATE_NAME = "coevo_jolteon_rays"

_LIB: ctypes.CDLL | None = None
_LIB_ERROR: str | None = None
_LIB_INFO: dict[str, str] = {}


def find_cargo() -> str | None:
    found = shutil.which("cargo")
    if found:
        return found
    home = Path.home() / ".cargo" / "bin" / ("cargo.exe" if platform.system() == "Windows" else "cargo")
    return str(home) if home.exists() else None


def find_jolteon_source() -> Path | None:
    """A local checkout of Jolteon that holds the two crates the shim needs, or None."""
    candidates = []
    if os.environ.get("JOLTEON_SRC"):
        candidates.append(Path(os.environ["JOLTEON_SRC"]).expanduser())
    candidates.append(Path(__file__).resolve().parents[2] / "jolteon")
    for root in candidates:
        if (root / "crates" / "jolteon-bvh" / "Cargo.toml").exists() and (root / "crates" / "jolteon-ir" / "Cargo.toml").exists():
            return root.resolve()
    return None


def _local_revision(root: Path) -> str:
    """The checkout's commit, plus a mark when the two crates differ from it."""
    try:
        head = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        dirty = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--", "crates/jolteon-bvh", "crates/jolteon-ir"],
            capture_output=True, text=True, timeout=20,
        )
        if head.returncode == 0:
            mark = ""
            if dirty.stdout.strip():
                # Uncommitted edits: key the cache on their content, so a change is rebuilt.
                h = hashlib.sha256()
                for crate in ("jolteon-bvh", "jolteon-ir"):
                    for src in sorted((root / "crates" / crate).rglob("*.rs")):
                        h.update(src.read_bytes())
                mark = "+" + h.hexdigest()[:8]
            return head.stdout.strip() + mark
    except Exception:
        pass
    return "unknown"


def _library_name() -> str:
    system = platform.system()
    if system == "Darwin":
        return f"lib{CRATE_NAME}.dylib"
    if system == "Windows":
        return f"{CRATE_NAME}.dll"
    return f"lib{CRATE_NAME}.so"


def _toml_path(p: Path) -> str:
    return str(p).replace("\\", "/")


def build_library(*, allow_network: bool = True) -> tuple[Path, dict[str, str]]:
    """Build the shim (or find it built) and return `(library path, where Jolteon came from)`."""
    if not SHIM_SOURCE.exists():
        raise RuntimeError(f"Jolteon ray shim source is missing: {SHIM_SOURCE}")
    local = find_jolteon_source()
    if local is not None:
        revision = _local_revision(local)
        info = {"jolteon_source": str(local), "jolteon_rev": revision}
        deps = (
            f'jolteon-bvh = {{ path = "{_toml_path(local / "crates" / "jolteon-bvh")}" }}\n'
            f'jolteon-ir = {{ path = "{_toml_path(local / "crates" / "jolteon-ir")}" }}\n'
        )
    else:
        if not allow_network:
            raise RuntimeError("No local Jolteon checkout (set JOLTEON_SRC or clone it beside this repository)")
        info = {"jolteon_source": JOLTEON_GIT, "jolteon_rev": JOLTEON_REV}
        deps = (
            f'jolteon-bvh = {{ git = "{JOLTEON_GIT}", rev = "{JOLTEON_REV}" }}\n'
            f'jolteon-ir = {{ git = "{JOLTEON_GIT}", rev = "{JOLTEON_REV}" }}\n'
        )

    key = hashlib.sha256((SHIM_SOURCE.read_text(encoding="utf-8") + deps + info["jolteon_rev"]).encode("utf-8")).hexdigest()[:12]
    build_dir = Path(tempfile.gettempdir()) / "coevolution_jolteon_cache" / key
    library = build_dir / "target" / "release" / _library_name()
    if library.exists():
        return library, info

    cargo = find_cargo()
    if cargo is None:
        raise RuntimeError("The Jolteon ray backend needs Rust's cargo (https://rustup.rs) to build its shim")
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "Cargo.toml").write_text(
        "[package]\n"
        f'name = "{CRATE_NAME}"\n'
        'version = "0.1.0"\n'
        'edition = "2021"\n\n'
        "[lib]\n"
        f'path = "{_toml_path(SHIM_SOURCE)}"\n'
        'crate-type = ["cdylib"]\n\n'
        "[dependencies]\n"
        f"{deps}\n"
        "[profile.release]\n"
        "opt-level = 3\n"
        "lto = true\n"
        "codegen-units = 1\n"
        'panic = "abort"\n\n'
        "[workspace]\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["CARGO_TARGET_DIR"] = str(build_dir / "target")
    proc = subprocess.run(
        [cargo, "build", "--release", "--manifest-path", str(build_dir / "Cargo.toml")],
        capture_output=True, text=True, env=env,
    )
    if proc.returncode != 0 or not library.exists():
        raise RuntimeError(f"Building the Jolteon ray shim failed (rc={proc.returncode}):\n{proc.stderr[-2500:]}")
    return library, info


def load_library(*, allow_network: bool = True) -> ctypes.CDLL:
    """The shim, built on first use. Raises RuntimeError when it cannot be built here."""
    global _LIB, _LIB_ERROR, _LIB_INFO
    if _LIB is not None:
        return _LIB
    if _LIB_ERROR is not None and not allow_network:
        raise RuntimeError(_LIB_ERROR)
    try:
        path, info = build_library(allow_network=allow_network)
        lib = ctypes.CDLL(str(path))
    except (RuntimeError, OSError) as exc:
        _LIB_ERROR = str(exc)
        raise RuntimeError(_LIB_ERROR) from exc

    f32p = ctypes.POINTER(ctypes.c_float)
    i32p = ctypes.POINTER(ctypes.c_int32)
    u32p = ctypes.POINTER(ctypes.c_uint32)
    size = ctypes.c_size_t
    handle = ctypes.c_void_p
    lib.jr_scene_new.restype = handle
    lib.jr_scene_new.argtypes = [f32p, size, u32p, size]
    lib.jr_scene_free.restype = None
    lib.jr_scene_free.argtypes = [handle]
    lib.jr_scene_triangles.restype = size
    lib.jr_scene_triangles.argtypes = [handle]
    lib.jr_first_hit.restype = ctypes.c_uint64
    lib.jr_first_hit.argtypes = [handle, size, f32p, f32p, f32p, i32p, f32p, f32p, f32p, size]
    lib.jr_cage_cast.restype = ctypes.c_uint64
    lib.jr_cage_cast.argtypes = [
        handle, handle, size, f32p, f32p,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
        i32p, f32p, f32p, f32p, f32p, size,
    ]
    f64p = ctypes.POINTER(ctypes.c_double)
    u64p = ctypes.POINTER(ctypes.c_uint64)
    u16p = ctypes.POINTER(ctypes.c_uint16)
    lib.jr_raster_count.restype = ctypes.c_uint64
    lib.jr_raster_count.argtypes = [f64p, size, ctypes.c_uint32, ctypes.c_uint32, u32p, size]
    lib.jr_raster_fill.restype = ctypes.c_uint64
    lib.jr_raster_fill.argtypes = [
        f64p, size, size, ctypes.c_uint32, ctypes.c_uint32, u64p, ctypes.c_uint64, u32p, i32p, f32p, size,
    ]
    lib.jr_atlas_shade.restype = ctypes.c_uint64
    lib.jr_atlas_shade.argtypes = [
        handle, handle, size, i32p, f32p,
        f32p, f32p, f32p, f32p, f32p, f32p, ctypes.c_uint32,
        ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_float, ctypes.c_float,
        i32p, f32p, f32p, f32p, size,
    ]
    lib.jr_accumulate.restype = None
    lib.jr_accumulate.argtypes = [size, u32p, f32p, size, i32p, f32p, u16p]
    u8p = ctypes.POINTER(ctypes.c_uint8)
    lib.jr_shade_hits.restype = None
    lib.jr_shade_hits.argtypes = [
        handle, size, i32p, f32p, i32p, f32p, f32p,
        f32p, f32p, f32p, f32p,
        f64p, u32p, f32p, f32p, ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p), u32p, u32p, u32p, size,
        i32p, size, i32p, u32p, u32p, f32p,
        f32p, ctypes.POINTER(ctypes.c_void_p), size,
    ]
    lib.jr_ao.restype = ctypes.c_uint64
    lib.jr_ao.argtypes = [handle, size, i32p, f32p, f32p, f32p, f32p, u32p, ctypes.c_uint32, ctypes.c_uint32,
                          ctypes.c_float, ctypes.c_float, f32p, size]
    lib.jr_raster_border.restype = ctypes.c_uint64
    lib.jr_raster_border.argtypes = [f64p, size, ctypes.c_uint32, u8p, i32p, f64p, f32p]
    _LIB, _LIB_INFO = lib, info
    return lib


def library_info() -> dict[str, str]:
    """Where the loaded shim's Jolteon came from (`jolteon_source`, `jolteon_rev`); empty before a load."""
    return dict(_LIB_INFO)


def jolteon_available(*, allow_network: bool = False) -> bool:
    """Can the Jolteon backend be used here? Builds the shim when it can (once).

    Without `allow_network` only a local Jolteon checkout counts, so finding out never
    reaches for GitHub.
    """
    try:
        load_library(allow_network=allow_network)
    except RuntimeError:
        return False
    return True

"""Persistent Blender CLI/Daemon Sculpting Backend for Co-Evolution.

Provides `BlenderManifoldBackend`:
  - Auto-discovers Blender (`COEVOLUTION_BLENDER_BIN`, `PATH`, standard macOS/Linux/Windows locations).
  - Keeps a warm headless Blender 5.x NDJSON worker process (`blender_worker.py`) alive across
    evolutionary generations so cold startup (~2.4s) is paid once instead of every generation.
  - Exposes a compact, token-efficient declarative scene-graph & delta-patch DSL (`build_scene`,
    `patch_scene`, `mirror`, `radial_array`, `boolean_carve`) plus drop-in `apply_operations(...)`
    compatibility with `UniversalManifoldSculptor`.
  - Runs <50ms deterministic pre-VLM geometric audits (`audit_scene`) inside Blender before
    spending Vision-LLM tokens.
  - Renders Apple Silicon METAL / CUDA / CPU Cycles AgX studio beauty shots & 2x2 multi-view
    contact sheets directly from the warm scene.
  - Falls back cleanly to pure-Python `UniversalManifoldSculptor` (`sds_kernel.py`) via
    `create_sculpt_backend(prefer="auto")` when Blender is unavailable.
"""
from __future__ import annotations

import atexit
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import trimesh

_COEVO_DIR = Path(__file__).resolve().parent
if str(_COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(_COEVO_DIR))

from sculpt_backend import SculptReport, UniversalManifoldSculptor, _to_trimesh

WORKER_SCRIPT = _COEVO_DIR / "blender_worker.py"
SENTINEL = "__COEVO_JSON__:"


def find_blender_binary(explicit: str | Path | None = None) -> Path | None:
    """Locate a Blender executable portably without hardcoded user paths."""
    candidates: list[Path] = []
    if explicit:
        candidates.append(Path(explicit))
    env_bin = os.environ.get("COEVOLUTION_BLENDER_BIN") or os.environ.get("BLENDER_BIN")
    if env_bin:
        candidates.append(Path(env_bin))
    which_bin = shutil.which("blender")
    if which_bin:
        candidates.append(Path(which_bin))
    # Standard OS install paths
    candidates.extend([
        Path("/Applications/Blender.app/Contents/MacOS/Blender"),
        Path("/usr/bin/blender"),
        Path("/usr/local/bin/blender"),
        Path("/snap/bin/blender"),
    ])
    for c in candidates:
        if c.exists() and os.access(str(c), os.X_OK):
            return c
    return None


class BlenderManifoldBackend:
    """Persistent headless Blender sculpting, auditing, export, and Cycles rendering backend."""

    def __init__(self, blender_bin: str | Path | None = None, timeout_sec: float = 180.0):
        found = find_blender_binary(blender_bin)
        if found is None:
            raise FileNotFoundError(
                "Blender binary not found. Set COEVOLUTION_BLENDER_BIN or install Blender on PATH."
            )
        self.blender_bin = found
        self.timeout_sec = float(timeout_sec)
        self._proc: subprocess.Popen[str] | None = None
        self.blender_version: str = ""
        self.cycles_device: str = ""
        atexit.register(self.close)

    def start(self) -> dict[str, Any]:
        if self._proc is not None and self._proc.poll() is None:
            return {"ok": True, "blender_version": self.blender_version, "cycles_device": self.cycles_device}
        cmd = [
            str(self.blender_bin),
            "--background",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "--python",
            str(WORKER_SCRIPT),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        ready = self._read_response()
        if not ready.get("ok"):
            raise RuntimeError(f"Blender worker failed to initialize: {ready}")
        self.blender_version = str(ready.get("blender_version", ""))
        ping = self.request({"cmd": "ping"})
        self.cycles_device = str(ping.get("cycles_device", "CPU"))
        return ping

    def _read_response(self) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdout is not None
        noise: list[str] = []
        while True:
            line = self._proc.stdout.readline()
            if not line:
                stderr_tail = ""
                if self._proc.stderr is not None:
                    try:
                        stderr_tail = self._proc.stderr.read()[-1500:]
                    except Exception:
                        pass
                raise RuntimeError(
                    f"Blender worker terminated unexpectedly (rc={self._proc.poll()}).\n"
                    f"stdout tail: {' | '.join(noise[-8:])}\nstderr: {stderr_tail}"
                )
            s = line.strip()
            if s.startswith(SENTINEL):
                return json.loads(s[len(SENTINEL):])
            if s:
                noise.append(s)

    def request(self, payload: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self.start()
        assert self._proc is not None and self._proc.stdin is not None
        self._proc.stdin.write(json.dumps(payload, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        resp = self._read_response()
        if not resp.get("ok"):
            raise RuntimeError(f"Blender worker error for {payload.get('cmd')}: {resp.get('error')}\n{resp.get('traceback', '')}")
        return resp

    def reset_scene(self, materials: dict[str, Any] | None = None) -> dict[str, Any]:
        return self.request({"cmd": "reset_scene", "materials": materials or {}})

    def build_scene(
        self,
        parts: list[dict[str, Any]],
        materials: dict[str, Any] | None = None,
        booleans: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        return self.request({
            "cmd": "build_scene",
            "materials": materials or {},
            "parts": parts,
            "booleans": booleans or [],
        })

    def patch_scene(
        self,
        upsert: list[dict[str, Any]] | None = None,
        delete: list[str] | None = None,
        booleans: list[dict[str, Any]] | None = None,
        materials: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        return self.request({
            "cmd": "patch_scene",
            "materials": materials or {},
            "upsert": upsert or [],
            "delete": delete or [],
            "booleans": booleans or [],
        })

    def audit_scene(
        self,
        *,
        check_clipping: bool = True,
        clip_depth_m: float = 0.08,
        strict_clipping: bool = False,
        strict_self_intersections: bool = False,
    ) -> dict[str, Any]:
        return self.request({
            "cmd": "audit_scene",
            "check_clipping": bool(check_clipping),
            "clip_depth_m": float(clip_depth_m),
            "strict_clipping": bool(strict_clipping),
            "strict_self_intersections": bool(strict_self_intersections),
        })

    def check_mesh_validity(
        self,
        *,
        object_name: str | None = None,
        merge_scene: bool = False,
    ) -> dict[str, Any]:
        return self.request({
            "cmd": "check_mesh_validity",
            "object_name": object_name,
            "merge_scene": bool(merge_scene),
        })

    def get_state_digest(self) -> dict[str, Any]:
        return self.request({"cmd": "get_state_digest"})

    def unwrap_uvs(self, *, angle_limit_deg: float = 52.0, island_margin: float = 0.008) -> dict[str, Any]:
        return self.request({
            "cmd": "unwrap_uvs",
            "angle_limit_deg": float(angle_limit_deg),
            "island_margin": float(island_margin),
        })

    def bake_pbr_maps(
        self,
        out_dir: Path | str,
        *,
        size: int = 1024,
        samples: int = 16,
        margin_px: int = 16,
        maps: list[str] | None = None,
        reuse_uv: bool = False,
    ) -> dict[str, Any]:
        return self.request({
            "cmd": "bake_pbr_maps",
            "out_dir": str(Path(out_dir).resolve()),
            "size": int(size),
            "samples": int(samples),
            "margin_px": int(margin_px),
            "maps": maps or ["ao", "normal"],
            "reuse_uv": bool(reuse_uv),
        })

    def save_snapshot(self, path: Path | str) -> dict[str, Any]:
        return self.request({"cmd": "save_snapshot", "path": str(Path(path).resolve())})

    def restore_snapshot(self, path: Path | str) -> dict[str, Any]:
        return self.request({"cmd": "restore_snapshot", "path": str(Path(path).resolve())})

    def export_glb(self, out_path: Path | str) -> dict[str, Any]:
        return self.request({"cmd": "export_glb", "out_path": str(Path(out_path).resolve())})

    def render_cycles(
        self,
        out_path: Path | str,
        *,
        size: int = 960,
        samples: int = 48,
        views: list[list[float]] | None = None,
        clay_override: bool = False,
    ) -> dict[str, Any]:
        return self.request({
            "cmd": "render_cycles",
            "out_path": str(Path(out_path).resolve()),
            "size": int(size),
            "samples": int(samples),
            "views": views,
            "clay_override": bool(clay_override),
        })

    def render_contact_sheet(
        self,
        out_png: Path | str,
        *,
        tile_size: int = 512,
        samples: int = 32,
        views: list[list[float]] | None = None,
        clay_override: bool = False,
    ) -> dict[str, Any]:
        """Render 4 calibrated orbit views via Cycles GPU/CPU and stitch a 2x2 contact sheet PNG."""
        from PIL import Image

        default_views = [
            [0.62, -0.72, 0.34],   # Front-Right 3/4 (SE)
            [-0.62, -0.72, 0.34],  # Front-Left 3/4 (SW)
            [-0.62, 0.72, 0.36],   # Rear-Left 3/4 (NW)
            [0.62, 0.72, 0.36],    # Rear-Right 3/4 (NE)
        ]
        use_views = views or default_views
        out_p = Path(out_png).resolve()
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="coevo_sheet_") as td:
            resp = self.render_cycles(
                td,
                size=tile_size,
                samples=samples,
                views=use_views,
                clay_override=clay_override,
            )
            files = [Path(f) for f in resp.get("files", [])]
            if len(files) < 4:
                raise RuntimeError(f"Expected 4 rendered views for 2x2 sheet, got {len(files)}")
            sheet = Image.new("RGB", (tile_size * 2, tile_size * 2), (20, 22, 26))
            for idx, fp in enumerate(files[:4]):
                tile = Image.open(fp).convert("RGB").resize((tile_size, tile_size), Image.Resampling.LANCZOS)
                r, c = divmod(idx, 2)
                sheet.paste(tile, (c * tile_size, r * tile_size))
            sheet.save(str(out_p))
        return {
            "path": str(out_p),
            "device": resp.get("device"),
            "render_sec": resp.get("render_sec"),
            "sheet_size": [tile_size * 2, tile_size * 2],
        }

    def apply_operations(
        self,
        base_mesh: trimesh.Trimesh | trimesh.Scene | Path | str,
        operations: list[dict[str, Any]],
    ) -> tuple[trimesh.Trimesh, SculptReport]:
        """Drop-in compatible with `UniversalManifoldSculptor.apply_operations`."""
        in_mesh = _to_trimesh(base_mesh)
        rep = SculptReport(
            input_faces=int(len(in_mesh.faces)),
            input_volume=float(abs(in_mesh.volume)) if in_mesh.is_volume else 0.0,
        )
        with tempfile.TemporaryDirectory(prefix="coevo_blender_") as td:
            td_p = Path(td)
            in_glb = td_p / "in.glb"
            out_glb = td_p / "out.glb"
            if isinstance(base_mesh, (str, Path)) and str(base_mesh).lower().endswith((".glb", ".gltf")):
                in_glb = Path(base_mesh).resolve()
            else:
                in_mesh.export(str(in_glb))
            resp = self.request({
                "cmd": "apply_operations",
                "base_glb": str(in_glb),
                "operations": operations,
                "out_glb": str(out_glb),
            })
            out_mesh = _to_trimesh(out_glb)
            rep.operations_applied = int(resp.get("operations_applied", 0))
            rep.operations_skipped = int(resp.get("operations_skipped", 0))
            rep.log = list(resp.get("log", []))
            rep.output_faces = int(len(out_mesh.faces))
            rep.output_volume = float(abs(out_mesh.volume)) if out_mesh.is_volume else 0.0
            merged = out_mesh.copy()
            merged.merge_vertices(merge_tex=True, merge_norm=True)
            rep.is_watertight = bool(merged.is_watertight)
            return out_mesh, rep

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        finally:
            self._proc = None

    def __enter__(self) -> "BlenderManifoldBackend":
        self.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()


def create_sculpt_backend(
    prefer: str = "auto",
    blender_bin: str | Path | None = None,
) -> BlenderManifoldBackend | UniversalManifoldSculptor:
    """Factory returning `BlenderManifoldBackend` when available, else `UniversalManifoldSculptor`."""
    mode = str(prefer).lower().strip()
    if mode in ("auto", "blender"):
        found = find_blender_binary(blender_bin)
        if found is not None:
            return BlenderManifoldBackend(blender_bin=found)
        if mode == "blender":
            raise FileNotFoundError("Requested prefer='blender' but no Blender executable was found.")
    return UniversalManifoldSculptor()

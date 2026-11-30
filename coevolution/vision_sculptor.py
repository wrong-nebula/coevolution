"""Standalone Vision-Guided High-Craft Bidirectional Sculptor (Zero external binary required).

Closes the Paint -> Geometry loop on ANY arbitrary `.glb` mesh without requiring
the external C++ `pgm` engine:
  1. Shows a vision-language model (via OpenRouter, e.g. `google/gemini-4-carbon` or
     `google/gemini-4-neon`) both the current geometry render and the painted FLUX 3
     Klein target grid plus measured mesh bounds & residual cues.
  2. Receives structured high-craft `UniversalManifoldSculptor` operations using our
     SDS/CAD kernel (`cast_housing`, `filleted_box`, `sds_cylinder`, `lathe`,
     `bored_collar`, `sweep`, `curved_roof`, `arched_wall`, `carve`, `subdivide`,
     `smooth_fwn`).
  3. Validates & applies every op through watertight manifold3d CSG + Catmull-Clark
     Chaikin SDS, returning the upgraded mesh and structured telemetry.
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import sys
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import trimesh
from PIL import Image

_COEVO_DIR = str(Path(__file__).resolve().parent)
if _COEVO_DIR not in sys.path:
    sys.path.insert(0, _COEVO_DIR)

from sculpt_backend import SculptReport, UniversalManifoldSculptor, _to_trimesh


SCULPTOR_SYSTEM_PROMPT = """You are an expert 3D CAD & Subdivision Surface (SDS) modeler executing the geometry-evolution half of a Bidirectional Paint-to-Geometry Co-Evolution loop.

You are shown:
1. The CURRENT 3D geometry render (clay/shaded multi-view), and
2. The PAINTER TARGET (FLUX 3 Klein 2x2 grid) showing sculptural form, relief, bevels, curved eaves, turned collars, ribs, arches, and recesses that the current geometry lacks.

Return ONLY a JSON object with this exact structure (no prose, no markdown fences outside the JSON):
{
  "rationale": "concise 1-2 sentence summary of high-craft geometric upgrades",
  "operations": [
    {
      "op": "union" | "carve" | "intersect" | "displace_region" | "subdivide" | "smooth_fwn",
      "shape": "filleted_box" | "cast_housing" | "sds_cylinder" | "lathe" | "bored_collar" | "sweep" | "curved_roof" | "arched_wall" | "box" | "cylinder" | "cone" | "sphere",
      "label": "descriptive_part_name",
      "center": [x, y, z],
      "rotation_deg": [rx, ry, rz],
      ...shape-specific parameters...
    }
  ]
}

HIGH-CRAFT SHAPE PARAMETERS (Z is UP, meters, -Y is FRONT):
- `filleted_box`: `extents: [sx, sy, sz]`, `bevel: 0.03`, `levels: 2`, `crease: 2.4`
- `cast_housing`: `extents: [sx, sy, sz]`, `boss_inset: 0.12`, `boss_height: 0.15`, `taper_top: 0.85`, `wall_crease: 1.8`, `rim_crease: 3.0`, `levels: 2`
- `sds_cylinder`: `radius`, `radius_top` (optional), `height`, `sides: 12`, `rim_crease: 2.6`, `levels: 2`
- `lathe`: `profile_rz: [[r0, z0], [r1, z1], ...]`, `sides: 32`, `sds_levels: 1`, `closed_loop: false`
- `bored_collar`: `outer_r`, `bore_r`, `length`, `sides: 24`, `bevel: 0.008`
- `sweep`: `path_3d: [[x,y,z], ...]`, `profile_2d: [[u,v], ...]`, `scale_along: [s0, ...]`, `sds_levels: 1`
- `curved_roof`: `width`, `depth`, `rise`, `top_width`, `top_depth`, `sag: 0.28`, `corner_lift: 0.24`, `thickness: 0.16`
- `arched_wall`: `width`, `height`, `thickness`, `arch_span`, `arch_spring`, `arch_rise`

CRAFT RULES:
1. NEVER use raw un-beveled `box` when `filleted_box`, `cast_housing`, `lathe`, `bored_collar`, `sweep`, `curved_roof`, or `arched_wall` captures the silhouette better!
2. Respect the exact Z-up bounding box provided in the user prompt so every new part seats firmly onto or into the existing mesh (0 floating islands!).
3. Prefer 4–10 purposeful, high-impact sculptural operations per generation (structural ribs, turned rings, flared curved roofs, recessed arches/windows, sculpted housings).
"""


ALLOWED_OPS = {"union", "add", "difference", "carve", "intersect", "displace_region", "subdivide", "smooth_fwn"}
ALLOWED_SHAPES = {
    "box", "cylinder", "cone", "sphere", "gable", "arch",
    "cast_housing", "filleted_box", "sds_cylinder", "lathe",
    "bored_collar", "sweep", "curved_roof", "arched_wall",
}


def load_openrouter_key() -> str:
    k = os.environ.get("OPENROUTER_API_KEY") or os.environ.get("PGBENCH_OPENROUTER_KEY")
    if k:
        return k.strip()
    p = Path.home() / ".config" / "pgbench" / "openrouter.key"
    if p.exists():
        return p.read_text().strip()
    raise RuntimeError("OpenRouter key not found in OPENROUTER_API_KEY or ~/.config/pgbench/openrouter.key")


def encode_image_data_url(path: Path | str, max_side: int = 1024) -> str:
    im = Image.open(path).convert("RGB")
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Robustly extract the JSON object from an LLM response (handles fenced blocks & leading prose)."""
    text = raw_text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, flags=re.DOTALL)
    if fence:
        text = fence.group(1).strip()
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1 and end > start:
            text = text[start : end + 1]
    data = json.loads(text)
    if not isinstance(data, dict):
        raise ValueError("Expected top-level JSON object")
    return data


def sanitize_operations(ops: list[dict[str, Any]], max_ops: int = 16) -> list[dict[str, Any]]:
    """Validate and clamp vision-proposed sculpting operations before passing to manifold3d."""
    clean: list[dict[str, Any]] = []
    for raw in ops[:max_ops]:
        if not isinstance(raw, dict):
            continue
        kind = str(raw.get("op", "union")).lower().strip()
        if kind not in ALLOWED_OPS:
            continue
        item = dict(raw)
        item["op"] = kind
        if kind in ("union", "add", "difference", "carve", "intersect"):
            shape = str(item.get("shape", "filleted_box")).lower().strip()
            if shape not in ALLOWED_SHAPES:
                continue
            item["shape"] = shape
            if "levels" in item:
                item["levels"] = max(0, min(int(item["levels"]), 2))
            if "sds_levels" in item:
                item["sds_levels"] = max(0, min(int(item["sds_levels"]), 2))
            if "sides" in item:
                item["sides"] = max(6, min(int(item["sides"]), 48))
        elif kind == "subdivide":
            item["levels"] = max(1, min(int(item.get("levels", 1)), 2))
        clean.append(item)
    return clean


@dataclass
class VisionSculptResult:
    mesh: trimesh.Trimesh
    report: SculptReport
    rationale: str = ""
    proposed_ops: list[dict[str, Any]] = field(default_factory=list)
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "rationale": self.rationale,
            "proposedOpsCount": len(self.proposed_ops),
            "proposedOps": self.proposed_ops,
            "sculptReport": self.report.to_dict(),
            "usage": self.usage,
        }


class VisionManifoldSculptor:
    """Vision-guided high-craft SDS + Manifold3D sculptor via OpenRouter."""

    def __init__(
        self,
        model: str = "google/gemini-4-neon",
        effort: str = "medium",
        api_key: str | None = None,
    ) -> None:
        self.model = model
        self.effort = effort
        self._api_key = api_key
        self._kernel = UniversalManifoldSculptor()

    def propose_operations(
        self,
        mesh: trimesh.Trimesh,
        prompt: str,
        current_render_png: Path | str | None = None,
        painted_target_png: Path | str | None = None,
        residual_summary: str = "",
        max_ops: int = 12,
    ) -> tuple[list[dict[str, Any]], str, dict[str, Any]]:
        api_key = self._api_key or load_openrouter_key()
        bmin, bmax = mesh.bounds
        ext = bmax - bmin
        user_content: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": (
                    f"Asset target: {prompt}\n"
                    f"Current mesh Z-up bounds: min={np.round(bmin, 3).tolist()}, "
                    f"max={np.round(bmax, 3).tolist()}, extents={np.round(ext, 3).tolist()}, "
                    f"faces={len(mesh.faces)}, watertight={mesh.is_watertight}.\n"
                    + (f"Residual & proposal hints:\n{residual_summary}\n" if residual_summary else "")
                    + f"Propose up to {max_ops} high-craft SDS/CAD operations to elevate this geometry toward the painted target."
                ),
            }
        ]
        if current_render_png and Path(current_render_png).exists():
            user_content.append({"type": "text", "text": "Image 1 — CURRENT 3D GEOMETRY:"})
            user_content.append(
                {"type": "image_url", "image_url": {"url": encode_image_data_url(current_render_png)}}
            )
        if painted_target_png and Path(painted_target_png).exists():
            user_content.append({"type": "text", "text": "Image 2 — PAINTER TARGET (FLUX 3 Klein):"})
            user_content.append(
                {"type": "image_url", "image_url": {"url": encode_image_data_url(painted_target_png)}}
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SCULPTOR_SYSTEM_PROMPT},
                {"role": "user", "content": user_content},
            ],
            "max_tokens": 4096,
            "temperature": 0.25,
        }
        if self.effort:
            payload["reasoning"] = {"effort": self.effort}

        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/wrong-nebula/coevolution",
                "X-Title": "Co-Evolution Vision SDS Sculptor",
            },
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))

        content = data["choices"][0]["message"].get("content", "")
        if isinstance(content, list):
            content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        parsed = extract_json_payload(str(content))
        ops = sanitize_operations(parsed.get("operations", []), max_ops=max_ops)
        rationale = str(parsed.get("rationale", ""))
        usage = data.get("usage", {})
        return ops, rationale, usage

    def sculpt_mesh(
        self,
        base_mesh: trimesh.Trimesh | trimesh.Scene | Path | str,
        prompt: str,
        current_render_png: Path | str | None = None,
        painted_target_png: Path | str | None = None,
        residual_summary: str = "",
        max_ops: int = 12,
        precomputed_ops: list[dict[str, Any]] | None = None,
    ) -> VisionSculptResult:
        mesh = _to_trimesh(base_mesh)
        if precomputed_ops is not None:
            ops = sanitize_operations(precomputed_ops, max_ops=max_ops)
            rationale = "Precomputed high-craft SDS/CAD operations"
            usage: dict[str, Any] = {}
        else:
            ops, rationale, usage = self.propose_operations(
                mesh=mesh,
                prompt=prompt,
                current_render_png=current_render_png,
                painted_target_png=painted_target_png,
                residual_summary=residual_summary,
                max_ops=max_ops,
            )
        out_mesh, rep = self._kernel.apply_operations(mesh, ops)
        return VisionSculptResult(
            mesh=out_mesh,
            report=rep,
            rationale=rationale,
            proposed_ops=ops,
            model=self.model,
            usage=usage,
        )

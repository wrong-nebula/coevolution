"""Token-Optimized Vision-Guided Delta Sculptor for Warm Blender 5.3 Daemon.

Implements the Co-Evolution x Blender optimization architecture:
  - Keeps one headless Blender 5.3 worker warm across Gen 0 -> Gen 5+ (1x cold start).
  - Pins an immutable static system prompt with prompt-caching hints (`cache_control`).
  - Feeds only a compact ~12-token/part bounding-box digest (`get_state_digest`) +
    adaptive 2x2 contact sheets (768px for inner steps, 1024px for milestones).
  - LLM emits tiny JSON delta patches (`upsert` / `delete` / `booleans`) with
    `mirror: "x"|"y"|"xy"` and `radial_array` shorthands (~100-250 output tokens/gen).
  - Runs <50ms in-Blender `audit_scene` geo-gate BEFORE any next render/VLM call;
    if floating islands or non-manifold parts appear, triggers a text-only repair
    turn (0 vision tokens!) or rolls back cleanly via `restore_snapshot`.
"""
from __future__ import annotations

import json
import tempfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import sys
_COEVO_DIR = Path(__file__).resolve().parent
if str(_COEVO_DIR) not in sys.path:
    sys.path.insert(0, str(_COEVO_DIR))

from blender_backend import BlenderManifoldBackend
from vision_sculptor import encode_image_data_url, extract_json_payload, load_openrouter_key

# Immutable static prefix — kept byte-identical across generations for OpenRouter/provider prefix caching.
BLENDER_DELTA_SYSTEM_PROMPT = """You are a master 3D hard-surface & architectural sculptor operating a live Blender 5.3 modifier-stack scene via compact JSON DELTA PATCHES.
Coordinate system: Z-up meters, -Y is front, ground is Z=0.

Compare Image 1 (Current Blender 2x2 render) against Image 2 (Target photoreal concept 2x2) and the compact PARTS digest.
Emit ONLY the changed/added/deleted parts needed to push silhouette, architectural/mechanical relief, secondary craft, and proportion closer to the target.

Return ONLY valid JSON:
{
  "rationale": "1 concise sentence explaining the structural upgrade",
  "materials": { "opt_new_mat": {"rgba": [r,g,b,1], "metallic": 0.0, "roughness": 0.45} },
  "delete": ["optional_part_id_to_remove"],
  "upsert": [
    {
      "id": "unique_part_id",
      "shape": "beveled_box|cast_housing|gable_prism|lathe|bored_collar|sds_cylinder|cone|sphere|curve_tube|arched_wall|sori_roof|fender_arch|text_3d|gn_preset",
      "material": "mat_name",
      "center": [x, y, z],
      "rotation_deg": [rx, ry, rz],
      "mirror": "x|y|xy",
      "radial_array": {"count": 12, "radius": 1.1, "axis": "z", "pivot": [0,0,5.2]},
      "...shape params..."
    }
  ],
  "booleans": [
    {"target": "existing_part_id", "op": "carve", "cutter": {"shape": "beveled_box", "extents": [w,d,h], "center": [x,y,z]}}
  ]
}

Shape parameters:
- beveled_box: extents=[w,d,h], bevel=0.02, segments=3
- cast_housing: extents=[w,d,h], taper_top=0.84, rake_front=0.0, bevel=0.05, levels=2
- gable_prism: extents=[thickness,span,peak_height], ridge_axis="x|y", bevel=0.008 (exact triangular gable wall — ALWAYS use under pitched gable roofs so walls NEVER poke through roof slopes!)
- lathe: profile_rz=[[r,z],...] (local Z around center, start/end r=0 for solid), sides=32
- bored_collar: outer_r, bore_r, length, bevel
- sds_cylinder / cone: radius, radius_top, height, sides=28
- curve_tube: points=[[x,y,z],...], radius=0.04, smooth=true
- arched_wall: width, height, thickness, arch_span, arch_spring, arch_rise (center Z = bottom of wall)
- sori_roof: width, depth, rise, top_width, top_depth, sag, corner_lift, thickness, kawara_ribs=true, tile_material
- fender_arch: radius, width, thickness, arc_deg
- gn_preset: preset="roof_tiles|ashlar_courses|louver_slats|dentil_cornice|standing_seam|rivet_strip", width/length, depth/height, pitch/count (replaces 15-40 micro parts with 1 compact entry!)

Strict craft rules:
1. ZERO floating parts: every added/moved part must physically embed >=0.02m into its supporting part or ground Z=0.
2. Exploit `mirror` ("x","y","xy"), `radial_array`, and `gn_preset` so 12-40 repeated mullions, tiles, louvers, dentils, rivets, or balusters cost ONE single JSON entry!
3. Keep each delta focused and crisp (3 to 8 high-impact part upserts or boolean carves per generation). Emit compact JSON with minimal whitespace.
4. Never delete primary structural massing unless replacing it in the same patch with a higher-craft version."""


@dataclass
class DeltaGenerationResult:
    generation: int
    rationale: str
    patch: dict[str, Any]
    audit: dict[str, Any]
    usage: dict[str, Any]
    repair_turns: int = 0
    rolled_back: bool = False
    render_sec: float = 0.0
    patch_sec: float = 0.0
    sheet_path: str = ""
    glb_path: str = ""


def _strip_cache_control(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            parts = [{k: v for k, v in p.items() if k != "cache_control"} if isinstance(p, dict) else p for p in c]
            cleaned.append({**m, "content": parts})
        else:
            cleaned.append(dict(m))
    return cleaned


def _call_openrouter_json(
    *,
    api_key: str,
    model: str,
    messages: list[dict[str, Any]],
    effort: str = "low",
    max_tokens: int = 16384,
    timeout: int = 180,
) -> tuple[dict[str, Any], dict[str, Any]]:
    last_err: Exception | None = None
    for attempt in range(3):
        use_msgs = messages if attempt == 0 else _strip_cache_control(messages)
        use_effort = effort if attempt == 0 else "low"
        payload: dict[str, Any] = {
            "model": model,
            "messages": use_msgs,
            "temperature": 0.15 if attempt > 0 else 0.2,
            "max_tokens": int(max_tokens) if attempt == 0 else max(int(max_tokens), 20480),
            "reasoning": {"effort": use_effort},
        }
        if attempt < 2:
            payload["response_format"] = {"type": "json_object"}
        req = urllib.request.Request(
            "https://openrouter.ai/api/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "https://github.com/wrong-nebula/coevolution",
                "X-Title": "Co-Evolution Blender Delta Sculptor",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            choice0 = data["choices"][0]
            msg = choice0["message"]
            content = msg.get("content", "") or ""
            if isinstance(content, list):
                content = "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
            usage = data.get("usage", {}) or {}
            if not str(content).strip():
                raise ValueError(f"Empty content (finish_reason={choice0.get('finish_reason')}, usage={usage})")
            return extract_json_payload(str(content)), usage
        except Exception as exc:
            last_err = exc
    raise RuntimeError(f"OpenRouter JSON call failed after retries: {last_err}")


def _extract_usage_summary(usage: dict[str, Any]) -> dict[str, int]:
    pt = int(usage.get("prompt_tokens", 0) or 0)
    ct = int(usage.get("completion_tokens", 0) or 0)
    tt = int(usage.get("total_tokens", pt + ct) or (pt + ct))
    p_details = usage.get("prompt_tokens_details") or {}
    c_details = usage.get("completion_tokens_details") or {}
    cached = int(p_details.get("cached_tokens", 0) or 0)
    reasoning = int(c_details.get("reasoning_tokens", 0) or 0)
    return {
        "prompt_tokens": pt,
        "cached_tokens": cached,
        "uncached_prompt_tokens": max(0, pt - cached),
        "completion_tokens": ct,
        "reasoning_tokens": reasoning,
        "json_output_tokens": max(0, ct - reasoning),
        "total_tokens": tt,
    }


def _sanitize_delta_patch(raw: dict[str, Any], max_upsert: int = 12, max_booleans: int = 6) -> dict[str, Any]:
    materials = raw.get("materials") if isinstance(raw.get("materials"), dict) else {}
    delete = [str(x) for x in (raw.get("delete") or []) if isinstance(x, str)][:12]
    upsert = []
    for item in (raw.get("upsert") or [])[:max_upsert]:
        if not isinstance(item, dict) or not item.get("shape"):
            continue
        p = dict(item)
        if "levels" in p:
            p["levels"] = max(0, min(int(p["levels"]), 2))
        if "segments" in p:
            p["segments"] = max(1, min(int(p["segments"]), 4))
        if "sides" in p:
            p["sides"] = max(6, min(int(p["sides"]), 48))
        if isinstance(p.get("radial_array"), dict):
            ra = dict(p["radial_array"])
            ra["count"] = max(1, min(int(ra.get("count", 8)), 32))
            p["radial_array"] = ra
        upsert.append(p)
    booleans = []
    for b in (raw.get("booleans") or [])[:max_booleans]:
        if isinstance(b, dict) and b.get("target") and isinstance(b.get("cutter"), dict):
            booleans.append(b)
    return {
        "rationale": str(raw.get("rationale", "")),
        "materials": materials,
        "delete": delete,
        "upsert": upsert,
        "booleans": booleans,
    }


class BlenderDeltaSculptor:
    """Token-optimized multi-generation Vision -> Blender Delta Patch sculptor."""

    def __init__(
        self,
        backend: BlenderManifoldBackend,
        *,
        model: str = "google/gemini-4-neon",
        api_key: str | None = None,
    ) -> None:
        self.backend = backend
        self.model = model
        self._api_key = api_key

    def evolve_one_generation(
        self,
        *,
        generation: int,
        prompt: str,
        stage_goal: str,
        current_sheet_png: Path,
        target_sheet_png: Path,
        out_dir: Path,
        tile_size: int = 384,
        cycles_samples: int = 32,
        is_milestone: bool = False,
        effort: str = "low",
        max_repair_turns: int = 1,
        use_prompt_cache: bool = True,
        strict_clipping: bool = False,
        extra_critique: str = "",
    ) -> DeltaGenerationResult:
        api_key = self._api_key or load_openrouter_key()
        out_dir.mkdir(parents=True, exist_ok=True)
        snap_path = out_dir / f"pre_gen{generation}_snapshot.blend"
        self.backend.save_snapshot(snap_path)

        digest = self.backend.get_state_digest()
        img_max_side = 1024 if is_milestone else 768
        critique_block = f"\n\nMANDATORY QUALITY-GATE DEFECTS TO FIX:\n{extra_critique.strip()}\n" if extra_critique.strip() else ""

        if use_prompt_cache:
            sys_msg: dict[str, Any] = {
                "role": "system",
                "content": [
                    {
                        "type": "text",
                        "text": BLENDER_DELTA_SYSTEM_PROMPT,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            }
            # Place the static subject & unchanging FLUX 3 Klein target image FIRST with cache_control
            # so turns 2..N reuse cached prompt & vision tokens across generations!
            user_content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": f"Subject: {prompt}\nImage 1 = Static Target FLUX 3 Klein concept 2x2:",
                },
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(target_sheet_png, max_side=img_max_side)},
                    "cache_control": {"type": "ephemeral"},
                },
                {
                    "type": "text",
                    "text": (
                        f"Generation {generation} focus: {stage_goal}{critique_block}\n\n"
                        f"{digest['digest']}\n\n"
                        f"Image 2 = Current Blender 2x2 render. Emit a tight, high-craft JSON delta patch for Generation {generation}."
                    ),
                },
                {
                    "type": "image_url",
                    "image_url": {"url": encode_image_data_url(current_sheet_png, max_side=img_max_side)},
                },
            ]
        else:
            sys_msg = {"role": "system", "content": BLENDER_DELTA_SYSTEM_PROMPT}
            user_content = [
                {
                    "type": "text",
                    "text": (
                        f"Subject: {prompt}\n"
                        f"Generation {generation} focus: {stage_goal}{critique_block}\n\n"
                        f"{digest['digest']}\n\n"
                        f"Image 1 = Current Blender 2x2 render. Image 2 = Target FLUX 3 Klein concept 2x2.\n"
                        f"Emit a tight, high-craft JSON delta patch for Generation {generation}."
                    ),
                },
                {"type": "image_url", "image_url": {"url": encode_image_data_url(current_sheet_png, max_side=img_max_side)}},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(target_sheet_png, max_side=img_max_side)}},
            ]
        user_msg: dict[str, Any] = {"role": "user", "content": user_content}

        raw_patch, raw_usage = _call_openrouter_json(
            api_key=api_key,
            model=self.model,
            messages=[sys_msg, user_msg],
            effort=effort,
            max_tokens=8192,
        )
        total_usage = _extract_usage_summary(raw_usage)
        patch = _sanitize_delta_patch(raw_patch)

        patch_resp = self.backend.patch_scene(
            upsert=patch["upsert"],
            delete=patch["delete"],
            booleans=patch["booleans"],
            materials=patch["materials"],
        )
        audit = self.backend.audit_scene(check_clipping=True, strict_clipping=strict_clipping)

        # Zero-vision-token text-only repair loop if the <50ms in-Blender geo-gate catches defects
        repair_turns = 0
        rolled_back = False
        while not audit.get("passed", False) and repair_turns < max_repair_turns:
            repair_turns += 1
            repair_msg = {
                "role": "user",
                "content": (
                    f"IN-BLENDER GEO-GATE FAILED ({audit.get('audit_ms')}ms) — NO IMAGES NEEDED.\n"
                    f"floating_islands: {json.dumps(audit.get('floating_islands', []))}\n"
                    f"non_manifold_objects: {json.dumps(audit.get('non_manifold_objects', []))}\n"
                    f"severe_clips: {json.dumps(audit.get('severe_clips', []))}\n"
                    f"Emit a tiny JSON delta patch (reposition, resize, or delete those specific part IDs) so geo-gate passes."
                ),
            }
            rep_raw, rep_usage = _call_openrouter_json(
                api_key=api_key,
                model=self.model,
                messages=[sys_msg, {"role": "assistant", "content": json.dumps(patch)}, repair_msg],
                effort="low",
                max_tokens=2048,
            )
            ru = _extract_usage_summary(rep_usage)
            for k in total_usage:
                total_usage[k] += ru[k]
            rep_patch = _sanitize_delta_patch(rep_raw)
            self.backend.patch_scene(
                upsert=rep_patch["upsert"],
                delete=rep_patch["delete"],
                booleans=rep_patch["booleans"],
                materials=rep_patch["materials"],
            )
            audit = self.backend.audit_scene(check_clipping=True, strict_clipping=strict_clipping)

        if not audit.get("passed", False):
            # Clean transactional rollback so broken geometry never pollutes the lineage
            self.backend.restore_snapshot(snap_path)
            audit = self.backend.audit_scene()
            rolled_back = True

        glb_path = out_dir / f"gen{generation}.glb"
        sheet_path = out_dir / f"gen{generation}_cycles_2x2.png"
        self.backend.export_glb(glb_path)
        rend = self.backend.render_contact_sheet(
            sheet_path,
            tile_size=tile_size,
            samples=cycles_samples,
        )
        return DeltaGenerationResult(
            generation=generation,
            rationale=patch["rationale"],
            patch=patch,
            audit=audit,
            usage=total_usage,
            repair_turns=repair_turns,
            rolled_back=rolled_back,
            render_sec=float(rend.get("render_sec", 0.0)),
            patch_sec=float(patch_resp.get("patch_sec", 0.0)),
            sheet_path=str(sheet_path),
            glb_path=str(glb_path),
        )

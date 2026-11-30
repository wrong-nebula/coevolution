#!/usr/bin/env python3
"""Calibrated OpenRouter System One Decision Gate client (`baseten/bison-1` primary)
for Closed-Loop Bidirectional Co-Evolution & WorldTrace QA.

Follows the verified `/api/alpha/decisions` contract:
  POST https://openrouter.ai/api/alpha/decisions
  body: { "model": "baseten/bison-1", "state": [...], "questions": {...} }
  response: data["answers"]

Key calibrated practices:
  - Primary model: `baseten/bison-1` (maxConcurrency <= 3, ~$0.00022-$0.00044/eval).
  - Defect-predicate framing (`major_pose_drift`, `landmark_drift_or_collapse`,
    `fake_painted_openings`, `floating_or_clipped_geometry`, `texture_lighting_artifact`)
    instead of positive "zero drift" predicates.
  - Position-debiased pairwise comparison runs BOTH `[A|B]` and `[B|A]` (`~$0.00045/pair`)
    to eliminate ordering bias when gating `[Gen k | Gen k+1]` or `[Landmark | Candidate]`.
"""
from __future__ import annotations

import base64
import io
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from PIL import Image

DECISIONS_URL = "https://openrouter.ai/api/alpha/decisions"
DEFAULT_MODEL = "baseten/bison-1"

MODEL_MAX_CONCURRENCY = {
    "baseten/bison-1": 3,
    "baseten/groundhog-1": 8,
    "nace-ai/drex-max": 6,
}

MODEL_EST_COST_USD = {
    "baseten/bison-1": 0.00022,
    "baseten/groundhog-1": 0.00015,
    "nace-ai/drex-max": 0.00023,
}

QUALITY_SCORE_LEVELS = [
    "0 - Broken: major camera drift, collapsed/floating geometry, or severe artifacts",
    "1 - Weak: noticeable geometry mismatch, boxy/sparse massing, or harsh baked shadows",
    "2 - Acceptable: coherent silhouette with minor detail, alignment, or material flaws",
    "3 - Strong: crisp alignment, believable tectonic craft, and clean material patina",
    "4 - Exceptional: competition-grade silhouette, crisp details, zero visual flaws",
]

_SEM_LOCK = threading.Lock()
_SEMAPHORES: dict[str, threading.Semaphore] = {}


def _get_semaphore(model: str) -> threading.Semaphore:
    with _SEM_LOCK:
        if model not in _SEMAPHORES:
            cap = int(MODEL_MAX_CONCURRENCY.get(model, 3))
            _SEMAPHORES[model] = threading.Semaphore(cap)
        return _SEMAPHORES[model]


def load_openrouter_key(explicit_key: str | None = None) -> str:
    if explicit_key and explicit_key.strip():
        return explicit_key.strip()
    env_key = os.environ.get("OPENROUTER_API_KEY", "").strip()
    if env_key:
        return env_key
    pgbench = Path.home() / ".config" / "pgbench" / "openrouter.key"
    if pgbench.exists():
        val = pgbench.read_text().strip()
        if val:
            return val
    raise RuntimeError("OpenRouter API key not found (set OPENROUTER_API_KEY or ~/.config/pgbench/openrouter.key)")


def encode_image_data_url(path_or_im: Path | str | Image.Image, max_dim: int = 768, quality: int = 88) -> str:
    """Encode an image path or PIL Image as a compact JPEG data URL well inside vision context caps."""
    if isinstance(path_or_im, str) and path_or_im.startswith("data:image/"):
        return path_or_im
    im = path_or_im.convert("RGB") if isinstance(path_or_im, Image.Image) else Image.open(path_or_im).convert("RGB")
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def noul_prob(ans: Any, fallback: float = 0.0) -> float:
    """Extract calibrated P(true) in [0, 1] from an OpenRouter System One `noul` answer."""
    if not isinstance(ans, dict) or ans.get("type") == "refusal":
        return float(fallback)
    for k in ("noul", "probability"):
        v = ans.get(k)
        if isinstance(v, (int, float)):
            return float(max(0.0, min(1.0, v)))
    if isinstance(ans.get("decision"), bool) and isinstance(ans.get("confidence"), (int, float)):
        c = float(ans["confidence"])
        return max(0.0, min(1.0, c if ans["decision"] else 1.0 - c))
    dist = ans.get("probabilities") or ans.get("distribution")
    if isinstance(dist, dict):
        for k in ("true", "yes", "True", "1"):
            v = dist.get(k)
            if isinstance(v, (int, float)):
                return float(max(0.0, min(1.0, v)))
    return float(fallback)


def expected_score_1_to_5(ans: Any, levels: list[str] | None = None, fallback: float = 3.0) -> float:
    """Extract expected 1..5 score from a System One `score` answer (0..4 indexed -> 1..5 scale)."""
    levels = levels or QUALITY_SCORE_LEVELS
    if not isinstance(ans, dict) or ans.get("type") == "refusal":
        return float(fallback)
    probs = ans.get("probabilities")
    if isinstance(probs, dict):
        valid_items = [(k, float(v)) for k, v in probs.items() if isinstance(v, (int, float))]
        total_p = sum(v for _, v in valid_items)
        if total_p > 0.01:
            exp0 = 0.0
            matched = False
            for i, lvl in enumerate(levels):
                p = probs.get(str(i))
                if not isinstance(p, (int, float)):
                    p = probs.get(lvl)
                if isinstance(p, (int, float)):
                    exp0 += i * float(p)
                    matched = True
            if not matched:
                exp0 = sum(i * v for i, (_, v) in enumerate(valid_items))
            return round(1.0 + exp0 / total_p, 3)
    sc = ans.get("score")
    if isinstance(sc, (int, float)):
        return round(1.0 + float(sc), 3)
    return float(fallback)


def post_decisions(
    state: list[dict[str, Any]],
    questions: dict[str, Any],
    *,
    model: str = DEFAULT_MODEL,
    api_key: str | None = None,
    timeout: int = 60,
    max_retries: int = 4,
) -> dict[str, Any]:
    """Rate-limit-safe POST to OpenRouter `/api/alpha/decisions`."""
    key = load_openrouter_key(api_key)
    sem = _get_semaphore(model)
    payload = json.dumps({"model": model, "state": state, "questions": questions}).encode("utf-8")
    t0 = time.perf_counter()
    last_err = None

    for attempt in range(max_retries + 1):
        try:
            with sem:
                req = urllib.request.Request(
                    DECISIONS_URL,
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {key}",
                        "Content-Type": "application/json",
                        "HTTP-Referer": "https://potemkin3d.local/coevolution-v2",
                        "X-Title": "Co-Evolution v2 Bison-1 QA Gate",
                    },
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
            answers = data.get("answers") or data.get("decisions") or data.get("results") or {}
            usage = data.get("usage") or {}
            cost = usage.get("cost")
            cost_usd = float(cost) if isinstance(cost, (int, float)) else MODEL_EST_COST_USD.get(model, 0.00022)
            return {
                "ok": True,
                "model": data.get("model") or model,
                "ms": round((time.perf_counter() - t0) * 1000.0, 1),
                "costUsd": round(cost_usd, 6),
                "answers": answers,
                "usage": usage,
                "raw": data,
            }
        except urllib.error.HTTPError as e:
            err_body = e.read().decode("utf-8", errors="ignore")[:300]
            last_err = f"HTTP {e.code}: {err_body}"
            if e.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                backoff = min(16.0, 1.0 * (2 ** attempt) + random.uniform(0.15, 0.65))
                time.sleep(backoff)
                continue
            return {"ok": False, "model": model, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "costUsd": 0.0, "error": last_err, "answers": {}}
        except Exception as e:
            last_err = repr(e)[:300]
            if attempt < max_retries:
                time.sleep(min(8.0, 0.8 * (attempt + 1) + random.uniform(0.1, 0.4)))
                continue
            return {"ok": False, "model": model, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "costUsd": 0.0, "error": last_err, "answers": {}}
    return {"ok": False, "model": model, "ms": round((time.perf_counter() - t0) * 1000.0, 1), "costUsd": 0.0, "error": last_err or "unknown", "answers": {}}


def evaluate_sculptor_sheet(
    contact_sheet: Path | str,
    brief_short: str,
    *,
    landmark_path: Path | str | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any] | None:
    """Calibrated `baseten/bison-1` visual quality & defect check for `agent_sculptor.py`."""
    sheet_url = encode_image_data_url(Path(contact_sheet), max_dim=768)
    state: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"You are the architectural CAD quality gate inspecting a 2x2 procedural 3D contact sheet of: {brief_short}.\n"
                "Check for floating/clipped parts, boxy/sparse massing, fake/missing openings, and overall tectonic craft."
            ),
        },
        {"type": "text", "text": "Candidate 2x2 CAD Contact Sheet:"},
        {"type": "image_url", "image_url": {"url": sheet_url}},
    ]
    has_landmark = bool(landmark_path and Path(landmark_path).exists())
    if has_landmark:
        state.append({"type": "text", "text": "Frozen Canonical Landmark Reference (target identity/proportions):"})
        state.append({"type": "image_url", "image_url": {"url": encode_image_data_url(Path(landmark_path), max_dim=768)}})

    questions: dict[str, Any] = {
        "floating_or_clipped_geometry": {
            "type": "noul",
            "instructions": "Does the 2x2 CAD contact sheet show visibly floating/detached parts, awkward interpenetrating collisions, or open broken cavities?",
            "criteria": {
                "true": "Parts visibly float detached in mid-air, clip/interpenetrate awkwardly, or leave broken open cavities.",
                "false": "All architectural parts connect solidly with clean junctions and coherent enclosed massing.",
            },
        },
        "boxy_or_sparse_massing": {
            "type": "noul",
            "instructions": "Does the 3D model still look overly primitive, boxy, or sparse with blank slab walls lacking real architectural relief/openings?",
            "criteria": {
                "true": "The structure reads as bare primitive boxes or flat blank slabs lacking architectural trim, openings, and proportion craft.",
                "false": "The structure has articulated tectonic details, real recessed openings/moldings, and convincing architectural proportions.",
            },
        },
        "fake_painted_openings": {
            "type": "noul",
            "instructions": "Are major doors, windows, or overhangs missing real 3D physical depth/reveals where the architecture requires recessed openings?",
            "criteria": {
                "true": "Major doors, windows, or structural overhangs are missing real 3D recessed openings or physical reveals.",
                "false": "Openings, jambs, sills, and roof overhangs have real 3D physical depth and clean geometry.",
            },
        },
        "craft_quality": {
            "type": "score",
            "instructions": "Overall architectural proportion, tectonic craft, silhouette richness, and structural cleanliness of the 3D model.",
            "criteria": QUALITY_SCORE_LEVELS,
        },
    }
    if has_landmark:
        questions["landmark_drift_or_collapse"] = {
            "type": "noul",
            "instructions": "Has the candidate 3D model drifted away from the frozen canonical landmark's core building silhouette, proportion, or identity?",
            "criteria": {
                "true": "The candidate lost key proportions, roofline profile, or recognizable architectural identity compared to the frozen landmark.",
                "false": "The candidate preserves the frozen landmark's core identity and silhouette while refining architectural detail.",
            },
        }

    resp = post_decisions(state, questions, model=model, api_key=api_key)
    if not resp.get("ok"):
        return None
    a = resp["answers"]
    floating = round(noul_prob(a.get("floating_or_clipped_geometry"), 0.0), 3)
    boxy = round(noul_prob(a.get("boxy_or_sparse_massing"), 0.0), 3)
    fake_open = round(noul_prob(a.get("fake_painted_openings"), 0.0), 3)
    landmark_drift = round(noul_prob(a.get("landmark_drift_or_collapse"), 0.0), 3) if has_landmark else 0.0
    quality = expected_score_1_to_5(a.get("craft_quality"), QUALITY_SCORE_LEVELS, 3.0)

    if floating >= 0.55 or landmark_drift >= 0.60 or quality < 2.5:
        verdict = "floating_or_clipped_or_drifted"
    elif boxy >= 0.55 or fake_open >= 0.60 or quality < 3.4:
        verdict = "minor_detail_or_proportion_gap"
    else:
        verdict = "excellent_craft_no_defects"

    return {
        "model": resp["model"],
        "verdict": verdict,
        "qualityScore": quality,
        "floatingOrClipped": floating,
        "boxyOrSparse": boxy,
        "fakePaintedOpenings": fake_open,
        "landmarkDrift": landmark_drift,
        "ms": resp["ms"],
        "costUsd": resp["costUsd"],
    }


def evaluate_painted_view_admission(
    clay_path: Path | str,
    painted_path: Path | str,
    *,
    view_id: str = "view",
    asset_name: str = "building",
    landmark_tile_path: Path | str | None = None,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Pre-projection `baseten/bison-1` view admission gate for `mv_grid_paint.mjs` & Potemkin Baker v2."""
    state: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"You are the pre-projection texture admission gate for 3D UV projection onto '{asset_name}' (view '{view_id}').\n"
                "Image 1 is the EXACT 3D geometry render (ground-truth camera pose and silhouette).\n"
                "Image 2 is the AI-painted candidate that will be back-projected onto the 3D UV atlas."
            ),
        },
        {"type": "text", "text": "Image 1 — 3D Geometry Reference:"},
        {"type": "image_url", "image_url": {"url": encode_image_data_url(Path(clay_path), max_dim=768)}},
        {"type": "text", "text": "Image 2 — Painted Candidate View:"},
        {"type": "image_url", "image_url": {"url": encode_image_data_url(Path(painted_path), max_dim=768)}},
    ]
    has_lm = bool(landmark_tile_path and Path(landmark_tile_path).exists())
    if has_lm:
        state.append({"type": "text", "text": "Image 3 — Frozen Canonical Landmark Reference (expected material palette & identity):"})
        state.append({"type": "image_url", "image_url": {"url": encode_image_data_url(Path(landmark_tile_path), max_dim=768)}})

    questions: dict[str, Any] = {
        "major_pose_drift": {
            "type": "noul",
            "instructions": "Did Image 2 noticeably shift, zoom, rotate, or distort the camera angle or building silhouette compared to Image 1? Judge ONLY 3D silhouette and camera alignment.",
            "criteria": {
                "true": "Image 2 clearly shifted, zoomed, rotated, or warped the building outline, roofline, or opening placement relative to Image 1.",
                "false": "Image 2 matches the camera angle, perspective, building silhouette, and opening positions of Image 1.",
            },
        },
        "hallucinated_geometry": {
            "type": "noul",
            "instructions": "Did Image 2 invent unwanted extra objects or structures not present in Image 1 (e.g. trees, people, cars, background buildings, or extra roofs)?",
            "criteria": {
                "true": "Image 2 added significant extra objects, foliage, figures, or structures not present in Image 1.",
                "false": "Image 2 only painted realistic surface materials onto the existing geometry of Image 1 on a clean backdrop.",
            },
        },
        "harsh_baked_shadows": {
            "type": "noul",
            "instructions": "Does Image 2 contain harsh directional sunlit cast shadows or blown-out highlights instead of soft even overcast illumination?",
            "criteria": {
                "true": "Sharp hard-edged sunlit cast shadows or strong directional sun glare are baked across the facade.",
                "false": "Lighting is soft, diffused, and even overcast suitable for relightable 3D PBR albedo textures.",
            },
        },
        "fake_painted_openings": {
            "type": "noul",
            "instructions": "Are major architectural openings (windows/doors) or deep overhangs painted flat onto blank slabs in Image 2 where real 3D geometry is missing in Image 1?",
            "criteria": {
                "true": "Important openings or deep projections are painted flat onto blank walls and need real 3D geometry.",
                "false": "The 3D geometry in Image 1 already has physical relief/openings matching Image 2.",
            },
        },
        "projection_quality": {
            "type": "score",
            "instructions": "Overall suitability of Image 2 for back-projection onto the 3D UV atlas (alignment, crispness, realistic patina, neutral lighting).",
            "criteria": QUALITY_SCORE_LEVELS,
        },
    }
    if has_lm:
        questions["landmark_drift_or_collapse"] = {
            "type": "noul",
            "instructions": "Did Image 2 drastically drift away from Image 3's canonical material palette, weathering style, or building identity?",
            "criteria": {
                "true": "Image 2 dramatically changed the building's material color palette, architectural style, or landmark identity compared to Image 3.",
                "false": "Image 2 stays visually consistent with Image 3's canonical palette, materials, and architectural identity.",
            },
        }

    resp = post_decisions(state, questions, model=model, api_key=api_key)
    if not resp.get("ok"):
        return {
            "ok": False,
            "viewId": view_id,
            "model": model,
            "error": resp.get("error"),
            "admitted": True,
            "action": "admit_fallback",
            "viewWeightMul": 1.0,
            "costUsd": 0.0,
        }

    a = resp["answers"]
    pose_drift = round(noul_prob(a.get("major_pose_drift"), 0.0), 3)
    hallucinated = round(noul_prob(a.get("hallucinated_geometry"), 0.0), 3)
    harsh_shadow = round(noul_prob(a.get("harsh_baked_shadows"), 0.0), 3)
    fake_open = round(noul_prob(a.get("fake_painted_openings"), 0.0), 3)
    lm_drift = round(noul_prob(a.get("landmark_drift_or_collapse"), 0.0), 3) if has_lm else 0.0
    quality = expected_score_1_to_5(a.get("projection_quality"), QUALITY_SCORE_LEVELS, 3.5)

    reasons = []
    if pose_drift >= 0.58:
        reasons.append(f"major_pose_drift ({int(pose_drift * 100)}%)")
    if hallucinated >= 0.65:
        reasons.append(f"hallucinated_geometry ({int(hallucinated * 100)}%)")
    if lm_drift >= 0.68:
        reasons.append(f"landmark_drift_or_collapse ({int(lm_drift * 100)}%)")
    if harsh_shadow >= 0.75:
        reasons.append(f"harsh_baked_shadows ({int(harsh_shadow * 100)}%)")
    if fake_open >= 0.68:
        reasons.append(f"fake_painted_openings ({int(fake_open * 100)}%)")

    if pose_drift >= 0.58 or hallucinated >= 0.65 or quality < 2.6:
        action = "reject"
        admitted = False
        weight_mul = 0.02
    elif fake_open >= 0.68:
        action = "flag_procgen"
        admitted = True
        weight_mul = round(max(0.45, min(1.0, (quality / 4.0) * (1.0 - 0.35 * pose_drift))), 3)
    else:
        action = "admit"
        admitted = True
        weight_mul = round(max(0.55, min(1.15, (quality / 3.8) * (1.0 - 0.3 * pose_drift - 0.2 * lm_drift))), 3)

    admission_score = round(quality - 1.4 * pose_drift - 1.1 * hallucinated - 0.6 * lm_drift - 0.4 * harsh_shadow, 3)

    return {
        "ok": True,
        "viewId": view_id,
        "model": resp["model"],
        "ms": resp["ms"],
        "costUsd": resp["costUsd"],
        "admitted": admitted,
        "action": action,
        "admissionScore": admission_score,
        "qualityScore": quality,
        "viewWeightMul": weight_mul,
        "probabilities": {
            "majorPoseDrift": pose_drift,
            "hallucinatedGeometry": hallucinated,
            "harshBakedShadows": harsh_shadow,
            "fakePaintedOpenings": fake_open,
            "landmarkDrift": lm_drift,
        },
        "reasons": reasons,
    }


def evaluate_pairwise_debiased(
    img_a: Path | str,
    img_b: Path | str,
    *,
    label_a: str = "Baseline (Gen k / Frozen Landmark)",
    label_b: str = "Candidate (Gen k+1)",
    mode: str = "progression",
    context: str = "Half-Life 2 City 17 architectural 3D asset",
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Position-debiased pairwise `baseten/bison-1` comparison running BOTH [A|B] and [B|A] (~$0.00045/pair).

    Eliminates ordering bias when checking:
      - `mode="progression"`: Did Candidate B regress visually compared to Baseline A?
      - `mode="landmark"`: Did Candidate B suffer landmark identity drift or collapse vs Frozen Landmark A?
    """
    url_a = encode_image_data_url(Path(img_a), max_dim=768)
    url_b = encode_image_data_url(Path(img_b), max_dim=768)

    def _run_order(first_url: str, second_url: str, first_lbl: str, second_lbl: str) -> dict[str, Any]:
        state = [
            {
                "type": "text",
                "text": (
                    f"Pairwise 3D architectural QA for {context}.\n"
                    f"Compare Image 1 ({first_lbl}) and Image 2 ({second_lbl}) for silhouette coherence, "
                    "material crispness, projection seam cleanliness, and faithful architectural identity."
                ),
            },
            {"type": "text", "text": f"Image 1 ({first_lbl}):"},
            {"type": "image_url", "image_url": {"url": first_url}},
            {"type": "text", "text": f"Image 2 ({second_lbl}):"},
            {"type": "image_url", "image_url": {"url": second_url}},
        ]
        questions = {
            "second_visually_better": {
                "type": "noul",
                "instructions": "Overall, is Image 2 higher architectural & visual quality (sharper detail, cleaner textures/seams, stronger tectonic realism) than Image 1?",
                "criteria": {
                    "true": "Image 2 is clearly equal-or-better in architectural detail, crispness, and visual coherence than Image 1.",
                    "false": "Image 1 is clearly sharper, cleaner, or more architecturally coherent than Image 2.",
                },
            },
            "second_regressed_or_degraded": {
                "type": "noul",
                "instructions": "Does Image 2 introduce obvious visual regressions compared to Image 1 (new projection smears, broken silhouette, washed-out/muddied textures, or floating defects)?",
                "criteria": {
                    "true": "Image 2 visibly degraded compared to Image 1 with new smears, broken geometry, or muddied textures.",
                    "false": "Image 2 has no significant visual regression relative to Image 1.",
                },
            },
            "landmark_drift_or_collapse": {
                "type": "noul",
                "instructions": "Do Image 1 and Image 2 look like completely different buildings or palettes rather than the same canonical building identity?",
                "criteria": {
                    "true": "Image 1 and Image 2 suffered severe landmark drift—different palette, style, or collapsed architectural identity.",
                    "false": "Image 1 and Image 2 clearly depict the same canonical building identity and cohesive palette.",
                },
            },
        }
        return post_decisions(state, questions, model=model, api_key=api_key)

    r_ab = _run_order(url_a, url_b, label_a, label_b)
    r_ba = _run_order(url_b, url_a, label_b, label_a)

    if not r_ab.get("ok") or not r_ba.get("ok"):
        return {
            "ok": False,
            "mode": mode,
            "model": model,
            "error": r_ab.get("error") or r_ba.get("error"),
            "costUsd": round(float(r_ab.get("costUsd", 0)) + float(r_ba.get("costUsd", 0)), 6),
        }

    ab = r_ab["answers"]
    ba = r_ba["answers"]

    # Position-debiased probabilities:
    # P(B better than A) = 0.5 * (P_AB(2nd better) + (1 - P_BA(2nd better)))
    p_b_better_ab = noul_prob(ab.get("second_visually_better"), 0.5)
    p_a_better_ba = noul_prob(ba.get("second_visually_better"), 0.5)
    p_b_better = round(0.5 * (p_b_better_ab + (1.0 - p_a_better_ba)), 3)

    # P(B regressed vs A) = P_AB(2nd regressed); symmetry diagnostic = P_BA(2nd regressed)
    p_b_regressed = round(noul_prob(ab.get("second_regressed_or_degraded"), 0.0), 3)
    p_a_regressed = round(noul_prob(ba.get("second_regressed_or_degraded"), 0.0), 3)
    net_regression = round(max(0.0, p_b_regressed - 0.35 * p_a_regressed), 3)

    # Symmetric landmark drift across both orders
    p_drift = round(0.5 * (
        noul_prob(ab.get("landmark_drift_or_collapse"), 0.0)
        + noul_prob(ba.get("landmark_drift_or_collapse"), 0.0)
    ), 3)

    # Consistency gap between [A|B] and flipped [B|A] (0 = perfectly position-consistent)
    position_bias_gap = round(abs(p_b_better_ab - (1.0 - p_a_better_ba)), 3)

    blocked = bool(p_drift >= 0.62 or (mode == "progression" and net_regression >= 0.60 and p_b_better < 0.38))
    verdict = "FAIL_DRIFT" if p_drift >= 0.62 else ("FAIL_REGRESSION" if blocked else ("PASS_IMPROVED" if p_b_better >= 0.52 else "PASS_STABLE"))

    return {
        "ok": True,
        "mode": mode,
        "model": r_ab["model"],
        "verdict": verdict,
        "blocked": blocked,
        "candidateBetterProb": p_b_better,
        "candidateRegressedProb": p_b_regressed,
        "netRegressionProb": net_regression,
        "landmarkDriftProb": p_drift,
        "positionBiasGap": position_bias_gap,
        "orderAB": {"secondBetter": round(p_b_better_ab, 3), "secondRegressed": p_b_regressed},
        "orderBA": {"secondBetter": round(p_a_better_ba, 3), "secondRegressed": p_a_regressed},
        "ms": round(r_ab["ms"] + r_ba["ms"], 1),
        "costUsd": round(r_ab["costUsd"] + r_ba["costUsd"], 6),
    }


def triage_proposal_crop(
    crop_path: Path | str,
    proposal_meta: dict[str, Any],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
) -> dict[str, Any]:
    """Optional `baseten/bison-1` proposal triage separating real architectural details from lighting/texture noise."""
    pid = proposal_meta.get("id", "P00")
    zone = proposal_meta.get("zone", "facade")
    tier = proposal_meta.get("tier", "TIER_2_STRUCTURAL_ORNAMENT")
    mean_r = proposal_meta.get("mean_residual_deg", 0.0)

    state = [
        {
            "type": "text",
            "text": (
                f"You are triaging 3D Co-Evolution Proposal {pid} ({zone}, initial tier={tier}, Δθ={mean_r}°).\n"
                "The image is a 3-panel crop: LEFT = current 3D clay geometry, CENTER = painted architectural target, "
                "RIGHT = normal residual heatmap.\n"
                "Decide whether the painted difference represents a REAL missing architectural/sculptural feature "
                "versus mere flat paint weathering, grime, or directional lighting/shadow noise."
            ),
        },
        {"type": "image_url", "image_url": {"url": encode_image_data_url(Path(crop_path), max_dim=768)}},
    ]
    questions = {
        "texture_lighting_artifact": {
            "type": "noul",
            "instructions": "Is the difference between LEFT (clay) and CENTER (painted) merely flat surface weathering, grime, paint mottling, or cast-shadow lighting noise rather than a real 3D architectural feature?",
            "criteria": {
                "true": "It is only flat surface staining, grime, color mottling, or shadow/lighting artifact—no real 3D architectural detail is missing.",
                "false": "CENTER clearly depicts a real physical architectural element (window, molding, cornice, pipe, bracket, balcony, signage board, louver, or protrusion).",
            },
        },
        "needs_3d_geometry": {
            "type": "noul",
            "instructions": "Does the architectural element in CENTER require real 3D protruding/recessed geometry (Tier 2) rather than shallow surface relief/grooves (Tier 1)?",
            "criteria": {
                "true": "Requires real 3D sculpted/protruding/recessed geometry (e.g. cornice, overhang, window recess, balcony, strut, pipe, cupola, frame).",
                "false": "Can be handled cleanly as shallow surface relief/grooves or flat painted patina without adding 3D mesh volume.",
            },
        },
        "detail_value": {
            "type": "score",
            "instructions": "Architectural value of sculpting this proposal into the 3D procedural kit.",
            "criteria": QUALITY_SCORE_LEVELS,
        },
    }
    resp = post_decisions(state, questions, model=model, api_key=api_key)
    if not resp.get("ok"):
        return {"ok": False, "id": pid, "decision": "keep_fallback", "costUsd": 0.0, "error": resp.get("error")}

    a = resp["answers"]
    artifact_p = round(noul_prob(a.get("texture_lighting_artifact"), 0.0), 3)
    needs_3d_p = round(noul_prob(a.get("needs_3d_geometry"), 0.5), 3)
    value_score = expected_score_1_to_5(a.get("detail_value"), QUALITY_SCORE_LEVELS, 3.0)

    if artifact_p >= 0.65:
        decision = "reject_artifact"
        recommended_tier = "REJECT_ARTIFACT"
    elif needs_3d_p < 0.42:
        decision = "demote_tier1"
        recommended_tier = "TIER_1_SHALLOW_RELIEF"
    else:
        decision = "admit_tier2"
        recommended_tier = "TIER_2_STRUCTURAL_ORNAMENT"

    return {
        "ok": True,
        "id": pid,
        "model": resp["model"],
        "decision": decision,
        "recommendedTier": recommended_tier,
        "textureLightingArtifactProb": artifact_p,
        "needs3dGeometryProb": needs_3d_p,
        "detailValueScore": value_score,
        "ms": resp["ms"],
        "costUsd": resp["costUsd"],
    }


def _cli():
    import argparse

    ap = argparse.ArgumentParser(description="CLI wrapper for calibrated baseten/bison-1 visual QA")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_view = sub.add_parser("view", help="Pre-projection view admission check")
    p_view.add_argument("--clay", required=True)
    p_view.add_argument("--painted", required=True)
    p_view.add_argument("--landmark", default="")
    p_view.add_argument("--view-id", default="v0")
    p_view.add_argument("--asset", default="building")
    p_view.add_argument("--model", default=DEFAULT_MODEL)

    p_pair = sub.add_parser("pairwise", help="Position-debiased [A|B] & [B|A] comparison")
    p_pair.add_argument("--img-a", required=True)
    p_pair.add_argument("--img-b", required=True)
    p_pair.add_argument("--label-a", default="Baseline")
    p_pair.add_argument("--label-b", default="Candidate")
    p_pair.add_argument("--mode", choices=["progression", "landmark"], default="progression")
    p_pair.add_argument("--context", default="City 17 architectural 3D asset")
    p_pair.add_argument("--model", default=DEFAULT_MODEL)

    p_sheet = sub.add_parser("sheet", help="Sculptor 2x2 CAD contact sheet gate")
    p_sheet.add_argument("--sheet", required=True)
    p_sheet.add_argument("--brief", default="architectural kit module")
    p_sheet.add_argument("--landmark", default="")
    p_sheet.add_argument("--model", default=DEFAULT_MODEL)

    args = ap.parse_args()
    if args.cmd == "view":
        res = evaluate_painted_view_admission(
            args.clay, args.painted, view_id=args.view_id, asset_name=args.asset,
            landmark_tile_path=args.landmark or None, model=args.model,
        )
    elif args.cmd == "pairwise":
        res = evaluate_pairwise_debiased(
            args.img_a, args.img_b, label_a=args.label_a, label_b=args.label_b,
            mode=args.mode, context=args.context, model=args.model,
        )
    else:
        res = evaluate_sculptor_sheet(
            args.sheet, args.brief, landmark_path=args.landmark or None, model=args.model,
        )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    _cli()

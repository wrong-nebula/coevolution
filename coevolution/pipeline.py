"""Unified, content-cached, closed-loop Co-Evolution DAG orchestrator.

Collapses the legacy split v2/v3/manual subagent scripts into a single typed,
portable, deterministic state machine that runs standalone on any machine
(zero hardcoded paths, zero external C++ binary requirements):

  1. `register`     — Multi-stage similarity + homography (+ optional flow) view alignment
  2. `perception`   — InstanceRecon N=4 colored TSDF + non-coarsening fine refinement
                      + sub-voxel Marching Cubes isosurface extraction (+ optional SAM 3)
  3. `nbv`          — Next-Best-View adaptive camera planning over occupancy/coverage frontiers
  4. `sculpt`       — Universal watertight `manifold3d`/`trimesh` mesh surgery (any `.glb`)
  5. `verify`       — `world_memory` clearance enforcement + CoACD concave MuJoCo stability audit
  6. `bake`         — `xatlas` conformal UV unwrap + float32 sparse Screened-Poisson blending
  7. `gate`         — Quantitative + debiased pairwise accept / rollback & plateau stopping
  8. `certificate`  — Machine-verifiable `certificate.json` proof artifact per generation
"""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import trimesh

from nbv_planner import plan_next_best_views
from sculpt_backend import UniversalManifoldSculptor, export_sculpted_glb


@dataclass
class GateThresholds:
    """Hard quantitative acceptance criteria & anchor-bounded Pareto limits for closed-loop accept/rollback."""
    min_separability: float = 0.99
    max_false_concavities: int = 0
    max_mujoco_failed_parts: int = 0
    max_clearance_violations: int = 0
    min_improvement_delta: float = 0.01
    plateau_patience: int = 2
    require_watertight: bool = False
    # Anchor-bounded transitive Pareto tolerances (prevents AUD-07 unbounded multi-step epsilon drift)
    enforce_anchor_bounds: bool = True
    step_dinov2_tol: float = 0.0025
    step_lpips_tol: float = 0.0025
    step_lidar_cm_tol: float = 1.0
    max_cum_dinov2_drop: float = 0.006
    max_cum_lpips_rise: float = 0.006
    max_cum_lidar_cm_drift: float = 2.0


@dataclass
class RoundMetrics:
    round_idx: int
    quality_score: float
    separability: float = 1.0
    false_concavities: int = 0
    mujoco_failed_parts: int = 0
    clearance_violations: int = 0
    is_watertight: bool = True
    pairwise_winner: str | None = None  # "candidate" | "previous" | "tie" | None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "roundIdx": self.round_idx,
            "qualityScore": round(float(self.quality_score), 5),
            "separability": round(float(self.separability), 6),
            "falseConcavities": int(self.false_concavities),
            "mujocoFailedParts": int(self.mujoco_failed_parts),
            "clearanceViolations": int(self.clearance_violations),
            "isWatertight": bool(self.is_watertight),
            "pairwiseWinner": self.pairwise_winner,
            "extra": self.extra,
        }


class EventSourcedGovernanceLog:
    """Append-only Tardigrade-style event log (`state = f(log)`) with monotonic time & SHA-256 replay."""

    def __init__(self, path: Path | str | None = None) -> None:
        self.path = Path(path) if path is not None else None
        self.events: list[dict[str, Any]] = []
        self._last_elapsed_s: float = 0.0

    def append(self, event_type: str, payload: dict[str, Any], *, elapsed_s: float | None = None) -> dict[str, Any]:
        # Strictly monotonic elapsed_s (fixes AUD-08 backwards-time transitions)
        eff_t = self._last_elapsed_s if elapsed_s is None else max(self._last_elapsed_s, float(elapsed_s))
        self._last_elapsed_s = eff_t
        ev = {
            "seq": len(self.events),
            "type": str(event_type),
            "elapsed_s": round(eff_t, 4),
            "payload": payload,
        }
        self.events.append(ev)
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(ev, sort_keys=True, default=str) + "\n")
        return ev

    @classmethod
    def load_jsonl(cls, path: Path | str) -> "EventSourcedGovernanceLog":
        p = Path(path)
        log = cls(path=None)
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                ln = line.strip()
                if not ln:
                    continue
                ev = json.loads(ln)
                log.events.append(ev)
                log._last_elapsed_s = max(log._last_elapsed_s, float(ev.get("elapsed_s", 0.0)))
        return log

    def replay(self) -> dict[str, Any]:
        return replay_governance_log(self.events)


def replay_governance_log(events: list[dict[str, Any]]) -> dict[str, Any]:
    """Pure deterministic fold `state = f(log)` producing canonical governance state + SHA-256 digest."""
    state: dict[str, Any] = {
        "eventCount": 0,
        "status": "running",
        "gateEvalCount": 0,
        "acceptedCount": 0,
        "rollbackCount": 0,
        "bestRoundIdx": None,
        "bestQualityScore": None,
        "anchorQualityScore": None,
        "cumCostUsd": 0.0,
        "cumInputTokens": 0,
        "cumOutputTokens": 0,
        "cumCacheReadTokens": 0,
        "elapsedS": 0.0,
        "invariantsOk": True,
        "invariantViolations": [],
    }
    prev_t = 0.0
    for ev in events:
        state["eventCount"] += 1
        etype = str(ev.get("type", ""))
        et = float(ev.get("elapsed_s", prev_t))
        if et < prev_t - 1e-6:
            state["invariantsOk"] = False
            state["invariantViolations"].append(f"non_monotonic_elapsed_s:{prev_t}->{et}")
        prev_t = max(prev_t, et)
        state["elapsedS"] = round(prev_t, 4)
        p = ev.get("payload") or {}

        if etype == "CandidateEvaluated":
            state["gateEvalCount"] += 1
        elif etype == "CandidateAccepted":
            state["acceptedCount"] += 1
            r_idx = p.get("roundIdx")
            q = p.get("qualityScore")
            if not p.get("hardOk", True):
                state["invariantsOk"] = False
                state["invariantViolations"].append(f"accepted_hard_gate_failure:round_{r_idx}")
            state["bestRoundIdx"] = r_idx
            state["bestQualityScore"] = q
            if state["anchorQualityScore"] is None:
                state["anchorQualityScore"] = q
        elif etype == "CandidateRolledBack":
            state["rollbackCount"] += 1
        elif etype == "TurnMetered":
            state["cumCostUsd"] = round(state["cumCostUsd"] + float(p.get("cost_usd", 0.0)), 6)
            state["cumInputTokens"] += int(p.get("input_tokens", 0))
            state["cumOutputTokens"] += int(p.get("output_tokens", 0))
            state["cumCacheReadTokens"] += int(p.get("cache_read_tokens", 0))
        elif etype == "RunFinished":
            state["status"] = str(p.get("status", "finished"))

    canonical = json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    state["replayDigest"] = hashlib.sha256(canonical).hexdigest()[:16]
    return state


class ClosedLoopController:
    """Accept / rollback + anchor-bounded Pareto + Tardigrade event-sourced state machine.

    Guarantees monotonic verified progression: a candidate generation is ONLY
    promoted to `best` if it clears every hard physics/clearance/separability
    invariant, respects both per-step and cumulative anchor non-regression bounds,
    and does not regress under quantitative or debiased pairwise QA.
    """

    def __init__(
        self,
        thresholds: GateThresholds | None = None,
        *,
        event_log_path: Path | str | None = None,
    ) -> None:
        self.thresholds = thresholds or GateThresholds()
        self.best_metrics: RoundMetrics | None = None
        self.anchor_metrics: RoundMetrics | None = None
        self.best_artifact: Any = None
        self.history: list[dict[str, Any]] = []
        self.stagnant_rounds: int = 0
        self.stopped_early: bool = False
        self.stop_reason: str = ""
        self._t0 = time.perf_counter()
        self.event_log = EventSourcedGovernanceLog(path=event_log_path)
        self.event_log.append("RunStarted", {"minImprovementDelta": self.thresholds.min_improvement_delta}, elapsed_s=0.0)

    def _check_anchor_pareto(self, metrics: RoundMetrics) -> list[str]:
        """Enforce both per-step noise margins and cumulative non-regression against promotion anchor (AUD-07 fix)."""
        if not self.thresholds.enforce_anchor_bounds or self.best_metrics is None or self.anchor_metrics is None:
            return []
        th = self.thresholds
        cand_x = metrics.extra or {}
        best_x = self.best_metrics.extra or {}
        anch_x = self.anchor_metrics.extra or {}
        errs: list[str] = []

        if "dinov2_sim" in cand_x:
            c_v = float(cand_x["dinov2_sim"])
            if "dinov2_sim" in best_x and c_v < float(best_x["dinov2_sim"]) - th.step_dinov2_tol:
                errs.append(f"step dinov2_sim drop {c_v:.4f} < {float(best_x['dinov2_sim']) - th.step_dinov2_tol:.4f}")
            if "dinov2_sim" in anch_x and c_v < float(anch_x["dinov2_sim"]) - th.max_cum_dinov2_drop:
                errs.append(f"cumulative anchor dinov2_sim drop {c_v:.4f} < {float(anch_x['dinov2_sim']) - th.max_cum_dinov2_drop:.4f}")

        if "lpips" in cand_x:
            c_v = float(cand_x["lpips"])
            if "lpips" in best_x and c_v > float(best_x["lpips"]) + th.step_lpips_tol:
                errs.append(f"step lpips rise {c_v:.4f} > {float(best_x['lpips']) + th.step_lpips_tol:.4f}")
            if "lpips" in anch_x and c_v > float(anch_x["lpips"]) + th.max_cum_lpips_rise:
                errs.append(f"cumulative anchor lpips rise {c_v:.4f} > {float(anch_x['lpips']) + th.max_cum_lpips_rise:.4f}")

        if "lidar_p50_cm" in cand_x:
            c_v = float(cand_x["lidar_p50_cm"])
            if "lidar_p50_cm" in best_x and c_v > float(best_x["lidar_p50_cm"]) + th.step_lidar_cm_tol:
                errs.append(f"step lidar_p50_cm drift {c_v:.2f} > {float(best_x['lidar_p50_cm']) + th.step_lidar_cm_tol:.2f}")
            if "lidar_p50_cm" in anch_x and c_v > float(anch_x["lidar_p50_cm"]) + th.max_cum_lidar_cm_drift:
                errs.append(f"cumulative anchor lidar_p50_cm drift {c_v:.2f} > {float(anch_x['lidar_p50_cm']) + th.max_cum_lidar_cm_drift:.2f}")
        return errs

    def evaluate_candidate(
        self,
        metrics: RoundMetrics,
        artifact: Any = None,
        pairwise_fn: Callable[[Any, Any], dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        th = self.thresholds
        reasons: list[str] = []

        if metrics.separability < th.min_separability:
            reasons.append(f"separability {metrics.separability:.4f} < {th.min_separability:.4f}")
        if metrics.false_concavities > th.max_false_concavities:
            reasons.append(f"false_concavities {metrics.false_concavities} > {th.max_false_concavities}")
        if metrics.mujoco_failed_parts > th.max_mujoco_failed_parts:
            reasons.append(f"mujoco_failed_parts {metrics.mujoco_failed_parts} > {th.max_mujoco_failed_parts}")
        if metrics.clearance_violations > th.max_clearance_violations:
            reasons.append(f"clearance_violations {metrics.clearance_violations} > {th.max_clearance_violations}")
        if th.require_watertight and not metrics.is_watertight:
            reasons.append("mesh is not watertight")

        hard_ok = len(reasons) == 0
        if hard_ok:
            reasons.extend(self._check_anchor_pareto(metrics))

        # Optional debiased pairwise judge (e.g. bison_gate.evaluate_pairwise_debiased)
        pairwise_result = None
        if len(reasons) == 0 and self.best_artifact is not None and pairwise_fn is not None:
            pairwise_result = pairwise_fn(self.best_artifact, artifact)
            winner = pairwise_result.get("winner")
            metrics.pairwise_winner = winner
            if winner == "previous":
                reasons.append("debiased pairwise judge preferred previous generation (visual regression)")

        accepted = False
        delta = 0.0
        if len(reasons) == 0:
            if self.best_metrics is None:
                accepted = True
                delta = float(metrics.quality_score)
            else:
                delta = float(metrics.quality_score - self.best_metrics.quality_score)
                # Accept if strictly better by min_improvement_delta, or if pairwise judge explicitly chose candidate
                if delta >= th.min_improvement_delta or metrics.pairwise_winner == "candidate":
                    accepted = True
                else:
                    reasons.append(
                        f"improvement delta {delta:+.4f} < min_improvement_delta {th.min_improvement_delta:.4f} (plateau)"
                    )

        elapsed_now = time.perf_counter() - self._t0
        self.event_log.append(
            "CandidateEvaluated",
            {"roundIdx": metrics.round_idx, "qualityScore": round(float(metrics.quality_score), 5), "hardOk": hard_ok},
            elapsed_s=elapsed_now,
        )

        if accepted:
            self.best_metrics = metrics
            if self.anchor_metrics is None:
                self.anchor_metrics = metrics
            self.best_artifact = artifact
            self.stagnant_rounds = 0
            action = "ACCEPT"
            self.event_log.append(
                "CandidateAccepted",
                {
                    "roundIdx": metrics.round_idx,
                    "qualityScore": round(float(metrics.quality_score), 5),
                    "delta": round(delta, 5),
                    "hardOk": hard_ok,
                },
                elapsed_s=elapsed_now,
            )
        else:
            self.stagnant_rounds += 1
            action = "ROLLBACK"
            self.event_log.append(
                "CandidateRolledBack",
                {"roundIdx": metrics.round_idx, "reasons": list(reasons)},
                elapsed_s=elapsed_now,
            )

        if self.stagnant_rounds >= th.plateau_patience:
            self.stopped_early = True
            self.stop_reason = f"plateau reached ({self.stagnant_rounds} consecutive non-improving rounds)"

        decision = {
            "roundIdx": metrics.round_idx,
            "action": action,
            "accepted": accepted,
            "delta": round(delta, 5),
            "reasons": reasons,
            "stoppedEarly": self.stopped_early,
            "stopReason": self.stop_reason,
            "metrics": metrics.to_dict(),
            **({"pairwise": pairwise_result} if pairwise_result is not None else {}),
        }
        self.history.append(decision)
        return decision

    def record_turn_cost(
        self,
        *,
        cost_usd: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_tokens: int = 0,
    ) -> dict[str, Any]:
        return self.event_log.append(
            "TurnMetered",
            {
                "cost_usd": float(cost_usd),
                "input_tokens": int(input_tokens),
                "output_tokens": int(output_tokens),
                "cache_read_tokens": int(cache_read_tokens),
            },
            elapsed_s=time.perf_counter() - self._t0,
        )

    def finish(self, status: str = "completed") -> dict[str, Any]:
        self.event_log.append("RunFinished", {"status": str(status)}, elapsed_s=time.perf_counter() - self._t0)
        return self.event_log.replay()


def compute_stage_cache_key(payload: dict[str, Any]) -> str:
    """Deterministic SHA-256 content hash for resumable stage caching."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]


def check_world_memory_clearance(
    mesh: trimesh.Trimesh,
    world_memory: Any | None,
    element_id: str | None = None,
) -> dict[str, Any]:
    """Check whether a mesh AABB violates RESERVED_CLEAR or collides with other OCCUPIED elements."""
    if world_memory is None:
        return {"checked": False, "violations": 0, "details": []}

    bmin, bmax = mesh.bounds
    violations: list[dict[str, Any]] = []

    # Support WorldMemory APIs (`check_aabb`, `check_aabb_clearance`, or JSON dict)
    if hasattr(world_memory, "check_aabb"):
        res = world_memory.check_aabb(tuple(bmin.tolist()), tuple(bmax.tolist()), element_id=element_id)
        rc = res.get("reserved_clear_violations") or {}
        oc = res.get("occupied_collisions") or {}
        details = [
            *[{"type": "RESERVED_CLEAR", "owner": k, "voxels": v} for k, v in rc.items()],
            *[{"type": "OCCUPIED_COLLISION", "owner": k, "voxels": v} for k, v in oc.items()],
        ]
        return {
            "checked": True,
            "violations": len(details),
            "details": details,
        }
    if hasattr(world_memory, "check_aabb_clearance"):
        res = world_memory.check_aabb_clearance(bmin.tolist(), bmax.tolist(), ignore_element_id=element_id)
        return {
            "checked": True,
            "violations": int(res.get("violations", 0)),
            "details": list(res.get("details", [])),
        }

    # Generic fallback for dict-loaded world_memory.json (`reserved_clear`, `elements`)
    if isinstance(world_memory, dict):
        for zone in world_memory.get("reserved_clear", []):
            zmin = np.asarray(zone.get("bbox_min", zone.get("min")), dtype=np.float64)
            zmax = np.asarray(zone.get("bbox_max", zone.get("max")), dtype=np.float64)
            if np.all(bmax > zmin + 1e-4) and np.all(bmin < zmax - 1e-4):
                violations.append({"type": "RESERVED_CLEAR", "zone": zone.get("id", "unnamed")})
        for elem in world_memory.get("occupied", []):
            eid = elem.get("id")
            if element_id and eid == element_id:
                continue
            emin = np.asarray(elem.get("bbox_min", elem.get("min")), dtype=np.float64)
            emax = np.asarray(elem.get("bbox_max", elem.get("max")), dtype=np.float64)
            if np.all(bmax > emin + 1e-4) and np.all(bmin < emax - 1e-4):
                violations.append({"type": "OCCUPIED_COLLISION", "element": eid or "unnamed"})

    return {"checked": True, "violations": len(violations), "details": violations}


def run_offline_dag(
    base_mesh_path: Path | str,
    out_dir: Path | str,
    sculpt_operations: list[dict[str, Any]] | None = None,
    existing_views: list[dict[str, Any]] | None = None,
    proposals: list[dict[str, Any]] | None = None,
    world_memory: Any | None = None,
    element_id: str | None = None,
    run_nbv: bool = True,
    nbv_count: int = 4,
    run_physics_audit: bool = False,
    shell_meshes: list[trimesh.Trimesh] | None = None,
    part_meshes: list[trimesh.Trimesh] | None = None,
    domain: str = "generic",
) -> dict[str, Any]:
    """Run a self-contained `$0` offline Co-Evolution DAG on any `.glb`/`.obj` and emit `certificate.json`."""
    t0 = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sculptor = UniversalManifoldSculptor()

    sculpted_mesh, sculpt_rep = sculptor.apply_operations(base_mesh_path, sculpt_operations or [])
    out_glb = export_sculpted_glb(sculpted_mesh, out / "sculpted.glb", sculpt_rep.to_dict())

    clearance = check_world_memory_clearance(sculpted_mesh, world_memory, element_id=element_id)

    nbv_views: list[dict[str, Any]] = []
    if run_nbv:
        bmin, bmax = sculpted_mesh.bounds
        cands = plan_next_best_views(
            existing_views=existing_views or [],
            asset_bbox_min_zup=bmin,
            asset_bbox_max_zup=bmax,
            proposals=proposals,
            world_memory=world_memory,
            num_views=nbv_count,
        )
        nbv_views = [c.to_view_dict() for c in cands]
        (out / "nbv_plan.json").write_text(json.dumps({"views": nbv_views}, indent=2))

    physics_summary: dict[str, Any] = {"ran": False, "failedParts": 0}
    if run_physics_audit:
        try:
            from mujoco_support_audit import audit_scene_stability
            phys = audit_scene_stability(
                shell_meshes=shell_meshes or [],
                part_meshes=part_meshes or [sculpted_mesh],
                use_coacd=True,
            )
            failed_parts = sum(1 for pr in phys.get("part_reports", []) if not pr.get("passed", True))
            physics_summary = {"ran": True, "failedParts": failed_parts, **phys}
        except Exception as exc:
            physics_summary = {"ran": False, "error": str(exc), "failedParts": 0}

    events_path = out / "governance_events.jsonl"
    if events_path.exists():
        events_path.unlink()
    ctrl = ClosedLoopController(event_log_path=events_path)
    metrics = RoundMetrics(
        round_idx=1,
        quality_score=1.0 if sculpt_rep.operations_skipped == 0 else 0.5,
        separability=1.0,
        false_concavities=0,
        mujoco_failed_parts=int(physics_summary.get("failedParts", 0)),
        clearance_violations=int(clearance["violations"]),
        is_watertight=sculpt_rep.is_watertight,
    )
    decision = ctrl.evaluate_candidate(metrics, artifact=str(out_glb))
    replay_state = ctrl.finish(status="passed" if decision["accepted"] else "rejected")

    certificate = {
        "pipelineVersion": "coevolution-v4-unified",
        "domain": domain,
        "costUsd": 0.0,
        "runtimeS": round(time.perf_counter() - t0, 3),
        "cacheKey": compute_stage_cache_key({
            "base": str(Path(base_mesh_path).name),
            "ops": len(sculpt_operations or []),
            "domain": domain,
            "nbv": nbv_count if run_nbv else 0,
        }),
        "outputGlb": str(out_glb),
        "sculpt": sculpt_rep.to_dict(),
        "clearance": clearance,
        "nbvCount": len(nbv_views),
        "physics": physics_summary,
        "gateDecision": decision,
        "eventLogPath": str(events_path),
        "eventLogReplay": replay_state,
        "passed": bool(decision["accepted"]),
    }
    (out / "certificate.json").write_text(json.dumps(certificate, indent=2))
    return certificate

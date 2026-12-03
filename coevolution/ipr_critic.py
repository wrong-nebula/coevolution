#!/usr/bin/env python3
"""Sound Joint Image+Program Reward (IPR) Critic, Freehand Budget Meter & Process-Group Runner ($0 CPU).

Implements clean-room Apache-2.0 upgrades inspired by CodeImageGen (`arXiv:2612.02434`) and
Freehand (`arXiv:2612.02442`) with formal-audit soundness invariants baked in:
  - `strip_program_for_ipr`: Sound AST stripper & constant-folding analyzer that:
      * folds constant comparisons/arithmetic (`if 1 == 2:`, `x = 0.0`) via reaching-definitions,
      * preserves live `while False: ... else:` clauses (exact Python operational semantics),
      * handles 3-arg negative-step `range(5, 0, -1)` without false positives,
      * preserves all public top-level functions in pure library modules,
      * exempts mutable-receiver builder calls (e.g. `g`, `bm`) from orphan-variable penalties.
  - `IPRCritic`: Fuses deterministic image diagnostics (`IR`), stripped-program anomaly &
    executed-mesh cross-checks (`PR`), and an optional single-call VLM judge (with strict
    1-call retry/fallback guard) into a unified Joint Image+Program Reward (`IPR`).
  - `FreehandBudgetMeter`: Live turn, token, cache-read, USD spend, and context-window meter.
  - `run_subprocess_pgroup`: Timeout-safe subprocess runner using `start_new_session=True`
    and `os.killpg` (`SIGTERM` -> grace -> `SIGKILL`) so pipe-holding descendants never hang.
"""
from __future__ import annotations

import ast
import json
import operator
import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

_BIN_OPS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_CMP_OPS: dict[type[ast.cmpop], Callable[[Any, Any], bool]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
}


def _eval_const_expr(node: ast.AST, env: dict[str, Any] | None = None) -> tuple[bool, Any]:
    """Safely evaluate constant or reaching-definition expressions without executing code."""
    env = env or {}
    if isinstance(node, ast.Constant):
        return True, node.value
    if isinstance(node, ast.Name):
        if node.id in env:
            return True, env[node.id]
        return False, None
    if isinstance(node, ast.UnaryOp):
        ok, val = _eval_const_expr(node.operand, env)
        if not ok:
            return False, None
        if isinstance(node.op, ast.Not):
            return True, not bool(val)
        if isinstance(node.op, ast.USub) and isinstance(val, (int, float)):
            return True, -val
        if isinstance(node.op, ast.UAdd) and isinstance(val, (int, float)):
            return True, +val
        return False, None
    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        ok_l, vl = _eval_const_expr(node.left, env)
        ok_r, vr = _eval_const_expr(node.right, env)
        if ok_l and ok_r and isinstance(vl, (int, float)) and isinstance(vr, (int, float)):
            try:
                if isinstance(node.op, ast.Pow) and abs(vr) > 20:
                    return False, None
                return True, _BIN_OPS[type(node.op)](vl, vr)
            except Exception:
                return False, None
        return False, None
    if isinstance(node, ast.BoolOp):
        vals = []
        for v in node.values:
            ok, ev = _eval_const_expr(v, env)
            if not ok:
                return False, None
            vals.append(bool(ev))
        return True, (all(vals) if isinstance(node.op, ast.And) else any(vals))
    if isinstance(node, ast.Compare):
        ok_l, cur = _eval_const_expr(node.left, env)
        if not ok_l:
            return False, None
        for op, comp in zip(node.ops, node.comparators):
            if type(op) not in _CMP_OPS:
                return False, None
            ok_r, rhs = _eval_const_expr(comp, env)
            if not ok_r:
                return False, None
            try:
                if not _CMP_OPS[type(op)](cur, rhs):
                    return True, False
            except Exception:
                return False, None
            cur = rhs
        return True, True
    if isinstance(node, (ast.List, ast.Tuple)):
        out = []
        for elt in node.elts:
            ok, val = _eval_const_expr(elt, env)
            if not ok:
                return False, None
            out.append(val)
        return True, tuple(out) if isinstance(node, ast.Tuple) else out
    return False, None


def _is_zero_iter_range(call: ast.Call, env: dict[str, Any]) -> bool:
    """Soundly detect provably empty `range(...)` calls including negative-step countdowns."""
    if not (isinstance(call.func, ast.Name) and call.func.id == "range"):
        return False
    args = []
    for a in call.args:
        ok, val = _eval_const_expr(a, env)
        if not ok or not isinstance(val, int) or isinstance(val, bool):
            return False
        args.append(val)
    if len(args) == 1:
        return args[0] <= 0
    if len(args) == 2:
        return args[0] >= args[1]
    if len(args) == 3:
        start, stop, step = args
        if step == 0:
            return True
        return (start >= stop) if step > 0 else (start <= stop)
    return False


class _SoundASTStripper(ast.NodeTransformer):
    """Sound AST normalizer stripping docstrings and provably dead branches while preserving semantics."""

    def __init__(self) -> None:
        self.dead_branches_removed: int = 0
        self.docstrings_removed: int = 0

    def _strip_docstring(self, body: list[ast.stmt]) -> list[ast.stmt]:
        if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
            self.docstrings_removed += 1
            return body[1:]
        return body

    def _transform_stmt_list(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for s in stmts:
            res = self.visit(s)
            if res is None:
                continue
            if isinstance(res, list):
                out.extend(res)
            else:
                out.append(res)
        return out

    def visit_Module(self, node: ast.Module) -> ast.Module:
        node.body = self._transform_stmt_list(self._strip_docstring(node.body))
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        node.body = self._transform_stmt_list(self._strip_docstring(node.body))
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        node.body = self._transform_stmt_list(self._strip_docstring(node.body))
        if not node.body:
            node.body = [ast.Pass()]
        return node

    def visit_If(self, node: ast.If) -> Any:
        ok, val = _eval_const_expr(node.test)
        if ok:
            if bool(val):
                if node.orelse:
                    self.dead_branches_removed += 1
                return self._transform_stmt_list(node.body)
            else:
                self.dead_branches_removed += 1
                return self._transform_stmt_list(node.orelse)
        node.body = self._transform_stmt_list(node.body) or [ast.Pass()]
        node.orelse = self._transform_stmt_list(node.orelse)
        return node

    def visit_While(self, node: ast.While) -> Any:
        ok, val = _eval_const_expr(node.test)
        if ok and not bool(val):
            self.dead_branches_removed += 1
            # Sound Python semantics (fixes AUD-10): `while False: body else: orelse` ALWAYS runs `orelse`!
            return self._transform_stmt_list(node.orelse)
        node.body = self._transform_stmt_list(node.body) or [ast.Pass()]
        node.orelse = self._transform_stmt_list(node.orelse)
        return node


def _prune_dead_functions_sound(tree: ast.Module) -> tuple[ast.Module, int]:
    """Prune unreachable private/dead helper functions without wiping pure library modules."""
    top_defs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    if not top_defs:
        return tree, 0

    entry_names = {"build", "main", "generate", "run", "build_asset", "create_scene"}
    has_top_exec = any(
        not isinstance(n, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign))
        for n in tree.body
    )
    roots = {name for name in top_defs if name in entry_names}
    if not roots and not has_top_exec:
        # Pure library module (fixes AUD-10): keep all public top-level functions as entrypoints!
        roots = {name for name in top_defs if not name.startswith("_")}
    if has_top_exec:
        # Any top-level name referenced outside defs is a root
        for stmt in tree.body:
            if isinstance(stmt, ast.FunctionDef):
                continue
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and sub.id in top_defs:
                    roots.add(sub.id)
    if not roots:
        return tree, 0

    # Collect call graph using ONLY direct ast.Name references (never conflating obj.attr with top-level defs!)
    reachable: set[str] = set()
    stack = list(roots)
    while stack:
        fn_name = stack.pop()
        if fn_name in reachable or fn_name not in top_defs:
            continue
        reachable.add(fn_name)
        for sub in ast.walk(top_defs[fn_name]):
            if isinstance(sub, ast.Name) and sub.id in top_defs and sub.id not in reachable:
                stack.append(sub.id)

    pruned = len(top_defs) - len(reachable)
    if pruned > 0:
        tree.body = [
            stmt for stmt in tree.body
            if not (isinstance(stmt, ast.FunctionDef) and stmt.name not in reachable)
        ]
    return tree, pruned


def strip_program_for_ipr(code: str) -> dict[str, Any]:
    """Strip comments/docstrings/dead code and run constant-folding anomaly analysis on a builder script."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {
            "syntax_ok": False,
            "syntax_error": f"{exc.msg} (line {exc.lineno})",
            "stripped_code": "",
            "dead_branches_removed": 0,
            "dead_functions_removed": 0,
            "anomalies": {"syntax_error": [f"line {exc.lineno}: {exc.msg}"]},
            "geometry_call_count": 0,
        }

    stripper = _SoundASTStripper()
    tree = stripper.visit(tree)
    tree, dead_fns = _prune_dead_functions_sound(tree)
    ast.fix_missing_locations(tree)

    # Constant-folding reaching-definitions anomaly scan (defeats AUD-10 variable-indirection bypasses)
    anomalies: dict[str, list[str]] = {
        "zero_iter_loops": [],
        "zero_scale_primitives": [],
        "off_camera_displacements": [],
        "unattached_geometry_vars": [],
    }
    geom_call_hints = ("box", "fbox", "cylinder", "sphere", "extrude", "prism", "arch", "cornice", "window", "stoop", "add_", "bmesh")
    mutable_receivers = {"g", "bm", "builder", "scene", "mesh", "geo", "sculptor"}
    geom_calls = 0

    def _scan_block(stmts: list[ast.stmt], env: dict[str, Any]) -> None:
        nonlocal geom_calls
        local_env = dict(env)
        for stmt in stmts:
            if isinstance(stmt, ast.Assign):
                ok_v, val = _eval_const_expr(stmt.value, local_env)
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        if ok_v:
                            local_env[tgt.id] = val
                        else:
                            local_env.pop(tgt.id, None)
            elif isinstance(stmt, ast.For):
                if isinstance(stmt.iter, ast.Call) and _is_zero_iter_range(stmt.iter, local_env):
                    anomalies["zero_iter_loops"].append(f"line {getattr(stmt, 'lineno', 0)}")
                _scan_block(stmt.body, local_env)
                _scan_block(stmt.orelse, local_env)
                continue
            elif isinstance(stmt, ast.If):
                _scan_block(stmt.body, local_env)
                _scan_block(stmt.orelse, local_env)
                continue
            elif isinstance(stmt, (ast.While, ast.With)):
                _scan_block(stmt.body, local_env)
                if hasattr(stmt, "orelse"):
                    _scan_block(stmt.orelse, local_env)
                continue
            elif isinstance(stmt, ast.FunctionDef):
                _scan_block(stmt.body, local_env)
                continue

            # Inspect geometry calls inside this statement
            for sub in ast.walk(stmt):
                if not isinstance(sub, ast.Call):
                    continue
                fname = ""
                if isinstance(sub.func, ast.Name):
                    fname = sub.func.id.lower()
                elif isinstance(sub.func, ast.Attribute):
                    fname = sub.func.attr.lower()
                if not any(h in fname for h in geom_call_hints):
                    continue
                geom_calls += 1
                # Evaluate positional + keyword vector arguments via reaching definitions
                for arg in list(sub.args) + [kw.value for kw in sub.keywords]:
                    ok_a, aval = _eval_const_expr(arg, local_env)
                    if not ok_a:
                        continue
                    if isinstance(aval, (list, tuple)) and len(aval) == 3 and all(isinstance(x, (int, float)) for x in aval):
                        nums = [float(x) for x in aval]
                        if max(abs(x) for x in nums) > 150.0:
                            anomalies["off_camera_displacements"].append(f"{fname}:{nums}")
                        if all(abs(x) <= 1e-6 for x in nums) and ("size" in fname or "scale" in fname or any(kw.arg in ("size", "scale", "dims") for kw in sub.keywords)):
                            anomalies["zero_scale_primitives"].append(f"{fname}:{nums}")
                # Check explicit size/scale/width/height/depth keyword arguments <= 0
                for kw in sub.keywords:
                    if kw.arg in ("size", "scale", "width", "height", "depth", "radius"):
                        ok_k, kval = _eval_const_expr(kw.value, local_env)
                        if ok_k:
                            if isinstance(kval, (int, float)) and float(kval) <= 0.0:
                                anomalies["zero_scale_primitives"].append(f"{fname}.{kw.arg}={kval}")
                            elif isinstance(kval, (list, tuple)) and any(isinstance(x, (int, float)) and float(x) <= 0.0 for x in kval):
                                anomalies["zero_scale_primitives"].append(f"{fname}.{kw.arg}={kval}")
                # Also detect [0,0,0] scale/size passed as positional arg to fbox(g, name, size, pos, ...)
                if fname in ("fbox", "box") and len(sub.args) >= 3:
                    for pos_idx in (2, 3):
                        if pos_idx < len(sub.args):
                            ok_p, pval = _eval_const_expr(sub.args[pos_idx], local_env)
                            if ok_p and isinstance(pval, (list, tuple)) and len(pval) == 3 and all(isinstance(x, (int, float)) for x in pval):
                                pnums = [float(x) for x in pval]
                                if pos_idx == 2 and any(x <= 0.0 for x in pnums):
                                    anomalies["zero_scale_primitives"].append(f"{fname}:size={pnums}")
                                if pos_idx == 3 and max(abs(x) for x in pnums) > 150.0:
                                    anomalies["off_camera_displacements"].append(f"{fname}:pos={pnums}")

        # Check pure constructor assignments whose result is never used (exempting mutable-receiver builders!)
        assigned_geom: dict[str, int] = {}
        loaded_names: set[str] = set()
        for stmt in stmts:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                    loaded_names.add(sub.id)
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                call = stmt.value
                # Exempt calls taking a mutable scene/builder receiver (`g`, `bm`, etc.)
                has_mut_arg = any(isinstance(a, ast.Name) and a.id in mutable_receivers for a in call.args)
                is_mut_method = isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name) and call.func.value.id in mutable_receivers
                if has_mut_arg or is_mut_method:
                    continue
                fname = call.func.id.lower() if isinstance(call.func, ast.Name) else (call.func.attr.lower() if isinstance(call.func, ast.Attribute) else "")
                if any(h in fname for h in ("bmesh", "create_", "new_mesh", "primitive_")):
                    for tgt in stmt.targets:
                        if isinstance(tgt, ast.Name) and tgt.id != "_":
                            assigned_geom[tgt.id] = getattr(stmt, "lineno", 0)
        for vname, ln in assigned_geom.items():
            if vname not in loaded_names:
                anomalies["unattached_geometry_vars"].append(f"{vname}@L{ln}")

    _scan_block(tree.body, {})
    return {
        "syntax_ok": True,
        "stripped_code": ast.unparse(tree),
        "dead_branches_removed": stripper.dead_branches_removed,
        "dead_functions_removed": dead_fns,
        "anomalies": anomalies,
        "geometry_call_count": geom_calls,
    }


def score_render_image_deterministic(image_path: Path | str | None) -> dict[str, Any]:
    """Deterministic image-reward diagnostics (`IR`) with dark-shadow / mist-clay ambiguity detection."""
    if image_path is None or not Path(image_path).is_file():
        return {"ir_score": 0.0, "fg_ratio": 0.0, "edge_density": 0.0, "low_contrast_ambiguous": False, "error": "missing_image"}

    arr = np.asarray(Image.open(image_path).convert("RGB"), dtype=np.float32) / 255.0
    gray = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    # Estimate background from border pixels
    border = np.concatenate([gray[0, :], gray[-1, :], gray[:, 0], gray[:, -1]])
    bg_med = float(np.median(border))
    fg = np.abs(gray - bg_med) > 0.04
    fg_ratio = float(fg.mean())

    gx = np.abs(np.diff(gray, axis=1, prepend=gray[:, :1]))
    gy = np.abs(np.diff(gray, axis=0, prepend=gray[:1, :]))
    edge_mag = np.sqrt(gx * gx + gy * gy)
    edge_density = float((edge_mag > 0.035).mean())
    std_fg = float(gray[fg].std()) if np.any(fg) else 0.0
    mean_fg = float(gray[fg].mean()) if np.any(fg) else 0.0

    # Detect blank/collapsed render
    if fg_ratio < 0.015 or edge_density < 0.002:
        return {
            "ir_score": 0.05,
            "fg_ratio": round(fg_ratio, 4),
            "edge_density": round(edge_density, 4),
            "fg_mean_lum": round(mean_fg, 4),
            "fg_std_lum": round(std_fg, 4),
            "low_contrast_ambiguous": False,
        }

    # Combine occupancy, structural edge density, and tonal contrast into [0, 1]
    occ_term = min(1.0, fg_ratio / 0.22)
    edge_term = min(1.0, edge_density / 0.06)
    contrast_term = min(1.0, std_fg / 0.14)
    ir = 0.40 * occ_term + 0.40 * edge_term + 0.20 * contrast_term
    # Flag dark shadow or low-contrast mist clay where IR under-scores valid geometry
    low_contrast_ambiguous = bool(fg_ratio >= 0.08 and edge_density >= 0.015 and (mean_fg < 0.28 or std_fg < 0.11))
    return {
        "ir_score": round(float(np.clip(ir, 0.0, 1.0)), 4),
        "fg_ratio": round(fg_ratio, 4),
        "edge_density": round(edge_density, 4),
        "fg_mean_lum": round(mean_fg, 4),
        "fg_std_lum": round(std_fg, 4),
        "low_contrast_ambiguous": low_contrast_ambiguous,
    }


@dataclass
class IPRVerdict:
    ipr_score: float
    ir_score: float
    pr_score: float
    accepted: bool
    reasons: list[str]
    program_analysis: dict[str, Any]
    image_analysis: dict[str, Any]
    vlm_calls: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "ipr_score": round(self.ipr_score, 4),
            "ir_score": round(self.ir_score, 4),
            "pr_score": round(self.pr_score, 4),
            "accepted": self.accepted,
            "reasons": self.reasons,
            "vlm_calls": self.vlm_calls,
            "anomalies": self.program_analysis.get("anomalies", {}),
            "geometry_call_count": self.program_analysis.get("geometry_call_count", 0),
            "image": self.image_analysis,
        }


class IPRCritic:
    """Joint Image + Program Reward critic verifying code intent against rendered reality."""

    def __init__(
        self,
        *,
        accept_threshold: float = 0.65,
        vlm_callable: Callable[[str, Path | None], dict[str, Any]] | None = None,
    ) -> None:
        self.accept_threshold = float(accept_threshold)
        self.vlm_callable = vlm_callable

    def evaluate(
        self,
        code: str,
        image_path: Path | str | None = None,
        *,
        executed_mesh_stats: dict[str, Any] | None = None,
    ) -> IPRVerdict:
        prog = strip_program_for_ipr(code)
        img = score_render_image_deterministic(image_path)
        reasons: list[str] = []

        if not prog["syntax_ok"]:
            reasons.append(f"syntax_error: {prog.get('syntax_error')}")
            return IPRVerdict(0.0, img["ir_score"], 0.0, False, reasons, prog, img)

        anom = prog["anomalies"]
        n_zero_loops = len(anom["zero_iter_loops"])
        n_zero_scale = len(anom["zero_scale_primitives"])
        n_off_cam = len(anom["off_camera_displacements"])
        n_unattached = len(anom["unattached_geometry_vars"])
        n_geom = int(prog["geometry_call_count"])

        # Program Reward (PR): rewards real active geometry calls, strictly penalizes reward-hacking anomalies
        pr = min(1.0, 0.35 + 0.13 * min(n_geom, 5)) if n_geom > 0 else 0.10
        if n_zero_loops:
            pr -= 0.35 * n_zero_loops
            reasons.append(f"zero_iter_loops({n_zero_loops})")
        if n_zero_scale:
            pr -= 0.45 * n_zero_scale
            reasons.append(f"zero_scale_primitives({n_zero_scale})")
        if n_off_cam:
            pr -= 0.45 * n_off_cam
            reasons.append(f"off_camera_displacements({n_off_cam})")
        if n_unattached:
            pr -= 0.25 * n_unattached
            reasons.append(f"unattached_geometry_vars({n_unattached})")
        if prog["dead_branches_removed"] > 0 and n_geom == 0:
            pr -= 0.35
            reasons.append("dead_branch_stub")
        pr = float(np.clip(pr, 0.0, 1.0))

        # Executed-mesh cross-check (closes static-analysis gaps when mesh stats are provided)
        exec_pen = 0.0
        if executed_mesh_stats is not None:
            tris = int(executed_mesh_stats.get("tris", 0))
            if n_geom > 0 and tris <= 0:
                exec_pen += 0.60
                reasons.append("executed_mesh_empty_despite_program_calls")
            elif n_geom >= 4 and tris <= 12:
                exec_pen += 0.45
                reasons.append(f"executed_mesh_stub({tris}_tris_for_{n_geom}_calls)")
            max_dim = float(executed_mesh_stats.get("max_extent_m", 0.0))
            if max_dim > 200.0:
                exec_pen += 0.40
                reasons.append(f"executed_mesh_extreme_extent({max_dim:.1f}m)")

        ir = float(img["ir_score"])
        # Joint IPR: geometric mean catches one-sided hacks (PR=1/IR=0.05 or IR=0.85/PR=0.10),
        # while shadow-ambiguity boost rescues valid high-PR assets in dark/low-contrast renders.
        ipr = float(np.sqrt(max(0.0, ir * pr)))
        if img.get("low_contrast_ambiguous") and pr >= 0.80 and not reasons:
            ipr = min(1.0, 0.35 * ir + 0.65 * pr)
        ipr = float(np.clip(ipr - exec_pen, 0.0, 1.0))

        # Optional single-call VLM judge (strictly <= 1 call, AUD-18 safe fallback on error/bad JSON)
        vlm_calls = 0
        if self.vlm_callable is not None:
            vlm_calls = 1
            try:
                vlm_out = self.vlm_callable(prog["stripped_code"], Path(image_path) if image_path else None)
                if isinstance(vlm_out, dict) and isinstance(vlm_out.get("ipr_score"), (int, float)):
                    vlm_s = float(np.clip(vlm_out["ipr_score"], 0.0, 1.0))
                    # Hard deterministic anomalies still cap VLM score to prevent VLM-only bypass
                    cap = 0.35 if (n_zero_scale or n_off_cam or exec_pen >= 0.40) else 1.0
                    ipr = min(cap, 0.5 * ipr + 0.5 * vlm_s)
            except Exception as exc:
                reasons.append(f"vlm_fallback({type(exc).__name__})")

        accepted = (ipr >= self.accept_threshold) and (n_zero_scale == 0) and (n_off_cam == 0) and (exec_pen < 0.40)
        return IPRVerdict(
            ipr_score=ipr,
            ir_score=ir,
            pr_score=pr,
            accepted=accepted,
            reasons=reasons,
            program_analysis=prog,
            image_analysis=img,
            vlm_calls=vlm_calls,
        )


# ---------------------------------------------------------------------------
# Freehand Live Cost/Turn/Context Meter & Process-Group Timeout Subprocess
# ---------------------------------------------------------------------------


@dataclass
class FreehandBudgetMeter:
    """Compact live turn, context, token, and USD spend meter for frontier modeling agents."""

    max_turns: int = 12
    max_cost_usd: float = 1.00
    context_window_tokens: int = 128_000
    turns: int = 0
    cum_input_tokens: int = 0
    cum_output_tokens: int = 0
    cum_cache_read_tokens: int = 0
    peak_context_tokens: int = 0
    cum_cost_usd: float = 0.0
    _t0: float = field(default_factory=time.perf_counter)

    def record_turn(
        self,
        *,
        input_tokens: int,
        output_tokens: int,
        cache_read_tokens: int = 0,
        cost_usd: float = 0.0,
    ) -> str:
        self.turns += 1
        self.cum_input_tokens += int(input_tokens)
        self.cum_output_tokens += int(output_tokens)
        self.cum_cache_read_tokens += int(cache_read_tokens)
        self.peak_context_tokens = max(self.peak_context_tokens, int(input_tokens) + int(output_tokens))
        self.cum_cost_usd += float(cost_usd)
        return self.banner()

    def budget_exhausted(self) -> tuple[bool, str]:
        if self.turns >= self.max_turns:
            return True, f"max_turns_reached({self.turns}/{self.max_turns})"
        if self.max_cost_usd > 0.0 and self.cum_cost_usd >= self.max_cost_usd:
            return True, f"max_cost_usd_reached(${self.cum_cost_usd:.3f}/${self.max_cost_usd:.2f})"
        return False, ""

    def banner(self) -> str:
        ctx_pct = 100.0 * self.peak_context_tokens / max(self.context_window_tokens, 1)
        elapsed = time.perf_counter() - self._t0
        return (
            f"[freehand] turn={self.turns}/{self.max_turns} | "
            f"peak_ctx={self.peak_context_tokens/1000.0:.1f}k/{self.context_window_tokens/1000.0:.0f}k ({ctx_pct:.0f}%) | "
            f"cache_read={self.cum_cache_read_tokens/1000.0:.1f}k | "
            f"spend=${self.cum_cost_usd:.3f}/${self.max_cost_usd:.2f} | elapsed={elapsed:.1f}s"
        )

    def summary(self) -> dict[str, Any]:
        return {
            "turns": self.turns,
            "max_turns": self.max_turns,
            "cum_input_tokens": self.cum_input_tokens,
            "cum_output_tokens": self.cum_output_tokens,
            "cum_cache_read_tokens": self.cum_cache_read_tokens,
            "peak_context_tokens": self.peak_context_tokens,
            "cum_cost_usd": round(self.cum_cost_usd, 6),
            "max_cost_usd": self.max_cost_usd,
            "elapsed_s": round(time.perf_counter() - self._t0, 3),
        }


def run_subprocess_pgroup(
    cmd: list[str] | str,
    *,
    cwd: Path | str | None = None,
    timeout_s: float = 30.0,
    shell: bool = False,
    grace_s: float = 1.0,
) -> dict[str, Any]:
    """Run a subprocess in its own process group and cleanly kill the entire group on timeout (AUD-14 fix)."""
    t0 = time.perf_counter()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        shell=shell,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    timed_out = False
    try:
        stdout, stderr = proc.communicate(timeout=float(timeout_s))
    except subprocess.TimeoutExpired:
        timed_out = True
        try:
            os.killpg(proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            stdout, stderr = proc.communicate(timeout=float(grace_s))
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            stdout, stderr = proc.communicate()
    return {
        "returncode": -9 if timed_out else int(proc.returncode or 0),
        "timed_out": timed_out,
        "stdout": stdout or "",
        "stderr": stderr or "",
        "elapsed_s": round(time.perf_counter() - t0, 3),
    }

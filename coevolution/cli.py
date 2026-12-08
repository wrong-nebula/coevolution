#!/usr/bin/env python3
"""Unified agent- and human-friendly CLI for Co-Evolution.

Provides a single discoverable entrypoint (`python3 coevolution/cli.py <command>`)
with sensible InstanceRecon defaults, environment diagnostics (`doctor`), and
pure-CPU `$0` verification (`test`).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
COEVO = Path(__file__).resolve().parent

TEST_FILES = [
    "coevolution/test_instancerecon_volumes.py",
    "coevolution/test_mapanything_camera_math.py",
    "coevolution/test_mapanything_pipeline.py",
    "coevolution/test_paint_registration.py",
    "coevolution/test_coevolution_v4_suite.py",
    "coevolution/test_blender_backend.py",
    "coevolution/test_splat_postprocess.py",
]


def _has_pkg(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _resolve_mapanything_python() -> str:
    env_py = os.environ.get("MAPANYTHING_PYTHON")
    if env_py and Path(env_py).exists():
        return env_py
    venv_py = ROOT / ".venv-mapanything" / "bin" / "python"
    if venv_py.exists():
        return str(venv_py)
    return sys.executable


def _run(cmd: list[str], cwd: Path = ROOT) -> int:
    proc = subprocess.run(cmd, cwd=str(cwd))
    return proc.returncode


def _safe_exists(path: Path) -> bool:
    try:
        return path.exists()
    except OSError:
        return False


def cmd_doctor(_args: argparse.Namespace) -> int:
    conductor = Path(os.environ.get("CONDUCTOR_DIR", Path.home() / "conductor"))
    sam3_ckpt = Path(os.environ.get("SAM3_CKPT", str(conductor / "sam3.pt")))
    ma_py = _resolve_mapanything_python()
    ma_ready = Path(ma_py).exists() and (ROOT / ".venv-mapanything" / "bin" / "python").exists()
    from blender_backend import find_blender_binary

    blender_bin = find_blender_binary()
    info = {
        "repoRoot": str(ROOT),
        "python": sys.executable,
        "pythonVersion": sys.version.split()[0],
        "packages": {
            pkg: _has_pkg(pkg)
            for pkg in (
                "numpy",
                "scipy",
                "PIL",
                "cv2",
                "trimesh",
                "skimage",
                "xatlas",
                "manifold3d",
                "coacd",
                "mujoco",
                "pytest",
                "hypothesis",
                "torch",
            )
        },
        "tools": {
            "node": shutil.which("node"),
            "npm": shutil.which("npm"),
            "uv": shutil.which("uv"),
            "blender": str(blender_bin) if blender_bin else None,
        },
        "backends": {
            "blenderReady": blender_bin is not None,
            "instancereconCpuReady": _has_pkg("numpy") and _has_pkg("scipy") and _has_pkg("PIL"),
            "mapanythingPython": ma_py,
            "mapanythingVenvPresent": ma_ready,
            "sam3Checkpoint": str(sam3_ckpt),
            "sam3CheckpointPresent": _safe_exists(sam3_ckpt),
        },
        "apiKeysConfigured": {
            "FAL_KEY": bool(os.environ.get("FAL_KEY")),
            "OPENROUTER_API_KEY": bool(os.environ.get("OPENROUTER_API_KEY")),
        },
    }
    print(json.dumps(info, indent=2))
    return 0


def cmd_test(args: argparse.Namespace) -> int:
    py = _resolve_mapanything_python() if args.use_mapanything_venv else sys.executable
    cmd = [py, "-m", "pytest", *TEST_FILES, "-q"]
    return _run(cmd)


def cmd_sam3(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(COEVO / "sam3_masks.py"),
        "--views-dir",
        args.views_dir,
        "--out",
        args.out,
        "--domain",
        args.domain,
        "--score-thr",
        str(args.score_thr),
    ]
    if args.prompts:
        cmd.extend(["--prompts", args.prompts])
    if args.device:
        cmd.extend(["--device", args.device])
    return _run(cmd)


def cmd_bench(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(COEVO / "bench_multidomain_gt.py"),
        "--grid-size",
        str(args.grid_size),
        "--fine-voxel",
        str(args.fine_voxel),
    ]
    if args.out:
        cmd.extend(["--out", args.out])
    return _run(cmd)


def cmd_pipeline(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from pipeline import run_offline_dag

    ops = json.loads(Path(args.ops).read_text()) if args.ops else []
    views = json.loads(Path(args.views).read_text()).get("views", []) if args.views else []
    wm = json.loads(Path(args.world_memory).read_text()) if args.world_memory else None
    cert = run_offline_dag(
        base_mesh_path=args.glb,
        out_dir=args.out_dir,
        sculpt_operations=ops,
        existing_views=views,
        world_memory=wm,
        run_nbv=not args.no_nbv,
        nbv_count=args.nbv_count,
        run_physics_audit=args.physics,
        domain=args.domain,
    )
    print(json.dumps(cert, indent=2))
    return 0 if cert.get("passed") else 1


def cmd_hull(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(COEVO / "visual_hull_3d.py"),
        "--views-dir",
        args.views_dir,
        "--out-dir",
        args.out_dir,
        "--backend",
        args.backend,
        "--num-volumes",
        str(args.num_volumes),
        "--grid",
        str(args.grid),
    ]
    if args.fine_refine and args.backend == "instancerecon":
        cmd.append("--fine-refine")
    if args.sam3_masks:
        cmd.extend(["--sam3-masks", args.sam3_masks])
    if args.backend == "legacy":
        if args.two_pass:
            cmd.append("--two-pass")
            cmd.extend(["--coarse-grid", str(args.coarse_grid)])
            if args.min_cell_size is not None:
                cmd.extend(["--min-cell-size", str(args.min_cell_size)])
            if args.refine_overhangs:
                cmd.append("--refine-overhangs")
                cmd.extend(["--refine-voxel-m", str(args.refine_voxel_m)])
        if args.out_obj:
            cmd.extend(["--out-obj", args.out_obj])
        if args.consensus_ratio is not None:
            cmd.extend(["--consensus-ratio", str(args.consensus_ratio)])
    return _run(cmd)


def cmd_proposals(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(COEVO / "discover_proposals.py"),
        "--views-dir",
        args.views_dir,
        "--out-dir",
        args.out_dir,
        "--clustering",
        args.clustering,
        "--max-proposals",
        str(args.max_proposals),
    ]
    if args.sam3_masks:
        cmd.extend(["--sam3-masks", args.sam3_masks])
    return _run(cmd)


def cmd_depth(args: argparse.Namespace) -> int:
    py = _resolve_mapanything_python()
    cmd = [
        py,
        str(COEVO / "local_mapanything.py"),
        "--mode",
        args.mode,
        "--views-dir",
        args.views_dir,
        "--conditioning",
        args.conditioning,
        "--device",
        args.device,
    ]
    if args.proposals_dir:
        cmd.extend(["--proposals-dir", args.proposals_dir])
    if args.out_dir:
        cmd.extend(["--out-dir", args.out_dir])
    return _run(cmd)


def cmd_bake(args: argparse.Namespace) -> int:
    cmd = [
        sys.executable,
        str(COEVO / "bake_v2_mrf_poisson.py"),
        "--glb",
        args.glb,
        "--views-dir",
        args.views_dir,
        "--out-dir",
        args.out_dir,
        "--atlas",
        str(args.atlas),
        "--uv-mode",
        args.uv_mode,
    ]
    if args.details:
        cmd.extend(["--details", args.details])
    if args.external_ao:
        cmd.extend(["--external-ao", args.external_ao])
    if args.external_normal:
        cmd.extend(["--external-normal", args.external_normal])
    return _run(cmd)


def cmd_offline_v3(args: argparse.Namespace) -> int:
    cmd = [
        "node",
        str(COEVO / "run_coevolution_v3.mjs"),
        "--offline-views",
        args.views_dir,
        "--conditioning",
        args.conditioning,
    ]
    if args.out_dir:
        cmd.extend(["--out", args.out_dir])
    if args.glb:
        cmd.extend(["--glb", args.glb])
    if args.skip_depth:
        cmd.append("--skip-depth")
    return _run(cmd)


def cmd_marso_handoff(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from marso_handoff import handoff_blend_to_marso

    report = handoff_blend_to_marso(
        blend_path=args.blend,
        out_dir=args.out_dir,
        prompt=args.prompt,
        project_name=args.project_name,
        atlas_size=args.atlas_size,
        visibility_uv_budget=not args.no_visibility_budget,
        visibility_mode=args.visibility_mode,
        cull_interior_faces=not args.no_cull_interior,
        semantic_albedo_guard=not args.no_albedo_guard,
        semantic_pbr_guard=not args.no_pbr_guard,
        specular_mask_alpha=not args.no_specular_mask,
        wire_specular_mask=not args.no_specular_mask,
        use_xatlas=not args.no_xatlas,
        hero_size=args.hero_size,
        hero_samples=args.hero_samples,
        dry_run=args.dry_run,
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


def cmd_reapply_guard(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from marso_handoff import reapply_marso_guards

    albedo_kw = {
        "dark_sem_thresh": args.dark_sem_thresh,
        "neutral_lum_drift_thresh": args.neutral_lum_drift_thresh,
        "max_blend": args.max_blend,
    }
    res = reapply_marso_guards(
        out_dir=args.out_dir,
        rerender=not args.no_rerender,
        textures_only=args.textures_only,
        hero_size=args.hero_size,
        hero_samples=args.hero_samples,
        albedo_kwargs=albedo_kw,
    )
    print(json.dumps(res, indent=2, default=str))
    qa = res.get("post_guard_qa_report") or {}
    return 0 if qa.get("passed", True) else 0


def cmd_stage2_audit(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from marso_handoff import audit_stage2_poke_through, evaluate_handoff_readiness

    audit = audit_stage2_poke_through(
        blend_path=args.blend,
        pierce_normal_dot=args.pierce_normal_dot,
        deep_area_frac=args.deep_area_frac,
    )
    readiness = evaluate_handoff_readiness(
        audit,
        min_objects=args.min_objects,
        min_tris=args.min_tris,
        max_poke_throughs=args.max_poke_throughs,
        allow_open_shell=bool(args.allow_open_shell),
    )
    out = {**audit, "readiness": {"ready": readiness.ready, "score": readiness.score, "reasons": readiness.reasons}}
    print(json.dumps(out, indent=2))
    return 0 if readiness.ready else 1


def cmd_splat_clean(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from splat_postprocess import clean_2dgs_ply_file

    stats = clean_2dgs_ply_file(
        args.ply,
        out_ply=args.out_ply or None,
        out_npz=args.out_npz or None,
        preset=args.preset,
        cameras_path=args.cameras or None,
        dda_voxel_size=args.dda_voxel_size,
        dda_ray_stride=args.dda_ray_stride,
        dda_dedup_per_cell=args.dda_dedup_cells,
        dda_visibility_mode=args.dda_visibility_mode,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_splat_recipe(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from splat_train_recipe import AUTORESEARCH_GUARDRAILS, TRAIN_PRESETS, get_train_recipe

    if args.list:
        out = {
            "presets": {k: v.description for k, v in TRAIN_PRESETS.items()},
            "guardrails": AUTORESEARCH_GUARDRAILS,
        }
        print(json.dumps(out, indent=2))
        return 0

    recipe = get_train_recipe(args.preset)
    payload = {
        "recipe": recipe.to_dict(),
        "warnings": recipe.validate(),
        "guardrails": AUTORESEARCH_GUARDRAILS,
    }
    text = json.dumps(payload, indent=2)
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text + "\n")
    print(text)
    return 0


def cmd_splat_mesh(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from splat_mesh_extract import MESH_AUTORESEARCH_GUARDRAILS, MESH_EXTRACT_PRESETS, extract_mesh_from_depth_npz

    if args.list or not args.depth_npz:
        out = {
            "presets": {k: {pk: pv for pk, pv in v.items()} for k, v in MESH_EXTRACT_PRESETS.items()},
            "guardrails": MESH_AUTORESEARCH_GUARDRAILS,
        }
        print(json.dumps(out, indent=2))
        return 0

    stats = extract_mesh_from_depth_npz(
        args.depth_npz,
        out_obj=args.out_obj or None,
        out_ply=args.out_ply or None,
        preset=args.preset,
        fill_holes_max_diam_m=args.fill_holes_max_diam,
    )
    print(json.dumps(stats, indent=2))
    return 0


def cmd_splat_to_marso(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from splat_to_marso import run_splat_to_marso

    report = run_splat_to_marso(
        ply_path=args.ply,
        poses_path=args.poses,
        out_dir=args.out_dir,
        prompt=args.prompt,
        clean_preset=args.clean_preset,
        mesh_preset=args.mesh_preset,
        render_scale=args.render_scale,
        max_calibrated_views=args.max_views,
        elevated_orbit_views=args.elevated_views,
        fill_holes_max_diam_m=args.fill_holes_max_diam,
        target_tris=args.target_tris,
        solidify_m=args.solidify_m,
        visibility_mode=args.visibility_mode,
        atlas_size=args.atlas_size,
        dry_run=not args.live_marso,
        render_preview=not args.no_preview,
        roi_lidar_npz=args.roi_lidar or None,
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


def cmd_cinema_mesh(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from sparse_tsdf_cinema import run_sparse_tsdf_cinema

    report = run_sparse_tsdf_cinema(
        ply_path=args.ply,
        poses_path=args.poses,
        out_dir=args.out_dir,
        asset_name=args.asset_name,
        roi_lidar_npz=args.roi_lidar or None,
        clean_preset=args.clean_preset,
        voxel_size=args.voxel_size,
        render_scale=args.render_scale,
        max_views=args.max_views,
        elevated_views=args.elevated_views,
        target_tris=args.target_tris,
        solidify_m=args.solidify_m,
        atlas_size=args.atlas_size,
        render_samples=args.render_samples,
        skip_clean=bool(args.skip_clean),
        complete_planar_facades=bool(args.complete_planar_facades),
        wing_max_len_m=float(args.wing_max_len_m),
        use_qef=bool(args.qef),
        qef_reg=float(args.qef_reg),
        normal_baker=args.normal_baker,
        normal_supersample=int(args.normal_supersample),
        ao_baker=args.ao_baker,
        uv_packer=args.uv_packer.replace("-", "_"),
        back_texel_scale=float(args.back_texel_scale),
    )
    print(json.dumps(report, indent=2, default=str))
    return 0


def cmd_hp_bake(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    import numpy as np
    import trimesh
    from cage_atlas_bake import bake_highpoly_to_atlas, load_textured_mesh

    lp = trimesh.load(args.lowpoly, force="mesh", process=False)
    hp = load_textured_mesh(args.highpoly)
    uv = getattr(lp.visual, "uv", None)
    if uv is None or len(uv) != len(lp.vertices):
        print(f"[hp-bake] {args.lowpoly} has no UVs: unwrap it first (e.g. marso-handoff --dry-run, or xatlas)", file=sys.stderr)
        return 2
    colors = None if args.no_color else hp["vertex_colors"]
    textures = None if args.no_textures else hp["textures"]
    if textures is not None and args.hp_normal_dx:
        textures.normal_green_down = True
    result = bake_highpoly_to_atlas(
        np.asarray(lp.vertices, dtype=np.float64),
        np.asarray(lp.faces),
        np.asarray(uv, dtype=np.float64),
        hp["verts"],
        hp["faces"],
        atlas_size=int(args.atlas),
        supersample=int(args.supersample),
        hp_vertex_colors=colors,
        hp_textures=textures,
        conservative=not args.no_conservative,
        hp_normals=args.hp_normals,
        ray_distance_m=float(args.ray_distance_m) if args.ray_distance_m > 0 else None,
        inward_frac=float(args.inward_frac),
        exclude_other_parts=not args.no_part_exclusion,
        backend=args.ray_backend,
    )
    written = result.save(args.out_dir, args.prefix)
    print(json.dumps({"maps": written, **result.stats}, indent=2))
    return 0


def cmd_repair_guard(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    import trimesh
    from mesh_repair_guard import ensure_outward_winding, two_pass_ray_bake

    loaded = trimesh.load(args.mesh, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = trimesh.util.concatenate(list(loaded.geometry.values()))
    w_res = ensure_outward_winding(loaded.vertices, loaded.faces)
    out: dict[str, object] = {
        "mesh": str(Path(args.mesh).resolve()),
        "verts": int(len(loaded.vertices)),
        "faces": int(len(loaded.faces)),
        "is_watertight": w_res.is_watertight,
        "winding_was_inverted": w_res.was_inverted,
        "signed_volume_before": round(w_res.signed_volume_before, 6),
        "signed_volume_after": round(w_res.signed_volume_after, 6),
        "outward_score_before": round(w_res.outward_score_before, 5),
        "outward_score_after": round(w_res.outward_score_after, 5),
    }
    if args.out_mesh:
        fixed = trimesh.Trimesh(vertices=loaded.vertices, faces=w_res.faces, process=False)
        out_p = Path(args.out_mesh)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fixed.export(out_p)
        out["out_mesh"] = str(out_p.resolve())
    if args.highpoly:
        hp = trimesh.load(args.highpoly, force="mesh")
        if isinstance(hp, trimesh.Scene):
            hp = trimesh.util.concatenate(list(hp.geometry.values()))
        if args.baker == "cage":
            from cage_ray_bake import cage_ray_bake

            # The cage baker votes the winding of each low-poly component against the high
            # poly, so it gets the faces as loaded, not the whole-mesh flip above.
            cage = cage_ray_bake(
                loaded.vertices,
                loaded.faces,
                hp.vertices,
                hp.faces,
                ray_distance_m=float(args.ray_distance_m) if args.ray_distance_m > 0 else None,
                exclude_other_parts=not args.no_part_exclusion,
                backend=args.ray_backend,
            )
            out["cage_ray_bake"] = cage.stats
            if args.out_mesh:
                fixed = trimesh.Trimesh(vertices=loaded.vertices, faces=cage.lp_faces, process=False)
                fixed.export(Path(args.out_mesh))
                out["out_mesh_winding"] = "per_component_vote"
        else:
            bake = two_pass_ray_bake(
                loaded.vertices,
                w_res.faces,
                hp.vertices,
                hp.faces,
                short_ray_frac=float(args.short_ray_frac),
                long_ray_frac=float(args.long_ray_frac),
                min_normal_dot=float(args.min_normal_dot),
            )
            out["two_pass_ray_bake"] = bake.stats
    print(json.dumps(out, indent=2))
    return 0


def cmd_ipr_audit(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(COEVO))
    from ipr_critic import IPRCritic

    code = Path(args.script).read_text(encoding="utf-8")
    exec_stats = None
    if args.mesh:
        import trimesh

        m = trimesh.load(args.mesh, force="mesh")
        if isinstance(m, trimesh.Scene):
            m = trimesh.util.concatenate(list(m.geometry.values()))
        ext = m.bounds[1] - m.bounds[0] if len(m.vertices) else [0.0, 0.0, 0.0]
        exec_stats = {"tris": int(len(m.faces)), "max_extent_m": float(max(ext))}
    critic = IPRCritic(accept_threshold=float(args.threshold))
    verdict = critic.evaluate(code, args.image or None, executed_mesh_stats=exec_stats)
    print(json.dumps(verdict.to_dict(), indent=2))
    return 0 if verdict.accepted else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="coevolution",
        description="Co-Evolution unified CLI (InstanceRecon N=4 TSDF, SAM 3, MapAnything, MRF+Poisson bake).",
    )
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("doctor", help="Inspect Python packages, MapAnything venv, SAM 3 weights, and API keys ($0)")
    s.set_defaults(func=cmd_doctor)

    s = sub.add_parser("test", help="Run pure-CPU $0 pytest verification suite")
    s.add_argument("--use-mapanything-venv", action="store_true", help="Run pytest inside .venv-mapanything if present")
    s.set_defaults(func=cmd_test)

    s = sub.add_parser("sam3", help="Extract local Meta SAM 3 per-view semantic masks ($0 local MPS/CPU)")
    s.add_argument("--views-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--domain", default="architecture", choices=["architecture", "mechanical", "concave_interior", "organic_rock", "vehicle", "generic"])
    s.add_argument("--score-thr", type=float, default=0.4)
    s.add_argument("--prompts", default="")
    s.add_argument("--device", default="")
    s.set_defaults(func=cmd_sam3)

    s = sub.add_parser("bench", help="Run bundled $0 5-domain synthetic ground-truth benchmark & Proof Bar")
    s.add_argument("--out", default="")
    s.add_argument("--grid-size", type=int, default=96)
    s.add_argument("--fine-voxel", type=float, default=0.04)
    s.set_defaults(func=cmd_bench)

    s = sub.add_parser("pipeline", help="Run unified $0 offline DAG (sculpt + clearance + NBV + optional CoACD physics + certificate.json)")
    s.add_argument("--glb", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--ops", default="", help="Optional JSON file of manifold3d sculpt operations")
    s.add_argument("--views", default="", help="Optional views.json for NBV planning")
    s.add_argument("--world-memory", default="", help="Optional world_memory.json for clearance checks")
    s.add_argument("--domain", default="generic")
    s.add_argument("--nbv-count", type=int, default=4)
    s.add_argument("--no-nbv", action="store_true")
    s.add_argument("--physics", action="store_true")
    s.set_defaults(func=cmd_pipeline)

    s = sub.add_parser("hull", help="Extract 3D overhang/concavity visual hull (defaults to InstanceRecon N=4 + 5cm refine)")
    s.add_argument("--views-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--backend", choices=["instancerecon", "legacy"], default="instancerecon")
    s.add_argument("--num-volumes", type=int, default=4)
    s.add_argument("--grid", type=int, default=88)
    s.add_argument("--no-fine-refine", dest="fine_refine", action="store_false", default=True)
    s.add_argument("--sam3-masks", default="")
    s.add_argument("--two-pass", action="store_true", help="legacy: 2-pass coarse-to-fine AABB tightening + isotropic voxel grid")
    s.add_argument("--coarse-grid", type=int, default=48, help="legacy --two-pass: Pass-1 coarse grid resolution (default: 48)")
    s.add_argument("--min-cell-size", type=float, default=None, help="legacy --two-pass: optional minimum voxel size in meters")
    s.add_argument("--refine-overhangs", action="store_true", help="legacy --two-pass: Pass-3 per-overhang 2.5 cm local isotropic refinement")
    s.add_argument("--refine-voxel-m", type=float, default=0.025, help="legacy --refine-overhangs: target Pass-3 voxel size in meters (default: 0.025)")
    s.add_argument("--out-obj", default="", help="legacy: optional Wavefront .obj path for sub-voxel carved overhang mesh")
    s.add_argument("--consensus-ratio", type=float, default=None, help="legacy: soft view-consensus ratio in (0, 1] (auto 0.80/0.90 for >=5 views)")
    s.set_defaults(func=cmd_hull)

    s = sub.add_parser("proposals", help="Discover 3D architectural sculpting proposals (defaults to InstanceRecon)")
    s.add_argument("--views-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--clustering", choices=["instancerecon", "legacy"], default="instancerecon")
    s.add_argument("--max-proposals", type=int, default=8)
    s.add_argument("--sam3-masks", default="")
    s.set_defaults(func=cmd_proposals)

    s = sub.add_parser("depth", help="Run calibrated MapAnything multi-view metric depth or sculpting guides ($0 local)")
    s.add_argument("--mode", choices=["views", "guides", "pose-free"], default="views")
    s.add_argument("--views-dir", required=True)
    s.add_argument("--proposals-dir", default="")
    s.add_argument("--out-dir", default="")
    s.add_argument("--conditioning", choices=["pose+depth", "pose-only"], default="pose+depth")
    s.add_argument("--device", choices=["auto", "mps", "cpu"], default="auto")
    s.set_defaults(func=cmd_depth)

    s = sub.add_parser("bake", help="Multi-view MRF + Poisson UV albedo & height bake ($0 local)")
    s.add_argument("--glb", required=True)
    s.add_argument("--views-dir", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--details", default="")
    s.add_argument("--atlas", type=int, default=2048)
    s.add_argument("--uv-mode", choices=["xatlas", "planar", "preserve"], default="xatlas")
    s.add_argument("--external-ao", default="")
    s.add_argument("--external-normal", default="")
    s.set_defaults(func=cmd_bake)

    s = sub.add_parser("offline-v3", help="Run full $0 offline v3 perception + proposal + hull + bake pass on existing views")
    s.add_argument("--views-dir", required=True)
    s.add_argument("--out-dir", default="")
    s.add_argument("--glb", default="")
    s.add_argument("--conditioning", choices=["pose+depth", "pose-only"], default="pose+depth")
    s.add_argument("--skip-depth", action="store_true")
    s.set_defaults(func=cmd_offline_v3)

    s = sub.add_parser("marso-handoff", help="Run Stage 3 Blender -> Marso 4K PBR handoff with visibility UVs, interior culling & drift guards")
    s.add_argument("--blend", required=True, help="Stage 2 watertight .blend input")
    s.add_argument("--out-dir", required=True, help="Output directory for 4K PBR maps, .blend, .glb, renders & reports")
    s.add_argument("--prompt", required=True, help="Material/craft prompt for Marso 4K PBR retexture")
    s.add_argument("--project-name", default="CoEvolution Hybrid — Marso PBR")
    s.add_argument("--atlas-size", type=int, default=2048)
    s.add_argument("--visibility-mode", choices=["auto", "full_sphere", "ground_overhang"], default="auto")
    s.add_argument("--no-visibility-budget", action="store_true")
    s.add_argument("--no-cull-interior", action="store_true")
    s.add_argument("--no-albedo-guard", action="store_true")
    s.add_argument("--no-pbr-guard", action="store_true")
    s.add_argument("--no-specular-mask", action="store_true")
    s.add_argument("--no-xatlas", action="store_true")
    s.add_argument("--hero-size", type=int, default=1024)
    s.add_argument("--hero-samples", type=int, default=64)
    s.add_argument("--dry-run", action="store_true", help="Run local UV/cull/bake preflight only ($0, no Marso API call)")
    s.set_defaults(func=cmd_marso_handoff)

    s = sub.add_parser("reapply-guard", help="Re-run semantic albedo & PBR drift guards on saved marso_*_raw.png ($0 Marso API cost)")
    s.add_argument("--out-dir", required=True, help="Existing Stage 3 output directory containing marso_albedo_raw.png")
    s.add_argument("--dark-sem-thresh", type=float, default=0.45)
    s.add_argument("--neutral-lum-drift-thresh", type=float, default=0.22)
    s.add_argument("--max-blend", type=float, default=0.88)
    s.add_argument("--no-rerender", action="store_true")
    s.add_argument("--textures-only", action="store_true", help="Pure Python/PIL update + marso_qa_report.json without launching Blender")
    s.add_argument("--hero-size", type=int, default=1024)
    s.add_argument("--hero-samples", type=int, default=64)
    s.set_defaults(func=cmd_reapply_guard)

    s = sub.add_parser("stage2-audit", help="Run $0 Stage-2 watertight + cross-material poke-through gate before Marso 4K handoff")
    s.add_argument("--blend", required=True, help="Stage 2 multi-part .blend file to audit")
    s.add_argument("--max-poke-throughs", type=int, default=0)
    s.add_argument("--min-objects", type=int, default=1)
    s.add_argument("--min-tris", type=int, default=100)
    s.add_argument("--pierce-normal-dot", type=float, default=-0.55)
    s.add_argument("--deep-area-frac", type=float, default=0.30)
    s.add_argument(
        "--allow-open-shell",
        action="store_true",
        help="Allow open perimeter boundary edges (2.5D street-view facade scans) while still rejecting internal T-junction non-manifold edges",
    )
    s.set_defaults(func=cmd_stage2_audit)

    s = sub.add_parser("splat-clean", help="Run $0 Colab-autoresearched 2DGS splat post-processing (planar snap, SH1 denoise, Morton quantize)")
    s.add_argument("--ply", required=True, help="Input 2DGS SH1 binary .ply file")
    s.add_argument("--out-ply", default="", help="Optional output cleaned .ply path")
    s.add_argument("--out-npz", default="", help="Optional output quantized Morton .npz path")
    s.add_argument("--preset", choices=["pareto_v2", "pareto_v2_compact", "pareto_v1", "quality_sharp"], default="pareto_v2")
    s.add_argument("--cameras", default="", help="Optional calibrated OpenCV cameras (.json or .npz) for 3D DDA interior-surfel visibility pruning")
    s.add_argument("--dda-voxel-size", type=float, default=None, help="Optional metric voxel size for 3D DDA ray query")
    s.add_argument("--dda-ray-stride", type=int, default=2, help="Pixel ray stride for 3D DDA visibility pruning (default: 2)")
    s.add_argument("--dda-visibility-mode", choices=["hybrid", "dda", "zbuffer"], default="hybrid", help="Exterior visibility mode: hybrid (DDA + projective Z-buffer, default), dda, or zbuffer")
    s.add_argument("--dda-dedup-cells", action="store_true", help="Keep at most 1 highest-opacity surface surfel per visible DDA voxel cell")
    s.set_defaults(func=cmd_splat_clean)

    s = sub.add_parser("splat-recipe", help="Export $0 Colab-autoresearched 2DGS training recipe presets and empirical guardrails")
    s.add_argument(
        "--preset",
        choices=["metric_lidar_v5", "metric_lidar_v5_bila648", "metric_lidar_v4", "metric_lidar_v4_perceptual", "metric_lidar_v3_perceptual", "metric_lidar_v3", "metric_lidar_v3_dedup_seed", "metric_lidar_v2", "metric_lidar_v1", "perceptual_cosine_sh0", "metric_lidar_sh0_cosine", "stage_a_baseline"],
        default="metric_lidar_v5",
    )
    s.add_argument("--out", default="", help="Optional output JSON path for the training recipe")
    s.add_argument("--list", action="store_true", help="List all 2DGS training presets and guardrails")
    s.set_defaults(func=cmd_splat_recipe)

    s = sub.add_parser("splat-mesh", help="Extract $0 Colab-autoresearched 2DGS -> Mesh via multi-view TSDF + Marching Cubes")
    s.add_argument("--depth-npz", default="", help="Multi-view 2DGS depth bundle .npz (w2c, K, z_med, alpha, roi_min, roi_max)")
    s.add_argument("--out-obj", default="", help="Optional output Wavefront .obj mesh path")
    s.add_argument("--out-ply", default="", help="Optional output binary colored .ply mesh path")
    s.add_argument("--fill-holes-max-diam", type=float, default=0.0, help="Seal interior boundary loops up to this diameter in meters (default: 0.0 = off)")
    s.add_argument(
        "--preset",
        choices=["cohesive_wide_v2", "cohesive_wide_v1", "balanced_clean_v1", "precision_cos_v1", "baseline_tsdf"],
        default="cohesive_wide_v2",
    )
    s.add_argument("--list", action="store_true", help="List all Track #3 mesh extraction presets and guardrails")
    s.set_defaults(func=cmd_splat_mesh)

    s = sub.add_parser("splat-to-marso", help="Turnkey $0 2DGS Splat -> Colored Hole-Filled TSDF -> Watertight Stage-2 Blend -> Marso Handoff")
    s.add_argument("--ply", required=True, help="Input 2DGS binary .ply splat")
    s.add_argument("--poses", required=True, help="Calibrated poses (.json with views[] or cameras .json/.npz)")
    s.add_argument("--out-dir", required=True, help="Output directory for cleaned splat, colored mesh, .blend, audit & Marso preflight")
    s.add_argument("--prompt", default="Weathered historic limestone and terracotta architectural facade with carved cornice and recessed windows")
    s.add_argument("--clean-preset", choices=["pareto_v2", "pareto_v2_compact", "pareto_v1", "quality_sharp"], default="pareto_v2")
    s.add_argument("--mesh-preset", choices=["cohesive_wide_v2", "cohesive_wide_v1", "balanced_clean_v1", "precision_cos_v1"], default="cohesive_wide_v2")
    s.add_argument("--render-scale", type=float, default=0.5, help="Downscale factor for multi-view 2DGS RGB+depth rendering (default: 0.5)")
    s.add_argument("--max-views", type=int, default=32, help="Max calibrated views to render (default: 32)")
    s.add_argument("--elevated-views", type=int, default=12, help="Novel elevated 2DGS orbit views to close upper-story grazing gaps (default: 12)")
    s.add_argument("--fill-holes-max-diam", type=float, default=10.0, help="Fill interior window/shadow hole loops up to this diameter in meters (default: 10.0)")
    s.add_argument("--target-tris", type=int, default=50000, help="Target pre-solidify Stage-2 triangle budget (default: 50000)")
    s.add_argument("--solidify-m", type=float, default=0.60, help="Inward-only SOLIDIFY shell thickness in meters for watertight Stage-2 audit (0 = open shell)")
    s.add_argument("--visibility-mode", choices=["auto", "full_sphere", "ground_overhang"], default="ground_overhang")
    s.add_argument("--atlas-size", type=int, default=2048)
    s.add_argument("--roi-lidar", default="", help="Optional lidar_split_80_20.npz to anchor metric ROI bounds")
    s.add_argument("--no-preview", action="store_true", help="Skip 3-angle Blender colored preview render")
    s.add_argument("--live-marso", action="store_true", help="Submit live paid Marso 4K PBR retexture (default: $0 --dry-run preflight)")
    s.set_defaults(func=cmd_splat_to_marso)

    s = sub.add_parser("cinema-mesh", help="$0 10-12 cm C++17 Sparse Block-Hashed TSDF + Bilateral Normal Filter + Direct 4K Multi-View PBR + Cycles Showcase")
    s.add_argument("--ply", required=True, help="Input 2DGS binary .ply splat")
    s.add_argument("--poses", required=True, help="Calibrated poses (.json with views[] or cameras .json/.npz)")
    s.add_argument("--out-dir", required=True, help="Output directory for 10 cm high-poly, 4K PBR .glb/.blend, maps & studio renders")
    s.add_argument("--asset-name", default="NYC_Monument")
    s.add_argument("--roi-lidar", default="", help="Optional lidar_split_80_20.npz to anchor metric ROI bounds")
    s.add_argument("--clean-preset", choices=["pareto_v2", "pareto_v2_compact", "pareto_v1", "quality_sharp"], default="pareto_v2")
    s.add_argument("--skip-clean", action="store_true", help="Skip splat-clean when input PLY is already cleaned")
    s.add_argument("--voxel-size", type=float, default=0.12, help="Sparse block-hashed TSDF voxel size in meters (default: 0.12 m)")
    s.add_argument("--render-scale", type=float, default=0.70, help="2DGS multi-view render scale for TSDF & 4K projection (default: 0.70)")
    s.add_argument("--max-views", type=int, default=34)
    s.add_argument("--elevated-views", type=int, default=10)
    s.add_argument("--target-tris", type=int, default=110000, help="Target hero watertight triangle count (default: 110000)")
    s.add_argument("--solidify-m", type=float, default=0.85, help="Inward-only SOLIDIFY shell thickness in meters (0 = open shell)")
    s.add_argument("--atlas-size", type=int, default=4096, help="Direct multi-view PBR texture resolution (default: 4096)")
    s.add_argument("--render-samples", type=int, default=48, help="Cycles AgX studio render samples (default: 48)")
    s.add_argument("--complete-planar-facades", action="store_true", help="Complete occluded planar side wings via floor-aligned periodic bay transfer from observed front bays")
    s.add_argument("--wing-max-len-m", type=float, default=40.0, help="Clean architectural max wing length in meters when --complete-planar-facades is enabled (default: 40.0)")
    s.add_argument("--qef", action="store_true", help="Use NVIDIA tight-AABB-clamped Hermite QEF Dual Contouring instead of Surface Nets for sharper 90-deg cornices/reveals")
    s.add_argument("--qef-reg", type=float, default=0.05, help="Tikhonov regularization weight for Hermite QEF Dual Contouring (default: 0.05)")
    s.add_argument("--normal-baker", choices=("cycles", "cage"), default="cycles", help="High-to-low geometric normal bake: Blender Cycles (default) or the prototype cage-ray atlas baker on Jolteon's BVH")
    s.add_argument("--normal-supersample", type=int, default=2, help="--normal-baker cage: samples per texel side (default 2 = 4 samples per texel)")
    s.add_argument("--uv-packer", choices=("xatlas", "smart-project"), default="xatlas", help="Hero UV atlas: xatlas charts packed tightly with the facade at full texel density (default), or Blender's smart UV project (one density, loosely packed)")
    s.add_argument("--back-texel-scale", type=float, default=0.25, help="--uv-packer xatlas: texel density of the solidify's inner wall and rims relative to the facade (default 0.25)")
    s.add_argument("--ao-baker", choices=("auto", "jolteon", "cycles"), default="auto", help="Ambient occlusion bake of the hero mesh: ray traced on Jolteon's BVH, or Blender Cycles; auto (default) = Jolteon when a checkout and cargo are there, else Cycles")
    s.set_defaults(func=cmd_cinema_mesh)

    s = sub.add_parser("hp-bake", help="$0 prototype per-texel high-to-low atlas bake (tangent-space normals, vertex colour, the high poly's texture maps) on the cage-ray baker")
    s.add_argument("--lowpoly", required=True, help="UV-unwrapped low poly (.glb/.obj); its UVs define the atlas")
    s.add_argument("--highpoly", required=True, help="High-poly source (.obj/.ply/.glb), in the same frame as the low poly; its vertex colours and texture maps are baked when present")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--prefix", default="bake", help="File name prefix of the maps (default: bake)")
    s.add_argument("--atlas", type=int, default=2048, help="Atlas resolution in texels (default: 2048)")
    s.add_argument("--supersample", type=int, default=2, help="Samples per texel side (default 2 = 4 samples per texel)")
    s.add_argument("--hp-normals", choices=("smooth", "face"), default="smooth", help="High-poly shading normals read at the hit (default: smooth)")
    s.add_argument("--ray-distance-m", type=float, default=0.0, help="Cage distance in metres (default 0 = measured from the low/high deviation)")
    s.add_argument("--inward-frac", type=float, default=1.0, help="How far below the low poly the ray reaches, as a multiple of the cage distance (default: 1.0)")
    s.add_argument("--no-part-exclusion", action="store_true", help="Do not start rays past other parts of the low poly")
    s.add_argument("--no-color", action="store_true", help="Do not bake the high poly's vertex colours")
    s.add_argument("--no-textures", action="store_true", help="Do not sample the high poly's texture maps (glTF PBR maps, OBJ diffuse map)")
    s.add_argument("--hp-normal-dx", action="store_true", help="The high poly's normal map has DirectX (-Y) green")
    s.add_argument("--no-conservative", action="store_true", help="Leave island-border texels without a sample to the fill instead of conservative rasterisation")
    s.add_argument("--ray-backend", choices=("auto", "jolteon", "embree", "numpy"), default="auto")
    s.set_defaults(func=cmd_hp_bake)

    s = sub.add_parser("repair-guard", help="$0 outward-winding guard and two-pass short/long-ray retopo bake verifier on any mesh")
    s.add_argument("--mesh", required=True, help="Input mesh (.glb/.obj/.ply) to audit/fix winding")
    s.add_argument("--out-mesh", default="", help="Optional output path for winding-corrected mesh")
    s.add_argument("--highpoly", default="", help="Optional high-poly source mesh to verify two-pass short/long-ray bake")
    s.add_argument("--short-ray-frac", type=float, default=0.015)
    s.add_argument("--long-ray-frac", type=float, default=0.06)
    s.add_argument("--min-normal-dot", type=float, default=0.25)
    s.add_argument("--baker", choices=("two-pass", "cage"), default="two-pass", help="Bake verifier for --highpoly: 'two-pass' (default) or the prototype cage-ray baker (per-component winding vote, measured ray distance, other-part exclusion)")
    s.add_argument("--ray-backend", choices=("auto", "jolteon", "embree", "numpy"), default="auto", help="--baker cage: ray engine; 'auto' uses Jolteon's BVH when a local Jolteon checkout and cargo are present, else Embree (optional embreex), else NumPy")
    s.add_argument("--ray-distance-m", type=float, default=0.0, help="--baker cage: cage ray distance in metres (default 0 = measured from the low/high deviation)")
    s.add_argument("--no-part-exclusion", action="store_true", help="--baker cage: do not start rays past other parts of the low poly")
    s.set_defaults(func=cmd_repair_guard)

    s = sub.add_parser("ipr-audit", help="$0 Joint Image+Program Reward (IPR) critic for procedural builder scripts + renders")
    s.add_argument("--script", required=True, help="Builder Python script to strip & analyze")
    s.add_argument("--image", default="", help="Optional rendered contact-sheet PNG")
    s.add_argument("--mesh", default="", help="Optional exported .glb/.obj mesh for executed-geometry cross-check")
    s.add_argument("--threshold", type=float, default=0.65)
    s.set_defaults(func=cmd_ipr_audit)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())

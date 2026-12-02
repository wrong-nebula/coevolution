#!/usr/bin/env python3
"""Colab-Autoresearched 2DGS Metric Training Recipes & Guardrails (pure Python, $0 CPU).

Encodes the empirically verified 2DGS training hyperparameters and failure-mode guardrails
discovered across 21 Karpathy-style from-scratch GPU autoresearch experiments on diverse
in-the-wild NYC landmarks (`nyc-guggenheim` curved rotunda + `nyc-public-library` classical
facade), evaluated strictly on blind right-half held-out views and blind 20% spatial-block
held-out LiDAR (`holdout_bldg_xyz`), including head-to-head 5,500-step verification.

Key verified findings:
  1. Dual expected + median LiDAR depth supervision (`w_depth=0.16`, `depth_beta=0.12`,
     `depth_both=True`, `depth_start_frac=0.10`) — verified at 5,500 steps:
     -53.3% blind holdout LiDAR p50 error (-168.6 cm: 3.160 m -> 1.475 m),
     -37.8% LiDAR p90 (-2.62 m), +0.42 dB blind PSNR, +4.49% coverage.
     Pair with `splat_postprocess.py` (`pareto_v1`) to collapse the +15.2% surfel wall
     thickness back down (-16.9% WT, -37.0% quantized MB) at $0 CPU.
  2. SH0-only training (`max_sh_deg=0`) strictly dominates SH1 on in-the-wild photos where
     per-image bilateral grids model exposure/lighting shifts: +0.12 dB blind PSNR,
     -0.0027 LPIPS, -8.1 cm LiDAR, -1.3% wall thickness, -19.5% quantized MB.
  3. Cosine means schedule + higher SH0 LR (`lr_sched="cosine"`, `sh0_lr=0.004`,
     `means_lr_mul=1.25`) delivers the strongest pure perceptual + geometric gain with
     zero LPIPS regression (+0.30 dB PSNR, -0.0069 LPIPS, -66.8 cm LiDAR, -11.9% shadow ratio).
  4. Verified anti-patterns (flagged by `validate()`):
     - Strong distortion/normal loss (`w_dist > 0.15` or `w_nrm > 0.10`) collapses 2DGS
       surfels into detached ribbons (+5.2 m to +5.9 m blind LiDAR blowup, -10% to -16% cov).
     - Expected-vs-median self-agreement (`w_exp_med > 0.05`) inflates LPIPS (+0.052) and
       doubles wall thickness (+40.8%).
     - `MCMCStrategy` under `rasterization_2dgs` starves surfel count (-11.8% cov, +2.98 m LiDAR);
       use `DefaultStrategy(key_for_gradient="gradient_2dgs")`.
     - Under-regularized bilateral grid (`bila_tv_w < 0.01`, `bila_lr >= 0.005`) overfits
       training views (-0.51 dB blind right-half PSNR).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Splat2DGSTrainRecipe:
    """Complete, serializable 2DGS from-scratch training hyperparameter configuration."""

    name: str
    description: str
    # Photometric / Spherical Harmonics
    max_sh_deg: int = 1
    w_ssim: float = 0.20
    w_grad: float = 0.0
    rob_q: float = 0.92
    rob_floor: float = 0.15
    w_sky: float = 0.22
    # Geometry Initialization (Track #4 & Track #5)
    dense_lidar_seed: bool = False
    init_pca_normals: bool = False
    zbuf_dedup_seed_m: float = 0.0
    # 2DGS Surface Planarity & Mid-Training Manifold Consolidation (Track #5)
    w_nrm: float = 0.04
    w_dist: float = 0.06
    w_exp_med: float = 0.0
    surf_start_frac: float = 0.20
    midtrain_snap: bool = False
    midtrain_snap_fracs: tuple[float, ...] = (0.48, 0.74)
    midtrain_snap_alpha: float = 0.45
    midtrain_snap_max_m: float = 0.18
    # Metric 80%-Train-LiDAR Depth Supervision (zero holdout leakage)
    w_depth: float = 0.04
    depth_w_early: float | None = None
    depth_w_late: float | None = None
    depth_anneal_start: float = 0.50
    depth_beta: float = 0.25
    depth_gate: float = 3.0
    depth_both: bool = False
    depth_start_frac: float = 0.10
    fine_zbuf: bool = False
    # Multi-scale & Perceptual Photometric Options (Track #6)
    use_ms_ssim: bool = False
    # Per-Image Bilateral Appearance Grid (zero-mean centered)
    bila_lr: float = 2.0e-3
    bila_tv_w: float = 0.015
    bila_gx: int = 8
    bila_gy: int = 6
    bila_gl: int = 6
    bila_freeze_frac: float = 0.0
    # Densification & Regularization
    use_mcmc: bool = False
    soft_op_decay: bool = False
    op_decay_mul: float = 0.96
    op_decay_start_frac: float = 0.12
    grow_grad2d: float = 0.0002
    prune_opa: float = 0.02
    cap_max: int = 180_000
    scale_reg_w: float = 0.010
    op_reg_w: float = 0.0005
    max_sc_cap_mul: float = 1.0
    op_init: float = 0.65
    # Optimizer & LR Schedule
    lr_sched: str = "exp"
    all_lr_tail: bool = False
    sh0_lr: float = 2.5e-3
    means_lr_mul: float = 1.0
    # Recommended post-processing companion preset (`splat_postprocess.PRESETS`)
    recommended_postprocess_preset: str = "pareto_v1"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate(self) -> list[str]:
        """Return empirical guardrail warnings for configurations known to degrade blind 2DGS quality."""
        warnings: list[str] = []
        if self.use_mcmc:
            warnings.append(
                "use_mcmc=True degraded blind LiDAR (+2.98 m) and coverage (-11.8%) under 2DGS; "
                "prefer DefaultStrategy(key_for_gradient='gradient_2dgs')."
            )
        if self.w_dist > 0.15 or self.w_nrm > 0.10:
            warnings.append(
                f"Aggressive surface loss (w_dist={self.w_dist}, w_nrm={self.w_nrm}) caused ribbon collapse "
                "(+5.2 m blind LiDAR error, -9.8% coverage) in Colab 2DGS ablations; keep w_dist<=0.12, w_nrm<=0.08."
            )
        if self.w_exp_med > 0.05:
            warnings.append(
                f"w_exp_med={self.w_exp_med} inflated blind LPIPS (+0.052) and wall thickness (+40.8%); keep <=0.05 or 0.0."
            )
        if self.bila_tv_w < 0.01 or self.bila_lr >= 0.005:
            warnings.append(
                f"Under-regularized bilateral grid (bila_lr={self.bila_lr}, bila_tv_w={self.bila_tv_w}) overfit "
                "training views (-0.51 dB blind PSNR); keep bila_lr<=0.003 and bila_tv_w>=0.012."
            )
        if self.rob_q < 0.88:
            warnings.append(
                f"Aggressive photometric outlier clipping (rob_q={self.rob_q}) dropped blind PSNR (-0.09 to -0.31 dB); "
                "keep rob_q>=0.90."
            )
        if self.max_sh_deg not in (0, 1):
            warnings.append(
                f"max_sh_deg={self.max_sh_deg} risks severe view-dependent overfitting on in-the-wild outdoor photos; "
                "use max_sh_deg=0 (recommended) or 1."
            )
        if self.lr_sched not in ("exp", "cosine"):
            warnings.append(f"Unsupported lr_sched='{self.lr_sched}'; choose 'cosine' or 'exp'.")
        if self.soft_op_decay and self.lr_sched == "cosine":
            warnings.append(
                "Combining soft_op_decay=True (no hard resets) with lr_sched='cosine' inflated raw wall "
                "thickness by +25.7% in Track #5 Colab ablations (T01/T08); keep lr_sched='exp' under soft_op_decay."
            )
        return warnings


TRAIN_PRESETS: dict[str, Splat2DGSTrainRecipe] = {
    "metric_lidar_v5": Splat2DGSTrainRecipe(
        name="metric_lidar_v5",
        description=(
            "Track #7-b + Track #8 8-landmark verified default champion (U01/V8, +4.77 sweep / +1.61 raw / "
            "+0.54 clean Pareto ON TOP OF metric_lidar_v4 across Guggenheim, NYPL, Flatiron Wedge & Haughwout "
            "at 5,500 steps, plus verified across 4 brand-new unseen NYC topologies: St. Patrick's Cathedral, "
            "The Dakota, Met Museum & Federal Hall -> 0.919 m splat, 0.739 m v1 / 0.811 m v2 TSDF mesh, 81.1% "
            "v2 main-component cohesion): adds pure 3-scale masked MS-SSIM (`use_ms_ssim=True`) directly onto "
            "metric_lidar_v4 while keeping full annealed LiDAR depth (`0.35->0.05`), `lr_sched='exp'`, "
            "`sh0_lr=3.5e-3`, `ps_dedup_15`, and 3-stage gentle planar snap (40%/65%/82%). Delivers +0.105 dB "
            "raw / +0.062 dB clean PSNR (+0.233 dB Haughwout, +0.122 dB Flatiron), +1.16% raw / +1.14% clean "
            "coverage, -1.35 cm clean LiDAR p50 (-8.3 cm Guggenheim), -11.1 cm raw / -8.8 cm clean LiDAR p90, "
            "and +9.0% TSDF main-component cohesion (67.4% -> 76.5% v1; Guggenheim 30.2% -> 57.7% v1 / 41.9% -> 61.2% v2)."
        ),
        max_sh_deg=0,
        sh0_lr=3.5e-3,
        lr_sched="exp",
        dense_lidar_seed=True,
        init_pca_normals=True,
        zbuf_dedup_seed_m=0.15,
        w_depth=0.35,
        depth_w_early=0.35,
        depth_w_late=0.05,
        depth_anneal_start=0.50,
        depth_beta=0.08,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        use_ms_ssim=True,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        cap_max=240_000,
        w_grad=0.12,
        midtrain_snap=True,
        midtrain_snap_fracs=(0.40, 0.65, 0.82),
        midtrain_snap_alpha=0.38,
        midtrain_snap_max_m=0.16,
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v5_bila648": Splat2DGSTrainRecipe(
        name="metric_lidar_v5_bila648",
        description=(
            "Track #8 perceptual/mesh-precision variant (T8_01/V9, +6.10 2-LM sweep / +1.32 raw / +0.86 clean "
            "Pareto over metric_lidar_v5 across 4 unseen NYC topologies at 5,500 steps): swaps bilateral grid "
            "from 8x6x6 to 6x4x8 high-luma (`bila_gx=6, bila_gy=4, bila_gl=8`). Delivers -0.0077 raw / -0.0054 "
            "clean LPIPS, -2.68% clean WT, +0.83% cov, and tighter unseen TSDF mesh p50 (-1.7 cm v1: 0.722 m; "
            "-2.8 cm v2: 0.783 m), but trades +4.2 cm clean splat LiDAR p50 and -4.3% TSDF main-component "
            "cohesion (81.1% -> 76.8% v2, Federal Hall -18.2%) so metric_lidar_v5 remains default."
        ),
        max_sh_deg=0,
        sh0_lr=3.5e-3,
        lr_sched="exp",
        dense_lidar_seed=True,
        init_pca_normals=True,
        zbuf_dedup_seed_m=0.15,
        w_depth=0.35,
        depth_w_early=0.35,
        depth_w_late=0.05,
        depth_anneal_start=0.50,
        depth_beta=0.08,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        use_ms_ssim=True,
        bila_gx=6,
        bila_gy=4,
        bila_gl=8,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        cap_max=240_000,
        w_grad=0.12,
        midtrain_snap=True,
        midtrain_snap_fracs=(0.40, 0.65, 0.82),
        midtrain_snap_alpha=0.38,
        midtrain_snap_max_m=0.16,
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v4": Splat2DGSTrainRecipe(
        name="metric_lidar_v4",
        description=(
            "Track #5-b 4-landmark verified overall champion (B06/V5, +5.74 sweep / +3.71 raw / +3.96 clean "
            "Pareto ON TOP OF metric_lidar_v2 across Guggenheim, NYPL, Flatiron Wedge & Haughwout): "
            "decouples native SH0 (`max_sh_deg=0`, `sh0_lr=3.5e-3`) from cosine LR (keeping `lr_sched='exp'` "
            "to eliminate +25.7% wall-thickness bloat), pairs with PointSplat Z-buffered 0.15 m exterior dedup "
            "seeding + 3-stage gentle mid-training planar snap at 40%/65%/82% (`alpha=0.38`, `max_snap_m=0.16 m`). "
            "Delivers -21.3% raw MB (2.64 vs 3.36 MB), -5.4% raw / -7.3% clean WT (0.3159), +0.186 dB clean "
            "blind PSNR across all 4 landmarks (+0.317 dB Flatiron), and -0.5 cm LiDAR improvement under `pareto_v2`."
        ),
        max_sh_deg=0,
        sh0_lr=3.5e-3,
        lr_sched="exp",
        dense_lidar_seed=True,
        init_pca_normals=True,
        zbuf_dedup_seed_m=0.15,
        w_depth=0.35,
        depth_w_early=0.35,
        depth_w_late=0.05,
        depth_anneal_start=0.50,
        depth_beta=0.08,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        cap_max=240_000,
        w_grad=0.12,
        midtrain_snap=True,
        midtrain_snap_fracs=(0.40, 0.65, 0.82),
        midtrain_snap_alpha=0.38,
        midtrain_snap_max_m=0.16,
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v4_perceptual": Splat2DGSTrainRecipe(
        name="metric_lidar_v4_perceptual",
        description=(
            "Track #7 perceptual unification preset (U04/V7, +4.94 sweep / +1.41 raw / +2.73 clean Pareto "
            "over metric_lidar_v4 across Guggenheim, NYPL, Flatiron Wedge & Haughwout at 5,500 steps): "
            "fuses metric_lidar_v4's ps_dedup_15 + 3-stage gentle mid-training snap (40%/65%/82%) with "
            "3-scale MS-SSIM, all-param late cosine LR tail (non-means), 6x4x8 high-luma bilagrid, "
            "op_decay_mul=0.98, and gentler annealed depth (0.25->0.02, beta=0.09, w_grad=0.06). "
            "Delivers +0.126 dB clean PSNR (+0.321 dB Flatiron), -0.0047 clean LPIPS, +0.95% cov, -1.8% WT "
            "(0.3101), and 0.386 m Flatiron / 0.325 m Haughwout TSDF meshes; trades +2.6 cm 4-LM blind LiDAR "
            "and curved-rotunda mesh cohesion (0.477 m vs 0.456 m for metric_lidar_v4 default)."
        ),
        max_sh_deg=0,
        sh0_lr=3.5e-3,
        lr_sched="exp",
        dense_lidar_seed=True,
        init_pca_normals=True,
        zbuf_dedup_seed_m=0.15,
        w_depth=0.25,
        depth_w_early=0.25,
        depth_w_late=0.02,
        depth_anneal_start=0.45,
        depth_beta=0.09,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        use_ms_ssim=True,
        bila_gx=6,
        bila_gy=4,
        bila_gl=8,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        op_decay_mul=0.98,
        op_decay_start_frac=0.20,
        cap_max=240_000,
        all_lr_tail=True,
        w_grad=0.06,
        midtrain_snap=True,
        midtrain_snap_fracs=(0.40, 0.65, 0.82),
        midtrain_snap_alpha=0.38,
        midtrain_snap_max_m=0.16,
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v3_perceptual": Splat2DGSTrainRecipe(
        name="metric_lidar_v3_perceptual",
        description=(
            "Track #6 perceptual & SH0-compact champion (P13, +11.99 sweep Pareto / +2.60 raw Pareto "
            "across 4 brand-new unseen NYC landmarks at 7,500 L4 steps: St. Patrick's, Dakota, Met, Federal Hall): "
            "pure-math synthesis of gentle annealed depth (0.22->0.01, beta=0.10), all-parameter cosine LR tail, "
            "3-scale MS-SSIM, high-luma bilagrid (6x4x8), SH0-only, and gentle opacity decay (0.98). "
            "Beats v2 on blind LPIPS (-0.0078 unseen / -0.0141 sweep), shadow MSE ratio (-4.8%..-6.3%), "
            "raw quantized size (-20.2%), and Track #3 TSDF mesh blind LiDAR (-2.8 cm: 0.798 m)."
        ),
        max_sh_deg=0,
        dense_lidar_seed=True,
        init_pca_normals=True,
        w_depth=0.22,
        depth_w_early=0.22,
        depth_w_late=0.01,
        depth_anneal_start=0.45,
        depth_beta=0.10,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        use_ms_ssim=True,
        bila_gx=6,
        bila_gy=4,
        bila_gl=8,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        op_decay_mul=0.98,
        op_decay_start_frac=0.20,
        cap_max=240_000,
        all_lr_tail=True,
        w_grad=0.0,
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v3": Splat2DGSTrainRecipe(
        name="metric_lidar_v3",
        description=(
            "Track #5 4-landmark verified champion (T04/V4, +4.86 sweep / +1.59 raw / +0.86 clean Pareto "
            "ON TOP OF metric_lidar_v2 across Guggenheim, NYPL, Flatiron Wedge & Haughwout): adds mid-training "
            "k=20 opacity-weighted planar manifold consolidation at 48% & 74% of training (`alpha=0.45`, "
            "`max_snap_m=0.18 m`) paired with `pareto_v2` post-processing. Delivers 0.707 m raw & clean splat "
            "(zero post-clean drift vs +1.6 cm for v2+pareto_v1; -2.9 cm clean p50, -12.3 cm clean p90, "
            "-5.0% clean WT) and 0.480 m Track #3 TSDF mesh blind 20% LiDAR p50 (-2.6 cm over v2)."
        ),
        dense_lidar_seed=True,
        init_pca_normals=True,
        w_depth=0.35,
        depth_w_early=0.35,
        depth_w_late=0.05,
        depth_anneal_start=0.50,
        depth_beta=0.08,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        cap_max=240_000,
        w_grad=0.12,
        midtrain_snap=True,
        midtrain_snap_fracs=(0.48, 0.74),
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v3_dedup_seed": Splat2DGSTrainRecipe(
        name="metric_lidar_v3_dedup_seed",
        description=(
            "Track #5 geometry-priority seed variant (T03, +4.26 sweep Pareto ON TOP OF metric_lidar_v2): "
            "replaces raw un-occluded LiDAR seeding with per-view Z-buffered exterior coloring + 0.15 m "
            "weighted single-layer voxel-deduplicated centroid seeding (-12.1 cm blind LiDAR p50, -25.2 cm "
            "blind LiDAR p90, +1.23% coverage at 2,200 steps; minor -0.13 dB PSNR trade-off)."
        ),
        dense_lidar_seed=True,
        init_pca_normals=True,
        zbuf_dedup_seed_m=0.15,
        w_depth=0.35,
        depth_w_early=0.35,
        depth_w_late=0.05,
        depth_anneal_start=0.50,
        depth_beta=0.08,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        cap_max=240_000,
        w_grad=0.12,
        recommended_postprocess_preset="pareto_v2",
    ),
    "metric_lidar_v2": Splat2DGSTrainRecipe(
        name="metric_lidar_v2",
        description=(
            "Track #4 4-landmark verified champion (N15/V3, +16.07 raw / +15.73 clean Pareto ON TOP OF v1 "
            "across Guggenheim, NYPL, unseen Flatiron Wedge & unseen Haughwout): dense visible 80%-train-LiDAR "
            "seeding + k=16 PCA tangent-normal quaternion init + annealed dual depth (0.35->0.05, gate=4.5, "
            "beta=0.08, fine Z-buf) + 12% bilagrid warmup freeze + smooth opacity decay (cap 240k) + Sobel edge "
            "loss (0.12). Delivers 0.700 m raw splat / 0.466 m Track #3 TSDF mesh blind 20% LiDAR p50 (-32.7 cm "
            "splat / -25.2 cm mesh over v1), +0.11 dB PSNR, -5.7% clean wall thickness, 79.6% main mesh cohesion."
        ),
        dense_lidar_seed=True,
        init_pca_normals=True,
        w_depth=0.35,
        depth_w_early=0.35,
        depth_w_late=0.05,
        depth_anneal_start=0.50,
        depth_beta=0.08,
        depth_gate=4.5,
        depth_both=True,
        depth_start_frac=0.10,
        fine_zbuf=True,
        bila_freeze_frac=0.12,
        bila_tv_w=0.025,
        soft_op_decay=True,
        cap_max=240_000,
        w_grad=0.12,
        recommended_postprocess_preset="pareto_v1",
    ),
    "metric_lidar_v1": Splat2DGSTrainRecipe(
        name="metric_lidar_v1",
        description=(
            "12,000-step L4 + 5,500-step T4 verified Colab GPU champion (T05/T20/V1, +62.04 raw / +68.34 "
            "with `splat-clean pareto_v1`): dual expected+median 80%-train-LiDAR depth supervision "
            "(-140.9 cm / -46.4% blind LiDAR p50, +0.43 dB blind PSNR, -0.0025 LPIPS at 12k steps; "
            "+splat-clean gives -136.4 cm LiDAR, -9.8% wall thickness, -31.5% quantized MB)."
        ),
        w_depth=0.16,
        depth_beta=0.12,
        depth_both=True,
        depth_start_frac=0.10,
        recommended_postprocess_preset="pareto_v1",
    ),
    "perceptual_cosine_sh0": Splat2DGSTrainRecipe(
        name="perceptual_cosine_sh0",
        description=(
            "Pure perceptual + compact SH0 winner (T01 + T14, zero LPIPS regression): SH0-only + cosine "
            "means schedule + 4e-3 SH0 LR. Ideal when LiDAR is sparse/absent or peak LPIPS sharpness matters most."
        ),
        max_sh_deg=0,
        lr_sched="cosine",
        sh0_lr=4.0e-3,
        means_lr_mul=1.25,
        recommended_postprocess_preset="quality_sharp",
    ),
    "metric_lidar_sh0_cosine": Splat2DGSTrainRecipe(
        name="metric_lidar_sh0_cosine",
        description=(
            "Full non-destructive synthesis (T01 + T05 + T14, omitting LPIPS-degrading w_exp_med and MCMC): "
            "SH0-only + dual expected/median LiDAR depth + cosine schedule + safe 2DGS surface weights."
        ),
        max_sh_deg=0,
        w_depth=0.16,
        depth_beta=0.12,
        depth_both=True,
        depth_start_frac=0.10,
        lr_sched="cosine",
        sh0_lr=4.0e-3,
        means_lr_mul=1.25,
        recommended_postprocess_preset="pareto_v1",
    ),
    "stage_a_baseline": Splat2DGSTrainRecipe(
        name="stage_a_baseline",
        description="Original Stage-A 2DGS metric reference baseline (T00/T19) for reproducible ablations.",
        recommended_postprocess_preset="pareto_v1",
    ),
}

AUTORESEARCH_GUARDRAILS: dict[str, str] = {
    "no_strong_dist_nrm": "Keep w_dist <= 0.12 and w_nrm <= 0.08 (0.25/0.12 caused +5.2 m blind LiDAR collapse).",
    "no_exp_med_agree": "Keep w_exp_med == 0.0 (0.12 caused +0.052 blind LPIPS degradation and +40.8% wall thickness).",
    "no_mcmc_2dgs": "Use DefaultStrategy(key_for_gradient='gradient_2dgs'), not MCMCStrategy (-11.8% cov, +2.98 m LiDAR).",
    "keep_bilagrid_tv": "Keep bila_lr <= 0.003 and bila_tv_w >= 0.012 (agile 0.005/0.005 lost -0.51 dB blind PSNR).",
    "keep_rob_q_conservative": "Keep rob_q >= 0.90 (0.82-0.85 lost -0.09 to -0.31 dB blind PSNR).",
    "no_unsupervised_half_res_warmup": "Do not disable LiDAR depth during 0.5x warmup (N07 caused +60.1 cm blind LiDAR drift).",
    "no_unanchored_pose_opt": "Fixed ALIKED+LightGlue poses outperformed soft SE(3) pose refinement (N08 -0.88 Pareto).",
    "no_patch_vgg_lpips_train": "Patch VGG LPIPS training loss (P07) traded -0.17 dB PSNR; pure-math MS-SSIM + cosine LR tail beat it (-0.0141 LPIPS, +0.14 dB PSNR).",
    "no_cosine_with_soft_op_decay": "Do not combine lr_sched='cosine' with soft_op_decay=True (T01/T08 inflated raw wall thickness +25.7%).",
    "no_midtrain_reseed_injection": "Do not inject new surfels mid-training via alpha-gap LiDAR reseeding (Track #6 G01/G02/G05/G07 lost -0.22 to -0.54 dB PSNR and -3.3% to -5.5% cov even at cap_max=300k).",
    "keep_midtrain_snap_planarity_042": "Keep mid-training planar snap planarity_thr around 0.42 (tightening to 0.32 regressed 4-LM 5.5k-step blind LiDAR +2.6 cm and TSDF mesh +3.2 cm: 0.463 m -> 0.495 m).",
    "keep_depth_w_035_for_curved_mesh": "Keep depth_w_early=0.35 / depth_w_late=0.05 (metric_lidar_v5 default) when TSDF mesh cohesion on curved facades matters: Track #7 U04 (0.25->0.02) won +2.73 clean Pareto (+0.126 dB PSNR, -0.0047 LPIPS) but drifted +2.6 cm 4-LM blind LiDAR and dropped Guggenheim TSDF main comp (62.4% -> 30.0%); keeping 0.35->0.05 with pure 3-scale MS-SSIM (metric_lidar_v5 / U01) beat v4 at 5,500 steps on PSNR (+0.105/+0.062 dB), blind LiDAR (-1.35 cm p50, -11.1/-8.8 cm p90), coverage (+1.14%), and TSDF main-component cohesion (+9.0% v1, Guggenheim 30.2% -> 57.7%).",
    "no_direct_lidar_pca_normals": "Do not add direct 80%-train-LiDAR PCA normal supervision on top of 2DGS self-consistent depth-normals (Track #8 T8_03 w=0.03 lost -1.35 Pareto / +3.0 cm LiDAR; T8_04 w=0.06 lost -1.08 Pareto / +4.4% WT; sparse LiDAR PCA normals are noisy across mullions/cornices).",
    "no_late_lr_tail_75": "Do not delay all-param cosine LR tail to 0.75 on metric_lidar_v5 (Track #8 T8_02 lost -1.29 Pareto, +0.0061 LPIPS, +3.7% MB vs default exp schedule).",
    "bila648_unseen_cohesion_tradeoff": "6x4x8 high-luma bilagrid (metric_lidar_v5_bila648) improves LPIPS (-0.0054), WT (-2.68%), and unseen TSDF mesh p50 (-1.7/-2.8 cm) across 4 unseen NYC landmarks, but trades +4.2 cm splat LiDAR p50 and -4.3% TSDF main-component cohesion (Federal Hall -18.2%) vs default 8x6x6 in metric_lidar_v5.",
}


def get_train_recipe(preset: str = "metric_lidar_v5", **overrides: Any) -> Splat2DGSTrainRecipe:
    """Return a validated `Splat2DGSTrainRecipe` from a named preset with optional field overrides."""
    if preset not in TRAIN_PRESETS:
        raise ValueError(f"Unknown 2DGS training preset '{preset}'. Choose from: {sorted(TRAIN_PRESETS)}")
    base = TRAIN_PRESETS[preset].to_dict()
    unknown = set(overrides) - set(base)
    if unknown:
        raise ValueError(f"Unknown Splat2DGSTrainRecipe field(s): {sorted(unknown)}")
    base.update(overrides)
    return Splat2DGSTrainRecipe(**base)

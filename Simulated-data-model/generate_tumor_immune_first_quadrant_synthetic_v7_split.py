#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Tumor-immune first-quadrant synthetic spatial transcriptomics generator
=========================================================

This version uses:
1. A fixed asymmetric tissue domain with a visible upper notch and right lobe.
2. A smooth curved tumor-immune interface.
3. A solid Tumor region below/left of the interface.
4. A solid Immune region above/right of the interface.
5. Tumor/immune gene-state dynamics.
6. Tumor outward invasion + immune-directed migration.
7. Local tumor-immune reaction terms.
8. Birth-death population dynamics (unbalanced setting).
9. Sparse observation snapshots.
10. Artificial rigid rotations of observed spatial coordinates.
11. Complete hidden ground truth for benchmarking.

The TRUE dynamics always evolve in one fixed reference coordinate system.
Only the SAVED OBSERVATIONS are rotated. Therefore:
    true biological migration != artificial slice rotation

Dependencies:
    numpy
    pandas
    scipy
    matplotlib

Run:
    python generate_tumor_immune_regional_synthetic_v4.py

Output:
    tumor_immune_regional_synthetic_v4/
        config.json
        macro_ground_truth.csv
        macro_sparse_snapshots.csv
        snapshot_manifest.csv
        ground_truth_snapshots/
        model_input/
        plots/
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, map_coordinates


# ============================================================
# 0. Configuration
# ============================================================

@dataclass
class Config:

    # --------------------------------------------------------
    # Reproducibility
    # --------------------------------------------------------
    seed: int = 20260818

    # --------------------------------------------------------
    # Time
    # --------------------------------------------------------
    t0: float = 0.0
    t_end: float = 3.0
    dt: float = 0.005

    # Training snapshots
    train_times: Tuple[float, ...] = (
        0.0, 0.5, 1.0, 1.5, 2.0, 2.5
    )

    # Hold-out future snapshot
    future_time: float = 3.0

    # Artificial rotations applied ONLY to observed coordinates
    train_rotation_deg: Tuple[float, ...] = (
        0.0, 8.0, 16.0, 24.0, 32.0, 40.0
    )
    future_rotation_deg: float = 48.0

    # Optional translations of observed coordinates.
    # Defaults to zero to match the simple rotation benchmark.
    train_translation_xy: Tuple[Tuple[float, float], ...] = (
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
        (0.0, 0.0),
    )
    future_translation_xy: Tuple[float, float] = (0.0, 0.0)

    # --------------------------------------------------------
    # FIRST-QUADRANT tissue domain
    #
    # Entire tissue lives in:
    #
    #     x >= 0, y >= 0
    #
    # Tumor reference center:
    #
    #     (0, 0)
    #
    # The outer tissue is described by:
    #
    #     0 <= x <= tissue_xmax
    #     0 <= y <= tissue_top(x)
    #
    # The upper boundary is asymmetric and contains a shallow
    # central notch + a right-side bulge.
    # --------------------------------------------------------
    tissue_xmax: float = 3.8
    tissue_ybase: float = 2.65

    # Upper-boundary shape
    top_left_drop: float = 0.10
    top_linear_slope: float = -0.05

    top_notch_amp: float = 0.42
    top_notch_center: float = 1.85
    top_notch_width: float = 0.28

    top_right_bulge_amp: float = 0.28
    top_right_bulge_center: float = 2.85
    top_right_bulge_width: float = 0.42

    top_far_right_drop_amp: float = 0.22
    top_far_right_drop_center: float = 3.55
    top_far_right_drop_width: float = 0.22

    min_tissue_height: float = 1.15

    # --------------------------------------------------------
    # Curved Tumor-Immune interface
    #
    # Tumor:
    #       0 <= y < interface_y(x)
    #
    # Immune:
    #       interface_y(x) <= y <= tissue_top(x)
    #
    # This creates a solid Tumor region attached to the origin,
    # and an Immune-rich compartment in the upper/right region.
    # --------------------------------------------------------
    interface_base: float = 1.35
    interface_linear: float = -0.08

    # Left-middle downward dip
    interface_dip_amp: float = 0.42
    interface_dip_center: float = 1.10
    interface_dip_width: float = 0.23

    # Mild central recovery
    interface_bump_amp: float = 0.18
    interface_bump_center: float = 1.85
    interface_bump_width: float = 0.32

    # Strong right-side drop so Tumor expands into lower-right
    interface_right_drop_amp: float = 0.55
    interface_right_drop_center: float = 2.55
    interface_right_drop_steepness: float = 5.5

    # Initial sampling margin from the top boundary
    initialization_boundary_margin: float = 0.035
    # --------------------------------------------------------
    # Initial populations
    # --------------------------------------------------------
    n_tumor0: int = 2400
    n_immune0: int = 1800

    # The tumor is initially a SOLID lower/left compartment.
    # This point is used only as the reference center of the
    # tumor outward-migration drift.
    tumor_center_x: float = 0.00
    tumor_center_y: float = 0.00

    # The immune population is initially a SOLID upper/right
    # compartment.  No ring/shell initialization is used.

    # --------------------------------------------------------
    # Density estimation
    # --------------------------------------------------------
    grid_size: int = 151
    kde_bandwidth: float = 0.14

    # Local density normalization is fixed from t=0
    density_ref_quantile: float = 0.50

    # --------------------------------------------------------
    # Tumor reaction:
    #
    # g_T = lambda_T (1 - rho_T/K) - k rho_I
    # --------------------------------------------------------
    lambda_T: float = 0.55
    K: float = 1.35
    k: float = 0.55

    # --------------------------------------------------------
    # Immune reaction:
    #
    # g_I = sigma_I
    #       + alpha_I rho_T/(h_I + rho_T)
    #       - m rho_T
    #       - delta_I
    # --------------------------------------------------------
    sigma_I: float = 0.08
    alpha_I: float = 0.45
    h_I: float = 0.25
    m: float = 0.18
    delta_I: float = 0.15

    # --------------------------------------------------------
    # Tumor gene programs
    # Shared gene-state coordinates:
    # [P, V, R, A, C, E]
    #
    # Tumor-active:
    # P = proliferative program
    # V = invasive program
    # R = immune-resistance program
    # --------------------------------------------------------
    alpha_P: float = 1.00
    delta_P: float = 0.35
    eta_P: float = 0.40
    h_P: float = 0.30

    alpha_V: float = 0.55
    delta_V: float = 0.25
    eta_V: float = 0.80
    h_V: float = 0.30

    alpha_R: float = 0.90
    delta_R: float = 0.30
    h_R: float = 0.30

    # --------------------------------------------------------
    # Immune gene programs
    #
    # A = activation
    # C = cytotoxicity
    # E = exhaustion
    # --------------------------------------------------------
    alpha_A: float = 1.10
    delta_A: float = 0.25
    eta_A: float = 0.50
    h_A: float = 0.30

    alpha_C: float = 1.00
    delta_C: float = 0.30
    eta_C: float = 0.70

    alpha_E: float = 0.80
    beta_E: float = 0.30
    delta_E: float = 0.15
    h_E: float = 0.30

    hill_n: int = 4

    # Inactive programs decay toward zero
    off_decay: float = 1.0

    # --------------------------------------------------------
    # Stochasticity in gene state
    # --------------------------------------------------------
    sigma_gene: float = 0.03
    sigma_gene_off: float = 0.006

    # --------------------------------------------------------
    # Spatial dynamics
    #
    # Tumor:
    # outward invasion from original tumor center
    # + movement away from immune-rich region
    #
    # Immune:
    # chemotaxis-like movement toward tumor-rich region
    # --------------------------------------------------------
    tumor_radial_speed: float = 0.10
    tumor_immune_avoidance: float = 0.05
    immune_tumor_attraction: float = 0.28

    # --------------------------------------------------------
    # Internal T/I morphology remodeling
    #
    # These terms do NOT prescribe the morphology at each time.
    # They only modify the velocity fields near the initial
    # Tumor-Immune interface so that visible protrusions,
    # indentations, infiltration and exclusion emerge
    # dynamically.
    # --------------------------------------------------------

    # Tumor invasion normal to the T/I interface
    tumor_interface_invasion: float = 0.42

    # Width of the active remodeling band around the interface
    interface_bandwidth: float = 0.32

    # Tumor interface invasion strengthens with time
    interface_invasion_time_gain: float = 0.55

    # Two spatially heterogeneous Tumor invasion hot spots
    tumor_hotspot1_x: float = 0.85
    tumor_hotspot1_amp: float = 1.00
    tumor_hotspot1_width: float = 0.38

    tumor_hotspot2_x: float = 2.45
    tumor_hotspot2_amp: float = 0.75
    tumor_hotspot2_width: float = 0.48

    # Immune infiltration toward Tumor near the interface
    immune_interface_infiltration: float = 0.18

    # Local late immune exclusion / retreat on the right side
    immune_exclusion_strength: float = 0.16
    immune_exclusion_center_x: float = 2.35
    immune_exclusion_width: float = 0.48

    # --------------------------------------------------------
    # Explicit TWO-BRANCH morphology remodeling
    #
    # Goal:
    #   Tumor gradually separates into two spatial branches,
    #   and Immune also reorganizes into two branches.
    #
    # These are velocity-field biases, NOT hard reassignment of
    # cell labels or pre-specified snapshots.
    # --------------------------------------------------------

    # Overall strength of branch separation
    tumor_split_strength: float = 0.34
    immune_split_strength: float = 0.30

    # Split develops gradually after early time
    split_time_start: float = 0.45
    split_time_mid: float = 1.45
    split_time_steepness: float = 4.0

    # Tumor branch attractor centers
    tumor_branch1_x: float = 1.05
    tumor_branch1_y: float = 1.15

    tumor_branch2_x: float = 2.55
    tumor_branch2_y: float = 0.58

    # Immune branch attractor centers
    immune_branch1_x: float = 0.95
    immune_branch1_y: float = 2.15

    immune_branch2_x: float = 2.85
    immune_branch2_y: float = 1.65

    # Horizontal assignment boundary between left/right branch
    branch_switch_x: float = 1.80
    branch_switch_width: float = 0.32

    # Repulsive gap near the middle to visually separate branches
    split_gap_x: float = 1.80
    split_gap_width: float = 0.28
    tumor_gap_repulsion: float = 0.18
    immune_gap_repulsion: float = 0.14

    # Keep the branch drift local enough that the outer tissue
    # shape is still controlled by the fixed tissue boundary.
    split_max_speed: float = 0.46

    # D_tumor: float = 0.0006
    # D_immune: float = 0.0010
    D_tumor = 0.00012
    D_immune = 0.00020

    # --------------------------------------------------------
    # Birth-death
    # --------------------------------------------------------
    growth_clip: float = 2.0
    daughter_gene_sd: float = 0.015
    daughter_pos_sd: float = 0.003

    # Numerical safety
    eps: float = 1e-8
    max_cells_per_population: int = 80000

    # --------------------------------------------------------
    # Output
    # --------------------------------------------------------
    output_dir: str = "tumor_immune_first_quadrant_synthetic_v7_split"
    clear_output_dir: bool = True


# ============================================================
# 1. Global definitions
# ============================================================

SCRIPT_VERSION = "FIRST_QUADRANT_V7_SPLIT_2026-08-25"
PROGRAM_NAMES = ["P", "V", "R", "A", "C", "E"]


# ============================================================
# 2. First-quadrant tissue domain + curved T/I interface
# ============================================================

def tissue_top(
    x: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Upper boundary y_top(x) of the first-quadrant tissue.

    The whole tissue is:
        0 <= x <= tissue_xmax
        0 <= y <= tissue_top(x)

    The curve contains:
        - a shallow middle notch,
        - a rounded right bulge,
        - a mild far-right descent.
    """
    x = np.asarray(x, dtype=float)

    y = (
        cfg.tissue_ybase
        - cfg.top_left_drop
        + cfg.top_linear_slope * x
    )

    y -= (
        cfg.top_notch_amp
        * np.exp(
            -0.5
            * (
                (
                    x - cfg.top_notch_center
                )
                / cfg.top_notch_width
            ) ** 2
        )
    )

    y += (
        cfg.top_right_bulge_amp
        * np.exp(
            -0.5
            * (
                (
                    x - cfg.top_right_bulge_center
                )
                / cfg.top_right_bulge_width
            ) ** 2
        )
    )

    y -= (
        cfg.top_far_right_drop_amp
        * np.exp(
            -0.5
            * (
                (
                    x - cfg.top_far_right_drop_center
                )
                / cfg.top_far_right_drop_width
            ) ** 2
        )
    )

    return np.maximum(
        y,
        cfg.min_tissue_height,
    )


def interface_y(
    x: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Curved Tumor-Immune interface.

    Tumor:
        0 <= y < interface_y(x)

    Immune:
        interface_y(x) <= y <= tissue_top(x)

    By construction, the Tumor compartment is attached to the
    origin (0,0), which is also the Tumor migration reference
    center.
    """
    x = np.asarray(x, dtype=float)

    y = (
        cfg.interface_base
        + cfg.interface_linear * x
    )

    # Left-middle downward dip
    y -= (
        cfg.interface_dip_amp
        * np.exp(
            -0.5
            * (
                (
                    x - cfg.interface_dip_center
                )
                / cfg.interface_dip_width
            ) ** 2
        )
    )

    # Mild central recovery
    y += (
        cfg.interface_bump_amp
        * np.exp(
            -0.5
            * (
                (
                    x - cfg.interface_bump_center
                )
                / cfg.interface_bump_width
            ) ** 2
        )
    )

    # Strong right-side drop
    y -= (
        cfg.interface_right_drop_amp
        / (
            1.0
            + np.exp(
                -cfg.interface_right_drop_steepness
                * (
                    x - cfg.interface_right_drop_center
                )
            )
        )
    )

    # Keep the interface strictly inside the tissue.
    top = tissue_top(
        np.clip(
            x,
            0.0,
            cfg.tissue_xmax,
        ),
        cfg,
    )

    y = np.minimum(
        y,
        top - 0.18,
    )

    y = np.maximum(
        y,
        0.28,
    )

    return y


def interface_derivative(
    x: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Numerical derivative f'(x) of the T/I interface:
        y = f(x)
    """
    x = np.asarray(
        x,
        dtype=float,
    )

    h = 1e-4

    fp = interface_y(
        x + h,
        cfg,
    )

    fm = interface_y(
        x - h,
        cfg,
    )

    return (
        fp - fm
    ) / (
        2.0 * h
    )


def interface_normal(
    x: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Unit normal pointing from Tumor toward Immune.

    For interface:
        y = f(x)

    an upward-pointing normal is:
        (-f'(x), 1)
    """
    slope = interface_derivative(
        x,
        cfg,
    )

    normal = np.column_stack(
        [
            -slope,
            np.ones_like(slope),
        ]
    )

    normal /= (
        np.linalg.norm(
            normal,
            axis=1,
            keepdims=True,
        )
        + cfg.eps
    )

    return normal


def smooth_split_activation(
    t: float,
    cfg: Config,
) -> float:
    """
    Smoothly turn on the two-branch remodeling.

    Near t=0:
        ~0

    Around split_time_mid:
        rapidly increases

    Late time:
        ~1
    """
    if t <= cfg.split_time_start:
        return 0.0

    return float(
        1.0
        / (
            1.0
            + np.exp(
                -cfg.split_time_steepness
                * (
                    t - cfg.split_time_mid
                )
            )
        )
    )


def branch_assignment_weights(
    x: np.ndarray,
    cfg: Config,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Smooth left/right branch membership weights.
    """
    x = np.asarray(
        x,
        dtype=float,
    )

    w_right = (
        1.0
        / (
            1.0
            + np.exp(
                -(
                    x
                    - cfg.branch_switch_x
                )
                / max(
                    cfg.branch_switch_width,
                    cfg.eps,
                )
            )
        )
    )

    w_left = 1.0 - w_right

    return (
        w_left,
        w_right,
    )


def clipped_vector_field(
    v: np.ndarray,
    max_speed: float,
    eps: float = 1e-8,
) -> np.ndarray:
    """
    Clip vector magnitudes without changing direction.
    """
    v = np.asarray(
        v,
        dtype=float,
    )

    nrm = np.linalg.norm(
        v,
        axis=1,
        keepdims=True,
    )

    scale = np.minimum(
        1.0,
        max_speed
        / (
            nrm
            + eps
        ),
    )

    return (
        v * scale
    )


def points_inside_domain(
    z: np.ndarray,
    cfg: Config,
    radial_margin: float = 0.0,
) -> np.ndarray:
    """
    Boolean mask for the fixed first-quadrant tissue domain.

    radial_margin is kept only for backward compatibility;
    here it is interpreted as a fractional safety margin from
    the top/right boundaries.
    """
    if len(z) == 0:
        return np.zeros(
            0,
            dtype=bool,
        )

    x = z[:, 0]
    y = z[:, 1]

    x_max = (
        cfg.tissue_xmax
        * (
            1.0
            - radial_margin
        )
    )

    x_clip = np.clip(
        x,
        0.0,
        cfg.tissue_xmax,
    )

    top = tissue_top(
        x_clip,
        cfg,
    )

    top = (
        top
        * (
            1.0
            - radial_margin
        )
    )

    return (
        (x >= 0.0)
        & (y >= 0.0)
        & (x <= x_max)
        & (y <= top)
    )


def region_mask(
    z: np.ndarray,
    cfg: Config,
    region: str,
) -> np.ndarray:
    """
    Initial compartment mask.

    Tumor:
        below the interface, attached to (0,0)

    Immune:
        above the interface
    """
    inside = points_inside_domain(
        z,
        cfg,
        radial_margin=cfg.initialization_boundary_margin,
    )

    yi = interface_y(
        z[:, 0],
        cfg,
    )

    if region.lower() == "tumor":
        return (
            inside
            & (
                z[:, 1] < yi
            )
        )

    if region.lower() == "immune":
        return (
            inside
            & (
                z[:, 1] >= yi
            )
        )

    raise ValueError(
        f"Unknown region: {region}"
    )


def sample_region_uniform(
    rng: np.random.Generator,
    n: int,
    cfg: Config,
    region: str,
) -> np.ndarray:
    """
    Approximately area-uniform rejection sampling in one of
    the two first-quadrant compartments.
    """
    y_max = float(
        np.max(
            tissue_top(
                np.linspace(
                    0.0,
                    cfg.tissue_xmax,
                    2000,
                ),
                cfg,
            )
        )
    )

    accepted = []
    total = 0
    attempts = 0

    while total < n:
        need = n - total

        batch = max(
            4000,
            6 * need,
        )

        cand = np.column_stack(
            [
                rng.uniform(
                    0.0,
                    cfg.tissue_xmax,
                    batch,
                ),
                rng.uniform(
                    0.0,
                    y_max,
                    batch,
                ),
            ]
        )

        keep = region_mask(
            cand,
            cfg,
            region,
        )

        if np.any(keep):
            pts = cand[keep]
            accepted.append(pts)
            total += len(pts)

        attempts += 1

        if attempts > 100:
            raise RuntimeError(
                f"Could not sample enough points for {region}. "
                "Please inspect the tissue/interface parameters."
            )

    return np.vstack(
        accepted
    )[:n]


def reflect_into_tissue(
    z: np.ndarray,
    cfg: Config,
    margin: float = 1e-5,
) -> np.ndarray:
    """
    Keep particles inside the first-quadrant tissue.

    Reflection rules:
        x < 0          -> reflect at x=0
        y < 0          -> reflect at y=0
        x > tissue_xmax -> reflect at x=tissue_xmax
        y > tissue_top(x) -> reflect vertically at y_top(x)

    This preserves the original simulator's fixed-domain,
    no-flux-like behavior while allowing the Tumor center to
    remain exactly at (0,0).
    """
    if len(z) == 0:
        return z

    z = z.copy()

    for _ in range(8):

        # Reflect at x = 0
        left = z[:, 0] < 0.0
        if np.any(left):
            z[left, 0] = -z[left, 0]

        # Reflect at y = 0
        bottom = z[:, 1] < 0.0
        if np.any(bottom):
            z[bottom, 1] = -z[bottom, 1]

        # Reflect at x = xmax
        right = z[:, 0] > cfg.tissue_xmax
        if np.any(right):
            z[right, 0] = (
                2.0 * cfg.tissue_xmax
                - z[right, 0]
            )

        # A second safeguard in case reflection overshoots
        z[:, 0] = np.clip(
            z[:, 0],
            0.0,
            cfg.tissue_xmax - margin,
        )

        # Reflect at curved top boundary
        top = tissue_top(
            z[:, 0],
            cfg,
        )

        above = z[:, 1] > top

        if np.any(above):
            z[above, 1] = (
                2.0 * top[above]
                - z[above, 1]
            )

        # Final lower-bound safeguard
        z[:, 1] = np.maximum(
            z[:, 1],
            0.0,
        )

        if np.all(
            points_inside_domain(
                z,
                cfg,
            )
        ):
            break

    # Strict final projection
    z[:, 0] = np.clip(
        z[:, 0],
        0.0,
        cfg.tissue_xmax - margin,
    )

    top = tissue_top(
        z[:, 0],
        cfg,
    )

    z[:, 1] = np.clip(
        z[:, 1],
        0.0,
        top - margin,
    )

    return z


def tissue_boundary_xy(
    cfg: Config,
    n: int = 1000,
):
    """
    Closed outer tissue boundary for diagnostics.
    """
    x_top = np.linspace(
        0.0,
        cfg.tissue_xmax,
        n,
    )

    y_top = tissue_top(
        x_top,
        cfg,
    )

    x_right = np.full(
        n // 8,
        cfg.tissue_xmax,
    )

    y_right = np.linspace(
        y_top[-1],
        0.0,
        n // 8,
    )

    x_bottom = np.linspace(
        cfg.tissue_xmax,
        0.0,
        n,
    )

    y_bottom = np.zeros_like(
        x_bottom
    )

    x_left = np.zeros(
        n // 8,
    )

    y_left = np.linspace(
        0.0,
        y_top[0],
        n // 8,
    )

    x = np.concatenate(
        [
            x_top,
            x_right,
            x_bottom,
            x_left,
        ]
    )

    y = np.concatenate(
        [
            y_top,
            y_right,
            y_bottom,
            y_left,
        ]
    )

    return x, y


# ------------------------------------------------------------
# Backward-compatible aliases used elsewhere in the old script
# ------------------------------------------------------------

def peanut_radius(
    theta: np.ndarray,
    cfg: Config,
) -> np.ndarray:
    """
    Compatibility-only helper.

    Returns the distance from the origin to the first-quadrant
    tissue boundary along each ray theta.

    Only theta in [0, pi/2] is physically relevant. Other
    directions return zero.
    """
    theta = np.asarray(
        theta,
        dtype=float,
    )

    out = np.zeros_like(
        theta,
        dtype=float,
    )

    valid = (
        (theta >= 0.0)
        & (theta <= 0.5 * np.pi)
    )

    if np.any(valid):

        th = theta[valid]

        # Candidate intersection with x = tissue_xmax
        cos_th = np.cos(th)
        sin_th = np.sin(th)

        r_right = np.where(
            cos_th > 1e-12,
            cfg.tissue_xmax / cos_th,
            np.inf,
        )

        # Candidate top intersection solved by bisection
        r_lo = np.zeros_like(
            th
        )

        r_hi = np.maximum(
            r_right,
            cfg.tissue_ybase
            / np.maximum(
                sin_th,
                1e-12,
            ),
        )

        r_hi = np.where(
            np.isfinite(r_hi),
            r_hi,
            2.0 * max(
                cfg.tissue_xmax,
                cfg.tissue_ybase,
            ),
        )

        for _ in range(50):

            r_mid = 0.5 * (
                r_lo + r_hi
            )

            x_mid = (
                r_mid
                * cos_th
            )

            y_mid = (
                r_mid
                * sin_th
            )

            inside = (
                (x_mid <= cfg.tissue_xmax)
                & (
                    y_mid
                    <= tissue_top(
                        np.clip(
                            x_mid,
                            0.0,
                            cfg.tissue_xmax,
                        ),
                        cfg,
                    )
                )
            )

            r_lo = np.where(
                inside,
                r_mid,
                r_lo,
            )

            r_hi = np.where(
                inside,
                r_hi,
                r_mid,
            )

        out[valid] = r_lo

    return out


def reflect_into_peanut(
    z: np.ndarray,
    cfg: Config,
    margin: float = 1e-5,
) -> np.ndarray:
    return reflect_into_tissue(
        z,
        cfg,
        margin=margin,
    )


def peanut_boundary_xy(
    cfg: Config,
    n: int = 1000,
):
    return tissue_boundary_xy(
        cfg,
        n=n,
    )


# ============================================================
# 3. Generic utilities
# ============================================================

def rotation_matrix(deg: float) -> np.ndarray:
    th = np.deg2rad(deg)
    return np.array(
        [
            [np.cos(th), -np.sin(th)],
            [np.sin(th),  np.cos(th)],
        ],
        dtype=float,
    )


def clip_gene_state(q: np.ndarray) -> np.ndarray:
    return np.clip(q, 0.0, 1.0)


def safe_hill_fraction(x: np.ndarray, h: float) -> np.ndarray:
    return x / (h + x + 1e-12)


def fmt_time(t: float) -> str:
    return f"{t:.2f}".replace(".", "p")


def weighted_choice(
    rng: np.random.Generator,
    weights: np.ndarray,
    n: int,
) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = weights / weights.sum()
    return rng.choice(len(weights), size=n, p=weights)


# ============================================================
# 4. Population object
# ============================================================

@dataclass
class Population:
    ids: np.ndarray
    parent_ids: np.ndarray
    q: np.ndarray
    z: np.ndarray

    def __len__(self) -> int:
        return self.z.shape[0]


# ============================================================
# 5. Tumor-immune simulator
# ============================================================

class TumorImmuneBeanSimulator:

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

        self.time = cfg.t0
        self.next_id = 0

        # ----------------------------------------------------
        # Grid bounding box for first-quadrant tissue
        # ----------------------------------------------------
        self.x_min = 0.0
        self.x_max = float(
            cfg.tissue_xmax
        )

        x_probe = np.linspace(
            0.0,
            cfg.tissue_xmax,
            4000,
        )

        self.y_min = 0.0
        self.y_max = 1.06 * float(
            np.max(
                tissue_top(
                    x_probe,
                    cfg,
                )
            )
        )

        self.grid_edges_x = np.linspace(
            self.x_min,
            self.x_max,
            cfg.grid_size + 1,
        )

        self.grid_edges_y = np.linspace(
            self.y_min,
            self.y_max,
            cfg.grid_size + 1,
        )

        self.grid_centers_x = 0.5 * (
            self.grid_edges_x[:-1]
            + self.grid_edges_x[1:]
        )

        self.grid_centers_y = 0.5 * (
            self.grid_edges_y[:-1]
            + self.grid_edges_y[1:]
        )

        self.dx = float(
            self.grid_centers_x[1]
            - self.grid_centers_x[0]
        )

        self.dy = float(
            self.grid_centers_y[1]
            - self.grid_centers_y[0]
        )

        self.sigma_grid = (
            cfg.kde_bandwidth
            / np.sqrt(
                self.dx * self.dy
            )
        )

        # ----------------------------------------------------
        # Grid mask for fixed asymmetric tissue
        # ----------------------------------------------------
        X, Y = np.meshgrid(
            self.grid_centers_x,
            self.grid_centers_y,
            indexing="xy",
        )

        pts = np.column_stack([X.ravel(), Y.ravel()])
        mask = points_inside_domain(pts, cfg)

        self.domain_mask = mask.reshape(
            cfg.grid_size,
            cfg.grid_size,
        )

        # ----------------------------------------------------
        # Initialize populations
        # ----------------------------------------------------
        self.tumor = self._initialize_tumor()
        self.immune = self._initialize_immune()

        # ----------------------------------------------------
        # Fixed local-density scaling determined only at t=0
        # ----------------------------------------------------
        raw_T, raw_I, _, _, _, _ = (
            self._build_raw_density_fields()
        )

        T_at_T = self._sample_field(raw_T, self.tumor.z)
        I_at_I = self._sample_field(raw_I, self.immune.z)

        qref = cfg.density_ref_quantile

        T_positive = T_at_T[T_at_T > 0]
        I_positive = I_at_I[I_at_I > 0]

        self.rhoT_ref = float(
            np.quantile(T_positive, qref)
        )
        self.rhoI_ref = float(
            np.quantile(I_positive, qref)
        )

        self.rhoT_ref = max(self.rhoT_ref, cfg.eps)
        self.rhoI_ref = max(self.rhoI_ref, cfg.eps)

        self.macro_records = []

    # ========================================================
    # 5.1 IDs
    # ========================================================

    def _new_ids(self, n: int) -> np.ndarray:
        ids = np.arange(
            self.next_id,
            self.next_id + n,
            dtype=np.int64,
        )
        self.next_id += n
        return ids

    # ========================================================
    # 5.2 Initial solid Tumor compartment
    # ========================================================

    def _initialize_tumor(self) -> Population:
        c = self.cfg
        n = c.n_tumor0

        # ----------------------------------------------------
        # SOLID Tumor region:
        #     y < interface_y(x)
        #
        # Points are sampled approximately uniformly in area.
        # No ring/core radial construction is used.
        # ----------------------------------------------------
        z = sample_region_uniform(
            self.rng,
            n,
            c,
            region="Tumor",
        )

        # Shared 6-D latent program space:
        # [P, V, R, A, C, E]
        q = np.zeros(
            (n, 6),
            dtype=float,
        )

        q[:, 0] = self.rng.normal(
            0.75, 0.05, n
        )  # P

        q[:, 1] = self.rng.normal(
            0.15, 0.04, n
        )  # V

        q[:, 2] = self.rng.normal(
            0.10, 0.03, n
        )  # R

        # Immune-specific programs inactive in tumor
        q[:, 3] = self.rng.normal(
            0.02, 0.01, n
        )
        q[:, 4] = self.rng.normal(
            0.02, 0.01, n
        )
        q[:, 5] = self.rng.normal(
            0.02, 0.01, n
        )

        q = clip_gene_state(q)

        ids = self._new_ids(n)

        parent_ids = np.full(
            n,
            -1,
            dtype=np.int64,
        )

        return Population(
            ids=ids,
            parent_ids=parent_ids,
            q=q,
            z=z,
        )

    # ========================================================
    # 5.3 Initial solid Immune compartment
    # ========================================================

    def _initialize_immune(self) -> Population:
        c = self.cfg
        n = c.n_immune0

        # ----------------------------------------------------
        # SOLID Immune region:
        #     y >= interface_y(x)
        #
        # This is an area-filling upper/right compartment,
        # rather than a peripheral shell.
        # ----------------------------------------------------
        z = sample_region_uniform(
            self.rng,
            n,
            c,
            region="Immune",
        )

        q = np.zeros(
            (n, 6),
            dtype=float,
        )

        # Tumor-specific programs inactive in immune
        q[:, 0] = self.rng.normal(
            0.02, 0.01, n
        )
        q[:, 1] = self.rng.normal(
            0.02, 0.01, n
        )
        q[:, 2] = self.rng.normal(
            0.02, 0.01, n
        )

        q[:, 3] = self.rng.normal(
            0.15, 0.04, n
        )  # A

        q[:, 4] = self.rng.normal(
            0.10, 0.03, n
        )  # C

        q[:, 5] = self.rng.normal(
            0.05, 0.02, n
        )  # E

        q = clip_gene_state(q)

        ids = self._new_ids(n)

        parent_ids = np.full(
            n,
            -1,
            dtype=np.int64,
        )

        return Population(
            ids=ids,
            parent_ids=parent_ids,
            q=q,
            z=z,
        )

    # ========================================================
    # 5.4 Density fields
    # ========================================================

    def _histogram_density(
        self,
        z: np.ndarray,
    ) -> np.ndarray:

        if len(z) == 0:
            return np.zeros(
                (
                    self.cfg.grid_size,
                    self.cfg.grid_size,
                ),
                dtype=float,
            )

        # rows = y, columns = x
        H, _, _ = np.histogram2d(
            z[:, 1],
            z[:, 0],
            bins=[
                self.grid_edges_y,
                self.grid_edges_x,
            ],
        )

        rho = gaussian_filter(
            H,
            sigma=self.sigma_grid,
            mode="constant",
            cval=0.0,
        )

        rho = rho / (self.dx * self.dy)

        # Tissue does not exist outside the asymmetric outer domain.
        rho = rho * self.domain_mask

        return rho

    def _build_raw_density_fields(self):
        rhoT = self._histogram_density(
            self.tumor.z
        )
        rhoI = self._histogram_density(
            self.immune.z
        )

        # np.gradient:
        # axis 0 -> y
        # axis 1 -> x
        dTy, dTx = np.gradient(
            rhoT,
            self.dy,
            self.dx,
        )

        dIy, dIx = np.gradient(
            rhoI,
            self.dy,
            self.dx,
        )

        # Avoid using gradients outside tissue.
        dTx *= self.domain_mask
        dTy *= self.domain_mask
        dIx *= self.domain_mask
        dIy *= self.domain_mask

        return (
            rhoT,
            rhoI,
            dTx,
            dTy,
            dIx,
            dIy,
        )

    def _build_normalized_fields(self):
        (
            rhoT,
            rhoI,
            dTx,
            dTy,
            dIx,
            dIy,
        ) = self._build_raw_density_fields()

        rhoT = rhoT / self.rhoT_ref
        rhoI = rhoI / self.rhoI_ref

        dTx = dTx / self.rhoT_ref
        dTy = dTy / self.rhoT_ref

        dIx = dIx / self.rhoI_ref
        dIy = dIy / self.rhoI_ref

        return (
            rhoT,
            rhoI,
            dTx,
            dTy,
            dIx,
            dIy,
        )

    def _sample_field(
        self,
        field: np.ndarray,
        z: np.ndarray,
    ) -> np.ndarray:

        if len(z) == 0:
            return np.empty(
                0,
                dtype=float,
            )

        x_idx = (
            z[:, 0]
            - self.grid_centers_x[0]
        ) / self.dx

        y_idx = (
            z[:, 1]
            - self.grid_centers_y[0]
        ) / self.dy

        coords = np.vstack(
            [y_idx, x_idx]
        )

        return map_coordinates(
            field,
            coords,
            order=1,
            mode="nearest",
        )

    def _sample_density_and_gradients(
        self,
        z: np.ndarray,
        fields,
    ):

        (
            rhoT,
            rhoI,
            dTx,
            dTy,
            dIx,
            dIy,
        ) = fields

        rt = self._sample_field(
            rhoT, z
        )
        ri = self._sample_field(
            rhoI, z
        )

        gradT = np.column_stack(
            [
                self._sample_field(
                    dTx, z
                ),
                self._sample_field(
                    dTy, z
                ),
            ]
        )

        gradI = np.column_stack(
            [
                self._sample_field(
                    dIx, z
                ),
                self._sample_field(
                    dIy, z
                ),
            ]
        )

        return rt, ri, gradT, gradI

    # ========================================================
    # 5.5 Tumor ground-truth dynamics
    # ========================================================

    def _tumor_dynamics(
        self,
        q: np.ndarray,
        z: np.ndarray,
        rhoT: np.ndarray,
        rhoI: np.ndarray,
        gradI: np.ndarray,
    ):

        c = self.cfg

        P, V, R, A, C, E = [
            q[:, j]
            for j in range(6)
        ]

        n = c.hill_n

        dq = np.zeros_like(q)

        # ----------------------------------------------------
        # P: proliferative program
        # ----------------------------------------------------
        dq[:, 0] = (
            c.alpha_P
            * (1.0 - P)
            / (1.0 + V**n)

            - c.delta_P * P

            - c.eta_P
            * safe_hill_fraction(
                rhoI, c.h_P
            )
            * P
        )

        # ----------------------------------------------------
        # V: invasive program
        #
        # Immune pressure promotes invasive phenotype.
        # P and V form a trade-off.
        # ----------------------------------------------------
        dq[:, 1] = (
            c.alpha_V
            * (1.0 - V)
            / (1.0 + P**n)

            + c.eta_V
            * safe_hill_fraction(
                rhoI, c.h_V
            )
            * (1.0 - V)

            - c.delta_V * V
        )

        # ----------------------------------------------------
        # R: immune-resistance program
        # ----------------------------------------------------
        dq[:, 2] = (
            c.alpha_R
            * safe_hill_fraction(
                rhoI, c.h_R
            )
            * (1.0 - R)

            - c.delta_R * R
        )

        # Immune-specific programs inactive in tumor
        dq[:, 3] = -c.off_decay * A
        dq[:, 4] = -c.off_decay * C
        dq[:, 5] = -c.off_decay * E

        # ----------------------------------------------------
        # Tumor physical migration
        #
        # Outward relative to the original compact inner tumor core.
        # ----------------------------------------------------
        center = np.array(
            [
                c.tumor_center_x,
                c.tumor_center_y,
            ],
            dtype=float,
        )

        outward_vec = z - center[None, :]

        outward_norm = np.linalg.norm(
            outward_vec,
            axis=1,
            keepdims=True,
        )

        e_out = outward_vec / (
            outward_norm + c.eps
        )

        # Avoid immune-rich regions
        gradI_norm = gradI / (
            np.linalg.norm(
                gradI,
                axis=1,
                keepdims=True,
            )
            + c.eps
        )

        # ----------------------------------------------------
        # Base Tumor migration
        # ----------------------------------------------------
        v_base = (
            c.tumor_radial_speed
            * (0.25 + V)[:, None]
            * e_out

            - c.tumor_immune_avoidance
            * gradI_norm
        )

        # ----------------------------------------------------
        # Distance to the initial T/I interface
        # ----------------------------------------------------
        y_interface = interface_y(
            z[:, 0],
            c,
        )

        dist_interface = (
            z[:, 1]
            - y_interface
        )

        # Strongest remodeling close to the interface
        interface_gate = np.exp(
            -0.5
            * (
                dist_interface
                / c.interface_bandwidth
            ) ** 2
        )

        # Local normal from Tumor toward Immune
        n_interface = interface_normal(
            z[:, 0],
            c,
        )

        # ----------------------------------------------------
        # Spatially heterogeneous invasion hot spots
        # ----------------------------------------------------
        hotspot1 = (
            c.tumor_hotspot1_amp
            * np.exp(
                -0.5
                * (
                    (
                        z[:, 0]
                        - c.tumor_hotspot1_x
                    )
                    / c.tumor_hotspot1_width
                ) ** 2
            )
        )

        hotspot2 = (
            c.tumor_hotspot2_amp
            * np.exp(
                -0.5
                * (
                    (
                        z[:, 0]
                        - c.tumor_hotspot2_x
                    )
                    / c.tumor_hotspot2_width
                ) ** 2
            )
        )

        spatial_invasion = (
            hotspot1
            + hotspot2
        )

        # Invasion becomes more visible at later times
        time_factor = (
            1.0
            + c.interface_invasion_time_gain
            * self.time
        )

        # More invasive Tumor phenotypes move faster
        v_interface = (
            c.tumor_interface_invasion
            * time_factor
            * interface_gate[:, None]
            * spatial_invasion[:, None]
            * (0.25 + V)[:, None]
            * n_interface
        )

        # ----------------------------------------------------
        # TWO-BRANCH Tumor remodeling
        # ----------------------------------------------------
        split_on = smooth_split_activation(
            self.time,
            c,
        )

        w_left, w_right = (
            branch_assignment_weights(
                z[:, 0],
                c,
            )
        )

        target_left = np.array(
            [
                c.tumor_branch1_x,
                c.tumor_branch1_y,
            ],
            dtype=float,
        )

        target_right = np.array(
            [
                c.tumor_branch2_x,
                c.tumor_branch2_y,
            ],
            dtype=float,
        )

        vec_left = (
            target_left[None, :]
            - z
        )

        vec_right = (
            target_right[None, :]
            - z
        )

        # Branch attraction is strongest near the evolving
        # Tumor/Immune interface, so the interior boundary
        # visibly separates into two protruding components.
        v_split_T = (
            c.tumor_split_strength
            * split_on
            * interface_gate[:, None]
            * (
                w_left[:, None]
                * vec_left

                + w_right[:, None]
                * vec_right
            )
        )

        # Create a visible low-density gap around the middle x.
        gap_gate = np.exp(
            -0.5
            * (
                (
                    z[:, 0]
                    - c.split_gap_x
                )
                / c.split_gap_width
            ) ** 2
        )

        gap_sign = np.where(
            z[:, 0]
            < c.split_gap_x,
            -1.0,
            1.0,
        )

        v_gap_T = np.column_stack(
            [
                c.tumor_gap_repulsion
                * split_on
                * gap_gate
                * gap_sign,

                np.zeros_like(
                    gap_gate
                ),
            ]
        )

        v_split_T = clipped_vector_field(
            (
                v_split_T
                + v_gap_T
            ),
            max_speed=c.split_max_speed,
            eps=c.eps,
        )

        # Final Tumor velocity
        v = (
            v_base
            + v_interface
            + v_split_T
        )

        # ----------------------------------------------------
        # Tumor per-capita growth rate
        # ----------------------------------------------------
        g = (
            c.lambda_T
            * (
                1.0
                - rhoT / c.K
            )
            - c.k * rhoI
        )

        g = np.clip(
            g,
            -c.growth_clip,
            c.growth_clip,
        )

        return dq, v, g

    # ========================================================
    # 5.6 Immune ground-truth dynamics
    # ========================================================

    def _immune_dynamics(
        self,
        q: np.ndarray,
        z: np.ndarray,
        rhoT: np.ndarray,
        rhoI: np.ndarray,
        gradT: np.ndarray,
    ):

        c = self.cfg

        P, V, R, A, C, E = [
            q[:, j]
            for j in range(6)
        ]

        dq = np.zeros_like(q)

        # Tumor-specific programs inactive in immune
        dq[:, 0] = -c.off_decay * P
        dq[:, 1] = -c.off_decay * V
        dq[:, 2] = -c.off_decay * R

        # ----------------------------------------------------
        # A: immune activation
        # ----------------------------------------------------
        dq[:, 3] = (
            c.alpha_A
            * safe_hill_fraction(
                rhoT, c.h_A
            )
            * (1.0 - A)

            - c.delta_A * A

            - c.eta_A * E * A
        )

        # ----------------------------------------------------
        # C: cytotoxicity
        # ----------------------------------------------------
        dq[:, 4] = (
            c.alpha_C
            * A
            * (1.0 - C)

            - c.delta_C * C

            - c.eta_C * E * C
        )

        # ----------------------------------------------------
        # E: exhaustion
        # ----------------------------------------------------
        dq[:, 5] = (
            c.alpha_E
            * safe_hill_fraction(
                rhoT, c.h_E
            )
            * (1.0 - E)

            + c.beta_E
            * C
            * (1.0 - E)

            - c.delta_E * E
        )

        # ----------------------------------------------------
        # Immune chemotaxis toward tumor-rich regions
        # ----------------------------------------------------
        gradT_norm = gradT / (
            np.linalg.norm(
                gradT,
                axis=1,
                keepdims=True,
            )
            + c.eps
        )

        # ----------------------------------------------------
        # Base immune chemotaxis
        # ----------------------------------------------------
        v_base = (
            c.immune_tumor_attraction
            * (
                A * (1.0 - E)
            )[:, None]
            * gradT_norm
        )

        # ----------------------------------------------------
        # Distance to the initial T/I interface
        # ----------------------------------------------------
        y_interface = interface_y(
            z[:, 0],
            c,
        )

        dist_interface = (
            z[:, 1]
            - y_interface
        )

        interface_gate = np.exp(
            -0.5
            * (
                dist_interface
                / c.interface_bandwidth
            ) ** 2
        )

        # Normal points from Tumor to Immune
        n_interface = interface_normal(
            z[:, 0],
            c,
        )

        # ----------------------------------------------------
        # Immune infiltration toward Tumor:
        # opposite to the Tumor->Immune normal
        # ----------------------------------------------------
        v_infiltration = (
            -c.immune_interface_infiltration
            * interface_gate[:, None]
            * (
                A * (1.0 - E)
            )[:, None]
            * n_interface
        )

        # ----------------------------------------------------
        # Local right-side immune exclusion / retreat
        # ----------------------------------------------------
        exclusion_gate = np.exp(
            -0.5
            * (
                (
                    z[:, 0]
                    - c.immune_exclusion_center_x
                )
                / c.immune_exclusion_width
            ) ** 2
        )

        exclusion_time = (
            self.time
            / max(
                c.t_end,
                c.eps,
            )
        )

        v_exclusion = (
            c.immune_exclusion_strength
            * exclusion_time
            * exclusion_gate[:, None]
            * n_interface
        )

        # ----------------------------------------------------
        # TWO-BRANCH Immune remodeling
        # ----------------------------------------------------
        split_on = smooth_split_activation(
            self.time,
            c,
        )

        w_left, w_right = (
            branch_assignment_weights(
                z[:, 0],
                c,
            )
        )

        target_left = np.array(
            [
                c.immune_branch1_x,
                c.immune_branch1_y,
            ],
            dtype=float,
        )

        target_right = np.array(
            [
                c.immune_branch2_x,
                c.immune_branch2_y,
            ],
            dtype=float,
        )

        vec_left = (
            target_left[None, :]
            - z
        )

        vec_right = (
            target_right[None, :]
            - z
        )

        # Immune splitting is somewhat broader than Tumor
        # splitting because Immune occupies the upper region.
        immune_interface_gate = np.exp(
            -0.5
            * (
                dist_interface
                / (
                    1.35
                    * c.interface_bandwidth
                )
            ) ** 2
        )

        v_split_I = (
            c.immune_split_strength
            * split_on
            * (
                0.35
                + 0.65
                * immune_interface_gate
            )[:, None]
            * (
                w_left[:, None]
                * vec_left

                + w_right[:, None]
                * vec_right
            )
        )

        gap_gate = np.exp(
            -0.5
            * (
                (
                    z[:, 0]
                    - c.split_gap_x
                )
                / c.split_gap_width
            ) ** 2
        )

        gap_sign = np.where(
            z[:, 0]
            < c.split_gap_x,
            -1.0,
            1.0,
        )

        v_gap_I = np.column_stack(
            [
                c.immune_gap_repulsion
                * split_on
                * gap_gate
                * gap_sign,

                np.zeros_like(
                    gap_gate
                ),
            ]
        )

        v_split_I = clipped_vector_field(
            (
                v_split_I
                + v_gap_I
            ),
            max_speed=c.split_max_speed,
            eps=c.eps,
        )

        # Final Immune velocity
        v = (
            v_base
            + v_infiltration
            + v_exclusion
            + v_split_I
        )

        # ----------------------------------------------------
        # Immune per-capita growth rate
        # ----------------------------------------------------
        g = (
            c.sigma_I

            + c.alpha_I
            * safe_hill_fraction(
                rhoT,
                c.h_I,
            )

            - c.m * rhoT

            - c.delta_I
        )

        g = np.clip(
            g,
            -c.growth_clip,
            c.growth_clip,
        )

        return dq, v, g

    # ========================================================
    # 5.7 Stochastic increments
    # ========================================================

    def _gene_noise(
        self,
        pop_name: str,
        n_cells: int,
    ) -> np.ndarray:

        c = self.cfg

        sig = np.full(
            6,
            c.sigma_gene_off,
            dtype=float,
        )

        if pop_name == "Tumor":
            sig[:3] = c.sigma_gene

        elif pop_name == "Immune":
            sig[3:] = c.sigma_gene

        else:
            raise ValueError(
                f"Unknown population: {pop_name}"
            )

        noise = self.rng.normal(
            size=(n_cells, 6)
        )

        return (
            noise
            * sig[None, :]
            * math.sqrt(c.dt)
        )

    # ========================================================
    # 5.8 Birth-death
    # ========================================================

    def _apply_birth_death(
        self,
        pop: Population,
        g: np.ndarray,
    ) -> Population:

        c = self.cfg

        if len(pop) == 0:
            return pop

        g_plus = np.maximum(
            g, 0.0
        )

        g_minus = np.maximum(
            -g, 0.0
        )

        # Exact event probabilities under piecewise-constant rates
        p_birth = (
            1.0
            - np.exp(
                -g_plus * c.dt
            )
        )

        p_death = (
            1.0
            - np.exp(
                -g_minus * c.dt
            )
        )

        # Death
        u_death = self.rng.random(
            len(pop)
        )

        die = (
            u_death
            < p_death
        )

        survive = ~die

        # Division only among surviving parents
        u_birth = self.rng.random(
            len(pop)
        )

        divide = (
            survive
            & (
                u_birth
                < p_birth
            )
        )

        ids = pop.ids[survive]
        parent_ids = pop.parent_ids[survive]
        q = pop.q[survive]
        z = pop.z[survive]

        idx_div = np.where(
            divide
        )[0]

        if len(idx_div) > 0:

            q_d = pop.q[idx_div].copy()
            z_d = pop.z[idx_div].copy()

            q_d += self.rng.normal(
                0.0,
                c.daughter_gene_sd,
                size=q_d.shape,
            )

            q_d = clip_gene_state(
                q_d
            )

            z_d += self.rng.normal(
                0.0,
                c.daughter_pos_sd,
                size=z_d.shape,
            )

            z_d = reflect_into_peanut(
                z_d,
                c,
            )

            ids_d = self._new_ids(
                len(idx_div)
            )

            parent_d = pop.ids[
                idx_div
            ].copy()

            ids = np.concatenate(
                [ids, ids_d]
            )

            parent_ids = np.concatenate(
                [
                    parent_ids,
                    parent_d,
                ]
            )

            q = np.vstack(
                [q, q_d]
            )

            z = np.vstack(
                [z, z_d]
            )

        if (
            len(ids)
            > c.max_cells_per_population
        ):
            raise RuntimeError(
                "Population exceeded "
                f"{c.max_cells_per_population}. "
                "Reduce growth parameters or "
                "increase max_cells_per_population."
            )

        return Population(
            ids=ids,
            parent_ids=parent_ids,
            q=q,
            z=z,
        )

    # ========================================================
    # 5.9 One simulation step
    # ========================================================

    def step(self):

        c = self.cfg

        fields = (
            self._build_normalized_fields()
        )

        # ----------------------------------------------------
        # Local fields at current cell positions
        # ----------------------------------------------------
        (
            rhoT_T,
            rhoI_T,
            gradT_T,
            gradI_T,
        ) = self._sample_density_and_gradients(
            self.tumor.z,
            fields,
        )

        (
            rhoT_I,
            rhoI_I,
            gradT_I,
            gradI_I,
        ) = self._sample_density_and_gradients(
            self.immune.z,
            fields,
        )

        # ----------------------------------------------------
        # Deterministic drifts
        # ----------------------------------------------------
        dqT, vT, gT = (
            self._tumor_dynamics(
                self.tumor.q,
                self.tumor.z,
                rhoT_T,
                rhoI_T,
                gradI_T,
            )
        )

        dqI, vI, gI = (
            self._immune_dynamics(
                self.immune.q,
                self.immune.z,
                rhoT_I,
                rhoI_I,
                gradT_I,
            )
        )

        # ----------------------------------------------------
        # Gene state:
        # Euler-Maruyama
        # ----------------------------------------------------
        self.tumor.q = clip_gene_state(
            self.tumor.q
            + dqT * c.dt
            + self._gene_noise(
                "Tumor",
                len(self.tumor),
            )
        )

        self.immune.q = clip_gene_state(
            self.immune.q
            + dqI * c.dt
            + self._gene_noise(
                "Immune",
                len(self.immune),
            )
        )

        # ----------------------------------------------------
        # Physical space:
        # Euler-Maruyama
        # ----------------------------------------------------
        self.tumor.z = (
            self.tumor.z
            + vT * c.dt

            + math.sqrt(
                2.0
                * c.D_tumor
                * c.dt
            )
            * self.rng.normal(
                size=self.tumor.z.shape
            )
        )

        self.immune.z = (
            self.immune.z
            + vI * c.dt

            + math.sqrt(
                2.0
                * c.D_immune
                * c.dt
            )
            * self.rng.normal(
                size=self.immune.z.shape
            )
        )

        # Fixed asymmetric tissue boundary
        self.tumor.z = (
            reflect_into_peanut(
                self.tumor.z,
                c,
            )
        )

        self.immune.z = (
            reflect_into_peanut(
                self.immune.z,
                c,
            )
        )

        # ----------------------------------------------------
        # Population birth/death
        #
        # Rates are evaluated at beginning of small dt.
        # ----------------------------------------------------
        self.tumor = (
            self._apply_birth_death(
                self.tumor,
                gT,
            )
        )

        self.immune = (
            self._apply_birth_death(
                self.immune,
                gI,
            )
        )

        self.time += c.dt

    # ========================================================
    # 5.10 Observation transform
    # ========================================================

    def _transform_for_time(
        self,
        t: float,
    ):
        c = self.cfg

        for tt, ang, trans in zip(
            c.train_times,
            c.train_rotation_deg,
            c.train_translation_xy,
        ):
            if (
                abs(t - tt)
                < 0.5 * c.dt
            ):
                return (
                    float(ang),
                    np.asarray(
                        trans,
                        dtype=float,
                    ),
                )

        if (
            abs(
                t
                - c.future_time
            )
            < 0.5 * c.dt
        ):
            return (
                float(
                    c.future_rotation_deg
                ),
                np.asarray(
                    c.future_translation_xy,
                    dtype=float,
                ),
            )

        return (
            0.0,
            np.zeros(
                2,
                dtype=float,
            ),
        )

    # ========================================================
    # 5.11 Snapshot
    # ========================================================

    def _snapshot_population(
        self,
        pop: Population,
        pop_name: str,
        t: float,
        fields,
        rotation_deg: float,
        translation_xy: np.ndarray,
    ) -> pd.DataFrame:

        if len(pop) == 0:
            return pd.DataFrame()

        (
            rhoT,
            rhoI,
            gradT,
            gradI,
        ) = self._sample_density_and_gradients(
            pop.z,
            fields,
        )

        if pop_name == "Tumor":

            dq, vel, growth = (
                self._tumor_dynamics(
                    pop.q,
                    pop.z,
                    rhoT,
                    rhoI,
                    gradI,
                )
            )

        elif pop_name == "Immune":

            dq, vel, growth = (
                self._immune_dynamics(
                    pop.q,
                    pop.z,
                    rhoT,
                    rhoI,
                    gradT,
                )
            )

        else:
            raise ValueError(
                pop_name
            )

        # Artificial observation-space transform
        Rmat = rotation_matrix(
            rotation_deg
        )

        z_raw = (
            pop.z @ Rmat.T
            + translation_xy[None, :]
        )

        df = pd.DataFrame(
            {
                "cell_id": pop.ids,
                "parent_id": pop.parent_ids,
                "cell_type": pop_name,
                "time": t,

                # Ground-truth aligned coordinates
                "x_true": pop.z[:, 0],
                "y_true": pop.z[:, 1],

                # Artificially misaligned observed coordinates
                "x_raw": z_raw[:, 0],
                "y_raw": z_raw[:, 1],

                "rotation_deg": rotation_deg,
                "translation_x": translation_xy[0],
                "translation_y": translation_xy[1],

                # Hidden local ground truth
                "rho_T_true": rhoT,
                "rho_I_true": rhoI,

                # Hidden physical-space velocity
                "vx_true": vel[:, 0],
                "vy_true": vel[:, 1],

                # Hidden per-capita reaction/growth
                "g_true": growth,
            }
        )

        # Gene programs and deterministic gene velocities
        for j, name in enumerate(
            PROGRAM_NAMES
        ):
            df[name] = pop.q[:, j]
            df[
                f"d{name}_dt_true"
            ] = dq[:, j]

        # Generic PC aliases used as model input
        for j in range(6):
            df[
                f"PC{j+1}"
            ] = pop.q[:, j]

        return df

    def make_snapshot(
        self,
        t: float,
    ) -> pd.DataFrame:

        fields = (
            self._build_normalized_fields()
        )

        (
            ang,
            trans,
        ) = self._transform_for_time(
            t
        )

        dfT = self._snapshot_population(
            self.tumor,
            "Tumor",
            t,
            fields,
            ang,
            trans,
        )

        dfI = self._snapshot_population(
            self.immune,
            "Immune",
            t,
            fields,
            ang,
            trans,
        )

        return pd.concat(
            [dfT, dfI],
            ignore_index=True,
        )

    # ========================================================
    # 5.12 Macro population
    # ========================================================

    def record_macro(
        self,
        t: float,
    ):
        self.macro_records.append(
            {
                "time": t,
                "N_T": len(
                    self.tumor
                ),
                "N_I": len(
                    self.immune
                ),
                "rel_T": (
                    len(self.tumor)
                    / self.cfg.n_tumor0
                ),
                "rel_I": (
                    len(self.immune)
                    / self.cfg.n_immune0
                ),
            }
        )


# ============================================================
# 6. Model input export
# ============================================================

def save_model_input(
    snapshot: pd.DataFrame,
    out_csv: Path,
):
    """
    Training data exposed to the model.

    IMPORTANT:
    - use x_raw/y_raw, not x_true/y_true;
    - hidden true velocity/density/growth are NOT included.
    """
    keep = [
        "cell_type",
        "x_raw",
        "y_raw",
        "PC1",
        "PC2",
        "PC3",
        "PC4",
        "PC5",
        "PC6",
    ]

    df = snapshot[
        keep
    ].copy()

    df = df.rename(
        columns={
            "x_raw": "x",
            "y_raw": "y",
        }
    )

    df.to_csv(
        out_csv,
        index=False,
    )


# ============================================================
# 7. Plotting
# ============================================================

def plot_initial_domain(
    snapshot0: pd.DataFrame,
    cfg: Config,
    out_png: Path,
):
    bx, by = peanut_boundary_xy(
        cfg
    )

    fig, ax = plt.subplots(
        figsize=(6.0, 5.4)
    )

    for cell_type in [
        "Tumor",
        "Immune",
    ]:
        sub = snapshot0[
            snapshot0[
                "cell_type"
            ]
            == cell_type
        ]

        ax.scatter(
            sub["x_true"],
            sub["y_true"],
            s=5,
            alpha=0.65,
            label=cell_type,
        )


    # Diagnostic guide for the initial T/I interface.
    # It is NOT part of the exported model input.
    xx = np.linspace(
        0.0,
        cfg.tissue_xmax,
        500,
    )
    yy = interface_y(
        xx,
        cfg,
    )

    inside_line = points_inside_domain(
        np.column_stack([xx, yy]),
        cfg,
    )

    ax.plot(
        xx[inside_line],
        yy[inside_line],
        linestyle="--",
        linewidth=1.0,
        alpha=0.55,
        label="Initial T/I interface",
    )

    ax.set_aspect(
        "equal"
    )

    ax.set_title(
        "Initial first-quadrant Tumor-Immune tissue"
    )

    ax.set_xlabel(
        "x"
    )
    ax.set_ylabel(
        "y"
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        out_png,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_snapshots(
    snapshots: Dict[
        float,
        pd.DataFrame,
    ],
    cfg: Config,
    out_png: Path,
    coord_mode: str = "true",
):
    times = sorted(
        snapshots.keys()
    )

    n = len(times)

    fig, axes = plt.subplots(
        1,
        n,
        figsize=(3.0 * n, 3.1),
        squeeze=False,
    )

    axes = axes[0]

    if coord_mode == "true":
        xcol = "x_true"
        ycol = "y_true"

    elif coord_mode == "raw":
        xcol = "x_raw"
        ycol = "y_raw"

    else:
        raise ValueError(
            coord_mode
        )

    # Common plotting limits.
    # True coordinates live in the first quadrant; raw observed
    # coordinates may rotate outside it, so use a symmetric
    # display box large enough for all rotations.
    x_probe = np.linspace(
        0.0,
        cfg.tissue_xmax,
        1000,
    )

    max_extent = max(
        float(cfg.tissue_xmax),
        float(
            np.max(
                tissue_top(
                    x_probe,
                    cfg,
                )
            )
        ),
    )

    lim = 1.45 * max_extent

    bx, by = tissue_boundary_xy(
        cfg
    )

    for ax, t in zip(
        axes,
        times,
    ):
        df = snapshots[t]

        if coord_mode == "true":
            pass

        else:
            ang = float(
                df[
                    "rotation_deg"
                ].iloc[0]
            )

            tx = float(
                df[
                    "translation_x"
                ].iloc[0]
            )

            ty = float(
                df[
                    "translation_y"
                ].iloc[0]
            )

            B = np.column_stack(
                [bx, by]
            )

            Br = (
                B
                @ rotation_matrix(
                    ang
                ).T
            )

            Br[:, 0] += tx
            Br[:, 1] += ty

        for cell_type in [
            "Tumor",
            "Immune",
        ]:
            sub = df[
                df[
                    "cell_type"
                ]
                == cell_type
            ]

            ax.scatter(
                sub[xcol],
                sub[ycol],
                s=3,
                alpha=0.62,
                label=cell_type,
            )

        if coord_mode == "raw":
            angle = float(
                df[
                    "rotation_deg"
                ].iloc[0]
            )
            title = (
                f"t={t:g}\n"
                f"rotation={angle:g}°"
            )

        else:
            title = (
                f"t={t:g}"
            )

        ax.set_title(
            title
        )

        ax.set_aspect(
            "equal"
        )

        if coord_mode == "true":
            ax.set_xlim(
                -0.08 * cfg.tissue_xmax,
                1.08 * cfg.tissue_xmax,
            )

            y_probe = tissue_top(
                np.linspace(
                    0.0,
                    cfg.tissue_xmax,
                    1000,
                ),
                cfg,
            )

            ax.set_ylim(
                -0.08 * float(np.max(y_probe)),
                1.08 * float(np.max(y_probe)),
            )

        else:
            ax.set_xlim(
                -lim,
                lim,
            )

            ax.set_ylim(
                -lim,
                lim,
            )

        ax.set_xticks([])
        ax.set_yticks([])

    handles, labels = (
        axes[0].get_legend_handles_labels()
    )

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=2,
        frameon=False,
    )

    fig.tight_layout(
        rect=[0, 0, 1, 0.91]
    )

    fig.savefig(
        out_png,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


def plot_macro(
    macro_df: pd.DataFrame,
    out_png: Path,
):
    fig, ax = plt.subplots(
        figsize=(6.0, 4.0)
    )

    ax.plot(
        macro_df["time"],
        macro_df["rel_T"],
        label="Tumor",
    )

    ax.plot(
        macro_df["time"],
        macro_df["rel_I"],
        label="Immune",
    )

    ax.set_xlabel(
        "Time"
    )

    ax.set_ylabel(
        "Relative population mass"
    )

    ax.legend(
        frameon=False
    )

    fig.tight_layout()

    fig.savefig(
        out_png,
        dpi=220,
        bbox_inches="tight",
    )

    plt.close(fig)


# ============================================================
# 8. Main run
# ============================================================

def main():

    cfg = Config()

    out = Path(
        cfg.output_dir
    )

    # Always remove previous output for this VERSION so that no stale
    # figures can be displayed accidentally.
    if cfg.clear_output_dir and out.exists():
        import shutil
        shutil.rmtree(out)

    gt_dir = (
        out
        / "ground_truth_snapshots"
    )

    input_dir = (
        out
        / "model_input"
    )

    plot_dir = (
        out
        / "plots"
    )

    gt_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    input_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    plot_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Unique version marker: if this file exists, this exact V2 script ran.
    (out / "VERSION.txt").write_text(
        SCRIPT_VERSION + "\n",
        encoding="utf-8",
    )

    # --------------------------------------------------------
    # Save full configuration
    # --------------------------------------------------------
    with open(
        out / "config.json",
        "w",
        encoding="utf-8",
    ) as f:

        json.dump(
            asdict(cfg),
            f,
            indent=2,
            ensure_ascii=False,
        )

    # --------------------------------------------------------
    # Build simulator
    # --------------------------------------------------------
    sim = TumorImmuneBeanSimulator(
        cfg
    )

    print(
        "=" * 64
    )
    print(
        "Tumor-immune first-quadrant synthetic simulation"
    )
    print(
        "=" * 64
    )

    print(
        "Fixed domain:"
        " first-quadrant tissue with curved Tumor-Immune interface"
    )

    print(
        f"dt={cfg.dt}, "
        f"t_end={cfg.t_end}"
    )

    print(
        "Initial tumor cells =",
        len(sim.tumor),
    )

    print(
        "Initial immune cells =",
        len(sim.immune),
    )

    print(
        "rhoT_ref =",
        sim.rhoT_ref,
    )

    print(
        "rhoI_ref =",
        sim.rhoI_ref,
    )

    # --------------------------------------------------------
    # Requested snapshots
    # --------------------------------------------------------
    save_times = sorted(
        set(
            cfg.train_times
            + (
                cfg.future_time,
            )
        )
    )

    snapshots: Dict[
        float,
        pd.DataFrame,
    ] = {}

    # t=0 macro
    sim.record_macro(
        sim.time
    )

    # t=0 snapshot
    if any(
        abs(
            sim.time - tt
        )
        < 0.5 * cfg.dt
        for tt in save_times
    ):
        snap = sim.make_snapshot(
            sim.time
        )

        snapshots[
            round(
                sim.time,
                10,
            )
        ] = snap

    # --------------------------------------------------------
    # Time integration
    # --------------------------------------------------------
    n_steps = int(
        round(
            (
                cfg.t_end
                - cfg.t0
            )
            / cfg.dt
        )
    )

    for step_idx in range(
        1,
        n_steps + 1,
    ):

        sim.step()

        t = round(
            sim.time,
            10,
        )

        # Continuous macro trajectory
        sim.record_macro(
            t
        )

        # Sparse snapshots
        for tt in save_times:

            key = round(
                tt,
                10,
            )

            if (
                abs(
                    t - tt
                )
                < 0.5 * cfg.dt

                and key
                not in snapshots
            ):

                snap = sim.make_snapshot(
                    tt
                )

                snapshots[
                    key
                ] = snap

                nT = int(
                    (
                        snap[
                            "cell_type"
                        ]
                        == "Tumor"
                    ).sum()
                )

                nI = int(
                    (
                        snap[
                            "cell_type"
                        ]
                        == "Immune"
                    ).sum()
                )

                print(
                    f"Saved t={tt:g}: "
                    f"T={nT}, I={nI}"
                )

    # --------------------------------------------------------
    # Export full ground truth and model input
    # --------------------------------------------------------
    train_counter = 0

    manifest = []

    for tt in sorted(
        snapshots
    ):

        df = snapshots[tt]

        gt_path = (
            gt_dir
            / (
                "snapshot_t"
                + fmt_time(tt)
                + ".csv"
            )
        )

        df.to_csv(
            gt_path,
            index=False,
        )

        is_train = any(
            abs(
                tt - tr
            )
            < 1e-9
            for tr in cfg.train_times
        )

        model_path = None

        if is_train:

            model_path = (
                input_dir
                / f"cells_t{train_counter}.csv"
            )

            save_model_input(
                df,
                model_path,
            )

            train_counter += 1

        ang, trans = (
            sim._transform_for_time(
                tt
            )
        )

        manifest.append(
            {
                "time": tt,
                "is_training_snapshot": is_train,
                "rotation_deg": ang,
                "translation_x": float(
                    trans[0]
                ),
                "translation_y": float(
                    trans[1]
                ),
                "ground_truth_file": str(
                    gt_path
                ),
                "model_input_file": (
                    str(
                        model_path
                    )
                    if model_path
                    is not None
                    else None
                ),
            }
        )

    # --------------------------------------------------------
    # Macro trajectories
    # --------------------------------------------------------
    macro_df = pd.DataFrame(
        sim.macro_records
    )

    macro_df.to_csv(
        out
        / "macro_ground_truth.csv",
        index=False,
    )

    sparse_macro_rows = []

    for tt in sorted(
        snapshots
    ):

        df = snapshots[tt]

        nT = int(
            (
                df["cell_type"]
                == "Tumor"
            ).sum()
        )

        nI = int(
            (
                df["cell_type"]
                == "Immune"
            ).sum()
        )

        sparse_macro_rows.append(
            {
                "time": tt,
                "N_T": nT,
                "N_I": nI,
                "rel_T": (
                    nT
                    / cfg.n_tumor0
                ),
                "rel_I": (
                    nI
                    / cfg.n_immune0
                ),
            }
        )

    pd.DataFrame(
        sparse_macro_rows
    ).to_csv(
        out
        / "macro_sparse_snapshots.csv",
        index=False,
    )

    pd.DataFrame(
        manifest
    ).to_csv(
        out
        / "snapshot_manifest.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Diagnostic figures
    # --------------------------------------------------------
    t0_key = round(
        cfg.t0,
        10,
    )

    plot_initial_domain(
        snapshots[t0_key],
        cfg,
        plot_dir
        / "initial_first_quadrant_domain_v7.png",
    )

    plot_snapshots(
        snapshots,
        cfg,
        plot_dir
        / "spatial_true_first_quadrant_v7.png",
        coord_mode="true",
    )

    plot_snapshots(
        snapshots,
        cfg,
        plot_dir
        / "spatial_observed_first_quadrant_v7.png",
        coord_mode="raw",
    )

    plot_macro(
        macro_df,
        plot_dir
        / "macro_population_dynamics_v7.png",
    )

    # --------------------------------------------------------
    # Summary
    # --------------------------------------------------------
    print(
        "=" * 64
    )

    print(
        "Finished."
    )

    print(
        "Output directory:",
        out.resolve(),
    )

    print(
        "Model input columns:"
    )

    print(
        "cell_type, x, y, "
        "PC1, PC2, PC3, "
        "PC4, PC5, PC6"
    )

    print(
        "Training snapshots:"
    )

    for tr in cfg.train_times:
        print(
            "  ",
            tr,
        )

    print(
        "Future hold-out:",
        cfg.future_time,
    )

    print(
        "=" * 64
    )


if __name__ == "__main__":
    main()

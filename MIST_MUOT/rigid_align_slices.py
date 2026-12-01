#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
rigid_align_slices.py
=====================

Geometry-first rigid pre-alignment for time-series spatial transcriptomics
before MuST-OT / MuST-UOT training.

Why this version
----------------
The previous implementation relied mainly on cell-level ICP correspondences
using spatial coordinates + gene-state features.  For a true time-series
dataset, however, gene states, tumor morphology, immune morphology and cell
numbers all change with time.  ICP may therefore interpret real biological
changes as registration errors.

This version uses a GEOMETRY-FIRST strategy by default:

    observed tissue outer geometry
        -> robust center
        -> robust principal axis (PCA)
        -> narrow angle refinement using only outer-shape points
        -> apply one rigid rotation to ALL cells

Important design choices
------------------------
1. Alignment is estimated from spatial geometry only by default.
2. PC/gene-state values are NOT used by the default method.
3. Each moving slice is aligned directly to t0, even if the caller passes
   mode="sequential". This avoids cumulative angle error.
4. Translation estimation is OFF by default because, in the current
   synthetic benchmark, artificial misalignment is rotation-only.
   This also preserves true biological centroid motion.
5. No scaling or non-rigid deformation is ever applied.
6. The output training files keep exactly the same schema:
       cell_type, x, y, PC1, ...
   but x/y are replaced by aligned coordinates.

The public API remains compatible with the current training notebook:

    from DeepRUOT_ST.rigid_align_slices import AlignConfig, run_alignment

    align_cfg = AlignConfig(
        mode="sequential",
        max_points_per_type=900,
        coarse_step_deg=2.0,
        max_icp_iter=60,
        trim_fraction=0.85,
        spatial_weight=1.0,
        gene_weight=0.30,
        use_labels=True,
        save_plot=True,
    )

    run_alignment(input_dir=..., output_dir=..., cfg=align_cfg)

The extra legacy arguments above are accepted for compatibility, but the
default alignment_method="shape" does not use gene_weight or ICP.

Dependencies
------------
numpy, pandas, scipy, matplotlib
"""

from __future__ import annotations

import argparse
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree


# ============================================================
# 0. Configuration
# ============================================================

@dataclass
class AlignConfig:
    # Input schema
    x_col: str = "x"
    y_col: str = "y"
    label_col: str = "cell_type"
    gene_prefix: str = "PC"

    # Backward-compatible field from the old implementation.
    # For alignment_method="shape", all slices are intentionally aligned
    # directly to t0 regardless of this setting.
    mode: str = "sequential"

    # --------------------------------------------------------
    # New default method
    # --------------------------------------------------------
    alignment_method: str = "shape"   # "shape" or "icp"
    geometry_label: Optional[str] = None
    outer_fraction: float = 0.45
    center_method: str = "median"     # "median" or "mean"
    angle_refine_half_width_deg: float = 6.0
    angle_refine_step_deg: float = 0.25
    shape_trim_fraction: float = 0.80
    estimate_translation: bool = False

    # If translation is estimated, use robust centers.
    translation_center_method: str = "median"

    # --------------------------------------------------------
    # Legacy ICP configuration kept for optional fallback
    # --------------------------------------------------------
    max_points_per_type: int = 900
    random_seed: int = 20260818
    coarse_step_deg: float = 2.0
    max_icp_iter: int = 60
    trim_fraction: float = 0.85
    tol_angle_deg: float = 1e-4
    tol_translation: float = 1e-5
    spatial_weight: float = 1.0
    gene_weight: float = 0.30
    use_labels: bool = True

    save_plot: bool = True


# ============================================================
# 1. General utilities
# ============================================================

def natural_time_key(path: Path):
    m = re.search(r"t(\d+)", path.stem)
    if m:
        return (0, int(m.group(1)), path.name)
    return (1, 0, path.name)


def discover_csvs(input_dir: Path) -> List[Path]:
    files = sorted(input_dir.glob("cells_t*.csv"), key=natural_time_key)
    if not files:
        raise FileNotFoundError(
            f"No files matching cells_t*.csv were found in:\n{input_dir}"
        )
    return files


def rotation_matrix_deg(angle_deg: float) -> np.ndarray:
    a = np.deg2rad(angle_deg)
    return np.array(
        [
            [np.cos(a), -np.sin(a)],
            [np.sin(a),  np.cos(a)],
        ],
        dtype=float,
    )


def apply_transform(
    xy: np.ndarray,
    R: np.ndarray,
    t: np.ndarray,
) -> np.ndarray:
    """
    Row-vector convention:
        y = x @ R.T + t
    """
    return xy @ R.T + t[None, :]


def angle_from_R_deg(R: np.ndarray) -> float:
    return float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0])))


def wrap_axis_angle_deg(angle: float) -> float:
    """
    Principal-axis orientation is defined modulo 180 degrees.
    Map to [-90, 90).
    """
    return float((angle + 90.0) % 180.0 - 90.0)


def robust_center(xy: np.ndarray, method: str = "median") -> np.ndarray:
    if method == "median":
        return np.median(xy, axis=0)
    if method == "mean":
        return np.mean(xy, axis=0)
    raise ValueError("center_method must be 'median' or 'mean'.")


def robust_rms_radius(xy_centered: np.ndarray) -> float:
    r2 = np.sum(xy_centered**2, axis=1)
    val = float(np.sqrt(np.median(r2)))
    return max(val, 1e-8)


# ============================================================
# 2. Geometry extraction
# ============================================================

def geometry_points(
    df: pd.DataFrame,
    cfg: AlignConfig,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return:
        outer_xy : outer-shape points
        center   : robust center estimated from the geometry source

    The selection uses only observed x/y.
    """
    for c in [cfg.x_col, cfg.y_col]:
        if c not in df.columns:
            raise KeyError(f"Required coordinate column '{c}' is missing.")

    source = df

    if (
        cfg.geometry_label is not None
        and cfg.label_col in df.columns
    ):
        wanted = str(cfg.geometry_label).strip().lower()
        lab = df[cfg.label_col].astype(str).str.strip().str.lower()
        mask = lab.eq(wanted)

        if mask.sum() >= 20:
            source = df.loc[mask]

    xy = source[[cfg.x_col, cfg.y_col]].to_numpy(dtype=float)

    if len(xy) < 20:
        raise ValueError("Too few geometry points for rigid alignment.")

    c = robust_center(xy, cfg.center_method)

    rr = np.linalg.norm(xy - c[None, :], axis=1)

    frac = float(np.clip(cfg.outer_fraction, 0.10, 1.0))
    threshold = float(np.quantile(rr, 1.0 - frac))
    keep = rr >= threshold

    outer = xy[keep]

    if len(outer) < 10:
        outer = xy

    return outer, c


def principal_axis_angle_deg(
    xy: np.ndarray,
    center: np.ndarray,
) -> float:
    """
    Robust principal-axis angle of a point cloud.
    The returned angle is modulo 180 degrees, in [-90,90).
    """
    X = xy - center[None, :]

    # Normalize each point's radius mildly so a few distant outliers
    # cannot completely dominate the covariance.
    r = np.linalg.norm(X, axis=1)
    scale = np.median(r) + 1e-8
    w = 1.0 / (1.0 + (r / (2.5 * scale)) ** 2)
    w = w / (w.sum() + 1e-12)

    C = (X * w[:, None]).T @ X

    eigvals, eigvecs = np.linalg.eigh(C)
    axis = eigvecs[:, np.argmax(eigvals)]

    angle = np.rad2deg(np.arctan2(axis[1], axis[0]))
    return wrap_axis_angle_deg(angle)


# ============================================================
# 3. Shape-only angle refinement
# ============================================================

def _normalized_shape(
    xy: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    X = xy - center[None, :]
    s = robust_rms_radius(X)
    return X / s


def trimmed_symmetric_chamfer(
    A: np.ndarray,
    B: np.ndarray,
    trim_fraction: float,
) -> float:
    """
    Robust symmetric Chamfer distance between two normalized point clouds.
    """
    if len(A) < 2 or len(B) < 2:
        return np.inf

    tree_A = cKDTree(A)
    d_BA, _ = tree_A.query(B, k=1)

    tree_B = cKDTree(B)
    d_AB, _ = tree_B.query(A, k=1)

    frac = float(np.clip(trim_fraction, 0.20, 1.0))

    q1 = float(np.quantile(d_BA, frac))
    q2 = float(np.quantile(d_AB, frac))

    d_BA = d_BA[d_BA <= q1]
    d_AB = d_AB[d_AB <= q2]

    if len(d_BA) == 0 or len(d_AB) == 0:
        return np.inf

    return float(
        0.5
        * (
            np.mean(d_BA**2)
            + np.mean(d_AB**2)
        )
    )


def estimate_shape_rotation(
    ref_df: pd.DataFrame,
    mov_df: pd.DataFrame,
    cfg: AlignConfig,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Estimate a rigid transform using outer tissue geometry only.

    Rotation:
        PCA long-axis initialization
        + narrow robust shape-distance refinement

    Translation:
        OFF by default.
        If enabled, robust centers are aligned after rotation.
    """
    ref_outer, ref_center = geometry_points(ref_df, cfg)
    mov_outer, mov_center = geometry_points(mov_df, cfg)

    ref_angle = principal_axis_angle_deg(ref_outer, ref_center)
    mov_angle = principal_axis_angle_deg(mov_outer, mov_center)

    # Axis orientation is modulo 180 degrees.
    pca_delta = wrap_axis_angle_deg(ref_angle - mov_angle)

    # Center and normalize shape for angle scoring.
    A = _normalized_shape(ref_outer, ref_center)
    B0 = _normalized_shape(mov_outer, mov_center)

    half = float(max(cfg.angle_refine_half_width_deg, 0.0))
    step = float(max(cfg.angle_refine_step_deg, 1e-3))

    candidate_angles = np.arange(
        pca_delta - half,
        pca_delta + half + 0.5 * step,
        step,
    )

    best_angle = pca_delta
    best_score = np.inf

    for angle in candidate_angles:
        R = rotation_matrix_deg(angle)
        Brot = B0 @ R.T

        score = trimmed_symmetric_chamfer(
            A,
            Brot,
            cfg.shape_trim_fraction,
        )

        if score < best_score:
            best_score = score
            best_angle = float(angle)

    R = rotation_matrix_deg(best_angle)

    if cfg.estimate_translation:
        ref_c = robust_center(
            ref_df[[cfg.x_col, cfg.y_col]].to_numpy(float),
            cfg.translation_center_method,
        )
        mov_c = robust_center(
            mov_df[[cfg.x_col, cfg.y_col]].to_numpy(float),
            cfg.translation_center_method,
        )

        t = ref_c - mov_c @ R.T
    else:
        t = np.zeros(2, dtype=float)

    info = {
        "method": "shape",
        "reference_axis_deg": float(ref_angle),
        "moving_axis_deg": float(mov_angle),
        "pca_rotation_deg": float(pca_delta),
        "estimated_rotation_deg": float(best_angle),
        "translation_x": float(t[0]),
        "translation_y": float(t[1]),
        "shape_score": float(best_score),
        # Keep old column name for notebook compatibility.
        "pair_rmse": float(np.sqrt(max(best_score, 0.0))),
        "n_ref_fit": int(len(ref_outer)),
        "n_mov_fit": int(len(mov_outer)),
        "n_gene_features": 0,
        "icp_iterations": 0,
        "n_correspondence_pairs": 0,
    }

    return R, t, info


# ============================================================
# 4. Optional legacy ICP method
# ============================================================

def infer_gene_columns(df: pd.DataFrame, prefix: str = "PC") -> List[str]:
    cols = []
    for c in df.columns:
        if c.startswith(prefix):
            suffix = c[len(prefix):]
            if suffix.isdigit():
                cols.append((int(suffix), c))
    cols.sort()
    return [c for _, c in cols]


def estimate_rigid_kabsch(
    src: np.ndarray,
    dst: np.ndarray,
    weights: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if len(src) != len(dst):
        raise ValueError("src and dst must have the same number of rows.")
    if len(src) < 2:
        raise ValueError("At least two correspondence pairs are required.")

    if weights is None:
        w = np.ones(len(src), dtype=float)
    else:
        w = np.asarray(weights, dtype=float).copy()

    w = np.maximum(w, 0.0)
    w /= (w.sum() + 1e-12)

    mu_src = np.sum(src * w[:, None], axis=0)
    mu_dst = np.sum(dst * w[:, None], axis=0)

    X = src - mu_src
    Y = dst - mu_dst

    H = (X * w[:, None]).T @ Y
    U, _, Vt = np.linalg.svd(H)

    R = Vt.T @ U.T

    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T

    t = mu_dst - mu_src @ R.T
    return R, t


def _sample_rows(
    df: pd.DataFrame,
    cfg: AlignConfig,
    rng: np.random.Generator,
) -> pd.DataFrame:
    if (
        cfg.use_labels
        and cfg.label_col in df.columns
    ):
        pieces = []
        for _, g in df.groupby(cfg.label_col, sort=True):
            if len(g) > cfg.max_points_per_type:
                idx = rng.choice(
                    g.index.to_numpy(),
                    size=cfg.max_points_per_type,
                    replace=False,
                )
                pieces.append(df.loc[idx])
            else:
                pieces.append(g)

        return pd.concat(pieces, axis=0).reset_index(drop=True)

    if len(df) > cfg.max_points_per_type:
        idx = rng.choice(
            df.index.to_numpy(),
            size=cfg.max_points_per_type,
            replace=False,
        )
        return df.loc[idx].reset_index(drop=True)

    return df.reset_index(drop=True)


def _joint_features(
    df: pd.DataFrame,
    xy_aligned: np.ndarray,
    gene_cols: List[str],
    cfg: AlignConfig,
    gene_mu: Optional[np.ndarray],
    gene_sd: Optional[np.ndarray],
    spatial_scale: float,
) -> np.ndarray:
    blocks = []

    if cfg.spatial_weight > 0:
        blocks.append(
            math.sqrt(cfg.spatial_weight)
            * xy_aligned
            / spatial_scale
        )

    if (
        cfg.gene_weight > 0
        and gene_cols
    ):
        G = df[gene_cols].to_numpy(float)

        if gene_mu is not None and gene_sd is not None:
            G = (G - gene_mu) / gene_sd

        blocks.append(
            math.sqrt(cfg.gene_weight) * G
        )

    return np.hstack(blocks)


def estimate_icp_rotation(
    ref_df: pd.DataFrame,
    mov_df: pd.DataFrame,
    cfg: AlignConfig,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """
    Legacy robust ICP fallback.
    """
    ref_s = _sample_rows(ref_df, cfg, rng)
    mov_s = _sample_rows(mov_df, cfg, rng)

    ref_xy = ref_s[[cfg.x_col, cfg.y_col]].to_numpy(float)
    mov_xy = mov_s[[cfg.x_col, cfg.y_col]].to_numpy(float)

    # Initialize from shape PCA even for ICP.
    R, t, shape_info = estimate_shape_rotation(ref_s, mov_s, cfg)

    gene_cols = [
        c
        for c in infer_gene_columns(ref_s, cfg.gene_prefix)
        if c in mov_s.columns
    ]

    if gene_cols:
        G = np.vstack(
            [
                ref_s[gene_cols].to_numpy(float),
                mov_s[gene_cols].to_numpy(float),
            ]
        )
        gene_mu = np.mean(G, axis=0)
        gene_sd = np.std(G, axis=0)
        gene_sd[gene_sd < 1e-8] = 1.0
    else:
        gene_mu = None
        gene_sd = None

    spatial_scale = robust_rms_radius(
        ref_xy - robust_center(ref_xy, "median")[None, :]
    )

    prev_angle = angle_from_R_deg(R)
    prev_t = t.copy()

    last_rmse = np.nan
    last_pairs = 0

    for it in range(cfg.max_icp_iter):
        mov_aligned = apply_transform(mov_xy, R, t)

        src_pairs = []
        dst_pairs = []
        pair_dists = []

        if (
            cfg.use_labels
            and cfg.label_col in ref_s.columns
            and cfg.label_col in mov_s.columns
        ):
            common_types = sorted(
                set(ref_s[cfg.label_col].astype(str))
                .intersection(
                    set(mov_s[cfg.label_col].astype(str))
                )
            )
        else:
            common_types = [None]

        for typ in common_types:
            if typ is None:
                rmask = np.ones(len(ref_s), dtype=bool)
                mmask = np.ones(len(mov_s), dtype=bool)
            else:
                rmask = ref_s[cfg.label_col].astype(str).to_numpy() == typ
                mmask = mov_s[cfg.label_col].astype(str).to_numpy() == typ

            if rmask.sum() < 2 or mmask.sum() < 2:
                continue

            ref_sub = ref_s.loc[rmask].reset_index(drop=True)
            mov_sub = mov_s.loc[mmask].reset_index(drop=True)

            ref_xy_sub = ref_xy[rmask]
            mov_xy_raw_sub = mov_xy[mmask]
            mov_xy_align_sub = mov_aligned[mmask]

            ref_feat = _joint_features(
                ref_sub,
                ref_xy_sub,
                gene_cols,
                cfg,
                gene_mu,
                gene_sd,
                spatial_scale,
            )
            mov_feat = _joint_features(
                mov_sub,
                mov_xy_align_sub,
                gene_cols,
                cfg,
                gene_mu,
                gene_sd,
                spatial_scale,
            )

            tree_ref = cKDTree(ref_feat)
            d, j = tree_ref.query(mov_feat, k=1)

            cutoff = float(
                np.quantile(
                    d,
                    np.clip(cfg.trim_fraction, 0.2, 1.0),
                )
            )
            keep = d <= cutoff

            src_pairs.append(mov_xy_raw_sub[keep])
            dst_pairs.append(ref_xy_sub[j[keep]])
            pair_dists.append(d[keep])

        if not src_pairs:
            break

        src = np.vstack(src_pairs)
        dst = np.vstack(dst_pairs)
        dist = np.concatenate(pair_dists)

        sigma = np.median(dist) + 1e-8
        w = np.exp(-0.5 * (dist / sigma) ** 2)

        R_new, t_new = estimate_rigid_kabsch(src, dst, w)

        aligned_src = apply_transform(src, R_new, t_new)
        last_rmse = float(
            np.sqrt(
                np.mean(
                    np.sum(
                        (aligned_src - dst) ** 2,
                        axis=1,
                    )
                )
            )
        )
        last_pairs = len(src)

        a_new = angle_from_R_deg(R_new)
        da = abs(
            ((a_new - prev_angle + 180.0) % 360.0) - 180.0
        )
        dt = float(np.linalg.norm(t_new - prev_t))

        R = R_new
        t = t_new
        prev_angle = a_new
        prev_t = t.copy()

        if da < cfg.tol_angle_deg and dt < cfg.tol_translation:
            break

    info = {
        "method": "icp",
        "reference_axis_deg": shape_info["reference_axis_deg"],
        "moving_axis_deg": shape_info["moving_axis_deg"],
        "pca_rotation_deg": shape_info["pca_rotation_deg"],
        "estimated_rotation_deg": angle_from_R_deg(R),
        "translation_x": float(t[0]),
        "translation_y": float(t[1]),
        "shape_score": shape_info["shape_score"],
        "pair_rmse": last_rmse,
        "n_ref_fit": len(ref_s),
        "n_mov_fit": len(mov_s),
        "n_gene_features": len(gene_cols),
        "icp_iterations": it + 1 if "it" in locals() else 0,
        "n_correspondence_pairs": last_pairs,
    }

    return R, t, info


# ============================================================
# 5. Output utilities
# ============================================================

def transform_full_dataframe(
    df: pd.DataFrame,
    R: np.ndarray,
    t: np.ndarray,
    cfg: AlignConfig,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    raw_xy = df[[cfg.x_col, cfg.y_col]].to_numpy(dtype=float)
    aligned_xy = apply_transform(raw_xy, R, t)

    # Training copy: same schema, x/y overwritten by aligned coordinates.
    train_df = df.copy()
    train_df[cfg.x_col] = aligned_xy[:, 0]
    train_df[cfg.y_col] = aligned_xy[:, 1]

    # Diagnostic copy.
    meta_df = df.copy()
    meta_df["x_raw"] = raw_xy[:, 0]
    meta_df["y_raw"] = raw_xy[:, 1]
    meta_df["x_align"] = aligned_xy[:, 0]
    meta_df["y_align"] = aligned_xy[:, 1]

    return train_df, meta_df


def save_overlay_plot(
    original_dfs: Sequence[pd.DataFrame],
    aligned_dfs: Sequence[pd.DataFrame],
    file_names: Sequence[str],
    out_png: Path,
    cfg: AlignConfig,
):
    try:
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[warning] matplotlib unavailable; skipping plot: {e}")
        return

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    cmap = plt.cm.viridis
    colors = [
        cmap(i / max(len(original_dfs) - 1, 1))
        for i in range(len(original_dfs))
    ]

    for idx, (df, name) in enumerate(zip(original_dfs, file_names)):
        axes[0].scatter(
            df[cfg.x_col],
            df[cfg.y_col],
            s=3,
            alpha=0.20,
            color=colors[idx],
            label=name,
            linewidths=0,
        )

    for idx, (df, name) in enumerate(zip(aligned_dfs, file_names)):
        axes[1].scatter(
            df[cfg.x_col],
            df[cfg.y_col],
            s=3,
            alpha=0.20,
            color=colors[idx],
            label=name,
            linewidths=0,
        )

    axes[0].set_title("Before rigid alignment")
    axes[1].set_title("After rigid alignment")

    all_x = np.concatenate(
        [
            d[cfg.x_col].to_numpy(float)
            for d in list(original_dfs) + list(aligned_dfs)
        ]
    )
    all_y = np.concatenate(
        [
            d[cfg.y_col].to_numpy(float)
            for d in list(original_dfs) + list(aligned_dfs)
        ]
    )

    span = max(
        float(all_x.max() - all_x.min()),
        float(all_y.max() - all_y.min()),
    )
    pad = 0.08 * span

    xlim = (float(all_x.min() - pad), float(all_x.max() + pad))
    ylim = (float(all_y.min() - pad), float(all_y.max() + pad))

    for ax in axes:
        ax.set_aspect("equal")
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_xticks([])
        ax.set_yticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

    handles, labels = axes[1].get_legend_handles_labels()

    fig.legend(
        handles,
        labels,
        loc="upper center",
        ncol=min(6, len(labels)),
        frameon=False,
    )

    fig.tight_layout(rect=[0, 0, 1, 0.90])
    fig.savefig(out_png, dpi=250, bbox_inches="tight")
    plt.close(fig)


# ============================================================
# 6. Main pipeline
# ============================================================

def run_alignment(
    input_dir: Path,
    output_dir: Path,
    cfg: AlignConfig,
):
    input_dir = Path(input_dir).resolve()
    output_dir = Path(output_dir).resolve()

    files = discover_csvs(input_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    meta_dir = output_dir / "aligned_with_metadata"
    meta_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.random_seed)

    original_dfs = [pd.read_csv(p) for p in files]
    aligned_dfs: List[pd.DataFrame] = []
    summary_rows = []

    print("=" * 78)
    print("Rigid alignment preprocessing for MuST-OT / MuST-UOT")
    print("=" * 78)
    print("Input :", input_dir)
    print("Output:", output_dir)
    print("Requested mode :", cfg.mode)
    print("Alignment method:", cfg.alignment_method)

    if cfg.alignment_method == "shape":
        print(
            "Reference strategy: direct-to-t0 geometry alignment "
            "(prevents sequential error accumulation)"
        )
        print(
            "Gene-state features are NOT used by the shape method."
        )
        print(
            "Estimate translation:",
            cfg.estimate_translation,
        )

    print("Files:", [p.name for p in files])
    print("=" * 78)

    # --------------------------------------------------------
    # t0 = reference, identity transform
    # --------------------------------------------------------
    ref0 = original_dfs[0].copy()

    train0, meta0 = transform_full_dataframe(
        ref0,
        np.eye(2),
        np.zeros(2),
        cfg,
    )

    train0.to_csv(output_dir / files[0].name, index=False)
    meta0.to_csv(meta_dir / files[0].name, index=False)

    aligned_dfs.append(train0)

    ref_outer0, ref_center0 = geometry_points(ref0, cfg)
    ref_axis0 = principal_axis_angle_deg(ref_outer0, ref_center0)

    summary_rows.append(
        {
            "file": files[0].name,
            "target_file": files[0].name,
            "method": "reference",
            "reference_axis_deg": ref_axis0,
            "moving_axis_deg": ref_axis0,
            "pca_rotation_deg": 0.0,
            "estimated_rotation_deg": 0.0,
            "translation_x": 0.0,
            "translation_y": 0.0,
            "shape_score": 0.0,
            "pair_rmse": 0.0,
            "n_ref_fit": len(ref_outer0),
            "n_mov_fit": len(ref_outer0),
            "n_gene_features": 0,
            "icp_iterations": 0,
            "n_correspondence_pairs": 0,
        }
    )

    # --------------------------------------------------------
    # All moving slices
    # --------------------------------------------------------
    for k in range(1, len(files)):
        mov_df = original_dfs[k]

        if cfg.alignment_method == "shape":
            # IMPORTANT:
            # Always compare with ORIGINAL t0 geometry to avoid accumulated
            # registration error. Biological temporal changes are preserved.
            ref_df = ref0
            target_name = files[0].name

            R, t, info = estimate_shape_rotation(
                ref_df,
                mov_df,
                cfg,
            )

        elif cfg.alignment_method == "icp":
            if cfg.mode == "sequential":
                ref_df = aligned_dfs[k - 1]
                target_name = files[k - 1].name
            elif cfg.mode == "direct":
                ref_df = aligned_dfs[0]
                target_name = files[0].name
            else:
                raise ValueError("mode must be 'sequential' or 'direct'.")

            R, t, info = estimate_icp_rotation(
                ref_df,
                mov_df,
                cfg,
                rng,
            )

        else:
            raise ValueError(
                "alignment_method must be 'shape' or 'icp'."
            )

        print(
            f"\n[{k}/{len(files)-1}] "
            f"Aligning {files[k].name} -> {target_name}"
        )
        print(
            f"  PCA initialization  = "
            f"{info['pca_rotation_deg']:+.3f} deg"
        )
        print(
            f"  estimated rotation  = "
            f"{info['estimated_rotation_deg']:+.3f} deg"
        )
        print(
            f"  translation         = "
            f"({info['translation_x']:+.4f}, "
            f"{info['translation_y']:+.4f})"
        )
        print(
            f"  shape/pair RMSE     = "
            f"{info['pair_rmse']:.6f}"
        )

        train_df, meta_df = transform_full_dataframe(
            mov_df,
            R,
            t,
            cfg,
        )

        train_df.to_csv(
            output_dir / files[k].name,
            index=False,
        )
        meta_df.to_csv(
            meta_dir / files[k].name,
            index=False,
        )

        aligned_dfs.append(train_df)

        summary_rows.append(
            {
                "file": files[k].name,
                "target_file": target_name,
                **info,
            }
        )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(
        output_dir / "alignment_summary.csv",
        index=False,
    )

    if cfg.save_plot:
        save_overlay_plot(
            original_dfs=original_dfs,
            aligned_dfs=aligned_dfs,
            file_names=[p.stem for p in files],
            out_png=output_dir / "alignment_before_after.png",
            cfg=cfg,
        )

    print("\n" + "=" * 78)
    print("Alignment finished.")
    print("\nUse THESE files as MuST-OT inputs:")

    for p in files:
        print(" ", output_dir / p.name)

    print("\nDiagnostics:")
    print(" ", output_dir / "alignment_summary.csv")

    if cfg.save_plot:
        print(" ", output_dir / "alignment_before_after.png")

    print("=" * 78)


# ============================================================
# 7. Command-line interface
# ============================================================

def parse_args():
    p = argparse.ArgumentParser(
        description=(
            "Geometry-first rigid alignment of time-series "
            "spatial transcriptomics slices."
        )
    )

    p.add_argument(
        "--input_dir",
        type=str,
        required=True,
    )
    p.add_argument(
        "--output_dir",
        type=str,
        required=True,
    )

    p.add_argument(
        "--alignment_method",
        choices=["shape", "icp"],
        default="shape",
    )

    p.add_argument(
        "--mode",
        choices=["sequential", "direct"],
        default="sequential",
    )

    p.add_argument(
        "--geometry_label",
        type=str,
        default=None,
    )

    p.add_argument(
        "--outer_fraction",
        type=float,
        default=0.45,
    )

    p.add_argument(
        "--angle_refine_half_width_deg",
        type=float,
        default=6.0,
    )

    p.add_argument(
        "--angle_refine_step_deg",
        type=float,
        default=0.25,
    )

    p.add_argument(
        "--shape_trim_fraction",
        type=float,
        default=0.80,
    )

    p.add_argument(
        "--estimate_translation",
        action="store_true",
    )

    # Legacy options
    p.add_argument(
        "--max_points_per_type",
        type=int,
        default=900,
    )
    p.add_argument(
        "--coarse_step_deg",
        type=float,
        default=2.0,
    )
    p.add_argument(
        "--gene_weight",
        type=float,
        default=0.30,
    )
    p.add_argument(
        "--spatial_weight",
        type=float,
        default=1.0,
    )
    p.add_argument(
        "--trim_fraction",
        type=float,
        default=0.85,
    )
    p.add_argument(
        "--no_labels",
        action="store_true",
    )
    p.add_argument(
        "--no_plot",
        action="store_true",
    )

    return p.parse_args()


def main():
    args = parse_args()

    cfg = AlignConfig(
        mode=args.mode,
        alignment_method=args.alignment_method,
        geometry_label=args.geometry_label,
        outer_fraction=args.outer_fraction,
        angle_refine_half_width_deg=args.angle_refine_half_width_deg,
        angle_refine_step_deg=args.angle_refine_step_deg,
        shape_trim_fraction=args.shape_trim_fraction,
        estimate_translation=args.estimate_translation,
        max_points_per_type=args.max_points_per_type,
        coarse_step_deg=args.coarse_step_deg,
        gene_weight=args.gene_weight,
        spatial_weight=args.spatial_weight,
        trim_fraction=args.trim_fraction,
        use_labels=not args.no_labels,
        save_plot=not args.no_plot,
    )

    run_alignment(
        input_dir=Path(args.input_dir),
        output_dir=Path(args.output_dir),
        cfg=cfg,
    )


if __name__ == "__main__":
    main()

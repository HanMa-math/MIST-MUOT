# -*- coding: utf-8 -*-


from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Literal
import copy
import datetime
import logging
import os

import yaml
import torch

from . import constants as C

from .ET_models import RUOTFisherNoVz, Mechanism
from .ET_losses import (
    make_geom_sinkhorn_from_snaps,
    ReconstructionLoss_ot_geom,
    ReconstructionLoss_mass,
    PINN_FokkerPlanck_Loss,
)
from .utils import normalize_times, relative_series


__all__ = [
    "config_exp_logger", "exp_log_filename", "exp_param_filename",
    "save_exp_params", "load_exp_params", "setup_exp",
    "ExperimentConfig",
    "build_mechanism_kwargs",
    "build_model_and_losses",
    "build_stage_config",
    "prepare_shared_time_axis",
    "normalize_snapshot_times",
    "prepare_macro_supervision",
]


def exp_log_filename(path: str | os.PathLike) -> str:
    return str(Path(path) / "log.txt")


def exp_param_filename(path: str | os.PathLike) -> str:
    return str(Path(path) / "params.yml")


def config_exp_logger(path: str | os.PathLike) -> logging.Logger:
    path = str(path)
    logger = logging.getLogger(Path(path).name)
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    fh = logging.FileHandler(exp_log_filename(path), encoding="utf-8", mode="w")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(logging.Formatter(
        fmt="%(asctime)s\t%(levelname)s:%(message)s",
        datefmt="%d/%m/%Y %I:%M:%S %p",
    ))
    logger.addHandler(fh)
    logger.propagate = False
    logger.info("Experiment logger initialized.")
    return logger


def save_exp_params(path: str | os.PathLike, params: Mapping[str, Any]) -> None:
    with open(exp_param_filename(path), "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(params), f, sort_keys=False, allow_unicode=True)


def load_exp_params(path: str | os.PathLike) -> Dict[str, Any]:
    with open(exp_param_filename(path), "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def setup_exp(root: str | os.PathLike, params: Mapping[str, Any], name: Optional[str] = None):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    if name is None:
        name = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    exp_dir = root / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    logger = config_exp_logger(exp_dir)
    save_exp_params(exp_dir, params)
    logger.info(f"Experiment path created: {exp_dir}")
    return str(exp_dir), logger


@dataclass
class ExperimentConfig:
    # model
    dim_x: int = C.DIM_X
    hidden: int = C.HIDDEN
    n_hiddens: int = C.N_HIDDENS
    activation: str = C.ACT
    Dz_T_init: float = C.DZ_T_INIT
    Dz_I_init: float = C.DZ_I_INIT
    learn_Dz_T: bool = C.LEARN_DZ_T
    learn_Dz_I: bool = C.LEARN_DZ_I

    # Mechanism parameters
    mech_init: Dict[str, Any] = field(default_factory=lambda: dict(C.MECH_INIT))
    mech_learn_flags: Dict[str, bool] = field(default_factory=lambda: dict(C.MECH_LEARN_FLAGS))
    mech_constraint: str = C.MECH_CONSTRAINT
    mech_param_bounds: Dict[str, Tuple[float, float]] = field(default_factory=lambda: dict(C.MECH_PARAM_BOUNDS))

    # OT / reconstruction
    kappa1: float = C.KAPPA1
    lambda_T: float = C.LAMBDA_T
    lambda_I: float = C.LAMBDA_I
    ot_backend: str = C.OT_BACKEND
    ot_scaling: float = C.OT_SCALING
    ot_debias: bool = C.OT_DEBIAS
    ot_n_probe: int = C.OT_N_PROBE
    use_uniform_s1: bool = C.SLICE_OT_USE_UNIFORM_S1
    use_uniform_fwd: bool = C.SLICE_OT_USE_UNIFORM_FWD
    use_uniform_bwd: bool = C.SLICE_OT_USE_UNIFORM_BWD

    # slice mass
    use_slice_mass: bool = C.USE_SLICE_MASS
    lambda_slice_mass: float = C.LAMBDA_SLICE_MASS
    kappa0: float = C.KAPPA0
    slice_mass_reduction: str = C.SLICE_MASS_REDUCTION

    # PINN
    fp_norm: str = C.FP_NORM
    lambda_pinn: float = C.LAMBDA_PINN
    lambda_init_T: float = C.LAMBDA_INIT_T
    lambda_init_I: float = C.LAMBDA_INIT_I
    kde_bw: float = C.KDE_BANDWIDTH
    time_kernel_bw: float = C.TIME_KERNEL_BW
    time_kernel_max_refs: int = C.TIME_KERNEL_MAX_REFS
    fp_which: str = C.FP_WHICH

    # macro
    use_macro: bool = C.USE_MACRO
    use_macro_tumor: bool = C.USE_MACRO_TUMOR
    use_macro_immune: bool = C.USE_MACRO_IMMUNE
    macro_use_relative: bool = C.MACRO_USE_RELATIVE
    macro_loss_type: str = C.MACRO_LOSS_TYPE
    macro_reduction: str = getattr(C, "MACRO_REDUCTION", "mean")
    macro_average_over_points: bool = getattr(C, "MACRO_AVERAGE_OVER_POINTS", True)
    lambda_macro_tumor: float = C.LAMBDA_MACRO_TUMOR
    lambda_macro_immune: float = C.LAMBDA_MACRO_IMMUNE

    # tail macro
    use_tail_macro: bool = getattr(C, "USE_TAIL_MACRO", False)
    use_tail_macro_tumor: bool = getattr(C, "USE_TAIL_MACRO_TUMOR", True)
    use_tail_macro_immune: bool = getattr(C, "USE_TAIL_MACRO_IMMUNE", False)
    lambda_tail_macro_tumor: float = getattr(C, "LAMBDA_TAIL_MACRO_TUMOR", 1.0)
    lambda_tail_macro_immune: float = getattr(C, "LAMBDA_TAIL_MACRO_IMMUNE", 1.0)
    tail_macro_loss_type: str = getattr(C, "TAIL_MACRO_LOSS_TYPE", "l1")
    tail_macro_reduction: str = getattr(C, "TAIL_MACRO_REDUCTION", "mean")
    tail_macro_average_over_points: bool = getattr(C, "TAIL_MACRO_AVERAGE_OVER_POINTS", True)
    tail_macro_min_points: int = getattr(C, "TAIL_MACRO_MIN_POINTS", 1)

    # 旧式 mass-to-data
    lambda_mass_data: float = getattr(C, "LAMBDA_MASS_DATA", 0.0)
    mass_data_mode: str = getattr(C, "MASS_DATA_MODE", "l1")
    mass_data_reduction: str = getattr(C, "MASS_DATA_REDUCTION", "mean")

    # static loss normalization for Stage-2
    use_loss_normalization: bool = getattr(C, "USE_LOSS_NORMALIZATION", True)
    loss_norm_eps: float = getattr(C, "LOSS_NORM_EPS", 1e-8)
    loss_norm_auto_rescale_alphas: bool = getattr(C, "LOSS_NORM_AUTO_RESCALE_ALPHAS", True)

    norm_scale_rec: float = getattr(C, "NORM_SCALE_REC", 14.0)
    norm_scale_energy: float = getattr(C, "NORM_SCALE_ENERGY", 23.0)
    norm_scale_fp: float = getattr(C, "NORM_SCALE_FP", 1.0)
    norm_scale_macro: float = getattr(C, "NORM_SCALE_MACRO", 0.75)
    norm_scale_tail: float = getattr(C, "NORM_SCALE_TAIL", 0.045)
    norm_scale_mass: float = getattr(C, "NORM_SCALE_MASS", 1.0)
    norm_scale_mass_data: float = getattr(C, "NORM_SCALE_MASS_DATA", 1.0)

    norm_alpha_rec: float = getattr(C, "NORM_ALPHA_REC", 0.35)
    norm_alpha_energy: float = getattr(C, "NORM_ALPHA_ENERGY", 0.35)
    norm_alpha_fp: float = getattr(C, "NORM_ALPHA_FP", 0.15)
    norm_alpha_macro: float = getattr(C, "NORM_ALPHA_MACRO", 0.10)
    norm_alpha_tail: float = getattr(C, "NORM_ALPHA_TAIL", 0.05)
    norm_alpha_mass: float = getattr(C, "NORM_ALPHA_MASS", 0.0)
    norm_alpha_mass_data: float = getattr(C, "NORM_ALPHA_MASS_DATA", 0.0)


def build_mechanism_kwargs(cfg: ExperimentConfig) -> Dict[str, Any]:
    kw: Dict[str, Any] = {}
    kw.update(cfg.mech_init)
    kw.update(cfg.mech_learn_flags)
    kw["constraint"] = cfg.mech_constraint
    kw["param_bounds"] = dict(cfg.mech_param_bounds)
    return kw


def build_model_and_losses(
    cfg: ExperimentConfig,
    *,
    snaps_for_sinkhorn=None,
    sinkhorn=None,
    device: Optional[str] = None,
):
    mech = Mechanism(**build_mechanism_kwargs(cfg))
    model = RUOTFisherNoVz(
        dim_x=cfg.dim_x,
        hidden=cfg.hidden,
        n_hiddens=cfg.n_hiddens,
        activation=cfg.activation,
        Dz_T_init=cfg.Dz_T_init,
        Dz_I_init=cfg.Dz_I_init,
        learn_Dz_T=cfg.learn_Dz_T,
        learn_Dz_I=cfg.learn_Dz_I,
    )

    if sinkhorn is None:
        if snaps_for_sinkhorn is None:
            raise ValueError("build_model_and_losses needs either sinkhorn or snaps_for_sinkhorn.")
        sinkhorn = make_geom_sinkhorn_from_snaps(
            snaps_for_sinkhorn,
            kappa1=cfg.kappa1,
            backend=cfg.ot_backend,
            device=device,
            n_probe=cfg.ot_n_probe,
            scaling=cfg.ot_scaling,
            debias=cfg.ot_debias,
        )

    rec_ot_s1 = ReconstructionLoss_ot_geom(
        sinkhorn=sinkhorn,
        kappa1=cfg.kappa1,
        lambda_T=cfg.lambda_T,
        lambda_I=cfg.lambda_I,
        use_uniform_w=cfg.use_uniform_s1,
    )
    rec_ot_fwd = ReconstructionLoss_ot_geom(
        sinkhorn=sinkhorn,
        kappa1=cfg.kappa1,
        lambda_T=cfg.lambda_T,
        lambda_I=cfg.lambda_I,
        use_uniform_w=cfg.use_uniform_fwd,
    )
    rec_ot_bwd = ReconstructionLoss_ot_geom(
        sinkhorn=sinkhorn,
        kappa1=cfg.kappa1,
        lambda_T=cfg.lambda_T,
        lambda_I=cfg.lambda_I,
        use_uniform_w=cfg.use_uniform_bwd,
    )

    rec_mass = None
    if cfg.use_slice_mass:
        rec_mass = ReconstructionLoss_mass(
            kappa0=cfg.kappa0,
            lambda_T=cfg.lambda_T,
            lambda_I=cfg.lambda_I,
            reduction=cfg.slice_mass_reduction,
        )

    lambda_initial = 0.5 * (cfg.lambda_init_T + cfg.lambda_init_I)
    pinn = PINN_FokkerPlanck_Loss(
        mech=mech,
        norm=cfg.fp_norm,
        lambda_pinn=cfg.lambda_pinn,
        lambda_initial=lambda_initial,
        kde_bw=cfg.kde_bw,
        which=cfg.fp_which,
        time_kernel_bw=cfg.time_kernel_bw,
        time_kernel_max_refs=cfg.time_kernel_max_refs,
    )

    return model, mech, sinkhorn, rec_ot_s1, rec_ot_fwd, rec_ot_bwd, rec_mass, pinn


def build_stage_config(cfg: ExperimentConfig, *, stage: Literal["s1", "s2"] = "s2"):
    try:
        from MIST_MUOT.MIST_MUOT.ET_train1 import StageConfig
    except Exception:
        from MIST_MUOT.MIST_MUOT.ET_train1 import StageConfig

    if stage == "s1":
        sc = StageConfig(
            epochs=C.S1_EPOCHS,
            lr=C.S1_LR,
            grad_clip=C.S1_GRAD_CLIP,
            lambda_rec=1.0,
            lambda_energy=0.0,
            lambda_fp=0.0,
            use_slice_mass=False,
            lambda_mass=0.0,
            use_macro=False,
            use_macro_tumor=False,
            use_macro_immune=False,
            lambda_macro_tumor=0.0,
            lambda_macro_immune=0.0,
            macro_loss_mode=cfg.macro_loss_type,
            macro_reduction=cfg.macro_reduction,
            macro_average_over_points=cfg.macro_average_over_points,
            use_tail_macro=False,
            use_tail_macro_tumor=False,
            use_tail_macro_immune=False,
            lambda_tail_macro_tumor=0.0,
            lambda_tail_macro_immune=0.0,
            tail_macro_loss_mode=cfg.tail_macro_loss_type,
            tail_macro_reduction=cfg.tail_macro_reduction,
            tail_macro_average_over_points=cfg.tail_macro_average_over_points,
            tail_macro_min_points=cfg.tail_macro_min_points,
            lambda_mass_data=0.0,
            ode_method=getattr(C, "S2_ODE_METHOD", "rk4"),
            ode_step_size=getattr(C, "S2_ODE_STEP_SIZE", 1.0),
            use_energy=False,
            use_fp=False,
            use_bidir=getattr(C, "S2_USE_BIDIR", True),
            lambda_rec_bwd=1.0,
            lambda_energy_bwd=0.0,
            lambda_fp_bwd=0.0,
            bwd_ot_use_uniform=True,
            train_s_internal=False,
            train_s_ext=False,
            alpha_g_T=getattr(C, "S2_ALPHA_G_T", 1.0),
            alpha_g_I=getattr(C, "S2_ALPHA_G_I", 1.0),
            psi_g=getattr(C, "S2_PSI_G", "huber"),
            time_atol=getattr(C, "TIME_ATOL", 1e-6),
        )
        setattr(sc, "lr_decay_last", 0)
        setattr(sc, "lr_min_factor", 1.0)
        setattr(sc, "lr_schedule", "linear")
    else:
        sc = StageConfig(
            epochs=C.S2_EPOCHS,
            lr=C.S2_LR,
            lr_s_scale=C.S2_LR_S_SCALE,
            grad_clip=C.S2_GRAD_CLIP,
            lambda_rec=C.S2_LAMBDA_REC,
            lambda_energy=C.S2_LAMBDA_ENERGY,
            lambda_fp=C.S2_LAMBDA_FP,
            use_slice_mass=cfg.use_slice_mass,
            lambda_mass=cfg.lambda_slice_mass if cfg.use_slice_mass else 0.0,
            use_macro=cfg.use_macro,
            use_macro_tumor=cfg.use_macro_tumor,
            use_macro_immune=cfg.use_macro_immune,
            lambda_macro_tumor=cfg.lambda_macro_tumor,
            lambda_macro_immune=cfg.lambda_macro_immune,
            macro_loss_mode=cfg.macro_loss_type,
            macro_reduction=cfg.macro_reduction,
            macro_average_over_points=cfg.macro_average_over_points,
            use_tail_macro=cfg.use_tail_macro,
            use_tail_macro_tumor=cfg.use_tail_macro_tumor,
            use_tail_macro_immune=cfg.use_tail_macro_immune,
            lambda_tail_macro_tumor=cfg.lambda_tail_macro_tumor,
            lambda_tail_macro_immune=cfg.lambda_tail_macro_immune,
            tail_macro_loss_mode=cfg.tail_macro_loss_type,
            tail_macro_reduction=cfg.tail_macro_reduction,
            tail_macro_average_over_points=cfg.tail_macro_average_over_points,
            tail_macro_min_points=cfg.tail_macro_min_points,
            lambda_mass_data=cfg.lambda_mass_data,
            ode_method=getattr(C, "S2_ODE_METHOD", "rk4"),
            ode_step_size=getattr(C, "S2_ODE_STEP_SIZE", 1.0),
            use_energy=True,
            use_fp=True,
            use_bidir=getattr(C, "S2_USE_BIDIR", True),
            lambda_rec_bwd=C.S2_LAMBDA_REC_BWD,
            lambda_energy_bwd=C.S2_LAMBDA_ENERGY_BWD,
            lambda_fp_bwd=C.S2_LAMBDA_FP_BWD,
            bwd_ot_use_uniform=cfg.use_uniform_bwd,
            train_s_internal=True,
            train_s_ext=False,
            alpha_g_T=getattr(C, "S2_ALPHA_G_T", 1.0),
            alpha_g_I=getattr(C, "S2_ALPHA_G_I", 1.0),
            psi_g=getattr(C, "S2_PSI_G", "huber"),
            time_atol=getattr(C, "TIME_ATOL", 1e-6),
        )
        setattr(sc, "lr_decay_last", getattr(C, "S2_LR_DECAY_LAST", 0))
        setattr(sc, "lr_min_factor", getattr(C, "S2_LR_MIN_FACTOR", 0.0))
        setattr(sc, "lr_schedule", getattr(C, "S2_LR_SCHEDULE", "linear"))

    setattr(sc, "mass_data_mode", cfg.mass_data_mode)
    setattr(sc, "mass_data_reduction", cfg.mass_data_reduction)
    setattr(sc, "macro_use_relative", cfg.macro_use_relative)
    setattr(sc, "use_loss_normalization", cfg.use_loss_normalization)
    setattr(sc, "loss_norm_eps", cfg.loss_norm_eps)
    setattr(sc, "loss_norm_auto_rescale_alphas", cfg.loss_norm_auto_rescale_alphas)
    setattr(sc, "norm_scale_rec", cfg.norm_scale_rec)
    setattr(sc, "norm_scale_energy", cfg.norm_scale_energy)
    setattr(sc, "norm_scale_fp", cfg.norm_scale_fp)
    setattr(sc, "norm_scale_macro", cfg.norm_scale_macro)
    setattr(sc, "norm_scale_tail", cfg.norm_scale_tail)
    setattr(sc, "norm_scale_mass", cfg.norm_scale_mass)
    setattr(sc, "norm_scale_mass_data", cfg.norm_scale_mass_data)
    setattr(sc, "norm_alpha_rec", cfg.norm_alpha_rec)
    setattr(sc, "norm_alpha_energy", cfg.norm_alpha_energy)
    setattr(sc, "norm_alpha_fp", cfg.norm_alpha_fp)
    setattr(sc, "norm_alpha_macro", cfg.norm_alpha_macro)
    setattr(sc, "norm_alpha_tail", cfg.norm_alpha_tail)
    setattr(sc, "norm_alpha_mass", cfg.norm_alpha_mass)
    setattr(sc, "norm_alpha_mass_data", cfg.norm_alpha_mass_data)
    setattr(sc, "lr_mech", None)
    setattr(sc, "adam_eps", 1e-8)
    return sc


def prepare_shared_time_axis(
    st_times: Sequence[float],
    macro_times: Optional[Sequence[float]] = None,
    *,
    t_ref: Optional[float] = None,
    t_scale: Optional[float] = None,
) -> Dict[str, Any]:
    st_times = list(st_times)
    if len(st_times) == 0:
        raise ValueError("prepare_shared_time_axis: st_times cannot be empty")

    all_times = list(st_times)
    if macro_times is not None:
        all_times += list(macro_times)

    all_times_t = torch.as_tensor(all_times, dtype=torch.float32)
    if t_ref is None:
        t_ref = float(all_times_t.min().item())
    if t_scale is None:
        t_scale = float((all_times_t.max() - t_ref).item())
    t_scale = max(float(t_scale), 1e-12)

    st_times_norm, _, _ = normalize_times(st_times, t_ref=t_ref, t_scale=t_scale)
    macro_times_norm = None
    if macro_times is not None:
        macro_times_norm, _, _ = normalize_times(macro_times, t_ref=t_ref, t_scale=t_scale)

    return {
        "t_ref": float(t_ref),
        "t_scale": float(t_scale),
        "st_times_norm": st_times_norm,
        "macro_times_norm": macro_times_norm,
    }


def normalize_snapshot_times(
    snaps: Sequence[Dict[str, Any]],
    *,
    t_ref: float,
    t_scale: float,
    time_key: str = "t",
    copy_data: bool = True,
):
    out = copy.deepcopy(snaps) if copy_data else snaps
    for s in out:
        if time_key not in s:
            raise KeyError(f"normalize_snapshot_times: snapshot {time_key!r}")
        s[time_key] = float((float(s[time_key]) - float(t_ref)) / float(t_scale))
    return out


def prepare_macro_supervision(
    times_macro: Sequence[float],
    *,
    tumor_values: Optional[Sequence[float]] = None,
    immune_values: Optional[Sequence[float]] = None,
    t_ref: Optional[float] = None,
    t_scale: Optional[float] = None,
    use_relative: bool = True,
) -> Dict[str, Any]:
    times_norm, t_ref, t_scale = normalize_times(times_macro, t_ref=t_ref, t_scale=t_scale)

    out: Dict[str, Any] = {
        "times": times_norm,
        "times_raw": list(times_macro),
        "times_norm": times_norm,
        "t_ref": float(t_ref),
        "t_scale": float(t_scale),
        "use_relative": bool(use_relative),
    }

    if tumor_values is not None:
        tumor = torch.as_tensor(tumor_values, dtype=torch.float32).reshape(-1)
        if tumor.numel() != len(times_norm):
            raise ValueError("The lengths of tumor_values and times_macro are not consistent.")
        if use_relative:
            out["tumor_rel"] = relative_series(tumor)
        else:
            out["tumor"] = tumor
            out["tumor_start"] = tumor[0]

    if immune_values is not None:
        immune = torch.as_tensor(immune_values, dtype=torch.float32).reshape(-1)
        if immune.numel() != len(times_norm):
            raise ValueError("The lengths of immune_values and times_macro are not consistent.")
        if use_relative:
            out["immune_rel"] = relative_series(immune)
        else:
            out["immune"] = immune
            out["immune_start"] = immune[0]

    return out

# -*- coding: utf-8 -*-


from __future__ import annotations

from typing import Dict, Literal, Optional, Sequence, Tuple

import torch
from torchdiffeq import odeint

try:
    from MIST_MUOT.utils import ensure_time, relative_series
    from MIST_MUOT.ET_models import RUOTFisherNoVz, Mechanism, ODEFuncXZLNW
    from MIST_MUOT.ET_losses import ReconstructionLoss_ot_geom, PINN_FokkerPlanck_Loss
except Exception:  
    from utils import ensure_time, relative_series, make_ode_options_for_interval
    from ET_models import RUOTFisherNoVz, Mechanism, ODEFuncXZLNW
    from ET_losses import ReconstructionLoss_ot_geom, PINN_FokkerPlanck_Loss



@torch.no_grad()
def evaluate_reconstruction(
    rec_loss: ReconstructionLoss_ot_geom,
    pred_T: Dict[str, torch.Tensor],
    pred_I: Dict[str, torch.Tensor],
    real_T: Dict[str, torch.Tensor],
    real_I: Dict[str, torch.Tensor],
    N0_T: Optional[int] = None,
    N0_I: Optional[int] = None,
) -> Dict[str, float]:
    out = rec_loss(pred_T, pred_I, real_T, real_I, N0_T=N0_T, N0_I=N0_I, return_dict=True)
    return {k: float(v) if not torch.is_tensor(v) else float(v.detach()) for k, v in out.items()}


@torch.no_grad()
def evaluate_macro_relative(
    pred_rel: torch.Tensor,
    obs_rel: torch.Tensor,
    *,
    loss_type: Literal["l1", "mse"] = "l1",
    eps: float = 1e-12,
) -> Dict[str, float]:
    pred = torch.as_tensor(pred_rel, dtype=torch.float32).reshape(-1)
    obs = torch.as_tensor(obs_rel, dtype=torch.float32).reshape(-1)
    if pred.numel() != obs.numel():
        raise ValueError(f"pred_rel and obs_rel length mismatch: {pred.numel()} vs {obs.numel()}")

    diff = pred - obs
    mae = diff.abs().mean()
    mse = diff.pow(2).mean()
    mape = (diff.abs() / obs.abs().clamp_min(eps)).mean()

    if loss_type == "l1":
        loss = mae
    elif loss_type == "mse":
        loss = mse
    else:
        raise ValueError(f"Unknown loss_type: {loss_type}")

    return {
        "loss": float(loss.item()),
        "mae": float(mae.item()),
        "mse": float(mse.item()),
        "mape": float(mape.item()),
    }


@torch.no_grad()
def evaluate_macro_bundle(
    *,
    pred_T: Optional[torch.Tensor] = None,
    obs_T: Optional[torch.Tensor] = None,
    pred_I: Optional[torch.Tensor] = None,
    obs_I: Optional[torch.Tensor] = None,
    use_immune: bool = False,
    loss_type: Literal["l1", "mse"] = "l1",
) -> Dict[str, float]:
    out: Dict[str, float] = {}
    total = 0.0
    n = 0

    if pred_T is not None and obs_T is not None:
        mt = evaluate_macro_relative(pred_T, obs_T, loss_type=loss_type)
        out.update({f"tumor_{k}": v for k, v in mt.items()})
        total += mt["loss"]
        n += 1

    if use_immune and pred_I is not None and obs_I is not None:
        mi = evaluate_macro_relative(pred_I, obs_I, loss_type=loss_type)
        out.update({f"immune_{k}": v for k, v in mi.items()})
        total += mi["loss"]
        n += 1

    out["macro_total"] = total / max(1, n)
    return out


@torch.no_grad()
def evaluate_fp_bidirectional(
    pinn: PINN_FokkerPlanck_Loss,
    model: RUOTFisherNoVz,
    t_T: torch.Tensor,
    x_T: torch.Tensor,
    z_T: torch.Tensor,
    t_I: torch.Tensor,
    x_I: torch.Tensor,
    z_I: torch.Tensor,
) -> Dict[str, float]:
    loss_fwd, info_fwd = pinn.forward_both(model, t_T, x_T, z_T, t_I, x_I, z_I, direction="fwd")
    loss_bwd, info_bwd = pinn.forward_both(model, t_T, x_T, z_T, t_I, x_I, z_I, direction="bwd")
    return {
        "fp_fwd": float(loss_fwd.item()),
        "fp_bwd": float(loss_bwd.item()),
        "fp_total": float((0.5 * (loss_fwd + loss_bwd)).item()),
        "fp_fwd_T": float(info_fwd.get("T_FP", 0.0)),
        "fp_fwd_I": float(info_fwd.get("I_FP", 0.0)),
        "fp_bwd_T": float(info_bwd.get("T_FP", 0.0)),
        "fp_bwd_I": float(info_bwd.get("I_FP", 0.0)),
    }



@torch.no_grad()
def integrate_one_step_xzlnw(
    model: RUOTFisherNoVz,
    mech: Mechanism,
    cell: Literal["T", "I"],
    x0: torch.Tensor,
    z0: torch.Tensor,
    t0: float | torch.Tensor,
    t1: float | torch.Tensor,
    *,
    direction: Literal["fwd", "bwd"] = "fwd",
    method: str = "rk4",
    step_size: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    N = x0.size(0)
    device, dtype = x0.device, x0.dtype
    tt = torch.tensor([
        float(torch.as_tensor(t0).reshape(-1)[0].item()),
        float(torch.as_tensor(t1).reshape(-1)[0].item()),
    ], device=device, dtype=dtype)
    lnw0 = torch.zeros(N, 1, device=device, dtype=dtype)

    func = ODEFuncXZLNW(model, mech, cell, direction=direction)
    # opts = {"step_size": step_size} if (method == "rk4" and step_size is not None) else None
    opts = make_ode_options_for_interval(
        tt,
        method=method,
        max_step=step_size,
    )
    xs, zs, lnws = odeint(func, (x0, z0, lnw0), tt, method=method, options=opts)
    return {"x": xs[-1], "z": zs[-1], "lnw": lnws[-1]}


class _ODEFuncXZ(torch.nn.Module):
    def __init__(self, model: RUOTFisherNoVz, cell: Literal["T", "I"], direction: Literal["fwd", "bwd"] = "fwd"):
        super().__init__()
        self.model = model
        self.cell = cell
        self.direction = direction

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x, z = y[:, :-2], y[:, -2:]
        tt = ensure_time(t, x.shape[0], x.device, x.dtype)
        fields = self.model.fields(tt, x, z, cell=self.cell, direction=self.direction, need_s=False)
        return torch.cat([fields["v_x"], fields["b_z"]], dim=1)


@torch.no_grad()
def generate_trajectories_xz(
    model: RUOTFisherNoVz,
    cell: Literal["T", "I"],
    x0: torch.Tensor,
    z0: torch.Tensor,
    times: Sequence[float] | torch.Tensor,
    *,
    direction: Literal["fwd", "bwd"] = "fwd",
    method: str = "rk4",
    step_size: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y0 = torch.cat([x0, z0], dim=1)
    tt = torch.as_tensor(times, device=x0.device, dtype=x0.dtype).reshape(-1)
    func = _ODEFuncXZ(model, cell, direction=direction)
    opts = make_ode_options_for_interval(
        tt,
        method=method,
        max_step=step_size,
    )
    traj = odeint(func, y0, tt, method=method, options=opts).permute(1, 0, 2).contiguous()
    return traj[:, :, :-2], traj[:, :, -2:], traj


@torch.no_grad()
def generate_last_points_xz(
    model: RUOTFisherNoVz,
    cell: Literal["T", "I"],
    x0: torch.Tensor,
    z0: torch.Tensor,
    times: Sequence[float] | torch.Tensor,
    *,
    direction: Literal["fwd", "bwd"] = "fwd",
    method: str = "rk4",
    step_size: Optional[float] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    x_traj, z_traj, _ = generate_trajectories_xz(
        model, cell, x0, z0, times, direction=direction, method=method, step_size=step_size
    )
    return x_traj[:, -1], z_traj[:, -1]



@torch.no_grad()
def predicted_relative_mass_from_steps(pred_steps: Sequence[Dict[str, torch.Tensor]], eps: float = 1e-12) -> torch.Tensor:
    masses = []
    for pred in pred_steps:
        if "lnw" not in pred:
            raise KeyError("predicted_relative_mass_from_steps needs 'lnw' in pred")
        masses.append(pred["lnw"].exp().sum().reshape(()))
    masses = torch.stack(masses)
    return masses / masses[0].clamp_min(eps)

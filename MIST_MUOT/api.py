# -*- coding: utf-8 -*-

from __future__ import annotations
from dataclasses import dataclass
import inspect, torch
from MIST_MUOT.ET_models import RUOTFisherNoVz, Mechanism
from MIST_MUOT.ET_losses import ReconstructionLoss_ot_geom  

@dataclass
class Scalers:
    x_mu:  torch.Tensor
    x_std: torch.Tensor
    z_mu:  torch.Tensor
    z_std: torch.Tensor

def _get_rec_kwargs(rec: ReconstructionLoss_ot_geom) -> dict:
    sig = inspect.signature(ReconstructionLoss_ot_geom.__init__).parameters
    out = {}
    for k in sig:
        if hasattr(rec, k):
            out[k] = getattr(rec, k)
    return out

def save_stage1_ckpt(path, model, scalers: Scalers,
                     rec: ReconstructionLoss_ot_geom | None = None,
                     extra: dict | None = None) -> None:
    payload = {
        "model": model.state_dict(),
        "scalers": {
            "x_mu":  scalers.x_mu.detach().cpu().numpy(),
            "x_std": scalers.x_std.detach().cpu().numpy(),
            "z_mu":  scalers.z_mu.detach().cpu().numpy(),
            "z_std": scalers.z_std.detach().cpu().numpy(),
        },
    }
    if rec is not None:
        payload["rec_kwargs"] = _get_rec_kwargs(rec)
    if extra: payload.update(extra)
    torch.save(payload, path)

def make_rec(rec_kwargs: dict | None = None) -> ReconstructionLoss_ot_geom:
    sig = inspect.signature(ReconstructionLoss_ot_geom.__init__).parameters
    rk = dict(rec_kwargs or {})
    rk = {k: v for k, v in rk.items() if k in sig}
    if 'use_uniform_w' in sig and 'use_uniform_w' not in rk: rk['use_uniform_w'] = True
    return ReconstructionLoss_ot_geom(**rk)

def load_stage1_bundle(path, device: str | torch.device = "cpu"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    scalers = Scalers(
        x_mu = torch.tensor(ckpt["scalers"]["x_mu"],  device=device, dtype=torch.float32),
        x_std= torch.tensor(ckpt["scalers"]["x_std"], device=device, dtype=torch.float32).clamp_min(1e-8),
        z_mu = torch.tensor(ckpt["scalers"]["z_mu"],  device=device, dtype=torch.float32),
        z_std= torch.tensor(ckpt["scalers"]["z_std"], device=device, dtype=torch.float32).clamp_min(1e-8),
    )
    dim_x = scalers.x_mu.numel()
    model = RUOTFisherNoVz(dim_x=dim_x, hidden=256, n_hiddens=3, activation="Tanh").to(device)
    model.load_state_dict(ckpt["model"], strict=False)
    rec = make_rec(ckpt.get("rec_kwargs", None))
    mech = Mechanism()
    return model, mech, scalers, rec, ckpt

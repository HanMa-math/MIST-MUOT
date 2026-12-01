# -*- coding: utf-8 -*-


from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple, Iterable, Literal, Any, List

import torch
from torch import nn
from torch.optim import Optimizer
from torchdiffeq import odeint


from MIST_MUOT.ET_models import (
    RUOTFisherNoVz, 
    Mechanism,
    ODEFuncXZLNW, 
    ODEFuncXZLNW_M,
)


from MIST_MUOT.ET_losses import (
    ReconstructionLoss_ot_geom,  
    ReconstructionLoss_mass,     
    PINN_FokkerPlanck_Loss,      
    MassToDataLoss,
    MacroVolumeLoss,   
)
#from MIST_MUOT.ET_losses import  pred_weights as _pred_weights     

from MIST_MUOT.utils import (
    ensure_time,
    normalize_times,
    select_times_in_interval,   
    make_ode_options_for_interval,
)

from MIST_MUOT.soap import SOAP




import math


_FIXED_GRID_METHODS = {"euler", "midpoint", "rk4"}

def _ode_options_for_interval(t0, t1, method="rk4", max_step=0.05):
    """
    For fixed-grid ODE solvers, choose a step size that exactly divides
    the current integration interval.

    max_step is the upper bound of step size, not necessarily the actual step.
    """
    if method not in _FIXED_GRID_METHODS:
        return {}

    if torch.is_tensor(t0):
        t0 = float(t0.detach().cpu())
    else:
        t0 = float(t0)

    if torch.is_tensor(t1):
        t1 = float(t1.detach().cpu())
    else:
        t1 = float(t1)

    dt = abs(t1 - t0)

    if dt < 1e-12:
        return {"options": {"step_size": float(max_step)}}

    n_steps = max(1, int(math.ceil(dt / float(max_step))))
    step_size = dt / n_steps

    return {"options": {"step_size": step_size}}














# =============================================================================
#                               （StageConfig）
# =============================================================================

@dataclass
class StageConfig:
    
    epochs: int = 50
    lr: float = 1e-4
    lr_s_scale: float = 2.0
    grad_clip: float = 0.5

    
    lambda_rec: float = 1.0
    lambda_energy: float = 1.0
    lambda_fp: float = 1.0

    
    use_slice_mass: bool = False
    lambda_mass: float = 1.0

    # -------- Option A: Macroscopic overall quantity supervision --------
    use_macro: bool = True
    use_macro_tumor: bool = True
    use_macro_immune: bool = False
    lambda_macro_tumor: float = 1.0
    lambda_macro_immune: float = 1.0
    macro_loss_mode: str = "l1"      # l1 | mse | huber
    macro_reduction: str = "mean"    # mean | sum
    macro_average_over_points: bool = True

    # -------- Option A: Tail macro (macro supervision after the last ST time point)--------
    use_tail_macro: bool = False
    use_tail_macro_tumor: bool = True
    use_tail_macro_immune: bool = False
    lambda_tail_macro_tumor: float = 1.0
    lambda_tail_macro_immune: float = 1.0
    tail_macro_loss_mode: str = "l1"
    tail_macro_reduction: str = "mean"
    tail_macro_average_over_points: bool = True
    tail_macro_min_points: int = 1

   
    lambda_mass_data: float = 0.0

    # ODE 
    ode_method: str = "euler"
    ode_step_size: Optional[float] = 1.0

   
    use_energy: bool = True
    use_fp: bool = True

    
    use_bidir: bool = True
    lambda_rec_bwd: float = 1.0
    lambda_energy_bwd: float = 1.0
    lambda_fp_bwd: float = 1.0
    bwd_ot_use_uniform: bool = True

    
    train_s_internal: bool = True
    train_s_ext: bool = False
    s_T_ext: Optional[nn.Module] = None
    s_I_ext: Optional[nn.Module] = None

   
    alpha_g_T: float = 1.0
    alpha_g_I: float = 1.0
    psi_g: str = "huber"

    # -------- Static loss normalization (recommended for current multi-branch joint training) --------
    use_loss_normalization: bool = True
    loss_norm_eps: float = 1e-8
    loss_norm_auto_rescale_alphas: bool = True

    norm_scale_rec: float = 14.0
    norm_scale_energy: float = 23.0
    norm_scale_fp: float = 1.0
    norm_scale_macro: float = 0.75
    norm_scale_tail: float = 0.045
    norm_scale_mass: float = 1.0
    norm_scale_mass_data: float = 1.0

    norm_alpha_rec: float = 0.35
    norm_alpha_energy: float = 0.35
    norm_alpha_fp: float = 0.15
    norm_alpha_macro: float = 0.10
    norm_alpha_tail: float = 0.05
    norm_alpha_mass: float = 0.0
    norm_alpha_mass_data: float = 0.0

    # -------- Optimizer --------
    reset_optimizer: bool = True
    betas: tuple = (0.9, 0.999)
    weight_decay: float = 0.0
    lr_mech: Optional[float] = None
    adam_eps: float = 1e-8

   
    log_steps: bool = True
    time_atol: float = 1e-6



def _freeze_score(model: nn.Module, freeze: bool = True):
    if hasattr(model, "sT"):
        for p in model.sT.parameters():
            p.requires_grad_(not freeze)
    if hasattr(model, "sI"):
        for p in model.sI.parameters():
            p.requires_grad_(not freeze)



def _params_for_s1(model: nn.Module):
    want = [
        "vTx_fwd", "bTz_fwd", "vIx_fwd", "bIz_fwd",
        "vTx_bwd", "bTz_bwd", "vIx_bwd", "bIz_bwd",
        "backbone", "trunk", "net", "mlp",
    ]
    params = []
    for modname in want:
        if hasattr(model, modname):
            for n, p in getattr(model, modname).named_parameters():
                if p.requires_grad and ("s" not in n.lower()):
                    params.append(p)
    
    if not params:
        for n, p in model.named_parameters():
            if p.requires_grad and ("s" not in n.lower()):
                params.append(p)
   
    seen, uniq = set(), []
    for p in params:
        if id(p) not in seen:
            seen.add(id(p)); uniq.append(p)
    return uniq




def _collect_params_for_s2_groups(model: nn.Module, mech: nn.Module, cfg) -> Tuple[List[torch.nn.Parameter], List[torch.nn.Parameter], List[torch.nn.Parameter]]:

    head_params, s_params, mech_params = [], [], []

    # 1) model params
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if ("sT" in name) or ("sI" in name) or ("logDz" in name):
            s_params.append(p)
        else:
            head_params.append(p)

    # 2) mech params
    for name, p in mech.named_parameters():
        if p.requires_grad:
            mech_params.append(p)

    # 3) external score nets (safe getattr)
    if getattr(cfg, "train_s_ext", False):
        sT = getattr(cfg, "s_T_ext", None)
        sI = getattr(cfg, "s_I_ext", None)
        if sT is not None:
            s_params += [p for p in sT.parameters() if p.requires_grad]
        if sI is not None:
            s_params += [p for p in sI.parameters() if p.requires_grad]

    
    def _uniq(ps):
        seen, out = set(), []
        for q in ps:
            if id(q) not in seen:
                out.append(q); seen.add(id(q))
        return out

    return _uniq(head_params), _uniq(s_params), _uniq(mech_params)


def _collect_params_for_s2(model: nn.Module, cfg: StageConfig):
    params = [p for p in model.parameters() if p.requires_grad]
    if cfg.train_s_ext:
        if cfg.s_T_ext is not None:
            params += [p for p in cfg.s_T_ext.parameters() if p.requires_grad]
        if cfg.s_I_ext is not None:
            params += [p for p in cfg.s_I_ext.parameters() if p.requires_grad]
    return params

def _collect_params_for_s2_all(model, mech, cfg):
    ps = [p for p in model.parameters() if p.requires_grad]
    ps += [p for p in mech.parameters() if p.requires_grad]
    if getattr(cfg, "train_s_ext", False):
        if getattr(cfg, "s_T_ext", None) is not None:
            ps += [p for p in cfg.s_T_ext.parameters() if p.requires_grad]
        if getattr(cfg, "s_I_ext", None) is not None:
            ps += [p for p in cfg.s_I_ext.parameters() if p.requires_grad]
    
    seen=set(); out=[]
    for p in ps:
        if id(p) not in seen:
            out.append(p); seen.add(id(p))
    return out

#------------------------------

def _build_optimizer_for_s2(model: nn.Module, mech: nn.Module, cfg):
    lr_s_scale = float(getattr(cfg, "lr_s_scale", 1.0))
    wd = float(getattr(cfg, "weight_decay", 0.0))
    betas = getattr(cfg, "betas", (0.9, 0.999))

    head_params, s_params, mech_params = _collect_params_for_s2_groups(model, mech, cfg)

    param_groups = []

    # Group1: head (v/b/backbone)
    if head_params:
        param_groups.append({"params": head_params, "lr": cfg.lr, "weight_decay": wd})

    # Group2: score nets (internal + external) + logDz
    if s_params:
        param_groups.append({"params": s_params, "lr": cfg.lr * lr_s_scale, "weight_decay": wd})

    # Group3: mech 
    if mech_params:
        
        mech_lr = float(getattr(cfg, "lr_mech", cfg.lr * lr_s_scale))
        param_groups.append({"params": mech_params, "lr": mech_lr, "weight_decay": 0.0})

    optimizer = torch.optim.AdamW(
        param_groups,
        betas=betas,
        eps=float(getattr(cfg, "adam_eps", 1e-8)),
        weight_decay=0.0  
    )

    print(f"[Optimizer] AdamW built. base_lr={cfg.lr}, lr_s_scale={lr_s_scale}, wd={wd}")
    print("  groups:", [(len(g["params"]), g["lr"], g.get("weight_decay", None)) for g in optimizer.param_groups])

    return optimizer



@torch.no_grad()
def _to_tt(t0: torch.Tensor | float, t1: torch.Tensor | float, device, dtype):
    if torch.is_tensor(t0):
        t0 = float(t0.detach().cpu().reshape(()).item())
    if torch.is_tensor(t1):
        t1 = float(t1.detach().cpu().reshape(()).item())
    return torch.tensor([t0, t1], device=device, dtype=dtype)


# -------------------------------
#  Single-step integration: Reconstructing the forward (x, z, lnw)
# -------------------------------

def _integrate_one_step_recons(
        model: RUOTFisherNoVz, 
        mech: Mechanism, 
        cell: Literal['T','I'],
        x0: torch.Tensor, 
        z0: torch.Tensor, 
        t0: torch.Tensor | float, 
        t1: torch.Tensor | float,
        *, 
        direction: Literal['fwd','bwd'] = 'fwd',
        method: str = 'rk4', 
        step_size: Optional[float] = None,
) -> Dict[str, torch.Tensor]:
    N = x0.size(0); device, dtype = x0.device, x0.dtype
    tt = _to_tt(t0, t1, device, dtype)
    lnw0 = torch.zeros(N, 1, device=device, dtype=dtype)

    func = ODEFuncXZLNW(model, mech, cell, direction=direction)

    # opts = {"step_size": step_size} if (method == 'rk4' and step_size is not None) else None
    opts = make_ode_options_for_interval(
        tt,
        method=method,
        max_step=step_size,
    )

    out = None
    has_lnw = True

    try:
        out = odeint(func,(x0, z0, lnw0),tt,method=method,options=opts)
    except Exception:
        out = None

    if out is None:
        has_lnw = False
        out = odeint(func,(x0, z0),tt,method=method,options=opts)

    if has_lnw:
        xs, zs, lnws = out
        x1, z1, lnw1 = xs[-1], zs[-1], lnws[-1]
    else:
        xs, zs = out
        x1, z1 = xs[-1], zs[-1]
        lnw1 = x1.new_zeros((x1.size(0), 1))

    return {"x": x1, "z": z1, "lnw": lnw1}

    
# --------------------------------
#  Single-step integration: Energy version (x, z, lnw, m)
# --------------------------------

def _integrate_one_step_energy(
    model: RUOTFisherNoVz, 
    mech: Mechanism, 
    cell: Literal['T','I'],
    x0: torch.Tensor, 
    z0: torch.Tensor, 
    t0: torch.Tensor | float, 
    t1: torch.Tensor | float,
    *, 
    direction: Literal['fwd','bwd'] = 'fwd',
    method: str = 'rk4', 
    step_size: Optional[float] = None,
    s_T_ext: Optional[nn.Module] = None, 
    s_I_ext: Optional[nn.Module] = None,
    alpha_g_T: float = 0.0, 
    alpha_g_I: float = 0.0, 
    psi_g: str = 'quad'
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
    N = x0.size(0); device, dtype = x0.device, x0.dtype
    tt = _to_tt(t0, t1, device, dtype)
    lnw0 = torch.zeros(N, 1, device=device, dtype=dtype)
    m0   = torch.zeros(N, 1, device=device, dtype=dtype)

    func = ODEFuncXZLNW_M(
        model=model, mech=mech, cell=cell, direction=direction,
        s_T_ext=s_T_ext, s_I_ext=s_I_ext,
        use_fisher_terms=True, alpha_g_T=alpha_g_T, alpha_g_I=alpha_g_I, psi_g=psi_g,
    )
    # opts = {"step_size": step_size} if (method == 'rk4' and step_size is not None) else None
    opts = make_ode_options_for_interval(
        tt,
        method=method,
        max_step=step_size,
    )
    out = None; has_lnw = True

    try:
        out = odeint(func, (x0, z0, lnw0, m0), tt, method=method, options=opts)
    except TypeError:
        try:
            # out = odeint(func, (x0, z0, lnw0, m0), tt)
            out = odeint(func, (x0, z0, lnw0), tt, method=method, options=opts)
        except Exception:
            out = None

    if out is None:
        has_lnw = False
        try:
            out = odeint(func, (x0, z0, m0), tt, method=method, options=opts)
        except TypeError:
            #out = odeint(func, (x0, z0, m0), tt)
            out = odeint(func, (x0, z0, m0), tt, method=method, options=opts)

    if has_lnw:
        xs, zs, lnws, ms = out; x1, z1, lnw1, m1 = xs[-1], zs[-1], lnws[-1], ms[-1]
    else:
        xs, zs, ms = out; x1, z1, m1 = xs[-1], zs[-1], ms[-1]
        lnw1 = x1.new_zeros((x1.size(0), 1))

    pred = {"x": x1, "z": z1, "lnw": lnw1}
    return pred, m1


# =============================================================================
#                                （S1）
# =============================================================================

def train_stage1(
    model: RUOTFisherNoVz,
    mech: Mechanism,
    rec_loss_ot: ReconstructionLoss_ot_geom,  
    dataloader,
    device: str,
    cfg: StageConfig,
    optimizer: Optional[Optimizer] = None,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:

    model = model.to(device).train()
    mech  = mech.to(device)

    
    _freeze_score(model, freeze=True)

    
    if optimizer is None:
        optimizer = torch.optim.Adam(_params_for_s1(model), lr=cfg.lr)

    history, steps = [], []

    for ep in range(cfg.epochs):
        
        s_rec_f, s_rec_f_T, s_rec_f_I = 0.0, 0.0, 0.0
        s_rec_b, s_rec_b_T, s_rec_b_I = 0.0, 0.0, 0.0
        s_loss_ot = 0.0  
        n_steps = 0

        for batch in dataloader:
            T, I = batch['T'], batch['I']
            xT0, zT0, xT1, zT1 = T['x_t'].to(device), T['z_t'].to(device), T['x_next'].to(device), T['z_next'].to(device)
            xI0, zI0, xI1, zI1 = I['x_t'].to(device), I['z_t'].to(device), I['x_next'].to(device), I['z_next'].to(device)
            tT0, tT1, tI0, tI1 = T['t'], T['t_next'], I['t'], I['t_next']

            
            pred_T_f = _integrate_one_step_recons(
                model, mech, 'T', xT0, zT0, tT0, tT1,
                direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size
            )
            pred_I_f = _integrate_one_step_recons(
                model, mech, 'I', xI0, zI0, tI0, tI1,
                direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size
            )
            out_f = rec_loss_ot(
                pred_T_f, pred_I_f,
                dict(x=xT1, z=zT1), dict(x=xI1, z=zI1),
                return_dict=True
            )
            loss_rec_f = out_f['loss']                  
            rec_f      = float(out_f['rec'])            
            rec_f_T    = float(out_f['rec_T'])          
            rec_f_I    = float(out_f['rec_I'])          

            
            loss_rec_b_t = torch.zeros((), device=device)  
            rec_b = rec_b_T = rec_b_I = 0.0                
            if cfg.use_bidir:
                pred_T_b = _integrate_one_step_recons(
                    model, mech, 'T', xT1, zT1, tT1, tT0,
                    direction='bwd', method=cfg.ode_method, step_size=cfg.ode_step_size
                )
                pred_I_b = _integrate_one_step_recons(
                    model, mech, 'I', xI1, zI1, tI1, tI0,
                    direction='bwd', method=cfg.ode_method, step_size=cfg.ode_step_size
                )
                out_b = rec_loss_ot(
                    pred_T_b, pred_I_b,
                    dict(x=xT0, z=zT0), dict(x=xI0, z=zI0),
                    return_dict=True
                )
                loss_rec_b_t = out_b['loss']
                rec_b        = float(out_b['rec'])
                rec_b_T      = float(out_b['rec_T'])
                rec_b_I      = float(out_b['rec_I'])

            
            loss_ot = cfg.lambda_rec * (loss_rec_f + cfg.lambda_rec_bwd * loss_rec_b_t)

            
            optimizer.zero_grad(set_to_none=True)
            loss_ot.backward()
            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            optimizer.step()

            
            s_rec_f   += rec_f
            s_rec_f_T += rec_f_T
            s_rec_f_I += rec_f_I

            s_rec_b   += rec_b
            s_rec_b_T += rec_b_T
            s_rec_b_I += rec_b_I

            s_loss_ot += float(loss_ot.detach())
            n_steps   += 1

        # ---------- epoch  ----------
        denom = max(1, n_steps)
        ep_rec_f    = s_rec_f   / denom
        ep_rec_f_T  = s_rec_f_T / denom
        ep_rec_f_I  = s_rec_f_I / denom

        ep_rec_b    = s_rec_b   / denom
        ep_rec_b_T  = s_rec_b_T / denom
        ep_rec_b_I  = s_rec_b_I / denom

        ep_rec_total = ep_rec_f + ep_rec_b                 
        ep_loss_ot   = s_loss_ot / denom                   

        log_row = {
            "rec_fwd": ep_rec_f, "rec_fwd_T": ep_rec_f_T, "rec_fwd_I": ep_rec_f_I,
            "rec_bwd": ep_rec_b, "rec_bwd_T": ep_rec_b_T, "rec_bwd_I": ep_rec_b_I,
            "rec_total": ep_rec_total,
            "loss_ot": ep_loss_ot,
        }
        history.append(log_row)

        if logger is not None and hasattr(logger, 'info'):
            logger.info(epoch=ep+1, **log_row)

        
        print(
            f"[S1 Epoch {ep+1:03d}] "
            f"fwd(T/I/all)={ep_rec_f_T:.6f}/{ep_rec_f_I:.6f}/{ep_rec_f:.6f} | "
            f"bwd(T/I/all)={ep_rec_b_T:.6f}/{ep_rec_b_I:.6f}/{ep_rec_b:.6f} | "
            f"total(OT)={ep_rec_total:.6f} | loss_ot={ep_loss_ot:.6f}"
        )
        


    return {"history": history, "steps": steps}


# =============================================================================
#                               （S2）
# =============================================================================
# ================== S2：Joint L_rec (disassemblable OT and quality) + L_energy + L_FP ==================


def _pred_weights(pred: dict,
                  key_w: str = "w",
                  key_lnw: str = "lnw") -> torch.Tensor:
    if key_w in pred and pred[key_w] is not None:
        return pred[key_w]
    if key_lnw in pred and pred[key_lnw] is not None:
        return pred[key_lnw].exp()
    raise KeyError("Neither 'w' nor 'lnw' found in prediction dict.")


def _scalar_time_value(t: torch.Tensor | float) -> float:
    if torch.is_tensor(t):
        return float(t.reshape(-1)[0].detach().cpu().item())
    return float(t)


def _as_1d_tensor(x, *, device, dtype) -> Optional[torch.Tensor]:
    if x is None:
        return None
    return torch.as_tensor(x, device=device, dtype=dtype).reshape(-1)


def _first_available(d: Dict[str, Any], keys: List[str]):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k], k
    return None, None


def _interp_series_at_time(times: torch.Tensor,
                           values: torch.Tensor,
                           t_query: float,
                           eps: float = 1e-8) -> torch.Tensor:
    
    times = times.reshape(-1).float()
    values = values.reshape(-1).float().to(times.device)
    if times.numel() != values.numel():
        raise ValueError("The lengths of times and values do not match.")
    if times.numel() == 0:
        raise ValueError("Empty sequence cannot be interpolated.")

    order = torch.argsort(times)
    times = times[order]
    values = values[order]

    tq = float(t_query)
    if tq <= float(times[0].item()) + eps:
        return values[0]
    if tq >= float(times[-1].item()) - eps:
        return values[-1]

    idx = torch.searchsorted(times, torch.tensor([tq], device=times.device, dtype=times.dtype)).item()
    i0 = max(0, idx - 1)
    i1 = min(times.numel() - 1, idx)
    t0, t1 = times[i0], times[i1]
    v0, v1 = values[i0], values[i1]
    alpha = (tq - float(t0.item())) / max(float((t1 - t0).item()), eps)
    return v0 + alpha * (v1 - v0)


def _extract_macro_global_from_batch(batch: Dict[str, Any], *, device, dtype) -> Optional[Dict[str, Optional[torch.Tensor]]]:
    
    container = batch.get("macro", None)
    if container is None:
        container = {k: v for k, v in batch.items() if k.startswith("macro_")}
        if not container:
            return None

    times_raw, _ = _first_available(container, ["times", "t", "tau", "macro_times", "macro_t", "macro_tau"])
    if times_raw is None:
        return None
    times = _as_1d_tensor(times_raw, device=device, dtype=dtype)
    if times is None or times.numel() == 0:
        return None

    tumor, _ = _first_available(container, ["tumor_rel", "T_rel"])
    immune, _ = _first_available(container, ["immune_rel", "I_rel"])
    tumor = _as_1d_tensor(tumor, device=device, dtype=dtype) if tumor is not None else None
    immune = _as_1d_tensor(immune, device=device, dtype=dtype) if immune is not None else None
    return {"times": times, "tumor_rel": tumor, "immune_rel": immune}


def _make_local_relative_targets(times: torch.Tensor,
                                 values_global_rel: Optional[torch.Tensor],
                                 *,
                                 t_ref_local: float,
                                 mask: torch.Tensor,
                                 atol: float = 1e-8) -> Optional[torch.Tensor]:
    
    if values_global_rel is None:
        return None
    values_global_rel = values_global_rel.reshape(-1).float().to(times.device)
    if values_global_rel.numel() != times.numel():
        raise ValueError("The lengths of times and values_global_rel do not match.")
    base = _interp_series_at_time(times, values_global_rel, t_ref_local, eps=atol).clamp_min(1e-8)
    vals = values_global_rel[mask]
    return vals / base


def _extract_macro_window_from_batch(batch: Dict[str, Any],
                                     *,
                                     device,
                                     dtype,
                                     t_ref_local: float,
                                     t_left: Optional[float] = None,
                                     t_right: Optional[float] = None,
                                     tail_after: Optional[float] = None,
                                     atol: float = 1e-8) -> Optional[Dict[str, Optional[torch.Tensor]]]:

    macro_global = _extract_macro_global_from_batch(batch, device=device, dtype=dtype)
    if macro_global is None:
        return None

    times = macro_global["times"].reshape(-1)
    if tail_after is not None:
        mask = times > (float(tail_after) + atol)
    else:
        if (t_left is None) or (t_right is None):
            raise ValueError("interval needs t_left, t_right。")
        mask = select_times_in_interval(times, t_left, t_right, include_left=False, include_right=True, atol=atol)

    if int(mask.sum().item()) == 0:
        return None

    order = torch.argsort(times[mask])
    times_sel = times[mask][order]

    tumor_local = _make_local_relative_targets(times, macro_global["tumor_rel"], t_ref_local=t_ref_local, mask=mask, atol=atol)
    if tumor_local is not None:
        tumor_local = tumor_local[order]
    immune_local = _make_local_relative_targets(times, macro_global["immune_rel"], t_ref_local=t_ref_local, mask=mask, atol=atol)
    if immune_local is not None:
        immune_local = immune_local[order]
    return {"times": times_sel, "tumor": tumor_local, "immune": immune_local}


def _integrate_recons_to_times(model: RUOTFisherNoVz,
                               mech: Mechanism,
                               cell: Literal['T', 'I'],
                               x0: torch.Tensor,
                               z0: torch.Tensor,
                               t0: torch.Tensor | float,
                               t_eval: torch.Tensor,
                               *,
                               direction: Literal['fwd', 'bwd'] = 'fwd',
                               method: str = 'rk4',
                               step_size: Optional[float] = None) -> Dict[str, torch.Tensor]:
    t_eval = t_eval.reshape(-1)
    if t_eval.numel() == 0:
        N = x0.size(0)
        return {
            "times": t_eval,
            "x": x0.new_empty((0, N, x0.size(1))),
            "z": z0.new_empty((0, N, z0.size(1))),
            "lnw": x0.new_empty((0, N, 1)),
        }
    N = x0.size(0)
    device, dtype = x0.device, x0.dtype
    tt = torch.cat([
        torch.tensor([_scalar_time_value(t0)], device=device, dtype=dtype),
        t_eval.to(device=device, dtype=dtype)
    ], dim=0)
    lnw0 = torch.zeros(N, 1, device=device, dtype=dtype)
    func = ODEFuncXZLNW(model, mech, cell, direction=direction)
    # opts = {"step_size": step_size} if (method == 'rk4' and step_size is not None) else None
    opts = make_ode_options_for_interval(
        tt,
        method=method,
        max_step=step_size,
    )
    out = odeint(func, (x0, z0, lnw0), tt, method=method, options=opts)
    xs, zs, lnws = out
    return {"times": tt[1:], "x": xs[1:], "z": zs[1:], "lnw": lnws[1:]}


def _relative_mass_from_lnw_traj(lnw_traj: torch.Tensor) -> torch.Tensor:
    if lnw_traj.numel() == 0:
        return lnw_traj.reshape(-1)
    return lnw_traj.exp().mean(dim=1).reshape(-1)


def _safe_loss_norm_scale(v: float, eps: float) -> float:
    return max(float(v), float(eps))


def _stage2_loss_branches(cfg: StageConfig,
                          loss_ot_f: torch.Tensor,
                          loss_ot_b: torch.Tensor,
                          loss_energy_f: torch.Tensor,
                          loss_energy_b: torch.Tensor,
                          loss_fp_f: torch.Tensor,
                          loss_fp_b: torch.Tensor,
                          loss_macro: torch.Tensor,
                          loss_tail_macro: torch.Tensor,
                          loss_mass: torch.Tensor,
                          loss_mass_data: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {
        "rec": loss_ot_f + cfg.lambda_rec_bwd * loss_ot_b,
        "energy": loss_energy_f + cfg.lambda_energy_bwd * loss_energy_b,
        "fp": loss_fp_f + cfg.lambda_fp_bwd * loss_fp_b,
        "macro": loss_macro,
        "tail": loss_tail_macro,
        "mass": loss_mass,
        "mass_data": loss_mass_data,
    }


def _stage2_active_branch_mask(cfg: StageConfig) -> Dict[str, bool]:
    return {
        "rec": True,
        "energy": bool(getattr(cfg, "use_energy", True)),
        "fp": bool(getattr(cfg, "use_fp", True) and getattr(cfg, "lambda_fp", 1.0) > 0),
        "macro": bool(getattr(cfg, "use_macro", False)),
        "tail": bool(getattr(cfg, "use_tail_macro", False)),
        "mass": bool(getattr(cfg, "use_slice_mass", False)),
        "mass_data": bool(float(getattr(cfg, "lambda_mass_data", 0.0)) > 0.0),
    }


def _stage2_static_norm_meta(cfg: StageConfig) -> Tuple[Dict[str, float], Dict[str, float], Dict[str, bool]]:
    eps = float(getattr(cfg, "loss_norm_eps", 1e-8))
    scales = {
        "rec": _safe_loss_norm_scale(getattr(cfg, "norm_scale_rec", 14.0), eps),
        "energy": _safe_loss_norm_scale(getattr(cfg, "norm_scale_energy", 23.0), eps),
        "fp": _safe_loss_norm_scale(getattr(cfg, "norm_scale_fp", 1.0), eps),
        "macro": _safe_loss_norm_scale(getattr(cfg, "norm_scale_macro", 0.75), eps),
        "tail": _safe_loss_norm_scale(getattr(cfg, "norm_scale_tail", 0.045), eps),
        "mass": _safe_loss_norm_scale(getattr(cfg, "norm_scale_mass", 1.0), eps),
        "mass_data": _safe_loss_norm_scale(getattr(cfg, "norm_scale_mass_data", 1.0), eps),
    }
    raw_alphas = {
        "rec": float(getattr(cfg, "norm_alpha_rec", 0.35)),
        "energy": float(getattr(cfg, "norm_alpha_energy", 0.35)),
        "fp": float(getattr(cfg, "norm_alpha_fp", 0.15)),
        "macro": float(getattr(cfg, "norm_alpha_macro", 0.10)),
        "tail": float(getattr(cfg, "norm_alpha_tail", 0.05)),
        "mass": float(getattr(cfg, "norm_alpha_mass", 0.0)),
        "mass_data": float(getattr(cfg, "norm_alpha_mass_data", 0.0)),
    }
    active = _stage2_active_branch_mask(cfg)

    if bool(getattr(cfg, "loss_norm_auto_rescale_alphas", True)):
        denom = sum(v for k, v in raw_alphas.items() if active.get(k, False) and v > 0.0)
        if denom <= eps:
            raise ValueError("Static loss normalization is enabled, but active norm_alpha_* sum to 0.")
        alphas = {k: (raw_alphas[k] / denom if active.get(k, False) and raw_alphas[k] > 0.0 else 0.0)
                  for k in raw_alphas}
    else:
        alphas = raw_alphas
    return scales, alphas, active


def _stage2_total_loss_legacy(cfg: StageConfig,
                              loss_ot_f: torch.Tensor,
                              loss_ot_b: torch.Tensor,
                              loss_energy_f: torch.Tensor,
                              loss_energy_b: torch.Tensor,
                              loss_fp_f: torch.Tensor,
                              loss_fp_b: torch.Tensor,
                              loss_mass: torch.Tensor,
                              loss_mass_data: torch.Tensor,
                              loss_macro: torch.Tensor,
                              loss_tail_macro: torch.Tensor) -> torch.Tensor:
    return (
        cfg.lambda_rec * (loss_ot_f + cfg.lambda_rec_bwd * loss_ot_b)
        + cfg.lambda_energy * (loss_energy_f + cfg.lambda_energy_bwd * loss_energy_b)
        + cfg.lambda_fp * (loss_fp_f + cfg.lambda_fp_bwd * loss_fp_b)
        + (cfg.lambda_mass * loss_mass if getattr(cfg, 'use_slice_mass', False) else 0.0)
        + (loss_macro if cfg.use_macro else 0.0)
        + (loss_tail_macro if getattr(cfg, 'use_tail_macro', False) else 0.0)
        + float(getattr(cfg, 'lambda_mass_data', 0.0)) * loss_mass_data
    )


def _stage2_total_loss_static_norm(cfg: StageConfig, branches: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, float], Dict[str, float]]:
    scales, alphas, active = _stage2_static_norm_meta(cfg)
    zero = next(iter(branches.values())).new_zeros(())
    terms: Dict[str, torch.Tensor] = {}
    total = zero
    for key in ["rec", "energy", "fp", "macro", "tail", "mass", "mass_data"]:
        if active.get(key, False) and alphas.get(key, 0.0) > 0.0:
            term = branches[key] / scales[key] * float(alphas[key])
        else:
            term = zero
        terms[key] = term
        total = total + term
    return total, terms, scales, alphas


def train_stage2(
    model: RUOTFisherNoVz,
    mech: Mechanism,
    *,
    rec_loss_ot_fwd: Optional[ReconstructionLoss_ot_geom] = None,
    rec_loss_ot_bwd: Optional[ReconstructionLoss_ot_geom] = None,
    rec_loss_mass: Optional[ReconstructionLoss_mass] = None,
    pinn: Optional[PINN_FokkerPlanck_Loss] = None,
    dataloader=None,
    device: str = "cuda",
    cfg: StageConfig = StageConfig(),
    optimizer: Optional[Optimizer] = None,
    logger: Optional[Any] = None,
) -> Dict[str, Any]:

    model = model.to(device).train()
    mech = mech.to(device)
    if pinn is not None:
        pinn = pinn.to(device).train()

    if hasattr(model, "sT"):
        for p in model.sT.parameters():
            p.requires_grad = bool(cfg.train_s_internal)
    if hasattr(model, "sI"):
        for p in model.sI.parameters():
            p.requires_grad = bool(cfg.train_s_internal)
    if cfg.s_T_ext is not None:
        cfg.s_T_ext = cfg.s_T_ext.to(device).train()
        for p in cfg.s_T_ext.parameters():
            p.requires_grad = bool(cfg.train_s_ext)
    if cfg.s_I_ext is not None:
        cfg.s_I_ext = cfg.s_I_ext.to(device).train()
        for p in cfg.s_I_ext.parameters():
            p.requires_grad = bool(cfg.train_s_ext)

    if optimizer is None or cfg.reset_optimizer:
        optimizer = _build_optimizer_for_s2(model, mech, cfg)

    import math
    decay_last = int(getattr(cfg, "lr_decay_last", 0))
    min_factor = float(getattr(cfg, "lr_min_factor", 0.0))
    sched_type = str(getattr(cfg, "lr_schedule", "linear"))
    scheduler = None
    if decay_last > 0:
        start_decay = max(0, cfg.epochs - decay_last)
        def _lr_factor(epoch_idx: int) -> float:
            if epoch_idx < start_decay:
                return 1.0
            t = (epoch_idx - start_decay) / max(1, decay_last - 1)
            if sched_type.lower() == "cosine":
                return min_factor + 0.5 * (1.0 - min_factor) * (1.0 + math.cos(math.pi * t))
            return 1.0 - (1.0 - min_factor) * t
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=_lr_factor)

    use_mass_data = float(getattr(cfg, "lambda_mass_data", 0.0)) > 0
    mass_data_mode = str(getattr(cfg, "mass_data_mode", "l1")).lower()
    mass_data_red = str(getattr(cfg, "mass_data_reduction", "mean")).lower()
    mass_to_data = None
    if use_mass_data:
        try:
            mass_to_data = MassToDataLoss(mode=mass_data_mode, reduction=mass_data_red).to(device)
        except TypeError:
            mass_to_data = MassToDataLoss(reduction=mass_data_red).to(device)

    macro_loss_fn = None
    if cfg.use_macro and (cfg.use_macro_tumor or cfg.use_macro_immune):
        macro_loss_fn = MacroVolumeLoss(
            lambda_T=cfg.lambda_macro_tumor,
            lambda_I=cfg.lambda_macro_immune,
            use_immune=cfg.use_macro_immune,
            mode=cfg.macro_loss_mode,
            reduction=cfg.macro_reduction,
        ).to(device)

    tail_macro_loss_fn = None
    if getattr(cfg, "use_tail_macro", False):
        tail_macro_loss_fn = MacroVolumeLoss(
            lambda_T=getattr(cfg, "lambda_tail_macro_tumor", 1.0),
            lambda_I=getattr(cfg, "lambda_tail_macro_immune", 1.0),
            use_immune=getattr(cfg, "use_tail_macro_immune", False),
            mode=getattr(cfg, "tail_macro_loss_mode", "l1"),
            reduction=getattr(cfg, "tail_macro_reduction", "mean"),
        ).to(device)

    def _register_first_time_refs_inside():
        if (pinn is None) or getattr(pinn, "lambda_initial", 0.0) <= 0.0:
            return None, None
        atol = cfg.time_atol
        tmin_T = tmin_I = None
        X_T_bucket, Z_T_bucket, X_I_bucket, Z_I_bucket = [], [], [], []

        def _to_float_scalar(t):
            if torch.is_tensor(t):
                return float(t.reshape(-1)[0].item())
            return float(t)

        for batch in dataloader:
            T, I = batch["T"], batch["I"]
            xT, zT, tT = T["x_t"].to(device), T["z_t"].to(device), T["t"]
            xI, zI, tI = I["x_t"].to(device), I["z_t"].to(device), I["t"]
            cur_min_T = _to_float_scalar(tT)
            cur_min_I = _to_float_scalar(tI)
            if (tmin_T is None) or (cur_min_T < tmin_T - atol):
                tmin_T = cur_min_T
                X_T_bucket, Z_T_bucket = [], []
            if (tmin_T is not None) and (abs(cur_min_T - tmin_T) <= atol):
                X_T_bucket.append(xT.detach().cpu())
                Z_T_bucket.append(zT.detach().cpu())
            if (tmin_I is None) or (cur_min_I < tmin_I - atol):
                tmin_I = cur_min_I
                X_I_bucket, Z_I_bucket = [], []
            if (tmin_I is not None) and (abs(cur_min_I - tmin_I) <= atol):
                X_I_bucket.append(xI.detach().cpu())
                Z_I_bucket.append(zI.detach().cpu())
        if (tmin_T is not None) and len(X_T_bucket):
            pinn.add_reference_at_time("T", float(tmin_T), torch.cat(X_T_bucket, 0), torch.cat(Z_T_bucket, 0))
        if (tmin_I is not None) and len(X_I_bucket):
            pinn.add_reference_at_time("I", float(tmin_I), torch.cat(X_I_bucket, 0), torch.cat(Z_I_bucket, 0))
        return tmin_T, tmin_I

    t0T, t0I = _register_first_time_refs_inside()
    print(f"[FP-INIT] anchors registered at T: {t0T}, I: {t0I}")

    if bool(getattr(cfg, "use_loss_normalization", False)):
        _scales, _alphas, _active = _stage2_static_norm_meta(cfg)
        print(f"[LossNorm] static normalization ON | active={_active}")
        print(f"[LossNorm] scales={_scales}")
        print(f"[LossNorm] alphas={_alphas}")
    else:
        print("[LossNorm] static normalization OFF (legacy weighted sum)")

    history: List[Dict[str, float]] = []
    for ep in range(cfg.epochs):
        s_tot = s_rec_f = s_rec_b = s_mass = s_ene_f = s_ene_b = s_fp_f = s_fp_b = 0.0
        s_macro = s_macro_T = s_macro_I = 0.0
        s_tail_macro = s_tail_macro_T = s_tail_macro_I = 0.0
        s_rec_comb = s_energy_comb = s_fp_comb = 0.0
        s_norm_rec = s_norm_energy = s_norm_fp = s_norm_macro = s_norm_tail = 0.0
        s_norm_mass = s_norm_mass_data = 0.0
        s_ene_f_T = s_ene_f_I = 0.0
        s_ene_b_T = s_ene_b_I = 0.0
        s_mass_T = s_mass_I = 0.0
        s_mass_rel = 0.0
        s_mass_abs = 0.0
        s_mass_data = 0.0
        n_steps = 0

        for batch in dataloader:
            T, I = batch['T'], batch['I']
            xT0, zT0, xT1, zT1 = T['x_t'].to(device), T['z_t'].to(device), T['x_next'].to(device), T['z_next'].to(device)
            xI0, zI0, xI1, zI1 = I['x_t'].to(device), I['z_t'].to(device), I['x_next'].to(device), I['z_next'].to(device)
            tT0, tT1, tI0, tI1 = T['t'].to(device), T['t_next'].to(device), I['t'].to(device), I['t_next'].to(device)
            N0_T, N0_I = int(batch.get('N0_T', xT0.size(0))), int(batch.get('N0_I', xI0.size(0)))

            if cfg.use_energy:
                pred_T_f, mT_f = _integrate_one_step_energy(model, mech, 'T', xT0, zT0, tT0, tT1, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size, s_T_ext=cfg.s_T_ext, s_I_ext=cfg.s_I_ext, alpha_g_T=cfg.alpha_g_T, alpha_g_I=cfg.alpha_g_I, psi_g=cfg.psi_g)
                pred_I_f, mI_f = _integrate_one_step_energy(model, mech, 'I', xI0, zI0, tI0, tI1, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size, s_T_ext=cfg.s_T_ext, s_I_ext=cfg.s_I_ext, alpha_g_T=cfg.alpha_g_T, alpha_g_I=cfg.alpha_g_I, psi_g=cfg.psi_g)
                s_ene_f_T += float(mT_f.mean().detach())
                s_ene_f_I += float(mI_f.mean().detach())
                loss_energy_f = (mT_f.mean() + mI_f.mean()) * 0.5
            else:
                pred_T_f = _integrate_one_step_recons(model, mech, 'T', xT0, zT0, tT0, tT1, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                pred_I_f = _integrate_one_step_recons(model, mech, 'I', xI0, zI0, tI0, tI1, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                loss_energy_f = torch.zeros((), device=device)

            loss_ot_f = torch.zeros((), device=device)
            if rec_loss_ot_fwd is not None:
                out_ot_f = rec_loss_ot_fwd(pred_T_f, pred_I_f, dict(x=xT1, z=zT1), dict(x=xI1, z=zI1), N0_T=N0_T, N0_I=N0_I, return_dict=True)
                loss_ot_f = out_ot_f['loss']

            loss_energy_b = torch.zeros((), device=device)
            loss_ot_b = torch.zeros((), device=device)
            if cfg.use_bidir:
                if (rec_loss_ot_bwd is not None) and (getattr(cfg, 'lambda_rec_bwd', 0.0) > 0):
                    pred_T_b = _integrate_one_step_recons(model, mech, 'T', xT1, zT1, tT1, tT0, direction='bwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                    pred_I_b = _integrate_one_step_recons(model, mech, 'I', xI1, zI1, tI1, tI0, direction='bwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                    out_ot_b = rec_loss_ot_bwd(pred_T_b, pred_I_b, dict(x=xT0, z=zT0), dict(x=xI0, z=zI0), N0_T=N0_T, N0_I=N0_I, return_dict=True)
                    loss_ot_b = out_ot_b['loss']
                if cfg.use_energy and (getattr(cfg, 'lambda_energy_bwd', 0.0) > 0):
                    _pred_T_bE, mT_b = _integrate_one_step_energy(model, mech, 'T', xT0, zT0, tT0, tT1, direction='bwd', method=cfg.ode_method, step_size=cfg.ode_step_size, s_T_ext=cfg.s_T_ext, s_I_ext=cfg.s_I_ext, alpha_g_T=cfg.alpha_g_T, alpha_g_I=cfg.alpha_g_I, psi_g=cfg.psi_g)
                    _pred_I_bE, mI_b = _integrate_one_step_energy(model, mech, 'I', xI0, zI0, tI0, tI1, direction='bwd', method=cfg.ode_method, step_size=cfg.ode_step_size, s_T_ext=cfg.s_T_ext, s_I_ext=cfg.s_I_ext, alpha_g_T=cfg.alpha_g_T, alpha_g_I=cfg.alpha_g_I, psi_g=cfg.psi_g)
                    s_ene_b_T += float(mT_b.mean().detach())
                    s_ene_b_I += float(mI_b.mean().detach())
                    loss_energy_b = (mT_b.mean() + mI_b.mean()) * 0.5

            loss_fp_f = torch.zeros((), device=device)
            loss_fp_b = torch.zeros((), device=device)
            if cfg.use_fp and (cfg.lambda_fp > 0) and (pinn is not None):
                with torch.no_grad():
                    tT0v = ensure_time(torch.as_tensor(tT0, device=xT0.device, dtype=xT0.dtype), pred_T_f['x'].size(0))
                    tT1v = ensure_time(torch.as_tensor(tT1, device=xT0.device, dtype=xT0.dtype), pred_T_f['x'].size(0))
                    tI0v = ensure_time(torch.as_tensor(tI0, device=xI0.device, dtype=xI0.dtype), pred_I_f['x'].size(0))
                    tI1v = ensure_time(torch.as_tensor(tI1, device=xI0.device, dtype=xI0.dtype), pred_I_f['x'].size(0))
                    uT, uI = torch.rand_like(tT0v), torch.rand_like(tI0v)
                    tT_mid = (1 - uT) * tT0v + uT * tT1v
                    tI_mid = (1 - uI) * tI0v + uI * tI1v
                xT_mid, zT_mid = pred_T_f['x'].requires_grad_(True), pred_T_f['z'].requires_grad_(True)
                xI_mid, zI_mid = pred_I_f['x'].requires_grad_(True), pred_I_f['z'].requires_grad_(True)
                loss_fp_f, _ = pinn.forward_both(model, t_T=tT_mid, x_T=xT_mid, z_T=zT_mid, t_I=tI_mid, x_I=xI_mid, z_I=zI_mid, direction='fwd')
                if cfg.use_bidir:
                    loss_fp_b, _ = pinn.forward_both(model, t_T=tT_mid, x_T=xT_mid, z_T=zT_mid, t_I=tI_mid, x_I=xI_mid, z_I=zI_mid, direction='bwd')

            loss_mass = torch.zeros((), device=device)
            if getattr(cfg, 'use_slice_mass', False) and (rec_loss_mass is not None):
                out_ms = rec_loss_mass(pred_T_f, pred_I_f, dict(x=xT1, z=zT1), dict(x=xI1, z=zI1), N0_T=int(batch['N0_T']), N0_I=int(batch['N0_I']), return_dict=True)
                loss_mass = out_ms['loss']
                s_mass_rel += float(loss_mass.detach())
                s_mass_T += float(out_ms.get('mass_T', out_ms.get('loss_T', 0.0)))
                s_mass_I += float(out_ms.get('mass_I', out_ms.get('loss_I', 0.0)))

            loss_mass_data = torch.zeros((), device=device)
            if use_mass_data:
                wT_f = _pred_weights(pred_T_f)
                wI_f = _pred_weights(pred_I_f)
                if (wT_f.numel() == 0) or (wI_f.numel() == 0):
                    continue
                B_T = wT_f.shape[0]
                B_I = wI_f.shape[0]
                N_T_t = batch['N_T_t'].to(wT_f)
                N_I_t = batch['N_I_t'].to(wI_f)
                N_T_t1 = batch['N_T_t1'].to(wT_f)
                N_I_t1 = batch['N_I_t1'].to(wI_f)
                meanT = wT_f.sum() / float(B_T)
                meanI = wI_f.sum() / float(B_I)
                targetT = N_T_t1 / N_T_t
                targetI = N_I_t1 / N_I_t
                loss_mass_data_T = mass_to_data(meanT, targetT)
                loss_mass_data_I = mass_to_data(meanI, targetI)
                loss_mass_data = 0.5 * (loss_mass_data_T + loss_mass_data_I)
                s_mass_abs += float(loss_mass_data.detach())

            loss_macro = torch.zeros((), device=device)
            if macro_loss_fn is not None:
                t0_scalar = _scalar_time_value(tT0)
                t1_scalar = _scalar_time_value(tT1)
                macro_pack = _extract_macro_window_from_batch(batch, device=device, dtype=xT0.dtype, t_ref_local=t0_scalar, t_left=t0_scalar, t_right=t1_scalar, tail_after=None, atol=cfg.time_atol)
                if macro_pack is not None:
                    pred_macro_T = pred_macro_I = obs_macro_T = obs_macro_I = None
                    eval_times = macro_pack['times']
                    if cfg.use_macro_tumor and (macro_pack.get('tumor') is not None):
                        traj_T = _integrate_recons_to_times(model, mech, 'T', xT0, zT0, tT0, eval_times, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                        pred_macro_T = _relative_mass_from_lnw_traj(traj_T['lnw'])
                        obs_macro_T = macro_pack['tumor']
                    if cfg.use_macro_immune and (macro_pack.get('immune') is not None):
                        traj_I = _integrate_recons_to_times(model, mech, 'I', xI0, zI0, tI0, eval_times, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                        pred_macro_I = _relative_mass_from_lnw_traj(traj_I['lnw'])
                        obs_macro_I = macro_pack['immune']
                    if (pred_macro_T is not None) or (pred_macro_I is not None):
                        out_macro = macro_loss_fn(pred_T=pred_macro_T, obs_T=obs_macro_T, pred_I=pred_macro_I, obs_I=obs_macro_I, return_dict=True)
                        loss_macro = out_macro['loss']
                        s_macro_T += float(out_macro['macro_T'])
                        s_macro_I += float(out_macro['macro_I'])
                        s_macro += float(loss_macro.detach())

            loss_tail_macro = torch.zeros((), device=device)
            if tail_macro_loss_fn is not None:
                st_last_time = batch.get('st_last_time', None)
                if st_last_time is not None:
                    st_last_time = float(st_last_time)
                    is_last_interval = abs(_scalar_time_value(tT1) - st_last_time) <= cfg.time_atol
                    if is_last_interval:
                        tail_pack = _extract_macro_window_from_batch(batch, device=device, dtype=xT0.dtype, t_ref_local=st_last_time, tail_after=st_last_time, atol=cfg.time_atol)
                        if (tail_pack is not None) and (tail_pack['times'].numel() >= getattr(cfg, 'tail_macro_min_points', 1)):
                            pred_tail_T = pred_tail_I = obs_tail_T = obs_tail_I = None
                            tail_times = tail_pack['times']
                            if getattr(cfg, 'use_tail_macro_tumor', True) and (tail_pack.get('tumor') is not None):
                                traj_tail_T = _integrate_recons_to_times(model, mech, 'T', xT1, zT1, tT1, tail_times, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                                pred_tail_T = _relative_mass_from_lnw_traj(traj_tail_T['lnw'])
                                obs_tail_T = tail_pack['tumor']
                            if getattr(cfg, 'use_tail_macro_immune', False) and (tail_pack.get('immune') is not None):
                                traj_tail_I = _integrate_recons_to_times(model, mech, 'I', xI1, zI1, tI1, tail_times, direction='fwd', method=cfg.ode_method, step_size=cfg.ode_step_size)
                                pred_tail_I = _relative_mass_from_lnw_traj(traj_tail_I['lnw'])
                                obs_tail_I = tail_pack['immune']
                            if (pred_tail_T is not None) or (pred_tail_I is not None):
                                out_tail = tail_macro_loss_fn(pred_T=pred_tail_T, obs_T=obs_tail_T, pred_I=pred_tail_I, obs_I=obs_tail_I, return_dict=True)
                                loss_tail_macro = out_tail['loss']
                                s_tail_macro_T += float(out_tail['macro_T'])
                                s_tail_macro_I += float(out_tail['macro_I'])
                                s_tail_macro += float(loss_tail_macro.detach())

            def _req(x):
                return bool(getattr(x, 'requires_grad', False))
            flags = dict(
                ot_f=_req(loss_ot_f), ot_b=_req(loss_ot_b),
                ene_f=_req(loss_energy_f), ene_b=_req(loss_energy_b),
                fp_f=_req(loss_fp_f), fp_b=_req(loss_fp_b),
                mass=_req(loss_mass), mass_data=_req(loss_mass_data),
                macro=_req(loss_macro), tail_macro=_req(loss_tail_macro),
            )
            if not any([
                _req(loss_ot_f),
                (cfg.use_bidir and _req(loss_ot_b) and getattr(cfg, 'lambda_rec_bwd', 0.0) > 0),
                _req(loss_energy_f),
                (cfg.use_bidir and _req(loss_energy_b) and getattr(cfg, 'lambda_energy_bwd', 0.0) > 0),
                _req(loss_fp_f),
                (cfg.use_bidir and _req(loss_fp_b) and getattr(cfg, 'lambda_fp_bwd', 0.0) > 0),
                (getattr(cfg, 'use_slice_mass', False) and _req(loss_mass)),
                (use_mass_data and _req(loss_mass_data)),
                (cfg.use_macro and _req(loss_macro)),
                (getattr(cfg, 'use_tail_macro', False) and _req(loss_tail_macro)),
            ]):
                raise RuntimeError(f"[no-grad] Some losses have no graph. flags={flags}")

            branches = _stage2_loss_branches(
                cfg,
                loss_ot_f=loss_ot_f, loss_ot_b=loss_ot_b,
                loss_energy_f=loss_energy_f, loss_energy_b=loss_energy_b,
                loss_fp_f=loss_fp_f, loss_fp_b=loss_fp_b,
                loss_macro=loss_macro, loss_tail_macro=loss_tail_macro,
                loss_mass=loss_mass, loss_mass_data=loss_mass_data,
            )
            if bool(getattr(cfg, "use_loss_normalization", False)):
                loss_total, norm_terms, _norm_scales, _norm_alphas = _stage2_total_loss_static_norm(cfg, branches)
            else:
                norm_terms = {k: branches[k].new_zeros(()) for k in branches.keys()}
                loss_total = _stage2_total_loss_legacy(
                    cfg,
                    loss_ot_f=loss_ot_f, loss_ot_b=loss_ot_b,
                    loss_energy_f=loss_energy_f, loss_energy_b=loss_energy_b,
                    loss_fp_f=loss_fp_f, loss_fp_b=loss_fp_b,
                    loss_mass=loss_mass, loss_mass_data=loss_mass_data,
                    loss_macro=loss_macro, loss_tail_macro=loss_tail_macro,
                )

            optimizer.zero_grad(set_to_none=True)
            if not bool(getattr(loss_total, 'requires_grad', False)):
                raise RuntimeError(f"loss_total has no grad; flags={flags}")
            loss_total.backward()

            if ep == 0 and n_steps == 0:
                first_mech_grad = None
                for name, p in mech.named_parameters():
                    first_mech_grad = (name, None if p.grad is None else float(p.grad.abs().mean().detach()))
                    break
                print("[DEBUG] mech grad:", first_mech_grad)

            if cfg.grad_clip and cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(_collect_params_for_s2_all(model, mech, cfg), cfg.grad_clip)
            optimizer.step()

            s_tot += float(loss_total.detach())
            s_rec_f += float(loss_ot_f.detach())
            s_rec_b += float(loss_ot_b.detach())
            s_mass += float(loss_mass.detach())
            s_ene_f += float(loss_energy_f.detach())
            s_ene_b += float(loss_energy_b.detach())
            s_fp_f += float(loss_fp_f.detach())
            s_fp_b += float(loss_fp_b.detach())
            s_mass_data += float(loss_mass_data.detach())
            s_rec_comb += float(branches["rec"].detach())
            s_energy_comb += float(branches["energy"].detach())
            s_fp_comb += float(branches["fp"].detach())
            s_norm_rec += float(norm_terms["rec"].detach())
            s_norm_energy += float(norm_terms["energy"].detach())
            s_norm_fp += float(norm_terms["fp"].detach())
            s_norm_macro += float(norm_terms["macro"].detach())
            s_norm_tail += float(norm_terms["tail"].detach())
            s_norm_mass += float(norm_terms["mass"].detach())
            s_norm_mass_data += float(norm_terms["mass_data"].detach())
            n_steps += 1

        denom = max(1, n_steps)
        ep_row = {
            'total': s_tot / denom,
            'loss_norm_on': float(bool(getattr(cfg, "use_loss_normalization", False))),
            'rec_fwd': s_rec_f / denom,
            'rec_bwd': s_rec_b / denom,
            'rec_comb': s_rec_comb / denom,
            'mass': s_mass / denom,
            'mass_data': s_mass_data / denom,
            'macro': s_macro / denom,
            'macro_T': s_macro_T / denom,
            'macro_I': s_macro_I / denom,
            'tail_macro': s_tail_macro / denom,
            'tail_macro_T': s_tail_macro_T / denom,
            'tail_macro_I': s_tail_macro_I / denom,
            'energy_fwd': s_ene_f / denom,
            'energy_bwd': s_ene_b / denom,
            'energy_comb': s_energy_comb / denom,
            'fp_fwd': s_fp_f / denom,
            'fp_bwd': s_fp_b / denom,
            'fp_comb': s_fp_comb / denom,
            'norm_rec': s_norm_rec / denom,
            'norm_energy': s_norm_energy / denom,
            'norm_fp': s_norm_fp / denom,
            'norm_macro': s_norm_macro / denom,
            'norm_tail': s_norm_tail / denom,
            'norm_mass': s_norm_mass / denom,
            'norm_mass_data': s_norm_mass_data / denom,
            'energy_fwd_T': s_ene_f_T / denom,
            'energy_fwd_I': s_ene_f_I / denom,
            'energy_bwd_T': s_ene_b_T / denom,
            'energy_bwd_I': s_ene_b_I / denom,
            'mass_T': s_mass_T / denom,
            'mass_I': s_mass_I / denom,
        }
        history.append(ep_row)

        msg = (
            f"[S2 Epoch {len(history):03d}] total={ep_row['total']:.6f} | "
            f"rec_fwd={ep_row['rec_fwd']:.6f} rec_bwd={ep_row['rec_bwd']:.6f} rec_comb={ep_row['rec_comb']:.6f} | "
            f"mass={ep_row['mass']:.6f} mass_data={ep_row['mass_data']:.6f} macro={ep_row['macro']:.6f} tail_macro={ep_row['tail_macro']:.6f} | "
            f"energy_fwd={ep_row['energy_fwd']:.6f} energy_bwd={ep_row['energy_bwd']:.6f} energy_comb={ep_row['energy_comb']:.6f} | "
            f"fp_fwd={ep_row['fp_fwd']:.6f} fp_bwd={ep_row['fp_bwd']:.6f} fp_comb={ep_row['fp_comb']:.6f} | "
            f"norm(rec/ene/fp/macro/tail)={ep_row['norm_rec']:.6f}/{ep_row['norm_energy']:.6f}/{ep_row['norm_fp']:.6f}/{ep_row['norm_macro']:.6f}/{ep_row['norm_tail']:.6f}"
        )

        if logger is not None and hasattr(logger, 'info'):
            try:
                logger.info(msg)
            except TypeError:
                logger.info(epoch=len(history), **ep_row)
        else:
            print(msg)

        if scheduler is not None:
            scheduler.step()

    return {'history': history}

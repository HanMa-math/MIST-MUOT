# -*- coding: utf-8 -*-
# =============================================================================
# ET_losses.py —— OT reconfiguration (GeomLoss), quality penalty, FP-PINN (supporting forward/backward)
# =============================================================================

from __future__ import annotations
from typing import Optional, Dict, Tuple, Any, Literal

import torch
import torch.nn as nn

try:
    from geomloss import SamplesLoss
    _HAS_GEOMLOSS = True
except Exception as _e:
    SamplesLoss = None
    _HAS_GEOMLOSS = False
    raise ImportError("Please install first geomloss：pip install geomloss")


from MIST_MUOT.ET_models import rho_from_s, RUOTFisherNoVz, Mechanism
from MIST_MUOT.utils     import ensure_time, density1
from MIST_MUOT.soap import SOAP




# =============================================================================
# 1) The "normalized static OT" (x + sqrt(kappa1)*z) of the GeomLoss version
# =============================================================================

@torch.no_grad()
def make_geom_sinkhorn_from_snaps(
    snaps: Dict[str, Dict[str, Dict[str, torch.Tensor]]],
    *,
    kappa1: float = 1.0,
    backend: str = "tensorized",
    device: Optional[torch.device | str] = None,
    n_probe: int = 2048,
    scaling: float = 0.8,
    debias: bool = True,
) -> "SamplesLoss":
    Ys = []
    for s in snaps:
        for c in ("T", "I"):
            X, Z = s[c]["x"], s[c]["z"]
            if X.numel() == 0:
                continue
            Ys.append(torch.cat([X, (kappa1 ** 0.5) * Z], dim=1))
    if not Ys:
        raise RuntimeError("make_geom_sinkhorn_from_snaps: No available data.")

    Y = torch.cat([y.detach() for y in Ys], dim=0)
    if device is not None:
        Y = Y.to(device)

    n = min(int(n_probe), Y.size(0))
    idx = torch.randperm(Y.size(0), device=Y.device)[:n]
    S = Y[idx]
    d = torch.cdist(S, S, p=2)
    blur = 0.5 * torch.median(d).clamp_min(1e-6).item()

    sink = SamplesLoss(
        loss="sinkhorn", p=2, blur=blur, scaling=scaling, debias=debias, backend=backend
    )
    print(f"[GeomLoss] blur={blur:.4f}, backend={backend}, scaling={scaling}, debias={debias}")
    return sink




#  DeepRUOT_ST/ET_losses.py 

@torch.no_grad()
def make_sinkhorn_from_snaps(snaps, kappa1=1.0, backend="tensorized", device=None, scaling=0.9):
    Ys = []
    for s in snaps:
        for c in ("T","I"):
            X, Z = s[c]["x"], s[c]["z"]
            if X.numel() == 0: continue
            
            if torch.isnan(X).any() or torch.isinf(X).any():
                X = torch.nan_to_num(X, 0.0)
            if torch.isnan(Z).any() or torch.isinf(Z).any():
                Z = torch.nan_to_num(Z, 0.0)
                
            Y = torch.cat([X, (kappa1**0.5)*Z], dim=1)
            Ys.append(Y)
            
    if not Ys:
        raise RuntimeError("No data to build Sinkhorn loss.")
        
    Y = torch.cat([y.detach() for y in Ys], dim=0).to(device or Ys[0].device)
    
    
    n = min(2048, Y.size(0))
    S = Y[torch.randperm(Y.size(0), device=Y.device)[:n]]
    d = torch.cdist(S, S, p=2)
    
    
    med = torch.median(d).item() 
    if med <= 1e-6:
        med = 0.5 
        
    blur = 0.001* med   
    
    sink = SamplesLoss(
        loss="sinkhorn", 
        p=2, 
        blur=blur, 
        scaling=scaling,      
        debias=True, 
        backend=backend
    )
    
    print(f"[GeomLoss] blur={blur:.4f}, backend={backend}, scaling={scaling}")
    return sink







class GeomOTLossXZ(nn.Module):
    def __init__(self, sinkhorn: SamplesLoss, kappa1: float = 1.0,
                 use_uniform_w: bool = True,
                 clamp_lnw: Tuple[float, float] = (-20.0, 20.0)):
        super().__init__()
        self.sink = sinkhorn
        self.kappa1 = float(kappa1)
        self.use_uniform_w = bool(use_uniform_w)
        self.clamp_lnw = clamp_lnw

    def forward(self,
                x_hat: torch.Tensor, z_hat: torch.Tensor, lnw_hat_or_none: Optional[torch.Tensor],
                x_real: torch.Tensor, z_real: torch.Tensor) -> torch.Tensor:
        
        Yh = torch.cat([x_hat, (self.kappa1 ** 0.5) * z_hat], dim=1)
        Yr = torch.cat([x_real, (self.kappa1 ** 0.5) * z_real], dim=1)

        
        if self.use_uniform_w or (lnw_hat_or_none is None):
            return self.sink(Yh, Yr)

        
        lo, hi = self.clamp_lnw
        w = lnw_hat_or_none.clamp(min=lo, max=hi).exp().reshape(-1)         
        a = w / (w.sum().clamp_min(1e-8))                                   
        b = torch.full((Yr.size(0),), 1.0 / max(1, Yr.size(0)),             
                       device=Yr.device, dtype=Yr.dtype)

        
        return self.sink(a, Yh, b, Yr)


class ReconstructionLoss_ot_geom(nn.Module):
    def __init__(self, sinkhorn: SamplesLoss,   #"SamplesLoss"
                 kappa1: float = 1.0,
                 lambda_T: float = 1.0,
                 lambda_I: float = 1.0,
                 use_uniform_w: bool = True):
        super().__init__()
        self.lambda_T = float(lambda_T)
        self.lambda_I = float(lambda_I)
        self.T = GeomOTLossXZ(sinkhorn, kappa1, use_uniform_w=use_uniform_w)
        self.I = GeomOTLossXZ(sinkhorn, kappa1, use_uniform_w=use_uniform_w)

    def forward(self,
                pred_T: Dict[str, torch.Tensor], 
                pred_I: Dict[str, torch.Tensor],
                real_T: Dict[str, torch.Tensor], 
                real_I: Dict[str, torch.Tensor],
                N0_T: Optional[int] = None, 
                N0_I: Optional[int] = None,
                return_dict: bool = False):
        LT = self.T(pred_T["x"], pred_T["z"], pred_T.get("lnw", None), real_T["x"], real_T["z"])
        LI = self.I(pred_I["x"], pred_I["z"], pred_I.get("lnw", None), real_I["x"], real_I["z"])
        loss = self.lambda_T * LT + self.lambda_I * LI
        if not return_dict:
            return loss
        return {"loss": loss, 
                "rec": float(loss.detach()),
                "rec_T": float(LT.detach()), 
                "rec_I": float(LI.detach())}


class GlobalMassPenalty(nn.Module):
    def __init__(self, kappa0: float = 1.0):
        super().__init__()
        self.kappa0 = float(kappa0)
    def forward(self, w_hat: torch.Tensor, target_rel_mass: float) -> torch.Tensor:
        return self.kappa0 * (w_hat.sum() - float(target_rel_mass)).abs()




class ReconstructionLoss_mass(nn.Module):
    def __init__(self, 
                 kappa0: float = 1.0,
                 lambda_T: float = 1.0,
                 lambda_I: float = 1.0,
                 clamp_lnw: Tuple[float, float] = (-20.0, 20.0),   
                 reduction: str = "mean"):                         
        super().__init__()
        self.lambda_T, self.lambda_I = float(lambda_T), float(lambda_I)
        self.kappa0 = float(kappa0)
        self.clamp_lnw = clamp_lnw
        self.reduction = reduction
        self._pen = GlobalMassPenalty(kappa0)

    @staticmethod
    def _rel_mass(real: Dict[str, torch.Tensor], N0: Optional[int | float]) -> float:
        if (N0 is None) or (N0 <= 0):
            raise ValueError("ReconstructionLoss_mass: N0 (the initial number of cells) needs to be provided for n_k / N0")
        return float(real["x"].shape[0]) / float(N0)

    def _one(self, lnw_hat: torch.Tensor, tgt_rel_mass: float) -> torch.Tensor:
        lo, hi = self.clamp_lnw
        w_hat = lnw_hat.clamp(min=lo, max=hi).exp()
        pred = w_hat.mean() if self.reduction == "mean" else w_hat.sum()
        return self._pen(pred, tgt_rel_mass)

    def forward(self,
                pred_T: Dict[str, torch.Tensor],  
                pred_I: Dict[str, torch.Tensor],  
                real_T: Dict[str, torch.Tensor],  
                real_I: Dict[str, torch.Tensor],  
                N0_T: Optional[int] = None,  
                N0_I: Optional[int] = None,  
                return_dict: bool = False):
        
        tgt_T = self._rel_mass(real_T, N0_T)
        tgt_I = self._rel_mass(real_I, N0_I)
        
        LT = self._one(pred_T["lnw"], tgt_T)
        LI = self._one(pred_I["lnw"], tgt_I)

        
        loss = self.lambda_T * LT + self.lambda_I * LI
        if not return_dict:
            return loss
        return {"loss": loss, 
                "mass": float(loss.detach()),
                "mass_T": float(LT.detach()), 
                "mass_I": float(LI.detach())}



class MassToDataLoss(torch.nn.Module):
    def __init__(self, mode: str = "l1", reduction: str = "mean"):
        super().__init__()
        self.mode = str(mode).lower()
        self.reduction = reduction

    def forward(self, w_sum: torch.Tensor, n_real: torch.Tensor) -> torch.Tensor:
        w_sum = w_sum.float()
        n_real = n_real.float().clamp_min(1.0).to(w_sum.device)
        if self.mode == "l1":
            err = (w_sum - n_real).abs()
        elif self.mode == "mse":
            err = (w_sum - n_real) ** 2
        else:  # "rel_mse"
            err = (w_sum - n_real) ** 2 / (n_real ** 2)
        return err.mean() if self.reduction == "mean" else err.sum()




class MacroVolumeLoss(nn.Module):
    def __init__(self,
                 lambda_T: float = 1.0,
                 lambda_I: float = 1.0,
                 use_immune: bool = False,
                 mode: str = "l1",
                 reduction: str = "mean",
                 eps: float = 1e-8):
        super().__init__()
        self.lambda_T = float(lambda_T)
        self.lambda_I = float(lambda_I)
        self.use_immune = bool(use_immune)
        self.mode = str(mode).lower()
        self.reduction = str(reduction).lower()
        self.eps = float(eps)
        if self.mode not in {"l1", "mse", "huber"}:
            raise ValueError(f"Unknown macro loss mode: {mode}")
        if self.reduction not in {"mean", "sum"}:
            raise ValueError(f"Unknown reduction: {reduction}")

    def _pointwise(self, pred: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
        pred = pred.reshape(-1).float()
        obs = obs.reshape(-1).float().to(pred.device)
        if pred.numel() != obs.numel():
            raise ValueError(f"MacroVolumeLoss shape mismatch: pred={pred.shape}, obs={obs.shape}")
        if self.mode == "l1":
            err = (pred - obs).abs()
        elif self.mode == "mse":
            err = (pred - obs).pow(2)
        else:
            err = torch.nn.functional.smooth_l1_loss(pred, obs, reduction="none")
        return err.mean() if self.reduction == "mean" else err.sum()

    def forward(self,
                pred_T: Optional[torch.Tensor] = None,
                obs_T: Optional[torch.Tensor] = None,
                pred_I: Optional[torch.Tensor] = None,
                obs_I: Optional[torch.Tensor] = None,
                return_dict: bool = False):
        zero = None
        LT = LI = None
        if (pred_T is not None) and (obs_T is not None):
            LT = self._pointwise(pred_T, obs_T)
            zero = LT.new_zeros(())
        if self.use_immune and (pred_I is not None) and (obs_I is not None):
            LI = self._pointwise(pred_I, obs_I)
            if zero is None:
                zero = LI.new_zeros(())
        if zero is None:
            raise ValueError("MacroVolumeLoss requires at least one available tumor/immune supervision sequence.")
        LT = zero if LT is None else LT
        LI = zero if LI is None else LI
        loss = self.lambda_T * LT + self.lambda_I * LI
        if not return_dict:
            return loss
        return {
            "loss": loss,
            "macro": float(loss.detach()),
            "macro_T": float(LT.detach()),
            "macro_I": float(LI.detach()),
        }



class PINN_FokkerPlanck_Loss(nn.Module):
    def __init__(self, mech: Mechanism,
                 norm: Literal["l2", "l1"] = "l2",
                 lambda_pinn: float = 1.0,
                 lambda_initial: float = 0.2,
                 kde_bw: float = 0.2,
                 which: Literal["z", "xz"] = "xz",
                 *,
                 time_kernel_bw: float = 0.0,   
                 time_kernel_max_refs: int = 2):
        super().__init__()
        assert norm in ("l1", "l2")
        assert which in ("z", "xz")
        self.mech = mech
        self.norm = norm
        self.lambda_pinn = float(lambda_pinn)
        self.lambda_initial = float(lambda_initial)
        self.kde_bw = float(kde_bw)
        self.which = which
        self.time_kernel_bw = float(time_kernel_bw)
        self.time_kernel_max_refs = int(time_kernel_max_refs)
        self._ref_by_time: Dict[str, Dict[float, Tuple[torch.Tensor, torch.Tensor]]] = {"T": {}, "I": {}}

    
    def add_reference_at_time(self, cell: Literal["T","I"], t_key: float,
                              X: torch.Tensor, Z: torch.Tensor):
        self._ref_by_time[cell][float(t_key)] = (X.detach(), Z.detach())

    def add_references_from_dict(self, cell: Literal["T","I"],
                                 ref_dict: Dict[float, Tuple[torch.Tensor, torch.Tensor]]):
        for tk, (X, Z) in ref_dict.items():
            self.add_reference_at_time(cell, tk, X, Z)

    
    @staticmethod
    def _div(F: torch.Tensor, var: torch.Tensor) -> torch.Tensor:
        out = 0.0
        for i in range(F.shape[1]):
            g = torch.autograd.grad(F[:, i].sum(), var, create_graph=True, retain_graph=True)[0]
            out += g[:, i:i+1]
        return out

    # ---------- s→ρ ----------
    def _rho_T_I(self, model: RUOTFisherNoVz, t, x, z) -> Tuple[torch.Tensor, torch.Tensor]:
        sT = model.sT(t, x, z); sI = model.sI(t, x, z)
        rho_T = rho_from_s(sT, model.Dz_T, True)
        rho_I = rho_from_s(sI, model.Dz_I, True)
        return rho_T, rho_I


    def _rho_true_from_refs(self, cell: Literal["T","I"],
                            t_ref: torch.Tensor, Yq: torch.Tensor) -> Optional[torch.Tensor]:
        table = self._ref_by_time[cell]
        if not table: 
            return None
        t_scalar = float(t_ref.mean().detach().cpu().item())
        keys = sorted(table.keys(), key=lambda k: abs(k - t_scalar))

        if self.time_kernel_bw <= 0.0:
            k = keys[0]
            Xref, Zref = table[k]
            Ys = torch.cat([Xref.to(Yq.device), Zref.to(Yq.device)], dim=1)
            with torch.no_grad():
                rho = density1(Yq, Ys, bandwidth=self.kde_bw).clamp_min(1e-12)
            return rho.detach()
        else:
            take = keys[:max(1, self.time_kernel_max_refs)]
            W, R = [], []
            for k in take:
                w = torch.exp(-0.5 * ((t_scalar - k) / self.time_kernel_bw) ** 2)
                Xref, Zref = table[k]
                Ys = torch.cat([Xref.to(Yq.device), Zref.to(Yq.device)], dim=1)
                with torch.no_grad():
                    r = density1(Yq, Ys, bandwidth=self.kde_bw).clamp_min(1e-12)
                W.append(w); R.append(r.detach())
            W = torch.tensor(W, device=Yq.device, dtype=Yq.dtype)
            W = (W / (W.sum() + 1e-12)).view(-1, 1)
            R = torch.stack(R, dim=0)            # (K,N,1)
            rho = (W.view(-1,1,1) * R).sum(0)
            #return (W.view(-1,1,1) * R).sum(0)
            return rho


    def _initial_loss_cell(self, model: RUOTFisherNoVz, 
                           cell: Literal["T","I"],
                           xq: Optional[torch.Tensor], 
                           zq: Optional[torch.Tensor],
                           t_ref: Optional[torch.Tensor]) -> torch.Tensor:
        if self.lambda_initial <= 0.0 or xq is None or zq is None:
            base = xq if xq is not None else (zq if zq is not None else None)
            return base.new_zeros(()) if base is not None else torch.tensor(0.0)
        

        if t_ref is None:
            t_ref = ensure_time(0.0, xq.size(0), xq.device, xq.dtype)

        
        Yq = torch.cat([xq, zq], dim=1)
        rho_true = self._rho_true_from_refs(cell, t_ref, Yq)
        if rho_true is None:
            return xq.new_zeros(())
        
        rho_pred = rho_from_s(
            model.sT(t_ref, xq, zq) if cell == "T" else model.sI(t_ref, xq, zq),
            model.Dz_T if cell == "T" else model.Dz_I, True
        )
        diff = rho_pred - rho_true
        return diff.abs().mean() if self.norm == "l1" else diff.pow(2).mean()

    
    @torch.enable_grad()
    def forward(self, model: RUOTFisherNoVz, 
                cell: Literal["T","I"],
                t: torch.Tensor, 
                x: torch.Tensor, 
                z: torch.Tensor,
                *, 
                which: Optional[Literal["z","xz"]] = None,
                direction: Literal["fwd","bwd"] = "fwd",
                x0: Optional[torch.Tensor] = None, z0: Optional[torch.Tensor] = None,
                t0: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        mode = which or self.which
        t = t.detach().requires_grad_(True)
        x = x.detach().requires_grad_(True)
        z = z.detach().requires_grad_(True)

        rho_T, rho_I = self._rho_T_I(model, t, x, z)
        rho = rho_T if cell == "T" else rho_I
        g_c = self.mech.g(cell, rho_T, rho_I)                  # (N,1)


        fb = model.fields(t, x, z, cell=cell, direction=direction, need_s=False)
        if mode == "z":
            div = self._div(fb["b_z"] * rho, z)
        else:
            div = self._div(fb["v_x"] * rho, x) + self._div(fb["b_z"] * rho, z)

        drho_dt = torch.autograd.grad(rho.sum(), t, create_graph=True)[0]
        R = drho_dt + div - g_c * rho
        loss_fp = (R.abs().mean() if self.norm == "l1" else R.pow(2).mean())

        loss_init = self._initial_loss_cell(model, cell, x0, z0, t0)
        total = self.lambda_pinn * loss_fp + self.lambda_initial * loss_init
        return total, {"FP": loss_fp.detach(), "loss_init": loss_init.detach()}




    @torch.enable_grad()
    def forward_both(self, model: RUOTFisherNoVz,
                     t_T: torch.Tensor, 
                     x_T: torch.Tensor, 
                     z_T: torch.Tensor,
                     t_I: torch.Tensor, 
                     x_I: torch.Tensor, 
                     z_I: torch.Tensor,
                     *, 
                     which: Optional[Literal["z","xz"]] = None,
                     direction: Literal["fwd","bwd"] = "fwd",
                     x0_T: Optional[torch.Tensor] = None, 
                     z0_T: Optional[torch.Tensor] = None, 
                     t0_T: Optional[torch.Tensor] = None,
                     x0_I: Optional[torch.Tensor] = None, 
                     z0_I: Optional[torch.Tensor] = None, 
                     t0_I: Optional[torch.Tensor] = None
                     ) -> Tuple[torch.Tensor, Dict[str, float]]:

        mode = which or self.which
        assert mode in ("z", "xz")

        # T
        loss_T, info_T = self.forward(model, "T", t_T, x_T, z_T,
                                      which=mode, direction=direction,
                                      x0=x0_T, z0=z0_T, t0=t0_T)
        # I
        loss_I, info_I = self.forward(model, "I", t_I, x_I, z_I,
                                      which=mode, direction=direction,
                                      x0=x0_I, z0=z0_I, t0=t0_I)

        total = 0.5 * (loss_T + loss_I)
        metrics = {
            "total_FP": float(0.5 * (info_T["FP"] + info_I["FP"])),
            "T_FP":     float(info_T["FP"]),
            "I_FP":     float(info_I["FP"]),
            "T_loss_init": float(info_T["loss_init"]),
            "I_loss_init": float(info_I["loss_init"]),
            "total_init":  float(0.5 * (info_T["loss_init"] + info_I["loss_init"])),
        }
        return total, metrics

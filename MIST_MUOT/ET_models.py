# -*- coding: utf-8 -*-



from __future__ import annotations
from typing import Dict, Literal, Tuple, Optional

import torch
import torch.nn as nn
import math


# ----------------------------------------------------------------------------
# 0. Mechanism parameters (dimensionless parameters used for g_T and g_I)
# ----------------------------------------------------------------------------

def _softplus_inv(y: float, eps: float = 1e-8) -> float:
    y = max(float(y), eps)
    return math.log(math.expm1(y))


def _sigmoid_inv(y: float, eps: float = 1e-8) -> float:
    y = min(max(float(y), eps), 1.0 - eps)
    return math.log(y / (1.0 - y))


class _ScalarParam(nn.Module):
    def __init__(self,
                 init_value: float,
                 *,
                 learn: bool = True,
                 constraint: str = "positive",
                 bounds: Optional[Tuple[float, float]] = None,
                 eps: float = 1e-8):
        super().__init__()
        self.learn = bool(learn)
        self.constraint = str(constraint).lower()
        self.bounds = bounds
        self.eps = float(eps)

        init_value = float(init_value)
        if self.constraint not in {"positive", "bounded"}:
            raise ValueError(f"Unknown constraint: {constraint}")

        if self.constraint == "bounded":
            if bounds is None:
                raise ValueError("constraint='bounded': bounds=(lo, hi)")
            lo, hi = float(bounds[0]), float(bounds[1])
            if not (hi > lo):
                raise ValueError(f"Invalid bounds: {bounds}")
            init_value = min(max(init_value, lo + self.eps), hi - self.eps)
            frac = (init_value - lo) / (hi - lo)
            raw0 = _sigmoid_inv(frac, eps=self.eps)
        else:
            init_value = max(init_value, self.eps)
            raw0 = _softplus_inv(init_value, eps=self.eps)

        if self.learn:
            self.raw = nn.Parameter(torch.tensor(raw0, dtype=torch.float32))
        else:
            self.register_buffer("fixed", torch.tensor(init_value, dtype=torch.float32))

    @property
    def value(self) -> torch.Tensor:
        if not self.learn:
            return self.fixed
        if self.constraint == "bounded":
            lo, hi = self.bounds
            sig = torch.sigmoid(self.raw)
            return torch.as_tensor(lo, device=sig.device, dtype=sig.dtype)+(torch.as_tensor(hi - lo, device=sig.device, dtype=sig.dtype) * sig)
        return torch.nn.functional.softplus(self.raw) + self.eps

    def extra_repr(self) -> str:
        return f"learn={self.learn}, constraint={self.constraint}, bounds={self.bounds}"


class Mechanism(nn.Module):
    DEFAULT_BOUNDS = {
        "lambda_T": (1e-4, 10.0),
        "K":        (1e-3, 20.0),
        "k":        (1e-4, 10.0),

        # NEW: tumor-induced immune suppression
        "m":        (1e-6, 10.0),
        "alpha":    (1e-4, 10.0),
        "h":        (1e-4, 200.0),
        "delta_I":  (1e-4, 10.0),
    }

    def __init__(self,
                 *,
                 init_lambda_T: float = 0.28,
                 init_K: float = 1.0,
                 init_k: float = 0.2,
                 init_sigma_I: float = 0.3,
                 init_alpha: float = 0.25,
                 init_h: float = 0.2,
                 # NEW
                 init_m: float = 0.05,
                 init_delta_I: float = 0.5,
                 learn_lambda_T: bool = True,
                 learn_K: bool = False,
                 learn_k: bool = True,
                 learn_sigma_I: bool = False,
                 learn_alpha: bool = False,
                 learn_h: bool = False,
                 # NEW
                 learn_m: bool = False,
                 learn_delta_I: bool = False,
                 constraint: str = "positive",
                 param_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
                 eps: float = 1e-8):
        super().__init__()
        self.constraint = str(constraint).lower()
        bounds = dict(self.DEFAULT_BOUNDS)
        if param_bounds is not None:
            bounds.update(param_bounds)
        self.param_bounds = bounds
        self.eps = float(eps)

        self.lambda_T_param = _ScalarParam(init_lambda_T, learn=learn_lambda_T,
                                           constraint=self.constraint, bounds=bounds.get("lambda_T"), eps=eps)
        self.K_param        = _ScalarParam(init_K, learn=learn_K,
                                           constraint=self.constraint, bounds=bounds.get("K"), eps=eps)
        self.k_param        = _ScalarParam(init_k, learn=learn_k,
                                           constraint=self.constraint, bounds=bounds.get("k"), eps=eps)
        self.sigma_I_param  = _ScalarParam(init_sigma_I, learn=learn_sigma_I,
                                           constraint=self.constraint, bounds=bounds.get("sigma_I"), eps=eps)
        self.alpha_param    = _ScalarParam(init_alpha, learn=learn_alpha,
                                           constraint=self.constraint, bounds=bounds.get("alpha"), eps=eps)
        self.h_param        = _ScalarParam(init_h, learn=learn_h,
                                           constraint=self.constraint, bounds=bounds.get("h"), eps=eps)
        self.m_param        = _ScalarParam( init_m,learn=learn_m,
                                            constraint=self.constraint,bounds=bounds.get("m"),eps=eps,)
        self.delta_I_param  = _ScalarParam(init_delta_I, learn=learn_delta_I,
                                           constraint=self.constraint, bounds=bounds.get("delta_I"), eps=eps)
        
    @property
    def lambda_T(self) -> torch.Tensor:
        return self.lambda_T_param.value

    @property
    def K(self) -> torch.Tensor:
        return self.K_param.value

    @property
    def k(self) -> torch.Tensor:
        return self.k_param.value

    @property
    def sigma_I(self) -> torch.Tensor:
        return self.sigma_I_param.value

    @property
    def alpha(self) -> torch.Tensor:
        return self.alpha_param.value

    @property
    def h(self) -> torch.Tensor:
        return self.h_param.value

    @property
    def m(self) -> torch.Tensor:
        return self.m_param.value

    @property
    def delta_I(self) -> torch.Tensor:
        return self.delta_I_param.value

    def get_values_dict(self, detach: bool = False) -> Dict[str, torch.Tensor]:
        vals = {
            "lambda_T": self.lambda_T,
            "K": self.K,
            "k": self.k,
            "sigma_I": self.sigma_I,
            "alpha": self.alpha,
            "h": self.h,
            "m": self.m,
            "delta_I": self.delta_I,
        }
        if detach:
            return {k: v.detach().clone() for k, v in vals.items()}
        return vals

    def g_T(self, rho_T: torch.Tensor, rho_I: torch.Tensor) -> torch.Tensor:
        rho_T = rho_T.clamp_min(0.0)
        rho_I = rho_I.clamp_min(0.0)
        return self.lambda_T * (1.0 - rho_T / self.K.clamp_min(self.eps)) - self.k * rho_I

    def g_I(self, rho_T: torch.Tensor, rho_I: torch.Tensor) -> torch.Tensor:
        # rho_T = rho_T.clamp_min(0.0)
        rho_T = rho_T.clamp_min(0.0)
        rho_I = rho_I.clamp_min(0.0)
        activation = (self.alpha* rho_T/ (self.h.clamp_min(self.eps)+ rho_T))
        tumor_suppression = ( self.m * rho_T)
        # recruitment = self.sigma_I + self.alpha * rho_T / (self.h.clamp_min(self.eps) + rho_T)
        return (self.sigma_I+ activation- tumor_suppression- self.delta_I)

    def g(self, cell: Literal["T", "I"], rho_T: torch.Tensor, rho_I: torch.Tensor) -> torch.Tensor:
        return self.g_T(rho_T, rho_I) if cell == "T" else self.g_I(rho_T, rho_I)

# ----------------------------------------------------------------------------
# 1.Basic Network and Tools
# ----------------------------------------------------------------------------

def _act(name: str) -> nn.Module:
    name = name.lower()
    if name == "tanh":      return nn.Tanh()
    if name == "relu":      return nn.ReLU()
    if name == "elu":       return nn.ELU()
    if name == "leakyrelu": return nn.LeakyReLU()
    raise ValueError(f"Unknown activation: {name}")

class MLP(nn.Module):
    def __init__(self, in_dim: int, out_dim: int,
                 hidden: int = 256, n_hiddens: int = 3,
                 activation: str = "Tanh"):
        super().__init__()
        act = _act(activation)
        layers, last = [], in_dim
        for _ in range(n_hiddens):
            layers += [nn.Linear(last, hidden), act]
            last = hidden
        self.backbone = nn.Sequential(*layers)
        self.out = nn.Linear(last, out_dim)
        nn.init.xavier_uniform_(self.out.weight, gain=0.01)
        nn.init.zeros_(self.out.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.backbone(x) if len(self.backbone) else x
        return self.out(h)

def _ensure_time(t: torch.Tensor, N: int) -> torch.Tensor:
    if t.dim() == 0: t = t[None]
    if t.dim() == 1: t = t[:, None]
    if t.shape[0] == 1 and N > 1: t = t.expand(N, 1)
    return t

# ===========================================================
# 2. Three subnets:：v_{c,x}, b_{c,z}, s_c
# ===========================================================

class VXNet(nn.Module):
    """ velocity: v_{c,x}(x,z,t) ∈ R^d """
    def __init__(self, dim_x: int, hidden: int = 256, n_hiddens: int = 3,
                 activation: str = "Tanh"):
        super().__init__()
        self.net = MLP(in_dim=dim_x + 2 + 1, out_dim=dim_x,
                       hidden=hidden, n_hiddens=n_hiddens, activation=activation)

    def forward(self, t: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]; t = _ensure_time(t, N)
        return self.net(torch.cat([x, z, t], dim=1))  # (N, d)

class BZNet(nn.Module):
    def __init__(self, dim_x: int, hidden: int = 256, n_hiddens: int = 3,
                 activation: str = "Tanh"):
        super().__init__()
        self.net = MLP(in_dim=dim_x + 2 + 1, out_dim=2,
                       hidden=hidden, n_hiddens=n_hiddens, activation=activation)

    def forward(self, t: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]; t = _ensure_time(t, N)
        return self.net(torch.cat([x, z, t], dim=1))  # (N, 2)



class SNet(nn.Module):
    def __init__(self, dim_x: int, hidden: int = 256, n_hiddens: int = 3,
                 activation: str = "Tanh"):
        super().__init__()
        self.net = MLP(in_dim=dim_x + 2 + 1, out_dim=1,
                       hidden=hidden, n_hiddens=n_hiddens, activation=activation)

    def forward(self, t: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]; t = _ensure_time(t, N)
        return self.net(torch.cat([x, z, t], dim=1))  # (N, 1)

# ----------------------------------------------------------------------------
# 3. s ↔ ρ AND  ∇_z log(ρ D)
# ----------------------------------------------------------------------------

@torch.jit.script
def rho_from_s(s: torch.Tensor, Dz_scalar: torch.Tensor, use_half_in_s: bool) -> torch.Tensor:
    gamma = 2.0 if use_half_in_s else 1.0
    Dz = Dz_scalar.view(-1, 1) if Dz_scalar.dim() <= 1 else Dz_scalar
    return torch.exp(gamma * s) / Dz

def grad_log_rhoD_wrt_z(s: torch.Tensor, z: torch.Tensor, use_half_in_s: bool) -> torch.Tensor:
    if not z.requires_grad:
        raise RuntimeError("The expression ∇_z s can be calculated only after applying z.requires_grad_(True).")
    grad_s = torch.autograd.grad(outputs=s.sum(), inputs=z,
                                 create_graph=True, retain_graph=True)[0]  # (N,2)
    factor = 2.0 if use_half_in_s else 1.0
    return factor * grad_s




# ----------------------------------------------------------------------------
# 4. Top-level packaging: Two types of cells + isotropic D_z (shared; log parameterization)
#     Here we achieve "single model + bidirectional": two sets of v_x and b_z for forward/backward; s and D are shared
# ----------------------------------------------------------------------------

class RUOTFisherNoVz(nn.Module):
    def __init__(self, dim_x: int, 
                 hidden: int = 256, 
                 n_hiddens: int = 3,
                 activation: str = "Tanh",
                 use_half_in_s: bool = True,   
                 Dz_T_init: float = 1.0, 
                 Dz_I_init: float = 1.0,
                 learn_Dz_T: bool = False, 
                 learn_Dz_I: bool = False):
        super().__init__()

        self.dim_x = int(dim_x)
        self.hidden = int(hidden)
        self.n_hiddens = int(n_hiddens)
        self.activation = str(activation)
        self.Dz_T_init = float(Dz_T_init)
        self.Dz_I_init = float(Dz_I_init)
        self.learn_Dz_T = bool(learn_Dz_T)
        self.learn_Dz_I = bool(learn_Dz_I)

        if use_half_in_s is not True:
            raise ValueError("This implementation fixes s = 1/2 · log(ρD)，please set use_half_in_s=True.")
        self.use_half_in_s = True

        
        self.vTx_fwd = VXNet(dim_x, hidden, n_hiddens, activation)
        self.bTz_fwd = BZNet(dim_x, hidden, n_hiddens, activation)
        self.vTx_bwd = VXNet(dim_x, hidden, n_hiddens, activation)
        self.bTz_bwd = BZNet(dim_x, hidden, n_hiddens, activation)
        self.sT      = SNet (dim_x, hidden, n_hiddens, activation)

        
        self.vIx_fwd = VXNet(dim_x, hidden, n_hiddens, activation)
        self.bIz_fwd = BZNet(dim_x, hidden, n_hiddens, activation)
        self.vIx_bwd = VXNet(dim_x, hidden, n_hiddens, activation)
        self.bIz_bwd = BZNet(dim_x, hidden, n_hiddens, activation)
        self.sI      = SNet (dim_x, hidden, n_hiddens, activation)

       
        DzT_log = torch.tensor(float(Dz_T_init)).log()
        DzI_log = torch.tensor(float(Dz_I_init)).log()
        self.logDz_T = nn.Parameter(DzT_log, requires_grad=learn_Dz_T)
        self.logDz_I = nn.Parameter(DzI_log, requires_grad=learn_Dz_I)

        
        self.vTx = self.vTx_fwd
        self.bTz = self.bTz_fwd
        self.vIx = self.vIx_fwd
        self.bIz = self.bIz_fwd

    
    @property
    def Dz_T(self) -> torch.Tensor:  # (1,)
        return self.logDz_T.exp()

    @property
    def Dz_I(self) -> torch.Tensor:  # (1,)
        return self.logDz_I.exp()

    
    def fields(self,
               t: torch.Tensor, 
               x: torch.Tensor, 
               z: torch.Tensor,
               cell: Literal["T","I"], 
               direction: Literal["fwd","bwd"] = "fwd",
               need_s: bool = True) -> Dict[str, torch.Tensor]:

        if cell == "T":
            if direction == "fwd":
                v_x = self.vTx_fwd(t, x, z); b_z = self.bTz_fwd(t, x, z)
            else:
                v_x = self.vTx_bwd(t, x, z); b_z = self.bTz_bwd(t, x, z)
            Dz = self.Dz_T
            s  = self.sT(t, x, z) if need_s else None
        else:
            if direction == "fwd":
                v_x = self.vIx_fwd(t, x, z); b_z = self.bIz_fwd(t, x, z)
            else:
                v_x = self.vIx_bwd(t, x, z); b_z = self.bIz_bwd(t, x, z)
            Dz = self.Dz_I
            s  = self.sI(t, x, z) if need_s else None

        out = {"v_x": v_x, "b_z": b_z, "Dz": Dz}
        if need_s: out["s"] = s
        return out

    
    def rho_from_s_one(self, cell: Literal["T", "I"], s: torch.Tensor) -> torch.Tensor:
        Dz = self.Dz_T if cell == "T" else self.Dz_I
        return rho_from_s(s, Dz, True)

    
    def grad_log_rhoD_one(self, s: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        return grad_log_rhoD_wrt_z(s, z, True)
    
    
    def model_cfg(self) -> Dict[str, object]:
        return {
            "dim_x": self.dim_x,
            "hidden": self.hidden,
            "n_hiddens": self.n_hiddens,
            "activation": self.activation,
            "Dz_T_init": self.Dz_T_init,
            "Dz_I_init": self.Dz_I_init,
            "learn_Dz_T": self.learn_Dz_T,
            "learn_Dz_I": self.learn_Dz_I,
            "use_half_in_s": self.use_half_in_s,
        }




# ============================================================================
# 5. Right-hand side of Neural ODE (3 types)
#   Note: The following ODEs all have the `direction='fwd'` parameter added (default is forward)
#          This way, the old code can still run without modification; pass 'bwd' when using bidirectional mode
# ============================================================================

class ODEFuncX(nn.Module):
    def __init__(self, model: RUOTFisherNoVz, cell: Literal["T","I"],
                 z_context: torch.Tensor, direction: Literal["fwd","bwd"] = "fwd"):
        super().__init__()
        self.model, self.cell, self.direction = model, cell, direction
        self.register_buffer("z_ctx", z_context.detach())

    def forward(self, t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        z_ctx = self.z_ctx
        if z_ctx.shape[0] == 1 and x.shape[0] > 1:
            z_ctx = z_ctx.expand(x.shape[0], -1)
        return self.model.fields(t, x, z_ctx, self.cell, self.direction, need_s=False)["v_x"]

class ODEFuncZ(nn.Module):
    def __init__(self, model: RUOTFisherNoVz, cell: Literal["T","I"],
                 x_context: torch.Tensor, direction: Literal["fwd","bwd"] = "fwd"):
        super().__init__()
        self.model, self.cell, self.direction = model, cell, direction
        self.register_buffer("x_ctx", x_context.detach())

    def forward(self, t: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        x_ctx = self.x_ctx
        if x_ctx.shape[0] == 1 and z.shape[0] > 1:
            x_ctx = x_ctx.expand(z.shape[0], -1)
        return self.model.fields(t, x_ctx, z, self.cell, self.direction, need_s=False)["b_z"]





class ODEFuncXZLNW(nn.Module):
    def __init__(self, model: RUOTFisherNoVz, mech: Mechanism,
                 cell: Literal["T", "I"], direction: Literal["fwd","bwd"] = "fwd"):
        super().__init__()
        self.model, self.mech, self.cell, self.direction = model, mech, cell, direction

    def forward(self, t: torch.Tensor,
                state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor]):
        x, z, lnw = state

        # 取当前方向的 v_x/b_z
        fb = self.model.fields(t, x, z, self.cell, self.direction, need_s=False)
        v_x, b_z = fb["v_x"], fb["b_z"]

        # s_T/s_I → ρ_T/ρ_I（用于 g_c）
        s_T = self.model.sT(t, x, z)
        s_I = self.model.sI(t, x, z)
        rho_T = self.model.rho_from_s_one("T", s_T)
        rho_I = self.model.rho_from_s_one("I", s_I)

        g_c = self.mech.g(self.cell, rho_T, rho_I)  # (N,1)
        dlnw = g_c

        return v_x, b_z, dlnw




class S2Net(nn.Module):
    def __init__(self, dim_x: int, hidden: int = 256, n_hiddens: int = 3, activation: str = "Tanh"):
        super().__init__()
        self.dim_x = int(dim_x)
        self.hidden = int(hidden)
        self.n_hiddens = int(n_hiddens)
        self.activation = str(activation)

        self.net = MLP(
            in_dim=self.dim_x + 2 + 1,
            out_dim=1,
            hidden=self.hidden,
            n_hiddens=self.n_hiddens,
            activation=self.activation
        )

    def forward(self, t: torch.Tensor, x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        N = x.shape[0]
        t = _ensure_time(t, N)
        return self.net(torch.cat([x, z, t], dim=1))

    def model_cfg(self) -> Dict[str, object]:
        return {
            "dim_x": self.dim_x,
            "hidden": self.hidden,
            "n_hiddens": self.n_hiddens,
            "activation": self.activation,
        }





class ODEFuncXZLNW_M(nn.Module):
    def __init__(self,
                 model: RUOTFisherNoVz,
                 mech: Mechanism,
                 cell: Literal["T", "I"],
                 direction: Literal["fwd","bwd"] = "fwd",
                 s_T_ext: Optional[nn.Module] = None,
                 s_I_ext: Optional[nn.Module] = None,
                 use_fisher_terms: bool = True,
                 ext_use_half_in_s: Optional[bool] = None,
                 alpha_g_T: float = 0.0,
                 alpha_g_I: float = 0.0,
                 psi_g: str = "quad"):
        super().__init__()
        self.model, self.mech, self.cell = model, mech, cell
        self.direction = direction
        self.s_T_ext, self.s_I_ext = s_T_ext, s_I_ext
        self.use_fisher_terms = use_fisher_terms
        if ext_use_half_in_s is False:
            raise ValueError("The external s must satisfy the condition s = 1/2 · log(ρD).")
        self.ext_use_half_in_s = True
        self.alpha_g = float(alpha_g_T if cell == "T" else alpha_g_I)
        self.psi_g_type = (psi_g or "none").lower()

    def _psi_g(self, g: torch.Tensor) -> torch.Tensor:
        t = self.psi_g_type
        if t == "none": return torch.zeros_like(g)
        if t == "quad": return g.pow(2)
        if t == "abs":  return g.abs()
        if t == "huber":
            return torch.nn.functional.smooth_l1_loss(g, torch.zeros_like(g), reduction="none")
        raise ValueError(f"Unknown psi_g type: {self.psi_g_type}")

    def _fisher_like_terms(self, t: torch.Tensor, x: torch.Tensor, z: torch.Tensor,
                           b_z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.use_fisher_terms:
            zero = torch.zeros(x.size(0), 1, device=x.device, dtype=x.dtype)
            return zero, zero

        
        if self.cell == "T":
            s_net = self.s_T_ext if self.s_T_ext is not None else self.model.sT
            Dz = self.model.Dz_T
        else:
            s_net = self.s_I_ext if self.s_I_ext is not None else self.model.sI
            Dz = self.model.Dz_I

        if not z.requires_grad:
            z = z.detach().requires_grad_(True)

        s = s_net(t, x, z)                                # (N,1)
        grad_log = grad_log_rhoD_wrt_z(s, z, True)        # = 2∇_z s
        Dz = Dz.view(1, 1).to(grad_log)
        Dgrad = grad_log * Dz                              # (N,2)

        fisher_term = 0.125 * Dgrad.pow(2).sum(dim=1, keepdim=True)
        cross_term  = 0.5   * (b_z * Dgrad).sum(dim=1, keepdim=True)
        return fisher_term, cross_term

    def forward(self, t: torch.Tensor,
                state: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]):
        x, z, lnw, m = state

        
        fb = self.model.fields(t, x, z, self.cell, self.direction, need_s=False)
        v_x, b_z = fb["v_x"], fb["b_z"]

        
        s_T_int = self.model.sT(t, x, z)
        s_I_int = self.model.sI(t, x, z)
        rho_T = rho_from_s(s_T_int, self.model.Dz_T, self.model.use_half_in_s)
        rho_I = rho_from_s(s_I_int, self.model.Dz_I, self.model.use_half_in_s)
        g_c   = self.mech.g(self.cell, rho_T, rho_I)      # (N,1)
        dlnw  = g_c

        
        base = 0.5 * (v_x.pow(2).sum(dim=1, keepdim=True) +
                      b_z.pow(2).sum(dim=1, keepdim=True))
        fisher_term, cross_term = self._fisher_like_terms(t, x, z, b_z)
        psi_term = self.alpha_g * self._psi_g(g_c)
        integrand = base + fisher_term + cross_term + psi_term  # (N,1)

        # dm/dt = I_energy * w(t)；w=exp(lnw)
        dm = integrand * torch.exp(lnw)

        return v_x, b_z, dlnw, dm

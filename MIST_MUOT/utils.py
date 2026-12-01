# -*- coding: utf-8 -*-
from __future__ import annotations
import math
import torch
from typing import Tuple
import numpy as np
import ot as pot
from functools import partial
import warnings
from typing import Optional



_FIXED_GRID_METHODS = {"euler", "midpoint", "rk4"}

def make_ode_options_for_interval(tt, method="rk4", max_step=0.05):
    if method not in _FIXED_GRID_METHODS:
        return None

    if max_step is None:
        return None

    t0 = tt[0]
    t1 = tt[-1]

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
        return {"step_size": float(max_step)}

    n_steps = max(1, int(math.ceil(dt / float(max_step))))
    step_size = dt / n_steps

    return {"step_size": float(step_size)}







def ensure_time(t, N: int, device: Optional[torch.device | str] = None, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
    if not torch.is_tensor(t):
        t = torch.tensor(t, device=device, dtype=dtype if dtype is not None else torch.float32)
    else:
        if device is not None:
            t = t.to(device)
        if dtype is not None:
            t = t.to(dtype)

    if t.dim() == 0:
        t = t[None]
    if t.dim() == 1:
        t = t[:, None]
    if t.size(0) == 1 and N > 1:
        t = t.expand(N, 1)
    return t



def normalize_times(times,
                    t_ref: Optional[float] = None,
                    t_scale: Optional[float] = None,
                    eps: float = 1e-12):

    times = torch.as_tensor(times, dtype=torch.float32)
    if times.numel() == 0:
        if t_ref is None:
            t_ref = 0.0
        if t_scale is None:
            t_scale = 1.0
        return times, float(t_ref), float(t_scale)
    if t_ref is None:
        t_ref = float(times.min().item())
    if t_scale is None:
        t_scale = float((times.max() - t_ref).item())
    t_scale = max(float(t_scale), eps)
    return (times - float(t_ref)) / t_scale, float(t_ref), float(t_scale)


def relative_series(values, start_value: Optional[torch.Tensor | float] = None, eps: float = 1e-12) -> torch.Tensor:
    values = torch.as_tensor(values, dtype=torch.float32).reshape(-1)
    if values.numel() == 0:
        return values
    if start_value is None:
        start = values[0]
    else:
        start = torch.as_tensor(start_value, dtype=values.dtype, device=values.device).reshape(() )
    return values / start.clamp_min(eps)


def select_times_in_interval(times,
                             t0: float,
                             t1: float,
                             *,
                             include_left: bool = False,
                             include_right: bool = True,
                             atol: float = 1e-8) -> torch.Tensor:
    times = torch.as_tensor(times, dtype=torch.float32).reshape(-1)
    lo, hi = float(t0), float(t1)
    if hi >= lo:
        left_ok = (times >= lo - atol) if include_left else (times > lo + atol)
        right_ok = (times <= hi + atol) if include_right else (times < hi - atol)
    else:
        left_ok = (times <= lo + atol) if include_left else (times < lo - atol)
        right_ok = (times >= hi - atol) if include_right else (times > hi + atol)
    return left_ok & right_ok



# ----------------------------- Divergence / trace of Jacobian --------------------------------
def _trace_df_dy(f: torch.Tensor, y: torch.Tensor) -> torch.Tensor:

    assert f.dim() == 2 and y.dim() == 2, "f, y 必须是 (N, D)"
    N, D = f.shape
    assert y.shape[1] == D, "f 的输出维度必须与 y 的维度相同，才能取散度"
    out = []
    for d in range(D):
         # 对第 d 个输出分量求对 y 的梯度，再取对角项
        grad_fd = torch.autograd.grad(
            outputs=f[:, d].sum(), inputs=y,
            create_graph=True, retain_graph=True
        )[0]                                  # (N, D)
        out.append(grad_fd[:, d:d+1])         # 取对角项 ∂f_d/∂y_d
    return torch.cat(out, dim=1).sum(dim=1)   # (N,)

def trace_df_dx(f: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return _trace_df_dy(f, x)

def trace_df_dz(f: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    return _trace_df_dy(f, z)

# ------------------------------- KDE / Gaussian Mixture --------------------------------
def density1(Y: torch.Tensor, Y_ref: torch.Tensor, bandwidth: float = 0.2, **kwargs) -> torch.Tensor:

    if 'bw' in kwargs and kwargs['bw'] is not None:
        bandwidth = kwargs['bw']

    Y = Y.float()
    Y_ref = Y_ref.float()
    N, D = Y.size(0), Y.size(1)
    #M = Y_ref.size(0)
    sigma2 = float(bandwidth) ** 2
    
    d2 = torch.cdist(Y, Y_ref).pow(2) if Y.size(0) and Y_ref.size(0) else torch.zeros((N,1), device=Y.device)
    
    norm = (2.0 * math.pi * sigma2) ** (-0.5 * D)
    K = torch.exp(-0.5 * d2 / sigma2)               # (N, M)
    dens = norm * K.mean(dim=1, keepdim=True) if K.numel() else torch.full((N,1), 1e-12, device=Y.device)       
    return dens.clamp(min=1e-12)                    


class OTPlanSampler:

    def __init__(
        self,
        method: str,
        reg: float = 0.05,
        reg_m: float = 1.0,
        normalize_cost: bool = False,
        warn: bool = True,
    ) -> None:
        if method == "exact":
            self.ot_fn = pot.emd
        elif method == "sinkhorn":
            self.ot_fn = partial(pot.sinkhorn, reg=reg)
        elif method == "unbalanced":
            self.ot_fn = partial(pot.unbalanced.sinkhorn_knopp_unbalanced, reg=reg, reg_m=reg_m)
        elif method == "partial":
            self.ot_fn = partial(pot.partial.entropic_partial_wasserstein, reg=reg)
        else:
            raise ValueError(f"Unknown method: {method}")
        self.reg = reg
        self.reg_m = reg_m
        self.normalize_cost = normalize_cost
        self.warn = warn

    @torch.no_grad()
    def get_map(self, x0: torch.Tensor, x1: torch.Tensor) -> np.ndarray:
        a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])
        if x0.dim() > 2:
            x0 = x0.reshape(x0.shape[0], -1)
        if x1.dim() > 2:
            x1 = x1.reshape(x1.shape[0], -1)

        M = torch.cdist(x0, x1) ** 2  # (n0, n1)
        if self.normalize_cost:
            M = M / (M.max() + 1e-12)

        pi = self.ot_fn(a, b, M.detach().cpu().numpy())

        if not np.all(np.isfinite(pi)) or abs(pi.sum()) < 1e-12:
            if self.warn:
                warnings.warn("OT plan has numerical issues; falling back to uniform plan.")
            pi = np.ones_like(pi) / pi.size
        return pi

    @staticmethod
    def sample_map(pi: np.ndarray, batch_size: int, replace: bool = True):
        p = pi.flatten().astype(np.float64)
        p = p / p.sum()
        choices = np.random.choice(pi.size, p=p, size=batch_size, replace=replace)
        return np.divmod(choices, pi.shape[1])  # (i_idx, j_idx)

    @torch.no_grad()
    def sample_plan(self, x0: torch.Tensor, x1: torch.Tensor, replace: bool = True):
        pi = self.get_map(x0, x1)
        i, j = self.sample_map(pi, x0.shape[0], replace=replace)
        return x0[i], x1[j]

    @torch.no_grad()
    def sample_plan_with_labels(
        self,
        x0: torch.Tensor,
        x1: torch.Tensor,
        y0: Optional[torch.Tensor] = None,
        y1: Optional[torch.Tensor] = None,
        replace: bool = True,
    ):
        pi = self.get_map(x0, x1)
        i, j = self.sample_map(pi, x0.shape[0], replace=replace)
        return (
            x0[i],
            x1[j],
            (y0[i] if y0 is not None else None),
            (y1[j] if y1 is not None else None),
        )

    @torch.no_grad()
    def sample_trajectory(self, X: torch.Tensor) -> np.ndarray:
        assert X.dim() == 3, "X must be (N, T, D)"
        T = X.shape[1]
        pis = [self.get_map(X[:, t], X[:, t + 1]) for t in range(T - 1)]

        
        indices = [np.arange(X.shape[0])]
        for pi in pis:
            j = []
            for i in indices[-1]:
                row = pi[i]
                row = row / (row.sum() + 1e-12)
                j.append(np.random.choice(pi.shape[1], p=row))
            indices.append(np.array(j))

        
        seq = [X[:, t][indices[t]] for t in range(T)]
        return np.stack([s.cpu().numpy() for s in seq], axis=1)


def wasserstein(
    x0: torch.Tensor,
    x1: torch.Tensor,
    method: Optional[str] = None,  # 'exact' / 'sinkhorn'
    reg: float = 0.05,
    power: int = 2,
) -> float:
    assert power in (1, 2)
    ot_fn = pot.emd2 if (method in (None, "exact")) else partial(pot.sinkhorn2, reg=reg)
    a, b = pot.unif(x0.shape[0]), pot.unif(x1.shape[0])

    if x0.dim() > 2:
        x0 = x0.reshape(x0.shape[0], -1)
    if x1.dim() > 2:
        x1 = x1.reshape(x1.shape[0], -1)
    M = torch.cdist(x0, x1)
    M = M**2 if power == 2 else M
    ret = ot_fn(a, b, M.detach().cpu().numpy(), numItermax=int(1e7))
    return math.sqrt(ret) if power == 2 else ret

# -*- coding: utf-8 -*-

from __future__ import annotations
from typing import Sequence, Mapping, Optional, Dict, Tuple, List, Union
import os
import numpy as np
import torch
from pathlib import Path
import numpy as np
import pandas as pd

try:
    import pandas as pd  # type: ignore
except Exception:  # pragma: no cover
    pd = None  # noqa: N816

# matplotlib / seaborn
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.cm import get_cmap
from matplotlib.colors import to_rgba
#from utils import make_ode_options_for_interval
try:
    from .utils import make_ode_options_for_interval
except ImportError:
    from utils import make_ode_options_for_interval
try:
    import seaborn as sns  # type: ignore
    _HAS_SNS = True
except Exception:  # pragma: no cover
    _HAS_SNS = False


try:
    import constants as C  
    _IMGS_DIR = getattr(C, "IMGS_DIR", os.path.join(os.getcwd(), "imgs"))
except Exception:  # pragma: no cover
    _IMGS_DIR = os.path.join(os.getcwd(), "imgs")


try:
    from MIST_MUOT.ET_train import (
        _integrate_recons_to_times,
        _relative_mass_from_lnw_traj,
    )
except Exception:
    from .ET_train import (
        _integrate_recons_to_times,
        _relative_mass_from_lnw_traj,
    )
try:
    from MIST_MUOT.ET_train import _integrate_one_step_recons as _integrate_one_step_recons
except Exception:
    import torch
    from torchdiffeq import odeint
    try:
        from MIST_MUOT.ET_models import ODEFuncXZLNW
    except Exception:
        from .ET_models import ODEFuncXZLNW  

    def _to_tt(t0, t1, device, dtype):
        t0v = torch.as_tensor(t0, device=device, dtype=dtype).reshape(())
        t1v = torch.as_tensor(t1, device=device, dtype=dtype).reshape(())
        return torch.stack([t0v, t1v], 0)

    def _integrate_one_step_recons(
        model, mech, cell, x0, z0, t0, t1, *, direction='fwd', method='rk4', step_size=None
    ):
        N = x0.size(0); device, dtype = x0.device, x0.dtype
        tt = _to_tt(t0, t1, device, dtype)
        lnw0 = torch.zeros(N, 1, device=device, dtype=dtype)
        func = ODEFuncXZLNW(model, mech, cell, direction=direction)
        opts = make_ode_options_for_interval(tt, method=method, max_step=step_size)
        try:
            xs, zs, lnws = odeint(func, (x0, z0, lnw0), tt, method=method, options=opts)
            x1, z1, lnw1 = xs[-1], zs[-1], lnws[-1]
        except TypeError:
            xs, zs = odeint(func, (x0, z0), tt, method=method, options=opts)
            x1, z1 = xs[-1], zs[-1]
            lnw1 = x1.new_zeros((x1.size(0), 1))
        return {"x": x1, "z": z1, "lnw": lnw1}


def time_key(t: float) -> str:
    if abs(t - round(t)) < 1e-9:
        return str(int(round(t)))
    s = f"{t:.3f}".rstrip("0").rstrip(".")
    return s.replace(".", "p").replace("-", "m")


def _to_np(a) -> np.ndarray:
    if a is None:
        return a
    if isinstance(a, np.ndarray):
        return a
    if torch.is_tensor(a):
        return a.detach().cpu().numpy()
    return np.asarray(a)


def _ensure_dir(p: str) -> str:
    os.makedirs(p, exist_ok=True)
    return p


def _axis3d(ax: mpl.axes.Axes) -> bool:
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    return hasattr(ax, "plot_trisurf") or (getattr(ax, "name", "") == "3d")


def plot_losses(
    step_losses: Optional[Sequence[float]] = None,
    batch_losses: Optional[Sequence[float]] = None,
    epoch_losses: Optional[Sequence[float]] = None,
    *,
    titles: Tuple[str, str, str] = ("Step Loss", "Batch Loss", "Epoch Loss"),
    figsize: Tuple[float, float] = (12.0, 3.2),
    save: bool = False,
    path: str = _IMGS_DIR,
    file: str = "losses.png",
    dpi: int = 140,
    yscale: Optional[str] = None,  # e.g. 'log'
) -> mpl.figure.Figure:
    data = [("step", step_losses), ("batch", batch_losses), ("epoch", epoch_losses)]
    data = [(n, _to_np(v)) for n, v in data if v is not None]
    if not data:
        raise ValueError("There is no drawtable loss sequence (all step, batch and epoch are empty)")

    ncols = len(data)
    fig, axes = plt.subplots(1, ncols, figsize=figsize, dpi=dpi)
    if ncols == 1:
        axes = [axes]

    for ax, (name, arr), title in zip(axes, data, titles):
        ax.plot(arr, lw=1.8)
        ax.set_xlabel(f"{name} #")
        ax.set_ylabel("loss")
        ax.set_title(title)
        ax.grid(True, alpha=0.3)
        if yscale:
            ax.set_yscale(yscale)

    fig.tight_layout()
    if save:
        _ensure_dir(path)
        fig.savefig(os.path.join(path, file), dpi=dpi)
        plt.close(fig)
    return fig


def plot_comparison(
    df: Optional["pd.DataFrame"],
    generated: Union[np.ndarray, torch.Tensor, Sequence[Union[np.ndarray, torch.Tensor]]],
    *,
    trajectories: Optional[Union[np.ndarray, torch.Tensor]] = None,
    samples_key: str = "samples",
    coord_cols: Tuple[str, str, Optional[str]] = ("d1", "d2", None),  
    figsize: Tuple[float, float] = (6.0, 5.5),
    save: bool = False,
    path: str = _IMGS_DIR,
    file: str = "comparison.png",
    dpi: int = 140,
    alpha_real: float = 0.75,
    alpha_gen: float = 0.8,
    s_real: float = 24.0,
    s_gen: float = 14.0,
    show_legend: bool = True,
    cmap_name: str = "viridis",
) -> mpl.figure.Figure:
    if isinstance(generated, (list, tuple)):
        gen_list = [_to_np(g) for g in generated]
        dims = gen_list[0].shape[-1]
        gen_all = np.concatenate(gen_list, axis=0)
        groups = np.cumsum([0] + [g.shape[0] for g in gen_list])
        labels = [f"gen[{i}]" for i in range(len(gen_list))]
    else:
        gen_all = _to_np(generated)
        dims = gen_all.shape[-1]
        groups = np.array([0, gen_all.shape[0]])
        labels = ["generated"]

    is3d = (coord_cols[2] is not None) and (dims >= 3)

    cmap = get_cmap(cmap_name)

    if is3d:
        from mpl_toolkits.mplot3d import Axes3D  
        fig = plt.figure(figsize=figsize, dpi=dpi)
        ax = fig.add_subplot(111, projection='3d')
    else:
        fig, ax = plt.subplots(1, 1, figsize=figsize, dpi=dpi)

    handles = []
    if (df is not None) and (pd is not None):
        assert all([c in df.columns for c in coord_cols[:2]])
        dcols = [c for c in coord_cols if (c is not None) and (c in df.columns)]
        uniq = list(pd.unique(df[samples_key]))
        uniq_sorted = sorted(uniq, key=lambda x: str(x))
        for i, s in enumerate(uniq_sorted):
            _df = df[df[samples_key] == s]
            c = cmap(i / max(1, len(uniq_sorted)-1))
            if len(dcols) == 3:  # 3D
                p = ax.scatter(_df[dcols[0]], _df[dcols[1]], _df[dcols[2]], s=s_real,
                               c=[c], alpha=alpha_real, marker='x', label=f"real:{s}")
            else:
                p = ax.scatter(_df[dcols[0]], _df[dcols[1]], s=s_real,
                               c=[c], alpha=alpha_real, marker='x', label=f"real:{s}")
            handles.append(p)

    for gi in range(len(groups)-1):
        left, right = groups[gi], groups[gi+1]
        G = gen_all[left:right]
        color = to_rgba(cmap(gi / max(1, len(groups)-2))) if (len(groups) > 2) else (0.1,0.2,0.7,0.8)
        if is3d:
            p = ax.scatter(G[:, 0], G[:, 1], G[:, 2], s=s_gen, alpha=alpha_gen, c=[color], label=labels[gi])
        else:
            p = ax.scatter(G[:, 0], G[:, 1], s=s_gen, alpha=alpha_gen, c=[color], label=labels[gi])
        handles.append(p)

    if trajectories is not None:
        TJ = _to_np(trajectories)
        if TJ.ndim != 3:
            raise ValueError("trajectories 预期为 3 维 (T,N,D) 或 (N,T,D)")
        if TJ.shape[0] != gen_all.shape[0] and TJ.shape[1] == gen_all.shape[0]:
            TJ = np.transpose(TJ, (1, 0, 2))
        for i in range(TJ.shape[1]):
            xy = TJ[:, i, :]
            if is3d:
                ax.plot(xy[:, 0], xy[:, 1], xy[:, 2], lw=1.2, alpha=0.8, color='k')
            else:
                ax.plot(xy[:, 0], xy[:, 1], lw=1.2, alpha=0.8, color='k')

    ax.set_xlabel(coord_cols[0] or "d1")
    ax.set_ylabel(coord_cols[1] or "d2")
    if is3d:
        ax.set_zlabel(coord_cols[2] or "d3")

    if show_legend:
        ax.legend(frameon=False, loc='best', fontsize=9)

    fig.tight_layout()
    if save:
        _ensure_dir(path)
        fig.savefig(os.path.join(path, file), dpi=dpi)
        plt.close(fig)
    return fig




def new_plot_comparisons(
    df: Optional["pd.DataFrame"],
    generated_per_time: Mapping[Union[str, int], Union[np.ndarray, torch.Tensor]],
    *,
    samples_key: str = "samples",
    coord_cols: Tuple[str, str] = ("d1", "d2"),
    n_cols: int = 3,
    figsize: Tuple[float, float] = (12.0, 4.0),
    save: bool = False,
    path: str = _IMGS_DIR,
    file: str = "comparisons.png",
    dpi: int = 160,
    s_real: float = 18.0,
    s_gen: float = 12.0,
    alpha_real: float = 0.8,
    alpha_gen: float = 0.85,
    cmap_name: str = "viridis",
) -> mpl.figure.Figure:

    keys = list(generated_per_time.keys())
    keys_sorted = sorted(keys, key=lambda x: str(x))
    n = len(keys_sorted)
    n_cols = max(1, n_cols)
    n_rows = int(np.ceil(n / n_cols))

    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=dpi, squeeze=False)
    cmap = get_cmap(cmap_name)

    for i, k in enumerate(keys_sorted):
        r, c = divmod(i, n_cols)
        ax = axes[r, c]
        G = _to_np(generated_per_time[k])

        if (df is not None) and (pd is not None) and (samples_key in df.columns):
            _df = df[df[samples_key] == k]
            if (coord_cols[0] in _df.columns) and (coord_cols[1] in _df.columns):
                ax.scatter(_df[coord_cols[0]], _df[coord_cols[1]], s=s_real, c='lightgrey', alpha=alpha_real, marker='x', label='real')
        color = cmap(i / max(1, n-1))
        ax.scatter(G[:, 0], G[:, 1], s=s_gen, c=[color], alpha=alpha_gen, label='gen')
        ax.set_title(f"{k}")
        ax.set_xlabel(coord_cols[0])
        ax.set_ylabel(coord_cols[1])
        ax.grid(True, alpha=0.2)

    for j in range(n, n_rows*n_cols):
        r, c = divmod(j, n_cols)
        axes[r, c].axis('off')

    handles, labels = axes[0,0].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc='upper right', frameon=False)

    fig.tight_layout()
    if save:
        _ensure_dir(path)
        fig.savefig(os.path.join(path, file), dpi=dpi)
        plt.close(fig)
    return fig



def plot_gene_trends(
    genes: Sequence[str],
    inverse: Union[np.ndarray, torch.Tensor, Mapping[Union[str, int], Union[np.ndarray, torch.Tensor]]],
    *,
    timepoints: Optional[Sequence[Union[str, int]]] = None,
    top_indexes: Optional[Mapping[Union[str, Tuple[str, str]], Sequence[int]]] = None,
    cell_types: Optional[Sequence[str]] = None,
    colors: Optional[Mapping[str, str]] = None,
    figsize: Tuple[float, float] = (12.0, 4.5),
    save: bool = False,
    path: str = _IMGS_DIR,
    file: str = "gene_trends.png",
    dpi: int = 160,
    lw: float = 1.8,
) -> mpl.figure.Figure:
    if isinstance(inverse, Mapping):
        keys = list(inverse.keys())
        keys_sorted = sorted(keys, key=lambda x: str(x))
        arr_list = [_to_np(inverse[k]) for k in keys_sorted]
        inv = np.stack(arr_list, axis=0)  # (T,N,G)
        tps = keys_sorted
    else:
        inv = _to_np(inverse)
        if inv.ndim != 3:
            raise ValueError("inverse 需为 (T,N,G) 或 {t: (N,G)}")
        tps = list(timepoints) if timepoints is not None else [f"t{i}" for i in range(inv.shape[0])]

    T, N, G = inv.shape
    if len(genes) == 0:
        raise ValueError("genes 为空")


    gene_to_idx = {g: i for i, g in enumerate(genes)}


    n = len(genes)
    n_cols = min(3, n)
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize, dpi=dpi, squeeze=False)

    if (colors is None) and _HAS_SNS:
        palette = sns.color_palette("Set2", n_colors=(len(cell_types) if cell_types else 1))
        if cell_types:
            colors = {ct: mpl.colors.to_hex(palette[i % len(palette)]) for i, ct in enumerate(cell_types)}
        else:
            colors = {"_": mpl.colors.to_hex(palette[0])}
    elif colors is None:
        colors = {"_": "tab:blue"}

 
    for i, g in enumerate(genes):
        r, c = divmod(i, n_cols)
        ax = axes[r, c]
        j = gene_to_idx.get(g, None)
        if j is None:
            ax.text(0.5, 0.5, f"{g} 未找到", ha='center', va='center')
            ax.axis('off')
            continue


        groups: List[Tuple[str, np.ndarray]] = []
        if top_indexes is not None:
            if cell_types:
                for ct in cell_types:
                    key = (ct, g)
                    if key in top_indexes:
                        idx = np.asarray(list(top_indexes[key]), dtype=int)
                        groups.append((str(ct), idx))
            if g in top_indexes:
                idx = np.asarray(list(top_indexes[g]), dtype=int)
                groups.append(("_", idx))
        if not groups:
            groups.append(("_", np.arange(N)))

        for name, idx in groups:
            idx = np.clip(idx, 0, N-1)
            y = inv[:, idx, j].mean(axis=1)  # (T,)
            color = colors.get(name, colors.get("_", "tab:blue"))
            ax.plot(range(T), y, lw=lw, label=name, color=color)

        ax.set_title(g)
        ax.set_xticks(range(T))
        ax.set_xticklabels([str(tp) for tp in tps])
        ax.set_xlabel("time")
        ax.set_ylabel("expression")
        ax.grid(True, alpha=0.25)

        if len(groups) > 1:
            ax.legend(title="group", frameon=False, fontsize=8)

    for j in range(n, n_rows*n_cols):
        r, c = divmod(j, n_cols)
        axes[r, c].axis('off')

    fig.tight_layout()
    if save:
        _ensure_dir(path)
        fig.savefig(os.path.join(path, file), dpi=dpi)
        plt.close(fig)
    return fig



from pathlib import Path
from typing import Any, Iterable



def _as_tensor(x, device):
    if torch.is_tensor(x): 
        return x.to(device)
    return torch.tensor(x, dtype=torch.float32, device=device)


def _as_tensor_like(ref: torch.Tensor, v):
    if v is None:
        return None
    if torch.is_tensor(v):
        return v.to(ref.device, dtype=ref.dtype)
    return torch.as_tensor(v, dtype=ref.dtype, device=ref.device)

def _denorm_xy(z: torch.Tensor, z_mean, z_std):
    if z_mean is None or z_std is None:
        return z
    zm = _as_tensor_like(z, z_mean)
    zs = _as_tensor_like(z, z_std)
    return z * zs + zm


def _denorm_xy_to_numpy(z: torch.Tensor, z_mean, z_std) -> np.ndarray:
    z_t = _denorm_xy(z, z_mean, z_std) if (z_mean is not None and z_std is not None) else z
    return z_t.detach().cpu().numpy().astype(np.float32)




def snaps_to_dataframe(snaps, which: str = "T", z_cols=("x", "y")):
    if pd is None:
        return None
    rows = []
    for s in snaps:
        t = s["t"]
        Z = s[which]["z"].detach().cpu().numpy()
        for i in range(Z.shape[0]):
            rows.append({"samples": t, z_cols[0]: float(Z[i,0]), z_cols[1]: float(Z[i,1])})
    return pd.DataFrame(rows)




def load_checkpoint_for_eval(ckpt_path, dim_x=None, device="cuda"):
    from MIST_MUOT.ET_models import RUOTFisherNoVz, S2Net, Mechanism

    # ckpt = torch.load(str(ckpt_path), map_location=device)
    # ckpt = torch.load(ckpt_path, map_location=device)
    ckpt = torch.load(str(ckpt_path), map_location=device)
    model_cfg = ckpt.get("model_cfg", None)

    if model_cfg is None:
        if dim_x is None:
            raise ValueError("checkpoint 中没有 model_cfg，且未提供 dim_x。")
        model_cfg = {
            "dim_x": int(dim_x),
            "hidden": 256,
            "n_hiddens": 3,
            "activation": "Tanh",
            "Dz_T_init": 1.0,
            "Dz_I_init": 1.0,
            "learn_Dz_T": False,
            "learn_Dz_I": False,
        }
    else:
        if dim_x is not None and int(dim_x) != int(model_cfg["dim_x"]):
            print(f"[INFO] ignore passed dim_x={dim_x}; use ckpt dim_x={model_cfg['dim_x']}")
    # -----------------
    # 1) model
    # -----------------
    model = RUOTFisherNoVz(
        dim_x=model_cfg["dim_x"],
        hidden=model_cfg["hidden"],
        n_hiddens=model_cfg["n_hiddens"],
        activation=model_cfg.get("activation", "Tanh"),
        Dz_T_init=model_cfg.get("Dz_T_init", 1.0),
        Dz_I_init=model_cfg.get("Dz_I_init", 1.0),
        learn_Dz_T=model_cfg.get("learn_Dz_T", False),
        learn_Dz_I=model_cfg.get("learn_Dz_I", False),
    ).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()


    #################================= 2) ext score nets (optional)
    # -----------------
    s_T_ext = s_I_ext = None
    # s_ext_cfg = ckpt.get("s_ext_cfg", {})
    s_ext_cfg = ckpt.get("s_ext_cfg") or {}

    if ckpt.get("s_T_ext") is not None:
        cfgT = s_ext_cfg.get("T", None)
        if cfgT is None:
            cfgT = {
                "dim_x": model_cfg["dim_x"],
                "hidden": model_cfg["hidden"],
                "n_hiddens": model_cfg["n_hiddens"],
                "activation": model_cfg.get("activation", "Tanh"),
            }

        s_T_ext = S2Net(
            dim_x=cfgT["dim_x"],
            hidden=cfgT["hidden"],
            n_hiddens=cfgT["n_hiddens"],
            activation=cfgT.get("activation", "Tanh"),
        ).to(device)
        s_T_ext.load_state_dict(ckpt["s_T_ext"], strict=True)
        s_T_ext.eval()

    if ckpt.get("s_I_ext") is not None:
        cfgI = s_ext_cfg.get("I", None)
        if cfgI is None:
            cfgI = {
                "dim_x": model_cfg["dim_x"],
                "hidden": model_cfg["hidden"],
                "n_hiddens": model_cfg["n_hiddens"],
                "activation": model_cfg.get("activation", "Tanh"),
            }

        s_I_ext = S2Net(
            dim_x=cfgI["dim_x"],
            hidden=cfgI["hidden"],
            n_hiddens=cfgI["n_hiddens"],
            activation=cfgI.get("activation", "Tanh"),
        ).to(device)
        s_I_ext.load_state_dict(ckpt["s_I_ext"], strict=True)
        s_I_ext.eval()



    # -----------------
    # 3) mechanism (critical)
    # -----------------
    mech = Mechanism().to(device)
    sd = ckpt.get("mech_state_dict", None) or ckpt.get("mech", None)

    if sd is not None:
        missing, unexpected = mech.load_state_dict(sd, strict=False)
        if missing or unexpected:
            print("[WARN] mech load not strict:",
                  "missing=", missing, "unexpected=", unexpected)
    else:
        print("[WARN] checkpoint has no mech_state_dict/mech; using default Mechanism params.")

    mech.eval()

    def _get_stat(key):
        if key in ckpt:
            return ckpt[key]
        if isinstance(ckpt.get("stats", None), dict) and key in ckpt["stats"]:
            return ckpt["stats"][key]
        return None

    stats = {k: _get_stat(k) for k in ("x_mean", "x_std", "z_mean", "z_std")}
    for k, v in list(stats.items()):
        if torch.is_tensor(v):
            stats[k] = v.to(device)

    cfg = ckpt.get("cfg", {})
    return model, mech, s_T_ext, s_I_ext, stats, cfg









def predict_one_step(
    model,
    mech,
    *,
    which: str,              # "T" or "I"
    x0: torch.Tensor,
    z0: torch.Tensor,
    t0: float,
    t1: float,
    device: str = "cuda",
    method: str = "rk4",
    step_size: float = 1.0,
):
    #from MIST_MUOT.ET_train import _integrate_one_step_recons
    with torch.no_grad():
        out = _integrate_one_step_recons(
            model, mech, which,
            _as_tensor(x0, device), _as_tensor(z0, device),
            t0, t1, direction="fwd", method=method, step_size=step_size
        )
    return out


def plot_predictions_grid(
    snaps,
    generated_per_time,        
    which="T",
    save=True,
    out_dir=".",
    file="pred_grid_{which}.png",
    *,
    color_pred="#888888",
    color_real="#FFA500",
    alpha_pred=0.85,
    alpha_real=0.40,
    s_pred=16,
    s_real=6,
):
    import os, numpy as np, matplotlib.pyplot as plt
    from pathlib import Path

    def _as_xy(a):
        if a is None:
            return np.zeros((0, 2), dtype=float)
        a = np.asarray(a, dtype=float)
        if a.ndim == 0:              
            return np.zeros((0, 2), dtype=float)
        if a.ndim == 1:
            if a.size == 0:
                return np.zeros((0, 2), dtype=float)
            if a.size % 2 != 0:
                raise ValueError(f"Expected (N,2) data, but got 1-D of length {a.size}.")
            return a.reshape(-1, 2)
        if a.ndim >= 2:
            return a[:, :2]
        return np.zeros((0, 2), dtype=float)

    items = []
    if isinstance(generated_per_time, dict):
        times = sorted(generated_per_time.keys(), key=lambda x: float(x))
        for t in times:
            pack = generated_per_time[t]

            G = (
                pack.get("G")
                or pack.get("gen_xy")
                or pack.get("xy")
                or (pack.get("gen") and (pack["gen"].get("xy") or pack["gen"].get("z")))
                or (pack.get("pred") and (pack["pred"].get("xy") or pack["pred"].get("z")))
            )
            R = (
                pack.get("R")
                or pack.get("real_xy")
                or (pack.get("real") and (pack["real"].get("xy") or pack["real"].get("z")))
                or pack.get("gt_xy")
            )

            G_xy = _as_xy(G)
            R_xy = _as_xy(R)
            items.append((float(t), G_xy, R_xy))
    else:
        for it in generated_per_time:
            if isinstance(it, dict):
                t = it.get("time", np.nan)
                G_xy = _as_xy(it.get("G") or it.get("gen_xy") or it.get("xy"))
                R_xy = _as_xy(it.get("R") or it.get("real_xy"))
            else:
                if len(it) == 3:
                    t, G, R = it
                else:
                    G, R = it
                    t = np.nan
                G_xy = _as_xy(G)
                R_xy = _as_xy(R)
            items.append((float(t), G_xy, R_xy))

    n = max(1, len(items))
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.0), dpi=160, constrained_layout=True)
    if n == 1:
        axes = [axes]

    for ax, (t, G_xy, R_xy) in zip(axes, items):
        if R_xy.size:
            ax.scatter(R_xy[:, 0], R_xy[:, 1], s=s_real, c=color_real, marker="x", alpha=alpha_real, label="real")
        if G_xy.size:
            ax.scatter(G_xy[:, 0], G_xy[:, 1], s=s_pred, c=color_pred, alpha=alpha_pred,
                       edgecolors="k", linewidths=0.3, label="pred")
        ax.set_aspect("equal")
        ax.grid(True, alpha=0)
        ax.set_title(f"t = {t:g}")

    if save:
        os.makedirs(out_dir, exist_ok=True)
        out_path = Path(out_dir) / (file.format(which=which))
        fig.savefig(out_path, dpi=200, bbox_inches="tight")

    return fig





def _extract_lnw_and_w(pred: dict, normalize: str | None = None):
    import numpy as _np
    import torch as _torch

    lnw_t = pred.get("lnw", None)
    w_t   = pred.get("w", None)

    if lnw_t is not None:
        lnw_np = lnw_t.detach().float().cpu().numpy().astype(_np.float32)
        w_np   = _np.exp(_np.clip(lnw_np, -50.0, 50.0)).astype(_np.float32)
    elif w_t is not None:
        w_np   = w_t.detach().float().cpu().numpy().astype(_np.float32)
        lnw_np = _np.log(_np.clip(w_np, 1e-38, None)).astype(_np.float32)
    else:
        n = int(pred["z"].shape[0])
        w_np   = _np.ones(n, dtype=_np.float32)
        lnw_np = _np.zeros(n, dtype=_np.float32)

    if normalize == "sum":
        s = float(w_np.sum())
        if s > 0:
            w_np = (w_np / s).astype(_np.float32)

    return lnw_np, w_np


def _extract_weights(pred: dict, *, clamp: tuple[float,float]=(-50.0,50.0)):
    import numpy as _np
    lnw_np, w_mass = _extract_lnw_and_w(pred, normalize=None)
    if lnw_np is not None and lnw_np.size > 0:
        lo, hi = clamp
        w_mass = _np.exp(_np.clip(lnw_np, lo, hi)).astype(_np.float32)
    s = float(w_mass.sum())
    if s > 0:
        w_prob = (w_mass / s).astype(_np.float32)
    else:
        n = int(w_mass.size)
        w_prob = _np.ones(n, dtype=_np.float32) / max(n, 1)
    return lnw_np.astype(_np.float32), w_mass.astype(_np.float32), w_prob


def save_predictions(out_dir: Path, *, which: str, preds_npz: dict, prefix: str = "pred",
                     save_csv: bool = True, normalize_w: str | None = "sum"):
    out_dir.mkdir(parents=True, exist_ok=True)
    for t, pack in preds_npz.items():
        X = pack["x"]; Z = pack["z"]

        lnw = pack.get("lnw", None)
        w_mass = pack.get("w_mass", None)
        w_prob = pack.get("w_prob", None)

        if (lnw is not None) and (getattr(lnw, 'size', 0) != 0):
            import numpy as _np
            lnw = lnw.astype(_np.float32)
            w_mass = _np.exp(_np.clip(lnw, -50.0, 50.0)).astype(_np.float32)
            s = float(w_mass.sum())
            w_prob = (w_mass / s).astype(_np.float32) if s > 0 else _np.ones_like(w_mass) / max(w_mass.size, 1)
        else:
            import numpy as _np
            if w_mass is None and w_prob is not None:
                w_prob = _np.asarray(w_prob, dtype=_np.float32)
                w_mass = _np.array([], dtype=_np.float32)
            elif w_mass is not None:
                w_mass = _np.asarray(w_mass, dtype=_np.float32)
                s = float(w_mass.sum())
                w_prob = (w_mass / s).astype(_np.float32) if s > 0 else _np.ones_like(w_mass) / max(w_mass.size, 1)
            else:
                n = int(Z.shape[0])
                w_mass = _np.ones(n, dtype=_np.float32)
                w_prob = _np.ones(n, dtype=_np.float32) / max(n, 1)
            lnw = _np.log(_np.clip(w_mass, 1e-38, None)).astype(_np.float32) if w_mass.size else _np.array([], dtype=_np.float32)

        import numpy as _np
        np.savez(out_dir / f"{prefix}_{which}_t{t}.npz",
                 x=_np.asarray(X, dtype=_np.float32),
                 z=_np.asarray(Z, dtype=_np.float32),
                 lnw=_np.asarray(lnw, dtype=_np.float32),
                 w_mass=_np.asarray(w_mass, dtype=_np.float32),
                 w_prob=_np.asarray(w_prob, dtype=_np.float32),
                 w=_np.asarray(w_prob, dtype=_np.float32))

        if save_csv:
            import pandas as pd
            w_for_csv = w_prob if (normalize_w == "sum") else w_mass
            df = pd.DataFrame({"x": Z[:, 0], "y": Z[:, 1],
                               "w": w_for_csv, "w_prob": w_prob})
            if w_mass is not None and getattr(w_mass, 'size', 0) != 0:
                df["w_mass"] = w_mass
            df.to_csv(out_dir / f"{prefix}_{which}_xy_t{t}.csv", index=False)








def predict_pairs_over_snaps(
    model, mech, snaps, *,
    which: str = "T",
    device: str = "cuda",
    method: str = "rk4",
    step_size: float = 1.0,
    denorm_with: dict | None = None,
    solver: str = "auto",
    snap_dt: Optional[float] = None,
    direction: str = "fwd",  # Add direction parameter to control forward or backward prediction
):
    """
    Returns gen_per_time (for plotting) and packs (for saving npz/csv).
    Important: The direction parameter controls whether to predict forwards or backwards.
    """
    model.eval()
    packs = {}         # {t1: {"x","z","lnw","w"}}, these are numpy arrays
    gen_per_time = []  # [{"time": t1, "x":X, "z":Z_plot, "w":w_np}]

    z_mean = denorm_with.get("z_mean") if denorm_with else None
    z_std  = denorm_with.get("z_std")  if denorm_with else None

    for i in range(len(snaps) - 1):
        s0, s1 = snaps[i], snaps[i+1]
        t0, t1 = float(s0["t"]), float(s1["t"])
        x0 = s0[which]["x"].to(device)
        z0 = s0[which]["z"].to(device)

        # Integrate with the chosen direction (forward or backward)
        pred_next = integrate(
            model, mech, which, x0, z0, t0, t1,
            solver=solver, snap_dt=snap_dt,
            method=method, step_size=step_size, direction=direction
        )

        # Convert to numpy (standardized coordinates stored in packs, plot coordinates denormalized)
        X_np = pred_next["x"].detach().cpu().numpy().astype(np.float32)
        Z_np = pred_next["z"].detach().cpu().numpy().astype(np.float32)
        Z_plot = _denorm_xy_to_numpy(pred_next["z"], z_mean, z_std)

        lnw_np, w_mass_np, w_prob_np = _extract_weights(pred_next)

        # packs[int(t1)] = {"x": X_np, "z": Z_np, "lnw": lnw_np,
        #                    "w_mass": w_mass_np, "w_prob": w_prob_np, "w": w_prob_np}
        packs[float(t1)] = {
            "x": X_np,
            "z": Z_np,
            "lnw": lnw_np,
            "w_mass": w_mass_np,
            "w_prob": w_prob_np,
            "w": w_prob_np,
        }
        gen_per_time.append({"time": float(t1), "x": X_np, "z": Z_plot, "w": w_prob_np, "w_mass": w_mass_np})

    return gen_per_time, packs






def predict_and_plot_from_ckpt(
    ckpt_path, snaps, *, 
    which: str, 
    dim_x: int, 
    device: str,
    out_dir, 
    method="rk4", 
    step_size=1.0, 
    save_arrays=True,
    solver: str = "auto", 
    snap_dt: Optional[float] = None, 
    mech = None,
    direction: str = "fwd",          
    model_override=None             
):

    if model_override is None:
        model, mech_loaded, sT, sI, stats, _ = load_checkpoint_for_eval(
           ckpt_path, dim_x=dim_x, device=device
        )
    else:
        model = model_override
        _, mech_loaded, sT, sI, stats, _ = load_checkpoint_for_eval(
            ckpt_path, dim_x=dim_x, device=device
        )


   
    if mech is not None:
        print(f"[INFO] predict_and_plot: 使用外部传入的 Mechanism 参数进行预测 ({which})。")
        actual_mech = mech.to(device)
    else:
        print(f"[INFO] predict_and_plot: 使用 Checkpoint/默认的 Mechanism 参数。")
        actual_mech = mech_loaded.to(device)

    
    gen_per_time, packs = predict_pairs_over_snaps(
        model, actual_mech, snaps, which=which, device=device,
        method=method, step_size=step_size,
        denorm_with={"z_mean": stats.get("z_mean"), "z_std": stats.get("z_std")},
        solver=solver, snap_dt=snap_dt,
        direction=direction,            
    )


    if save_arrays:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        for t, pack in packs.items():
            tag = time_key(float(t))
            np.savez_compressed(out_dir / f"pred_{which}_t{tag}.npz",
                                x=pack["x"].astype(np.float32),
                                z=pack["z"].astype(np.float32),
                                lnw=pack.get("lnw", np.array([], np.float32)).astype(np.float32),
                                w_mass=pack.get("w_mass", np.array([], np.float32)).astype(np.float32),
                                w_prob=pack.get("w_prob", pack.get("w", np.array([], np.float32))).astype(np.float32),
                                w=pack.get("w_prob", pack.get("w", np.array([], np.float32))).astype(np.float32))
            pd.DataFrame(pack["z"], columns=["x","y"]).to_csv(
                out_dir / f"pred_{which}_xy_t{tag}.csv", index=False
            )

    return {"stats": stats, "gen": gen_per_time}




def predict_and_plot_from_ckpt_reverse1( 
    ckpt_path, snaps, *, which: str, dim_x: int, device: str,
    out_dir, method="rk4", step_size=1.0, save_arrays=True,
    solver: str = "auto", snap_dt: Optional[float] = None, direction: str = "fwd",  # Add direction parameter
):
    model, mech, sT, sI, stats, _ = load_checkpoint_for_eval(
        ckpt_path, dim_x=dim_x, device=device
    )

    gen_per_time, packs = predict_pairs_over_snaps(
        model, mech, snaps, which=which, device=device,
        method=method, step_size=step_size,
        denorm_with={"z_mean": stats.get("z_mean"), "z_std": stats.get("z_std")},
        solver=solver, snap_dt=snap_dt,
        direction=direction  # Pass direction to the function
    )

    if save_arrays:
        out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
        for t, pack in packs.items():
            tag = time_key(float(t))
            np.savez_compressed(out_dir / f"pred_bwd_{which}_t{tag}.npz",
                                x=pack["x"].astype(np.float32),
                                z=pack["z"].astype(np.float32),
                                lnw=pack.get("lnw", np.array([], np.float32)).astype(np.float32),
                                w_mass=pack.get("w_mass", np.array([], np.float32)).astype(np.float32),
                                w_prob=pack.get("w_prob", pack.get("w", np.array([], np.float32))).astype(np.float32),
                                w=pack.get("w_prob", pack.get("w", np.array([], np.float32))).astype(np.float32))
            pd.DataFrame(pack["z"], columns=["x","y"]).to_csv(
                out_dir / f"pred_bwd_{which}_xy_t{tag}.csv", index=False
            )

    return {"stats": stats, "gen": gen_per_time}




def predict_and_plot_from_ckpt_reverse(
    ckpt_path, snaps, *, which: str = "T", dim_x: int = 6, 
    device: str = "cuda", method: str = "rk4", step_size: float = 1.0,
    save_arrays: bool = True, solver: str = "auto", snap_dt: Optional[float] = None,
    out_dir: str = "output", direction: str = "fwd"  # Add direction parameter here
):
    model, mech, sT, sI, stats, _ = load_checkpoint_for_eval(
        ckpt_path, dim_x=dim_x, device=device
    )

    gen_per_time, packs = predict_pairs_over_snaps(
        model, mech, snaps, which=which, device=device, 
        method=method, step_size=step_size, solver=solver,
        snap_dt=snap_dt
    )
    
    # Add reverse logic here: change direction to "bwd"
    for i in range(len(snaps) - 1, 0, -1):  # Reverse loop
        s0, s1 = snaps[i], snaps[i-1]
        t0, t1 = float(s0["t"]), float(s1["t"])
        x0 = s0[which]["x"].to(device)
        z0 = s0[which]["z"].to(device)

        # Reverse prediction step
        pred_next = integrate(
            model, mech, which, x0, z0, t0, t1, 
            solver=solver, snap_dt=snap_dt, 
            method=method, step_size=step_size, direction=direction  # Use direction here
        )

        # Continue with normal saving and plotting
        X_np = pred_next["x"].detach().cpu().numpy().astype(np.float32)
        Z_np = pred_next["z"].detach().cpu().numpy().astype(np.float32)
        Z_plot = _denorm_xy_to_numpy(pred_next["z"], z_mean, z_std)

        lnw_np, w_mass_np, w_prob_np = _extract_weights(pred_next)

        packs[float(t1)] = {"x": X_np, "z": Z_np, "lnw": lnw_np,
                           "w_mass": w_mass_np, "w_prob": w_prob_np, "w": w_prob_np}
        gen_per_time.append({"time": float(t1), "x": X_np, "z": Z_plot, "w": w_prob_np, "w_mass": w_mass_np})

    # 保存结果到指定目录
    if save_arrays:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        for t, pack in packs.items():
            tag = time_key(float(t))
            np.savez_compressed(out_dir / f"pred_{which}_t{tag}.npz",
                                x=pack["x"].astype(np.float32),
                                z=pack["z"].astype(np.float32),
                                lnw=pack.get("lnw", np.array([], np.float32)).astype(np.float32),
                                w_mass=pack.get("w_mass", np.array([], np.float32)).astype(np.float32),
                                w_prob=pack.get("w_prob", pack.get("w", np.array([], np.float32))).astype(np.float32),
                                w=pack.get("w_prob", pack.get("w", np.array([], np.float32))).astype(np.float32))
            pd.DataFrame(pack["z"], columns=["x", "y"]).to_csv(
                out_dir / f"pred_{which}_xy_t{tag}.csv", index=False
            )

    return {"stats": stats, "gen": gen_per_time}



def integrate_any_time(
    model, mech, cell, x0, z0, t0, t1, *, direction="fwd", method="rk4", step_size=1.0
):
    import torch
    try:
        from torchdiffeq import odeint
        try:
            from MIST_MUOT.ET_models import ODEFuncXZLNW
        except Exception:
            from .ET_models import ODEFuncXZLNW

        device, dtype = x0.device, x0.dtype
        t0v = torch.as_tensor(float(t0), device=device, dtype=dtype)
        t1v = torch.as_tensor(float(t1), device=device, dtype=dtype)
        tt  = torch.stack([t0v, t1v], 0)  # 只在 [t0, t1] 上求解

        lnw0 = torch.zeros(x0.size(0), 1, device=device, dtype=dtype)
        func = ODEFuncXZLNW(model, mech, cell, direction=direction)
        # opts = {"step_size": float(step_size)} if (method == "rk4" and step_size is not None) else None
        opts = make_ode_options_for_interval(
            tt,
            method=method,
            max_step=step_size,
        )
        with torch.no_grad():
            xs, zs, lnws = odeint(func, (x0, z0, lnw0), tt, method=method, options=opts)

        return {"x": xs[-1], "z": zs[-1], "lnw": lnws[-1]}

    except Exception:

        try:
            from MIST_MUOT.ET_models import ODEFuncXZLNW
        except Exception:
            from .ET_models import ODEFuncXZLNW
        device, dtype = x0.device, x0.dtype
        t0f, t1f = float(t0), float(t1)
        assert t0f != t1f, "t0 与 t1 不能相等"
        dt_total = t1f - t0f

        n_steps = max(1, int(abs(dt_total) / float(step_size) + 1e-9))
        dt = dt_total / n_steps

        func = ODEFuncXZLNW(model, mech, cell, direction=direction)

        def _axpy(st, k, a):
            x, z, lw = st; kx, kz, klw = k
            return (x + a*kx, z + a*kz, lw + a*klw)

        with torch.no_grad():
            t = torch.as_tensor(t0f, device=device, dtype=dtype)
            state = (x0, z0, torch.zeros(x0.size(0), 1, device=device, dtype=dtype))
            for _ in range(n_steps):
                k1 = func(t, state)
                k2 = func(t + dt*0.5, _axpy(state, k1, dt*0.5))
                k3 = func(t + dt*0.5, _axpy(state, k2, dt*0.5))
                k4 = func(t + dt,     _axpy(state, k3, dt))
                x, z, lw = state
                dx = (k1[0] + 2*k2[0] + 2*k3[0] + k4[0]) * (dt/6.0)
                dz = (k1[1] + 2*k2[1] + 2*k3[1] + k4[1]) * (dt/6.0)
                dl = (k1[2] + 2*k2[2] + 2*k3[2] + k4[2]) * (dt/6.0)
                state = (x + dx, z + dz, lw + dl)
                t = t + dt

        return {"x": state[0], "z": state[1], "lnw": state[2]}


def integrate(
    model, mech, cell, x0, z0, t0, t1,
    *, solver: str = "auto", method: str = "rk4", step_size: float = 1.0,
    snap_dt: float | None = None, direction: str = "fwd",
):

    t0f, t1f = float(t0), float(t1)

    if solver == "any" or (snap_dt is None and solver == "auto"):
        return integrate_any_time(model, mech, cell, x0, z0, t0f, t1f,
                                  direction=direction, method=method, step_size=step_size)

    if solver == "step":
        return _integrate_one_step_recons(model, mech, cell, x0, z0, t0f, t1f,
                                          direction=direction, method=method, step_size=step_size)

    # auto
    dt = abs(t1f - t0f)
    use_step = False
    if snap_dt is not None:
        k = round(dt / float(snap_dt))
        use_step = abs(dt - k * float(snap_dt)) < 1e-8

    if use_step:
        return _integrate_one_step_recons(model, mech, cell, x0, z0, t0f, t1f,
                                          direction=direction, method=method, step_size=step_size)
    else:
        return integrate_any_time(model, mech, cell, x0, z0, t0f, t1f,
                                  direction=direction, method=method, step_size=step_size)




import copy
import torch

#def load_checkpoint_for_eval_bidir(ckpt_path: str, dim_x: int, device="cpu"):
def load_checkpoint_for_eval_bidir(ckpt_path: str, dim_x=None, device="cpu"):
    """
    返回 (model_fwd, model_bwd, mech, sT_ext, sI_ext, stats, cfg)
    兼容两种保存方式：
      A) ckpt 里直接有 "model_state_dict" 且内部包含 bwd 子模块（那 model_bwd=deepcopy(model_fwd) 即可）
      B) ckpt 里额外有 "model_state_dict_bwd" 或 "model_bwd_state_dict"
    """
    

    model_fwd, mech_loaded, sT_ext, sI_ext, stats, cfg = load_checkpoint_for_eval(
        ckpt_path, dim_x=dim_x, device=device
    )

    ck = torch.load(ckpt_path, map_location="cpu")


    model_bwd = copy.deepcopy(model_fwd)

    for k in ["model_bwd", "model_state_dict_bwd", "model_bwd_state_dict", 
              "bwd_model_state_dict", "model_bwd_dict"]:
        if isinstance(ck, dict) and (k in ck) and isinstance(ck[k], dict):
            model_bwd.load_state_dict(ck[k], strict=False)
            print(f"[load_bidir] loaded bwd weights from ckpt['{k}']")
            break
    else:
        print("[load_bidir] no explicit bwd state_dict found; use deepcopy(fwd). "
              "If your model contains separate bwd submodules inside model_state_dict, this is OK.")

    model_fwd = model_fwd.to(device).eval()
    model_bwd = model_bwd.to(device).eval()
    return model_fwd, model_bwd, mech_loaded, sT_ext, sI_ext, stats, cfg




# ============================================================
# Macro Tumor / Immune plotting utilities
# ============================================================

@torch.no_grad()
def build_legacy_tumor_mass_curve(
    model,
    mech,
    snaps,
    tau_query,
    *,
    device="cuda",
    method="rk4",
    step_size=0.05,
    U_T0=1.0,
    atol=1e-8,
):
    """
    Build the continuous relative Tumor mass curve using the
    original RUOT particle-weight dynamics.

    IMPORTANT:
    This keeps the current successful Tumor branch unchanged.
    """

    tau_query = np.asarray(
        tau_query,
        dtype=np.float64,
    ).reshape(-1)

    tau_query = np.unique(
        np.sort(tau_query)
    )

    snap_times = np.asarray(
        [float(s["t"]) for s in snaps],
        dtype=np.float64,
    )

    if tau_query.size == 0:
        raise ValueError("tau_query is empty.")

    if tau_query[0] < snap_times[0] - atol:
        raise ValueError(
            "tau_query contains times before first ST snapshot."
        )

    out_t = [float(snap_times[0])]
    out_u = [float(U_T0)]

    U_base = float(U_T0)

    model.eval()
    mech.eval()

    # ========================================================
    # ST intervals
    # ========================================================

    for k in range(len(snaps) - 1):

        s0 = snaps[k]

        t0 = float(snaps[k]["t"])
        t1 = float(snaps[k + 1]["t"])

        mask = (
            (tau_query > t0 + atol)
            & (tau_query <= t1 + atol)
        )

        requested = tau_query[mask]

        # Always calculate the right endpoint
        eval_np = np.unique(
            np.concatenate(
                [
                    requested,
                    np.asarray(
                        [t1],
                        dtype=np.float64,
                    ),
                ]
            )
        )

        eval_np = eval_np[
            eval_np > t0 + atol
        ]

        if eval_np.size == 0:
            continue

        x0 = s0["T"]["x"].to(device)
        z0 = s0["T"]["z"].to(device)

        eval_t = torch.as_tensor(
            eval_np,
            device=device,
            dtype=x0.dtype,
        )

        traj = _integrate_recons_to_times(
            model,
            mech,
            "T",
            x0,
            z0,
            t0,
            eval_t,
            direction="fwd",
            method=method,
            step_size=step_size,
        )

        rel = (
            _relative_mass_from_lnw_traj(
                traj["lnw"]
            )
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        global_u = U_base * rel

        # Requested points
        for tq in requested:

            j = int(
                np.argmin(
                    np.abs(eval_np - tq)
                )
            )

            out_t.append(
                float(tq)
            )

            out_u.append(
                float(global_u[j])
            )

        # endpoint = baseline of next interval
        j_end = int(
            np.argmin(
                np.abs(eval_np - t1)
            )
        )

        U_base = float(
            global_u[j_end]
        )

        out_t.append(t1)
        out_u.append(U_base)

    # ========================================================
    # Tail after final ST snapshot
    # ========================================================

    t_last = float(
        snaps[-1]["t"]
    )

    tail_requested = tau_query[
        tau_query > t_last + atol
    ]

    if tail_requested.size > 0:

        s_last = snaps[-1]

        x0 = s_last["T"]["x"].to(device)
        z0 = s_last["T"]["z"].to(device)

        eval_t = torch.as_tensor(
            tail_requested,
            device=device,
            dtype=x0.dtype,
        )

        traj = _integrate_recons_to_times(
            model,
            mech,
            "T",
            x0,
            z0,
            t_last,
            eval_t,
            direction="fwd",
            method=method,
            step_size=step_size,
        )

        rel = (
            _relative_mass_from_lnw_traj(
                traj["lnw"]
            )
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )

        global_u = U_base * rel

        for tq, uq in zip(
            tail_requested,
            global_u,
        ):

            out_t.append(
                float(tq)
            )

            out_u.append(
                float(uq)
            )

    # ========================================================
    # sort / unique
    # ========================================================

    out_t = np.asarray(
        out_t,
        dtype=np.float64,
    )

    out_u = np.asarray(
        out_u,
        dtype=np.float64,
    )

    order = np.argsort(out_t)

    out_t = out_t[order]
    out_u = out_u[order]

    uniq_t = []
    uniq_u = []

    for t, u in zip(
        out_t,
        out_u,
    ):

        if (
            len(uniq_t) == 0
            or abs(t - uniq_t[-1]) > atol
        ):

            uniq_t.append(
                float(t)
            )

            uniq_u.append(
                float(u)
            )

        else:

            uniq_u[-1] = float(u)

    return (
        np.asarray(uniq_t),
        np.asarray(uniq_u),
    )


# ============================================================
# Immune macro ODE
# ============================================================

def integrate_tumor_driven_immune(
    tau,
    U_T,
    mech,
    *,
    U_I0=0.90,
    gamma_I=8.0,
    eps=1e-10,
):


    tau = np.asarray(
        tau,
        dtype=np.float64,
    ).reshape(-1)

    U_T = np.asarray(
        U_T,
        dtype=np.float64,
    ).reshape(-1)

    if tau.size != U_T.size:
        raise ValueError(
            "tau and U_T must have the same length."
        )

    if tau.size < 2:
        raise ValueError(
            "Need at least two time points."
        )

    if gamma_I <= 0:
        raise ValueError(
            "gamma_I must be positive."
        )

    # ========================================================
    # IMPORTANT:
    # use FINAL Mechanism values
    # ========================================================

    with torch.no_grad():

        sigma_I = float(
            mech.sigma_I.detach().cpu()
        )

        alpha = float(
            mech.alpha.detach().cpu()
        )

        h = float(
            mech.h.detach().cpu()
        )

        delta_I = float(
            mech.delta_I.detach().cpu()
        )
        
        m = float(mech.m.detach().cpu())
        

    def tumor_at(t):

        return float(
            np.interp(
                t,
                tau,
                U_T,
            )
        )

    def rhs(t, UI):

        UT = max(
            tumor_at(t),
            eps,
        )

        UI = max(
            float(UI),
            eps,
        )


        return float(gamma_I) * (
            sigma_I
            + (
                alpha * UT / (h + UT)
                - m * UT
                - delta_I
            ) * UI
        )

    U_I = np.empty_like(
        tau,
        dtype=np.float64,
    )

    U_I[0] = float(
        U_I0
    )

    # RK4
    for i in range(
        tau.size - 1
    ):

        t0 = float(tau[i])
        t1 = float(tau[i + 1])

        dt = t1 - t0
        y0 = float(U_I[i])

        k1 = rhs(
            t0,
            y0,
        )

        k2 = rhs(
            t0 + 0.5 * dt,
            y0 + 0.5 * dt * k1,
        )

        k3 = rhs(
            t0 + 0.5 * dt,
            y0 + 0.5 * dt * k2,
        )

        k4 = rhs(
            t1,
            y0 + dt * k3,
        )

        y1 = (
            y0
            + dt
            * (
                k1
                + 2.0 * k2
                + 2.0 * k3
                + k4
            )
            / 6.0
        )

        U_I[i + 1] = max(
            y1,
            eps,
        )

    return {
        "times": tau,
        "U_T": U_T,
        "U_I": U_I,

        "sigma_I": sigma_I,
        "alpha": alpha,
        "h": h,
        "delta_I": delta_I,
        "m": m,
        "U_I0": float(U_I0),
        "gamma_I": float(gamma_I),
    }


# ============================================================
# Unified Tumor + Immune macro plot
# ============================================================

def plot_tumor_immune_macro(
    model,
    mech,
    snaps,
    *,
    macro_supervision=None,
    cfg=None,
    device="cuda",
    method=None,
    step_size=None,
    n_time=401,
    U_T0=1.0,
    U_I0=None,
    gamma_I=None,
    figsize=(7.2, 7.0),
    dpi=150,
    save_path=None,
    show=True,
):
    """
    End-to-end macro visualization.

    Tumor:
        original RUOT mass dynamics

    Immune:
        tumor-driven mechanistic macro ODE

    U_I0 and gamma_I:
        read from cfg when available.
    """

    # ========================================================
    # 1. Read cfg
    # ========================================================

    if method is None:

        method = (
            getattr(cfg, "ode_method", "rk4")
            if cfg is not None
            else "rk4"
        )

    if step_size is None:

        step_size = (
            getattr(cfg, "ode_step_size", 0.05)
            if cfg is not None
            else 0.05
        )

    if U_I0 is None:

        U_I0 = (
            getattr(
                cfg,
                "immune_macro_U_I0",
                0.90,
            )
            if cfg is not None
            else 0.90
        )

    if gamma_I is None:

        gamma_I = (
            getattr(
                cfg,
                "immune_macro_gamma_I",
                8.00,
            )
            if cfg is not None
            else 8.00
        )

    # ========================================================
    # 2. Dense common time grid
    # ========================================================

    tau_start = min(
        float(s["t"])
        for s in snaps
    )

    tau_candidates = [
        float(s["t"])
        for s in snaps
    ]

    if macro_supervision is not None:

        tau_candidates += [
            float(t)
            for t in macro_supervision["times"]
        ]

    tau_end = max(
        tau_candidates
    )

    tau_dense = np.linspace(
        tau_start,
        tau_end,
        int(n_time),
    )

    # ========================================================
    # 3. Tumor curve
    # ========================================================

    tau_T, U_T_pred = (
        build_legacy_tumor_mass_curve(
            model,
            mech,
            snaps,
            tau_dense,
            device=device,
            method=method,
            step_size=step_size,
            U_T0=U_T0,
        )
    )

    U_T_dense = np.interp(
        tau_dense,
        tau_T,
        U_T_pred,
    )

    # ========================================================
    # 4. Immune curve
    # ========================================================

    immune_out = (
        integrate_tumor_driven_immune(
            tau_dense,
            U_T_dense,
            mech,
            U_I0=float(U_I0),
            gamma_I=float(gamma_I),
        )
    )

    U_I_dense = immune_out["U_I"]

    # ========================================================
    # 5. Plot
    # ========================================================

    fig, axes = plt.subplots(
        2,
        1,
        figsize=figsize,
        dpi=dpi,
        sharex=True,
    )

    ax_T, ax_I = axes

    # ---------------- Tumor ----------------

    ax_T.plot(
        tau_dense,
        U_T_dense,
        lw=2.6,
        label=r"Predicted Tumor $U_T$",
    )

    macro_t = None

    if macro_supervision is not None:

        macro_t = np.asarray(
            macro_supervision["times"],
            dtype=float,
        )

        tumor_obs = macro_supervision.get(
            "tumor_rel",
            macro_supervision.get(
                "tumor",
                None,
            ),
        )

        if tumor_obs is not None:

            if torch.is_tensor(
                tumor_obs
            ):

                tumor_obs = (
                    tumor_obs
                    .detach()
                    .cpu()
                    .numpy()
                )

            tumor_obs = np.asarray(
                tumor_obs,
                dtype=float,
            )

            ax_T.scatter(
                macro_t,
                tumor_obs,
                s=45,
                facecolors="white",
                edgecolors="black",
                linewidths=1.2,
                zorder=5,
                label="Tumor macro obs",
            )

    ax_T.axhline(
        1.0,
        ls="--",
        lw=1.0,
        alpha=0.5,
    )

    ax_T.set_ylabel(
        "Relative tumor mass"
    )

    ax_T.set_title(
        "Tumor dynamics"
    )

    ax_T.grid(
        True,
        alpha=0.25,
    )

    ax_T.legend(
        frameon=False,
    )

    # ---------------- Immune ----------------

    ax_I.plot(
        tau_dense,
        U_I_dense,
        lw=2.6,
        label=r"Predicted Immune $U_I$",
    )

    if macro_supervision is not None:

        immune_obs = macro_supervision.get(
            "immune_rel",
            macro_supervision.get(
                "immune",
                None,
            ),
        )

        if immune_obs is not None:

            if torch.is_tensor(
                immune_obs
            ):

                immune_obs = (
                    immune_obs
                    .detach()
                    .cpu()
                    .numpy()
                )

            immune_obs = np.asarray(
                immune_obs,
                dtype=float,
            )

            ax_I.scatter(
                macro_t,
                immune_obs,
                s=45,
                marker="s",
                facecolors="white",
                edgecolors="black",
                linewidths=1.2,
                zorder=5,
                label="Immune macro obs",
            )

    ax_I.axhline(
        1.0,
        ls="--",
        lw=1.0,
        alpha=0.5,
    )

    ax_I.set_xlabel(
        r"Normalized time $\tau$"
    )

    ax_I.set_ylabel(
        "Relative immune mass"
    )

    ax_I.set_title(
        "Tumor-driven immune response"
    )

    ax_I.grid(
        True,
        alpha=0.25,
    )

    ax_I.legend(
        frameon=False,
    )

    fig.tight_layout()

    # ========================================================
    # 6. Save
    # ========================================================

    if save_path is not None:

        save_path = Path(
            save_path
        )

        save_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        fig.savefig(
            save_path,
            dpi=dpi,
            bbox_inches="tight",
        )

    if show:
        plt.show()
    else:
        plt.close(fig)

    # ========================================================
    # 7. Summary
    # ========================================================

    print("=== Macro dynamics ===")

    print(
        f"sigma_I = {immune_out['sigma_I']:.4f}"
    )

    print(
        f"alpha   = {immune_out['alpha']:.4f}"
    )

    print(f"h       = {immune_out['h']:.4f}")
    print(f"delta_I = {immune_out['delta_I']:.4f}")
    print(f"U_I(0)  = {immune_out['U_I0']:.4f}")
    print(f"gamma_I = {immune_out['gamma_I']:.4f}")
    print(f"Final U_T = {U_T_dense[-1]:.6f}")
    print(f"Final U_I = {U_I_dense[-1]:.6f}")

    return {
        "times": tau_dense,
        "U_T": U_T_dense,
        "U_I": U_I_dense,
        "immune_params": {
            "sigma_I": immune_out["sigma_I"],
            "alpha": immune_out["alpha"],
            "h": immune_out["h"],
            "delta_I": immune_out["delta_I"],
            "U_I0": immune_out["U_I0"],
            "gamma_I": immune_out["gamma_I"],
        },
        "fig": fig,
        "axes": axes,
    }



__all__ = list(globals().get("__all__", []))
__all__ += [
    "snaps_to_dataframe",
    "load_checkpoint_for_eval_bidir",
    "load_checkpoint_for_eval",
    "predict_one_step",
    "predict_pairs_over_snaps",
    "save_predictions",
    "plot_predictions_grid",
    "predict_and_plot_from_ckpt",
    "integrate_any_time",
    "plot_losses",
    "plot_comparison",
    "new_plot_comparisons",
    "plot_gene_trends",
    "integrate",
    "build_legacy_tumor_mass_curve",
    "integrate_tumor_driven_immune",
    "plot_tumor_immune_macro",
]


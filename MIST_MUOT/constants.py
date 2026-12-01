# -*- coding: utf-8 -*-


from __future__ import annotations
from pathlib import Path

# -----------------------------------------------------------------------------
# Paths
# -----------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "data"
EXPERIMENTS_DIR = ROOT_DIR / "experiments"
RESULTS_DIR = ROOT_DIR / "results"
LOGS_DIR = ROOT_DIR / "logs"

# -----------------------------------------------------------------------------
# Random seed / device
# -----------------------------------------------------------------------------
SEED = 42
DEFAULT_DEVICE = "cuda"

# -----------------------------------------------------------------------------
# time normalization
# -----------------------------------------------------------------------------
TIME_NORM_MODE = "shared_minmax"
TIME_REF = None
TIME_SCALE = None
TIME_ATOL = 1e-6

# -----------------------------------------------------------------------------
# macroeconomic data
# -----------------------------------------------------------------------------
MACRO_USE_RELATIVE = True
MACRO_LOSS_TYPE = "l1"
MACRO_REDUCTION = "mean"
MACRO_AVERAGE_OVER_POINTS = True
USE_MACRO = True
USE_MACRO_TUMOR = True
USE_MACRO_IMMUNE = False
LAMBDA_MACRO_TUMOR = 1.0
LAMBDA_MACRO_IMMUNE = 1.0

# tail macro defaults
USE_TAIL_MACRO = True
USE_TAIL_MACRO_TUMOR = True
USE_TAIL_MACRO_IMMUNE = False
LAMBDA_TAIL_MACRO_TUMOR = 0.5
LAMBDA_TAIL_MACRO_IMMUNE = 1.0
TAIL_MACRO_LOSS_TYPE = "l1"
TAIL_MACRO_REDUCTION = "mean"
TAIL_MACRO_MIN_POINTS = 1

# -----------------------------------------------------------------------------
# Slice level
# -----------------------------------------------------------------------------
USE_SLICE_MASS = False
LAMBDA_SLICE_MASS = 0.1
SLICE_OT_USE_UNIFORM_S1 = True
SLICE_OT_USE_UNIFORM_FWD = True
SLICE_OT_USE_UNIFORM_BWD = True

# -----------------------------------------------------------------------------
# model structure
# -----------------------------------------------------------------------------

DIM_X = 15
HIDDEN = 256
N_HIDDENS = 3
ACT = "Tanh"
LEARN_DZ_T = False
LEARN_DZ_I = False
DZ_T_INIT = 1.0
DZ_I_INIT = 1.0

# -----------------------------------------------------------------------------
# OT / GeomLoss
# -----------------------------------------------------------------------------
KAPPA1 = 1.0
LAMBDA_T = 1.0
LAMBDA_I = 1.0
OT_BACKEND = "tensorized"
OT_SCALING = 0.9
OT_DEBIAS = True
OT_N_PROBE = 2048

# -----------------------------------------------------------------------------
# Slice mass
# -----------------------------------------------------------------------------
KAPPA0 = 1.0
SLICE_MASS_REDUCTION = "mean"

# -----------------------------------------------------------------------------
# FP-PINN
# -----------------------------------------------------------------------------
FP_NORM = "l2"
LAMBDA_PINN = 1.0
LAMBDA_INIT_T = 0.2
LAMBDA_INIT_I = 0.2
KDE_BANDWIDTH = 0.2
TIME_KERNEL_BW = 0.0
TIME_KERNEL_MAX_REFS = 2
FP_WHICH = "xz"

# -----------------------------------------------------------------------------
# Stage-1 / Stage-2
# -----------------------------------------------------------------------------
S1_EPOCHS = 40
S1_LR = 2e-4
S1_GRAD_CLIP = 0.3

S2_EPOCHS = 40
S2_LR = 2e-4
S2_LR_S_SCALE = 3.0
S2_GRAD_CLIP = 0.5
S2_USE_BIDIR = True
S2_USE_ENERGY = True
S2_USE_FP = True
S2_LAMBDA_REC = 1.2
S2_LAMBDA_REC_BWD = 0.6
S2_LAMBDA_ENERGY = 1.5
S2_LAMBDA_ENERGY_BWD = 0.2
S2_LAMBDA_FP = 1.0
S2_LAMBDA_FP_BWD = 0.5
S2_ODE_METHOD = "rk4"
S2_ODE_STEP_SIZE = 0.05


S2_LR_DECAY_LAST = 15
S2_LR_MIN_FACTOR = 0.20
S2_LR_SCHEDULE = "cosine"


S2_TRAIN_S_INTERNAL = True
S2_TRAIN_S_EXT = False
S2_ALPHA_G_T = 1.0
S2_ALPHA_G_I = 1.0
S2_PSI_G = "huber"


LAMBDA_MASS_DATA = 0.0
MASS_DATA_MODE = "l1"
MASS_DATA_REDUCTION = "mean"

# -----------------------------------------------------------------------------
# Mechanism parameters (dimensionless)
# -----------------------------------------------------------------------------
MECH_CONSTRAINT = "positive"

MECH_PARAM_BOUNDS = {
    "lambda_T": (1e-4, 10.0),
    "K":        (1e-3, 20.0),
    "k":        (1e-4, 10.0),

    "sigma_I":  (1e-4, 10.0),
    "alpha":    (1e-4, 10.0),
    "h":        (1e-4, 20.0),

    # NEW
    "m":        (1e-6, 10.0),

    "delta_I":  (1e-4, 10.0),
}

MECH_INIT = {
    "init_lambda_T": 0.28,
    "init_K": 1.0,
    "init_k": 0.20,

    "init_sigma_I": 0.30,
    "init_alpha": 0.25,
    "init_h": 0.20,

    # NEW
    "init_m": 0.05,

    "init_delta_I": 0.50,
}


MECH_LEARN_FLAGS = {
    "learn_lambda_T": True,
    "learn_K": False,
    "learn_k": True,

    "learn_sigma_I": False,
    "learn_alpha": False,
    "learn_h": False,

    # NEW
    "learn_m": False,

    "learn_delta_I": False,
}


NU_MODE = "constant"
NU_DESCRIPTION = "Current version defaults to nu ≡ 1, where macroeconomic variables approximate total effective mass."

__all__ = [name for name in list(globals().keys()) if name.isupper()]

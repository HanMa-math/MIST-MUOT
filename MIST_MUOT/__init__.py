#__version__ = "0.1.0"  （原来代码）

# 便于 from yourpkg import RUOTFisherNoVz, ReconstructionLoss 等一行导入

"""
统一导出接口：
    from yourpkg import RUOTFisherNoVz, Mechanism, ReconstructionLoss, PINN_FokkerPlanck_Loss
或者模块化使用：
    from yourpkg import models, losses
"""
"""
from .ET_models import (
    Mechanism, RUOTFisherNoVz,
    VXNet, BZNet, SNet, S2Net,
    ODEFuncX, ODEFuncZ, ODEFuncXZLNW, ODEFuncXZLNW_M,
    rho_from_s, grad_log_rhoD_wrt_z
)

from .ET_losses import (
    WeightedOTLossXZ, GlobalMassPenalty, LocalKNNHinge, SimpleMMD,
    DMatchLoss, ReconstructionLoss, PINN_FokkerPlanck_Loss
)

__all__ = [
    # models
    "Mechanism", "RUOTFisherNoVz", "VXNet", "BZNet", "SNet", "S2Net",
    "ODEFuncX", "ODEFuncZ", "ODEFuncXZLNW", "ODEFuncXZLNW_M",
    "rho_from_s", "grad_log_rhoD_wrt_z",
    # losses
    "WeightedOTLossXZ", "GlobalMassPenalty", "LocalKNNHinge", "SimpleMMD",
    "DMatchLoss", "ReconstructionLoss", "PINN_FokkerPlanck_Loss",
]
"""


"""
from . import ET_models as models
from . import ET_losses as losses

# 常用对象直接抛出
from .ET_models import RUOTFisherNoVz, Mechanism, rho_from_s
from .ET_losses import ReconstructionLoss, PINN_FokkerPlanck_Loss

__all__ = [
    "models", "losses",
    "RUOTFisherNoVz", "Mechanism", "rho_from_s",
    "ReconstructionLoss", "PINN_FokkerPlanck_Loss",
]
"""
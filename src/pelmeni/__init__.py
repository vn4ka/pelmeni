'Pelmeni: piecewise-linear boosting dumplings.'

from .model import PelmeniCore, SoftObliviousTree, make_quantile_bins
from .linear_tree import PelmeniPLCore, SimplexTree
from .classifier import PelmeniClassifier
from .regressor import PelmeniRegressor

__all__ = [
    "PelmeniCore",
    "PelmeniPLCore",
    "SoftObliviousTree",
    "SimplexTree",
    "make_quantile_bins",
    "PelmeniClassifier",
    "PelmeniRegressor",
]

__version__ = "0.1.0"


def __getattr__(name):
    if name in ("PelmeniCoreGPU", "PelmeniPLCoreGPU"):
        if name == "PelmeniCoreGPU":
            from .gpu import PelmeniCoreGPU
            return PelmeniCoreGPU
        from .gpu_pl import PelmeniPLCoreGPU
        return PelmeniPLCoreGPU
    raise AttributeError(name)

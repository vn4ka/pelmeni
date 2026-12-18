'Pelmeni: v1 piecewise-linear trees and v2 memory-augmented spline networks.'

from .v1 import (
    PelmeniCore,
    PelmeniPLCore,
    SoftObliviousTree,
    SimplexTree,
    make_quantile_bins,
    PelmeniClassifier,
    PelmeniRegressor,
)
from .v2 import PiecewiseLinearEncoder, VarenikClassifier, VarenikRegressor

__all__ = [
    "PelmeniCore",
    "PelmeniPLCore",
    "SoftObliviousTree",
    "SimplexTree",
    "make_quantile_bins",
    "PelmeniClassifier",
    "PelmeniRegressor",
    "PiecewiseLinearEncoder",
    "VarenikClassifier",
    "VarenikRegressor",
]

__version__ = "0.2.0"


def __getattr__(name):
    if name in ("PelmeniCoreGPU", "PelmeniPLCoreGPU"):
        if name == "PelmeniCoreGPU":
            from .v1.gpu import PelmeniCoreGPU
            return PelmeniCoreGPU
        from .v1.gpu_pl import PelmeniPLCoreGPU
        return PelmeniPLCoreGPU
    raise AttributeError(name)

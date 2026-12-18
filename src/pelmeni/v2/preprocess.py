'Quantile piecewise-linear feature encoder.'

from __future__ import annotations

import numpy as np
from scipy.special import ndtri


class PiecewiseLinearEncoder:
    'Piecewise-linear encoding with quantile-normal or robust scaling.'

    def __init__(self, n_bins: int = 16, raw: str = "quant",
                 add_ple: bool = True, fill_unique: bool = True):
        self.n_bins = int(n_bins)
        self.raw = str(raw)
        self.add_ple = bool(add_ple)
        self.fill_unique = bool(fill_unique)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        self.cols_ = []
        self.out_dim_ = 0
        for j in range(X.shape[1]):
            col = X[:, j]
            u = np.unique(col)
            if len(u) <= 2:
                self.cols_.append(("bin", j, (float(u[0]), float(u[-1]))))
                self.out_dim_ += 1
                continue
            if self.raw == "quant":
                qgrid = np.unique(np.quantile(col, np.linspace(0.0, 1.0, 101)))
                rawinfo = ("quant", qgrid)
            else:
                med = float(np.median(col))
                q25, q75 = np.quantile(col, [0.25, 0.75])
                iqr = float(q75 - q25)
                scale = iqr if iqr > 1e-12 else float(np.std(col) + 1e-12)
                rawinfo = ("rob", (med, scale))
            edges = None
            if self.add_ple:
                qd = np.unique(np.quantile(col, np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]))
                if self.fill_unique and len(qd) < self.n_bins - 1 and len(u) > self.n_bins:
                    qu = np.unique(np.quantile(u, np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]))
                    qd = np.unique(np.concatenate([qd, qu]))
                edges = qd[(qd > u[0]) & (qd < u[-1])]
            self.cols_.append(("cont", j, (rawinfo, edges, float(u[0]), float(u[-1]))))
            self.out_dim_ += 1 + ((len(edges) + 1) if edges is not None else 0)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        parts = []
        for kind, j, info in self.cols_:
            col = X[:, j]
            if kind == "bin":
                lo, hi = info
                if hi <= lo:
                    parts.append(np.zeros((len(col), 1), dtype=np.float64))
                else:
                    parts.append((((col - lo) / (hi - lo)) * 2.0 - 1.0)[:, None])
                continue
            rawinfo, edges, cmin, cmax = info
            if rawinfo[0] == "quant":
                qs = rawinfo[1]
                if len(qs) < 2:
                    raw = np.zeros_like(col)
                else:
                    p = (np.searchsorted(qs, col) + 0.5) / len(qs)
                    raw = np.clip(ndtri(np.clip(p, 1e-3, 1.0 - 1e-3)), -4.0, 4.0)
            else:
                med, scale = rawinfo[1]
                raw = np.clip((col - med) / scale, -5.0, 5.0)
            parts.append(raw[:, None])
            if edges is not None:
                full = np.concatenate([[cmin], edges, [cmax]]) if len(edges) else np.array([cmin, cmax])
                bins = []
                for b in range(len(edges) + 1):
                    lo, hi = full[b], full[b + 1]
                    if hi <= lo:
                        bins.append((col >= hi).astype(np.float64))
                    else:
                        bins.append(np.clip((col - lo) / (hi - lo), 0.0, 1.0))
                parts.append(np.column_stack(bins))
        if not parts:
            return np.zeros((len(X), 1), dtype=np.float32)
        return np.hstack(parts).astype(np.float32)

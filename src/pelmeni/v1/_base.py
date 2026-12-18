'Shared estimator plumbing.'

from __future__ import annotations

import numpy as np

_COMMON = dict(
    n_estimators=500,
    learning_rate=0.1,
    max_depth=6,
    lam=1.0,
    h_init=0.03,
    h_min=1e-3,
    h_max=1.0,
    n_outer=2,
    n_inner=4,
    lr_gate=0.05,
    max_bins=128,
    subsample=None,
    colsample_bytree=None,
    split_strength=0.0,
    n_candidates=1,
    oblique_lr=0.0,
    oblique_decay=0.0,
    oblique_init="axis",
    oblique_sigma=0.3,
    h_init_mode="fixed",
    h_init_quantile=0.25,
    affine=False,
    affine_lam=None,
    asym=False,
    multiclass_shared=False,
    re_solve_inner=False,
    smooth_reg=0.0,
    center_bump=False,
    tree_aggregate="best",
    line_search=False,
    linear_base=False,
    spline_base=False,
    spline_knots=8,
    linear_lam=1.0,
    label_smoothing=0.0,
    calibrate=False,
    val_smoothing=0.0,
    huber_delta=0.0,
    tukey_delta=0.0,
    trim_delta=0.0,
    z2_threshold=0.0,
    z2_max_frac=0.25,
    early_stopping_rounds=None,
    n_bags=1,
    random_state=0,
    verbose=False,
    tree_type="simplex",
)


class _BaggedCore:
    'Average several seeded cores.'

    def __init__(self, cores, loss: str):
        self.cores = list(cores)
        self.loss = loss
        maxlen = max(len(c.history_["train"]) for c in self.cores)

        def padded(key):
            arrs = []
            for c in self.cores:
                h = np.asarray(c.history_[key], dtype=np.float64)
                if len(h) < maxlen:
                    h = np.concatenate([h, np.full(maxlen - len(h), h[-1])])
                arrs.append(h)
            return np.mean(arrs, axis=0).tolist()

        self.history_ = {"train": padded("train"), "val": padded("val")}
        bis = [int(getattr(c, "best_iteration_", 0)) for c in self.cores]
        self.best_iteration_ = int(round(float(np.median(bis)))) if any(b > 0 for b in bis) else 0
        self.n_trees_ = int(max(getattr(c, "n_trees_", 0) for c in self.cores))
        self.fit_time_ = float(sum(getattr(c, "fit_time_", 0.0) for c in self.cores))
        temps = [float(getattr(c, "temperature_", 1.0)) for c in self.cores]
        self.temperature_ = float(np.mean(temps))

    def _raw_predict(self, X, n_trees=None):
        preds = [c._raw_predict(X, n_trees=n_trees) for c in self.cores]
        return np.mean(preds, axis=0)

    def staged_raw_predict(self, X, step=1, include_init=True):
        gens = [c.staged_raw_predict(X, step=step, include_init=include_init) for c in self.cores]
        for items in zip(*gens):
            m = items[0][0]
            yield m, np.mean([it[1] for it in items], axis=0)


class _PelmeniWrapper:
    'Common parameter handling.'

    def __init__(self, **kwargs):
        self.device = kwargs.pop("device", "cpu")
        self.dtype = kwargs.pop("dtype", "float64")
        unknown = set(kwargs) - set(_COMMON)
        if unknown:
            raise TypeError(f"Unexpected parameters: {sorted(unknown)}")
        params = dict(_COMMON)
        params.update(kwargs)
        self.n_bags = int(params.pop("n_bags", 1))
        self.params = params
        self.core_ = None

    def _make_core(self, loss: str, seed_offset: int = 0):
        params = dict(self.params)
        if seed_offset:
            params["random_state"] = int(params.get("random_state", 0)) + int(seed_offset)
        tree_type = params.pop("tree_type", "multilinear")
        if str(self.device).startswith("cuda"):
            if params.pop("multiclass_shared", False):
                raise NotImplementedError("multiclass_shared is CPU-only")
            if params.pop("spline_base", False):
                raise NotImplementedError("spline_base is CPU-only")
            params.pop("spline_knots", None)
            params.pop("re_solve_inner", None)
            if params.pop("smooth_reg", 0.0):
                raise NotImplementedError("smooth_reg is CPU-only")
            if params.pop("split_strength", 0.0):
                raise NotImplementedError("split_strength is CPU-only")
            if tree_type == "simplex":
                from .gpu_pl import PelmeniPLCoreGPU
                return PelmeniPLCoreGPU(loss=loss, device=self.device, dtype=self.dtype, **params)
            from .gpu import PelmeniCoreGPU
            return PelmeniCoreGPU(loss=loss, device=self.device, dtype=self.dtype, **params)
        if tree_type == "simplex":
            from .linear_tree import PelmeniPLCore
            return PelmeniPLCore(loss=loss, **params)
        params.pop("multiclass_shared", None)
        params.pop("spline_base", None)
        params.pop("spline_knots", None)
        params.pop("split_strength", None)
        params.pop("re_solve_inner", None)
        params.pop("smooth_reg", None)
        from .model import PelmeniCore
        return PelmeniCore(loss=loss, device="cpu", **params)

    def _fit_model(self, loss: str, X, y, eval_set=None):
        nb = max(1, int(self.n_bags))
        if nb == 1:
            core = self._make_core(loss)
            core.fit(X, y, eval_set=eval_set)
            return core
        cores = []
        for b in range(nb):
            core = self._make_core(loss, seed_offset=101 * b)
            core.fit(X, y, eval_set=eval_set)
            cores.append(core)
        return _BaggedCore(cores, loss)

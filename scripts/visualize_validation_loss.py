'Cross-validated loss trajectories for Pelmeni and every baseline.'

from __future__ import annotations

import argparse
import json
import os
import time
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, NullFormatter
import numpy as np
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from pelmeni.v1.benchmark import _linear_only
from pelmeni.v1.classifier import PelmeniClassifier
from pelmeni.datasets import DISPLAY_NAMES, load_dataset
from pelmeni.v1.regressor import PelmeniRegressor

warnings.filterwarnings("ignore")

DATASETS = [
    "adult", "airfoil", "breast_cancer", "california",
    "concrete", "credit_g", "diabetes", "digits",
    "energy", "friedman1", "iris", "kin8nm",
    "magic", "phoneme", "spambase", "wine",
]

CURVE_MODELS = ["Pelmeni", "CatBoost", "LightGBM", "XGBoost",
                "HistGB", "RandomForest", "ExtraTrees"]
STATIC_MODELS = ["SVM", "Linear", "KNN"]
ALL_MODELS = ["Pelmeni", "CatBoost", "LightGBM", "XGBoost",
              "HistGB", "RandomForest", "ExtraTrees",
              "SVM", "Linear", "KNN"]

COLORS = {
    "Pelmeni": "#d62728",
    "CatBoost": "#1f77b4",
    "LightGBM": "#2ca02c",
    "XGBoost": "#9467bd",
    "HistGB": "#ff7f0e",
    "RandomForest": "#17becf",
    "ExtraTrees": "#8c564b",
    "SVM": "#3b3b3b",
    "Linear": "#7f7f7f",
    "KNN": "#bcbd22",
}

STYLES = {
    "Pelmeni": "-",
    "CatBoost": "-",
    "LightGBM": "-",
    "XGBoost": "-",
    "HistGB": "-",
    "RandomForest": "-",
    "ExtraTrees": "-",
    "SVM": "--",
    "Linear": ":",
    "KNN": "-.",
}

WIDTHS = {
    "Pelmeni": 2.5,
    "CatBoost": 1.7,
    "LightGBM": 1.7,
    "XGBoost": 1.7,
    "HistGB": 1.6,
    "RandomForest": 1.4,
    "ExtraTrees": 1.4,
    "SVM": 1.3,
    "Linear": 1.5,
    "KNN": 1.3,
}

STEPS = 500
STRIDE = 10
GRID = np.arange(0, STEPS + 1, STRIDE, dtype=int)
TREES = 300
STATIC_CAP = 4000
SEED = 42


def score_one(task, y, pred):
    if task == "regression":
        return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(pred, float)) ** 2)))
    P = np.asarray(pred, float)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
    P = np.clip(P, 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return float(log_loss(y, P, labels=np.arange(P.shape[1])))


def curve_metric(task, y, preds):
    preds = np.asarray(preds, float)
    if task == "regression":
        return np.sqrt(np.mean((preds - np.asarray(y, float)[None, :]) ** 2, axis=1))
    P = np.clip(preds, 1e-15, 1.0)
    P = P / P.sum(axis=-1, keepdims=True)
    n = len(y)
    T = P.shape[0]
    true = P[np.arange(T)[:, None], np.arange(n)[None, :], np.asarray(y, int)[None, :]]
    return -np.log(true).mean(axis=1)


def initial_loss(ds, ytr, yte):
    if ds.task == "regression":
        return score_one(ds.task, yte, np.full(len(yte), float(np.mean(ytr))))
    K = int(ds.n_classes)
    pri = np.bincount(np.asarray(ytr, int), minlength=K).astype(float)
    pri = np.clip(pri / max(pri.sum(), 1.0), 1e-15, 1.0)
    return score_one(ds.task, yte, np.tile(pri, (len(yte), 1)))


def predict_model(model, ds, X):
    if ds.task == "regression":
        return model.predict(X)
    return model.predict_proba(X)


class _LinearPathModel:
    def __init__(self, models, ds):
        self.models = models
        self.ds = ds

    def predict(self, X):
        if self.ds.task == "regression":
            return np.mean([m.predict(X) for m in self.models], axis=0)
        P = np.mean([m.predict_proba(X) for m in self.models], axis=0)
        if self.ds.n_classes == 2:
            return P[:, 1]
        return P

    def predict_proba(self, X):
        return np.mean([m.predict_proba(X) for m in self.models], axis=0)


def make_linear_path(ds, Xfit, yfit, Xval, yval, cfg, seed):
    models = []
    for alpha in cfg["alphas"]:
        c = _linear_only(float(alpha), ds.task)
        c.update(tree_type="simplex", random_state=seed)
        if ds.task == "classification":
            c.setdefault("val_smoothing", 0.02 if ds.n_classes == 2 else 0.0)
        Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
        models.append(Cls(**c).fit(Xfit, yfit, eval_set=(Xval, yval)))
    return _LinearPathModel(models, ds)


def fold_data(ds, fold):
    folds = 5 if len(ds.y) < 1700 else 3
    if ds.task == "classification":
        sp = StratifiedKFold(n_splits=folds, shuffle=True, random_state=SEED)
    else:
        sp = KFold(n_splits=folds, shuffle=True, random_state=SEED)
    tr, te = list(sp.split(ds.X, ds.y))[fold]
    Xtr, Xte, ytr, yte = ds.X[tr], ds.X[te], ds.y[tr], ds.y[te]
    strat = ytr if ds.task == "classification" else None
    _, Xin, _, yin = train_test_split(
        Xtr, ytr, test_size=0.18, random_state=SEED + fold * 17 + 100,
        stratify=strat)
    return Xtr, Xte, ytr, yte, Xin, yin


def pelmeni_fold_curve(ds, Xtr, Xte, ytr, yte, Xin, yin, entry, fold):
    cfg = dict(entry["params"])
    if cfg.get("linear_path"):
        model = make_linear_path(ds, Xtr, ytr, Xin, yin, cfg, SEED + fold)
        val = score_one(ds.task, yte, predict_model(model, ds, Xte))
        return np.full(len(GRID), val)
    best_iter = int(entry["best_iter"])
    stop = best_iter if 0 < best_iter <= STEPS else None
    fit_n = stop if stop is not None else STEPS
    cfg["n_estimators"] = int(fit_n)
    cfg["early_stopping_rounds"] = None
    Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
    model = Cls(**cfg).fit(Xtr, ytr, eval_set=(Xin, yin))
    vals = {0: initial_loss(ds, ytr, yte)}
    if ds.task == "regression":
        gen = model.staged_predict(Xte, step=STRIDE)
        for m, pred in gen:
            vals[int(m)] = score_one(ds.task, yte, pred)
    else:
        gen = model.staged_predict_proba(Xte, step=STRIDE)
        for m, pred in gen:
            vals[int(m)] = score_one(ds.task, yte, pred)
    last_key = max(vals)
    stop_val = vals[last_key]
    out = []
    for t in GRID:
        if stop is not None and t >= stop:
            out.append(stop_val)
        else:
            out.append(vals[int(t)])
    return np.asarray(out, float)


def init_constant(ds, ytr, yte):
    if ds.task == "regression":
        return np.full(len(yte), float(np.mean(ytr)))
    K = int(ds.n_classes)
    pri = np.bincount(np.asarray(ytr, int), minlength=K).astype(float)
    pri = pri / max(pri.sum(), 1.0)
    return np.tile(pri, (len(yte), 1))


def baseline_curve(ds, name, Xtr, Xte, ytr, yte, best_iter):
    best_iter = int(best_iter) + 1
    stop = best_iter if 0 < best_iter <= STEPS else None
    fit_n = stop if stop is not None else STEPS
    y0 = initial_loss(ds, ytr, yte)
    vals = {0: y0}
    if name == "CatBoost":
        from catboost import CatBoostClassifier, CatBoostRegressor
        common = dict(iterations=int(fit_n), learning_rate=0.05, depth=6,
                      random_seed=SEED, verbose=0, thread_count=1,
                      allow_writing_files=False)
        if ds.task == "regression":
            model = CatBoostRegressor(loss_function="RMSE", **common).fit(Xtr, ytr)
            get = lambda t: model.predict(Xte, ntree_end=t)
        else:
            lf = "Logloss" if ds.n_classes == 2 else "MultiClass"
            model = CatBoostClassifier(loss_function=lf, **common).fit(Xtr, ytr)
            get = lambda t: model.predict_proba(Xte, ntree_end=t)
    elif name == "LightGBM":
        import lightgbm as lgb
        common = dict(n_estimators=int(fit_n), learning_rate=0.05, num_leaves=31,
                      min_child_samples=20, subsample=0.9, subsample_freq=1,
                      colsample_bytree=0.8, random_state=SEED, n_jobs=1, verbose=-1)
        if ds.task == "regression":
            model = lgb.LGBMRegressor(**common).fit(Xtr, ytr)
            get = lambda t: model.predict(Xte, num_iteration=t)
        elif ds.n_classes == 2:
            model = lgb.LGBMClassifier(**common).fit(Xtr, ytr)
            get = lambda t: model.predict_proba(Xte, num_iteration=t)
        else:
            model = lgb.LGBMClassifier(**common).fit(Xtr, ytr)
            get = lambda t: model.predict_proba(Xte, num_iteration=t)
    elif name == "XGBoost":
        import xgboost as xgb
        common = dict(n_estimators=int(fit_n), learning_rate=0.05, max_depth=6,
                      subsample=0.9, colsample_bytree=0.8, random_state=SEED,
                      n_jobs=1, tree_method="hist")
        if ds.task == "regression":
            model = xgb.XGBRegressor(**common).fit(Xtr, ytr)
            get = lambda t: model.predict(Xte, iteration_range=(0, t))
        else:
            model = xgb.XGBClassifier(**common).fit(Xtr, ytr)
            get = lambda t: model.predict_proba(Xte, iteration_range=(0, t))
    else:
        raise ValueError(name)
    ts = [int(t) for t in GRID if 0 < t <= fit_n]
    if stop is not None and stop not in ts:
        ts.append(stop)
    for t in ts:
        vals[t] = score_one(ds.task, yte, get(int(t)))
    stop_val = vals[stop] if stop is not None else vals[max(vals)]
    out = []
    for t in GRID:
        if stop is not None and t >= stop:
            out.append(stop_val)
        else:
            out.append(vals[int(t)])
    return np.asarray(out, float)


def histgb_curve(ds, Xtr, Xte, ytr, yte):
    common = dict(max_iter=STEPS, learning_rate=0.05, max_leaf_nodes=31,
                  early_stopping=True, validation_fraction=0.15,
                  n_iter_no_change=80, random_state=SEED)
    if ds.task == "regression":
        model = HistGradientBoostingRegressor(**common).fit(Xtr, ytr)
        gen = model.staged_predict(Xte)
    else:
        model = HistGradientBoostingClassifier(**common).fit(Xtr, ytr)
        gen = model.staged_predict_proba(Xte)
    vals = {0: initial_loss(ds, ytr, yte)}
    total = 0
    for t, pred in enumerate(gen, start=1):
        total = t
        if t % STRIDE == 0 or t == model.n_iter_:
            vals[t] = score_one(ds.task, yte, pred)
    last = max(vals)
    freeze = last < STEPS
    out = []
    for t in GRID:
        tt = int(t)
        if freeze and tt >= last:
            out.append(vals[last])
        else:
            out.append(vals[tt])
    return np.asarray(out, float)


def forest_curve(ds, name, Xtr, Xte, ytr, yte):
    Cls = (RandomForestClassifier if ds.task == "classification" else RandomForestRegressor)
    if name == "ExtraTrees":
        Cls = (ExtraTreesClassifier if ds.task == "classification" else ExtraTreesRegressor)
    model = Cls(n_estimators=TREES, n_jobs=1, random_state=SEED).fit(Xtr, ytr)
    if ds.task == "regression":
        P = np.stack([est.predict(Xte) for est in model.estimators_], axis=0)
        norm = np.arange(1, TREES + 1, dtype=float)[:, None]
        preds = np.cumsum(P, axis=0) / norm
    else:
        K = len(model.classes_)
        stacked = []
        for est in model.estimators_:
            p = est.predict_proba(Xte)
            full = np.zeros((len(Xte), K), dtype=float)
            cols = np.searchsorted(model.classes_, est.classes_)
            full[:, cols] = p
            stacked.append(full)
        P = np.stack(stacked, axis=0)
        norm = np.arange(1, TREES + 1, dtype=float)[:, None, None]
        preds = np.cumsum(P, axis=0) / norm
    mets = curve_metric(ds.task, yte, preds)
    vals = {0: initial_loss(ds, ytr, yte)}
    for t in range(1, TREES + 1):
        vals[t] = float(mets[t - 1])
    out = []
    for t in GRID:
        tt = int(t)
        out.append(vals[min(tt, TREES)])
    return np.asarray(out, float)


def static_fold_loss(ds, Xtr, Xte, ytr, yte, seed):
    rng = np.random.default_rng(seed)
    if len(ytr) > STATIC_CAP:
        idx = rng.choice(len(ytr), STATIC_CAP, replace=False)
    else:
        idx = np.arange(len(ytr))
    Xs, ys = Xtr[idx], ytr[idx]
    out = {}
    if ds.task == "regression":
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xs, ys)
        out["Linear"] = score_one(ds.task, yte, mdl.predict(Xte))
        mdl = make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale")).fit(Xs, ys)
        out["SVM"] = score_one(ds.task, yte, mdl.predict(Xte))
        mdl = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, weights="distance")).fit(Xs, ys)
        out["KNN"] = score_one(ds.task, yte, mdl.predict(Xte))
    else:
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xs, ys)
        out["Linear"] = score_one(ds.task, yte, mdl.predict_proba(Xte))
        mdl = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", probability=True, random_state=SEED)).fit(Xs, ys)
        out["SVM"] = score_one(ds.task, yte, mdl.predict_proba(Xte))
        mdl = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, weights="distance")).fit(Xs, ys)
        out["KNN"] = score_one(ds.task, yte, mdl.predict_proba(Xte))
    return out


def compute_one(name, meta_path):
    t0 = time.time()
    print(f"[cv-curves] {name}", flush=True)
    with open(meta_path) as fh:
        meta = json.load(fh)[name]
    ds = load_dataset(name)
    folds = int(meta["folds"])
    curves = {m: [] for m in CURVE_MODELS}
    static = {m: [] for m in STATIC_MODELS}
    for fold in range(folds):
        Xtr, Xte, ytr, yte, Xin, yin = fold_data(ds, fold)
        curves["Pelmeni"].append(pelmeni_fold_curve(
            ds, Xtr, Xte, ytr, yte, Xin, yin, meta["Pelmeni"][fold], fold))
        for base in ("CatBoost", "LightGBM", "XGBoost"):
            curves[base].append(baseline_curve(
                ds, base, Xtr, Xte, ytr, yte, meta["best_iters"][base][fold]))
        curves["HistGB"].append(histgb_curve(ds, Xtr, Xte, ytr, yte))
        curves["RandomForest"].append(forest_curve(ds, "RandomForest", Xtr, Xte, ytr, yte))
        curves["ExtraTrees"].append(forest_curve(ds, "ExtraTrees", Xtr, Xte, ytr, yte))
        st = static_fold_loss(ds, Xtr, Xte, ytr, yte, SEED)
        for m in STATIC_MODELS:
            static[m].append(st[m])
        print(f"[cv-curves] {name} fold {fold + 1}/{folds}", flush=True)
    out = {"task": ds.task,
           "curves": {m: [float(x) for x in np.mean(v, axis=0)] for m, v in curves.items()},
           "refs": {m: float(np.mean(v)) for m, v in static.items()}}
    print(f"[cv-curves] {name} done in {time.time() - t0:.1f}s", flush=True)
    return name, out


def plot_curves(all_curves, out_path):
    fig, axes = plt.subplots(4, 4, figsize=(19.4, 12.8))
    for ax, name in zip(axes.ravel(), DATASETS):
        d = all_curves[name]
        task = d["task"]
        for model in CURVE_MODELS:
            if model not in d["curves"]:
                continue
            y = np.asarray(d["curves"][model], float)
            ax.plot(GRID, y, color=COLORS[model], ls=STYLES[model],
                    lw=WIDTHS[model], alpha=0.95, zorder=10 if model == "Pelmeni" else 3)
        for model in STATIC_MODELS:
            if model not in d["refs"]:
                continue
            ax.axhline(d["refs"][model], color=COLORS[model], ls=STYLES[model],
                       lw=WIDTHS[model], alpha=0.9)
        ax.set_title(DISPLAY_NAMES.get(name, name), fontsize=11, fontweight="bold")
        ax.set_xlim(0, STEPS)
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("step", fontsize=8)
        ax.set_ylabel("CV RMSE" if task == "regression" else "CV LogLoss", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)
    handles = [Line2D([0], [0], color=COLORS[m], ls=STYLES[m], lw=WIDTHS[m], label=m)
               for m in ALL_MODELS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=5, frameon=False, fontsize=10.5)
    fig.suptitle("Cross-validated loss vs step: Pelmeni and all baselines",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.015,
             "Same outer folds as honest nested CV (seed 42; 5 folds for n<1700, else 3); log y; "
             "500 steps / 300 trees. Pelmeni uses the inner-selected config per fold; curves freeze "
             "at inner-selected early stopping. Horizontal lines = static models.",
             ha="center", fontsize=8.5, color="0.35")
    fig.subplots_adjust(left=0.045, right=0.992, top=0.875, bottom=0.055,
                        wspace=0.17, hspace=0.30)
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    fig.savefig(out_path, dpi=170)
    plt.close(fig)
    print(f"saved {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="figures/val_loss_vs_step.png")
    ap.add_argument("--meta", default=os.path.join(os.path.dirname(__file__), "cv_curve_meta.json"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()
    names = [x for x in args.datasets.split(",") if x]
    all_curves = {}
    if args.workers <= 1:
        for name in names:
            key, val = compute_one(name, args.meta)
            all_curves[key] = val
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(compute_one, name, args.meta): name for name in names}
            for fut in as_completed(futs):
                key, val = fut.result()
                all_curves[key] = val
    order = {name: i for i, name in enumerate(DATASETS)}
    ordered = {k: all_curves[k] for k in sorted(all_curves, key=lambda k: order.get(k, 999))}
    plot_curves(ordered, args.out)


if __name__ == "__main__":
    main()

'Validation-loss trajectories for Pelmeni and every baseline.'

from __future__ import annotations

import argparse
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
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

from pelmeni.datasets import DISPLAY_NAMES, load_dataset
from pelmeni.classifier import PelmeniClassifier
from pelmeni.regressor import PelmeniRegressor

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
TREES = 300
STATIC_CAP = 4000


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


def split_fixed(ds):
    strat = ds.y if ds.task == "classification" else None
    Xtrv, _, ytrv, _ = train_test_split(ds.X, ds.y, test_size=0.2,
                                         random_state=0, stratify=strat)
    strat2 = ytrv if ds.task == "classification" else None
    Xtr, Xval, ytr, yval = train_test_split(Xtrv, ytrv, test_size=0.2,
                                             random_state=7, stratify=strat2)
    return Xtr, Xval, ytr, yval


def pelmeni_curve(ds, Xtr, ytr, Xval, yval):
    cfg = dict(
        tree_type="simplex", max_depth=5, learning_rate=0.08, lam=0.5,
        h_init=0.08, n_outer=1, n_inner=4, lr_gate=0.05, n_candidates=1,
        subsample=0.9, colsample_bytree=0.7, max_bins=128,
        n_estimators=STEPS, early_stopping_rounds=None, calibrate=False,
        random_state=0,
    )
    Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
    m = Cls(**cfg).fit(Xtr, ytr, eval_set=(Xval, yval))
    val = np.asarray(m.history_["val"], float)
    if ds.task == "regression":
        val = np.sqrt(val)
    return val


def boosting_curves(ds, Xtr, ytr, Xval, yval):
    out = {}
    try:
        from catboost import CatBoostClassifier, CatBoostRegressor
        if ds.task == "regression":
            m = CatBoostRegressor(iterations=STEPS, learning_rate=0.05, depth=6,
                                  loss_function="RMSE", random_seed=0, verbose=0,
                                  thread_count=1, allow_writing_files=False)
            m.fit(Xtr, ytr, eval_set=(Xval, yval))
            out["CatBoost"] = m.get_evals_result()["validation"]["RMSE"]
        else:
            lf = "Logloss" if ds.n_classes == 2 else "MultiClass"
            m = CatBoostClassifier(iterations=STEPS, learning_rate=0.05, depth=6,
                                   loss_function=lf, random_seed=0, verbose=0,
                                   thread_count=1, allow_writing_files=False)
            m.fit(Xtr, ytr, eval_set=(Xval, yval))
            ev = m.get_evals_result()["validation"]
            out["CatBoost"] = ev[next(iter(ev))]
    except Exception as exc:
        print(f"  CatBoost failed: {exc}", flush=True)

    try:
        import lightgbm as lgb
        common = dict(n_estimators=STEPS, learning_rate=0.05, num_leaves=31,
                      min_child_samples=20, subsample=0.9, subsample_freq=1,
                      colsample_bytree=0.8, random_state=0, n_jobs=1, verbose=-1)
        if ds.task == "regression":
            m = lgb.LGBMRegressor(metric="rmse", **common).fit(
                Xtr, ytr, eval_set=[(Xval, yval)])
        elif ds.n_classes == 2:
            m = lgb.LGBMClassifier(metric="binary_logloss", **common).fit(
                Xtr, ytr, eval_set=[(Xval, yval)])
        else:
            m = lgb.LGBMClassifier(metric="multi_logloss", **common).fit(
                Xtr, ytr, eval_set=[(Xval, yval)])
        ev = m.evals_result_["valid_0"]
        out["LightGBM"] = ev[next(iter(ev))]
    except Exception as exc:
        print(f"  LightGBM failed: {exc}", flush=True)

    try:
        import xgboost as xgb
        common = dict(n_estimators=STEPS, learning_rate=0.05, max_depth=6,
                      subsample=0.9, colsample_bytree=0.8, random_state=0,
                      n_jobs=1, tree_method="hist")
        if ds.task == "regression":
            m = xgb.XGBRegressor(eval_metric="rmse", **common)
            m.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
            out["XGBoost"] = m.evals_result()["validation_0"]["rmse"]
        else:
            evm = "logloss" if ds.n_classes == 2 else "mlogloss"
            m = xgb.XGBClassifier(eval_metric=evm, **common)
            m.fit(Xtr, ytr, eval_set=[(Xval, yval)], verbose=False)
            out["XGBoost"] = m.evals_result()["validation_0"][evm]
    except Exception as exc:
        print(f"  XGBoost failed: {exc}", flush=True)
    return out


def histgb_curve(ds, Xtr, ytr, Xval, yval):
    if ds.task == "regression":
        m = HistGradientBoostingRegressor(
            max_iter=STEPS, learning_rate=0.05, max_leaf_nodes=31,
            early_stopping=False, random_state=0)
        m.fit(Xtr, ytr)
        preds = np.asarray([p for p in m.staged_predict(Xval)], float)
    else:
        m = HistGradientBoostingClassifier(
            max_iter=STEPS, learning_rate=0.05, max_leaf_nodes=31,
            early_stopping=False, random_state=0)
        m.fit(Xtr, ytr)
        preds = np.asarray([p for p in m.staged_predict_proba(Xval)], float)
    return curve_metric(ds.task, yval, preds)


def forest_curve(ds, Xtr, ytr, Xval, yval):
    out = {}
    for name, Cls in (("RandomForest", RandomForestClassifier if ds.task == "classification" else RandomForestRegressor),
                      ("ExtraTrees", ExtraTreesClassifier if ds.task == "classification" else ExtraTreesRegressor)):
        m = Cls(n_estimators=TREES, n_jobs=1, random_state=0)
        m.fit(Xtr, ytr)
        if ds.task == "regression":
            P = np.stack([est.predict(Xval) for est in m.estimators_], axis=0)
            norm = np.arange(1, TREES + 1, dtype=float)[:, None]
            preds = np.cumsum(P, axis=0) / norm
        else:
            K = len(m.classes_)
            stacked = []
            for est in m.estimators_:
                p = est.predict_proba(Xval)
                full = np.zeros((len(Xval), K), dtype=float)
                cols = np.searchsorted(m.classes_, est.classes_)
                full[:, cols] = p
                stacked.append(full)
            P = np.stack(stacked, axis=0)
            norm = np.arange(1, TREES + 1, dtype=float)[:, None, None]
            preds = np.cumsum(P, axis=0) / norm
        out[name] = curve_metric(ds.task, yval, preds)
    return out


def static_models(ds, Xtr, ytr, Xval, yval):
    out = {}
    rng = np.random.default_rng(0)
    if len(ytr) > STATIC_CAP:
        idx = rng.choice(len(ytr), STATIC_CAP, replace=False)
    else:
        idx = np.arange(len(ytr))
    Xs, ys = Xtr[idx], ytr[idx]
    if ds.task == "regression":
        mdl = make_pipeline(StandardScaler(), Ridge(alpha=1.0)).fit(Xs, ys)
        out["Linear"] = score_one(ds.task, yval, mdl.predict(Xval))
        mdl = make_pipeline(StandardScaler(), SVR(C=10.0, gamma="scale")).fit(Xs, ys)
        out["SVM"] = score_one(ds.task, yval, mdl.predict(Xval))
        mdl = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, weights="distance")).fit(Xs, ys)
        out["KNN"] = score_one(ds.task, yval, mdl.predict(Xval))
    else:
        mdl = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xs, ys)
        out["Linear"] = score_one(ds.task, yval, mdl.predict_proba(Xval))
        mdl = make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", probability=True, random_state=0)).fit(Xs, ys)
        out["SVM"] = score_one(ds.task, yval, mdl.predict_proba(Xval))
        mdl = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, weights="distance")).fit(Xs, ys)
        out["KNN"] = score_one(ds.task, yval, mdl.predict_proba(Xval))
    return out


def compute_one(name):
    t0 = time.time()
    print(f"[curves] {name}", flush=True)
    ds = load_dataset(name)
    Xtr, Xval, ytr, yval = split_fixed(ds)
    curves = {"Pelmeni": pelmeni_curve(ds, Xtr, ytr, Xval, yval)}
    curves.update(boosting_curves(ds, Xtr, ytr, Xval, yval))
    curves["HistGB"] = histgb_curve(ds, Xtr, ytr, Xval, yval)
    curves.update(forest_curve(ds, Xtr, ytr, Xval, yval))
    refs = static_models(ds, Xtr, ytr, Xval, yval)
    out = {"task": ds.task, "curves": {k: [float(x) for x in v] for k, v in curves.items()},
           "refs": {k: float(v) for k, v in refs.items()}}
    print(f"[curves] {name} done in {time.time() - t0:.1f}s", flush=True)
    return name, out


def plot_curves(all_curves, out_path):
    fig, axes = plt.subplots(4, 4, figsize=(19.4, 12.6))
    for ax, name in zip(axes.ravel(), DATASETS):
        d = all_curves[name]
        task = d["task"]
        for model in CURVE_MODELS:
            if model not in d["curves"]:
                continue
            y = np.asarray(d["curves"][model], float)
            ax.plot(np.arange(len(y)), y, color=COLORS[model], ls=STYLES[model],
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
        ax.set_ylabel("val RMSE" if task == "regression" else "val LogLoss", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.22)
    handles = [Line2D([0], [0], color=COLORS[m], ls=STYLES[m], lw=WIDTHS[m], label=m)
               for m in ALL_MODELS]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.945),
               ncol=5, frameon=False, fontsize=10.5)
    fig.suptitle("Validation loss vs step: Pelmeni and all baselines",
                 fontsize=15, fontweight="bold", y=0.985)
    fig.text(0.5, 0.012,
             "Fixed train/val split (random_state=0/7), 500 steps for boosting models and "
             f"{TREES} trees for RF/ExtraTrees; horizontal lines = static models"
             + f" (SVM/KNN trained on <= {STATIC_CAP} rows).",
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
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--datasets", default=",".join(DATASETS))
    args = ap.parse_args()
    names = [x for x in args.datasets.split(",") if x]
    all_curves = {}
    if args.workers <= 1:
        for name in names:
            key, val = compute_one(name)
            all_curves[key] = val
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(compute_one, name): name for name in names}
            for fut in as_completed(futs):
                key, val = fut.result()
                all_curves[key] = val
    order = {name: i for i, name in enumerate(DATASETS)}
    ordered = {k: all_curves[k] for k in sorted(all_curves, key=lambda k: order.get(k, 999))}
    plot_curves(ordered, args.out)


if __name__ == "__main__":
    main()

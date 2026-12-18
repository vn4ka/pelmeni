'Training-curve helpers.'

from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np

from ..datasets import load_dataset
from .benchmark import compute_metric, pelmeni_portfolio

warnings.filterwarnings("ignore")

DEFAULT_ITERS = 600

CURVE_TAGS = {
    "diabetes": "affine_lin",
    "concrete": "affine_lin",
    "airfoil": "deep",
    "energy": "sharp",
    "kin8nm": "smooth",
    "california": "smooth",
    "breast_cancer": "linear_base",
    "credit_g": "sparse_dim",
    "phoneme": "deep_reg",
    "spambase": "sparse_dim",
    "digits": "digit_style",
    "wine": "reg_d3_lam5",
    "iris": "reg_d3_lam5",
    "adult": "sparse_dim",
    "magic": "sparse_dim",
    "friedman1": "smooth",
}


def _get_cfg(dataset, ds, n):
    from .benchmark import _fixed_pelmeni_config, P_REGRESSION, P_BINARY, P_TINY_MULTI, P_MULTICLASS



    if dataset == "diabetes":
        return "smooth", dict(P_REGRESSION[0][1])
    if dataset == "breast_cancer":
        return "trees_lin", dict(P_BINARY[1][1])
    if dataset in ("wine", "iris"):
        return "reg_d3_lam5", dict(P_TINY_MULTI[0][1])
    fx = _fixed_pelmeni_config(dataset, ds.task)
    if fx is not None and int(fx[1].get("n_estimators", 1)) > 0:
        if dataset == "digits":
            return fx
        return fx
    plist = pelmeni_portfolio(dataset, ds.task, ds.n_classes, n, ds.X.shape[1])
    return plist[0]


def run_curves(dataset: str, outdir: str = "results", max_iter: int = DEFAULT_ITERS, seed: int = 0):
    from sklearn.model_selection import train_test_split
    from .classifier import PelmeniClassifier
    from .regressor import PelmeniRegressor
    ds = load_dataset(dataset)
    strat = ds.y if ds.task == "classification" else None
    Xtrv, Xte, ytrv, yte = train_test_split(ds.X, ds.y, test_size=0.2, random_state=seed, stratify=strat)
    strat2 = ytrv if ds.task == "classification" else None
    Xtr, Xval, ytr, yval = train_test_split(Xtrv, ytrv, test_size=0.2, random_state=seed + 7, stratify=strat2)
    K = ds.n_classes
    out = dict(dataset=dataset, task=ds.task, metric_name="RMSE" if ds.task == "regression" else "LogLoss")
    t0 = time.time()
    print(f"[curves:{dataset}] train={len(ytr)} val={len(yval)} test={len(yte)}", flush=True)


    tag, cfg = _get_cfg(dataset, ds, len(ds.y))
    c = dict(cfg)
    c.update(tree_type="simplex", random_state=seed, n_estimators=max_iter, early_stopping_rounds=None)

    c["calibrate"] = False
    Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
    m = Cls(**c).fit(Xtr, ytr, eval_set=(Xval, yval))
    tr = np.asarray(m.history_["train"], dtype=float)
    va = np.asarray(m.history_["val"], dtype=float)
    if ds.task == "regression":
        tr = np.sqrt(tr); va = np.sqrt(va)
    out["pelmeni"] = dict(tag=tag, cfg=c, train=tr, val=va)
    if ds.task == "regression":
        out["pelmeni"]["test"] = compute_metric(ds.task, yte, m.predict(Xte))
    else:
        out["pelmeni"]["test"] = compute_metric(ds.task, yte, m.predict_proba(Xte))
    print(f"  Pelmeni[{tag}] best val {va.min():.5f} @ {int(np.argmin(va))}", flush=True)


    try:
        from catboost import CatBoostRegressor, CatBoostClassifier
        if ds.task == "regression":
            cb = CatBoostRegressor(iterations=max_iter, learning_rate=0.05, depth=6, loss_function="RMSE",
                                   random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
            cb.fit(Xtr, ytr, eval_set=(Xval, yval))
            ev = cb.get_evals_result()
            trc = ev["learn"]["RMSE"]; vac = ev["validation"]["RMSE"]
        else:
            lf = "Logloss" if K == 2 else "MultiClass"
            cb = CatBoostClassifier(iterations=max_iter, learning_rate=0.05, depth=6, loss_function=lf,
                                    random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
            cb.fit(Xtr, ytr, eval_set=(Xval, yval))
            ev = cb.get_evals_result()
            key_tr = list(ev["learn"].keys())[0]; key_va = list(ev["validation"].keys())[0]
            trc = ev["learn"][key_tr]; vac = ev["validation"][key_va]
        out["catboost"] = dict(train=np.asarray(trc, float), val=np.asarray(vac, float))
        print(f"  CatBoost best val {min(vac):.5f} @ {int(np.argmin(vac))}", flush=True)
    except Exception as e:
        print("  CatBoost failed", e, flush=True)


    try:
        import lightgbm as lgb
        if ds.task == "regression":
            lg = lgb.LGBMRegressor(n_estimators=max_iter, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                   subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                   n_jobs=2, verbose=-1, metric="rmse")
        elif K == 2:
            lg = lgb.LGBMClassifier(n_estimators=max_iter, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                    subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                    n_jobs=2, verbose=-1, metric="binary_logloss")
        else:
            lg = lgb.LGBMClassifier(n_estimators=max_iter, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                    subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                    n_jobs=2, verbose=-1, metric="multi_logloss")
        lg.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xval, yval)], eval_names=["train", "valid"])
        ev = lg.evals_result_
        mk = list(ev["train"].keys())[0]
        trl = ev["train"][mk]; val = ev["valid"][mk]
        if ds.task == "regression" and mk in ("l2", "mse"):
            trl = np.sqrt(np.asarray(trl)); val = np.sqrt(np.asarray(val))
        out["lgbm"] = dict(train=np.asarray(trl, float), val=np.asarray(val, float), metric=mk)
        print(f"  LightGBM best val {min(val):.5f} @ {int(np.argmin(val))}", flush=True)
    except Exception as e:
        print("  LightGBM failed", e, flush=True)


    try:
        import xgboost as xgb
        if ds.task == "regression":
            xg = xgb.XGBRegressor(n_estimators=max_iter, learning_rate=0.05, max_depth=6, subsample=0.9,
                                  colsample_bytree=0.8, random_state=seed, n_jobs=2, tree_method="hist",
                                  eval_metric="rmse")
            xg.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xval, yval)], verbose=False)
            ev = xg.evals_result()
            trx = ev["validation_0"]["rmse"]; vax = ev["validation_1"]["rmse"]
        else:
            evm = "logloss" if K == 2 else "mlogloss"
            xg = xgb.XGBClassifier(n_estimators=max_iter, learning_rate=0.05, max_depth=6, subsample=0.9,
                                   colsample_bytree=0.8, random_state=seed, n_jobs=2, tree_method="hist",
                                   eval_metric=evm)
            xg.fit(Xtr, ytr, eval_set=[(Xtr, ytr), (Xval, yval)], verbose=False)
            ev = xg.evals_result()
            trx = ev["validation_0"][evm]; vax = ev["validation_1"][evm]
        out["xgb"] = dict(train=np.asarray(trx, float), val=np.asarray(vax, float))
        print(f"  XGBoost best val {min(vax):.5f} @ {int(np.argmin(vax))}", flush=True)
    except Exception as e:
        print("  XGBoost failed", e, flush=True)


    refs = {}
    try:
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge, LogisticRegression
        from sklearn.svm import SVR, SVC
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        if ds.task == "regression":
            models = {
                "Linear": make_pipeline(StandardScaler(), Ridge(alpha=1.0)),
                "SVM": make_pipeline(StandardScaler(), SVR(C=10.0, epsilon=0.1, gamma="scale")),
                "RandomForest": RandomForestRegressor(n_estimators=300, n_jobs=2, random_state=seed, max_features=0.7),
            }
        else:
            models = {
                "Linear": make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
                "SVM": make_pipeline(StandardScaler(), SVC(C=10.0, gamma="scale", probability=True, random_state=seed)),
                "RandomForest": RandomForestClassifier(n_estimators=300, n_jobs=2, random_state=seed),
            }
        for name, mdl in models.items():
            Xfit, yfit = Xtr, ytr
            if name == "SVM" and len(ytr) > 4000:
                rng = np.random.default_rng(seed)
                idx = rng.choice(len(ytr), 4000, replace=False)
                Xfit, yfit = Xtr[idx], ytr[idx]
            mdl.fit(Xfit, yfit)
            if ds.task == "regression":
                mtr = compute_metric(ds.task, yfit, mdl.predict(Xfit))
                mva = compute_metric(ds.task, yval, mdl.predict(Xval))
            else:
                mtr = compute_metric(ds.task, yfit, mdl.predict_proba(Xfit))
                mva = compute_metric(ds.task, yval, mdl.predict_proba(Xval))
            refs[name] = dict(train=float(mtr), val=float(mva))
            print(f"  {name}: train {mtr:.5f} val {mva:.5f}", flush=True)
    except Exception as e:
        print("  refs failed", e, flush=True)
    out["refs"] = refs
    out["elapsed"] = time.time() - t0
    os.makedirs(outdir, exist_ok=True)
    def _def(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer)):
            return float(o)
        return str(o)
    np.savez(os.path.join(outdir, f"curves_{dataset}.npz"), data=json.dumps(out, default=_def))
    return out


if __name__ == "__main__":
    import sys
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--iters", type=int, default=DEFAULT_ITERS)
    args = ap.parse_args()
    run_curves(args.dataset, args.out, args.iters)

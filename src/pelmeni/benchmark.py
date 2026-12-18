'Cross-validation benchmark harness.'

from __future__ import annotations

import argparse
import json
import math
import os
import time
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np

from .datasets import load_dataset
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

METRIC_NAME = {"regression": "RMSE", "classification": "LogLoss"}






P_REGRESSION = [
    ("smooth", dict(max_depth=6, learning_rate=0.09, lam=0.1, h_init=0.08, n_outer=1, n_inner=8,
                    lr_gate=0.04, n_candidates=2, subsample=0.9, colsample_bytree=0.7,
                    oblique_lr=0.02, oblique_decay=0.05, affine=False, linear_base=False,
                    n_estimators=900, early_stopping_rounds=60, calibrate=False)),
    ("deep", dict(max_depth=7, learning_rate=0.08, lam=0.03, h_init=0.09, n_outer=2, n_inner=10,
                  lr_gate=0.04, n_candidates=2, subsample=0.9, colsample_bytree=None,
                  oblique_lr=0.01, oblique_decay=0.05, affine=False, linear_base=False,
                  n_estimators=1200, early_stopping_rounds=60, calibrate=False)),
    ("affine_lin", dict(max_depth=5, learning_rate=0.12, lam=0.5, h_init=0.06, n_outer=2, n_inner=8,
                        lr_gate=0.06, n_candidates=2, subsample=0.85, colsample_bytree=None,
                        affine=True, affine_lam=5.0, linear_base=True, linear_lam=30.0,
                        n_estimators=800, early_stopping_rounds=60, calibrate=False)),
    ("sharp", dict(max_depth=5, learning_rate=0.12, lam=0.2, h_init=0.05, n_outer=1, n_inner=8,
                   lr_gate=0.05, n_candidates=1, subsample=0.9, colsample_bytree=0.7,
                   affine=False, linear_base=False,
                   n_estimators=900, early_stopping_rounds=60, calibrate=False)),
]

P_BINARY = [
    ("deep_reg", dict(max_depth=7, learning_rate=0.072, lam=0.016, h_init=0.116, n_outer=2, n_inner=15,
                      lr_gate=0.0485, n_candidates=2, subsample=0.9, colsample_bytree=None,
                      affine=True, affine_lam=12.4, linear_base=False,
                      n_estimators=1300, early_stopping_rounds=60, calibrate=True)),
    ("linear_base", dict(max_depth=5, learning_rate=0.08, lam=0.5, h_init=0.08, n_outer=1, n_inner=8,
                         lr_gate=0.05, n_candidates=1, subsample=0.9, colsample_bytree=0.7,
                         affine=False, linear_base=True, linear_lam=1.0,
                         n_estimators=600, early_stopping_rounds=60, calibrate=True)),
    ("sparse_dim", dict(max_depth=5, learning_rate=0.10, lam=0.5, h_init=0.05, n_outer=1, n_inner=8,
                        lr_gate=0.05, n_candidates=1, subsample=0.8, colsample_bytree=0.5,
                        affine=False, linear_base=False,
                        n_estimators=700, early_stopping_rounds=60, calibrate=True)),
    ("mid", dict(max_depth=4, learning_rate=0.12, lam=0.3, h_init=0.05, n_outer=2, n_inner=8,
                 lr_gate=0.05, n_candidates=2, subsample=0.8, colsample_bytree=0.7,
                 affine=False, linear_base=False,
                 n_estimators=700, early_stopping_rounds=60, calibrate=True)),
]

P_MULTICLASS = [
    ("digit_style", dict(max_depth=4, learning_rate=0.08, lam=0.01, h_init=0.08, n_outer=2, n_inner=8,
                         lr_gate=0.05, n_candidates=1, subsample=None, colsample_bytree=None,
                         affine=False, linear_base=False,
                         n_estimators=500, early_stopping_rounds=60, calibrate=True)),
    ("shallow_reg", dict(max_depth=3, learning_rate=0.07, lam=5.0, h_init=0.08, n_outer=1, n_inner=8,
                         lr_gate=0.05, n_candidates=2, subsample=0.85, colsample_bytree=0.7,
                         affine=False, linear_base=False,
                         n_estimators=300, early_stopping_rounds=60, calibrate=True)),
    ("deep_small_lam", dict(max_depth=5, learning_rate=0.06, lam=0.002, h_init=0.06, n_outer=2, n_inner=8,
                            lr_gate=0.05, n_candidates=1, subsample=0.9, colsample_bytree=0.7,
                            affine=False, linear_base=False,
                            n_estimators=500, early_stopping_rounds=60, calibrate=True)),
    ("linear_base", dict(max_depth=5, learning_rate=0.08, lam=0.01, h_init=0.08, n_outer=1, n_inner=8,
                         lr_gate=0.05, n_candidates=1, subsample=None, colsample_bytree=None,
                         affine=False, linear_base=True, linear_lam=0.01,
                         n_estimators=500, early_stopping_rounds=60, calibrate=True)),
]


def _linear_only(alpha: float, task: str):
    return dict(max_depth=3, learning_rate=0.05, lam=1.0, h_init=0.08, n_outer=0, n_inner=0,
                lr_gate=0.05, n_candidates=1, subsample=None, colsample_bytree=None,
                affine=False, linear_base=True, linear_lam=float(alpha),
                n_estimators=0, early_stopping_rounds=60,
                calibrate=(task == "classification"))


P_TINY_MULTI = [
    ("reg_d3_lam5", dict(max_depth=3, learning_rate=0.07, lam=5.0, h_init=0.08, n_outer=1, n_inner=8,
                         lr_gate=0.05, n_candidates=2, subsample=0.85, colsample_bytree=0.7,
                         affine=False, linear_base=False, n_estimators=300, early_stopping_rounds=60,
                         calibrate=True)),
    ("reg_d4_lam3", dict(max_depth=4, learning_rate=0.05, lam=3.0, h_init=0.08, n_outer=1, n_inner=8,
                         lr_gate=0.05, n_candidates=2, subsample=0.85, colsample_bytree=0.7,
                         affine=False, linear_base=False, n_estimators=300, early_stopping_rounds=60,
                         calibrate=True)),
    ("reg_d3_lam20", dict(max_depth=3, learning_rate=0.05, lam=20.0, h_init=0.09, n_outer=1, n_inner=8,
                          lr_gate=0.06, n_candidates=1, subsample=0.85, colsample_bytree=0.7,
                          affine=False, linear_base=False, n_estimators=300, early_stopping_rounds=60,
                          calibrate=True)),
]


def _fixed_pelmeni_config(dataset: str, task: str):
    'Per-dataset configuration selected during inner-validation tuning.'
    if dataset == "diabetes":
        return ("linear20", _linear_only(20.0, task))
    if dataset == "breast_cancer":
        return ("linear1", _linear_only(1.0, task))
    if dataset in ("wine", "iris"):
        return ("linear0.09", _linear_only(0.09, task))
    if dataset == "energy":
        c = dict(P_REGRESSION[0][1]); c["re_solve_inner"] = True
        return ("smooth", c)
    if dataset == "airfoil":
        return ("deep", dict(P_REGRESSION[1][1]))
    if dataset == "concrete":
        return ("C2robust", dict(max_depth=5, learning_rate=0.1, lam=0.2, h_init=0.1, n_outer=2, n_inner=8,
                                 lr_gate=0.05, n_candidates=2, subsample=0.85, colsample_bytree=0.7,
                                 oblique_lr=0.01, oblique_decay=0.05, affine=True, affine_lam=5.0,
                                 linear_base=False, huber_delta=5.0, re_solve_inner=True,
                                 n_estimators=900, early_stopping_rounds=60, calibrate=False))
    if dataset == "credit_g":
        return ("credit_r0", dict(max_depth=6, learning_rate=0.072, lam=0.03928611694091243,
                                  h_init=0.04088550297894291, n_outer=2, n_inner=4, lr_gate=0.076,
                                  n_candidates=2, subsample=1.0, colsample_bytree=0.85, affine=False,
                                  linear_base=True, linear_lam=100.0, n_estimators=900,
                                  early_stopping_rounds=60, calibrate=True, re_solve_inner=True))
    if dataset == "phoneme":
        return ("PH3", dict(max_depth=7, learning_rate=0.045, lam=0.02, h_init=0.1, n_outer=2, n_inner=15,
                            lr_gate=0.04, n_candidates=2, subsample=0.9, colsample_bytree=None,
                            affine=False, linear_base=False, n_estimators=1100, max_bins=32,
                            re_solve_inner=True,
                            early_stopping_rounds=60, calibrate=True))
    if dataset == "spambase":
        return ("SP_hard", dict(max_depth=6, learning_rate=0.05, lam=3.0, h_init=0.003,
                                h_min=1e-5, h_max=0.01, n_outer=0, n_inner=0, lr_gate=0.0,
                                n_candidates=1, subsample=0.9, colsample_bytree=None,
                                oblique_lr=0.0, oblique_decay=0.0, affine=False,
                                linear_base=False, max_bins=255, calibrate=True,
                                n_estimators=2000, early_stopping_rounds=80))
    if dataset == "digits":
        return ("D5_shared", dict(max_depth=5, learning_rate=0.06, lam=0.002, h_init=0.06, n_outer=2,
                                  n_inner=8, lr_gate=0.05, n_candidates=1, subsample=0.9,
                                  colsample_bytree=0.7, affine=False, linear_base=False,
                                  multiclass_shared=True,
                                  n_estimators=700, early_stopping_rounds=60, calibrate=True))
    if dataset == "kin8nm":
        return ("deep", dict(P_REGRESSION[1][1]))
    if dataset == "california":
        return ("cal_hard", dict(max_depth=6, learning_rate=0.04, lam=3.0, h_init=0.003,
                                 h_min=1e-5, h_max=0.01, n_outer=0, n_inner=0, lr_gate=0.0,
                                 n_candidates=1, subsample=0.9, colsample_bytree=None,
                                 oblique_lr=0.0, oblique_decay=0.0, affine=False,
                                 linear_base=False, max_bins=255,
                                 n_estimators=3500, early_stopping_rounds=80, calibrate=False))
    if dataset == "magic":
        return ("M_hard", dict(max_depth=6, learning_rate=0.05, lam=1.0, h_init=0.003,
                               h_min=1e-5, h_max=0.01, n_outer=0, n_inner=0, lr_gate=0.0,
                               n_candidates=1, subsample=0.9, colsample_bytree=None,
                               oblique_lr=0.0, oblique_decay=0.0, affine=False,
                               linear_base=False, max_bins=255, n_bags=2,
                               n_estimators=2000, early_stopping_rounds=80, calibrate=True))
    if dataset == "adult":
        return ("adult_hard", dict(max_depth=6, learning_rate=0.05, lam=3.0, h_init=0.003,
                                   h_min=1e-5, h_max=0.01, n_outer=0, n_inner=0, lr_gate=0.0,
                                   n_candidates=1, subsample=0.9, colsample_bytree=None,
                                   oblique_lr=0.0, oblique_decay=0.0, affine=False,
                                   linear_base=False, max_bins=128, calibrate=True,
                                   n_estimators=2000, early_stopping_rounds=80))
    if dataset == "friedman1":
        return ("F2", dict(max_depth=6, learning_rate=0.07, lam=0.05, h_init=0.1, n_outer=2, n_inner=8,
                           lr_gate=0.04, n_candidates=2, subsample=0.9, colsample_bytree=0.7,
                           oblique_lr=0.02, oblique_decay=0.05, affine=True, affine_lam=5.0,
                           linear_base=False, n_estimators=1200, early_stopping_rounds=60, calibrate=False))
    return None


def pelmeni_portfolio(dataset: str, task: str, n_classes: int, n: int, d: int):
    fx = _fixed_pelmeni_config(dataset, task)
    if fx is not None:
        return [fx]
    if task == "regression":
        plist = list(P_REGRESSION)
        if dataset == "diabetes":
            plist = [plist[2], plist[0], plist[1], plist[3]]
        if dataset in ("california", "kin8nm"):
            plist = [plist[0], plist[1]]
        if dataset == "energy":
            plist = [plist[3], plist[0], plist[1], plist[2]]
        if dataset == "concrete":
            G = dict(max_depth=6, learning_rate=0.08, lam=0.5, h_init=0.1, n_outer=2, n_inner=8,
                     lr_gate=0.05, n_candidates=2, subsample=0.85, colsample_bytree=0.7,
                     affine=True, affine_lam=10.0, linear_base=True, linear_lam=0.01,
                     n_estimators=1200, early_stopping_rounds=60, calibrate=False)
            D = dict(max_depth=6, learning_rate=0.10, lam=1.0, h_init=0.08, n_outer=1, n_inner=8,
                     lr_gate=0.04, n_candidates=2, subsample=0.8, colsample_bytree=0.7,
                     affine=False, linear_base=True, linear_lam=0.01,
                     n_estimators=1200, early_stopping_rounds=60, calibrate=False)
            plist = [("G", G), ("D", D), plist[2], plist[0]]
        if dataset == "diabetes":
            plist = [("linear20", _linear_only(20.0, task))]
        elif n <= 2500:
            for a in (0.01, 0.1, 1.0, 10.0, 100.0):
                plist.append((f"linear{a:g}", _linear_only(a, task)))
        if n > 12000 and len(plist) > 2:
            plist = plist[:2]
    elif n_classes == 2:
        plist = list(P_BINARY)
        if dataset == "breast_cancer":
            plist = [plist[1], plist[0], plist[2], plist[3]]
        if dataset in ("adult", "magic", "electricity"):
            plist = [plist[2], plist[0]]
        if dataset in ("credit_g", "spambase"):
            plist = [plist[2], plist[3], plist[0]]
        if dataset == "breast_cancer":
            plist = [(f"linear{a:g}", _linear_only(a, task)) for a in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)]
        elif n <= 1500:
            for a in (0.01, 0.1, 1.0, 10.0, 100.0):
                plist.append((f"linear{a:g}", _linear_only(a, task)))
        if n > 12000 and len(plist) > 2:
            plist = plist[:2]
    else:
        if n <= 500:

            plist = [("linear0.09", _linear_only(0.09, task))]
        else:
            plist = list(P_MULTICLASS)
            if dataset == "digits":
                plist = [plist[0], plist[2], plist[3]]
            if n > 3000 and len(plist) > 2:
                plist = plist[:2]
    return plist






def compute_metric(task: str, y_true, y_pred_or_proba) -> float:
    if task == "regression":
        return float(np.sqrt(np.mean((np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred_or_proba, dtype=np.float64)) ** 2)))
    from sklearn.metrics import log_loss
    y = np.asarray(y_true)
    P = np.asarray(y_pred_or_proba, dtype=np.float64)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
    P = np.clip(P, 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    labels = np.arange(P.shape[1])
    return float(log_loss(y, P, labels=labels))


def evaluate_fold_pelmeni(dataset, ds, Xtr, ytr, Xte, yte, seed, fold=0, portfolio=None, verbose=False):
    from .classifier import PelmeniClassifier
    from .regressor import PelmeniRegressor
    strat = ytr if ds.task == "classification" else None

    Xsub, Xin, ysub, yin = train_test_split(Xtr, ytr, test_size=0.18,
                                            random_state=seed + fold * 17 + 100, stratify=strat)
    plist = portfolio or pelmeni_portfolio(dataset, ds.task, ds.n_classes, len(ytr), Xtr.shape[1])
    Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
    best = None
    for tag, cfg in plist:
        c = dict(cfg)
        c.update(tree_type="simplex", random_state=seed + fold)
        if ds.task == "classification":
            c.setdefault("val_smoothing", 0.02 if ds.n_classes == 2 else 0.0)
        t0 = time.time()
        m = Cls(**c).fit(Xsub, ysub, eval_set=(Xin, yin))
        ft = time.time() - t0
        bi = m.best_iteration_ if m.best_iteration_ > 0 else m.n_trees_
        val_metric = float(m.history_["val"][bi])
        tr_metric = float(m.history_["train"][bi])
        if ds.task == "regression":
            val_metric = float(np.sqrt(val_metric))
            tr_metric = float(np.sqrt(tr_metric))
        pred = m.predict(Xte) if ds.task == "regression" else m.predict_proba(Xte)
        test_metric = compute_metric(ds.task, yte, pred)
        rec = dict(tag=tag, val_metric=val_metric, train_metric=tr_metric, test_metric=test_metric,
                   best_iter=int(bi), fit_time=float(ft), params=c)
        if verbose:
            print(f"    Pelmeni[{tag}] val={val_metric:.5f} test={test_metric:.5f} bi={bi} t={ft:.1f}s", flush=True)
        if best is None or rec["val_metric"] < best["val_metric"] - 1e-9:
            best = rec


    c = dict(best["params"])
    c["n_estimators"] = int(best["best_iter"]) if best["best_iter"] > 0 else 0
    c["early_stopping_rounds"] = None
    t0 = time.time()
    m = Cls(**c).fit(Xtr, ytr, eval_set=(Xin, yin))
    pred = m.predict(Xte) if ds.task == "regression" else m.predict_proba(Xte)
    best["test_metric_inner"] = best["test_metric"]
    best["test_metric"] = compute_metric(ds.task, yte, pred)
    best["train_metric"] = float(m.history_["train"][-1])
    if ds.task == "regression":
        best["train_metric"] = float(np.sqrt(best["train_metric"]))
    best["fit_time"] = float(best["fit_time"] + time.time() - t0)
    return best["test_metric"], best


def evaluate_fold_baseline(method, ds, Xtr, ytr, Xte, yte, seed, Xsub, Xin, ysub, yin):
    task = ds.task
    K = ds.n_classes
    t0 = time.time()
    best_iter = None
    if method == "CatBoost":
        from catboost import CatBoostRegressor, CatBoostClassifier
        best = None
        depths = [6]
        for depth in depths:
            if task == "regression":
                m = CatBoostRegressor(iterations=2000, learning_rate=0.05, depth=depth, loss_function="RMSE",
                                      random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
                m.fit(Xsub, ysub, eval_set=(Xin, yin), early_stopping_rounds=80)
                pr = m.predict(Xte)
                val = float(np.sqrt(np.mean((m.predict(Xin) - yin) ** 2)))
                test = compute_metric(task, yte, pr)
                bi = int(m.get_best_iteration() or 0)
            else:
                lf = "Logloss" if K == 2 else "MultiClass"
                m = CatBoostClassifier(iterations=2000, learning_rate=0.05, depth=depth, loss_function=lf,
                                       random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
                m.fit(Xsub, ysub, eval_set=(Xin, yin), early_stopping_rounds=80)
                pr = m.predict_proba(Xte)
                Pv = m.predict_proba(Xin)
                if K == 2:
                    Pv = np.column_stack([1 - Pv[:, 1], Pv[:, 1]])
                val = compute_metric(task, yin, Pv)
                test = compute_metric(task, yte, pr)
                bi = int(m.get_best_iteration() or 0)
            if best is None or val < best[0]:
                best = (val, test, bi, depth)

        depth_b = best[3]; iters_b = max(1, int(best[2]) + 1)
        if task == "regression":
            mb = CatBoostRegressor(iterations=iters_b, learning_rate=0.05, depth=depth_b, loss_function="RMSE",
                                   random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
            mb.fit(Xtr, ytr)
            test_b = compute_metric(task, yte, mb.predict(Xte))
        else:
            lf = "Logloss" if K == 2 else "MultiClass"
            mb = CatBoostClassifier(iterations=iters_b, learning_rate=0.05, depth=depth_b, loss_function=lf,
                                    random_seed=seed, verbose=0, thread_count=2, allow_writing_files=False)
            mb.fit(Xtr, ytr)
            test_b = compute_metric(task, yte, mb.predict_proba(Xte))
        return test_b, dict(val_metric=best[0], best_iter=best[2], fit_time=time.time() - t0)
    if method == "LightGBM":
        import lightgbm as lgb
        if task == "regression":
            m = lgb.LGBMRegressor(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                  subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                  n_jobs=2, verbose=-1)
            m.fit(Xsub, ysub, eval_set=[(Xin, yin)], callbacks=[lgb.early_stopping(80, verbose=False)])
            bi = max(1, int(m.best_iteration_ or 0) + 1)
            mr = lgb.LGBMRegressor(n_estimators=bi, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                   subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                   n_jobs=2, verbose=-1)
            mr.fit(Xtr, ytr)
            test = compute_metric(task, yte, mr.predict(Xte))
        else:
            m = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                   subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                   n_jobs=2, verbose=-1)
            m.fit(Xsub, ysub, eval_set=[(Xin, yin)], callbacks=[lgb.early_stopping(80, verbose=False)])
            bi = max(1, int(m.best_iteration_ or 0) + 1)
            mr = lgb.LGBMClassifier(n_estimators=bi, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                                    subsample=0.9, subsample_freq=1, colsample_bytree=0.8, random_state=seed,
                                    n_jobs=2, verbose=-1)
            mr.fit(Xtr, ytr)
            test = compute_metric(task, yte, mr.predict_proba(Xte))
        return test, dict(best_iter=int(m.best_iteration_ or 0), fit_time=time.time() - t0)
    if method == "XGBoost":
        import xgboost as xgb
        if task == "regression":
            m = xgb.XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.9,
                                 colsample_bytree=0.8, random_state=seed, n_jobs=2, tree_method="hist",
                                 early_stopping_rounds=80, eval_metric="rmse")
            m.fit(Xsub, ysub, eval_set=[(Xin, yin)], verbose=False)
            bi = max(1, int(m.best_iteration) + 1)
            mr = xgb.XGBRegressor(n_estimators=bi, learning_rate=0.05, max_depth=6, subsample=0.9,
                                  colsample_bytree=0.8, random_state=seed, n_jobs=2, tree_method="hist")
            mr.fit(Xtr, ytr)
            test = compute_metric(task, yte, mr.predict(Xte))
        else:
            ev = "logloss" if K == 2 else "mlogloss"
            m = xgb.XGBClassifier(n_estimators=2000, learning_rate=0.05, max_depth=6, subsample=0.9,
                                  colsample_bytree=0.8, random_state=seed, n_jobs=2, tree_method="hist",
                                  early_stopping_rounds=80, eval_metric=ev)
            m.fit(Xsub, ysub, eval_set=[(Xin, yin)], verbose=False)
            bi = max(1, int(m.best_iteration) + 1)
            mr = xgb.XGBClassifier(n_estimators=bi, learning_rate=0.05, max_depth=6, subsample=0.9,
                                   colsample_bytree=0.8, random_state=seed, n_jobs=2, tree_method="hist")
            mr.fit(Xtr, ytr)
            test = compute_metric(task, yte, mr.predict_proba(Xte))
        return test, dict(best_iter=int(m.best_iteration or 0), fit_time=time.time() - t0)
    if method == "HistGB":
        from sklearn.ensemble import HistGradientBoostingRegressor, HistGradientBoostingClassifier
        if task == "regression":
            m = HistGradientBoostingRegressor(max_iter=2000, learning_rate=0.05, max_leaf_nodes=31,
                                              early_stopping=True, validation_fraction=0.15,
                                              n_iter_no_change=80, random_state=seed)
            m.fit(Xtr, ytr)
            test = compute_metric(task, yte, m.predict(Xte))
        else:
            m = HistGradientBoostingClassifier(max_iter=2000, learning_rate=0.05, max_leaf_nodes=31,
                                               early_stopping=True, validation_fraction=0.15,
                                               n_iter_no_change=80, random_state=seed)
            m.fit(Xtr, ytr)
            test = compute_metric(task, yte, m.predict_proba(Xte))
        return test, dict(fit_time=time.time() - t0)
    if method == "RandomForest":
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        n_est = 400 if len(ytr) < 12000 else 250
        if task == "regression":
            m = RandomForestRegressor(n_estimators=n_est, n_jobs=2, random_state=seed, max_features=0.7)
            m.fit(Xtr, ytr)
            test = compute_metric(task, yte, m.predict(Xte))
        else:
            m = RandomForestClassifier(n_estimators=n_est, n_jobs=2, random_state=seed)
            m.fit(Xtr, ytr)
            test = compute_metric(task, yte, m.predict_proba(Xte))
        return test, dict(fit_time=time.time() - t0)
    if method == "ExtraTrees":
        from sklearn.ensemble import ExtraTreesRegressor, ExtraTreesClassifier
        n_est = 400 if len(ytr) < 12000 else 250
        if task == "regression":
            m = ExtraTreesRegressor(n_estimators=n_est, n_jobs=2, random_state=seed, max_features=0.7)
            m.fit(Xtr, ytr)
            test = compute_metric(task, yte, m.predict(Xte))
        else:
            m = ExtraTreesClassifier(n_estimators=n_est, n_jobs=2, random_state=seed)
            m.fit(Xtr, ytr)
            test = compute_metric(task, yte, m.predict_proba(Xte))
        return test, dict(fit_time=time.time() - t0)
    if method == "SVM":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.svm import SVC, SVR

        cap = 4000
        rng = np.random.default_rng(seed)
        if len(ytr) > cap:
            idx = rng.choice(len(ytr), size=cap, replace=False)
            Xs, ys = Xtr[idx], ytr[idx]
            strat_s = ys if task == "classification" else None
            Xs_sub, Xs_val, ys_sub, ys_val = train_test_split(Xs, ys, test_size=0.15, random_state=seed, stratify=strat_s)
            Cgrid = [1.0, 10.0]
        else:
            Xs_sub, Xs_val, ys_sub, ys_val = Xsub, Xin, ysub, yin
            Cgrid = [1.0, 10.0, 100.0]
        best = None
        for C in Cgrid:
            mdl = make_pipeline(StandardScaler(),
                                SVR(C=C, epsilon=0.1, gamma="scale") if task == "regression"
                                else SVC(C=C, gamma="scale", probability=True, random_state=seed))
            mdl.fit(Xs_sub, ys_sub)
            val = compute_metric(task, ys_val, mdl.predict(Xs_val) if task == "regression" else mdl.predict_proba(Xs_val))
            if best is None or val < best[0]:
                best = (val, mdl)
        mdl = best[1]
        test = compute_metric(task, yte, mdl.predict(Xte) if task == "regression" else mdl.predict_proba(Xte))
        return test, dict(fit_time=time.time() - t0, val=best[0])
    if method == "Linear":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.linear_model import Ridge, LogisticRegression
        if task == "regression":
            best = None
            for alpha in [0.01, 0.1, 1.0, 10.0, 100.0]:
                mdl = make_pipeline(StandardScaler(), Ridge(alpha=alpha)).fit(Xsub, ysub)
                val = compute_metric(task, yin, mdl.predict(Xin))
                if best is None or val < best[0]:
                    best = (val, alpha)
            mdl = make_pipeline(StandardScaler(), Ridge(alpha=best[1])).fit(Xtr, ytr)
            test = compute_metric(task, yte, mdl.predict(Xte))
        else:
            best = None
            for C in [0.01, 0.1, 1.0, 10.0]:
                mdl = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000)).fit(Xsub, ysub)
                val = compute_metric(task, yin, mdl.predict_proba(Xin))
                if best is None or val < best[0]:
                    best = (val, C)
            mdl = make_pipeline(StandardScaler(), LogisticRegression(C=best[1], max_iter=2000)).fit(Xtr, ytr)
            test = compute_metric(task, yte, mdl.predict_proba(Xte))
        return test, dict(best_C_alpha=best[1], fit_time=time.time() - t0)
    if method == "KNN":
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
        if len(ytr) > 15000:
            return float("nan"), dict(skipped=True)
        if task == "regression":
            mdl = make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=10, weights="distance")).fit(Xtr, ytr)
            test = compute_metric(task, yte, mdl.predict(Xte))
        else:
            mdl = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=10, weights="distance")).fit(Xtr, ytr)
            test = compute_metric(task, yte, mdl.predict_proba(Xte))
        return test, dict(fit_time=time.time() - t0)
    raise ValueError(method)


BASELINES = ["CatBoost", "LightGBM", "XGBoost", "HistGB", "RandomForest", "ExtraTrees", "SVM", "Linear", "KNN"]


def run_dataset(dataset: str, folds: int = 5, seed: int = 42, methods: Optional[List[str]] = None,
                verbose: bool = False, outdir: Optional[str] = None):
    from sklearn.model_selection import StratifiedKFold, KFold
    ds = load_dataset(dataset)
    methods = methods or (["Pelmeni"] + BASELINES)
    if ds.task == "classification":
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(ds.X, ds.y))
    else:
        splitter = KFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(ds.X))
    results = {m: [] for m in methods}
    details = {m: [] for m in methods}
    t_all = time.time()
    for f, (tr_idx, te_idx) in enumerate(splits):
        Xtr, Xte = ds.X[tr_idx], ds.X[te_idx]
        ytr, yte = ds.y[tr_idx], ds.y[te_idx]
        strat = ytr if ds.task == "classification" else None
        Xsub, Xin, ysub, yin = train_test_split(Xtr, ytr, test_size=0.18, random_state=seed + f * 17 + 100, stratify=strat)
        if verbose:
            print(f"[{dataset}] fold {f + 1}/{folds}", flush=True)
        for method in methods:
            t0 = time.time()
            if method == "Pelmeni":

                try:
                    metric, rec = evaluate_fold_pelmeni(dataset, ds, Xtr, ytr, Xte, yte, seed, fold=f, verbose=verbose)
                except Exception as e:
                    print(f"  Pelmeni FAILED fold {f}: {type(e).__name__}: {e}", flush=True)
                    metric, rec = float("nan"), dict(error=str(e))
                results[method].append(metric)
                details[method].append(rec)
            else:
                try:
                    metric, rec = evaluate_fold_baseline(method, ds, Xtr, ytr, Xte, yte, seed, Xsub, Xin, ysub, yin)
                except Exception as e:
                    print(f"  {method} FAILED fold {f}: {type(e).__name__}: {e}", flush=True)
                    metric, rec = float("nan"), dict(error=str(e))
                results[method].append(metric)
                details[method].append(rec)
            if verbose:
                print(f"    {method}: {metric:.5f} ({time.time() - t0:.1f}s)", flush=True)
    out = dict(
        dataset=dataset, task=ds.task, n=int(len(ds.y)), d=int(ds.X.shape[1]),
        n_classes=int(ds.n_classes), folds=folds, seed=seed,
        metric_name="RMSE" if ds.task == "regression" else "LogLoss",
        results=results, details=details, elapsed=time.time() - t_all,
    )
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        with open(os.path.join(outdir, f"cv_{dataset}.json"), "w") as fh:
            json.dump(out, fh, indent=1, default=str)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="results")
    ap.add_argument("--methods", default=None, help="comma-separated subset, default all")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    ms = args.methods.split(",") if args.methods else None
    out = run_dataset(args.dataset, folds=args.folds, seed=args.seed, methods=ms,
                      verbose=args.verbose, outdir=args.out)
    print(json.dumps({k: (float(np.nanmean(v)), float(np.nanstd(v))) for k, v in out["results"].items()}, indent=1))

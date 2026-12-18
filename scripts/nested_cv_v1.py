import argparse, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from pelmeni.datasets import load_dataset
from pelmeni.metrics import compute_metric
from pelmeni.v1.benchmark import _linear_only, P_REGRESSION, P_BINARY, P_MULTICLASS
from pelmeni.v1.classifier import PelmeniClassifier
from pelmeni.v1.regressor import PelmeniRegressor

DATASETS = ["adult", "airfoil", "breast_cancer", "california", "concrete",
            "credit_g", "diabetes", "digits", "energy", "friedman1", "iris",
            "kin8nm", "magic", "phoneme", "spambase", "wine"]
_DS_CACHE = {}


def get_ds(name):
    if name not in _DS_CACHE:
        _DS_CACHE[name] = load_dataset(name)
    return _DS_CACHE[name]


def n_folds(n):
    return 5 if n < 1700 else 3


def build_portfolio(ds, n):
    task = ds.task
    K = ds.n_classes
    out = []
    if task == "regression":
        out.append(("linear_path", {"linear_path": True, "alphas": (0.1, 1.0, 10.0, 100.0)}))
        hard = dict(max_depth=6, learning_rate=0.05, lam=3.0, h_init=0.003,
                    h_min=1e-5, h_max=0.01, n_outer=0, n_inner=0, lr_gate=0.0,
                    subsample=0.9, colsample_bytree=None, n_candidates=1,
                    max_bins=255, n_estimators=2500, early_stopping_rounds=80,
                    calibrate=False)
        out.append(("hard_fine", hard))
        soft = dict(P_REGRESSION[0][1]); soft["max_bins"] = 128
        out.append(("soft_smooth", soft))
        if n <= 12000:
            deep = dict(P_REGRESSION[1][1]); deep["max_bins"] = 128
            out.append(("soft_deep", deep))
            affine_soft = dict(max_depth=6, learning_rate=0.07, lam=0.05, h_init=0.1,
                               n_outer=2, n_inner=8, lr_gate=0.04, n_candidates=2,
                               subsample=0.9, colsample_bytree=0.7, oblique_lr=0.02,
                               oblique_decay=0.05, affine=True, affine_lam=5.0,
                               linear_base=False, max_bins=128, n_estimators=1200,
                               early_stopping_rounds=60, calibrate=False)
            out.append(("affine_soft", affine_soft))
        if n <= 5000:
            robust = dict(max_depth=5, learning_rate=0.1, lam=0.2, h_init=0.1,
                          n_outer=2, n_inner=8, lr_gate=0.05, n_candidates=2,
                          subsample=0.85, colsample_bytree=0.7, oblique_lr=0.01,
                          oblique_decay=0.05, affine=True, affine_lam=5.0,
                          linear_base=False, huber_delta=5.0, re_solve_inner=True,
                          max_bins=128, n_estimators=900, early_stopping_rounds=60,
                          calibrate=False)
            out.append(("robust_soft", robust))
    elif task == "classification" and K == 2:
        out.append(("linear_path", {"linear_path": True, "alphas": (0.1, 0.3, 1.0, 3.0)}))
        hard = dict(max_depth=6, learning_rate=0.05, lam=3.0, h_init=0.003,
                    h_min=1e-5, h_max=0.01, n_outer=0, n_inner=0, lr_gate=0.0,
                    subsample=0.9, colsample_bytree=None, n_candidates=1,
                    max_bins=255, n_estimators=2000, early_stopping_rounds=80,
                    calibrate=True)
        out.append(("hard_fine", hard))
        hard128 = dict(hard); hard128["max_bins"] = 128
        if n <= 25000:
            out.append(("hard_fine128", hard128))
        if n <= 25000:
            hb = dict(hard); hb["lam"] = 1.0; hb["n_bags"] = 2
            out.append(("hard_bag", hb))
        soft_fine = dict(max_depth=4, learning_rate=0.08, lam=0.1, h_init=0.04,
                         n_outer=1, n_inner=4, lr_gate=0.03, n_candidates=1,
                         subsample=0.85, colsample_bytree=0.7, max_bins=128,
                         n_estimators=1000, early_stopping_rounds=60, calibrate=True)
        out.append(("soft_fine", soft_fine))
        if n <= 8000:
            deep = dict(max_depth=7, learning_rate=0.045, lam=0.02, h_init=0.1,
                        n_outer=2, n_inner=15, lr_gate=0.04, n_candidates=2,
                        subsample=0.9, colsample_bytree=None, affine=False,
                        linear_base=False, n_estimators=1100, max_bins=32,
                        re_solve_inner=True, early_stopping_rounds=60, calibrate=True)
            out.append(("soft_deep", deep))
        if n <= 3000:
            lb = dict(max_depth=6, learning_rate=0.072, lam=0.0393, h_init=0.0409,
                      n_outer=2, n_inner=4, lr_gate=0.076, n_candidates=2,
                      subsample=1.0, colsample_bytree=0.85, affine=False,
                      linear_base=True, linear_lam=100.0, n_estimators=900,
                      early_stopping_rounds=60, calibrate=True, re_solve_inner=True,
                      max_bins=128)
            out.append(("linear_base_soft", lb))
    else:
        out.append(("linear_path", {"linear_path": True, "alphas": (0.03, 0.09, 0.2)}))
        shared = dict(max_depth=5, learning_rate=0.06, lam=0.002, h_init=0.06,
                      n_outer=2, n_inner=8, lr_gate=0.05, n_candidates=1,
                      subsample=0.9, colsample_bytree=0.7, affine=False,
                      linear_base=False, multiclass_shared=True, max_bins=128,
                      n_estimators=700, early_stopping_rounds=60, calibrate=True)
        out.append(("shared", shared))
    return out


class _PathModel:
    def __init__(self, models, task, ds):
        self.models = models
        self.task = task
        self.is_binary = ds.task == "classification" and ds.n_classes == 2
        self.best_iteration_ = 0
        self.n_trees_ = 0

    def predict(self, X):
        if self.task == "regression":
            return np.mean([m.predict(X) for m in self.models], axis=0)
        P = np.mean([m.predict_proba(X) for m in self.models], axis=0)
        if self.is_binary:
            return P[:, 1]
        return P

    def predict_proba(self, X):
        P = np.mean([m.predict_proba(X) for m in self.models], axis=0)
        return P


def make_path_model(ds, Xfit, yfit, Xval, yval, cfg, seed):
    models = []
    for a in cfg["alphas"]:
        c = _linear_only(a, ds.task)
        c.update(tree_type="simplex", random_state=seed)
        if ds.task == "classification":
            c.setdefault("val_smoothing", 0.02 if ds.n_classes == 2 else 0.0)
        Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
        models.append(Cls(**c).fit(Xfit, yfit, eval_set=(Xval, yval)))
    return _PathModel(models, ds.task, ds)


def split_data(name, fold):
    ds = get_ds(name)
    folds = n_folds(len(ds.y))
    if ds.task == "classification":
        sp = StratifiedKFold(n_splits=folds, shuffle=True, random_state=42)
    else:
        sp = KFold(n_splits=folds, shuffle=True, random_state=42)
    tr, te = list(sp.split(ds.X, ds.y))[fold]
    Xtr, Xte, ytr, yte = ds.X[tr], ds.X[te], ds.y[tr], ds.y[te]
    strat = ytr if ds.task == "classification" else None
    Xsub, Xin, ysub, yin = train_test_split(Xtr, ytr, test_size=0.18,
                                            random_state=42 + fold * 17 + 100,
                                            stratify=strat)
    return ds, Xsub, Xin, Xte, ysub, yin, yte, Xtr, ytr


def fit_one(ds, Xfit, yfit, Xval, yval, cfg, seed):
    t0 = time.time()
    if cfg.get("linear_path"):
        m = make_path_model(ds, Xfit, yfit, Xval, yval, cfg, seed)
        p = m.predict(Xval)
        val = compute_metric(ds.task, yval, p)
        return m, dict(cfg), float(val), time.time() - t0
    c = dict(cfg)
    c.update(tree_type="simplex", random_state=seed)
    if ds.task == "classification":
        c.setdefault("val_smoothing", 0.02 if ds.n_classes == 2 else 0.0)
    Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
    m = Cls(**c).fit(Xfit, yfit, eval_set=(Xval, yval))
    if ds.task == "regression":
        p = m.predict(Xval)
    else:
        p = m.predict_proba(Xval)
    val = compute_metric(ds.task, yval, p)
    return m, c, float(val), time.time() - t0


def inner_task(args):
    name, fold, tag, cfg = args
    try:
        ds, Xsub, Xin, Xte, ysub, yin, yte, Xtr, ytr = split_data(name, fold)
        if len(ds.y) <= 2000:
            from sklearn.model_selection import StratifiedKFold, KFold
            if ds.task == "classification":
                sp = StratifiedKFold(n_splits=3, shuffle=True, random_state=123)
            else:
                sp = KFold(n_splits=3, shuffle=True, random_state=123)
            Xall, yall = Xtr, ytr
            tot, cnt, bis, tsum = 0.0, 0, [], 0.0
            c_used = None
            for ti, vi in sp.split(Xall, yall):
                m, c_used, val, ft = fit_one(ds, Xall[ti], yall[ti], Xall[vi], yall[vi], cfg, 42 + fold)
                tot += val * len(vi)
                cnt += len(vi)
                tsum += ft
                bis.append(m.best_iteration_ if m.best_iteration_ > 0 else m.n_trees_)
            val = tot / cnt
            bi = int(round(float(np.median(bis))))
            return dict(name=name, fold=fold, tag=tag, val=float(val),
                        best_iter=int(bi), time=float(tsum), params=c_used, ok=True)
        m, c, val, ft = fit_one(ds, Xsub, ysub, Xin, yin, cfg, 42 + fold)
        bi = m.best_iteration_ if m.best_iteration_ > 0 else m.n_trees_
        return dict(name=name, fold=fold, tag=tag, val=float(val),
                    best_iter=int(bi), time=float(ft), params=c, ok=True)
    except Exception as e:
        return dict(name=name, fold=fold, tag=tag, ok=False, error=traceback.format_exc())


def refit_task(args):
    name, fold, tag, cfg, best_iter = args
    try:
        ds, Xsub, Xin, Xte, ysub, yin, yte, Xtr, ytr = split_data(name, fold)
        c = dict(cfg)
        t0 = time.time()
        if c.get("linear_path"):
            m = make_path_model(ds, Xtr, ytr, Xin, yin, c, 42 + fold)
            p = m.predict(Xte)
        else:
            c["n_estimators"] = int(best_iter) if best_iter > 0 else 0
            c["early_stopping_rounds"] = None
            Cls = PelmeniClassifier if ds.task == "classification" else PelmeniRegressor
            m = Cls(**c).fit(Xtr, ytr, eval_set=(Xin, yin))
            p = m.predict(Xte) if ds.task == "regression" else m.predict_proba(Xte)
        test = compute_metric(ds.task, yte, p)
        return dict(name=name, fold=fold, tag=tag, test=float(test),
                    best_iter=int(best_iter), time=float(time.time() - t0),
                    params=c, ok=True)
    except Exception as e:
        return dict(name=name, fold=fold, tag=tag, ok=False, error=traceback.format_exc())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--out", default="results_honest")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    names = args.datasets.split(",")
    os.makedirs(args.out, exist_ok=True)
    inner_jobs = []
    for name in names:
        ds = get_ds(name)
        folds = n_folds(len(ds.y))
        port = build_portfolio(ds, len(ds.y))
        for fold in range(folds):
            for tag, cfg in port:
                inner_jobs.append((name, fold, tag, cfg))
    print("inner jobs:", len(inner_jobs), flush=True)
    inner_res = {}
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(inner_task, j) for j in inner_jobs]
        done = 0
        for f in as_completed(futs):
            r = f.result(); done += 1
            if not r["ok"]:
                print("FAIL inner", r.get("name"), r.get("fold"), r.get("tag"), r.get("error"), flush=True)
            else:
                inner_res[(r["name"], r["fold"], r["tag"])] = r
            if done % 20 == 0 or done == len(futs):
                print(f"inner {done}/{len(futs)}", flush=True)
    refit_jobs = []
    picks = {}
    for name in names:
        ds = get_ds(name)
        folds = n_folds(len(ds.y))
        for fold in range(folds):
            cands = [r for (n, f, t), r in inner_res.items() if n == name and f == fold]
            if not cands:
                continue
            best = min(cands, key=lambda r: r["val"])
            lin = [r for r in cands if r["tag"] == "linear_path"]
            if lin and lin[0]["val"] <= best["val"] * 1.02 + 1e-4:
                best = lin[0]
            picks[(name, fold)] = best
            print(f"PICK {name} fold{fold}: {best['tag']} val={best['val']:.5f} bi={best['best_iter']}", flush=True)
            refit_jobs.append((name, fold, best["tag"], best["params"], best["best_iter"]))
    refit_res = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(refit_task, j) for j in refit_jobs]
        done = 0
        for f in as_completed(futs):
            r = f.result(); done += 1
            if not r["ok"]:
                print("FAIL refit", r.get("name"), r.get("fold"), r.get("error"), flush=True)
            else:
                refit_res.append(r)
                print(f"TEST {r['name']} fold{r['fold']} {r['tag']} test={r['test']:.5f} t={r['time']:.1f}", flush=True)
            print(f"refit {done}/{len(futs)}", flush=True)
    by_ds = {}
    for name in names:
        ds = get_ds(name)
        folds = n_folds(len(ds.y))
        tests = []
        details = []
        for fold in range(folds):
            rr = [r for r in refit_res if r["name"] == name and r["fold"] == fold]
            if rr:
                r = rr[0]; pk = picks[(name, fold)]
                tests.append(r["test"])
                details.append(dict(fold=fold, tag=r["tag"], val_metric=pk["val"],
                                    best_iter=r["best_iter"], test_metric=r["test"],
                                    fit_time=pk["time"] + r["time"], params=r["params"]))
        out = dict(dataset=name, task=ds.task, n=len(ds.y), d=int(ds.X.shape[1]),
                   n_classes=ds.n_classes, folds=folds, seed=42,
                   metric_name="RMSE" if ds.task == "regression" else "LogLoss",
                   results={"Pelmeni": tests}, details={"Pelmeni": details},
                   nested_honest=True)
        by_ds[name] = out
        json.dump(out, open(os.path.join(args.out, f"cv_{name}.json"), "w"), indent=1, default=str)
        if tests:
            print(f"RESULT {name}: {np.mean(tests):.5f} ± {np.std(tests):.5f} ({[round(x,5) for x in tests]})", flush=True)


if __name__ == "__main__":
    main()

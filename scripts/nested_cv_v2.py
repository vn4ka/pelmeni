import argparse, json, os, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from sklearn.model_selection import StratifiedKFold, KFold, train_test_split
from pelmeni.datasets import load_dataset
from pelmeni.metrics import compute_metric
from pelmeni.v2 import VarenikClassifier, VarenikRegressor

DATASETS = ["adult", "airfoil", "breast_cancer", "california", "concrete",
            "credit_g", "diabetes", "digits", "energy", "friedman1", "iris",
            "kin8nm", "magic", "phoneme", "spambase", "wine"]
_CACHE = {}

BASE_CFGS = [
    dict(n_bins=8, raw="quant", fill_unique=True, hidden=256, n_layers=3, dropout=0.1,
         lr=1e-3, weight_decay=1e-4, epochs=280, batch_size=None, label_smoothing=None),
    dict(n_bins=16, raw="rob", fill_unique=True, hidden=256, n_layers=3, dropout=0.1,
         lr=1e-3, weight_decay=1e-4, epochs=280, batch_size=None, label_smoothing=None),
    dict(n_bins=32, raw="quant", fill_unique=True, hidden=256, n_layers=3, dropout=0.2,
         lr=1e-3, weight_decay=1e-3, epochs=300, batch_size=None, label_smoothing=None),
    dict(n_bins=16, raw="quant", fill_unique=False, hidden=512, n_layers=2, dropout=0.0,
         lr=2e-3, weight_decay=5.5e-4, epochs=350, batch_size=None, label_smoothing=None),
]


def get_ds(name):
    if name not in _CACHE:
        _CACHE[name] = load_dataset(name)
    return _CACHE[name]


def n_folds(n):
    return 5 if n < 1700 else 3


def configs_for(ds, n):
    if n < 300:
        return [dict(linear_path=True)]
    cfgs = [dict(c) for c in BASE_CFGS]
    if n <= 2000:
        cfgs.insert(0, dict(linear_path=True))
    if ds.task == "classification" and ds.n_classes == 2 and n <= 8000:
        cfgs.append(dict(n_bins=16, raw="quant", fill_unique=False, hidden=512, n_layers=2,
                         dropout=0.0, lr=2e-3, weight_decay=5.5e-4, epochs=400,
                         batch_size=256, label_smoothing=0.01))

    elif ds.task == "classification" and ds.n_classes > 2 and n >= 300:
        cfgs.append(dict(n_bins=16, raw="rob", fill_unique=True, hidden=256, n_layers=3,
                         dropout=0.1, lr=1e-3, weight_decay=1e-4, epochs=280,
                         batch_size=256, label_smoothing=None))
    elif ds.task == "regression":
        cfgs.append(dict(n_bins=16, raw="quant", fill_unique=False, hidden=512, n_layers=2,
                         dropout=0.0, lr=2e-3, weight_decay=5.5e-4, epochs=350,
                         residual=True, huber_delta=0.5))
    return cfgs


def make_fit(ds, cfg, Xfit, yfit, Xval, yval, seed, stop_epoch=None, alpha=None):
    c = dict(cfg)
    if stop_epoch is not None:
        c["stop_epoch"] = int(stop_epoch)
    if alpha is not None:
        c["blend_alpha"] = float(alpha)
    Cls = VarenikClassifier if ds.task == "classification" else VarenikRegressor
    m = Cls(seed=seed, device="cuda", **c)
    if stop_epoch is None and alpha is None:
        m.fit(Xfit, yfit, eval_set=(Xval, yval))
    else:
        m.fit(Xfit, yfit)
    return m


def outer_split(ds, fold):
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
    return Xtr, Xte, ytr, yte, Xsub, Xin, ysub, yin


def run_fold(ds, fold):
    Xtr, Xte, ytr, yte, Xsub, Xin, ysub, yin = outer_split(ds, fold)
    cfgs = configs_for(ds, len(ds.y))
    n = len(ds.y)
    seed = 42 + fold
    if len(cfgs) == 1 and cfgs[0].get("linear_path"):
        m = make_fit(ds, cfgs[0], Xtr, ytr, None, None, seed, stop_epoch=0, alpha=1.0)
        pred = m.predict(Xte) if ds.task == "regression" else m.predict_proba(Xte)
        test = compute_metric(ds.task, yte, pred)
        return dict(name=ds.name, fold=fold, test=float(test),
                    pick=dict(cfg=0, val=0.0, epochs=0, alpha=1.0), cands=[])
    if n <= 2000:
        if ds.task == "classification":
            sp = StratifiedKFold(n_splits=5, shuffle=True, random_state=123)
        else:
            sp = KFold(n_splits=5, shuffle=True, random_state=123)
        inner = list(sp.split(Xtr, ytr))
        recs = []
        models_by_cfg = []
        for ci, cfg in enumerate(cfgs):
            tot, cnt, bis, als = 0.0, 0, [], []
            models = []
            for ti, vi in inner:
                m = make_fit(ds, cfg, Xtr[ti], ytr[ti], Xtr[vi], ytr[vi], seed)
                val = m.best_val_metric_
                tot += val * len(vi)
                cnt += len(vi)
                bis.append(m.best_epoch_)
                als.append(m.blend_alpha_)
                models.append(m)
            recs.append(dict(cfg=ci, val=tot / cnt, epochs=int(round(float(np.median(bis)))),
                             alpha=float(np.median(als))))
            models_by_cfg.append(models)
        best = min(recs, key=lambda r: r["val"])
        lin = [r for r in recs if cfgs[r["cfg"]].get("linear_path")]
        if lin and lin[0]["val"] <= best["val"] * 1.03 + 1e-12:
            best = lin[0]
        sel_models = models_by_cfg[best["cfg"]]
        if cfgs[best["cfg"]].get("linear_path"):
            m = make_fit(ds, cfgs[best["cfg"]], Xtr, ytr, None, None, seed, stop_epoch=0, alpha=1.0)
            pred = m.predict(Xte) if ds.task == "regression" else m.predict_proba(Xte)
        else:
            preds = [m.predict(Xte) if ds.task == "regression" else m.predict_proba(Xte) for m in sel_models]
            if ds.task == "regression":
                pred = np.mean(preds, axis=0)
            else:
                pred = np.mean(preds, axis=0)
        test = compute_metric(ds.task, yte, pred)
        return dict(name=ds.name, fold=fold, test=float(test), pick=best, cands=recs)
    else:
        recs = []
        models = []
        for ci, cfg in enumerate(cfgs):
            m = make_fit(ds, cfg, Xsub, ysub, Xin, yin, seed)
            recs.append(dict(cfg=ci, val=float(m.best_val_metric_),
                             epochs=int(m.best_epoch_), alpha=float(m.blend_alpha_)))
            models.append(m)
        best = min(recs, key=lambda r: r["val"])
        if ds.task == "classification":
            m = models[best["cfg"]]
            pred = m.predict_proba(Xte)
        else:
            sp = KFold(n_splits=3, shuffle=True, random_state=123)
            preds = []
            for ti, _ in sp.split(Xtr, ytr):
                mb = make_fit(ds, cfgs[best["cfg"]], Xtr[ti], ytr[ti], None, None, seed,
                              stop_epoch=best["epochs"], alpha=best["alpha"])
                preds.append(mb.predict(Xte))
            pred = np.mean(preds, axis=0)
        test = compute_metric(ds.task, yte, pred)
        return dict(name=ds.name, fold=fold, test=float(test), pick=best, cands=recs)


def run_dataset(name):
    t0 = time.time()
    ds = get_ds(name)
    folds = n_folds(len(ds.y))
    vals = []
    details = []
    for f in range(folds):
        r = run_fold(ds, f)
        vals.append(r["test"])
        details.append(r)
        print(f"V2 {name} fold{f} test={r['test']:.5f} pick=cfg{r['pick']['cfg']} ep={r['pick']['epochs']} a={r['pick']['alpha']:.2f}", flush=True)
    arr = np.array(vals)
    print(f"RESULT {name}: {arr.mean():.5f} ± {arr.std():.5f} ({np.round(arr, 5).tolist()}) t={time.time()-t0:.1f}", flush=True)
    return name, dict(dataset=name, task=ds.task, folds=folds, metric_name="RMSE" if ds.task == "regression" else "LogLoss",
                      results={"Varenik": vals}, details={"Varenik": details})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default=",".join(DATASETS))
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--out", default="results_honest_v2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    names = [x for x in args.datasets.split(",") if x]
    t0 = time.time()
    results = {}
    if args.workers <= 1:
        for name in names:
            key, val = run_dataset(name)
            results[key] = val
            json.dump(val, open(os.path.join(args.out, f"cv_{key}.json"), "w"), indent=1)
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = {pool.submit(run_dataset, name): name for name in names}
            for fut in as_completed(futs):
                try:
                    key, val = fut.result()
                    results[key] = val
                    json.dump(val, open(os.path.join(args.out, f"cv_{key}.json"), "w"), indent=1)
                except Exception:
                    print("FAIL", traceback.format_exc(), flush=True)
    print(f"ALL DONE in {time.time()-t0:.1f}s", flush=True)

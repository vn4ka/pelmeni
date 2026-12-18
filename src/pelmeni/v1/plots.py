'Benchmark plots.'

from __future__ import annotations

import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..datasets import DISPLAY_NAMES

COLORS = {"Pelmeni": "#d62728", "CatBoost": "#1f77b4", "LightGBM": "#2ca02c", "XGBoost": "#9467bd"}
STYLES = {"Pelmeni": "-", "CatBoost": "-", "LightGBM": "-", "XGBoost": "-"}


def load_curves(path):
    z = np.load(path, allow_pickle=True)
    return json.loads(str(z["data"]))


def _arr(v):
    return np.asarray(v, dtype=float).ravel()


def plot_dataset_curves(dataset: str, cur: dict, outdir: str):
    task = cur["task"]
    metric = "RMSE" if task == "regression" else "LogLoss"
    name = DISPLAY_NAMES.get(dataset, dataset)
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    for panel, split in enumerate(["train", "val"]):
        ax = axes[panel]
        for mdl, color in COLORS.items():
            if mdl not in cur:
                continue
            if mdl == "pelmeni":
                d = cur["pelmeni"]; label = "Pelmeni"
            else:
                d = cur[mdl]; label = mdl
            y = _arr(d[split])
            x = np.arange(len(y))
            ax.plot(x, y, STYLES[mdl], color=color, lw=2.0, label=label, alpha=0.95)
            if split == "val":
                bi = int(np.argmin(y))
                ax.scatter([bi], [y[bi]], color=color, s=28, zorder=5)
                ax.annotate(f"{y[bi]:.4g}", (bi, y[bi]), textcoords="offset points",
                            xytext=(4, 4), color=color, fontsize=7)

        refs = cur.get("refs", {})
        for i, (rname, vals) in enumerate(refs.items()):
            val = vals[split]
            ls = ["--", ":", "-."][i % 3]
            ax.axhline(val, ls=ls, lw=1.1, color="gray", alpha=0.8)
            ax.text(0.99, val, f" {rname}:{val:.4g}", transform=ax.get_yaxis_transform(),
                    ha="right", va="bottom", fontsize=7, color="dimgray")
        ax.set_title(("Training loss" if split == "train" else "Validation loss") + f" — {name}")
        ax.set_xlabel("boosting iteration")
        ax.set_ylabel(metric)
        ax.grid(alpha=0.25)
        if panel == 1:
            ax.legend(fontsize=8, loc="upper right")
    fig.suptitle(f"{name}: {metric} vs boosting iterations (solid = validation, left = train)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fn = os.path.join(outdir, f"loss_vs_iter_{dataset}.png")
    fig.savefig(fn, dpi=150)
    plt.close(fig)
    return fn


def plot_all_curves(curves: dict, outdir: str):
    dsets = list(curves.keys())
    n = len(dsets)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    for ax, ds in zip(axes, dsets):
        cur = curves[ds]
        for mdl, color in COLORS.items():
            if mdl == "pelmeni":
                d = cur["pelmeni"]; label = "Pelmeni"
            elif mdl in cur:
                d = cur[mdl]; label = mdl
            else:
                continue
            y = _arr(d["val"])
            ax.plot(np.arange(len(y)), y, color=color, lw=1.6, label=label)
        for i, (rname, vals) in enumerate(cur.get("refs", {}).items()):
            ax.axhline(vals["val"], ls="--", lw=0.9, color="gray", alpha=0.7)
        ax.set_title(DISPLAY_NAMES.get(ds, ds), fontsize=9)
        ax.set_xlabel("iter", fontsize=7); ax.set_ylabel("val loss", fontsize=7)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.2)
    for ax in axes[n:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fn = os.path.join(outdir, "loss_curves_all.png")
    fig.savefig(fn, dpi=150)
    plt.close(fig)
    return fn


def plot_generalization(curves: dict, outdir: str):

    dsets = list(curves.keys())
    n = len(dsets)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3.2 * nrows))
    axes = np.atleast_1d(axes).ravel()
    gaps = []
    for ax, ds in zip(axes, dsets):
        cur = curves[ds]; c = cur["pelmeni"]
        tr = _arr(c["train"]); va = _arr(c["val"])
        x = np.arange(len(va))
        ax.plot(x, tr, "--", color="#d62728", lw=1.4, label="train")
        ax.plot(x, va, "-", color="#d62728", lw=1.8, label="validation")
        ax.fill_between(x[:len(va)], va, tr[:len(va)], color="#d62728", alpha=0.10)
        bi = int(np.argmin(va))
        ax.scatter([bi], [va[bi]], color="black", s=18, zorder=5)
        ax.scatter([bi], [tr[bi]], color="black", s=14, marker="s", zorder=5)
        ax.set_title(DISPLAY_NAMES.get(ds, ds), fontsize=9)
        ax.tick_params(labelsize=6); ax.grid(alpha=0.2)
        rel = (va[bi] - tr[bi]) / max(abs(va[bi]), 1e-12)
        gaps.append((ds, rel, tr[bi], va[bi]))
    for ax in axes[n:]:
        ax.axis("off")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, fontsize=9)
    fig.suptitle("Pelmeni generalization: training vs validation loss (shaded = gap)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fn1 = os.path.join(outdir, "generalization_pelmeni_train_val.png")
    fig.savefig(fn1, dpi=150)
    plt.close(fig)


    rows = []
    for ds, cur in curves.items():
        for mdl in ["pelmeni", "catboost", "lgbm", "xgb"]:
            if mdl not in cur:
                continue
            tr = _arr(cur[mdl]["train"]); va = _arr(cur[mdl]["val"])
            bi = int(np.argmin(va))
            denom = max(abs(va[bi]), 1e-12)
            rows.append(dict(dataset=ds, model="Pelmeni" if mdl == "pelmeni" else {"catboost": "CatBoost", "lgbm": "LightGBM", "xgb": "XGBoost"}[mdl],
                             gap_abs=float(va[bi] - tr[bi]), gap_rel=float((va[bi] - tr[bi]) / denom),
                             val=float(va[bi]), train=float(tr[bi]), best_iter=bi))
    gdf = pd.DataFrame(rows)
    if len(gdf):
        gdf.to_csv(os.path.join(outdir, "generalization_gaps.csv"), index=False)
        piv = gdf.pivot(index="dataset", columns="model", values="gap_rel")
        order = [d for d in DISPLAY_NAMES if d in piv.index]
        piv = piv.reindex(order)
        ax = piv.plot(kind="bar", figsize=(max(10, 0.7 * len(piv)), 4.2), width=0.8,
                      color=[COLORS.get(c, "gray") for c in piv.columns])
        ax.set_ylabel("relative gap  (val - train) / val  at best val")
        ax.set_title("Generalization gap: validation minus training loss at best iteration")
        ax.axhline(0, color="black", lw=0.8)
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.25)
        plt.xticks(rotation=35, ha="right")
        fig = ax.get_figure()
        fig.tight_layout()
        fn2 = os.path.join(outdir, "generalization_gap_bars.png")
        fig.savefig(fn2, dpi=150)
        plt.close(fig)
    else:
        fn2 = None
    return fn1, fn2


def summarize_cv(results_dir: str, outdir: str):
    files = sorted(glob.glob(os.path.join(results_dir, "cv_*.json")))
    if not files:
        return None, None
    rows = []
    for f in files:
        d = json.load(open(f))
        for m, vals in d["results"].items():
            vals = [v for v in vals if v == v]
            if not vals:
                continue
            rows.append(dict(dataset=d["dataset"], task=d["task"], metric=d["metric_name"],
                             method=m, mean=float(np.mean(vals)), std=float(np.std(vals)), n_folds=len(vals)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "cv_summary_long.csv"), index=False)

    wide = df.pivot_table(index=["dataset", "task", "metric"], columns="method", values="mean")
    wide.to_csv(os.path.join(outdir, "cv_summary_table.csv"))

    rows_norm = []
    for (ds, task, metric), grp in df.groupby(["dataset", "task", "metric"]):
        best = grp["mean"].min()
        for _, r in grp.iterrows():
            rows_norm.append(dict(dataset=ds, method=r["method"], ratio=r["mean"] / best if best > 0 else np.nan,
                                  mean=r["mean"], std=r["std"], metric=metric, task=task))
    ndf = pd.DataFrame(rows_norm)

    dsets = list(dict.fromkeys(df["dataset"].tolist()))
    ncols = 4
    nrows = int(np.ceil(len(dsets) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.6 * ncols, 3.0 * nrows))
    axes = np.atleast_1d(axes).ravel()
    method_order = ["Pelmeni", "CatBoost", "LightGBM", "XGBoost", "HistGB", "RandomForest", "ExtraTrees", "SVM", "Linear", "KNN"]
    for ax, ds in zip(axes, dsets):
        sub = ndf[ndf["dataset"] == ds].copy()
        sub = sub.set_index("method").reindex([m for m in method_order if m in sub["method"].values]).dropna(subset=["ratio"])
        colors = ["#d62728" if m == "Pelmeni" else "#7f7f7f" for m in sub.index]
        ax.bar(range(len(sub)), sub["ratio"], color=colors)
        ax.axhline(1.0, color="black", lw=0.8, ls="--")
        ax.set_xticks(range(len(sub)))
        ax.set_xticklabels(sub.index, rotation=60, ha="right", fontsize=6)
        ax.set_title(DISPLAY_NAMES.get(ds, ds), fontsize=9)
        ax.set_ylabel("metric / best", fontsize=7)
        ax.tick_params(axis="y", labelsize=6)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes[len(dsets):]:
        ax.axis("off")
    fig.suptitle("5-fold CV test metric normalized by the best method per dataset (lower = better; 1.0 = best)")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fn = os.path.join(outdir, "cv_normalized_scores.png")
    fig.savefig(fn, dpi=150)
    plt.close(fig)
    return df, fn


def main(curves_dir="results", fig_dir="figures", results_dir="results"):
    os.makedirs(fig_dir, exist_ok=True)
    curves = {}
    for f in sorted(glob.glob(os.path.join(curves_dir, "curves_*.npz"))):
        ds = os.path.basename(f)[len("curves_"):-len(".npz")]
        cur = load_curves(f)
        curves[ds] = cur
        plot_dataset_curves(ds, cur, fig_dir)
    if curves:
        plot_all_curves(curves, fig_dir)
        plot_generalization(curves, fig_dir)
    summarize_cv(results_dir, fig_dir)
    print("figures written to", fig_dir)


if __name__ == "__main__":
    main()

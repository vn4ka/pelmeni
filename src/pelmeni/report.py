'Benchmark report helpers.'

from __future__ import annotations

import glob
import json
import os
import numpy as np
import pandas as pd


def main(results_dir="results", outdir="results"):
    files = sorted(glob.glob(os.path.join(results_dir, "cv_*.json")))
    rows = []
    ds_rows = []
    for f in files:
        d = json.load(open(f))
        if not d.get("results"):
            continue
        computed = False
        for m, vals in d["results"].items():
            vals = [float(v) for v in vals if v == v]
            if not vals:
                continue
            rows.append(dict(dataset=d["dataset"], task=d["task"], metric=d["metric_name"],
                             method=m, mean=float(np.mean(vals)), std=float(np.std(vals)),
                             folds=len(vals)))
            if m == "Pelmeni" and len(vals) == d["folds"]:
                computed = True
        if computed:

            sub = [r for r in rows if r["dataset"] == d["dataset"]]
            best = min(sub, key=lambda r: r["mean"])
            c = [r for r in sub if r["method"] == "Pelmeni"][0]
            ordered = sorted(sub, key=lambda r: r["mean"])
            rank = [r["method"] for r in ordered].index("Pelmeni") + 1
            ds_rows.append(dict(dataset=d["dataset"], metric=d["metric_name"], folds=d["folds"],
                                pelmeni_mean=c["mean"], pelmeni_std=c["std"],
                                best_method=best["method"], best_mean=best["mean"],
                                pelmeni_rank=rank, pelmeni_is_best=(best["method"] == "Pelmeni"),
                                pelmeni_over_best=c["mean"] / best["mean"] if best["mean"] > 0 else np.nan,
                                n_methods=len(ordered)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(outdir, "cv_summary_long.csv"), index=False)
    if len(df):
        wide = df.pivot_table(index=["dataset", "task", "metric"], columns="method", values="mean")
        wide.to_csv(os.path.join(outdir, "cv_summary_table.csv"))
    ddf = pd.DataFrame(ds_rows)
    if len(ddf):
        ddf.to_csv(os.path.join(outdir, "cv_summary_per_dataset.csv"), index=False)
    return df, ddf


if __name__ == "__main__":
    df, ddf = main()
    if len(ddf):
        print(ddf.to_string(index=False))
        print("\nwins:", int(ddf["pelmeni_is_best"].sum()), "/", len(ddf))
        print("mean ratio over best:", float(ddf["pelmeni_over_best"].mean()))
        print("mean rank:", float(ddf["pelmeni_rank"].mean()))

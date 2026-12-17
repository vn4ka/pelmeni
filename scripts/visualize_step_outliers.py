import os, sys, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pelmeni import PelmeniRegressor
OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
rng = np.random.default_rng(0)

def fit(x, y, **kw):
    cfg = dict(tree_type="simplex", max_depth=5, n_estimators=80, learning_rate=.1, h_init=.08,
               n_outer=2, n_inner=8, lr_gate=.05, n_candidates=2, random_state=0)
    cfg.update(kw)
    return PelmeniRegressor(**cfg).fit(x[:, None], y)


n = 150
x = np.sort(rng.uniform(-2, 2, n))
thr = np.quantile(x, 0.92)
y = (x > thr).astype(float) + rng.normal(0, 0.005, n)
xg = np.linspace(-2, 2, 800); fstep = (xg > thr).astype(float)
preds = {}
for lam in [10.0, 1.0, 0.0]:
    m = fit(x, y, n_estimators=4, lam=lam, learning_rate=0.25)
    preds[lam] = m.predict(xg[:, None])

n2 = 110
x2 = np.sort(rng.uniform(0, 2, n2))
y2 = np.sin(2 * np.pi * x2) + rng.normal(0, 0.04, n2)
out_idx = rng.choice(n2, 11, replace=False)
y2[out_idx] += rng.choice([-1.0, 1.0], len(out_idx)) * 7.0
xg2 = np.linspace(0, 2, 600); fsin = np.sin(2 * np.pi * xg2)
curves = {}
for tag, kw in [
    ("squared, lam=1", dict(lam=1.0, huber_delta=0.0)),
    ("squared, lam=0", dict(lam=0.0, huber_delta=0.0)),
    ("trim delta=2.0, lam=0", dict(lam=0.0, trim_delta=2.0, n_estimators=100)),
]:
    m = fit(x2, y2, n_estimators=kw.pop("n_estimators", 100), **kw)
    curves[tag] = m.predict(xg2[:, None])

fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.7))
ax = axes[0]
ax.scatter(x, y, s=14, color="gray", alpha=.55, label="train (ступенька)")
ax.plot(xg, fstep, "--", color="black", lw=1.8, label="истинная ступенька")
colors = {10.0: "#9467bd", 1.0: "#1f77b4", 0.0: "#d62728"}
labels = {10.0: r"$\lambda=10$: амплитуда срезана", 1.0: r"$\lambda=1$", 0.0: r"$\lambda=0$ (active-set, без ridge)"}
for lam in [10.0, 1.0, 0.0]:
    ax.plot(xg, preds[lam], color=colors[lam], lw=2.2, label=labels[lam])
ax.set_title("«Восходящая ступенька»: 4 Pelmeni-дерева, эффект λ")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=.25); ax.legend(fontsize=7)
ax = axes[1]
ax.scatter(x2, y2, s=16, color="gray", alpha=.55, label="train с 10% выбросов")
ax.plot(xg2, fsin, "--", color="black", lw=1.6, label="истинная синусоида")
ax.plot(xg2, curves["squared, lam=0"], color="#ff7f0e", lw=1.8, alpha=.9, label="squared loss, λ=0")
ax.plot(xg2, curves["squared, lam=1"], color="#1f77b4", lw=1.8, alpha=.9, label="squared loss, λ=1")
ax.plot(xg2, curves["trim delta=2.0, lam=0"], color="#d62728", lw=2.5, label="trim δ=2.0, λ=0 (выбросы удаляются)")
ax.set_title("Выбросы в y: trim-веса обнуляют выбросы и их вершины")
ax.set_xlabel("x"); ax.set_ylabel("y"); ax.grid(alpha=.25); ax.legend(fontsize=7)
fig.suptitle("Pelmeni без ridge-регуляризации и с устойчивостью к выбросам (trim/Tukey-веса)", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, .92])
fn = os.path.join(OUT, "step_and_outliers.png")
fig.savefig(fn, dpi=160); plt.close(fig)
print("saved", fn)

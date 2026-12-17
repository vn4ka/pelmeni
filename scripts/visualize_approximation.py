'Approximation figures.'

import os
import sys
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from sklearn.metrics import r2_score, mean_squared_error
from sklearn.model_selection import train_test_split

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from pelmeni import PelmeniRegressor
from pelmeni.datasets import load_dataset

OUT = os.path.join(os.path.dirname(__file__), "..", "figures")
os.makedirs(OUT, exist_ok=True)

RED = "#d62728"
BLUE = "#1f77b4"
GRAY = "#888888"
rng = np.random.default_rng(0)


def fit_1d(f, domain, n=70, noise=0.08, D=5, ne=150, lr=0.08, lam=1e-3, h=0.08, seed=0):
    x = np.sort(rng.uniform(domain[0], domain[1], n))
    y = f(x) + rng.normal(0, noise, n)
    m = PelmeniRegressor(tree_type="simplex", max_depth=D, n_estimators=ne, learning_rate=lr,
                       lam=lam, h_init=h, n_outer=2, n_inner=8, lr_gate=0.05,
                       n_candidates=2, random_state=seed)
    m.fit(x[:, None], y)
    xg = np.linspace(domain[0], domain[1], 700)
    yg = m.predict(xg[:, None])
    grid_rmse = float(np.sqrt(np.mean((yg - f(xg)) ** 2)))
    return x, y, xg, yg, grid_rmse, m


def figure_polynomials_1d():
    specs = [
        (r"Квадратичный полином: $0.8x^2 - 1$", lambda x: 0.8 * x ** 2 - 1.0, (-2.0, 2.0)),
        (r"Полином 4-й степени: $0.25x^4 - 0.8x^2 + 0.5$", lambda x: 0.25 * x ** 4 - 0.8 * x ** 2 + 0.5, (-2.0, 2.0)),
        (r"Кубический полином: $0.4x^3 - x$", lambda x: 0.4 * x ** 3 - x, (-2.0, 2.0)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    for ax, (title, f, dom) in zip(axes, specs):
        x, y, xg, yg, rmse, m = fit_1d(f, dom)
        ax.scatter(x, y, s=16, color="black", alpha=0.45, label="обучающие точки (шум)")
        ax.plot(xg, f(xg), "--", color="black", lw=1.8, label="истинная функция")
        ax.plot(xg, yg, "-", color=RED, lw=2.6, label="Pelmeni (ансамбль CPWL-деревьев)")
        ax.set_title(f"{title}\nRMSE на сетке: {rmse:.4f}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=7, loc="best")
    fig.suptitle("Аппроксимация полиномов непрерывными кусочно-линейными oblivious-деревьями", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fn = os.path.join(OUT, "approx_polynomials_1d.png")
    fig.savefig(fn, dpi=160)
    plt.close(fig)
    return fn


def figure_sine():
    specs = [
        (r"Синусоида: $\sin(2\pi x)$", lambda x: np.sin(2 * np.pi * x), (0.0, 2.0), 120),
        (r"Сложная волна: $\sin(2\pi x)+0.4\sin(6\pi x)$", lambda x: np.sin(2 * np.pi * x) + 0.4 * np.sin(6 * np.pi * x), (0.0, 1.0), 140),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
    for ax, (title, f, dom, n) in zip(axes, specs):
        x, y, xg, yg, rmse, m = fit_1d(f, dom, n=n, noise=0.10, D=5, ne=150, lr=0.08, h=0.08)
        ax.scatter(x, y, s=14, color="black", alpha=0.4, label="обучающие точки (шум)")
        ax.plot(xg, f(xg), "--", color="black", lw=1.8, label="истинная функция")
        ax.plot(xg, yg, "-", color=RED, lw=2.4, label="Pelmeni")
        ax.set_title(f"{title}\nRMSE на сетке: {rmse:.4f}")
        ax.set_xlabel("x"); ax.set_ylabel("y")
        ax.grid(alpha=0.25); ax.legend(fontsize=7, loc="best")
    fig.suptitle("Аппроксимация синусоид: видны линейные участки кусков и изломы на границах", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fn = os.path.join(OUT, "approx_sine.png")
    fig.savefig(fn, dpi=160)
    plt.close(fig)
    return fn


def figure_polynomial_2d():
    rng2 = np.random.default_rng(1)
    n = 260
    X = rng2.uniform(-1.5, 1.5, size=(n, 2))
    f = lambda X: X[:, 0] ** 2 - 0.8 * X[:, 1] ** 2 + 0.9 * X[:, 0] * X[:, 1] + 0.3
    y = f(X) + rng2.normal(0, 0.08, n)
    m = PelmeniRegressor(tree_type="simplex", max_depth=6, n_estimators=250, learning_rate=0.09,
                       lam=0.003, h_init=0.07, n_outer=2, n_inner=8, lr_gate=0.05,
                       n_candidates=2, subsample=0.9, colsample_bytree=1.0,
                       oblique_lr=0.02, oblique_decay=0.05, random_state=0)
    t = time.time(); m.fit(X, y); dt = time.time() - t
    g = np.linspace(-1.5, 1.5, 45)
    G1, G2 = np.meshgrid(g, g)
    grid = np.c_[G1.ravel(), G2.ravel()]
    Ztrue = f(grid).reshape(G1.shape)
    Zpred = m.predict(grid).reshape(G1.shape)
    err = float(np.sqrt(np.mean((Zpred - Ztrue) ** 2)))
    fig = plt.figure(figsize=(14, 4.6))
    for k, (Z, title) in enumerate([(Ztrue, "Истинная поверхность"), (Zpred, "Pelmeni-поверхность")]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        surf = ax.plot_surface(G1, G2, Z, cmap=cm.coolwarm, linewidth=0, antialiased=True, alpha=0.95)
        ax.set_title(title); ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.set_zlabel("y")
        ax.view_init(elev=25, azim=-55)
    ax = fig.add_subplot(1, 3, 3)
    ax.contourf(G1, G2, Ztrue, levels=18, cmap=cm.coolwarm, alpha=0.55)
    cs = ax.contour(G1, G2, Zpred, levels=10, colors="black", linewidths=0.9)
    ax.set_title(f"Изолинии Pelmeni поверх истинной\nRMSE на сетке: {err:.4f} (t={dt:.1f}s)")
    ax.set_xlabel("x1"); ax.set_ylabel("x2"); ax.grid(alpha=0.15)
    fig.suptitle("2D-полином: $x_1^2 - 0.8x_2^2 + 0.9x_1x_2 + 0.3$ — кусочно-линейная oblivious-аппроксимация", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fn = os.path.join(OUT, "approx_polynomial_2d.png")
    fig.savefig(fn, dpi=160)
    plt.close(fig)
    return fn


def partial_dependence_slice(model, X, feature, grid_vals, fill="median"):
    base = X.copy()
    if fill == "median":
        base[:] = np.median(X, axis=0)
    out = []
    for v in grid_vals:
        B = base.copy(); B[:, feature] = v
        out.append(model.predict(B))
    return np.asarray(out)


def figure_real_airfoil():
    ds = load_dataset("airfoil")
    X, y = ds.X, ds.y
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=1)
    t = time.time()
    m = PelmeniRegressor(tree_type="simplex", max_depth=6, n_estimators=450, learning_rate=0.10,
                       lam=0.05, h_init=0.08, n_outer=1, n_inner=8, lr_gate=0.04,
                       n_candidates=2, subsample=0.9, colsample_bytree=0.7,
                       oblique_lr=0.02, oblique_decay=0.05, random_state=0)
    m.fit(Xtr, ytr)
    dt = time.time() - t
    pred = m.predict(Xte)
    r2 = float(r2_score(yte, pred)); rmse = float(np.sqrt(mean_squared_error(yte, pred)))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    ax = axes[0]
    ax.scatter(yte, pred, s=16, alpha=0.55, color=BLUE)
    lim = [min(yte.min(), pred.min()) - 0.5, max(yte.max(), pred.max()) + 0.5]
    ax.plot(lim, lim, "--", color="black", lw=1.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("истинное давление (test)"); ax.set_ylabel("предсказание Pelmeni")
    ax.set_title(f"Airfoil (реальные данные): test\n$R^2$={r2:.3f}, RMSE={rmse:.3f} (t={dt:.1f}s)")
    ax.grid(alpha=0.25)
    feats = ["frequency", "angle", "length", "velocity", "thickness"]
    for ax, fi, name in [(axes[1], 1, "angle (угол атаки)"), (axes[2], 4, "thickness (толщина)")]:
        gv = np.linspace(X[:, fi].min(), X[:, fi].max(), 200)
        pd = partial_dependence_slice(m, Xtr, fi, gv)
        ax.plot(gv, pd, color=RED, lw=2.5, label="Pelmeni partial dependence")

        qs = np.quantile(X[:, fi], np.linspace(0, 1, 15))
        xs, ys = [], []
        for a, b in zip(qs[:-1], qs[1:]):
            if b <= a:
                continue
            mask = (X[:, fi] >= a) & (X[:, fi] <= b)
            if mask.sum() > 0:
                xs.append(0.5 * (a + b)); ys.append(y[mask].mean())
        ax.plot(xs, ys, "o--", color="black", ms=4, lw=1.1, label="средние по корзинам (данные)")
        ax.set_xlabel(feats[fi]); ax.set_ylabel("pressure")
        ax.set_title(f"Реальные данные: частичная зависимость от {name}")
        ax.grid(alpha=0.25); ax.legend(fontsize=7)
    fig.suptitle("Pelmeni на реальных данных: Airfoil Self-Noise (5 признаков, 1503 объекта)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fn = os.path.join(OUT, "approx_real_airfoil.png")
    fig.savefig(fn, dpi=160)
    plt.close(fig)
    return fn, dict(r2=r2, rmse=rmse, time=dt)


def figure_real_energy():
    ds = load_dataset("energy")
    X, y = ds.X, ds.y
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=0)
    m = PelmeniRegressor(tree_type="simplex", max_depth=5, n_estimators=420, learning_rate=0.10,
                       lam=0.2, h_init=0.08, n_outer=2, n_inner=8, lr_gate=0.05,
                       n_candidates=2, subsample=0.9, colsample_bytree=0.8,
                       oblique_lr=0.01, oblique_decay=0.05, random_state=0)
    m.fit(Xtr, ytr)
    pred = m.predict(Xte)
    r2 = float(r2_score(yte, pred)); rmse = float(np.sqrt(mean_squared_error(yte, pred)))

    f1, f2 = 1, 6
    g1 = np.linspace(np.quantile(Xtr[:, f1], 0.02), np.quantile(Xtr[:, f1], 0.98), 40)
    g2 = np.linspace(np.quantile(Xtr[:, f2], 0.02), np.quantile(Xtr[:, f2], 0.98), 40)
    G1, G2 = np.meshgrid(g1, g2)
    base = np.median(Xtr, axis=0)
    pts = np.tile(base, (G1.size, 1))
    pts[:, f1] = G1.ravel(); pts[:, f2] = G2.ravel()
    Z = m.predict(pts).reshape(G1.shape)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.6))
    ax = axes[0]
    cf = ax.contourf(G1, G2, Z, levels=18, cmap=cm.coolwarm)
    fig.colorbar(cf, ax=ax, label="предсказанная heating load, кВт·ч")
    ax.set_xlabel("V2: площадь поверхности"); ax.set_ylabel("V7: площадь остекления")
    ax.set_title("Pelmeni: 2D partial dependence (V2 × V7) на Energy")
    ax.grid(alpha=0.15)
    ax = axes[1]
    ax.scatter(yte, pred, s=20, alpha=0.6, color=BLUE)
    lim = [min(yte.min(), pred.min()) - 1, max(yte.max(), pred.max()) + 1]
    ax.plot(lim, lim, "--", color="black", lw=1.5)
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("истинная heating load (test)"); ax.set_ylabel("предсказание Pelmeni")
    ax.set_title(f"Energy (реальные данные): test\n$R^2$={r2:.3f}, RMSE={rmse:.3f}")
    ax.grid(alpha=0.25)
    fig.suptitle("Pelmeni на реальных данных: Energy Efficiency (8 признаков, 768 объектов)", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fn = os.path.join(OUT, "approx_real_energy.png")
    fig.savefig(fn, dpi=160)
    plt.close(fig)
    return fn, dict(r2=r2, rmse=rmse)


def make_gallery(files):
    from PIL import Image
    imgs = [Image.open(f).convert("RGB") for f in files]
    w = 900
    resized = []
    for im in imgs:
        h = int(im.height * w / im.width)
        resized.append(im.resize((w, h)))
    total_h = sum(im.height for im in resized) + 10 * (len(resized) - 1)
    canvas = Image.new("RGB", (w, total_h), "white")
    y = 0
    for im in resized:
        canvas.paste(im, (0, y)); y += im.height + 10
    fn = os.path.join(OUT, "approx_gallery.png")
    canvas.save(fn)
    return fn


if __name__ == "__main__":
    out = {}
    out["poly1d"] = figure_polynomials_1d()
    out["sine"] = figure_sine()
    out["poly2d"] = figure_polynomial_2d()
    out["airfoil"], meta_a = figure_real_airfoil()
    out["energy"], meta_e = figure_real_energy()
    print("generated:", out)
    print("airfoil:", meta_a, "energy:", meta_e)
    gallery = make_gallery([out["poly1d"], out["sine"], out["poly2d"], out["airfoil"]])
    print("gallery:", gallery)

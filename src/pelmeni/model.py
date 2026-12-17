'Core NumPy piecewise-linear oblivious tree primitives.'

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve






def sigmoid(z: np.ndarray) -> np.ndarray:
    out = np.empty_like(z, dtype=np.float64)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def logit(p: float) -> float:
    p = min(max(float(p), 1e-9), 1.0 - 1e-9)
    return math.log(p / (1.0 - p))


def _log_loss_from_scores(F: np.ndarray, y: np.ndarray) -> float:

    return float(np.mean(np.logaddexp(0.0, F) - y * F))


def _softmax(F: np.ndarray) -> np.ndarray:
    Fc = F - F.max(axis=1, keepdims=True)
    E = np.exp(Fc)
    return E / E.sum(axis=1, keepdims=True)


def _softmax_logloss(F: np.ndarray, y: np.ndarray) -> float:
    Fc = F - F.max(axis=1, keepdims=True)
    logsum = np.log(np.exp(Fc).sum(axis=1))
    return float(np.mean(logsum - Fc[np.arange(len(y)), y.astype(np.int64)]))






def make_quantile_bins(X: np.ndarray, max_bins: int = 128) -> Tuple[List[np.ndarray], np.ndarray, np.ndarray]:
    'Return per-feature split thresholds, bin indices and bin counts.'
    n, d = X.shape
    thrs: List[np.ndarray] = []
    bins = np.zeros((n, d), dtype=np.int32)
    nb = np.zeros(d, dtype=np.int64)
    max_bins = max(int(max_bins), 2)
    n_rank = max_bins - 1
    for j in range(d):
        col = X[:, j]
        lo, hi = col.min(), col.max()
        if hi <= lo:
            mids = np.empty(0, dtype=np.float64)
        else:
            s = np.sort(col)
            uniq = np.unique(s)
            if len(uniq) <= max_bins:


                mids = 0.5 * (uniq[:-1] + uniq[1:])
            else:
                mids_list = []

                for p in np.linspace(0.0, 1.0, n_rank + 1)[1:-1]:
                    cut = int(round(p * n))
                    cut = min(max(cut, 1), n - 1)
                    while cut < n - 1 and s[cut] == s[cut - 1]:
                        cut += 1
                    if s[cut] != s[cut - 1]:
                        mids_list.append(0.5 * (s[cut - 1] + s[cut]))
                mids = np.unique(np.asarray(mids_list, dtype=np.float64))


                need = max_bins - len(mids)
                if need > 0:
                    u = len(uniq)
                    extra = []
                    idxs = {1, u - 1}
                    for p in np.linspace(0.0, 1.0, need + 2)[1:-1]:
                        idx = int(round(p * (u - 1)))
                        idxs.add(min(max(idx, 1), u - 1))
                    for idx in sorted(idxs):
                        extra.append(0.5 * (uniq[idx - 1] + uniq[idx]))
                    mids = np.unique(np.concatenate([mids, np.asarray(extra, dtype=np.float64)]))
        thrs.append(mids)
        nb[j] = len(mids) + 1
        if len(mids):
            bins[:, j] = np.searchsorted(mids, col, side="left")
    return thrs, bins, nb






@dataclass
class SoftObliviousTree:
    feat: np.ndarray
    thr: np.ndarray
    logh: np.ndarray
    coef: np.ndarray
    proj: Optional[np.ndarray] = None

    @property
    def depth(self) -> int:
        return int(self.feat.shape[0])

    def project(self, Xs: np.ndarray) -> np.ndarray:
        if self.proj is None:
            return Xs[:, self.feat]
        return Xs @ self.proj.T

    def gates(self, Xs: np.ndarray, need_aux: bool = False):
        Z = self.project(Xs)
        h = np.exp(self.logh)
        u = (Z - self.thr[None, :]) / (2.0 * h[None, :]) + 0.5
        G = np.clip(u, 0.0, 1.0)
        if need_aux:
            active = (u > 0.0) & (u < 1.0)
            return G, Z, h, active
        return G

    def phi(self, G: np.ndarray, need_prefixes: bool = False):
        n, D = G.shape
        P = np.ones((n, 1), dtype=np.float64)
        prefixes = [P] if need_prefixes else None
        for l in range(D):
            g = G[:, l:l + 1]
            P = np.concatenate((P * (1.0 - g), P * g), axis=1)
            if need_prefixes:
                prefixes.append(P)
        return (P, prefixes) if need_prefixes else P

    def predict(self, Xs: np.ndarray) -> np.ndarray:
        G = self.gates(Xs)
        return self.phi(G) @ self.coef






def _solve_leaf(Phi: np.ndarray, g: np.ndarray, h: np.ndarray, lam: float):
    'Exact Newton leaf coefficients for fixed gates.'
    L = Phi.shape[1]
    M = Phi.T @ (h[:, None] * Phi)
    M.flat[:: L + 1] += lam
    rhs = -(Phi.T @ g)
    try:
        cf = cho_factor(M, lower=True, check_finite=False)
        w = cho_solve(cf, rhs, check_finite=False)
    except Exception:
        w = np.linalg.solve(M, rhs)
    return w


def _quad_objective(T: np.ndarray, g: np.ndarray, h: np.ndarray, w: np.ndarray, lam: float) -> float:
    return float(np.dot(g, T) + 0.5 * np.dot(h, T * T) + 0.5 * lam * np.dot(w, w))


def init_hard_oblivious(
    g: np.ndarray,
    h: np.ndarray,
    bins: np.ndarray,
    nb: np.ndarray,
    thrs: List[np.ndarray],
    feats: np.ndarray,
    depth: int,
    lam_init: float,
    rng: Optional[np.random.Generator] = None,
    split_strength: float = 0.0,
):
    'Greedy level-wise hard oblivious tree used as a warm start.'
    n = g.shape[0]
    leaf = np.zeros(n, dtype=np.int64)
    feat = np.zeros(depth, dtype=np.int64)
    thr = np.zeros(depth, dtype=np.float64)
    chosen_bin = np.zeros(depth, dtype=np.int64)
    L = 1
    for l in range(depth):
        best_score = -np.inf
        best_j = -1
        best_b = -1
        for j in feats:
            B = int(nb[j])
            if B <= 1:
                continue
            key = leaf * B + bins[:, j]
            G = np.bincount(key, weights=g, minlength=L * B).reshape(L, B)
            H = np.bincount(key, weights=h, minlength=L * B).reshape(L, B)
            Gtot = G.sum(axis=1, keepdims=True)
            Htot = H.sum(axis=1, keepdims=True)
            cG = np.cumsum(G, axis=1)
            cH = np.cumsum(H, axis=1)
            GL = cG[:, :-1]
            HL = cH[:, :-1]
            GR = Gtot - GL
            HR = Htot - HL
            eps_h = 1e-12 if lam_init <= 0.0 else lam_init
            score = (GL * GL / np.maximum(HL + eps_h, 1e-12) + GR * GR / np.maximum(HR + eps_h, 1e-12)).sum(axis=0)
            if split_strength > 0.0 and rng is not None:
                score = score * np.exp(split_strength * rng.standard_normal(score.shape))
            b = int(np.argmax(score))
            sc = float(score[b])
            if sc > best_score:
                best_score = sc
                best_j = int(j)
                best_b = b
        if best_j < 0:

            feat[l] = 0
            thr[l] = 0.0
            chosen_bin[l] = 0
            continue
        feat[l] = best_j
        thr[l] = thrs[best_j][best_b]
        chosen_bin[l] = best_b
        side = (bins[:, best_j] > best_b).astype(np.int64)
        leaf = leaf + side * L
        L <<= 1
    return feat, thr, chosen_bin


def gate_gradients(
    Z: np.ndarray,
    G: np.ndarray,
    hh: np.ndarray,
    active: np.ndarray,
    prefixes: Sequence[np.ndarray],
    q: np.ndarray,
    w: np.ndarray,
    Xs: Optional[np.ndarray] = None,
    proj: Optional[np.ndarray] = None,
):
    'Reverse sweep through the oblivious Kronecker product.'
    D = G.shape[1]
    grad_t = np.zeros(D, dtype=np.float64)
    grad_lh = np.zeros(D, dtype=np.float64)
    grad_p = np.zeros_like(proj) if proj is not None else None
    adj = q[:, None] * w[None, :]
    for l in range(D - 1, -1, -1):
        cols = 1 << l
        prev = prefixes[l]
        al = adj[:, :cols]
        ar = adj[:, cols: 2 * cols]
        dg = (prev * (ar - al)).sum(axis=1)
        gl = G[:, l]
        adj = al * (1.0 - gl)[:, None] + ar * gl[:, None]
        act = active[:, l]
        dga = dg[act]
        grad_t[l] = (-0.5 / hh[l]) * dga.sum()

        grad_lh[l] = (-(G[act, l] - 0.5) * dga).sum()
        if grad_p is not None:

            grad_p[l] = (Xs[act].T @ dga) / (2.0 * hh[l])
    return grad_t, grad_lh, grad_p


def optimize_tree(
    Xs: np.ndarray,
    g: np.ndarray,
    h: np.ndarray,
    feat: np.ndarray,
    thr: np.ndarray,
    logh: np.ndarray,
    lam: float,
    h_min: float,
    h_max: float,
    n_outer: int = 2,
    n_inner: int = 4,
    lr_gate: float = 0.05,
    proj: Optional[np.ndarray] = None,
    oblique_lr: float = 0.0,
    oblique_decay: float = 0.0,
):
    'Fit leaf pieces and jointly refine continuous split gates.'
    D = len(feat)
    thr = thr.astype(np.float64, copy=True)
    logh = np.clip(logh.astype(np.float64, copy=True), math.log(h_min), math.log(h_max))
    proj_cur = None if proj is None else proj.astype(np.float64, copy=True)
    proj0 = None if proj is None else proj.astype(np.float64, copy=True)
    use_oblique = proj_cur is not None and oblique_lr > 0.0

    def forward(thr_, logh_, proj_):
        tr = SoftObliviousTree(feat, thr_, logh_, np.empty(0), proj_)
        G, Z, hh, active = tr.gates(Xs, need_aux=True)
        Phi, prefixes = tr.phi(G, need_prefixes=True)
        return G, Z, hh, active, Phi, prefixes

    G, Z, hh, active, Phi, prefixes = forward(thr, logh, proj_cur)
    if proj_cur is None:
        lo = Xs[:, feat].min(axis=0)
        hi = Xs[:, feat].max(axis=0)
        span = hi - lo
        lo = lo - 0.05 * span - 1e-9
        hi = hi + 0.05 * span + 1e-9
    else:
        lo = Z.min(axis=0) - 0.5
        hi = Z.max(axis=0) + 0.5
    w = _solve_leaf(Phi, g, h, lam)
    best_obj = _quad_objective(Phi @ w, g, h, w, lam)
    best = (thr.copy(), logh.copy(), w.copy(), None if proj_cur is None else proj_cur.copy(), best_obj)

    mt = np.zeros(D)
    vt = np.zeros(D)
    ml = np.zeros(D)
    vl = np.zeros(D)
    if proj_cur is not None:
        mp = np.zeros_like(proj_cur)
        vp = np.zeros_like(proj_cur)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    log_hmin, log_hmax = math.log(h_min), math.log(h_max)
    for outer in range(n_outer):
        for _ in range(n_inner):
            tree = SoftObliviousTree(feat, thr, logh, w, proj_cur)
            G, Z, hh, active = tree.gates(Xs, need_aux=True)
            Phi, prefixes = tree.phi(G, need_prefixes=True)
            T = Phi @ w
            q = g + h * T
            gt, glh, gp = gate_gradients(
                Z, G, hh, active, prefixes, q, w,
                Xs=Xs if use_oblique else None,
                proj=proj_cur if use_oblique else None,
            )
            step += 1
            b1c = 1.0 - beta1 ** step
            b2c = 1.0 - beta2 ** step
            mt = beta1 * mt + (1.0 - beta1) * gt
            vt = beta2 * vt + (1.0 - beta2) * gt * gt
            ml = beta1 * ml + (1.0 - beta1) * glh
            vl = beta2 * vl + (1.0 - beta2) * glh * glh
            thr = np.clip(thr - lr_gate * (mt / b1c) / (np.sqrt(vt / b2c) + eps), lo, hi)
            logh = np.clip(logh - lr_gate * (ml / b1c) / (np.sqrt(vl / b2c) + eps), log_hmin, log_hmax)
            if use_oblique:
                mp = beta1 * mp + (1.0 - beta1) * gp
                vp = beta2 * vp + (1.0 - beta2) * gp * gp
                pnew = proj_cur - oblique_lr * (mp / b1c) / (np.sqrt(vp / b2c) + eps)
                if oblique_decay > 0.0:
                    pnew = (1.0 - oblique_decay) * pnew + oblique_decay * proj0
                proj_cur = pnew / (np.linalg.norm(pnew, axis=1, keepdims=True) + 1e-12)

        G, Z, hh, active, Phi, prefixes = forward(thr, logh, proj_cur)
        w = _solve_leaf(Phi, g, h, lam)
        obj = _quad_objective(Phi @ w, g, h, w, lam)
        if obj < best_obj:
            best_obj = obj
            best = (thr.copy(), logh.copy(), w.copy(),
                    None if proj_cur is None else proj_cur.copy(), obj)
    thr, logh, w, proj_best, obj = best
    return SoftObliviousTree(
        feat.copy(), thr.copy(), logh.copy(), w.copy(),
        None if proj_best is None else proj_best.copy(),
    ), float(obj)






class PelmeniCore:
    'Continuous Piecewise-Linear Oblivious Tree boosting (CPU reference).'

    def __init__(
        self,
        loss: str = "regression",
        n_estimators: int = 500,
        learning_rate: float = 0.1,
        max_depth: int = 6,
        lam: float = 1.0,
        h_init: float = 0.03,
        h_min: float = 1e-3,
        h_max: float = 1.0,
        n_outer: int = 2,
        n_inner: int = 4,
        lr_gate: float = 0.05,
        max_bins: int = 128,
        subsample: Optional[float] = None,
        colsample_bytree: Optional[float] = None,
        n_candidates: int = 1,
        oblique_lr: float = 0.0,
        oblique_decay: float = 0.0,
        oblique_init: str = "axis",
        oblique_sigma: float = 0.3,
        h_init_mode: str = "fixed",
        h_init_quantile: float = 0.25,
        line_search: bool = False,
        affine: bool = False,
        affine_lam: Optional[float] = None,
        asym: bool = False,
        center_bump: bool = False,
        tree_aggregate: str = "best",
        linear_base: bool = False,
        linear_lam: float = 1.0,
        label_smoothing: float = 0.0,
        calibrate: bool = False,
        val_smoothing: float = 0.0,
        huber_delta: float = 0.0,
        tukey_delta: float = 0.0,
        trim_delta: float = 0.0,
        z2_threshold: float = 0.0,
        z2_max_frac: float = 0.25,
        early_stopping_rounds: Optional[int] = None,
        random_state: int = 0,
        verbose: bool = False,
        device: str = "cpu",
    ):
        self.loss = loss
        self.n_estimators = int(n_estimators)
        self.learning_rate = float(learning_rate)
        self.max_depth = int(max_depth)
        self.lam = float(lam)
        self.h_init = float(h_init)
        self.h_min = float(h_min)
        self.h_max = float(h_max)
        self.n_outer = int(n_outer)
        self.n_inner = int(n_inner)
        self.lr_gate = float(lr_gate)
        self.max_bins = int(max_bins)
        self.subsample = subsample
        self.colsample_bytree = colsample_bytree
        self.n_candidates = int(n_candidates)
        self.oblique_lr = float(oblique_lr)
        self.oblique_decay = float(oblique_decay)
        self.oblique_init = str(oblique_init)
        self.oblique_sigma = float(oblique_sigma)
        self.h_init_mode = str(h_init_mode)
        self.h_init_quantile = float(h_init_quantile)
        self.line_search = bool(line_search)
        self.affine = bool(affine)
        self.affine_lam = None if affine_lam is None else float(affine_lam)
        self.asym = bool(asym)
        self.center_bump = bool(center_bump)
        self.tree_aggregate = str(tree_aggregate)
        if self.asym or self.center_bump or self.tree_aggregate != "best" or self.affine:
            raise NotImplementedError("asym/center_bump/tree_aggregate/affine are implemented in tree_type='simplex' only")
        self.linear_base = bool(linear_base)
        self.linear_lam = float(linear_lam)
        self.label_smoothing = float(label_smoothing)
        self.calibrate = bool(calibrate)
        self.val_smoothing = float(val_smoothing)
        self.huber_delta = float(huber_delta)
        self.tukey_delta = float(tukey_delta)
        self.trim_delta = float(trim_delta)
        self.z2_threshold = float(z2_threshold)
        self.z2_max_frac = float(z2_max_frac)
        self.last_outlier_fraction_ = 0.0
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.device = device


    def _standardize_fit(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return (X - self.mean_) / self.scale_

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_


    def _sample_feats(self, d: int, candidate: int, rng: np.random.Generator) -> np.ndarray:
        all_feats = np.arange(d, dtype=np.int64)
        cs = self.colsample_bytree
        if candidate == 0 and cs is None:
            return all_feats
        frac = cs if cs is not None else 0.75
        k = max(1, int(round(frac * d)))
        if k >= d:
            return all_feats
        return np.sort(rng.choice(d, size=k, replace=False))

    def _initial_logh(self, Xfit, feat, thr, proj0):
        D = len(feat)
        if self.h_init_mode == "quantile":
            Z = Xfit @ proj0.T if proj0 is not None else Xfit[:, feat]
            q = np.quantile(np.abs(Z - thr[None, :]), self.h_init_quantile, axis=0)
            h0 = np.clip(np.maximum(self.h_init, q), self.h_min, self.h_max)
        else:
            h0 = np.full(D, min(max(self.h_init, self.h_min), self.h_max))
        return np.log(h0)

    def _build_tree(self, Xs, g, h, rng):
        n, d = Xs.shape
        D = self.max_depth
        if self.subsample is not None and self.subsample < 1.0:
            m = max(2 * D, int(round(self.subsample * n)))
            idx = rng.choice(n, size=min(m, n), replace=False)
            Xfit, gfit, hfit = Xs[idx], g[idx], h[idx]
            bins_fit = self.bins_[idx]
        else:
            Xfit, gfit, hfit, bins_fit = Xs, g, h, self.bins_

        best_tree, best_obj = None, np.inf
        use_oblique = self.oblique_lr > 0.0 or self.oblique_decay > 0.0
        for c in range(max(1, self.n_candidates)):
            feats = self._sample_feats(d, c, rng)
            feat, thr, _ = init_hard_oblivious(
                gfit, hfit, bins_fit, self.nb_, self.thrs_, feats, D, self.lam
            )
            proj0 = None
            if use_oblique:
                proj0 = np.zeros((D, d), dtype=np.float64)
                proj0[np.arange(D), feat] = 1.0
                if self.oblique_init == "tilted":
                    proj0 = proj0 + self.oblique_sigma * rng.normal(size=(D, d))
                elif self.oblique_init == "random" and c > 0:
                    proj0 = rng.normal(size=(D, d))
                proj0 = proj0 / (np.linalg.norm(proj0, axis=1, keepdims=True) + 1e-12)
            logh = self._initial_logh(Xfit, feat, thr, proj0)
            tree, obj = optimize_tree(
                Xfit, gfit, hfit, feat, thr, logh, self.lam,
                self.h_min, self.h_max, self.n_outer, self.n_inner, self.lr_gate,
                proj=proj0, oblique_lr=self.oblique_lr, oblique_decay=self.oblique_decay,
            )
            if obj < best_obj:
                best_obj, best_tree = obj, tree
        return best_tree


    def _fit_linear_base(self, Xs, y):
        self.lin0_ = None
        n, d = Xs.shape
        if not self.linear_base:
            return
        alpha = self.linear_lam
        if self.loss == "regression":
            G = Xs.T @ Xs
            G.flat[:: d + 1] += alpha
            a = np.linalg.solve(G, Xs.T @ (y - y.mean()))
            self.lin0_ = a
        elif self.loss == "logistic":
            yy = y.astype(np.float64)
            Xd = np.hstack([np.ones((n, 1)), Xs])
            w = np.zeros(d + 1)
            pen = np.ones(d + 1)
            pen[0] = 0.0
            for _ in range(25):
                z = Xd @ w
                p = sigmoid(z)
                grad = Xd.T @ (p - yy) + alpha * pen * w
                hw = np.maximum(p * (1.0 - p), 1e-9)
                H = Xd.T @ (hw[:, None] * Xd) + alpha * np.diag(pen)
                try:
                    step = np.linalg.solve(H, grad)
                except Exception:
                    break
                w = w - step
                if np.max(np.abs(step)) < 1e-8:
                    break
            self.F0_ = float(w[0])
            self.lin0_ = w[1:].copy()
        elif self.loss == "multiclass":
            from scipy.optimize import minimize
            K = self.K_
            yint = y.astype(np.int64)
            Y = np.eye(K)[yint]

            def fun_grad(theta):
                W = theta[:K * d].reshape(K, d)
                b = theta[K * d:]
                Z = Xs @ W.T + b
                Zc = Z - Z.max(axis=1, keepdims=True)
                E = np.exp(Zc)
                S = E.sum(axis=1, keepdims=True)
                P = E / S
                loss = float(np.mean(np.log(S[:, 0]) - Zc[np.arange(n), yint]) + 0.5 * alpha * np.sum(W * W))
                G = (P - Y) / n
                gW = G.T @ Xs + alpha * W
                gb = G.sum(axis=0)
                return loss, np.concatenate([gW.ravel(), gb])

            res = minimize(fun_grad, np.zeros(K * d + K), jac=True, method="L-BFGS-B",
                           options={"maxiter": 200})
            W = res.x[:K * d].reshape(K, d)
            b = res.x[K * d:]
            self.F0_ = b.copy()
            self.lin0_ = W.copy()

    def _initial_scores(self, Xs):
        n = Xs.shape[0]
        if self.loss == "multiclass":
            if self.lin0_ is not None:
                return np.tile(self.F0_, (n, 1)) + Xs @ self.lin0_.T
            return np.tile(self.F0_, (n, 1))
        base = np.full(n, self.F0_)
        if getattr(self, "lin0_", None) is not None:
            base = base + Xs @ self.lin0_
        return base


    def fit(self, X, y, eval_set=None):
        t_start = time.time()
        Xs = self._standardize_fit(X)
        y = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        self.n_features_in_ = d
        self.thrs_, self.bins_, self.nb_ = make_quantile_bins(Xs, self.max_bins)
        self.rng_ = np.random.default_rng(self.random_state)
        self.trees_: List = []
        self.history_ = {"train": [], "val": []}
        self.early_stopped_ = False
        self.best_iteration_ = 0
        self.best_score_ = np.inf
        self.lin0_ = None
        D = self.max_depth

        if self.loss == "regression":
            self.F0_ = float(y.mean())
        elif self.loss == "logistic":
            y = y.astype(np.float64)
            self.F0_ = logit(y.mean())
        elif self.loss == "multiclass":
            y = y.astype(np.int64)
            self.K_ = int(y.max()) + 1
            cnt = np.bincount(y, minlength=self.K_).astype(np.float64)
            pri = np.clip(cnt / n, 1e-12, 1.0)
            self.F0_ = np.log(pri)
        else:
            raise ValueError(f"unknown loss: {self.loss}")
        self._fit_linear_base(Xs, y)
        F = self._initial_scores(Xs)

        if eval_set is not None:
            Xev, yev = eval_set
            Xev_s = self._standardize(Xev)
            yev = np.asarray(yev, dtype=np.float64)
            if self.loss == "multiclass":
                yev = yev.astype(np.int64)
            Fev = self._initial_scores(Xev_s)
        else:
            Xev_s = yev = Fev = None

        def train_metric(F_):
            if self.loss == "regression":
                return float(np.mean((F_ - y) ** 2))
            if self.loss == "logistic":
                return _log_loss_from_scores(F_, y)
            return _softmax_logloss(F_, y)

        def val_metric(F_):
            if self.loss == "regression":
                return float(np.mean((F_ - yev) ** 2))
            if self.loss == "logistic":
                return _log_loss_from_scores(F_, yev)
            return _softmax_logloss(F_, yev)

        self.history_["train"].append(train_metric(F))
        if eval_set is not None:
            self.history_["val"].append(val_metric(Fev))
            self.best_score_ = self.history_["val"][0]
        no_improve = 0

        for m in range(self.n_estimators):
            t0 = time.time()
            if self.loss in ("regression", "logistic"):
                if self.loss == "regression":
                    g = F - y
                    h = np.ones(n, dtype=np.float64)
                else:
                    p = sigmoid(F)
                    g = p - y
                    h = np.maximum(p * (1.0 - p), 1e-12)
                tree = self._build_tree(Xs, g, h, self.rng_)
                if self.line_search:
                    self._line_search_single(tree, Xs, F, y)
                self.trees_.append(tree)
                F = F + self.learning_rate * tree.predict(Xs)
                if eval_set is not None:
                    Fev = Fev + self.learning_rate * tree.predict(Xev_s)
            else:
                P = _softmax(F)
                Y = np.eye(self.K_)[y]
                trees_k = []
                if self.line_search:
                    for k in range(self.K_):
                        g = P[:, k] - Y[:, k]
                        h = np.maximum(P[:, k] * (1.0 - P[:, k]), 1e-12)
                        tree = self._build_tree(Xs, g, h, self.rng_)
                        self._line_search_multiclass(tree, Xs, F, Y, k)
                        trees_k.append(tree)
                        F[:, k] += self.learning_rate * tree.predict(Xs)
                        if eval_set is not None:
                            Fev[:, k] += self.learning_rate * tree.predict(Xev_s)
                        P = _softmax(F)
                else:
                    for k in range(self.K_):
                        g = P[:, k] - Y[:, k]
                        h = np.maximum(P[:, k] * (1.0 - P[:, k]), 1e-12)
                        trees_k.append(self._build_tree(Xs, g, h, self.rng_))
                    for k, tree in enumerate(trees_k):
                        F[:, k] += self.learning_rate * tree.predict(Xs)
                        if eval_set is not None:
                            Fev[:, k] += self.learning_rate * tree.predict(Xev_s)
                self.trees_.append(trees_k)

            self.history_["train"].append(train_metric(F))
            if eval_set is not None:
                val = val_metric(Fev)
                self.history_["val"].append(val)
                if val < self.best_score_ - 1e-12:
                    self.best_score_ = val
                    self.best_iteration_ = m + 1
                    no_improve = 0
                else:
                    no_improve += 1
            else:
                self.best_iteration_ = m + 1

            if self.verbose and (m == 0 or (m + 1) % 25 == 0 or m + 1 == self.n_estimators):
                val = self.history_["val"][-1] if eval_set is not None else None
                print(
                    f"[Pelmeni] iter {m + 1:4d} train={self.history_['train'][-1]:.6f}"
                    + (f" val={val:.6f}" if val is not None else "")
                    + f" ({time.time() - t0:.3f}s)"
                )
            if (
                self.early_stopping_rounds is not None
                and eval_set is not None
                and no_improve >= self.early_stopping_rounds
            ):
                self.early_stopped_ = True
                break

        self.n_trees_ = len(self.trees_)
        if eval_set is not None and self.best_iteration_ == 0:
            self.best_iteration_ = int(np.argmin(self.history_["val"]))
        self.fit_time_ = time.time() - t_start
        return self

    def _line_search_single(self, tree, Xs, F, y):
        'Exact 1-D line search for the step size of one regression/logistic tree.'
        u = self.learning_rate * tree.predict(Xs)
        if not np.any(u):
            return
        if self.loss == "regression":
            g = F - y
            a = -np.dot(g, u) / max(np.dot(u, u), 1e-12)
            a = float(np.clip(a, 0.0, 2.0))
        else:
            a = 1.0
            for _ in range(8):
                p = sigmoid(F + a * u)
                grad = np.mean((p - y) * u)
                hess = np.mean(p * (1.0 - p) * u * u)
                if hess < 1e-14:
                    break
                a_new = float(np.clip(a - grad / hess, 0.0, 2.0))
                if abs(a_new - a) < 1e-5:
                    a = a_new
                    break
                a = a_new
        tree.coef = tree.coef * a

    def _line_search_multiclass(self, tree, Xs, F, Y, k):
        'Exact 1-D line search for one class tree of the softmax model.'
        u = self.learning_rate * tree.predict(Xs)
        if not np.any(u):
            return
        a = 1.0
        Fk = F.copy()
        for _ in range(8):
            Fk[:, k] = F[:, k] + a * u
            P = _softmax(Fk)
            grad = np.mean((P[:, k] - Y[:, k]) * u)
            hess = np.mean(P[:, k] * (1.0 - P[:, k]) * u * u)
            if hess < 1e-14:
                break
            a_new = float(np.clip(a - grad / hess, 0.0, 2.0))
            if abs(a_new - a) < 1e-5:
                a = a_new
                break
            a = a_new
        tree.coef = tree.coef * a

    def _raw_predict(self, X, n_trees: Optional[int] = None, tree_slice: Optional[int] = None) -> np.ndarray:
        Xs = self._standardize(X)
        n = Xs.shape[0]
        if n_trees is None:
            if self.early_stopping_rounds is not None and "val" in self.history_ and self.history_["val"]:
                n_trees = self.best_iteration_
            else:
                n_trees = self.n_trees_
        if self.loss == "multiclass":
            F = self._initial_scores(Xs)
            for trees_k in self.trees_[:n_trees]:
                for k, tr in enumerate(trees_k):
                    F[:, k] += self.learning_rate * tr.predict(Xs)
            return _softmax(F)
        F = self._initial_scores(Xs)
        for tr in self.trees_[:n_trees]:
            F = F + self.learning_rate * tr.predict(Xs)
        if self.loss == "logistic":
            return sigmoid(F)
        return F

    def staged_raw_predict(self, X, step: int = 1, include_init: bool = True):
        'Yield (n_trees, raw_margin) after every `step` trees.'
        Xs = self._standardize(X)
        n = Xs.shape[0]
        if self.loss == "multiclass":
            F = self._initial_scores(Xs)
            if include_init:
                yield 0, F.copy()
            for m, trees_k in enumerate(self.trees_, start=1):
                for k, tr in enumerate(trees_k):
                    F[:, k] += self.learning_rate * tr.predict(Xs)
                if m % step == 0 or m == len(self.trees_):
                    yield m, F.copy()
        else:
            F = self._initial_scores(Xs)
            if include_init:
                yield 0, F.copy()
            for m, tr in enumerate(self.trees_, start=1):
                F = F + self.learning_rate * tr.predict(Xs)
                if m % step == 0 or m == len(self.trees_):
                    yield m, F.copy()

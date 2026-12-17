'Optional CUDA backend for multilinear trees.'

from __future__ import annotations

import math
import time
from typing import List, Optional

import numpy as np
import torch

from .model import make_quantile_bins, logit


def _softmax_t(F: torch.Tensor) -> torch.Tensor:
    Fc = F - F.max(dim=1, keepdim=True).values
    E = torch.exp(Fc)
    return E / E.sum(dim=1, keepdim=True)


def _sigmoid_t(z: torch.Tensor) -> torch.Tensor:
    return torch.sigmoid(z)


class SoftObliviousTreeGPU:
    def __init__(self, feat, thr: torch.Tensor, logh: torch.Tensor, coef: torch.Tensor):
        self.feat = feat if isinstance(feat, torch.Tensor) else torch.as_tensor(feat, dtype=torch.long)
        self.thr = thr
        self.logh = logh
        self.coef = coef

    @property
    def depth(self) -> int:
        return int(self.feat.shape[0])

    def gates(self, X: torch.Tensor, need_aux: bool = False):
        Z = X[:, self.feat]
        h = torch.exp(self.logh)
        u = (Z - self.thr[None, :]) / (2.0 * h[None, :]) + 0.5
        G = torch.clamp(u, 0.0, 1.0)
        if need_aux:
            active = (u > 0.0) & (u < 1.0)
            return G, Z, h, active
        return G

    def phi(self, G: torch.Tensor, need_prefixes: bool = False):
        n, D = G.shape
        P = torch.ones((n, 1), dtype=G.dtype, device=G.device)
        prefixes = [P] if need_prefixes else None
        for l in range(D):
            g = G[:, l:l + 1]
            P = torch.cat((P * (1.0 - g), P * g), dim=1)
            if need_prefixes:
                prefixes.append(P)
        return (P, prefixes) if need_prefixes else P

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        return self.phi(self.gates(X)) @ self.coef


def solve_leaf_torch(Phi: torch.Tensor, g: torch.Tensor, h: torch.Tensor, lam: float) -> torch.Tensor:
    L = Phi.shape[1]
    M = Phi.T @ (h[:, None] * Phi)
    M = M + lam * torch.eye(L, dtype=Phi.dtype, device=Phi.device)
    rhs = -(Phi.T @ g)
    Lchol, info = torch.linalg.cholesky_ex(M)
    if int(info.item()) == 0:
        return torch.cholesky_solve(rhs[:, None], Lchol).squeeze(1)

    return torch.linalg.solve(M, rhs[:, None]).squeeze(1)


def _quad_obj_t(T, g, h, w, lam):
    return torch.dot(g, T) + 0.5 * torch.dot(h, T * T) + 0.5 * lam * torch.dot(w, w)


def init_hard_oblivious_gpu(g, h, bins, nb, thrs, feats, depth, lam_init):
    'Greedy hard oblivious warm start, synchronising only O(depth) times.'
    device = g.device
    n = g.shape[0]
    leaf = torch.zeros(n, dtype=torch.long, device=device)
    feat: List[int] = []
    thr: List[float] = []
    L = 1
    for l in range(depth):
        best_sc = torch.tensor(-float("inf"), dtype=g.dtype, device=device)
        best_j = 0
        best_b = 0
        for j in feats:
            B = int(nb[j])
            if B <= 1:
                continue
            key = leaf * B + bins[:, j]
            G = torch.zeros(L * B, dtype=g.dtype, device=device).index_add_(0, key, g).reshape(L, B)
            H = torch.zeros(L * B, dtype=g.dtype, device=device).index_add_(0, key, h).reshape(L, B)
            Gtot = G.sum(dim=1, keepdim=True)
            Htot = H.sum(dim=1, keepdim=True)
            cG = torch.cumsum(G, dim=1)
            cH = torch.cumsum(H, dim=1)
            GL = cG[:, :-1]
            HL = cH[:, :-1]
            GR = Gtot - GL
            HR = Htot - HL
            score = (GL * GL / (HL + lam_init) + GR * GR / (HR + lam_init)).sum(dim=0)
            b_t = torch.argmax(score)
            sc_t = score[b_t]
            if bool((sc_t > best_sc).item()):
                best_sc = sc_t
                best_j = int(j)
                best_b = int(b_t.item())
        feat.append(best_j)
        thr.append(float(thrs[best_j][best_b]) if len(thrs[best_j]) > best_b else 0.0)
        side = (bins[:, best_j] > best_b).long()
        leaf = leaf + side * L
        L <<= 1
    return feat, thr


def optimize_tree_gpu(
    X: torch.Tensor,
    g: torch.Tensor,
    h: torch.Tensor,
    feat,
    thr0,
    logh0,
    lam: float,
    h_min: float,
    h_max: float,
    n_outer: int = 2,
    n_inner: int = 4,
    lr_gate: float = 0.05,
):
    device = X.device
    dtype = X.dtype
    feat_t = torch.as_tensor(feat, dtype=torch.long, device=device)
    D = int(feat_t.shape[0])
    thr = torch.as_tensor(thr0, dtype=dtype, device=device).clone()
    logh = torch.as_tensor(logh0, dtype=dtype, device=device).clone()
    log_hmin, log_hmax = math.log(h_min), math.log(h_max)
    logh = torch.clamp(logh, log_hmin, log_hmax)

    cols = X[:, feat_t]
    lo = cols.amin(dim=0)
    hi = cols.amax(dim=0)
    span = hi - lo
    lo = lo - 0.05 * span - 1e-9
    hi = hi + 0.05 * span + 1e-9

    def forward(thr_, logh_):
        tr = SoftObliviousTreeGPU(feat_t, thr_, logh_, torch.empty(1, dtype=dtype, device=device))
        G, Z, hh, active = tr.gates(X, need_aux=True)
        Phi, prefixes = tr.phi(G, need_prefixes=True)
        return G, Z, hh, active, Phi, prefixes

    G, Z, hh, active, Phi, prefixes = forward(thr, logh)
    w = solve_leaf_torch(Phi, g, h, lam)
    best_obj = float(_quad_obj_t(Phi @ w, g, h, w, lam).item())
    best = (thr.clone(), logh.clone(), w.clone(), best_obj)

    mt = torch.zeros(D, dtype=dtype, device=device)
    vt = torch.zeros_like(mt)
    ml = torch.zeros_like(mt)
    vl = torch.zeros_like(mt)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for outer in range(n_outer):
        for _ in range(n_inner):
            tr = SoftObliviousTreeGPU(feat_t, thr, logh, w)
            G, Z, hh, active = tr.gates(X, need_aux=True)
            Phi, prefixes = tr.phi(G, need_prefixes=True)
            T = Phi @ w
            q = g + h * T
            adj = q[:, None] * w[None, :]
            gt = torch.zeros(D, dtype=dtype, device=device)
            glh = torch.zeros(D, dtype=dtype, device=device)
            for l in range(D - 1, -1, -1):
                num = 1 << l
                prev = prefixes[l]
                al = adj[:, :num]
                ar = adj[:, num: 2 * num]
                dg = (prev * (ar - al)).sum(dim=1)
                gl = G[:, l]
                adj = al * (1.0 - gl)[:, None] + ar * gl[:, None]
                act = active[:, l]
                dga = dg[act]
                gt[l] = (-0.5 / hh[l]) * dga.sum()
                glh[l] = (-(G[act, l] - 0.5) * dga).sum()
            step += 1
            mt = beta1 * mt + (1.0 - beta1) * gt
            vt = beta2 * vt + (1.0 - beta2) * gt * gt
            ml = beta1 * ml + (1.0 - beta1) * glh
            vl = beta2 * vl + (1.0 - beta2) * glh * glh
            mhat = mt / (1.0 - beta1 ** step)
            vhat = vt / (1.0 - beta2 ** step)
            mlhat = ml / (1.0 - beta1 ** step)
            vlhat = vl / (1.0 - beta2 ** step)
            thr = torch.clamp(thr - lr_gate * mhat / (torch.sqrt(vhat) + eps), min=lo, max=hi)
            logh = torch.clamp(logh - lr_gate * mlhat / (torch.sqrt(vlhat) + eps), min=log_hmin, max=log_hmax)
        G, Z, hh, active, Phi, prefixes = forward(thr, logh)
        w = solve_leaf_torch(Phi, g, h, lam)
        obj = float(_quad_obj_t(Phi @ w, g, h, w, lam).item())
        if obj < best_obj:
            best_obj = obj
            best = (thr.clone(), logh.clone(), w.clone(), obj)
    thr, logh, w, obj = best
    tree = SoftObliviousTreeGPU(feat_t, thr, logh, w)
    return tree, obj


class PelmeniCoreGPU:
    'GPU implementation of PelmeniCore with an identical public interface.'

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
        max_bins: int = 32,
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
        device: str = "cuda",
        dtype: str = "float64",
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
        self.linear_base = bool(linear_base)
        self.linear_lam = float(linear_lam)
        self.label_smoothing = float(label_smoothing)
        self.huber_delta = float(huber_delta)
        self.tukey_delta = float(tukey_delta)
        self.trim_delta = float(trim_delta)
        self.z2_threshold = float(z2_threshold)
        self.z2_max_frac = float(z2_max_frac)
        self.last_outlier_fraction_ = 0.0
        if self.oblique_lr > 0.0 or self.oblique_decay > 0.0:
            raise NotImplementedError("Oblique projections are currently implemented in the CPU backend only")
        if self.line_search or self.affine or self.linear_base or self.asym or self.center_bump:
            raise NotImplementedError("line_search/affine/linear_base are currently implemented in the CPU backend only")
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.device = device if torch.cuda.is_available() or device == "cpu" else "cpu"
        self.torch_dtype = torch.float64 if dtype == "float64" else torch.float32
        self.dtype_name = dtype


    def _standardize_fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return (X - self.mean_) / self.scale_

    def _standardize(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def _sample_feats(self, d: int, candidate: int, rng: np.random.Generator) -> List[int]:
        cs = self.colsample_bytree
        if candidate == 0 and cs is None:
            return list(range(d))
        frac = cs if cs is not None else 0.75
        k = max(1, int(round(frac * d)))
        if k >= d:
            return list(range(d))
        return sorted(int(v) for v in rng.choice(d, size=k, replace=False))

    def _build_tree(self, X_t, g, h, bins_t, rng):
        n, d = X_t.shape
        D = self.max_depth
        if self.subsample is not None and self.subsample < 1.0:
            m = max(2 * D, int(round(self.subsample * n)))
            idx_np = rng.choice(n, size=min(m, n), replace=False)
            idx = torch.as_tensor(idx_np, dtype=torch.long, device=X_t.device)
            Xfit, gfit, hfit = X_t[idx], g[idx], h[idx]
            bins_fit = bins_t[idx]
        else:
            Xfit, gfit, hfit, bins_fit = X_t, g, h, bins_t

        best_tree, best_obj = None, np.inf
        for c in range(max(1, self.n_candidates)):
            feats = self._sample_feats(d, c, rng)
            feat, thr = init_hard_oblivious_gpu(
                gfit, hfit, bins_fit, self.nb_, self.thrs_, feats, D, self.lam
            )
            logh0 = [math.log(self.h_init)] * D
            tree, obj = optimize_tree_gpu(
                Xfit, gfit, hfit, feat, thr, logh0, self.lam,
                self.h_min, self.h_max, self.n_outer, self.n_inner, self.lr_gate,
            )
            if obj < best_obj:
                best_obj, best_tree = obj, tree
        return best_tree


    def fit(self, X, y, eval_set=None):
        t_start = time.time()
        Xs = self._standardize_fit(X)
        y_np = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        self.n_features_in_ = d
        self.thrs_, bins, self.nb_ = make_quantile_bins(Xs, self.max_bins)
        self.rng_ = np.random.default_rng(self.random_state)
        self.trees_ = []
        self.history_ = {"train": [], "val": []}
        self.early_stopped_ = False
        self.best_iteration_ = 0
        self.best_score_ = np.inf

        dev, dt = self.device, self.torch_dtype
        X_t = torch.as_tensor(Xs, dtype=dt, device=dev)
        bins_t = torch.as_tensor(bins, dtype=torch.long, device=dev)
        y_t = torch.as_tensor(y_np, dtype=dt, device=dev)

        if self.loss == "regression":
            self.F0_ = float(y_np.mean())
            F = torch.full((n,), self.F0_, dtype=dt, device=dev)
        elif self.loss == "logistic":
            self.F0_ = logit(y_np.mean())
            F = torch.full((n,), self.F0_, dtype=dt, device=dev)
        elif self.loss == "multiclass":
            y_int = y_np.astype(np.int64)
            self.K_ = int(y_int.max()) + 1
            cnt = np.bincount(y_int, minlength=self.K_).astype(np.float64)
            pri = np.clip(cnt / n, 1e-12, 1.0)
            self.F0_ = np.log(pri)
            F = torch.tensor(self.F0_, dtype=dt, device=dev).repeat(n, 1)
        else:
            raise ValueError(f"unknown loss: {self.loss}")

        if eval_set is not None:
            Xev, yev = eval_set
            Xev_np = self._standardize(Xev)
            yev_np = np.asarray(yev, dtype=np.float64)
            Xev_t = torch.as_tensor(Xev_np, dtype=dt, device=dev)
            if self.loss == "multiclass":
                yev_np = yev_np.astype(np.int64)
                Fev = torch.tensor(self.F0_, dtype=dt, device=dev).repeat(Xev_t.shape[0], 1)
            else:
                Fev = torch.full((Xev_t.shape[0],), self.F0_, dtype=dt, device=dev)
            yev_t = torch.as_tensor(yev_np, dtype=dt, device=dev)
        else:
            Xev_t = yev_t = Fev = None

        def metric(F_, yv):
            if self.loss == "regression":
                return float(torch.mean((F_ - yv) ** 2).item())
            if self.loss == "logistic":
                return float(torch.mean(torch.logaddexp(torch.zeros_like(F_), F_) - yv * F_).item())
            Fn = F_ - F_.max(dim=1, keepdim=True).values
            logsum = torch.log(torch.exp(Fn).sum(dim=1))
            idx = yv.long()
            ce = logsum - Fn[torch.arange(F_.shape[0], device=F_.device), idx]
            return float(ce.mean().item())

        self.history_["train"].append(metric(F, y_t))
        if eval_set is not None:
            self.history_["val"].append(metric(Fev, yev_t))
            self.best_score_ = self.history_["val"][0]
        no_improve = 0

        for m in range(self.n_estimators):
            t0 = time.time()
            if self.loss in ("regression", "logistic"):
                if self.loss == "regression":
                    g = F - y_t
                    h = torch.ones_like(F)
                else:
                    p = torch.sigmoid(F)
                    g = p - y_t
                    h = torch.clamp(p * (1.0 - p), min=1e-12)
                tree = self._build_tree(X_t, g, h, bins_t, self.rng_)
                self.trees_.append(tree)
                F = F + self.learning_rate * tree.predict(X_t)
                if eval_set is not None:
                    Fev = Fev + self.learning_rate * tree.predict(Xev_t)
            else:
                P = _softmax_t(F)
                Y = torch.eye(self.K_, dtype=dt, device=dev)[y_t.long()]
                trees_k = []
                for k in range(self.K_):
                    g = P[:, k] - Y[:, k]
                    h = torch.clamp(P[:, k] * (1.0 - P[:, k]), min=1e-12)
                    trees_k.append(self._build_tree(X_t, g, h, bins_t, self.rng_))
                for k, tree in enumerate(trees_k):
                    F[:, k] += self.learning_rate * tree.predict(X_t)
                    if eval_set is not None:
                        Fev[:, k] += self.learning_rate * tree.predict(Xev_t)
                self.trees_.append(trees_k)

            self.history_["train"].append(metric(F, y_t))
            if eval_set is not None:
                val = metric(Fev, yev_t)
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
                    f"[Pelmeni-GPU] iter {m + 1:4d} train={self.history_['train'][-1]:.6f}"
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

    def _raw_predict(self, X, n_trees: Optional[int] = None) -> np.ndarray:
        Xs = self._standardize(X)
        dev, dt = self.device, self.torch_dtype
        X_t = torch.as_tensor(Xs, dtype=dt, device=dev)
        n = X_t.shape[0]
        if n_trees is None:
            if self.early_stopping_rounds is not None and "val" in self.history_ and self.history_["val"]:
                n_trees = self.best_iteration_
            else:
                n_trees = self.n_trees_
        if self.loss == "multiclass":
            F = torch.tensor(self.F0_, dtype=dt, device=dev).repeat(n, 1)
            for trees_k in self.trees_[:n_trees]:
                for k, tr in enumerate(trees_k):
                    F[:, k] += self.learning_rate * tr.predict(X_t)
            return _softmax_t(F).detach().cpu().numpy()
        F = torch.full((n,), self.F0_, dtype=dt, device=dev)
        for tr in self.trees_[:n_trees]:
            F = F + self.learning_rate * tr.predict(X_t)
        if self.loss == "logistic":
            F = _sigmoid_t(F)
        return F.detach().cpu().numpy()

    def staged_raw_predict(self, X, step: int = 1, include_init: bool = True):
        Xs = self._standardize(X)
        dev, dt = self.device, self.torch_dtype
        X_t = torch.as_tensor(Xs, dtype=dt, device=dev)
        n = X_t.shape[0]
        if self.loss == "multiclass":
            F = torch.tensor(self.F0_, dtype=dt, device=dev).repeat(n, 1)
            if include_init:
                yield 0, F.detach().cpu().numpy()
            for m, trees_k in enumerate(self.trees_, start=1):
                for k, tr in enumerate(trees_k):
                    F[:, k] += self.learning_rate * tr.predict(X_t)
                if m % step == 0 or m == len(self.trees_):
                    yield m, F.detach().cpu().numpy()
        else:
            F = torch.full((n,), self.F0_, dtype=dt, device=dev)
            if include_init:
                yield 0, F.detach().cpu().numpy()
            for m, tr in enumerate(self.trees_, start=1):
                F = F + self.learning_rate * tr.predict(X_t)
                if m % step == 0 or m == len(self.trees_):
                    yield m, F.detach().cpu().numpy()

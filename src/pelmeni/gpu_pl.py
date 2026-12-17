'Optional CUDA backend for simplicial trees.'

from __future__ import annotations

import math
import time
from typing import List, Optional

import numpy as np
import torch

from .model import make_quantile_bins, sigmoid, logit, init_hard_oblivious, _log_loss_from_scores, _softmax, _softmax_logloss
from .gpu import init_hard_oblivious_gpu
from .linear_tree import (
    _solve_leaf_pl, _solve_leaf_pl_aug, _solve_leaf_pl_bump, _bump_features,
    _gate_grad_pl_final, _bump_features,
)


def _torch_dtype(name: str):
    return torch.float64 if name == "float64" else torch.float32


def _bump_torch(G: torch.Tensor) -> torch.Tensor:
    a = torch.minimum(G, 1.0 - G)
    return 2.0 * a.min(dim=1).values


class SimplexTreeGPU:
    def __init__(self, feat, thr: torch.Tensor, logh: torch.Tensor, coef: torch.Tensor,
                 proj: Optional[torch.Tensor] = None, lin: Optional[torch.Tensor] = None,
                 asym: bool = False, center_bump: bool = False):
        self.feat = feat if isinstance(feat, torch.Tensor) else torch.as_tensor(feat, dtype=torch.long, device=thr.device)
        self.thr = thr
        self.logh = logh
        self.coef = coef
        self.proj = proj
        self.lin = lin
        self.asym = asym
        self.center_bump = center_bump
        self._L = 1 << int(self.feat.shape[0])

    @property
    def depth(self) -> int:
        return int(self.feat.shape[0])

    def project(self, X: torch.Tensor) -> torch.Tensor:
        if self.proj is None:
            return X[:, self.feat]
        return X @ self.proj.T

    def gates(self, X: torch.Tensor, need_aux: bool = False):
        Z = self.project(X)
        if self.asym:
            w = torch.exp(self.logh)
            u = (Z - self.thr[None, :]) / w[None, :]
            G = torch.clamp(u, 0.0, 1.0)
            if need_aux:
                active = (u > 0.0) & (u < 1.0)
                return G, Z, w, active
            return G
        h = torch.exp(self.logh)
        u = (Z - self.thr[None, :]) / (2.0 * h[None, :]) + 0.5
        G = torch.clamp(u, 0.0, 1.0)
        if need_aux:
            active = (u > 0.0) & (u < 1.0)
            return G, Z, h, active
        return G

    def simplex(self, G: torch.Tensor):
        n, D = G.shape
        s, idx = torch.sort(G, dim=1, descending=True, stable=True)
        masks = torch.zeros((n, D + 1), dtype=torch.long, device=G.device)
        for k in range(D):
            masks[:, k + 1] = masks[:, k] | (torch.ones(n, dtype=torch.long, device=G.device) << idx[:, k])
        t = torch.empty((n, D + 2), dtype=G.dtype, device=G.device)
        t[:, 0] = 1.0
        t[:, 1:D + 1] = s
        t[:, D + 1] = 0.0
        lam = t[:, :-1] - t[:, 1:]
        return masks, lam, idx, s

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        G = self.gates(X)
        masks, lam, _, _ = self.simplex(G)
        L = self._L
        out = torch.sum(lam * self.coef[:L][masks], dim=1)
        if self.center_bump and self.coef.shape[0] > L:
            a = torch.minimum(G, 1.0 - G)
            chi = 2.0 * a.min(dim=1).values
            out = out + self.coef[L] * chi
        if self.lin is not None:
            out = out + X @ self.lin
        return out


class TreeBagGPU:
    def __init__(self, trees):
        self.trees = list(trees)

    def predict(self, X: torch.Tensor) -> torch.Tensor:
        return torch.stack([t.predict(X) for t in self.trees], dim=0).mean(dim=0)


def _solve_leaf_pl_gpu(masks: torch.Tensor, lam: torch.Tensor, g: torch.Tensor, h: torch.Tensor, L: int, lam_reg: float):
    n, K = masks.shape
    device = g.device
    M_flat = torch.zeros(L * L, dtype=g.dtype, device=device)
    for a in range(K):
        ma = masks[:, a:a + 1]
        key = (ma * L + masks).reshape(-1)
        w = ((h * lam[:, a])[:, None] * lam).reshape(-1)
        M_flat = M_flat + torch.bincount(key, weights=w, minlength=L * L)
    diag_idx = torch.arange(L, device=device) * (L + 1)
    M_flat = M_flat + lam_reg * torch.zeros(L * L, dtype=g.dtype, device=device).scatter_(0, diag_idx, torch.ones(L, dtype=g.dtype, device=device))
    M = M_flat.reshape(L, L)
    rhs = -torch.bincount(masks.reshape(-1), weights=(lam * g[:, None]).reshape(-1), minlength=L)
    Lc, info = torch.linalg.cholesky_ex(M)
    if int(info.item()) == 0 and lam_reg > 0.0:
        w = torch.cholesky_solve(rhs[:, None], Lc).squeeze(1)
    else:
        try:
            w = torch.linalg.lstsq(M, rhs[:, None]).solution.squeeze(1)
        except Exception:
            w = (torch.linalg.pinv(M) @ rhs)
    return w


def _solve_leaf_pl_aug_gpu(masks, lam, X, g, h, L, lam_reg, lam_aff):
    n, K = masks.shape
    d = X.shape[1]
    device = g.device
    dt = g.dtype
    M_flat = torch.zeros(L * L, dtype=dt, device=device)
    for a in range(K):
        key = (masks[:, a:a + 1] * L + masks).reshape(-1)
        w = ((h * lam[:, a])[:, None] * lam).reshape(-1)
        M_flat = M_flat + torch.bincount(key, weights=w, minlength=L * L)
    diag_idx = torch.arange(L, device=device) * (L + 1)
    M_flat = M_flat + lam_reg * torch.zeros(L * L, dtype=dt, device=device).scatter_(0, diag_idx, torch.ones(L, dtype=dt, device=device))
    M_ww = M_flat.reshape(L, L)
    M_wa = torch.empty((L, d), dtype=dt, device=device)
    for j in range(d):
        M_wa[:, j] = torch.bincount(masks.reshape(-1), weights=(h[:, None] * lam * X[:, j:j + 1]).reshape(-1), minlength=L)
    M_aa = X.T @ (h[:, None] * X)
    M_aa = M_aa + lam_aff * torch.eye(d, dtype=dt, device=device)
    M = torch.zeros((L + d, L + d), dtype=dt, device=device)
    M[:L, :L] = M_ww
    M[:L, L:] = M_wa
    M[L:, :L] = M_wa.T
    M[L:, L:] = M_aa
    rhs_w = -torch.bincount(masks.reshape(-1), weights=(lam * g[:, None]).reshape(-1), minlength=L)
    rhs = torch.cat([rhs_w, -(X.T @ g)])
    Lc, info = torch.linalg.cholesky_ex(M)
    if int(info.item()) == 0:
        sol = torch.cholesky_solve(rhs[:, None], Lc).squeeze(1)
    else:
        sol = torch.linalg.solve(M, rhs[:, None]).squeeze(1)
    return sol[:L], sol[L:]


def _solve_leaf_pl_bump_gpu(masks, lam, G, g, h, L, lam_reg):
    n, K = masks.shape
    device = g.device
    dt = g.dtype
    a_ = torch.minimum(G, 1.0 - G)
    chi = 2.0 * a_.min(dim=1).values
    M_flat = torch.zeros(L * L, dtype=dt, device=device)
    for a in range(K):
        key = (masks[:, a:a + 1] * L + masks).reshape(-1)
        w = ((h * lam[:, a])[:, None] * lam).reshape(-1)
        M_flat = M_flat + torch.bincount(key, weights=w, minlength=L * L)
    diag_idx = torch.arange(L, device=device) * (L + 1)
    M_flat = M_flat + lam_reg * torch.zeros(L * L, dtype=dt, device=device).scatter_(0, diag_idx, torch.ones(L, dtype=dt, device=device))
    M = M_flat.reshape(L, L)
    v = torch.zeros(L, dtype=dt, device=device)
    for a in range(K):
        v = v + torch.bincount(masks[:, a], weights=h * lam[:, a] * chi, minlength=L)
    mm = torch.dot(h, chi * chi) + lam_reg
    rhs_w = -torch.bincount(masks.reshape(-1), weights=(lam * g[:, None]).reshape(-1), minlength=L)
    rhs_chi = -torch.dot(g, chi)
    M2 = torch.zeros((L + 1, L + 1), dtype=dt, device=device)
    M2[:L, :L] = M
    M2[:L, L] = v
    M2[L, :L] = v
    M2[L, L] = mm
    rhs = torch.cat([rhs_w, rhs_chi[None]])
    Lc, info = torch.linalg.cholesky_ex(M2)
    if int(info.item()) == 0:
        sol = torch.cholesky_solve(rhs[:, None], Lc).squeeze(1)
    else:
        sol = torch.linalg.solve(M2, rhs[:, None]).squeeze(1)
    return sol


def _gate_grad_pl_gpu(X, G, hh, active, idx, w_take, q, proj=None, asym=False, bump_c=0.0):
    n, D = G.shape
    if not asym:
        dS = w_take[:, 1:D + 1] - w_take[:, :D]
    else:
        dS = w_take[:, 1:D + 1] - w_take[:, :D]
    q_dS = q[:, None] * dS
    act_sorted = torch.gather(active, 1, idx)
    contrib = torch.where(act_sorted, q_dS, torch.zeros_like(q_dS))
    C = torch.zeros((n, D), dtype=G.dtype, device=G.device)
    C.scatter_(1, idx, contrib)
    if bump_c != 0.0:
        a_ = torch.minimum(G, 1.0 - G)
        m = torch.argmin(a_, dim=1)
        rows = torch.arange(n, device=G.device)
        chi = 2.0 * a_[rows, m]
        sgn = torch.where(G[rows, m] < 0.5, torch.full_like(chi, 2.0), torch.full_like(chi, -2.0))
        add = torch.where(active[rows, m], q * bump_c * sgn, torch.zeros_like(q))
        C[rows, m] = C[rows, m] + add
    if not asym:
        grad_t = (-0.5 / hh) * C.sum(dim=0)
        grad_lh = -(C * (G - 0.5)).sum(dim=0)
        grad_p = None
        if proj is not None:
            grad_p = (C / (2.0 * hh)[None, :]).T @ X
    else:
        grad_t = (-1.0 / hh) * C.sum(dim=0)
        grad_lh = -(C * G).sum(dim=0)
        grad_p = None
        if proj is not None:
            grad_p = (C / hh[None, :]).T @ X
    return grad_t, grad_lh, grad_p


def optimize_tree_pl_gpu(X, g, h, feat, thr0, logh0, lam, h_min, h_max,
                         n_outer=2, n_inner=4, lr_gate=0.05,
                         proj0=None, oblique_lr=0.0, oblique_decay=0.0,
                         affine=False, affine_lam=None, asym=False, bump=False):
    D = len(feat)
    L = 1 << D
    device = X.device
    dt = X.dtype
    feat_t = torch.as_tensor(feat, dtype=torch.long, device=device)
    thr = torch.as_tensor(thr0, dtype=dt, device=device).clone()
    logh = torch.as_tensor(logh0, dtype=dt, device=device).clone()
    if asym:
        logh = torch.clamp(logh, math.log(2.0 * h_min), math.log(2.0 * h_max))
    else:
        logh = torch.clamp(logh, math.log(h_min), math.log(h_max))
    proj_cur = None if proj0 is None else torch.as_tensor(proj0, dtype=dt, device=device).clone()
    proj_ref = None if proj0 is None else torch.as_tensor(proj0, dtype=dt, device=device).clone()
    use_oblique = proj_cur is not None and oblique_lr > 0.0
    use_affine = bool(affine)
    lam_aff = lam if affine_lam is None else float(affine_lam)

    def solve(masks_, lam_w_, G_, X_):
        if bump:
            return _solve_leaf_pl_bump_gpu(masks_, lam_w_, G_, g, h, L, lam), None
        if use_affine:
            return _solve_leaf_pl_aug_gpu(masks_, lam_w_, X_, g, h, L, lam, lam_aff)
        return _solve_leaf_pl_gpu(masks_, lam_w_, g, h, L, lam), None

    def T_of(w_, lam_w_, masks_, G_, X_, a_):
        wl = w_[:L]
        T_ = torch.sum(lam_w_ * wl[masks_], dim=1)
        if bump:
            chi_ = _bump_torch(G_)
            T_ = T_ + w_[L] * chi_
        if a_ is not None:
            T_ = T_ + X_ @ a_
        return T_

    def obj_of(T_, w_, a_):
        val = torch.dot(g, T_) + 0.5 * torch.dot(h, T_ * T_) + 0.5 * lam * torch.dot(w_, w_)
        if a_ is not None:
            val = val + 0.5 * lam_aff * torch.dot(a_, a_)
        return float(val.item())

    tree = SimplexTreeGPU(feat_t, thr, logh, torch.zeros(L, dtype=dt, device=device), proj_cur, None, asym, bump)
    G, Z, hh, active = tree.gates(X, need_aux=True)
    masks, lam_w, idx, s = tree.simplex(G)
    if asym:
        w_cur = torch.exp(logh)
        if proj_cur is None:
            lo = Z.min(dim=0).values - torch.clamp(w_cur, min=2.0 * h_max) * 0.5
            hi = Z.max(dim=0).values + torch.clamp(w_cur, min=2.0 * h_max) * 0.5
        else:
            lo = Z.min(dim=0).values - 0.5 - 2.0 * h_max
            hi = Z.max(dim=0).values + 0.5 + 2.0 * h_max
    elif proj_cur is None:
        lo = Z.min(dim=0).values; hi = Z.max(dim=0).values
        span = hi - lo
        lo = lo - 0.05 * span - 1e-9
        hi = hi + 0.05 * span + 1e-9
    else:
        lo = Z.min(dim=0).values - 0.5
        hi = Z.max(dim=0).values + 0.5

    w, a_lin = solve(masks, lam_w, G, X)
    T = T_of(w, lam_w, masks, G, X, a_lin)
    best_obj = obj_of(T, w, a_lin)
    best = (thr.clone(), logh.clone(), w.clone(),
            None if proj_cur is None else proj_cur.clone(),
            None if a_lin is None else a_lin.clone(), best_obj)

    mt = torch.zeros(D, dtype=dt, device=device); vt = torch.zeros_like(mt)
    ml = torch.zeros_like(mt); vl = torch.zeros_like(mt)
    mp = torch.zeros_like(proj_cur) if use_oblique else None
    vp = torch.zeros_like(proj_cur) if use_oblique else None
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    if asym:
        log_hmin, log_hmax = math.log(2.0 * h_min), math.log(2.0 * h_max)
    else:
        log_hmin, log_hmax = math.log(h_min), math.log(h_max)

    for outer in range(n_outer):
        for _ in range(n_inner):
            tree = SimplexTreeGPU(feat_t, thr, logh, w, proj_cur, a_lin, asym, bump)
            G, Z, hh, active = tree.gates(X, need_aux=True)
            masks, lam_w, idx, s = tree.simplex(G)
            w_leaf = w[:L]
            w_take = w_leaf[masks]
            T = torch.sum(lam_w * w_take, dim=1)
            if bump:
                chi_ = _bump_torch(G)
                T = T + w[L] * chi_
            if a_lin is not None:
                T = T + X @ a_lin
            q = g + h * T
            gt, glh, gp = _gate_grad_pl_gpu(
                X, G, hh, active, idx, w_take, q,
                proj=proj_cur if use_oblique else None, asym=asym,
                bump_c=(float(w[L].item()) if bump else 0.0),
            )
            step += 1
            b1c = 1.0 - beta1 ** step
            b2c = 1.0 - beta2 ** step
            mt = beta1 * mt + (1.0 - beta1) * gt
            vt = beta2 * vt + (1.0 - beta2) * gt * gt
            ml = beta1 * ml + (1.0 - beta1) * glh
            vl = beta2 * vl + (1.0 - beta2) * glh * glh
            thr = torch.clamp(thr - lr_gate * (mt / b1c) / (torch.sqrt(vt / b2c) + eps), min=lo, max=hi)
            logh = torch.clamp(logh - lr_gate * (ml / b1c) / (torch.sqrt(vl / b2c) + eps), min=log_hmin, max=log_hmax)
            if use_oblique:
                mp = beta1 * mp + (1.0 - beta1) * gp
                vp = beta2 * vp + (1.0 - beta2) * gp * gp
                pnew = proj_cur - oblique_lr * (mp / b1c) / (torch.sqrt(vp / b2c) + eps)
                if oblique_decay > 0.0:
                    pnew = (1.0 - oblique_decay) * pnew + oblique_decay * proj_ref
                proj_cur = pnew / (torch.linalg.norm(pnew, dim=1, keepdim=True) + 1e-12)
        tree = SimplexTreeGPU(feat_t, thr, logh, w, proj_cur, a_lin, asym, bump)
        G, Z, hh, active = tree.gates(X, need_aux=True)
        masks, lam_w, idx, s = tree.simplex(G)
        w, a_lin = solve(masks, lam_w, G, X)
        T = T_of(w, lam_w, masks, G, X, a_lin)
        obj = obj_of(T, w, a_lin)
        if obj < best_obj:
            best_obj = obj
            best = (thr.clone(), logh.clone(), w.clone(),
                    None if proj_cur is None else proj_cur.clone(),
                    None if a_lin is None else a_lin.clone(), obj)
    thr, logh, w, proj_best, a_best, obj = best
    return SimplexTreeGPU(feat_t, thr, logh, w, proj_best, a_best, asym, bump), float(obj)


def _sigmoid_t(z):
    return torch.sigmoid(z)


def _softmax_t(F):
    Fc = F - F.max(dim=1, keepdim=True).values
    E = torch.exp(Fc)
    return E / E.sum(dim=1, keepdim=True)


class PelmeniPLCoreGPU:
    'GPU implementation of PelmeniPLCore with an identical public interface.'

    def __init__(
        self,
        loss="regression",
        n_estimators=500,
        learning_rate=0.1,
        max_depth=6,
        lam=1.0,
        h_init=0.03,
        h_min=1e-3,
        h_max=1.0,
        n_outer=2,
        n_inner=4,
        lr_gate=0.05,
        max_bins=32,
        subsample=None,
        colsample_bytree=None,
        n_candidates=1,
        oblique_lr=0.0,
        oblique_decay=0.0,
        oblique_init="axis",
        oblique_sigma=0.3,
        h_init_mode="fixed",
        h_init_quantile=0.25,
        affine=False,
        affine_lam=None,
        asym=False,
        center_bump=False,
        tree_aggregate="best",
        linear_base=False,
        linear_lam=1.0,
        label_smoothing=0.0,
        calibrate=False,
        val_smoothing=0.0,
        huber_delta=0.0,
        tukey_delta=0.0,
        trim_delta=0.0,
        z2_threshold=0.0,
        z2_max_frac=0.25,
        line_search=False,
        early_stopping_rounds=None,
        random_state=0,
        verbose=False,
        device="cuda",
        dtype="float64",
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
        self.affine = bool(affine)
        self.affine_lam = None if affine_lam is None else float(affine_lam)
        self.asym = bool(asym)
        self.center_bump = bool(center_bump)
        self.tree_aggregate = str(tree_aggregate)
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
        self.line_search = bool(line_search)
        self.early_stopping_rounds = early_stopping_rounds
        self.random_state = int(random_state)
        self.verbose = bool(verbose)
        self.device = device if (str(device).startswith("cuda") and torch.cuda.is_available()) else "cpu"
        self.dtype_name = dtype
        self.tdtype = _torch_dtype(dtype)
        if self.line_search:
            raise NotImplementedError("line_search is CPU-only in this backend")


    def _standardize_fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return (X - self.mean_) / self.scale_

    def _standardize(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def _fit_linear_base(self, Xs, y):
        self.lin0_ = None
        if not self.linear_base:
            return
        n, d = Xs.shape
        alpha = self.linear_lam
        if self.loss == "regression":
            G = Xs.T @ Xs
            G.flat[:: d + 1] += alpha
            self.lin0_ = np.linalg.solve(G, Xs.T @ (y - y.mean()))
        elif self.loss == "logistic":
            yy = y.astype(np.float64)
            Xd = np.hstack([np.ones((n, 1)), Xs])
            w = np.zeros(d + 1)
            pen = np.ones(d + 1); pen[0] = 0.0
            for _ in range(25):
                p = sigmoid(Xd @ w)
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
            self.F0_ = float(w[0]); self.lin0_ = w[1:].copy()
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
                E = np.exp(Zc); S = E.sum(axis=1, keepdims=True); P = E / S
                loss = float(np.sum(np.log(S[:, 0]) - Zc[np.arange(n), yint]) + 0.5 * alpha * np.sum(W * W))
                Gg = P - Y
                return loss, np.concatenate([(Gg.T @ Xs + alpha * W).ravel(), Gg.sum(axis=0)])
            res = minimize(fun_grad, np.zeros(K * d + K), jac=True, method="L-BFGS-B", options={"maxiter": 200})
            self.F0_ = res.x[K * d:].copy()
            self.lin0_ = res.x[:K * d].reshape(K, d).copy()

    def _initial_scores(self, X_t):
        n = X_t.shape[0]
        dev, dt = self.device, self.tdtype
        if self.loss == "multiclass":
            F = torch.as_tensor(self.F0_, dtype=dt, device=dev).repeat(n, 1)
            if getattr(self, "lin0_", None) is not None:
                F = F + X_t @ torch.as_tensor(self.lin0_, dtype=dt, device=dev).T
            return F
        F = torch.full((n,), float(self.F0_), dtype=dt, device=dev)
        if getattr(self, "lin0_", None) is not None:
            F = F + X_t @ torch.as_tensor(self.lin0_, dtype=dt, device=dev)
        return F

    def _sample_feats(self, d, cand, rng):
        cs = self.colsample_bytree
        all_feats = list(range(d))
        if cand == 0 and cs is None:
            return all_feats
        frac = cs if cs is not None else 0.75
        k = max(1, int(round(frac * d)))
        if k >= d:
            return all_feats
        return sorted(int(v) for v in rng.choice(d, size=k, replace=False))

    def _fit_one_candidate(self, X_t, g, h, bins_t, rng, cand):
        n, d = X_t.shape
        D = self.max_depth
        dev, dt = self.device, self.tdtype
        if self.subsample is not None and self.subsample < 1.0:
            m = max(2 * D, int(round(self.subsample * n)))
            idx_np = rng.choice(n, size=min(m, n), replace=False)
            idx = torch.as_tensor(idx_np, dtype=torch.long, device=dev)
            Xfit, gfit, hfit, bins_fit = X_t[idx], g[idx], h[idx], bins_t[idx]
        else:
            Xfit, gfit, hfit, bins_fit = X_t, g, h, bins_t
        use_oblique = self.oblique_lr > 0.0 or self.oblique_decay > 0.0
        feats = self._sample_feats(d, cand, rng)



        feat, thr_cpu, _ = init_hard_oblivious(
            gfit.detach().cpu().numpy(), hfit.detach().cpu().numpy(),
            bins_fit.detach().cpu().numpy(), self.nb_, self.thrs_, feats, D, self.lam
        )
        thr = thr_cpu.tolist()
        proj0 = None
        if use_oblique:
            proj_np = np.zeros((D, d), dtype=np.float64)
            proj_np[np.arange(D), feat] = 1.0
            if self.oblique_init == "tilted":
                proj_np = proj_np + self.oblique_sigma * rng.normal(size=(D, d))
            elif self.oblique_init == "random" and cand > 0:
                proj_np = rng.normal(size=(D, d))
            proj_np = proj_np / (np.linalg.norm(proj_np, axis=1, keepdims=True) + 1e-12)
            proj0 = proj_np
        if self.h_init_mode == "quantile":
            Xfit_np = Xfit.detach().cpu().numpy()
            thr_arr = np.asarray(thr, dtype=np.float64)
            if proj0 is not None:
                Z = Xfit_np @ proj0.T
            else:
                Z = Xfit_np[:, np.asarray(feat)]
            q = np.quantile(np.abs(Z - thr_arr[None, :]), self.h_init_quantile, axis=0)
            h0 = np.clip(np.maximum(self.h_init, q), self.h_min, self.h_max)
            logh0 = np.log(h0)
        else:
            h0 = min(max(self.h_init, self.h_min), self.h_max)
            logh0 = np.full(D, math.log(h0), dtype=np.float64)
        if self.asym:
            h0v = np.exp(logh0)
            thr = np.asarray(thr, dtype=np.float64) - h0v
            logh0 = np.log(2.0 * h0v)
        tree, obj = optimize_tree_pl_gpu(
            Xfit, gfit, hfit, feat, thr, logh0, self.lam,
            self.h_min, self.h_max, self.n_outer, self.n_inner, self.lr_gate,
            proj0=proj0, oblique_lr=self.oblique_lr, oblique_decay=self.oblique_decay,
            affine=self.affine, affine_lam=self.affine_lam,
            asym=self.asym, bump=self.center_bump,
        )
        return tree, obj

    def _build_tree(self, X_t, g, h, bins_t, rng):
        nc = max(1, self.n_candidates)
        if self.tree_aggregate == "avg" and nc > 1:
            trees = [self._fit_one_candidate(X_t, g, h, bins_t, rng, c)[0] for c in range(nc)]
            return TreeBagGPU(trees)
        best_tree, best_obj = None, np.inf
        for c in range(nc):
            tree, obj = self._fit_one_candidate(X_t, g, h, bins_t, rng, c)
            if obj < best_obj:
                best_obj, best_tree = obj, tree
        return best_tree


    def fit(self, X, y, eval_set=None):
        t_start = time.time()
        Xs = self._standardize_fit(X)
        y_np = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        self.n_features_in_ = d
        self.thrs_, bins_np, self.nb_ = make_quantile_bins(Xs, self.max_bins)
        self.rng_ = np.random.default_rng(self.random_state)
        self.trees_ = []
        self.history_ = {"train": [], "val": []}
        self.early_stopped_ = False
        self.best_iteration_ = 0
        self.best_score_ = np.inf
        self.temperature_ = 1.0
        self._best_scores = None
        self.lin0_ = None

        if self.loss == "regression":
            self.F0_ = float(y_np.mean())
        elif self.loss == "logistic":
            y_np = y_np.astype(np.float64)
            self.F0_ = logit(y_np.mean())
        elif self.loss == "multiclass":
            y_np = y_np.astype(np.int64)
            self.K_ = int(y_np.max()) + 1
            cnt = np.bincount(y_np, minlength=self.K_).astype(np.float64)
            pri = np.clip(cnt / n, 1e-12, 1.0)
            self.F0_ = np.log(pri)
        else:
            raise ValueError(f"unknown loss: {self.loss}")
        y_true_np = y_np.copy()
        if self.loss == "logistic" and self.label_smoothing > 0.0:
            eps = self.label_smoothing
            y_np = y_np * (1.0 - eps) + 0.5 * eps
        self._fit_linear_base(Xs, y_np)

        dev, dt = self.device, self.tdtype
        X_t = torch.as_tensor(Xs, dtype=dt, device=dev)
        bins_t = torch.as_tensor(bins_np, dtype=torch.long, device=dev)
        y_fit_t = torch.as_tensor(y_np, dtype=dt, device=dev)
        y_true_t = torch.as_tensor(y_true_np, dtype=dt if self.loss != "multiclass" else torch.long, device=dev)
        F = self._initial_scores(X_t)

        if eval_set is not None:
            Xev, yev = eval_set
            Xev_s = self._standardize(Xev)
            yev_np = np.asarray(yev, dtype=np.float64)
            if self.loss == "multiclass":
                yev_np = yev_np.astype(np.int64)
            Xev_t = torch.as_tensor(Xev_s, dtype=dt, device=dev)
            yev_t = torch.as_tensor(yev_np, dtype=dt if self.loss != "multiclass" else torch.long, device=dev)
            yev_soft_t = None
            if self.val_smoothing > 0.0:
                if self.loss == "logistic":
                    yev_soft_t = torch.as_tensor(yev_np * (1.0 - self.val_smoothing) + 0.5 * self.val_smoothing, dtype=dt, device=dev)
                elif self.loss == "multiclass":
                    yev_soft_t = (1.0 - self.val_smoothing) * torch.eye(self.K_, dtype=dt, device=dev)[yev_t.long()] + self.val_smoothing / self.K_
            Fev = self._initial_scores(Xev_t)
        else:
            Xev_t = yev_t = Fev = None
            yev_soft_t = None

        def metric(F_, yt, soft=None):
            if self.loss == "regression":
                return float(torch.mean((F_ - yt) ** 2).item())
            if self.loss == "logistic":
                if soft is not None:
                    return float(torch.mean(torch.logaddexp(torch.zeros_like(F_), F_) - soft * F_).item())
                return float(torch.mean(torch.logaddexp(torch.zeros_like(F_), F_) - yt * F_).item())
            if soft is not None:
                P = _softmax_t(F_)
                return float(-torch.mean(torch.sum(soft * torch.log(torch.clamp(P, min=1e-15)), dim=1)).item())
            Fc = F_ - F_.max(dim=1, keepdim=True).values
            logsum = torch.log(torch.exp(Fc).sum(dim=1))
            idx = yt.long()
            ce = logsum - Fc[torch.arange(F_.shape[0], device=dev), idx]
            return float(ce.mean().item())

        self.history_["train"].append(metric(F, y_true_t))
        if eval_set is not None:
            self.history_["val"].append(metric(Fev, yev_t, yev_soft_t))
            self.best_score_ = self.history_["val"][0]
            self._best_scores = Fev.detach().clone()
        no_improve = 0

        for m in range(self.n_estimators):
            t0 = time.time()
            if self.loss in ("regression", "logistic"):
                if self.loss == "regression":
                    r = F - y_fit_t
                    if self.z2_threshold > 0.0:
                        med = torch.median(r)
                        mad = torch.median(torch.abs(r - med))
                        scale = 1.4826 * mad
                        if float(scale.item()) <= 1e-12:
                            scale = torch.std(r)
                        if float(scale.item()) <= 1e-12:
                            keep = torch.ones_like(r, dtype=torch.bool)
                        else:
                            z2 = ((r - med) / scale) ** 2
                            keep = z2 <= self.z2_threshold
                            frac_out = 1.0 - float(keep.float().mean().item())
                            if frac_out > self.z2_max_frac:
                                keep = torch.ones_like(r, dtype=torch.bool)
                                frac_out = 0.0
                            self.last_outlier_fraction_ = frac_out
                        g = torch.where(keep, r, torch.zeros_like(r))
                        h = keep.to(r.dtype)
                    elif self.tukey_delta > 0.0:
                        dlt = self.tukey_delta
                        ar = torch.abs(r)
                        wgt = torch.where(ar < dlt, (1.0 - (r / dlt) ** 2) ** 2, torch.zeros_like(r))
                        g = r * wgt; h = wgt
                    elif self.trim_delta > 0.0:
                        dlt = self.trim_delta
                        keep = torch.abs(r) <= dlt
                        g = torch.where(keep, r, torch.zeros_like(r)); h = keep.to(r.dtype)
                    elif self.huber_delta > 0.0:
                        dlt = self.huber_delta
                        g = torch.clamp(r, -dlt, dlt)
                        ar = torch.abs(r)
                        h = torch.where(ar <= dlt, torch.ones_like(r), dlt / torch.clamp(ar, min=1e-12))
                    else:
                        g = r
                        h = torch.ones_like(F)
                else:
                    p = torch.sigmoid(F)
                    g = p - y_fit_t
                    h = torch.clamp(p * (1.0 - p), min=1e-12)
                tree = self._build_tree(X_t, g, h, bins_t, self.rng_)
                self.trees_.append(tree)
                with torch.no_grad():
                    F = F + self.learning_rate * tree.predict(X_t)
                    if eval_set is not None:
                        Fev = Fev + self.learning_rate * tree.predict(Xev_t)
            else:
                P = _softmax_t(F)
                Y = torch.eye(self.K_, dtype=dt, device=dev)[y_fit_t.long()]
                if self.label_smoothing > 0.0:
                    eps = self.label_smoothing
                    Y = Y * (1.0 - eps) + eps / self.K_
                trees_k = []
                for k in range(self.K_):
                    g = P[:, k] - Y[:, k]
                    h = torch.clamp(P[:, k] * (1.0 - P[:, k]), min=1e-12)
                    trees_k.append(self._build_tree(X_t, g, h, bins_t, self.rng_))
                with torch.no_grad():
                    for k, tree in enumerate(trees_k):
                        F[:, k] = F[:, k] + self.learning_rate * tree.predict(X_t)
                        if eval_set is not None:
                            Fev[:, k] = Fev[:, k] + self.learning_rate * tree.predict(Xev_t)
                self.trees_.append(trees_k)

            with torch.no_grad():
                self.history_["train"].append(metric(F, y_true_t))
                if eval_set is not None:
                    val = metric(Fev, yev_t, yev_soft_t)
                    self.history_["val"].append(val)
                    if val < self.best_score_ - 1e-12:
                        self.best_score_ = val
                        self.best_iteration_ = m + 1
                        no_improve = 0
                        self._best_scores = Fev.detach().clone()
                    else:
                        no_improve += 1
                else:
                    self.best_iteration_ = m + 1

            if self.verbose and (m == 0 or (m + 1) % 25 == 0 or m + 1 == self.n_estimators):
                val = self.history_["val"][-1] if eval_set is not None else None
                print(f"[Pelmeni-PL-GPU] iter {m + 1:4d} train={self.history_['train'][-1]:.6f}"
                      + (f" val={val:.6f}" if val is not None else "")
                      + f" ({time.time() - t0:.3f}s)")
            if (self.early_stopping_rounds is not None and eval_set is not None
                    and no_improve >= self.early_stopping_rounds):
                self.early_stopped_ = True
                break

        self.n_trees_ = len(self.trees_)
        if eval_set is not None and self.best_iteration_ == 0:
            self.best_iteration_ = int(np.argmin(self.history_["val"]))
        if self.calibrate and eval_set is not None and self.loss in ("logistic", "multiclass"):
            import math
            from scipy.optimize import minimize_scalar
            scores_np = self._best_scores.detach().cpu().numpy().astype(np.float64)
            if self.loss == "logistic":
                yt = np.asarray(yev_np, dtype=np.float64)
                def nll(logT):
                    z = scores_np / math.exp(logT)
                    return float(np.mean(np.logaddexp(0.0, z) - yt * z))
            else:
                yt = np.asarray(yev_np).astype(np.int64)
                def nll(logT):
                    Z = scores_np / math.exp(logT)
                    Zc = Z - Z.max(axis=1, keepdims=True)
                    logsum = np.log(np.exp(Zc).sum(axis=1))
                    return float(np.mean(logsum - Zc[np.arange(len(yt)), yt]))
            res = minimize_scalar(nll, bounds=(0.0, math.log(10.0)), method="bounded")
            if res.success and np.isfinite(res.fun):
                self.temperature_ = float(np.exp(res.x))
        self.fit_time_ = time.time() - t_start
        return self


    def _raw_predict(self, X, n_trees=None):
        Xs = self._standardize(X)
        dev, dt = self.device, self.tdtype
        X_t = torch.as_tensor(Xs, dtype=dt, device=dev)
        with torch.no_grad():
            if n_trees is None:
                if self.early_stopping_rounds is not None and self.history_["val"]:
                    n_trees = self.best_iteration_
                else:
                    n_trees = self.n_trees_
            if self.loss == "multiclass":
                F = self._initial_scores(X_t)
                for trees_k in self.trees_[:n_trees]:
                    for k, tr in enumerate(trees_k):
                        F[:, k] = F[:, k] + self.learning_rate * tr.predict(X_t)
                return _softmax_t(F / self.temperature_).detach().cpu().numpy()
            F = self._initial_scores(X_t)
            for tr in self.trees_[:n_trees]:
                F = F + self.learning_rate * tr.predict(X_t)
            if self.loss == "logistic":
                F = torch.sigmoid(F / self.temperature_)
            return F.detach().cpu().numpy()

    def staged_raw_predict(self, X, step=1, include_init=True):
        Xs = self._standardize(X)
        dev, dt = self.device, self.tdtype
        X_t = torch.as_tensor(Xs, dtype=dt, device=dev)
        with torch.no_grad():
            if self.loss == "multiclass":
                F = self._initial_scores(X_t)
                if include_init:
                    yield 0, F.detach().cpu().numpy()
                for m, trees_k in enumerate(self.trees_, start=1):
                    for k, tr in enumerate(trees_k):
                        F[:, k] = F[:, k] + self.learning_rate * tr.predict(X_t)
                    if m % step == 0 or m == len(self.trees_):
                        yield m, F.detach().cpu().numpy()
            else:
                F = self._initial_scores(X_t)
                if include_init:
                    yield 0, F.detach().cpu().numpy()
                for m, tr in enumerate(self.trees_, start=1):
                    F = F + self.learning_rate * tr.predict(X_t)
                    if m % step == 0 or m == len(self.trees_):
                        yield m, F.detach().cpu().numpy()

'Strictly continuous piecewise-linear oblivious trees.'

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .model import (
    make_quantile_bins,
    init_hard_oblivious,
    sigmoid,
    logit,
    _log_loss_from_scores,
    _softmax,
    _softmax_logloss,
)


@dataclass
class SimplexTree:
    feat: np.ndarray
    thr: np.ndarray
    logh: np.ndarray
    coef: np.ndarray
    proj: Optional[np.ndarray] = None
    lin: Optional[np.ndarray] = None
    asym: bool = False

    @property
    def depth(self) -> int:
        return int(self.feat.shape[0])

    def project(self, Xs: np.ndarray) -> np.ndarray:
        if self.proj is None:
            return Xs[:, self.feat]
        return Xs @ self.proj.T

    def gates(self, Xs: np.ndarray, need_aux: bool = False):
        Z = self.project(Xs)
        if self.asym:
            w = np.exp(self.logh)
            u = (Z - self.thr[None, :]) / w[None, :]
            G = np.clip(u, 0.0, 1.0)
            if need_aux:
                active = (u > 0.0) & (u < 1.0)
                return G, Z, w, active
            return G
        h = np.exp(self.logh)
        u = (Z - self.thr[None, :]) / (2.0 * h[None, :]) + 0.5
        G = np.clip(u, 0.0, 1.0)
        if need_aux:
            active = (u > 0.0) & (u < 1.0)
            return G, Z, h, active
        return G

    def simplex(self, G: np.ndarray):
        'Freudenthal-Kuhn simplex of each row of G.'
        n, D = G.shape
        idx = np.argsort(-G, axis=1, kind="stable")
        s = np.take_along_axis(G, idx, axis=1)
        masks = np.zeros((n, D + 1), dtype=np.int64)
        for k in range(D):
            masks[:, k + 1] = masks[:, k] | (np.int64(1) << idx[:, k].astype(np.int64))
        t = np.empty((n, D + 2), dtype=G.dtype)
        t[:, 0] = 1.0
        t[:, 1:D + 1] = s
        t[:, D + 1] = 0.0
        lam = t[:, :-1] - t[:, 1:]
        return masks, lam, idx, s

    def has_bump(self) -> bool:
        return self.coef.shape[0] > (1 << self.depth)

    def predict(self, Xs: np.ndarray) -> np.ndarray:
        G = self.gates(Xs)
        masks, lam, _, _ = self.simplex(G)
        L = 1 << self.depth
        out = np.sum(lam * self.coef[:L][masks], axis=1)
        if self.coef.shape[0] > L:
            a = np.minimum(G, 1.0 - G)
            chi = 2.0 * a.min(axis=1)
            out = out + self.coef[L] * chi
        if self.lin is not None:
            out = out + Xs @ self.lin
        return out

    def predict_multi(self, Xs: np.ndarray) -> np.ndarray:
        'Predict K class scores from one shared-gate tree (coef is (L,K)).'
        G = self.gates(Xs)
        masks, lam, _, _ = self.simplex(G)
        L = 1 << self.depth
        C = self.coef[:L]
        return np.einsum("nd,ndk->nk", lam, C[masks])






_LAPLACIANS = {}


def _hypercube_laplacian(D: int) -> np.ndarray:
    'Graph Laplacian of the D-dimensional hypercube.'
    if D in _LAPLACIANS:
        return _LAPLACIANS[D]
    L = 1 << D
    Lap = np.zeros((L, L), dtype=np.float64)
    for bit in range(D):
        step = 1 << bit
        for s in range(L):
            if not (s & step):
                t = s | step
                Lap[s, s] += 1.0
                Lap[t, t] += 1.0
                Lap[s, t] -= 1.0
                Lap[t, s] -= 1.0
    _LAPLACIANS[D] = Lap
    return Lap


def _solve_leaf_pl(masks: np.ndarray, lam: np.ndarray, g: np.ndarray, h: np.ndarray,
                   L: int, lam_reg: float, smooth_reg: float = 0.0) -> np.ndarray:
    n, K = masks.shape
    M = np.zeros((L, L), dtype=np.float64)
    flat = M.reshape(-1)
    for a in range(K):
        ma = masks[:, a]
        la = lam[:, a] * h
        for b in range(K):
            mb = masks[:, b]
            key = ma * L + mb
            flat += np.bincount(key, weights=la * lam[:, b], minlength=L * L)
    rhs = np.zeros(L, dtype=np.float64)
    for a in range(K):
        rhs += np.bincount(masks[:, a], weights=lam[:, a] * g, minlength=L)
    rhs = -rhs
    if smooth_reg > 0.0:
        D = L.bit_length() - 1
        M += (smooth_reg / max(D, 1)) * _hypercube_laplacian(D)
    if lam_reg > 0.0 or smooth_reg > 0.0:
        if lam_reg > 0.0:
            M.flat[:: L + 1] += lam_reg
        try:
            cf = cho_factor(M, lower=True, check_finite=False)
            return cho_solve(cf, rhs, check_finite=False)
        except Exception:
            w, *_ = np.linalg.lstsq(M, rhs, rcond=1e-10)
            return w


    mass = np.zeros(L, dtype=np.float64)
    for a in range(K):
        mass += np.bincount(masks[:, a], weights=h * lam[:, a] * lam[:, a], minlength=L)
    mmax = max(float(mass.max()), 1e-300)
    active = np.where(mass > 1e-13 * mmax)[0]
    w = np.zeros(L, dtype=np.float64)
    if len(active) == 0:
        return w
    Ms = M[np.ix_(active, active)]
    rs = rhs[active]



    ws, *_ = np.linalg.lstsq(Ms, rs, rcond=1e-8)
    w[active] = ws
    return w


def _bump_features(G: np.ndarray):
    'Center PL bump chi(g) = 2 min_j min(g_j, 1-g_j) and its derivative.'
    a = np.minimum(G, 1.0 - G)
    m = np.argmin(a, axis=1)
    rows = np.arange(G.shape[0])
    chi = 2.0 * a[rows, m]
    sgn = np.where(G[rows, m] < 0.5, 2.0, -2.0)
    return chi, m, sgn


def _solve_leaf_pl_bump(masks, lam, G, g, h, L, lam_reg, use_affine=False, Xs=None, lam_aff=None):
    'Solve leaf weights w (L), center bump c, and optional affine slope a.'
    n, K = masks.shape
    chi, _, _ = _bump_features(G)
    M_ww = np.zeros((L, L), dtype=np.float64)
    flat = M_ww.reshape(-1)
    for a_ in range(K):
        ma = masks[:, a_]
        la = lam[:, a_] * h
        for b_ in range(K):
            key = ma * L + masks[:, b_]
            flat += np.bincount(key, weights=la * lam[:, b_], minlength=L * L)
    if lam_reg > 0.0:
        M_ww.flat[:: L + 1] += lam_reg
    v = np.zeros(L, dtype=np.float64)
    for a_ in range(K):
        v += np.bincount(masks[:, a_], weights=h * lam[:, a_] * chi, minlength=L)
    mm = float(np.dot(h, chi * chi)) + lam_reg
    rhs_w = np.zeros(L, dtype=np.float64)
    for a_ in range(K):
        rhs_w += np.bincount(masks[:, a_], weights=lam[:, a_] * g, minlength=L)
    rhs_chi = -float(np.dot(g, chi))
    if use_affine:
        d = Xs.shape[1]
        M_wa = np.zeros((L, d), dtype=np.float64)
        for a_ in range(K):
            wa = h * lam[:, a_]
            for j in range(d):
                M_wa[:, j] += np.bincount(masks[:, a_], weights=wa * Xs[:, j], minlength=L)
        v_x = Xs.T @ (h * chi)
        M_aa = Xs.T @ (h[:, None] * Xs)
        M_aa.flat[:: d + 1] += lam_aff
        M = np.zeros((L + 1 + d, L + 1 + d), dtype=np.float64)
        M[:L, :L] = M_ww
        M[:L, L] = v
        M[L, :L] = v
        M[L, L] = mm
        M[:L, L + 1:] = M_wa
        M[L + 1:, :L] = M_wa.T
        M[L, L + 1:] = v_x
        M[L + 1:, L] = v_x
        M[L + 1:, L + 1:] = M_aa
        rhs = np.concatenate([-rhs_w, [rhs_chi], -(Xs.T @ g)])
        try:
            cf = cho_factor(M, lower=True, check_finite=False)
            sol = cho_solve(cf, rhs, check_finite=False)
        except Exception:
            sol = np.linalg.solve(M, rhs)
        return np.concatenate([sol[:L], sol[L:L + 1]]), sol[L + 1:]
    M = np.zeros((L + 1, L + 1), dtype=np.float64)
    M[:L, :L] = M_ww
    M[:L, L] = v
    M[L, :L] = v
    M[L, L] = mm
    rhs = np.concatenate([-rhs_w, [rhs_chi]])
    if lam_reg > 0.0:
        try:
            cf = cho_factor(M, lower=True, check_finite=False)
            sol = cho_solve(cf, rhs, check_finite=False)
            return sol, None
        except Exception:
            pass
    sol, *_ = np.linalg.lstsq(M, rhs, rcond=1e-10)
    return sol, None


def _solve_leaf_pl_aug(masks: np.ndarray, lam: np.ndarray, Xs: np.ndarray,
                       g: np.ndarray, h: np.ndarray, L: int,
                       lam_reg: float, lam_aff: float):
    'Solve the Newton sub-problem for leaf pieces plus a shared affine slope.'
    n, K = masks.shape
    d = Xs.shape[1]
    M_ww = np.zeros((L, L), dtype=np.float64)
    flat = M_ww.reshape(-1)
    for a in range(K):
        ma = masks[:, a]
        la = lam[:, a] * h
        for b in range(K):
            key = ma * L + masks[:, b]
            flat += np.bincount(key, weights=la * lam[:, b], minlength=L * L)
    if lam_reg > 0.0:
        M_ww.flat[:: L + 1] += lam_reg
    M_wa = np.zeros((L, d), dtype=np.float64)
    for a in range(K):
        wa = h * lam[:, a]
        for j in range(d):
            M_wa[:, j] += np.bincount(masks[:, a], weights=wa * Xs[:, j], minlength=L)
    M_aa = Xs.T @ (h[:, None] * Xs)
    if lam_aff > 0.0:
        M_aa.flat[:: d + 1] += lam_aff
    M = np.zeros((L + d, L + d), dtype=np.float64)
    M[:L, :L] = M_ww
    M[:L, L:] = M_wa
    M[L:, :L] = M_wa.T
    M[L:, L:] = M_aa
    rhs_w = np.zeros(L, dtype=np.float64)
    for a in range(K):
        rhs_w += np.bincount(masks[:, a], weights=lam[:, a] * g, minlength=L)
    rhs = np.concatenate([-rhs_w, -(Xs.T @ g)])
    if lam_reg > 0.0 and lam_aff > 0.0:
        try:
            cf = cho_factor(M, lower=True, check_finite=False)
            sol = cho_solve(cf, rhs, check_finite=False)
            return sol[:L], sol[L:]
        except Exception:
            pass

    mass = np.zeros(L, dtype=np.float64)
    for a in range(K):
        mass += np.bincount(masks[:, a], weights=h * lam[:, a] * lam[:, a], minlength=L)
    mmax = max(float(mass.max()), 1e-300)
    active_leaf = np.where(mass > 1e-13 * mmax)[0]
    var_x = np.sum(h[:, None] * Xs * Xs, axis=0)
    vmax = max(float(var_x.max()), 1e-300)
    active_feat = np.where(var_x > 1e-13 * vmax)[0]
    idx = np.concatenate([active_leaf, L + active_feat])
    sol = np.zeros(L + d, dtype=np.float64)
    if len(idx):
        Ms = M[np.ix_(idx, idx)]; rs = rhs[idx]
        sol[idx], *_ = np.linalg.lstsq(Ms, rs, rcond=1e-8)
    return sol[:L], sol[L:]


def _aug_quad_obj(masks, lam, Xs, T, g, h, w, a_lin, lam_reg, lam_aff):
    val = float(np.dot(g, T) + 0.5 * np.dot(h, T * T) + 0.5 * lam_reg * np.dot(w, w))
    if a_lin is not None:
        val += 0.5 * lam_aff * np.dot(a_lin, a_lin)
    return val


def _forward_pl(tree: SimplexTree, Xs: np.ndarray, L: int):
    G, Z, hh, active = tree.gates(Xs, need_aux=True)
    masks, lam, idx_asc, s = tree.simplex(G)
    w_take = tree.coef[masks]
    T = np.sum(lam * w_take, axis=1)
    return G, Z, hh, active, masks, lam, idx_asc, s, w_take, T


def _pl_objective(T, g, h, w, lam_reg):
    return float(np.dot(g, T) + 0.5 * np.dot(h, T * T) + 0.5 * lam_reg * np.dot(w, w))


def _gate_grad_pl(
    Xs, G, hh, active, masks, lam, idx_asc, w_take, q, w,
    proj=None,
):
    'Analytic gradient of the reduced objective w.r.t. gate parameters.'
    n, D = G.shape


    dS = np.empty((n, D), dtype=np.float64)
    for m in range(D):
        dS[:, m] = w_take[:, D - m] - w_take[:, D - m - 1]

    q_dS = q[:, None] * dS
    dG_sorted_full = np.zeros((n, D), dtype=np.float64)



    grad_t = np.zeros(D, dtype=np.float64)
    grad_lh = np.zeros(D, dtype=np.float64)
    grad_p = np.zeros_like(proj) if proj is not None else None


    for m in range(D):
        j_col = idx_asc[:, m]
        contrib = q_dS[:, m]

        act = active[np.arange(n), j_col]
        if not np.any(act):
            continue
        contrib_a = contrib[act]
        j_a = j_col[act]


        np.add.at(grad_t, j_a, -0.5 * contrib_a / hh[j_a])
        g_at = G[act, j_a]
        np.add.at(grad_lh, j_a, -(g_at - 0.5) * contrib_a)
        if grad_p is not None:

            np.add.at(grad_p, j_a, (Xs[act] * (0.5 * contrib_a / hh[j_a])[:, None]))

    return grad_t, grad_lh, grad_p


def _gate_grad_pl_v2(Xs, G, hh, active, idx_asc, w_take, q, proj=None):
    'Same gradient, fully vectorised via level scatter.'
    n, D = G.shape

    dS = w_take[:, 1:][:, ::-1] - w_take[:, :-1][:, ::-1]

    cols_hi = np.arange(D, 0, -1)
    cols_lo = cols_hi - 1
    dS = w_take[:, cols_hi] - w_take[:, cols_lo]
    q_dS = q[:, None] * dS

    act_sorted = np.take_along_axis(active, idx_asc, axis=1)
    contrib = np.where(act_sorted, q_dS, 0.0)




    C = np.zeros((n, D), dtype=np.float64)
    np.put_along_axis(C, idx_asc, contrib, axis=1)

    grad_t = (-0.5 / hh) @ C.sum(axis=0)
    grad_lh = -np.sum(C * (G - 0.5), axis=0)
    grad_p = None
    if proj is not None:
        grad_p = (C * Xs).T @ np.ones(n) / (2.0 * hh)[:, None]
    return grad_t, grad_lh, grad_p, C


def _gate_grad_pl_final(Xs, G, hh, active, idx_desc, w_take, q, proj=None, asym=False,
                        bump_c=0.0):
    'Analytic gradient of the reduced quadratic objective w.r.t. gates.'
    n, D = G.shape
    dS = w_take[:, 1:D + 1] - w_take[:, :D]
    q_dS = q[:, None] * dS
    act_sorted = np.take_along_axis(active, idx_desc, axis=1)
    contrib = np.where(act_sorted, q_dS, 0.0)
    C = np.zeros((n, D), dtype=np.float64)
    np.put_along_axis(C, idx_desc, contrib, axis=1)
    if bump_c != 0.0:
        chi, m, sgn = _bump_features(G)
        rows = np.arange(n)
        add = np.where(active[rows, m], q * bump_c * sgn, 0.0)
        C[rows, m] += add
    if not asym:
        grad_t = (-0.5 / hh) * C.sum(axis=0)
        grad_lh = -np.sum(C * (G - 0.5), axis=0)
        grad_p = None
        if proj is not None:
            grad_p = (C / (2.0 * hh)[None, :]).T @ Xs
    else:


        grad_t = (-1.0 / hh) * C.sum(axis=0)
        grad_lh = -np.sum(C * G, axis=0)
        grad_p = None
        if proj is not None:
            grad_p = (C / hh[None, :]).T @ Xs
    return grad_t, grad_lh, grad_p


class TreeBag:
    'Simple average of several CPWL trees (bagged base learner).'
    def __init__(self, trees):
        self.trees = list(trees)

    def predict(self, Xs: np.ndarray) -> np.ndarray:
        return np.mean([t.predict(Xs) for t in self.trees], axis=0)


def init_hard_oblivious_multi(
    g: np.ndarray, h: np.ndarray, bins: np.ndarray, nb: np.ndarray,
    thrs: List[np.ndarray], feats: np.ndarray, depth: int, lam_init: float,
):
    'Level-wise hard oblivious tree shared by all K classes.'
    n, K = g.shape
    leaf = np.zeros(n, dtype=np.int64)
    feat = np.zeros(depth, dtype=np.int64)
    thr = np.zeros(depth, dtype=np.float64)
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
            G = np.empty((L * B, K), dtype=np.float64)
            H = np.empty((L * B, K), dtype=np.float64)
            for k in range(K):
                G[:, k] = np.bincount(key, weights=g[:, k], minlength=L * B)
                H[:, k] = np.bincount(key, weights=h[:, k], minlength=L * B)
            G = G.reshape(L, B, K)
            H = H.reshape(L, B, K)
            Gtot = G.sum(axis=1, keepdims=True)
            Htot = H.sum(axis=1, keepdims=True)
            cG = np.cumsum(G, axis=1)
            cH = np.cumsum(H, axis=1)
            GL = cG[:, :-1, :]
            HL = cH[:, :-1, :]
            GR = Gtot - GL
            HR = Htot - HL
            eps_h = 1e-12 if lam_init <= 0.0 else lam_init
            score = (GL * GL / np.maximum(HL + eps_h, 1e-12)
                     + GR * GR / np.maximum(HR + eps_h, 1e-12)).sum(axis=(0, 2))
            b = int(np.argmax(score))
            sc = float(score[b])
            if sc > best_score:
                best_score = sc
                best_j = int(j)
                best_b = b
        if best_j < 0:
            feat[l] = 0
            thr[l] = 0.0
            continue
        feat[l] = best_j
        thr[l] = thrs[best_j][best_b]
        side = (bins[:, best_j] > best_b).astype(np.int64)
        leaf = leaf + side * L
        L <<= 1
    return feat, thr


def optimize_tree_pl_multi(
    Xs: np.ndarray, Gmat: np.ndarray, Hmat: np.ndarray,
    feat: np.ndarray, thr: np.ndarray, logh: np.ndarray, lam: float,
    h_min: float, h_max: float, n_outer: int = 1, n_inner: int = 4,
    lr_gate: float = 0.05, proj: Optional[np.ndarray] = None,
    oblique_lr: float = 0.0, oblique_decay: float = 0.0,
    smooth_reg: float = 0.0,
):
    'Shared-gate multi-output CPWL tree.'
    D = len(feat)
    L = 1 << D
    K = Gmat.shape[1]
    thr = thr.astype(np.float64, copy=True)
    logh = np.clip(logh.astype(np.float64, copy=True), math.log(h_min), math.log(h_max))
    proj_cur = None if proj is None else proj.astype(np.float64, copy=True)
    proj0 = None if proj is None else proj.astype(np.float64, copy=True)
    use_oblique = proj_cur is not None and oblique_lr > 0.0
    log_hmin, log_hmax = math.log(h_min), math.log(h_max)

    tree = SimplexTree(feat, thr, logh, np.zeros((L, K)), proj_cur, None, False)
    G, Z, hh, active = tree.gates(Xs, need_aux=True)
    if proj_cur is None:
        lo = Z.min(axis=0); hi = Z.max(axis=0)
        span = hi - lo
        lo = lo - 0.05 * span - 1e-9
        hi = hi + 0.05 * span + 1e-9
    else:
        lo = Z.min(axis=0) - 0.5
        hi = Z.max(axis=0) + 0.5
    masks, lam_w, idx_desc, _ = tree.simplex(G)

    def solve_w(masks_, lam_w_):
        W = np.empty((L, K), dtype=np.float64)
        for k in range(K):
            W[:, k] = _solve_leaf_pl(masks_, lam_w_, Gmat[:, k], Hmat[:, k], L, lam, smooth_reg=smooth_reg)
        return W

    def eval_t(W, lam_w_, masks_):
        return np.einsum("nd,ndk->nk", lam_w_, W[masks_])

    def objective(T_, W_):
        return float(np.sum(Gmat * T_ + 0.5 * Hmat * T_ * T_)
                     + 0.5 * lam * np.sum(W_ * W_))

    W = solve_w(masks, lam_w)
    T = eval_t(W, lam_w, masks)
    best_obj = objective(T, W)
    best = (thr.copy(), logh.copy(), W.copy(),
            None if proj_cur is None else proj_cur.copy(), best_obj)

    mt = np.zeros(D); vt = np.zeros(D)
    ml = np.zeros(D); vl = np.zeros(D)
    m_p = np.zeros_like(proj_cur) if use_oblique else None
    v_p = np.zeros_like(proj_cur) if use_oblique else None
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    for _outer in range(n_outer):
        for _ in range(n_inner):
            tree = SimplexTree(feat, thr, logh, W, proj_cur, None, False)
            G, Z, hh, active = tree.gates(Xs, need_aux=True)
            masks, lam_w, idx_desc, _ = tree.simplex(G)
            W = solve_w(masks, lam_w)
            T = eval_t(W, lam_w, masks)
            q = Gmat + Hmat * T
            gt = np.zeros(D); glh = np.zeros(D)
            gp = np.zeros_like(proj_cur) if use_oblique else None
            for k in range(K):
                wtk = W[masks, k]
                gtk, glhk, gpk = _gate_grad_pl_final(
                    Xs, G, hh, active, idx_desc, wtk, q[:, k],
                    proj=proj_cur if use_oblique else None, asym=False,
                )
                gt += gtk; glh += glhk
                if use_oblique:
                    gp += gpk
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
                m_p = beta1 * m_p + (1.0 - beta1) * gp
                v_p = beta2 * v_p + (1.0 - beta2) * gp * gp
                pnew = proj_cur - oblique_lr * (m_p / b1c) / (np.sqrt(v_p / b2c) + eps)
                if oblique_decay > 0.0:
                    pnew = (1.0 - oblique_decay) * pnew + oblique_decay * proj0
                proj_cur = pnew / (np.linalg.norm(pnew, axis=1, keepdims=True) + 1e-12)
        tree = SimplexTree(feat, thr, logh, W, proj_cur, None, False)
        G, Z, hh, active = tree.gates(Xs, need_aux=True)
        masks, lam_w, _, _ = tree.simplex(G)
        W = solve_w(masks, lam_w)
        T = eval_t(W, lam_w, masks)
        obj = objective(T, W)
        if obj < best_obj:
            best_obj = obj
            best = (thr.copy(), logh.copy(), W.copy(),
                    None if proj_cur is None else proj_cur.copy(), obj)
    thr_b, logh_b, W_b, proj_b, obj_b = best
    out = SimplexTree(feat.copy(), thr_b.copy(), logh_b.copy(), W_b.copy(),
                      None if proj_b is None else proj_b.copy(), None, False)
    return out, float(obj_b)


def optimize_tree_pl(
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
    affine: bool = False,
    affine_lam: Optional[float] = None,
    asym: bool = False,
    bump: bool = False,
    re_solve_inner: bool = False,
    smooth_reg: float = 0.0,
):
    D = len(feat)
    L = 1 << D
    thr = thr.astype(np.float64, copy=True)
    if asym:
        logh = np.clip(logh.astype(np.float64, copy=True), math.log(2.0 * h_min), math.log(2.0 * h_max))
    else:
        logh = np.clip(logh.astype(np.float64, copy=True), math.log(h_min), math.log(h_max))
    proj_cur = None if proj is None else proj.astype(np.float64, copy=True)
    proj0 = None if proj is None else proj.astype(np.float64, copy=True)
    use_oblique = proj_cur is not None and oblique_lr > 0.0
    use_affine = bool(affine)
    lam_aff = lam if affine_lam is None else float(affine_lam)

    def solve(masks_, lam_w_, G_, Xs_):
        if bump:
            w_full, a_ = _solve_leaf_pl_bump(
                masks_, lam_w_, G_, g, h, L, lam,
                use_affine=use_affine, Xs=Xs_ if use_affine else None, lam_aff=lam_aff,
            )
            return w_full, a_
        if use_affine:
            return _solve_leaf_pl_aug(masks_, lam_w_, Xs_, g, h, L, lam, lam_aff)
        return _solve_leaf_pl(masks_, lam_w_, g, h, L, lam, smooth_reg=smooth_reg), None

    def obj_of(T_, w_, a_):
        return _aug_quad_obj(None, None, None, T_, g, h, w_, a_, lam, lam_aff)

    def eval_T(w_, lam_w_, masks_, G_, Xs_, a_):
        wl = w_[:L]
        T_ = np.sum(lam_w_ * wl[masks_], axis=1)
        if bump:
            chi_, _, _ = _bump_features(G_)
            T_ = T_ + w_[L] * chi_
        if a_ is not None:
            T_ = T_ + Xs_ @ a_
        return T_

    tree = SimplexTree(feat, thr, logh, np.zeros(L), proj_cur, None, asym)
    G, Z, hh, active = tree.gates(Xs, need_aux=True)
    masks, lam_w, idx_asc, s = tree.simplex(G)
    if asym:
        w_cur = np.exp(logh)
        if proj_cur is None:
            lo = Z.min(axis=0) - np.maximum(w_cur, 2.0 * h_max) * 0.5
            hi = Z.max(axis=0) + np.maximum(w_cur, 2.0 * h_max) * 0.5
        else:
            lo = Z.min(axis=0) - 0.5 - 2.0 * h_max
            hi = Z.max(axis=0) + 0.5 + 2.0 * h_max
    elif proj_cur is None:
        lo = Z.min(axis=0); hi = Z.max(axis=0)
        span = hi - lo
        lo = lo - 0.05 * span - 1e-9
        hi = hi + 0.05 * span + 1e-9
    else:
        lo = Z.min(axis=0) - 0.5
        hi = Z.max(axis=0) + 0.5
    w, a_lin = solve(masks, lam_w, G, Xs)
    T = eval_T(w, lam_w, masks, G, Xs, a_lin)
    best_obj = obj_of(T, w, a_lin)
    best = (thr.copy(), logh.copy(), w.copy(),
            None if proj_cur is None else proj_cur.copy(),
            None if a_lin is None else a_lin.copy(), best_obj)

    mt = np.zeros(D); vt = np.zeros(D)
    ml = np.zeros(D); vl = np.zeros(D)
    m_p = np.zeros_like(proj_cur) if use_oblique else None
    v_p = np.zeros_like(proj_cur) if use_oblique else None
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    step = 0
    if asym:
        log_hmin, log_hmax = math.log(2.0 * h_min), math.log(2.0 * h_max)
    else:
        log_hmin, log_hmax = math.log(h_min), math.log(h_max)

    for outer in range(n_outer):
        for _ in range(n_inner):
            tree = SimplexTree(feat, thr, logh, w, proj_cur, a_lin, asym)
            G, Z, hh, active = tree.gates(Xs, need_aux=True)
            masks, lam_w, idx_asc, s = tree.simplex(G)



            if re_solve_inner:
                w, a_lin = solve(masks, lam_w, G, Xs)
                w_take = w[:L][masks]
                T = eval_T(w, lam_w, masks, G, Xs, a_lin)
            else:
                w_take = w[:L][masks]
                T = np.sum(lam_w * w_take, axis=1)
                if bump:
                    chi_, _, _ = _bump_features(G)
                    T = T + w[L] * chi_
                if a_lin is not None:
                    T = T + Xs @ a_lin
            q = g + h * T
            gt, glh, gp = _gate_grad_pl_final(
                Xs, G, hh, active, idx_asc, w_take, q,
                proj=proj_cur if use_oblique else None, asym=asym,
                bump_c=(w[L] if bump else 0.0),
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
                m_p = beta1 * m_p + (1.0 - beta1) * gp
                v_p = beta2 * v_p + (1.0 - beta2) * gp * gp
                pnew = proj_cur - oblique_lr * (m_p / b1c) / (np.sqrt(v_p / b2c) + eps)
                if oblique_decay > 0.0:
                    pnew = (1.0 - oblique_decay) * pnew + oblique_decay * proj0
                proj_cur = pnew / (np.linalg.norm(pnew, axis=1, keepdims=True) + 1e-12)
        tree = SimplexTree(feat, thr, logh, w, proj_cur, a_lin, asym)
        G, Z, hh, active = tree.gates(Xs, need_aux=True)
        masks, lam_w, idx_asc, s = tree.simplex(G)
        w, a_lin = solve(masks, lam_w, G, Xs)
        T = eval_T(w, lam_w, masks, G, Xs, a_lin)
        obj = obj_of(T, w, a_lin)
        if obj < best_obj:
            best_obj = obj
            best = (thr.copy(), logh.copy(), w.copy(),
                    None if proj_cur is None else proj_cur.copy(),
                    None if a_lin is None else a_lin.copy(), obj)

    thr, logh, w, proj_best, a_best, obj = best
    tree = SimplexTree(feat.copy(), thr.copy(), logh.copy(), w.copy(),
                       None if proj_best is None else proj_best.copy(),
                       None if a_best is None else a_best.copy(), asym)
    return tree, float(obj)






class PelmeniPLCore:
    'Gradient boosting of strictly CPWL oblivious trees (CPU/NumPy).'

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
        split_strength: float = 0.0,
        n_candidates: int = 1,
        oblique_lr: float = 0.0,
        oblique_decay: float = 0.0,
        oblique_init: str = "axis",
        oblique_sigma: float = 0.3,
        h_init_mode: str = "fixed",
        h_init_quantile: float = 0.25,
        affine: bool = False,
        affine_lam: Optional[float] = None,
        asym: bool = False,
        multiclass_shared: bool = False,
        re_solve_inner: bool = False,
        smooth_reg: float = 0.0,
        center_bump: bool = False,
        tree_aggregate: str = "best",
        line_search: bool = False,
        linear_base: bool = False,
        spline_base: bool = False,
        spline_knots: int = 8,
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
        self.split_strength = float(split_strength)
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
        self.multiclass_shared = bool(multiclass_shared)
        self.re_solve_inner = bool(re_solve_inner)
        self.smooth_reg = float(smooth_reg)
        self.center_bump = bool(center_bump)
        self.tree_aggregate = str(tree_aggregate)
        self.line_search = bool(line_search)
        self.linear_base = bool(linear_base)
        self.spline_base = bool(spline_base)
        self.spline_knots = int(spline_knots)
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

    def _standardize_fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return (X - self.mean_) / self.scale_

    def _standardize(self, X):
        return (np.asarray(X, dtype=np.float64) - self.mean_) / self.scale_

    def _sample_feats(self, d, candidate, rng):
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

    def _fit_one_candidate(self, Xs, g, h, rng, cand):
        n, d = Xs.shape
        D = self.max_depth
        if self.subsample is not None and self.subsample < 1.0:
            m = max(2 * D, int(round(self.subsample * n)))
            idx = rng.choice(n, size=min(m, n), replace=False)
            Xfit, gfit, hfit = Xs[idx], g[idx], h[idx]
            bins_fit = self.bins_[idx]
        else:
            Xfit, gfit, hfit, bins_fit = Xs, g, h, self.bins_
        use_oblique = self.oblique_lr > 0.0 or self.oblique_decay > 0.0
        feats = self._sample_feats(d, cand, rng)
        feat, thr, _ = init_hard_oblivious(
            gfit, hfit, bins_fit, self.nb_, self.thrs_, feats, D, self.lam,
            rng=rng, split_strength=self.split_strength,
        )
        proj0 = None
        if use_oblique:
            proj0 = np.zeros((D, d), dtype=np.float64)
            proj0[np.arange(D), feat] = 1.0
            if self.oblique_init == "tilted":
                proj0 = proj0 + self.oblique_sigma * rng.normal(size=(D, d))
            elif self.oblique_init == "random" and cand > 0:
                proj0 = rng.normal(size=(D, d))
            proj0 = proj0 / (np.linalg.norm(proj0, axis=1, keepdims=True) + 1e-12)
        logh = self._initial_logh(Xfit, feat, thr, proj0)
        if self.asym:
            h0 = np.exp(logh)
            thr = thr - h0
            logh = np.log(2.0 * h0)
        tree, obj = optimize_tree_pl(
            Xfit, gfit, hfit, feat, thr, logh, self.lam,
            self.h_min, self.h_max, self.n_outer, self.n_inner, self.lr_gate,
            proj=proj0, oblique_lr=self.oblique_lr, oblique_decay=self.oblique_decay,
            affine=self.affine, affine_lam=self.affine_lam, asym=self.asym,
            bump=self.center_bump, re_solve_inner=self.re_solve_inner,
            smooth_reg=self.smooth_reg,
        )
        return tree, obj

    def _build_tree(self, Xs, g, h, rng):
        nc = max(1, self.n_candidates)
        if self.tree_aggregate == "avg" and nc > 1:
            trees = [self._fit_one_candidate(Xs, g, h, rng, c)[0] for c in range(nc)]
            return TreeBag(trees)
        best_tree, best_obj = None, np.inf
        for c in range(nc):
            tree, obj = self._fit_one_candidate(Xs, g, h, rng, c)
            if obj < best_obj:
                best_obj, best_tree = obj, tree
        return best_tree

    def _build_shared_tree(self, Xs, Gmat, Hmat, rng):
        n, d = Xs.shape
        D = self.max_depth
        if self.subsample is not None and self.subsample < 1.0:
            m = max(2 * D, int(round(self.subsample * n)))
            idx = rng.choice(n, size=min(m, n), replace=False)
            Xfit, Gfit, Hfit = Xs[idx], Gmat[idx], Hmat[idx]
            bins_fit = self.bins_[idx]
        else:
            Xfit, Gfit, Hfit, bins_fit = Xs, Gmat, Hmat, self.bins_
        use_oblique = self.oblique_lr > 0.0 or self.oblique_decay > 0.0
        feats = self._sample_feats(d, 0, rng)
        feat, thr = init_hard_oblivious_multi(
            Gfit, Hfit, bins_fit, self.nb_, self.thrs_, feats, D, self.lam
        )
        proj0 = None
        if use_oblique:
            proj0 = np.zeros((D, d), dtype=np.float64)
            proj0[np.arange(D), feat] = 1.0
            if self.oblique_init == "tilted":
                proj0 = proj0 + self.oblique_sigma * rng.normal(size=(D, d))
            proj0 = proj0 / (np.linalg.norm(proj0, axis=1, keepdims=True) + 1e-12)
        logh = self._initial_logh(Xfit, feat, thr, proj0)
        tree, _obj = optimize_tree_pl_multi(
            Xfit, Gfit, Hfit, feat, thr, logh, self.lam,
            self.h_min, self.h_max, self.n_outer, self.n_inner, self.lr_gate,
            proj=proj0, oblique_lr=self.oblique_lr, oblique_decay=self.oblique_decay,
            smooth_reg=self.smooth_reg,
        )
        return tree

    def _base_design(self, Xs, fit=False):
        'Linear or univariate piecewise-linear spline design matrix.'
        if not self.spline_base:
            return Xs
        if fit:
            knots_list = []
            for j in range(Xs.shape[1]):
                col = Xs[:, j]
                u = np.unique(col)
                K = int(self.spline_knots)
                if K > 0 and len(u) > 2:
                    qs = np.linspace(0.0, 1.0, K + 2)[1:-1]
                    ks = np.unique(np.quantile(col, qs))
                    ks = ks[(ks > col.min()) & (ks < col.max())]
                else:
                    ks = np.empty(0, dtype=np.float64)
                knots_list.append(ks)
            self.spline_knots_ = knots_list
        parts = [Xs]
        for j, ks in enumerate(self.spline_knots_):
            if len(ks):
                parts.append(np.maximum(0.0, Xs[:, j:j + 1] - ks[None, :]))
        return np.hstack(parts) if len(parts) > 1 else Xs

    def _fit_linear_base(self, Xs, y):
        self.lin0_ = None
        if not self.linear_base and not self.spline_base:
            return
        if self.spline_base and not self.linear_base:
            self.linear_base = True
        n, d = Xs.shape
        B = self._base_design(Xs, fit=True)
        m = B.shape[1]
        alpha = self.linear_lam
        if self.loss == "regression":
            G = B.T @ B
            G.flat[:: m + 1] += alpha
            self.lin0_ = np.linalg.solve(G, B.T @ (y - y.mean()))
        elif self.loss == "logistic":
            yy = y.astype(np.float64)
            Xd = np.hstack([np.ones((n, 1)), B])
            w = np.zeros(m + 1)
            pen = np.ones(m + 1)
            pen[0] = 0.0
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
            self.F0_ = float(w[0])
            self.lin0_ = w[1:].copy()
        elif self.loss == "multiclass":
            from scipy.optimize import minimize
            K = self.K_
            yint = y.astype(np.int64)
            Y = np.eye(K)[yint]

            def fun_grad(theta):
                W = theta[:K * m].reshape(K, m)
                b = theta[K * m:]
                Z = B @ W.T + b
                Zc = Z - Z.max(axis=1, keepdims=True)
                E = np.exp(Zc)
                S = E.sum(axis=1, keepdims=True)
                P = E / S
                loss = float(np.sum(np.log(S[:, 0]) - Zc[np.arange(n), yint]) + 0.5 * alpha * np.sum(W * W))
                G = P - Y
                gW = G.T @ B + alpha * W
                gb = G.sum(axis=0)
                return loss, np.concatenate([gW.ravel(), gb])

            res = minimize(fun_grad, np.zeros(K * m + K), jac=True, method="L-BFGS-B",
                           options={"maxiter": 200})
            W = res.x[:K * m].reshape(K, m)
            b = res.x[K * m:]
            self.F0_ = b.copy()
            self.lin0_ = W.copy()

    def _initial_scores(self, Xs):
        n = Xs.shape[0]
        if self.loss == "multiclass":
            if getattr(self, "lin0_", None) is not None:
                B = self._base_design(Xs, fit=False)
                return np.tile(self.F0_, (n, 1)) + B @ self.lin0_.T
            return np.tile(self.F0_, (n, 1))
        base = np.full(n, self.F0_)
        if getattr(self, "lin0_", None) is not None:
            B = self._base_design(Xs, fit=False)
            base = base + B @ self.lin0_
        return base

    def fit(self, X, y, eval_set=None):
        t_start = time.time()
        Xs = self._standardize_fit(X)
        y = np.asarray(y, dtype=np.float64)
        n, d = Xs.shape
        self.n_features_in_ = d
        self.thrs_, self.bins_, self.nb_ = make_quantile_bins(Xs, self.max_bins)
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
        y_true = y.copy()
        if self.loss == "logistic" and self.label_smoothing > 0.0:
            eps = self.label_smoothing
            y = y * (1.0 - eps) + 0.5 * eps
        self._fit_linear_base(Xs, y)
        F = self._initial_scores(Xs)
        yev_soft_logistic = None
        Yev_soft_multi = None
        if eval_set is not None:
            Xev, yev = eval_set
            Xev_s = self._standardize(Xev)
            yev = np.asarray(yev, dtype=np.float64)
            if self.loss == "multiclass":
                yev = yev.astype(np.int64)
            if self.val_smoothing > 0.0:
                if self.loss == "logistic":
                    yev_soft_logistic = yev * (1.0 - self.val_smoothing) + 0.5 * self.val_smoothing
                elif self.loss == "multiclass":
                    Yev_soft_multi = (1.0 - self.val_smoothing) * np.eye(self.K_)[yev.astype(np.int64)] + self.val_smoothing / self.K_
            Fev = self._initial_scores(Xev_s)
        else:
            Xev_s = yev = Fev = None

        def train_metric(F_):
            if self.loss == "regression":
                return float(np.mean((F_ - y) ** 2))
            if self.loss == "logistic":
                return _log_loss_from_scores(F_, y_true)
            return _softmax_logloss(F_, y_true)

        def val_metric(F_):
            if self.loss == "regression":
                return float(np.mean((F_ - yev) ** 2))
            if self.loss == "logistic":
                yt = yev_soft_logistic if yev_soft_logistic is not None else yev
                return _log_loss_from_scores(F_, yt)
            if Yev_soft_multi is not None:
                P = _softmax(F_)
                return float(-np.mean(np.sum(Yev_soft_multi * np.log(np.clip(P, 1e-15, 1.0)), axis=1)))
            return _softmax_logloss(F_, yev)

        self.history_["train"].append(train_metric(F))
        if eval_set is not None:
            self.history_["val"].append(val_metric(Fev))
            self.best_score_ = self.history_["val"][0]
            self._best_scores = Fev.copy()
        no_improve = 0

        for m in range(self.n_estimators):
            t0 = time.time()
            if self.loss in ("regression", "logistic"):
                if self.loss == "regression":
                    r = F - y
                    if self.z2_threshold > 0.0:



                        med = float(np.median(r))
                        mad = float(np.median(np.abs(r - med)))
                        scale = 1.4826 * mad
                        if scale <= 1e-12:
                            scale = float(np.std(r))
                        if scale <= 1e-12:
                            keep = np.ones(n, dtype=bool)
                        else:
                            z2 = ((r - med) / scale) ** 2
                            keep = z2 <= self.z2_threshold
                            frac_out = 1.0 - float(np.mean(keep))
                            if frac_out > self.z2_max_frac:


                                keep = np.ones(n, dtype=bool)
                                frac_out = 0.0
                            self.last_outlier_fraction_ = frac_out
                        g = np.where(keep, r, 0.0)
                        h = keep.astype(np.float64)
                    elif self.tukey_delta > 0.0:
                        delta = self.tukey_delta
                        ar = np.abs(r)
                        wgt = np.where(ar < delta, (1.0 - (r / delta) ** 2) ** 2, 0.0)
                        g = r * wgt
                        h = wgt
                    elif self.trim_delta > 0.0:
                        delta = self.trim_delta
                        keep = np.abs(r) <= delta
                        g = np.where(keep, r, 0.0)
                        h = keep.astype(np.float64)
                    elif self.huber_delta > 0.0:
                        delta = self.huber_delta
                        g = np.clip(r, -delta, delta)
                        ar = np.abs(r)
                        h = np.where(ar <= delta, 1.0, delta / np.maximum(ar, 1e-12))
                    else:
                        g = r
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
                if self.label_smoothing > 0.0:
                    eps = self.label_smoothing
                    Y = Y * (1.0 - eps) + eps / self.K_
                if self.multiclass_shared:
                    Gmat = P - Y
                    Hmat = np.maximum(P * (1.0 - P), 1e-12)
                    tree = self._build_shared_tree(Xs, Gmat, Hmat, self.rng_)
                    if self.line_search:
                        self._line_search_shared_multiclass(tree, Xs, F, Y)
                    self.trees_.append(tree)
                    F = F + self.learning_rate * tree.predict_multi(Xs)
                    if eval_set is not None:
                        Fev = Fev + self.learning_rate * tree.predict_multi(Xev_s)
                else:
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
                    self._best_scores = Fev.copy()
                else:
                    no_improve += 1
            else:
                self.best_iteration_ = m + 1
            if self.verbose and (m == 0 or (m + 1) % 25 == 0 or m + 1 == self.n_estimators):
                val = self.history_["val"][-1] if eval_set is not None else None
                print(f"[Pelmeni-PL] iter {m + 1:4d} train={self.history_['train'][-1]:.6f}"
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
            scores = self._best_scores
            if self.loss == "logistic":
                yt = yev
                def nll(logT):
                    T = math.exp(logT)
                    z = scores / T
                    return float(np.mean(np.logaddexp(0.0, z) - yt * z))
            else:
                yt = np.asarray(yev).astype(np.int64)
                def nll(logT):
                    T = math.exp(logT)
                    Z = scores / T
                    Zc = Z - Z.max(axis=1, keepdims=True)
                    logsum = np.log(np.exp(Zc).sum(axis=1))
                    return float(np.mean(logsum - Zc[np.arange(len(yt)), yt]))
            from scipy.optimize import minimize_scalar
            res = minimize_scalar(nll, bounds=(0.0, math.log(10.0)), method="bounded")
            if res.success and np.isfinite(res.fun):
                self.temperature_ = float(np.exp(res.x))
        elif self.calibrate and eval_set is None and self.loss in ("logistic", "multiclass"):
            pass
        self.fit_time_ = time.time() - t_start
        return self

    def _line_search_single(self, tree, Xs, F, y):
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
        self._scale_tree(tree, a)

    @staticmethod
    def _scale_tree(tree, a):
        members = tree.trees if isinstance(tree, TreeBag) else [tree]
        for t in members:
            t.coef = t.coef * a
            if getattr(t, 'lin', None) is not None:
                t.lin = t.lin * a

    def _line_search_multiclass(self, tree, Xs, F, Y, k):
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
        self._scale_tree(tree, a)

    def _line_search_shared_multiclass(self, tree, Xs, F, Y):
        u = self.learning_rate * tree.predict_multi(Xs)
        if not np.any(u):
            return
        a = 1.0
        base = F.copy()
        for _ in range(8):
            P = _softmax(base + a * u)
            pu = P * u
            grad = float(np.mean(np.sum((P - Y) * u, axis=1)))
            hess = float(np.mean(np.sum(P * u * u, axis=1) - np.sum(pu, axis=1) ** 2))
            if hess < 1e-14:
                break
            a_new = float(np.clip(a - grad / hess, 0.0, 2.0))
            if abs(a_new - a) < 1e-5:
                a = a_new
                break
            a = a_new
        self._scale_tree(tree, a)

    def _raw_predict(self, X, n_trees=None):
        Xs = self._standardize(X)
        n = Xs.shape[0]
        if n_trees is None:
            if self.early_stopping_rounds is not None and self.history_["val"]:
                n_trees = self.best_iteration_
            else:
                n_trees = self.n_trees_
        if self.loss == "multiclass":
            F = self._initial_scores(Xs)
            if self.multiclass_shared:
                for tr in self.trees_[:n_trees]:
                    F = F + self.learning_rate * tr.predict_multi(Xs)
            else:
                for trees_k in self.trees_[:n_trees]:
                    for k, tr in enumerate(trees_k):
                        F[:, k] += self.learning_rate * tr.predict(Xs)
            return _softmax(F / getattr(self, "temperature_", 1.0))
        F = self._initial_scores(Xs)
        for tr in self.trees_[:n_trees]:
            F = F + self.learning_rate * tr.predict(Xs)
        if self.loss == "logistic":
            return sigmoid(F / getattr(self, "temperature_", 1.0))
        return F

    def staged_raw_predict(self, X, step=1, include_init=True):
        Xs = self._standardize(X)
        n = Xs.shape[0]
        T = getattr(self, "temperature_", 1.0)
        if self.loss == "multiclass":
            F = self._initial_scores(Xs)
            if include_init:
                yield 0, _softmax(F / T)
            for m, tr in enumerate(self.trees_, start=1):
                if self.multiclass_shared:
                    F = F + self.learning_rate * tr.predict_multi(Xs)
                else:
                    for k, trk in enumerate(tr):
                        F[:, k] += self.learning_rate * trk.predict(Xs)
                if m % step == 0 or m == len(self.trees_):
                    yield m, _softmax(F / T)
        else:
            F = self._initial_scores(Xs)
            if include_init:
                yield 0, (sigmoid(F / T) if self.loss == "logistic" else F.copy())
            for m, tr in enumerate(self.trees_, start=1):
                F = F + self.learning_rate * tr.predict(Xs)
                if m % step == 0 or m == len(self.trees_):
                    yield m, (sigmoid(F / T) if self.loss == "logistic" else F.copy())

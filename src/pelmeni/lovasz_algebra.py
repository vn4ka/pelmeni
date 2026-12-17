'Min-gate Lovasz algebra prototype.'

from __future__ import annotations

from itertools import combinations
from typing import List, Optional, Tuple

import numpy as np


class LovaszAlgebraRegressor:
    def __init__(self, order: int = 2, n_knots: int = 3, linear: bool = True,
                 pair_top: Optional[int] = None, random_state: int = 0,
                 nonneg: bool = False):
        self.order = int(order)
        self.n_knots = int(n_knots)
        self.linear = bool(linear)
        self.pair_top = pair_top
        self.random_state = int(random_state)
        self.nonneg = bool(nonneg)


    def _setup_gates(self, Xs: np.ndarray):
        n, d = Xs.shape
        self.d_ = d
        self.knots_ = []
        self.widths_ = []
        qs = np.linspace(0.0, 1.0, self.n_knots + 2)[1:-1]
        for j in range(d):
            t = np.quantile(Xs[:, j], qs)

            h = np.empty_like(t)
            for m in range(len(t)):
                lo = t[m - 1] if m > 0 else t[m] - (t[1] - t[0] if len(t) > 1 else 1.0)
                hi = t[m + 1] if m + 1 < len(t) else t[m] + (t[-1] - t[-2] if len(t) > 1 else 1.0)
                h[m] = max(0.5 * (hi - lo), 1e-3)
            self.knots_.append(t)
            self.widths_.append(h)

    def _gates(self, Xs: np.ndarray) -> np.ndarray:
        n, d = Xs.shape
        gs = []
        for j in range(d):
            t = self.knots_[j]
            h = self.widths_[j]
            for m in range(len(t)):
                u = (Xs[:, j] - t[m]) / (2.0 * h[m]) + 0.5
                gs.append(np.clip(u, 0.0, 1.0))
        return np.column_stack(gs)

    def _build_basis(self, Xs: np.ndarray, pair_pairs: Optional[List[Tuple[int, int]]] = None,
                     triples: Optional[List[Tuple[int, int, int]]] = None) -> np.ndarray:
        n, d = Xs.shape
        M = self.n_knots
        cols = []
        if self.linear:
            cols.append(Xs)
        G = self._gates(Xs)
        cols.append(G)
        if self.order >= 2:
            if pair_pairs is None:
                pair_pairs = list(combinations(range(d), 2))
            for j, k in pair_pairs:
                gj = G[:, j * M:(j + 1) * M]
                gk = G[:, k * M:(k + 1) * M]

                for m in range(M):
                    for q in range(M):
                        cols.append(np.minimum(gj[:, m], gk[:, q])[:, None])
        if self.order >= 3:
            if triples is None:
                triples = list(combinations(range(d), 3))
            for j, k, l in triples:
                gj = G[:, j * M:(j + 1) * M]
                gk = G[:, k * M:(k + 1) * M]
                gl = G[:, l * M:(l + 1) * M]
                for a in range(M):
                    for b in range(M):
                        for c in range(M):
                            cols.append(np.minimum(np.minimum(gj[:, a], gk[:, b]), gl[:, c])[:, None])
        return np.hstack(cols)


    def _fit_ridge_gcv(self, H: np.ndarray, y: np.ndarray):
        'Ridge fit with lambda selected by an inner validation split.'
        n = len(y)
        ymean = float(np.mean(y))
        mu = H.mean(axis=0)
        sd = H.std(axis=0)
        keep = sd > 1e-10
        Hc = (H[:, keep] - mu[keep]) / sd[keep]
        P = Hc.shape[1]
        if P == 0:
            return ymean, np.zeros(0), np.zeros(0, dtype=bool), mu, sd, 1.0
        scale = max(float(np.sum(Hc * Hc)) / max(n * P, 1), 1.0)
        lams = np.logspace(-6, 3, 25) * scale

        rng = np.random.default_rng(self.random_state + 17)
        if n >= 40:
            perm = rng.permutation(n)
            nval = max(8, int(round(0.2 * n)))
            vi = perm[:nval]; ti = perm[nval:]
            ytr = y[ti]; yval = y[vi]
            ymt = float(np.mean(ytr)); ytv = ytr - ymt
            Htr = Hc[ti]; Hval = Hc[vi]
            Gt = Htr.T @ Htr
            bt = Htr.T @ ytv
            ev, evec = np.linalg.eigh(Gt)
            ev = np.maximum(ev, 0.0)
            qt = evec.T @ bt
            best_lam = lams[-1]; best_mse = np.inf
            for lam in lams:
                beta = evec @ (qt / (ev + lam))
                pred = ymt + Hval @ beta
                mse = float(np.mean((yval - pred) ** 2))
                if mse < best_mse:
                    best_mse = mse; best_lam = lam
            lam_sel = float(best_lam)
        else:
            lam_sel = float(lams[len(lams) // 2])

        yc = y - ymean
        G = Hc.T @ Hc
        b = Hc.T @ yc
        evals, evecs = np.linalg.eigh(G)
        evals = np.maximum(evals, 0.0)
        beta = evecs @ ((evecs.T @ b) / (evals + lam_sel))
        return ymean, beta, keep, mu, sd, lam_sel

    def _select_pairs_and_triples(self, Xs: np.ndarray, y: np.ndarray):


        n, d = Xs.shape
        pair_pairs = None
        triples = None
        if self.order >= 2 and self.pair_top is not None:
            H1 = self._build_basis(Xs, pair_pairs=[], triples=[])
            ymean, beta, keep, mu, sd, _ = self._fit_ridge_gcv(H1, y)
            H1k = ((H1[:, keep] - mu[keep]) / sd[keep])
            resid = y - (ymean + H1k @ beta)
            M = self.n_knots
            G = self._gates(Xs)
            scores = []
            for j, k in combinations(range(d), 2):
                gj = G[:, j * M:(j + 1) * M]
                gk = G[:, k * M:(k + 1) * M]
                block = []
                for m in range(M):
                    for q in range(M):
                        block.append(np.minimum(gj[:, m], gk[:, q]))
                B = np.column_stack(block)
                Bc = B - B.mean(axis=0)
                Bs = Bc / np.maximum(Bc.std(axis=0), 1e-10)

                A = Bs.T @ Bs + 1e-2 * n * np.eye(Bs.shape[1])
                coef = np.linalg.solve(A, Bs.T @ resid)
                fit = Bs @ coef
                gain = float(np.dot(fit, fit)) / max(float(np.dot(resid, resid)), 1e-12)
                scores.append((gain, (j, k)))
            scores.sort(reverse=True)
            pair_pairs = [p for _, p in scores[: self.pair_top]]
            pair_pairs.sort()
        return pair_pairs, triples

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        Xs = (X - self.mean_) / self.scale_
        self._setup_gates(Xs)
        self.pair_pairs_ = None
        self.triples_ = None

        H = self._build_basis(Xs)
        if self.order >= 2 and self.pair_top is not None:
            self.pair_pairs_, self.triples_ = self._select_pairs_and_triples(Xs, y)
            H = self._build_basis(Xs, pair_pairs=self.pair_pairs_, triples=self.triples_)
        if self.nonneg:

            from scipy.optimize import nnls
            Ha = np.hstack([np.ones((len(y), 1)), H])
            coef, _ = nnls(Ha, y)
            self.intercept_ = float(coef[0])
            self.coef_ = coef[1:]
            self.keep_ = np.ones(H.shape[1], dtype=bool)
            self.mu_ = np.zeros(H.shape[1])
            self.sd_ = np.ones(H.shape[1])
            self.lam_ = 0.0
        else:
            ymean, beta, keep, mu, sd, lam = self._fit_ridge_gcv(H, y)
            self.intercept_ = ymean
            self.keep_ = keep
            self.coef_ = beta
            self.mu_ = mu
            self.sd_ = sd
            self.lam_ = lam
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        Xs = (X - self.mean_) / self.scale_
        H = self._build_basis(Xs, pair_pairs=self.pair_pairs_, triples=self.triples_)
        if self.nonneg:
            return self.intercept_ + H @ self.coef_
        Hk = (H[:, self.keep_] - self.mu_[self.keep_]) / self.sd_[self.keep_]
        return self.intercept_ + Hk @ self.coef_

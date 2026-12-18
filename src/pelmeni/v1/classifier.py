'Dumpling-grade classifier.'

from __future__ import annotations

from typing import Optional

import numpy as np

from ._base import _PelmeniWrapper


class PelmeniClassifier(_PelmeniWrapper):
    'Piecewise-linear boosted dumpling for classification.'

    def fit(self, X, y, eval_set=None):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        K = len(self.classes_)
        if K < 2:
            raise ValueError("PelmeniClassifier requires at least two classes")
        self._is_binary = K == 2
        if self._is_binary:
            loss = "logistic"
            y_enc = (y == self.classes_[1]).astype(np.float64)
        else:
            loss = "multiclass"
            y_enc = np.searchsorted(self.classes_, y).astype(np.int64)
        enc_eval = None
        if eval_set is not None:
            Xev, yev = eval_set
            yev = np.asarray(yev)
            if self._is_binary:
                yev_enc = (yev == self.classes_[1]).astype(np.float64)
            else:
                yev_enc = np.searchsorted(self.classes_, yev).astype(np.int64)
            enc_eval = (Xev, yev_enc)
        self.core_ = self._fit_model(loss, X, y_enc, eval_set=enc_eval)
        self._loss_name = "logistic" if self._is_binary else "multiclass"
        return self

    def _proba_from_raw(self, raw: np.ndarray) -> np.ndarray:
        if self._is_binary:
            p = np.asarray(raw, dtype=np.float64)
            return np.column_stack([1.0 - p, p])
        return np.asarray(raw, dtype=np.float64)

    def predict_proba(self, X, n_trees: Optional[int] = None):
        return self._proba_from_raw(self.core_._raw_predict(X, n_trees=n_trees))

    def predict(self, X, n_trees: Optional[int] = None):
        P = self.predict_proba(X, n_trees=n_trees)
        return self.classes_[np.argmax(P, axis=1)]

    def staged_predict_proba(self, X, step: int = 1):
        for m, raw in self.core_.staged_raw_predict(X, step=step):
            yield m, self._proba_from_raw(raw)

    def staged_predict(self, X, step: int = 1):
        for m, P in self.staged_predict_proba(X, step=step):
            yield m, self.classes_[np.argmax(P, axis=1)]

    @property
    def history_(self):
        return self.core_.history_

    @property
    def best_iteration_(self):
        return self.core_.best_iteration_

    @property
    def n_trees_(self):
        return self.core_.n_trees_

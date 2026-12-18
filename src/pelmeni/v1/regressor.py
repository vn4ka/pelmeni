'Dumpling-grade regressor.'

from __future__ import annotations

from typing import Optional

from ._base import _PelmeniWrapper


class PelmeniRegressor(_PelmeniWrapper):
    'Piecewise-linear boosted dumpling for regression.'

    def fit(self, X, y, eval_set=None):
        self.core_ = self._fit_model("regression", X, y, eval_set=eval_set)
        return self

    def predict(self, X, n_trees: Optional[int] = None):
        return self.core_._raw_predict(X, n_trees=n_trees)

    def staged_predict(self, X, step: int = 1):
        for m, F in self.core_.staged_raw_predict(X, step=step):
            yield m, F

    @property
    def history_(self):
        return self.core_.history_

    @property
    def best_iteration_(self):
        return self.core_.best_iteration_

    @property
    def n_trees_(self):
        return self.core_.n_trees_

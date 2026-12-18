'Shared benchmark metrics.'

from __future__ import annotations

import numpy as np


def compute_metric(task: str, y_true, y_pred_or_proba) -> float:
    'Compute RMSE for regression or log loss for classification.'
    if task == "regression":
        return float(np.sqrt(np.mean((np.asarray(y_true, dtype=np.float64) - np.asarray(y_pred_or_proba, dtype=np.float64)) ** 2)))
    from sklearn.metrics import log_loss
    y = np.asarray(y_true)
    P = np.asarray(y_pred_or_proba, dtype=np.float64)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
    P = np.clip(P, 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    labels = np.arange(P.shape[1])
    return float(log_loss(y, P, labels=labels))

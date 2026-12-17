'Benchmark dataset loaders.'

from __future__ import annotations

import hashlib
import os
import warnings
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore", category=UserWarning)


@dataclass
class Dataset:
    name: str
    X: np.ndarray
    y: np.ndarray
    task: str
    n_classes: int
    meta: Dict


def _encode_openml_frame(df: pd.DataFrame) -> np.ndarray:
    'Median-impute numeric columns, one-hot encode categorical columns.'
    num = df.select_dtypes(include=[np.number]).astype(np.float64).copy()
    if num.shape[1]:
        med = num.median(axis=0, skipna=True).fillna(0.0)
        num = num.fillna(med)
    cat = df.select_dtypes(exclude=[np.number]).astype(object).copy()
    parts = [num.to_numpy(dtype=np.float64)]
    if cat.shape[1]:
        for c in cat.columns:
            cat[c] = cat[c].where(cat[c].notna(), "__missing__").astype(str)
        dummies = pd.get_dummies(cat, columns=list(cat.columns), drop_first=False, dtype=np.float64)
        parts.append(dummies.to_numpy(dtype=np.float64))
    return np.hstack(parts)


def _labels_to_int(y) -> np.ndarray:
    arr = np.asarray(y)
    classes = np.unique(arr)
    return np.searchsorted(classes, arr).astype(np.int64)






def _load_diabetes():
    from sklearn.datasets import load_diabetes
    d = load_diabetes()
    return d.data.astype(np.float64), d.target.astype(np.float64), "regression"


def _load_california():
    from sklearn.datasets import fetch_california_housing
    d = fetch_california_housing()
    return d.data.astype(np.float64), d.target.astype(np.float64), "regression"


def _load_concrete():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="concrete_compressive_strength", version=7, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), np.asarray(d.target, dtype=np.float64), "regression"


def _load_airfoil():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="airfoil_self_noise", version=1, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), np.asarray(d.target, dtype=np.float64), "regression"


def _load_energy():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="energy-efficiency", version=1, as_frame=True, cache=True)
    df = d.data.drop(columns=["y2"])
    y = pd.to_numeric(d.target, errors="raise").astype(np.float64).to_numpy()
    return _encode_openml_frame(df), y, "regression"


def _load_friedman1():
    from sklearn.datasets import make_friedman1
    X, y = make_friedman1(n_samples=10000, n_features=10, noise=1.0, random_state=42)
    return X.astype(np.float64), y.astype(np.float64), "regression"


def _load_kin8nm():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="kin8nm", version=1, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), np.asarray(d.target, dtype=np.float64), "regression"


def _load_breast_cancer():
    from sklearn.datasets import load_breast_cancer
    d = load_breast_cancer()
    return d.data.astype(np.float64), d.target.astype(np.int64), "classification"


def _load_wine():
    from sklearn.datasets import load_wine
    d = load_wine()
    return d.data.astype(np.float64), d.target.astype(np.int64), "classification"


def _load_iris():
    from sklearn.datasets import load_iris
    d = load_iris()
    return d.data.astype(np.float64), d.target.astype(np.int64), "classification"


def _load_digits():
    from sklearn.datasets import load_digits
    d = load_digits()
    return d.data.astype(np.float64), d.target.astype(np.int64), "classification"


def _load_spambase():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="spambase", version=1, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), _labels_to_int(d.target), "classification"


def _load_phoneme():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="phoneme", version=1, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), _labels_to_int(d.target), "classification"


def _load_magic():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="MagicTelescope", version=1, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), _labels_to_int(d.target), "classification"


def _load_adult():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="adult", version=2, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), _labels_to_int(d.target), "classification"


def _load_credit_g():
    from sklearn.datasets import fetch_openml
    d = fetch_openml(name="credit-g", version=1, as_frame=True, cache=True)
    return _encode_openml_frame(d.data), _labels_to_int(d.target), "classification"


_LOADERS = {
    "diabetes": _load_diabetes,
    "california": _load_california,
    "concrete": _load_concrete,
    "airfoil": _load_airfoil,
    "energy": _load_energy,
    "friedman1": _load_friedman1,
    "kin8nm": _load_kin8nm,
    "breast_cancer": _load_breast_cancer,
    "wine": _load_wine,
    "iris": _load_iris,
    "digits": _load_digits,
    "spambase": _load_spambase,
    "phoneme": _load_phoneme,
    "magic": _load_magic,
    "adult": _load_adult,
    "credit_g": _load_credit_g,
}


DISPLAY_NAMES = {
    "diabetes": "Diabetes",
    "california": "California Housing",
    "concrete": "Concrete",
    "airfoil": "Airfoil",
    "energy": "Energy",
    "friedman1": "Friedman #1",
    "kin8nm": "Kin8nm",
    "breast_cancer": "Breast Cancer",
    "wine": "Wine",
    "iris": "Iris",
    "digits": "Digits",
    "spambase": "Spambase",
    "phoneme": "Phoneme",
    "magic": "MAGIC",
    "adult": "Adult",
    "credit_g": "Credit-g",
}


def load_dataset(name: str, cache_dir: Optional[str] = None) -> Dataset:
    if name not in _LOADERS:
        raise KeyError(f"Unknown dataset {name}. Available: {sorted(_LOADERS)}")
    if cache_dir is not None:
        os.makedirs(cache_dir, exist_ok=True)
        path = os.path.join(cache_dir, f"{name}.npz")
        if os.path.exists(path):
            z = np.load(path, allow_pickle=True)
            task = str(z["task"])
            return Dataset(name=name, X=z["X"], y=z["y"], task=task,
                           n_classes=int(z["n_classes"]),
                           meta={"loaded_from_cache": True})
    X, y, task = _LOADERS[name]()
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    n_classes = 0
    if task == "classification":
        y = _labels_to_int(y) if not np.issubdtype(y.dtype, np.integer) else y.astype(np.int64)

        u = np.unique(y)
        if not np.array_equal(u, np.arange(len(u))):
            y = np.searchsorted(u, y).astype(np.int64)
        n_classes = int(len(np.unique(y)))
    else:
        y = y.astype(np.float64)
    ds = Dataset(name=name, X=X, y=y, task=task, n_classes=n_classes, meta={})
    if cache_dir is not None:
        np.savez_compressed(os.path.join(cache_dir, f"{name}.npz"), X=X, y=y, task=task, n_classes=n_classes)
    return ds


def dataset_fingerprint(name: str) -> str:
    ds = load_dataset(name)
    h = hashlib.md5()
    h.update(ds.X.tobytes())
    h.update(ds.y.tobytes())
    return h.hexdigest()[:8]

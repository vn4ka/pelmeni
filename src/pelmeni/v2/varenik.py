'Memory-augmented spline neural estimators.'

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .preprocess import PiecewiseLinearEncoder


class _SplineMLP(nn.Module):
    def __init__(self, din: int, dout: int, hidden: int, n_layers: int,
                 dropout: float, residual: bool = False):
        super().__init__()
        self.layers = nn.ModuleList()
        self.acts = nn.ModuleList()
        self.drops = nn.ModuleList()
        d = din
        for _ in range(n_layers):
            self.layers.append(nn.Linear(d, hidden))
            self.acts.append(nn.SELU())
            self.drops.append(nn.Dropout(dropout))
            d = hidden
        self.residual = bool(residual)
        self.head = nn.Linear(hidden, dout)

    def hidden(self, x):
        h = x
        for i, (lin, act, drop) in enumerate(zip(self.layers, self.acts, self.drops)):
            z = drop(act(lin(h)))
            if self.residual and i > 0:
                z = z + h
            h = z
        return h

    def forward(self, x):
        return self.head(self.hidden(x))


def _metric(task: str, y, p) -> float:
    if task == "regression":
        y = np.asarray(y, dtype=np.float64)
        p = np.asarray(p, dtype=np.float64)
        return float(np.sqrt(np.mean((y - p) ** 2)))
    from sklearn.metrics import log_loss
    P = np.asarray(p, dtype=np.float64)
    if P.ndim == 1:
        P = np.column_stack([1.0 - P, P])
    P = np.clip(P, 1e-15, 1.0)
    P = P / P.sum(axis=1, keepdims=True)
    return float(log_loss(np.asarray(y, dtype=np.int64), P, labels=np.arange(P.shape[1])))


class _VarenikBase:
    'Shared training and memory-head logic.'

    def __init__(self, n_bins: int = 16, raw: str = "quant", fill_unique: bool = True,
                 hidden: int = 256, n_layers: int = 3, dropout: float = 0.1,
                 lr: float = 1e-3, weight_decay: float = 1e-4, epochs: int = 300,
                 batch_size: int | None = None, label_smoothing: float | None = None,
                 memory_k: int | None = None, memory_temp: float = 0.05,
                 memory_beta: float = 0.5, blend_alpha: float = 1.0,
                 linear_path: bool = False, stop_epoch: int | None = None,
                 huber_delta: float | None = None, residual: bool = False,
                 seed: int = 0, device: str = "auto", verbose: bool = False):
        self.huber_delta = None if huber_delta is None else float(huber_delta)
        self.residual = bool(residual)
        self.linear_path = bool(linear_path)
        self.stop_epoch = None if stop_epoch is None else int(stop_epoch)
        self.n_bins = int(n_bins)
        self.raw = str(raw)
        self.fill_unique = bool(fill_unique)
        self.hidden = int(hidden)
        self.n_layers = int(n_layers)
        self.dropout = float(dropout)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.epochs = int(epochs)
        self.batch_size = batch_size
        self.label_smoothing = label_smoothing
        self.memory_k = memory_k
        self.memory_temp = float(memory_temp)
        self.memory_beta = float(memory_beta)
        self.blend_alpha = float(blend_alpha)
        self.seed = int(seed)
        self.device = str(device)
        self.verbose = bool(verbose)
        if self.raw not in ("quant", "rob"):
            raise ValueError("raw must be 'quant' or 'rob'")

    def _torch_device(self):
        if self.device == "auto":
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
        return torch.device(self.device)

    def _encode_X(self, X):
        return self.encoder_.transform(np.asarray(X, dtype=np.float64))

    def _task_name(self):
        raise NotImplementedError

    def _num_outputs(self):
        raise NotImplementedError

    def _mlp_prediction(self, model, z, batch: int = 1024):
        outs = []
        model.eval()
        with torch.no_grad():
            for i in range(0, len(z), batch):
                h = model.head(model.hidden(z[i:i + batch]))
                outs.append(h)
        return torch.cat(outs, dim=0)

    def _memory_probs(self, hq_norm, batch: int = 512):
        keys = self.memory_keys_
        n_keys = keys.shape[0]
        k = min(self._memory_k_, n_keys)
        vals = []
        for i in range(0, len(hq_norm), batch):
            q = hq_norm[i:i + batch]
            sim = (q @ keys.T) / self.memory_temp
            tv, ti = torch.topk(sim, k, dim=1)
            w = torch.softmax(tv, dim=1)
            if self._task_name() == "classification":
                yk = self.memory_y_idx_[ti]
                counts = torch.zeros((len(q), self.n_classes_), device=q.device, dtype=torch.float32)
                for c in range(self.n_classes_):
                    counts[:, c] = (w * (yk == c).float()).sum(dim=1)
                beta = self.memory_beta
                P = (counts + beta / self.n_classes_) / (1.0 + beta)
                vals.append(P)
            else:
                pred = (self.memory_y_raw_[ti] * w).sum(dim=1)
                vals.append(pred[:, None])
        return torch.cat(vals, dim=0)

    def _combine(self, p_mlp, p_mem):
        a = float(self.blend_alpha_)
        if self._task_name() == "regression":
            return a * p_mlp + (1.0 - a) * p_mem
        lp = torch.log(torch.clamp(p_mlp, 1e-12, 1.0))
        lm = torch.log(torch.clamp(p_mem, 1e-12, 1.0))
        out = torch.exp(a * lp + (1.0 - a) * lm)
        return out / torch.clamp(out.sum(dim=1, keepdim=True), 1e-12, 1.0)

    def _prepare_targets(self, y):
        task = self._task_name()
        if task == "regression":
            y = np.asarray(y, dtype=np.float64)
            self.y_mean_ = float(np.mean(y))
            self.y_std_ = float(np.std(y) + 1e-12)
            yt = ((y - self.y_mean_) / self.y_std_).astype(np.float32)
            return torch.tensor(yt, device=self.torch_device_)[:, None]
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.n_classes_ = len(self.classes_)
        y_idx = np.searchsorted(self.classes_, y).astype(np.int64)
        self.memory_y_idx_source_ = y_idx
        return torch.tensor(y_idx, dtype=torch.long, device=self.torch_device_)

    def _fit_linear(self, X, y, eval_set=None):
        from sklearn.linear_model import LogisticRegression, Ridge
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        self.mu_ = X.mean(axis=0)
        self.sd_ = X.std(axis=0)
        self.sd_[self.sd_ < 1e-12] = 1.0
        Z = (X - self.mu_) / self.sd_
        task = self._task_name()
        if task == "regression":
            y = np.asarray(y, dtype=np.float64)
            alphas = (0.1, 1.0, 10.0, 100.0)
            self.linear_models_ = [Ridge(alpha=a).fit(Z, y) for a in alphas]
        else:
            y = np.asarray(y)
            self.classes_ = np.unique(y)
            self.n_classes_ = len(self.classes_)
            if self.n_classes_ == 2:
                alphas = (0.1, 0.3, 1.0, 3.0)
            else:
                alphas = (0.03, 0.09, 0.2)
            self.linear_models_ = [
                LogisticRegression(C=1.0 / a, max_iter=2000).fit(Z, y)
                for a in alphas
            ]
        self.best_epoch_ = 0
        self.epochs_ = 0
        self.blend_alpha_ = 1.0
        self.history_ = {"val": []}
        if eval_set is not None:
            Xv, yv = eval_set
            p = self._predict_linear(Xv)
            self.best_val_metric_ = float(_metric(task, np.asarray(yv), p))
            self.history_["val"] = [self.best_val_metric_]
        else:
            self.best_val_metric_ = None
        return self

    def _predict_linear(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        Z = (X - self.mu_) / self.sd_
        if self._task_name() == "regression":
            return np.mean([m.predict(Z) for m in self.linear_models_], axis=0)
        return np.mean([m.predict_proba(Z) for m in self.linear_models_], axis=0)

    def fit(self, X, y, eval_set=None):
        if self.linear_path:
            return self._fit_linear(X, y, eval_set=eval_set)
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        self.torch_device_ = self._torch_device()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.encoder_ = PiecewiseLinearEncoder(
            n_bins=self.n_bins, raw=self.raw, add_ple=True,
            fill_unique=self.fill_unique).fit(X)
        Ztr = torch.tensor(self.encoder_.transform(X), device=self.torch_device_)
        ytr_t = self._prepare_targets(y)
        n = len(X)
        if self._task_name() == "regression":
            y_raw_t = torch.tensor(np.asarray(y, dtype=np.float32), device=self.torch_device_)
        else:
            y_idx_t = ytr_t.long()
        task = self._task_name()
        if task == "classification":
            dout = self.n_classes_
            if self.label_smoothing is None:
                ls = 0.02 if self.n_classes_ == 2 else 0.0
            else:
                ls = float(self.label_smoothing)
        else:
            dout = 1
            ls = 0.0
        if self.memory_k is None:
            self._memory_k_ = min(50, max(5, int(math.sqrt(n))))
        else:
            self._memory_k_ = int(self.memory_k)
        bs = int(self.batch_size) if self.batch_size else min(256, max(32, n // 16))
        model = _SplineMLP(self.encoder_.out_dim_, dout, self.hidden, self.n_layers,
                           self.dropout, self.residual).to(self.torch_device_)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs, eta_min=self.lr * 0.02)
        eval_X = eval_y = None
        if eval_set is not None:
            eval_X, eval_y = eval_set
            eval_X = np.asarray(eval_X, dtype=np.float64)
            if eval_X.ndim == 1:
                eval_X = eval_X[:, None]
            Zev = torch.tensor(self.encoder_.transform(eval_X), device=self.torch_device_)
            eval_y_arr = np.asarray(eval_y)
        best_metric = float("inf")
        best_state = None
        best_epoch = self.epochs
        history = []
        n_train_epochs = self.epochs
        if eval_set is None and self.stop_epoch is not None:
            n_train_epochs = min(self.epochs, max(1, self.stop_epoch))
        for ep in range(n_train_epochs):
            model.train()
            perm = torch.randperm(n, device=self.torch_device_)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                h = model(Ztr[idx])
                if task == "regression":
                    if self.huber_delta is not None:
                        loss = F.huber_loss(h, ytr_t[idx], delta=self.huber_delta)
                    else:
                        loss = F.mse_loss(h, ytr_t[idx])
                else:
                    loss = F.cross_entropy(h, ytr_t[idx], label_smoothing=ls)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
            check = eval_set is not None and ((ep + 1) % 10 == 0 or ep == n_train_epochs - 1)
            if check:
                out = self._mlp_prediction(model, Zev)
                if task == "regression":
                    p_mlp = out[:, 0].cpu().numpy() * self.y_std_ + self.y_mean_
                else:
                    p_mlp = torch.softmax(out, dim=1).cpu().numpy()
                met = _metric(task, eval_y_arr, p_mlp)
                history.append(float(met))
                if met < best_metric:
                    best_metric = met
                    best_epoch = ep + 1
                    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if eval_set is not None and best_state is not None:
            model.load_state_dict(best_state)
        self.epochs_ = int(best_epoch if eval_set is not None else n_train_epochs)
        self.best_epoch_ = self.epochs_
        self.history_ = {"val": history}
        model.eval()
        with torch.no_grad():
            htr = model.hidden(Ztr)
            htr_norm = F.normalize(htr, dim=1)
        self.memory_keys_ = htr_norm
        if task == "regression":
            self.memory_y_raw_ = y_raw_t
        else:
            self.memory_y_idx_ = y_idx_t
        self.blend_alpha_ = float(self.blend_alpha)
        if eval_set is not None:
            out_ev = self._mlp_prediction(model, Zev)
            if task == "regression":
                p_mlp = out_ev[:, 0].cpu().numpy() * self.y_std_ + self.y_mean_
            else:
                p_mlp = torch.softmax(out_ev, dim=1).cpu().numpy()
            with torch.no_grad():
                hev = F.normalize(model.hidden(Zev), dim=1)
                p_mem = self._memory_probs(hev)
                if task == "regression":
                    p_mem_np = p_mem[:, 0].cpu().numpy()
                else:
                    p_mem_np = p_mem.cpu().numpy()
            best_alpha = 1.0
            best_val = _metric(task, eval_y_arr, p_mlp)
            for a in np.linspace(0.0, 1.0, 21):
                if task == "regression":
                    comb = a * p_mlp + (1.0 - a) * p_mem_np
                else:
                    comb = np.exp(a * np.log(np.clip(p_mlp, 1e-12, 1.0)) +
                                  (1.0 - a) * np.log(np.clip(p_mem_np, 1e-12, 1.0)))
                    comb = comb / comb.sum(axis=1, keepdims=True)
                m = _metric(task, eval_y_arr, comb)
                if m < best_val:
                    best_val = m
                    best_alpha = float(a)
            self.blend_alpha_ = best_alpha
            self.best_val_metric_ = float(best_val)
        else:
            self.best_val_metric_ = None
        self.model_ = model
        return self

    def _predict_parts(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim == 1:
            X = X[:, None]
        Z = torch.tensor(self.encoder_.transform(X), device=self.torch_device_)
        self.model_.eval()
        outs_p = []
        outs_m = []
        batch = 512
        with torch.no_grad():
            for i in range(0, len(Z), batch):
                zb = Z[i:i + batch]
                h = self.model_.hidden(zb)
                logits = self.model_.head(h)
                if self._task_name() == "regression":
                    pred = logits[:, 0] * self.y_std_ + self.y_mean_
                    outs_p.append(pred[:, None])
                else:
                    outs_p.append(torch.softmax(logits, dim=1))
                if self.blend_alpha_ < 1.0:
                    hn = F.normalize(h, dim=1)
                    outs_m.append(self._memory_probs(hn))
        p_mlp = torch.cat(outs_p, dim=0)
        if self.blend_alpha_ < 1.0 and outs_m:
            p_mem = torch.cat(outs_m, dim=0)
            return self._combine(p_mlp, p_mem)
        return p_mlp


class VarenikClassifier(_VarenikBase):
    'Memory-augmented spline-encoded classifier.'

    def _task_name(self):
        return "classification"

    def _num_outputs(self):
        return 2

    def predict_proba(self, X):
        if self.linear_path:
            return self._predict_linear(X)
        return self._predict_parts(X).cpu().numpy()

    def predict(self, X):
        P = self.predict_proba(X)
        return self.classes_[np.argmax(P, axis=1)]


class VarenikRegressor(_VarenikBase):
    'Memory-augmented spline-encoded regressor.'

    def _task_name(self):
        return "regression"

    def _num_outputs(self):
        return 1

    def predict(self, X):
        if self.linear_path:
            return self._predict_linear(X)
        return self._predict_parts(X)[:, 0].cpu().numpy()

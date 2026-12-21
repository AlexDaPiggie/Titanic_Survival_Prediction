"""PyTorch Tabular Residual MLP with Cosine Annealing, Label Smoothing, and SWA.

Designed for tiny tabular datasets (~891 rows): compact width, LayerNorm,
Dropout, weight decay, and stochastic weight averaging over the final epochs.
"""

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin

from titanic.config import SEED


class _ResBlock(nn.Module):
    def __init__(self, width, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(width, width),
        )

    def forward(self, x):
        return x + self.net(x)


class _TabularResNet(nn.Module):
    def __init__(self, in_dim, width=64, dropout=0.25):
        super().__init__()
        self.head = nn.Linear(in_dim, width)
        self.block1 = _ResBlock(width, dropout)
        self.block2 = _ResBlock(width, dropout)
        self.out = nn.Sequential(
            nn.LayerNorm(width),
            nn.SiLU(),
            nn.Linear(width, 1),
        )

    def forward(self, x):
        h = self.head(x)
        h = self.block1(h)
        h = self.block2(h)
        return self.out(h).squeeze(-1)


class TabularResMLP(ClassifierMixin, BaseEstimator):
    """Sklearn-compatible PyTorch Residual MLP for tabular binary classification."""

    def __init__(
        self,
        width=64,
        dropout=0.25,
        lr=3e-3,
        weight_decay=1e-2,
        epochs=60,
        swa_epochs=15,
        batch_size=64,
        label_smoothing=0.03,
        random_state=SEED,
    ):
        self.width = width
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.swa_epochs = swa_epochs
        self.batch_size = batch_size
        self.label_smoothing = label_smoothing
        self.random_state = random_state

    @staticmethod
    def _to_float_array(X):
        arr = X.to_numpy(dtype=np.float32) if hasattr(X, "to_numpy") else np.asarray(X, dtype=np.float32)
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    def fit(self, X, y):
        torch.set_num_threads(1)
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))

        X_arr = self._to_float_array(X)
        y_arr = np.asarray(y, dtype=np.float32)
        self.classes_ = np.array([0, 1])

        eps = float(self.label_smoothing)
        y_smooth = y_arr * (1.0 - eps) + 0.5 * eps

        model = _TabularResNet(X_arr.shape[1], width=self.width, dropout=self.dropout)
        opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, self.epochs))
        loss_fn = nn.BCEWithLogitsLoss()

        n = len(X_arr)
        rng = np.random.default_rng(self.random_state)
        swa_start = max(0, self.epochs - self.swa_epochs)
        swa_state = None
        swa_count = 0

        model.train()
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start:start + self.batch_size]
                xb = torch.from_numpy(X_arr[idx])
                yb = torch.from_numpy(y_smooth[idx])
                opt.zero_grad()
                logits = model(xb)
                loss = loss_fn(logits, yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()
            if ep >= swa_start:
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                if swa_state is None:
                    swa_state = state
                else:
                    for k in swa_state:
                        swa_state[k] += state[k]
                swa_count += 1

        if swa_state is not None and swa_count > 0:
            for k in swa_state:
                swa_state[k] /= float(swa_count)
            model.load_state_dict(swa_state)

        model.eval()
        self.model_ = model
        return self

    def predict_proba(self, X):
        X_arr = self._to_float_array(X)
        self.model_.eval()
        with torch.no_grad():
            logits = self.model_(torch.from_numpy(X_arr))
            p = torch.sigmoid(logits).cpu().numpy().astype(float)
        p = np.clip(p, 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

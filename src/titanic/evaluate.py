"""Repeated stratified CV with out-of-fold predictions."""

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

from titanic.config import SEED
from titanic.models import build_model


def make_cv(n_splits=5, n_repeats=3, seed=SEED):
    """Repeated stratified K-fold. Repeats cut the noise of one 891-row split."""
    return RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                   random_state=seed)


def cross_validate(model, X, y, cv=None):
    """Fit `model` on every fold and score the held-out part.

    Args:
        model: unfitted estimator with predict_proba.
        X: base-feature frame.
        y: labels.
        cv: splitter; defaults to make_cv().

    Returns:
        (scores, oof): scores is a dict of mean/std metrics over folds; oof is
        the out-of-fold survival probability per row, averaged over repeats.
    """
    cv = cv or make_cv()
    y = np.asarray(y)
    oof_sum = np.zeros(len(y))
    oof_cnt = np.zeros(len(y))
    acc, ll, auc = [], [], []
    t0 = time.perf_counter()
    for tr, va in cv.split(X, y):
        m = clone(model).fit(X.iloc[tr], y[tr])
        p = m.predict_proba(X.iloc[va])[:, 1]
        oof_sum[va] += p
        oof_cnt[va] += 1
        acc.append(accuracy_score(y[va], p >= 0.5))
        ll.append(log_loss(y[va], np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]))
        auc.append(roc_auc_score(y[va], p))
    scores = {
        "acc": np.mean(acc), "acc_std": np.std(acc),
        "logloss": np.mean(ll), "auc": np.mean(auc),
        "seconds": time.perf_counter() - t0,
    }
    return scores, oof_sum / np.maximum(oof_cnt, 1)


def leaderboard(names, X, y, cv=None, verbose=True):
    """Cross-validate several registry models.

    Returns:
        (table, oof): table sorted by accuracy; oof is a DataFrame of OOF
        probabilities with one column per model.
    """
    rows, oofs = [], {}
    for name in names:
        scores, oofs[name] = cross_validate(build_model(name), X, y, cv)
        rows.append({"model": name, **scores})
        if verbose:
            print(f"{name:<16} acc {scores['acc']:.4f} +/- {scores['acc_std']:.4f}"
                  f"  logloss {scores['logloss']:.4f}  ({scores['seconds']:.0f}s)")
    table = pd.DataFrame(rows).sort_values("acc", ascending=False).reset_index(drop=True)
    return table, pd.DataFrame(oofs)

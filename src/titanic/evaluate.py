"""Local validation: fixed CV splits, OOF predictions, paired comparisons.

Why it is built this way (see notebooks/04_validation.ipynb for the evidence):

* 10 folds, not 5. Group features need labelled group-mates. With 10 folds a
  validation row sees about as many labelled mates as a real test row does
  after fitting on all 891 (5 folds under-states it).
* The same splits for every run (fixed seed), so two runs can be compared row
  by row. A paired difference is far less noisy than two separate scores.
* Repeats only average out *split* noise. The bigger noise is that we have
  891 passengers. That is measured with a bootstrap over travel groups, not
  rows, because family members live or die together and are not independent.
"""

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedGroupKFold

from titanic.config import SEED

N_SPLITS = 10
N_REPEATS = 5
EPS = 1e-6


@dataclass(frozen=True)
class CVPlan:
    """A reproducible split recipe. Equal plans give identical splits."""

    n_splits: int = N_SPLITS
    n_repeats: int = N_REPEATS
    seed: int = SEED

    def strata(self, X, y):
        """Stratify on survival x women/boys so every fold has the same mix."""
        return np.array([
            f"{yi}_{wi}" for yi, wi in zip(np.asarray(y), X["wcg_member"].to_numpy())
        ])

    def splits(self, X, y):
        """List of (repeat, train_idx, valid_idx)."""
        cv = RepeatedStratifiedKFold(n_splits=self.n_splits, n_repeats=self.n_repeats,
                                     random_state=self.seed)
        return [(i // self.n_splits, tr, va)
                for i, (tr, va) in enumerate(cv.split(X, self.strata(X, y)))]


DEFAULT_PLAN = CVPlan()
# 3-fold holdout (33.3%) matches the real 418/1309 (31.9%) whole-family holdout rate.
SPLIT3_PLAN = CVPlan(n_splits=3, n_repeats=15, seed=SEED)
# Tuning uses other splits so the search cannot overfit the evaluation splits.
TUNING_PLAN = CVPlan(n_splits=10, n_repeats=2, seed=SEED + 1)


@dataclass
class CVResult:
    """OOF probabilities of one model under one plan.

    Attributes:
        name: model name.
        plan: the CVPlan used.
        oof: array (n_repeats, n_rows) of survival probabilities.
        seconds: wall time.
        metrics: filled by `summarize`.
    """

    name: str
    plan: CVPlan
    oof: np.ndarray
    seconds: float
    metrics: dict = field(default_factory=dict)

    def correct(self, y):
        """Per row: share of repeats in which the 0.5-threshold call was right."""
        return ((self.oof >= 0.5) == np.asarray(y)[None, :]).mean(axis=0)


def run_cv(model, X, y, plan=DEFAULT_PLAN, name="model"):
    """Fit a clone of `model` on every split and collect OOF probabilities."""
    y = np.asarray(y)
    oof = np.full((plan.n_repeats, len(y)), np.nan)
    t0 = time.perf_counter()
    for rep, tr, va in plan.splits(X, y):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[rep, va] = m.predict_proba(X.iloc[va])[:, 1]
    return CVResult(name, plan, oof, time.perf_counter() - t0)


def run_group_cv(model, X, y, n_splits=N_SPLITS, group_col="group_id"):
    """Evaluate unseen-group generalization via StratifiedGroupKFold.

    Keeps entire travel groups in either train or validation so no group-mate
    labels cross folds.

    Returns:
        tuple of (acc, logloss, oof_proba).
    """
    y = np.asarray(y)
    groups = X[group_col].to_numpy()
    sgkf = StratifiedGroupKFold(n_splits=n_splits)
    oof = np.full(len(y), np.nan, dtype=float)
    for tr, va in sgkf.split(X, y, groups):
        m = clone(model).fit(X.iloc[tr], y[tr])
        oof[va] = m.predict_proba(X.iloc[va])[:, 1]
    p = np.clip(oof, EPS, 1.0 - EPS)
    acc = float(((p >= 0.5) == y).mean())
    ll = float(log_loss(y, p, labels=[0, 1]))
    return acc, ll, oof


def ship_cv_score(oof_10x5, oof_sgkf, X, y, plan=DEFAULT_PLAN, test_frac=418.0 / 1309.0):
    """Size-weighted Law-of-Total-Probability ShipCV computed 100% on train.csv.

    Under a random (1 - q, q) row split of the 1309-passenger ship (q = 418/1309),
    a passenger in a travel group of total size k has zero labelled group-mates
    with probability p_unseen(k) = q^(k - 1). Weighting each row's KnownGrp
    10x5 accuracy by 1 - p_unseen(k) and its leak-impossible SGKF10 unseen-group
    accuracy by p_unseen(k) yields an honest local estimate of test generalization.
    """
    y_arr = np.asarray(y, dtype=int)
    oof10 = np.asarray(oof_10x5, dtype=float)
    if oof10.ndim == 1:
        oof10 = oof10[None, :]
    oofsg = np.asarray(oof_sgkf, dtype=float)

    has_mate = np.zeros((plan.n_repeats, len(y_arr)), dtype=bool)
    for rep, tr_i, va_i in plan.splits(X, y_arr):
        if rep >= len(oof10):
            break
        tr_g = set(X.iloc[tr_i]["group_id"])
        has_mate[rep, va_i] = X.iloc[va_i]["group_id"].isin(tr_g).to_numpy()

    hm_slice = has_mate[: len(oof10)]
    c10 = (oof10 >= 0.5) == y_arr[None, :]
    c10_row = c10.mean(axis=0)
    csg_row = ((oofsg >= 0.5) == y_arr).astype(float)
    hm_any = hm_slice.mean(axis=0) > 0.5

    gsize = X["group_size"].to_numpy(dtype=float)
    p_unseen = float(test_frac) ** np.maximum(gsize - 1.0, 0.0)
    p_known = 1.0 - p_unseen
    row_exp = np.where(hm_any, p_known * c10_row + p_unseen * csg_row, csg_row)

    return {
        "ship_cv": float(row_exp.mean()),
        "cv_10x5": float(c10.mean()),
        "known_grp_acc": float(c10[hm_slice].mean()) if hm_slice.any() else float("nan"),
        "sgkf10_acc": float(csg_row.mean()),
    }


def _group_bootstrap(values, groups, n_boot=2000, seed=SEED):
    """Bootstrap the row-mean of `values`, resampling whole groups.

    Returns:
        Array of n_boot bootstrap means.
    """
    codes, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inv, weights=values, minlength=len(codes))
    counts = np.bincount(inv, minlength=len(codes)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(codes), size=(n_boot, len(codes)))
    return sums[pick].sum(axis=1) / counts[pick].sum(axis=1)


def summarize(res, y, groups):
    """Score a CVResult. Stores and returns the metrics dict.

    acc: mean over repeats of full-OOF accuracy (what one fit would score).
    acc_split_sd: spread across repeats (split luck only).
    acc_se: standard error from a group bootstrap (sample-size noise; the
        number to keep in mind when reading any accuracy).
    """
    y = np.asarray(y)
    p = np.clip(res.oof, EPS, 1 - EPS)
    acc_rep = ((p >= 0.5) == y).mean(axis=1)
    pm = p.mean(axis=0)
    boot = _group_bootstrap(res.correct(y), groups)
    res.metrics = {
        "acc": float(acc_rep.mean()),
        "acc_split_sd": float(acc_rep.std()),
        "acc_se": float(boot.std()),
        "logloss": float(np.mean([log_loss(y, r, labels=[0, 1]) for r in p])),
        "brier": float(np.mean((p - y) ** 2)),
        "auc": float(roc_auc_score(y, pm)),
        "pred_rate": float((p >= 0.5).mean()),
        "seconds": res.seconds,
    }
    return res.metrics


def compare(a, b, y, groups, n_boot=2000):
    """Paired comparison of two CVResults on the same rows.

    Args:
        a, b: CVResults (must use the same plan).
        y: labels.
        groups: travel-group id per row, for the cluster bootstrap.

    Returns:
        dict with diff (acc a - acc b), 95% CI, share of bootstrap draws where
        a is better, logloss diff, and how many rows they disagree on.
    """
    if a.plan != b.plan:
        raise ValueError(f"different CV plans: {a.plan} vs {b.plan}")
    y = np.asarray(y)
    d = a.correct(y) - b.correct(y)
    boot = _group_bootstrap(d, groups, n_boot)
    pa, pb = np.clip(a.oof, EPS, 1 - EPS), np.clip(b.oof, EPS, 1 - EPS)
    ll_row = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p)).mean(axis=0)
    ll_d = ll_row(pa) - ll_row(pb)
    ll_boot = _group_bootstrap(ll_d, groups, n_boot)
    disagree = np.abs(d) > 0
    return {
        "a": a.name, "b": b.name,
        "acc_diff": float(d.mean()),
        "ci_low": float(np.percentile(boot, 2.5)),
        "ci_high": float(np.percentile(boot, 97.5)),
        "p_a_better": float((boot > 0).mean()),
        "logloss_diff": float(ll_d.mean()),
        "logloss_ci": (float(np.percentile(ll_boot, 2.5)), float(np.percentile(ll_boot, 97.5))),
        "rows_disagree": int(disagree.sum()),
        "a_right_when_disagree": float(np.clip(d[disagree], 0, None).sum()),
        "b_right_when_disagree": float(np.clip(-d[disagree], 0, None).sum()),
    }


def segments(res, y, X, by=("title", "Pclass")):
    """OOF accuracy per segment, to see where a model wins or loses."""
    df = X[list(by)].copy()
    df["correct"] = res.correct(y)
    df["pred_survive"] = (res.oof >= 0.5).mean(axis=0)
    df["Survived"] = np.asarray(y)
    return (df.groupby(list(by))
              .agg(n=("correct", "size"), acc=("correct", "mean"),
                   survived=("Survived", "mean"), pred_survive=("pred_survive", "mean"))
              .round(3))


def leaderboard(results, y, groups):
    """Table of summarized results, best accuracy first."""
    rows = []
    for r in results:
        if not r.metrics:
            summarize(r, y, groups)
        rows.append({"model": r.name, **r.metrics})
    return pd.DataFrame(rows).sort_values("acc", ascending=False).reset_index(drop=True)


def group_coverage(X, y, X_test, plan=DEFAULT_PLAN):
    """Labelled-group-mate coverage in CV folds versus the real test set.

    Returns:
        DataFrame with, per (title, Pclass) segment: test rows, test rows that
        have no labelled women/boys in their group, and how many CV validation
        rows (first repeat) were in that same no-labelled-mates situation. A
        segment with many such test rows but few CV rows is a blind spot: CV
        cannot tell how a model handles it.
    """
    from titanic.encoders import GroupSurvivalEncoder

    y = np.asarray(y)
    cv_n = np.zeros(len(y))
    for rep, tr, va in plan.splits(X, y):
        if rep:
            break
        enc = GroupSurvivalEncoder().fit(X.iloc[tr], y[tr])
        cv_n[va] = enc.transform(X.iloc[va])["wcg_n"]
    test_n = GroupSurvivalEncoder().fit(X, y).transform(X_test)["wcg_n"].to_numpy()
    key = ["title", "Pclass"]
    cv = X[key].assign(cv_unknown=cv_n == 0).groupby(key)["cv_unknown"].sum()
    te = X_test[key].assign(test_unknown=test_n == 0).groupby(key)["test_unknown"].agg(["size", "sum"])
    out = te.rename(columns={"size": "test_rows", "sum": "test_unknown"}).join(cv).fillna(0)
    out["cv_unknown"] = out["cv_unknown"].astype(int)
    out["blind_spot"] = (out["test_unknown"] >= 3) & (out["cv_unknown"] < 10)
    return out

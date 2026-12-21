"""v9 WCG + Deotte 5-Framework P3_Fem_noWCG Multi-Swarm + Adult-Male Gate.

Trains a 5-framework ensemble (XGBoost, RandomForest, ExtraTrees, CatBoost,
LightGBM) exclusively on Pclass 3 females using 10 clean physical features,
blends it with the v7_forest6_swarm backbone via 5-algorithm Multi-Swarm weights
and inner-CV alpha selection on P3_Fem_noWCG rows, protects Pclass 1/2 women,
and gates all adult males (Mr + Rare) plus non-unanimous Pclass 3 boys at 0.58.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from titanic.config import SEED
from titanic.evaluate import EPS
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import apply_v6_rail
from titanic.v7_mega import fit_v7_mega_swarm
from titanic.v8_mega import _blend_p3f, _joint_objective


V9_P3F_MODELS = ("p3f_xgb", "p3f_rf", "p3f_et", "p3f_cat", "p3f_lgb")


def build_p3f_features(raw_tr, raw_un, X_tr, X_un):
    """Build 10 clean target-free physical features as contiguous float64 arrays."""
    d_tr = raw_tr.drop(columns=["Survived"], errors="ignore").reset_index(drop=True)
    d_un = raw_un.drop(columns=["Survived"], errors="ignore").reset_index(drop=True)
    x_tr = X_tr.reset_index(drop=True)
    x_un = X_un.reset_index(drop=True)

    age_med = float(d_tr["Age"].median())
    fare_med = float(d_tr["Fare"].median())

    def _mat(df, xdf):
        tc = np.asarray(xdf["ticket_size"].to_numpy(float), dtype=np.float64)
        fare = np.asarray(df["Fare"].fillna(fare_med).to_numpy(float), dtype=np.float64)
        fpp = fare / np.maximum(tc, 1.0)
        fam = np.asarray((df["SibSp"] + df["Parch"] + 1).to_numpy(float), dtype=np.float64)
        emb = df["Embarked"].fillna("S")
        cols = [
            fpp,
            tc,
            fam,
            (emb == "S").to_numpy(float),
            (emb == "Q").to_numpy(float),
            (emb == "C").to_numpy(float),
            fare,
            df["Age"].fillna(age_med).to_numpy(float),
            df["Age"].isna().to_numpy(float),
            (xdf["title"] == "Mrs").to_numpy(float),
        ]
        return np.ascontiguousarray(np.column_stack(cols), dtype=np.float64)

    return _mat(d_tr, x_tr), _mat(d_un, x_un)


def build_p3f_zoo(seed=SEED, n_jobs=1):
    """Return 5 (name, estimator) tuples across XGB, RF, ET, CatBoost, LightGBM."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        (
            "p3f_xgb",
            XGBClassifier(
                n_estimators=100, max_depth=3, learning_rate=0.04,
                subsample=0.8, colsample_bytree=0.8, min_child_weight=3,
                reg_lambda=4.0, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "p3f_rf",
            RandomForestClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=5,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "p3f_et",
            ExtraTreesClassifier(
                n_estimators=200, max_depth=4, min_samples_leaf=5,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "p3f_cat",
            CatBoostClassifier(
                iterations=160, depth=3, learning_rate=0.03, l2_leaf_reg=6.0,
                verbose=False, allow_writing_files=False,
                thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "p3f_lgb",
            LGBMClassifier(
                n_estimators=100, num_leaves=6, max_depth=3, learning_rate=0.04,
                min_child_samples=10, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=4.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
    ]


def fit_p3f_swarm_weights(P_tr, y_tr, max_weight=0.35, l2_reg=0.04, fast=False, seed=SEED):
    """Fit 5-algorithm Multi-Swarm weights over P3_Fem specialist predictions."""
    fit = fit_v7_mega_swarm(
        np.ascontiguousarray(P_tr, dtype=np.float64),
        np.ascontiguousarray(y_tr, dtype=np.float64),
        mode="prob",
        max_weight=max_weight,
        l2_reg=l2_reg,
        fast=fast,
        seed=seed,
    )
    return fit["weights"]


def apply_v9_gate(probs, df, rail_die, rail_live, thr_male=0.58, thr_p3b=0.58):
    """Apply WCG rail, P1/2 female protection, and 0.58 male/P3-boy gate.

    Returns (p_gated, pred_binary) where [0.50, thr) on gated males and
    non-unanimous Pclass 3 boys is smoothly mapped into [0.45, 0.499].
    """
    p = apply_v6_rail(probs, rail_die, rail_live)
    rd = np.asarray(rail_die, dtype=bool)
    rl = np.asarray(rail_live, dtype=bool)

    prot_fem = (df["Pclass"].to_numpy() <= 2) & (df["is_female"].to_numpy() == 1) & (~rd)
    p = np.where(prot_fem, np.maximum(p, 0.55), p)

    mask_male = (df["wcg_member"].to_numpy() == 0)
    mask_p3b = ((df["Pclass"].to_numpy() == 3) & (df["title"].to_numpy() == "Master")) & (~rl) & (~rd)

    def _remap(arr, mask, thr):
        band = mask & (arr >= 0.50) & (arr < thr)
        span = max(float(thr) - 0.50, 1e-6)
        remapped = 0.45 + 0.049 * ((arr - 0.50) / span)
        return np.where(band, remapped, arr)

    p = _remap(p, mask_male, thr_male)
    p = _remap(p, mask_p3b, thr_p3b)
    return p, (p >= 0.50).astype(int)


def nested_v9_p3f_swarm_cv(
    P_p3f_reps,
    oof_v7_reps,
    y,
    X,
    wc_reps,
    rd_reps,
    rl_reps,
    alphas=(0.50, 0.75, 1.00),
    thr_male=0.58,
    thr_p3b=0.58,
    max_weight=0.35,
    l2_reg=0.04,
    fast=False,
    seed=SEED,
):
    """Strict 5-fold group-nested CV combining v7 backbone with P3F Multi-Swarm."""
    y_np = np.ascontiguousarray(y, dtype=np.int64)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)
    n_models, n_reps, n_rows = P_p3f_reps.shape
    dummy = np.zeros((n_rows, 1), dtype=np.float64)

    P_mean = P_p3f_reps.mean(axis=1)
    if oof_v7_reps.ndim == 2:
        v7_reps = oof_v7_reps
        v7_mean = oof_v7_reps.mean(axis=0)
    else:
        raise ValueError("oof_v7_reps must have shape (n_reps, n_rows)")

    p3f_mask = ((X["Pclass"].to_numpy() == 3) & (X["is_female"].to_numpy() == 1))
    oof_reps = np.zeros((n_reps, n_rows), dtype=np.float64)
    chosen_alphas = []
    sgkf5 = StratifiedGroupKFold(n_splits=5)

    for fi, (tr_i, va_i) in enumerate(sgkf5.split(dummy, y_np, groups)):
        tr_p3f = tr_i[p3f_mask[tr_i]]
        w = fit_p3f_swarm_weights(
            P_mean[:, tr_p3f], y_np[tr_p3f],
            max_weight=max_weight, l2_reg=l2_reg, fast=fast, seed=seed + 37 * fi,
        )

        p_spec_tr = pool_predictions(P_mean[:, tr_i], w, mode="prob")
        wc_tr_m = wc_reps.mean(axis=0)[tr_i]
        rd_tr_m = rd_reps.mean(axis=0)[tr_i] >= 0.5
        rl_tr_m = rl_reps.mean(axis=0)[tr_i] >= 0.5
        X_tr_sub = X.iloc[tr_i]

        best_alpha = float(alphas[0])
        best_obj = np.inf
        for al in alphas:
            p_bl = _blend_p3f(v7_mean[tr_i], p_spec_tr, X_tr_sub, wc_tr_m, rd_tr_m, rl_tr_m, al)
            p_g, _ = apply_v9_gate(p_bl, X_tr_sub, rd_tr_m, rl_tr_m, thr_male=thr_male, thr_p3b=thr_p3b)
            sc = _joint_objective(y_np[tr_i], p_g)
            if sc < best_obj:
                best_obj = sc
                best_alpha = float(al)
        chosen_alphas.append(best_alpha)

        X_va = X.iloc[va_i]
        for r in range(n_reps):
            p_spec_va = pool_predictions(P_p3f_reps[:, r, va_i], w, mode="prob")
            p_bl = _blend_p3f(
                v7_reps[r, va_i], p_spec_va, X_va,
                wc_reps[r, va_i], rd_reps[r, va_i], rl_reps[r, va_i], best_alpha,
            )
            oof_reps[r, va_i], _ = apply_v9_gate(
                p_bl, X_va, rd_reps[r, va_i], rl_reps[r, va_i], thr_male=thr_male, thr_p3b=thr_p3b
            )

    full_w = fit_p3f_swarm_weights(
        P_mean[:, p3f_mask], y_np[p3f_mask],
        max_weight=max_weight, l2_reg=l2_reg, fast=fast, seed=seed,
    )
    full_alpha = float(np.median(chosen_alphas))

    p_avg = oof_reps.mean(axis=0)
    metrics = {
        "joint_obj": _joint_objective(y_np, p_avg),
        "rep_cv3x15_acc": float(np.mean([accuracy_score(y_np, oof_reps[r] >= 0.50) for r in range(n_reps)])),
        "mean_oof_acc": float(accuracy_score(y_np, p_avg >= 0.50)),
        "ll": float(log_loss(y_np, np.clip(p_avg, EPS, 1.0 - EPS))),
        "brier": float(brier_score_loss(y_np, p_avg)),
        "alpha": full_alpha,
        "fold_alphas": chosen_alphas,
    }
    return oof_reps, full_w, full_alpha, metrics

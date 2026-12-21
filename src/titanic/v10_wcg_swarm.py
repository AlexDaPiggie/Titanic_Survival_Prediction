"""v10 WCG-Clean View T + Konstantin View K Multi-Swarm.

Fixes dead adult-Mr poisoning inside Gunes View T by computing SurviveRate
medians strictly from WCG members (females and Master boys) in the training
fold, while keeping full-cohort monotonic quantile bins and (RawTitle, Pclass)
age imputation. Combines WCG-clean View T (W10/W10s) with Konstantin's
orthogonal 6-feature View K across RF, ExtraTrees, CatBoost, and LightGBM
using a 5-algorithm Multi-Swarm under strict 5-fold group-nested CV.
"""

import string

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from titanic.config import SEED
from titanic.evaluate import EPS
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import _proper_loss, build_v6_views
from titanic.v7_mega import _build_view_k, fit_v7_forest6_swarm
from titanic.v9_specialist import apply_v9_gate


def _build_view_w10(raw_tr, y_tr, raw_un, clip_mr=True, shared_scaler=False):
    """Build WCG-clean View T matrix computing SurviveRate strictly from WCG rows."""
    d_tr = raw_tr.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    d_tr["Survived"] = np.asarray(y_tr, dtype=float)
    d_un = raw_un.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    all_df = pd.concat([d_tr, d_un], axis=0).reset_index(drop=True)

    all_df["Embarked"] = all_df["Embarked"].fillna(all_df["Embarked"].mode()[0])
    fare_med_pe = all_df.groupby(["Pclass", "Embarked"])["Fare"].transform("median")
    all_df["Fare"] = all_df["Fare"].fillna(fare_med_pe).fillna(all_df["Fare"].median())
    all_df["RawTitle"] = all_df["Name"].apply(lambda x: x.split(",")[1].split(".")[0].strip())

    tp_med = all_df.groupby(["RawTitle", "Pclass"])["Age"].transform("median")
    sp_med = all_df.groupby(["Sex", "Pclass"])["Age"].transform("median")
    all_df["Age"] = all_df["Age"].fillna(tp_med).fillna(sp_med).fillna(all_df["Age"].median())

    all_df["Cabin_Letter"] = all_df["Cabin"].apply(lambda s: s[0] if pd.notnull(s) else "Z")
    all_df["Cabin_Letter"] = (
        all_df["Cabin_Letter"]
        .replace(["A", "B", "C", "T"], "ABCT")
        .replace(["D", "E"], "DE")
        .replace(["F", "G"], "FG")
    )
    all_df["FareBin"] = pd.qcut(all_df["Fare"], q=13, labels=False, duplicates="drop").astype(float)
    all_df["AgeBin"] = pd.qcut(all_df["Age"], q=10, labels=False, duplicates="drop").astype(float)
    all_df["Accompany"] = all_df["SibSp"] + all_df["Parch"] + 1
    all_df["AccompanyBins"] = all_df["Accompany"].apply(
        lambda x: 1 if x == 1 else 2 if 1 < x < 5 else 3 if 4 < x < 7 else 4
    )
    all_df["TicketCount"] = all_df.groupby("Ticket")["Ticket"].transform("count").astype(float)
    all_df["Married"] = (all_df["RawTitle"] == "Mrs").astype(float)
    all_df["Title"] = (
        all_df["RawTitle"]
        .replace(["Mrs", "Miss", "Ms", "Mme", "Lady", "Mlle", "Dona"], "Miss/Mrs")
        .replace(
            ["Don", "Rev", "Dr", "Major", "Sir", "Col", "Capt", "Jonkheer", "the Countess"],
            "Royal/Profession",
        )
    )
    all_df["FamilyName"] = all_df["Name"].apply(
        lambda x: "".join(c for c in x.split("()")[0].split(",")[0] if c not in string.punctuation).strip()
    )

    n_tr = len(d_tr)
    a = all_df.iloc[:n_tr].copy()
    b = all_df.iloc[n_tr:].copy()

    # Compute SurviveRate strictly from WCG members (females and Master boys)
    src = a[(a["Sex"] == "female") | (a["RawTitle"] == "Master")]
    cf = set(src["FamilyName"].unique()) & set(b["FamilyName"].unique())
    ct = set(src["Ticket"].unique()) & set(b["Ticket"].unique())
    fg = src.groupby("FamilyName")[["Survived", "Accompany"]].median(numeric_only=True)
    tg = src.groupby("Ticket")[["Survived", "TicketCount"]].median(numeric_only=True)
    fsr = {idx: row["Survived"] for idx, row in fg.iterrows() if idx in cf and row["Accompany"] > 1}
    tsr = {idx: row["Survived"] for idx, row in tg.iterrows() if idx in ct and row["TicketCount"] > 1}
    ms = float(np.mean(y_tr))

    for df in (a, b):
        sr = 0.5 * (
            np.array([fsr.get(x, ms) for x in df["FamilyName"]], dtype=float)
            + np.array([tsr.get(x, ms) for x in df["Ticket"]], dtype=float)
        )
        sna = 0.5 * (
            np.array([1.0 if x in fsr else 0.0 for x in df["FamilyName"]], dtype=float)
            + np.array([1.0 if x in tsr else 0.0 for x in df["Ticket"]], dtype=float)
        )
        if clip_mr:
            over = (df["Title"] == "Mr").to_numpy() & (sr > ms)
            sr = np.where(over, ms, sr)
            sna = np.where(over, 0.0, sna)
        df["SurviveRate"] = sr
        df["SurviveRate_NA"] = sna

    ohe_f = ["Pclass", "Sex", "Embarked", "Cabin_Letter", "AccompanyBins", "Title"]
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(all_df[ohe_f])
    a = pd.concat(
        [a, pd.DataFrame(enc.transform(a[ohe_f]), columns=enc.get_feature_names_out(ohe_f), index=a.index)],
        axis=1,
    )
    b = pd.concat(
        [b, pd.DataFrame(enc.transform(b[ohe_f]), columns=enc.get_feature_names_out(ohe_f), index=b.index)],
        axis=1,
    )
    drop_c = ohe_f + [
        "PassengerId", "Survived", "Name", "Age", "Fare",
        "SibSp", "Parch", "Ticket", "Cabin", "Accompany", "FamilyName", "RawTitle",
    ]
    cols = [c for c in a.columns if c not in drop_c]
    if shared_scaler:
        sc = StandardScaler().fit(a[cols])
        return np.ascontiguousarray(sc.transform(a[cols]), dtype=np.float64), np.ascontiguousarray(
            sc.transform(b[cols]), dtype=np.float64
        )
    return (
        np.ascontiguousarray(StandardScaler().fit_transform(a[cols]), dtype=np.float64),
        np.ascontiguousarray(StandardScaler().fit_transform(b[cols]), dtype=np.float64),
    )


def build_v10_views(raw_tr, y_tr, raw_un, X_tr, X_un):
    """Build W10 (per-split), W10s (shared scaler), View K, and WCG rail masks."""
    W10_tr, W10_un = _build_view_w10(raw_tr, y_tr, raw_un, clip_mr=True, shared_scaler=False)
    W10s_tr, W10s_un = _build_view_w10(raw_tr, y_tr, raw_un, clip_mr=True, shared_scaler=True)
    K_tr, K_un = _build_view_k(X_tr, y_tr, X_un)
    rd_un, rl_un = build_v6_views(X_tr, y_tr, X_un, p_drop=0.0)[10:]
    return (
        W10_tr,
        W10_un,
        W10s_tr,
        W10s_un,
        np.ascontiguousarray(K_tr, dtype=np.float64),
        np.ascontiguousarray(K_un, dtype=np.float64),
        rd_un,
        rl_un,
    )


def build_v10_zoo(seed=SEED, n_jobs=1):
    """Return 10 (name, view_key, estimator) tuples across W10, W10s, and K views."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier

    return [
        (
            "w10_rf_g7",
            "w10",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="gini", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "w10_rf_e7",
            "w10",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="entropy", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "w10s_rf_g7",
            "w10s",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="gini", random_state=seed + 2, n_jobs=n_jobs,
            ),
        ),
        (
            "w10_et_g7",
            "w10",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="gini", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "w10_et_e7",
            "w10",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="entropy", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "w10_cat",
            "w10",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.35, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "w10_lgb",
            "w10",
            LGBMClassifier(
                n_estimators=200, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=18, subsample=0.80, subsample_freq=1,
                colsample_bytree=0.70, reg_lambda=6.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "k_rf",
            "k",
            RandomForestClassifier(
                n_estimators=500, max_depth=5, min_samples_leaf=5,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "k_et",
            "k",
            ExtraTreesClassifier(
                n_estimators=500, max_depth=6, min_samples_leaf=5,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "k_cat",
            "k",
            CatBoostClassifier(
                iterations=250, depth=4, learning_rate=0.03, l2_leaf_reg=6.0,
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
    ]


def nested_v10_swarm_cv(
    P_reps,
    y,
    X,
    rd_reps,
    rl_reps,
    mode="logit",
    max_weight=0.25,
    l2_reg=0.04,
    thr_male=0.58,
    thr_p3b=0.58,
    fast=False,
    seed=SEED,
):
    """Strict 5-fold group-nested CV over W10/K models using 5-algo Multi-Swarm."""
    y_np = np.ascontiguousarray(y, dtype=np.int64)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)
    _, n_reps, n_rows = P_reps.shape
    P_mean = P_reps.mean(axis=1)
    dummy = np.zeros((n_rows, 1), dtype=np.float64)

    oof_reps = np.zeros((n_reps, n_rows), dtype=np.float64)
    sgkf5 = StratifiedGroupKFold(n_splits=5)

    for fi, (tr_i, va_i) in enumerate(sgkf5.split(dummy, y_np, groups)):
        fit = fit_v7_forest6_swarm(
            P_mean[:, tr_i], y_np[tr_i], mode=mode, max_weight=max_weight,
            l2_reg=l2_reg, fast=fast, seed=seed + 37 * fi,
        )
        w = fit["weights"]
        X_va = X.iloc[va_i]
        for r in range(n_reps):
            p_r = pool_predictions(P_reps[:, r, va_i], w, mode=mode)
            oof_reps[r, va_i], _ = apply_v9_gate(
                p_r, X_va, rd_reps[r, va_i], rl_reps[r, va_i],
                thr_male=thr_male, thr_p3b=thr_p3b,
            )

    full_fit = fit_v7_forest6_swarm(
        P_mean, y_np, mode=mode, max_weight=max_weight, l2_reg=l2_reg, fast=fast, seed=seed
    )

    p_avg = oof_reps.mean(axis=0)
    err_s = float(
        np.mean(
            y_np * (1.0 - expit((p_avg - 0.5) / 0.04))
            + (1.0 - y_np) * expit((p_avg - 0.5) / 0.04)
        )
    )
    joint_obj = 0.55 * _proper_loss(y_np, p_avg) + 0.45 * err_s
    metrics = {
        "mode": mode,
        "joint_obj": float(joint_obj),
        "rep_cv3x15_acc": float(np.mean([accuracy_score(y_np, oof_reps[r] >= 0.50) for r in range(n_reps)])),
        "mean_oof_acc": float(accuracy_score(y_np, p_avg >= 0.50)),
        "ll": float(log_loss(y_np, np.clip(p_avg, EPS, 1.0 - EPS))),
        "brier": float(brier_score_loss(y_np, p_avg)),
    }
    return oof_reps, full_fit["weights"], metrics

"""v8 Titanic Mega-Swarm: Fixed aligned View T + View K + P3_Fem_noWCG specialist.

Fixes four structural bugs in View T from v7:
1. Monotonic numeric quantile bins (pd.qcut with labels=False on combined df)
   instead of alphabetical LabelEncoder on Interval strings.
2. Age imputation by (RawTitle, Pclass) -> (Sex, Pclass) -> global median plus
   Age_NA indicator, preserving young Master ages instead of adult medians.
3. Per-person fare quantile feature (FarePPBin = Fare / TicketCount).
4. Union-Find group_id overlap survival rate (gsr) averaged with FamilyName
   (fsr) and Ticket (tsr) strictly from training labels inside each fold.

Also fixes XGBoost/LightGBM double feature subsampling and evaluates a clean
P3_Fem_noWCG specialist (RF + CatBoost on 10 physical features) whose blend
weight alpha is selected strictly inside inner CV folds.
"""

import string

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from titanic.config import SEED
from titanic.evaluate import EPS
from titanic.neural import TabularResMLP
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import _proper_loss, apply_v6_rail, build_v6_views
from titanic.v7_mega import _build_view_k, apply_temperature, fit_temperature, fit_v7_mega_swarm


V8_FAMILY_MAP = {
    "v8_rf": ["t0_rf_g7", "t1_rf_e7", "t1_rf_g7"],
    "v8_et": ["t0_et_g7", "t1_et_e7", "t1_et_g6"],
    "v8_cat": ["t0_cat", "t1_cat"],
    "v8_gbdt": ["t1_lgb", "t1_xgb", "t0_xgb"],
    "v8_lin_nn": ["t1_lr", "t1_mlp"],
    "v8_k": ["k_rf", "k_et", "k_cat", "k_knn12", "k_svc"],
}

V8_TREE4_FAMILIES = ("v8_rf", "v8_et", "v8_cat", "v8_gbdt")


def _build_view_t_v8(raw_tr, y_tr, raw_un, gid_tr, gid_un, clip_mr=False):
    """Build v8 domain-aligned View T matrix strictly using y_tr for survival rates."""
    d_tr = raw_tr.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    d_tr["Survived"] = np.asarray(y_tr, dtype=float)
    d_tr["_gid"] = np.asarray(gid_tr)
    d_un = raw_un.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    d_un["_gid"] = np.asarray(gid_un)
    all_df = pd.concat([d_tr, d_un], axis=0).reset_index(drop=True)

    # Shared target-free preprocessing so bin edges and categories align identically.
    emb_mode = all_df["Embarked"].mode()[0]
    all_df["Embarked"] = all_df["Embarked"].fillna(emb_mode)
    fare_med_pe = all_df.groupby(["Pclass", "Embarked"])["Fare"].transform("median")
    all_df["Fare"] = all_df["Fare"].fillna(fare_med_pe).fillna(all_df["Fare"].median())
    all_df["RawTitle"] = all_df["Name"].apply(lambda x: x.split(",")[1].split(".")[0].strip())
    all_df["Age_NA"] = all_df["Age"].isna().astype(float)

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
    all_df["TicketCount"] = all_df.groupby("Ticket")["Ticket"].transform("count").astype(float)
    all_df["FarePP"] = all_df["Fare"] / np.maximum(all_df["TicketCount"], 1.0)
    all_df["FareBin"] = pd.qcut(all_df["Fare"], q=13, labels=False, duplicates="drop").astype(float)
    all_df["AgeBin"] = pd.qcut(all_df["Age"], q=10, labels=False, duplicates="drop").astype(float)
    all_df["FarePPBin"] = pd.qcut(all_df["FarePP"], q=10, labels=False, duplicates="drop").astype(float)

    all_df["Accompany"] = all_df["SibSp"] + all_df["Parch"] + 1
    all_df["AccompanyBins"] = all_df["Accompany"].apply(
        lambda x: 1 if x == 1 else 2 if 1 < x < 5 else 3 if 4 < x < 7 else 4
    )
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

    cf = set(a["FamilyName"].unique()) & set(b["FamilyName"].unique())
    ct = set(a["Ticket"].unique()) & set(b["Ticket"].unique())
    cg = set(a["_gid"].unique()) & set(b["_gid"].unique())

    fg = a.groupby("FamilyName")[["Survived", "Accompany"]].median(numeric_only=True)
    tg = a.groupby("Ticket")[["Survived", "TicketCount"]].median(numeric_only=True)
    gg = a.groupby("_gid")["Survived"].agg(["median", "count"])

    fsr = {idx: row["Survived"] for idx, row in fg.iterrows() if idx in cf and row["Accompany"] > 1}
    tsr = {idx: row["Survived"] for idx, row in tg.iterrows() if idx in ct and row["TicketCount"] > 1}
    gsr = {idx: row["median"] for idx, row in gg.iterrows() if idx in cg}
    ms = float(np.mean(y_tr))

    for df in (a, b):
        f_val = np.array([fsr.get(x, ms) for x in df["FamilyName"]], dtype=float)
        t_val = np.array([tsr.get(x, ms) for x in df["Ticket"]], dtype=float)
        g_val = np.array([gsr.get(x, ms) for x in df["_gid"]], dtype=float)
        f_na = np.array([1.0 if x in fsr else 0.0 for x in df["FamilyName"]], dtype=float)
        t_na = np.array([1.0 if x in tsr else 0.0 for x in df["Ticket"]], dtype=float)
        g_na = np.array([1.0 if x in gsr else 0.0 for x in df["_gid"]], dtype=float)
        sr = (f_val + t_val + g_val) / 3.0
        sna = (f_na + t_na + g_na) / 3.0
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
        "PassengerId", "Survived", "Name", "Age", "Fare", "FarePP",
        "SibSp", "Parch", "Ticket", "Cabin", "Accompany", "FamilyName", "RawTitle", "_gid",
    ]
    cols = [c for c in a.columns if c not in drop_c]
    # Per-split domain z-score alignment handles train vs test overlap density shift.
    return StandardScaler().fit_transform(a[cols]), StandardScaler().fit_transform(b[cols])


def _build_view_p3f(raw_tr, raw_un, X_tr, X_un):
    """Build 10 clean physical features for the Pclass 3 female no-WCG specialist."""
    d_tr = raw_tr.drop(columns=["Survived"], errors="ignore").reset_index(drop=True)
    d_un = raw_un.drop(columns=["Survived"], errors="ignore").reset_index(drop=True)
    all_df = pd.concat([d_tr, d_un], axis=0).reset_index(drop=True)
    t_cnt = all_df["Ticket"].map(all_df["Ticket"].value_counts()).astype(float)

    age_med = float(d_tr["Age"].median())
    fare_med = float(d_tr["Fare"].median())
    n_tr = len(d_tr)

    def _mat(df, x_df, tc):
        emb = df["Embarked"].fillna("S")
        fare = df["Fare"].fillna(fare_med).to_numpy(float)
        tc_arr = np.asarray(tc, dtype=float)
        fpp = fare / np.maximum(tc_arr, 1.0)
        fam = (df["SibSp"] + df["Parch"] + 1).to_numpy(float)
        return np.column_stack(
            [
                (emb == "S").to_numpy(float),
                (emb == "Q").to_numpy(float),
                (emb == "C").to_numpy(float),
                df["Age"].isna().to_numpy(float),
                df["Age"].fillna(age_med).to_numpy(float),
                fam,
                ((df["SibSp"] + df["Parch"]) == 0).to_numpy(float),
                tc_arr,
                np.log1p(np.clip(fpp, 0.0, None)),
                (x_df["title"] == "Mrs").to_numpy(float),
            ]
        )

    return _mat(d_tr, X_tr.reset_index(drop=True), t_cnt.iloc[:n_tr]), _mat(
        d_un, X_un.reset_index(drop=True), t_cnt.iloc[n_tr:]
    )


def build_v8_views(raw_tr, y_tr, raw_un, X_tr, X_un):
    """Build View T0, View T1, View K, P3F physical view, and WCG rail masks."""
    gid_tr = X_tr["group_id"].to_numpy()
    gid_un = X_un["group_id"].to_numpy()
    T0_tr, T0_un = _build_view_t_v8(raw_tr, y_tr, raw_un, gid_tr, gid_un, clip_mr=False)
    T1_tr, T1_un = _build_view_t_v8(raw_tr, y_tr, raw_un, gid_tr, gid_un, clip_mr=True)
    K_tr, K_un = _build_view_k(X_tr, y_tr, X_un)
    P3F_tr, P3F_un = _build_view_p3f(raw_tr, raw_un, X_tr, X_un)
    wc_un, wk_un, rd_un, rl_un = build_v6_views(X_tr, y_tr, X_un, p_drop=0.0)[8:]
    return T0_tr, T0_un, T1_tr, T1_un, K_tr, K_un, P3F_tr, P3F_un, wc_un, wk_un, rd_un, rl_un


def fit_predict_p3f_specialist(P3F_tr, y_tr, X_tr, P3F_un, seed=SEED, n_jobs=1):
    """Fit clean RF + CatBoost specialist on Pclass 3 females and predict probabilities."""
    from catboost import CatBoostClassifier

    y_arr = np.asarray(y_tr, dtype=int)
    sub = ((X_tr["Pclass"] == 3) & (X_tr["is_female"] == 1)).to_numpy()
    X_sub = P3F_tr[sub]
    y_sub = y_arr[sub]

    rf = RandomForestClassifier(
        n_estimators=400, max_depth=3, min_samples_leaf=6, random_state=seed, n_jobs=n_jobs
    )
    cat = CatBoostClassifier(
        iterations=180,
        depth=3,
        learning_rate=0.03,
        l2_leaf_reg=8.0,
        verbose=False,
        allow_writing_files=False,
        thread_count=n_jobs,
        random_seed=seed,
    )
    rf.fit(X_sub, y_sub)
    cat.fit(X_sub, y_sub)
    return 0.5 * rf.predict_proba(P3F_un)[:, 1] + 0.5 * cat.predict_proba(P3F_un)[:, 1]


def build_v8_zoo(seed=SEED, n_jobs=1):
    """Return 18 (name, view_key, estimator) tuples across 5 ML frameworks."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        # Family 1: v8_rf
        (
            "t0_rf_g7",
            "t0",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=8,
                max_features="sqrt", criterion="gini", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1_rf_e7",
            "t1",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=7,
                max_features="sqrt", criterion="entropy", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "t1_rf_g7",
            "t1",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=8,
                max_features="sqrt", criterion="gini", random_state=seed + 2, n_jobs=n_jobs,
            ),
        ),
        # Family 2: v8_et
        (
            "t0_et_g7",
            "t0",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=7,
                max_features="sqrt", criterion="gini", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1_et_e7",
            "t1",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="entropy", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "t1_et_g6",
            "t1",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=6, min_samples_leaf=6,
                max_features="sqrt", criterion="gini", random_state=seed + 2, n_jobs=n_jobs,
            ),
        ),
        # Family 3: v8_cat
        (
            "t0_cat",
            "t0",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "t1_cat",
            "t1",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.45, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed + 1,
            ),
        ),
        # Family 4: v8_gbdt (no destructive double feature subsampling)
        (
            "t1_lgb",
            "t1",
            LGBMClassifier(
                n_estimators=220, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=18, subsample=0.80, subsample_freq=1,
                colsample_bytree=0.70, reg_lambda=6.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1_xgb",
            "t1",
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=5, subsample=0.80, colsample_bytree=0.70,
                reg_lambda=5.0, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t0_xgb",
            "t0",
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=5, subsample=0.80, colsample_bytree=0.70,
                reg_lambda=5.0, random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        # Family 5: v8_lin_nn
        ("t1_lr", "t1", LogisticRegression(C=0.02, max_iter=500)),
        (
            "t1_mlp",
            "t1",
            TabularResMLP(width=48, dropout=0.30, epochs=45, swa_epochs=10, random_state=seed),
        ),
        # Family 6: v8_k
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
        ("k_knn12", "k", KNeighborsClassifier(n_neighbors=12)),
        ("k_svc", "k", SVC(C=1.0, gamma="scale", probability=True, random_state=seed)),
    ]


def apply_v8_gate(probs, df, rail_die, rail_live, mr_thr=0.58):
    """Apply WCG unanimity rail and smooth confidence gate on Mr and non-unanimous P3 boys.

    Maps [0.50, mr_thr) linearly into [0.45, 0.499] for the gated male subgroup so
    that (probs >= 0.50) matches threshold gating exactly while preserving calibrated
    probabilities outside the ambiguous band.
    """
    p = apply_v6_rail(probs, rail_die, rail_live)
    rl = np.asarray(rail_live, dtype=bool)
    rd = np.asarray(rail_die, dtype=bool)
    is_mr = (df["title"] == "Mr").to_numpy()
    is_p3b = ((df["Pclass"] == 3) & (df["title"] == "Master")).to_numpy() & (~rl) & (~rd)
    mask = is_mr | is_p3b
    band = mask & (p >= 0.50) & (p < mr_thr)
    span = max(float(mr_thr) - 0.50, 1e-6)
    remapped = 0.45 + 0.049 * ((p - 0.50) / span)
    return np.where(band, remapped, p)


def _blend_p3f(p, p_spec, df, wc, rail_die, rail_live, alpha):
    """Blend specialist probability onto Pclass 3 females with no WCG rail/mates."""
    if float(alpha) <= 0.0:
        return p
    mask = (
        ((df["Pclass"] == 3) & (df["is_female"] == 1)).to_numpy()
        & (np.asarray(wc, dtype=float) <= 0.0)
        & (~np.asarray(rail_live, dtype=bool))
        & (~np.asarray(rail_die, dtype=bool))
    )
    blended = (1.0 - float(alpha)) * p + float(alpha) * np.asarray(p_spec, dtype=float)
    return np.where(mask, blended, p)


def _joint_objective(y_np, p):
    err_s = float(
        np.mean(
            y_np * (1.0 - expit((p - 0.5) / 0.04))
            + (1.0 - y_np) * expit((p - 0.5) / 0.04)
        )
    )
    return float(0.65 * _proper_loss(y_np, p) + 0.35 * err_s)


def _eval_nested_candidate(
    P_fam_reps,
    y_np,
    X,
    groups,
    wc_reps,
    rail_die_reps,
    rail_live_reps,
    p3f_reps=None,
    alphas=(0.0,),
    max_weight=0.35,
    l2_reg=0.025,
    mr_thr=0.58,
    fast=False,
    seed=SEED,
):
    n_fam, n_reps, n_rows = P_fam_reps.shape
    P_mean = P_fam_reps.mean(axis=1)
    oof_reps = np.zeros((n_reps, n_rows), dtype=float)
    chosen_alphas = []
    sgkf5 = StratifiedGroupKFold(n_splits=5)

    for fi, (tr_i, va_i) in enumerate(sgkf5.split(X, y_np, groups)):
        temps = [fit_temperature(P_mean[f, tr_i], y_np[tr_i]) for f in range(n_fam)]
        P_tr_cal = np.stack([apply_temperature(P_mean[f, tr_i], temps[f]) for f in range(n_fam)], axis=0)
        fit = fit_v7_mega_swarm(
            P_tr_cal, y_np[tr_i], mode="prob", max_weight=max_weight, l2_reg=l2_reg,
            fast=fast, seed=seed + 37 * fi,
        )
        w = fit["weights"]

        best_alpha = float(alphas[0])
        if len(alphas) > 1 and p3f_reps is not None:
            p_tr_base = pool_predictions(P_tr_cal, w, mode="prob")
            best_score = np.inf
            wc_tr_m = wc_reps.mean(axis=0)[tr_i]
            rd_tr_m = rail_die_reps.mean(axis=0)[tr_i] >= 0.5
            rl_tr_m = rail_live_reps.mean(axis=0)[tr_i] >= 0.5
            p3f_tr_m = p3f_reps.mean(axis=0)[tr_i]
            X_tr_sub = X.iloc[tr_i]
            for al in alphas:
                p_tr_al = _blend_p3f(p_tr_base, p3f_tr_m, X_tr_sub, wc_tr_m, rd_tr_m, rl_tr_m, al)
                p_tr_g = apply_v8_gate(p_tr_al, X_tr_sub, rd_tr_m, rl_tr_m, mr_thr=mr_thr)
                sc = _joint_objective(y_np[tr_i], p_tr_g)
                if sc < best_score:
                    best_score = sc
                    best_alpha = float(al)
        chosen_alphas.append(best_alpha)

        X_va = X.iloc[va_i]
        for r in range(n_reps):
            P_va_cal = np.stack([apply_temperature(P_fam_reps[f, r, va_i], temps[f]) for f in range(n_fam)], axis=0)
            p_r = pool_predictions(P_va_cal, w, mode="prob")
            if best_alpha > 0.0 and p3f_reps is not None:
                p_r = _blend_p3f(
                    p_r, p3f_reps[r, va_i], X_va, wc_reps[r, va_i],
                    rail_die_reps[r, va_i], rail_live_reps[r, va_i], best_alpha,
                )
            oof_reps[r, va_i] = apply_v8_gate(
                p_r, X_va, rail_die_reps[r, va_i], rail_live_reps[r, va_i], mr_thr=mr_thr
            )

    full_temps = [fit_temperature(P_mean[f], y_np) for f in range(n_fam)]
    P_full_cal = np.stack([apply_temperature(P_mean[f], full_temps[f]) for f in range(n_fam)], axis=0)
    full_fit = fit_v7_mega_swarm(
        P_full_cal, y_np, mode="prob", max_weight=max_weight, l2_reg=l2_reg, fast=fast, seed=seed
    )
    full_alpha = float(np.median(chosen_alphas))

    p_avg = oof_reps.mean(axis=0)
    metrics = {
        "joint_obj": _joint_objective(y_np, p_avg),
        "rep_cv3x15_acc": float(np.mean([accuracy_score(y_np, oof_reps[r] >= 0.5) for r in range(n_reps)])),
        "mean_oof_acc": float(accuracy_score(y_np, p_avg >= 0.5)),
        "ll": float(log_loss(y_np, np.clip(p_avg, EPS, 1.0 - EPS))),
        "brier": float(brier_score_loss(y_np, p_avg)),
        "alpha": full_alpha,
    }
    return {
        "oof": oof_reps,
        "weights": full_fit["weights"],
        "temps": full_temps,
        "alpha": full_alpha,
        "metrics": metrics,
    }


def nested_v8_swarm_cv(
    P_fam_all,
    fam_names,
    y,
    X,
    wc_reps,
    rail_die_reps,
    rail_live_reps,
    p3f_reps,
    mr_thr=0.58,
    fast=False,
    seed=SEED,
):
    """Run strict 5-fold group-nested CV over the four v8 swarm candidates."""
    y_np = np.asarray(y, dtype=int)
    groups = X["group_id"].to_numpy()
    t4_idx = [fam_names.index(k) for k in V8_TREE4_FAMILIES]
    P_t4 = P_fam_all[t4_idx]

    candidates = {
        "v8_mega_swarm": _eval_nested_candidate(
            P_fam_all, y_np, X, groups, wc_reps, rail_die_reps, rail_live_reps,
            p3f_reps=None, alphas=(0.0,), max_weight=0.35, l2_reg=0.025,
            mr_thr=mr_thr, fast=fast, seed=seed,
        ),
        "v8_tree4_swarm": _eval_nested_candidate(
            P_t4, y_np, X, groups, wc_reps, rail_die_reps, rail_live_reps,
            p3f_reps=None, alphas=(0.0,), max_weight=0.40, l2_reg=0.025,
            mr_thr=mr_thr, fast=fast, seed=seed + 11,
        ),
        "v8_mega_spec_swarm": _eval_nested_candidate(
            P_fam_all, y_np, X, groups, wc_reps, rail_die_reps, rail_live_reps,
            p3f_reps=p3f_reps, alphas=(0.0, 0.25, 0.35, 0.50), max_weight=0.35, l2_reg=0.025,
            mr_thr=mr_thr, fast=fast, seed=seed + 23,
        ),
        "v8_tree4_spec_swarm": _eval_nested_candidate(
            P_t4, y_np, X, groups, wc_reps, rail_die_reps, rail_live_reps,
            p3f_reps=p3f_reps, alphas=(0.0, 0.25, 0.35, 0.50), max_weight=0.40, l2_reg=0.025,
            mr_thr=mr_thr, fast=fast, seed=seed + 31,
        ),
    }
    return candidates

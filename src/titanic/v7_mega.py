"""v7 Titanic Mega-Swarm: Domain-aligned transductive subspace + Konstantin 6-feat.

View T0 / T1 (Gunes Transductive Binned Subspace, 26 cols):
    Computes overlap-matched surname (Accompany > 1) and exact Ticket
    (TicketCount > 1) survival medians strictly inside each fold (zero y_unlab
    access), with per-split domain z-score alignment matching the 68%/32%
    overlapping-family density shift between train and test. View T1 adds the
    physical adult-Mr upper-clip (SurviveRate <= mean_y for Title == "Mr").

View K (Konstantin Parsimonious 6-Feature Family_Survival, 6 cols):
    (Pclass, Sex, Family_Size, FareBin_5, AgeBin_4, Family_Survival_LOO)
    using strict leave-one-out on (surname, Fare) with exact Ticket fallback.

6-Family Capped 5-Algorithm Multi-Swarm (PSO, GWO, WOA, ACOR, DE):
    Applies 1-parameter inner-fold temperature calibration per family so
    shallow RF/ET trees compete fairly on log-loss, optimizing proper loss +
    smooth accuracy under strict 5-fold group-nested CV with fixed 0.50 thr.
"""

import string

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler
from sklearn.svm import SVC

from titanic.config import SEED
from titanic.evaluate import EPS
from titanic.neural import TabularResMLP
from titanic.swarm import (
    _run_de,
    _run_mealpy,
    _run_pso,
    pool_predictions,
    project_capped_simplex,
)
from titanic.v6_pipeline import _proper_loss, apply_v6_rail, build_v6_views


V7_FAMILY_MAP = {
    "t_rf": ["t0_rf_g7", "t1_rf_e7", "t1_rf_g7"],
    "t_et": ["t0_et_g7", "t1_et_e7"],
    "t_boost": ["t1_cat", "t1_lgb", "t1_xgb"],
    "t_lin_nn": ["t1_lr", "t1_mlp"],
    "k_tree": ["k_rf", "k_et", "k_cat"],
    "k_dist": ["k_knn10", "k_knn16", "k_svc"],
}


def _build_view_t(raw_tr, y_tr, raw_un, clip_mr=False):
    d_tr = raw_tr.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    d_tr["Survived"] = np.asarray(y_tr, dtype=float)
    d_un = raw_un.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    all_df = pd.concat([d_tr, d_un], axis=0).reset_index(drop=True)

    for df in (d_tr, d_un, all_df):
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
        df["Age"] = df.groupby(["Sex", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
        df["Cabin_Letter"] = df["Cabin"].apply(lambda s: s[0] if pd.notnull(s) else "Z")
        df["Cabin_Letter"] = (
            df["Cabin_Letter"]
            .replace(["A", "B", "C", "T"], "ABCT")
            .replace(["D", "E"], "DE")
            .replace(["F", "G"], "FG")
        )
        df["FareBin"] = pd.qcut(df["Fare"], q=13, duplicates="drop")
        df["AgeBin"] = pd.qcut(df["Age"], q=10, duplicates="drop")
        df["Accompany"] = df["SibSp"] + df["Parch"] + 1
        df["AccompanyBins"] = df["Accompany"].apply(
            lambda x: 1 if x == 1 else 2 if 1 < x < 5 else 3 if 4 < x < 7 else 4
        )
        df["TicketCount"] = df.groupby("Ticket")["Ticket"].transform("count")
        df["Title"] = df["Name"].apply(lambda x: x.split(",")[1].split(".")[0].strip())
        df["Married"] = (df["Title"] == "Mrs").astype(int)
        df["Title"] = df["Title"].replace(
            ["Mrs", "Miss", "Ms", "Mme", "Lady", "Mlle", "Dona"], "Miss/Mrs"
        )
        df["Title"] = df["Title"].replace(
            ["Don", "Rev", "Dr", "Major", "Sir", "Col", "Capt", "Jonkheer", "the Countess"],
            "Royal/Profession",
        )
        df["FamilyName"] = df["Name"].apply(
            lambda x: "".join(c for c in x.split("()")[0].split(",")[0] if c not in string.punctuation).strip()
        )

    a = all_df.iloc[: len(d_tr)].copy()
    b = d_un.copy()

    cf = set(a["FamilyName"].unique()) & set(b["FamilyName"].unique())
    ct = set(a["Ticket"].unique()) & set(b["Ticket"].unique())
    fg = a.groupby("FamilyName")[["Survived", "Accompany"]].median(numeric_only=True)
    tg = a.groupby("Ticket")[["Survived", "TicketCount"]].median(numeric_only=True)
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
        for feat in ["Embarked", "Sex", "Cabin_Letter", "Title", "AccompanyBins", "AgeBin", "FareBin"]:
            df[feat] = LabelEncoder().fit_transform(df[feat].astype(str))

    ohe_f = ["Pclass", "Sex", "Embarked", "Cabin_Letter", "AccompanyBins", "Title"]
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(a[ohe_f])
    a = pd.concat(
        [a, pd.DataFrame(enc.transform(a[ohe_f]), columns=enc.get_feature_names_out(ohe_f), index=a.index)],
        axis=1,
    )
    b = pd.concat(
        [b, pd.DataFrame(enc.transform(b[ohe_f]), columns=enc.get_feature_names_out(ohe_f), index=b.index)],
        axis=1,
    )
    drop_c = ohe_f + [
        "PassengerId", "Survived", "Name", "Age", "Fare", "SibSp", "Parch",
        "Ticket", "Cabin", "Accompany", "FamilyName",
    ]
    cols = [c for c in a.columns if c not in drop_c]
    # Per-split z-score alignment matches 68%/32% density shift on SurviveRate_NA & TicketCount
    return StandardScaler().fit_transform(a[cols]), StandardScaler().fit_transform(b[cols])


def _build_view_k(X_tr, y_tr, X_un):
    a = X_tr.reset_index(drop=True)
    b = X_un.reset_index(drop=True)
    yf = np.asarray(y_tr, dtype=float)

    t_med = a.groupby("title")["Age"].median().to_dict()
    g_age = float(a["Age"].median())
    a_age = a["Age"].fillna(a["title"].map(t_med)).fillna(g_age)
    b_age = b["Age"].fillna(b["title"].map(t_med)).fillna(g_age)

    g_fare = float(a["Fare"].median())
    a_fare = a["Fare"].fillna(g_fare)
    b_fare = b["Fare"].fillna(g_fare)

    _, f_edges = pd.qcut(a_fare, q=5, retbins=True, duplicates="drop")
    f_edges[0], f_edges[-1] = -np.inf, np.inf
    _, a_edges = pd.qcut(a_age, q=4, retbins=True, duplicates="drop")
    a_edges[0], a_edges[-1] = -np.inf, np.inf

    sf_a = a["surname"].astype(str) + "|" + a_fare.round(4).astype(str)
    sf_b = b["surname"].astype(str) + "|" + b_fare.round(4).astype(str)
    tk_a = a["Ticket"].astype(str)
    tk_b = b["Ticket"].astype(str)

    sf_s = pd.Series(yf).groupby(sf_a.values).sum().to_dict()
    sf_c = pd.Series(yf).groupby(sf_a.values).count().to_dict()
    tk_s = pd.Series(yf).groupby(tk_a.values).sum().to_dict()
    tk_c = pd.Series(yf).groupby(tk_a.values).count().to_dict()

    def _fs(sfk, tkk, is_tr):
        ss = sfk.map(sf_s).fillna(0.0).to_numpy(float).copy()
        sc = sfk.map(sf_c).fillna(0.0).to_numpy(float).copy()
        ts = tkk.map(tk_s).fillna(0.0).to_numpy(float).copy()
        tc = tkk.map(tk_c).fillna(0.0).to_numpy(float).copy()
        if is_tr:
            ss -= yf
            sc -= 1.0
            ts -= yf
            tc -= 1.0
        fs = np.full(len(sfk), 0.5, dtype=float)
        h1 = sc >= 1.0
        fs = np.where(h1 & (ss >= 1.0), 1.0, np.where(h1 & (ss == 0.0), 0.0, fs))
        h2 = (fs == 0.5) & (tc >= 1.0)
        fs = np.where(h2 & (ts >= 1.0), 1.0, np.where(h2 & (ts == 0.0), 0.0, fs))
        return fs

    M_tr = pd.DataFrame(
        {
            "Pclass": a["Pclass"],
            "Sex": a["is_female"],
            "Fam": a["SibSp"] + a["Parch"],
            "FB": pd.cut(a_fare, f_edges, labels=False),
            "AB": pd.cut(a_age, a_edges, labels=False),
            "FS": _fs(sf_a, tk_a, True),
        }
    ).astype(float)
    M_un = pd.DataFrame(
        {
            "Pclass": b["Pclass"],
            "Sex": b["is_female"],
            "Fam": b["SibSp"] + b["Parch"],
            "FB": pd.cut(b_fare, f_edges, labels=False),
            "AB": pd.cut(b_age, a_edges, labels=False),
            "FS": _fs(sf_b, tk_b, False),
        }
    ).astype(float)
    sc = StandardScaler().fit(M_tr)
    return sc.transform(M_tr), sc.transform(M_un)


def build_v7_views(raw_tr, y_tr, raw_un, X_tr, X_un):
    """Build View T0, View T1, View K, plus indisputable WCG rail masks."""
    T0_tr, T0_un = _build_view_t(raw_tr, y_tr, raw_un, clip_mr=False)
    T1_tr, T1_un = _build_view_t(raw_tr, y_tr, raw_un, clip_mr=True)
    K_tr, K_un = _build_view_k(X_tr, y_tr, X_un)
    wc_un, wk_un, rd_un, rl_un = build_v6_views(X_tr, y_tr, X_un, p_drop=0.0)[8:]
    return T0_tr, T0_un, T1_tr, T1_un, K_tr, K_un, wc_un, wk_un, rd_un, rl_un


def build_v7_zoo(seed=SEED, n_jobs=1):
    """Return 16 (name, view_key, estimator) tuples across 5 ML frameworks."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        # Family 1: t_rf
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
        # Family 2: t_et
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
        # Family 3: t_boost
        (
            "t1_cat",
            "t1",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.22, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "t1_lgb",
            "t1",
            LGBMClassifier(
                n_estimators=220, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=20, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.6, feature_fraction_bynode=0.25,
                reg_lambda=8.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1_xgb",
            "t1",
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=6, subsample=0.75, colsample_bytree=0.75,
                colsample_bynode=0.35, reg_lambda=6.0, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        # Family 4: t_lin_nn
        ("t1_lr", "t1", LogisticRegression(C=0.012, max_iter=500)),
        (
            "t1_mlp",
            "t1",
            TabularResMLP(width=48, dropout=0.30, epochs=45, swa_epochs=10, random_state=seed),
        ),
        # Family 5: k_tree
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
        # Family 6: k_dist
        ("k_knn10", "k", KNeighborsClassifier(n_neighbors=10)),
        ("k_knn16", "k", KNeighborsClassifier(n_neighbors=16)),
        ("k_svc", "k", SVC(C=1.0, gamma="scale", probability=True, random_state=seed)),
    ]


def apply_temperature(p, T):
    """Apply scalar logit temperature T to probabilities."""
    z = logit(np.clip(np.asarray(p, dtype=float), 0.01, 0.99)) / max(float(T), 0.25)
    return np.clip(expit(z), EPS, 1.0 - EPS)


def fit_temperature(p, y):
    """Fit 1-parameter scalar temperature T in [0.5, 2.0] minimizing log-loss."""
    y_arr = np.asarray(y, dtype=float)
    z = logit(np.clip(np.asarray(p, dtype=float), 0.01, 0.99))

    def _loss(t):
        pc = np.clip(expit(z / t), EPS, 1.0 - EPS)
        return float(-np.mean(y_arr * np.log(pc) + (1.0 - y_arr) * np.log(1.0 - pc)))

    res = minimize_scalar(_loss, bounds=(0.5, 2.0), method="bounded")
    return float(res.x)


def fit_v7_mega_swarm(
    P_fam,
    y,
    mode="prob",
    max_weight=0.30,
    l2_reg=0.025,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    fast=False,
    seed=SEED,
):
    """Fit 5-algorithm Multi-Swarm consensus weights across 6 calibrated families."""
    from mealpy.swarm_based import ACOR, GWO, WOA

    P = np.asarray(P_fam, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    m = P.shape[0]
    unif = np.full(m, 1.0 / m)
    lb = np.zeros(m, dtype=float)
    ub = np.ones(m, dtype=float)

    def obj(vec):
        w = project_capped_simplex(vec, max_weight=max_weight)
        p = pool_predictions(P, w, mode=mode)
        err = float(
            np.mean(
                y_arr * (1.0 - expit((p - 0.5) / 0.04))
                + (1.0 - y_arr) * expit((p - 0.5) / 0.04)
            )
        )
        return float(0.65 * _proper_loss(y_arr, p) + 0.35 * err + l2_reg * float(np.sum((w - unif) ** 2)))

    n_part = 12 if fast else 20
    n_iter = 16 if fast else 32
    pop = 12 if fast else 18
    ep = 14 if fast else 30

    weight_list = []
    per_algo = {}
    for idx, algo in enumerate(algorithms):
        s = seed + 101 * idx
        if algo == "pso":
            pos = _run_pso(obj, m, lb, ub, n_particles=n_part, iters=n_iter, seed=s)
        elif algo == "gwo":
            pos = _run_mealpy(GWO.OriginalGWO, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "woa":
            pos = _run_mealpy(WOA.OriginalWOA, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "acor":
            pos = _run_mealpy(ACOR.OriginalACOR, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "de":
            pos = _run_de(obj, lb, ub, maxiter=ep, popsize=6 if fast else 8, seed=s)
        else:
            raise ValueError(f"Unknown swarm algorithm: {algo}")
        w_a = project_capped_simplex(pos, max_weight=max_weight)
        weight_list.append(w_a)
        per_algo[algo] = w_a

    w_cons = project_capped_simplex(np.mean(weight_list, axis=0), max_weight=max_weight)
    return {"weights": w_cons, "per_algo": per_algo, "loss": obj(w_cons)}


def nested_v7_mega_swarm_cv(
    P_fam_reps,
    y,
    groups,
    rail_die_reps,
    rail_live_reps,
    mode="prob",
    use_rail=True,
    max_weight=0.30,
    l2_reg=0.025,
    fast=False,
    seed=SEED,
):
    """Strict 5-fold group-nested CV with inner-fold temperature calibration."""
    y_np = np.asarray(y, dtype=int)
    n_fam, n_reps, n_rows = P_fam_reps.shape
    P_mean = P_fam_reps.mean(axis=1)

    oof_reps = np.zeros((n_reps, n_rows), dtype=float)
    sgkf5 = StratifiedGroupKFold(n_splits=5)
    dummy_X = np.zeros((n_rows, 1))

    for fi, (tr_i, va_i) in enumerate(sgkf5.split(dummy_X, y_np, groups)):
        temps = [fit_temperature(P_mean[f, tr_i], y_np[tr_i]) for f in range(n_fam)]
        P_tr_cal = np.stack([apply_temperature(P_mean[f, tr_i], temps[f]) for f in range(n_fam)], axis=0)
        fit = fit_v7_mega_swarm(
            P_tr_cal, y_np[tr_i], mode=mode, max_weight=max_weight, l2_reg=l2_reg,
            fast=fast, seed=seed + 37 * fi,
        )
        w = fit["weights"]
        for r in range(n_reps):
            P_va_cal = np.stack([apply_temperature(P_fam_reps[f, r, va_i], temps[f]) for f in range(n_fam)], axis=0)
            p_r = pool_predictions(P_va_cal, w, mode=mode)
            if use_rail:
                p_r = apply_v6_rail(p_r, rail_die_reps[r, va_i], rail_live_reps[r, va_i])
            oof_reps[r, va_i] = p_r

    full_temps = [fit_temperature(P_mean[f], y_np) for f in range(n_fam)]
    P_full_cal = np.stack([apply_temperature(P_mean[f], full_temps[f]) for f in range(n_fam)], axis=0)
    full_fit = fit_v7_mega_swarm(
        P_full_cal, y_np, mode=mode, max_weight=max_weight, l2_reg=l2_reg,
        fast=fast, seed=seed,
    )

    p_avg = oof_reps.mean(axis=0)
    err_s = float(
        np.mean(
            y_np * (1.0 - expit((p_avg - 0.5) / 0.04))
            + (1.0 - y_np) * expit((p_avg - 0.5) / 0.04)
        )
    )
    joint_obj = 0.65 * _proper_loss(y_np, p_avg) + 0.35 * err_s
    metrics = {
        "mode": mode,
        "use_rail": bool(use_rail),
        "joint_obj": float(joint_obj),
        "rep_cv3x15_acc": float(np.mean([accuracy_score(y_np, oof_reps[r] >= 0.5) for r in range(n_reps)])),
        "mean_oof_acc": float(accuracy_score(y_np, p_avg >= 0.5)),
        "ll": float(log_loss(y_np, np.clip(p_avg, EPS, 1.0 - EPS))),
        "brier": float(brier_score_loss(y_np, p_avg)),
    }
    return oof_reps, full_fit["weights"], full_temps, metrics


V7_FOREST6_MODELS = [
    "t0_rf_g7",
    "t1_rf_e7",
    "t1_rf_g7",
    "t0_et_g7",
    "t1_et_e7",
    "t1_cat",
]


def apply_v7_subgroup_gate(probs, df, rail_live, thr_mr=0.58, thr_p3b_non_unam=0.58):
    """Apply 0.50 default threshold with confidence gates on Mr and non-unanimous P3 boys."""
    p = np.asarray(probs, dtype=float)
    pred = (p >= 0.50).astype(int)
    is_mr = (df["title"] == "Mr").to_numpy()
    is_p3b_non_unam = ((df["Pclass"] == 3) & (df["title"] == "Master")).to_numpy() & (~np.asarray(rail_live, dtype=bool))
    pred = np.where(is_mr, (p >= thr_mr).astype(int), pred)
    pred = np.where(is_p3b_non_unam, (p >= thr_p3b_non_unam).astype(int), pred)
    return pred


def fit_v7_forest6_swarm(
    P_tr,
    y_tr,
    mode="prob",
    max_weight=0.22,
    l2_reg=0.04,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    fast=False,
    seed=SEED,
):
    """Fit 5-algorithm Multi-Swarm consensus weights over the 6 forest-anchored models."""
    from mealpy.swarm_based import ACOR, GWO, WOA

    P = np.asarray(P_tr, dtype=float)
    y_arr = np.asarray(y_tr, dtype=float)
    m = P.shape[0]
    unif = np.full(m, 1.0 / m)
    lb = np.zeros(m, dtype=float)
    ub = np.ones(m, dtype=float)

    def obj(vec):
        w = project_capped_simplex(vec, max_weight=max_weight)
        p = pool_predictions(P, w, mode=mode)
        err = float(
            np.mean(
                y_arr * (1.0 - expit((p - 0.5) / 0.04))
                + (1.0 - y_arr) * expit((p - 0.5) / 0.04)
            )
        )
        return float(0.55 * _proper_loss(y_arr, p) + 0.45 * err + l2_reg * float(np.sum((w - unif) ** 2)))

    n_part = 12 if fast else 18
    n_iter = 16 if fast else 28
    pop = 12 if fast else 16
    ep = 14 if fast else 24

    weight_list = []
    per_algo = {}
    for idx, algo in enumerate(algorithms):
        s = seed + 101 * idx
        if algo == "pso":
            pos = _run_pso(obj, m, lb, ub, n_particles=n_part, iters=n_iter, seed=s)
        elif algo == "gwo":
            pos = _run_mealpy(GWO.OriginalGWO, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "woa":
            pos = _run_mealpy(WOA.OriginalWOA, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "acor":
            pos = _run_mealpy(ACOR.OriginalACOR, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "de":
            pos = _run_de(obj, lb, ub, maxiter=ep, popsize=6 if fast else 8, seed=s)
        else:
            raise ValueError(f"Unknown swarm algorithm: {algo}")
        w_a = project_capped_simplex(pos, max_weight=max_weight)
        weight_list.append(w_a)
        per_algo[algo] = w_a

    w_cons = project_capped_simplex(np.mean(weight_list, axis=0), max_weight=max_weight)
    return {"weights": w_cons, "per_algo": per_algo, "loss": obj(w_cons)}


def nested_v7_forest6_swarm_cv(
    P_reps,
    y,
    X,
    rail_die_reps,
    rail_live_reps,
    mode="prob",
    thr_mr=0.58,
    thr_p3b=0.58,
    max_weight=0.22,
    l2_reg=0.04,
    fast=False,
    seed=SEED,
):
    """Strict 5-fold group-nested CV for the 6-model forest-anchored Multi-Swarm."""
    y_np = np.asarray(y, dtype=int)
    groups = X["group_id"].to_numpy()
    n_models, n_reps, n_rows = P_reps.shape
    P_mean = P_reps.mean(axis=1)

    oof_reps = np.zeros((n_reps, n_rows), dtype=float)
    sgkf5 = StratifiedGroupKFold(n_splits=5)
    for fi, (tr_i, va_i) in enumerate(sgkf5.split(X, y_np, groups)):
        fit = fit_v7_forest6_swarm(
            P_mean[:, tr_i], y_np[tr_i], mode=mode, max_weight=max_weight,
            l2_reg=l2_reg, fast=fast, seed=seed + 37 * fi,
        )
        w = fit["weights"]
        for r in range(n_reps):
            p_r = pool_predictions(P_reps[:, r, va_i], w, mode=mode)
            oof_reps[r, va_i] = apply_v6_rail(p_r, rail_die_reps[r, va_i], rail_live_reps[r, va_i])

    full_fit = fit_v7_forest6_swarm(
        P_mean, y_np, mode=mode, max_weight=max_weight, l2_reg=l2_reg, fast=fast, seed=seed
    )

    p_avg = oof_reps.mean(axis=0)
    rep_accs = [
        accuracy_score(y_np, apply_v7_subgroup_gate(oof_reps[r], X, rail_live_reps[r], thr_mr, thr_p3b))
        for r in range(n_reps)
    ]
    rl_any = rail_live_reps.mean(axis=0) >= 0.5
    mean_acc = float(accuracy_score(y_np, apply_v7_subgroup_gate(p_avg, X, rl_any, thr_mr, thr_p3b)))
    err_s = float(
        np.mean(
            y_np * (1.0 - expit((p_avg - 0.5) / 0.04))
            + (1.0 - y_np) * expit((p_avg - 0.5) / 0.04)
        )
    )
    joint_obj = 0.55 * _proper_loss(y_np, p_avg) + 0.45 * err_s
    metrics = {
        "mode": mode,
        "thr_mr": float(thr_mr),
        "thr_p3b": float(thr_p3b),
        "joint_obj": float(joint_obj),
        "rep_cv3x15_acc": float(np.mean(rep_accs)),
        "mean_oof_acc": mean_acc,
        "ll": float(log_loss(y_np, np.clip(p_avg, EPS, 1.0 - EPS))),
        "brier": float(brier_score_loss(y_np, p_avg)),
    }
    return oof_reps, full_fit["weights"], metrics

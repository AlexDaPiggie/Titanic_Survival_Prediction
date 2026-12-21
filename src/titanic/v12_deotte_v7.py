"""v12 Deotte TicketId WCG Rail + FarePPBin View T0p/T1p Multi-Swarm.

View T0p / T1p:
    Extends View T0 / T1 from `titanic.v7_mega` (preserving exact FamilyName +
    Ticket SurviveRate including adult males, zero gsr, and per-split z-score
    scaling) with binned individual fare `FarePPBin` (13-quantile cut of
    Fare / TicketCount).

Deotte TicketId WCG Rail (`build_v12_rail`):
    Builds base WCG unanimity rail from `build_v6_views` and expands it strictly
    as a fallback onto unmatched women/children sharing Chris Deotte's TicketId
    (Pclass + Ticket[:-1] + round(Fare, 2) + Embarked), computed inside folds.
"""

import re
import string

import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from titanic.config import SEED
from titanic.v6_pipeline import apply_v6_rail, build_v6_views

V12_FOREST6_MODELS = [
    "t0p_rf_g7",
    "t1p_rf_e7",
    "t1p_rf_g7",
    "t0p_et_g7",
    "t1p_et_e7",
    "t1p_cat",
]


def make_deotte_ticket_id(raw_df, fare_fill):
    """Build target-free Deotte TicketId strings."""
    emb = raw_df["Embarked"].fillna("S").astype(str)
    fare = raw_df["Fare"].fillna(float(fare_fill)).round(2).astype(str)
    return (
        raw_df["Pclass"].astype(str)
        + "-"
        + raw_df["Ticket"].astype(str).str[:-1]
        + "-"
        + fare
        + "-"
        + emb
    ).to_numpy()


def build_v12_rail(raw_tr, y_tr, raw_un, X_tr, X_un):
    """Build WCG unanimity rail with Deotte TicketId fallback for unmatched WCG."""
    y_arr = np.asarray(y_tr, dtype=int)
    rd_base, rl_base = build_v6_views(X_tr, y_arr, X_un, p_drop=0.0)[8:][-2:]

    fare_fill = float(raw_tr["Fare"].median())
    tid_tr = make_deotte_ticket_id(raw_tr, fare_fill)
    tid_un = make_deotte_ticket_id(raw_un, fare_fill)

    wcg_tr = (X_tr["wcg_member"] == 1).to_numpy()
    wcg_un = (X_un["wcg_member"] == 1).to_numpy()

    s_map = pd.Series(y_arr[wcg_tr]).groupby(tid_tr[wcg_tr]).sum().to_dict()
    c_map = pd.Series(y_arr[wcg_tr]).groupby(tid_tr[wcg_tr]).count().to_dict()

    u_sum = pd.Series(tid_un).map(s_map).fillna(0.0).to_numpy(float)
    u_cnt = pd.Series(tid_un).map(c_map).fillna(0.0).to_numpy(float)

    td = wcg_un & (u_cnt >= 1.0) & (u_sum == 0.0)
    tl = wcg_un & (u_cnt >= 1.0) & (u_sum == u_cnt)

    rd = np.ascontiguousarray(rd_base | ((~rd_base & ~rl_base) & td), dtype=bool)
    rl = np.ascontiguousarray(rl_base | ((~rd_base & ~rl_base) & tl), dtype=bool)
    return rd, rl


def _parse_ticket_parts(df, fare_fill):
    """Extract Pclass, rounded Fare, Embarked, ticket prefix, and trailing integer."""
    emb = df["Embarked"].fillna("S").astype(str).to_numpy()
    fr = df["Fare"].fillna(float(fare_fill)).round(2).to_numpy(float)
    pc = df["Pclass"].to_numpy(int)
    pres = []
    nums = []
    for t in df["Ticket"].astype(str):
        s = t.strip()
        m = re.search(r"(\d+)$", s)
        if m:
            pres.append(s[: m.start()].strip())
            nums.append(float(m.group(1)))
        else:
            pres.append(s)
            nums.append(np.nan)
    return pc, fr, emb, np.array(pres, dtype=object), np.array(nums, dtype=float)


def build_tnum_rail(raw_tr, y_tr, raw_un, X_tr, X_un, max_dist=5):
    """Build WCG unanimity rail with symmetric numeric ticket-neighborhood fallback."""
    y_arr = np.asarray(y_tr, dtype=int)
    rd_base, rl_base = build_v6_views(X_tr, y_arr, X_un, p_drop=0.0)[10:12]

    fare_fill = float(raw_tr["Fare"].median())
    pc_a, fr_a, em_a, pr_a, nm_a = _parse_ticket_parts(raw_tr, fare_fill)
    pc_b, fr_b, em_b, pr_b, nm_b = _parse_ticket_parts(raw_un, fare_fill)

    wa = (X_tr["wcg_member"] == 1).to_numpy()
    wb = (X_un["wcg_member"] == 1).to_numpy()

    buckets = {}
    for i in np.where(wa)[0]:
        if not np.isfinite(nm_a[i]):
            continue
        k = (int(pc_a[i]), float(fr_a[i]), em_a[i], pr_a[i])
        buckets.setdefault(k, []).append((nm_a[i], int(y_arr[i])))

    td = np.zeros(len(X_un), dtype=bool)
    tl = np.zeros(len(X_un), dtype=bool)
    for j in np.where(wb)[0]:
        if rd_base[j] or rl_base[j] or not np.isfinite(nm_b[j]):
            continue
        k = (int(pc_b[j]), float(fr_b[j]), em_b[j], pr_b[j])
        cands = buckets.get(k)
        if not cands:
            continue
        ys = [yv for nv, yv in cands if abs(nv - nm_b[j]) <= max_dist]
        if len(ys) >= 1:
            if sum(ys) == 0:
                td[j] = True
            elif sum(ys) == len(ys):
                tl[j] = True

    return (
        np.ascontiguousarray(rd_base | td, dtype=bool),
        np.ascontiguousarray(rl_base | tl, dtype=bool),
    )


def apply_v14_safe_tid_rail(p, rd_base, rl_base, rd_tid, rl_tid, p_min_live=0.45):
    """Apply TicketId live fallback only when model confidence p >= p_min_live."""
    p_arr = np.asarray(p, dtype=float)
    rl_eff = rl_base | ((rl_tid & ~rl_base) & (p_arr >= float(p_min_live)))
    return apply_v6_rail(p_arr, rd_tid, rl_eff), rl_eff


def _build_view_tp(raw_tr, y_tr, raw_un, clip_mr=False):
    """Build View T0p / T1p (View T + FarePPBin) strictly inside fold."""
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
        df["FarePP"] = df["Fare"] / df["TicketCount"]
        df["FarePPBin"] = pd.qcut(df["FarePP"], q=13, duplicates="drop")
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
        for feat in [
            "Embarked", "Sex", "Cabin_Letter", "Title",
            "AccompanyBins", "AgeBin", "FareBin", "FarePPBin",
        ]:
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
        "PassengerId", "Survived", "Name", "Age", "Fare", "FarePP",
        "SibSp", "Parch", "Ticket", "Cabin", "Accompany", "FamilyName",
    ]
    cols = [c for c in a.columns if c not in drop_c]
    return (
        np.ascontiguousarray(StandardScaler().fit_transform(a[cols]), dtype=np.float64),
        np.ascontiguousarray(StandardScaler().fit_transform(b[cols]), dtype=np.float64),
    )


def build_v12_views(raw_tr, y_tr, raw_un, X_tr, X_un):
    """Build View T0p, View T1p, plus Deotte TicketId-expanded WCG rail."""
    T0p_tr, T0p_un = _build_view_tp(raw_tr, y_tr, raw_un, clip_mr=False)
    T1p_tr, T1p_un = _build_view_tp(raw_tr, y_tr, raw_un, clip_mr=True)
    rd_un, rl_un = build_v12_rail(raw_tr, y_tr, raw_un, X_tr, X_un)
    return T0p_tr, T0p_un, T1p_tr, T1p_un, rd_un, rl_un


def build_v12_zoo(seed=SEED, n_jobs=1):
    """Return 10 (name, view_key, estimator) tuples across 5 ML frameworks."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        (
            "t0p_rf_g7",
            "t0p",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=8,
                max_features="sqrt", criterion="gini", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1p_rf_e7",
            "t1p",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=7,
                max_features="sqrt", criterion="entropy", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "t1p_rf_g7",
            "t1p",
            RandomForestClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=8,
                max_features="sqrt", criterion="gini", random_state=seed + 2, n_jobs=n_jobs,
            ),
        ),
        (
            "t0p_et_g7",
            "t0p",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=7,
                max_features="sqrt", criterion="gini", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1p_et_e7",
            "t1p",
            ExtraTreesClassifier(
                n_estimators=1000, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", criterion="entropy", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "t1p_cat",
            "t1p",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.22, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "t0p_cat",
            "t0p",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.22, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed + 1,
            ),
        ),
        (
            "t1p_xgb",
            "t1p",
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=6, subsample=0.75, colsample_bytree=0.65,
                reg_lambda=6.0, eval_metric="logloss", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "t1p_lgb",
            "t1p",
            LGBMClassifier(
                n_estimators=220, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=20, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.65, reg_lambda=8.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        ("t1p_lr", "t1p", LogisticRegression(C=0.015, max_iter=500)),
    ]

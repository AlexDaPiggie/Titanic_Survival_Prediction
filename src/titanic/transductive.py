"""Zero-shift transductive dual-view feature builder and 16-model v5 zoo.

View P2 (Transductive Overlap + Random Feature Subspace):
    Computes Surname (family_size > 1) and exact Ticket survival medians ONLY
    on groups spanning both X_tr and X_unlab (never accessing y_unlab). Random
    feature subspace sampling prevents SurviveRate from hijacking splits.

View P3 (Parsimonious Coarse-Bin Strict-LOO):
    11 clean features with 4-bin Fare, 5-bin Age, no Embarked noise, and
    is_boy_p12 restricted to Pclass <= 2, plus strict leave-one-out WCG and
    dead-male-kin indicators.
"""

import numpy as np
import pandas as pd
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from titanic.config import SEED
from titanic.encoders import AgeImputer, QuantileBinner
from titanic.neural import TabularResMLP


def build_dual_transductive_views(X_tr, y_tr, X_unlab, include_p1_grp=False):
    """Build View P2 (transductive overlap) and View P3 (coarse-bin LOO).

    Uses ONLY X_unlab's unlabeled surname and Ticket strings (never y_unlab),
    ensuring zero target leakage into validation or test folds.

    Returns:
        (M_tr, M_un, Ms_tr, Ms_un, L_tr, L_un, Ls_tr, Ls_un,
         wcg_kin_prob_un, rail_die_un, rail_live_un)
    """
    imp = AgeImputer().fit(X_tr)
    xtr = imp.transform(X_tr)
    xun = imp.transform(X_unlab)

    qbf = QuantileBinner(n_age_bins=10, n_fare_bins=13).fit(xtr)
    xtr_f = qbf.transform(xtr)
    xun_f = qbf.transform(xun)

    qbc = QuantileBinner(n_age_bins=5, n_fare_bins=4).fit(xtr)
    xtr_c = qbc.transform(xtr)
    xun_c = qbc.transform(xun)

    yf = np.asarray(y_tr, dtype=float)
    mean_y = float(yf.mean())

    # View P2: overlap-matched surname (family_size > 1) and exact Ticket medians
    cf = set(xtr.loc[xtr["family_size"] > 1, "surname"]) & set(
        xun.loc[xun["family_size"] > 1, "surname"]
    )
    ct = set(xtr.loc[xtr["ticket_size"] > 1, "Ticket"]) & set(
        xun.loc[xun["ticket_size"] > 1, "Ticket"]
    )
    f_mask_tr = xtr["family_size"] > 1
    t_mask_tr = xtr["ticket_size"] > 1
    fmed = pd.Series(yf, index=xtr.index)[f_mask_tr].groupby(xtr.loc[f_mask_tr, "surname"]).median().to_dict()
    tmed = pd.Series(yf, index=xtr.index)[t_mask_tr].groupby(xtr.loc[t_mask_tr, "Ticket"]).median().to_dict()

    def _make_p2(df_f):
        fm = (df_f["family_size"] > 1) & df_f["surname"].isin(cf)
        tm = (df_f["ticket_size"] > 1) & df_f["Ticket"].isin(ct)
        fr = np.where(fm, df_f["surname"].map(fmed).fillna(mean_y), mean_y)
        tr_r = np.where(tm, df_f["Ticket"].map(tmed).fillna(mean_y), mean_y)
        sr = 0.5 * (fr + tr_r)
        sna = 0.5 * (fm.astype(float).to_numpy() + tm.astype(float).to_numpy())
        mat = pd.DataFrame(
            {
                "Pclass_1": (df_f["Pclass"] == 1).astype(float),
                "Pclass_2": (df_f["Pclass"] == 2).astype(float),
                "Pclass_3": (df_f["Pclass"] == 3).astype(float),
                "Sex_f": df_f["is_female"].astype(float),
                "Sex_m": (1 - df_f["is_female"]).astype(float),
                "Married": df_f["is_married"].astype(float),
                "Title_Mr": (df_f["title"] == "Mr").astype(float),
                "Title_MissMrs": df_f["title"].isin(["Miss", "Mrs"]).astype(float),
                "Title_Master": (df_f["title"] == "Master").astype(float),
                "Title_Rare": (df_f["title"] == "Rare").astype(float),
                "FamBin_0": (df_f["family_bin"] == 0).astype(float),
                "FamBin_1": (df_f["family_bin"] == 1).astype(float),
                "FamBin_2": (df_f["family_bin"] == 2).astype(float),
                "FamBin_3": (df_f["family_bin"] == 3).astype(float),
                "Emb_S": (df_f["Embarked"] == "S").astype(float),
                "Emb_C": (df_f["Embarked"] == "C").astype(float),
                "Emb_Q": (df_f["Embarked"] == "Q").astype(float),
                "Deck_U": (df_f["deck"] == "U").astype(float),
                "Deck_ABC": df_f["deck"].isin(["A", "B", "C"]).astype(float),
                "Deck_DE": df_f["deck"].isin(["D", "E"]).astype(float),
                "Deck_FG": df_f["deck"].isin(["F", "G"]).astype(float),
                "TicketCount": df_f["ticket_size"].astype(float),
                "AgeBin": df_f["age_bin"].astype(float),
                "FareBin": df_f["fare_bin"].astype(float),
                "SurviveRate": sr,
                "SurviveRate_NA": sna,
            },
            index=df_f.index,
        )
        return mat, sr, sna

    # View P3: strict LOO WCG + dead-male-kin + coarse 4-bin Fare & 5-bin Age
    wcg_m_tr = (xtr["wcg_member"] == 1).to_numpy()
    w_st = pd.DataFrame({"g": xtr.loc[wcg_m_tr, "group_id"].values, "y": yf[wcg_m_tr]}).groupby("g")["y"].agg(["sum", "count"])
    ws_m, wc_m = w_st["sum"].to_dict(), w_st["count"].to_dict()

    men_tr = (xtr["wcg_member"] == 0).to_numpy()
    men_df = pd.DataFrame(
        {
            "pid": xtr["PassengerId"].to_numpy()[men_tr],
            "t": xtr["Ticket"].to_numpy()[men_tr],
            "s": (xtr["surname"] + "|" + xtr["Pclass"].astype(str) + "|" + xtr["Embarked"]).to_numpy()[men_tr],
            "fm": (xtr["family_size"] > 1).to_numpy()[men_tr],
            "y": yf[men_tr],
        }
    )

    def _make_p3(df_c, is_tr, sr_arr, sna_arr):
        ws = df_c["group_id"].map(ws_m).fillna(0.0).to_numpy(float).copy()
        wc = df_c["group_id"].map(wc_m).fillna(0.0).to_numpy(float).copy()
        if is_tr:
            own = (df_c["wcg_member"] == 1).to_numpy()
            ws -= np.where(own, yf, 0.0)
            wc -= own.astype(float)
        all_d = ((wc > 0) & (ws == 0)).astype(float)
        all_l = ((wc > 0) & (ws == wc)).astype(float)

        q = pd.DataFrame(
            {
                "pid": df_c["PassengerId"].to_numpy(),
                "t": df_c["Ticket"].to_numpy(),
                "s": (df_c["surname"] + "|" + df_c["Pclass"].astype(str) + "|" + df_c["Embarked"]).to_numpy(),
                "fm": (df_c["family_size"] > 1).to_numpy(),
            }
        )
        tl = q.merge(men_df, on="t", suffixes=("", "_m"))[["pid", "pid_m", "y"]]
        sl = q[q["fm"]].merge(men_df[men_df["fm"]], on="s", suffixes=("", "_m"))[["pid", "pid_m", "y"]]
        lk = pd.concat([tl, sl], ignore_index=True)
        lk = lk[lk["pid"] != lk["pid_m"]].drop_duplicates(["pid", "pid_m"])
        kd = df_c["PassengerId"].map(lk[lk["y"] == 0].groupby("pid").size()).fillna(0).to_numpy()
        kl = df_c["PassengerId"].map(lk[lk["y"] == 1].groupby("pid").size()).fillna(0).to_numpy()
        dead_kin = ((wc == 0) & (df_c["Pclass"].to_numpy() == 3) & (kd >= 1) & (kl == 0)).astype(float)

        is_fem = df_c["is_female"].to_numpy() == 1
        is_boy = df_c["is_boy"].to_numpy() == 1
        pclass = df_c["Pclass"].to_numpy()
        live = is_fem.copy()
        live |= is_boy & (pclass <= 2)
        live &= ~(all_d == 1)
        live |= is_boy & (all_l == 1)
        live &= ~(is_fem & (dead_kin == 1))
        live &= ~(is_boy & (dead_kin == 1))
        wk_prob = np.where(live, 0.88, 0.12)

        rail_die = (df_c["wcg_member"].to_numpy() == 1) & ((all_d == 1) | (dead_kin == 1))
        rail_live = ((df_c["wcg_member"].to_numpy() == 1) & (all_l == 1)) | (
            is_boy & (pclass <= 2) & ~(all_d == 1)
        )

        cols = {
            "Pclass": df_c["Pclass"].astype(float),
            "is_female": df_c["is_female"].astype(float),
            "is_boy_p12": ((df_c["is_boy"] == 1) & (df_c["Pclass"] <= 2)).astype(float),
            "is_married": df_c["is_married"].astype(float),
            "family_bin": df_c["family_bin"].astype(float),
            "age_bin5": df_c["age_bin"].astype(float),
            "fare_bin4": df_c["fare_bin"].astype(float),
            "cabin_known": df_c["cabin_known"].astype(float),
            "wcg_all_died": all_d * df_c["wcg_member"].to_numpy(float),
            "wcg_all_survived": all_l * df_c["wcg_member"].to_numpy(float),
            "p3_dead_kin": dead_kin * df_c["wcg_member"].to_numpy(float),
        }
        if include_p1_grp:
            cols["p1_grp_survived"] = (
                (df_c["Pclass"].to_numpy() == 1) & (sr_arr >= 0.99) & (sna_arr > 0)
            ).astype(float)
        return pd.DataFrame(cols, index=df_c.index), wk_prob, rail_die, rail_live

    M_tr, sr_tr, sna_tr = _make_p2(xtr_f)
    M_un, sr_un, sna_un = _make_p2(xun_f)
    sc_m = StandardScaler().fit(M_tr)
    Ms_tr = pd.DataFrame(sc_m.transform(M_tr), columns=M_tr.columns, index=M_tr.index)
    Ms_un = pd.DataFrame(sc_m.transform(M_un), columns=M_un.columns, index=M_un.index)

    L_tr, _, _, _ = _make_p3(xtr_c, True, sr_tr, sna_tr)
    L_un, wk_un, rd_un, rl_un = _make_p3(xun_c, False, sr_un, sna_un)
    sc_l = StandardScaler().fit(L_tr)
    Ls_tr = pd.DataFrame(sc_l.transform(L_tr), columns=L_tr.columns, index=L_tr.index)
    Ls_un = pd.DataFrame(sc_l.transform(L_un), columns=L_un.columns, index=L_un.index)

    return M_tr, M_un, Ms_tr, Ms_un, L_tr, L_un, Ls_tr, Ls_un, wk_un, rd_un, rl_un


def apply_transductive_rail(probs, rail_die, rail_live, low=0.08, high=0.92):
    """Apply symmetric WCG unanimity + Pclass 3 dead-kin + Pclass 1/2 boy rail."""
    p = np.asarray(probs, dtype=float).copy()
    p = np.where(rail_die, np.minimum(p, low), p)
    p = np.where(rail_live, np.maximum(p, high), p)
    return p


def build_v5_zoo(seed=SEED, n_jobs=1):
    """Return ordered list of (name, view_key, estimator) for the 16-model v5 zoo.

    view_key is one of:
        "p2_raw": unscaled transductive overlap view (tree models)
        "p2_scaled": scaled transductive overlap view (linear/SVM/MLP bagging)
        "p3_raw": unscaled coarse-bin LOO view (tree/GBDT models)
        "p3_scaled": scaled coarse-bin LOO view (linear/LDA/SVM/MLP models)
    """
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        # Pillar 2: 8 Random-Subspace Transductive models
        (
            "sub_rf",
            "p2_raw",
            RandomForestClassifier(
                n_estimators=600, max_depth=7, min_samples_leaf=8,
                max_features="sqrt", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "sub_et",
            "p2_raw",
            ExtraTreesClassifier(
                n_estimators=600, max_depth=7, min_samples_leaf=7,
                max_features="sqrt", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "sub_lgb",
            "p2_raw",
            LGBMClassifier(
                n_estimators=220, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=22, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.5, feature_fraction_bynode=0.22,
                reg_lambda=8.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "sub_xgb",
            "p2_raw",
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=7, subsample=0.75, colsample_bytree=0.5,
                colsample_bynode=0.25, reg_lambda=6.0, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "sub_cat",
            "p2_raw",
            CatBoostClassifier(
                iterations=320, depth=4, learning_rate=0.025, l2_leaf_reg=10.0,
                rsm=0.24, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "bag_lr",
            "p2_scaled",
            BaggingClassifier(
                LogisticRegression(C=0.15, max_iter=500),
                n_estimators=40, max_samples=0.8, max_features=0.42,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "bag_svc",
            "p2_scaled",
            BaggingClassifier(
                SVC(C=0.8, gamma="scale", probability=True, random_state=seed),
                n_estimators=25, max_samples=0.8, max_features=0.42,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "bag_mlp",
            "p2_scaled",
            BaggingClassifier(
                TabularResMLP(width=48, dropout=0.25, epochs=45, swa_epochs=10, random_state=seed),
                n_estimators=8, max_samples=0.85, max_features=0.55,
                random_state=seed, n_jobs=1,
            ),
        ),
        # Pillar 3: 8 Parsimonious Coarse-Bin Strict-LOO models
        (
            "loo_cat",
            "p3_raw",
            CatBoostClassifier(
                iterations=350, depth=4, learning_rate=0.03, l2_leaf_reg=6.0,
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "loo_xgb",
            "p3_raw",
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.03,
                min_child_weight=5, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=4.0, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "loo_lgb",
            "p3_raw",
            LGBMClassifier(
                n_estimators=220, num_leaves=7, learning_rate=0.03,
                min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                reg_lambda=4.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "loo_hgb",
            "p3_raw",
            HistGradientBoostingClassifier(
                max_iter=180, max_depth=3, learning_rate=0.04,
                min_samples_leaf=20, l2_regularization=3.0, random_state=seed,
            ),
        ),
        (
            "loo_lr",
            "p3_scaled",
            LogisticRegression(C=0.4, max_iter=1000),
        ),
        (
            "loo_lda",
            "p3_scaled",
            LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        ),
        (
            "loo_svc",
            "p3_scaled",
            SVC(C=1.0, gamma="scale", probability=True, random_state=seed),
        ),
        (
            "loo_mlp",
            "p3_scaled",
            TabularResMLP(width=48, dropout=0.25, epochs=50, swa_epochs=12, random_state=seed),
        ),
    ]

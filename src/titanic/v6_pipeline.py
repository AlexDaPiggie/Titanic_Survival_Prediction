"""v6.2 zero-self-leakage dual-granularity View S pipeline and joint Multi-Swarm.

Stream S1 (Fine-Binned Subspace: AgeBin 10, FareBin 13, p_drop=0.20):
    26 clean binned features with strict-LOO SurviveRate gated so adult men
    never receive surviving-wife inflation (only dead-group signal), separate
    Title_Master_P12 and Title_Master_P3 (zero Boy_Small blind-spot trap),
    paired with strong random feature subspace regularization.

Stream S2 (Coarse-Binned Subspace: AgeBin 5, FareBin 5, p_drop=0.25):
    Same leak-free 26-column representation with coarser quantile bins for
    structural feature-view diversity across 5 ML frameworks.

Joint Multi-Swarm Optimizer:
    Combines 5 swarm algorithms (PSO, GWO, WOA, ACOR, DE) minimizing strictly
    proper joint loss (0.50*CV10 + 0.35*SGKF10 + 0.15*Contested + L2 reg) with
    capped simplex weights (max_weight <= 0.16) and fixed 0.50 threshold.
"""

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.ensemble import (
    BaggingClassifier,
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from titanic.config import SEED
from titanic.encoders import AgeImputer, QuantileBinner
from titanic.evaluate import EPS
from titanic.neural import TabularResMLP
from titanic.swarm import (
    _run_de,
    _run_mealpy,
    _run_pso,
    pool_predictions,
    project_capped_simplex,
)


def build_v6_views(X_tr, y_tr, X_unlab, p_drop=0.0, drop_seed=SEED):
    """Build View S1 (fine 10x13) and View S2 (coarse 5x5) leak-free.

    Fits AgeImputer, QuantileBinner(10, 13), QuantileBinner(5, 5), and
    StandardScaler strictly on X_tr. Applies group-level dropout (p_drop)
    only on X_tr, never on X_unlab.

    Returns:
        (S1_tr, S1_un, S1s_tr, S1s_un, S2_tr, S2_un, S2s_tr, S2s_un,
         wc_un, wcg_kin_prob_un, rail_die_un, rail_live_un)
    """
    imp = AgeImputer().fit(X_tr)
    a = imp.transform(X_tr)
    b = imp.transform(X_unlab)

    qb10 = QuantileBinner(n_age_bins=10, n_fare_bins=13).fit(a)
    a10 = qb10.transform(a)
    b10 = qb10.transform(b)

    qb5 = QuantileBinner(n_age_bins=5, n_fare_bins=5).fit(a)
    a5 = qb5.transform(a)
    b5 = qb5.transform(b)

    yf = np.asarray(y_tr, dtype=float)
    gp = float(yf.mean())

    w_m = (a["wcg_member"] == 1).to_numpy()
    ws_d = pd.Series(yf[w_m]).groupby(a.loc[w_m, "group_id"].values).sum().to_dict()
    wc_d = pd.Series(yf[w_m]).groupby(a.loc[w_m, "group_id"].values).count().to_dict()
    md_d = a[(a["wcg_member"] == 0) & (yf == 0)].groupby("group_id").size().to_dict()
    ml_d = a[(a["wcg_member"] == 0) & (yf == 1)].groupby("group_id").size().to_dict()
    as_d = pd.Series(yf).groupby(a["group_id"].values).sum().to_dict()
    ac_d = pd.Series(yf).groupby(a["group_id"].values).count().to_dict()

    drop_gids = set()
    if p_drop > 0.0:
        rng = np.random.default_rng(drop_seed)
        ug = a["group_id"].unique()
        drop_gids = set(ug[rng.random(len(ug)) < p_drop])

    def _fe_s(d, is_tr):
        ws = d["group_id"].map(ws_d).fillna(0.0).to_numpy(float).copy()
        wc = d["group_id"].map(wc_d).fillna(0.0).to_numpy(float).copy()
        md = d["group_id"].map(md_d).fillna(0.0).to_numpy(float).copy()
        ml = d["group_id"].map(ml_d).fillna(0.0).to_numpy(float).copy()
        asum = d["group_id"].map(as_d).fillna(0.0).to_numpy(float).copy()
        acnt = d["group_id"].map(ac_d).fillna(0.0).to_numpy(float).copy()
        if is_tr:
            own_w = (d["wcg_member"] == 1).to_numpy()
            ws -= np.where(own_w, yf, 0.0)
            wc -= own_w.astype(float)
            md -= ((d["wcg_member"] == 0).to_numpy() & (yf == 0)).astype(float)
            ml -= ((d["wcg_member"] == 0).to_numpy() & (yf == 1)).astype(float)
            asum -= yf
            acnt -= 1.0
            if drop_gids:
                dm = d["group_id"].isin(drop_gids).to_numpy()
                ws = np.where(dm, 0.0, ws)
                wc = np.where(dm, 0.0, wc)
                md = np.where(dm, 0.0, md)
                ml = np.where(dm, 0.0, ml)
                asum = np.where(dm, 0.0, asum)
                acnt = np.where(dm, 0.0, acnt)

        wcg_m = (d["wcg_member"] == 1).to_numpy()
        wcg_all_d = wcg_m & (wc >= 1) & (ws == 0)
        wcg_all_l = wcg_m & (wc >= 1) & (ws == wc)
        p3_dk = wcg_m & (wc == 0) & (d["Pclass"].to_numpy() == 3) & (md >= 1) & (ml == 0)

        is_fem = d["is_female"].to_numpy() == 1
        is_boy = d["is_boy"].to_numpy() == 1
        pcl = d["Pclass"].to_numpy()
        live_rule = is_fem.copy() | (is_boy & (pcl <= 2))
        live_rule &= ~wcg_all_d
        live_rule |= is_boy & wcg_all_l
        live_rule &= ~p3_dk
        wk_prob = np.where(live_rule, 0.88, 0.12)

        rail_die = wcg_all_d.copy()
        rail_live = wcg_all_l | (is_boy & (pcl <= 2) & ~wcg_all_d)

        raw_rate = np.where(acnt >= 1, asum / np.maximum(acnt, 1.0), gp)
        sr = np.where(
            wcg_m & (acnt >= 1),
            raw_rate,
            np.where((~wcg_m) & (acnt >= 1) & (asum == 0), 0.0, gp),
        )
        sna = np.where(
            (wcg_m & (acnt >= 1)) | ((~wcg_m) & (acnt >= 1) & (asum == 0)),
            1.0,
            0.0,
        )
        mat = pd.DataFrame(
            {
                "Pclass_1": (d["Pclass"] == 1).astype(float),
                "Pclass_2": (d["Pclass"] == 2).astype(float),
                "Pclass_3": (d["Pclass"] == 3).astype(float),
                "Sex_f": d["is_female"].astype(float),
                "Married": d["is_married"].astype(float),
                "Title_Mr": (d["title"] == "Mr").astype(float),
                "Title_MissMrs": d["title"].isin(["Miss", "Mrs"]).astype(float),
                "Title_Master_P12": ((d["title"] == "Master") & (d["Pclass"] <= 2)).astype(float),
                "Title_Master_P3": ((d["title"] == "Master") & (d["Pclass"] == 3)).astype(float),
                "Title_Rare": (d["title"] == "Rare").astype(float),
                "FamBin_0": (d["max_group_size"] == 1).astype(float),
                "FamBin_1": ((d["max_group_size"] >= 2) & (d["max_group_size"] <= 4)).astype(float),
                "FamBin_2": ((d["max_group_size"] >= 5) & (d["max_group_size"] <= 6)).astype(float),
                "FamBin_3": (d["max_group_size"] >= 7).astype(float),
                "Emb_S": (d["Embarked"] == "S").astype(float),
                "Emb_C": (d["Embarked"] == "C").astype(float),
                "Emb_Q": (d["Embarked"] == "Q").astype(float),
                "Deck_U": (d["deck"] == "U").astype(float),
                "Deck_ABC": d["deck"].isin(["A", "B", "C"]).astype(float),
                "Deck_DE": d["deck"].isin(["D", "E"]).astype(float),
                "Deck_FG": d["deck"].isin(["F", "G"]).astype(float),
                "TicketCount": d["ticket_size"].astype(float),
                "AgeBin": d["age_bin"].astype(float),
                "FareBin": d["fare_bin"].astype(float),
                "SurviveRate": sr,
                "SurviveRate_NA": sna,
            },
            index=d.index,
        )
        return mat, wc, wk_prob, rail_die, rail_live

    S1_tr, _, _, _, _ = _fe_s(a10, True)
    S1_un, wc_un, wk_un, rd_un, rl_un = _fe_s(b10, False)
    sc1 = StandardScaler().fit(S1_tr)
    S1s_tr = pd.DataFrame(sc1.transform(S1_tr), columns=S1_tr.columns, index=S1_tr.index)
    S1s_un = pd.DataFrame(sc1.transform(S1_un), columns=S1_un.columns, index=S1_un.index)

    S2_tr, _, _, _, _ = _fe_s(a5, True)
    S2_un, _, _, _, _ = _fe_s(b5, False)
    sc2 = StandardScaler().fit(S2_tr)
    S2s_tr = pd.DataFrame(sc2.transform(S2_tr), columns=S2_tr.columns, index=S2_tr.index)
    S2s_un = pd.DataFrame(sc2.transform(S2_un), columns=S2_un.columns, index=S2_un.index)

    return S1_tr, S1_un, S1s_tr, S1s_un, S2_tr, S2_un, S2s_tr, S2s_un, wc_un, wk_un, rd_un, rl_un


def apply_v6_rail(probs, rail_die, rail_live, low=0.06, high=0.94):
    """Apply indisputable WCG unanimity + Pclass 1/2 boy safety rail only."""
    p = np.asarray(probs, dtype=float).copy()
    p = np.where(rail_die, np.minimum(p, low), p)
    p = np.where(rail_live, np.maximum(p, high), p)
    return p


def build_v6_zoo(seed=SEED, n_jobs=1):
    """Return ordered list of (name, view_key, p_drop, estimator) for 16-model v6.2 zoo."""
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    return [
        # Stream S1 (fine 10x13 bins, p_drop=0.20): 8 models
        (
            "s1_rf",
            "s1_raw",
            0.20,
            RandomForestClassifier(
                n_estimators=600, max_depth=7, min_samples_leaf=7,
                max_features="sqrt", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "s1_et",
            "s1_raw",
            0.20,
            ExtraTreesClassifier(
                n_estimators=600, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "s1_cat",
            "s1_raw",
            0.20,
            CatBoostClassifier(
                iterations=350, depth=4, learning_rate=0.025, l2_leaf_reg=9.0,
                rsm=0.25, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed,
            ),
        ),
        (
            "s1_lgb",
            "s1_raw",
            0.20,
            LGBMClassifier(
                n_estimators=220, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=20, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.5, feature_fraction_bynode=0.25,
                reg_lambda=7.0, verbose=-1, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "s1_xgb",
            "s1_raw",
            0.20,
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=6, subsample=0.75, colsample_bytree=0.5,
                colsample_bynode=0.25, reg_lambda=6.0, random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "s1_hgb",
            "s1_raw",
            0.20,
            HistGradientBoostingClassifier(
                max_iter=180, max_depth=3, learning_rate=0.03,
                min_samples_leaf=18, l2_regularization=4.0, random_state=seed,
            ),
        ),
        (
            "s1_blr",
            "s1_scaled",
            0.20,
            BaggingClassifier(
                LogisticRegression(C=0.20, max_iter=500),
                n_estimators=40, max_samples=0.8, max_features=0.45,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        (
            "s1_bsvc",
            "s1_scaled",
            0.20,
            BaggingClassifier(
                SVC(C=0.9, gamma="scale", probability=True, random_state=seed),
                n_estimators=25, max_samples=0.8, max_features=0.45,
                random_state=seed, n_jobs=n_jobs,
            ),
        ),
        # Stream S2 (coarse 5x5 bins, p_drop=0.25): 8 models
        (
            "s2_rf",
            "s2_raw",
            0.25,
            RandomForestClassifier(
                n_estimators=600, max_depth=7, min_samples_leaf=6,
                max_features="sqrt", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "s2_et",
            "s2_raw",
            0.25,
            ExtraTreesClassifier(
                n_estimators=600, max_depth=7, min_samples_leaf=5,
                max_features="sqrt", random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "s2_cat",
            "s2_raw",
            0.25,
            CatBoostClassifier(
                iterations=350, depth=4, learning_rate=0.025, l2_leaf_reg=8.0,
                rsm=0.30, subsample=0.75, bootstrap_type="Bernoulli",
                verbose=False, allow_writing_files=False, thread_count=n_jobs, random_seed=seed + 1,
            ),
        ),
        (
            "s2_lgb",
            "s2_raw",
            0.25,
            LGBMClassifier(
                n_estimators=220, num_leaves=6, max_depth=3, learning_rate=0.025,
                min_child_samples=18, subsample=0.75, subsample_freq=1,
                colsample_bytree=0.6, feature_fraction_bynode=0.30,
                reg_lambda=6.0, verbose=-1, random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "s2_xgb",
            "s2_raw",
            0.25,
            XGBClassifier(
                n_estimators=220, max_depth=3, learning_rate=0.025,
                min_child_weight=6, subsample=0.75, colsample_bytree=0.6,
                colsample_bynode=0.30, reg_lambda=6.0, random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "s2_hgb",
            "s2_raw",
            0.25,
            HistGradientBoostingClassifier(
                max_iter=180, max_depth=3, learning_rate=0.03,
                min_samples_leaf=18, l2_regularization=4.0, random_state=seed + 1,
            ),
        ),
        (
            "s2_blr",
            "s2_scaled",
            0.25,
            BaggingClassifier(
                LogisticRegression(C=0.25, max_iter=500),
                n_estimators=40, max_samples=0.8, max_features=0.50,
                random_state=seed + 1, n_jobs=n_jobs,
            ),
        ),
        (
            "s2_bmlp",
            "s2_scaled",
            0.25,
            BaggingClassifier(
                TabularResMLP(width=48, dropout=0.25, epochs=45, swa_epochs=10, random_state=seed + 1),
                n_estimators=6, max_samples=0.85, max_features=0.55,
                random_state=seed + 1, n_jobs=1,
            ),
        ),
    ]


def _proper_loss(y, p):
    pc = np.clip(np.asarray(p, dtype=float), EPS, 1.0 - EPS)
    yf = np.asarray(y, dtype=float)
    ll = float(-np.mean(yf * np.log(pc) + (1.0 - yf) * np.log(1.0 - pc)))
    br = float(np.mean((pc - yf) ** 2))
    return 0.70 * ll + 0.30 * br


def fit_v6_joint_swarm(
    P_cv10,
    P_sgkf,
    y,
    contested_mask,
    space="prob",
    max_weight=0.16,
    l2_reg=0.015,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    fast=False,
    seed=SEED,
):
    """Fit 5-algorithm Multi-Swarm consensus weights on joint proper loss."""
    from mealpy.swarm_based import ACOR, GWO, WOA

    P10 = np.asarray(P_cv10, dtype=float)
    PSG = np.asarray(P_sgkf, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    cmask = np.asarray(contested_mask, dtype=bool)
    m = P10.shape[0]
    unif = np.full(m, 1.0 / m)

    lb = np.zeros(m, dtype=float)
    ub = np.ones(m, dtype=float)

    def obj(vec):
        w = project_capped_simplex(vec, max_weight=max_weight)
        p10 = pool_predictions(P10, w, mode=space)
        psg = pool_predictions(PSG, w, mode=space)
        loss = 0.50 * _proper_loss(y_arr, p10) + 0.35 * _proper_loss(y_arr, psg)
        if cmask.any():
            loss += 0.15 * _proper_loss(y_arr[cmask], p10[cmask])
        else:
            loss += 0.15 * _proper_loss(y_arr, p10)
        loss += l2_reg * float(np.sum((w - unif) ** 2))
        return float(loss)

    n_part = 16 if fast else 24
    n_iter = 24 if fast else 45
    pop = 14 if fast else 20
    ep = 20 if fast else 40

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
            pos = _run_de(obj, lb, ub, maxiter=ep, popsize=8 if fast else 10, seed=s)
        else:
            raise ValueError(f"Unknown swarm algorithm: {algo}")
        w_a = project_capped_simplex(pos, max_weight=max_weight)
        weight_list.append(w_a)
        per_algo[algo] = w_a

    w_cons = project_capped_simplex(np.mean(weight_list, axis=0), max_weight=max_weight)
    return {
        "weights": w_cons,
        "per_algo": per_algo,
        "loss": obj(w_cons),
    }


def compute_contested_masks(X, wc_oof):
    """Return dict of boolean masks for the 3 contested Titanic segments."""
    wc = np.asarray(wc_oof, dtype=float)
    p3_fem = ((X["Pclass"] == 3) & (X["is_female"] == 1)).to_numpy() & (wc < 0.5)
    p3_boy = ((X["Pclass"] == 3) & (X["title"] == "Master")).to_numpy()
    p1_men = ((X["Pclass"] == 1) & (X["wcg_member"] == 0)).to_numpy()
    return {
        "P3_Fem_noWCG": p3_fem,
        "P3_Boys_all": p3_boy,
        "P1_Men_all": p1_men,
        "ALL_CONTESTED": p3_fem | p3_boy | p1_men,
    }


def nested_v6_swarm_cv(
    P_cv10_reps,
    P_sgkf,
    y,
    X,
    wc_oof,
    rail_die_reps,
    rail_live_reps,
    space="prob",
    use_rail=True,
    max_weight=0.16,
    l2_reg=0.015,
    fast=False,
    seed=SEED,
):
    """Strict 5-fold group-nested CV for the v6.2 joint Multi-Swarm ensemble."""
    y_np = np.asarray(y, dtype=int)
    n_models, n_reps, n_rows = P_cv10_reps.shape
    P10_mean = P_cv10_reps.mean(axis=1)
    segs = compute_contested_masks(X, wc_oof)
    cmask = segs["ALL_CONTESTED"]

    oof_cv10 = np.zeros((n_reps, n_rows), dtype=float)
    oof_sgkf = np.zeros(n_rows, dtype=float)

    sgkf5 = StratifiedGroupKFold(n_splits=5)
    for fi, (tr_i, va_i) in enumerate(sgkf5.split(X, y_np, X["group_id"])):
        fit = fit_v6_joint_swarm(
            P10_mean[:, tr_i],
            P_sgkf[:, tr_i],
            y_np[tr_i],
            cmask[tr_i],
            space=space,
            max_weight=max_weight,
            l2_reg=l2_reg,
            fast=fast,
            seed=seed + 37 * fi,
        )
        w = fit["weights"]
        for r in range(n_reps):
            p_r = pool_predictions(P_cv10_reps[:, r, va_i], w, mode=space)
            if use_rail:
                p_r = apply_v6_rail(p_r, rail_die_reps[r, va_i], rail_live_reps[r, va_i])
            oof_cv10[r, va_i] = p_r
        oof_sgkf[va_i] = pool_predictions(P_sgkf[:, va_i], w, mode=space)

    full_fit = fit_v6_joint_swarm(
        P10_mean,
        P_sgkf,
        y_np,
        cmask,
        space=space,
        max_weight=max_weight,
        l2_reg=l2_reg,
        fast=False,
        seed=seed,
    )

    p10_avg = oof_cv10.mean(axis=0)
    joint_loss = (
        0.50 * _proper_loss(y_np, p10_avg)
        + 0.35 * _proper_loss(y_np, oof_sgkf)
        + 0.15 * _proper_loss(y_np[cmask], p10_avg[cmask])
    )
    metrics = {
        "space": space,
        "use_rail": bool(use_rail),
        "joint_loss": float(joint_loss),
        "cv10_acc": float(np.mean([accuracy_score(y_np, oof_cv10[r] >= 0.5) for r in range(n_reps)])),
        "cv10_ll": float(log_loss(y_np, np.clip(p10_avg, EPS, 1.0 - EPS))),
        "cv10_brier": float(brier_score_loss(y_np, p10_avg)),
        "sgkf10_acc": float(accuracy_score(y_np, oof_sgkf >= 0.5)),
        "sgkf10_ll": float(log_loss(y_np, np.clip(oof_sgkf, EPS, 1.0 - EPS))),
        "sgkf10_brier": float(brier_score_loss(y_np, oof_sgkf)),
        "contested": {},
    }
    for sn in ("P3_Fem_noWCG", "P3_Boys_all", "P1_Men_all"):
        m = segs[sn]
        metrics["contested"][sn] = {
            "n": int(m.sum()),
            "cv10_acc": float(accuracy_score(y_np[m], p10_avg[m] >= 0.5)),
            "cv10_ll": float(log_loss(y_np[m], np.clip(p10_avg[m], EPS, 1.0 - EPS))),
            "sgkf_acc": float(accuracy_score(y_np[m], oof_sgkf[m] >= 0.5)),
            "sgkf_ll": float(log_loss(y_np[m], np.clip(oof_sgkf[m], EPS, 1.0 - EPS))),
        }

    return oof_cv10, oof_sgkf, full_fit["weights"], metrics


V6_FAMILY_MAP = {
    "fam_rf": ["s1_rf", "s2_rf"],
    "fam_et": ["s1_et", "s2_et"],
    "fam_cat": ["s1_cat", "s2_cat"],
    "fam_hgb": ["s1_hgb", "s2_hgb"],
    "fam_lgb": ["s1_lgb", "s2_lgb"],
    "fam_xgb": ["s1_xgb", "s2_xgb"],
    "fam_lin": ["s1_blr", "s2_blr", "s1_bsvc"],
}


def fit_v6_family_swarm(
    P_cv10,
    P_sgkf,
    y,
    contested_mask,
    mode="logit",
    max_weight=0.22,
    l2_reg=0.03,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    fast=False,
    seed=SEED,
):
    """Fit 5-algorithm Multi-Swarm consensus weights across 7 capped model families."""
    from mealpy.swarm_based import ACOR, GWO, WOA

    P10 = np.asarray(P_cv10, dtype=float)
    PSG = np.asarray(P_sgkf, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    cmask = np.asarray(contested_mask, dtype=bool)
    m = P10.shape[0]
    unif = np.full(m, 1.0 / m)
    lb = np.zeros(m, dtype=float)
    ub = np.ones(m, dtype=float)

    def obj(vec):
        w = project_capped_simplex(vec, max_weight=max_weight)
        p10 = pool_predictions(P10, w, mode=mode)
        psg = pool_predictions(PSG, w, mode=mode)
        err10 = float(
            np.mean(
                y_arr * (1.0 - expit((p10 - 0.5) / 0.04))
                + (1.0 - y_arr) * expit((p10 - 0.5) / 0.04)
            )
        )
        errsg = float(
            np.mean(
                y_arr * (1.0 - expit((psg - 0.5) / 0.04))
                + (1.0 - y_arr) * expit((psg - 0.5) / 0.04)
            )
        )
        loss = (
            0.35 * _proper_loss(y_arr, p10)
            + 0.25 * _proper_loss(y_arr, psg)
            + 0.15 * (_proper_loss(y_arr[cmask], p10[cmask]) if cmask.any() else _proper_loss(y_arr, p10))
            + 0.15 * err10
            + 0.10 * errsg
            + l2_reg * float(np.sum((w - unif) ** 2))
        )
        return float(loss)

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


def nested_v6_family_swarm_cv(
    P_cv10_reps,
    P_sgkf,
    y,
    X,
    wc_oof,
    rail_die_reps,
    rail_live_reps,
    mode="logit",
    max_weight=0.22,
    l2_reg=0.03,
    fast=False,
    seed=SEED,
):
    """Strict 5-fold group-nested CV for the 7-family capped Multi-Swarm."""
    y_np = np.asarray(y, dtype=int)
    n_models, n_reps, n_rows = P_cv10_reps.shape
    P10_mean = P_cv10_reps.mean(axis=1)
    segs = compute_contested_masks(X, wc_oof)
    cmask = segs["ALL_CONTESTED"]

    oof_cv10 = np.zeros((n_reps, n_rows), dtype=float)
    oof_sgkf = np.zeros(n_rows, dtype=float)

    sgkf5 = StratifiedGroupKFold(n_splits=5)
    for fi, (tr_i, va_i) in enumerate(sgkf5.split(X, y_np, X["group_id"])):
        fit = fit_v6_family_swarm(
            P10_mean[:, tr_i],
            P_sgkf[:, tr_i],
            y_np[tr_i],
            cmask[tr_i],
            mode=mode,
            max_weight=max_weight,
            l2_reg=l2_reg,
            fast=fast,
            seed=seed + 37 * fi,
        )
        w = fit["weights"]
        for r in range(n_reps):
            p_r = pool_predictions(P_cv10_reps[:, r, va_i], w, mode=mode)
            oof_cv10[r, va_i] = apply_v6_rail(p_r, rail_die_reps[r, va_i], rail_live_reps[r, va_i])
        oof_sgkf[va_i] = pool_predictions(P_sgkf[:, va_i], w, mode=mode)

    full_fit = fit_v6_family_swarm(
        P10_mean,
        P_sgkf,
        y_np,
        cmask,
        mode=mode,
        max_weight=max_weight,
        l2_reg=l2_reg,
        fast=fast,
        seed=seed,
    )

    p10_avg = oof_cv10.mean(axis=0)
    err10 = float(
        np.mean(
            y_np * (1.0 - expit((p10_avg - 0.5) / 0.04))
            + (1.0 - y_np) * expit((p10_avg - 0.5) / 0.04)
        )
    )
    errsg = float(
        np.mean(
            y_np * (1.0 - expit((oof_sgkf - 0.5) / 0.04))
            + (1.0 - y_np) * expit((oof_sgkf - 0.5) / 0.04)
        )
    )
    joint_obj = (
        0.35 * _proper_loss(y_np, p10_avg)
        + 0.25 * _proper_loss(y_np, oof_sgkf)
        + 0.15 * _proper_loss(y_np[cmask], p10_avg[cmask])
        + 0.15 * err10
        + 0.10 * errsg
    )
    metrics = {
        "mode": mode,
        "joint_obj": float(joint_obj),
        "rep_cv10_acc": float(np.mean([accuracy_score(y_np, oof_cv10[r] >= 0.5) for r in range(n_reps)])),
        "mean_oof_acc": float(accuracy_score(y_np, p10_avg >= 0.5)),
        "cv10_ll": float(log_loss(y_np, np.clip(p10_avg, EPS, 1.0 - EPS))),
        "cv10_brier": float(brier_score_loss(y_np, p10_avg)),
        "sgkf10_acc": float(accuracy_score(y_np, oof_sgkf >= 0.5)),
        "sgkf10_ll": float(log_loss(y_np, np.clip(oof_sgkf, EPS, 1.0 - EPS))),
        "sgkf10_brier": float(brier_score_loss(y_np, oof_sgkf)),
        "contested": {},
    }
    for sn in ("P3_Fem_noWCG", "P3_Boys_all", "P1_Men_all"):
        m = segs[sn]
        metrics["contested"][sn] = {
            "n": int(m.sum()),
            "cv10_acc": float(accuracy_score(y_np[m], p10_avg[m] >= 0.5)),
            "cv10_ll": float(log_loss(y_np[m], np.clip(p10_avg[m], EPS, 1.0 - EPS))),
            "sgkf_acc": float(accuracy_score(y_np[m], oof_sgkf[m] >= 0.5)),
            "sgkf_ll": float(log_loss(y_np[m], np.clip(oof_sgkf[m], EPS, 1.0 - EPS))),
        }

    return oof_cv10, oof_sgkf, full_fit["weights"], metrics

"""Build v9_p3f_swarm: WCG + Deotte 5-framework P3_Fem_noWCG Multi-Swarm + adult-male gate.

Runs SGKF10 and SPLIT3_PLAN (3x15) for the 5-framework P3_Fem specialist zoo
trained exclusively on Pclass 3 females using 10 clean physical features, fits
strict 5-fold group-nested Multi-Swarm weights and inner-CV blend alpha on
P3_Fem_noWCG rows atop the v7_forest6_swarm backbone, protects Pclass 1/2 women,
gates all adult males (Mr + Rare) and non-unanimous Pclass 3 boys at 0.58,
compares paired group-bootstrap vs v7_forest6_swarm, and writes
reports/modal_v9_bundle.npz and reports/modal_v9_summary.json.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from titanic.config import REPORTS, SEED
from titanic.data import load_raw
from titanic.evaluate import CVResult, EPS, SPLIT3_PLAN, compare
from titanic.features import build_frames
from titanic.runs import log_experiment, save_run
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import build_v6_views
from titanic.v8_mega import _blend_p3f
from titanic.v9_specialist import (
    apply_v9_gate,
    build_p3f_features,
    build_p3f_zoo,
    nested_v9_p3f_swarm_cv,
)


def main():
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    train_raw, test_raw = load_raw()
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = np.ascontiguousarray(y.to_numpy(int), dtype=np.int64)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)
    n_train = len(X)
    n_test = len(X_test)
    p3f_all = ((X["Pclass"].to_numpy() == 3) & (X["is_female"].to_numpy() == 1))

    v7_path = REPORTS / "modal_v7_bundle.npz"
    b7 = np.load(v7_path)
    oof_v7 = np.array(b7["ens_oof3__v7_forest6_swarm"], dtype=np.float64, copy=True)
    p7_test = np.array(b7["ens_test__v7_forest6_swarm"], dtype=np.float64, copy=True)
    pred7_test = np.array(b7["ens_pred__v7_forest6_swarm"], dtype=np.int64, copy=True)

    zoo = build_p3f_zoo(seed=SEED, n_jobs=1)
    mnames = [z[0] for z in zoo]
    n_models = len(zoo)

    # 1. Honest SGKF10 audit on Pclass 3 females (entire families held out together)
    dummy = np.zeros((n_train, 1), dtype=np.float64)
    oof_sgkf = np.zeros((n_models, n_train), dtype=np.float64)
    for tr_i, va_i in StratifiedGroupKFold(n_splits=10).split(dummy, y_np, groups):
        F_tr, F_va = build_p3f_features(
            train_raw.iloc[tr_i], train_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        tr_sub = tr_i[p3f_all[tr_i]]
        F_sub = np.ascontiguousarray(F_tr[p3f_all[tr_i]], dtype=np.float64)
        y_sub = np.ascontiguousarray(y_np[tr_sub], dtype=np.int64)
        for mi, (_, est) in enumerate(zoo):
            oof_sgkf[mi, va_i] = clone(est).fit(F_sub, y_sub).predict_proba(F_va)[:, 1]

    sgkf_eq_p3f = float(accuracy_score(y_np[p3f_all], oof_sgkf.mean(axis=0)[p3f_all] >= 0.50))
    sgkf_eq_ll = float(log_loss(y_np[p3f_all], np.clip(oof_sgkf.mean(axis=0)[p3f_all], EPS, 1.0 - EPS)))
    print(f"[SGKF10 P3_Fem n={int(p3f_all.sum())}] 5-fw eq: acc={sgkf_eq_p3f:.4f} ll={sgkf_eq_ll:.4f}")
    for mi, mn in enumerate(mnames):
        acc_m = float(accuracy_score(y_np[p3f_all], oof_sgkf[mi, p3f_all] >= 0.50))
        ll_m = float(log_loss(y_np[p3f_all], np.clip(oof_sgkf[mi, p3f_all], EPS, 1.0 - EPS)))
        print(f"  {mn:<9}: acc={acc_m:.4f} ll={ll_m:.4f}")

    # 2. Full SPLIT3_PLAN (3x15) OOF for all 5 P3F models + WCG rail masks
    n_reps = SPLIT3_PLAN.n_repeats
    P_oof = np.zeros((n_models, n_reps, n_train), dtype=np.float64)
    wc_o = np.zeros((n_reps, n_train), dtype=np.float64)
    rd_o = np.zeros((n_reps, n_train), dtype=bool)
    rl_o = np.zeros((n_reps, n_train), dtype=bool)

    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        wc_v, _, rd_v, rl_v = build_v6_views(X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i], p_drop=0.0)[8:]
        wc_o[rep, va_i] = wc_v
        rd_o[rep, va_i] = rd_v
        rl_o[rep, va_i] = rl_v

        F_tr, F_va = build_p3f_features(
            train_raw.iloc[tr_i], train_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        tr_sub = tr_i[p3f_all[tr_i]]
        F_sub = np.ascontiguousarray(F_tr[p3f_all[tr_i]], dtype=np.float64)
        y_sub = np.ascontiguousarray(y_np[tr_sub], dtype=np.int64)
        for mi, (_, est) in enumerate(zoo):
            P_oof[mi, rep, va_i] = clone(est).fit(F_sub, y_sub).predict_proba(F_va)[:, 1]

    # 3. Strict 5-fold group-nested Multi-Swarm CV + inner-CV alpha selection
    oof_v9, w_win, alpha_win, met = nested_v9_p3f_swarm_cv(
        P_oof, oof_v7, y_np, X, wc_o, rd_o, rl_o,
        alphas=(0.50, 0.75, 1.00), thr_male=0.58, thr_p3b=0.58,
        max_weight=0.35, l2_reg=0.04, fast=False, seed=SEED,
    )

    res_v7 = CVResult("v7_forest6_swarm", SPLIT3_PLAN, oof_v7, 0.0)
    res_v9 = CVResult("v9_p3f_swarm", SPLIT3_PLAN, oof_v9, 0.0)
    cmp7 = compare(res_v9, res_v7, y, groups)

    # 4. 10-seed full-train test bagging for the 5 P3F models
    n_bags = 10
    F_tr_full, F_te_full = build_p3f_features(train_raw, test_raw, X, X_test)
    F_sub_full = np.ascontiguousarray(F_tr_full[p3f_all], dtype=np.float64)
    y_sub_full = np.ascontiguousarray(y_np[p3f_all], dtype=np.int64)

    PTE = np.zeros((n_models, n_test), dtype=np.float64)
    for bag in range(n_bags):
        b_zoo = build_p3f_zoo(seed=SEED + 100 * bag, n_jobs=1)
        for mi, (_, est) in enumerate(b_zoo):
            est.fit(F_sub_full, y_sub_full)
            PTE[mi] += est.predict_proba(F_te_full)[:, 1] / n_bags

    wc_te, _, rd_te, rl_te = build_v6_views(X, y, X_test, p_drop=0.0)[8:]
    p_spec_test = pool_predictions(PTE, w_win, mode="prob")
    p_blended_test = _blend_p3f(p7_test, p_spec_test, X_test, wc_te, rd_te, rl_te, alpha_win)
    p_test, pred_test = apply_v9_gate(p_blended_test, X_test, rd_te, rl_te, thr_male=0.58, thr_p3b=0.58)

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())

    diffs = np.where(pred_test != pred7_test)[0]
    p12_fem_flips = int(
        sum(1 for i in diffs if X_test.iloc[i]["Pclass"] <= 2 and X_test.iloc[i]["is_female"] == 1)
    )
    elapsed = time.perf_counter() - t0

    npz_dict = {
        "ens_oof3__v9_p3f_swarm": np.asarray(oof_v9, dtype=np.float64),
        "ens_test__v9_p3f_swarm": np.asarray(p_test, dtype=np.float64),
        "ens_pred__v9_p3f_swarm": np.asarray(pred_test, dtype=np.int64),
    }
    for mi, mn in enumerate(mnames):
        npz_dict[f"oof3__{mn}"] = np.asarray(P_oof[mi], dtype=np.float64)
        npz_dict[f"test__{mn}"] = np.asarray(PTE[mi], dtype=np.float64)
    np.savez_compressed(REPORTS / "modal_v9_bundle.npz", **npz_dict)

    weights_dict = {mnames[i]: float(w_win[i]) for i in range(n_models)}
    em = dict(met)
    em.update(
        {
            "sgkf10_p3f_eq_acc": sgkf_eq_p3f,
            "sgkf10_p3f_eq_ll": sgkf_eq_ll,
            "vs_v7_acc_diff": float(cmp7["acc_diff"]),
            "vs_v7_p_better": float(cmp7["p_a_better"]),
            "diff_vs_v7_test": int(len(diffs)),
            "p12_fem_flips_vs_v7": p12_fem_flips,
            "pred_pos_test": pos_test,
            "p1_men_test": p1_men,
            "p3_fem_test": p3_fem,
            "p3_boy_test": p3_boy,
            "weights": weights_dict,
        }
    )
    (REPORTS / "modal_v9_summary.json").write_text(json.dumps(em, indent=2), encoding="utf-8")

    beats_v7 = (
        em["rep_cv3x15_acc"] > 0.84003
        and em["mean_oof_acc"] > 0.84624
        and em["ll"] <= 0.37323
        and em["brier"] <= 0.11242
        and sgkf_eq_p3f >= 0.64
        and p12_fem_flips == 0
    )

    res_save = CVResult(
        "v9_p3f_swarm",
        SPLIT3_PLAN,
        np.asarray(oof_v9, dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
    )
    save_run(
        res_save,
        params={"weights": weights_dict, "alpha": alpha_win, "thr_male": 0.58, "thr_p3b": 0.58},
        note=f"v9 WCG + Deotte 5-fw P3_Fem_noWCG multi-swarm (alpha={alpha_win:.2f})",
    )
    log_experiment(
        exp_id="ens_v9_p3f_swarm",
        change=f"v9 v7_forest6 + 5-fw P3_Fem_noWCG multi-swarm + P1/2 prot + wcg_member==0 gate (alpha={alpha_win:.2f})",
        cv=em["rep_cv3x15_acc"],
        cv_logloss=em["ll"],
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=bool(beats_v7),
        notes=(
            f"SPLIT3 meanOOF={em['mean_oof_acc']:.5f} brier={em['brier']:.5f} SGKF_P3f={sgkf_eq_p3f:.4f} "
            f"vs_v7={em['vs_v7_acc_diff']:+.5f}(P={em['vs_v7_p_better']:.2f}) "
            f"P1m={p1_men}/55 P3f={p3_fem}/72 P3b={p3_boy}/17 diff_v7={len(diffs)}"
        ),
    )

    print(f"\nWinner: v9_p3f_swarm in {elapsed:.1f}s | beats_v7={beats_v7} | alpha={alpha_win:.2f} (folds={em['fold_alphas']})")
    print(
        f"  3x15={em['rep_cv3x15_acc']:.5f} | meanOOF={em['mean_oof_acc']:.5f} "
        f"| ll={em['ll']:.5f} | brier={em['brier']:.5f} | SGKF_P3f={sgkf_eq_p3f:.4f}"
    )
    print(f"  vs v7_forest6_swarm: acc_diff={em['vs_v7_acc_diff']:+.5f} (P={em['vs_v7_p_better']:.2f}) diff_test={len(diffs)} (p12_fem_flips={p12_fem_flips})")
    print(f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 | P3f={p3_fem}/72 | P3b={p3_boy}/17")
    print("  P3F Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})
    print("\nTest diffs vs v7_forest6_swarm:")
    for i in diffs:
        row = test_raw.iloc[i]
        xr = X_test.iloc[i]
        print(
            f"  Pid={int(row['PassengerId']):4d} Pc={int(row['Pclass'])} Sex={row['Sex']:6s} "
            f"Title={xr['title']:6s} Emb={row['Embarked']} Fare={row['Fare']} t_cnt={int(xr['ticket_size'])} "
            f"| v7={pred7_test[i]}({p7_test[i]:.3f}) -> v9={pred_test[i]}({p_test[i]:.3f}) | {row['Name'][:32]}"
        )


if __name__ == "__main__":
    main()

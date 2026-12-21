"""Build v14 forest6 + non-destructive Deotte TicketId WCG rail (p_min_live=0.45).

Applies TicketId dead unanimity fallback unconditionally on unmatched WCG, while
gating TicketId-only live fallback (`rl_tid & ~rl_base`) on model probability
`p >= 0.45` so single-passenger Ticket[:-1] survivors never overwrite strong
dead-kin model predictions.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from scipy.special import expit
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from titanic.config import REPORTS, SEED
from titanic.data import load_raw
from titanic.evaluate import CVResult, EPS, SPLIT3_PLAN
from titanic.features import build_frames
from titanic.runs import log_experiment, save_run
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import _proper_loss, build_v6_views
from titanic.v7_mega import (
    V7_FOREST6_MODELS,
    apply_v7_subgroup_gate,
    nested_v7_forest6_swarm_cv,
)
from titanic.v12_deotte_v7 import apply_v14_safe_tid_rail


def main():
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    raw_tr, raw_te = load_raw()
    X, y, X_test = build_frames(raw_tr, raw_te)
    y_np = np.ascontiguousarray(y.to_numpy(), dtype=np.int64)
    n_reps = SPLIT3_PLAN.n_repeats

    b7 = np.load(REPORTS / "modal_v7_bundle.npz")
    b12 = np.load(REPORTS / "modal_v12_bundle.npz")

    mnames = list(V7_FOREST6_MODELS)
    P3 = np.stack([b7[f"oof3__{k}"] for k in mnames], axis=0)
    PTE = np.stack([b7[f"test__{k}"] for k in mnames], axis=0)

    rd_base_o = np.zeros((n_reps, len(X)), dtype=bool)
    rl_base_o = np.zeros((n_reps, len(X)), dtype=bool)
    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        rdb, rlb = build_v6_views(X.iloc[tr_i], y_np[tr_i], X.iloc[va_i], p_drop=0.0)[10:12]
        rd_base_o[rep, va_i] = rdb
        rl_base_o[rep, va_i] = rlb
    rd_base_te, rl_base_te = build_v6_views(X, y_np, X_test, p_drop=0.0)[10:12]

    rd_tid_o = b12["rd_oof"]
    rl_tid_o = b12["rl_oof"]
    rd_tid_te = b12["rd_te"]
    rl_tid_te = b12["rl_te"]

    cands = {}
    for mode in ("prob", "logit"):
        oof_c, w_c, met_c = nested_v7_forest6_swarm_cv(
            P3, y_np, X, rd_tid_o, rl_tid_o, mode=mode, thr_mr=0.58, thr_p3b=0.58,
            max_weight=0.22, l2_reg=0.04, fast=False, seed=SEED,
        )
        cands[mode] = {"oof": oof_c, "weights": w_c, "metrics": met_c}
        print(
            f"[v14_tid_raw] mode={mode:<5} obj={met_c['joint_obj']:.5f} "
            f"| 3x15={met_c['rep_cv3x15_acc']:.5f} ll={met_c['ll']:.5f} br={met_c['brier']:.5f}"
        )

    win_mode = min(cands.keys(), key=lambda m: cands[m]["metrics"]["joint_obj"])
    win = cands[win_mode]
    w_win = win["weights"]

    # Compute safe OOF from v7_forest6_swarm OOF (which has base rail only, leaving
    # TicketId-only cells at raw model probability).
    v7_oof = b7["ens_oof3__v7_forest6_swarm"]
    oof_safe = np.zeros_like(v7_oof)
    rl_eff_o = np.zeros_like(rl_tid_o)
    for r in range(n_reps):
        oof_safe[r], rl_eff_o[r] = apply_v14_safe_tid_rail(
            v7_oof[r], rd_base_o[r], rl_base_o[r], rd_tid_o[r], rl_tid_o[r], p_min_live=0.45
        )

    p_raw_te = pool_predictions(PTE, w_win, mode=win_mode)
    p_test, rl_eff_te = apply_v14_safe_tid_rail(
        p_raw_te, rd_base_te, rl_base_te, rd_tid_te, rl_tid_te, p_min_live=0.45
    )
    pred_test = apply_v7_subgroup_gate(p_test, X_test, rl_eff_te, thr_mr=0.58, thr_p3b_non_unam=0.58)

    rep_accs = [
        accuracy_score(y_np, apply_v7_subgroup_gate(oof_safe[r], X, rl_eff_o[r], 0.58, 0.58))
        for r in range(n_reps)
    ]
    p_avg = oof_safe.mean(axis=0)
    mean_acc = float(
        accuracy_score(y_np, apply_v7_subgroup_gate(p_avg, X, rl_eff_o.mean(axis=0) >= 0.5, 0.58, 0.58))
    )
    ll = float(log_loss(y_np, np.clip(p_avg, EPS, 1.0 - EPS)))
    br = float(brier_score_loss(y_np, p_avg))
    err_s = float(
        np.mean(
            y_np * (1.0 - expit((p_avg - 0.5) / 0.04))
            + (1.0 - y_np) * expit((p_avg - 0.5) / 0.04)
        )
    )
    joint_obj = float(0.55 * _proper_loss(y_np, p_avg) + 0.45 * err_s)

    tid6_oof = b12["ens_oof3__v12_forest6_tid"]
    tid6_g = np.stack([apply_v7_subgroup_gate(tid6_oof[r], X, rl_tid_o[r], 0.58, 0.58) for r in range(n_reps)])
    c_g = np.stack([apply_v7_subgroup_gate(oof_safe[r], X, rl_eff_o[r], 0.58, 0.58) for r in range(n_reps)])
    d_row = (c_g == y_np).mean(axis=0) - (tid6_g == y_np).mean(axis=0)
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, len(y_np), size=(2000, len(y_np)))
    p_better = float((d_row[boot_idx].mean(axis=1) > 0).mean())

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
    p12f = int(((X_test["Pclass"] <= 2) & (X_test["is_female"] == 1) & (pred_test == 0)).sum())

    v7_pred = b7["ens_pred__v7_forest6_swarm"]
    bad_names = ("Klasen", "Lennon", "Risien", "Lindell")
    bad_hits = [
        f"{int(raw_te.iloc[i]['PassengerId'])}:{raw_te.iloc[i]['Name']}"
        for i in np.where((v7_pred == 0) & (pred_test == 1))[0]
        if any(bn in str(raw_te.iloc[i]["Name"]) for bn in bad_names)
    ]
    bad_kin = len(bad_hits) > 0

    tid6_pred = b12["ens_pred__v12_forest6_tid"]
    tid6_ptest = b12["ens_test__v12_forest6_tid"]
    diff_idx = np.where(pred_test != tid6_pred)[0]
    d_v12 = int(len(diff_idx))
    elapsed = time.perf_counter() - t0

    REPORTS.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        REPORTS / "modal_v14_bundle.npz",
        rl_eff_o=rl_eff_o,
        rl_eff_te=rl_eff_te,
        ens_oof3__v14_forest6_tid_safe=np.asarray(oof_safe, dtype=np.float64),
        ens_test__v14_forest6_tid_safe=np.asarray(p_test, dtype=np.float64),
        ens_pred__v14_forest6_tid_safe=np.asarray(pred_test, dtype=np.int64),
    )

    weights_dict = {mnames[i]: float(w_win[i]) for i in range(len(mnames))}
    em = {
        "mode": win_mode,
        "p_min_live": 0.45,
        "thr_mr": 0.58,
        "thr_p3b": 0.58,
        "joint_obj": joint_obj,
        "rep_cv3x15_acc": float(np.mean(rep_accs)),
        "mean_oof_acc": mean_acc,
        "ll": ll,
        "brier": br,
        "p_better_vs_v12_forest6_tid": p_better,
        "pred_pos_test": pos_test,
        "p1_men_test": p1_men,
        "p3_fem_test": p3_fem,
        "p3_boy_test": p3_boy,
        "p12_fem_flips": p12f,
        "bad_kin_flip": bad_kin,
        "bad_kin_hits": bad_hits,
        "d_v12": d_v12,
        "max_weight": float(np.max(w_win)),
        "weights": weights_dict,
    }
    (REPORTS / "modal_v14_summary.json").write_text(json.dumps(em, indent=2), encoding="utf-8")

    res_ens = CVResult(
        "v14_forest6_tid_safe",
        SPLIT3_PLAN,
        np.asarray(oof_safe, dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": ll, "brier": br},
    )
    save_run(
        res_ens,
        params={"weights": weights_dict, "mode": win_mode, "p_min_live": 0.45, "thr_mr": 0.58, "thr_p3b": 0.58},
        note=f"v14 forest6 + non-destructive Deotte TicketId WCG rail p_min_live=0.45 ({win_mode})",
    )
    log_experiment(
        exp_id="ens_v14_forest6_tid_safe",
        change=f"v14 forest6 + non-destructive Deotte TicketId rail p_min_live=0.45 ({win_mode})",
        cv=em["rep_cv3x15_acc"],
        cv_logloss=ll,
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=False,
        notes=(
            f"SPLIT3_PLAN obj={joint_obj:.5f} meanOOF={mean_acc:.5f} "
            f"brier={br:.5f} P_better={p_better:.3f} P1m={p1_men}/55 "
            f"P3f={p3_fem}/72 P3b={p3_boy}/17 p12f={p12f} bad_kin={bad_kin} d_v12={d_v12}"
        ),
    )

    print(f"\nWinner: v14_forest6_tid_safe ({win_mode}) in {elapsed:.1f}s")
    print(
        f"  3x15={em['rep_cv3x15_acc']:.5f} | meanOOF={mean_acc:.5f} "
        f"| ll={ll:.5f} | brier={br:.5f} | P_better_vs_tid6={p_better:.3f}"
    )
    print(
        f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 "
        f"| P3f={p3_fem}/72 | P3b={p3_boy}/17 | p12f={p12f} | bad_kin={bad_kin} | d_v12={d_v12}"
    )
    print(f"\nTest diffs vs v12_forest6_tid ({d_v12}):")
    for i in diff_idx:
        row = raw_te.iloc[i]
        print(
            f"  Pid={int(row['PassengerId']):4d} Pc={int(X_test.iloc[i]['Pclass'])} "
            f"Sex={X_test.iloc[i]['Sex']:<6} Title={X_test.iloc[i]['title']:<6} "
            f"Emb={X_test.iloc[i]['Embarked']} Fare={row['Fare']} t={row['Ticket']} "
            f"| tid6={int(tid6_pred[i])}({tid6_ptest[i]:.3f}) -> v14={int(pred_test[i])}({p_test[i]:.3f}) "
            f"| {row['Name'][:36]}"
        )


if __name__ == "__main__":
    main()

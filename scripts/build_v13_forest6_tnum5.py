"""Build the v13 forest6 + symmetric numeric ticket-neighborhood WCG rail (d<=5).

Loads V7_FOREST6_MODELS from reports/modal_v7_bundle.npz, computes build_tnum_rail
(max_dist=5) across SPLIT3_PLAN and full train->test, runs strict 5-fold
group-nested CV comparing prob vs logit pooling with WCG rail + 0.58 blind-spot
gate, compares against v12_forest6_tid, saves reports/modal_v13_bundle.npz and
reports/modal_v13_summary.json, and logs ens_v13_forest6_tnum5.
"""

import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from titanic.config import REPORTS, SEED
from titanic.data import load_raw
from titanic.evaluate import CVResult, SPLIT3_PLAN
from titanic.features import build_frames
from titanic.runs import log_experiment, save_run
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import apply_v6_rail
from titanic.v7_mega import (
    V7_FOREST6_MODELS,
    apply_v7_subgroup_gate,
    nested_v7_forest6_swarm_cv,
)
from titanic.v12_deotte_v7 import build_tnum_rail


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

    rd_oof = np.zeros((n_reps, len(X)), dtype=bool)
    rl_oof = np.zeros((n_reps, len(X)), dtype=bool)
    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        rd_v, rl_v = build_tnum_rail(
            raw_tr.iloc[tr_i], y_np[tr_i], raw_tr.iloc[va_i],
            X.iloc[tr_i], X.iloc[va_i], max_dist=5,
        )
        rd_oof[rep, va_i] = rd_v
        rl_oof[rep, va_i] = rl_v
    rd_te, rl_te = build_tnum_rail(raw_tr, y_np, raw_te, X, X_test, max_dist=5)

    cands = {}
    for mode in ("prob", "logit"):
        oof_c, w_c, met_c = nested_v7_forest6_swarm_cv(
            P3, y_np, X, rd_oof, rl_oof, mode=mode, thr_mr=0.58, thr_p3b=0.58,
            max_weight=0.22, l2_reg=0.04, fast=False, seed=SEED,
        )
        cands[mode] = {"oof": oof_c, "weights": w_c, "metrics": met_c}
        print(
            f"[v13_tnum5] mode={mode:<5} obj={met_c['joint_obj']:.5f} "
            f"| 3x15={met_c['rep_cv3x15_acc']:.5f} meanOOF={met_c['mean_oof_acc']:.5f} "
            f"ll={met_c['ll']:.5f} br={met_c['brier']:.5f}"
        )

    win_mode = min(cands.keys(), key=lambda m: cands[m]["metrics"]["joint_obj"])
    win = cands[win_mode]
    w_win = win["weights"]
    p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
    pred_test = apply_v7_subgroup_gate(p_test, X_test, rl_te, thr_mr=0.58, thr_p3b_non_unam=0.58)

    # Paired bootstrap vs v12_forest6_tid on gated 3x15 OOF accuracy
    tid6_oof = b12["ens_oof3__v12_forest6_tid"]
    rl_tid6 = b12["rl_oof"]
    tid6_g = np.stack([apply_v7_subgroup_gate(tid6_oof[r], X, rl_tid6[r], 0.58, 0.58) for r in range(n_reps)])
    c_g = np.stack([apply_v7_subgroup_gate(win["oof"][r], X, rl_oof[r], 0.58, 0.58) for r in range(n_reps)])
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
        REPORTS / "modal_v13_bundle.npz",
        rd_oof=rd_oof,
        rl_oof=rl_oof,
        rd_te=rd_te,
        rl_te=rl_te,
        ens_oof3__v13_forest6_tnum5=np.asarray(win["oof"], dtype=np.float64),
        ens_test__v13_forest6_tnum5=np.asarray(p_test, dtype=np.float64),
        ens_pred__v13_forest6_tnum5=np.asarray(pred_test, dtype=np.int64),
    )

    weights_dict = {mnames[i]: float(w_win[i]) for i in range(len(mnames))}
    em = dict(win["metrics"])
    em.update({
        "models": mnames,
        "max_dist": 5,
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
    })
    (REPORTS / "modal_v13_summary.json").write_text(json.dumps(em, indent=2), encoding="utf-8")

    res_ens = CVResult(
        "v13_forest6_tnum5",
        SPLIT3_PLAN,
        np.asarray(win["oof"], dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
    )
    save_run(
        res_ens,
        params={"weights": weights_dict, "mode": win_mode, "max_dist": 5, "thr_mr": 0.58, "thr_p3b": 0.58},
        note=f"v13 forest6 + numeric ticket-neighborhood WCG rail d<=5 ({win_mode})",
    )
    log_experiment(
        exp_id="ens_v13_forest6_tnum5",
        change=f"v13 forest6 + numeric ticket-neighborhood WCG rail d<=5 ({win_mode})",
        cv=em["rep_cv3x15_acc"],
        cv_logloss=em["ll"],
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=False,
        notes=(
            f"SPLIT3_PLAN obj={em['joint_obj']:.5f} meanOOF={em['mean_oof_acc']:.5f} "
            f"brier={em['brier']:.5f} P_better={p_better:.3f} P1m={p1_men}/55 "
            f"P3f={p3_fem}/72 P3b={p3_boy}/17 p12f={p12f} bad_kin={bad_kin} d_v12={d_v12}"
        ),
    )

    print(f"\nWinner: v13_forest6_tnum5 ({win_mode}) in {elapsed:.1f}s")
    print(
        f"  3x15={em['rep_cv3x15_acc']:.5f} | meanOOF={em['mean_oof_acc']:.5f} "
        f"| ll={em['ll']:.5f} | brier={em['brier']:.5f} | P_better_vs_tid6={p_better:.3f}"
    )
    print(
        f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 "
        f"| P3f={p3_fem}/72 | P3b={p3_boy}/17 | p12f={p12f} | bad_kin={bad_kin} | d_v12={d_v12}"
    )
    print("  Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})
    print(f"\nTest diffs vs v12_forest6_tid ({d_v12}):")
    for i in diff_idx:
        row = raw_te.iloc[i]
        print(
            f"  Pid={int(row['PassengerId']):4d} Pc={int(X_test.iloc[i]['Pclass'])} "
            f"Sex={X_test.iloc[i]['Sex']:<6} Title={X_test.iloc[i]['title']:<6} "
            f"Emb={X_test.iloc[i]['Embarked']} Fare={row['Fare']} t={row['Ticket']} "
            f"| tid6={int(tid6_pred[i])}({tid6_ptest[i]:.3f}) -> tnum5={int(pred_test[i])}({p_test[i]:.3f}) "
            f"| {row['Name'][:36]}"
        )


if __name__ == "__main__":
    main()

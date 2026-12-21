"""Build the v7 9-model 3-view 5-family Multi-Swarm from Modal v7 bundle.

Loads reports/modal_v7_bundle.npz, extracts 9 diverse models across View T0,
View T1, and Konstantin View K (t0_rf_g7, t1_rf_e7, t1_rf_g7, t0_et_g7,
t1_et_e7, t1_cat, t1_lr, k_cat, k_svc), runs strict 5-fold group-nested CV
comparing prob vs logit pooling with WCG unanimity rail and 0.58 confidence
gate on Mr and non-unanimous Pclass 3 Master, checks paired bootstrap vs
v7_forest6_swarm, saves predictions back to reports/modal_v7_bundle.npz,
updates reports/modal_v7_summary.json, and logs ens_v7_9mod_swarm to
reports/runs.csv and experiments.csv.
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
from titanic.v6_pipeline import apply_v6_rail, build_v6_views
from titanic.v7_mega import (
    apply_v7_subgroup_gate,
    nested_v7_forest6_swarm_cv,
)

V7_9MOD_MODELS = [
    "t0_rf_g7",
    "t1_rf_e7",
    "t1_rf_g7",
    "t0_et_g7",
    "t1_et_e7",
    "t1_cat",
    "t1_lr",
    "k_cat",
    "k_svc",
]


def main():
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    raw_tr, raw_te = load_raw()
    X, y, X_test = build_frames(raw_tr, raw_te)
    y_np = y.to_numpy(int)

    bundle_path = REPORTS / "modal_v7_bundle.npz"
    b = np.load(bundle_path)
    npz_dict = {k: b[k] for k in b.files}

    mnames = list(V7_9MOD_MODELS)
    P3 = np.stack([b[f"oof3__{k}"] for k in mnames], axis=0)
    PTE = np.stack([b[f"test__{k}"] for k in mnames], axis=0)

    n_reps = SPLIT3_PLAN.n_repeats
    rd_o = np.zeros((n_reps, len(X)), dtype=bool)
    rl_o = np.zeros((n_reps, len(X)), dtype=bool)
    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        _, _, rd_v, rl_v = build_v6_views(X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i], p_drop=0.0)[8:]
        rd_o[rep, va_i] = rd_v
        rl_o[rep, va_i] = rl_v
    _, _, rd_te, rl_te = build_v6_views(X, y, X_test, p_drop=0.0)[8:]

    cands = {}
    for mode in ("prob", "logit"):
        oof_c, w_c, met_c = nested_v7_forest6_swarm_cv(
            P3, y_np, X, rd_o, rl_o, mode=mode, thr_mr=0.58, thr_p3b=0.58,
            max_weight=0.12, l2_reg=0.15, fast=False, seed=SEED,
        )
        cands[mode] = {"oof": oof_c, "weights": w_c, "metrics": met_c}
        print(
            f"[9mod] mode={mode:<5} obj={met_c['joint_obj']:.5f} "
            f"| 3x15={met_c['rep_cv3x15_acc']:.5f} meanOOF={met_c['mean_oof_acc']:.5f} "
            f"ll={met_c['ll']:.5f} br={met_c['brier']:.5f}"
        )

    win_mode = min(cands.keys(), key=lambda m: cands[m]["metrics"]["joint_obj"])
    win = cands[win_mode]
    w_win = win["weights"]
    p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
    pred_test = apply_v7_subgroup_gate(p_test, X_test, rl_te, thr_mr=0.58, thr_p3b_non_unam=0.58)

    # Paired bootstrap vs v7_forest6_swarm on gated 3x15 OOF accuracy
    v7_oof = b["ens_oof3__v7_forest6_swarm"]
    v7_g = np.stack([apply_v7_subgroup_gate(v7_oof[r], X, rl_o[r], 0.58, 0.58) for r in range(n_reps)])
    c_g = np.stack([apply_v7_subgroup_gate(win["oof"][r], X, rl_o[r], 0.58, 0.58) for r in range(n_reps)])
    d_row = (c_g == y_np).mean(axis=0) - (v7_g == y_np).mean(axis=0)
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, len(y_np), size=(2000, len(y_np)))
    boot_diff = d_row[boot_idx].mean(axis=1)
    p_better = float((boot_diff > 0).mean())

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
    p12f = int(((X_test["Pclass"] <= 2) & (X_test["is_female"] == 1) & (pred_test == 0)).sum())

    v7_pred = b["ens_pred__v7_forest6_swarm"]
    v7_ptest = b["ens_test__v7_forest6_swarm"]
    diff_idx = np.where(pred_test != v7_pred)[0]
    d7 = int(len(diff_idx))
    elapsed = time.perf_counter() - t0

    npz_dict["ens_oof3__v7_9mod_swarm"] = np.asarray(win["oof"], dtype=np.float64)
    npz_dict["ens_test__v7_9mod_swarm"] = np.asarray(p_test, dtype=np.float64)
    npz_dict["ens_pred__v7_9mod_swarm"] = np.asarray(pred_test, dtype=np.int64)
    np.savez_compressed(bundle_path, **npz_dict)

    weights_dict = {mnames[i]: float(w_win[i]) for i in range(len(mnames))}
    em = dict(win["metrics"])
    em["p_better_vs_v7_forest6"] = p_better
    em["pred_pos_test"] = pos_test
    em["p1_men_test"] = p1_men
    em["p3_fem_test"] = p3_fem
    em["p3_boy_test"] = p3_boy
    em["p12_fem_flips"] = p12f
    em["d7"] = d7
    em["max_weight"] = float(np.max(w_win))
    em["weights"] = weights_dict

    summary_path = REPORTS / "modal_v7_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["v7_9mod_swarm"] = em
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    res_ens = CVResult(
        "v7_9mod_swarm",
        SPLIT3_PLAN,
        np.asarray(win["oof"], dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
    )
    save_run(
        res_ens,
        params={"weights": weights_dict, "mode": win_mode, "thr_mr": 0.58, "thr_p3b": 0.58},
        note=f"v7 9-model 3-view 5-family 5-algorithm swarm ({win_mode})",
    )
    log_experiment(
        exp_id="ens_v7_9mod_swarm",
        change=f"v7 9-model 3-view 5-family 5-algorithm swarm + blind-spot gate ({win_mode})",
        cv=em["rep_cv3x15_acc"],
        cv_logloss=em["ll"],
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=True,
        notes=(
            f"SPLIT3_PLAN meanOOF={em['mean_oof_acc']:.5f} brier={em['brier']:.5f} "
            f"P_better={p_better:.3f} P1m={p1_men}/55 P3f={p3_fem}/72 P3b={p3_boy}/17 p12f={p12f} d7={d7}"
        ),
    )

    print(f"\nWinner: v7_9mod_swarm ({win_mode}) in {elapsed:.1f}s")
    print(
        f"  3x15={em['rep_cv3x15_acc']:.5f} | meanOOF={em['mean_oof_acc']:.5f} "
        f"| ll={em['ll']:.5f} | brier={em['brier']:.5f} | P_better_vs_v7={p_better:.3f}"
    )
    print(
        f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 "
        f"| P3f={p3_fem}/72 | P3b={p3_boy}/17 | p12f={p12f} | d7={d7}"
    )
    print("  Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})
    print(f"\nTest diffs vs v7_forest6_swarm ({d7}):")
    for i in diff_idx:
        row = raw_te.iloc[i]
        print(
            f"  Pid={int(row['PassengerId']):4d} Pc={int(X_test.iloc[i]['Pclass'])} "
            f"Sex={X_test.iloc[i]['Sex']:<6} Title={X_test.iloc[i]['title']:<6} "
            f"Emb={X_test.iloc[i]['Embarked']} Fare={row['Fare']} t={int(X_test.iloc[i]['ticket_size'])} "
            f"| v7={int(v7_pred[i])}({v7_ptest[i]:.3f}) -> 9m={int(pred_test[i])}({p_test[i]:.3f}) "
            f"| {row['Name'][:36]}"
        )


if __name__ == "__main__":
    main()

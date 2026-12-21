"""Build the v7 forest-anchored 6-model 5-algorithm Multi-Swarm from Modal v7 bundle.

Loads reports/modal_v7_bundle.npz, extracts the 6 forest-anchored diverse models
(t0_rf_g7, t1_rf_e7, t1_rf_g7, t0_et_g7, t1_et_e7, t1_cat), runs strict 5-fold
group-nested CV comparing prob vs logit pooling with WCG unanimity rail and
0.58 confidence gate on Mr and non-unanimous Pclass 3 Master, saves predictions
back to reports/modal_v7_bundle.npz, updates reports/modal_v7_summary.json, and
logs ens_v7_forest6_swarm to reports/runs.csv and experiments.csv.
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
    V7_FOREST6_MODELS,
    apply_v7_subgroup_gate,
    nested_v7_forest6_swarm_cv,
)


def main():
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    X, y, X_test = build_frames(*load_raw())
    y_np = y.to_numpy(int)

    bundle_path = REPORTS / "modal_v7_bundle.npz"
    b = np.load(bundle_path)
    npz_dict = {k: b[k] for k in b.files}

    mnames = list(V7_FOREST6_MODELS)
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
            max_weight=0.22, l2_reg=0.04, fast=False, seed=SEED,
        )
        cands[mode] = {"oof": oof_c, "weights": w_c, "metrics": met_c}
        print(
            f"[forest6] mode={mode:<5} obj={met_c['joint_obj']:.5f} "
            f"| 3x15={met_c['rep_cv3x15_acc']:.5f} meanOOF={met_c['mean_oof_acc']:.5f} "
            f"ll={met_c['ll']:.5f} br={met_c['brier']:.5f}"
        )

    win_mode = min(cands.keys(), key=lambda m: cands[m]["metrics"]["joint_obj"])
    win = cands[win_mode]
    w_win = win["weights"]
    p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
    pred_test = apply_v7_subgroup_gate(p_test, X_test, rl_te, thr_mr=0.58, thr_p3b_non_unam=0.58)

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
    elapsed = time.perf_counter() - t0

    npz_dict["ens_oof3__v7_forest6_swarm"] = np.asarray(win["oof"], dtype=np.float64)
    npz_dict["ens_test__v7_forest6_swarm"] = np.asarray(p_test, dtype=np.float64)
    npz_dict["ens_pred__v7_forest6_swarm"] = np.asarray(pred_test, dtype=np.int64)
    np.savez_compressed(bundle_path, **npz_dict)

    weights_dict = {mnames[i]: float(w_win[i]) for i in range(len(mnames))}
    em = dict(win["metrics"])
    em["pred_pos_test"] = pos_test
    em["p1_men_test"] = p1_men
    em["p3_fem_test"] = p3_fem
    em["p3_boy_test"] = p3_boy
    em["max_weight"] = float(np.max(w_win))
    em["weights"] = weights_dict

    summary_path = REPORTS / "modal_v7_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["forest6_swarm"] = em
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    res_ens = CVResult(
        "v7_forest6_swarm",
        SPLIT3_PLAN,
        np.asarray(win["oof"], dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
    )
    save_run(
        res_ens,
        params={"weights": weights_dict, "mode": win_mode, "thr_mr": 0.58, "thr_p3b": 0.58},
        note=f"v7 forest-anchored 6-model multi-view 5-algorithm swarm ({win_mode})",
    )
    log_experiment(
        exp_id="ens_v7_forest6_swarm",
        change=f"v7 forest-anchored 6-model multi-view 5-algorithm swarm + blind-spot gate ({win_mode})",
        cv=em["rep_cv3x15_acc"],
        cv_logloss=em["ll"],
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=True,
        notes=(
            f"SPLIT3_PLAN meanOOF={em['mean_oof_acc']:.5f} brier={em['brier']:.5f} "
            f"P1m={p1_men}/55 P3f={p3_fem}/72 P3b={p3_boy}/17"
        ),
    )

    print(f"\nWinner: v7_forest6_swarm ({win_mode}) in {elapsed:.1f}s")
    print(
        f"  3x15={em['rep_cv3x15_acc']:.5f} | meanOOF={em['mean_oof_acc']:.5f} "
        f"| ll={em['ll']:.5f} | brier={em['brier']:.5f}"
    )
    print(f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 | P3f={p3_fem}/72 | P3b={p3_boy}/17")
    print("  Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})


if __name__ == "__main__":
    main()

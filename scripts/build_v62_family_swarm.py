"""Build the 7-family capped 5-algorithm Multi-Swarm from reports/modal_v6_bundle.npz.

Pools S1+S2 within each of the 7 genuine model families (RF, ET, CatBoost, HGB,
LightGBM, XGBoost, Bagged Linear+SVM), runs strict 5-fold group-nested CV
comparing prob vs logit pooling with fixed threshold 0.50, saves the winning
v6_fam7_swarm predictions back into reports/modal_v6_bundle.npz, updates
reports/modal_v6_summary.json, and logs to reports/runs.csv and experiments.csv.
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
from titanic.evaluate import CVResult, DEFAULT_PLAN, compare, summarize
from titanic.features import build_frames
from titanic.runs import log_experiment, save_run
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import (
    V6_FAMILY_MAP,
    apply_v6_rail,
    build_v6_views,
    nested_v6_family_swarm_cv,
)


def main():
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    X, y, X_test = build_frames(*load_raw())
    y_np = y.to_numpy(int)
    groups = X["group_id"].to_numpy()

    bundle_path = REPORTS / "modal_v6_bundle.npz"
    b = np.load(bundle_path)
    npz_dict = {k: b[k] for k in b.files}

    fnames = list(V6_FAMILY_MAP.keys())
    P10 = np.stack([np.mean([b[f"oof10__{k}"] for k in ks], axis=0) for ks in V6_FAMILY_MAP.values()], axis=0)
    PSG = np.stack([np.mean([b[f"sgkf__{k}"] for k in ks], axis=0) for ks in V6_FAMILY_MAP.values()], axis=0)
    PTE = np.stack([np.mean([b[f"test__{k}"] for k in ks], axis=0) for ks in V6_FAMILY_MAP.values()], axis=0)

    n_reps = DEFAULT_PLAN.n_repeats
    rd_oof = np.zeros((n_reps, len(X)), dtype=bool)
    rl_oof = np.zeros((n_reps, len(X)), dtype=bool)
    wc_oof = np.zeros((n_reps, len(X)), dtype=float)
    for rep, tr_i, va_i in DEFAULT_PLAN.splits(X, y):
        _, _, _, _, _, _, _, _, wc_v, _, rd_v, rl_v = build_v6_views(
            X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i], p_drop=0.0
        )
        wc_oof[rep, va_i] = wc_v
        rd_oof[rep, va_i] = rd_v
        rl_oof[rep, va_i] = rl_v
    wc_mean = wc_oof.mean(axis=0)

    _, _, _, _, _, _, _, _, _, _, rd_te, rl_te = build_v6_views(X, y, X_test, p_drop=0.0)
    wk_oof = b["oof10__wcg_kin_v6"]
    res_kin = CVResult("wcg_kin_v6", DEFAULT_PLAN, wk_oof, 0.0)

    cands = {}
    for mode in ("prob", "logit"):
        oof_c, sg_c, w_c, met_c = nested_v6_family_swarm_cv(
            P10,
            PSG,
            y_np,
            X,
            wc_mean,
            rd_oof,
            rl_oof,
            mode=mode,
            max_weight=0.22,
            l2_reg=0.03,
            fast=False,
            seed=SEED,
        )
        res_c = CVResult(f"v6_fam7_{mode}", DEFAULT_PLAN, oof_c, 0.0)
        sc = summarize(res_c, y, groups)
        ck = compare(res_c, res_kin, y, groups)
        met_c["rep_cv10_acc"] = sc["acc"]
        met_c["cv10_ll"] = sc["logloss"]
        met_c["cv10_brier"] = sc["brier"]
        met_c["cmp_kin"] = ck
        cands[mode] = {"oof_cv10": oof_c, "oof_sgkf": sg_c, "weights": w_c, "metrics": met_c}
        print(
            f"[fam7] mode={mode:<5} obj={met_c['joint_obj']:.5f} "
            f"| repCV10={met_c['rep_cv10_acc']:.5f} meanOOF={met_c['mean_oof_acc']:.5f} "
            f"ll={met_c['cv10_ll']:.5f} br={met_c['cv10_brier']:.5f} "
            f"| SGKF10={met_c['sgkf10_acc']:.5f}({met_c['sgkf10_ll']:.5f})"
        )

    win_mode = min(cands.keys(), key=lambda m: cands[m]["metrics"]["joint_obj"])
    win = cands[win_mode]
    w_win = win["weights"]
    p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
    pred_test = (p_test >= 0.5).astype(int)

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
    elapsed = time.perf_counter() - t0

    npz_dict["ens_oof10__v6_fam7_swarm"] = np.asarray(win["oof_cv10"], dtype=np.float64)
    npz_dict["ens_sgkf__v6_fam7_swarm"] = np.asarray(win["oof_sgkf"], dtype=np.float64)
    npz_dict["ens_test__v6_fam7_swarm"] = np.asarray(p_test, dtype=np.float64)
    npz_dict["ens_pred__v6_fam7_swarm"] = np.asarray(pred_test, dtype=np.int64)
    np.savez_compressed(bundle_path, **npz_dict)

    weights_dict = {fnames[i]: float(w_win[i]) for i in range(len(fnames))}
    em = dict(win["metrics"])
    em["pred_pos_test"] = pos_test
    em["p1_men_test"] = p1_men
    em["p3_fem_test"] = p3_fem
    em["p3_boy_test"] = p3_boy
    em["max_weight"] = float(np.max(w_win))
    em["weights"] = weights_dict

    summary_path = REPORTS / "modal_v6_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary["fam7_swarm"] = em
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    res_ens = CVResult(
        "v6_fam7_swarm",
        DEFAULT_PLAN,
        np.asarray(win["oof_cv10"], dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv10_acc"], "logloss": em["cv10_ll"], "brier": em["cv10_brier"]},
    )
    save_run(
        res_ens,
        params={"weights": weights_dict, "mode": win_mode, "threshold": 0.50},
        note=f"v6.2 7-family capped 15-model zero-leak multi-swarm ({win_mode})",
    )
    log_experiment(
        exp_id="ens_v62_fam7_swarm",
        change=f"v6.2 7-family capped 15-model zero-leak multi-swarm ({win_mode})",
        cv=em["mean_oof_acc"],
        cv_group_blind=em["sgkf10_acc"],
        cv_logloss=em["cv10_ll"],
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=True,
        notes=(
            f"repCV10={em['rep_cv10_acc']:.5f} brier={em['cv10_brier']:.5f} "
            f"SGKF10_ll={em['sgkf10_ll']:.5f} P1m={p1_men}/55 P3f={p3_fem}/72 P3b={p3_boy}/17"
        ),
    )

    print(f"\nWinner: v6_fam7_swarm ({win_mode}) in {elapsed:.1f}s")
    print(
        f"  meanOOF={em['mean_oof_acc']:.5f} | repCV10={em['rep_cv10_acc']:.5f} "
        f"| ll={em['cv10_ll']:.5f} | brier={em['cv10_brier']:.5f} "
        f"| SGKF10={em['sgkf10_acc']:.5f} (ll {em['sgkf10_ll']:.5f})"
    )
    print(f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 | P3f={p3_fem}/72 | P3b={p3_boy}/17")
    print("  Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})


if __name__ == "__main__":
    main()

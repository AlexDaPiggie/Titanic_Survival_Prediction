"""Build the v12 forest7 + Deotte TicketId WCG Rail + Full Adult-Male Gate swarm.

Loads reports/modal_v7_bundle.npz (V7_FOREST6_MODELS) and reports/modal_v12_bundle.npz
(t1p_cat + Deotte TicketId rail masks rd_oof/rl_oof/rd_te/rl_te), runs strict 5-fold
group-nested CV comparing prob vs logit pooling, applies apply_full_am_gate
(wcg_member == 0 at thr_am=0.65 and non-unanimous Pclass 3 Master at thr_p3b=0.58),
saves arrays back into reports/modal_v12_bundle.npz, updates reports/modal_v12_summary.json,
and logs ens_v12_forest7_tid_am to reports/runs.csv and experiments.csv.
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
from titanic.v6_pipeline import _proper_loss, apply_v6_rail
from titanic.v7_mega import (
    V7_FOREST6_MODELS,
    apply_v7_subgroup_gate,
    nested_v7_forest6_swarm_cv,
)


def apply_full_am_gate(p, df, rl, thr_am=0.65, thr_p3b=0.58):
    """Apply gate across all adult males (wcg_member == 0) and non-unanimous P3 boys."""
    pred = (p >= 0.5).astype(int)
    am = (df["wcg_member"] == 0).to_numpy()
    p3b = ((df["Pclass"] == 3) & (df["title"] == "Master")).to_numpy() & (~rl)
    pred[am] = (p[am] >= thr_am).astype(int)
    pred[p3b] = (p[p3b] >= thr_p3b).astype(int)
    return pred


def main():
    warnings.filterwarnings("ignore")
    t0 = time.perf_counter()

    raw_tr, raw_te = load_raw()
    X, y, X_test = build_frames(raw_tr, raw_te)
    y_np = np.ascontiguousarray(y.to_numpy(), dtype=np.int64)
    n_reps = SPLIT3_PLAN.n_repeats

    b7 = np.load(REPORTS / "modal_v7_bundle.npz")
    b12 = np.load(REPORTS / "modal_v12_bundle.npz")
    npz_dict = {k: b12[k] for k in b12.files}

    mnames = list(V7_FOREST6_MODELS) + ["t1p_cat"]
    P3 = np.stack([b7[f"oof3__{k}"] for k in V7_FOREST6_MODELS] + [b12["oof3__t1p_cat"]], axis=0)
    PTE = np.stack([b7[f"test__{k}"] for k in V7_FOREST6_MODELS] + [b12["test__t1p_cat"]], axis=0)

    rd_oof = b12["rd_oof"]
    rl_oof = b12["rl_oof"]
    rd_te = b12["rd_te"]
    rl_te = b12["rl_te"]

    cands = {}
    rl_any = rl_oof.mean(axis=0) >= 0.5
    for mode in ("prob", "logit"):
        oof_c, w_c, met_c = nested_v7_forest6_swarm_cv(
            P3, y_np, X, rd_oof, rl_oof, mode=mode, thr_mr=0.58, thr_p3b=0.58,
            max_weight=0.155, l2_reg=0.12, fast=False, seed=SEED,
        )
        rep_accs = [
            accuracy_score(y_np, apply_full_am_gate(oof_c[r], X, rl_oof[r], thr_am=0.65, thr_p3b=0.58))
            for r in range(n_reps)
        ]
        p_avg = oof_c.mean(axis=0)
        mean_acc = float(
            accuracy_score(y_np, apply_full_am_gate(p_avg, X, rl_any, thr_am=0.65, thr_p3b=0.58))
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
        met = {
            "mode": mode,
            "thr_am": 0.65,
            "thr_p3b": 0.58,
            "joint_obj": joint_obj,
            "rep_cv3x15_acc": float(np.mean(rep_accs)),
            "mean_oof_acc": mean_acc,
            "ll": ll,
            "brier": br,
        }
        cands[mode] = {"oof": oof_c, "weights": w_c, "metrics": met}
        print(
            f"[forest7_tid_am] mode={mode:<5} obj={met['joint_obj']:.5f} "
            f"| 3x15={met['rep_cv3x15_acc']:.5f} meanOOF={met['mean_oof_acc']:.5f} "
            f"ll={met['ll']:.5f} br={met['brier']:.5f}"
        )

    win_mode = min(cands.keys(), key=lambda m: cands[m]["metrics"]["joint_obj"])
    win = cands[win_mode]
    w_win = win["weights"]

    p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
    pred_test = apply_full_am_gate(p_test, X_test, rl_te, thr_am=0.65, thr_p3b=0.58)

    # Paired bootstrap vs v12_forest6_tid on gated 3x15 OOF accuracy
    tid6_oof = b12["ens_oof3__v12_forest6_tid"]
    tid6_g = np.stack([apply_v7_subgroup_gate(tid6_oof[r], X, rl_oof[r], 0.58, 0.58) for r in range(n_reps)])
    c_g = np.stack([apply_full_am_gate(win["oof"][r], X, rl_oof[r], 0.65, 0.58) for r in range(n_reps)])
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
    d12 = int(len(diff_idx))
    elapsed = time.perf_counter() - t0

    npz_dict["ens_oof3__v12_forest7_tid_am"] = np.asarray(win["oof"], dtype=np.float64)
    npz_dict["ens_test__v12_forest7_tid_am"] = np.asarray(p_test, dtype=np.float64)
    npz_dict["ens_pred__v12_forest7_tid_am"] = np.asarray(pred_test, dtype=np.int64)
    np.savez_compressed(REPORTS / "modal_v12_bundle.npz", **npz_dict)

    weights_dict = {mnames[i]: float(w_win[i]) for i in range(len(mnames))}
    em = dict(win["metrics"])
    em.update({
        "models": mnames,
        "p_better_vs_v12_forest6_tid": p_better,
        "pred_pos_test": pos_test,
        "p1_men_test": p1_men,
        "p3_fem_test": p3_fem,
        "p3_boy_test": p3_boy,
        "p12_fem_flips": p12f,
        "bad_kin_flip": bad_kin,
        "bad_kin_hits": bad_hits,
        "d_v12": d12,
        "max_weight": float(np.max(w_win)),
        "weights": weights_dict,
    })

    summary_path = REPORTS / "modal_v12_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}
    summary.setdefault("candidates", {})["v12_forest7_tid_am"] = em
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    res_ens = CVResult(
        "v12_forest7_tid_am",
        SPLIT3_PLAN,
        np.asarray(win["oof"], dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
    )
    save_run(
        res_ens,
        params={"weights": weights_dict, "mode": win_mode, "thr_am": 0.65, "thr_p3b": 0.58},
        note=f"v12 forest7 (forest6 + t1p_cat) + Deotte TicketId rail + full am gate ({win_mode})",
    )
    log_experiment(
        exp_id="ens_v12_forest7_tid_am",
        change=f"v12 forest7 (forest6 + t1p_cat) + Deotte TicketId rail + full am gate ({win_mode})",
        cv=em["rep_cv3x15_acc"],
        cv_logloss=em["ll"],
        pred_pos_test=pos_test,
        runtime=elapsed,
        kept=False,
        notes=(
            f"SPLIT3_PLAN obj={em['joint_obj']:.5f} meanOOF={em['mean_oof_acc']:.5f} "
            f"brier={em['brier']:.5f} P_better={p_better:.3f} P1m={p1_men}/55 "
            f"P3f={p3_fem}/72 P3b={p3_boy}/17 p12f={p12f} bad_kin={bad_kin} d_v12={d12}"
        ),
    )

    print(f"\nWinner: v12_forest7_tid_am ({win_mode}) in {elapsed:.1f}s")
    print(
        f"  3x15={em['rep_cv3x15_acc']:.5f} | meanOOF={em['mean_oof_acc']:.5f} "
        f"| ll={em['ll']:.5f} | brier={em['brier']:.5f} | P_better_vs_tid6={p_better:.3f}"
    )
    print(
        f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 "
        f"| P3f={p3_fem}/72 | P3b={p3_boy}/17 | p12f={p12f} | bad_kin={bad_kin} | d_v12={d12}"
    )
    print("  Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})
    print(f"\nTest diffs vs v12_forest6_tid ({d12}):")
    for i in diff_idx:
        row = raw_te.iloc[i]
        print(
            f"  Pid={int(row['PassengerId']):4d} Pc={int(X_test.iloc[i]['Pclass'])} "
            f"Sex={X_test.iloc[i]['Sex']:<6} Title={X_test.iloc[i]['title']:<6} "
            f"Emb={X_test.iloc[i]['Embarked']} Fare={row['Fare']} "
            f"| tid6={int(tid6_pred[i])}({tid6_ptest[i]:.3f}) -> am7={int(pred_test[i])}({p_test[i]:.3f}) "
            f"| {row['Name'][:36]}"
        )


if __name__ == "__main__":
    main()

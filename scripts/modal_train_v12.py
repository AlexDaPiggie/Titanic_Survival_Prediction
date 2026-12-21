"""Modal cloud runner v12: View T0p/T1p (FarePPBin) + Deotte TicketId WCG Rail
10-Model 5-Framework Multi-Swarm on SPLIT3_PLAN (3x15).

Usage:
    modal run scripts/modal_train_v12.py
"""

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "titanic-swarm-v12"
app = modal.App(APP_NAME)

ROOT = Path(__file__).resolve().parents[1]

# Keep exact pip_install list from v7 so Modal uses the cached image in 0s.
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn>=1.4",
        "lightgbm",
        "xgboost",
        "catboost",
        "optuna",
        "torch",
        "pyswarms",
        "mealpy",
        "tabpfn",
        "pytabkit",
    )
    .add_local_dir(str(ROOT / "src" / "titanic"), remote_path="/root/src/titanic")
    .add_local_dir(str(ROOT / "data" / "raw"), remote_path="/root/data/raw")
)


@app.function(image=image, cpu=8, memory=16384, timeout=1800)
def run_cloud_pipeline_v12():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score

    from titanic.config import SEED
    from titanic.evaluate import CVResult, SPLIT3_PLAN, summarize
    from titanic.features import build_frames
    from titanic.v12_deotte_v7 import build_v12_views, build_v12_zoo

    warnings.filterwarnings("ignore")

    train_raw = pd.read_csv("/root/data/raw/train.csv")
    test_raw = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = np.ascontiguousarray(y.to_numpy(), dtype=np.int64)
    n_train = len(X)
    n_test = len(X_test)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)

    zoo = build_v12_zoo(seed=SEED, n_jobs=4)
    names = [z[0] for z in zoo]
    n_models = len(zoo)
    n_reps = SPLIT3_PLAN.n_repeats

    t_cv = time.perf_counter()
    P_oof = np.zeros((n_models, n_reps, n_train), dtype=np.float64)
    rd_oof = np.zeros((n_reps, n_train), dtype=bool)
    rl_oof = np.zeros((n_reps, n_train), dtype=bool)

    splits = list(SPLIT3_PLAN.splits(X, y))
    for rep, tr_i, va_i in splits:
        T0p_tr, T0p_va, T1p_tr, T1p_va, rd_va, rl_va = build_v12_views(
            train_raw.iloc[tr_i], y_np[tr_i], train_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        rd_oof[rep, va_i] = rd_va
        rl_oof[rep, va_i] = rl_va
        vmap = {"t0p": (T0p_tr, T0p_va), "t1p": (T1p_tr, T1p_va)}
        y_tr = np.ascontiguousarray(y_np[tr_i], dtype=np.int64)
        for mi, (_, vk, est) in enumerate(zoo):
            Xtr_v, Xva_v = vmap[vk]
            m = clone(est)
            m.fit(Xtr_v, y_tr)
            P_oof[mi, rep, va_i] = m.predict_proba(Xva_v)[:, 1]

    print(f"[v12] SPLIT3_PLAN (3x15) done in {time.perf_counter() - t_cv:.1f}s")

    model_metrics = {}
    for mi, name in enumerate(names):
        res_m = CVResult(name, SPLIT3_PLAN, P_oof[mi], 0.0)
        sm = summarize(res_m, y, groups)
        model_metrics[name] = {
            "acc": float(sm["acc"]),
            "mean_oof_acc": float(accuracy_score(y_np, P_oof[mi].mean(axis=0) >= 0.5)),
            "logloss": float(sm["logloss"]),
            "brier": float(sm["brier"]),
        }
        print(
            f"[v12] {name:<10} 3x15={sm['acc']:.5f} mean={model_metrics[name]['mean_oof_acc']:.5f} "
            f"ll={sm['logloss']:.5f} br={sm['brier']:.5f}"
        )

    t_te = time.perf_counter()
    n_bags = 5
    T0p_tr, T0p_te, T1p_tr, T1p_te, rd_te, rl_te = build_v12_views(
        train_raw, y_np, test_raw, X, X_test
    )
    vmap_f = {"t0p": (T0p_tr, T0p_te), "t1p": (T1p_tr, T1p_te)}
    P_test = np.zeros((n_models, n_test), dtype=np.float64)
    for bag in range(n_bags):
        bag_zoo = build_v12_zoo(seed=SEED + 100 * bag, n_jobs=4)
        for mi, (_, vk, est) in enumerate(bag_zoo):
            Xtr_v, Xte_v = vmap_f[vk]
            est.fit(Xtr_v, y_np)
            P_test[mi] += est.predict_proba(Xte_v)[:, 1] / n_bags

    print(f"[v12] 5-seed test bagging done in {time.perf_counter() - t_te:.1f}s")

    return {
        "names": names,
        "model_metrics": model_metrics,
        "P_oof": P_oof.tolist(),
        "P_test": P_test.tolist(),
        "rd_oof": rd_oof.tolist(),
        "rl_oof": rl_oof.tolist(),
        "rd_te": rd_te.tolist(),
        "rl_te": rl_te.tolist(),
    }


def _check_bad_kin_flip(raw_te, v7_pred, pred):
    import numpy as np

    bad_names = ("Klasen", "Lennon", "Risien", "Lindell")
    flipped = np.where((v7_pred == 0) & (pred == 1))[0]
    hits = []
    for idx in flipped:
        nm = str(raw_te.iloc[idx]["Name"])
        if any(bn in nm for bn in bad_names):
            hits.append(f"{int(raw_te.iloc[idx]['PassengerId'])}:{nm}")
    return len(hits) > 0, hits


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np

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
    from titanic.v12_deotte_v7 import V12_FOREST6_MODELS

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v12.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v12 cloud run finished in {elapsed:.1f}s")

    raw_tr, raw_te = load_raw()
    X, y, X_test = build_frames(raw_tr, raw_te)
    y_np = np.ascontiguousarray(y.to_numpy(), dtype=np.int64)
    n_reps = SPLIT3_PLAN.n_repeats

    names = list(out["names"])
    P_oof_v12 = np.asarray(out["P_oof"], dtype=np.float64)
    P_test_v12 = np.asarray(out["P_test"], dtype=np.float64)
    rd_oof = np.asarray(out["rd_oof"], dtype=bool)
    rl_oof = np.asarray(out["rl_oof"], dtype=bool)
    rd_te = np.asarray(out["rd_te"], dtype=bool)
    rl_te = np.asarray(out["rl_te"], dtype=bool)

    b7 = np.load(REPORTS / "modal_v7_bundle.npz")
    v7_oof = b7["ens_oof3__v7_forest6_swarm"]
    v7_ptest = b7["ens_test__v7_forest6_swarm"]
    v7_pred = b7["ens_pred__v7_forest6_swarm"]

    # Gated OOF baseline for paired bootstrap comparison
    # Reconstruct base rl_o? Close enough: evaluate P_better against stored v7_oof using rl_oof
    # Actually compare against exact v7_forest6_swarm gated on the same rl_oof/base: compute base rl_o
    from titanic.v6_pipeline import build_v6_views

    rl_base_o = np.zeros((n_reps, len(X)), dtype=bool)
    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        rl_base_o[rep, va_i] = build_v6_views(X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i], p_drop=0.0)[11]
    v7_g = np.stack([apply_v7_subgroup_gate(v7_oof[r], X, rl_base_o[r], 0.58, 0.58) for r in range(n_reps)])

    qual_full = [n for n in names if out["model_metrics"][n]["acc"] >= 0.828]
    if len(qual_full) < 6:
        qual_full = list(names)

    cand_specs = [
        (
            "v12_forest6_tid",
            list(V7_FOREST6_MODELS),
            np.stack([b7[f"oof3__{k}"] for k in V7_FOREST6_MODELS], axis=0),
            np.stack([b7[f"test__{k}"] for k in V7_FOREST6_MODELS], axis=0),
            0.22,
            0.04,
        ),
        (
            "v12_t1p_forest6_tid",
            list(V12_FOREST6_MODELS),
            np.stack([P_oof_v12[names.index(k)] for k in V12_FOREST6_MODELS], axis=0),
            np.stack([P_test_v12[names.index(k)] for k in V12_FOREST6_MODELS], axis=0),
            0.22,
            0.04,
        ),
        (
            "v12_t1p_full_tid",
            qual_full,
            np.stack([P_oof_v12[names.index(k)] for k in qual_full], axis=0),
            np.stack([P_test_v12[names.index(k)] for k in qual_full], axis=0),
            0.18,
            0.06,
        ),
    ]

    REPORTS.mkdir(parents=True, exist_ok=True)
    npz_dict = {
        "rd_oof": rd_oof,
        "rl_oof": rl_oof,
        "rd_te": rd_te,
        "rl_te": rl_te,
    }
    for mi, name in enumerate(names):
        npz_dict[f"oof3__{name}"] = P_oof_v12[mi]
        npz_dict[f"test__{name}"] = P_test_v12[mi]

    cand_summary = {}
    rng = np.random.default_rng(SEED)
    boot_idx = rng.integers(0, len(y_np), size=(2000, len(y_np)))

    print("\n=== v12 Candidate Comparison ===")
    for cname, mlist, P3, PTE, mw, l2 in cand_specs:
        mode_res = {}
        for mode in ("prob", "logit"):
            oof_c, w_c, met_c = nested_v7_forest6_swarm_cv(
                P3, y_np, X, rd_oof, rl_oof, mode=mode, thr_mr=0.58, thr_p3b=0.58,
                max_weight=mw, l2_reg=l2, fast=False, seed=SEED,
            )
            mode_res[mode] = {"oof": oof_c, "weights": w_c, "metrics": met_c}

        win_mode = min(mode_res.keys(), key=lambda m: mode_res[m]["metrics"]["joint_obj"])
        win = mode_res[win_mode]
        w_win = win["weights"]
        p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
        pred_test = apply_v7_subgroup_gate(p_test, X_test, rl_te, thr_mr=0.58, thr_p3b_non_unam=0.58)

        c_g = np.stack([apply_v7_subgroup_gate(win["oof"][r], X, rl_oof[r], 0.58, 0.58) for r in range(n_reps)])
        d_row = (c_g == y_np).mean(axis=0) - (v7_g == y_np).mean(axis=0)
        p_better = float((d_row[boot_idx].mean(axis=1) > 0).mean())

        pos_test = int(pred_test.sum())
        p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
        p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
        p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
        p12f = int(((X_test["Pclass"] <= 2) & (X_test["is_female"] == 1) & (pred_test == 0)).sum())
        diff_idx = np.where(pred_test != v7_pred)[0]
        d7 = int(len(diff_idx))
        bad_kin, bad_hits = _check_bad_kin_flip(raw_te, v7_pred, pred_test)

        weights_dict = {mlist[i]: float(w_win[i]) for i in range(len(mlist))}
        em = dict(win["metrics"])
        em.update({
            "models": mlist,
            "p_better_vs_v7_forest6": p_better,
            "pred_pos_test": pos_test,
            "p1_men_test": p1_men,
            "p3_fem_test": p3_fem,
            "p3_boy_test": p3_boy,
            "p12_fem_flips": p12f,
            "d7": d7,
            "bad_kin_flip": bad_kin,
            "bad_kin_hits": bad_hits,
            "weights": weights_dict,
        })
        cand_summary[cname] = em

        npz_dict[f"ens_oof3__{cname}"] = np.asarray(win["oof"], dtype=np.float64)
        npz_dict[f"ens_test__{cname}"] = np.asarray(p_test, dtype=np.float64)
        npz_dict[f"ens_pred__{cname}"] = np.asarray(pred_test, dtype=np.int64)

        res_c = CVResult(
            cname, SPLIT3_PLAN, np.asarray(win["oof"], dtype=np.float64), elapsed,
            {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
        )
        save_run(
            res_c,
            params={"weights": weights_dict, "mode": win_mode, "thr_mr": 0.58, "thr_p3b": 0.58},
            note=f"v12 {cname} ({win_mode})",
        )
        log_experiment(
            exp_id=f"ens_{cname}",
            change=f"v12 {cname} View T0p/T1p + Deotte TicketId WCG rail ({win_mode})",
            cv=em["rep_cv3x15_acc"],
            cv_logloss=em["ll"],
            pred_pos_test=pos_test,
            runtime=elapsed,
            kept=False,
            notes=(
                f"SPLIT3_PLAN obj={em['joint_obj']:.5f} meanOOF={em['mean_oof_acc']:.5f} "
                f"brier={em['brier']:.5f} P_better={p_better:.3f} P1m={p1_men}/55 "
                f"P3f={p3_fem}/72 P3b={p3_boy}/17 p12f={p12f} bad_kin={bad_kin} d7={d7}"
            ),
        )

        print(
            f"\n[{cname}] ({win_mode}) obj={em['joint_obj']:.5f} | 3x15={em['rep_cv3x15_acc']:.5f} "
            f"mean={em['mean_oof_acc']:.5f} ll={em['ll']:.5f} br={em['brier']:.5f} | P_better={p_better:.3f}"
        )
        print(
            f"  TEST pos={pos_test}/418 ({pos_test/418:.4f}) | P1m={p1_men}/55 P3f={p3_fem}/72 "
            f"P3b={p3_boy}/17 p12f={p12f} bad_kin={bad_kin} d7={d7}"
        )
        print("  Weights:", {k: round(v, 4) for k, v in sorted(weights_dict.items(), key=lambda x: -x[1])})
        print(f"  Test diffs vs v7_forest6_swarm ({d7}):")
        for i in diff_idx:
            row = raw_te.iloc[i]
            print(
                f"    Pid={int(row['PassengerId']):4d} Pc={int(X_test.iloc[i]['Pclass'])} "
                f"Sex={X_test.iloc[i]['Sex']:<6} Title={X_test.iloc[i]['title']:<6} "
                f"Emb={X_test.iloc[i]['Embarked']} Fare={row['Fare']} t={row['Ticket']} "
                f"| v7={int(v7_pred[i])}({v7_ptest[i]:.3f}) -> {cname}={int(pred_test[i])}({p_test[i]:.3f}) "
                f"| {row['Name'][:34]}"
            )

    np.savez_compressed(REPORTS / "modal_v12_bundle.npz", **npz_dict)
    summary = {"model_metrics": out["model_metrics"], "candidates": cand_summary}
    (REPORTS / "modal_v12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved bundle to {REPORTS / 'modal_v12_bundle.npz'}")

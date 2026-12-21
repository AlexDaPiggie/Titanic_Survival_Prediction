"""Modal cloud runner v8: Fixed View T + View K + P3F specialist 18-Model Multi-Swarm.

Evaluates 18 models across 5 ML frameworks + P3_Fem_noWCG specialist on SPLIT3_PLAN (3x15),
runs strict 5-fold group-nested Multi-Swarm CV for 4 v8 candidates, computes 10-seed
full-train test bagging, compares locally against v7_forest6_swarm via paired
group-bootstrap, and saves reports/modal_v8_bundle.npz and modal_v8_summary.json.

Usage:
    modal run scripts/modal_train_v8.py
"""

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "titanic-swarm-ensemble"
app = modal.App(APP_NAME)

ROOT = Path(__file__).resolve().parents[1]

# Keep exact pip_install list so Modal hits 100% cached container image in 0s.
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
def run_cloud_pipeline_v8():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score

    from titanic.config import SEED
    from titanic.evaluate import CVResult, SPLIT3_PLAN, summarize
    from titanic.features import build_frames
    from titanic.swarm import pool_predictions
    from titanic.v7_mega import apply_temperature
    from titanic.v8_mega import (
        V8_FAMILY_MAP,
        V8_TREE4_FAMILIES,
        _blend_p3f,
        apply_v8_gate,
        build_v8_views,
        build_v8_zoo,
        fit_predict_p3f_specialist,
        nested_v8_swarm_cv,
    )

    warnings.filterwarnings("ignore")

    train_raw = pd.read_csv("/root/data/raw/train.csv")
    test_raw = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = y.to_numpy(int)
    n_train = len(X)
    n_test = len(X_test)
    groups = X["group_id"].to_numpy()

    zoo = build_v8_zoo(seed=SEED, n_jobs=4)
    names = [z[0] for z in zoo]
    n_models = len(zoo)
    n_reps = SPLIT3_PLAN.n_repeats

    t_cv = time.perf_counter()
    P_oof = np.zeros((n_models, n_reps, n_train), dtype=float)
    p3f_oof = np.zeros((n_reps, n_train), dtype=float)
    wc_oof = np.zeros((n_reps, n_train), dtype=float)
    rail_die_oof = np.zeros((n_reps, n_train), dtype=bool)
    rail_live_oof = np.zeros((n_reps, n_train), dtype=bool)

    splits = list(SPLIT3_PLAN.splits(X, y))
    for rep, tr_i, va_i in splits:
        views = build_v8_views(
            train_raw.iloc[tr_i], y_np[tr_i], train_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        T0_tr, T0_va, T1_tr, T1_va, K_tr, K_va, P3F_tr, P3F_va, wc_va, _, rd_va, rl_va = views
        wc_oof[rep, va_i] = wc_va
        rail_die_oof[rep, va_i] = rd_va
        rail_live_oof[rep, va_i] = rl_va
        p3f_oof[rep, va_i] = fit_predict_p3f_specialist(
            P3F_tr, y_np[tr_i], X.iloc[tr_i], P3F_va, seed=SEED + rep, n_jobs=4
        )
        vmap = {"t0": (T0_tr, T0_va), "t1": (T1_tr, T1_va), "k": (K_tr, K_va)}
        y_tr = y_np[tr_i]
        for mi, (_, vk, est) in enumerate(zoo):
            Xtr_v, Xva_v = vmap[vk]
            m = clone(est)
            m.fit(Xtr_v, y_tr)
            P_oof[mi, rep, va_i] = m.predict_proba(Xva_v)[:, 1]

    print(f"[v8] SPLIT3_PLAN (3x15) done in {time.perf_counter() - t_cv:.1f}s")

    model_metrics = {}
    for mi, name in enumerate(names):
        res_m = CVResult(name, SPLIT3_PLAN, P_oof[mi], 0.0)
        sm = summarize(res_m, y, groups)
        model_metrics[name] = {
            "acc": sm["acc"],
            "mean_oof_acc": float(accuracy_score(y_np, P_oof[mi].mean(0) >= 0.5)),
            "logloss": sm["logloss"],
            "brier": sm["brier"],
        }
        print(
            f"[v8] {name:<9} 3x15={sm['acc']:.5f} mean={model_metrics[name]['mean_oof_acc']:.5f} "
            f"ll={sm['logloss']:.5f} br={sm['brier']:.5f}"
        )

    fnames = list(V8_FAMILY_MAP.keys())
    P_fam = np.stack(
        [np.mean([P_oof[names.index(k)] for k in ks], axis=0) for ks in V8_FAMILY_MAP.values()],
        axis=0,
    )
    fam_metrics = {}
    print("\n=== v8 6-Family Metrics (SPLIT3_PLAN 3x15) ===")
    for fi, fn in enumerate(fnames):
        res_f = CVResult(fn, SPLIT3_PLAN, P_fam[fi], 0.0)
        sf = summarize(res_f, y, groups)
        fam_metrics[fn] = {
            "acc": sf["acc"],
            "mean_oof_acc": float(accuracy_score(y_np, P_fam[fi].mean(0) >= 0.5)),
            "logloss": sf["logloss"],
            "brier": sf["brier"],
        }
        print(
            f"[fam] {fn:<10} 3x15={sf['acc']:.5f} mean={fam_metrics[fn]['mean_oof_acc']:.5f} "
            f"ll={sf['logloss']:.5f} br={sf['brier']:.5f}"
        )

    cands = nested_v8_swarm_cv(
        P_fam, fnames, y_np, X, wc_oof, rail_die_oof, rail_live_oof, p3f_oof,
        mr_thr=0.58, fast=False, seed=SEED,
    )
    for cname, cdata in cands.items():
        m = cdata["metrics"]
        print(
            f"[cand] {cname:<20} obj={m['joint_obj']:.5f} | 3x15={m['rep_cv3x15_acc']:.5f} "
            f"mean={m['mean_oof_acc']:.5f} ll={m['ll']:.5f} br={m['brier']:.5f} alpha={m['alpha']:.2f}"
        )

    # 10-seed full-train -> test bagging
    t_te = time.perf_counter()
    n_bags = 10
    views_f = build_v8_views(train_raw, y_np, test_raw, X, X_test)
    T0_tr, T0_te, T1_tr, T1_te, K_tr, K_te, P3F_tr, P3F_te, wc_te, _, rd_te, rl_te = views_f
    vmap_f = {"t0": (T0_tr, T0_te), "t1": (T1_tr, T1_te), "k": (K_tr, K_te)}

    P_test = np.zeros((n_models, n_test), dtype=float)
    p3f_test = np.zeros(n_test, dtype=float)
    for bag in range(n_bags):
        bseed = SEED + 100 * bag
        p3f_test += fit_predict_p3f_specialist(P3F_tr, y_np, X, P3F_te, seed=bseed, n_jobs=4) / n_bags
        bag_zoo = build_v8_zoo(seed=bseed, n_jobs=4)
        for mi, (_, vk, est) in enumerate(bag_zoo):
            Xtr_v, Xte_v = vmap_f[vk]
            est.fit(Xtr_v, y_np)
            P_test[mi] += est.predict_proba(Xte_v)[:, 1] / n_bags

    print(f"[v8] 10-seed test bagging done in {time.perf_counter() - t_te:.1f}s")

    P_fam_te = np.stack(
        [np.mean([P_test[names.index(k)] for k in ks], axis=0) for ks in V8_FAMILY_MAP.values()],
        axis=0,
    )
    t4_idx = [fnames.index(k) for k in V8_TREE4_FAMILIES]

    cand_out = {}
    for cname, cdata in cands.items():
        use_t4 = "tree4" in cname
        P_src = P_fam_te[t4_idx] if use_t4 else P_fam_te
        fam_list = list(V8_TREE4_FAMILIES) if use_t4 else fnames
        P_cal = np.stack(
            [apply_temperature(P_src[fi], cdata["temps"][fi]) for fi in range(len(fam_list))],
            axis=0,
        )
        p_te = pool_predictions(P_cal, cdata["weights"], mode="prob")
        if cdata["alpha"] > 0.0:
            p_te = _blend_p3f(p_te, p3f_test, X_test, wc_te, rd_te, rl_te, cdata["alpha"])
        p_te = apply_v8_gate(p_te, X_test, rd_te, rl_te, mr_thr=0.58)
        pred_te = (p_te >= 0.50).astype(int)

        met = dict(cdata["metrics"])
        met["pred_pos_test"] = int(pred_te.sum())
        met["p1_men_test"] = int(pred_te[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
        met["p3_fem_test"] = int(pred_te[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
        met["p3_boy_test"] = int(pred_te[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
        met["max_weight"] = float(np.max(cdata["weights"]))

        cand_out[cname] = {
            "metrics": met,
            "weights": {fam_list[i]: float(cdata["weights"][i]) for i in range(len(fam_list))},
            "temps": {fam_list[i]: float(cdata["temps"][i]) for i in range(len(fam_list))},
            "oof3": cdata["oof"].tolist(),
            "test_proba": p_te.tolist(),
            "test_pred": pred_te.tolist(),
        }

    return {
        "names": names,
        "fnames": fnames,
        "model_metrics": model_metrics,
        "fam_metrics": fam_metrics,
        "candidates": cand_out,
        "oofs3": {names[i]: P_oof[i].tolist() for i in range(n_models)},
        "p3f_oof3": p3f_oof.tolist(),
        "test_probs": {names[i]: P_test[i].tolist() for i in range(n_models)},
        "p3f_test": p3f_test.tolist(),
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np

    from titanic.config import REPORTS
    from titanic.data import load_raw
    from titanic.evaluate import CVResult, SPLIT3_PLAN, compare
    from titanic.features import build_frames
    from titanic.runs import log_experiment, save_run

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v8.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v8 cloud run finished in {elapsed:.1f}s")

    X, y, _ = build_frames(*load_raw())
    groups = X["group_id"].to_numpy()
    v7_path = REPORTS / "modal_v7_bundle.npz"
    res_v7 = None
    pred_v7 = None
    if v7_path.exists():
        b7 = np.load(v7_path)
        if "ens_oof3__v7_forest6_swarm" in b7:
            res_v7 = CVResult("v7_forest6_swarm", SPLIT3_PLAN, b7["ens_oof3__v7_forest6_swarm"], 0.0)
        if "ens_pred__v7_forest6_swarm" in b7:
            pred_v7 = b7["ens_pred__v7_forest6_swarm"].astype(int)

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_cands = {}
    npz_dict = {
        "oof3__p3f_spec": np.asarray(out["p3f_oof3"], dtype=np.float64),
        "test__p3f_spec": np.asarray(out["p3f_test"], dtype=np.float64),
    }
    for k, v in out["oofs3"].items():
        npz_dict[f"oof3__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["test_probs"].items():
        npz_dict[f"test__{k}"] = np.asarray(v, dtype=np.float64)

    for cname, cdata in out["candidates"].items():
        oof_c = np.asarray(cdata["oof3"], dtype=np.float64)
        p_te = np.asarray(cdata["test_proba"], dtype=np.float64)
        pr_te = np.asarray(cdata["test_pred"], dtype=np.int64)
        npz_dict[f"ens_oof3__{cname}"] = oof_c
        npz_dict[f"ens_test__{cname}"] = p_te
        npz_dict[f"ens_pred__{cname}"] = pr_te

        met = dict(cdata["metrics"])
        if res_v7 is not None:
            cmp7 = compare(CVResult(cname, SPLIT3_PLAN, oof_c, 0.0), res_v7, y, groups)
            met["vs_v7_acc_diff"] = cmp7["acc_diff"]
            met["vs_v7_ll_diff"] = cmp7["logloss_diff"]
            met["vs_v7_p_better"] = cmp7["p_a_better"]
        if pred_v7 is not None:
            met["diff_vs_v7_test"] = int((pr_te != pred_v7).sum())
        summary_cands[cname] = {
            "metrics": met,
            "weights": cdata["weights"],
            "temps": cdata["temps"],
        }

    # Select best local candidate: strictly compare joint_obj (and accuracy)
    win_name = max(
        summary_cands.keys(),
        key=lambda k: (
            summary_cands[k]["metrics"]["rep_cv3x15_acc"],
            -summary_cands[k]["metrics"]["ll"],
        ),
    )
    win_m = summary_cands[win_name]["metrics"]
    beats_v7 = (
        win_m["rep_cv3x15_acc"] > 0.84003
        and (win_m["ll"] < 0.37323 or win_m["brier"] < 0.11242)
    )

    summary = {
        "win_name": win_name,
        "beats_v7": bool(beats_v7),
        "model_metrics": out["model_metrics"],
        "fam_metrics": out["fam_metrics"],
        "candidates": summary_cands,
    }
    (REPORTS / "modal_v8_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(REPORTS / "modal_v8_bundle.npz", **npz_dict)

    print("\n=== v8 Candidates vs v7_forest6_swarm (3x15=0.84003, ll=0.37323, br=0.11242) ===")
    for cname, sdata in summary_cands.items():
        m = sdata["metrics"]
        kept_flag = (cname == win_name) and beats_v7
        vs_str = (
            f"vs_v7={m['vs_v7_acc_diff']:+.5f}(P={m['vs_v7_p_better']:.2f}) diff_te={m.get('diff_vs_v7_test', -1)}"
            if "vs_v7_acc_diff" in m
            else ""
        )
        print(
            f"  {cname:<20} 3x15={m['rep_cv3x15_acc']:.5f} mean={m['mean_oof_acc']:.5f} "
            f"ll={m['ll']:.5f} br={m['brier']:.5f} pos={m['pred_pos_test']}/418 "
            f"P1m={m['p1_men_test']}/55 P3f={m['p3_fem_test']}/72 P3b={m['p3_boy_test']}/17 {vs_str}"
        )
        log_experiment(
            exp_id=f"ens_{cname}",
            change=f"v8 18-model aligned View T + View K + P3F spec ({cname}, alpha={m['alpha']:.2f})",
            cv=m["rep_cv3x15_acc"],
            cv_logloss=m["ll"],
            pred_pos_test=m["pred_pos_test"],
            runtime=elapsed,
            kept=kept_flag,
            notes=(
                f"SPLIT3_PLAN meanOOF={m['mean_oof_acc']:.5f} brier={m['brier']:.5f} "
                f"P1m={m['p1_men_test']}/55 P3f={m['p3_fem_test']}/72 P3b={m['p3_boy_test']}/17"
            ),
        )

    res_win = CVResult(
        win_name,
        SPLIT3_PLAN,
        npz_dict[f"ens_oof3__{win_name}"],
        elapsed,
        {"acc": win_m["rep_cv3x15_acc"], "logloss": win_m["ll"], "brier": win_m["brier"]},
    )
    save_run(
        res_win,
        params={
            "weights": summary_cands[win_name]["weights"],
            "temps": summary_cands[win_name]["temps"],
            "alpha": win_m["alpha"],
        },
        note=f"v8 winner {win_name} (beats_v7={beats_v7})",
    )
    print(f"\nWinner: {win_name} | beats_v7={beats_v7}")
    print("Weights:", {k: round(v, 4) for k, v in summary_cands[win_name]["weights"].items()})

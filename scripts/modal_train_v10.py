"""Modal cloud runner v10: WCG-Clean View T + Konstantin View K Multi-Swarm.

Evaluates 10 diverse models (W10/W10s + K views across RF, ET, CatBoost, LightGBM)
on SPLIT3_PLAN (3x15), runs strict 5-fold group-nested 5-algorithm Multi-Swarm CV
for 4 candidates (v10_wcg_prob, v10_wcg_logit, v10_dual_prob, v10_dual_logit),
computes 10-seed full-train test bagging, compares against v7_forest6_swarm locally,
and saves reports/modal_v10_bundle.npz and reports/modal_v10_summary.json.

Usage:
    modal run scripts/modal_train_v10.py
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
def run_cloud_pipeline_v10():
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
    from titanic.v10_wcg_swarm import build_v10_views, build_v10_zoo, nested_v10_swarm_cv
    from titanic.v9_specialist import apply_v9_gate

    warnings.filterwarnings("ignore")

    train_raw = pd.read_csv("/root/data/raw/train.csv")
    test_raw = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = np.ascontiguousarray(y.to_numpy(int), dtype=np.int64)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)
    n_train = len(X)
    n_test = len(X_test)

    zoo = build_v10_zoo(seed=SEED, n_jobs=4)
    names = [z[0] for z in zoo]
    n_models = len(zoo)
    n_reps = SPLIT3_PLAN.n_repeats

    t_cv = time.perf_counter()
    P_oof = np.zeros((n_models, n_reps, n_train), dtype=np.float64)
    rd_oof = np.zeros((n_reps, n_train), dtype=bool)
    rl_oof = np.zeros((n_reps, n_train), dtype=bool)

    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        W10_tr, W10_va, W10s_tr, W10s_va, K_tr, K_va, rd_va, rl_va = build_v10_views(
            train_raw.iloc[tr_i], y_np[tr_i], train_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        rd_oof[rep, va_i] = rd_va
        rl_oof[rep, va_i] = rl_va
        vmap = {"w10": (W10_tr, W10_va), "w10s": (W10s_tr, W10s_va), "k": (K_tr, K_va)}
        y_tr = y_np[tr_i]
        for mi, (_, vk, est) in enumerate(zoo):
            Xtr_v, Xva_v = vmap[vk]
            m = clone(est)
            m.fit(Xtr_v, y_tr)
            P_oof[mi, rep, va_i] = m.predict_proba(Xva_v)[:, 1]

    print(f"[v10] SPLIT3_PLAN (3x15) done in {time.perf_counter() - t_cv:.1f}s")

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
            f"[v10] {name:<10} 3x15={sm['acc']:.5f} mean={model_metrics[name]['mean_oof_acc']:.5f} "
            f"ll={sm['logloss']:.5f} br={sm['brier']:.5f}"
        )

    wcg_idx = [i for i, n in enumerate(names) if not n.startswith("k_")]
    cands_cfg = [
        ("v10_wcg_prob", wcg_idx, "prob", 0.25, 0),
        ("v10_wcg_logit", wcg_idx, "logit", 0.25, 7),
        ("v10_dual_prob", list(range(n_models)), "prob", 0.22, 13),
        ("v10_dual_logit", list(range(n_models)), "logit", 0.22, 19),
    ]

    cand_raw = {}
    for cname, idxs, mode, mw, sofs in cands_cfg:
        oof_c, w_c, met_c = nested_v10_swarm_cv(
            P_oof[idxs], y_np, X, rd_oof, rl_oof,
            mode=mode, max_weight=mw, l2_reg=0.04,
            thr_male=0.58, thr_p3b=0.58, fast=False, seed=SEED + sofs,
        )
        cand_raw[cname] = {
            "idxs": idxs,
            "mnames": [names[i] for i in idxs],
            "mode": mode,
            "weights": w_c,
            "oof3": oof_c,
            "metrics": met_c,
        }
        print(
            f"[cand] {cname:<16} obj={met_c['joint_obj']:.5f} | 3x15={met_c['rep_cv3x15_acc']:.5f} "
            f"mean={met_c['mean_oof_acc']:.5f} ll={met_c['ll']:.5f} br={met_c['brier']:.5f}"
        )

    # 10-seed full-train -> test bagging
    t_te = time.perf_counter()
    n_bags = 10
    W10_tr, W10_te, W10s_tr, W10s_te, K_tr, K_te, rd_te, rl_te = build_v10_views(
        train_raw, y_np, test_raw, X, X_test
    )
    vmap_f = {"w10": (W10_tr, W10_te), "w10s": (W10s_tr, W10s_te), "k": (K_tr, K_te)}
    P_test = np.zeros((n_models, n_test), dtype=np.float64)
    for bag in range(n_bags):
        bag_zoo = build_v10_zoo(seed=SEED + 100 * bag, n_jobs=4)
        for mi, (_, vk, est) in enumerate(bag_zoo):
            Xtr_v, Xte_v = vmap_f[vk]
            est.fit(Xtr_v, y_np)
            P_test[mi] += est.predict_proba(Xte_v)[:, 1] / n_bags

    print(f"[v10] 10-seed test bagging done in {time.perf_counter() - t_te:.1f}s")

    cand_out = {}
    for cname, cd in cand_raw.items():
        idxs = cd["idxs"]
        mnames_c = cd["mnames"]
        w_c = cd["weights"]
        p_pool = pool_predictions(P_test[idxs], w_c, mode=cd["mode"])
        p_te, pred_te = apply_v9_gate(p_pool, X_test, rd_te, rl_te, thr_male=0.58, thr_p3b=0.58)

        met = dict(cd["metrics"])
        met["pred_pos_test"] = int(pred_te.sum())
        met["p1_men_test"] = int(pred_te[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
        met["p3_fem_test"] = int(pred_te[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
        met["p3_boy_test"] = int(pred_te[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
        met["max_weight"] = float(np.max(w_c))

        cand_out[cname] = {
            "metrics": met,
            "weights": {mnames_c[i]: float(w_c[i]) for i in range(len(mnames_c))},
            "oof3": cd["oof3"].tolist(),
            "test_proba": p_te.tolist(),
            "test_pred": pred_te.tolist(),
        }

    return {
        "names": names,
        "model_metrics": model_metrics,
        "candidates": cand_out,
        "oofs3": {names[i]: P_oof[i].tolist() for i in range(n_models)},
        "test_probs": {names[i]: P_test[i].tolist() for i in range(n_models)},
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
    out = run_cloud_pipeline_v10.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v10 cloud run finished in {elapsed:.1f}s")

    train_raw, test_raw = load_raw()
    X, y, X_test = build_frames(train_raw, test_raw)
    groups = X["group_id"].to_numpy()

    v7_path = REPORTS / "modal_v7_bundle.npz"
    res_v7 = None
    pred_v7 = None
    p_v7 = None
    if v7_path.exists():
        b7 = np.load(v7_path)
        if "ens_oof3__v7_forest6_swarm" in b7:
            res_v7 = CVResult("v7_forest6_swarm", SPLIT3_PLAN, b7["ens_oof3__v7_forest6_swarm"], 0.0)
        if "ens_pred__v7_forest6_swarm" in b7:
            pred_v7 = b7["ens_pred__v7_forest6_swarm"].astype(int)
        if "ens_test__v7_forest6_swarm" in b7:
            p_v7 = b7["ens_test__v7_forest6_swarm"]

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary_cands = {}
    npz_dict = {}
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
            met["vs_v7_acc_diff"] = float(cmp7["acc_diff"])
            met["vs_v7_ll_diff"] = float(cmp7["logloss_diff"])
            met["vs_v7_p_better"] = float(cmp7["p_a_better"])
        if pred_v7 is not None:
            diffs = np.where(pr_te != pred_v7)[0]
            met["diff_vs_v7_test"] = int(len(diffs))
            met["p12_fem_flips_vs_v7"] = int(
                sum(1 for i in diffs if X_test.iloc[i]["Pclass"] <= 2 and X_test.iloc[i]["is_female"] == 1)
            )
        summary_cands[cname] = {"metrics": met, "weights": cdata["weights"]}

    win_name = min(
        summary_cands.keys(),
        key=lambda k: (
            summary_cands[k]["metrics"]["joint_obj"],
            -summary_cands[k]["metrics"]["rep_cv3x15_acc"],
        ),
    )
    win_m = summary_cands[win_name]["metrics"]
    beats_v7 = (
        win_m["rep_cv3x15_acc"] > 0.84003
        and win_m["ll"] < 0.37323
        and win_m["brier"] < 0.11242
        and win_m.get("p12_fem_flips_vs_v7", 0) == 0
    )

    summary = {
        "win_name": win_name,
        "beats_v7": bool(beats_v7),
        "model_metrics": out["model_metrics"],
        "candidates": summary_cands,
    }
    (REPORTS / "modal_v10_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    np.savez_compressed(REPORTS / "modal_v10_bundle.npz", **npz_dict)

    print("\n=== v10 Candidates vs v7_forest6_swarm (3x15=0.84003 ll=0.37323 br=0.11242) ===")
    for cname, sdata in summary_cands.items():
        m = sdata["metrics"]
        kept_flag = (cname == win_name) and bool(beats_v7)
        vs_str = (
            f"vs_v7={m['vs_v7_acc_diff']:+.5f}(P={m['vs_v7_p_better']:.2f}) "
            f"d7={m.get('diff_vs_v7_test', -1)} p12f={m.get('p12_fem_flips_vs_v7', -1)}"
            if "vs_v7_acc_diff" in m
            else ""
        )
        print(
            f"  {cname:<16} obj={m['joint_obj']:.5f} 3x15={m['rep_cv3x15_acc']:.5f} "
            f"mean={m['mean_oof_acc']:.5f} ll={m['ll']:.5f} br={m['brier']:.5f} "
            f"pos={m['pred_pos_test']}/418 P1m={m['p1_men_test']}/55 P3f={m['p3_fem_test']}/72 "
            f"P3b={m['p3_boy_test']}/17 {vs_str}"
        )
        log_experiment(
            exp_id=f"ens_{cname}",
            change=f"v10 WCG-clean View T + K 5-algo swarm + full adult-male gate ({cname})",
            cv=m["rep_cv3x15_acc"],
            cv_logloss=m["ll"],
            pred_pos_test=m["pred_pos_test"],
            runtime=elapsed,
            kept=kept_flag,
            notes=(
                f"SPLIT3 meanOOF={m['mean_oof_acc']:.5f} brier={m['brier']:.5f} "
                f"P1m={m['p1_men_test']}/55 P3f={m['p3_fem_test']}/72 P3b={m['p3_boy_test']}/17 "
                f"d7={m.get('diff_vs_v7_test', -1)}"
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
        params={"weights": summary_cands[win_name]["weights"]},
        note=f"v10 winner {win_name} (beats_v7={beats_v7})",
    )

    print(f"\nWinner: {win_name} | beats_v7={beats_v7}")
    print("Weights:", {k: round(v, 4) for k, v in sorted(summary_cands[win_name]["weights"].items(), key=lambda x: -x[1])})
    if pred_v7 is not None:
        pr_win = npz_dict[f"ens_pred__{win_name}"]
        p_win = npz_dict[f"ens_test__{win_name}"]
        diffs = np.where(pr_win != pred_v7)[0]
        print(f"\nTest diffs ({win_name} vs v7_forest6_swarm): {len(diffs)}")
        for i in diffs:
            row = test_raw.iloc[i]
            xr = X_test.iloc[i]
            p7_str = f"{p_v7[i]:.3f}" if p_v7 is not None else "?"
            print(
                f"  Pid={int(row['PassengerId']):4d} Pc={int(row['Pclass'])} Sex={row['Sex']:6s} "
                f"Title={xr['title']:6s} Emb={row['Embarked']} Fare={row['Fare']} t_cnt={int(xr['ticket_size'])} "
                f"| v7={pred_v7[i]}({p7_str}) -> v10={pr_win[i]}({p_win[i]:.3f}) | {row['Name'][:32]}"
            )

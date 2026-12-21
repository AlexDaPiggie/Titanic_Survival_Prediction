"""Modal cloud runner v7: Dual-View Domain-Aligned Transductive + Konstantin 6-feat
16-Model 6-Family Calibrated Multi-Swarm on SPLIT3_PLAN (3x15).

Usage:
    modal run scripts/modal_train_v7.py
"""

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "titanic-swarm-ensemble"
app = modal.App(APP_NAME)

ROOT = Path(__file__).resolve().parents[1]

# Keep exact pip_install list so Modal hits 100% cached container image in 0s!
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
def run_cloud_pipeline_v7():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

    from titanic.config import SEED
    from titanic.evaluate import CVResult, EPS, SPLIT3_PLAN, compare, summarize
    from titanic.features import build_frames
    from titanic.swarm import pool_predictions
    from titanic.v6_pipeline import apply_v6_rail
    from titanic.v7_mega import (
        V7_FAMILY_MAP,
        apply_temperature,
        build_v7_views,
        build_v7_zoo,
        nested_v7_mega_swarm_cv,
    )

    warnings.filterwarnings("ignore")

    train_raw = pd.read_csv("/root/data/raw/train.csv")
    test_raw = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = y.to_numpy(int)
    n_train = len(X)
    n_test = len(X_test)
    groups = X["group_id"].to_numpy()

    zoo = build_v7_zoo(seed=SEED, n_jobs=4)
    names = [z[0] for z in zoo]
    n_models = len(zoo)
    n_reps = SPLIT3_PLAN.n_repeats

    t_cv = time.perf_counter()
    P_oof = np.zeros((n_models, n_reps, n_train), dtype=float)
    wcg_kin_oof = np.zeros((n_reps, n_train), dtype=float)
    rail_die_oof = np.zeros((n_reps, n_train), dtype=bool)
    rail_live_oof = np.zeros((n_reps, n_train), dtype=bool)

    splits = list(SPLIT3_PLAN.splits(X, y))
    for si, (rep, tr_i, va_i) in enumerate(splits):
        T0_tr, T0_va, T1_tr, T1_va, K_tr, K_va, wc_va, wk_va, rd_va, rl_va = build_v7_views(
            train_raw.iloc[tr_i], y_np[tr_i], train_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        wcg_kin_oof[rep, va_i] = wk_va
        rail_die_oof[rep, va_i] = rd_va
        rail_live_oof[rep, va_i] = rl_va
        vmap = {"t0": (T0_tr, T0_va), "t1": (T1_tr, T1_va), "k": (K_tr, K_va)}
        y_tr = y_np[tr_i]
        for mi, (name, vk, est) in enumerate(zoo):
            Xtr_v, Xva_v = vmap[vk]
            m = clone(est)
            m.fit(Xtr_v, y_tr)
            P_oof[mi, rep, va_i] = m.predict_proba(Xva_v)[:, 1]

    print(f"[v7] SPLIT3_PLAN (3x15) done in {time.perf_counter() - t_cv:.1f}s")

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
            f"[v7] {name:<9} 3x15={sm['acc']:.5f} mean={model_metrics[name]['mean_oof_acc']:.5f} "
            f"ll={sm['logloss']:.5f} br={sm['brier']:.5f}"
        )

    fnames = list(V7_FAMILY_MAP.keys())
    P_fam = np.stack(
        [np.mean([P_oof[names.index(k)] for k in ks], axis=0) for ks in V7_FAMILY_MAP.values()],
        axis=0,
    )
    fam_metrics = {}
    print("\n=== v7 6-Family Metrics (SPLIT3_PLAN 3x15) ===")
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
            f"[fam] {fn:<9} 3x15={sf['acc']:.5f} mean={fam_metrics[fn]['mean_oof_acc']:.5f} "
            f"ll={sf['logloss']:.5f} br={sf['brier']:.5f}"
        )

    res_kin = CVResult("wcg_kin_v6", SPLIT3_PLAN, wcg_kin_oof, 0.0)
    s_kin = summarize(res_kin, y, groups)
    print(f"[ref] wcg_kin   3x15={s_kin['acc']:.5f} ll={s_kin['logloss']:.5f} br={s_kin['brier']:.5f}")

    candidates = [
        ("v7_prob_rail", "prob", True),
        ("v7_prob_norail", "prob", False),
        ("v7_logit_rail", "logit", True),
        ("v7_logit_norail", "logit", False),
    ]
    cand_results = {}
    for cname, mode, use_rail in candidates:
        oof_c, w_c, temps_c, met_c = nested_v7_mega_swarm_cv(
            P_fam, y_np, groups, rail_die_oof, rail_live_oof,
            mode=mode, use_rail=use_rail, max_weight=0.30, l2_reg=0.025, fast=False, seed=SEED,
        )
        res_c = CVResult(cname, SPLIT3_PLAN, oof_c, 0.0)
        sc = summarize(res_c, y, groups)
        ck = compare(res_c, res_kin, y, groups)
        met_c["rep_cv3x15_acc"] = sc["acc"]
        met_c["ll"] = sc["logloss"]
        met_c["brier"] = sc["brier"]
        met_c["cmp_kin"] = ck
        beats_all_fams = all(
            met_c["rep_cv3x15_acc"] > fam_metrics[fn]["acc"]
            and met_c["ll"] < fam_metrics[fn]["logloss"]
            and met_c["brier"] < fam_metrics[fn]["brier"]
            for fn in fnames
        )
        met_c["beats_all_fams"] = bool(beats_all_fams)
        cand_results[cname] = {
            "oof": oof_c,
            "weights": w_c,
            "temps": temps_c,
            "metrics": met_c,
            "mode": mode,
            "use_rail": use_rail,
        }
        print(
            f"[cand] {cname:<16} obj={met_c['joint_obj']:.5f} "
            f"| 3x15={met_c['rep_cv3x15_acc']:.5f} mean={met_c['mean_oof_acc']:.5f} "
            f"ll={met_c['ll']:.5f} br={met_c['brier']:.5f} "
            f"| vs_kin={ck['acc_diff']:+.5f}(P={ck['p_a_better']:.2f}) beats_all={beats_all_fams}"
        )

    win_name = min(cand_results.keys(), key=lambda k: cand_results[k]["metrics"]["joint_obj"])
    win = cand_results[win_name]
    print(f"\n[select] Local winner: {win_name} (obj={win['metrics']['joint_obj']:.5f})")

    # 10-seed full-train -> test bagging
    t_te = time.perf_counter()
    n_bags = 10
    T0_tr, T0_te, T1_tr, T1_te, K_tr, K_te, wc_te, wk_te, rd_te, rl_te = build_v7_views(
        train_raw, y_np, test_raw, X, X_test
    )
    vmap_f = {"t0": (T0_tr, T0_te), "t1": (T1_tr, T1_te), "k": (K_tr, K_te)}
    P_test = np.zeros((n_models, n_test), dtype=float)
    for bag in range(n_bags):
        bag_zoo = build_v7_zoo(seed=SEED + 100 * bag, n_jobs=4)
        for mi, (name, vk, est) in enumerate(bag_zoo):
            Xtr_v, Xte_v = vmap_f[vk]
            est.fit(Xtr_v, y_np)
            P_test[mi] += est.predict_proba(Xte_v)[:, 1] / n_bags

    print(f"[v7] 10-seed test bagging done in {time.perf_counter() - t_te:.1f}s")

    P_fam_te = np.stack(
        [np.mean([P_test[names.index(k)] for k in ks], axis=0) for ks in V7_FAMILY_MAP.values()],
        axis=0,
    )
    P_fam_te_cal = np.stack(
        [apply_temperature(P_fam_te[fi], win["temps"][fi]) for fi in range(len(fnames))],
        axis=0,
    )
    p_test = pool_predictions(P_fam_te_cal, win["weights"], mode=win["mode"])
    if win["use_rail"]:
        p_test = apply_v6_rail(p_test, rd_te, rl_te)
    pred_test = (p_test >= 0.5).astype(int)

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
    print(
        f"[final] v7_mega_swarm ({win_name}): pos={pos_test}/418 ({pos_test/418:.4f}) "
        f"| P1_men={p1_men}/55 | P3_fem={p3_fem}/72 | P3_boy={p3_boy}/17"
    )

    weights_dict = {fnames[i]: float(win["weights"][i]) for i in range(len(fnames))}
    temps_dict = {fnames[i]: float(win["temps"][i]) for i in range(len(fnames))}
    ens_metrics = dict(win["metrics"])
    ens_metrics["pred_pos_test"] = pos_test
    ens_metrics["p1_men_test"] = p1_men
    ens_metrics["p3_fem_test"] = p3_fem
    ens_metrics["p3_boy_test"] = p3_boy
    ens_metrics["max_weight"] = float(np.max(win["weights"]))

    return {
        "win_name": win_name,
        "names": names,
        "fnames": fnames,
        "model_metrics": model_metrics,
        "fam_metrics": fam_metrics,
        "candidates": {k: v["metrics"] for k, v in cand_results.items()},
        "ens_metrics": ens_metrics,
        "weights": weights_dict,
        "temps": temps_dict,
        "wcg_kin_oof": wcg_kin_oof.tolist(),
        "ens_oof3": win["oof"].tolist(),
        "oofs3": {names[i]: P_oof[i].tolist() for i in range(n_models)},
        "test_probs": {names[i]: P_test[i].tolist() for i in range(n_models)},
        "test_proba": p_test.tolist(),
        "test_pred": pred_test.tolist(),
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np

    from titanic.config import REPORTS
    from titanic.evaluate import CVResult, SPLIT3_PLAN
    from titanic.runs import log_experiment, save_run

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v7.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v7 cloud run finished in {elapsed:.1f}s (winner: {out['win_name']})")

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "win_name": out["win_name"],
        "model_metrics": out["model_metrics"],
        "fam_metrics": out["fam_metrics"],
        "candidates": out["candidates"],
        "ens_metrics": out["ens_metrics"],
        "weights": out["weights"],
        "temps": out["temps"],
    }
    (REPORTS / "modal_v7_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    npz_dict = {
        "oof3__wcg_kin_v6": np.asarray(out["wcg_kin_oof"], dtype=np.float64),
        "ens_oof3__v7_mega_swarm": np.asarray(out["ens_oof3"], dtype=np.float64),
        "ens_test__v7_mega_swarm": np.asarray(out["test_proba"], dtype=np.float64),
        "ens_pred__v7_mega_swarm": np.asarray(out["test_pred"], dtype=np.int64),
    }
    for k, v in out["oofs3"].items():
        npz_dict[f"oof3__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["test_probs"].items():
        npz_dict[f"test__{k}"] = np.asarray(v, dtype=np.float64)
    np.savez_compressed(REPORTS / "modal_v7_bundle.npz", **npz_dict)

    em = out["ens_metrics"]
    res_ens = CVResult(
        "v7_mega_swarm",
        SPLIT3_PLAN,
        np.asarray(out["ens_oof3"], dtype=np.float64),
        elapsed,
        {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
    )
    save_run(
        res_ens,
        params={"weights": out["weights"], "temps": out["temps"], "variant": out["win_name"]},
        note=f"v7 dual-view aligned transductive + Konstantin 6-feat 16-model mega-swarm ({out['win_name']})",
    )
    log_experiment(
        exp_id="ens_v7_mega_swarm",
        change=f"v7 16-model 6-family aligned transductive + Konstantin 6-feat mega-swarm ({out['win_name']})",
        cv=em["mean_oof_acc"],
        cv_logloss=em["ll"],
        pred_pos_test=em["pred_pos_test"],
        runtime=elapsed,
        kept=True,
        notes=(
            f"SPLIT3_PLAN rep={em['rep_cv3x15_acc']:.5f} brier={em['brier']:.5f} "
            f"beats_all={em['beats_all_fams']} P1m={em['p1_men_test']}/55 "
            f"P3f={em['p3_fem_test']}/72 P3b={em['p3_boy_test']}/17"
        ),
    )

    print("\n=== v7 6-Family Weights & Temperatures ===")
    for k, w in sorted(out["weights"].items(), key=lambda x: -x[1]):
        print(f"  {k:<10} w={w:.4f}  T={out['temps'][k]:.3f}")
    print(
        f"\nWinner: {out['win_name']} | 3x15={em['rep_cv3x15_acc']:.5f} meanOOF={em['mean_oof_acc']:.5f} "
        f"| ll={em['ll']:.5f} | brier={em['brier']:.5f} | beats_all={em['beats_all_fams']} "
        f"| pos_test={em['pred_pos_test']}/418"
    )

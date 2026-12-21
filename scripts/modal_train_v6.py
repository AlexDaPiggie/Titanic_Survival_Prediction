"""Modal cloud runner v6: Zero-self-leakage dual-view group-dropout 16-model
Multi-Swarm evaluated on CV10x5 + SGKF10 + Contested Segments.

Usage:
    modal run scripts/modal_train_v6.py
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
def run_cloud_pipeline_v6():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
    from sklearn.model_selection import StratifiedGroupKFold

    from titanic.config import SEED
    from titanic.evaluate import CVResult, DEFAULT_PLAN, EPS, compare, summarize
    from titanic.features import build_frames
    from titanic.swarm import pool_predictions
    from titanic.v6_pipeline import (
        apply_v6_rail,
        build_v6_views,
        build_v6_zoo,
        compute_contested_masks,
        nested_v6_swarm_cv,
    )

    warnings.filterwarnings("ignore")

    train_raw = pd.read_csv("/root/data/raw/train.csv")
    test_raw = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = y.to_numpy(int)
    n_train = len(X)
    n_test = len(X_test)
    groups = X["group_id"].to_numpy()

    zoo = build_v6_zoo(seed=SEED, n_jobs=4)
    names = [z[0] for z in zoo]
    n_models = len(zoo)
    n_reps = DEFAULT_PLAN.n_repeats
    n_splits = DEFAULT_PLAN.n_splits

    def _pick_view(views, vk):
        S1_tr, S1_un, S1s_tr, S1s_un, S2_tr, S2_un, S2s_tr, S2s_un = views[:8]
        if vk == "s1_raw":
            return S1_tr, S1_un
        if vk == "s1_scaled":
            return S1s_tr, S1s_un
        if vk == "s2_raw":
            return S2_tr, S2_un
        return S2s_tr, S2s_un

    # 1. Full DEFAULT_PLAN (10x5 = 50 splits) for all 16 models
    t_cv = time.perf_counter()
    P_cv10 = np.zeros((n_models, n_reps, n_train), dtype=float)
    wcg_kin_oof = np.zeros((n_reps, n_train), dtype=float)
    rail_die_oof = np.zeros((n_reps, n_train), dtype=bool)
    rail_live_oof = np.zeros((n_reps, n_train), dtype=bool)
    wc_oof_reps = np.zeros((n_reps, n_train), dtype=float)

    splits = list(DEFAULT_PLAN.splits(X, y))
    for si, (rep, tr_i, va_i) in enumerate(splits):
        view_cache = {}
        for pdp in (0.20, 0.25):
            view_cache[pdp] = build_v6_views(
                X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i],
                p_drop=pdp, drop_seed=SEED + 31 * si + int(pdp * 100),
            )
        wc_va, wk_va, rd_va, rl_va = view_cache[0.20][8:]
        wc_oof_reps[rep, va_i] = wc_va
        wcg_kin_oof[rep, va_i] = wk_va
        rail_die_oof[rep, va_i] = rd_va
        rail_live_oof[rep, va_i] = rl_va

        y_tr = y_np[tr_i]
        for mi, (name, vk, pdp, est) in enumerate(zoo):
            Xtr_v, Xva_v = _pick_view(view_cache[pdp], vk)
            m = clone(est)
            m.fit(Xtr_v, y_tr)
            P_cv10[mi, rep, va_i] = m.predict_proba(Xva_v)[:, 1]

    print(f"[v6] CV10x5 done in {time.perf_counter() - t_cv:.1f}s")

    # 2. Full SGKF10 (strict group-blind CV) for all 16 models
    t_sg = time.perf_counter()
    P_sgkf = np.zeros((n_models, n_train), dtype=float)
    sgkf = StratifiedGroupKFold(n_splits=10)
    for fi, (tr_i, va_i) in enumerate(sgkf.split(X, y_np, groups)):
        view_cache = {}
        for pdp in (0.20, 0.25):
            view_cache[pdp] = build_v6_views(
                X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i],
                p_drop=pdp, drop_seed=SEED + 1000 + 37 * fi + int(pdp * 100),
            )
        y_tr = y_np[tr_i]
        for mi, (name, vk, pdp, est) in enumerate(zoo):
            Xtr_v, Xva_v = _pick_view(view_cache[pdp], vk)
            m = clone(est)
            m.fit(Xtr_v, y_tr)
            P_sgkf[mi, va_i] = m.predict_proba(Xva_v)[:, 1]

    print(f"[v6] SGKF10 done in {time.perf_counter() - t_sg:.1f}s")

    model_metrics = {}
    for mi, name in enumerate(names):
        res_m = CVResult(name, DEFAULT_PLAN, P_cv10[mi], 0.0)
        s_m = summarize(res_m, y, groups)
        sg_acc = float(accuracy_score(y_np, P_sgkf[mi] >= 0.5))
        sg_ll = float(log_loss(y_np, np.clip(P_sgkf[mi], EPS, 1.0 - EPS)))
        model_metrics[name] = {
            "cv10_acc": s_m["acc"],
            "cv10_ll": s_m["logloss"],
            "cv10_brier": s_m["brier"],
            "sgkf10_acc": sg_acc,
            "sgkf10_ll": sg_ll,
        }
        print(
            f"[v6] {name:<8} CV10={s_m['acc']:.5f} ll={s_m['logloss']:.5f} "
            f"| SGKF10={sg_acc:.5f} ll={sg_ll:.5f}"
        )

    res_kin = CVResult("wcg_kin_v6", DEFAULT_PLAN, wcg_kin_oof, 0.0)
    s_kin = summarize(res_kin, y, groups)
    s_rf_idx = names.index("s1_rf")
    res_srf = CVResult("s1_rf", DEFAULT_PLAN, P_cv10[s_rf_idx], 0.0)
    print(f"[v6] wcg_kin  CV10={s_kin['acc']:.5f} ll={s_kin['logloss']:.5f} brier={s_kin['brier']:.5f}")

    # 3. Nested 5-fold group-outer Multi-Swarm CV for 4 clean candidates (fixed thr=0.50)
    wc_mean = wc_oof_reps.mean(axis=0)
    candidates = [
        ("v6_prob_rail", "prob", True),
        ("v6_prob_norail", "prob", False),
        ("v6_logit_rail", "logit", True),
        ("v6_logit_norail", "logit", False),
    ]
    cand_results = {}
    for cname, space, use_rail in candidates:
        oof_c, sg_c, w_c, met_c = nested_v6_swarm_cv(
            P_cv10,
            P_sgkf,
            y_np,
            X,
            wc_mean,
            rail_die_oof,
            rail_live_oof,
            space=space,
            use_rail=use_rail,
            max_weight=0.16,
            l2_reg=0.015,
            fast=False,
            seed=SEED,
        )
        res_c = CVResult(cname, DEFAULT_PLAN, oof_c, 0.0)
        sum_c = summarize(res_c, y, groups)
        cmp_kin = compare(res_c, res_kin, y, groups)
        cmp_srf = compare(res_c, res_srf, y, groups)
        met_c["cv10_acc"] = sum_c["acc"]
        met_c["cv10_ll"] = sum_c["logloss"]
        met_c["cv10_brier"] = sum_c["brier"]
        met_c["cmp_kin"] = cmp_kin
        met_c["cmp_srf"] = cmp_srf
        gate_ok = (
            cmp_kin["acc_diff"] > 0.0
            and cmp_kin["logloss_diff"] < -0.05
            and met_c["sgkf10_acc"] >= 0.820
            and met_c["sgkf10_ll"] <= 0.422
            and met_c["contested"]["P3_Fem_noWCG"]["cv10_ll"] < 0.630
            and met_c["contested"]["P3_Boys_all"]["cv10_acc"] >= 0.75
            and met_c["contested"]["P1_Men_all"]["cv10_acc"] >= 0.64
        )
        met_c["gate_ok"] = bool(gate_ok)
        cand_results[cname] = {
            "oof_cv10": oof_c,
            "oof_sgkf": sg_c,
            "weights": w_c,
            "metrics": met_c,
            "space": space,
            "use_rail": use_rail,
        }
        print(
            f"[cand] {cname:<16} joint={met_c['joint_loss']:.5f} "
            f"| CV10={met_c['cv10_acc']:.5f} ll={met_c['cv10_ll']:.5f} "
            f"| SGKF10={met_c['sgkf10_acc']:.5f} ll={met_c['sgkf10_ll']:.5f} "
            f"| vs_kin={cmp_kin['acc_diff']:+.5f}(P={cmp_kin['p_a_better']:.2f}) "
            f"| gate={gate_ok}"
        )

    # Select winner strictly by lowest nested joint_loss (prefer gate_ok candidates)
    passing = [k for k, v in cand_results.items() if v["metrics"]["gate_ok"]]
    pool_keys = passing if passing else list(cand_results.keys())
    win_name = min(pool_keys, key=lambda k: cand_results[k]["metrics"]["joint_loss"])
    win = cand_results[win_name]
    print(f"\n[select] Local winner: {win_name} (joint_loss={win['metrics']['joint_loss']:.5f}, gate={win['metrics']['gate_ok']})")

    # 4. 10-seed bagged full-train -> test predictions for all 16 models
    t_te = time.perf_counter()
    n_bags = 10
    P_test = np.zeros((n_models, n_test), dtype=float)
    _, _, _, _, _, _, _, _, wc_te, wk_te, rd_te, rl_te = build_v6_views(X, y, X_test, p_drop=0.0)

    for bag in range(n_bags):
        bseed = SEED + 100 * bag
        bag_zoo = build_v6_zoo(seed=bseed, n_jobs=4)
        v_cache = {
            pdp: build_v6_views(X, y, X_test, p_drop=pdp, drop_seed=bseed + int(pdp * 100))
            for pdp in (0.20, 0.25)
        }
        for mi, (name, vk, pdp, est) in enumerate(bag_zoo):
            Xtr_v, Xte_v = _pick_view(v_cache[pdp], vk)
            est.fit(Xtr_v, y_np)
            P_test[mi] += est.predict_proba(Xte_v)[:, 1] / n_bags

    print(f"[v6] 10-seed test bagging done in {time.perf_counter() - t_te:.1f}s")

    w_win = win["weights"]
    p_test = pool_predictions(P_test, w_win, mode=win["space"])
    if win["use_rail"]:
        p_test = apply_v6_rail(p_test, rd_te, rl_te)
    pred_test = (p_test >= 0.5).astype(int)

    pos_test = int(pred_test.sum())
    p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
    p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
    p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())
    print(
        f"[final] v6_joint_swarm ({win_name}): pos={pos_test}/418 ({pos_test/418:.4f}) "
        f"| P1_men={p1_men}/55 | P3_fem={p3_fem}/72 | P3_boy={p3_boy}/17"
    )

    weights_dict = {names[i]: float(w_win[i]) for i in range(n_models)}
    ens_metrics = dict(win["metrics"])
    ens_metrics["pred_pos_test"] = pos_test
    ens_metrics["p1_men_test"] = p1_men
    ens_metrics["p3_fem_test"] = p3_fem
    ens_metrics["p3_boy_test"] = p3_boy
    ens_metrics["max_weight"] = float(np.max(w_win))

    return {
        "win_name": win_name,
        "names": names,
        "model_metrics": model_metrics,
        "candidates": {k: v["metrics"] for k, v in cand_results.items()},
        "ens_metrics": ens_metrics,
        "weights": weights_dict,
        "wcg_kin_oof": wcg_kin_oof.tolist(),
        "ens_oof_cv10": win["oof_cv10"].tolist(),
        "ens_oof_sgkf": win["oof_sgkf"].tolist(),
        "oofs_cv10": {names[i]: P_cv10[i].tolist() for i in range(n_models)},
        "oofs_sgkf": {names[i]: P_sgkf[i].tolist() for i in range(n_models)},
        "test_probs": {names[i]: P_test[i].tolist() for i in range(n_models)},
        "test_proba": p_test.tolist(),
        "test_pred": pred_test.tolist(),
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np

    from titanic.config import REPORTS
    from titanic.evaluate import CVResult, DEFAULT_PLAN
    from titanic.runs import log_experiment, save_run

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v6.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v6 cloud run finished in {elapsed:.1f}s (winner: {out['win_name']})")

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "win_name": out["win_name"],
        "model_metrics": out["model_metrics"],
        "candidates": out["candidates"],
        "ens_metrics": out["ens_metrics"],
        "weights": out["weights"],
    }
    (REPORTS / "modal_v6_summary.json").write_text(json.dumps(summary, indent=2))

    npz_dict = {
        "oof10__wcg_kin_v6": np.asarray(out["wcg_kin_oof"], dtype=np.float64),
        "ens_oof10__v6_joint_swarm": np.asarray(out["ens_oof_cv10"], dtype=np.float64),
        "ens_sgkf__v6_joint_swarm": np.asarray(out["ens_oof_sgkf"], dtype=np.float64),
        "ens_test__v6_joint_swarm": np.asarray(out["test_proba"], dtype=np.float64),
        "ens_pred__v6_joint_swarm": np.asarray(out["test_pred"], dtype=np.int64),
    }
    for k, v in out["oofs_cv10"].items():
        npz_dict[f"oof10__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["oofs_sgkf"].items():
        npz_dict[f"sgkf__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["test_probs"].items():
        npz_dict[f"test__{k}"] = np.asarray(v, dtype=np.float64)
    np.savez_compressed(REPORTS / "modal_v6_bundle.npz", **npz_dict)

    em = out["ens_metrics"]
    res_ens = CVResult(
        "v6_joint_swarm",
        DEFAULT_PLAN,
        np.asarray(out["ens_oof_cv10"], dtype=np.float64),
        elapsed,
        {"acc": em["cv10_acc"], "logloss": em["cv10_ll"], "brier": em["cv10_brier"]},
    )
    save_run(
        res_ens,
        params={"weights": out["weights"], "variant": out["win_name"], "threshold": 0.50},
        note=f"v6 zero-leak dual-view group-dropout 16-model joint swarm ({out['win_name']})",
    )
    log_experiment(
        exp_id="ens_v62_joint_swarm",
        change=f"v6.2 16-model dual-granularity View S joint multi-swarm ({out['win_name']})",
        cv=em["cv10_acc"],
        cv_group_blind=em["sgkf10_acc"],
        cv_logloss=em["cv10_ll"],
        pred_pos_test=em["pred_pos_test"],
        runtime=elapsed,
        kept=True,
        notes=(
            f"CV10x5 brier={em['cv10_brier']:.5f} SGKF10_ll={em['sgkf10_ll']:.5f} "
            f"vs_kin={em['cmp_kin']['acc_diff']:+.5f}(P={em['cmp_kin']['p_a_better']:.2f}) "
            f"gate={em['gate_ok']}"
        ),
    )

    print("\n=== v6 Multi-Swarm Weights ===")
    for k, w in sorted(out["weights"].items(), key=lambda x: -x[1]):
        print(f"  {k:<8} {w:.4f}")
    print("\n=== v6 Contested Segments ===")
    for sn, d in em["contested"].items():
        print(
            f"  {sn:<14} (n={d['n']:3d}): CV10={d['cv10_acc']:.4f} (ll {d['cv10_ll']:.4f}) "
            f"| SGKF10={d['sgkf_acc']:.4f} (ll {d['sgkf_ll']:.4f})"
        )
    print(
        f"\nWinner: {out['win_name']} | CV10x5={em['cv10_acc']:.5f} (ll {em['cv10_ll']:.5f}) "
        f"| SGKF10={em['sgkf10_acc']:.5f} (ll {em['sgkf10_ll']:.5f}) "
        f"| pos_test={em['pred_pos_test']}/418 | gate={em['gate_ok']}"
    )

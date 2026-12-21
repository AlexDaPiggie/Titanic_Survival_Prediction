"""Modal cloud runner v4: Dual-Stream Optuna tuning, 3-CV evaluation (10x5, 3x15, SGKF10),
and Gated Two-Regime Multi-Swarm Consensus Ensembling.

Usage:
    modal run scripts/modal_train_swarm.py
"""

import json
import sys
import time
from pathlib import Path

import modal

APP_NAME = "titanic-swarm-ensemble"
app = modal.App(APP_NAME)

ROOT = Path(__file__).resolve().parents[1]

# Keep exact pip_install list so Modal hits 100% cached image in 0 seconds!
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


def _tune_space(name, trial):
    """Regularized search spaces (min_samples_leaf >= 7 to prevent 2-4 row leaf overfit)."""
    if name in ("logreg_full", "demo_logreg", "demo_spline_lr", "spline_lr_full"):
        return {"C": trial.suggest_float("C", 0.02, 2.0, log=True)}
    if name in ("svc_full", "demo_svc"):
        return {
            "C": trial.suggest_float("C", 0.1, 8.0, log=True),
            "gamma": trial.suggest_float("gamma", 1e-3, 0.25, log=True),
        }
    if name in ("rf_bin", "demo_rf_bin", "et_bin", "demo_et_bin"):
        return {
            "n_estimators": 200,
            "max_depth": trial.suggest_int("max_depth", 4, 8),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 7, 14),
            "max_features": trial.suggest_float("max_features", 0.25, 0.70),
            "n_jobs": 4,
        }
    if name in ("hgb_full", "demo_hgb"):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.10, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "max_iter": trial.suggest_int("max_iter", 80, 280),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 12, 35),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.5, 15.0, log=True),
        }
    if name in ("lgbm_full", "demo_lgbm"):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.09, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 80, 340),
            "num_leaves": trial.suggest_int("num_leaves", 4, 14),
            "min_child_samples": trial.suggest_int("min_child_samples", 14, 40),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.85),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
        }
    if name in ("xgb_mono", "demo_xgb_mono"):
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.015, 0.09, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 80, 340),
            "max_depth": trial.suggest_int("max_depth", 2, 4),
            "min_child_weight": trial.suggest_float("min_child_weight", 2.0, 12.0, log=True),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 0.85),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.5, 15.0, log=True),
        }
    if name in ("catboost_full", "demo_catboost"):
        return {
            "iterations": trial.suggest_int("iterations", 150, 450),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.10, log=True),
            "depth": trial.suggest_int("depth", 3, 5),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 2.0, 20.0, log=True),
            "thread_count": 4,
        }
    return None


@app.function(image=image, cpu=8, memory=16384, timeout=3600)
def run_cloud_pipeline_v4():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import optuna
    import pandas as pd
    from sklearn.base import clone
    from sklearn.metrics import log_loss
    from sklearn.model_selection import StratifiedGroupKFold

    from titanic.config import SEED
    from titanic.evaluate import (
        CVPlan,
        DEFAULT_PLAN,
        EPS,
        SPLIT3_PLAN,
        run_cv,
        run_group_cv,
        summarize,
    )
    from titanic.features import build_frames
    from titanic.models import build_model
    from titanic.swarm import (
        apply_wcg_safety_rail,
        fit_gated_swarm,
        fit_multi_swarm_weights,
        nested_gated_swarm_cv,
        nested_swarm_cv,
        pool_predictions,
        predict_gated_swarm,
        prune_diverse_models,
    )

    warnings.filterwarnings("ignore")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    tr = pd.read_csv("/root/data/raw/train.csv")
    te = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(tr, te)
    y_arr = y.to_numpy(dtype=int)
    groups = X["group_id"].to_numpy()

    # 1. Optuna tuning:
    # - Stream A tuned strictly on StratifiedGroupKFold(10) (unseen-group objective).
    # - Stream B tuned strictly on isolated SPLIT3 tuning plan (3x3@2027).
    sgkf_splits = list(StratifiedGroupKFold(n_splits=10).split(X, y_arr, groups))
    split3_tune_plan = CVPlan(n_splits=3, n_repeats=3, seed=SEED + 1)
    split3_tune_splits = [(tr_i, va_i) for _, tr_i, va_i in split3_tune_plan.splits(X, y_arr)]

    stream_a_tune = [
        "demo_logreg",
        "demo_svc",
        "demo_rf_bin",
        "demo_et_bin",
        "demo_hgb",
        "demo_lgbm",
        "demo_xgb_mono",
        "demo_catboost",
    ]
    stream_b_tune = [
        "logreg_full",
        "spline_lr_full",
        "svc_full",
        "rf_bin",
        "et_bin",
        "hgb_full",
        "lgbm_full",
        "xgb_mono",
        "catboost_full",
    ]

    tuned_params = {}
    for name in stream_a_tune + stream_b_tune:
        t0 = time.perf_counter()
        splits = sgkf_splits if name.startswith("demo_") else split3_tune_splits

        def objective(trial, mname=name, sp=splits):
            params = _tune_space(mname, trial)
            model = build_model(mname, params=params)
            scores = []
            for step, (tr_i, va_i) in enumerate(sp):
                m = clone(model).fit(X.iloc[tr_i], y_arr[tr_i])
                p = np.clip(m.predict_proba(X.iloc[va_i])[:, 1], EPS, 1.0 - EPS)
                ll = log_loss(y_arr[va_i], p, labels=[0, 1])
                brier = float(np.mean((p - y_arr[va_i]) ** 2))
                scores.append(0.7 * ll + 0.3 * brier)
                trial.report(float(np.mean(scores)), step)
                if trial.should_prune():
                    raise optuna.TrialPruned()
            return float(np.mean(scores))

        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=SEED),
            pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=4),
        )
        study.optimize(objective, n_trials=12)
        best = dict(study.best_params)
        if name in ("rf_bin", "demo_rf_bin", "et_bin", "demo_et_bin"):
            best["n_estimators"] = 300
            best["n_jobs"] = 4
        if name in ("catboost_full", "demo_catboost"):
            best["thread_count"] = 4
        tuned_params[name] = best
        print(f"[tune] {name:<16} best_obj={study.best_value:.5f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    # 2. Full evaluation on DEFAULT_PLAN (10x5), SPLIT3_PLAN (3x15), SGKF10, and 10-seed test inference
    stream_a_names = [
        "demo_logreg",
        "demo_spline_lr",
        "demo_lda",
        "demo_svc",
        "demo_rf_bin",
        "demo_et_bin",
        "demo_hgb",
        "demo_lgbm",
        "demo_xgb_mono",
        "demo_catboost",
    ]
    stream_b_names = [
        "eb_hybrid",
        "logreg_full",
        "spline_lr_full",
        "lda_full",
        "svc_full",
        "rf_bin",
        "et_bin",
        "hgb_full",
        "lgbm_full",
        "xgb_mono",
        "catboost_full",
        "mlp_full",
    ]
    all_names = ["wcg_kin_rule"] + stream_a_names + stream_b_names

    oof_10 = {}
    oof_3 = {}
    oof_sgkf = {}
    test_probs = {}
    model_metrics = {}
    test_seeds = [SEED + 13 * k for k in range(10)]

    for name in all_names:
        params = tuned_params.get(name, None)
        est = build_model(name, params=params, seed=SEED)
        res10 = run_cv(est, X, y_arr, plan=DEFAULT_PLAN, name=name)
        m10 = summarize(res10, y_arr, groups)
        res3 = run_cv(est, X, y_arr, plan=SPLIT3_PLAN, name=f"{name}_3f")
        m3 = summarize(res3, y_arr, groups)
        g_acc, g_ll, g_oof = run_group_cv(est, X, y_arr)

        seed_preds = []
        n_bag = 1 if name in ("wcg_kin_rule", "demo_lda", "demo_logreg", "demo_spline_lr") else len(test_seeds)
        for s in test_seeds[:n_bag]:
            m_full = build_model(name, params=params, seed=s).fit(X, y_arr)
            seed_preds.append(m_full.predict_proba(X_test)[:, 1])
        p_test = np.mean(seed_preds, axis=0)

        oof_10[name] = res10.oof
        oof_3[name] = res3.oof
        oof_sgkf[name] = g_oof
        test_probs[name] = p_test
        model_metrics[name] = {
            **m10,
            "acc_3x15": m3["acc"],
            "ll_3x15": m3["logloss"],
            "brier_3x15": m3["brier"],
            "group_acc": g_acc,
            "group_logloss": g_ll,
            "pred_pos_test": int((p_test >= 0.5).sum()),
        }
        print(
            f"[cv] {name:<16} 10x5={m10['acc']:.5f} 3x15={m3['acc']:.5f} "
            f"sgkf={g_acc:.5f} ll10={m10['logloss']:.5f} pos={int((p_test >= 0.5).sum())}",
            flush=True,
        )

    # 3. Prune outlier-logloss models cleanly within each stream (preserving all strong frameworks!)
    stack_a_sgkf = np.stack([oof_sgkf[n] for n in stream_a_names], axis=0)
    idx_a = prune_diverse_models(stream_a_names, stack_a_sgkf, y_arr, max_corr=0.994, max_models=10, max_ll_gap=0.065)
    sel_a = [stream_a_names[i] for i in idx_a]

    stack_b_10 = np.stack([oof_10[n] for n in stream_b_names], axis=0)
    idx_b = prune_diverse_models(stream_b_names, stack_b_10, y_arr, max_corr=0.994, max_models=12, max_ll_gap=0.065)
    sel_b = [stream_b_names[i] for i in idx_b]

    print(f"\n[swarm] Pool A ({len(sel_a)} unseen-group experts): {sel_a}", flush=True)
    print(f"[swarm] Pool B ({len(sel_b)} known-group experts):  {sel_b}", flush=True)

    oof_a_10 = np.stack([oof_10[n] for n in sel_a], axis=0)
    oof_a_3 = np.stack([oof_3[n] for n in sel_a], axis=0)
    oof_a_sgkf = np.stack([oof_sgkf[n] for n in sel_a], axis=0)
    test_a = np.stack([test_probs[n] for n in sel_a], axis=0)

    oof_b_10 = np.stack([oof_10[n] for n in sel_b], axis=0)
    oof_b_3 = np.stack([oof_3[n] for n in sel_b], axis=0)
    test_b = np.stack([test_probs[n] for n in sel_b], axis=0)

    ensembles = {}

    # 4a. Primary Flagship: v4_gated_swarm (Pool A on has_any_grp==0, Pool B on has_any_grp==1 + full WCG/Kin/P3-boy rail)
    res10_g, _, _ = nested_gated_swarm_cv(
        oof_a_10, oof_b_10, oof_a_sgkf, X, y_arr, plan=DEFAULT_PLAN,
        mode="logit", max_weight=0.30, wcg_rail=True, include_kin_rail=True, p3_boy_prior_cap=True,
        name="v4_gated_swarm", seed=SEED,
    )
    m10_g = summarize(res10_g, y_arr, groups)
    res3_g, _, _ = nested_gated_swarm_cv(
        oof_a_3, oof_b_3, oof_a_sgkf, X, y_arr, plan=SPLIT3_PLAN,
        mode="logit", max_weight=0.30, wcg_rail=True, include_kin_rail=True, p3_boy_prior_cap=True,
        name="v4_gated_swarm_3f", seed=SEED,
    )
    m3_g = summarize(res3_g, y_arr, groups)

    gf_full = fit_gated_swarm(oof_a_sgkf, oof_b_10, X, y_arr, mode="logit", max_weight=0.30, fast=False, seed=SEED)
    p_test_g = predict_gated_swarm(
        test_a, test_b, gf_full, X_test, X, y_arr,
        wcg_rail=True, include_kin_rail=True, p3_boy_prior_cap=True,
    )
    pred_test_g = (p_test_g >= 0.5).astype(int)
    ensembles["v4_gated_swarm"] = {
        "metrics": {**m10_g, "acc_3x15": m3_g["acc"], "ll_3x15": m3_g["logloss"], "brier_3x15": m3_g["brier"], "pred_pos_test": int(pred_test_g.sum())},
        "weights_a": dict(zip(sel_a, gf_full["pool_a"]["weights"].tolist())),
        "weights_b": dict(zip(sel_b, gf_full["pool_b"]["weights"].tolist())),
        "thr_a": gf_full["pool_a"]["threshold"],
        "thr_b": gf_full["pool_b"]["threshold"],
        "oof_10": res10_g.oof,
        "oof_3": res3_g.oof,
        "test_proba": p_test_g,
        "test_pred": pred_test_g,
    }
    print(
        f"[ens] v4_gated_swarm      10x5={m10_g['acc']:.5f} 3x15={m3_g['acc']:.5f} "
        f"ll10={m10_g['logloss']:.5f} ll3={m3_g['logloss']:.5f} pos={int(pred_test_g.sum())}",
        flush=True,
    )

    # 4b. Secondary Backup: v4_calibrated_swarm (Unified Pool B Multi-Swarm Consensus + full WCG/Kin/P3-boy rail)
    res10_c, _, _ = nested_swarm_cv(
        oof_b_10, X, y_arr, plan=DEFAULT_PLAN, mode="logit", max_weight=0.30,
        wcg_rail=True, include_kin_rail=True, p3_boy_prior_cap=True,
        name="v4_calibrated_swarm", seed=SEED,
    )
    m10_c = summarize(res10_c, y_arr, groups)
    res3_c, _, _ = nested_swarm_cv(
        oof_b_3, X, y_arr, plan=SPLIT3_PLAN, mode="logit", max_weight=0.30,
        wcg_rail=True, include_kin_rail=True, p3_boy_prior_cap=True,
        name="v4_calibrated_swarm_3f", seed=SEED,
    )
    m3_c = summarize(res3_c, y_arr, groups)

    cf_full = fit_multi_swarm_weights(
        oof_b_10, y_arr, groups, mode="logit", max_weight=0.30, thr_bounds=(0.48, 0.52),
        rate_penalty_weight=0.0, fast=False, seed=SEED,
    )
    p_test_c = pool_predictions(test_b, cf_full["weights"], mode="logit")
    p_test_c = apply_wcg_safety_rail(p_test_c, X_test, X, y_arr, include_kin_rail=True, p3_boy_prior_cap=True)
    pred_test_c = (p_test_c >= cf_full["threshold"]).astype(int)
    ensembles["v4_calibrated_swarm"] = {
        "metrics": {**m10_c, "acc_3x15": m3_c["acc"], "ll_3x15": m3_c["logloss"], "brier_3x15": m3_c["brier"], "pred_pos_test": int(pred_test_c.sum())},
        "weights_b": dict(zip(sel_b, cf_full["weights"].tolist())),
        "threshold": cf_full["threshold"],
        "oof_10": res10_c.oof,
        "oof_3": res3_c.oof,
        "test_proba": p_test_c,
        "test_pred": pred_test_c,
    }
    print(
        f"[ens] v4_calibrated_swarm 10x5={m10_c['acc']:.5f} 3x15={m3_c['acc']:.5f} "
        f"ll10={m10_c['logloss']:.5f} ll3={m3_c['logloss']:.5f} pos={int(pred_test_c.sum())}",
        flush=True,
    )

    return {
        "tuned_params": tuned_params,
        "all_names": all_names,
        "sel_a": sel_a,
        "sel_b": sel_b,
        "model_metrics": model_metrics,
        "oof_10": {k: v.tolist() for k, v in oof_10.items()},
        "oof_3": {k: v.tolist() for k, v in oof_3.items()},
        "oof_sgkf": {k: v.tolist() for k, v in oof_sgkf.items()},
        "test_probs": {k: v.tolist() for k, v in test_probs.items()},
        "ensembles": {
            k: {
                "metrics": v["metrics"],
                "weights_a": v.get("weights_a", {}),
                "weights_b": v.get("weights_b", {}),
                "threshold": v.get("threshold", 0.5),
                "thr_a": v.get("thr_a", 0.5),
                "thr_b": v.get("thr_b", 0.5),
                "oof_10": v["oof_10"].tolist(),
                "oof_3": v["oof_3"].tolist(),
                "test_proba": v["test_proba"].tolist(),
                "test_pred": v["test_pred"].tolist(),
            }
            for k, v in ensembles.items()
        },
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pandas as pd

    from titanic.config import PARAMS_DIR, REPORTS
    from titanic.evaluate import CVResult, DEFAULT_PLAN
    from titanic.runs import log_experiment, save_run

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v4.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v4 cloud run finished in {elapsed:.1f}s")

    PARAMS_DIR.mkdir(parents=True, exist_ok=True)
    for name, params in out["tuned_params"].items():
        clean_p = {k: v for k, v in params.items() if k not in ("n_jobs", "thread_count")}
        (PARAMS_DIR / f"{name}.json").write_text(json.dumps(clean_p, indent=2))

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "sel_a": out["sel_a"],
        "sel_b": out["sel_b"],
        "model_metrics": out["model_metrics"],
        "ensembles": {
            k: {
                "metrics": v["metrics"],
                "weights_a": v["weights_a"],
                "weights_b": v["weights_b"],
                "threshold": v["threshold"],
                "thr_a": v["thr_a"],
                "thr_b": v["thr_b"],
            }
            for k, v in out["ensembles"].items()
        },
    }
    (REPORTS / "modal_v4_summary.json").write_text(json.dumps(summary, indent=2))

    npz_dict = {}
    for k, v in out["oof_10"].items():
        npz_dict[f"oof10__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["oof_3"].items():
        npz_dict[f"oof3__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["oof_sgkf"].items():
        npz_dict[f"sgkf__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["test_probs"].items():
        npz_dict[f"test__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["ensembles"].items():
        npz_dict[f"ens_oof10__{k}"] = np.asarray(v["oof_10"], dtype=np.float64)
        npz_dict[f"ens_oof3__{k}"] = np.asarray(v["oof_3"], dtype=np.float64)
        npz_dict[f"ens_test__{k}"] = np.asarray(v["test_proba"], dtype=np.float64)
        npz_dict[f"ens_pred__{k}"] = np.asarray(v["test_pred"], dtype=np.int64)
    np.savez_compressed(REPORTS / "modal_v4_bundle.npz", **npz_dict)

    for name in out["all_names"]:
        m = out["model_metrics"][name]
        oof = np.asarray(out["oof_10"][name], dtype=np.float64)
        res = CVResult(name=f"v4_{name}", plan=DEFAULT_PLAN, oof=oof, seconds=m["seconds"], metrics=m)
        save_run(res, params=out["tuned_params"].get(name, {}), note="modal v4 dual-stream")
        log_experiment(
            exp_id=f"v4_{name}",
            change=f"v4 {name} (SGKF/3x15 tuned, p_drop=0.50)",
            cv=m["acc"],
            cv_group_blind=m["group_acc"],
            cv_logloss=m["logloss"],
            pred_pos_test=m["pred_pos_test"],
            runtime=m["seconds"],
            kept=(name in out["sel_a"] or name in out["sel_b"]),
            notes=f"cv3x15={m['acc_3x15']:.5f} ll3={m['ll_3x15']:.5f}",
        )

    for ename, ev in out["ensembles"].items():
        m = ev["metrics"]
        oof = np.asarray(ev["oof_10"], dtype=np.float64)
        res = CVResult(name=ename, plan=DEFAULT_PLAN, oof=oof, seconds=m["seconds"], metrics=m)
        save_run(res, params={"weights_a": ev["weights_a"], "weights_b": ev["weights_b"]}, note="modal v4 swarm")
        log_experiment(
            exp_id=f"ens_{ename}",
            change=f"v4 ensemble {ename}",
            cv=m["acc"],
            cv_logloss=m["logloss"],
            pred_pos_test=m["pred_pos_test"],
            runtime=m["seconds"],
            kept=True,
            notes=f"cv3x15={m['acc_3x15']:.5f} ll3={m['ll_3x15']:.5f} brier={m['brier']:.5f}",
        )

    print("\n=== v4 Ensemble Summary ===")
    rows = []
    for ename, ev in out["ensembles"].items():
        m = ev["metrics"]
        rows.append({
            "ensemble": ename,
            "cv10x5": m["acc"],
            "cv3x15": m["acc_3x15"],
            "ll10": m["logloss"],
            "ll3": m["ll_3x15"],
            "brier": m["brier"],
            "pos_test": m["pred_pos_test"],
        })
    print(pd.DataFrame(rows).to_string(index=False, float_format="%.5f"))

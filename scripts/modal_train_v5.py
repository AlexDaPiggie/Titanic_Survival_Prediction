"""Modal cloud runner v5: Zero-shift Transductive 3x15 Local CV across 16 diverse
Random-Subspace + Coarse-Bin LOO models and 5-Algorithm Multi-Swarm Consensus.

Usage:
    modal run scripts/modal_train_v5.py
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
def run_cloud_pipeline_v5():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import pandas as pd

    from titanic.config import SEED
    from titanic.evaluate import CVResult, SPLIT3_PLAN, compare, summarize
    from titanic.features import build_frames
    from titanic.swarm import fit_multi_swarm_weights, pool_predictions
    from titanic.transductive import (
        apply_transductive_rail,
        build_dual_transductive_views,
        build_v5_zoo,
    )

    warnings.filterwarnings("ignore")

    tr = pd.read_csv("/root/data/raw/train.csv")
    te = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(tr, te)
    y_arr = y.to_numpy(dtype=int)
    groups = X["group_id"].to_numpy()

    def _run_variant(include_p1_grp=False, label="v5_11col"):
        t0 = time.perf_counter()
        zoo_template = build_v5_zoo(seed=SEED, n_jobs=2)
        m_names = [name for name, _, _ in zoo_template]
        oofs = {name: np.zeros((SPLIT3_PLAN.n_repeats, len(y_arr)), dtype=float) for name in m_names}
        wcg_kin_oof = np.zeros((SPLIT3_PLAN.n_repeats, len(y_arr)), dtype=float)
        rd_mat = np.zeros((SPLIT3_PLAN.n_repeats, len(y_arr)), dtype=bool)
        rl_mat = np.zeros((SPLIT3_PLAN.n_repeats, len(y_arr)), dtype=bool)

        for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y_arr):
            M_tr, M_va, Ms_tr, Ms_va, L_tr, L_va, Ls_tr, Ls_va, wk_va, rd, rl = (
                build_dual_transductive_views(
                    X.iloc[tr_i], y_arr[tr_i], X.iloc[va_i], include_p1_grp=include_p1_grp
                )
            )
            views = {
                "p2_raw": (M_tr, M_va),
                "p2_scaled": (Ms_tr, Ms_va),
                "p3_raw": (L_tr, L_va),
                "p3_scaled": (Ls_tr, Ls_va),
            }
            yt = y_arr[tr_i]
            wcg_kin_oof[rep, va_i] = wk_va
            rd_mat[rep, va_i] = rd
            rl_mat[rep, va_i] = rl

            for name, vkey, est in build_v5_zoo(seed=SEED + rep, n_jobs=2):
                Xtr_v, Xva_v = views[vkey]
                est.fit(Xtr_v, yt)
                oofs[name][rep, va_i] = est.predict_proba(Xva_v)[:, 1]

        # Summarize all 16 models + wcg_kin on SPLIT3_PLAN (3x15)
        model_metrics = {}
        r_kin = CVResult("wcg_kin", SPLIT3_PLAN, wcg_kin_oof, 0.0)
        model_metrics["wcg_kin"] = summarize(r_kin, y_arr, groups)
        for name in m_names:
            r_m = CVResult(name, SPLIT3_PLAN, oofs[name], 0.0)
            model_metrics[name] = summarize(r_m, y_arr, groups)
            print(
                f"[{label}] {name:<10} 3x15={model_metrics[name]['acc']:.5f} "
                f"ll={model_metrics[name]['logloss']:.5f} brier={model_metrics[name]['brier']:.5f}",
                flush=True,
            )

        # Strict nested 3-fold out-of-fold 5-algorithm Multi-Swarm Consensus + WCG/Kin rail
        stack = np.stack([oofs[name] for name in m_names], axis=0)
        rep0_splits = [(tr_i, va_i) for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y_arr) if rep == 0]
        ens_oof = np.zeros((SPLIT3_PLAN.n_repeats, len(y_arr)), dtype=float)

        for fi, (tr_i, va_i) in enumerate(rep0_splits):
            sw = fit_multi_swarm_weights(
                stack[:, :, tr_i],
                y_arr[tr_i],
                groups[tr_i],
                mode="prob",
                max_weight=0.20,
                thr_bounds=(0.49, 0.51),
                rate_penalty_weight=0.0,
                fast=True,
                seed=SEED + 37 * fi,
            )
            w = sw["weights"]
            for rep in range(SPLIT3_PLAN.n_repeats):
                p_va = pool_predictions(stack[:, rep, va_i], w, mode="prob")
                ens_oof[rep, va_i] = apply_transductive_rail(p_va, rd_mat[rep, va_i], rl_mat[rep, va_i])

        res_ens = CVResult(f"{label}_swarm", SPLIT3_PLAN, ens_oof, time.perf_counter() - t0)
        m_ens = summarize(res_ens, y_arr, groups)
        cmp_kin = compare(res_ens, r_kin, y_arr, groups)
        cmp_rf = compare(res_ens, CVResult("sub_rf", SPLIT3_PLAN, oofs["sub_rf"], 0.0), y_arr, groups)
        print(
            f"\n[{label}] SWARM 3x15={m_ens['acc']:.5f} ll={m_ens['logloss']:.5f} brier={m_ens['brier']:.5f} "
            f"| vs_kin={cmp_kin['acc_diff']:+.5f} (P={cmp_kin['p_a_better']:.2f}) "
            f"| vs_rf={cmp_rf['acc_diff']:+.5f} (P={cmp_rf['p_a_better']:.2f})",
            flush=True,
        )

        return {
            "include_p1_grp": include_p1_grp,
            "m_names": m_names,
            "model_metrics": model_metrics,
            "oofs": oofs,
            "wcg_kin_oof": wcg_kin_oof,
            "ens_oof": ens_oof,
            "ens_metrics": m_ens,
            "cmp_kin": cmp_kin,
            "cmp_rf": cmp_rf,
            "stack": stack,
        }

    # Ablate 11-col vs 12-col (+p1_grp_survived) strictly on SPLIT3_PLAN local CV!
    v_11 = _run_variant(include_p1_grp=False, label="v5_11col")
    v_12 = _run_variant(include_p1_grp=True, label="v5_12col")

    # Select strictly by local SPLIT3_PLAN CV (accuracy primary, logloss tie-break)
    score_11 = (v_11["ens_metrics"]["acc"], -v_11["ens_metrics"]["logloss"])
    score_12 = (v_12["ens_metrics"]["acc"], -v_12["ens_metrics"]["logloss"])
    winner = v_12 if score_12 > score_11 else v_11
    win_tag = "v5_12col" if winner is v_12 else "v5_11col"
    print(f"\n[select] Local SPLIT3_PLAN winner: {win_tag} (3x15 acc={winner['ens_metrics']['acc']:.5f}, ll={winner['ens_metrics']['logloss']:.5f})", flush=True)

    # Full-OOF 5-algorithm Multi-Swarm Consensus fit + 10-seed full-train (891 -> 418) test bagging
    full_sw = fit_multi_swarm_weights(
        winner["stack"],
        y_arr,
        groups,
        mode="prob",
        max_weight=0.20,
        thr_bounds=(0.49, 0.51),
        rate_penalty_weight=0.0,
        fast=False,
        seed=SEED,
    )
    w_fin = full_sw["weights"]
    thr_fin = full_sw["threshold"]

    M_tr, M_te, Ms_tr, Ms_te, L_tr, L_te, Ls_tr, Ls_te, wk_te, rd_te, rl_te = (
        build_dual_transductive_views(
            X, y_arr, X_test, include_p1_grp=winner["include_p1_grp"]
        )
    )
    views_full = {
        "p2_raw": (M_tr, M_te),
        "p2_scaled": (Ms_tr, Ms_te),
        "p3_raw": (L_tr, L_te),
        "p3_scaled": (Ls_tr, Ls_te),
    }

    m_names = winner["m_names"]
    test_probs = {}
    test_seeds = [SEED + 13 * k for k in range(10)]
    for name in m_names:
        seed_preds = []
        n_bag = 1 if name in ("loo_lr", "loo_lda") else len(test_seeds)
        for s in test_seeds[:n_bag]:
            zoo_s = dict((n, (vk, est)) for n, vk, est in build_v5_zoo(seed=s, n_jobs=2))
            vkey, est = zoo_s[name]
            Xtr_v, Xte_v = views_full[vkey]
            est.fit(Xtr_v, y_arr)
            seed_preds.append(est.predict_proba(Xte_v)[:, 1])
        test_probs[name] = np.mean(seed_preds, axis=0)

    test_stack = np.stack([test_probs[name] for name in m_names], axis=0)
    p_test_raw = pool_predictions(test_stack, w_fin, mode="prob")
    p_test = apply_transductive_rail(p_test_raw, rd_te, rl_te)
    pred_test = (p_test >= thr_fin).astype(int)

    print(
        f"[final] v5_transductive_swarm ({win_tag}): thr={thr_fin:.4f}, pos={int(pred_test.sum())}/418 ({pred_test.mean():.4f})",
        flush=True,
    )

    return {
        "win_tag": win_tag,
        "include_p1_grp": winner["include_p1_grp"],
        "m_names": m_names,
        "model_metrics": winner["model_metrics"],
        "ablation": {
            "v5_11col": v_11["ens_metrics"],
            "v5_12col": v_12["ens_metrics"],
        },
        "ens_metrics": {**winner["ens_metrics"], "pred_pos_test": int(pred_test.sum())},
        "cmp_kin": winner["cmp_kin"],
        "cmp_rf": winner["cmp_rf"],
        "weights": dict(zip(m_names, w_fin.tolist())),
        "threshold": thr_fin,
        "per_algo": full_sw["per_algo"],
        "oofs": {k: v.tolist() for k, v in winner["oofs"].items()},
        "wcg_kin_oof": winner["wcg_kin_oof"].tolist(),
        "ens_oof": winner["ens_oof"].tolist(),
        "test_probs": {k: v.tolist() for k, v in test_probs.items()},
        "test_proba": p_test.tolist(),
        "test_pred": pred_test.tolist(),
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    import pandas as pd

    from titanic.config import REPORTS
    from titanic.evaluate import CVResult, SPLIT3_PLAN
    from titanic.runs import log_experiment, save_run

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v5.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v5 cloud run finished in {elapsed:.1f}s (winner: {out['win_tag']})")

    REPORTS.mkdir(parents=True, exist_ok=True)
    summary = {
        "win_tag": out["win_tag"],
        "include_p1_grp": out["include_p1_grp"],
        "ablation": out["ablation"],
        "model_metrics": out["model_metrics"],
        "ens_metrics": out["ens_metrics"],
        "cmp_kin": out["cmp_kin"],
        "cmp_rf": out["cmp_rf"],
        "weights": out["weights"],
        "threshold": out["threshold"],
        "per_algo": out["per_algo"],
    }
    (REPORTS / "modal_v5_summary.json").write_text(json.dumps(summary, indent=2))

    npz_dict = {
        "oof3__wcg_kin": np.asarray(out["wcg_kin_oof"], dtype=np.float64),
        "ens_oof3__v5_transductive_swarm": np.asarray(out["ens_oof"], dtype=np.float64),
        "ens_test__v5_transductive_swarm": np.asarray(out["test_proba"], dtype=np.float64),
        "ens_pred__v5_transductive_swarm": np.asarray(out["test_pred"], dtype=np.int64),
    }
    for k, v in out["oofs"].items():
        npz_dict[f"oof3__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["test_probs"].items():
        npz_dict[f"test__{k}"] = np.asarray(v, dtype=np.float64)
    np.savez_compressed(REPORTS / "modal_v5_bundle.npz", **npz_dict)

    # Log to reports/runs.csv and experiments.csv
    res_ens = CVResult(
        "v5_transductive_swarm",
        SPLIT3_PLAN,
        np.asarray(out["ens_oof"], dtype=np.float64),
        elapsed,
        out["ens_metrics"],
    )
    save_run(
        res_ens,
        params={"weights": out["weights"], "threshold": out["threshold"], "variant": out["win_tag"]},
        note=f"v5 dual-view 16-model transductive 3x15 swarm ({out['win_tag']})",
    )
    log_experiment(
        exp_id="ens_v5_transductive_swarm",
        change=f"v5 16-model dual-view random-subspace + coarse-LOO multi-swarm ({out['win_tag']})",
        cv=out["ens_metrics"]["acc"],
        cv_logloss=out["ens_metrics"]["logloss"],
        pred_pos_test=out["ens_metrics"]["pred_pos_test"],
        runtime=elapsed,
        kept=True,
        notes=(
            f"SPLIT3_PLAN 3x15 brier={out['ens_metrics']['brier']:.5f} "
            f"vs_kin={out['cmp_kin']['acc_diff']:+.5f}(P={out['cmp_kin']['p_a_better']:.2f}) "
            f"vs_rf={out['cmp_rf']['acc_diff']:+.5f}(P={out['cmp_rf']['p_a_better']:.2f})"
        ),
    )

    print("\n=== v5 Multi-Swarm Weights ===")
    for k, w in sorted(out["weights"].items(), key=lambda x: -x[1]):
        print(f"  {k:<10} {w:.4f}")
    print(
        f"\nWinner: {out['win_tag']} | 3x15 CV acc={out['ens_metrics']['acc']:.5f} "
        f"| ll={out['ens_metrics']['logloss']:.5f} | brier={out['ens_metrics']['brier']:.5f} "
        f"| pos_test={out['ens_metrics']['pred_pos_test']}/418"
    )

"""Modal GPU runner v11: TabPFN + RealMLP + TabM + v7_forest6 Multi-Swarm on View T0/T1.

Trains orthogonal foundation and deep tabular architectures (RealMLP_TD_Classifier,
TabM_D_Classifier, and TabPFNClassifier if weights are accessible without HF auth)
on a Modal T4 GPU over exact View T0 and View T1 across SPLIT3_PLAN (3x15), then
combines qualifying deep/foundation models (3x15 >= 0.825) with v7_forest6 via
strict 5-fold group-nested 5-algorithm Multi-Swarm (PSO, GWO, WOA, ACOR, DE).

Usage:
    modal run scripts/modal_train_v11.py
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


@app.function(image=image, gpu="T4", cpu=4, memory=16384, timeout=1800)
def run_cloud_pipeline_v11():
    sys.path.insert(0, "/root/src")

    import warnings
    import numpy as np
    import pandas as pd
    import torch
    from sklearn.metrics import accuracy_score

    # PyTorch 2.16+ compatibility shim for libraries expecting torch.jit.script
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda obj, *args, **kwargs: obj

    from titanic.config import SEED
    from titanic.evaluate import CVResult, SPLIT3_PLAN, summarize
    from titanic.features import build_frames
    from titanic.v7_mega import _build_view_t

    warnings.filterwarnings("ignore")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[v11] running on device={device}")

    train_raw = pd.read_csv("/root/data/raw/train.csv")
    test_raw = pd.read_csv("/root/data/raw/test.csv")
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = np.ascontiguousarray(y.to_numpy(int), dtype=np.int64)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)
    n_train = len(X)
    n_test = len(X_test)
    n_reps = SPLIT3_PLAN.n_repeats

    use_pytabkit = False
    RealMLP_TD_Classifier = None
    TabM_D_Classifier = None
    try:
        from pytabkit import RealMLP_TD_Classifier as _RealMLP
        from pytabkit import TabM_D_Classifier as _TabM

        T1_sm_tr, T1_sm_va = _build_view_t(train_raw.iloc[:80], y_np[:80], train_raw.iloc[80:100], clip_mr=True)
        sm_tr32 = np.ascontiguousarray(T1_sm_tr, dtype=np.float32)
        sm_va32 = np.ascontiguousarray(T1_sm_va, dtype=np.float32)
        _m1 = _RealMLP(device=device, random_state=SEED, n_cv=1, verbosity=0)
        _m1.fit(sm_tr32, y_np[:80])
        _m2 = _TabM(device=device, random_state=SEED, n_cv=1, verbosity=0)
        _m2.fit(sm_tr32, y_np[:80])
        _ = _m1.predict_proba(sm_va32)
        _ = _m2.predict_proba(sm_va32)
        RealMLP_TD_Classifier = _RealMLP
        TabM_D_Classifier = _TabM
        use_pytabkit = True
        print("[v11] pytabkit (RealMLP + TabM) smoke test passed!")
    except Exception as exc:
        print(f"[v11] pytabkit skipped cleanly: {exc}")

    use_tabpfn = False
    TabPFNClassifier = None
    try:
        from tabpfn import TabPFNClassifier as _TabPFN

        T1_sm_tr, T1_sm_va = _build_view_t(train_raw.iloc[:80], y_np[:80], train_raw.iloc[80:100], clip_mr=True)
        clf_sm = _TabPFN(device=device)
        clf_sm.fit(np.ascontiguousarray(T1_sm_tr, dtype=np.float32), y_np[:80])
        p_sm = clf_sm.predict_proba(np.ascontiguousarray(T1_sm_va, dtype=np.float32))[:, 1]
        if p_sm.shape == (20,) and np.isfinite(p_sm).all():
            TabPFNClassifier = _TabPFN
            use_tabpfn = True
            print("[v11] TabPFN smoke test passed!")
    except Exception as exc:
        print(f"[v11] TabPFN skipped cleanly: {exc}")

    if not use_pytabkit and not use_tabpfn:
        raise RuntimeError("Both pytabkit and TabPFN unavailable on Modal T4")

    def _make_zoo(seed):
        specs = []
        if use_pytabkit:
            specs.extend([
                ("t1_realmlp", "t1", lambda s: RealMLP_TD_Classifier(device=device, random_state=s, n_cv=1, verbosity=0)),
                ("t0_realmlp", "t0", lambda s: RealMLP_TD_Classifier(device=device, random_state=s + 1, n_cv=1, verbosity=0)),
                ("t1_tabm", "t1", lambda s: TabM_D_Classifier(device=device, random_state=s, n_cv=1, verbosity=0)),
                ("t0_tabm", "t0", lambda s: TabM_D_Classifier(device=device, random_state=s + 1, n_cv=1, verbosity=0)),
            ])
        if use_tabpfn:
            specs.extend([
                ("t1_tabpfn", "t1", lambda s: TabPFNClassifier(device=device)),
                ("t0_tabpfn", "t0", lambda s: TabPFNClassifier(device=device)),
            ])
        return [(name, vk, fn(seed)) for name, vk, fn in specs]

    base_zoo = _make_zoo(SEED)
    names = [z[0] for z in base_zoo]
    n_models = len(names)

    t_cv = time.perf_counter()
    P_oof = np.zeros((n_models, n_reps, n_train), dtype=np.float64)
    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        T0_tr, T0_va = _build_view_t(train_raw.iloc[tr_i], y_np[tr_i], train_raw.iloc[va_i], clip_mr=False)
        T1_tr, T1_va = _build_view_t(train_raw.iloc[tr_i], y_np[tr_i], train_raw.iloc[va_i], clip_mr=True)
        vmap = {
            "t0": (np.ascontiguousarray(T0_tr, dtype=np.float32), np.ascontiguousarray(T0_va, dtype=np.float32)),
            "t1": (np.ascontiguousarray(T1_tr, dtype=np.float32), np.ascontiguousarray(T1_va, dtype=np.float32)),
        }
        y_tr = y_np[tr_i]
        rep_zoo = _make_zoo(SEED + 31 * rep)
        for mi, (mname, vk, est) in enumerate(rep_zoo):
            Xtr_v, Xva_v = vmap[vk]
            est.fit(Xtr_v, y_tr)
            P_oof[mi, rep, va_i] = est.predict_proba(Xva_v)[:, 1]

    print(f"[v11] SPLIT3_PLAN (3x15) done in {time.perf_counter() - t_cv:.1f}s")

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
            f"[v11] {name:<11} 3x15={sm['acc']:.5f} mean={model_metrics[name]['mean_oof_acc']:.5f} "
            f"ll={sm['logloss']:.5f} br={sm['brier']:.5f}"
        )

    # 5-seed full-train -> test bagging (1 pass for deterministic TabPFN)
    t_te = time.perf_counter()
    T0_tr_f, T0_te_f = _build_view_t(train_raw, y_np, test_raw, clip_mr=False)
    T1_tr_f, T1_te_f = _build_view_t(train_raw, y_np, test_raw, clip_mr=True)
    vmap_f = {
        "t0": (np.ascontiguousarray(T0_tr_f, dtype=np.float32), np.ascontiguousarray(T0_te_f, dtype=np.float32)),
        "t1": (np.ascontiguousarray(T1_tr_f, dtype=np.float32), np.ascontiguousarray(T1_te_f, dtype=np.float32)),
    }
    P_test = np.zeros((n_models, n_test), dtype=np.float64)
    n_bags = 5
    for bag in range(n_bags):
        b_zoo = _make_zoo(SEED + 100 * bag)
        for mi, (mname, vk, est) in enumerate(b_zoo):
            if "tabpfn" in mname and bag > 0:
                continue
            Xtr_v, Xte_v = vmap_f[vk]
            est.fit(Xtr_v, y_np)
            probs = est.predict_proba(Xte_v)[:, 1]
            if "tabpfn" in mname:
                P_test[mi] = probs
            else:
                P_test[mi] += probs / n_bags

    print(f"[v11] test bagging done in {time.perf_counter() - t_te:.1f}s")

    return {
        "use_tabpfn": use_tabpfn,
        "names": names,
        "model_metrics": model_metrics,
        "oofs3": {names[i]: P_oof[i].tolist() for i in range(n_models)},
        "test_probs": {names[i]: P_test[i].tolist() for i in range(n_models)},
    }


@app.local_entrypoint()
def main():
    sys.path.insert(0, str(ROOT / "src"))
    import numpy as np
    from sklearn.metrics import accuracy_score, brier_score_loss, log_loss

    from titanic.config import REPORTS, SEED
    from titanic.data import load_raw
    from titanic.evaluate import CVResult, EPS, SPLIT3_PLAN, compare
    from titanic.features import build_frames
    from titanic.runs import log_experiment, save_run
    from titanic.swarm import pool_predictions
    from titanic.v6_pipeline import apply_v6_rail, build_v6_views
    from titanic.v7_mega import (
        V7_FOREST6_MODELS,
        apply_v7_subgroup_gate,
        nested_v7_forest6_swarm_cv,
    )

    t0 = time.perf_counter()
    out = run_cloud_pipeline_v11.remote()
    elapsed = time.perf_counter() - t0
    print(f"\nModal v11 GPU run finished in {elapsed:.1f}s (tabpfn={out['use_tabpfn']})")

    train_raw, test_raw = load_raw()
    X, y, X_test = build_frames(train_raw, test_raw)
    y_np = np.ascontiguousarray(y.to_numpy(int), dtype=np.int64)
    groups = np.ascontiguousarray(X["group_id"].to_numpy(), dtype=np.int64)

    n_reps = SPLIT3_PLAN.n_repeats
    rd_o = np.zeros((n_reps, len(X)), dtype=bool)
    rl_o = np.zeros((n_reps, len(X)), dtype=bool)
    for rep, tr_i, va_i in SPLIT3_PLAN.splits(X, y):
        _, _, rd_v, rl_v = build_v6_views(X.iloc[tr_i], y.iloc[tr_i], X.iloc[va_i], p_drop=0.0)[8:]
        rd_o[rep, va_i] = rd_v
        rl_o[rep, va_i] = rl_v
    _, _, rd_te, rl_te = build_v6_views(X, y, X_test, p_drop=0.0)[8:]

    b7 = np.load(REPORTS / "modal_v7_bundle.npz")
    oof_v7 = np.array(b7["ens_oof3__v7_forest6_swarm"], dtype=np.float64, copy=True)
    pred_v7 = np.array(b7["ens_pred__v7_forest6_swarm"], dtype=np.int64, copy=True)
    p_v7 = np.array(b7["ens_test__v7_forest6_swarm"], dtype=np.float64, copy=True)
    res_v7 = CVResult("v7_forest6_swarm", SPLIT3_PLAN, oof_v7, 0.0)

    REPORTS.mkdir(parents=True, exist_ok=True)
    npz_dict = {}
    for k, v in out["oofs3"].items():
        npz_dict[f"oof3__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in out["test_probs"].items():
        npz_dict[f"test__{k}"] = np.asarray(v, dtype=np.float64)

    # Check raw + rail/gate performance of every v11 model
    good_v11 = []
    print("\n=== v11 Orthogonal Models (raw vs +rail+gate) ===")
    for k in out["names"]:
        o = npz_dict[f"oof3__{k}"]
        te = npz_dict[f"test__{k}"]
        acc_raw = out["model_metrics"][k]["acc"]
        ll_raw = out["model_metrics"][k]["logloss"]
        o_rg = np.array([apply_v6_rail(o[r], rd_o[r], rl_o[r]) for r in range(n_reps)])
        acc_rg = float(np.mean([accuracy_score(y_np, apply_v7_subgroup_gate(o_rg[r], X, rl_o[r], 0.58, 0.58)) for r in range(n_reps)]))
        ll_rg = float(log_loss(y_np, np.clip(o_rg.mean(0), EPS, 1.0 - EPS)))
        pr_rg = apply_v7_subgroup_gate(apply_v6_rail(te, rd_te, rl_te), X_test, rl_te, 0.58, 0.58)
        d7 = int((pr_rg != pred_v7).sum())
        print(f"  {k:<11} raw 3x15={acc_raw:.5f} ll={ll_raw:.5f} | +rg 3x15={acc_rg:.5f} ll={ll_rg:.5f} d7={d7}")
        if acc_raw >= 0.825:
            good_v11.append(k)
    if not good_v11:
        good_v11 = list(out["names"])

    # Run Multi-Swarm on (A) v11_foundation_swarm (v7_forest6 + good_v11) and (B) v11_deep_only_swarm
    cand_specs = [
        ("v11_foundation_swarm", list(V7_FOREST6_MODELS) + good_v11, 0.22),
        ("v11_deep_only_swarm", good_v11, 0.35),
    ]

    summary_cands = {}
    for cname, mnames_c, mw in cand_specs:
        P3 = np.stack(
            [np.asarray(b7[f"oof3__{k}"] if k in V7_FOREST6_MODELS else npz_dict[f"oof3__{k}"], dtype=np.float64) for k in mnames_c],
            axis=0,
        )
        PTE = np.stack(
            [np.asarray(b7[f"test__{k}"] if k in V7_FOREST6_MODELS else npz_dict[f"test__{k}"], dtype=np.float64) for k in mnames_c],
            axis=0,
        )
        mode_cands = {}
        for mode in ("prob", "logit"):
            oof_m, w_m, met_m = nested_v7_forest6_swarm_cv(
                P3, y_np, X, rd_o, rl_o, mode=mode, thr_mr=0.58, thr_p3b=0.58,
                max_weight=mw, l2_reg=0.04, fast=False, seed=SEED,
            )
            mode_cands[mode] = {"oof": oof_m, "weights": w_m, "metrics": met_m}

        win_mode = min(mode_cands.keys(), key=lambda m: mode_cands[m]["metrics"]["joint_obj"])
        win = mode_cands[win_mode]
        w_win = win["weights"]
        p_test = apply_v6_rail(pool_predictions(PTE, w_win, mode=win_mode), rd_te, rl_te)
        pred_test = apply_v7_subgroup_gate(p_test, X_test, rl_te, thr_mr=0.58, thr_p3b_non_unam=0.58)

        cmp7 = compare(CVResult(cname, SPLIT3_PLAN, win["oof"], 0.0), res_v7, y, groups)
        diffs = np.where(pred_test != pred_v7)[0]
        p12f = int(sum(1 for i in diffs if X_test.iloc[i]["Pclass"] <= 2 and X_test.iloc[i]["is_female"] == 1))
        pos_test = int(pred_test.sum())
        p1_men = int(pred_test[(X_test["Pclass"] == 1) & (X_test["wcg_member"] == 0)].sum())
        p3_fem = int(pred_test[(X_test["Pclass"] == 3) & (X_test["is_female"] == 1)].sum())
        p3_boy = int(pred_test[(X_test["Pclass"] == 3) & (X_test["title"] == "Master")].sum())

        em = dict(win["metrics"])
        em.update(
            {
                "vs_v7_acc_diff": float(cmp7["acc_diff"]),
                "vs_v7_ll_diff": float(cmp7["logloss_diff"]),
                "vs_v7_p_better": float(cmp7["p_a_better"]),
                "diff_vs_v7_test": int(len(diffs)),
                "p12_fem_flips_vs_v7": p12f,
                "pred_pos_test": pos_test,
                "p1_men_test": p1_men,
                "p3_fem_test": p3_fem,
                "p3_boy_test": p3_boy,
                "weights": {mnames_c[i]: float(w_win[i]) for i in range(len(mnames_c))},
            }
        )
        summary_cands[cname] = em

        npz_dict[f"ens_oof3__{cname}"] = np.asarray(win["oof"], dtype=np.float64)
        npz_dict[f"ens_test__{cname}"] = np.asarray(p_test, dtype=np.float64)
        npz_dict[f"ens_pred__{cname}"] = np.asarray(pred_test, dtype=np.int64)

        beats = (
            em["rep_cv3x15_acc"] > 0.84003
            and em["ll"] < 0.37323
            and em["brier"] < 0.11242
            and p12f == 0
        )
        print(
            f"\n[{cname}] ({win_mode}) beats_v7={beats} | 3x15={em['rep_cv3x15_acc']:.5f} "
            f"mean={em['mean_oof_acc']:.5f} ll={em['ll']:.5f} br={em['brier']:.5f} "
            f"| vs_v7={em['vs_v7_acc_diff']:+.5f}(P={em['vs_v7_p_better']:.2f})"
        )
        print(f"  TEST pos={pos_test}/418 | P1m={p1_men}/55 | P3f={p3_fem}/72 | P3b={p3_boy}/17 | d7={len(diffs)} p12f={p12f}")
        print("  Weights:", {k: round(v, 4) for k, v in sorted(em["weights"].items(), key=lambda x: -x[1])})

        res_save = CVResult(
            cname, SPLIT3_PLAN, np.asarray(win["oof"], dtype=np.float64), elapsed,
            {"acc": em["rep_cv3x15_acc"], "logloss": em["ll"], "brier": em["brier"]},
        )
        save_run(res_save, params={"weights": em["weights"], "mode": win_mode}, note=f"{cname} ({win_mode})")
        log_experiment(
            exp_id=f"ens_{cname}",
            change=f"{cname} View T0/T1 + WCG rail/gate ({win_mode})",
            cv=em["rep_cv3x15_acc"],
            cv_logloss=em["ll"],
            pred_pos_test=pos_test,
            runtime=elapsed,
            kept=bool(beats and cname == "v11_foundation_swarm"),
            notes=(
                f"SPLIT3 meanOOF={em['mean_oof_acc']:.5f} brier={em['brier']:.5f} "
                f"P1m={p1_men}/55 P3f={p3_fem}/72 P3b={p3_boy}/17 d7={len(diffs)} p12f={p12f}"
            ),
        )

    np.savez_compressed(REPORTS / "modal_v11_bundle.npz", **npz_dict)
    (REPORTS / "modal_v11_summary.json").write_text(
        json.dumps(
            {"use_tabpfn": out["use_tabpfn"], "good_v11": good_v11, "model_metrics": out["model_metrics"], "candidates": summary_cands},
            indent=2,
        ),
        encoding="utf-8",
    )

    pr_f = npz_dict["ens_pred__v11_foundation_swarm"]
    p_f = npz_dict["ens_test__v11_foundation_swarm"]
    diffs_f = np.where(pr_f != pred_v7)[0]
    print(f"\nTest diffs (v11_foundation_swarm vs v7_forest6_swarm): {len(diffs_f)}")
    for i in diffs_f:
        row = test_raw.iloc[i]
        xr = X_test.iloc[i]
        print(
            f"  Pid={int(row['PassengerId']):4d} Pc={int(row['Pclass'])} Sex={row['Sex']:6s} "
            f"Title={xr['title']:6s} Emb={row['Embarked']} Fare={row['Fare']} t_cnt={int(xr['ticket_size'])} "
            f"| v7={pred_v7[i]}({p_v7[i]:.3f}) -> v11={pr_f[i]}({p_f[i]:.3f}) | {row['Name'][:32]}"
        )

"""Swarm Intelligence meta-ensembling (PSO, GWO, WOA, ACOR, Differential Evolution).

Includes both unified multi-swarm consensus and a Gated Two-Regime Multi-Swarm
architecture that separates unseen-group passengers (Pool A: group-blind models
tuned on StratifiedGroupKFold) from known-group passengers (Pool B: group-aware
models with symmetric WCG + dead-kin safety rails).
"""

import logging
import time

import numpy as np
from scipy.optimize import differential_evolution
from scipy.special import expit, logit
from sklearn.pipeline import Pipeline

from titanic.config import SEED
from titanic.evaluate import CVResult, DEFAULT_PLAN, EPS

logging.getLogger("pyswarms").setLevel(logging.ERROR)


def project_capped_simplex(raw_w, max_weight=0.30):
    """Map non-negative vector to simplex {w >= 0, sum(w) = 1, w_i <= max_weight}."""
    w = np.maximum(np.asarray(raw_w, dtype=float), 0.0)
    m = len(w)
    if m == 0:
        return w
    cap = max(float(max_weight), 1.0 / m + 1e-9)
    total = w.sum()
    w = w / total if total > 1e-12 else np.full(m, 1.0 / m)
    for _ in range(25):
        over = w > cap
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        under = ~over
        if not under.any() or excess <= 1e-12:
            break
        under_sum = float(w[under].sum())
        if under_sum > 1e-12:
            w[under] += excess * (w[under] / under_sum)
        else:
            w[under] += excess / under.sum()
    return w / w.sum()


def pool_predictions(probs, weights, mode="logit", temp=1.0):
    """Pool model probabilities with shape (M, ...) into shape (...).

    Uses [0.025, 0.975] clipping in logit mode (max |logit| = 3.66) so no
    uncalibrated model can hijack the pool with +/-11.5 log-odds spikes.
    """
    w = np.asarray(weights, dtype=float)
    p = np.asarray(probs, dtype=float)
    shape = (len(w),) + (1,) * (p.ndim - 1)
    w_b = w.reshape(shape)
    if mode == "prob":
        p_c = np.clip(p, EPS, 1.0 - EPS)
        return np.clip(np.sum(w_b * p_c, axis=0), EPS, 1.0 - EPS)
    p_c = np.clip(p, 0.025, 0.975)
    z = np.sum(w_b * logit(p_c), axis=0) / max(float(temp), 0.25)
    return np.clip(expit(z), EPS, 1.0 - EPS)


def prune_diverse_models(
    names,
    oof_stack,
    y,
    max_corr=0.994,
    max_models=14,
    max_ll_gap=0.065,
):
    """Filter poorly calibrated outlier models, then keep diverse top performers."""
    y = np.asarray(y, dtype=float)
    mean_oof = oof_stack.mean(axis=1) if oof_stack.ndim == 3 else np.asarray(oof_stack, dtype=float)
    scored = []
    for i, name in enumerate(names):
        p = np.clip(mean_oof[i], EPS, 1.0 - EPS)
        brier = float(np.mean((p - y) ** 2))
        ll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
        acc = float(((p >= 0.5) == y).mean())
        scored.append((ll, brier + 0.35 * ll - 0.25 * acc, i, name))

    min_ll = min(s[0] for s in scored)
    filtered = [s for s in scored if s[0] <= min_ll + max_ll_gap]
    if len(filtered) < min(4, len(scored)):
        filtered = sorted(scored, key=lambda x: x[0])[: max(4, min(len(scored), max_models))]
    filtered.sort(key=lambda x: x[1])

    kept = []
    for _, _, idx, _ in filtered:
        if len(kept) >= max_models:
            break
        redundant = False
        for k in kept:
            c = np.corrcoef(mean_oof[idx], mean_oof[k])[0, 1]
            if np.isfinite(c) and c > max_corr:
                redundant = True
                break
        if not redundant:
            kept.append(idx)
    return kept


def _make_group_bootstraps(groups, n_boot=20, seed=SEED):
    """Pre-draw travel-group bootstrap row index arrays for fast fitness eval."""
    g = np.asarray(groups)
    uniq = np.unique(g)
    by_g = [np.flatnonzero(g == u) for u in uniq]
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        boots.append(np.concatenate([by_g[i] for i in pick]))
    return boots


def _fitness_fn(
    vec,
    oof_mean,
    y,
    boots,
    mode="logit",
    max_weight=0.30,
    l2_reg=0.08,
    thr_bounds=(0.48, 0.52),
    rate_penalty_weight=0.0,
    target_rate=0.348,
    rate_tol=0.020,
):
    """Regularized group-bootstrapped smooth ensemble objective."""
    m = oof_mean.shape[0]
    w = project_capped_simplex(vec[:m], max_weight=max_weight)
    thr = float(np.clip(vec[m], thr_bounds[0], thr_bounds[1]))
    p = pool_predictions(oof_mean, w, mode=mode)

    tau = 0.025
    brier_i = (p - y) ** 2
    ll_i = -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))
    soft_pred = expit((p - thr) / tau)
    soft_acc_i = y * soft_pred + (1.0 - y) * (1.0 - soft_pred)

    row_loss = brier_i + 0.35 * ll_i - 0.45 * soft_acc_i
    boot_vals = np.array([row_loss[b].mean() for b in boots], dtype=float)
    core = 0.70 * float(boot_vals.mean()) + 0.30 * float(np.percentile(boot_vals, 75))

    reg = l2_reg * float(np.sum((w - 1.0 / m) ** 2))
    if rate_penalty_weight > 0.0:
        pred_rate = float((p >= thr).mean())
        rate_excess = max(0.0, abs(pred_rate - target_rate) - rate_tol)
        reg += rate_penalty_weight * (rate_excess ** 2)
    return core + reg


def _run_pso(obj_fn, dim, lb, ub, n_particles=28, iters=55, seed=SEED):
    import pyswarms as ps

    np.random.seed(seed)
    options = {"c1": 1.49, "c2": 1.49, "w": 0.72}
    opt = ps.single.GlobalBestPSO(
        n_particles=n_particles,
        dimensions=dim,
        options=options,
        bounds=(lb, ub),
    )

    def batch_obj(X):
        return np.array([obj_fn(row) for row in X], dtype=float)

    _, pos = opt.optimize(batch_obj, iters=iters, verbose=False)
    return np.asarray(pos, dtype=float)


def _run_mealpy(algo_cls, obj_fn, lb, ub, epoch=50, pop_size=24, seed=SEED):
    from mealpy import FloatVar

    problem = {
        "bounds": FloatVar(lb=lb.tolist(), ub=ub.tolist(), name="w_thr"),
        "minmax": "min",
        "obj_func": obj_fn,
        "log_to": None,
    }
    model = algo_cls(epoch=epoch, pop_size=pop_size)
    best = model.solve(problem, seed=seed)
    return np.asarray(best.solution, dtype=float)


def _run_de(obj_fn, lb, ub, maxiter=45, popsize=10, seed=SEED):
    bounds = list(zip(lb.tolist(), ub.tolist()))
    res = differential_evolution(
        obj_fn,
        bounds=bounds,
        maxiter=maxiter,
        popsize=popsize,
        tol=1e-4,
        seed=seed,
        polish=False,
        updating="deferred",
        workers=1,
    )
    return np.asarray(res.x, dtype=float)


def fit_multi_swarm_weights(
    oof_stack,
    y,
    groups,
    mode="logit",
    max_weight=0.30,
    thr_bounds=(0.48, 0.52),
    rate_penalty_weight=0.0,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    fast=False,
    seed=SEED,
):
    """Fit consensus simplex weights and threshold across multiple swarm optimizers."""
    from mealpy.swarm_based import ACOR, GWO, WOA

    oof_mean = oof_stack.mean(axis=1) if oof_stack.ndim == 3 else np.asarray(oof_stack, dtype=float)
    y_arr = np.asarray(y, dtype=float)
    m = oof_mean.shape[0]
    boots = _make_group_bootstraps(groups, n_boot=12 if fast else 20, seed=seed)

    lb = np.concatenate([np.zeros(m), [thr_bounds[0]]])
    ub = np.concatenate([np.ones(m), [thr_bounds[1]]])
    dim = m + 1

    def obj(vec):
        return _fitness_fn(
            vec,
            oof_mean,
            y_arr,
            boots,
            mode=mode,
            max_weight=max_weight,
            thr_bounds=thr_bounds,
            rate_penalty_weight=rate_penalty_weight,
        )

    n_part = 16 if fast else 26
    n_iter = 24 if fast else 50
    pop = 14 if fast else 22
    ep = 22 if fast else 45

    per_algo = {}
    weight_list = []
    thr_list = []

    for idx, algo in enumerate(algorithms):
        s = seed + 101 * idx
        if algo == "pso":
            pos = _run_pso(obj, dim, lb, ub, n_particles=n_part, iters=n_iter, seed=s)
        elif algo == "gwo":
            pos = _run_mealpy(GWO.OriginalGWO, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "woa":
            pos = _run_mealpy(WOA.OriginalWOA, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "acor":
            pos = _run_mealpy(ACOR.OriginalACOR, obj, lb, ub, epoch=ep, pop_size=pop, seed=s)
        elif algo == "de":
            pos = _run_de(obj, lb, ub, maxiter=18 if fast else 40, popsize=6 if fast else 10, seed=s)
        else:
            raise ValueError(f"unknown swarm algorithm: {algo!r}")
        w_a = project_capped_simplex(pos[:m], max_weight=max_weight)
        t_a = float(np.clip(pos[m], thr_bounds[0], thr_bounds[1]))
        per_algo[algo] = {"weights": w_a.tolist(), "threshold": t_a, "loss": float(obj(pos))}
        weight_list.append(w_a)
        thr_list.append(t_a)

    w_cons = project_capped_simplex(np.mean(weight_list, axis=0), max_weight=max_weight)
    thr_cons = float(np.mean(thr_list))
    cons_vec = np.concatenate([w_cons, [thr_cons]])
    return {
        "weights": w_cons,
        "threshold": thr_cons,
        "per_algo": per_algo,
        "mode": mode,
        "best_loss": float(obj(cons_vec)),
    }


def _fit_group_context(X_fit, y_fit):
    """Fit all group-evidence encoders strictly on (X_fit, y_fit)."""
    from titanic.encoders import (
        AgeImputer,
        AllMemberGroupEncoder,
        FamilyTicketSurvivalEncoder,
        GroupSurvivalEncoder,
        KinEncoder,
    )

    pipe = Pipeline([
        ("age", AgeImputer()),
        ("grp", GroupSurvivalEncoder()),
        ("all_grp", AllMemberGroupEncoder()),
        ("kin", KinEncoder()),
        ("ft", FamilyTicketSurvivalEncoder()),
    ])
    pipe.fit(X_fit, y_fit)
    return pipe


def compute_has_any_grp(X_df, X_fit, y_fit, is_train_loo=False):
    """Return boolean mask indicating rows with >= 1 labelled group/ticket/kin mate."""
    pipe = _fit_group_context(X_fit, y_fit)
    f = pipe.fit_transform(X_fit, y_fit) if is_train_loo else pipe.transform(X_df)
    return (f["has_any_grp"].to_numpy() == 1)


def apply_wcg_safety_rail(
    probs,
    X_df,
    X_fit,
    y_fit,
    confidence=0.96,
    include_kin_rail=True,
    p3_boy_prior_cap=True,
):
    """Apply symmetric WCG + dead-kin + unconfirmed Pclass-3-boy safety rails."""
    p = np.asarray(probs, dtype=float).copy()
    pipe = _fit_group_context(X_fit, y_fit)
    f = pipe.transform(X_df)

    wcg_m = (f["wcg_member"] == 1).to_numpy()
    die = wcg_m & (f["wcg_all_died"] == 1).to_numpy()
    live = wcg_m & (f["wcg_all_survived"] == 1).to_numpy()
    boy12 = (f["is_boy"] == 1).to_numpy() & (f["Pclass"] <= 2).to_numpy() & ~die

    p[die] = np.minimum(p[die], 1.0 - confidence)
    p[live] = np.maximum(p[live], confidence)
    p[boy12] = np.maximum(p[boy12], 0.88)

    if include_kin_rail:
        no_wcg = (f["wcg_n"] == 0).to_numpy()
        dead_kin = (f["kin_all_died"] == 1).to_numpy() | (f["all_grp_all_died"] == 1).to_numpy()
        p3_fem_dead = (f["is_female"] == 1).to_numpy() & (f["Pclass"] == 3).to_numpy() & no_wcg & dead_kin
        p3_boy_dead = (f["is_boy"] == 1).to_numpy() & (f["Pclass"] == 3).to_numpy() & no_wcg & dead_kin
        p[p3_fem_dead] = np.minimum(p[p3_fem_dead], 0.18)
        p[p3_boy_dead] = np.minimum(p[p3_boy_dead], 0.10)

    if p3_boy_prior_cap:
        y_fit_arr = np.asarray(y_fit, dtype=float)
        m3_fit = (X_fit["is_boy"].to_numpy() == 1) & (X_fit["Pclass"].to_numpy() == 3)
        p3_boy_base = float(y_fit_arr[m3_fit].mean()) if m3_fit.any() else 0.39
        unconf_m3 = (
            (f["is_boy"] == 1).to_numpy()
            & (f["Pclass"] == 3).to_numpy()
            & (f["has_any_grp"] == 0).to_numpy()
        )
        p[unconf_m3] = 0.5 * p[unconf_m3] + 0.5 * p3_boy_base

    return np.clip(p, EPS, 1.0 - EPS)


def nested_swarm_cv(
    oof_stack,
    X,
    y,
    plan=DEFAULT_PLAN,
    mode="logit",
    max_weight=0.30,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    wcg_rail=True,
    include_kin_rail=True,
    p3_boy_prior_cap=True,
    name="swarm_ensemble",
    seed=SEED,
):
    """Honest nested out-of-fold evaluation of the unified multi-swarm meta-ensembler."""
    t0 = time.perf_counter()
    y_arr = np.asarray(y, dtype=int)
    groups = X["group_id"].to_numpy()
    n_repeats, n_rows = oof_stack.shape[1], oof_stack.shape[2]
    oof_out = np.full((n_repeats, n_rows), np.nan, dtype=float)

    rep0_splits = [(tr, va) for rep, tr, va in plan.splits(X, y_arr) if rep == 0]
    fold_weights = []
    fold_thrs = []

    for fold_idx, (tr, va) in enumerate(rep0_splits):
        fit_res = fit_multi_swarm_weights(
            oof_stack[:, :, tr],
            y_arr[tr],
            groups[tr],
            mode=mode,
            max_weight=max_weight,
            thr_bounds=(0.48, 0.52),
            rate_penalty_weight=0.0,
            algorithms=algorithms,
            fast=True,
            seed=seed + 17 * fold_idx,
        )
        w = fit_res["weights"]
        thr = fit_res["threshold"]
        fold_weights.append(w)
        fold_thrs.append(thr)

        shift = float(logit(np.clip(thr, 1e-4, 1.0 - 1e-4)))
        for rep in range(n_repeats):
            p_va = pool_predictions(oof_stack[:, rep, va], w, mode=mode)
            if wcg_rail:
                p_va = apply_wcg_safety_rail(
                    p_va,
                    X.iloc[va],
                    X.iloc[tr],
                    y_arr[tr],
                    include_kin_rail=include_kin_rail,
                    p3_boy_prior_cap=p3_boy_prior_cap,
                )
            p_cal = expit(logit(np.clip(p_va, EPS, 1.0 - EPS)) - shift)
            oof_out[rep, va] = np.clip(p_cal, EPS, 1.0 - EPS)

    res = CVResult(name=name, plan=plan, oof=oof_out, seconds=time.perf_counter() - t0)
    return res, np.mean(fold_weights, axis=0), float(np.mean(fold_thrs))


def fit_gated_swarm(
    sgkf_oof_a,
    oof_b_stack,
    X,
    y,
    mode="logit",
    max_weight=0.30,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    calibrate_male_threshold=True,
    fast=False,
    seed=SEED,
):
    """Fit separate Multi-Swarm Consensus weights for Regime A (unseen group) and Regime B (known group)."""
    y_arr = np.asarray(y, dtype=int)
    groups = X["group_id"].to_numpy()
    has_grp = compute_has_any_grp(X, X, y_arr, is_train_loo=True)

    fit_a = fit_multi_swarm_weights(
        sgkf_oof_a,
        y_arr,
        groups,
        mode=mode,
        max_weight=max_weight,
        thr_bounds=(0.48, 0.52),
        rate_penalty_weight=0.0,
        algorithms=algorithms,
        fast=fast,
        seed=seed,
    )

    thr_male = float(fit_a["threshold"])
    if calibrate_male_threshold:
        pa_sgkf = pool_predictions(sgkf_oof_a, fit_a["weights"], mode=mode)
        m_mask = X["wcg_member"].to_numpy() == 0
        if m_mask.sum() >= 20:
            grid = np.linspace(0.50, 0.68, 19)
            thr_male = float(
                max(
                    grid,
                    key=lambda t: (float(((pa_sgkf[m_mask] >= t) == y_arr[m_mask]).mean()), float(t)),
                )
            )

    b_idx = np.flatnonzero(has_grp & (X["wcg_member"].to_numpy() == 1))
    if len(b_idx) < 40:
        b_idx = np.flatnonzero(has_grp)
    if len(b_idx) < 40:
        b_idx = np.arange(len(y_arr))
    fit_b = fit_multi_swarm_weights(
        oof_b_stack[:, :, b_idx] if oof_b_stack.ndim == 3 else oof_b_stack[:, b_idx],
        y_arr[b_idx],
        groups[b_idx],
        mode=mode,
        max_weight=max_weight,
        thr_bounds=(0.48, 0.52),
        rate_penalty_weight=0.0,
        algorithms=algorithms,
        fast=fast,
        seed=seed + 503,
    )
    return {"pool_a": fit_a, "pool_b": fit_b, "thr_male": thr_male, "mode": mode}


def predict_gated_swarm(
    probs_a,
    probs_b,
    gated_fit,
    X_df,
    X_fit,
    y_fit,
    wcg_rail=True,
    include_kin_rail=True,
    p3_boy_prior_cap=True,
    route_men_to_pool_a=True,
):
    """Combine Pool A (unseen group / adult men) and Pool B (known-group WCG) with safety rails."""
    mode = gated_fit["mode"]
    wa = gated_fit["pool_a"]["weights"]
    ta = gated_fit["pool_a"]["threshold"]
    wb = gated_fit["pool_b"]["weights"]
    tb = gated_fit["pool_b"]["threshold"]
    t_male = gated_fit.get("thr_male", ta)

    pa = pool_predictions(probs_a, wa, mode=mode)
    pb = pool_predictions(probs_b, wb, mode=mode)

    sa = float(logit(np.clip(ta, 1e-4, 1.0 - 1e-4)))
    sb = float(logit(np.clip(tb, 1e-4, 1.0 - 1e-4)))
    sm = float(logit(np.clip(t_male, 1e-4, 1.0 - 1e-4)))
    pa_cal = expit(logit(np.clip(pa, EPS, 1.0 - EPS)) - sa)
    pb_cal = expit(logit(np.clip(pb, EPS, 1.0 - EPS)) - sb)
    pa_male_cal = expit(logit(np.clip(pa, EPS, 1.0 - EPS)) - sm)

    has_grp = compute_has_any_grp(X_df, X_fit, y_fit, is_train_loo=False)
    is_wcg = X_df["wcg_member"].to_numpy() == 1
    if route_men_to_pool_a:
        p = np.where(~is_wcg, pa_male_cal, np.where(has_grp, pb_cal, pa_cal))
    else:
        p = np.where(has_grp, pb_cal, pa_cal)

    if wcg_rail:
        p = apply_wcg_safety_rail(
            p,
            X_df,
            X_fit,
            y_fit,
            include_kin_rail=include_kin_rail,
            p3_boy_prior_cap=p3_boy_prior_cap,
        )
    return np.clip(p, EPS, 1.0 - EPS)


def nested_gated_swarm_cv(
    oof_a_plan,
    oof_b_plan,
    sgkf_oof_a,
    X,
    y,
    plan=DEFAULT_PLAN,
    mode="logit",
    max_weight=0.30,
    algorithms=("pso", "gwo", "woa", "acor", "de"),
    wcg_rail=True,
    include_kin_rail=True,
    p3_boy_prior_cap=True,
    route_men_to_pool_a=True,
    calibrate_male_threshold=True,
    name="v4_gated_swarm",
    seed=SEED,
):
    """Honest nested out-of-fold evaluation of the Gated Two-Regime Multi-Swarm."""
    t0 = time.perf_counter()
    y_arr = np.asarray(y, dtype=int)
    n_repeats, n_rows = oof_b_plan.shape[1], oof_b_plan.shape[2]
    oof_out = np.full((n_repeats, n_rows), np.nan, dtype=float)

    rep0_splits = [(tr, va) for rep, tr, va in plan.splits(X, y_arr) if rep == 0]
    w_a_list, w_b_list = [], []

    for fold_idx, (tr, va) in enumerate(rep0_splits):
        gf = fit_gated_swarm(
            sgkf_oof_a[:, tr],
            oof_b_plan[:, :, tr],
            X.iloc[tr],
            y_arr[tr],
            mode=mode,
            max_weight=max_weight,
            algorithms=algorithms,
            calibrate_male_threshold=calibrate_male_threshold,
            fast=True,
            seed=seed + 29 * fold_idx,
        )
        w_a_list.append(gf["pool_a"]["weights"])
        w_b_list.append(gf["pool_b"]["weights"])

        for rep in range(n_repeats):
            p_va = predict_gated_swarm(
                oof_a_plan[:, rep, va],
                oof_b_plan[:, rep, va],
                gf,
                X.iloc[va],
                X.iloc[tr],
                y_arr[tr],
                wcg_rail=wcg_rail,
                include_kin_rail=include_kin_rail,
                p3_boy_prior_cap=p3_boy_prior_cap,
                route_men_to_pool_a=route_men_to_pool_a,
            )
            oof_out[rep, va] = p_va

    res = CVResult(name=name, plan=plan, oof=oof_out, seconds=time.perf_counter() - t0)
    return res, np.mean(w_a_list, axis=0), np.mean(w_b_list, axis=0)

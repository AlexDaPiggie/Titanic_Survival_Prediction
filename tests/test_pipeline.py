"""Tests for features, the group encoder and leakage."""

import numpy as np
import pandas as pd
import pytest

from titanic.data import load_raw
from titanic.encoders import AgeImputer, GroupSurvivalEncoder, KinEncoder
from titanic.evaluate import CVPlan, DEFAULT_PLAN, compare, run_cv, summarize
from titanic.features import add_base_features, build_frames, parse_title
from titanic.models import MODEL_NAMES, build_model


@pytest.fixture(scope="module")
def frames():
    return build_frames(*load_raw())


def _toy():
    """Two groups: group 0 has a mother, daughter and father; group 1 a lone woman."""
    return pd.DataFrame({
        "group_id": [0, 0, 0, 1],
        "wcg_member": [1, 1, 0, 1],
    })


def test_parse_title():
    assert parse_title("Braund, Mr. Owen Harris") == "Mr"
    assert parse_title("Rothes, the Countess. of (Lucy Noel)") == "Mrs"
    assert parse_title("Palsson, Master. Gosta Leonard") == "Master"
    assert parse_title("Foo, Capt. Bar") == "Rare"


def test_frames_shape_and_no_gaps(frames):
    X, y, X_test = frames
    assert len(X) == 891 and len(X_test) == 418 and len(y) == 891
    for col in ["Embarked", "Fare", "title", "group_id", "deck"]:
        assert X[col].notna().all() and X_test[col].notna().all()


def test_ticket_merge_joins_nanny():
    df = pd.DataFrame({
        "PassengerId": [1, 2, 3],
        "Name": ["Allison, Mrs. A", "Allison, Master. B", "Cleaver, Miss. Alice"],
        "Sex": ["female", "male", "female"],
        "Age": [25, 1, 22], "SibSp": [1, 1, 0], "Parch": [2, 2, 0],
        "Pclass": [1, 1, 1], "Ticket": ["113781"] * 3, "Fare": [151.55] * 3,
        "Cabin": [None] * 3, "Embarked": ["S"] * 3,
    })
    out = add_base_features(df)
    assert out["group_id"].nunique() == 1


def test_group_encoder_leaves_own_label_out():
    X = _toy()
    y = np.array([1, 0, 0, 1])
    enc = GroupSurvivalEncoder()
    out = enc.fit_transform(X, y)
    # Mother sees only the daughter (died); daughter sees only the mother (lived).
    assert out["wcg_n"].tolist() == [1, 1, 2, 0]
    assert out["wcg_all_died"].tolist() == [1, 0, 0, 0]
    assert out["wcg_all_survived"].tolist() == [0, 1, 0, 0]
    # Father is not a WCG member, so he sees both.
    assert out.loc[2, "wcg_rate"] == 0.5


def test_group_encoder_unseen_rows_use_all_labels():
    enc = GroupSurvivalEncoder().fit(_toy(), np.array([1, 1, 0, 1]))
    new = pd.DataFrame({"group_id": [0, 7], "wcg_member": [1, 1]})
    out = enc.transform(new)
    assert out["wcg_n"].tolist() == [2, 0]
    assert out["wcg_all_survived"].tolist() == [1, 0]


def test_kin_encoder_counts_other_men_only():
    X = pd.DataFrame({
        "PassengerId": [1, 2, 3, 4],
        "Ticket": ["A", "A", "B", "C"],
        "surname": ["Lind", "Lind", "Lind", "Kink"],
        "Pclass": [3, 3, 3, 3],
        "Embarked": ["S", "S", "S", "S"],
        "wcg_member": [1, 0, 0, 0],  # wife, husband, brother (other ticket), stranger
    })
    y = np.array([1, 0, 1, 0])
    out = KinEncoder().fit_transform(X, y)
    # Wife: husband (ticket) died, brother (surname) lived; stranger not linked.
    assert out[["kin_men_died", "kin_men_lived"]].values.tolist()[0] == [1, 1]
    # Husband never counts himself: sees only the brother.
    assert out[["kin_men_died", "kin_men_lived"]].values.tolist()[1] == [0, 1]
    assert out[["kin_men_died", "kin_men_lived"]].values.tolist()[3] == [0, 0]


def test_age_imputer_fills_all(frames):
    X, _, X_test = frames
    imp = AgeImputer().fit(X)
    assert imp.transform(X_test)["Age"].notna().all()


@pytest.mark.parametrize("name", ["gender_rule", "wcg_rule", "logreg", "rf", "hgb"])
def test_models_fit_predict(frames, name):
    X, y, X_test = frames
    p = build_model(name).fit(X, y).predict_proba(X_test)[:, 1]
    assert p.shape == (418,) and np.isfinite(p).all()


def test_every_registry_name_builds():
    for name in MODEL_NAMES:
        build_model(name)


def test_no_leak_with_shuffled_labels(frames):
    """With random labels CV accuracy must sit near chance. A leak shows up here."""
    X, y, _ = frames
    y_shuffled = np.random.default_rng(0).permutation(y.to_numpy())
    res = run_cv(build_model("hgb"), X, y_shuffled, CVPlan(n_splits=5, n_repeats=1))
    assert summarize(res, y_shuffled, X["group_id"])["acc"] < 0.66


def test_plan_is_deterministic_and_covers_every_row(frames):
    X, y, _ = frames
    a, b = DEFAULT_PLAN.splits(X, y), DEFAULT_PLAN.splits(X, y)
    assert all((x[2] == z[2]).all() for x, z in zip(a, b))
    for rep in range(DEFAULT_PLAN.n_repeats):
        va = np.concatenate([v for r, _, v in a if r == rep])
        assert sorted(va) == list(range(len(y)))


def test_compare_self_is_zero_and_detects_better(frames):
    X, y, _ = frames
    plan = CVPlan(n_splits=5, n_repeats=1)
    rule = run_cv(build_model("wcg_rule"), X, y, plan, name="wcg")
    gender = run_cv(build_model("gender_rule"), X, y, plan, name="gender")
    same = compare(rule, rule, y, X["group_id"])
    assert same["acc_diff"] == 0 and same["rows_disagree"] == 0
    c = compare(rule, gender, y, X["group_id"])
    assert c["acc_diff"] > 0 and c["ci_low"] > 0


def test_run_roundtrip(frames, tmp_path, monkeypatch):
    import titanic.runs as runs
    monkeypatch.setattr(runs, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(runs, "RUNS_LOG", tmp_path / "runs.csv")
    X, y, _ = frames
    res = run_cv(build_model("wcg_rule"), X, y, CVPlan(n_splits=5, n_repeats=2), name="wcg")
    summarize(res, y, X["group_id"])
    run_id = runs.save_run(res, note="t")
    back = runs.load_run("wcg")
    assert back.plan == res.plan and np.allclose(back.oof, res.oof, atol=1e-6)
    assert runs.resolve(run_id) == run_id


def test_exact_ticket_merges_different_surnames():
    df = pd.DataFrame({
        "PassengerId": [1, 2],
        "Name": ["Appleton, Mrs. Edward", "Brown, Mrs. John"],
        "Sex": ["female", "female"],
        "Age": [53, 59], "SibSp": [2, 2], "Parch": [0, 0],
        "Pclass": [1, 1], "Ticket": ["11769", "11769"], "Fare": [51.48, 51.48],
        "Cabin": [None, None], "Embarked": ["S", "S"],
    })
    out = add_base_features(df)
    assert out["group_id"].nunique() == 1


def test_kin_encoder_ignores_unrelated_solo_surnames():
    X = pd.DataFrame({
        "PassengerId": [1, 2],
        "Ticket": ["T1", "T2"],
        "surname": ["Johansson", "Johansson"],
        "Pclass": [3, 3],
        "Embarked": ["S", "S"],
        "family_size": [1, 1],
        "wcg_member": [1, 0],
    })
    y = np.array([1, 0])
    out = KinEncoder().fit_transform(X, y)
    assert out["kin_men_died"].tolist() == [0.0, 0.0]


def test_quantile_binner_and_group_dropout(frames):
    from titanic.encoders import AllMemberGroupEncoder, GroupDropoutTransformer, QuantileBinner

    X, y, X_test = frames
    X_imp = AgeImputer().fit_transform(X)
    qb = QuantileBinner().fit(X_imp)
    out_te = qb.transform(AgeImputer().fit(X).transform(X_test))
    for col in ["age_bin", "fare_pp_bin", "fare_bin"]:
        assert out_te[col].notna().all()

    X_g = AllMemberGroupEncoder().fit_transform(GroupSurvivalEncoder().fit_transform(X_imp, y), y)
    gdrop = GroupDropoutTransformer(p_drop=1.0, random_state=0)
    dropped = gdrop.fit_transform(X_g, y)
    assert (dropped["wcg_n"] == 0).all()
    assert (dropped["all_grp_delta"] == 0).all()
    # transform() must never drop unseen rows
    kept = gdrop.transform(X_g)
    assert (kept["wcg_n"] > 0).any()


def test_neural_resmlp_and_swarm_consensus(frames):
    from titanic.swarm import fit_multi_swarm_weights, project_capped_simplex

    X, y, X_test = frames
    p = build_model("mlp_full").fit(X, y).predict_proba(X_test)[:, 1]
    assert p.shape == (418,) and np.isfinite(p).all()

    w = project_capped_simplex([10.0, 1.0, 1.0, 1.0, 1.0], max_weight=0.30)
    assert np.isclose(w.sum(), 1.0) and w.max() <= 0.30 + 1e-9

    rng = np.random.default_rng(7)
    fake = np.clip(y.to_numpy()[None, :] * 0.7 + rng.uniform(0.05, 0.25, size=(5, len(y))), 0.01, 0.99)
    res = fit_multi_swarm_weights(
        fake, y.to_numpy(), X["group_id"].to_numpy(), algorithms=("pso", "gwo"), fast=True, seed=7
    )
    assert np.isclose(res["weights"].sum(), 1.0)
    assert res["weights"].max() <= 0.30 + 1e-9
    assert 0.47 <= res["threshold"] <= 0.55


def test_no_leak_with_shuffled_labels_v3(frames):
    X, y, _ = frames
    y_shuffled = np.random.default_rng(1).permutation(y.to_numpy())
    res = run_cv(build_model("hgb_full"), X, y_shuffled, CVPlan(n_splits=5, n_repeats=1))
    assert summarize(res, y_shuffled, X["group_id"])["acc"] < 0.66


def test_v4_family_ticket_encoder_and_gated_swarm(frames):
    from titanic.encoders import FamilyTicketSurvivalEncoder
    from titanic.evaluate import SPLIT3_PLAN
    from titanic.swarm import fit_gated_swarm, pool_predictions, predict_gated_swarm

    X, y, X_test = frames
    assert SPLIT3_PLAN.n_splits == 3 and SPLIT3_PLAN.n_repeats == 15

    ft = FamilyTicketSurvivalEncoder()
    out_tr = ft.fit_transform(X, y)
    out_te = ft.transform(X_test)
    assert {"has_any_grp", "any_grp_delta", "tkt_all_survived", "fam_all_survived"}.issubset(out_tr.columns)
    assert out_te["any_grp_delta"].notna().all()

    # Logit pooling must bound extreme 0/1 probabilities cleanly
    pooled = pool_predictions(np.array([[0.0, 1.0], [0.5, 0.5]]), np.array([0.5, 0.5]), mode="logit")
    assert np.all(pooled > 0.05) and np.all(pooled < 0.95)

    rng = np.random.default_rng(42)
    fa = np.clip(y.to_numpy()[None, :] * 0.6 + rng.uniform(0.1, 0.3, size=(3, len(y))), 0.02, 0.98)
    fb = np.clip(y.to_numpy()[None, :] * 0.7 + rng.uniform(0.05, 0.25, size=(3, len(y))), 0.02, 0.98)
    gf = fit_gated_swarm(
        fa, fb, X, y, algorithms=("pso", "gwo"), calibrate_male_threshold=True, fast=True, seed=42
    )
    assert 0.50 <= gf["thr_male"] <= 0.68
    pt = predict_gated_swarm(
        rng.uniform(0.1, 0.9, size=(3, len(X_test))),
        rng.uniform(0.1, 0.9, size=(3, len(X_test))),
        gf, X_test, X, y, route_men_to_pool_a=True,
    )
    assert pt.shape == (418,) and np.isfinite(pt).all()


def test_ship_cv_score_contract(frames):
    from titanic.evaluate import run_group_cv, ship_cv_score

    X, y, _ = frames
    est = build_model("wcg_rule")
    plan = CVPlan(n_splits=5, n_repeats=1)
    r = run_cv(est, X, y, plan=plan, name="wcg")
    _, _, g_oof = run_group_cv(est, X, y, n_splits=5)
    sc = ship_cv_score(r.oof, g_oof, X, y, plan=plan)
    assert 0.70 < sc["ship_cv"] < 0.95
    assert 0.70 < sc["known_grp_acc"] < 0.98
    assert 0.70 < sc["sgkf10_acc"] < 0.95


def test_transductive_views_no_leak_on_shuffled_labels(frames):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from titanic.transductive import build_dual_transductive_views, build_v5_zoo

    X, y, _ = frames
    rng = np.random.default_rng(42)
    y_shuf = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    zoo = {name: (vk, est) for name, vk, est in build_v5_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for name in ("sub_rf", "loo_cat"):
        vk, est = zoo[name]
        oof = np.zeros(len(X), dtype=float)
        for tr_i, va_i in skf.split(X, y_shuf):
            views = build_dual_transductive_views(X.iloc[tr_i], y_shuf.iloc[tr_i], X.iloc[va_i])
            if vk == "p2_raw":
                Xtr_v, Xva_v = views[0], views[1]
            else:
                Xtr_v, Xva_v = views[4], views[5]
            m = clone(est)
            m.fit(Xtr_v, y_shuf.iloc[tr_i].to_numpy())
            oof[va_i] = m.predict_proba(Xva_v)[:, 1]
        acc = float(((oof >= 0.5).astype(int) == y_shuf.to_numpy()).mean())
        assert acc < 0.65, f"{name} leaked on shuffled labels: acc={acc:.4f}"


def test_v5_zoo_builds_and_predicts(frames):
    from sklearn.base import clone
    from titanic.transductive import (
        apply_transductive_rail,
        build_dual_transductive_views,
        build_v5_zoo,
    )

    X, y, X_test = frames
    views = build_dual_transductive_views(X, y, X_test)
    M_tr, M_te, Ms_tr, Ms_te, L_tr, L_te, Ls_tr, Ls_te, wcg_te, r_die, r_live = views
    assert M_tr.shape == (len(X), 26) and M_te.shape == (len(X_test), 26)
    assert L_tr.shape == (len(X), 11) and L_te.shape == (len(X_test), 11)
    assert wcg_te.shape == (len(X_test),)

    zoo = build_v5_zoo(seed=42, n_jobs=1)
    assert len(zoo) == 16
    view_map = {
        "p2_raw": (M_tr, M_te),
        "p2_scaled": (Ms_tr, Ms_te),
        "p3_raw": (L_tr, L_te),
        "p3_scaled": (Ls_tr, Ls_te),
    }
    for name in ("sub_rf", "bag_lr", "loo_lr", "loo_lda"):
        vk, est = next((v, e) for n, v, e in zoo if n == name)
        Xtr_v, Xte_v = view_map[vk]
        m = clone(est).fit(Xtr_v, y.to_numpy())
        p = m.predict_proba(Xte_v)[:, 1]
        p_rail = apply_transductive_rail(p, r_die, r_live)
        assert p_rail.shape == (418,)
        assert np.isfinite(p_rail).all()
        assert (p_rail >= 0.0).all() and (p_rail <= 1.0).all()


def test_v6_views_no_leak_on_shuffled_labels(frames):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from titanic.v6_pipeline import build_v6_views, build_v6_zoo

    X, y, _ = frames
    rng = np.random.default_rng(42)
    y_shuf = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    zoo = {name: (vk, pdp, est) for name, vk, pdp, est in build_v6_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for name in ("s1_cat", "s2_rf"):
        vk, pdp, est = zoo[name]
        oof = np.zeros(len(X), dtype=float)
        for tr_i, va_i in skf.split(X, y_shuf):
            views = build_v6_views(X.iloc[tr_i], y_shuf.iloc[tr_i], X.iloc[va_i], p_drop=pdp)
            if vk == "s1_raw":
                Xtr_v, Xva_v = views[0], views[1]
            else:
                Xtr_v, Xva_v = views[4], views[5]
            m = clone(est)
            m.fit(Xtr_v, y_shuf.iloc[tr_i].to_numpy())
            oof[va_i] = m.predict_proba(Xva_v)[:, 1]
        acc = float(((oof >= 0.5).astype(int) == y_shuf.to_numpy()).mean())
        assert acc < 0.65, f"{name} leaked on shuffled labels: acc={acc:.4f}"


def test_v6_group_links_and_zoo_predicts(frames):
    from sklearn.base import clone
    from titanic.v6_pipeline import apply_v6_rail, build_v6_views, build_v6_zoo

    X, y, X_test = frames
    full = pd.concat([X, X_test], ignore_index=True)
    gid_by_pid = dict(zip(full["PassengerId"], full["group_id"]))
    # Consecutive-ticket cousins are linked
    assert gid_by_pid[472] == gid_by_pid[535] == gid_by_pid[929]
    assert gid_by_pid[405] == gid_by_pid[726] == gid_by_pid[1172]
    # Separate-fare Andersson (1106) is NOT falsely merged into full 347082 family (14)
    assert gid_by_pid[1106] != gid_by_pid[14]

    views = build_v6_views(X, y, X_test, p_drop=0.20)
    S1_tr, S1_te, S1s_tr, S1s_te, S2_tr, S2_te, S2s_tr, S2s_te, wc_te, wk_te, rd_te, rl_te = views
    assert S1_tr.shape == (len(X), 26) and S1_te.shape == (len(X_test), 26)
    assert S2_tr.shape == (len(X), 26) and S2_te.shape == (len(X_test), 26)
    assert wc_te.shape == (418,) and wk_te.shape == (418,)

    zoo = build_v6_zoo(seed=42, n_jobs=1)
    assert len(zoo) == 16
    view_map = {
        "s1_raw": (S1_tr, S1_te),
        "s1_scaled": (S1s_tr, S1s_te),
        "s2_raw": (S2_tr, S2_te),
        "s2_scaled": (S2s_tr, S2s_te),
    }
    for name in ("s1_rf", "s1_blr", "s2_et", "s2_hgb"):
        vk, _, est = next((v, pdp, e) for n, v, pdp, e in zoo if n == name)
        Xtr_v, Xte_v = view_map[vk]
        m = clone(est).fit(Xtr_v, y.to_numpy())
        p = m.predict_proba(Xte_v)[:, 1]
        p_rail = apply_v6_rail(p, rd_te, rl_te)
        assert p_rail.shape == (418,)
        assert np.isfinite(p_rail).all()
        assert (p_rail >= 0.0).all() and (p_rail <= 1.0).all()


def test_v6_family_swarm_contract():
    from titanic.v6_pipeline import fit_v6_family_swarm

    rng = np.random.default_rng(42)
    n = 120
    y = rng.integers(0, 2, size=n)
    P10 = np.clip(y[None, :] * 0.65 + (1 - y[None, :]) * 0.35 + rng.normal(0, 0.12, size=(7, n)), 0.05, 0.95)
    PSG = np.clip(y[None, :] * 0.60 + (1 - y[None, :]) * 0.40 + rng.normal(0, 0.14, size=(7, n)), 0.05, 0.95)
    cmask = np.zeros(n, dtype=bool)
    cmask[:30] = True
    res = fit_v6_family_swarm(P10, PSG, y, cmask, mode="logit", max_weight=0.22, fast=True, seed=42)
    w = res["weights"]
    assert w.shape == (7,)
    assert abs(float(w.sum()) - 1.0) < 1e-6
    assert float(w.max()) <= 0.22 + 1e-6
    assert float(w.min()) >= -1e-9


def test_v7_views_no_leak_on_shuffled_labels(frames):
    from sklearn.base import clone
    from sklearn.model_selection import StratifiedKFold
    from titanic.data import load_raw
    from titanic.v7_mega import build_v7_views, build_v7_zoo

    tr_raw, _ = load_raw()
    X, y, _ = frames
    rng = np.random.default_rng(42)
    y_shuf = pd.Series(rng.permutation(y.to_numpy()), index=y.index)
    zoo = {name: (vk, est) for name, vk, est in build_v7_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    for name in ("t0_rf_g7", "k_cat"):
        vk, est = zoo[name]
        oof = np.zeros(len(X), dtype=float)
        for tr_i, va_i in skf.split(X, y_shuf):
            views = build_v7_views(
                tr_raw.iloc[tr_i], y_shuf.iloc[tr_i].to_numpy(), tr_raw.iloc[va_i],
                X.iloc[tr_i], X.iloc[va_i],
            )
            if vk == "t0":
                Xtr_v, Xva_v = views[0], views[1]
            elif vk == "t1":
                Xtr_v, Xva_v = views[2], views[3]
            else:
                Xtr_v, Xva_v = views[4], views[5]
            m = clone(est)
            m.fit(Xtr_v, y_shuf.iloc[tr_i].to_numpy())
            oof[va_i] = m.predict_proba(Xva_v)[:, 1]
        acc = float(((oof >= 0.5).astype(int) == y_shuf.to_numpy()).mean())
        assert acc < 0.65, f"{name} leaked on shuffled labels: acc={acc:.4f}"


def test_v7_zoo_and_swarm_contract(frames):
    from sklearn.base import clone
    from titanic.data import load_raw
    from titanic.v6_pipeline import apply_v6_rail
    from titanic.v7_mega import build_v7_views, build_v7_zoo, fit_v7_mega_swarm

    tr_raw, te_raw = load_raw()
    X, y, X_test = frames
    T0_tr, T0_te, T1_tr, T1_te, K_tr, K_te, wc_te, wk_te, rd_te, rl_te = build_v7_views(
        tr_raw, y.to_numpy(), te_raw, X, X_test
    )
    assert T0_tr.shape == (len(X), 26) and T0_te.shape == (len(X_test), 26)
    assert T1_tr.shape == (len(X), 26) and T1_te.shape == (len(X_test), 26)
    assert K_tr.shape == (len(X), 6) and K_te.shape == (len(X_test), 6)

    zoo = build_v7_zoo(seed=42, n_jobs=1)
    assert len(zoo) == 16
    vmap = {"t0": (T0_tr, T0_te), "t1": (T1_tr, T1_te), "k": (K_tr, K_te)}
    for name in ("t0_rf_g7", "t1_lr", "k_knn10", "k_rf"):
        vk, est = next((v, e) for n, v, e in zoo if n == name)
        Xtr_v, Xte_v = vmap[vk]
        p = clone(est).fit(Xtr_v, y.to_numpy()).predict_proba(Xte_v)[:, 1]
        p_r = apply_v6_rail(p, rd_te, rl_te)
        assert p_r.shape == (418,) and np.isfinite(p_r).all()
        assert (p_r >= 0.0).all() and (p_r <= 1.0).all()

    rng = np.random.default_rng(42)
    yv = rng.integers(0, 2, size=100)
    Pf = np.clip(yv[None, :] * 0.65 + (1 - yv[None, :]) * 0.35 + rng.normal(0, 0.12, size=(6, 100)), 0.05, 0.95)
    res = fit_v7_mega_swarm(Pf, yv, mode="prob", max_weight=0.30, fast=True, seed=42)
    w = res["weights"]
    assert w.shape == (6,) and abs(float(w.sum()) - 1.0) < 1e-6 and float(w.max()) <= 0.30 + 1e-6


def test_v7_forest6_gate_and_swarm(frames):
    from titanic.v7_mega import apply_v7_subgroup_gate, fit_v7_forest6_swarm

    _, _, X_test = frames
    probs = np.full(len(X_test), 0.54, dtype=float)
    rl = np.zeros(len(X_test), dtype=bool)
    pred = apply_v7_subgroup_gate(probs, X_test, rl, thr_mr=0.58, thr_p3b_non_unam=0.58)
    assert pred[(X_test["title"] == "Mr").to_numpy()].sum() == 0
    assert pred[((X_test["Pclass"] == 3) & (X_test["title"] == "Master")).to_numpy()].sum() == 0
    assert pred[(X_test["is_female"] == 1).to_numpy()].all()

    rng = np.random.default_rng(7)
    yv = rng.integers(0, 2, size=100)
    Pf = np.clip(yv[None, :] * 0.65 + (1 - yv[None, :]) * 0.35 + rng.normal(0, 0.12, size=(6, 100)), 0.05, 0.95)
    res = fit_v7_forest6_swarm(Pf, yv, mode="prob", max_weight=0.22, fast=True, seed=7)
    w = res["weights"]
    assert w.shape == (6,) and abs(float(w.sum()) - 1.0) < 1e-6 and float(w.max()) <= 0.22 + 1e-6


def test_v8_views_shape_and_finite(frames):
    from sklearn.base import clone
    from titanic.data import load_raw
    from titanic.v8_mega import apply_v8_gate, build_v8_views, build_v8_zoo, fit_predict_p3f_specialist

    tr_raw, te_raw = load_raw()
    X, y, X_test = frames
    views = build_v8_views(tr_raw, y.to_numpy(), te_raw, X, X_test)
    T0_tr, T0_te, T1_tr, T1_te, K_tr, K_te, P3F_tr, P3F_te, wc_te, wk_te, rd_te, rl_te = views
    for arr_tr, arr_te in ((T0_tr, T0_te), (T1_tr, T1_te), (K_tr, K_te), (P3F_tr, P3F_te)):
        assert arr_tr.shape[0] == len(X) and arr_te.shape[0] == len(X_test)
        assert arr_tr.shape[1] == arr_te.shape[1]
        assert np.isfinite(arr_tr).all() and np.isfinite(arr_te).all()
    assert P3F_tr.shape == (len(X), 10) and P3F_te.shape == (len(X_test), 10)
    assert wc_te.shape == (418,) and wk_te.shape == (418,)

    p_spec = fit_predict_p3f_specialist(P3F_tr, y.to_numpy(), X, P3F_te, seed=42, n_jobs=1)
    assert p_spec.shape == (418,) and np.isfinite(p_spec).all()
    assert (p_spec >= 0.0).all() and (p_spec <= 1.0).all()

    zoo = build_v8_zoo(seed=42, n_jobs=1)
    assert len(zoo) == 18
    vmap = {"t0": (T0_tr, T0_te), "t1": (T1_tr, T1_te), "k": (K_tr, K_te)}
    for name in ("t0_rf_g7", "t1_xgb", "k_knn12"):
        vk, est = next((v, e) for n, v, e in zoo if n == name)
        Xtr_v, Xte_v = vmap[vk]
        p = clone(est).fit(Xtr_v, y.to_numpy()).predict_proba(Xte_v)[:, 1]
        p_g = apply_v8_gate(p, X_test, rd_te, rl_te, mr_thr=0.58)
        assert p_g.shape == (418,) and np.isfinite(p_g).all()
        assert (p_g >= 0.0).all() and (p_g <= 1.0).all()


def test_v8_shuffled_label_zero_leakage(frames):
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from titanic.data import load_raw
    from titanic.v8_mega import build_v8_views, build_v8_zoo, fit_predict_p3f_specialist

    tr_raw, _ = load_raw()
    X, y, _ = frames
    rng = np.random.default_rng(42)
    y_shuf = rng.permutation(y.to_numpy())
    zoo = {name: (vk, est) for name, vk, est in build_v8_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    oof_rf = np.zeros(len(X), dtype=float)
    oof_spec = np.zeros(len(X), dtype=float)
    _, est_rf = zoo["t1_rf_e7"]

    for tr_i, va_i in skf.split(X, y_shuf):
        views = build_v8_views(
            tr_raw.iloc[tr_i], y_shuf[tr_i], tr_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        T1_tr, T1_va = views[2], views[3]
        P3F_tr, P3F_va = views[6], views[7]
        oof_rf[va_i] = clone(est_rf).fit(T1_tr, y_shuf[tr_i]).predict_proba(T1_va)[:, 1]
        oof_spec[va_i] = fit_predict_p3f_specialist(
            P3F_tr, y_shuf[tr_i], X.iloc[tr_i], P3F_va, seed=42, n_jobs=1
        )

    auc_rf = float(roc_auc_score(y_shuf, oof_rf))
    m_p3f = ((X["Pclass"] == 3) & (X["is_female"] == 1)).to_numpy()
    auc_spec = float(roc_auc_score(y_shuf[m_p3f], oof_spec[m_p3f]))
    assert 0.40 <= auc_rf <= 0.60, f"V8_T1 leaked on shuffled labels: auc={auc_rf:.4f}"
    assert 0.40 <= auc_spec <= 0.60, f"p3f_specialist leaked on shuffled labels: auc={auc_spec:.4f}"


def test_v9_p3f_specialist_contract(frames):
    from sklearn.base import clone
    from titanic.data import load_raw
    from titanic.v9_specialist import apply_v9_gate, build_p3f_features, build_p3f_zoo

    tr_raw, te_raw = load_raw()
    X, y, X_test = frames
    F_tr, F_te = build_p3f_features(tr_raw, te_raw, X, X_test)
    assert F_tr.shape == (len(X), 10) and F_te.shape == (len(X_test), 10)
    assert np.isfinite(F_tr).all() and np.isfinite(F_te).all()

    p3f_mask = ((X["Pclass"] == 3) & (X["is_female"] == 1)).to_numpy()
    y_sub = np.ascontiguousarray(y.to_numpy()[p3f_mask], dtype=np.int64)
    F_sub = np.ascontiguousarray(F_tr[p3f_mask], dtype=np.float64)

    zoo = build_p3f_zoo(seed=42, n_jobs=1)
    assert len(zoo) == 5
    for _, est in zoo:
        p = clone(est).fit(F_sub, y_sub).predict_proba(F_te)[:, 1]
        assert p.shape == (418,) and np.isfinite(p).all()
        assert (p >= 0.0).all() and (p <= 1.0).all()

    probs = np.full(len(X_test), 0.54, dtype=float)
    rd = np.zeros(len(X_test), dtype=bool)
    rl = np.zeros(len(X_test), dtype=bool)
    p_g, pred = apply_v9_gate(probs, X_test, rd, rl, thr_male=0.58, thr_p3b=0.58)
    assert pred[(X_test["wcg_member"] == 0).to_numpy()].sum() == 0
    assert pred[((X_test["Pclass"] <= 2) & (X_test["is_female"] == 1)).to_numpy()].all()
    assert (p_g >= 0.0).all() and (p_g <= 1.0).all()


def test_v9_p3f_shuffled_label_zero_leakage(frames):
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from titanic.data import load_raw
    from titanic.v9_specialist import build_p3f_features, build_p3f_zoo

    tr_raw, _ = load_raw()
    X, y, _ = frames
    rng = np.random.default_rng(123)
    y_shuf = rng.permutation(y.to_numpy())
    zoo = dict(build_p3f_zoo(seed=42, n_jobs=1))
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    oof_rf = np.zeros(len(X), dtype=float)
    oof_xgb = np.zeros(len(X), dtype=float)
    for tr_i, va_i in skf.split(X, y_shuf):
        F_tr, F_va = build_p3f_features(tr_raw.iloc[tr_i], tr_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i])
        sub = ((X.iloc[tr_i]["Pclass"] == 3) & (X.iloc[tr_i]["is_female"] == 1)).to_numpy()
        yf_sub = np.ascontiguousarray(y_shuf[tr_i][sub], dtype=np.int64)
        F_sub = np.ascontiguousarray(F_tr[sub], dtype=np.float64)
        oof_rf[va_i] = clone(zoo["p3f_rf"]).fit(F_sub, yf_sub).predict_proba(F_va)[:, 1]
        oof_xgb[va_i] = clone(zoo["p3f_xgb"]).fit(F_sub, yf_sub).predict_proba(F_va)[:, 1]

    m_p3f = ((X["Pclass"] == 3) & (X["is_female"] == 1)).to_numpy()
    for lbl, oof in (("p3f_rf", oof_rf), ("p3f_xgb", oof_xgb)):
        auc = float(roc_auc_score(y_shuf[m_p3f], oof[m_p3f]))
        assert 0.35 <= auc <= 0.65, f"{lbl} leaked on shuffled labels: auc={auc:.4f}"


def test_v10_views_and_zoo_contract(frames):
    from sklearn.base import clone
    from titanic.data import load_raw
    from titanic.v10_wcg_swarm import build_v10_views, build_v10_zoo
    from titanic.v9_specialist import apply_v9_gate

    tr_raw, te_raw = load_raw()
    X, y, X_test = frames
    W10_tr, W10_te, W10s_tr, W10s_te, K_tr, K_te, rd_te, rl_te = build_v10_views(
        tr_raw, y.to_numpy(), te_raw, X, X_test
    )
    for arr_tr, arr_te in ((W10_tr, W10_te), (W10s_tr, W10s_te), (K_tr, K_te)):
        assert arr_tr.shape[0] == len(X) and arr_te.shape[0] == len(X_test)
        assert arr_tr.shape[1] == arr_te.shape[1]
        assert np.isfinite(arr_tr).all() and np.isfinite(arr_te).all()

    zoo = build_v10_zoo(seed=42, n_jobs=1)
    assert len(zoo) == 10
    vmap = {"w10": (W10_tr, W10_te), "w10s": (W10s_tr, W10s_te), "k": (K_tr, K_te)}
    for name in ("w10_rf_g7", "k_cat"):
        vk, est = next((v, e) for n, v, e in zoo if n == name)
        Xtr_v, Xte_v = vmap[vk]
        p = clone(est).fit(Xtr_v, y.to_numpy()).predict_proba(Xte_v)[:, 1]
        p_g, pred = apply_v9_gate(p, X_test, rd_te, rl_te, thr_male=0.58, thr_p3b=0.58)
        assert p_g.shape == (418,) and np.isfinite(p_g).all()
        assert pred.dtype.kind in ("i", "u")


def test_v10_shuffled_label_zero_leakage(frames):
    from sklearn.base import clone
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold
    from titanic.data import load_raw
    from titanic.v10_wcg_swarm import build_v10_views, build_v10_zoo

    tr_raw, _ = load_raw()
    X, y, _ = frames
    rng = np.random.default_rng(77)
    y_shuf = rng.permutation(y.to_numpy())
    zoo = {name: (vk, est) for name, vk, est in build_v10_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    oof = np.zeros(len(X), dtype=float)
    _, est = zoo["w10_rf_g7"]
    for tr_i, va_i in skf.split(X, y_shuf):
        W10_tr, W10_va = build_v10_views(
            tr_raw.iloc[tr_i], y_shuf[tr_i], tr_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )[:2]
        oof[va_i] = clone(est).fit(W10_tr, y_shuf[tr_i]).predict_proba(W10_va)[:, 1]

    auc = float(roc_auc_score(y_shuf, oof))
    assert 0.40 <= auc <= 0.60, f"w10_rf_g7 leaked on shuffled labels: auc={auc:.4f}"


def test_v12_deotte_zero_leakage(frames):
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from titanic.data import load_raw
    from titanic.v6_pipeline import apply_v6_rail
    from titanic.v12_deotte_v7 import build_v12_views, build_v12_zoo

    tr_raw, _ = load_raw()
    X, y, _ = frames
    rng = np.random.default_rng(109)
    y_shuf = np.ascontiguousarray(rng.permutation(y.to_numpy()), dtype=np.int64)
    zoo = {name: (vk, est) for name, vk, est in build_v12_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    oof = np.zeros(len(X), dtype=float)
    _, est = zoo["t1p_rf_g7"]
    for tr_i, va_i in skf.split(np.zeros((len(X), 1)), y_shuf):
        _, _, T1p_tr, T1p_va, rd_va, rl_va = build_v12_views(
            tr_raw.iloc[tr_i], y_shuf[tr_i], tr_raw.iloc[va_i], X.iloc[tr_i], X.iloc[va_i]
        )
        p = clone(est).fit(T1p_tr, y_shuf[tr_i]).predict_proba(T1p_va)[:, 1]
        oof[va_i] = apply_v6_rail(p, rd_va, rl_va)

    acc = float(accuracy_score(y_shuf, oof >= 0.5))
    assert 0.35 <= acc <= 0.65, f"v12 View T1p + Deotte rail leaked on shuffled labels: acc={acc:.4f}"


def test_v13_tnum_rail_zero_leakage(frames):
    from sklearn.base import clone
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import StratifiedKFold
    from titanic.data import load_raw
    from titanic.v6_pipeline import apply_v6_rail
    from titanic.v7_mega import _build_view_t, build_v7_zoo
    from titanic.v12_deotte_v7 import build_tnum_rail

    tr_raw, _ = load_raw()
    X, y, _ = frames
    rng = np.random.default_rng(211)
    y_shuf = np.ascontiguousarray(rng.permutation(y.to_numpy()), dtype=np.int64)
    zoo = {name: est for name, _, est in build_v7_zoo(seed=42, n_jobs=1)}
    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    oof = np.zeros(len(X), dtype=float)
    est = zoo["t1_rf_g7"]
    for tr_i, va_i in skf.split(np.zeros((len(X), 1)), y_shuf):
        T1_tr, T1_va = _build_view_t(tr_raw.iloc[tr_i], y_shuf[tr_i], tr_raw.iloc[va_i], clip_mr=True)
        rd_va, rl_va = build_tnum_rail(
            tr_raw.iloc[tr_i], y_shuf[tr_i], tr_raw.iloc[va_i],
            X.iloc[tr_i], X.iloc[va_i], max_dist=5,
        )
        p = clone(est).fit(T1_tr, y_shuf[tr_i]).predict_proba(T1_va)[:, 1]
        oof[va_i] = apply_v6_rail(p, rd_va, rl_va)

    acc = float(accuracy_score(y_shuf, oof >= 0.5))
    assert 0.35 <= acc <= 0.65, f"v13 View T1 + tnum5 rail leaked on shuffled labels: acc={acc:.4f}"


def test_v14_safe_tid_rail_contract():
    from titanic.v12_deotte_v7 import apply_v14_safe_tid_rail

    p = np.array([0.25, 0.45, 0.39, 0.80, 0.25], dtype=float)
    rd_base = np.array([False, False, False, False, False], dtype=bool)
    rl_base = np.array([False, False, True, False, False], dtype=bool)
    rd_tid = np.array([False, False, False, True, False], dtype=bool)
    rl_tid = np.array([True, True, True, False, False], dtype=bool)

    p_out, rl_eff = apply_v14_safe_tid_rail(p, rd_base, rl_base, rd_tid, rl_tid, p_min_live=0.45)
    # idx 0: TicketId live blocked when p=0.25 < 0.45
    assert not rl_eff[0] and np.isclose(p_out[0], 0.25)
    # idx 1: TicketId live allowed when p=0.45 >= 0.45
    assert rl_eff[1] and p_out[1] >= 0.90
    # idx 2: authoritative rl_base preserved regardless of p
    assert rl_eff[2] and p_out[2] >= 0.90
    # idx 3: rd_tid enforced even when p=0.80
    assert not rl_eff[3] and p_out[3] <= 0.10
    # idx 4: unchanged
    assert not rl_eff[4] and np.isclose(p_out[4], 0.25)




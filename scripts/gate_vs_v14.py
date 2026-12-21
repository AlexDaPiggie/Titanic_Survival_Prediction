"""Gate candidates against v14 with one consistent OOF/test pipeline.

v14 OOF and test both use the same weights, rails and gates. Candidates rebuild
Chris Deotte's published WCG + XGBoost method (kernel
cdeotte/titanic-wcg-xgboost-0-84688) with group labels taken from train folds
only. For each candidate we report the win rate on OOF rows where it disagrees
with v14 and the expected gain on the rows it flips in test.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeRegressor
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from titanic.config import REPORTS, SEED
from titanic.data import load_raw
from titanic.evaluate import SPLIT3_PLAN
from titanic.features import build_frames
from titanic.swarm import pool_predictions
from titanic.v6_pipeline import build_v6_views
from titanic.v7_mega import V7_FOREST6_MODELS, apply_v7_subgroup_gate
from titanic.v12_deotte_v7 import apply_v14_safe_tid_rail


def v14_predictions(X, y, X_test, extra=None, share=0.0):
    """Return (oof 0/1 of shape (reps, 891), test 0/1) for v14, built one way.

    Args:
        extra: optional (oof probabilities, test probabilities) of another model.
        share: its weight in a logit average with the v14 pool, before rails.
    """
    b7 = np.load(REPORTS / "modal_v7_bundle.npz")
    b12 = np.load(REPORTS / "modal_v12_bundle.npz")
    summary = json.loads((REPORTS / "modal_v14_summary.json").read_text())
    w = np.array([summary["weights"][m] for m in V7_FOREST6_MODELS])
    mode = summary["mode"]
    p3 = np.stack([b7[f"oof3__{m}"] for m in V7_FOREST6_MODELS])
    pte = np.stack([b7[f"test__{m}"] for m in V7_FOREST6_MODELS])

    oof = np.zeros((SPLIT3_PLAN.n_repeats, len(X)), dtype=int)
    for rep, tr, va in SPLIT3_PLAN.splits(X, y):
        rd, rl = build_v6_views(X.iloc[tr], y[tr], X.iloc[va], p_drop=0.0)[10:12]
        p = pool_predictions(p3[:, rep, :], w, mode=mode)[va]
        if extra is not None:
            p = mix(p, extra[0][rep, va], share)
        p, rl_eff = apply_v14_safe_tid_rail(
            p, rd, rl, b12["rd_oof"][rep, va], b12["rl_oof"][rep, va], p_min_live=0.45
        )
        oof[rep, va] = apply_v7_subgroup_gate(p, X.iloc[va], rl_eff, 0.58, 0.58)

    rd, rl = build_v6_views(X, y, X_test, p_drop=0.0)[10:12]
    p = pool_predictions(pte, w, mode=mode)
    if extra is not None:
        p = mix(p, extra[1], share)
    p, rl_eff = apply_v14_safe_tid_rail(
        p, rd, rl, b12["rd_te"], b12["rl_te"], p_min_live=0.45
    )
    return oof, apply_v7_subgroup_gate(p, X_test, rl_eff, 0.58, 0.58)


def mix(p, q, share):
    """Logit average of two probability vectors."""
    q = np.clip(q, 1e-4, 1 - 1e-4)
    return expit((1 - share) * logit(np.clip(p, 1e-4, 1 - 1e-4)) + share * logit(q))


def deotte_table(raw_tr, raw_te):
    """Target-free features of the notebook, on train + test rows."""
    d = pd.concat([raw_tr.drop(columns="Survived"), raw_te], ignore_index=True)
    d["Title"] = "man"
    d.loc[d["Name"].str.contains("Master"), "Title"] = "boy"
    d.loc[d["Sex"] == "female", "Title"] = "woman"
    d["Embarked"] = d["Embarked"].fillna("")

    code = d["Title"].map({"man": 0, "boy": 1, "woman": 2})
    feats = np.column_stack([code, d["Pclass"], d["SibSp"], d["Parch"]])
    known = d["Age"].notna().to_numpy()
    tree = DecisionTreeRegressor(max_depth=5, min_samples_leaf=7, random_state=SEED)
    tree.fit(feats[known], d["Age"][known])
    d.loc[~known, "Age"] = tree.predict(feats[~known])
    med = d.groupby(["Pclass", "Embarked"])["Fare"].transform("median")
    d["Fare"] = d["Fare"].fillna(med)

    d["FamilySize"] = d["SibSp"] + d["Parch"] + 1
    d["FareAdj"] = d["Fare"] / d.groupby("Ticket")["Ticket"].transform("count")

    stem = d["Ticket"].str[:-1] + "X"
    fare = d["Fare"].round(4).astype(str)
    surname = d["Name"].str.split(",").str[0]
    pc = d["Pclass"].astype(str)
    gid = (surname + "-" + pc + "-" + stem + "-" + fare + "-" + d["Embarked"]).to_numpy()
    tid = (pc + "-" + stem + "-" + fare + "-" + d["Embarked"]).to_numpy()
    man = (d["Title"] == "man").to_numpy()
    gid[man] = "noGroup"
    counts = pd.Series(gid).map(pd.Series(gid).value_counts()).to_numpy()
    gid[counts <= 1] = "noGroup"
    for i in np.where(~man & (gid == "noGroup"))[0]:
        gid[i] = gid[np.where(tid == tid[i])[0][0]]
    d["GroupId"] = gid
    return d


def xgb_live_proba(train_x, train_y, pred_x):
    """The notebook's two-feature XGBoost."""
    model = XGBClassifier(
        n_estimators=500, max_depth=5, learning_rate=0.1, min_child_weight=1,
        eval_metric="error", random_state=SEED, n_jobs=4,
    )
    model.fit(train_x, train_y)
    return model.predict_proba(pred_x)[:, 1]


def deotte_fold(d, tr, y_tr, un):
    """Predict rows `un` with labels of rows `tr` only.

    Returns:
        (wcg_only, die_solo_females, live_males): the WCG + gender 0/1
        prediction for `un`, and boolean masks of the two XGBoost overrides.
    """
    title = d["Title"].to_numpy()
    gid = d["GroupId"].to_numpy()
    pclass = d["Pclass"].to_numpy()
    rate = pd.Series(y_tr).groupby(gid[tr]).mean().to_dict()
    # Ungrouped rows are not missing in the notebook: they carry a fractional rate.
    surv = np.array([0.5 if g == "noGroup" else rate.get(g, np.nan) for g in gid[un]])
    in_wcg = (surv == 0) | (surv == 1)
    filled = np.where(np.isnan(surv), np.where(pclass[un] == 3, 0.0, 1.0), surv)
    wcg = (title[un] == "woman").astype(int)
    wcg[(title[un] == "woman") & (filled == 0)] = 0
    wcg[(title[un] == "boy") & (filled == 1)] = 1

    x1 = (d["FareAdj"] / 10).to_numpy()
    solo = (title == "woman") & (d["FamilySize"] == 1).to_numpy()
    fx = np.column_stack([x1, d["Age"] / 15])
    die = np.zeros(len(un), dtype=bool)
    target = solo[un] & ~in_wcg
    p = xgb_live_proba(fx[tr][solo[tr]], y_tr[solo[tr]], fx[un][target])
    die[target] = p <= 0.08

    man = title == "man"
    mx = np.column_stack([x1, d["FamilySize"] + d["Age"] / 70])
    live = np.zeros(len(un), dtype=bool)
    p = xgb_live_proba(mx[tr][man[tr]], y_tr[man[tr]], mx[un][man[un]])
    live[man[un]] = p >= 0.90
    return wcg, die, live


def swarm():
    """Diverse small models, averaged (soft vote)."""
    s = StandardScaler
    return [
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03,
                      min_child_weight=3, random_state=SEED, n_jobs=4),
        RandomForestClassifier(300, min_samples_leaf=5, random_state=SEED, n_jobs=4),
        ExtraTreesClassifier(300, min_samples_leaf=5, random_state=SEED, n_jobs=4),
        make_pipeline(s(), KNeighborsClassifier(11)),
        make_pipeline(s(), SVC(C=1.0, probability=True, random_state=SEED)),
        make_pipeline(s(), PolynomialFeatures(2), LogisticRegression(C=0.5, max_iter=2000)),
        make_pipeline(s(), GaussianNB()),
    ]


def swarm_proba(train_x, train_y, pred_x):
    """Mean survival probability of the swarm."""
    return np.mean([m.fit(train_x, train_y).predict_proba(pred_x)[:, 1] for m in swarm()], axis=0)


def pick_threshold(x, y, grid, live):
    """Threshold with the best net gain over "all live" / "all die" on inner OOF."""
    p = np.zeros(len(y))
    for a, b in StratifiedKFold(5, shuffle=True, random_state=SEED).split(x, y):
        p[b] = swarm_proba(x[a], y[a], x[b])
    if live:
        gain = [((p >= t) & (y == 1)).sum() - ((p >= t) & (y == 0)).sum() for t in grid]
    else:
        gain = [((p <= t) & (y == 0)).sum() - ((p <= t) & (y == 1)).sum() for t in grid]
    best = int(np.argmax(gain))
    return grid[best] if gain[best] > 0 else None


def swarm_fold(d, tr, y_tr, un):
    """Swarm versions of the two overrides: (die_solo_females, live_men_12)."""
    title, pclass = d["Title"].to_numpy(), d["Pclass"].to_numpy()
    feats = np.column_stack([
        d["FareAdj"] / 10, d["Age"] / 15, d["Pclass"], d["FamilySize"],
        d["Embarked"] == "S", d["Cabin"].notna(),
    ]).astype(float)
    out = []
    for mask, grid, live in (
        ((title == "woman") & (d["FamilySize"] == 1).to_numpy(), np.arange(0.10, 0.50, 0.05), False),
        ((title == "man") & (pclass < 3), np.arange(0.50, 0.95, 0.05), True),
    ):
        hit = np.zeros(len(un), dtype=bool)
        fx, fy = feats[tr][mask[tr]], y_tr[mask[tr]]
        t = pick_threshold(fx, fy, grid, live)
        if t is not None and mask[un].any():
            p = swarm_proba(fx, fy, feats[un][mask[un]])
            hit[mask[un]] = p >= t if live else p <= t
        out.append(hit)
    return out


def candidates(base, wcg, die, live, sw_die, sw_live):
    """All candidate predictions built from one fold (or the test set)."""
    full = wcg.copy()
    full[die] = 0
    full[live] = 1
    females = wcg.copy()
    females[die] = 0
    return {
        "deotte_wcg_xgb": full,
        "deotte_wcg_fem": females,
        "v14+fem_die": np.where(die, 0, base),
        "v14+male_live": np.where(live, 1, base),
        "v14+both": np.where(die, 0, np.where(live, 1, base)),
        "v14+swarm_fem_die": np.where(sw_die, 0, base),
        "v14+swarm_male_live": np.where(sw_live, 1, base),
        "v14+fem_die_both_agree": np.where(die & sw_die, 0, base),
    }


def segments(d, rows):
    """Segment label per row."""
    sex = d["Title"].to_numpy()[rows]
    pc = np.where(d["Pclass"].to_numpy()[rows] == 3, "3", "12")
    return np.array([f"{s}{p}" for s, p in zip(sex, pc)])


def main():
    raw_tr, raw_te = load_raw()
    X, y_s, X_test = build_frames(raw_tr, raw_te)
    y = y_s.to_numpy().astype(int)
    d = deotte_table(raw_tr, raw_te)
    n, reps = len(y), SPLIT3_PLAN.n_repeats
    base_oof, base_test = v14_predictions(X, y, X_test)

    oofs = {}
    for rep, tr, va in SPLIT3_PLAN.splits(X, y):
        preds = candidates(
            base_oof[rep, va], *deotte_fold(d, tr, y[tr], va), *swarm_fold(d, tr, y[tr], va)
        )
        for name, p in preds.items():
            oofs.setdefault(name, np.zeros((reps, n), dtype=int))[rep, va] = p
    test_rows = np.arange(n, n + len(raw_te))
    tests = candidates(
        base_test,
        *deotte_fold(d, np.arange(n), y, test_rows),
        *swarm_fold(d, np.arange(n), y, test_rows),
    )

    seg_tr = segments(d, np.arange(n))
    seg_te = segments(d, test_rows)
    print(f"v14 OOF acc {(base_oof == y).mean():.5f} | test pos {base_test.sum()}")
    for s in np.unique(seg_tr):
        m = seg_tr == s
        err = (base_oof[:, m] != y[m]).mean()
        print(
            f"  {s:8s} train n={m.sum():3d} err={err:.3f} | test n={(seg_te == s).sum():3d} "
            f"pred live={base_test[seg_te == s].sum():3d} exp errors={err * (seg_te == s).sum():.1f}"
        )

    tab_file = REPORTS / "modal_v16_bundle.npz"
    if tab_file.exists():
        z = np.load(tab_file)
        for name, share in (("v14+tabicl_half", 0.5), ("tabicl_with_rails", 1.0)):
            oofs[name], tests[name] = v14_predictions(X, y, X_test, (z["oof"], z["test"]), share)

    rng = np.random.default_rng(SEED)
    boot = rng.integers(0, n, size=(4000, n))
    for name, oof in oofs.items():
        diff = oof != base_oof
        right = (oof == y) & diff
        rows = diff.any(axis=0).sum()
        win = right.sum() / max(diff.sum(), 1)
        row_delta = (oof == y).mean(axis=0) - (base_oof == y).mean(axis=0)
        p_better = (row_delta[boot].mean(axis=1) > 0).mean()
        flips = np.where(tests[name] != base_test)[0]
        print(
            f"\n{name}: OOF acc {(oof == y).mean():.5f} | OOF disagree rows={rows} "
            f"per rep={diff.sum() / reps:.1f} win={win:.3f} P_better={p_better:.3f} | "
            f"test flips={len(flips)} exp gain={len(flips) * (2 * win - 1):+.1f} "
            f"pos={tests[name].sum()}"
        )
        gain = len(flips) * (2 * win - 1)
        cv_rate, te_rate = diff.mean(), len(flips) / len(tests[name])
        passed = (
            gain >= 3 and p_better >= 0.9 and rows >= 15
            and cv_rate > 0 and te_rate / cv_rate <= 1.5
        )
        print(f"    flip rate cv={cv_rate:.4f} test={te_rate:.4f} | GATE {'PASS' if passed else 'FAIL'}")
        for s in np.unique(seg_te[flips]) if len(flips) else []:
            m = seg_tr == s
            sd = diff[:, m]
            sw = right[:, m].sum() / sd.sum() if sd.sum() else float("nan")
            f = flips[seg_te[flips] == s]
            print(
                f"    {s:8s} test flips={len(f):2d} (->live {tests[name][f].sum()}) "
                f"OOF win={sw:.3f} on {sd.sum() / reps:.1f} rows/rep"
            )

    out = REPORTS / "gate_vs_v14.npz"
    np.savez_compressed(out, base_test=base_test, **{f"test__{k}": v for k, v in tests.items()})
    sub = pd.read_csv(ROOT / "submissions" / "v14_forest6_tid_safe_20261219-1718.csv")
    print(f"\nrebuilt v14 test vs submitted file: {(sub['Survived'].to_numpy() != base_test).sum()} diffs")


if __name__ == "__main__":
    main()

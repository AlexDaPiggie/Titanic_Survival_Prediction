"""Command line entry point.

Examples:
    titanic cv                          # all fast models, logged to reports/runs.csv
    titanic cv logreg wcg_rule --note "baseline"
    titanic compare logreg wcg_rule     # paired test, latest run of each
    titanic segments wcg_rule           # OOF accuracy by title x class
    titanic coverage                    # test segments CV cannot judge
    titanic runs                        # the log
    titanic tune hgb --trials 40
    titanic submit wcg_rule
"""

import argparse
from datetime import datetime

import pandas as pd

from titanic.config import ID, SUBMISSIONS, TARGET
from titanic.data import load_raw
from titanic.features import build_frames
from titanic.models import MODEL_NAMES, build_model, load_params

SLOW = {"stack", "stack_wcg"}


def _data():
    return build_frames(*load_raw())


def cmd_cv(args):
    from titanic.evaluate import leaderboard, run_cv, summarize
    from titanic.runs import save_run

    X, y, _ = _data()
    names = args.models or [m for m in MODEL_NAMES if m not in SLOW]
    results = []
    for name in names:
        res = run_cv(build_model(name), X, y, name=name)
        m = summarize(res, y, X["group_id"])
        run_id = save_run(res, params=load_params(name.removesuffix("_wcg")), note=args.note)
        print(f"{name:<16} acc {m['acc']:.4f} (se {m['acc_se']:.4f})  "
              f"logloss {m['logloss']:.4f}  {m['seconds']:.0f}s  -> {run_id}")
        results.append(res)
    cols = ["model", "acc", "acc_se", "acc_split_sd", "logloss", "brier", "auc", "pred_rate"]
    print("\n" + leaderboard(results, y, X["group_id"])[cols]
          .to_string(index=False, float_format="%.4f"))


def cmd_compare(args):
    from titanic.evaluate import compare
    from titanic.runs import load_run

    X, y, _ = _data()
    a, b = load_run(args.a), load_run(args.b)
    c = compare(a, b, y, X["group_id"])
    print(f"{c['a']} - {c['b']}")
    print(f"  accuracy diff  {c['acc_diff']:+.4f}  95% CI [{c['ci_low']:+.4f}, {c['ci_high']:+.4f}]"
          f"  P({c['a']} better) {c['p_a_better']:.2f}")
    lo, hi = c["logloss_ci"]
    print(f"  logloss diff   {c['logloss_diff']:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (negative = a better)")
    print(f"  rows they disagree on: {c['rows_disagree']}  "
          f"(a right {c['a_right_when_disagree']:.1f}, b right {c['b_right_when_disagree']:.1f}, "
          f"averaged over repeats)")


def cmd_segments(args):
    from titanic.evaluate import segments
    from titanic.runs import load_run

    X, y, _ = _data()
    print(segments(load_run(args.run), y, X).to_string())


def cmd_coverage(args):
    from titanic.evaluate import group_coverage

    X, y, X_test = _data()
    print(group_coverage(X, y, X_test).to_string())


def cmd_runs(args):
    from titanic.runs import load_log

    log = load_log()
    cols = ["run_id", "git", "dirty", "acc", "acc_se", "logloss", "note"]
    print(log[cols].tail(args.last).to_string(index=False) if len(log) else "no runs yet")


def cmd_tune(args):
    from titanic.tune import tune

    X, y, _ = _data()
    study = tune(args.model, X, y, n_trials=args.trials, timeout=args.timeout)
    best = study.best_trial
    print(f"best logloss {best.value:.4f}  acc {best.user_attrs.get('acc', float('nan')):.4f}")
    print(best.params)
    print(f"now evaluate on the main plan: titanic cv {args.model} --note tuned")


def cmd_ship_cv(args):
    from titanic.evaluate import DEFAULT_PLAN, SPLIT3_PLAN, run_cv, run_group_cv, ship_cv_score, summarize

    X, y, _ = _data()
    est = build_model(args.model)
    r10 = run_cv(est, X, y, plan=DEFAULT_PLAN, name=args.model)
    m10 = summarize(r10, y, X["group_id"])
    r3 = run_cv(est, X, y, plan=SPLIT3_PLAN, name=f"{args.model}_3f")
    m3 = summarize(r3, y, X["group_id"])
    g_acc, g_ll, g_oof = run_group_cv(est, X, y)
    sc = ship_cv_score(r10.oof, g_oof, X, y)
    print(f"{args.model}")
    print(f"  ShipCV   {sc['ship_cv']:.5f}  (KnownGrp {sc['known_grp_acc']:.5f}, SGKF10 {sc['sgkf10_acc']:.5f})")
    print(f"  CV 10x5  {m10['acc']:.5f}  (se {m10['acc_se']:.5f}, logloss {m10['logloss']:.5f})")
    print(f"  CV 3x15  {m3['acc']:.5f}  (logloss {m3['logloss']:.5f})")
    print(f"  SGKF10   {g_acc:.5f}  (logloss {g_ll:.5f})")


def cmd_submit(args):
    import numpy as np
    from titanic.config import REPORTS

    X, y, X_test = _data()
    bundle_v14 = REPORTS / "modal_v14_bundle.npz"
    bundle_v13 = REPORTS / "modal_v13_bundle.npz"
    bundle_v12 = REPORTS / "modal_v12_bundle.npz"
    bundle_v11 = REPORTS / "modal_v11_bundle.npz"
    bundle_v10 = REPORTS / "modal_v10_bundle.npz"
    bundle_v9 = REPORTS / "modal_v9_bundle.npz"
    bundle_v8 = REPORTS / "modal_v8_bundle.npz"
    bundle_v7 = REPORTS / "modal_v7_bundle.npz"
    bundle_v6 = REPORTS / "modal_v6_bundle.npz"
    bundle_v5 = REPORTS / "modal_v5_bundle.npz"
    bundle_v4 = REPORTS / "modal_v4_bundle.npz"
    bundle_path = REPORTS / "modal_bundle.npz"
    if args.model.startswith("v14_") and bundle_v14.exists():
        bundle = np.load(bundle_v14)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v14}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v13_") and bundle_v13.exists():
        bundle = np.load(bundle_v13)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v13}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v12_") and bundle_v12.exists():
        bundle = np.load(bundle_v12)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v12}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v11_") and bundle_v11.exists():
        bundle = np.load(bundle_v11)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v11}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v10_") and bundle_v10.exists():
        bundle = np.load(bundle_v10)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v10}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v9_") and bundle_v9.exists():
        bundle = np.load(bundle_v9)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v9}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v8_") and bundle_v8.exists():
        bundle = np.load(bundle_v8)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v8}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v7_") and bundle_v7.exists():
        bundle = np.load(bundle_v7)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v7}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v6_") and bundle_v6.exists():
        bundle = np.load(bundle_v6)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v6}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v5_") and bundle_v5.exists():
        bundle = np.load(bundle_v5)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v5}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("v4_") and bundle_v4.exists():
        bundle = np.load(bundle_v4)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_v4}")
        pred = bundle[key].astype(int)
    elif args.model.startswith("swarm_") and bundle_path.exists():
        bundle = np.load(bundle_path)
        key = f"ens_pred__{args.model}"
        if key not in bundle:
            raise KeyError(f"{key} not found in {bundle_path}")
        pred = bundle[key].astype(int)
    else:
        model = build_model(args.model).fit(X, y)
        pred = model.predict(X_test).astype(int)
    SUBMISSIONS.mkdir(exist_ok=True)
    path = SUBMISSIONS / f"{args.model}_{datetime.now():%Y%m%d-%H%M}.csv"
    pd.DataFrame({ID: X_test[ID], TARGET: pred}).to_csv(path, index=False)
    print(f"wrote {path}  (survival rate {pred.mean():.3f}, pos={int(pred.sum())}/418)")


def main(argv=None):
    p = argparse.ArgumentParser(prog="titanic")
    sub = p.add_subparsers(dest="cmd", required=True)

    cv = sub.add_parser("cv", help="cross-validate models and log the runs")
    cv.add_argument("models", nargs="*", help=f"default: all except {sorted(SLOW)}")
    cv.add_argument("--note", default="", help="free text saved with the run")
    cv.set_defaults(func=cmd_cv)

    cp = sub.add_parser("compare", help="paired comparison of two runs")
    cp.add_argument("a", help="run id or model name (latest run)")
    cp.add_argument("b")
    cp.set_defaults(func=cmd_compare)

    sg = sub.add_parser("segments", help="OOF accuracy by title x class")
    sg.add_argument("run")
    sg.set_defaults(func=cmd_segments)

    co = sub.add_parser("coverage", help="test segments CV cannot judge (blind spots)")
    co.set_defaults(func=cmd_coverage)

    rn = sub.add_parser("runs", help="show the run log")
    rn.add_argument("--last", type=int, default=20)
    rn.set_defaults(func=cmd_runs)

    tu = sub.add_parser("tune", help="Optuna search for one model")
    tu.add_argument("model")
    tu.add_argument("--trials", type=int, default=40)
    tu.add_argument("--timeout", type=int, default=None, help="seconds")
    tu.set_defaults(func=cmd_tune)

    sc = sub.add_parser("ship-cv", help="full local ShipCV (10x5 + 3x15 + SGKF10)")
    sc.add_argument("model")
    sc.set_defaults(func=cmd_ship_cv)

    sm = sub.add_parser("submit", help="fit on all train rows, write a submission file")
    sm.add_argument("model")
    sm.set_defaults(func=cmd_submit)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

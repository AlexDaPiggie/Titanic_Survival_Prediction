"""Command line entry point.

Examples:
    titanic cv                         # leaderboard of all models
    titanic cv logreg wcg_rule catboost
    titanic tune hgb --trials 40
    titanic submit stack_wcg
"""

import argparse
from datetime import datetime

import pandas as pd

from titanic.config import ID, REPORTS, SUBMISSIONS, TARGET
from titanic.data import load_raw
from titanic.evaluate import leaderboard, make_cv
from titanic.features import build_frames
from titanic.models import MODEL_NAMES, build_model


def cmd_cv(args):
    X, y, _ = build_frames(*load_raw())
    table, oof = leaderboard(args.models or MODEL_NAMES, X, y,
                             make_cv(n_repeats=args.repeats))
    REPORTS.mkdir(exist_ok=True)
    table.to_csv(REPORTS / "cv_leaderboard.csv", index=False)
    oof.to_csv(REPORTS / "oof_predictions.csv", index=False)
    print("\n" + table.to_string(index=False, float_format="%.4f"))


def cmd_tune(args):
    from titanic.tune import tune

    X, y, _ = build_frames(*load_raw())
    study = tune(args.model, X, y, n_trials=args.trials, timeout=args.timeout)
    best = study.best_trial
    print(f"best logloss {best.value:.4f}  acc {best.user_attrs.get('acc', float('nan')):.4f}")
    print(best.params)


def cmd_submit(args):
    train, test = load_raw()
    X, y, X_test = build_frames(train, test)
    model = build_model(args.model).fit(X, y)
    pred = model.predict(X_test).astype(int)
    SUBMISSIONS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M")
    path = SUBMISSIONS / f"{args.model}_{stamp}.csv"
    pd.DataFrame({ID: X_test[ID], TARGET: pred}).to_csv(path, index=False)
    print(f"wrote {path}  (survival rate {pred.mean():.3f})")


def main(argv=None):
    p = argparse.ArgumentParser(prog="titanic")
    sub = p.add_subparsers(dest="cmd", required=True)

    cv = sub.add_parser("cv", help="cross-validate models")
    cv.add_argument("models", nargs="*", help=f"default: all of {MODEL_NAMES}")
    cv.add_argument("--repeats", type=int, default=3)
    cv.set_defaults(func=cmd_cv)

    tu = sub.add_parser("tune", help="Optuna search for one model")
    tu.add_argument("model")
    tu.add_argument("--trials", type=int, default=40)
    tu.add_argument("--timeout", type=int, default=None, help="seconds")
    tu.set_defaults(func=cmd_tune)

    sm = sub.add_parser("submit", help="fit on all train rows, write a submission")
    sm.add_argument("model")
    sm.set_defaults(func=cmd_submit)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()

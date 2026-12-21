"""Optuna tuning with one honest objective: mean CV log loss.

Log loss is used instead of accuracy because on 891 rows accuracy moves in
steps of ~0.1% per passenger and is too noisy to steer a search. Accuracy is
still reported. Nothing here looks at the test set.
"""

import json

import numpy as np
import optuna
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss

from titanic.config import PARAMS_DIR, SEED
from titanic.evaluate import TUNING_PLAN
from titanic.models import build_model


def _space(name, t):
    """Search space per model. Ranges lean small/regularised for tiny data."""
    if name in ("logreg", "logreg_compact"):
        return {"C": t.suggest_float("C", 1e-3, 10, log=True)}
    if name == "svc":
        return {"C": t.suggest_float("C", 0.05, 20, log=True),
                "gamma": t.suggest_float("gamma", 1e-3, 1, log=True)}
    if name == "knn":
        return {"n_neighbors": t.suggest_int("n_neighbors", 5, 40),
                "weights": t.suggest_categorical("weights", ["uniform", "distance"])}
    if name in ("rf", "extra_trees"):
        return {"n_estimators": 400,
                "max_depth": t.suggest_int("max_depth", 3, 10),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 1, 12),
                "max_features": t.suggest_float("max_features", 0.2, 0.8)}
    if name == "hgb":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "max_depth": t.suggest_int("max_depth", 2, 6),
                "max_iter": t.suggest_int("max_iter", 50, 400),
                "min_samples_leaf": t.suggest_int("min_samples_leaf", 5, 40),
                "l2_regularization": t.suggest_float("l2_regularization", 1e-3, 10, log=True)}
    if name == "lgbm":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": t.suggest_int("n_estimators", 50, 500),
                "num_leaves": t.suggest_int("num_leaves", 4, 32),
                "min_child_samples": t.suggest_int("min_child_samples", 5, 50),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "xgb":
        return {"learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "n_estimators": t.suggest_int("n_estimators", 50, 500),
                "max_depth": t.suggest_int("max_depth", 2, 6),
                "min_child_weight": t.suggest_float("min_child_weight", 0.5, 10, log=True),
                "reg_lambda": t.suggest_float("reg_lambda", 1e-3, 10, log=True)}
    if name == "catboost":
        return {"iterations": t.suggest_int("iterations", 100, 800),
                "learning_rate": t.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "depth": t.suggest_int("depth", 2, 7),
                "l2_leaf_reg": t.suggest_float("l2_leaf_reg", 1, 20, log=True)}
    raise ValueError(f"no search space for {name!r}")


def tune(name, X, y, n_trials=40, timeout=None, save=True):
    """Search params for registry model `name` and save the best to JSON.

    Args:
        name: registry name with a search space in `_space`.
        X, y: training data (base features).
        n_trials: Optuna trials. Each trial = 20 fits (TUNING_PLAN, which uses
            different splits from the evaluation plan to avoid selection bias).
        timeout: optional wall-clock cap in seconds.
        save: write reports/params/<name>.json.

    Returns:
        The finished optuna Study.
    """
    y = np.asarray(y)
    splits = [(tr, va) for _, tr, va in TUNING_PLAN.splits(X, y)]

    def objective(trial):
        model = build_model(name, params=_space(name, trial))
        losses, accs = [], []
        for step, (tr, va) in enumerate(splits):
            m = clone(model).fit(X.iloc[tr], y[tr])
            p = np.clip(m.predict_proba(X.iloc[va])[:, 1], 1e-6, 1 - 1e-6)
            losses.append(log_loss(y[va], p, labels=[0, 1]))
            accs.append(accuracy_score(y[va], p >= 0.5))
            trial.report(float(np.mean(losses)), step)
            if trial.should_prune():
                raise optuna.TrialPruned()
        trial.set_user_attr("acc", float(np.mean(accs)))
        return float(np.mean(losses))

    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8, n_warmup_steps=8),
        study_name=name,
    )
    study.optimize(objective, n_trials=n_trials, timeout=timeout)
    if save:
        PARAMS_DIR.mkdir(parents=True, exist_ok=True)
        best = {**_fixed_params(name), **study.best_params}
        (PARAMS_DIR / f"{name}.json").write_text(json.dumps(best, indent=2))
    return study


def _fixed_params(name):
    """Non-searched values that `_space` sets, so the saved file is complete."""
    return {"n_estimators": 400} if name in ("rf", "extra_trees") else {}

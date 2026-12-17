"""Model registry: every model is a full pipeline from base features to label.

`build_model(name)` returns an unfitted sklearn estimator. Tuned parameters in
reports/params/<name>.json (written by `titanic tune`) override the defaults.
"""

import json

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import (ExtraTreesClassifier, HistGradientBoostingClassifier,
                              RandomForestClassifier, StackingClassifier)
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC

from titanic.config import PARAMS_DIR, SEED
from titanic.encoders import AgeImputer, GroupSurvivalEncoder, make_preprocessor


class WCGRule(ClassifierMixin, BaseEstimator):
    """Hand rule, no learning: women live and men die, except by group fate.

    A woman whose whole women/boys group died is predicted to die; a boy whose
    whole women/boys group survived is predicted to live. Needs the columns
    added by GroupSurvivalEncoder.

    Args:
        use_groups: False gives the plain gender baseline.
        confidence: probability given to the predicted class.
    """

    def __init__(self, use_groups=True, confidence=0.9):
        self.use_groups = use_groups
        self.confidence = confidence

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        live = X["is_female"].to_numpy() == 1
        if self.use_groups:
            live &= X["wcg_all_died"].to_numpy() == 0
            live |= (X["is_boy"].to_numpy() == 1) & (X["wcg_all_survived"].to_numpy() == 1)
        p = np.where(live, self.confidence, 1 - self.confidence)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class WCGOverride(ClassifierMixin, BaseEstimator):
    """Any model, with the WCG rule forced on women and boys whose group is unanimous.

    Args:
        estimator: model pipeline used for everyone the rule does not cover.
        confidence: probability set where the rule fires.
    """

    def __init__(self, estimator, confidence=0.95):
        self.estimator = estimator
        self.confidence = confidence

    def fit(self, X, y):
        self.est_ = clone(self.estimator).fit(X, y)
        self.enc_ = Pipeline([("age", AgeImputer()), ("grp", GroupSurvivalEncoder())])
        self.enc_.fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.est_.predict_proba(X)[:, 1].copy()
        f = self.enc_.transform(X)
        die = (f["is_female"] == 1).to_numpy() & (f["wcg_all_died"] == 1).to_numpy()
        live = (f["is_boy"] == 1).to_numpy() & (f["wcg_all_survived"] == 1).to_numpy()
        p[die] = 1 - self.confidence
        p[live] = self.confidence
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def _pipe(clf, feature_set="full", scale=False):
    return Pipeline([
        ("age", AgeImputer()),
        ("grp", GroupSurvivalEncoder()),
        ("prep", make_preprocessor(feature_set, scale)),
        ("clf", clf),
    ])


def _lazy(module, cls):
    """Import optional libraries only when their model is built."""
    def get():
        import importlib
        return getattr(importlib.import_module(module), cls)
    return get


def _fixed(cls):
    return lambda: cls


# name -> (class getter, default params, feature_set, scale)
CLASSIFIERS = {
    "logreg": (_fixed(LogisticRegression), dict(C=0.5, max_iter=2000), "full", True),
    "logreg_compact": (_fixed(LogisticRegression), dict(C=0.5, max_iter=2000),
                       "compact", True),
    "svc": (_fixed(SVC), dict(C=1.0, gamma="scale", probability=True, random_state=SEED),
            "full", True),
    "knn": (_fixed(KNeighborsClassifier), dict(n_neighbors=15), "compact", True),
    "rf": (_fixed(RandomForestClassifier),
           dict(n_estimators=500, max_depth=6, min_samples_leaf=3, max_features="sqrt",
                random_state=SEED, n_jobs=2), "full", False),
    "extra_trees": (_fixed(ExtraTreesClassifier),
                    dict(n_estimators=500, max_depth=7, min_samples_leaf=3,
                         random_state=SEED, n_jobs=2), "full", False),
    "hgb": (_fixed(HistGradientBoostingClassifier),
            dict(learning_rate=0.05, max_depth=3, max_iter=200, l2_regularization=1.0,
                 random_state=SEED), "full", False),
    "lgbm": (_lazy("lightgbm", "LGBMClassifier"),
             dict(n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
                  subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                  random_state=SEED, verbose=-1, n_jobs=2), "full", False),
    "xgb": (_lazy("xgboost", "XGBClassifier"),
            dict(n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
                 colsample_bytree=0.8, random_state=SEED, n_jobs=2), "full", False),
    "catboost": (_lazy("catboost", "CatBoostClassifier"),
                 dict(iterations=500, learning_rate=0.03, depth=4, random_seed=SEED,
                      verbose=False, allow_writing_files=False, thread_count=2),
                 "full", False),
}

RULES = {
    "gender_rule": lambda: Pipeline([("age", AgeImputer()), ("grp", GroupSurvivalEncoder()),
                                     ("clf", WCGRule(use_groups=False))]),
    "wcg_rule": lambda: Pipeline([("age", AgeImputer()), ("grp", GroupSurvivalEncoder()),
                                  ("clf", WCGRule())]),
}

STACK_BASE = ["logreg", "svc", "rf", "hgb"]
MODEL_NAMES = [*RULES, *CLASSIFIERS, "stack", "stack_wcg"]


def load_params(name):
    """Tuned params for `name`, or {} if it was never tuned."""
    path = PARAMS_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def build_model(name, params=None):
    """Return an unfitted pipeline for model `name`.

    Args:
        name: one of MODEL_NAMES. A "_wcg" suffix on any classifier name wraps
            it in WCGOverride (e.g. "catboost_wcg").
        params: classifier params; defaults to the tuned params file.
    """
    if name in RULES:
        return RULES[name]()
    if name.endswith("_wcg"):
        return WCGOverride(build_model(name[: -len("_wcg")], params))
    if name == "stack":
        return StackingClassifier(
            estimators=[(n, build_model(n)) for n in STACK_BASE],
            final_estimator=LogisticRegression(C=1.0),
            cv=5, stack_method="predict_proba",
        )
    get_cls, defaults, feature_set, scale = CLASSIFIERS[name]
    params = {**defaults, **(load_params(name) if params is None else params)}
    return _pipe(get_cls()(**params), feature_set, scale)

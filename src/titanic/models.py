"""Model registry: every model is a full pipeline from base features to label.

`build_model(name)` returns an unfitted sklearn estimator. Tuned parameters in
reports/params/<name>.json (written by `titanic tune`) override the defaults.
"""

import json

import numpy as np
from scipy.special import logit
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (
    ExtraTreesClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
    StackingClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import SplineTransformer
from sklearn.svm import SVC

from titanic.config import PARAMS_DIR, SEED
from titanic.encoders import (
    AgeImputer,
    AllMemberGroupEncoder,
    FamilyTicketSurvivalEncoder,
    GroupDropoutTransformer,
    GroupSurvivalEncoder,
    KinEncoder,
    QuantileBinner,
    make_preprocessor,
)


class WCGRule(ClassifierMixin, BaseEstimator):
    """Hand rule, no learning: women live and men die, except by group fate.

    A woman whose whole women/boys group died is predicted to die; a boy whose
    whole women/boys group survived is predicted to live. 1st/2nd-class boys
    (12/12 survived in train) default to survive unless wcg_all_died == 1.
    """

    def __init__(self, use_groups=True, use_kin=False, confidence=0.9):
        self.use_groups = use_groups
        self.use_kin = use_kin
        self.confidence = confidence

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        is_female = X["is_female"].to_numpy() == 1
        is_boy = X["is_boy"].to_numpy() == 1
        pclass = X["Pclass"].to_numpy()
        live = is_female.copy()
        if self.use_groups:
            wcg_dead = X["wcg_all_died"].to_numpy() == 1
            wcg_live = X["wcg_all_survived"].to_numpy() == 1
            live |= is_boy & (pclass <= 2)
            live &= ~wcg_dead
            live |= is_boy & wcg_live
        if self.use_kin:
            kin_dead = X["kin_men_died"].to_numpy() >= 1
            kin_none_lived = X["kin_men_lived"].to_numpy() == 0
            all_dead = X["all_grp_all_died"].to_numpy() == 1 if "all_grp_all_died" in X.columns else np.zeros(len(X), dtype=bool)
            dead_male_kin = (kin_dead & kin_none_lived) | all_dead
            no_wcg = X["wcg_n"].to_numpy() == 0
            live &= ~(is_female & no_wcg & (pclass == 3) & dead_male_kin)
            live &= ~(is_boy & no_wcg & (pclass == 3) & dead_male_kin)
        p = np.where(live, self.confidence, 1.0 - self.confidence)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class WCGOverride(ClassifierMixin, BaseEstimator):
    """Wrap any model with symmetric WCG + dead-kin unanimity safety rails."""

    def __init__(self, estimator, confidence=0.95):
        self.estimator = estimator
        self.confidence = confidence

    def fit(self, X, y):
        self.est_ = clone(self.estimator).fit(X, y)
        self.enc_ = Pipeline([
            ("age", AgeImputer()),
            ("grp", GroupSurvivalEncoder()),
            ("all_grp", AllMemberGroupEncoder()),
            ("kin", KinEncoder()),
        ])
        self.enc_.fit(X, y)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        p = self.est_.predict_proba(X)[:, 1].copy()
        f = self.enc_.transform(X)
        wcg_m = (f["wcg_member"] == 1).to_numpy()
        die = wcg_m & (f["wcg_all_died"] == 1).to_numpy()
        live = wcg_m & (f["wcg_all_survived"] == 1).to_numpy()
        boy12 = (f["is_boy"] == 1).to_numpy() & (f["Pclass"] <= 2).to_numpy() & ~die
        no_wcg = (f["wcg_n"] == 0).to_numpy()
        dead_kin = (f["kin_all_died"] == 1).to_numpy() | (f["all_grp_all_died"] == 1).to_numpy()
        p3_fem_dead = (f["is_female"] == 1).to_numpy() & (f["Pclass"] == 3).to_numpy() & no_wcg & dead_kin
        p3_boy_dead = (f["is_boy"] == 1).to_numpy() & (f["Pclass"] == 3).to_numpy() & no_wcg & dead_kin

        p[die] = 1.0 - self.confidence
        p[live] = self.confidence
        p[boy12] = np.maximum(p[boy12], 0.88)
        p[p3_fem_dead] = np.minimum(p[p3_fem_dead], 0.18)
        p[p3_boy_dead] = np.minimum(p[p3_boy_dead], 0.10)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class EmpiricalBayesGroupClassifier(ClassifierMixin, BaseEstimator):
    """Two-stage demographic + group-evidence log-odds calibrator."""

    def __init__(self, C=0.5, random_state=SEED):
        self.C = C
        self.random_state = random_state

    def _make_demo_models(self):
        lr = _demo_pipe(
            LogisticRegression(C=0.4, max_iter=2000),
            feature_set="demo_binned",
            scale=True,
        )
        rf = _demo_pipe(
            RandomForestClassifier(
                n_estimators=150,
                max_depth=6,
                min_samples_leaf=8,
                max_features="sqrt",
                random_state=self.random_state,
                n_jobs=1,
            ),
            feature_set="demo_binned",
            scale=False,
        )
        return lr, rf

    @staticmethod
    def _meta_matrix(z_demo, f):
        is_fem = f["is_female"].to_numpy(dtype=float)
        is_boy = f["is_boy"].to_numpy(dtype=float)
        pclass3 = (f["Pclass"].to_numpy() == 3).astype(float)
        wcg_m = f["wcg_member"].to_numpy(dtype=float)
        return np.column_stack([
            z_demo,
            f["wcg_delta"].to_numpy(dtype=float) * wcg_m,
            f["wcg_all_died"].to_numpy(dtype=float) * wcg_m,
            f["wcg_all_survived"].to_numpy(dtype=float) * wcg_m,
            f["any_grp_delta"].to_numpy(dtype=float),
            f["tkt_all_survived"].to_numpy(dtype=float),
            f["fam_all_survived"].to_numpy(dtype=float),
            f["kin_net"].to_numpy(dtype=float) * is_fem * pclass3,
            f["kin_all_died"].to_numpy(dtype=float) * is_fem * pclass3 * (f["wcg_n"].to_numpy() == 0),
            is_boy * (f["Pclass"].to_numpy() <= 2).astype(float),
        ])

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=int)
        self.classes_ = np.array([0, 1])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=self.random_state)
        oof_demo = np.zeros(len(y_arr), dtype=float)
        for tr, va in skf.split(X, y_arr):
            lr_k, rf_k = self._make_demo_models()
            lr_k.fit(X.iloc[tr], y_arr[tr])
            rf_k.fit(X.iloc[tr], y_arr[tr])
            p_va = 0.5 * lr_k.predict_proba(X.iloc[va])[:, 1] + 0.5 * rf_k.predict_proba(X.iloc[va])[:, 1]
            oof_demo[va] = logit(np.clip(p_va, 1e-4, 1.0 - 1e-4))

        self.lr_, self.rf_ = self._make_demo_models()
        self.lr_.fit(X, y_arr)
        self.rf_.fit(X, y_arr)

        self.grp_pipe_ = Pipeline([
            ("age", AgeImputer()),
            ("grp", GroupSurvivalEncoder()),
            ("all_grp", AllMemberGroupEncoder()),
            ("kin", KinEncoder()),
            ("ft", FamilyTicketSurvivalEncoder()),
        ])
        f_tr = self.grp_pipe_.fit_transform(X, y_arr)
        M_tr = self._meta_matrix(oof_demo, f_tr)
        self.meta_ = LogisticRegression(C=self.C, max_iter=2000).fit(M_tr, y_arr)
        return self

    def predict_proba(self, X):
        p_demo = 0.5 * self.lr_.predict_proba(X)[:, 1] + 0.5 * self.rf_.predict_proba(X)[:, 1]
        z_demo = logit(np.clip(p_demo, 1e-4, 1.0 - 1e-4))
        f_te = self.grp_pipe_.transform(X)
        M_te = self._meta_matrix(z_demo, f_te)
        p = np.clip(self.meta_.predict_proba(M_te)[:, 1], 1e-6, 1.0 - 1e-6)
        return np.column_stack([1.0 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class MonotonicXGBClassifier(ClassifierMixin, BaseEstimator):
    """XGBClassifier wrapper that attaches monotonic constraints by column name."""

    def __init__(self, **xgb_params):
        self.xgb_params = xgb_params

    def get_params(self, deep=True):
        return dict(self.xgb_params)

    def set_params(self, **params):
        self.xgb_params.update(params)
        return self

    def fit(self, X, y):
        from xgboost import XGBClassifier

        self.classes_ = np.array([0, 1])
        params = dict(self.xgb_params)
        if hasattr(X, "columns"):
            mono = []
            for col in X.columns:
                if col == "Pclass":
                    mono.append(-1)
                elif col == "is_female":
                    mono.append(1)
                else:
                    mono.append(0)
            params["monotone_constraints"] = tuple(mono)
        self.clf_ = XGBClassifier(**params)
        self.clf_.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.clf_.predict_proba(X)

    def predict(self, X):
        return self.clf_.predict(X)


def _demo_pipe(clf, feature_set="demo_binned", scale=False, spline=False):
    steps = [
        ("age", AgeImputer()),
        ("bin", QuantileBinner()),
        ("prep", make_preprocessor(feature_set, scale)),
    ]
    if spline:
        steps.append(("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def _pipe(clf, feature_set="full", scale=False, group_dropout=0.0, spline=False, seed=SEED):
    if feature_set.startswith("demo_"):
        return _demo_pipe(clf, feature_set=feature_set, scale=scale, spline=spline)
    steps = [
        ("age", AgeImputer()),
        ("bin", QuantileBinner()),
        ("grp", GroupSurvivalEncoder()),
        ("all_grp", AllMemberGroupEncoder()),
        ("kin", KinEncoder()),
        ("ft", FamilyTicketSurvivalEncoder()),
    ]
    if group_dropout > 0.0:
        steps.append(("gdrop", GroupDropoutTransformer(p_drop=group_dropout, random_state=seed)))
    steps.append(("prep", make_preprocessor(feature_set, scale)))
    if spline:
        steps.append(("spline", SplineTransformer(n_knots=4, degree=2, include_bias=False)))
    steps.append(("clf", clf))
    return Pipeline(steps)


def _lazy(module, cls):
    """Import optional libraries only when their model is built."""
    def get():
        import importlib
        return getattr(importlib.import_module(module), cls)
    return get


def _fixed(cls):
    return lambda: cls


# name -> (class getter, default params, feature_set, scale, group_dropout, spline)
CLASSIFIERS = {
    # Legacy v2 names preserved for compatibility
    "logreg": (_fixed(LogisticRegression), dict(C=0.5, max_iter=2000), "full", True, 0.0, False),
    "logreg_compact": (_fixed(LogisticRegression), dict(C=0.5, max_iter=2000), "compact", True, 0.0, False),
    "svc": (_fixed(SVC), dict(C=1.0, gamma="scale", probability=True, random_state=SEED), "full", True, 0.0, False),
    "knn": (_fixed(KNeighborsClassifier), dict(n_neighbors=15), "compact", True, 0.0, False),
    "rf": (
        _fixed(RandomForestClassifier),
        dict(n_estimators=500, max_depth=6, min_samples_leaf=7, max_features="sqrt", random_state=SEED, n_jobs=1),
        "full", False, 0.0, False,
    ),
    "extra_trees": (
        _fixed(ExtraTreesClassifier),
        dict(n_estimators=500, max_depth=7, min_samples_leaf=7, random_state=SEED, n_jobs=1),
        "full", False, 0.0, False,
    ),
    "hgb": (
        _fixed(HistGradientBoostingClassifier),
        dict(learning_rate=0.05, max_depth=3, max_iter=200, l2_regularization=1.0, random_state=SEED),
        "full", False, 0.0, False,
    ),
    "lgbm": (
        _lazy("lightgbm", "LGBMClassifier"),
        dict(
            n_estimators=300, learning_rate=0.03, num_leaves=8, min_child_samples=20,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
            random_state=SEED, verbose=-1, n_jobs=1,
        ),
        "full", False, 0.0, False,
    ),
    "xgb": (
        _lazy("xgboost", "XGBClassifier"),
        dict(
            n_estimators=300, learning_rate=0.03, max_depth=3, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, n_jobs=1,
        ),
        "full", False, 0.0, False,
    ),
    "catboost": (
        _lazy("catboost", "CatBoostClassifier"),
        dict(
            iterations=500, learning_rate=0.03, depth=4, random_seed=SEED,
            verbose=False, allow_writing_files=False, thread_count=1,
        ),
        "full", False, 0.0, False,
    ),
    # Stream A: 10 diverse group-blind demographic experts (zero group-target columns)
    "demo_logreg": (
        _fixed(LogisticRegression),
        dict(C=0.3, max_iter=2000),
        "demo_binned", True, 0.0, False,
    ),
    "demo_spline_lr": (
        _fixed(LogisticRegression),
        dict(C=0.25, max_iter=2000),
        "demo_full", True, 0.0, True,
    ),
    "demo_lda": (
        _fixed(LinearDiscriminantAnalysis),
        dict(solver="lsqr", shrinkage="auto"),
        "demo_binned", True, 0.0, False,
    ),
    "demo_svc": (
        _fixed(SVC),
        dict(C=1.0, gamma="scale", probability=True, random_state=SEED),
        "demo_compact", True, 0.0, False,
    ),
    "demo_rf_bin": (
        _fixed(RandomForestClassifier),
        dict(n_estimators=600, max_depth=6, min_samples_leaf=8, max_features="sqrt", random_state=SEED, n_jobs=1),
        "demo_binned", False, 0.0, False,
    ),
    "demo_et_bin": (
        _fixed(ExtraTreesClassifier),
        dict(n_estimators=600, max_depth=7, min_samples_leaf=7, max_features=0.6, random_state=SEED, n_jobs=1),
        "demo_binned", False, 0.0, False,
    ),
    "demo_hgb": (
        _fixed(HistGradientBoostingClassifier),
        dict(learning_rate=0.04, max_depth=3, max_iter=180, min_samples_leaf=18, l2_regularization=3.0, random_state=SEED),
        "demo_binned", False, 0.0, False,
    ),
    "demo_lgbm": (
        _lazy("lightgbm", "LGBMClassifier"),
        dict(
            n_estimators=240, learning_rate=0.03, num_leaves=7, min_child_samples=22,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=3.0,
            random_state=SEED, verbose=-1, n_jobs=1,
        ),
        "demo_binned", False, 0.0, False,
    ),
    "demo_xgb_mono": (
        _fixed(MonotonicXGBClassifier),
        dict(
            n_estimators=240, learning_rate=0.03, max_depth=3, min_child_weight=4.0,
            subsample=0.8, colsample_bytree=0.7, reg_lambda=3.0,
            random_state=SEED, n_jobs=1,
        ),
        "demo_binned", False, 0.0, False,
    ),
    "demo_catboost": (
        _lazy("catboost", "CatBoostClassifier"),
        dict(
            iterations=420, learning_rate=0.03, depth=4, l2_leaf_reg=6.0,
            random_seed=SEED, verbose=False, allow_writing_files=False, thread_count=1,
        ),
        "demo_binned", False, 0.0, False,
    ),
    # Stream B: Group-aware diverse frameworks with realistic p_drop=0.50 & min_samples_leaf>=7
    "logreg_full": (
        _fixed(LogisticRegression),
        dict(C=0.30, max_iter=2000),
        "full_binned", True, 0.50, False,
    ),
    "spline_lr_full": (
        _fixed(LogisticRegression),
        dict(C=0.20, max_iter=2000),
        "full", True, 0.50, True,
    ),
    "lda_full": (
        _fixed(LinearDiscriminantAnalysis),
        dict(solver="lsqr", shrinkage="auto"),
        "full_binned", True, 0.50, False,
    ),
    "svc_full": (
        _fixed(SVC),
        dict(C=1.0, gamma="scale", probability=True, random_state=SEED),
        "full_binned", True, 0.50, False,
    ),
    "knn_clean": (
        _fixed(KNeighborsClassifier),
        dict(n_neighbors=17, weights="distance"),
        "compact", True, 0.0, False,
    ),
    "rf_bin": (
        _fixed(RandomForestClassifier),
        dict(n_estimators=600, max_depth=6, min_samples_leaf=8, max_features="sqrt", random_state=SEED, n_jobs=1),
        "full_binned", False, 0.50, False,
    ),
    "et_bin": (
        _fixed(ExtraTreesClassifier),
        dict(n_estimators=600, max_depth=7, min_samples_leaf=7, max_features=0.6, random_state=SEED, n_jobs=1),
        "full_binned", False, 0.50, False,
    ),
    "hgb_full": (
        _fixed(HistGradientBoostingClassifier),
        dict(learning_rate=0.04, max_depth=3, max_iter=200, min_samples_leaf=18, l2_regularization=3.0, random_state=SEED),
        "full_binned", False, 0.50, False,
    ),
    "lgbm_full": (
        _lazy("lightgbm", "LGBMClassifier"),
        dict(
            n_estimators=260, learning_rate=0.03, num_leaves=8, min_child_samples=22,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.75, reg_lambda=3.0,
            random_state=SEED, verbose=-1, n_jobs=1,
        ),
        "full", False, 0.50, False,
    ),
    "xgb_mono": (
        _fixed(MonotonicXGBClassifier),
        dict(
            n_estimators=260, learning_rate=0.03, max_depth=3, min_child_weight=4.0,
            subsample=0.8, colsample_bytree=0.75, reg_lambda=3.0,
            random_state=SEED, n_jobs=1,
        ),
        "full", False, 0.50, False,
    ),
    "catboost_full": (
        _lazy("catboost", "CatBoostClassifier"),
        dict(
            iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=6.0,
            boosting_type="Ordered", random_seed=SEED,
            verbose=False, allow_writing_files=False, thread_count=1,
        ),
        "full_binned", False, 0.50, False,
    ),
    "mlp_full": (
        _lazy("titanic.neural", "TabularResMLP"),
        dict(width=64, dropout=0.25, lr=3e-3, weight_decay=1e-2, epochs=60, swa_epochs=15, random_state=SEED),
        "full_binned", True, 0.50, False,
    ),
}

RULES = {
    "gender_rule": lambda: Pipeline([
        ("age", AgeImputer()),
        ("grp", GroupSurvivalEncoder()),
        ("clf", WCGRule(use_groups=False)),
    ]),
    "wcg_rule": lambda: Pipeline([
        ("age", AgeImputer()),
        ("grp", GroupSurvivalEncoder()),
        ("clf", WCGRule()),
    ]),
    "wcg_kin_rule": lambda: Pipeline([
        ("age", AgeImputer()),
        ("grp", GroupSurvivalEncoder()),
        ("all_grp", AllMemberGroupEncoder()),
        ("kin", KinEncoder()),
        ("clf", WCGRule(use_kin=True)),
    ]),
    "eb_hybrid": lambda: EmpiricalBayesGroupClassifier(C=0.5, random_state=SEED),
}

STACK_BASE = ["logreg", "svc", "rf", "hgb"]
MODEL_NAMES = [*RULES, *CLASSIFIERS, "stack", "stack_wcg"]


def load_params(name):
    """Tuned params for `name`, or {} if it was never tuned."""
    path = PARAMS_DIR / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else {}


def build_model(name, params=None, seed=SEED):
    """Return an unfitted pipeline for model `name`."""
    if name in RULES:
        if name == "eb_hybrid":
            return EmpiricalBayesGroupClassifier(C=0.5, random_state=seed)
        return RULES[name]()
    if name.endswith("_wcg"):
        return WCGOverride(build_model(name[: -len("_wcg")], params=params, seed=seed))
    if name == "stack":
        return StackingClassifier(
            estimators=[(n, build_model(n, seed=seed)) for n in STACK_BASE],
            final_estimator=LogisticRegression(C=1.0),
            cv=5, stack_method="predict_proba",
        )
    get_cls, defaults, feature_set, scale, gdrop, spline = CLASSIFIERS[name]
    merged = {**defaults, **(load_params(name) if params is None else params)}
    if "random_state" in merged:
        merged["random_state"] = seed
    if "random_seed" in merged:
        merged["random_seed"] = seed
    return _pipe(
        get_cls()(**merged),
        feature_set=feature_set,
        scale=scale,
        group_dropout=gdrop,
        spline=spline,
        seed=seed,
    )

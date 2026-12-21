"""Pipeline steps that learn from data: Age imputation, binning, group survival, encoding.

All of them are sklearn transformers so they are refit inside every CV fold.
That keeps validation scores honest (no target statistics are computed before CV).
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import KBinsDiscretizer, OneHotEncoder, StandardScaler

from titanic.config import SEED

GROUP_COLS = ["wcg_n", "wcg_rate", "wcg_delta", "wcg_all_died", "wcg_all_survived"]
ALL_GROUP_COLS = ["all_grp_n", "all_grp_delta", "all_grp_all_died", "all_grp_all_survived"]
KIN_COLS = ["kin_men_died", "kin_men_lived", "kin_net", "kin_all_died"]


class AgeImputer(TransformerMixin, BaseEstimator):
    """Fill Age with the median of (title, Pclass), learned on the fit rows."""

    def fit(self, X, y=None):
        self.by_title_class_ = X.groupby(["title", "Pclass"])["Age"].median()
        self.by_title_ = X.groupby("title")["Age"].median()
        self.global_ = X["Age"].median()
        return self

    def transform(self, X):
        X = X.copy()
        idx = pd.MultiIndex.from_arrays([X["title"], X["Pclass"]])
        fill = pd.Series(self.by_title_class_.reindex(idx).values, index=X.index)
        fill = fill.fillna(X["title"].map(self.by_title_)).fillna(self.global_)
        X["Age"] = X["Age"].fillna(fill)
        X["is_child_age"] = (X["Age"] < 14.5).astype(int)
        return X


class QuantileBinner(TransformerMixin, BaseEstimator):
    """Fold-safe quantile discretization of Age, fare_pp, and Fare.

    Discretizing continuous Fare and Age prevents high-capacity trees and KNN
    from memorizing 6-decimal Fare fingerprints across CV folds.
    """

    def __init__(self, n_age_bins=8, n_fare_bins=10):
        self.n_age_bins = n_age_bins
        self.n_fare_bins = n_fare_bins

    def fit(self, X, y=None):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.age_bin_ = KBinsDiscretizer(
                n_bins=self.n_age_bins, encode="ordinal", strategy="quantile", subsample=None
            ).fit(X[["Age"]].to_numpy(dtype=float))
            self.fare_pp_bin_ = KBinsDiscretizer(
                n_bins=self.n_fare_bins, encode="ordinal", strategy="quantile", subsample=None
            ).fit(X[["fare_pp"]].to_numpy(dtype=float))
            self.fare_bin_ = KBinsDiscretizer(
                n_bins=self.n_fare_bins, encode="ordinal", strategy="quantile", subsample=None
            ).fit(X[["Fare"]].to_numpy(dtype=float))
        return self

    def transform(self, X):
        X = X.copy()
        X["age_bin"] = self.age_bin_.transform(X[["Age"]].to_numpy(dtype=float)).ravel()
        X["fare_pp_bin"] = self.fare_pp_bin_.transform(X[["fare_pp"]].to_numpy(dtype=float)).ravel()
        X["fare_bin"] = self.fare_bin_.transform(X[["Fare"]].to_numpy(dtype=float)).ravel()
        return X


def _demo_prior_series(X, y):
    """Compute smoothed survival prior per (Pclass, is_female, is_boy) cell."""
    y_s = pd.Series(np.asarray(y, dtype=float), index=X.index)
    global_p = float(y_s.mean())
    if not {"Pclass", "is_female", "is_boy"}.issubset(X.columns):
        return {}, global_p
    grp = y_s.groupby([X["Pclass"], X["is_female"], X["is_boy"]]).agg(["sum", "count"])
    smoothed = ((grp["sum"] + 2.0 * global_p) / (grp["count"] + 2.0)).to_dict()
    return smoothed, global_p


def _lookup_demo_prior(X, table, fallback):
    if not table or not {"Pclass", "is_female", "is_boy"}.issubset(X.columns):
        return np.full(len(X), fallback, dtype=float)
    keys = zip(X["Pclass"].to_numpy(), X["is_female"].to_numpy(), X["is_boy"].to_numpy())
    return np.fromiter((table.get(k, fallback) for k in keys), dtype=float, count=len(X))


class GroupSurvivalEncoder(TransformerMixin, BaseEstimator):
    """Survival of the other women and boys in a passenger's travel group.

    Uses a demographic (Pclass, is_female, is_boy) prior when wcg_n == 0 and
    outputs centered evidence shift `wcg_delta` (exact 0.0 when wcg_n == 0).
    """

    def fit(self, X, y):
        y_s = pd.Series(np.asarray(y, dtype=float), index=X.index)
        wcg = X["wcg_member"] == 1
        stats = y_s[wcg].groupby(X.loc[wcg, "group_id"]).agg(["sum", "count"])
        self.sum_ = stats["sum"].to_dict()
        self.count_ = stats["count"].to_dict()
        self.prior_ = float(y_s[wcg].mean()) if wcg.any() else float(y_s.mean())
        self.demo_table_, self.demo_global_ = _demo_prior_series(X, y)
        return self

    def _encode(self, X, s, n):
        X = X.copy()
        demo_p = _lookup_demo_prior(X, self.demo_table_, self.prior_)
        rate = np.where(n > 0, s / np.maximum(n, 1.0), demo_p)
        smooth_rate = (s + 0.5 * demo_p) / (n + 0.5)
        delta = np.where(n > 0, smooth_rate - demo_p, 0.0)
        X["wcg_n"] = n
        X["wcg_rate"] = rate
        X["wcg_delta"] = delta
        X["wcg_all_died"] = ((n > 0) & (s == 0)).astype(int)
        X["wcg_all_survived"] = ((n > 0) & (s == n)).astype(int)
        X["_demo_prior"] = demo_p
        return X

    def transform(self, X):
        g = X["group_id"]
        s = g.map(self.sum_).fillna(0.0).to_numpy(float)
        n = g.map(self.count_).fillna(0.0).to_numpy(float)
        return self._encode(X, s, n)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        g = X["group_id"]
        s = g.map(self.sum_).fillna(0.0).to_numpy(float).copy()
        n = g.map(self.count_).fillna(0.0).to_numpy(float).copy()
        own = (X["wcg_member"] == 1).to_numpy()
        s = s - np.where(own, np.asarray(y, dtype=float), 0.0)
        n = n - own.astype(float)
        return self._encode(X, s, n)


class AllMemberGroupEncoder(TransformerMixin, BaseEstimator):
    """Leave-one-out survival of all other members in a passenger's group_id.

    Captures ticket and nuclear-family survival including adult men, centered
    against the fold demographic prior so unseen groups get exact 0.0 shift.
    """

    def fit(self, X, y):
        y_s = pd.Series(np.asarray(y, dtype=float), index=X.index)
        stats = y_s.groupby(X["group_id"]).agg(["sum", "count"])
        self.sum_ = stats["sum"].to_dict()
        self.count_ = stats["count"].to_dict()
        self.demo_table_, self.demo_global_ = _demo_prior_series(X, y)
        return self

    def _encode(self, X, s, n):
        X = X.copy()
        demo_p = _lookup_demo_prior(X, self.demo_table_, self.demo_global_)
        smooth = (s + 0.5 * demo_p) / (n + 0.5)
        X["all_grp_n"] = n
        X["all_grp_delta"] = np.where(n > 0, smooth - demo_p, 0.0)
        X["all_grp_all_died"] = ((n > 0) & (s == 0)).astype(int)
        X["all_grp_all_survived"] = ((n > 0) & (s == n)).astype(int)
        return X

    def transform(self, X):
        g = X["group_id"]
        s = g.map(self.sum_).fillna(0.0).to_numpy(float)
        n = g.map(self.count_).fillna(0.0).to_numpy(float)
        return self._encode(X, s, n)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        g = X["group_id"]
        s = g.map(self.sum_).fillna(0.0).to_numpy(float).copy() - np.asarray(y, dtype=float)
        n = g.map(self.count_).fillna(0.0).to_numpy(float).copy() - 1.0
        return self._encode(X, s, n)


class FamilyTicketSurvivalEncoder(TransformerMixin, BaseEstimator):
    """Unsmoothed LOO survival across exact Ticket and surname|Pclass (family_size > 1).

    Preserves full n=1 signal for 1st-class couples and 3rd-class ticket-mates
    and catches cross-port nuclear families sharing surname + Pclass with
    family_size > 1. Sets exact 0.0 delta when no labelled mates exist.
    """

    def fit(self, X, y):
        y_arr = np.asarray(y, dtype=float)
        self.demo_table_, self.demo_global_ = _demo_prior_series(X, y_arr)

        t_stats = pd.Series(y_arr, index=X.index).groupby(X["Ticket"]).agg(["sum", "count"])
        self.t_sum_ = t_stats["sum"].to_dict()
        self.t_cnt_ = t_stats["count"].to_dict()

        fm = (X["family_size"] > 1).to_numpy() if "family_size" in X.columns else np.ones(len(X), dtype=bool)
        fkey = self._fam_key(X)
        if fm.any():
            f_stats = pd.Series(y_arr[fm], index=X.index[fm]).groupby(fkey[fm]).agg(["sum", "count"])
            self.f_sum_ = f_stats["sum"].to_dict()
            self.f_cnt_ = f_stats["count"].to_dict()
        else:
            self.f_sum_, self.f_cnt_ = {}, {}
        return self

    @staticmethod
    def _fam_key(X):
        return X["surname"] + "|" + X["Pclass"].astype(str)

    def _encode(self, X, t_s, t_n, f_s, f_n):
        X = X.copy()
        demo_p = (
            X["_demo_prior"].to_numpy(float)
            if "_demo_prior" in X.columns
            else _lookup_demo_prior(X, self.demo_table_, self.demo_global_)
        )
        t_rate = np.where(t_n > 0, t_s / np.maximum(t_n, 1.0), demo_p)
        f_rate = np.where(f_n > 0, f_s / np.maximum(f_n, 1.0), demo_p)

        wcg_n = X["wcg_n"].to_numpy(float) if "wcg_n" in X.columns else np.zeros(len(X))
        wcg_rate = X["wcg_rate"].to_numpy(float) if "wcg_rate" in X.columns else demo_p
        all_n = X["all_grp_n"].to_numpy(float) if "all_grp_n" in X.columns else np.zeros(len(X))
        kin_n = (
            (X["kin_men_died"].to_numpy(float) + X["kin_men_lived"].to_numpy(float))
            if {"kin_men_died", "kin_men_lived"}.issubset(X.columns)
            else np.zeros(len(X))
        )

        # Average all available unsmoothed group rates (ticket, family, wcg).
        avail_sum = np.zeros(len(X), dtype=float)
        avail_cnt = np.zeros(len(X), dtype=float)
        for mask, r in [(t_n > 0, t_rate), (f_n > 0, f_rate), (wcg_n > 0, wcg_rate)]:
            avail_sum += np.where(mask, r, 0.0)
            avail_cnt += mask.astype(float)

        any_rate = np.where(avail_cnt > 0, avail_sum / np.maximum(avail_cnt, 1.0), demo_p)
        has_any = ((wcg_n > 0) | (all_n > 0) | (t_n > 0) | (f_n > 0) | (kin_n > 0)).astype(int)

        X["tkt_n"] = t_n
        X["tkt_rate"] = t_rate
        X["tkt_all_died"] = ((t_n > 0) & (t_s == 0)).astype(int)
        X["tkt_all_survived"] = ((t_n > 0) & (t_s == t_n)).astype(int)
        X["fam_n"] = f_n
        X["fam_rate"] = f_rate
        X["fam_all_died"] = ((f_n > 0) & (f_s == 0)).astype(int)
        X["fam_all_survived"] = ((f_n > 0) & (f_s == f_n)).astype(int)
        X["has_any_grp"] = has_any
        X["any_grp_rate"] = any_rate
        X["any_grp_delta"] = np.where(avail_cnt > 0, any_rate - demo_p, 0.0)
        return X

    def transform(self, X):
        t_s = X["Ticket"].map(self.t_sum_).fillna(0.0).to_numpy(float)
        t_n = X["Ticket"].map(self.t_cnt_).fillna(0.0).to_numpy(float)
        fm = (X["family_size"] > 1).to_numpy() if "family_size" in X.columns else np.ones(len(X), dtype=bool)
        fkey = self._fam_key(X)
        f_s = np.where(fm, fkey.map(self.f_sum_).fillna(0.0).to_numpy(float), 0.0)
        f_n = np.where(fm, fkey.map(self.f_cnt_).fillna(0.0).to_numpy(float), 0.0)
        return self._encode(X, t_s, t_n, f_s, f_n)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        y_arr = np.asarray(y, dtype=float)
        t_s = X["Ticket"].map(self.t_sum_).fillna(0.0).to_numpy(float).copy() - y_arr
        t_n = X["Ticket"].map(self.t_cnt_).fillna(0.0).to_numpy(float).copy() - 1.0
        fm = (X["family_size"] > 1).to_numpy() if "family_size" in X.columns else np.ones(len(X), dtype=bool)
        fkey = self._fam_key(X)
        f_s = np.where(fm, fkey.map(self.f_sum_).fillna(0.0).to_numpy(float), 0.0).copy()
        f_n = np.where(fm, fkey.map(self.f_cnt_).fillna(0.0).to_numpy(float), 0.0).copy()
        f_s = f_s - np.where(fm, y_arr, 0.0)
        f_n = f_n - fm.astype(float)
        return self._encode(X, t_s, t_n, f_s, f_n)


class KinEncoder(TransformerMixin, BaseEstimator):
    """Fate of a passenger's labelled adult male kin.

    Kin = other adult men (not women, not boys) who share the exact ticket, or
    (when both rows have family_size > 1) the same surname + Pclass + port.
    """

    def fit(self, X, y):
        men = (X["wcg_member"] == 0).to_numpy()
        has_fam = (X["family_size"] > 1).to_numpy() if "family_size" in X.columns else np.ones(len(X), dtype=bool)
        self.men_ = pd.DataFrame({
            "pid": X["PassengerId"].to_numpy()[men],
            "t": X["Ticket"].to_numpy()[men],
            "s": self._surname_key(X).to_numpy()[men],
            "has_fam": has_fam[men],
            "y": np.asarray(y)[men],
        })
        return self

    @staticmethod
    def _surname_key(X):
        return X["surname"] + "|" + X["Pclass"].astype(str) + "|" + X["Embarked"]

    def transform(self, X):
        X = X.copy()
        has_fam = (X["family_size"] > 1).to_numpy() if "family_size" in X.columns else np.ones(len(X), dtype=bool)
        q = pd.DataFrame({
            "pid": X["PassengerId"].to_numpy(),
            "t": X["Ticket"].to_numpy(),
            "s": self._surname_key(X).to_numpy(),
            "has_fam": has_fam,
        })
        t_links = q.merge(self.men_, on="t", suffixes=("", "_m"))[["pid", "pid_m", "y"]]
        s_links = (
            q[q["has_fam"]]
            .merge(self.men_[self.men_["has_fam"]], on="s", suffixes=("", "_m"))
            [["pid", "pid_m", "y"]]
        )
        links = pd.concat([t_links, s_links], ignore_index=True)
        links = links[links["pid"] != links["pid_m"]].drop_duplicates(["pid", "pid_m"])
        died = links[links["y"] == 0].groupby("pid").size()
        lived = links[links["y"] == 1].groupby("pid").size()
        kd = X["PassengerId"].map(died).fillna(0).to_numpy(float)
        kl = X["PassengerId"].map(lived).fillna(0).to_numpy(float)
        X["kin_men_died"] = kd
        X["kin_men_lived"] = kl
        X["kin_net"] = kl - kd
        X["kin_all_died"] = ((kd >= 1) & (kl == 0)).astype(int)
        return X


class GroupDropoutTransformer(TransformerMixin, BaseEstimator):
    """Randomly mask whole travel groups to neutral (n=0) during training only.

    Prevents group-aware models from starving demographic features when an
    entire family lands in test with zero labelled group-mates in train.
    """

    def __init__(self, p_drop=0.0, random_state=SEED):
        self.p_drop = p_drop
        self.random_state = random_state

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        return X

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        if self.p_drop <= 0.0:
            return X
        X = X.copy()
        rng = np.random.default_rng(self.random_state)
        unique_groups = X["group_id"].unique()
        drop_mask_g = rng.random(len(unique_groups)) < self.p_drop
        drop_groups = set(unique_groups[drop_mask_g])
        mask = X["group_id"].isin(drop_groups).to_numpy()
        if not mask.any():
            return X
        zero_cols = [
            "wcg_n", "wcg_delta", "wcg_all_died", "wcg_all_survived",
            "all_grp_n", "all_grp_delta", "all_grp_all_died", "all_grp_all_survived",
            "tkt_n", "tkt_all_died", "tkt_all_survived",
            "fam_n", "fam_all_died", "fam_all_survived",
            "has_any_grp", "any_grp_delta",
            "kin_men_died", "kin_men_lived", "kin_net", "kin_all_died",
        ]
        for col in zero_cols:
            if col in X.columns:
                X.loc[mask, col] = 0
        if "_demo_prior" in X.columns:
            for col in ("wcg_rate", "tkt_rate", "fam_rate", "any_grp_rate"):
                if col in X.columns:
                    X.loc[mask, col] = X.loc[mask, "_demo_prior"]
        return X


# Feature sets:
# - Removed is_child_age to avoid triple-counting Master alongside title + is_boy + age_bin.
# - demo_* sets contain ZERO target-encoded group features (Stream A).
# - full_* sets include centered LOO WCG, all-member, unsmoothed ticket/family, and kin evidence (Stream B).
_GROUP_FEATURES = [
    "wcg_n", "wcg_delta", "wcg_all_died", "wcg_all_survived",
    "all_grp_n", "all_grp_delta", "all_grp_all_died", "all_grp_all_survived",
    "has_any_grp", "any_grp_delta", "tkt_all_survived", "fam_all_survived",
    "kin_net", "kin_all_died",
]

NUMERIC = {
    "compact": [
        "Pclass", "is_female", "is_boy", "family_bin", "fare_pp_bin",
        "wcg_n", "wcg_delta", "wcg_all_died", "wcg_all_survived",
        "any_grp_delta", "kin_net",
    ],
    "demo_compact": [
        "Pclass", "is_female", "is_boy", "is_married",
        "family_bin", "fare_pp_bin", "age_bin", "cabin_known",
    ],
    "demo_binned": [
        "Pclass", "is_female", "is_boy", "is_married",
        "family_bin", "ticket_size", "group_size",
        "age_bin", "fare_pp_bin", "fare_bin",
        "cabin_known", "cabin_count", "age_missing",
    ],
    "demo_full": [
        "Pclass", "is_female", "is_boy", "is_married",
        "Age", "age_missing", "SibSp", "Parch", "family_size", "is_alone",
        "family_bin", "ticket_size", "group_size", "log_fare_pp",
        "age_bin", "fare_pp_bin", "fare_bin",
        "ticket_has_prefix", "cabin_known", "cabin_count",
    ],
    "full_binned": [
        "Pclass", "is_female", "is_boy", "is_married",
        "family_bin", "ticket_size", "group_size",
        "age_bin", "fare_pp_bin", "fare_bin",
        "cabin_known", "cabin_count", "age_missing",
        *_GROUP_FEATURES,
    ],
    "full": [
        "Pclass", "is_female", "is_boy", "is_married",
        "Age", "age_missing", "SibSp", "Parch", "family_size", "is_alone",
        "family_bin", "ticket_size", "group_size", "log_fare_pp",
        "age_bin", "fare_pp_bin", "fare_bin",
        "ticket_has_prefix", "cabin_known", "cabin_count",
        *_GROUP_FEATURES,
    ],
}

CATEGORICAL = {
    "compact": ["title"],
    "demo_compact": ["title", "Embarked", "pclass_sex"],
    "demo_binned": ["title", "deck", "Embarked", "pclass_sex", "ticket_prefix"],
    "demo_full": ["title", "deck", "Embarked", "pclass_sex", "ticket_prefix"],
    "full_binned": ["title", "deck", "Embarked", "pclass_sex", "ticket_prefix"],
    "full": ["title", "deck", "Embarked", "pclass_sex", "ticket_prefix"],
}


def make_preprocessor(feature_set="full", scale=False):
    """Select columns, one-hot the categoricals, optionally scale numerics.

    Args:
        feature_set: key of NUMERIC / CATEGORICAL.
        scale: standardise numeric columns (for linear, SVM, KNN, MLP models).
    """
    num = StandardScaler() if scale else "passthrough"
    cat = OneHotEncoder(
        handle_unknown="infrequent_if_exist",
        min_frequency=5,
        sparse_output=False,
    )
    ct = ColumnTransformer(
        [("num", num, NUMERIC[feature_set]), ("cat", cat, CATEGORICAL[feature_set])],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")

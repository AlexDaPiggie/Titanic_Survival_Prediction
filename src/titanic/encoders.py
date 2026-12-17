"""Pipeline steps that learn from data: Age imputation, group survival, encoding.

All of them are sklearn transformers so they are refit inside every CV fold.
That keeps validation scores honest (the old notebook computed group survival
rates on the full train set before CV, which leaked labels into validation).
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GROUP_COLS = ["wcg_n", "wcg_rate", "wcg_all_died", "wcg_all_survived"]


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
        return X


class GroupSurvivalEncoder(TransformerMixin, BaseEstimator):
    """Survival of the *other* women and boys in a passenger's travel group.

    Idea (women-child-group): families tended to live or die together. If every
    woman and boy in your group died, you probably did too, even if you are a
    woman; if they all lived, a boy probably lived too.

    Added columns:
        wcg_n: number of other labelled women/boys in the group.
        wcg_rate: their survival rate (fit-set prior when wcg_n == 0).
        wcg_all_died: 1 if wcg_n > 0 and all of them died.
        wcg_all_survived: 1 if wcg_n > 0 and all of them survived.

    `fit_transform` (train rows) leaves each row's own label out, so a row
    never sees itself. `transform` (unseen rows) uses every labelled member.
    Both give "labels of the other group members", so train and test features
    mean the same thing.
    """

    def fit(self, X, y):
        y = pd.Series(np.asarray(y), index=X.index)
        wcg = X["wcg_member"] == 1
        stats = y[wcg].groupby(X.loc[wcg, "group_id"]).agg(["sum", "count"])
        self.sum_ = stats["sum"].to_dict()
        self.count_ = stats["count"].to_dict()
        self.prior_ = float(y[wcg].mean())
        return self

    def _encode(self, X, s, n):
        X = X.copy()
        rate = np.where(n > 0, s / np.maximum(n, 1), self.prior_)
        X["wcg_n"] = n
        X["wcg_rate"] = rate
        X["wcg_all_died"] = ((n > 0) & (s == 0)).astype(int)
        X["wcg_all_survived"] = ((n > 0) & (s == n)).astype(int)
        return X

    def transform(self, X):
        g = X["group_id"]
        s = g.map(self.sum_).fillna(0).to_numpy(float)
        n = g.map(self.count_).fillna(0).to_numpy(float)
        return self._encode(X, s, n)

    def fit_transform(self, X, y=None, **fit_params):
        self.fit(X, y)
        g = X["group_id"]
        s = g.map(self.sum_).fillna(0).to_numpy(float)
        n = g.map(self.count_).fillna(0).to_numpy(float)
        own = (X["wcg_member"] == 1).to_numpy()
        s = s - np.where(own, np.asarray(y), 0)
        n = n - own.astype(float)
        return self._encode(X, s, n)


# Feature sets. "compact" follows the idea that on 891 rows fewer, stronger
# features generalise better; "full" gives the trees everything.
NUMERIC = {
    "compact": [
        "Pclass", "is_female", "is_boy", "family_size", "log_fare_pp",
        *GROUP_COLS,
    ],
    "full": [
        "Pclass", "is_female", "is_boy", "Age", "age_missing", "SibSp", "Parch",
        "family_size", "is_alone", "ticket_size", "group_size", "log_fare_pp",
        "ticket_has_prefix", "cabin_known", *GROUP_COLS,
    ],
}
CATEGORICAL = {
    "compact": ["title"],
    "full": ["title", "deck", "Embarked"],
}


def make_preprocessor(feature_set="full", scale=False):
    """Select columns, one-hot the categoricals, optionally scale numerics.

    Args:
        feature_set: key of NUMERIC / CATEGORICAL.
        scale: standardise numeric columns (for linear, SVM, KNN models).
    """
    num = StandardScaler() if scale else "passthrough"
    cat = OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10,
                        sparse_output=False)
    ct = ColumnTransformer(
        [("num", num, NUMERIC[feature_set]), ("cat", cat, CATEGORICAL[feature_set])],
        verbose_feature_names_out=False,
    )
    return ct.set_output(transform="pandas")

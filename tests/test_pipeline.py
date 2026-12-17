"""Tests for features, the group encoder and leakage."""

import numpy as np
import pandas as pd
import pytest

from titanic.data import load_raw
from titanic.encoders import AgeImputer, GroupSurvivalEncoder
from titanic.evaluate import cross_validate, make_cv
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
    scores, _ = cross_validate(build_model("hgb"), X, y_shuffled,
                               make_cv(n_splits=5, n_repeats=1))
    assert scores["acc"] < 0.66

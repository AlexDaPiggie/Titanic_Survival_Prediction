"""Target-free feature engineering.

Everything here uses only passenger attributes, never `Survived`, so it is safe
to compute on train + test together (counts such as ticket size need both sets
to be correct). Anything that uses the target lives in `titanic.encoders` and is
fit inside cross-validation folds.
"""

import numpy as np
import pandas as pd

from titanic.config import ID, TARGET

TITLE_MAP = {
    "Mr": "Mr",
    "Master": "Master",
    "Miss": "Miss", "Mlle": "Miss", "Ms": "Miss",
    "Mrs": "Mrs", "Mme": "Mrs", "Lady": "Mrs", "the Countess": "Mrs", "Dona": "Mrs",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare", "Capt": "Rare",
    "Sir": "Rare", "Don": "Rare", "Jonkheer": "Rare",
}


def parse_title(name):
    """'Braund, Mr. Owen Harris' -> 'Mr' (grouped by TITLE_MAP)."""
    raw = name.split(",", 1)[1].split(".", 1)[0].strip()
    return TITLE_MAP.get(raw, "Rare")


def parse_surname(name):
    """'Braund, Mr. Owen Harris' -> 'Braund'."""
    return name.split(",", 1)[0].strip()


def _fill_basics(df):
    """Fill the few raw gaps that are not Age.

    Embarked: the 2 missing passengers (Icard, Stone) boarded at Southampton.
    Fare: the 1 missing passenger gets the median fare of their Pclass + port.
    """
    df["Embarked"] = df["Embarked"].fillna("S")
    med = df.groupby(["Pclass", "Embarked"])["Fare"].transform("median")
    df["Fare"] = df["Fare"].fillna(med)
    return df


def _assign_groups(df):
    """Group passengers who travelled together.

    Step 1 (family key): surname + Pclass + ticket without last char + port + fare.
    This splits unrelated people who share a surname.
    Step 2 (ticket merge): a passenger alone after step 1 who shares an exact
    ticket with others joins their group (catches nannies, friends, in-laws).
    """
    key = (
        df["surname"] + "|" + df["Pclass"].astype(str) + "|" + df["Ticket"].str[:-1]
        + "|" + df["Embarked"] + "|" + df["Fare"].round(2).astype(str)
    )
    group = key.copy()
    alone = key.map(key.value_counts()) == 1
    ticket_to_group = (
        pd.DataFrame({"t": df["Ticket"], "g": key})[~alone]
        .drop_duplicates("t").set_index("t")["g"]
    )
    adopt = alone & df["Ticket"].isin(ticket_to_group.index)
    group[adopt] = df.loc[adopt, "Ticket"].map(ticket_to_group)
    df["group_id"] = pd.factorize(group)[0]
    df["group_size"] = df["group_id"].map(df["group_id"].value_counts())
    return df


def add_base_features(full):
    """Build every target-free feature on the combined train + test frame.

    Args:
        full: raw train and test rows concatenated (Survived may be NaN).

    Returns:
        A copy of `full` with the engineered columns added. Age keeps its NaNs;
        it is imputed later by `AgeImputer` inside the model pipeline.
    """
    df = _fill_basics(full.copy())

    df["title"] = df["Name"].map(parse_title)
    df["surname"] = df["Name"].map(parse_surname)
    df["is_female"] = (df["Sex"] == "female").astype(int)
    df["is_boy"] = (df["title"] == "Master").astype(int)
    # Women-and-children: the people "women and children first" applied to.
    df["wcg_member"] = ((df["is_female"] == 1) | (df["is_boy"] == 1)).astype(int)

    df["family_size"] = df["SibSp"] + df["Parch"] + 1
    df["is_alone"] = (df["family_size"] == 1).astype(int)
    df["ticket_size"] = df["Ticket"].map(df["Ticket"].value_counts())
    # Fare is per ticket, not per person: divide by people on the ticket.
    df["fare_pp"] = df["Fare"] / df["ticket_size"]
    df["log_fare_pp"] = np.log1p(df["fare_pp"])
    df["ticket_has_prefix"] = df["Ticket"].str.contains(r"[A-Za-z]").astype(int)

    df["cabin_known"] = df["Cabin"].notna().astype(int)
    df["deck"] = df["Cabin"].str[0].fillna("U").replace({"T": "A"})

    df["age_missing"] = df["Age"].isna().astype(int)
    df = _assign_groups(df)
    return df


def build_frames(train, test):
    """Return (X_train, y_train, X_test) with base features.

    Args:
        train: raw train frame (with Survived).
        test: raw test frame.
    """
    full = pd.concat([train, test], ignore_index=True)
    full = add_base_features(full)
    n = len(train)
    X_train = full.iloc[:n].drop(columns=[TARGET]).reset_index(drop=True)
    X_test = full.iloc[n:].drop(columns=[TARGET]).reset_index(drop=True)
    y_train = train[TARGET].astype(int).reset_index(drop=True)
    assert (X_test[ID].values == test[ID].values).all()
    return X_train, y_train, X_test

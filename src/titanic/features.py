"""Target-free feature engineering.

Everything here uses only passenger attributes, never `Survived`, so it is safe
to compute on train + test together (counts such as ticket size need both sets
to be correct). Anything that uses the target lives in `titanic.encoders` and is
fit inside cross-validation folds.
"""

import re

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


def parse_raw_title(name):
    """'Braund, Mr. Owen Harris' -> 'Mr' (unmapped raw title)."""
    return name.split(",", 1)[1].split(".", 1)[0].strip()


def parse_title(name, sex=None):
    """'Braund, Mr. Owen Harris' -> 'Mr' (grouped by TITLE_MAP)."""
    raw = parse_raw_title(name)
    if raw == "Dr" and sex == "female":
        return "Mrs"
    return TITLE_MAP.get(raw, "Rare")


def parse_surname(name):
    """'Braund, Mr. Owen Harris' -> 'Braund'."""
    return name.split(",", 1)[0].strip()


def parse_ticket_prefix(ticket):
    """Extract a coarse normalized ticket prefix bucket."""
    s = str(ticket).strip()
    if s.isdigit():
        return "NONE"
    head = re.sub(r"[^A-Za-z]", "", s.split()[0]).upper()
    if not head:
        return "NONE"
    if head.startswith("PC"):
        return "PC"
    if head.startswith("CA"):
        return "CA"
    if head.startswith("SOTON"):
        return "SOTON"
    if head.startswith("STON"):
        return "STON"
    if head.startswith("A"):
        return "A"
    return "OTHER"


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
    """Group passengers who travelled together via Union-Find.

    Step 1: union all passengers sharing the exact Ticket string (catches
    married sisters, mother + married daughter, nannies, friends).
    Step 2: union passengers sharing surname + Pclass + Embarked with
    consecutive numeric ticket tails (diff <= 15) and similar fare_pp
    (diff <= 1.5). Catches cousins/relatives traveling with SibSp=0, Parch=0
    without merging unrelated common surnames or overflowing full nuclear
    families on separate tickets.
    Step 3: for passengers with family_size > 1, union those sharing
    surname + Pclass + Ticket[:-1] + Embarked with fare_pp diff <= 2.5.
    """
    n = len(df)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i, j):
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[ri] = rj

    for _, idx in df.groupby("Ticket").groups.items():
        pos = list(idx)
        for k in pos[1:]:
            union(pos[0], k)

    t_num = df["Ticket"].str.extract(r"(\d+)$")[0].astype(float).to_numpy()
    fpp = df["fare_pp"].to_numpy(float)
    for _, idx in df.groupby(["surname", "Pclass", "Embarked"]).groups.items():
        if len(idx) < 2:
            continue
        pos = list(idx)
        for a in range(len(pos)):
            ia = pos[a]
            if not np.isfinite(t_num[ia]):
                continue
            for b in range(a + 1, len(pos)):
                ib = pos[b]
                if not np.isfinite(t_num[ib]):
                    continue
                if abs(t_num[ia] - t_num[ib]) <= 15 and abs(fpp[ia] - fpp[ib]) <= 1.5:
                    union(ia, ib)

    fam_mask = df["family_size"] > 1
    fam_key = (
        df["surname"] + "|" + df["Pclass"].astype(str) + "|"
        + df["Ticket"].str[:-1] + "|" + df["Embarked"]
    )
    for _, idx in df[fam_mask].groupby(fam_key[fam_mask]).groups.items():
        if len(idx) < 2:
            continue
        pos = list(idx)
        for a in range(len(pos)):
            ia = pos[a]
            for b in range(a + 1, len(pos)):
                ib = pos[b]
                if abs(fpp[ia] - fpp[ib]) <= 2.5:
                    union(ia, ib)

    roots = pd.Series([find(i) for i in range(n)], index=df.index)
    df["group_id"] = pd.factorize(roots)[0]
    df["group_size"] = df["group_id"].map(df["group_id"].value_counts())
    df["ticket_id"] = pd.factorize(df["Ticket"])[0]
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

    raw_title = df["Name"].map(parse_raw_title)
    df["title"] = [parse_title(n, s) for n, s in zip(df["Name"], df["Sex"])]
    df["is_married"] = (raw_title == "Mrs").astype(int)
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
    df["ticket_prefix"] = df["Ticket"].map(parse_ticket_prefix)

    df["cabin_known"] = df["Cabin"].notna().astype(int)
    df["cabin_count"] = df["Cabin"].fillna("").map(lambda s: len(s.split()) if s else 0)
    df["deck"] = df["Cabin"].str[0].fillna("U").replace({"T": "A"})
    df["pclass_sex"] = df["Pclass"].astype(str) + "_" + df["Sex"].str[0]

    df["age_missing"] = df["Age"].isna().astype(int)
    df = _assign_groups(df)

    df["max_group_size"] = np.maximum(df["family_size"], df["group_size"])
    df["family_bin"] = np.select(
        [
            df["max_group_size"] == 1,
            df["max_group_size"] <= 4,
            df["max_group_size"] <= 6,
        ],
        [0, 1, 2],
        default=3,
    ).astype(int)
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

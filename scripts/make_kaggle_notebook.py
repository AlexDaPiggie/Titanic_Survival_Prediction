"""Generate the public Kaggle guide notebook (notebooks/05_kaggle_guide.ipynb).

The notebook is self-contained: all code is inline, data comes from
/kaggle/input/titanic (or data/raw locally), and it rebuilds the v14 submission
(public LB 0.83014). Set env TITANIC_FAST=1 for a quick local smoke run.

Usage:
    python scripts/make_kaggle_notebook.py
"""

from pathlib import Path

import base64

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "05_kaggle_guide.ipynb"

CELLS = []


def md(src):
    CELLS.append(nbf.v4.new_markdown_cell(src.strip("\n")))


FIG_DIR = Path(__file__).resolve().parent / "diagrams"
FIG_N = [0]


def fig(name, caption):
    # Markdown cell with a diagram embedded as a cell attachment (rendered from TikZ, see diagrams/build.py).
    FIG_N[0] += 1
    data = base64.b64encode((FIG_DIR / f"{name}.png").read_bytes()).decode("ascii")
    cell = nbf.v4.new_markdown_cell(
        f"![Figure {FIG_N[0]}](attachment:{name}.png)\n\n"
        f"*Figure {FIG_N[0]}. {caption}*"
    )
    cell["attachments"] = {f"{name}.png": {"image/png": data}}
    CELLS.append(cell)


def code(src):
    CELLS.append(nbf.v4.new_code_cell(src.strip("\n")))


# ---------------------------------------------------------------- title + hook
md(r"""
# Titanic 0.830: EDA, Women-Child Groups & Swarm Ensemble (Top Solution Guide)

**A complete, step-by-step Titanic - Machine Learning from Disaster solution that scores 0.83014 on the public leaderboard.**
From exploratory data analysis (EDA) and feature engineering to Random Forest, ExtraTrees and CatBoost models,
a particle swarm optimization (PSO) ensemble, and the family / ticket group rules that push the score past 0.83.
Everything is reproducible: run all cells and you get the same `submission.csv`.

If you are looking for a Titanic tutorial that goes beyond 0.78 with gender rules and plain Random Forests, and
want to see *why* each step helps (and which ideas failed), this notebook is for you.
""")

md(r"""
### In short

1. Women and children travelled in groups (families, people on the same ticket). Inside a group, they mostly
   all lived or all died.
2. We find those groups from surname, ticket and fare, plus Chris Deotte's TicketId as a backup.
3. We train 6 small tree models (3 Random Forests, 2 ExtraTrees, 1 CatBoost) on 2 versions of the data.
4. We average the 6 models with weights found by a few search algorithms (PSO, DE and others).
5. Simple group rules then fix the answer for whole groups that all died or all lived, and adult men and
   3rd-class boys need a higher probability before we predict "survived".

**Result: 0.83014 on the public leaderboard (347 of 418 correct).** We made 17 submissions, most of them
worse. All of them are compared near the end.

## Table of contents

1. [EDA: who survived the Titanic?](#1)
2. [Feature engineering: titles, women-child groups, families, TicketId](#2)
3. [How we measure progress, and why local scores and the leaderboard disagree](#3)
4. [Baselines: gender model and women-child-group rule](#4)
5. [Two views of the data (and why this is not leakage)](#5)
6. [The 6 models: Random Forest, ExtraTrees, CatBoost](#6)
7. [Blending the models: how the weights are found](#7)
8. [Group rules on top of the blend](#8)
9. [All approaches compared: every submission and what failed](#9)
10. [Final model and submission](#10)
11. [Lessons, FAQ, further improvements, credits](#11)
""")

LB_CELL = r"""
lb = pd.DataFrame([
    ("base_002", "Women-child-group (WCG) rule",                    0.84287, 0.80143, True),
    ("base_003", "WCG rule + kin rule",                             0.84512, 0.81339, True),
    ("v3",       "13-model swarm ensemble, logit pool + rail",      0.85634, 0.78708, False),
    ("v4",       "WCG-gated multi-swarm, men pool + male threshold", 0.85455, 0.79425, False),
    ("v5",       "16-model dual-view random subspace swarm",        0.84310, 0.80382, False),
    ("v6.2",     "7-family 15-model capped swarm",                  0.85634, 0.80143, False),
    ("v7",       "Forest6: 6 tree models, 2 views, 5-algo swarm + gate", 0.84003, 0.82296, True),
    ("v8",       "v7 + group_id + fare per person features",        0.84302, 0.81100, False),
    ("v9",       "v7 + 3rd-class female specialist swarm",          0.84400, 0.80143, False),
    ("v10",      "WCG-clean view + Konstantin view, prob pool",     0.84145, 0.80382, False),
    ("v7_9mod",  "9 models, 3 views, 5 families",                   0.84265, 0.81818, False),
    ("v12",      "Forest6 + Deotte TicketId rail",                  0.84130, 0.82535, True),
    ("v12b",     "Full T1 view + TicketId rail",                    0.84227, 0.81339, False),
    ("v12c",     "Forest7 (+1 CatBoost) + TicketId rail",           0.84265, 0.82535, False),
    ("v13",      "Forest6 + numeric ticket-neighbour rail",         0.84212, 0.81339, False),
    ("v14",      "Forest6 + SAFE TicketId rail (p >= 0.45)",        0.84130, 0.83014, True),
    ("v15",      "v14 + solo-female die rule",                      0.84220, 0.83014, False),
], columns=["run", "idea", "local_cv", "public_lb", "kept"])
lb["cv_minus_lb"] = (lb.local_cv - lb.public_lb).round(4)
lb.style.format(precision=5)
"""

# ---------------------------------------------------------------- setup
md(r"""
### Setup

All randomness uses `SEED = 2026`. Set the environment variable `TITANIC_FAST=1` for a 1-minute smoke run
(fewer trees, fewer folds); the default is the full run on a Kaggle CPU.
""")

code(r"""
import glob
import os
import string
import time
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from catboost import CatBoostClassifier
from matplotlib.colors import LinearSegmentedColormap
from scipy.optimize import differential_evolution
from scipy.special import expit, logit
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
""")

code(r"""
# ---- Run settings -----------------------------------------------------------
SEED = 2026
EPS = 1e-6

FAST = os.environ.get("TITANIC_FAST") == "1"   # quick smoke run for testing

N_REPEATS = 1 if FAST else 15      # 3-fold x 15 repeats = 45 CV splits
N_TREES = 60 if FAST else 1000     # trees per forest
CAT_ITERS = 60 if FAST else 320    # CatBoost boosting rounds
N_BAGS = 1 if FAST else 10         # seed bags for the final test prediction
N_JOBS = 4

T_START = time.time()


# ---- Find the competition data ----------------------------------------------
# Kaggle mounts the data somewhere under /kaggle/input; locally it is data/raw.
def find_data_dir():
    candidates = glob.glob("/kaggle/input/**/train.csv", recursive=True)
    candidates += ["data/raw/train.csv", "../data/raw/train.csv"]

    for path in candidates:
        folder = os.path.dirname(path)
        if os.path.exists(path) and os.path.exists(os.path.join(folder, "test.csv")):
            return folder

    raise FileNotFoundError(
        "Titanic train.csv / test.csv not found. Add the 'titanic' competition data to the notebook."
    )


DATA = find_data_dir()

train_raw = pd.read_csv(os.path.join(DATA, "train.csv"))
test_raw = pd.read_csv(os.path.join(DATA, "test.csv"))
y = train_raw["Survived"].astype(int).to_numpy()

print("Mode :", "FAST smoke run" if FAST else "FULL run")
print("Data :", DATA)
print("Train:", train_raw.shape, "| Test:", test_raw.shape)
""")

code(r"""
# ---- Plot style -------------------------------------------------------------
# One fixed palette for the whole notebook:
#   blue = died, orange = survived, aqua / yellow = other series, grey = neutral.
C_DIED = "#257de0"
C_SURV = "#f47230"
C_AQUA = "#00b894"
C_GOLD = "#f2a600"
C_GREY = "#b8bcc2"
C_GOOD = "#0aac23"
C_BAD = "#dc3c3d"
INK = "#191919"
INK_2 = "#666666"

plt.rcParams.update({
    "figure.dpi": 110,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#c9c9c9",
    "axes.linewidth": 0.8,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlecolor": INK,
    "axes.titlelocation": "left",
    "axes.titlepad": 10,
    "axes.labelcolor": INK_2,
    "axes.labelsize": 10,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "axes.axisbelow": True,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "grid.color": "#ececec",
    "grid.linewidth": 0.8,
    "xtick.color": INK_2,
    "ytick.color": INK_2,
    "legend.frameon": False,
    "font.family": "DejaVu Sans",
})

# Diverging map (blue - light grey - orange) and sequential map (white - orange).
CMAP_DIV = LinearSegmentedColormap.from_list("div", [C_DIED, "#f2f2f2", C_SURV])
CMAP_SEQ = LinearSegmentedColormap.from_list("seq", ["#fff6f0", C_SURV])


def rate_table(groups, target=None):
    # Survival rate and passenger count for each group value.
    target = y if target is None else target
    frame = pd.DataFrame({"group": np.asarray(groups), "survived": target})
    return frame.groupby("group")["survived"].agg(rate="mean", n="size")


def plot_rate(ax, table, title, xlabel="", color=C_SURV):
    # Bar chart of survival rate per group, each bar labelled "rate / n".
    labels = [str(i) for i in table.index]
    bars = ax.bar(labels, table["rate"], color=color, width=0.65, edgecolor="white", linewidth=2)

    mean_rate = y.mean()

    for bar, rate, n in zip(bars, table["rate"], table["n"]):
        # Lift a label above the dashed mean line when the two would cross.
        label_y = rate + 0.02
        if label_y < mean_rate + 0.02 and label_y + 0.12 > mean_rate:
            label_y = mean_rate + 0.03

        ax.text(
            bar.get_x() + bar.get_width() / 2,
            label_y,
            f"{rate:.0%}\nn={n}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=INK,
            bbox=dict(facecolor="white", edgecolor="none", pad=1),
            zorder=3,
        )

    ax.axhline(mean_rate, color=INK_2, lw=1, ls="--", zorder=1)
    ax.set_ylim(0, 1.15)
    ax.yaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("survival rate")
""")

# ---------------------------------------------------------------- 2 EDA
md(r"""
<a id="1"></a>
## 1. EDA: who survived the Titanic?

Exploratory data analysis for the Titanic dataset, chart by chart. Every chart ends with a **takeaway** and the
**decision** it led to - EDA is only useful if it changes the model. Colours are the same everywhere:
<span style="color:#257de0"><b>blue = died</b></span>, <span style="color:#f47230"><b>orange = survived</b></span>.
The dashed line in rate charts is the overall survival rate (38%).

| Column | Meaning | Notes |
|---|---|---|
| `Survived` | target, 1 = survived | train only |
| `Pclass` | ticket class 1 / 2 / 3 | proxy for wealth and deck position |
| `Name` | full name with title (Mr, Mrs, Miss, Master...) | title and surname are extracted |
| `Sex`, `Age` | sex, age in years | Age is 20% missing |
| `SibSp`, `Parch` | siblings / spouses, parents / children aboard | family size = SibSp + Parch + 1 |
| `Ticket`, `Fare` | ticket string, price of the **whole** ticket | shared tickets reveal travel groups |
| `Cabin`, `Embarked` | cabin number, port (C, Q, S) | Cabin is 77% missing |
""")

code(r"""
train_raw.head()
""")

md(r"""
### 2.1 Target balance and missing values
""")

code(r"""
fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), gridspec_kw={"width_ratios": [1, 1.3]})

# ---- Left: how many passengers survived -------------------------------------
counts = pd.Series(y).value_counts().reindex([0, 1])
ax = axes[0]
ax.barh(["Died", "Survived"], counts.values, color=[C_DIED, C_SURV], height=0.6)

for i, n in enumerate(counts.values):
    ax.text(n + 10, i, f"{n}  ({n / len(y):.0%})", va="center", color=INK)

ax.invert_yaxis()
ax.set_xlim(0, counts.max() * 1.3)
ax.grid(False, axis="y")
ax.grid(True, axis="x")
ax.set_title("Target balance (train, 891 passengers)")
ax.set_xlabel("passengers")

# ---- Right: share of missing values per column ------------------------------
missing = pd.concat(
    [train_raw.drop(columns="Survived").isna().mean(), test_raw.isna().mean()],
    axis=1,
    keys=["train", "test"],
)
missing = (missing[missing.max(axis=1) > 0] * 100).sort_values("train")

ax = axes[1]
pos = np.arange(len(missing))
ax.barh(pos - 0.18, missing["train"], height=0.34, color=C_AQUA, label="train")
ax.barh(pos + 0.18, missing["test"], height=0.34, color=C_GOLD, label="test")

for p, tr, te in zip(pos, missing["train"], missing["test"]):
    ax.text(tr + 1, p - 0.18, f"{tr:.1f}%", va="center", fontsize=8.5, color=INK)
    ax.text(te + 1, p + 0.18, f"{te:.1f}%", va="center", fontsize=8.5, color=INK)

ax.set_yticks(pos, missing.index)
ax.set_xlim(0, 95)
ax.grid(False, axis="y")
ax.grid(True, axis="x")
ax.set_title("Missing values per column")
ax.set_xlabel("% missing")
ax.legend(loc="lower right")

plt.tight_layout()
plt.show()
""")

md(r"""
38% of passengers survived, so "everyone died" is already 62% accurate. Cabin is 77% missing,
Age 20%, Embarked 2 rows (train) and Fare 1 row (test).
**Decision:** keep "cabin known" and the deck letter instead of the cabin number; fill Age from title + class;
fill Embarked with "S" (both passengers boarded at Southampton) and Fare with the class + port median.
""")

md(r"""
### 2.2 Sex and passenger class: the two strongest signals
""")

code(r"""
fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), gridspec_kw={"width_ratios": [1, 1.2, 2]})

# ---- Sex --------------------------------------------------------------------
plot_rate(axes[0], rate_table(train_raw["Sex"]), "By sex")

# ---- Ticket class -----------------------------------------------------------
plot_rate(axes[1], rate_table(train_raw["Pclass"]), "By ticket class", xlabel="Pclass")

# ---- Sex x class ------------------------------------------------------------
sex_class = train_raw["Sex"].str[0].str.upper() + " / P" + train_raw["Pclass"].astype(str)
table = rate_table(sex_class).sort_values("rate")
plot_rate(axes[2], table, "By sex and class (F = female, M = male)")

plt.tight_layout()
plt.show()

gender_rule_acc = ((train_raw["Sex"] == "female").astype(int) == y).mean()
print(f"'All women live, all men die' accuracy on train: {gender_rule_acc:.3f}")
""")

md(r"""
Women survived at 74%, men at 19%. The simple gender rule is already **78.7% accurate**.
1st and 2nd class women almost all lived (97% / 92%), but **3rd class women are a coin flip (50%)**.
2nd and 3rd class men almost all died.
**Decision:** the hard part of Titanic is not men vs women. It is *which 3rd class women die* and
*which boys live*. All later work focuses on those two small groups.
""")

md(r"""
### 2.3 Title: the best single feature

The title inside the name (Mr, Mrs, Miss, Master) combines sex, age and marital status in one word.
"Master" was used for boys, which makes it the cleanest way to find male children - even when Age is missing.
""")

code(r"""
raw_title = train_raw["Name"].str.extract(r",\s*([^\.]+)\.")[0]
title_eda = raw_title.where(raw_title.isin(["Mr", "Mrs", "Miss", "Master"]), "Other")
order = ["Mr", "Other", "Master", "Miss", "Mrs"]

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))

# ---- Left: passengers per title, split by outcome ---------------------------
died = title_eda[y == 0].value_counts().reindex(order, fill_value=0)
lived = title_eda[y == 1].value_counts().reindex(order, fill_value=0)

ax = axes[0]
ax.bar(order, died, color=C_DIED, label="died", edgecolor="white", linewidth=2)
ax.bar(order, lived, bottom=died, color=C_SURV, label="survived", edgecolor="white", linewidth=2)
ax.set_title("Passengers per title")
ax.set_ylabel("passengers")
ax.legend()

# ---- Right: survival rate per title -----------------------------------------
plot_rate(axes[1], rate_table(title_eda).reindex(order), "Survival rate per title")

plt.tight_layout()
plt.show()
""")

md(r"""
"Mr" is 58% of the train set and only 16% of them lived. "Master" (boys) survived at 57%,
more than three times the rate of men.
**Decision:** title (Mr / Master / Miss / Mrs / Rare) is a core feature, and a boy is defined as title == "Master".
""")

md(r"""
### 2.4 Who survived? Person type x class

Split everyone into **man**, **woman** and **boy** (title Master) and cross it with class. This one heatmap
summarises most of the Titanic story ("women and children first").
""")

code(r"""
person = np.where(
    raw_title == "Master",
    "boy",
    np.where(train_raw["Sex"] == "female", "woman / girl", "man"),
)

heat = pd.DataFrame({"person": person, "Pclass": train_raw["Pclass"], "survived": y})
rate = heat.pivot_table(index="person", columns="Pclass", values="survived", aggfunc="mean")
size = heat.pivot_table(index="person", columns="Pclass", values="survived", aggfunc="size")

rate = rate.reindex(["woman / girl", "boy", "man"])
size = size.reindex(["woman / girl", "boy", "man"])
annot = rate.apply(lambda col: col.map(lambda v: f"{v:.0%}"))
annot = annot + "\n" + size.apply(lambda col: col.map(lambda v: f"n={v}"))

fig, ax = plt.subplots(figsize=(7, 3.4))
sns.heatmap(
    rate,
    annot=annot,
    fmt="",
    cmap=CMAP_SEQ,
    vmin=0,
    vmax=1,
    linewidths=2,
    linecolor="white",
    cbar_kws={"label": "survival rate", "format": plt.matplotlib.ticker.PercentFormatter(1.0)},
    annot_kws={"color": INK, "fontsize": 10},
    ax=ax,
)
ax.set_title("Survival rate by person type and class")
ax.set_xlabel("Pclass")
ax.set_ylabel("")
ax.grid(False)
plt.tight_layout()
plt.show()
""")

md(r"""
1st/2nd class boys **all** survived (100%), 3rd class boys only about 1 in 3.
3rd class women 50%. Men below 40% everywhere.
**Decision:** two "uncertain" cells - 3rd class women and 3rd class boys - decide the leaderboard score.
Later we use a stricter threshold (the *gate*) for men and 3rd class boys.
""")

md(r"""
### 2.5 Age
""")

code(r"""
age = train_raw["Age"]
bins = [0, 5, 12, 18, 30, 45, 60, 81]
labels = ["0-4", "5-11", "12-17", "18-29", "30-44", "45-59", "60+"]

fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))

# ---- Left: stacked age histogram --------------------------------------------
ax = axes[0]
ax.hist(
    [age[y == 0].dropna(), age[y == 1].dropna()],
    bins=np.arange(0, 85, 5),
    stacked=True,
    color=[C_DIED, C_SURV],
    label=["died", "survived"],
    edgecolor="white",
    linewidth=1.5,
)
ax.set_title("Age distribution (177 passengers with no age left out)")
ax.set_xlabel("age (years)")
ax.set_ylabel("passengers")
ax.legend()

# ---- Right: survival rate per age band --------------------------------------
age_band = pd.cut(age, bins=bins, labels=labels, right=False)
table = rate_table(age_band.astype(str)).reindex(labels)
plot_rate(axes[1], table, "Survival rate per age band", xlabel="age band")

plt.tight_layout()
plt.show()
""")

md(r"""
Children under 5 are the only age band with a clear survival jump (about 70%).
After 12 years, age matters much less than sex and class.
**Decision:** use age bins, not raw age, and lean on the title "Master" for boys (it is never missing).
""")

md(r"""
### 2.6 Fare, shared tickets and fare per person
""")

code(r"""
all_tickets = pd.concat([train_raw["Ticket"], test_raw["Ticket"]])
ticket_size = train_raw["Ticket"].map(all_tickets.value_counts())
fare_pp = train_raw["Fare"] / ticket_size

fig, axes = plt.subplots(1, 2, figsize=(13, 3.8))

# ---- Left: fare per person by class and outcome -----------------------------
plot_df = pd.DataFrame({
    "Pclass": train_raw["Pclass"],
    "fare per person": fare_pp.clip(lower=1),
    "outcome": np.where(y == 1, "survived", "died"),
})
sns.boxplot(
    data=plot_df,
    x="Pclass",
    y="fare per person",
    hue="outcome",
    hue_order=["died", "survived"],
    palette=[C_DIED, C_SURV],
    width=0.6,
    fliersize=2,
    linewidth=1,
    ax=axes[0],
)
axes[0].set_yscale("log")
axes[0].set_title("Fare per person (log scale) by class")
axes[0].legend(title="")

# ---- Right: survival rate by ticket group size ------------------------------
plot_rate(
    axes[1],
    rate_table(ticket_size.clip(upper=7)),
    "Survival rate by people on the same ticket (7 = 7+)",
    xlabel="passengers sharing the ticket (train + test)",
)

plt.tight_layout()
plt.show()

print(f"Passengers who share their ticket with someone: {(ticket_size > 1).mean():.0%}")
""")

md(r"""
`Fare` is the price of the whole *ticket*, not of one person, and over half of the passengers
share a ticket. Fare per person separates the three classes much more cleanly. Small ticket groups (2-4)
survived most; solo travellers and very large groups did worst.
**Decision:** use fare per person instead of fare, and use shared tickets to *find travel groups*.
That is the seed of the women-child-group idea in section 2.
""")

md(r"""
### 2.7 Port of embarkation: a class effect in disguise
""")

code(r"""
port = train_raw["Embarked"].fillna("S")

fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))

# ---- Left: survival rate per port -------------------------------------------
plot_rate(axes[0], rate_table(port).reindex(["C", "Q", "S"]), "Survival rate per port", xlabel="port")

# ---- Right: class mix per port (100% stacked) -------------------------------
mix = pd.crosstab(port, train_raw["Pclass"], normalize="index").reindex(["C", "Q", "S"])
class_colors = [C_GOLD, C_AQUA, C_GREY]

ax = axes[1]
left = np.zeros(len(mix))
for pclass, color in zip(mix.columns, class_colors):
    ax.barh(mix.index, mix[pclass], left=left, color=color, height=0.6,
            edgecolor="white", linewidth=2, label=f"class {pclass}")
    for i, (share, start) in enumerate(zip(mix[pclass], left)):
        if share > 0.08:
            ax.text(start + share / 2, i, f"{share:.0%}", ha="center", va="center", color=INK, fontsize=9)
    left += mix[pclass].to_numpy()

ax.invert_yaxis()
ax.grid(False)
ax.set_xlim(0, 1)
ax.xaxis.set_major_formatter(plt.matplotlib.ticker.PercentFormatter(1.0))
ax.set_title("Class mix per port")
ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))

plt.tight_layout()
plt.show()
""")

md(r"""
Cherbourg (C) passengers survived more, but half of them travelled 1st class.
Queenstown (Q) and Southampton (S) were mostly 3rd class.
**Decision:** port adds little once class is known. Keep it as a weak feature only.
""")

md(r"""
### 2.8 Family size
""")

code(r"""
family_size = (train_raw["SibSp"] + train_raw["Parch"] + 1).clip(upper=8)

fig, axes = plt.subplots(1, 2, figsize=(13, 3.6))

# ---- Left: passengers per family size ---------------------------------------
died = family_size[y == 0].value_counts().sort_index()
lived = family_size[y == 1].value_counts().reindex(died.index, fill_value=0)

ax = axes[0]
ax.bar(died.index, died, color=C_DIED, label="died", edgecolor="white", linewidth=2)
ax.bar(died.index, lived, bottom=died, color=C_SURV, label="survived", edgecolor="white", linewidth=2)
ax.set_title("Passengers per family size (8 = 8+)")
ax.set_xlabel("family size (SibSp + Parch + 1)")
ax.set_ylabel("passengers")
ax.legend()

# ---- Right: survival rate per family size -----------------------------------
plot_rate(axes[1], rate_table(family_size), "Survival rate per family size", xlabel="family size")

plt.tight_layout()
plt.show()
""")

md(r"""
60% of passengers travelled alone and only 30% of them lived. Families of 2-4 did best;
families of 5+ (almost all 3rd class) mostly died together.
**Decision:** family size bins are useful, but the bigger win is to treat **the family itself** as a unit:
if the mother and children in your family died, you probably did too (section 2).
""")

md(r"""
### 2.9 Correlation heatmap
""")

code(r"""
corr_df = pd.DataFrame({
    "Survived": y,
    "female": (train_raw["Sex"] == "female").astype(int),
    "boy (Master)": (raw_title == "Master").astype(int),
    "Pclass": train_raw["Pclass"],
    "Age": train_raw["Age"],
    "SibSp": train_raw["SibSp"],
    "Parch": train_raw["Parch"],
    "family size": train_raw["SibSp"] + train_raw["Parch"] + 1,
    "log fare pp": np.log1p(fare_pp),
    "ticket size": ticket_size,
    "cabin known": train_raw["Cabin"].notna().astype(int),
})
corr = corr_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

fig, ax = plt.subplots(figsize=(8.5, 6.5))
sns.heatmap(
    corr,
    mask=mask,
    cmap=CMAP_DIV,
    vmin=-1,
    vmax=1,
    center=0,
    annot=True,
    fmt=".2f",
    annot_kws={"fontsize": 8, "color": INK},
    linewidths=2,
    linecolor="white",
    cbar_kws={"label": "Pearson correlation", "shrink": 0.8},
    ax=ax,
)
ax.set_title("Correlation between simple features (lower triangle)")
ax.grid(False)
plt.tight_layout()
plt.show()
""")

md(r"""
`female` (+0.54), `Pclass` (-0.34), `cabin known` (+0.32) and fare per person correlate most with
survival. Pclass, fare and cabin are strongly linked to each other (all measure wealth), and so are SibSp, Parch
and family size.
**Decision:** shallow tree models handle these overlaps well; no need for heavy feature selection.

### EDA summary

| Finding | Evidence | What we did |
|---|---|---|
| Sex is the main signal | women 74% vs men 19% | gender rule as the first baseline |
| 3rd class women and boys are uncertain | 50% and about 33% survival | group features + gate for these subgroups |
| Title finds boys even when Age is missing | Master 57% vs Mr 16% | `title` feature, boy = Master |
| Fare is per ticket, not per person | over half share a ticket | `fare_pp`, ticket groups |
| Families share a fate | families of 5+ mostly died | women-child groups (next section) |
""")

# ---------------------------------------------------------------- 3 features
md(r"""
<a id="2"></a>
## 2. Feature engineering: titles, women-child groups, families, TicketId

The single most important idea on Titanic comes from Chris Deotte's
[Titanic WCG + XGBoost 0.84688](https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688):

> Women and children (boys with title "Master") who travel together **usually all survive or all die together.**

So the key feature is not age or fare but *what happened to the other women and children in your group*.
Below, groups are built with **union-find** over three links:

1. same exact ticket,
2. same surname + class + port with nearby ticket numbers (difference $\le 15$) and similar fare per person,
3. same surname + class + ticket stem + port for passengers with family on board.

All of this is **target-free** (no `Survived` used), so it is safe to compute on train + test together.
""")

code(r"""
TITLE_MAP = {
    "Mr": "Mr", "Master": "Master",
    "Miss": "Miss", "Mlle": "Miss", "Ms": "Miss",
    "Mrs": "Mrs", "Mme": "Mrs", "Lady": "Mrs", "the Countess": "Mrs", "Dona": "Mrs",
    "Dr": "Rare", "Rev": "Rare", "Col": "Rare", "Major": "Rare", "Capt": "Rare",
    "Sir": "Rare", "Don": "Rare", "Jonkheer": "Rare",
}


def parse_raw_title(name):
    return name.split(",", 1)[1].split(".", 1)[0].strip()


def parse_title(name, sex=None):
    raw = parse_raw_title(name)
    if raw == "Dr" and sex == "female":
        return "Mrs"
    return TITLE_MAP.get(raw, "Rare")


def assign_groups(df):
    # Union-Find over ticket, surname + ticket-number, and family ticket-stem links.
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

    # Link 1: identical ticket string.
    for _, idx in df.groupby("Ticket").groups.items():
        pos = list(idx)
        for k in pos[1:]:
            union(pos[0], k)

    # Link 2: same surname/class/port, ticket numbers within 15, fare per person within 1.5.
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

    # Link 3: people with family aboard sharing surname/class/ticket stem/port.
    fam_mask = df["family_size"] > 1
    fam_key = (df["surname"] + "|" + df["Pclass"].astype(str) + "|"
               + df["Ticket"].str[:-1] + "|" + df["Embarked"])
    for _, idx in df[fam_mask].groupby(fam_key[fam_mask]).groups.items():
        if len(idx) < 2:
            continue
        pos = list(idx)
        for a in range(len(pos)):
            for b in range(a + 1, len(pos)):
                if abs(fpp[pos[a]] - fpp[pos[b]]) <= 2.5:
                    union(pos[a], pos[b])

    roots = pd.Series([find(i) for i in range(n)], index=df.index)
    df["group_id"] = pd.factorize(roots)[0]
    df["group_size"] = df["group_id"].map(df["group_id"].value_counts())
    return df


def build_frames(train, test):
    # Train and test are stacked so that groups can span both files.
    df = pd.concat([train, test], ignore_index=True)

    # ---- Fill the few missing values ----
    df["Embarked"] = df["Embarked"].fillna("S")
    class_port_median = df.groupby(["Pclass", "Embarked"])["Fare"].transform("median")
    df["Fare"] = df["Fare"].fillna(class_port_median)

    # ---- Name based features ----
    df["title"] = [parse_title(name, sex) for name, sex in zip(df["Name"], df["Sex"])]
    df["surname"] = df["Name"].map(lambda s: s.split(",", 1)[0].strip())

    # ---- Person type ----
    df["is_female"] = (df["Sex"] == "female").astype(int)
    df["is_boy"] = (df["title"] == "Master").astype(int)

    # Women-and-children: the people "women and children first" applied to.
    df["wcg_member"] = ((df["is_female"] == 1) | (df["is_boy"] == 1)).astype(int)

    # ---- Family and ticket ----
    df["family_size"] = df["SibSp"] + df["Parch"] + 1
    df["ticket_size"] = df["Ticket"].map(df["Ticket"].value_counts())
    df["fare_pp"] = df["Fare"] / df["ticket_size"]

    # ---- Travel groups (union-find) ----
    df = assign_groups(df)

    # ---- Split back into train and test ----
    n_train = len(train)
    X_tr = df.iloc[:n_train].drop(columns=["Survived"]).reset_index(drop=True)
    X_te = df.iloc[n_train:].drop(columns=["Survived"]).reset_index(drop=True)
    return X_tr, X_te


X, X_test = build_frames(train_raw, test_raw)

n_groups = X["group_id"].nunique()
print("Travel groups found       :", n_groups)
print("Women / children in test  :", X_test["wcg_member"].sum())

X[["Name", "title", "wcg_member", "group_id", "group_size", "fare_pp"]].head(8)
""")

md(r"""
### Example: one family, one fate

The Andersson family (3rd class, ticket 347082) is a classic case. Every woman and child in the group died -
in the test set, a family member of a group like this should be predicted **died** even if she is female.
""")

code(r"""
example = X.assign(Survived=y)
example = example[example["Ticket"] == "347082"]

example[["Name", "title", "Age", "Pclass", "Ticket", "group_size", "wcg_member", "Survived"]]
""")

md(r"""
### Do women-child groups really live or die together?

For every train group with at least 2 women or children, count how many of them survived.
""")

code(r"""
is_wc = X["wcg_member"] == 1

wc_groups = (
    pd.DataFrame({"group": X.loc[is_wc, "group_id"], "survived": y[is_wc]})
    .groupby("group")["survived"]
    .agg(share="mean", size="count")
)
wc_groups = wc_groups[wc_groups["size"] >= 2]

outcome = np.select(
    [wc_groups["share"] == 0, wc_groups["share"] == 1],
    ["all died", "all lived"],
    default="mixed",
)
outcome_counts = pd.Series(outcome).value_counts().reindex(["all died", "mixed", "all lived"])
unanimous = 1 - outcome_counts["mixed"] / outcome_counts.sum()

fig, ax = plt.subplots(figsize=(8, 3.2))
bars = ax.bar(
    outcome_counts.index,
    outcome_counts.values,
    color=[C_DIED, C_GREY, C_SURV],
    width=0.6,
    edgecolor="white",
    linewidth=2,
)
for bar, n in zip(bars, outcome_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, n + 0.5, f"{n} groups", ha="center", color=INK)

ax.set_ylim(0, outcome_counts.max() * 1.25)
ax.set_ylabel("women-child groups")
ax.set_title(f"Outcome inside women-child groups (train): {unanimous:.0%} are unanimous")
plt.tight_layout()
plt.show()
""")

md(r"""
In most women-child groups, everyone shared the same fate: the chart has two big spikes at 0
and 1. The whole solution is built on this. A 3rd-class woman whose sister died very likely died too; a boy
whose mother lived very likely lived.
""")

md(r"""
### Deotte TicketId: a second way to find groups

Some families bought tickets with the same stem but a different last digit. Chris Deotte's TicketId joins
`Pclass - Ticket without last char - Fare - Embarked`. We use it as a **backup group key**, only for passengers
the union-find groups say nothing about.
""")

code(r"""
def make_deotte_ticket_id(raw_df, fare_fill):
    emb = raw_df["Embarked"].fillna("S").astype(str)
    fare = raw_df["Fare"].fillna(float(fare_fill)).round(2).astype(str)
    return (raw_df["Pclass"].astype(str) + "-" + raw_df["Ticket"].astype(str).str[:-1]
            + "-" + fare + "-" + emb).to_numpy()


print(make_deotte_ticket_id(train_raw.head(5), train_raw.Fare.median()))
""")

# ---------------------------------------------------------------- 4 validation
md(r"""
<a id="3"></a>
## 3. How we measure progress, and why local scores and the leaderboard disagree

* **Split:** `RepeatedStratifiedKFold(n_splits=3, n_repeats=15, random_state=2026)`, stratified on
  *survived x women-child member*, so each fold has the same mix of the groups the rules act on.
  3 folds (not 5 or 10) because group features need enough labelled relatives in the training part.
* **Metric:** accuracy (the competition metric), plus log loss and Brier score to rank ensembles more stably.
* **Every** label-dependent feature (group survival, family survival rate) is rebuilt *inside each fold*
  from the training part only.

What we learned the hard way:

* Fold-split noise is small (< 0.5 points over 15 repeats), but **sample noise is large**: 418 test rows means
  a 95% interval of about $\pm 3.5$ points on the leaderboard.
* Local CV was 1-4 points above the leaderboard in every run, and the gap was larger for complex models.
* Sanity checks run in the project: training on shuffled labels gives about 0.62 (= majority class, so no leak);
  adversarial validation train vs test gives AUC about 0.5 (same distribution).
""")


md(r"""
The picture below shows the idea. The training rows are split into 3 parts. Each part takes one turn as the
"exam" (dark) while the model learns from the other two (white). Then we shuffle and do it again, 15 times,
which gives 45 scores to average instead of one lucky or unlucky split.
""")

fig("cv", "Repeated 3-fold cross-validation. Each row is one split: the model learns from the white rows and is scored on the dark ones. The first 3 of 15 repeats are shown.")

code(r"""
def wcg_strat_key(X, y):
    return np.array([f"{a}_{b}" for a, b in zip(y, X["wcg_member"].to_numpy())])


rskf = RepeatedStratifiedKFold(n_splits=3, n_repeats=N_REPEATS, random_state=SEED)
SPLITS = list(rskf.split(X, wcg_strat_key(X, y)))
print(len(SPLITS), "train/validation splits")
""")

# ---------------------------------------------------------------- 5 baselines
md(r"""
<a id="4"></a>
## 4. Baselines: gender model and women-child-group rule

Before any machine learning, the rule from section 2:

* men die, women live (gender model),
* **except** women and boys whose whole known group died -> die,
* and boys whose whole known group lived (or 1st/2nd-class boys) -> live.

These two overrides are what we call **rails**: hard rules that pin a probability near 0 or 1.
""")

code(r"""
def group_rails(X_tr, y_tr, X_un):
    # Die / live rails for unlabeled rows, from labeled women-child group members.
    y_arr = np.asarray(y_tr, dtype=float)
    member_tr = (X_tr["wcg_member"] == 1).to_numpy()
    group_tr = X_tr["group_id"].to_numpy()

    # Survivors and labelled members per women-child group.
    survivors = pd.Series(y_arr[member_tr]).groupby(group_tr[member_tr]).sum()
    members = pd.Series(y_arr[member_tr]).groupby(group_tr[member_tr]).count()

    # Look the counts up for the unlabeled rows (0 = group not seen in training).
    n_survived = X_un["group_id"].map(survivors).fillna(0.0).to_numpy(float)
    n_known = X_un["group_id"].map(members).fillna(0.0).to_numpy(float)

    member_un = (X_un["wcg_member"] == 1).to_numpy()
    is_boy = (X_un["is_boy"] == 1).to_numpy()
    pclass = X_un["Pclass"].to_numpy()

    all_died = member_un & (n_known >= 1) & (n_survived == 0)
    all_lived = member_un & (n_known >= 1) & (n_survived == n_known)

    # 1st / 2nd-class boys lived unless their group is known to have died.
    rich_boy = is_boy & (pclass <= 2) & ~all_died

    rail_die = all_died
    rail_live = all_lived | rich_boy
    return rail_die, rail_live


def apply_rail(p, rail_die, rail_live, low=0.06, high=0.94):
    p = np.asarray(p, dtype=float)
    p = np.where(rail_die, np.minimum(p, low), p)
    return np.where(rail_live, np.maximum(p, high), p)


acc_gender = []
acc_wcg = []
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

for tr_idx, va_idx in skf.split(X, y):
    X_va = X.iloc[va_idx]

    # Gender model: every woman lives, every man dies.
    p_gender = X_va["is_female"].to_numpy().astype(float)
    acc_gender.append(accuracy_score(y[va_idx], p_gender >= 0.5))

    # WCG rule: the gender model plus the two group rails.
    rail_die, rail_live = group_rails(X.iloc[tr_idx], y[tr_idx], X_va)
    p_wcg = apply_rail(p_gender, rail_die, rail_live)
    acc_wcg.append(accuracy_score(y[va_idx], p_wcg >= 0.5))

print(f"Gender model CV : {np.mean(acc_gender):.4f}   (public LB about 0.766)")
print(f"WCG rule CV     : {np.mean(acc_wcg):.4f}   (our public LB 0.80143)")
""")

md(r"""
A two-line rule beats most tuned ML models on this competition. Adding a "kin" variant of the rule
reached 0.81339 on the leaderboard. The question for the rest of the notebook: *can ML fix the remaining
mistakes - mostly 3rd-class women and solo boys - without breaking the rule?*
""")

# ---------------------------------------------------------------- 6 views
md(r"""
<a id="5"></a>
## 5. Two views of the data (and why this is not leakage)

The models see two "views" of the data, based on Gunes Evitan's
[Titanic advanced feature engineering tutorial](https://www.kaggle.com/code/gunesevitan/titanic-advanced-feature-engineering-tutorial)
and the Konstantin family-survival feature
([Titanic top 4% with ensemble modeling](https://www.kaggle.com/code/konstantinmasich/titanic-0-82-0-83)):

* **SurviveRate**: median survival of a passenger's surname and of their ticket, using **only training labels**
  and only for surnames / tickets that appear in *both* the labelled and the unlabelled part.
* **View T0**: 26 binned and one-hot features + SurviveRate.
* **View T1**: same, but adult men ("Mr") cannot get a SurviveRate above the base rate. A man whose wife survived
  did not survive because of her - this clip removes a misleading signal.
""")

md(r"""
### Why this is not leakage

1. SurviveRate only uses known training answers (inside CV: only the training part). Test answers are never used.
2. We do look at test rows, but only to count things that do not need answers, like how many people share a
   ticket. Every notebook that joins train and test does the same.
3. Train and test are each scaled on their own.
4. No guessing against the leaderboard, and no looking up real passenger fates by name.
""")

code(r"""
def build_view_t(raw_tr, y_tr, raw_un, clip_mr=False):
    d_tr = raw_tr.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    d_tr["Survived"] = np.asarray(y_tr, dtype=float)
    d_un = raw_un.drop(columns=["Survived"], errors="ignore").reset_index(drop=True).copy()
    all_df = pd.concat([d_tr, d_un], axis=0).reset_index(drop=True)

    for df in (d_tr, d_un, all_df):
        df["Embarked"] = df["Embarked"].fillna(df["Embarked"].mode()[0])
        df["Fare"] = df["Fare"].fillna(df["Fare"].median())
        df["Age"] = df.groupby(["Sex", "Pclass"])["Age"].transform(lambda s: s.fillna(s.median()))
        df["Cabin_Letter"] = df["Cabin"].apply(lambda s: s[0] if pd.notnull(s) else "Z")
        df["Cabin_Letter"] = (df["Cabin_Letter"].replace(["A", "B", "C", "T"], "ABCT")
                              .replace(["D", "E"], "DE").replace(["F", "G"], "FG"))
        df["FareBin"] = pd.qcut(df["Fare"], q=13, duplicates="drop")
        df["AgeBin"] = pd.qcut(df["Age"], q=10, duplicates="drop")
        df["Accompany"] = df["SibSp"] + df["Parch"] + 1
        df["AccompanyBins"] = df["Accompany"].apply(
            lambda x: 1 if x == 1 else 2 if 1 < x < 5 else 3 if 4 < x < 7 else 4)
        df["TicketCount"] = df.groupby("Ticket")["Ticket"].transform("count")
        df["Title"] = df["Name"].apply(lambda x: x.split(",")[1].split(".")[0].strip())
        df["Married"] = (df["Title"] == "Mrs").astype(int)
        df["Title"] = df["Title"].replace(["Mrs", "Miss", "Ms", "Mme", "Lady", "Mlle", "Dona"], "Miss/Mrs")
        df["Title"] = df["Title"].replace(
            ["Don", "Rev", "Dr", "Major", "Sir", "Col", "Capt", "Jonkheer", "the Countess"],
            "Royal/Profession")
        df["FamilyName"] = df["Name"].apply(
            lambda x: "".join(c for c in x.split("()")[0].split(",")[0] if c not in string.punctuation).strip())

    a = all_df.iloc[: len(d_tr)].copy()
    b = d_un.copy()

    # Survival medians for surnames / tickets shared by labelled and unlabelled rows.
    cf = set(a["FamilyName"].unique()) & set(b["FamilyName"].unique())
    ct = set(a["Ticket"].unique()) & set(b["Ticket"].unique())
    fg = a.groupby("FamilyName")[["Survived", "Accompany"]].median(numeric_only=True)
    tg = a.groupby("Ticket")[["Survived", "TicketCount"]].median(numeric_only=True)
    fsr = {i: r["Survived"] for i, r in fg.iterrows() if i in cf and r["Accompany"] > 1}
    tsr = {i: r["Survived"] for i, r in tg.iterrows() if i in ct and r["TicketCount"] > 1}
    ms = float(np.mean(y_tr))

    for df in (a, b):
        sr = 0.5 * (np.array([fsr.get(x, ms) for x in df["FamilyName"]], dtype=float)
                    + np.array([tsr.get(x, ms) for x in df["Ticket"]], dtype=float))
        sna = 0.5 * (np.array([1.0 if x in fsr else 0.0 for x in df["FamilyName"]], dtype=float)
                     + np.array([1.0 if x in tsr else 0.0 for x in df["Ticket"]], dtype=float))
        if clip_mr:
            # View T1: an adult man never inherits a better-than-average family survival rate.
            over = (df["Title"] == "Mr").to_numpy() & (sr > ms)
            sr = np.where(over, ms, sr)
            sna = np.where(over, 0.0, sna)
        df["SurviveRate"] = sr
        df["SurviveRate_NA"] = sna
        for feat in ["Embarked", "Sex", "Cabin_Letter", "Title", "AccompanyBins", "AgeBin", "FareBin"]:
            df[feat] = LabelEncoder().fit_transform(df[feat].astype(str))

    ohe_f = ["Pclass", "Sex", "Embarked", "Cabin_Letter", "AccompanyBins", "Title"]
    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore").fit(a[ohe_f])
    a = pd.concat([a, pd.DataFrame(enc.transform(a[ohe_f]), columns=enc.get_feature_names_out(ohe_f),
                                   index=a.index)], axis=1)
    b = pd.concat([b, pd.DataFrame(enc.transform(b[ohe_f]), columns=enc.get_feature_names_out(ohe_f),
                                   index=b.index)], axis=1)
    drop_c = ohe_f + ["PassengerId", "Survived", "Name", "Age", "Fare", "SibSp", "Parch",
                      "Ticket", "Cabin", "Accompany", "FamilyName"]
    cols = [c for c in a.columns if c not in drop_c]
    return StandardScaler().fit_transform(a[cols]), StandardScaler().fit_transform(b[cols])


def build_views(raw_tr, y_tr, raw_un):
    T0 = build_view_t(raw_tr, y_tr, raw_un, clip_mr=False)
    T1 = build_view_t(raw_tr, y_tr, raw_un, clip_mr=True)
    return {"t0": T0, "t1": T1}


v = build_views(train_raw, y, test_raw)
print("view T0 train/test:", v["t0"][0].shape, v["t0"][1].shape)
""")

# ---------------------------------------------------------------- 7 zoo
md(r"""
<a id="6"></a>
## 6. The 6 models: Random Forest, ExtraTrees, CatBoost

After trying 15+ model types (logistic regression, SVM, KNN, LightGBM, XGBoost, MLP, TabICL), the stable winners
were **shallow, heavily regularised trees**. Depth 7 and min 6-8 samples per leaf stop them from memorising
individual families. Diversity comes from the two views, gini vs entropy, and bagging (RF) vs random splits (ET).
""")

code(r"""
def build_zoo(seed, n_jobs=N_JOBS):
    rf = dict(n_estimators=N_TREES, max_depth=7, max_features="sqrt", n_jobs=n_jobs)
    return {
        "t0_rf_g7": ("t0", RandomForestClassifier(min_samples_leaf=8, criterion="gini", random_state=seed, **rf)),
        "t1_rf_e7": ("t1", RandomForestClassifier(min_samples_leaf=7, criterion="entropy", random_state=seed + 1, **rf)),
        "t1_rf_g7": ("t1", RandomForestClassifier(min_samples_leaf=8, criterion="gini", random_state=seed + 2, **rf)),
        "t0_et_g7": ("t0", ExtraTreesClassifier(min_samples_leaf=7, criterion="gini", random_state=seed, **rf)),
        "t1_et_e7": ("t1", ExtraTreesClassifier(min_samples_leaf=6, criterion="entropy", random_state=seed + 1, **rf)),
        "t1_cat": ("t1", CatBoostClassifier(
            iterations=CAT_ITERS, depth=4, learning_rate=0.025, l2_leaf_reg=10.0, rsm=0.22, subsample=0.75,
            bootstrap_type="Bernoulli", verbose=False, allow_writing_files=False, thread_count=n_jobs,
            random_seed=seed)),
    }


MODELS = list(build_zoo(SEED))
print(MODELS)
""")

md(r"""
### Out-of-fold predictions (45 splits)

For every split we rebuild the views *and* the group rails from the training part only, then store each model's
validation probabilities. This takes most of the runtime.
""")

code(r"""
def tid_rails(raw_tr, y_tr, raw_un, X_tr, X_un, rd_base, rl_base):
    # Deotte TicketId rails, only for rows the union-find groups left undecided.
    y_arr = np.asarray(y_tr, dtype=int)
    fare_fill = float(raw_tr["Fare"].median())
    tid_tr = make_deotte_ticket_id(raw_tr, fare_fill)
    tid_un = make_deotte_ticket_id(raw_un, fare_fill)

    wcg_tr = (X_tr["wcg_member"] == 1).to_numpy()
    wcg_un = (X_un["wcg_member"] == 1).to_numpy()

    # Survivors and members per TicketId, counted over labelled women and children.
    sum_map = pd.Series(y_arr[wcg_tr]).groupby(tid_tr[wcg_tr]).sum().to_dict()
    cnt_map = pd.Series(y_arr[wcg_tr]).groupby(tid_tr[wcg_tr]).count().to_dict()
    un_sum = pd.Series(tid_un).map(sum_map).fillna(0.0).to_numpy(float)
    un_cnt = pd.Series(tid_un).map(cnt_map).fillna(0.0).to_numpy(float)

    tid_die = wcg_un & (un_cnt >= 1.0) & (un_sum == 0.0)
    tid_live = wcg_un & (un_cnt >= 1.0) & (un_sum == un_cnt)

    # Only rows that no group rail has decided yet can be changed.
    free = ~rd_base & ~rl_base
    return rd_base | (free & tid_die), rl_base | (free & tid_live)


n_rep = N_REPEATS
n_rows = len(y)

# OOF probabilities: one value per model, per repeat, per passenger.
P_oof = np.zeros((len(MODELS), n_rep, n_rows))

# Rail masks per repeat: group rails (B) and group + TicketId rails (T).
RD_B = np.zeros((n_rep, n_rows), dtype=bool)
RL_B = np.zeros((n_rep, n_rows), dtype=bool)
RD_T = np.zeros((n_rep, n_rows), dtype=bool)
RL_T = np.zeros((n_rep, n_rows), dtype=bool)

t_oof = time.time()

for i, (tr_idx, va_idx) in enumerate(SPLITS):
    rep = i // 3
    raw_tr = train_raw.iloc[tr_idx]
    raw_va = train_raw.iloc[va_idx]

    # 1) Views are rebuilt from the training part only.
    views = build_views(raw_tr, y[tr_idx], raw_va)

    # 2) Fit the 6 models and keep their validation probabilities.
    for mi, (name, (view, est)) in enumerate(build_zoo(SEED).items()):
        X_a, X_b = views[view]
        est.fit(X_a, y[tr_idx])
        P_oof[mi, rep, va_idx] = est.predict_proba(X_b)[:, 1]

    # 3) Rails, also from the training part only.
    rd, rl = group_rails(X.iloc[tr_idx], y[tr_idx], X.iloc[va_idx])
    rd_t, rl_t = tid_rails(raw_tr, y[tr_idx], raw_va, X.iloc[tr_idx], X.iloc[va_idx], rd, rl)

    RD_B[rep, va_idx] = rd
    RL_B[rep, va_idx] = rl
    RD_T[rep, va_idx] = rd_t
    RL_T[rep, va_idx] = rl_t

    if i % 9 == 8 or i == len(SPLITS) - 1:
        print(f"split {i + 1}/{len(SPLITS)}   {time.time() - t_oof:.0f}s")
""")

code(r"""
# Average over repeats -> one OOF probability per model and passenger.
P_mean = P_oof.mean(axis=1)

rows = []
for mi, model in enumerate(MODELS):
    acc_per_repeat = [accuracy_score(y, P_oof[mi, r] >= 0.5) for r in range(n_rep)]
    rows.append({
        "model": model,
        "cv_acc_3x15": np.mean(acc_per_repeat),
        "cv_std": np.std(acc_per_repeat),
        "oof_logloss": log_loss(y, np.clip(P_mean[mi], EPS, 1 - EPS)),
    })

single = pd.DataFrame(rows).round(4)
single = single.sort_values("cv_acc_3x15").reset_index(drop=True)

fig, axes = plt.subplots(1, 2, figsize=(12, 3.4))

# Left: accuracy with +/- 1 std over repeats.
ax = axes[0]
ax.barh(single["model"], single["cv_acc_3x15"], color=C_DIED, height=0.55)
ax.errorbar(
    single["cv_acc_3x15"],
    single["model"],
    xerr=single["cv_std"],
    fmt="none",
    ecolor=INK,
    elinewidth=1,
    capsize=3,
)
for yi, acc in enumerate(single["cv_acc_3x15"]):
    ax.text(acc + single["cv_std"].max() + 0.001, yi, f"{acc:.4f}", va="center", color=INK, fontsize=9)
ax.set_xlim(0.80, 0.86)
ax.set_title("CV accuracy (3-fold x 15, +/- 1 std)")

# Right: log loss, lower is better.
ax = axes[1]
ax.barh(single["model"], single["oof_logloss"], color=C_GREY, height=0.55)
for yi, ll in enumerate(single["oof_logloss"]):
    ax.text(ll + 0.002, yi, f"{ll:.4f}", va="center", color=INK, fontsize=9)
ax.set_xlim(0.35, single["oof_logloss"].max() + 0.03)
ax.set_title("OOF log loss (lower is better)")
ax.set_yticklabels([])

plt.tight_layout()
plt.show()

single
""")

md(r"""
Every single model sits at 0.831-0.835. None is clearly best, and their errors differ - the
right setting for an ensemble.
""")

# ---------------------------------------------------------------- 8 swarm
md(r"""
<a id="7"></a>
## 7. Blending the models: how the weights are found

**How we combine.** We take a weighted average of the 6 models' predictions. We average on the log-odds
scale instead of plain probabilities, because it scored a bit better:

$$p = \sigma\Big(\sum_{k=1}^{6} w_k \,\operatorname{logit}(p_k)\Big), \qquad \operatorname{logit}(p) = \ln\frac{p}{1-p}$$

Probabilities are clipped to [0.025, 0.975] first so one overconfident model can't dominate.

**Weights.** Each weight is between 0 and 0.22, so no single model takes over, and all weights add up to 1.
The search tries to make this as small as possible:

$$\mathcal{L}(w) = 0.55\,\big(0.7\,\text{LogLoss} + 0.3\,\text{Brier}\big) + 0.45\,\text{SmoothError} + 0.04\sum_{k=1}^{6}\Big(w_k - \tfrac{1}{6}\Big)^2$$

$$\text{subject to}\quad 0 \le w_k \le 0.22, \qquad \sum_{k} w_k = 1$$

The first part rewards honest probabilities, the second is a smooth version of $1 - \text{accuracy}$, and the
last part gently pulls the weights towards equal shares.

**Swarm.** Five different search methods look for good weights on their own - Particle Swarm (PSO), Grey Wolf
(GWO), Whale (WOA), Ant Colony (ACOR) and Differential Evolution (DE). We average their answers, then fix them
so the 0.22 cap and the sum of 1 still hold. One search alone on 891 rows tends to fit noise; the average of 5
is steadier.

Below we re-run the idea with a pure-numpy PSO and scipy's DE (no extra packages needed). The original run used
the `mealpy` package for GWO/WOA/ACOR, so the live weights differ a little from the stored ones.
""")


md(r"""
**What is a blend (ensemble)?** Instead of trusting one model, we ask all 6 and combine their answers. Each
model makes different mistakes, so when they are averaged many mistakes cancel out. The weights decide how much
each model's vote counts.
""")

fig("ensemble", "Blending. Each of the 6 models gives a survival probability; a weighted average on the log-odds scale turns them into one.")

md(r"""
**What is a swarm search?** We need to pick 6 weights, and there is no formula for the best ones. A swarm
search starts many guesses ("particles") at random. Each round, every particle moves partly towards the best
spot it has found itself and partly towards the best spot the whole group has found. Over time the group
gathers around a good answer. Panel (a) below draws this with only 2 weights so it fits on paper; the rings are
like height lines on a map, and the star is the lowest point found.
""")

fig("swarm", "Finding the blend weights. (a) In a swarm search, every guess moves towards the best spot found so far. (b) Five different searches run on their own and their answers are averaged.")

code(r"""
def project_capped_simplex(raw_w, max_weight=0.22):
    w = np.maximum(np.asarray(raw_w, dtype=float), 0)
    m = len(w)
    cap = max(max_weight, 1 / m + 1e-9)
    total = w.sum()
    w = w / total if total > 1e-12 else np.full(m, 1 / m)
    for _ in range(25):
        over = w > cap
        if not over.any():
            break
        excess = (w[over] - cap).sum()
        w[over] = cap
        under = ~over
        if not under.any() or excess <= 1e-12:
            break
        s = w[under].sum()
        if s > 1e-12:
            w[under] += excess * (w[under] / s)
        else:
            w[under] += excess / under.sum()
    return w / w.sum()


def pool_logit(P, w, temp=1.0):
    # Weighted sum of logits, then back to a probability.
    pc = np.clip(P, 0.025, 0.975)
    z = (np.asarray(w)[:, None] * logit(pc)).sum(axis=0) / max(temp, 0.25)
    return np.clip(expit(z), EPS, 1 - EPS)


def proper_loss(y, p):
    pc = np.clip(p, EPS, 1 - EPS)
    ll = -np.mean(y * np.log(pc) + (1 - y) * np.log(1 - pc))
    brier = np.mean((pc - y) ** 2)
    return 0.70 * ll + 0.30 * brier


def swarm_objective(vec, P=P_mean):
    w = project_capped_simplex(vec)
    p = pool_logit(P, w)

    # Smooth error: a sigmoid step around 0.5 instead of a hard threshold.
    s = expit((p - 0.5) / 0.04)
    smooth_err = np.mean(y * (1 - s) + (1 - y) * s)

    equal_pull = np.sum((w - 1 / len(w)) ** 2)
    return 0.55 * proper_loss(y, p) + 0.45 * smooth_err + 0.04 * equal_pull
""")

code(r"""
def pso(f, dim, n_particles=18, iters=28, seed=SEED):
    # Plain Particle Swarm Optimization on the unit box [0, 1]^dim.
    rng = np.random.default_rng(seed)

    x = rng.random((n_particles, dim))
    v = np.zeros_like(x)

    best_x = x.copy()
    best_f = np.array([f(a) for a in x])
    g_best = best_x[best_f.argmin()].copy()

    for t in range(iters):
        r1, r2 = rng.random((2, n_particles, dim))
        inertia = 0.9 - 0.5 * t / iters

        v = inertia * v + 1.5 * r1 * (best_x - x) + 1.5 * r2 * (g_best - x)
        x = np.clip(x + v, 0, 1)

        fx = np.array([f(a) for a in x])
        better = fx < best_f
        best_x[better] = x[better]
        best_f[better] = fx[better]
        g_best = best_x[best_f.argmin()].copy()

    return g_best


dim = len(MODELS)

# Optimizer 1: PSO.
w_pso = project_capped_simplex(pso(swarm_objective, dim))

# Optimizer 2: Differential Evolution.
de_result = differential_evolution(
    swarm_objective,
    bounds=[(0, 1)] * dim,
    popsize=8,
    maxiter=24,
    seed=SEED + 404,
    polish=False,
    tol=0,
)
w_de = project_capped_simplex(de_result.x)

# Swarm consensus: average the two answers.
w_live = project_capped_simplex((w_pso + w_de) / 2)

# Weights from the original 5-algorithm run (PSO + GWO + WOA + ACOR + DE) that produced LB 0.83014.
W_STORED = np.array([
    0.1439062280422733,
    0.16874292436997668,
    0.151877404515193,
    0.14650489044734832,
    0.16896855262520877,
    0.22,
])
W_STORED = W_STORED / W_STORED.sum()

W_EQUAL = np.full(dim, 1 / dim)

weights = pd.DataFrame(
    {"equal": W_EQUAL, "pso": w_pso, "de": w_de, "live_swarm": w_live, "stored_v14": W_STORED},
    index=MODELS,
)

print("Objective (lower is better)")
print(f"  equal weights : {swarm_objective(W_EQUAL):.5f}")
print(f"  live swarm    : {swarm_objective(w_live):.5f}")
print(f"  stored v14    : {swarm_objective(W_STORED):.5f}")
""")

code(r"""
fig, ax = plt.subplots(figsize=(10, 3.8))

series = [("equal", C_GREY), ("live_swarm", C_AQUA), ("stored_v14", C_SURV)]
bar_h = 0.26
positions = np.arange(dim)

for k, (col, color) in enumerate(series):
    ax.barh(
        positions + (k - 1) * bar_h,
        weights[col],
        height=bar_h,
        color=color,
        edgecolor="white",
        linewidth=1,
        label=col.replace("_", " "),
    )

ax.axvline(0.22, ls="--", color=INK_2, lw=1)
ax.text(0.221, dim - 0.4, "cap 0.22", color=INK_2, fontsize=9)

ax.set_yticks(positions)
ax.set_yticklabels(MODELS)
ax.invert_yaxis()
ax.set_xlim(0, 0.26)
ax.set_xlabel("blend weight")
ax.set_title("Ensemble weights: equal vs live swarm vs stored (submitted) weights")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

weights.round(4)
""")

md(r"""
The swarm lands close to equal weights with CatBoost at the cap. That is typical of a healthy
ensemble: no model is useless, none is trusted blindly. In the project, the blend was also checked with
**nested group CV** (StratifiedGroupKFold by family group, weights re-fit inside each fold) so the reported CV
is not inflated by fitting weights on the same rows.

`USE_STORED_WEIGHTS = True` keeps the exact submitted weights so the output is reproducible. Set it to `False`
to submit the live swarm weights instead.
""")

# ---------------------------------------------------------------- 9 rails + gate
md(r"""
<a id="8"></a>
## 8. Group rules on top of the blend

The blend gives each passenger a chance of surviving. Three simple rules then turn it into a 0/1 answer:

1. **Group rules** (section 4): if a woman or boy belongs to a family group where every known woman and child
   died, we push their chance down to $p \le 0.06$. If all of them lived, or the passenger is a 1st/2nd-class
   boy, we push it up to $p \ge 0.94$.
2. **Extra ticket groups** (the v14 change, +2 correct passengers vs v12): grouping by ticket number finds
   some families the first method missed. "Died" from these groups is always used. "Lived" is only used if the
   blend already gives $p \ge 0.45$ - forcing "lived" on passengers the models strongly doubted cost points in v12.
3. **Stricter cut-off**: adult men and 3rd-class boys not covered by a "lived" rule need $p \ge 0.58$ instead of $p \ge 0.50$
   to be predicted as survivors. These are the groups where the models are most over-confident.
""")


fig("rules", "How the group rules and cut-offs turn the blended probability into a 0/1 answer.")

code(r"""
def safe_tid_rail(p, rd_base, rl_base, rd_tid, rl_tid, p_min_live=0.45):
    # Die side of the TicketId rail: always applied.
    # Live side: only for new rows where the ensemble already gives p >= p_min_live.
    p = np.asarray(p, dtype=float)

    new_live = rl_tid & ~rl_base
    trusted_live = new_live & (p >= float(p_min_live))
    rl_eff = rl_base | trusted_live

    return apply_rail(p, rd_tid, rl_eff), rl_eff


def subgroup_gate(p, df, rail_live, thr_mr=0.58, thr_p3b=0.58):
    # Stricter threshold for adult men and for 3rd-class boys not on a live rail.
    p = np.asarray(p, dtype=float)
    pred = (p >= 0.50).astype(int)

    is_mr = (df["title"] == "Mr").to_numpy()
    is_p3_boy = ((df["Pclass"] == 3) & (df["title"] == "Master")).to_numpy()
    is_p3_boy = is_p3_boy & ~rail_live

    pred = np.where(is_mr, (p >= thr_mr).astype(int), pred)
    pred = np.where(is_p3_boy, (p >= thr_p3b).astype(int), pred)
    return pred


USE_STORED_WEIGHTS = True
W = W_STORED if USE_STORED_WEIGHTS else w_live
""")

code(r"""
# Score each layer on every CV repeat, so we can see what each one adds.
stage = {
    "ensemble only": [],
    "+ group rails": [],
    "+ safe TicketId rail": [],
    "+ gate (final)": [],
}

for r in range(n_rep):
    p = pool_logit(P_oof[:, r], W)
    stage["ensemble only"].append(accuracy_score(y, p >= 0.5))

    p_rail = apply_rail(p, RD_B[r], RL_B[r])
    stage["+ group rails"].append(accuracy_score(y, p_rail >= 0.5))

    p_tid, rl_eff = safe_tid_rail(p, RD_B[r], RL_B[r], RD_T[r], RL_T[r])
    stage["+ safe TicketId rail"].append(accuracy_score(y, p_tid >= 0.5))

    pred_final = subgroup_gate(p_tid, X, rl_eff)
    stage["+ gate (final)"].append(accuracy_score(y, pred_final))

ablation = pd.DataFrame({
    "cv_acc": {k: np.mean(v) for k, v in stage.items()},
    "std": {k: np.std(v) for k, v in stage.items()},
})
ablation["gain_vs_previous"] = ablation["cv_acc"].diff()

oof_ll = log_loss(y, np.clip(pool_logit(P_mean, W), EPS, 1 - EPS))
print(f"Final ensemble OOF log loss: {oof_ll:.4f}")
ablation.round(4)
""")

code(r"""
# Ablation chart: CV accuracy after each layer, with +/- 1 std over repeats.
fig, ax = plt.subplots(figsize=(10, 3.6))

steps = ablation.index.tolist()
xs = np.arange(len(steps))
colors = [C_GREY, C_DIED, C_DIED, C_SURV]

ax.bar(xs, ablation["cv_acc"], color=colors, width=0.55, edgecolor="white", linewidth=2)
ax.errorbar(xs, ablation["cv_acc"], yerr=ablation["std"], fmt="none", ecolor=INK_2, capsize=4, lw=1)

for x, (acc, gain) in enumerate(zip(ablation["cv_acc"], ablation["gain_vs_previous"])):
    label = f"{acc:.4f}" if x == 0 else f"{acc:.4f}\n({gain:+.4f})"
    ax.text(x, acc + ablation["std"].max() + 0.002, label, ha="center", va="bottom", fontsize=9, color=INK)

low = ablation["cv_acc"].min() - 0.03
high = ablation["cv_acc"].max() + 0.02
ax.set_ylim(low, high)
ax.set_xticks(xs)
ax.set_xticklabels(steps)
ax.set_ylabel("CV accuracy (3x15)")
ax.set_title("What each layer adds on top of the 6-model ensemble")

plt.tight_layout()
plt.show()
""")

md(r"""
Each layer adds a little on CV. On the leaderboard the steps were much clearer: the plain ensemble scored
0.79-0.80, adding the rails and the stricter cut-off gave 0.823, the TicketId groups 0.825, and the safe
TicketId version **0.830**.
""")

md(r"""
### Strategy comparison: from the gender rule to the final model

Same data, same metric, five levels of effort (the two rules use 5-fold CV, the models 3-fold x 15). The public LB bar is shown where we have a real score
(the gender rule's 0.766 is the well-known gender submission score).
""")

code(r"""
best_single = single.iloc[-1]

strategies = pd.DataFrame([
    ("Gender rule",                   np.mean(acc_gender),                 0.76555),
    ("WCG rule",                      np.mean(acc_wcg),                    0.80143),
    (f"Best single: {best_single.model}", best_single.cv_acc_3x15,         np.nan),
    ("6-model swarm ensemble",        ablation.loc["ensemble only", "cv_acc"], np.nan),
    ("Final: ensemble + rails + gate", ablation.loc["+ gate (final)", "cv_acc"], 0.83014),
], columns=["strategy", "local_cv", "public_lb"])

fig, ax = plt.subplots(figsize=(10, 3.8))
ys = np.arange(len(strategies))
height = 0.36

ax.barh(ys + height / 2, strategies["local_cv"], height, color=C_DIED, label="local CV")
ax.barh(ys - height / 2, strategies["public_lb"].fillna(0), height, color=C_SURV, label="public LB")

for y_pos, cv, lb_score in zip(ys, strategies["local_cv"], strategies["public_lb"]):
    ax.text(cv + 0.002, y_pos + height / 2, f"{cv:.4f}", va="center", fontsize=9, color=INK)
    if not np.isnan(lb_score):
        ax.text(lb_score + 0.002, y_pos - height / 2, f"{lb_score:.5f}", va="center", fontsize=9, color=INK)
    else:
        ax.text(0.742, y_pos - height / 2, "not submitted alone", va="center", fontsize=8, color=INK_2)

ax.set_yticks(ys)
ax.set_yticklabels(strategies["strategy"])
ax.set_xlim(0.74, 0.88)
ax.set_xlabel("accuracy")
ax.set_title("Strategy comparison: local CV vs public leaderboard")
ax.legend(loc="lower right", frameon=False)

plt.tight_layout()
plt.show()

strategies.round(5)
""")

md(r"""
The WCG rule alone and the full ensemble look almost tied on CV, yet the leaderboard separates
them by about 3 points (12 passengers). CV on 891 rows cannot tell them apart; the leaderboard could.
""")

# ---------------------------------------------------------------- 10 timeline
md(r"""
<a id="9"></a>
## 9. All approaches compared: every submission and what failed

Here is every approach we submitted, in order. The leaderboard uses all 418 test rows, so one passenger is
worth 0.0024 accuracy. Our local score (CV) was 1-4 points too high in every run.
""")

code(LB_CELL)

md(r"""
In the chart below, each row links the local score (blue) to the leaderboard score (orange). A long line means
the local score was too optimistic. Green labels mark ideas we kept.
""")

code(r"""
# Dumbbell chart: one row per submission, CV and LB on the same accuracy axis.
fig, ax = plt.subplots(figsize=(10, 6.2))
ys = np.arange(len(lb))[::-1]   # first submission on top

ax.hlines(ys, lb["public_lb"], lb["local_cv"], color=C_GREY, lw=2, zorder=1)
ax.scatter(lb["local_cv"], ys, s=60, color=C_DIED, zorder=2, label="local CV")
ax.scatter(lb["public_lb"], ys, s=60, color=C_SURV, zorder=3, label="public LB")

for y_pos, lb_score in zip(ys, lb["public_lb"]):
    ax.text(lb_score - 0.002, y_pos, f"{lb_score:.3f}", ha="right", va="center", fontsize=8, color=INK_2)

ax.axvline(0.83014, ls=":", lw=1, color=INK_2)
ax.text(0.83014, ys.max() + 0.9, "best LB 0.83014", ha="center", fontsize=9, color=INK)

ax.set_yticks(ys)
ax.set_yticklabels(lb["run"])
for tick, kept in zip(ax.get_yticklabels(), lb["kept"]):
    if kept:
        tick.set_color(C_GOOD)
        tick.set_fontweight("bold")

ax.set_xlim(0.765, 0.865)
ax.set_ylim(-0.8, ys.max() + 1.5)
ax.set_xlabel("accuracy")
ax.set_title("Every submission: local CV vs public leaderboard (kept ideas in green)")
ax.legend(loc="lower right", frameon=False)

plt.tight_layout()
plt.show()
""")

code(r"""
# Does a higher CV mean a higher LB? Correlation over all 17 submissions.
corr = lb["local_cv"].corr(lb["public_lb"])

fig, ax = plt.subplots(figsize=(7, 4.4))
point_colors = np.where(lb["kept"], C_GOOD, C_GREY)
ax.scatter(lb["local_cv"], lb["public_lb"], s=70, c=point_colors, edgecolor="white", linewidth=1.5)

# A few labels sit on top of each other, so they get their own offset.
label_offset = {
    "v13": (-22, -10),
    "v9": (5, -10),
    "base_002": (-50, -10),
    "v6.2": (-12, 7),
}

for _, row in lb.iterrows():
    ax.annotate(
        row["run"],
        (row["local_cv"], row["public_lb"]),
        xytext=label_offset.get(row["run"], (5, 3)),
        textcoords="offset points",
        fontsize=8,
        color=INK_2,
    )

ax.set_xlabel("local CV accuracy")
ax.set_ylabel("public LB accuracy")
ax.set_title(f"Higher CV did not mean higher LB (Pearson r = {corr:.2f})")

plt.tight_layout()
plt.show()
""")

md(r"""
The runs with the highest local score (v3, v6.2: 0.856) got some of the *worst* leaderboard
scores (0.787-0.801). The winner has a modest local score of 0.841. With only 891 training rows, local gains
under 1 point did not carry over. What did carry over: fewer, steadier models plus well-tested group rules.
""")

md(r"""
### What did not work (and why we think so)

| Idea | Local CV | Public LB | Lesson |
|---|---|---|---|
| 13-model swarm with LR, SVM, KNN, MLP, boosters (v3) | 0.856 | 0.787 | Highest CV, worst LB. Too many weights fitted on 891 rows. |
| Separate "men pool" + tuned male threshold (v4) | 0.855 | 0.794 | Tuning a threshold per subgroup overfits fast. |
| 16-model random-subspace ensemble (v5) | 0.843 | 0.804 | Diversity without strong base models adds noise. |
| 7 model families, 15 models (v6.2) | 0.856 | 0.801 | Same lesson as v3. |
| Extra group_id + fare-per-person features (v8) | 0.843 | 0.811 | Redundant with SurviveRate; trees split on family IDs. |
| 3rd-class female specialist swarm (v9) | 0.844 | 0.801 | Too few P3 women in test to tune for. |
| Konstantin 6-feature view + prob pooling (v10) | 0.841 | 0.804 | Logit pooling was better; view K added little. |
| 9 models, 3 views (v7_9mod) | 0.843 | 0.818 | Adding KNN/SVC to the forest core hurt. |
| Hard TicketId live rail / numeric ticket neighbours (v12b, v13) | 0.842 | 0.813 | Forcing "live" against the model is risky; v14 made it safe. |
| Solo-female die rule (v15) | 0.842 | 0.830 | No change on LB: rules for single women do not generalise. |
| TabICL foundation model (v16) | - | not submitted | Failed our own CV gate vs v14. |
| Plain hard-vote of top models | - | 0.821 | Weighted logit pooling was better. |
""")

# ---------------------------------------------------------------- 11 final
md(r"""
<a id="10"></a>
## 10. Final model and submission

Final recipe (v14):

1. Build views T0 / T1 on all 891 labelled rows + 418 test rows.
2. Fit the 6 models 10 times with different seeds (`SEED + 100 * bag`) and average each model's test probability.
3. Pool the 6 models in logit space with the swarm weights.
4. Apply group rails, the safe TicketId rail, then the subgroup gate.
""")

fig("pipeline", "The final v14 pipeline, from raw rows to submission.csv.")

code(r"""
# 1) Test-set views, built from all 891 labelled rows.
views_te = build_views(train_raw, y, test_raw)

# 2) Fit every model N_BAGS times with different seeds; average the test probabilities.
P_test = np.zeros((len(MODELS), len(test_raw)))

for bag in range(N_BAGS):
    zoo = build_zoo(SEED + 100 * bag)
    for mi, (name, (view, est)) in enumerate(zoo.items()):
        X_a, X_b = views_te[view]
        est.fit(X_a, y)
        P_test[mi] += est.predict_proba(X_b)[:, 1] / N_BAGS

# 3) Rails from all labelled rows.
rd_b, rl_b = group_rails(X, y, X_test)
rd_t, rl_t = tid_rails(train_raw, y, test_raw, X, X_test, rd_b, rl_b)

# 4) Pool, apply the safe TicketId rail, then the gate.
p_raw = pool_logit(P_test, W)
p_final, rl_eff = safe_tid_rail(p_raw, rd_b, rl_b, rd_t, rl_t, p_min_live=0.45)
pred = subgroup_gate(p_final, X_test, rl_eff, thr_mr=0.58, thr_p3b=0.58)

# 5) Write the submission.
sub = pd.DataFrame({
    "PassengerId": test_raw["PassengerId"],
    "Survived": pred.astype(int),
})
sub.to_csv("submission.csv", index=False)

print(f"Predicted survivors : {pred.sum()} / {len(pred)}   (v14 submission: 137)")
print(f"Rails on test       : die {rd_t.sum()} | live {rl_eff.sum()}")
""")

code(r"""
# How does the final model treat each passenger group in the test set?
chk = X_test.assign(pred=pred)

is_male = chk["Sex"] == "male"
is_female = chk["Sex"] == "female"
is_p1 = chk["Pclass"] == 1
is_p3 = chk["Pclass"] == 3
is_master = chk["title"] == "Master"

groups = {
    "1st-class men": is_p1 & is_male & ~is_master,
    "all other men": ~is_p1 & is_male & ~is_master,
    "3rd-class boys": is_p3 & is_master,
    "3rd-class women": is_p3 & is_female,
    "1st/2nd-class women": ~is_p3 & is_female,
}

summary = pd.DataFrame({
    "group": list(groups),
    "passengers": [int(mask.sum()) for mask in groups.values()],
    "predicted_alive": [int(chk.loc[mask, "pred"].sum()) for mask in groups.values()],
})
summary["predicted_died"] = summary["passengers"] - summary["predicted_alive"]
summary["alive_share"] = (summary["predicted_alive"] / summary["passengers"]).round(3)
summary
""")

code(r"""
# Stacked bars: predicted died vs lived, per group.
fig, ax = plt.subplots(figsize=(10, 3.4))
ys = np.arange(len(summary))[::-1]

ax.barh(ys, summary["predicted_died"], color=C_DIED, edgecolor="white", linewidth=2, label="predicted died")
ax.barh(ys, summary["predicted_alive"], left=summary["predicted_died"], color=C_SURV,
        edgecolor="white", linewidth=2, label="predicted survived")

for y_pos, (_, row) in zip(ys, summary.iterrows()):
    ax.text(row["passengers"] + 1, y_pos, f"{row['predicted_alive']}/{row['passengers']} survive",
            va="center", fontsize=9, color=INK)

ax.set_yticks(ys)
ax.set_yticklabels(summary["group"])
ax.set_xlim(0, summary["passengers"].max() * 1.25)
ax.set_xlabel("test passengers")
ax.set_title("Final predictions on the 418 test passengers, by group")
ax.legend(loc="lower right", frameon=False)

plt.tight_layout()
plt.show()
""")

md(r"""
**Sanity check:** the final model is "gender model + exceptions". It saves a handful of men, kills about a third
of 3rd-class women, and saves the boys whose families survived. Every exception is backed by group evidence or a
confident ensemble - that is why it generalises.
""")

# ---------------------------------------------------------------- 12 lessons
md(r"""
<a id="11"></a>
## 11. Lessons, FAQ, further improvements, credits

### Lessons

1. **Domain knowledge beats model count.** "Women and children first, and families share a fate" is worth more
   than any hyperparameter search.
2. **Do not trust small CV gains on Titanic.** 891 rows + 418 test rows means about +/- 3.5 points of noise.
   Gains under 1 point did not transfer.
3. **Simple, regularised models ensemble best.** Shallow forests, capped weights, weights pulled towards equal.
4. **Rules must be safe.** The jump from 0.825 to 0.830 came from making a rule *less* aggressive.
5. **Log every run** (idea, CV, LB) - the failure table above is the most useful part of this project.

### FAQ

**How do I get above 0.80 on the Titanic competition?** Use the women-child-group rule from section 4: it alone
scores about 0.80-0.81.

**Is 0.83 a good Titanic score?** Yes. Most honest solutions score 0.77-0.80. Scores near 1.0 come from looking up
the real passenger list, which this notebook does not do.

**Which model is best for Titanic?** In our tests shallow Random Forests, ExtraTrees and a small CatBoost, blended,
beat XGBoost, LightGBM, SVM, KNN, neural networks and TabICL.

**Is the swarm necessary?** No - equal weights get very close. The swarm's value is stability (5 optimizers averaged
in the original run; this notebook re-runs PSO and DE to show the idea and uses the stored weights) and a principled cap,
not a big jump.

### Further improvements

* Model the 3rd-class solo women and solo boys (no group info) - the remaining blind spot.
* Bayesian treatment of group survival (prior + group size) instead of hard all-lived / all-died rails.
* Try the safe-rail idea (only trust a rule when the model agrees) for other group keys.

### Credits

* Chris Deotte - [Titanic WCG + XGBoost 0.84688](https://www.kaggle.com/code/cdeotte/titanic-wcg-xgboost-0-84688)
  (women-child groups, TicketId).
* Gunes Evitan - [Titanic advanced feature engineering tutorial](https://www.kaggle.com/code/gunesevitan/titanic-advanced-feature-engineering-tutorial)
  (binned features, survival rate by family and ticket).
* Konstantin Masich - [Titanic 0.82-0.83](https://www.kaggle.com/code/konstantinmasich/titanic-0-82-0-83)
  (family survival feature).

### Changelog

* v1 - first public version: full pipeline, 0.83014 public LB.

**If this notebook helped you understand Titanic feature engineering or ensembling, an upvote helps others find it.
Questions and ideas are welcome in the comments.**
""")


def main():
    nb = nbf.v4.new_notebook()
    nb["cells"] = CELLS
    nb["metadata"] = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }
    text = nbf.writes(nb)
    bad = [c for c in ("\u2014", "\u2013") if c in text]
    assert not bad, f"long dashes found: {bad}"
    OUT.write_text(text, encoding="utf-8")
    print(f"wrote {OUT} ({len(CELLS)} cells)")


if __name__ == "__main__":
    main()

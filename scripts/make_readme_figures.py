"""Regenerate the README figures into reports/figures/.

Uses the data, the run log (reports/runs), the logged leaderboard scores and
saved notebook outputs. No model training. Run from the repo root:

    python scripts/make_readme_figures.py
"""

import json
import warnings
from base64 import b64decode
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from titanic.data import load_raw
from titanic.encoders import GroupSurvivalEncoder
from titanic.evaluate import compare
from titanic.features import build_frames
from titanic.plots import DIED, GRID, INK, MUTED, SURVIVED, rate_bars, set_style
from titanic.runs import load_log, load_run

warnings.filterwarnings("ignore")
OUT = Path("reports/figures")
GOOD = "#0aac23"

# Saved notebook figures that don't already have a README counterpart.
# Match code by its title or axis label so notebook cell order can change.
NOTEBOOK_FIGURES = {
    "01_eda": {
        "Survival by sex": "07_survival_by_sex.png",
        "Survival by title": "08_survival_by_title.png",
        "Fare (per ticket)": "10_fare_per_person.png",
    },
    "02_features": {"Permutation importance (raw input columns)": "11_feature_importance.png"},
    "03_modeling": {
        "CV accuracy, 95% interval from group bootstrap": "12_model_accuracy.png",
        "Correlation of out-of-fold probabilities": "13_model_agreement.png",
    },
}

# Plain single models (default params) for the paired-gain chart.
CORE_MODELS = {"knn", "extra_trees", "rf", "logreg_compact", "logreg", "xgb", "lgbm",
               "catboost", "hgb", "svc", "wcg_kin_rule"}

# Every submission: (short name, run id, local CV, public LB, kept).
SUBMISSIONS = [
    ("WCG rule", "base_002", 0.84287, 0.80143, True),
    ("WCG + kin rule", "base_003", 0.84512, 0.81339, True),
    ("13-model swarm", "ens_swarm_logit_rail", 0.85634, 0.78708, False),
    ("men pool + male threshold", "v4", 0.85455, 0.79425, False),
    ("16-model random subspace", "v5", 0.84310, 0.80382, False),
    ("7-family swarm", "v6.2", 0.85634, 0.80143, False),
    ("Forest6 swarm + gate", "ens_v7_forest6_swarm", 0.84003, 0.82296, True),
    ("+ group_id, fare per person", "v8", 0.84302, 0.81100, False),
    ("3rd-class women specialist", "ens_v9_p3f_swarm", 0.84400, 0.80143, False),
    ("second feature view, prob pool", "v10", 0.84145, 0.80382, False),
    ("9 models, 3 views", "v7_9mod", 0.84265, 0.81818, False),
    ("Forest6 + TicketId rail", "ens_v12_forest6_tid", 0.84130, 0.82535, True),
    ("full T1 view + TicketId rail", "ens_v12_t1p_full_tid", 0.84227, 0.81339, False),
    ("Forest7 + TicketId rail", "ens_v12_forest7_tid_am", 0.84265, 0.82535, False),
    ("ticket-neighbour rail", "v13", 0.84212, 0.81339, False),
    ("Forest6 + safe TicketId rail", "ens_v14_forest6_tid_safe", 0.84130, 0.83014, True),
    ("+ solo-woman die rule", "ens_v15_fem_die", 0.84220, 0.83014, False),
]


def pct(ax, axis="y"):
    fmt = plt.FuncFormatter(lambda v, _: f"{v:.0%}")
    (ax.yaxis if axis == "y" else ax.xaxis).set_major_formatter(fmt)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=160, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def fig_person_class(train):
    title = train["Name"].str.extract(r",\s*([^\.]+)\.")[0]
    person = np.where(title == "Master", "boy",
                      np.where(train["Sex"] == "female", "woman / girl", "man"))
    d = pd.DataFrame({"person": person, "cls": train["Pclass"], "s": train["Survived"]})
    rows = ["woman / girl", "boy", "man"]
    rate = d.pivot_table(index="person", columns="cls", values="s").reindex(rows)
    size = d.pivot_table(index="person", columns="cls", values="s", aggfunc="size").reindex(rows)
    fig, ax = plt.subplots(figsize=(6.4, 3.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [DIED, "#f4f4f4", SURVIVED])
    ax.imshow(rate.values, cmap=cmap, vmin=0, vmax=1, aspect="auto")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, f"{rate.values[i, j]:.0%}\nn={size.values[i, j]}",
                    ha="center", va="center", fontsize=10, color=INK)
    ax.set_xticks(range(3), [f"class {c}" for c in rate.columns])
    ax.set_yticks(range(3), rows)
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Survival rate by person type and class")
    save(fig, "01_person_class.png")


def fig_unanimous(X, y):
    df = X.assign(Survived=y)
    g = df[df.wcg_member == 1].groupby("group_id")["Survived"].agg(["mean", "size"])
    g = g[g["size"] >= 2]
    cat = pd.cut(g["mean"], [-0.01, 0.001, 0.999, 1.0], labels=["all died", "mixed", "all lived"])
    counts = cat.value_counts().reindex(["all died", "mixed", "all lived"])
    fig, ax = plt.subplots(figsize=(6, 3.2))
    bars = ax.bar(counts.index.astype(str), counts.values, color=[DIED, MUTED, SURVIVED], width=0.6)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.5, str(v), ha="center", fontsize=9)
    ax.set_title(f"Women/boys in the same group share a fate ({(cat != 'mixed').mean():.0%} unanimous)")
    ax.set_ylabel(f"groups with 2+ labelled women/boys (n={len(g)})")
    save(fig, "02_group_fate.png")


def fig_group_size(X, y):
    sizes = X.assign(Survived=y).groupby("group_size")["Survived"].agg(["mean", "size"])
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    rate_bars(ax, sizes["mean"], sizes["size"], title="Survival by travel group size")
    ax.set_xlabel("people in group (train + test)")
    save(fig, "09_group_size.png")


def export_notebook_figures():
    for notebook, figures in NOTEBOOK_FIGURES.items():
        path = Path("notebooks") / f"{notebook}.ipynb"
        cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
        for title, filename in figures.items():
            images = [
                output["data"]["image/png"]
                for cell in cells
                if cell["cell_type"] == "code" and title in "".join(cell["source"])
                for output in cell.get("outputs", [])
                if "image/png" in output.get("data", {})
            ]
            if len(images) != 1:
                raise ValueError(f"Expected one saved PNG for {title!r} in {path}")
            (OUT / filename).write_bytes(b64decode(images[0]))
            print("wrote", OUT / filename)


def fig_coverage(X, y, X_test):
    test_cov = (GroupSurvivalEncoder().fit(X, y).transform(X_test)
                .query("wcg_member == 1")["wcg_n"] > 0).mean()
    ks, covs = [3, 5, 10, 20], []
    for k in ks:
        c = []
        for tr, va in StratifiedKFold(k, shuffle=True, random_state=0).split(X, y):
            e = GroupSurvivalEncoder().fit(X.iloc[tr], y.iloc[tr]).transform(X.iloc[va])
            c.append((e.query("wcg_member == 1")["wcg_n"] > 0).mean())
        covs.append(np.mean(c))
    fig, ax = plt.subplots(figsize=(6.4, 3.3))
    ax.plot([str(k) for k in ks], covs, "o-", color=SURVIVED, lw=2, ms=8, label="CV validation rows")
    ax.axhline(test_cov, color=DIED, lw=2, ls="--", label="real test rows")
    for k, v in zip(ks, covs):
        ax.text(str(k), v + 0.004, f"{v:.1%}", ha="center", fontsize=9)
    ax.set_xlabel("number of folds")
    ax.set_title("Women/boys with a labelled group-mate")
    pct(ax)
    ax.legend(loc="lower right")
    save(fig, "03_fold_coverage.png")


def fig_paired(X, y):
    groups = X["group_id"]
    log = load_log()
    latest = log.groupby("model").tail(1)
    base = load_run("wcg_rule")
    rows = []
    for rid in latest["run_id"]:
        r = load_run(rid)
        if r.name not in CORE_MODELS or r.plan != base.plan:
            continue
        rows.append(compare(r, base, y, groups))
    c = pd.DataFrame(rows).sort_values("acc_diff")
    fig, ax = plt.subplots(figsize=(7.2, 0.32 * len(c) + 1.2))
    ax.axvline(0, color=MUTED, lw=1)
    ax.hlines(c["a"], c["ci_low"], c["ci_high"], color="#c8d9ee", lw=3)
    ax.plot(c["acc_diff"], c["a"], "o", color=SURVIVED, ms=7)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_title("Accuracy gain over the WCG rule (paired, 95% CI)")
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:+.1%}"))
    save(fig, "04_gain_vs_rule.png")


def fig_cv_vs_lb():
    lb = pd.DataFrame(SUBMISSIONS, columns=["name", "id", "cv", "lb", "kept"])
    fig, ax = plt.subplots(figsize=(8.6, 6.4))
    ys = np.arange(len(lb))[::-1]
    ax.hlines(ys, lb["lb"], lb["cv"], color=GRID, lw=3, zorder=1)
    ax.scatter(lb["cv"], ys, s=55, color=SURVIVED, zorder=2, label="local CV")
    ax.scatter(lb["lb"], ys, s=55, color=DIED, zorder=3, label="public LB")
    for yp, v in zip(ys, lb["lb"]):
        ax.text(v - 0.0015, yp, f"{v:.3f}", ha="right", va="center", fontsize=8, color=MUTED)
    ax.axvline(0.83014, ls=":", lw=1, color=MUTED)
    ax.text(0.83014, ys.max() + 0.9, "best LB 0.830", ha="center", fontsize=9)
    ax.set_yticks(ys, lb["name"])
    for t, kept in zip(ax.get_yticklabels(), lb["kept"]):
        if kept:
            t.set_color(GOOD)
            t.set_fontweight("bold")
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.765, 0.865)
    ax.set_ylim(-0.8, ys.max() + 1.5)
    ax.set_xlabel("accuracy")
    r = lb["cv"].corr(lb["lb"])
    ax.set_title(f"Every submission, CV vs leaderboard (kept in green, r = {r:.2f})")
    ax.legend(loc="lower right")
    save(fig, "05_cv_vs_lb.png")


def fig_lb_steps():
    steps = [("gender rule", 0.76555), ("WCG rule", 0.80143), ("+ kin rule", 0.81339),
             ("Forest6 swarm\n+ rails + gate", 0.82296), ("+ TicketId rail", 0.82535),
             ("safe TicketId rail\n(final)", 0.83014)]
    names, vals = zip(*steps)
    fig, ax = plt.subplots(figsize=(8.6, 3.4))
    cols = [MUTED, MUTED, MUTED, SURVIVED, SURVIVED, GOOD]
    bars = ax.bar(names, vals, color=cols, width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.002, f"{v:.3f}\n({round(v * 418)}/418)",
                ha="center", fontsize=8.5)
    ax.set_ylim(0.74, 0.85)
    ax.set_ylabel("public LB accuracy")
    ax.set_title("What moved the leaderboard")
    ax.tick_params(axis="x", labelsize=8.5)
    save(fig, "06_lb_steps.png")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    set_style()
    train, test = load_raw()
    X, y, X_test = build_frames(train, test)
    fig_person_class(train)
    fig_unanimous(X, y)
    fig_coverage(X, y, X_test)
    fig_paired(X, y)
    fig_cv_vs_lb()
    fig_lb_steps()
    fig_group_size(X, y)
    export_notebook_figures()


if __name__ == "__main__":
    main()

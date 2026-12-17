# Titanic - v2

A fresh rebuild of my [Kaggle Titanic](https://www.kaggle.com/competitions/titanic) solution.
v1 (82.5% LB, top 2.3%) lives in [`legacy/`](legacy/) for reference.

## What changed from v1

| | v1 | v2 |
|---|---|---|
| Code | one big notebook | `src/titanic` package + 3 thin notebooks + CLI + tests |
| Key feature | family/ticket survival rate computed on all train rows before CV (labels leaked into validation) | women-child-group (WCG) survival of the *other* group members, refit inside every fold |
| Groups | surname, or ticket | surname + class + ticket + port + fare, then lone ticket-mates merged in (nannies, friends) |
| Fare | per ticket, binned | per person (`Fare / ticket_size`), log |
| Age | median by sex x class, filled before split | median by title x class, learned per fold, plus `age_missing` |
| Encoding | LabelEncoder / scaler fit separately on train and test (codes could mismatch) | one `ColumnTransformer` fit on train only |
| Validation | 10-fold CV + gap to a hold-out, multi-objective | 5-fold x 3 repeats, single honest objective (log loss) |
| Baselines | none | gender rule and WCG rule, so every model has a bar to beat |
| Leak check | none | test: shuffled labels must score at chance |

## Layout

```text
src/titanic/
  config.py     paths, seed
  data.py       load / download Kaggle data
  features.py   target-free features on train+test (title, groups, fare_pp, deck, ...)
  encoders.py   AgeImputer, GroupSurvivalEncoder, preprocessor, feature sets
  models.py     model registry: rules, linear, SVM, KNN, trees, boosting, stacking
  evaluate.py   repeated CV with out-of-fold predictions, leaderboard
  tune.py       Optuna search per model -> reports/params/<model>.json
  plots.py      shared chart style
  cli.py        `titanic cv | tune | submit`
notebooks/
  01_eda.ipynb          who survived, travel groups, the WCG pattern
  02_features.ipynb     features, group encoding, leakage check, importance
  03_modeling.ipynb     leaderboard, model agreement, rule vs model, blends
tests/                  pytest
legacy/                 v1 notebook, models and submissions
```

## Setup

```bash
pip install -e ".[dev]"
```

Data downloads on first use through the Kaggle CLI (needs `~/.kaggle/kaggle.json`)
into `data/raw/`. Or put `train.csv` and `test.csv` there by hand.

## Usage

```bash
titanic cv                       # all models -> reports/cv_leaderboard.csv
titanic cv logreg wcg_rule rf    # some models
titanic tune catboost --trials 40
titanic submit stack_wcg         # -> submissions/stack_wcg_<time>.csv
pytest
```

Any classifier name + `_wcg` (e.g. `catboost_wcg`) forces the WCG rule on women and boys whose
group is unanimous and lets the model decide everyone else.

## The core idea: women-child groups

"Women and children first" alone gives 78.7%. Its mistakes are concentrated: women in
3rd-class families who all died, and boys in families who all lived. In 96% of groups with
2+ labelled women/boys, they all lived or all died together. `GroupSurvivalEncoder` gives every
passenger the outcome of the *other* women and boys in their group:

- `wcg_n` - how many labelled others
- `wcg_rate` - their survival rate
- `wcg_all_died`, `wcg_all_survived` - unanimity flags

On training rows a passenger's own label is left out; on unseen rows all labelled members count,
so the feature means the same thing in both. Because it is a pipeline step, CV refits it per fold.

## Results (CV, 5 folds x 3 repeats, default params)

| Model | CV acc | log loss |
|---|---|---|
| gender rule | 0.787 | 0.574 |
| WCG rule | 0.841 | 0.454 |
| logreg (compact features) | 0.847 | 0.380 |
| extra trees | 0.847 | 0.382 |
| random forest | 0.846 | 0.383 |
| SVC | 0.846 | 0.409 |
| logreg | 0.844 | 0.376 |
| stack (logreg, svc, rf, hgb) | 0.845 | 0.381 |
| catboost | 0.842 | 0.377 |
| xgb | 0.841 | 0.376 |

Fold std is ~0.03, so the top models are tied.

Public leaderboard: `stack_wcg` 0.787 (well under CV; it predicts 7 more 3rd-class boys survive than the WCG rule does).

## Ideas to try next

- Tune each model (`titanic tune`), then re-run the leaderboard
- Pseudo-label confident test rows to enlarge groups
- Ticket-only group encoder alongside the family one
- Threshold tuning on OOF probabilities
- Seed-averaged ensembles

## References

- Chris Deotte, [Titanic using Name only](https://www.kaggle.com/code/cdeotte/titanic-using-name-only-0-81818) - WCG idea
- v1 references are listed in [`legacy/README.md`](legacy/README.md)

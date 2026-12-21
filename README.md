# Titanic: honest CV beats leaderboard chasing

A write-up of my [Kaggle Titanic](https://www.kaggle.com/competitions/titanic) solution, and
of the many ideas that did not work.

## Result

**0.83014 public LB (347 of 418 passengers right), rank 376 of 10,398 teams (top 3.6%)**,
as of 2026-12-21. No lookup of the real passenger list, no leaderboard probing.

| Approach | Local CV | Public LB |
|---|---|---|
| Gender rule (women live, men die) | 0.787 | 0.766 |
| Women-child-group rule `base_002` | 0.843 | 0.801 |
| Highest-CV run: 13-model swarm `ens_swarm_logit_rail` | **0.856** | 0.787 |
| Final: Forest6 + safe TicketId rail `ens_v14_forest6_tid_safe` | 0.841 | **0.830** |

The run with the best local score got the worst leaderboard score. The final model has a
modest CV. Most of this write-up explains why.

Full walk-through with code: [Kaggle notebook](https://www.kaggle.com/code/hoaiphongnguyen/titanic-0-830-eda-wcg-swarm-ensemble-guide)
(same as `notebooks/05_kaggle_guide.ipynb`).

## The problem

Predict who survived the Titanic. 891 labelled passengers to learn from, 418 to predict.
Metric: accuracy. The leaderboard scores all 418 test rows, so one passenger = 0.24%.

Small data is the whole difficulty. Almost any model scores 0.83-0.85 on CV. Differences
between good models are smaller than the noise, so picking the "best" one by CV is mostly
picking luck.

## Data quirks

**Who you are matters more than anything else.** "Women and children first" holds, but
class breaks it. 1st/2nd-class women and boys almost all lived. In 3rd class only half
the women and a third of the boys did.

**Families share a fate.** Group passengers by surname, class, ticket, port and fare, then
look only at women and boys (title "Master"). In 97% of groups with 2+ labelled women/boys,
they all lived or all died together.

<p align="center"><img src="reports/figures/01_person_class.png" width="49%" alt="Survival by person type and class"> <img src="reports/figures/02_group_fate.png" width="46%" alt="Group fate"></p>

<p align="center"><em>Figure 1. Left: survival by person type and class. Right: women/boys in the same group almost always share a fate.</em></p>

This gives the core feature, the **women-child-group (WCG)** signal (idea from
[Chris Deotte](https://www.kaggle.com/code/cdeotte/titanic-using-name-only-0-81818)):
for each passenger, how many *other* women/boys in their group are labelled and how many
survived. The rule built on it:

- men die;
- women live, unless every other woman/boy in their group died;
- boys die, unless every other woman/boy in their group lived.

This rule alone scores 0.801 on the LB, beating most model-heavy notebooks.

**Other features.** Everything else is built from train + test together, without labels:

| Feature | What it is | Why |
|---|---|---|
| `title` | Mr, Mrs, Miss, Master, Rare (from the name) | Splits boys from men, the strongest single signal after sex |
| `group_id` | surname + class + ticket + port + fare; lone ticket-mates merged in (nannies, friends) | Defines "family" for the WCG signal |
| `fare_pp` | fare / people on the ticket, log | Raw fare is per ticket, so big families look rich |
| `Age` | median by title x class, learned per fold, plus `age_missing` | 20% of ages are missing |
| `deck`, `cabin_known` | first cabin letter | Cabin is 77% missing; "known" itself says 1st class |
| `ticket_size`, `family_size` | counts | Large 3rd-class families mostly died |

Missing values: Age 20%, Cabin 77%, Embarked 2 rows, Fare 1 row.

## Validation setup

CV on 891 rows is noisy, and group features make it easy to leak labels. The setup:

<p align="center"><img src="scripts/diagrams/readme_cv.png" width="600" alt="How every run is judged. Encoders refit inside each fold; a change is kept only if the paired interval is above zero."></p>

<p align="center"><em>Figure 2. How every run is judged. Encoders refit inside each fold; a change is kept only if the paired interval is above zero.</em></p>

- **Leak-free groups.** The WCG feature is a pipeline step, refit in every fold. A passenger
  never sees their own label. Sanity test: with shuffled labels CV drops to chance (0.597).
- **No train/test shift.** A classifier cannot tell train from test rows (AUC 0.507).
- **10 folds, not 5.** Group features need labelled group-mates. With 10 folds, CV rows have
  about as many as real test rows do (37.8% vs 39.3%), so group features are judged fairly.

<p align="center"><img src="reports/figures/03_fold_coverage.png" width="460" alt="With 10 folds, CV rows see about as many labelled group-mates as real test rows."></p>

<p align="center"><em>Figure 3. With 10 folds, CV rows see about as many labelled group-mates as real test rows.</em></p>

**Noise.** Where the error in one CV score comes from:

| Source | Size | Fixed by repeats? |
|---|---|---|
| Split noise (which rows land in which fold) | < 0.5% | yes |
| Sample noise (only 891 passengers) | ~1.3% | no |
| Test set luck (418 rows on the LB) | ~2% | no |

One CV accuracy is good to about +/- 2.5%. Two models 1 point apart are a coin flip.

- **Paired comparison.** Two models scored on the same splits share most of their noise.
  Bootstrapping the per-passenger difference (by travel group, since families share a fate)
  gives a much sharper answer than comparing two scores.
- **Every run logged** in [`experiments.csv`](experiments.csv): change, CV, LB, runtime, kept or not.

## What worked

**First finding: no single model clearly beats the hand rule on accuracy.** Every model's
95% interval crosses zero. Models do give much better probabilities (log loss ~0.37 vs 0.45),
which matters later for blending.

<p align="center"><img src="reports/figures/04_gain_vs_rule.png" width="500" alt="Accuracy gain of single models over the WCG rule. Every interval crosses zero."></p>

<p align="center"><em>Figure 4. Accuracy gain of single models over the WCG rule. Every interval crosses zero.</em></p>

So the final model is "rule + careful exceptions":

<p align="center"><img src="scripts/diagrams/readme_pipeline.png" width="600" alt="The final pipeline: a blend of 6 shallow tree models, then group rules on top."></p>

<p align="center"><em>Figure 5. The final pipeline: a blend of 6 shallow tree models, then group rules on top.</em></p>

**The blend.** Each model gives a survival probability. They are averaged on the log-odds
scale (probabilities clipped to [0.025, 0.975] first, so one overconfident model cannot
dominate). Weights are found by 5 different search methods (particle swarm, grey wolf,
whale, ant colony, differential evolution), each run on its own, then averaged. Each weight
is capped at 0.22 and gently pulled towards equal. The search minimises a mix of log loss,
Brier score and a smooth version of error rate. The result lands close to equal weights:
no model useless, none trusted blindly.

**The rules on top.** The blend is then turned into 0/1 by three simple rules:

<p align="center"><img src="scripts/diagrams/rules.png" width="680" alt="Group rules and cut-offs"></p>

<p align="center"><em>Figure 6. Group rails push known families to near-certain answers; men and 3rd-class boys need a stricter cut-off.</em></p>

Men and 3rd-class boys get a stricter cut-off because that is where models are most
over-confident: a man "probably survived" is usually wrong.

What moved the leaderboard, step by step:

<p align="center"><img src="reports/figures/06_lb_steps.png" width="620" alt="Public LB after each kept step. Each step is 1-5 passengers."></p>

<p align="center"><em>Figure 7. Public LB after each kept step. Each step is 1-5 passengers.</em></p>

- **Forest6 swarm + gate** (`ens_v7_forest6_swarm`, 0.823). Six shallow tree models,
  weights capped at 0.22 and pulled towards equal. Fewer, steadier models beat bigger mixes.
- **TicketId rail** (`ens_v12_forest6_tid`, 0.825). Grouping by ticket finds families the
  surname groups missed.
- **Safe TicketId rail** (`ens_v14_forest6_tid_safe`, 0.830). "Died" from ticket groups is
  always used; "lived" only when the blend already gives p >= 0.45. Making the rule *less*
  aggressive gained 2 passengers.
- Final test predictions average 10 seeds per model.

## What didn't work

Each row is a full submission. "Why" is the best guess from CV and LB together.

| Idea | ID | CV | LB | Why it failed |
|---|---|---|---|---|
| 13-model swarm (LR, SVM, KNN, MLP, boosters) | `ens_swarm_logit_rail` | 0.856 | 0.787 | Too many weights fit on 891 rows |
| Men pool + tuned male threshold | `v4` | 0.855 | 0.794 | Per-group thresholds overfit fast |
| 16-model random subspace | `v5` | 0.843 | 0.804 | Variety without strong base models = noise |
| 7-family, 15-model swarm | `v6.2` | 0.856 | 0.801 | Same lesson as the 13-model swarm |
| Extra group_id + fare per person features | `v8` | 0.843 | 0.811 | Repeats what WCG already knows; trees split on family IDs |
| 3rd-class women specialist | `ens_v9_p3f_swarm` | 0.844 | 0.801 | Too few such women in test to tune for |
| Second feature view, probability pooling | `v10` | 0.841 | 0.804 | Log-odds pooling was better; view added little |
| 9 models, 3 views | `v7_9mod` | 0.843 | 0.818 | KNN/SVM dragged the forest core down |
| Forced "live" ticket rail / ticket neighbours | `ens_v12_t1p_full_tid`, `v13` | 0.842 | 0.813 | Overriding a doubtful model is risky |
| Solo-woman die rule | `ens_v15_fem_die` | 0.842 | 0.830 | No change on LB |
| TabICL foundation model blend | `v16_tabicl_half` | 0.840 | - | Failed the paired check, not submitted |

## The CV vs LB lesson

<p align="center"><img src="reports/figures/05_cv_vs_lb.png" width="640" alt="Every submission. Blue = local CV, orange = public LB, kept ideas in green."></p>

<p align="center"><em>Figure 8. Every submission. Blue = local CV, orange = public LB, kept ideas in green.</em></p>

Across 17 submissions, **higher CV went with lower LB** (r = -0.71). The runs with the
highest CV (0.856) scored 0.787-0.801. CV was 1-4 points too high every time.

Why:

- **Tuning eats the noise.** With +/- 2.5% noise, searching many blends and thresholds
  finds the ones that fit these 891 rows' luck. The more knobs, the bigger the gap.
- **Blind spots.** Some test groups barely exist in train. Example: 3rd-class boys with no
  labelled family, 5 in test but 4 in CV (all survived). CV cannot judge a model there;
  the hand rule guessed better.
- **Gains under 1 point never transferred.** What did: domain rules (families share a
  fate), few regularised models, and rules made *safer* rather than stronger.

**What the final model actually does.** Read as plain rules, it is "gender model + exceptions":
it saves a handful of men, predicts death for about a third of 3rd-class women, and saves
the boys whose families survived. Every exception is backed by group evidence or a
confident blend.

### Lessons

1. **Domain knowledge beats model count.** "Families share a fate" is worth more than any
   hyperparameter search.
2. **Don't trust small CV gains on small data.** Under 1 point is noise here.
3. **Simple, regularised models blend best.** Shallow forests, capped weights.
4. **Rules must be safe.** The last gain came from making a rule *less* aggressive.
5. **Log every run.** The failure table above is the most useful output of the project.

### Limitations

- The public LB was used to pick between finalists, so 0.830 is slightly optimistic.
- The rules were tuned by reading Titanic history; they would not transfer to another dataset.
- The 3rd-class boys blind spot is still a guess, not a measured choice.

The stop rule: once CV gains fall inside the noise, going higher needs leaderboard probing,
which defeats the purpose. So the project stops at 0.830.

## Notebooks

- [`01_eda.ipynb`](notebooks/01_eda.ipynb) - who survived. Sex, class, title, group size,
  fare per person. The 97%-unanimous group finding.
- [`02_features.ipynb`](notebooks/02_features.ipynb) - feature building, the WCG encoder,
  the shuffled-label leak check (0.845 -> 0.597), permutation importance.
- [`03_modeling.ipynb`](notebooks/03_modeling.ipynb) - logged runs, CV with error bars,
  paired gains vs the WCG rule, how often models agree, where the best model differs from the rule.
- [`04_validation.ipynb`](notebooks/04_validation.ipynb) - can local CV be trusted? Train/test
  shift, fold count, noise sources, paired comparison, blind spots.
- [`05_kaggle_guide.ipynb`](notebooks/05_kaggle_guide.ipynb) - the full final pipeline as one
  notebook: EDA, blending, swarm search, rules, every submission. Published on Kaggle.

## Run it

```bash
pip install -e ".[dev]"
```

Data downloads on first use through the Kaggle CLI (needs `~/.kaggle/kaggle.json`) into
`data/raw/`, or put `train.csv` and `test.csv` there by hand.

```bash
titanic cv                             # all fast models, each run logged
titanic cv rf --note "added deck"      # one model, with a note
titanic compare rf wcg_rule            # paired accuracy + log loss diff, 95% CI
titanic segments rf                    # OOF accuracy by title x class
titanic coverage                       # test segments CV cannot judge
titanic runs                           # the run log
titanic tune catboost --trials 40      # tunes on separate splits
titanic submit wcg_rule                # -> submissions/wcg_rule_<time>.csv
python scripts/make_readme_figures.py  # rebuild the figures above
pytest
```

Layout: `src/titanic/` (package), `notebooks/`, `scripts/` (experiment builds, Modal
training jobs, figures), `reports/` (run log, figures), `tests/`.

## References

- Chris Deotte, [Titanic using Name only](https://www.kaggle.com/code/cdeotte/titanic-using-name-only-0-81818) - WCG and TicketId ideas.

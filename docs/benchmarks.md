# Benchmark results: TabArena

YABT is benchmarked on [TabArena](https://tabarena.ai), using TabArena-Lite:
51 curated datasets under the official protocol (fixed splits, 8-fold bagging,
ROC AUC / log loss / RMSE), against a public leaderboard of 70+ methods
spanning GBDTs, neural nets, AutoML systems, and tabular foundation models.

**YABT's default configuration scores Elo 1318, rank 29 of 78**, over all 51
datasets. That is the strongest GBDT *default* on the leaderboard after
CatBoost's, well ahead of the XGBoost, LightGBM, and EBM defaults, and ahead of
several *tuned* entries that used 200-config HPO. The tuned XGBoost, LightGBM
and CatBoost entries still rank above it; tuned XGBoost is 17 Elo ahead, inside
the roughly ±45 confidence interval. YABT is trained on **CPU** here so train times are
comparable with every other row (`run_tabarena.py --full --cpu`):

| # | Model | Elo | Median train s/1K rows |
|--:|---|--:|--:|
| 21 | XGBoost (tuned + ensembled) | 1356 | 701.0 (CPU) |
| 23 | CatBoost (default) | 1340 | 6.7 (CPU) |
| 26 | XGBoost (tuned) | 1336 | 701.0 (CPU) |
| 27 | ChimeraBoost (tuned + ensembled) | 1327 | 2047.6 (CPU) |
| **29** | **YABT (default)** | **1318** | **1.6 (CPU)** |
| 38 | EBM (tuned + ensembled) | 1256 | 2963.5 (CPU) |
| 51 | XGBoost (default) | 1184 | 2.1 (CPU) |
| 56 | LightGBM (default) | 1154 | 2.2 (CPU) |

Everything above this slice of the table is tabular foundation models and
4-hour AutoML systems (TabFM, TabPFN variants, AutoGluon), which are a
different compute class from any single default-config model.

Head to head against CatBoost's default, YABT wins 24 of 51 datasets, with a
median metric-error gap of +0.2% (regression +0.4%, binary +0.4%, multiclass
-1.8%). Against tuned XGBoost it wins 23 of 51, median gap +0.3%.

## How it got here

The previous full run (before `small_data_caps` and `cat_ordinal_max_card`)
scored Elo 1267, rank 37, over 50 datasets. The current run differs by both
changes at once, so the +51 Elo is their combined effect; neither was measured
alone on the bagged protocol. Per dataset, 31 of the 50 shared tasks improved
(mean -2.8% metric error). The largest moves are on data with low-cardinality
categoricals, which used to be target-encoded and are now split on directly:
anneal -39%, website_phishing -19%, in_vehicle_coupon_recommendation -10%,
customer_satisfaction_in_airline -9%. Three tasks got worse by more than 5%
(Bioresponse +12%, maternal_health_risk +8%, APSFailure +8%); maternal is the
known small-data-cap tail, the other two have no categoricals and are not
explained.

The rest of this page analyses the earlier 1267 run and the experiments that
led to `small_data_caps`. Its numbers are kept as measured then.

## Where the remaining gap is: small data

The Elo gap is not spread evenly. If you rank YABT against all 78 leaderboard
methods on each dataset separately, the result splits cleanly on dataset size:

| band | datasets | YABT median rank |
|---|--:|--:|
| n ≥ 2500 | 33 | 30 / 78 |
| n < 2500 | 17 | 51 / 78 |

(In the current run those medians are 31.5 / 78 over 34 datasets and 37 / 78
over 17.)

On the larger two-thirds of the benchmark YABT is already a top-40 method. The
whole deficit is an overfitting gap on the small third.

`small_data_caps` (on by default) is the response. Over those 17 datasets at
six CV splits each, capping to 4 leaves improves 14 of 17, at a median -3.97%
metric error and 0.63x train time. Replaying those per-dataset deltas through
a local Bradley-Terry fit of the leaderboard, which reproduces the published
Elo exactly, projects **Elo 1267 to about 1305, rank 37 to 30**.

Treat that as an upper bound rather than a measurement. The A/B fits one model
per split, while TabArena bags 8, and bagging is itself variance reduction, so
it should absorb part of the same win. The full bagged run has since been done, together
with `cat_ordinal_max_card`: Elo 1318, rank 29.

The change has a real tail, and it is worth knowing where. Smooth regression
targets that genuinely want the capacity lose out (airfoil_self_noise +8.7%),
as does small multiclass (website_phishing +3.7%). `auto_tune` offers the
uncapped config as a candidate for exactly those cases.

Two details that shaped the rule. Per dataset, 14 of the 17 have their optimum
at 8 leaves or fewer. And the best budget does not track the feature count
(median 5.5 for ≤9 features, against 4 for ≥13), so dataset size, not width,
is what the cap keys on.

Above the threshold the same lever keeps working, but it stops being worth it.
Halving the budget to 15 leaves wins 8 of 11 (median -0.35%) on tasks with
2500 ≤ n < 9000, and 6 of 11 (median -0.17%) on 9000 ≤ n < 30000. It also gets
steadily more expensive as n grows, because a smaller budget means more trees
before early stopping fires: 1.2x train time on the mid band and 1.84x on the
large one. A weak win at 84% more compute belongs behind a validation gate, so
it ships as the `auto_tune` candidate `half-budget` rather than as a default.
Deployed everywhere it wins, the projection would be Elo ~1328, rank 27.

## CPU vs GPU, and the wide-data caveat

Accuracy is device-neutral. Over the 50 datasets both devices completed, the
median CPU/GPU metric-error ratio is 0.999, and CPU is better on 28 of 50
(Elo 1267 on CPU against 1266 on GPU, same rank).

Train time favors CPU at these dataset sizes: a median 1.7 s/1K rows on CPU
against 3.3 on GPU. That is because TabArena's datasets are small enough that
GPU kernel-launch latency dominates (anneal takes 183 s on GPU and 22 s on
CPU).

The exception is **wide** data. The CPU grower's per-tree cost scales with the
feature count, so the GPU pulls far ahead: hiva_agnostic (1617 features) is
13x slower on CPU, Bioresponse (1776) is 5.8x, and **QSAR-TID-11 (1025
features) does not finish within TabArena's 1-hour per-model budget on CPU at
all**, against 94 s on GPU.

In the earlier 1267 run that task was therefore excluded, for every method. In
the current run it finished in 3304 s, just inside the budget, so the table
above covers all 51 datasets; a slower machine may still time out on it. On GPU, YABT ranks
32/78 on that task, slightly better than its overall rank, so dropping it
flatters YABT marginally. Use `device="cuda"` for wide feature matrices.

The TabArena default config lives in `benchmarks/tabarena/yabt_model.py`:
`learning_rate=0.05`, `subsample=colsample=0.9`, a 10k-tree cap with
`early_stopping_rounds=50` on the fold's validation split,
`cat_count_features=True`, `cat_combinations=16`, and
`calibrate_multiclass=True`. Every piece was A/B-selected on a fold-0 proxy
sweep and confirmed on the full bagged protocol. See
`benchmarks/tabarena/ab_tabarena_proxy.py` for the sweep harness and the
measurements.

## Reproducing the numbers

The harness needs a TabArena environment. See `benchmarks/README.md` for
setup. Then, from `benchmarks/tabarena/`:

```bash
python run_tabarena.py                 # smoke run: 3 small datasets
python run_tabarena.py --full          # full TabArena-Lite, GPU if one is present
python run_tabarena.py --full --cpu    # CPU-only: the numbers reported above
```

Results cache under `experiments/`, so re-runs resume where they left off. The
leaderboard CSV, Pareto fronts, and win-rate matrix land in `eval/`.

See the [README](../README.md) for the headline numbers.

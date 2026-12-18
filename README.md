# YABT: Yet Another Boosting Tree

YABT is a gradient boosting library for tabular data. Like XGBoost or
LightGBM, it trains a sequence of small decision trees, where each tree
corrects the mistakes of the ones before it.

What makes it different is what sits in each leaf. Most boosted trees put a
single constant there. YABT can put a small **linear model** instead, so a
leaf captures the trend inside its region rather than flattening it. That is
on by default.

It uses the scikit-learn API (`fit` / `predict` / `predict_proba`), so it
drops into code written for XGBoost or LightGBM. It runs on multi-core CPU or
CUDA, and `device="auto"` picks whichever you have.

> **Heads up: this is a research project, not a production library.**
> It scores well on [TabArena](docs/benchmarks.md), where its default config is
> the second strongest GBDT default after CatBoost's and the fastest to train
> in that group, though tuned XGBoost, LightGBM and CatBoost still rank above
> it. But it has none of a mature library's hardening: no
> distributed training, no out-of-core training, no ecosystem tooling. SciPy
> sparse input is accepted, but densified rather than exploited.

## Install

```bash
uv sync          # with uv (recommended)
pip install -e . # or with pip
```

That is all you need. YABT is pure Python and works out of the box. There is
one optional C component for extra CPU speed, described in
[docs/features.md](docs/features.md#native-components-optional).

## Quick start

```python
from yabt import YABTClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

clf = YABTClassifier(
    n_estimators=10_000,      # a cap only; early stopping picks the real count
    early_stopping_rounds=50,
    learning_rate=0.05,
    subsample=0.9,
    colsample=0.9,
)
clf.fit(X_train, y_train)
proba = clf.predict_proba(X_test)
```

That is the config YABT uses on TabArena. With no `eval_set`, it carves off
15% of your training data to drive early stopping; pass
`eval_set=(X_val, y_val)` to use your own split instead.

## Things you get for free

- **Missing values.** No imputation needed. NaNs get their own bin above every
  real value, so missingness becomes a category trees can split on.
- **Categorical columns.** Pass the indices:
  `clf.fit(X, y, categorical_features=[0, 3, 7])`. Columns with up to 32
  levels are split on directly as ordinal codes; higher-cardinality ones are
  target-encoded without leakage.
- **Row weights.** `fit(X, y, sample_weight=w)` on the classifier and
  regressor. Weights scale the gradients, so they reach split gains, leaf
  values, and per-leaf models alike.
- **Pickling.** Fitted estimators round-trip to bit-identical predictions.
  There is no versioned on-disk format, so a pickle needs a compatible YABT
  and PyTorch.

## How it works

YABT builds a sequence of trees, each trained to predict the error left over
by the trees before it, then sums their contributions.

Each tree is grown with the standard histogram method: continuous features are
binned into small integer buckets (0 to 255), bucketed error sums give a gain
score for every candidate split, and the highest-gain split wins until the
leaf or depth budget is hit. On CPU that runs on an OpenMP C grower, on GPU a
batched CUDA grower.

The interesting part is the leaves. **Neural leaves** (on by default) put a
small linear model in each one, which helps at near-equal cost.
**Refinement** (off by default, `refine_steps > 0`) additionally nudges
thresholds and leaf values with gradient descent, but A/B tests show about 10%
more training time for negligible gain.

## Features

All of these are A/B-tested. [docs/features.md](docs/features.md) has the
details and the measured trade-offs.

| Feature | Flag | Default | What it does |
|---|---|---|---|
| Neural leaves | `neural_leaves` | on | small per-leaf model instead of a constant |
| Interaction-aware splits | `interaction_aware` | on (n≥2000) | learned feature interactions steer tree growth |
| Small-data caps | `small_data_caps` | on | cap the tree budget to 4 leaves below 2500 rows |
| Product features | `product_features` | off | auto-built feature products for multiplicative targets |
| Differentiable refinement | `refine_steps` | off | gradient-descent polish of splits and leaves |
| Kernel splits | `kernel_splits` | off | non-linear RBF "blob" splits at a node |
| Stochastic routing | `stochastic_routing` | off | smooth, probabilistic predictions |
| Seed ensembling | `n_ensemble` | off (1) | average several seeds to cut variance |
| Auto-tuning | `auto_tune` | off | picks hyperparameters per dataset before fitting |
| Adaptive features | `adaptive_features` | off | feature importance learned during training |
| GOSS sampling | `goss_enabled` | off | keep big-error rows, subsample the rest |
| Multi-task | `YABTMultiTaskRegressor` | | one shared tree structure across many targets |

## Benchmarks

On [TabArena-Lite](https://tabarena.ai) (51 curated datasets, official
protocol, against 70+ methods), **YABT's default config scores Elo 1318, rank
29 of 78**. That is the strongest GBDT *default* after CatBoost's, ahead of
the XGBoost, LightGBM, and EBM defaults, and ahead of several *tuned* entries.
Trained on CPU so train times compare like for like:

| # | Model | Elo | Median train s/1K rows |
|--:|---|--:|--:|
| 21 | XGBoost (tuned + ensembled) | 1356 | 701.0 |
| 23 | CatBoost (default) | 1340 | 6.7 |
| 26 | XGBoost (tuned) | 1336 | 701.0 |
| 27 | ChimeraBoost (tuned + ensembled) | 1327 | 2047.6 |
| **29** | **YABT (default)** | **1318** | **1.6** |
| 38 | EBM (tuned + ensembled) | 1256 | 2963.5 |
| 51 | XGBoost (default) | 1184 | 2.1 |
| 56 | LightGBM (default) | 1154 | 2.2 |

Tuned XGBoost (1336) is 17 Elo ahead, well inside the roughly ±45 confidence
interval, and YABT wins 23 of the 51 datasets against it head to head. Small
datasets remain the weaker band: YABT's median rank is 31.5/78 above 2500 rows
and 37/78 below it (it was 51/78 before `small_data_caps` and
`cat_ordinal_max_card`, both on by default).

[docs/benchmarks.md](docs/benchmarks.md) has the full analysis, the CPU/GPU
and wide-data caveats, and how to reproduce the numbers. `benchmarks/` has the
harness.

## Documentation

- [docs/features.md](docs/features.md) - every optional feature, with measurements
- [docs/benchmarks.md](docs/benchmarks.md) - full TabArena results and caveats
- [docs/parameters.md](docs/parameters.md) - complete parameter reference

## License

MIT. See the [LICENSE](LICENSE) file for details.

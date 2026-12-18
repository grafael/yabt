# Features in depth

Each of these was A/B-tested. The measured trade-offs are below.
See the [README](../README.md) for the short version, and
[parameters.md](parameters.md) for the full parameter reference.

## Neural leaf networks

Instead of a constant value, each sufficiently populated leaf can hold a small
model over the tree's most informative features. It is fitted to the boosting
Newton objective at the current ensemble margin, so each leaf captures the
residual structure within its region.

`leaf_net_hidden=0` (the default) fits a closed-form ridge-linear model per
leaf. Anything above 0 trains a small tanh MLP per leaf.

```python
reg = YABTRegressor(
    neural_leaves=True,      # per-leaf models (ON by default; set False to disable)
    leaf_net_hidden=0,       # 0 = ridge-linear leaves; >0 = tanh MLP width
    leaf_net_features=8,     # net inputs: top split features + strongest rest
    leaf_net_min_samples=50, # smaller leaves keep their constant value
)
```

Linear leaves match or beat constant leaves at near-equal training cost, and
the gains are largest at small tree budgets (+2 to +3 points of accuracy or R²
at 25 trees on california and digits in our A/Bs).

The MLP variant did not outperform linear leaves in benchmarks and trains
several times slower, so stick with `leaf_net_hidden=0` unless you are
experimenting.

## Interaction-aware splits

YABT learns a feature-interaction matrix during training, from
ancestor-descendant split pairs on tree paths. (A split on B underneath a
split on A means B's effect is conditioned on A.)

With `interaction_aware=True`, that matrix steers later tree growth. At each
node, features that historically interact with the features already on the
node's path get a selection boost, capped at `1 + interaction_boost`. The
boost only flips near-ties, since split acceptance and leaf ordering always use
the true unboosted gain. Interaction counts are measured against the
background rate, so uniform noise produces no steering.

```python
reg = YABTRegressor(
    interaction_aware=True,  # learned interactions guide growth (ON by default, n>=2000)
    interaction_boost=0.5,   # selection boost cap; try 1.0 for interaction-heavy data
)
```

In our A/Bs this is the strongest of the novel features on tabular data: +5 R²
points on a products-of-features regression in 30 dims, +1.2 accuracy points
on a 30-dim classification benchmark, small wins on friedman1 and california,
and a 0.2 point cost on digits, which has no real feature interactions.
Overhead is about 10 to 20% training time. The learned pairs are exposed
directly via `model.booster_.top_interactions(k)`.

It turns itself off for datasets under 2000 rows, where the interaction counts
are too noisy to trust and steering hurts more than it helps (-2.5 R² points
on a 442-row benchmark in our A/Bs). The `interaction_aware=True` default
still reflects this gate: it turns on once the dataset is large enough.

## Kernel-based splits

On top of the usual axis-aligned splits (`x[f] <= t`), YABT can split nodes by
RBF similarity to a landmark point sampled from the node's own rows:
`exp(-gamma * ||x - c||^2) <= t`.

This carves out spherical regions in scale-normalized feature space, so a
single split can capture structure that axis-aligned trees need many splits to
approximate. At each node both split types compete on the same Newton gain
criterion, and the better one wins.

```python
clf = YABTClassifier(
    kernel_splits=True,      # enable RBF landmark splits (off by default)
    kernel_candidates=8,     # landmarks sampled per node
    kernel_gamma=0.0,        # RBF bandwidth; 0 = median-distance heuristic
    kernel_min_samples=64,   # only try kernel splits on nodes this large
)
```

`kernel_importance_weighting` ("node" or "ema") additionally weights the
distance by per-feature split gain, so important features dominate it. This is
experimental and off by default. In our A/B tests neither variant beat the
uniform distance, because gain-adaptive distances tend to select kernel splits
whose in-sample advantage does not generalize.

Worth being precise about the win here. On a noisy XOR problem with depth-1
trees **and constant leaves** (`neural_leaves=False`), axis-aligned boosting
stays at chance, around 50% accuracy, since the target is not additive in the
features, while kernel splits reach about 95%. With the default linear leaves
the axis baseline is no longer stuck at chance, because a stump plus a linear
leaf already spans XOR (0.87 against 0.87 for kernel splits on a 5%-noise XOR,
6 features, 100 stumps). So the gap this feature closes is the one that
constant-leaf trees have.

## Stochastic routing

Trees are trained with hard routing as usual, but at inference each internal
node can route probabilistically. A row goes left with probability
`sigmoid((threshold - x) / (tau * scale))`, and the prediction is the exact
expectation over all root-to-leaf paths. You get a smooth prediction function,
differentiable in x, instead of a piecewise-constant one.

```python
reg = YABTRegressor(
    stochastic_routing=True,  # soft inference (off by default)
    routing_tau=0.05,         # gate width relative to the feature's scale
)
```

In our A/Bs this helps on smooth or noisy targets (+1.5 accuracy points and
better log loss on a synthetic 30-dim task, +0.6 R² on Friedman #1) and hurts
when the target has genuine discontinuities (california housing, digits). So
it is off by default. Reach for it when you believe the underlying function is
smooth, or when you need continuous or differentiable predictions downstream.

Be aware that soft inference is markedly slower than hard routing, and the gap
widens with row count. Over 100 trees it measured 4.4x at 2K rows on CPU, 7.4x
at 50K rows on GPU, and 57x at 50K rows on CPU (2.1 s). Hard routing takes the
OpenMP C apply path, while soft routing walks the nodes in Python over an
`(n_rows, n_nodes)` probability matrix. That is fine for interactive
prediction, but not for large batch scoring.

## Auto-tuning

With `auto_tune=True`, YABT picks per-dataset hyperparameters before the final
fit, via a bounded validation search over a small curated candidate set. The
candidates are informed by the A/B results above: constant leaves for
sharp-boundary data, slower and deeper against faster and shallower, a
stronger interaction boost, and so on. Each candidate is scored on a held-out
split at the deployment tree count, and the winner is refit on all the data.

```python
clf = YABTClassifier(
    n_estimators=200,
    auto_tune=True,   # validation search before the final fit (off by default)
)
clf.fit(X, y)
print(clf.booster_.tuning_report_["selected"])  # which candidate won
```

The candidate set depends on dataset size, because the two leaf-budget
candidates are mirror images of each other. Below 2500 rows `small_data_caps`
has already bound the budget to 4, so the candidate is `uncapped-small-data`,
the escape hatch for datasets that want the capacity back. Above 2500 rows the
budget is the default 31, so the candidate is `half-budget`, which is 15
leaves. Each one is a duplicate of `user-config` on the other side of the
threshold, and is dropped there rather than costing a fit.

This is a bounded search, a handful of fits, not an open-ended sweep. How
candidates are scored depends on how much data you have:

- **600 rows and up:** a single holdout.
- **150 to 600 rows:** 3-fold cross-validation, because one split is too noisy
  to trust.
- **Under 150 rows** (or fewer than 20 trees): tuning is skipped entirely and
  your parameters are left alone.

In our A/Bs it improves or matches the default everywhere (california +0.4 R²,
synthetic 30-dim +1.3 accuracy points, friedman1 and digits correctly left at
the default), at a cost of roughly one fit per candidate. Pass your own
`eval_set` and it tunes against that instead of an internal split. The chosen
configuration is reported on `booster_.tuning_report_`.

## Seed ensembling

`n_ensemble=k` fits `k` boosters that differ only in seed and averages them
(margins for regression and binary, probabilities for multiclass).

This is pure variance reduction, so it only does anything when training is
stochastic. With `subsample` and `colsample` both at 1.0 the members are
identical, and you have paid `k` times over for one model.

```python
clf = YABTClassifier(n_ensemble=4, subsample=0.9, colsample=0.9)
```

On TabArena-Lite, `n_ensemble=4` scores Elo 1289 against 1266 for a single fit
(rank 33 against 37), at about 3.9x the train time. A local A/B over 11
datasets agrees: median -1.4% metric error, better on 9 of 11. It is off by
default because of the cost, not the accuracy.

With it on, `booster_` becomes a `SeedEnsemble`. Its members are in
`booster_.members_`, and attribute lookups such as `booster_.binner` or
`booster_.top_interactions()` fall through to the first member.

## Multi-task learning

`YABTMultiTaskRegressor` predicts several targets at once by growing one
shared tree structure for all of them. Each split is chosen on the summed
per-target gain, and every leaf stores a value per target. Correlated targets
transfer through common splits and regularize one another, while unrelated
targets fall back to roughly independent fits.

```python
from yabt import YABTMultiTaskRegressor

reg = YABTMultiTaskRegressor(n_estimators=200, max_leaves=16)
reg.fit(X, Y)          # Y is (n_samples, n_targets)
P = reg.predict(X)     # (n_samples, n_targets)
```

The structural sharing buys two things:

1. **Efficiency.** One model of `n_estimators` trees instead of one model per
   target. That is about 3x faster to train and 8x fewer trees on an 8-target
   problem, with proportional inference savings.
2. **Accuracy when data is scarce.** When training data is limited relative to
   the number of correlated targets, sharing splits acts as regularization
   (+0.5 to +0.9 R² points across 4 to 8 correlated targets at a few hundred
   rows in our A/Bs, and the effect grows with the number of targets).

With abundant data the shared structure is a mild constraint, and independent
models edge ahead by a fraction of a point. On uncorrelated targets the two
are within noise. So multi-task is the right tool when your targets are
related and data or compute is the bottleneck.

Two limits: numeric features only, and the single-task extras (kernel splits,
neural leaves, soft routing, interaction-aware growth) do not apply to this
path.

## Native components (optional)

YABT needs no build step. The one native component is the optional **OpenMP C
grower** (`yabt/_cgrow/grow.c`), a multi-core drop-in for the single-threaded
Numba grower.

It is not shipped as a precompiled binary. Instead it is compiled once, on
demand, into a shared library cached next to the source, the first time a
`fit` actually uses it. The cache key is a hash of the source plus the exact
build command. You need a C compiler with OpenMP support: `gcc` or `clang` on
Linux, Apple Clang plus Homebrew `libomp` on macOS, MinGW or MSVC on Windows.

If no working compiler is found, YABT quietly falls back to the Numba grower.
That is a **performance** fallback, not a correctness one. Single-threaded C
is at parity with Numba, and the C grower's only edge is multi-core scaling.

To compile it ahead of time, for example in a Dockerfile or a CI step so that
the cost and any toolchain problems show up before your first training run:

```bash
python -m yabt.grow_c
```

That reports the detected compilers and the cached library path on success, or
the per-candidate build errors on failure. To skip the C grower entirely, pass
`c_grower=False` to any estimator.

See `benchmarks/` for the [TabArena](https://github.com/autogluon/tabarena)
harness and results against XGBoost, LightGBM, CatBoost, and 70+ other methods.

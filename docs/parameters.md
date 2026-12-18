# Parameters

Every hyperparameter is a keyword argument to the estimator constructors
(`YABTClassifier`, `YABTRegressor`, `YABTMultiTaskRegressor`).

Starting out, the ones that matter most are `n_estimators`, `learning_rate`,
`max_leaves`, `subsample`, and `colsample`. The rest is reference material,
grouped by feature area, and you can skip any group whose feature you are not
using.

`YABTMultiTaskRegressor` honors only the **Core tree / boosting** params plus
`early_stopping_rounds`, `seed`, and `device`. The single-task extras do not
apply to its shared-structure path.

This table is checked against the code by `tests/test_param_docs.py`.
| Parameter | Default | Description |
|---|---|---|
| **Core tree / boosting** | | |
| `n_estimators` | `500` | Number of boosting iterations (trees). |
| `learning_rate` | `0.1` | Shrinkage applied to each tree's contribution. |
| `max_leaves` | `31` | Maximum number of leaves per tree. |
| `max_depth` | `64` | Maximum tree depth. |
| `reg_lambda` | `1.0` | L2 regularization on leaf weights. |
| `gamma` | `0.0` | Minimum loss reduction required to make a split. |
| `min_split_gain_rel` | `0.0` | Scale-invariant min-split-gain floor: per tree, an effective gamma of min_split_gain_rel * var(gradients) is added, refusing noise splits without a target-scale-dependent absolute threshold. |
| `min_child_weight` | `1e-3` | Minimum sum of Hessian (instance weight) allowed in a child. |
| `min_samples_leaf` | `20` | Minimum number of samples per leaf. |
| `subsample` | `1.0` | Row subsampling ratio drawn per tree. |
| `colsample` | `1.0` | Column (feature) subsampling ratio per tree. |
| `max_bins` | `256` | Number of histogram bins used to discretize features. |
| `small_data_caps` | `True` | Below 2500 rows, cap the tree budget to 4 leaves and the per-leaf model floor to 20 rows, where the default 31-leaf budget overfits. Caps only, never inflations -- but they do bind against an explicitly larger `max_leaves`, the same way `refine_steps` and `interaction_aware` are gated on row count. On by default: over the 17 sub-2500-row TabArena-Lite tasks, 14 improve at a median -3.97% metric error and 0.63x train time. The tail is smooth regression targets that want the capacity (airfoil_self_noise +8.7%) and small multiclass (website_phishing +3.7%), so `auto_tune` offers the uncapped config as a candidate and deploys it where a validation split says it helps. Set False to disable. |
| `n_ensemble` | `1` | Fit this many boosters differing only in seed and average them. Pure variance reduction, so it does nothing unless training is stochastic (`subsample`/`colsample` < 1). TabArena-Lite at 4: +22 Elo (1266 -> 1289) for ~3.9x the train time, hence opt-in. |
| **Differentiable refinement** | | |
| `refine_steps` | `0` | Gradient-descent refinement steps applied to splits and leaves after each tree (0 disables; effective steps adapt to dataset size). Off by default: costs ~10% of fit time for negligible gain on real tabular data. Opt in with `refine_steps > 0`. |
| `refine_lr` | `0.02` | Learning rate for differentiable refinement. |
| `refine_min_gain` | `1e-4` | Skip refinement when the loss is already below this threshold. |
| `refit_every` | `0` | Refit all leaf values across the ensemble every N trees (0 disables). |
| `refit_steps` | `30` | Gradient steps per ensemble refit. |
| `refit_lr` | `0.05` | Learning rate for ensemble refit. |
| **Adaptive features & sampling** | | |
| `adaptive_features` | `False` | Learn feature importances during training and bias sampling toward them. |
| `feature_importance_alpha` | `0.1` | EMA smoothing factor for the learned feature importances. |
| `goss_enabled` | `False` | Gradient-based One-Side Sampling: keep large-gradient rows and subsample the rest. |
| `goss_ratio` | `0.9` | Total fraction of rows kept when GOSS is enabled: the top `1 - goss_ratio` by |gradient| is kept deterministically and the rest of the budget is sampled uniformly (0.9 = top 10% plus a random 80%). At 0.5 and below the random part vanishes and only the top-|gradient| rows are kept. |
| **Interaction-aware growth** | | |
| `detect_interactions` | `False` | Track which feature pairs interact during training. |
| `interaction_aware` | `True` | Steer split selection toward features that interact with those already on the node's path. Only flips near-ties and never inflates the gain used to accept a split. On by default (A/B-verified on tabular data). |
| `interaction_boost` | `0.5` | Maximum multiplicative boost (capped at `1 + interaction_boost`) applied to near-tie gains by interaction steering. |
| **Product features** | | |
| `product_features` | `False` | Detect feature groups that drive the residual multiplicatively (via the magnitude signal corr(x^2, r^2)) and append their products as columns before training, so the greedy splitter can use interactions like x_i*x_j*x_k that have no marginal gain. A correlation guard keeps a product only when it beats its components, so data without multiplicative structure is left untouched. Off by default (A/B: large win on multiplicative targets, neutral elsewhere). |
| `product_max_features` | `5` | Number of top magnitude-signal features scanned for products. |
| `product_max_order` | `3` | Highest product order considered (3 = up to triple products). |
| `product_min_corr` | `0.03` | Absolute residual-correlation floor for a product to be kept. |
| `product_corr_gain` | `1.3` | A product is kept only if its residual correlation exceeds this factor times the best correlation of its component features. |
| **Kernel splits** | | |
| `kernel_splits` | `False` | Enable RBF landmark ("blob") splits for non-linear boundaries. |
| `kernel_candidates` | `8` | Number of candidate landmarks evaluated per node. |
| `kernel_gamma` | `0.0` | RBF bandwidth; 0 uses a per-landmark median-distance heuristic. |
| `kernel_min_samples` | `64` | Minimum node size for a kernel split to be considered. |
| `kernel_importance_weighting` | `False` | EXPERIMENTAL. Weight kernel distances by per-feature split gain. False = uniform (best overall in A/B tests); "node" / True = gains of the node being split; "ema" = EMA of root-level gains from previous iterations. |
| **Neural leaves** | | |
| `neural_leaves` | `True` | Fit a small per-leaf model instead of a constant value. On by default (linear leaves A/B-verified to win or tie at ~equal cost). |
| `leaf_net_hidden` | `0` | Hidden width; 0 = ridge-linear leaves, >0 = tanh MLP of this width. |
| `leaf_net_features` | `8` | Number of top tree-split features used as leaf-model inputs. |
| `leaf_net_l2` | `1.0` | L2 regularization for the leaf models. |
| `leaf_net_steps` | `40` | Adam steps per tree (MLP leaves only). |
| `leaf_net_lr` | `0.05` | Adam learning rate (MLP leaves only). |
| `leaf_net_min_samples` | `50` | Leaves smaller than this keep their constant value. |
| **Auto-tuning** | | |
| `auto_tune` | `False` | Search curated hyperparameter candidates before the final fit: scored on a single holdout at 600+ rows, by 3-fold CV between 150 and 600 rows, and skipped entirely below 150 rows or fewer than 20 trees. An `eval_set` passed to `fit` is scored on directly at any size. |
| **Stochastic routing** | | |
| `stochastic_routing` | `False` | Use soft (expected-path) routing at inference; trees are still grown and trained hard, but predictions become smooth in X. |
| `routing_tau` | `0.05` | Gate width as a fraction of the split feature's scale. |
| **Growth strategy** | | |
| `levelwise` | `"auto"` | Breadth-first (level-wise) growth with sibling subtraction. "auto" enables it on CUDA when `max_leaves >= 16` (~1.8x faster), otherwise uses the best-first heap grower; it also falls back to the heap below 16 leaves or when `kernel_splits` is on. True/False force it on/off (True still skips kernel splits). |
| `numba_grower` | `"auto"` | Use the Numba-JIT compiled best-first grower on CPU (1.5-4x faster than the torch grower at identical accuracy). "auto" enables it on CPU for the axis-split path; it falls back to the torch grower on CUDA, on the level-wise path, or when `kernel_splits` is on. True/False force it on/off (True still falls back where unsupported). |
| `c_grower` | `"auto"` | Use the OpenMP-parallel C grower: the same leaf-wise kernel as the Numba grower but with the histogram build and split search threaded across cores (the Numba grower is single-threaded), bit-identical trees. "auto" uses it wherever the Numba grower runs when a C compiler is available and the problem is large enough to amortize threads, else falls back to Numba. True forces it on (still falls back if no compiler); False disables it. |
| `c_grower_threads` | `0` | OpenMP thread cap for the C grower; 0 picks a default (min(cores, 8), or `OMP_NUM_THREADS` if set above 1). The `YABT_NUM_THREADS` environment variable caps every C kernel, tree routing included, and is honored at 1: set it when running several fits in parallel. |
| `sparse_hist` | `"auto"` | Sparse histogram build for the Numba grower: store each feature's non-modal bins and fill the modal bin by subtraction, making a histogram cost O(node_nnz + F) instead of O(node_rows * F). The win is on wide, sparse data (e.g. ~1.3x on Santander, 4991 features 97% zero), accuracy-neutral. "auto" uses it only when the data is dense enough below `sparse_hist_max_density` and rows are not subsampled; True/False force it (still requires the Numba grower). |
| `sparse_hist_max_density` | `0.5` | Max fraction of explicitly-stored cells for "auto" `sparse_hist` to engage; above this the dense builder is used (no sparsity to exploit). |
| **Training control** | | |
| `multiclass` | `"softmax"` | Multiclass strategy: "softmax" grows one tree per class per round on the joint softmax cross-entropy gradients (shared binning, joint early stopping on multiclass log loss); "ovr" trains one independent binary booster per class. The classifier falls back to OvR when an opt-in feature the softmax loop does not support is enabled (kernel splits, GOSS, adaptive/product features, refinement/refit, auto-tune, stochastic routing). |
| `early_stopping_rounds` | `50` | Stop if the eval metric does not improve for this many rounds (0 disables). The metric is computed on the `eval_set` passed to `fit`, or on a `validation_fraction` holdout carved automatically when no `eval_set` is given. |
| `validation_fraction` | `0.15` | Fraction of the training data carved off (stratified for the classifier, seeded by `seed`) to drive early stopping when `fit` is called without an `eval_set`, so the tree count adapts to the dataset instead of overfitting small data at the full `n_estimators` budget. Not carved -- the full data is trained on, as before -- when early stopping is disabled or could never trigger (`n_estimators` <= `early_stopping_rounds`), when set to 0, when the holdout would have fewer than 50 rows, or under `auto_tune` (which manages its own validation). |
| `seed` | `0` | Random seed. |
| `device` | `"auto"` | "auto" picks "cuda" when available, else "cpu"; may also be set to "cuda" or "cpu" explicitly. |
| `verbose` | `False` | Print per-iteration training progress. |
| `cat_smoothing` | `10.0` | Smoothing strength for the leakage-free target encoding of categorical columns (selected via the `categorical_features` argument to `fit`). |
| `cat_per_class` | `False` | Multiclass only: target-encode each categorical column once per class (one-vs-rest indicators), replacing the column with class 0's encoding and appending the rest, instead of encoding the raw class index (whose mean is ordinal noise). |
| `cat_count_features` | `False` | Append a log1p train-frequency column per categorical, so trees can split on how common a category is independently of its target rate. |
| `cat_combinations` | `0` | Target-encode up to this many categorical *pairs* (CatBoost-style feature combinations, strongest parent columns first) and append them as extra columns, so trees can split on conjunctions that neither parent captures alone. 0 disables. |
| `cat_ordinal_max_card` | `32` | Categorical columns with at most this many distinct training values are passed to the trees as ordinal codes instead of being target-encoded; only higher-cardinality columns get the target encoding. The permutation encoding gives each training row its own noisy value, which blurs the identity of low-cardinality categories. Paired A/B over the 33 TabArena-Lite tasks with categoricals, three splits each: 20 improve, mean -4.4% metric error (anneal -44%, NATICUSdroid -24%, website_phishing -20%), worst +2.7%. 0 disables. |
| `cat_combinations_min_card` | `8` | Only categorical columns with at least this many distinct training values are eligible as pair parents: small-cat conjunctions are reachable with two ordinary splits, so their pair encodings are noise columns, while high-cardinality conjunctions carry unique signal. |
| `calibrate_multiclass` | `False` | Vector-scale multiclass probabilities (per-class scale and bias on log p, re-softmaxed) fit on the `eval_set` after training. Bounded near identity and L2-pulled toward it, so a small validation set cannot push predictions far from the uncalibrated ones. Requires an `eval_set`; classifier-only, no effect on binary problems. |
| `svd_features` | `0` | Append this many PCA projections of the (encoded, standardized) feature matrix as extra columns. Axis-aligned splits cannot express linear combinations of features; the top principal directions hand the strongest ones to the grower as ordinary columns. 0 disables. |
| `svd_min_features` | `32` | Minimum encoded width for `svd_features` to engage: with few columns the top principal directions are near-copies of raw features and the extra columns just dilute sampling, while many correlated columns carry real linear structure. |

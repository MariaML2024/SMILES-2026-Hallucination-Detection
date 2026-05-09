# SMILES-2026 Hallucination Detection Solution

## Reproducibility

Install the project dependencies and run the official entry point:

```bash
pip install -r requirements.txt
python solution.py
```

The script extracts hidden states from `Qwen/Qwen2.5-0.5B`, evaluates the probe
with repeated stratified folds, writes `results.json`, then fits the final probe
and writes `predictions.csv`.

The code only modifies the allowed files:

- `aggregation.py`
- `probe.py`
- `splitting.py`

## Final Approach

The dataset is small, so I avoid training a neural network directly on a large
concatenation of raw hidden states.  Instead, the solution converts hidden
states into a compact tabular representation and trains a small sklearn
ensemble.

### Feature Extraction

`aggregation.py` uses a custom ladder of layers:

```text
8, 10, 12, 14, 16, 18, 20, 22, 24
```

For each sample it stores the last-token embedding from these layers.  These
embeddings are not fed directly to the final classifier.  They are kept so that
`probe.py` can compute supervised projection directions using only the current
training fold.

The engineered block is independent of public fork feature lists.  It includes:

- sequence length and tail-window length;
- per-layer last-token statistics: norm, mean, standard deviation, absolute
  mean, activation quantiles, softmax entropy, energy entropy, and kurtosis;
- adjacent layer transition statistics: cosine similarity, delta norm, and mean
  absolute delta;
- tail-window statistics from the last third of the sequence for selected
  layers: norm trend, entropy peaks, kurtosis peaks, and cosine similarity to
  the final token.

I intentionally did not use graph Laplacian/Kirchhoff features, SHAP-selected
feature lists, or copied CatBoost hyperparameters from public forks.

### Probe

`probe.py` learns class-separating directions inside each training fold:

```text
direction = (mean_hallucinated - mean_truthful) / per_dimension_scale
```

The directions are normalized and then used to project each selected-layer
embedding into scalar features.  The probe also computes:

- per-layer projection values;
- per-layer embedding norms;
- adjacent projection deltas;
- adjacent norm deltas;
- cosine-margin features against truthful and hallucinated centroids;
- summary statistics over the projection ladder;
- all engineered features from `aggregation.py`.

The final probability is a weighted average of three different sklearn models:

- balanced logistic regression for a stable linear margin;
- shallow extra-trees for non-linear thresholds without high variance;
- histogram gradient boosting for smooth interactions among the scalar
  features.

No label information is used outside the current training fold.  Threshold
tuning is performed only on the validation split supplied by `splitting.py`.

### Splitting

`splitting.py` returns 15 folds:

```text
5 stratified outer folds x 3 repeats
```

Each fold contains train, validation, and test indices.  The validation slice is
separate from the reported test slice and is used only to choose the binary
decision threshold for accuracy.

## Why These Choices

The key design goal is to keep the classifier small while still capturing how
the model representation changes near the answer.  Last-token features usually
carry a strong answer-level signal, while the tail-window statistics capture
instability that can appear before the final token.  The projection directions
compress high-dimensional embeddings into supervised scalar margins without
requiring PCA or a neural network.

The ensemble is intentionally conservative.  On a dataset with fewer than 700
labelled rows, a single high-capacity model can overfit one split.  Averaging a
linear model, shallow randomized trees, and a small boosting model gives three
different inductive biases while keeping the feature space compact.

## Experiments and Discarded Ideas

I reviewed public forks before implementing this version.  The strongest public
approach I found used CatBoost, fixed selected feature lists, graph/SVD features,
and dual models for accuracy and AUROC.  I did not reuse that implementation in
the final version because it would be too close to a public solution.

Discarded alternatives:

- Training an MLP on concatenated hidden states.  It has too many parameters for
  the dataset size and is sensitive to random seeds.
- Using all layers from 1 to 24.  This increases extraction size and adds many
  low-level syntactic layers that are not clearly useful for factuality.
- Reusing public SHAP-selected feature lists.  Those lists are effective but
  make the solution insufficiently original.
- CatBoost with copied hyperparameters.  I replaced it with a sklearn ensemble
  so the classifier design and dependencies differ materially.

## Notes

The full `solution.py` run is computationally expensive on CPU because it must
forward all train and competition examples through Qwen2.5-0.5B.  A GPU runtime
is recommended for reproducing `results.json` and `predictions.csv`.

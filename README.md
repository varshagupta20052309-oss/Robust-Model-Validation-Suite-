# Robust Model Validation Suite

A reproducible machine-learning application that trains a baseline neural
network and compares dropout, L2 weight regularization, and early stopping on
the same held-out data.

## Dataset and methodology

The repository does not include a data file, so the application uses the
Wisconsin Diagnostic Breast Cancer dataset bundled with scikit-learn. The
569 observations are split into stratified 60% training, 20% validation, and
20% test partitions. Standardization is fitted on training features only.
Every experiment uses the same split and seed; the test set is used only for
final evaluation, never for training, early stopping, or model selection.

The neural network is a two-hidden-layer NumPy MLP trained with mini-batch
Adam. Four independently initialized variants are compared:

- **Baseline:** no regularization.
- **Dropout:** inverted dropout on hidden layers.
- **L2:** L2 weight penalty on network weights.
- **Early stopping:** baseline configuration with validation-loss checkpoint
  restoration and patience-based stopping.

## Setup

Python 3.10 or later is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run

```bash
python -m model_validation.cli
```

The default run uses seed `42`, up to 120 epochs per model, and writes these
files to `results/`:

- `learning_curves.png` — training and validation loss curves.
- `metrics.csv` — train, validation, and test classification metrics.
- `results.json` — full metrics, histories, split sizes, and configuration.
- `report.md` — measured comparison and interpretation.

Customize the run with:

```bash
python -m model_validation.cli --seed 7 --epochs 150 --batch-size 32 \
  --patience 20 --output-dir experiment-results
```

The report selects the best variant by validation ROC-AUC and shows test
metrics for every model. It also names the strongest regularized variant by
validation ROC-AUC. Its interpretation is generated from the measured results:
regularization is not presumed to help when the baseline already generalizes
well, and the test set is not used to select a model.

## Tests

```bash
python -m pytest
```

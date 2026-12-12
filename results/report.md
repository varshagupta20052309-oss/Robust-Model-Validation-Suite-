# Neural network regularization results

Dataset: **Wisconsin Diagnostic Breast Cancer** (30 features; train/validation/test sizes: 341/114/114).

The scaler was fitted on the training partition only. All variants use the same stratified splits, random seed, architecture, and test set. The test set is held out from training, early stopping, and model selection.

| Model | Epochs | Train loss | Validation loss | Test accuracy | Test ROC-AUC | Test log loss | Val-train loss gap |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 120 | 0.0010 | 0.0708 | 0.9474 | 0.9947 | 0.1345 | 0.0698 |
| dropout | 120 | 0.0040 | 0.0690 | 0.9474 | 0.9934 | 0.1393 | 0.0650 |
| l2 | 120 | 0.0034 | 0.0575 | 0.9474 | 0.9937 | 0.1081 | 0.0541 |
| early_stopping | 82 | 0.0059 | 0.0649 | 0.9386 | 0.9944 | 0.1141 | 0.0590 |

**Best validation ROC-AUC:** baseline. This selection uses validation data only; consult the held-out test metrics above for an unbiased comparison. A positive validation-minus-training loss gap indicates worse loss on unseen validation examples; compare both that gap and validation/test performance when judging overfitting reduction.

## Interpretation

Among the regularized variants, **l2** had the highest validation ROC-AUC (0.9977); its validation log loss was 0.0575 and its validation-minus-training loss gap was 0.0541. The lowest held-out test log loss was from **l2** (0.1081); test scores are reported for comparison, not used to select a model.

A smaller train-validation loss gap is evidence of reduced overfitting only when unseen-data performance remains strong. On this dataset, regularization can improve loss calibration and narrow the gap, while ROC-AUC and accuracy remain close; these results do not imply one technique will be best on every dataset.

See `learning_curves.png` for loss curves and `metrics.csv` or `results.json` for the full metrics and run configuration.

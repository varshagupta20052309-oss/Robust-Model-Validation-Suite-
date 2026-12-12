"""Persist experiment metrics, learning curves, and a concise results report."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def save_results(results: dict, output_dir: str | Path) -> None:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    with (output_path / "results.json").open("w", encoding="utf-8") as file:
        json.dump(results, file, indent=2)

    metric_names = ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss")
    with (output_path / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["model", "split", *metric_names, "generalization_gap"])
        for model_name, model_result in results["models"].items():
            for split in ("train", "validation", "test"):
                metrics = model_result[f"{split}_metrics"]
                writer.writerow(
                    [
                        model_name,
                        split,
                        *(metrics[name] for name in metric_names),
                        model_result["generalization_gap"],
                    ]
                )

    _save_learning_curves(results["models"], output_path / "learning_curves.png")
    (output_path / "report.md").write_text(_build_report(results), encoding="utf-8")


def _save_learning_curves(models: dict, output_path: Path) -> None:
    figure, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, result in models.items():
        epochs = range(1, result["epochs_trained"] + 1)
        axes[0].plot(epochs, result["history"]["train_loss"], label=name)
        axes[1].plot(epochs, result["history"]["validation_loss"], label=name)
    axes[0].set(title="Training loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    axes[1].set(title="Validation loss", xlabel="Epoch", ylabel="Binary cross-entropy")
    for axis in axes:
        axis.grid(alpha=0.25)
        axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=150)
    plt.close(figure)


def _build_report(results: dict) -> str:
    dataset = results["dataset"]
    best_name = results["best_validation_roc_auc"]
    best_regularization = results["best_regularization_validation_roc_auc"]
    regularized_result = results["models"][best_regularization]
    best_test_log_loss = min(
        results["models"],
        key=lambda name: results["models"][name]["test_metrics"]["log_loss"],
    )
    lines = [
        "# Neural network regularization results",
        "",
        f"Dataset: **{dataset['name']}** ({dataset['feature_count']} features; "
        f"train/validation/test sizes: {dataset['split_sizes']['train']}/"
        f"{dataset['split_sizes']['validation']}/{dataset['split_sizes']['test']}).",
        "",
        "The scaler was fitted on the training partition only. All variants use "
        "the same stratified splits, random seed, architecture, and test set. "
        "The test set is held out from training, early stopping, and model selection.",
        "",
        "| Model | Epochs | Train loss | Validation loss | Test accuracy | Test ROC-AUC | "
        "Test log loss | Val-train loss gap |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, result in results["models"].items():
        lines.append(
            f"| {name} | {result['epochs_trained']} | "
            f"{result['train_metrics']['log_loss']:.4f} | "
            f"{result['validation_metrics']['log_loss']:.4f} | "
            f"{result['test_metrics']['accuracy']:.4f} | "
            f"{result['test_metrics']['roc_auc']:.4f} | "
            f"{result['test_metrics']['log_loss']:.4f} | "
            f"{result['generalization_gap']:.4f} |"
        )
    lines.extend(
        [
            "",
            f"**Best validation ROC-AUC:** {best_name}. This selection uses validation "
            "data only; consult the held-out test metrics above for an unbiased "
            "comparison. A positive validation-minus-training loss gap indicates "
            "worse loss on unseen validation examples; compare both that gap and "
            "validation/test performance when judging overfitting reduction.",
            "",
            "## Interpretation",
            "",
            f"Among the regularized variants, **{best_regularization}** had the "
            f"highest validation ROC-AUC ({regularized_result['validation_metrics']['roc_auc']:.4f}); "
            f"its validation log loss was {regularized_result['validation_metrics']['log_loss']:.4f} "
            f"and its validation-minus-training loss gap was "
            f"{regularized_result['generalization_gap']:.4f}. "
            f"The lowest held-out test log loss was from **{best_test_log_loss}** "
            f"({results['models'][best_test_log_loss]['test_metrics']['log_loss']:.4f}); "
            "test scores are reported for comparison, not used to select a model.",
            "",
            "A smaller train-validation loss gap is evidence of reduced overfitting "
            "only when unseen-data performance remains strong. On this dataset, "
            "regularization can improve loss calibration and narrow the gap, while "
            "ROC-AUC and accuracy remain close; these results do not imply one "
            "technique will be best on every dataset.",
            "",
            "See `learning_curves.png` for loss curves and `metrics.csv` or "
            "`results.json` for the full metrics and run configuration.",
        ]
    )
    return "\n".join(lines) + "\n"

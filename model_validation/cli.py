"""Command-line entry point for the validation suite."""

import argparse
from pathlib import Path

from .experiment import ExperimentConfig, run_experiments
from .reporting import save_results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare baseline, dropout, L2, and early-stopping neural networks."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    parser.add_argument("--epochs", type=int, default=120, help="Maximum epochs per model.")
    parser.add_argument("--batch-size", type=int, default=32, help="Mini-batch size.")
    parser.add_argument("--patience", type=int, default=15, help="Early-stopping patience.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results"),
        help="Directory for metrics, plots, and report (default: results/).",
    )
    arguments = parser.parse_args()
    config = ExperimentConfig(
        seed=arguments.seed,
        epochs=arguments.epochs,
        batch_size=arguments.batch_size,
        patience=arguments.patience,
    )

    results = run_experiments(config)
    save_results(results, arguments.output_dir)
    print(f"Dataset: {results['dataset']['name']}")
    print(f"Best validation ROC-AUC: {results['best_validation_roc_auc']}")
    print(
        "Best regularization by validation ROC-AUC: "
        f"{results['best_regularization_validation_roc_auc']}"
    )
    print(f"Results saved to: {arguments.output_dir.resolve()}")
    for name, model_result in results["models"].items():
        metrics = model_result["test_metrics"]
        print(
            f"{name:15} accuracy={metrics['accuracy']:.3f} "
            f"ROC-AUC={metrics['roc_auc']:.3f} "
            f"log_loss={metrics['log_loss']:.3f}"
        )


if __name__ == "__main__":
    main()

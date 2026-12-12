"""Run comparable baseline and regularization experiments."""

from dataclasses import asdict, dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)

from .data import DatasetSplit, prepare_dataset
from .model import NeuralNetwork, TrainingHistory


@dataclass(frozen=True)
class ExperimentConfig:
    seed: int = 42
    epochs: int = 120
    batch_size: int = 32
    patience: int = 15
    dropout_rate: float = 0.3
    l2_strength: float = 1e-3


def _metrics(labels: np.ndarray, probabilities: np.ndarray) -> dict[str, float]:
    predictions = (probabilities >= 0.5).astype(np.int64)
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision_score(labels, predictions, zero_division=0)),
        "recall": float(recall_score(labels, predictions, zero_division=0)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "log_loss": float(log_loss(labels, probabilities, labels=[0, 1])),
    }


def run_experiments(
    config: ExperimentConfig | None = None,
    dataset: DatasetSplit | None = None,
) -> dict:
    """Train four independently initialized variants and evaluate on one test set."""
    config = config or ExperimentConfig()
    dataset = dataset or prepare_dataset(seed=config.seed)
    specifications = {
        "baseline": {"dropout_rate": 0.0, "l2_strength": 0.0, "early_stopping": False},
        "dropout": {
            "dropout_rate": config.dropout_rate,
            "l2_strength": 0.0,
            "early_stopping": False,
        },
        "l2": {
            "dropout_rate": 0.0,
            "l2_strength": config.l2_strength,
            "early_stopping": False,
        },
        "early_stopping": {
            "dropout_rate": 0.0,
            "l2_strength": 0.0,
            "early_stopping": True,
        },
    }
    results: dict[str, dict] = {}

    for name, options in specifications.items():
        model = NeuralNetwork(
            input_size=dataset.train_features.shape[1],
            dropout_rate=options["dropout_rate"],
            l2_strength=options["l2_strength"],
            seed=config.seed,
        )
        history: TrainingHistory = model.fit(
            dataset.train_features,
            dataset.train_labels,
            (dataset.validation_features, dataset.validation_labels),
            epochs=config.epochs,
            batch_size=config.batch_size,
            early_stopping=options["early_stopping"],
            patience=config.patience,
        )
        train_metrics = _metrics(dataset.train_labels, model.predict_proba(dataset.train_features))
        validation_metrics = _metrics(
            dataset.validation_labels,
            model.predict_proba(dataset.validation_features),
        )
        test_metrics = _metrics(dataset.test_labels, model.predict_proba(dataset.test_features))
        results[name] = {
            "config": options,
            "history": {
                "train_loss": history.train_loss,
                "validation_loss": history.validation_loss,
            },
            "epochs_trained": len(history.train_loss),
            "best_epoch": history.best_epoch,
            "stopped_early": history.stopped_early,
            "train_metrics": train_metrics,
            "validation_metrics": validation_metrics,
            "test_metrics": test_metrics,
            "generalization_gap": validation_metrics["log_loss"] - train_metrics["log_loss"],
        }

    best_variant = max(
        specifications.keys(),
        key=lambda name: results[name]["validation_metrics"]["roc_auc"],
    )
    best_regularization = max(
        (name for name in specifications if name != "baseline"),
        key=lambda name: results[name]["validation_metrics"]["roc_auc"],
    )
    return {
        "dataset": {
            "name": dataset.dataset_name,
            "feature_count": len(dataset.feature_names),
            "class_names": list(dataset.target_names),
            "split_sizes": {
                "train": int(dataset.train_labels.size),
                "validation": int(dataset.validation_labels.size),
                "test": int(dataset.test_labels.size),
            },
        },
        "config": asdict(config),
        "models": results,
        "best_validation_roc_auc": best_variant,
        "best_regularization_validation_roc_auc": best_regularization,
    }

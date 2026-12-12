import json

import numpy as np
from sklearn.metrics import log_loss

from model_validation.data import prepare_dataset
from model_validation.experiment import ExperimentConfig, run_experiments
from model_validation.model import NeuralNetwork
from model_validation.reporting import save_results


def test_dataset_splits_are_disjoint_stratified_and_scaled_without_leakage():
    dataset = prepare_dataset(seed=17)

    assert dataset.train_features.shape[0] == 341
    assert dataset.validation_features.shape[0] == 114
    assert dataset.test_features.shape[0] == 114
    assert not set(dataset.train_indices) & set(dataset.validation_indices)
    assert not set(dataset.train_indices) & set(dataset.test_indices)
    assert not set(dataset.validation_indices) & set(dataset.test_indices)
    np.testing.assert_allclose(dataset.train_features.mean(axis=0), 0.0, atol=1e-12)
    assert dataset.train_features.shape[1] == len(dataset.feature_names)


def test_dropout_and_l2_training_produce_finite_loss():
    dataset = prepare_dataset(seed=42)
    for options in ({"dropout_rate": 0.3}, {"l2_strength": 0.01}):
        model = NeuralNetwork(input_size=dataset.train_features.shape[1], seed=9, **options)
        history = model.fit(
            dataset.train_features,
            dataset.train_labels,
            (dataset.validation_features, dataset.validation_labels),
            epochs=3,
            batch_size=64,
        )
        assert len(history.train_loss) == 3
        assert np.isfinite(history.train_loss).all()
        assert np.isfinite(history.validation_loss).all()
        assert np.isfinite(model.predict_proba(dataset.test_features)).all()


def test_network_loss_matches_binary_cross_entropy_without_broadcasting():
    dataset = prepare_dataset(seed=42)
    model = NeuralNetwork(input_size=dataset.train_features.shape[1], seed=9)
    probabilities = model.predict_proba(dataset.validation_features)

    np.testing.assert_allclose(
        model._loss(dataset.validation_features, dataset.validation_labels.reshape(-1, 1)),
        log_loss(dataset.validation_labels, probabilities, labels=[0, 1]),
    )


def test_early_stopping_restores_best_validation_checkpoint():
    features = np.array([[-1.0], [-0.5], [0.5], [1.0]])
    labels = np.array([0.0, 0.0, 1.0, 1.0])
    model = NeuralNetwork(input_size=1, hidden_sizes=(4, 3), seed=3)
    history = model.fit(
        features,
        labels,
        (features, labels),
        epochs=30,
        batch_size=4,
        early_stopping=True,
        patience=3,
        min_delta=1.0,
    )

    assert history.stopped_early
    assert len(history.validation_loss) < 30
    assert history.validation_loss[history.best_epoch - 1] == min(history.validation_loss)


def test_experiment_runs_all_variants_and_writes_complete_report(tmp_path):
    config = ExperimentConfig(epochs=2, batch_size=64, patience=2)
    dataset = prepare_dataset(seed=42)
    results = run_experiments(config, dataset)
    repeated_results = run_experiments(config, dataset)

    assert set(results["models"]) == {"baseline", "dropout", "l2", "early_stopping"}
    for model_result in results["models"].values():
        assert len(model_result["history"]["train_loss"]) == model_result["epochs_trained"]
        assert 0.0 <= model_result["test_metrics"]["roc_auc"] <= 1.0
    assert results == repeated_results
    save_results(results, tmp_path)
    assert (tmp_path / "learning_curves.png").stat().st_size > 0
    assert "Best validation ROC-AUC" in (tmp_path / "report.md").read_text()
    assert json.loads((tmp_path / "results.json").read_text())["models"].keys() == results[
        "models"
    ].keys()

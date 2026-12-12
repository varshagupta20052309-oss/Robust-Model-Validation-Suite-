"""Dataset loading, stratified splitting, and leakage-safe preprocessing."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


@dataclass(frozen=True)
class DatasetSplit:
    """Standardized features and labels for disjoint train/validation/test sets."""

    train_features: FloatArray
    train_labels: FloatArray
    validation_features: FloatArray
    validation_labels: FloatArray
    test_features: FloatArray
    test_labels: FloatArray
    train_indices: IntArray
    validation_indices: IntArray
    test_indices: IntArray
    feature_names: tuple[str, ...]
    target_names: tuple[str, ...]
    dataset_name: str


def prepare_dataset(seed: int = 42) -> DatasetSplit:
    """Load the bundled breast-cancer data and make 60/20/20 stratified splits.

    The scaler is fitted only on the training partition. Validation and test
    data are transformed with those training-only statistics.
    """
    dataset = load_breast_cancer()
    features = np.asarray(dataset.data, dtype=np.float64)
    labels = np.asarray(dataset.target, dtype=np.float64)
    indices = np.arange(labels.size, dtype=np.int64)

    train_validation_indices, test_indices = train_test_split(
        indices,
        test_size=0.2,
        random_state=seed,
        stratify=labels,
    )
    train_indices, validation_indices = train_test_split(
        train_validation_indices,
        test_size=0.25,
        random_state=seed,
        stratify=labels[train_validation_indices],
    )

    scaler = StandardScaler()
    train_features = scaler.fit_transform(features[train_indices])
    validation_features = scaler.transform(features[validation_indices])
    test_features = scaler.transform(features[test_indices])

    return DatasetSplit(
        train_features=train_features,
        train_labels=labels[train_indices],
        validation_features=validation_features,
        validation_labels=labels[validation_indices],
        test_features=test_features,
        test_labels=labels[test_indices],
        train_indices=train_indices,
        validation_indices=validation_indices,
        test_indices=test_indices,
        feature_names=tuple(dataset.feature_names),
        target_names=tuple(dataset.target_names),
        dataset_name="Wisconsin Diagnostic Breast Cancer",
    )

"""A small NumPy multilayer perceptron with Adam, dropout, and L2 regularization."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


def _sigmoid(values: FloatArray) -> FloatArray:
    clipped = np.clip(values, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def _binary_cross_entropy(probabilities: FloatArray, labels: FloatArray) -> float:
    probabilities = probabilities.reshape(-1)
    labels = labels.reshape(-1)
    if probabilities.shape != labels.shape:
        raise ValueError("Probabilities and labels must have equal lengths.")
    probabilities = np.clip(probabilities, 1e-12, 1.0 - 1e-12)
    return float(
        -np.mean(
            labels * np.log(probabilities)
            + (1.0 - labels) * np.log(1.0 - probabilities)
        )
    )


@dataclass(frozen=True)
class TrainingHistory:
    train_loss: list[float]
    validation_loss: list[float]
    best_epoch: int
    stopped_early: bool


class NeuralNetwork:
    """Two-hidden-layer binary classifier trained with mini-batch Adam."""

    def __init__(
        self,
        input_size: int,
        hidden_sizes: tuple[int, int] = (64, 32),
        dropout_rate: float = 0.0,
        l2_strength: float = 0.0,
        seed: int = 42,
    ) -> None:
        if input_size <= 0 or any(size <= 0 for size in hidden_sizes):
            raise ValueError("Input and hidden layer sizes must be positive.")
        if not 0.0 <= dropout_rate < 1.0:
            raise ValueError("dropout_rate must be in [0, 1).")
        if l2_strength < 0.0:
            raise ValueError("l2_strength cannot be negative.")

        self.dropout_rate = dropout_rate
        self.l2_strength = l2_strength
        self._rng = np.random.default_rng(seed)
        layer_sizes = (input_size, *hidden_sizes, 1)
        self.weights = [
            self._rng.normal(
                0.0,
                np.sqrt(2.0 / layer_sizes[index]),
                size=(layer_sizes[index], layer_sizes[index + 1]),
            )
            for index in range(len(layer_sizes) - 1)
        ]
        self.biases = [
            np.zeros((1, layer_sizes[index + 1]), dtype=np.float64)
            for index in range(len(layer_sizes) - 1)
        ]

    def _forward(
        self,
        features: FloatArray,
        training: bool = False,
    ) -> tuple[FloatArray, list[FloatArray], list[FloatArray], list[FloatArray]]:
        activations = [features]
        pre_activations: list[FloatArray] = []
        dropout_masks: list[FloatArray] = []

        for layer_index in range(len(self.weights) - 1):
            pre_activation = activations[-1] @ self.weights[layer_index] + self.biases[layer_index]
            hidden = np.maximum(pre_activation, 0.0)
            if training and self.dropout_rate > 0.0:
                mask = (
                    self._rng.random(hidden.shape) >= self.dropout_rate
                ).astype(np.float64) / (1.0 - self.dropout_rate)
                hidden *= mask
            else:
                mask = np.ones_like(hidden)
            pre_activations.append(pre_activation)
            dropout_masks.append(mask)
            activations.append(hidden)

        logits = activations[-1] @ self.weights[-1] + self.biases[-1]
        return _sigmoid(logits), activations, pre_activations, dropout_masks

    def predict_proba(self, features: FloatArray) -> FloatArray:
        probabilities, _, _, _ = self._forward(features)
        return probabilities.ravel()

    def _loss(self, features: FloatArray, labels: FloatArray) -> float:
        probabilities = self.predict_proba(features)
        return _binary_cross_entropy(probabilities, labels)

    def fit(
        self,
        train_features: FloatArray,
        train_labels: FloatArray,
        validation_data: tuple[FloatArray, FloatArray],
        epochs: int = 120,
        batch_size: int = 32,
        early_stopping: bool = False,
        patience: int = 15,
        min_delta: float = 1e-4,
    ) -> TrainingHistory:
        if epochs <= 0 or batch_size <= 0 or patience <= 0:
            raise ValueError("epochs, batch_size, and patience must be positive.")
        train_labels = train_labels.reshape(-1, 1)
        validation_features, validation_labels = validation_data
        validation_labels = validation_labels.reshape(-1, 1)
        if train_features.shape[0] != train_labels.shape[0]:
            raise ValueError("Training features and labels must have equal lengths.")
        if validation_features.shape[0] != validation_labels.shape[0]:
            raise ValueError("Validation features and labels must have equal lengths.")

        first_moments_w = [np.zeros_like(weight) for weight in self.weights]
        second_moments_w = [np.zeros_like(weight) for weight in self.weights]
        first_moments_b = [np.zeros_like(bias) for bias in self.biases]
        second_moments_b = [np.zeros_like(bias) for bias in self.biases]
        beta1, beta2, epsilon, learning_rate = 0.9, 0.999, 1e-8, 1e-3
        train_losses: list[float] = []
        validation_losses: list[float] = []
        best_validation_loss = float("inf")
        patience_reference_loss = float("inf")
        best_epoch = 0
        best_weights: list[FloatArray] | None = None
        best_biases: list[FloatArray] | None = None
        epochs_without_improvement = 0
        step = 0
        stopped_early = False

        for epoch in range(1, epochs + 1):
            permutation = self._rng.permutation(train_features.shape[0])
            for start in range(0, train_features.shape[0], batch_size):
                batch_indices = permutation[start : start + batch_size]
                batch_features = train_features[batch_indices]
                batch_labels = train_labels[batch_indices]
                probabilities, activations, pre_activations, dropout_masks = self._forward(
                    batch_features,
                    training=True,
                )
                delta = (probabilities - batch_labels) / batch_features.shape[0]
                gradients_w = [np.empty_like(weight) for weight in self.weights]
                gradients_b = [np.empty_like(bias) for bias in self.biases]
                gradients_w[-1] = activations[-1].T @ delta + self.l2_strength * self.weights[-1]
                gradients_b[-1] = np.sum(delta, axis=0, keepdims=True)

                for layer_index in reversed(range(len(self.weights) - 1)):
                    delta = (
                        delta @ self.weights[layer_index + 1].T
                    ) * (pre_activations[layer_index] > 0.0) * dropout_masks[layer_index]
                    gradients_w[layer_index] = (
                        activations[layer_index].T @ delta
                        + self.l2_strength * self.weights[layer_index]
                    )
                    gradients_b[layer_index] = np.sum(delta, axis=0, keepdims=True)

                step += 1
                correction1 = 1.0 - beta1**step
                correction2 = 1.0 - beta2**step
                for index in range(len(self.weights)):
                    first_moments_w[index] = (
                        beta1 * first_moments_w[index] + (1.0 - beta1) * gradients_w[index]
                    )
                    second_moments_w[index] = (
                        beta2 * second_moments_w[index]
                        + (1.0 - beta2) * gradients_w[index] ** 2
                    )
                    first_moments_b[index] = (
                        beta1 * first_moments_b[index] + (1.0 - beta1) * gradients_b[index]
                    )
                    second_moments_b[index] = (
                        beta2 * second_moments_b[index]
                        + (1.0 - beta2) * gradients_b[index] ** 2
                    )
                    self.weights[index] -= learning_rate * (
                        first_moments_w[index] / correction1
                    ) / (np.sqrt(second_moments_w[index] / correction2) + epsilon)
                    self.biases[index] -= learning_rate * (
                        first_moments_b[index] / correction1
                    ) / (np.sqrt(second_moments_b[index] / correction2) + epsilon)

            train_losses.append(self._loss(train_features, train_labels))
            validation_loss = self._loss(validation_features, validation_labels)
            validation_losses.append(validation_loss)
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                best_epoch = epoch
                best_weights = [weight.copy() for weight in self.weights]
                best_biases = [bias.copy() for bias in self.biases]

            if validation_loss < patience_reference_loss - min_delta:
                patience_reference_loss = validation_loss
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if early_stopping and epochs_without_improvement >= patience:
                stopped_early = True
                break

        if early_stopping and best_weights is not None and best_biases is not None:
            self.weights = best_weights
            self.biases = best_biases

        return TrainingHistory(
            train_loss=train_losses,
            validation_loss=validation_losses,
            best_epoch=best_epoch,
            stopped_early=stopped_early,
        )

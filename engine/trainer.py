"""Perceptron training engine."""

from __future__ import annotations
from typing import Dict, List
import numpy as np
from core.models import PerceptronModel
from optim.perceptron_optimizer import PerceptronOptimizer


class Trainer:
    """Coordinates Perceptron training and inference.

    Purpose and responsibility:
        Execute epoch loops, sample-wise updates, and metric tracking.

    Main attributes:
        model (PerceptronModel): Binary classifier model.
        optimizer (PerceptronOptimizer): Update rule.
        history (Dict[str, List[float]]): Epoch metrics (`errors`, `accuracy`).

    Behavior/state:
        - Uses online (sample-by-sample) updates.
        - History accumulates across calls unless manually cleared.

    Usage example:
        >>> trainer = Trainer(model, optimizer)
        >>> history = trainer.fit(X, y, epochs=20)
        >>> y_hat = trainer.predict(X)
    """

    def __init__(self, model: PerceptronModel, optimizer: PerceptronOptimizer) -> None:
        """Bind model and optimizer for training.

        Purpose:
            Create a training coordinator that controls optimization lifecycle.

        Parameters:
            model (PerceptronModel): Model instance with trainable parameters.
            optimizer (PerceptronOptimizer): Perceptron update-rule implementation.

        Return value:
            None.

        Raised exceptions:
            None.

        Side effects:
            Initializes mutable history storage for epoch metrics.
        """
        self.model = model
        self.optimizer = optimizer
        self.history: Dict[str, List[float]] = {"errors": [], "accuracy": []}

    def fit(
        self,
        x: np.ndarray,
        y: np.ndarray,
        epochs: int = 20,
        shuffle: bool = True,
        seed: int = 42,
    ) -> Dict[str, List[float]]:
        """Train perceptron using online updates.

        Purpose:
            Iterate over samples and apply Perceptron update rule when misclassified.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.
            y (np.ndarray): Labels with shape ``(n_samples,)`` or ``(n_samples, 1)`` in {0, 1}.
            epochs (int): Number of epochs; must be >= 1.
            shuffle (bool): Whether to shuffle sample order each epoch.
            seed (int): RNG seed used when ``shuffle=True``.

        Return value:
            Dict[str, List[float]]: History dictionary with `errors` and `accuracy`.

        Raised exceptions:
            ValueError: If shapes are inconsistent, labels are not binary, or epochs < 1.

        Side effects:
            - Mutates model parameters.
            - Appends per-epoch metrics to ``history``.

        Notes:
            This function performs online updates (one sample at a time), not
            batch gradient descent.
        """
        if epochs < 1:
            raise ValueError("epochs must be >= 1")

        x2 = np.asarray(x, dtype=float)
        y2 = np.asarray(y).reshape(-1)

        if x2.ndim != 2:
            raise ValueError("x must be a 2D array with shape (n_samples, input_dim)")
        if x2.shape[0] != y2.shape[0]:
            raise ValueError(
                f"x and y must have the same number of samples; got {x2.shape[0]} and {y2.shape[0]}"
            )
        if not np.all(np.isin(y2, [0, 1])):
            raise ValueError("y must contain only binary labels {0, 1}")

        rng = np.random.default_rng(seed)
        params = self.model.parameters()

        for _ in range(epochs):
            indices = np.arange(x2.shape[0])
            if shuffle:
                # Shuffling can reduce cyclic ordering artifacts in online learning.
                rng.shuffle(indices)

            errors = 0
            for idx in indices:
                x_i = x2[idx]
                y_true_i = int(y2[idx])
                # Predict one sample and update immediately (online perceptron).
                y_pred_i = int(self.model.predict(x_i.reshape(1, -1))[0, 0])
                errors += self.optimizer.step(params, x_i, y_true_i, y_pred_i)

            # Evaluate full training set at current epoch end.
            y_hat = self.predict(x2).reshape(-1)
            accuracy = float(np.mean(y_hat == y2))

            self.history["errors"].append(float(errors))
            self.history["accuracy"].append(accuracy)

        return self.history

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Run binary inference with current parameters.

        Purpose:
            Produce class predictions without applying training updates.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.

        Return value:
            np.ndarray: Predicted labels with shape ``(n_samples, 1)`` in {0, 1}.

        Raised exceptions:
            ValueError: If input shape is incompatible with the model.

        Side effects:
            None.
        """
        return self.model.predict(x)

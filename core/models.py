"""Model definitions for binary classification with the Perceptron."""

from __future__ import annotations
from typing import Dict
import numpy as np


class PerceptronModel:
    """Single-neuron binary classifier with a hard-threshold activation.

    Purpose and responsibility:
        Store trainable parameters and compute binary predictions using
        the Perceptron decision rule.

    Main attributes:
        W (np.ndarray): Weight vector with shape ``(input_dim,)``.
        b (np.ndarray): Bias scalar stored as shape ``(1,)``.

    Constructor parameters:
        input_dim (int): Number of input features. Must be >= 1.
        seed (int): RNG seed for reproducible initialization.

    Behavior/state:
        - Parameters are mutable and updated in-place by the optimizer.
        - Prediction threshold is fixed at 0 on the linear score.

    Key methods:
        - ``net_input``: Linear score ``X @ W + b``.
        - ``predict``: Binary prediction in {0, 1}.
        - ``parameters``: Return parameter references.

    Usage example:
        >>> model = PerceptronModel(input_dim=2, seed=42)
        >>> x = np.array([[0.0, 1.0], [1.0, 1.0]])
        >>> y_hat = model.predict(x)
    """

    def __init__(self, input_dim: int, seed: int = 42) -> None:
        """Initialize perceptron parameters.

        Purpose:
            Create a model with small random weights and zero bias.

        Parameters:
            input_dim (int): Number of features; must be positive.
            seed (int): Random seed used by NumPy generator.

        Return value:
            None.

        Raised exceptions:
            ValueError: If ``input_dim < 1``.

        Side effects:
            Allocates mutable NumPy arrays for ``W`` and ``b``.
        """
        if input_dim < 1:
            raise ValueError("input_dim must be >= 1")

        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.1, size=(input_dim,))
        self.b = np.zeros((1,), dtype=float)

    def net_input(self, x: np.ndarray) -> np.ndarray:
        """Compute linear score before thresholding.

        Purpose:
            Return raw decision values for each sample.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.

        Return value:
            np.ndarray: Score vector with shape ``(n_samples,)``.

        Raised exceptions:
            ValueError: If matrix dimensions do not align.

        Side effects:
            None.
        """
        x2 = np.atleast_2d(x)
        return x2 @ self.W + self.b[0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict binary class labels.

        Purpose:
            Apply threshold rule ``1 if score >= 0 else 0``.

        Parameters:
            x (np.ndarray): Input matrix with shape ``(n_samples, input_dim)``.

        Return value:
            np.ndarray: Predicted labels with shape ``(n_samples, 1)``.

        Raised exceptions:
            ValueError: If input has incompatible feature dimension.

        Side effects:
            None.

        Notes:
            Output is integer-valued (0 or 1), unlike probabilistic sigmoid outputs.
        """
        scores = self.net_input(x)
        # Hard-threshold activation for classic perceptron behavior.
        preds = (scores >= 0.0).astype(int)
        return preds.reshape(-1, 1)

    def parameters(self) -> Dict[str, np.ndarray]:
        """Return trainable parameter references.

        Purpose:
            Expose mutable arrays so optimizers can update model state in place.

        Parameters:
            None.

        Return value:
            Dict[str, np.ndarray]: ``{"W": self.W, "b": self.b}``.

        Side effects:
            None directly; returned arrays are references.
        """
        return {"W": self.W, "b": self.b}

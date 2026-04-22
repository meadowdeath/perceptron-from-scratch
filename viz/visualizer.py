"""Matplotlib visualization utilities for Perceptron experiments."""

from __future__ import annotations
from typing import Sequence
import matplotlib.pyplot as plt
import numpy as np


class Visualizer:
    """Matplotlib-based visualization utilities for Perceptron experiments.

    Purpose and responsibility:
        Centralize all plotting logic so model/training code remains focused on
        algorithmic behavior and not presentation details.

    Main attributes:
        None (stateless utility class with static methods).

    Key methods:
        - ``plot_training_curves``: plots epoch misclassifications and accuracy.
        - ``plot_or_points``: plots OR dataset points by class.

    Caller must know:
        - Methods call ``plt.show()`` and can block execution in interactive backends.
        - Input arrays must be aligned by sample count.

    Usage example:
        >>> Visualizer.plot_or_points(X, y)
        >>> Visualizer.plot_training_curves(history["errors"], history["accuracy"])
    """

    @staticmethod
    def plot_training_curves(errors: Sequence[float], accuracy: Sequence[float]) -> None:
        """Plot learning curves for Perceptron training.

        Purpose:
            Provide quick diagnostics for convergence by displaying:
            1) misclassifications per epoch and 2) accuracy per epoch.

        Parameters:
            errors (Sequence[float]): Number of misclassified samples per epoch.
            accuracy (Sequence[float]): Accuracy value per epoch in [0, 1].

        Return value:
            None.

        Raised exceptions:
            ValueError: If plotting backend rejects input values/shapes.

        Side effects:
            Creates and displays a matplotlib figure.

        Notes:
            For meaningful comparison, both sequences should have the same length.
            Accuracy axis is fixed to [0, 1.05] for readability.

        Example:
            >>> Visualizer.plot_training_curves([3, 1, 0], [0.25, 0.75, 1.0])
        """
        if len(errors) != len(accuracy):
            raise ValueError(
                f"errors and accuracy must have same length; got {len(errors)} and {len(accuracy)}"
            )

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))

        # Left panel: classification errors should trend down toward zero.
        axes[0].set_title("Perceptron OR - Errors per Epoch")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Misclassifications")
        axes[0].plot(errors)
        axes[0].grid(True)

        # Right panel: accuracy should trend upward toward one.
        axes[1].set_title("Perceptron OR - Accuracy per Epoch")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy")
        axes[1].plot(accuracy)
        axes[1].set_ylim(0.0, 1.05)
        axes[1].grid(True)

        plt.tight_layout()
        plt.show()

    @staticmethod
    def plot_or_points(
        x: np.ndarray,
        y: np.ndarray,
        weights: np.ndarray | None = None,
        bias: float | np.ndarray | None = None,
    ) -> None:
        """Plot OR dataset samples colored by class label.

        Purpose:
            Visualize class separability in the 2D OR input space and optionally
            render the learned linear decision boundary.

        Parameters:
            x (np.ndarray): Input samples with shape ``(n_samples, 2)``.
            y (np.ndarray): Binary labels with shape ``(n_samples,)`` or ``(n_samples, 1)``.
            weights (np.ndarray | None): Optional perceptron weights of shape ``(2,)``.
                If provided with ``bias``, a decision boundary is drawn.
            bias (float | np.ndarray | None): Optional perceptron bias scalar.

        Return value:
            None.

        Raised exceptions:
            ValueError: If ``x`` is not 2D with exactly 2 features.
            ValueError: If sample counts between ``x`` and ``y`` do not match.
            ValueError: If ``weights`` is provided with invalid shape.

        Side effects:
            Creates and displays a matplotlib figure.

        Notes:
            This helper is intentionally tailored to 2D logic-gate visualization.
            Boundary equation: ``w1*x1 + w2*x2 + b = 0``.
        """
        if x.ndim != 2 or x.shape[1] != 2:
            raise ValueError(f"x must have shape (n_samples, 2); got {x.shape}")

        y2 = y.reshape(-1)
        if x.shape[0] != y2.shape[0]:
            raise ValueError(
                f"x and y must have same number of samples; got {x.shape[0]} and {y2.shape[0]}"
            )

        plt.figure(figsize=(5, 5))
        plt.scatter(x[y2 == 0, 0], x[y2 == 0, 1], label="Class 0", marker="o", s=90)
        plt.scatter(x[y2 == 1, 0], x[y2 == 1, 1], label="Class 1", marker="x", s=110)
        plt.xlabel("x1")
        plt.ylabel("x2")
        plt.title("OR Gate Samples")
        plt.xlim(-0.2, 1.2)
        plt.ylim(-0.2, 1.2)

        if weights is not None:
            w = np.asarray(weights, dtype=float).reshape(-1)
            if w.shape[0] != 2:
                raise ValueError(f"weights must have shape (2,); got {w.shape}")

            b = float(np.asarray(0.0 if bias is None else bias).reshape(-1)[0])
            x_min, x_max = plt.xlim()
            y_min, y_max = plt.ylim()

            # Decision boundary: w1*x1 + w2*x2 + b = 0.
            if np.isclose(w[1], 0.0):
                # Vertical boundary when w2 is near zero: x1 = -b / w1.
                if np.isclose(w[0], 0.0):
                    raise ValueError("invalid boundary: both weights are near zero")
                x_vertical = -b / w[0]
                plt.axvline(x_vertical, linestyle="--", linewidth=2, label="Decision Boundary")
            else:
                x_line = np.array([x_min, x_max], dtype=float)
                y_line = -(w[0] * x_line + b) / w[1]
                plt.plot(x_line, y_line, linestyle="--", linewidth=2, label="Decision Boundary")

        plt.grid(True)
        plt.legend()
        plt.show()

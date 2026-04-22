"""Perceptron learning rule for online updates."""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict
import numpy as np


@dataclass
class PerceptronConfig:
    """Configuration for the Perceptron optimizer.

    Purpose and responsibility:
        Store training hyperparameters used by the update rule.

    Constructor parameters:
        lr (float): Learning rate. Must be > 0.

    Behavior/state:
        Pure configuration container; no runtime mutable optimizer state.

    Usage example:
        >>> cfg = PerceptronConfig(lr=0.1)
    """

    lr: float = 0.1


class PerceptronOptimizer:
    """Implements the classic Perceptron weight update.

    Purpose and responsibility:
        Apply sample-wise updates when prediction error exists.

    Main attributes:
        cfg (PerceptronConfig): Hyperparameters.

    Key methods:
        - ``step``: In-place parameter update for one sample.

    Usage example:
        >>> optimizer = PerceptronOptimizer(PerceptronConfig(lr=0.1))
        >>> optimizer.step(params, x_i, y_true_i, y_pred_i)
    """

    def __init__(self, config: PerceptronConfig) -> None:
        """Initialize optimizer configuration.

        Purpose:
            Validate hyperparameters once and store configuration for future updates.

        Parameters:
            config (PerceptronConfig): Perceptron learning configuration.

        Return value:
            None.

        Raised exceptions:
            ValueError: If ``lr <= 0``.

        Side effects:
            Stores a reference to the provided config object.
        """
        if config.lr <= 0:
            raise ValueError("lr must be > 0")
        self.cfg = config

    def step(
        self,
        params: Dict[str, np.ndarray],
        x_i: np.ndarray,
        y_true_i: int,
        y_pred_i: int,
    ) -> int:
        """Apply one online Perceptron update.

        Purpose:
            Update ``W`` and ``b`` for a single sample according to:
            ``W <- W + lr * (y_true - y_pred) * x``
            ``b <- b + lr * (y_true - y_pred)``

        Parameters:
            params (Dict[str, np.ndarray]): Mutable parameters containing ``W`` and ``b``.
            x_i (np.ndarray): One input sample with shape ``(input_dim,)``.
            y_true_i (int): Ground truth label in {0, 1}.
            y_pred_i (int): Predicted label in {0, 1}.

        Return value:
            int: Absolute classification error for this sample (0 or 1).

        Raised exceptions:
            KeyError: If ``W`` or ``b`` keys are missing.
            ValueError: If sample dimension does not match weight dimension.

        Side effects:
            Mutates ``params['W']`` and ``params['b']`` in place.
        """
        if "W" not in params or "b" not in params:
            raise KeyError("params must contain 'W' and 'b'")

        W = params["W"]
        b = params["b"]

        if x_i.shape[0] != W.shape[0]:
            raise ValueError(
                f"x_i shape mismatch: expected {W.shape[0]} features, got {x_i.shape[0]}"
            )

        error = int(y_true_i - y_pred_i)
        # Perceptron learning rule (online update).
        W += self.cfg.lr * error * x_i
        b += self.cfg.lr * error
        return abs(error)

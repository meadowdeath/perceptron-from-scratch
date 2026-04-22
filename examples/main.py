"""Executable OR-gate example using a NumPy Perceptron."""

from __future__ import annotations

import numpy as np

from core.models import PerceptronModel
from engine.trainer import Trainer
from optim.perceptron_optimizer import PerceptronConfig, PerceptronOptimizer
from viz.visualizer import Visualizer


def main() -> None:
    """Train and evaluate a perceptron on the OR truth table.

    Purpose:
        Show complete workflow: data -> training -> prediction -> plotting.

    Parameters:
        None.

    Return value:
        None.

    Raised exceptions:
        Propagates exceptions from model/trainer/visualizer if shapes or labels are invalid.

    Side effects:
        Prints predictions and opens matplotlib windows.

    Notes:
        Uses a linearly separable dataset, so perceptron should converge to perfect
        classification with suitable learning rate and epoch count.

    Example:
        python -m perceptron.examples.main
    """
    x = np.array([
        [0.0, 0.0],
        [0.0, 1.0],
        [1.0, 0.0],
        [1.0, 1.0],
    ])
    y = np.array([[0], [1], [1], [1]], dtype=int)

    model = PerceptronModel(input_dim=2, seed=42)
    optimizer = PerceptronOptimizer(PerceptronConfig(lr=0.1))
    trainer = Trainer(model, optimizer)

    history = trainer.fit(x, y, epochs=20, shuffle=True, seed=42)
    preds = trainer.predict(x)

    print("Predictions for OR gate:")
    for inputs, pred in zip(x, preds.reshape(-1)):
        print(f"Input {inputs.astype(int)} -> Predicted: {int(pred)}")

    print("Final parameters:", model.parameters())
    Visualizer.plot_or_points(x, y, model.W, model.b)
    Visualizer.plot_training_curves(history["errors"], history["accuracy"])


if __name__ == "__main__":
    main()

# Perceptron Package

Minimal educational NumPy implementation of a single-layer Perceptron designed to expose the learning dynamics of a linear classifier on the OR logic gate.

## Quick Start

```bash
python -m pip install -r requirements.txt
python -m examples.main
```

## Description

This project demonstrates the complete workflow for a binary Perceptron:

- model initialization
- online training with the classic Perceptron update rule
- evaluation on a linearly separable dataset
- visualization of the learned decision boundary and training curves

The code is intentionally small and modular so the model, optimizer, trainer, and plotting logic remain easy to inspect.

## Motivation

This repository exists for education, not abstraction or production-scale tooling. NumPy is used deliberately so the learning dynamics remain visible, and the implementation avoids high-level machine learning frameworks in order to keep the Perceptron mechanics transparent.

The OR gate is a minimal example of a linearly separable classification problem. It is useful for studying:

- how a Perceptron converts a linear score into a binary class
- how online updates change weights after each misclassified sample
- how training converges on a simple separable dataset

## Perceptron Overview

For an input vector `x`, the Perceptron computes a linear score and applies a threshold:

```text
z = w^T x + b
y_hat = 1 if z >= 0 else 0
```

During training, the parameters are updated sample by sample using the classic online rule:

```text
w <- w + lr * (y - y_hat) * x
b <- b + lr * (y - y_hat)
```

This implementation targets binary labels in `{0, 1}` only.

## Project Structure

```text
.
|-- docs/
|   `-- math_breakdown.md         # Full math note for the OR example
|-- core/
|   |-- __init__.py
|   `-- models.py                 # PerceptronModel
|-- engine/
|   |-- __init__.py
|   `-- trainer.py                # Training loop and inference wrapper
|-- examples/
|   `-- main.py                   # OR-gate demo
|-- optim/
|   |-- __init__.py
|   `-- perceptron_optimizer.py   # Learning rule and config
|-- viz/
|   |-- __init__.py
|   `-- visualizer.py             # Dataset and metric plots
|-- requirements.txt
|-- .gitignore
|-- .gitattributes
`-- LICENSE
```

## Installation

Install dependencies from the project root:

```bash
python -m pip install -r requirements.txt
```

If you use Conda, activate your environment first and then run the same command:

```bash
conda activate ia_env
python -m pip install -r requirements.txt
```

## Usage

Run the example from the project root:

```bash
python -m examples.main
```

If you prefer an explicit interpreter, use the Python executable from your active environment:

```bash
<path-to-python> -m examples.main
```

The `examples/` module contains runnable demos and is intended to be executed with `-m`.

The example in [`examples/main.py`](examples/main.py) builds the OR truth table:

```python
X = [
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1],
]
Y = [0, 1, 1, 1]
```

It then:

- initializes a `PerceptronModel`
- trains it with `Trainer.fit(...)`
- prints predictions for all four inputs
- opens plots for the OR points and the training curves

The learned boundary is linear, and the OR samples should appear linearly separable in the plot. The visualizations are useful for checking that training converges and that the classifier separates the negative and positive samples as expected.

## Example Output / Behavior

After training, the model should classify all OR samples correctly:

```text
Predictions for OR gate:
Input [0 0] -> Predicted: 0
Input [0 1] -> Predicted: 1
Input [1 0] -> Predicted: 1
Input [1 1] -> Predicted: 1
```

Expected training behavior:

- epoch misclassifications should decrease toward `0`
- accuracy should increase toward `1.0`
- the learned boundary should separate `(0, 0)` from the three positive samples

The script also displays two Matplotlib figures:

- the OR dataset with the learned decision boundary
- epoch-wise misclassifications and accuracy

## Mathematical Details

The OR gate is linearly separable, so the Perceptron should converge to zero training error with suitable hyperparameters. For the full derivation and additional discussion, see [docs/math_breakdown.md](docs/math_breakdown.md).

## Future Work

- add more logic-gate examples such as AND, NAND, and XOR
- add automated tests for model, optimizer, and trainer behavior
- add packaging metadata so the project can be installed with `pip install -e .`
- expose a small CLI for running examples without editing Python files

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE) for details.

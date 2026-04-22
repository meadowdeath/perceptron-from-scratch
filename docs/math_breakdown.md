# OR Gate with Perceptron - Mathematical Breakdown

## 1) Data and target

Inputs and labels (OR truth table):

- `(0,0) -> 0`
- `(0,1) -> 1`
- `(1,0) -> 1`
- `(1,1) -> 1`

Matrix form:
- `X in R^(4 x 2)`
- `y in {0,1}^4`

## 2) Perceptron model

For one sample `x`:

1. Linear score:
   - `z = w^T x + b`
2. Hard-threshold activation:
   - `y_hat = 1 if z >= 0 else 0`

This is a linear classifier with a step decision boundary.

## 3) Learning rule (online)

For each sample, compute error:
- `e = y - y_hat`

Then update:
- `w <- w + lr * e * x`
- `b <- b + lr * e`

Interpretation:
- If sample is correctly classified, `e=0` and no update occurs.
- If predicted too low for positive class, weights shift toward sample.
- If predicted too high for negative class, weights shift away.

## 4) Epoch metrics

After each epoch:
- `errors = number of misclassified samples`
- `accuracy = correctly_classified / total_samples`

Expected behavior for OR:
- Errors should drop to 0.
- Accuracy should reach 1.0.

## 5) Why OR is learnable by Perceptron

OR is linearly separable. A line can separate the negative point `(0,0)` from the three positive points.
Therefore a single-layer Perceptron can solve it.

## 6) Common mistakes

- Using labels outside `{0,1}`.
- Passing wrong input shape (must be `(n_samples, n_features)`).
- Expecting probability outputs (Perceptron outputs hard classes).
- Forgetting that sample order can affect learning speed.

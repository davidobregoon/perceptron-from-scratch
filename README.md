# Perceptron From Scratch

![Python](https://img.shields.io/badge/Python-3.14-blue)
![License](https://img.shields.io/badge/License-MIT-green)
![Tests](https://img.shields.io/badge/Tests-24-brightgreen)
![CI](https://github.com/davidobregoon/perceptron-from-scratch/actions/workflows/ci.yml/badge.svg)

A mathematical implementation of the classical perceptron
learning algorithm from scratch using Python.

This project explores the fundamental principles of artificial
neural networks, binary classification, supervised learning,
parameter updates, and model convergence.

No machine learning frameworks are used to implement
the core learning algorithm.

## Mathematical Foundations

The perceptron computes a weighted sum:

$$
z = w_1x_1 + w_2x_2 + b
$$

The step activation function is defined as:

$$
f(z)=
\begin{cases}
1 & z \geq 0 \\
0 & z < 0
\end{cases}
$$

The prediction error is:

$$
e = y - \hat{y}
$$

The learning rule updates the parameters:

$$
w_i \leftarrow w_i + \eta e x_i
$$

$$
b \leftarrow b + \eta e
$$

Where:

- x: input features
- w: trainable weights
- b: bias
- y: expected output
- eta: learning rate
- e: prediction error

## Features

- Perceptron implemented from first principles.
- Supervised binary classification.
- Automatic parameter updates.
- Convergence detection.
- Training and test accuracy evaluation.
- Interactive command-line inference.
- CSV dataset loading and validation.
- Decision boundary visualization.
- Training error visualization.
- Automated unit testing.
- Continuous integration with GitHub Actions.

## Experimental Results

The model was evaluated using a small synthetic dataset
representing cats and dogs through weight and height.

| Metric | Result |
|---|---:|
| Training samples | 6 |
| Test samples | 6 |
| Learning rate | 0.01 |
| Maximum epochs | 20 |
| Convergence epoch | 8 |
| Training accuracy | 100.00% |
| Test accuracy | 83.33% |
| Final weight 1 | 0.57 |
| Final weight 2 | -0.21 |
| Final bias | -0.07 |
| Automated tests | 24 |

## Decision Boundary

![Decision Boundary](docs/decision_boundary.png)

The learned linear boundary separates the training samples
into two classes.

## Training History

![Training History](docs/training_history.png)

The number of classification errors reaches zero
after eight training epochs.

## Project Structure

```text
perceptron-from-scratch/
├── .github/
│   └── workflows/
│       └── ci.yml
├── data/
│   ├── train.csv
│   └── test.csv
├── docs/
│   ├── decision_boundary.png
│   └── training_history.png
├── src/
│   ├── __init__.py
│   ├── perceptron.py
│   ├── data_loader.py
│   └── visualization.py
├── tests/
│   ├── test_perceptron.py
│   └── test_data_loader.py
├── main.py
├── requirements.txt
├── README.md
└── LICENSE
```

## Installation

Clone the repository:

```bash
git clone https://github.com/davidobregoon/perceptron-from-scratch.git
cd perceptron-from-scratch
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Activate on Linux or macOS:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Usage

```bash
python main.py
```

## Testing

```bash
python -m pytest -v
```

The test suite covers mathematical operations,
activation functions, parameter updates, convergence,
reproducibility, dataset loading, and data validation.

## Limitations

- The perceptron learns only linear decision boundaries.
- Non-linearly separable problems cannot be solved
  by a single classical perceptron.
- The dataset is synthetic and intentionally small.
- The reported accuracy is not evidence of real-world
  animal classification performance.
- The model does not produce calibrated probabilities.

## Future Research Directions

- Non-linearly separable datasets.
- XOR classification experiments.
- Feature normalization.
- Learning rate sensitivity analysis.
- Multilayer perceptrons.
- Gradient descent and backpropagation.

## References

- Rosenblatt, F. (1958). The Perceptron:
  A Probabilistic Model for Information Storage
  and Organization in the Brain.
  Psychological Review, 65(6), 386-408.

- Russell, S., & Norvig, P.
  Artificial Intelligence: A Modern Approach.

## Author

David Obregon

GitHub: https://github.com/davidobregoon

## License

This project is distributed under the MIT License.

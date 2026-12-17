
import pytest

from src.perceptron import (
    weighted_sum,
    activation,
    predict,
    calculate_error,
    update_parameters,
    evaluate
)


def test_weighted_sum():
    result = weighted_sum(18, 45, 0.57, -0.21, -0.07)
    assert result == pytest.approx(0.74)


def test_activation_positive():
    assert activation(0.74) == 1


def test_activation_negative():
    assert activation(-2.62) == 0


def test_activation_zero():
    assert activation(0) == 1


def test_predict_cat():
    assert predict(4, 23, 0.57, -0.21, -0.07) == 0


def test_predict_dog():
    assert predict(20, 50, 0.57, -0.21, -0.07) == 1


def test_calculate_error():
    assert calculate_error(0, 1) == -1
    assert calculate_error(1, 0) == 1
    assert calculate_error(1, 1) == 0


def test_update_parameters():
    result = update_parameters(
        4, 23, 0.0, 0.0, 0.0, -1, 0.01
    )

    assert result == pytest.approx(
        (-0.04, -0.23, -0.01)
    )


def test_no_update_when_correct():
    result = update_parameters(
        4, 23, 0.57, -0.21, -0.07, 0, 0.01
    )

    assert result == pytest.approx(
        (0.57, -0.21, -0.07)
    )


def test_evaluate():
    dataset = [
        [4, 23, 0],
        [20, 50, 1]
    ]

    accuracy = evaluate(
        dataset, 0.57, -0.21, -0.07
    )

    assert accuracy == 1.0


def test_empty_dataset():
    with pytest.raises(ValueError):
        evaluate([], 0.57, -0.21, -0.07)


from src.perceptron import train


def test_training_convergence():
    dataset = [
        [4, 23, 0],
        [5, 25, 0],
        [3, 20, 0],
        [20, 50, 1],
        [25, 60, 1],
        [15, 40, 1]
    ]

    w1, w2, bias, history = train(
        dataset, learning_rate=0.01, epochs=20
    )

    assert history[-1] == 0
    assert len(history) == 8
    assert evaluate(dataset, w1, w2, bias) == 1.0


def test_training_reproducibility():
    dataset = [
        [4, 23, 0],
        [20, 50, 1]
    ]

    result_1 = train(dataset)
    result_2 = train(dataset)

    assert result_1 == result_2


def test_training_empty_dataset():
    with pytest.raises(ValueError):
        train([])
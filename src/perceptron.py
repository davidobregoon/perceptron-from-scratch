
def weighted_sum(x1, x2, w1, w2, bias):
    z = (x1 * w1) + (x2 * w2) + bias
    return z


def activation(z):
    if z >= 0:
        return 1
    else:
        return 0


def predict(x1, x2, w1, w2, bias):
    z = weighted_sum(x1, x2, w1, w2, bias)
    prediction = activation(z)
    return prediction


def calculate_error(y, prediction):
    error = y - prediction
    return error


def update_parameters(x1, x2, w1, w2, bias, error, learning_rate):
    w1 = w1 + (learning_rate * x1 * error)
    w2 = w2 + (learning_rate * x2 * error)
    bias = bias + (learning_rate * error)

    return w1, w2, bias


def evaluate(dataset, w1, w2, bias):
    correct = 0
    total = len(dataset)

    if total == 0:
        raise ValueError("Dataset cannot be empty")

    for x1, x2, y in dataset:
        prediction = predict(x1, x2, w1, w2, bias)

        if prediction == y:
            correct += 1

    accuracy = correct / total
    return accuracy


def train(dataset, learning_rate=0.01, epochs=100):
    if not dataset:
        raise ValueError("Dataset cannot be empty")

    w1 = 0.0
    w2 = 0.0
    bias = 0.0

    error_history = []

    for epoch in range(epochs):
        errors = 0

        for x1, x2, y in dataset:
            prediction = predict(x1, x2, w1, w2, bias)
            error = calculate_error(y, prediction)

            w1, w2, bias = update_parameters(
                x1, x2, w1, w2, bias,
                error, learning_rate
            )

            if error != 0:
                errors += 1

        error_history.append(errors)

        if errors == 0:
            break

    return w1, w2, bias, error_history
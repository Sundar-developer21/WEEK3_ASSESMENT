
import numpy as np


def mse(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return np.mean((y_true - y_pred) ** 2)


def cross_entropy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    epsilon = 1e-12
    y_pred = np.clip(y_pred, epsilon, 1 - epsilon)

    return -np.mean(
        y_true * np.log(y_pred)
        + (1 - y_true) * np.log(1 - y_pred)
    )


if __name__ == "__main__":
    actual = np.array([1, 0, 1, 0])
    predicted = np.array([0.9, 0.1, 0.8, 0.2])

    print("MSE:", mse(actual, predicted))
    print("Binary Cross Entropy:",
          cross_entropy(actual, predicted))

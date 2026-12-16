
import numpy as np


def relu(x):
    return np.maximum(0, x)


def sigmoid(x):
    x = np.clip(x, -500, 500)
    return 1 / (1 + np.exp(-x))


def softmax(x):
    x = np.asarray(x, dtype=float)
    exp_values = np.exp(x - np.max(x))
    return exp_values / np.sum(exp_values)


if __name__ == "__main__":
    print("ReLU:", relu(np.array([-2, 0, 3])))
    print("Sigmoid:", sigmoid(np.array([-2, 0, 2])))

    result = softmax([2.0, 1.0, 0.1])
    print("Softmax:", np.round(result, 3))


import numpy as np
import matplotlib.pyplot as plt

from activations import relu, sigmoid
from loss_functions import cross_entropy


# XOR Dataset
X = np.array([
    [0, 0],
    [0, 1],
    [1, 0],
    [1, 1]
], dtype=float)

y = np.array([
    [0],
    [1],
    [1],
    [0]
], dtype=float)


class XORNetwork:

    def __init__(self, learning_rate=0.5, seed=42):

        self.lr = learning_rate

        rng = np.random.default_rng(seed)

        # 2 input -> 4 hidden neurons
        self.W1 = rng.normal(0, 1, (2, 4))
        self.b1 = np.zeros((1, 4))

        # 4 hidden -> 1 output neuron
        self.W2 = rng.normal(0, 1, (4, 1))
        self.b2 = np.zeros((1, 1))

    def forward(self, X):

        self.z1 = np.dot(X, self.W1) + self.b1
        self.a1 = relu(self.z1)

        self.z2 = np.dot(self.a1, self.W2) + self.b2
        self.a2 = sigmoid(self.z2)

        return self.a2

    def backward(self, X, y):

        m = X.shape[0]

        # Output layer gradient
        dz2 = (self.a2 - y) / m

        dW2 = np.dot(self.a1.T, dz2)
        db2 = np.sum(dz2, axis=0, keepdims=True)

        # Hidden layer gradient
        dz1 = np.dot(dz2, self.W2.T)
        dz1 *= (self.z1 > 0)

        dW1 = np.dot(X.T, dz1)
        db1 = np.sum(dz1, axis=0, keepdims=True)

        # Gradient descent
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2

        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train(self, X, y, epochs=5000):

        history = []

        for epoch in range(epochs):

            predictions = self.forward(X)

            loss = cross_entropy(y, predictions)

            history.append(loss)

            self.backward(X, y)

            if (epoch + 1) % 1000 == 0:
                print(
                    f"Epoch {epoch + 1}/{epochs} "
                    f"Loss: {loss:.6f}"
                )

        return history

    def predict(self, X):
        return self.forward(X)


if __name__ == "__main__":

    network = XORNetwork(learning_rate=0.5)

    history = network.train(X, y, epochs=5000)

    predictions = network.predict(X)

    print("\nFinal XOR Predictions:")
    print(np.round(predictions.flatten(), 3))

    print("\nBinary Predictions:")
    print((predictions >= 0.5).astype(int).flatten())

    print("\nActual Values:")
    print(y.flatten().astype(int))

    # Loss Curve
    plt.figure(figsize=(9, 5))
    plt.plot(history)

    plt.title("XOR Neural Network Training Loss")
    plt.xlabel("Epochs")
    plt.ylabel("Binary Cross Entropy Loss")

    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        "../reports/task1_xor_loss.png",
        dpi=300
    )

    plt.show()

    print("\nLoss graph saved successfully.")

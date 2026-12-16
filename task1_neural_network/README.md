# Task 1 – Neural Network Fundamentals

## 1. Objective

Implement a simple Artificial Neural Network from scratch using NumPy and understand the fundamentals of neural networks, activation functions, loss functions, forward propagation, backpropagation, gradient descent, and learning rate selection.

## 2. Dataset – XOR

This project uses the XOR (Exclusive OR) dataset.

**Input:**

| Input 1 | Input 2 | Target |
|---:|---:|---:|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

The objective is to train a neural network to learn the XOR relationship.

## 3. Neural Network Architecture

A 2-4-1 neural network was implemented using NumPy.

- Input layer: 2 neurons
- Hidden layer: 4 neurons
- Output layer: 1 neuron
- Hidden activation: ReLU
- Output activation: Sigmoid
- Optimization: Gradient Descent
- Loss function: Binary Cross Entropy
- Epochs: 5000
- Learning rate: 0.5
- Random seed: 42

### Network Architecture

`2 Input Neurons → 4 Hidden Neurons → 1 Output Neuron`

## 4. Activation Functions

Three activation functions were implemented.

### ReLU

ReLU returns zero for negative values and returns the input for positive values.

### Sigmoid

Sigmoid converts values into a range between 0 and 1. It is used in the output layer for binary classification.

### Softmax

Softmax converts a set of values into probabilities whose sum is 1.

**Softmax test input:** `[2.0, 1.0, 0.1]`

**Expected output:** `[0.659, 0.242, 0.099]`

## 5. Loss Functions

Two loss functions were implemented using NumPy.

- **Mean Squared Error (MSE):** Measures the average squared difference between actual and predicted values.
- **Binary Cross Entropy (BCE):** Measures the difference between actual binary labels and predicted probabilities.

## 6. Forward Propagation and Backpropagation

Forward propagation calculates predictions through the hidden and output layers.

Backpropagation calculates gradients using the chain rule and updates weights and biases using gradient descent.

The network was trained for 5000 epochs using the XOR dataset.

## 7. PyTorch Autograd Verification

Manual gradient calculations were compared with PyTorch Autograd.

Given:

- w = 1
- x = 2
- b = 0
- t = 10
- Loss = `(w × x + b - t)²`

**Expected gradient results:**

| Parameter | Manual Gradient | PyTorch Gradient |
|---|---:|---:|
| w | -32 | -32 |
| b | -16 | -16 |

**Result:** Gradient verification passed.

## 8. Learning Rate Experiment

Six learning rates were tested for 5000 epochs using the same XOR dataset and random seed.

### Experimental Results

| Learning Rate | Final Loss | Status |
|---:|---:|---|
| 0.01 | 0.119203 | Slow Learning |
| 0.5 | 0.000575 | Converged |
| 5.0 | 0.693147 | Did Not Converge |
| 10.0 | 1.044428 | Did Not Converge |
| 20.0 | 2.471274 | Unstable |
| 50.0 | 5.840543 | Unstable |

### Observations

- **0.01:** Training was slow, and the final loss remained at 0.119203.
- **0.5:** Achieved the best result with a final loss of 0.000575.
- **5.0:** Did not converge; the final loss remained around 0.693147.
- **10.0:** Did not converge; the final loss increased to 1.044428.
- **20.0:** Training was unstable, with the final loss increasing to 2.471274.
- **50.0:** Training was highly unstable, with the final loss increasing to 5.840543.

**Conclusion:** A very small learning rate can slow down training, while excessively large learning rates can cause unstable weight updates. In this experiment, 0.5 achieved the best convergence.

Note: The experiment showed unstable training for learning rates 20 and 50. The loss did not become NaN or Infinity, so these results are described as unstable rather than numerical divergence.

## 9. Regularization Techniques

### Dropout

Dropout randomly disables selected neurons during training. It helps reduce overfitting and improve generalization.

### Batch Normalization

Batch Normalization normalizes layer inputs during training. It helps stabilize and often speeds up neural network training.

### Early Stopping

Early stopping monitors validation performance and stops training when validation loss stops improving. It helps prevent overfitting.

## 10. Project Structure

```text
task1_neural_network/
│
├── activations.py
├── loss_functions.py
├── xor_network.py
├── autograd_check.py
├── learning_rate_experiment.py
└── README.md
```

The generated graphs are saved in the main project's `reports/` folder.

## 11. How to Run

Open the terminal inside the `task1_neural_network` directory.

### Step 1 – Install required packages

```bash
pip install numpy matplotlib torch
```

### Step 2 – Test activation functions

```bash
python activations.py
```

### Step 3 – Test loss functions

```bash
python loss_functions.py
```

### Step 4 – Run the XOR neural network

```bash
python xor_network.py
```

### Step 5 – Verify gradients using PyTorch

```bash
python autograd_check.py
```

### Step 6 – Run learning rate experiments

```bash
python learning_rate_experiment.py
```

## 12. Generated Output Files

The following graphs are generated in the main `reports/` folder:

- `task1_xor_loss.png` – XOR neural network training loss.
- `task1_learning_rate_comparison.png` – Learning rate comparison graph.

## 13. Conclusion

This task demonstrates how a neural network can be implemented from scratch using NumPy.

It covers activation functions, loss functions, forward propagation, backpropagation, gradient descent, and PyTorch Autograd verification.

The learning rate experiment demonstrates that choosing an appropriate learning rate is important for stable and effective model training.
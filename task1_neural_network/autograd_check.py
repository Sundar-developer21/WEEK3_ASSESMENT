
import torch


# Given values
w = 1.0
x = 2.0
b = 0.0
t = 10.0

# Manual gradient calculation
error = (w * x + b - t)

dw = 2 * error * x
db = 2 * error

print("Manual Gradient Calculation")
print("w gradient:", dw)
print("b gradient:", db)


# PyTorch Autograd
w_tensor = torch.tensor(
    1.0, requires_grad=True
)

b_tensor = torch.tensor(
    0.0, requires_grad=True
)

x_tensor = torch.tensor(2.0)
t_tensor = torch.tensor(10.0)

loss = (
    w_tensor * x_tensor
    + b_tensor
    - t_tensor
) ** 2

loss.backward()

print("\nPyTorch Autograd Results")
print("Loss:", loss.item())
print("w.grad:", w_tensor.grad.item())
print("b.grad:", b_tensor.grad.item())


# Verify
assert dw == -32
assert db == -16

assert w_tensor.grad.item() == -32
assert b_tensor.grad.item() == -16

print("\nGradient Verification: PASSED")
print("w.grad:", w_tensor.grad.item())
print("b.grad:", b_tensor.grad.item())

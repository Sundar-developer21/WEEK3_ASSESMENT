
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from xor_network import XORNetwork, X, y


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

LEARNING_RATES = [0.01, 0.5, 5.0, 10.0, 20.0, 50.0]

EPOCHS = 5000
CONVERGENCE_THRESHOLD = 0.1
INSTABILITY_FACTOR = 2.0


# --------------------------------------------------
# REPORT DIRECTORY
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
REPORT_DIR = BASE_DIR.parent / "reports"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

GRAPH_PATH = REPORT_DIR / "task1_learning_rate_comparison.png"


# --------------------------------------------------
# EXPERIMENT
# --------------------------------------------------

results = []

plt.figure(figsize=(12, 7))

for lr in LEARNING_RATES:

    print("\n" + "=" * 55)
    print(f"Learning Rate: {lr}")
    print("=" * 55)

    # Create a fresh model for each learning rate
    model = XORNetwork(learning_rate=lr, seed=42)

    # Train model
    history = model.train(X, y, epochs=EPOCHS)

    history = np.asarray(history, dtype=float)

    # Check numerical stability
    finite = np.all(np.isfinite(history))

    initial_loss = float(history[0])
    final_loss = float(history[-1])

    if finite:
        maximum_loss = float(np.max(history))
        minimum_loss = float(np.min(history))
    else:
        maximum_loss = float("inf")
        minimum_loss = float("nan")

    # --------------------------------------------------
    # STATUS CLASSIFICATION
    # --------------------------------------------------

    if not finite:

        status = "DIVERGED - NON-FINITE LOSS"

    elif (
        maximum_loss > initial_loss * INSTABILITY_FACTOR
        or final_loss > initial_loss * INSTABILITY_FACTOR
    ):

        status = "UNSTABLE - LOSS INCREASED"

    elif final_loss <= CONVERGENCE_THRESHOLD:

        status = "CONVERGED"

    elif final_loss < initial_loss * 0.5:

        status = "SLOW LEARNING"

    else:

        status = "DID NOT CONVERGE"

    # --------------------------------------------------
    # PRINT RESULTS
    # --------------------------------------------------

    print(f"Initial Loss : {initial_loss:.6f}")
    print(f"Final Loss   : {final_loss:.6f}")
    print(f"Maximum Loss : {maximum_loss:.6f}")
    print(f"Minimum Loss : {minimum_loss:.6f}")
    print(f"Status       : {status}")

    results.append({
        "learning_rate": lr,
        "initial_loss": initial_loss,
        "final_loss": final_loss,
        "maximum_loss": maximum_loss,
        "status": status
    })

    # Plot only finite loss values
    if finite:
        plt.plot(
            np.arange(len(history)),
            history,
            label=f"LR = {lr} ({status})"
        )


# --------------------------------------------------
# GRAPH
# --------------------------------------------------

plt.title("Learning Rate Comparison - XOR Neural Network")

plt.xlabel("Epochs")
plt.ylabel("Binary Cross Entropy Loss")

plt.legend(fontsize=8)
plt.grid(True, alpha=0.3)

plt.tight_layout()

plt.savefig(
    GRAPH_PATH,
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# --------------------------------------------------
# FINAL SUMMARY
# --------------------------------------------------

print("\n" + "=" * 65)
print("LEARNING RATE EXPERIMENT SUMMARY")
print("=" * 65)

print(
    f"{'Learning Rate':<18}"
    f"{'Final Loss':<18}"
    f"{'Status'}"
)

print("-" * 65)

for result in results:

    print(
        f"{result['learning_rate']:<18}"
        f"{result['final_loss']:<18.6f}"
        f"{result['status']}"
    )

print("-" * 65)

print("\nGraph saved successfully:")
print(GRAPH_PATH)

print("\nLEARNING RATE EXPERIMENT COMPLETED")

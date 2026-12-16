
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

from dataset import CsvDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

SEED = 42
EPOCHS = 40
PATIENCE = 7
BATCH_SIZE = 32
LEARNING_RATE = 0.001

np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATA_DIR = BASE_DIR / "data"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("TASK 2 - PYTORCH DEEP LEARNING PIPELINE")
print("=" * 60)

print("Device:", DEVICE)


# ============================================================
# 2. LOAD BREAST CANCER DATASET
# ============================================================

data = load_breast_cancer()

X = data.data
y = data.target

print("\nDataset Information")
print("Total samples:", len(X))
print("Number of features:", X.shape[1])
print("Classes:", np.unique(y))


# ============================================================
# 3. TRAIN VALIDATION SPLIT
# ============================================================

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nData Split")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# ============================================================
# 4. FEATURE SCALING
# ============================================================

scaler = StandardScaler()

# Fit scaler only on training data to prevent data leakage
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)

joblib.dump(
    scaler,
    MODEL_DIR / "task2_scaler.pkl"
)

print("\nFeature scaling completed.")


# ============================================================
# 5. SAVE DATA AS CSV
# ============================================================

train_df = pd.DataFrame(X_train)
train_df["target"] = y_train

val_df = pd.DataFrame(X_val)
val_df["target"] = y_val

train_csv = DATA_DIR / "train.csv"
val_csv = DATA_DIR / "validation.csv"

train_df.to_csv(train_csv, index=False)
val_df.to_csv(val_csv, index=False)

print("Training and validation CSV files saved.")


# ============================================================
# 6. CUSTOM DATASET AND DATALOADERS
# ============================================================

train_dataset = CsvDataset(train_csv)
val_dataset = CsvDataset(val_csv)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

print("\nDataLoader Information")
print("Training samples:", len(train_dataset))
print("Validation samples:", len(val_dataset))
print("Training batches:", len(train_loader))
print("Validation batches:", len(val_loader))


# ============================================================
# 7. MLP MODEL
# ============================================================

class MLP(nn.Module):

    def __init__(self, input_features):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_features, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Linear(32, 2)
        )

    def forward(self, x):
        return self.network(x)


model = MLP(X_train.shape[1]).to(DEVICE)

parameter_count = sum(
    parameter.numel()
    for parameter in model.parameters()
    if parameter.requires_grad
)

print("\nModel Architecture")
print(model)
print("Trainable Parameters:", parameter_count)


# ============================================================
# 8. LOSS AND OPTIMIZER
# ============================================================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)


# ============================================================
# 9. VALIDATION FUNCTION
# ============================================================

def evaluate(model, loader):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for features, labels in loader:

            features = features.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(features)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)

    average_loss = total_loss / total
    accuracy = correct / total

    return average_loss, accuracy


# ============================================================
# 10. TRAINING WITH EARLY STOPPING
# ============================================================

best_val_loss = float("inf")
best_val_accuracy = 0.0
best_epoch = 0
patience_counter = 0

train_losses = []
val_losses = []
val_accuracies = []

best_model_path = MODEL_DIR / "task2_best_model.pth"

start_time = time.time()

print("\nStarting Model Training...")

for epoch in range(EPOCHS):

    model.train()

    running_loss = 0.0
    total_samples = 0

    for features, labels in train_loader:

        features = features.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(features)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        total_samples += labels.size(0)

    train_loss = running_loss / total_samples

    val_loss, val_accuracy = evaluate(
        model,
        val_loader
    )

    train_losses.append(train_loss)
    val_losses.append(val_loss)
    val_accuracies.append(val_accuracy)

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Val Loss: {val_loss:.4f} "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    # Early stopping monitors validation loss
    if val_loss < best_val_loss:

        best_val_loss = val_loss
        best_val_accuracy = val_accuracy
        best_epoch = epoch + 1
        patience_counter = 0

        torch.save(
            model.state_dict(),
            best_model_path
        )

    else:

        patience_counter += 1

    if patience_counter >= PATIENCE:

        print("\nEarly stopping triggered.")
        break


training_time = time.time() - start_time

print("\nTraining Completed")
print("Best Epoch:", best_epoch)
print("Best Validation Loss:", round(best_val_loss, 6))
print("Best Validation Accuracy:", round(best_val_accuracy, 6))
print("Training Time:", round(training_time, 2), "seconds")


# ============================================================
# 11. RELOAD BEST MODEL
# ============================================================

reloaded_model = MLP(X_train.shape[1]).to(DEVICE)

state_dict = torch.load(
    best_model_path,
    map_location=DEVICE,
    weights_only=True
)

reloaded_model.load_state_dict(state_dict)

reloaded_model.eval()

reloaded_loss, reloaded_accuracy = evaluate(
    reloaded_model,
    val_loader
)

print("\nModel Reload Verification")
print("Reloaded Validation Loss:", round(reloaded_loss, 6))
print("Reloaded Validation Accuracy:", round(reloaded_accuracy, 6))

assert abs(best_val_loss - reloaded_loss) < 1e-6
assert abs(best_val_accuracy - reloaded_accuracy) < 1e-8

print("Reload Verification: PASSED")


# ============================================================
# 12. LOGISTIC REGRESSION COMPARISON
# ============================================================

logistic_model = LogisticRegression(
    max_iter=2000,
    random_state=SEED
)

logistic_model.fit(
    X_train,
    y_train
)

logistic_predictions = logistic_model.predict(X_val)

logistic_accuracy = accuracy_score(
    y_val,
    logistic_predictions
)

print("\nModel Comparison")
print("PyTorch MLP Accuracy:", round(reloaded_accuracy, 6))
print("Logistic Regression Accuracy:", round(logistic_accuracy, 6))


comparison = pd.DataFrame({

    "Model": [
        "PyTorch MLP",
        "Logistic Regression"
    ],

    "Validation Accuracy": [
        reloaded_accuracy,
        logistic_accuracy
    ]
})

comparison_path = REPORT_DIR / "task2_model_comparison.csv"

comparison.to_csv(
    comparison_path,
    index=False
)

print("\n", comparison)
print("Comparison saved:", comparison_path)


# ============================================================
# 13. SAVE TRAINING HISTORY
# ============================================================

history_df = pd.DataFrame({

    "epoch": range(1, len(train_losses) + 1),
    "training_loss": train_losses,
    "validation_loss": val_losses,
    "validation_accuracy": val_accuracies

})

history_path = REPORT_DIR / "task2_training_history.csv"

history_df.to_csv(
    history_path,
    index=False
)

print("\nTraining history saved:", history_path)


# ============================================================
# 14. TRAINING LOSS GRAPH
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(train_losses) + 1),
    train_losses,
    label="Training Loss"
)

plt.plot(
    range(1, len(val_losses) + 1),
    val_losses,
    label="Validation Loss"
)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Training and Validation Loss")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "task2_training_loss.png",
    dpi=300
)

plt.close()


# ============================================================
# 15. VALIDATION ACCURACY GRAPH
# ============================================================

plt.figure(figsize=(10, 5))

plt.plot(
    range(1, len(val_accuracies) + 1),
    val_accuracies,
    label="Validation Accuracy"
)

plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.title("Validation Accuracy")

plt.legend()
plt.grid(True)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "task2_validation_accuracy.png",
    dpi=300
)

plt.close()


# ============================================================
# 16. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("TASK 2 PIPELINE COMPLETED SUCCESSFULLY")
print("=" * 60)

print("Best Epoch:", best_epoch)
print("MLP Validation Accuracy:", round(reloaded_accuracy, 4))
print("Logistic Regression Accuracy:", round(logistic_accuracy, 4))
print("Reload Verification: PASSED")

print("\nGenerated Files:")
print("- models/task2_best_model.pth")
print("- models/task2_scaler.pkl")
print("- reports/task2_model_comparison.csv")
print("- reports/task2_training_history.csv")
print("- reports/task2_training_loss.png")
print("- reports/task2_validation_accuracy.png")

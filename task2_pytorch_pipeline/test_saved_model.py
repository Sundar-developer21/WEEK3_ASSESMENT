
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# =====================================================
# 1. CONFIGURATION
# =====================================================

SEED = 42
DEVICE = torch.device("cpu")

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

MODEL_PATH = PROJECT_DIR / "models" / "task2_best_model.pth"
SCALER_PATH = PROJECT_DIR / "models" / "task2_scaler.pkl"


# =====================================================
# 2. CHECK SAVED FILES
# =====================================================

print("=" * 60)
print("TASK 2 - INDEPENDENT SAVED MODEL VERIFICATION")
print("=" * 60)

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

if not SCALER_PATH.exists():
    raise FileNotFoundError(f"Scaler not found: {SCALER_PATH}")

print("\nSaved model found:", MODEL_PATH)
print("Saved scaler found:", SCALER_PATH)


# =====================================================
# 3. RECREATE VALIDATION DATA
# =====================================================

data = load_breast_cancer()

X = data.data
y = data.target

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=SEED,
    stratify=y
)

print("\nDataset Information")
print("Total samples:", len(X))
print("Validation samples:", len(X_val))
print("Features:", X.shape[1])


# =====================================================
# 4. LOAD SAVED SCALER
# =====================================================

scaler = joblib.load(SCALER_PATH)

X_val_scaled = scaler.transform(X_val)

X_val_tensor = torch.tensor(
    X_val_scaled,
    dtype=torch.float32
)

y_val_tensor = torch.tensor(
    y_val,
    dtype=torch.long
)

print("\nScaler loaded successfully.")
print("Validation tensor shape:", X_val_tensor.shape)


# =====================================================
# 5. RECREATE EXACT MODEL ARCHITECTURE
# =====================================================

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


# =====================================================
# 6. LOAD SAVED MODEL
# =====================================================

model = MLP(X_val.shape[1]).to(DEVICE)

state_dict = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(state_dict)

model.eval()

print("\nModel checkpoint loaded successfully.")


# =====================================================
# 7. INDEPENDENT VALIDATION
# =====================================================

criterion = nn.CrossEntropyLoss()

with torch.no_grad():

    outputs = model(X_val_tensor)

    loss = criterion(outputs, y_val_tensor)

    predictions = torch.argmax(outputs, dim=1)

    accuracy = accuracy_score(
        y_val,
        predictions.numpy()
    )

print("\nIndependent Validation Results")
print("Validation Loss:", round(loss.item(), 6))
print("Validation Accuracy:", round(accuracy, 6))
print("Validation Accuracy (%):", round(accuracy * 100, 2))


# =====================================================
# 8. SINGLE SAMPLE PREDICTION
# =====================================================

sample = X_val[:1]

sample_scaled = scaler.transform(sample)

sample_tensor = torch.tensor(
    sample_scaled,
    dtype=torch.float32
)

with torch.no_grad():

    sample_output = model(sample_tensor)

    probabilities = torch.softmax(
        sample_output,
        dim=1
    )

    predicted_class = torch.argmax(
        probabilities,
        dim=1
    ).item()

    confidence = probabilities[0, predicted_class].item()

actual_class = int(y_val[0])

print("\nSingle Sample Prediction")
print("Predicted Class:", predicted_class)
print("Actual Class:", actual_class)
print("Confidence:", round(confidence, 4))


# =====================================================
# 9. FINAL VERIFICATION
# =====================================================

assert outputs.shape == (len(y_val), 2)
assert np.isfinite(loss.item())
assert 0.0 <= accuracy <= 1.0
assert 0.0 <= confidence <= 1.0

print("\n" + "=" * 60)
print("INDEPENDENT MODEL VERIFICATION: PASSED")
print("=" * 60)

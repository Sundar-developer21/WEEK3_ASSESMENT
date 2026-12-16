
import json
import time
from pathlib import Path

import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoTokenizer, AutoModelForSequenceClassification


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    PROJECT_DIR
    / "task3_classical_nlp"
    / "data"
    / "customer_feedback.csv"
)

TFIDF_METRICS_PATH = (
    PROJECT_DIR
    / "task3_classical_nlp"
    / "reports"
    / "task3_baseline_metrics.csv"
)

DISTILBERT_METRICS_PATH = (
    PROJECT_DIR
    / "reports"
    / "task4_distilbert_metrics.json"
)

MODEL_DIR = PROJECT_DIR / "models" / "task4_distilbert"
OUTPUT_PATH = PROJECT_DIR / "reports" / "task4_model_comparison.csv"


# Load the same dataset and reproduce the same split
df = pd.read_csv(DATA_PATH).dropna(subset=["text", "category"])

train_df, val_df = train_test_split(
    df,
    test_size=0.20,
    random_state=42,
    stratify=df["category"]
)

texts = val_df["text"].astype(str).tolist()
true_labels = val_df["category"].tolist()

# Load fine-tuned model
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

device = torch.device("cpu")
model.to(device)
model.eval()

# Warm-up
with torch.no_grad():
    warmup = tokenizer(
        texts[:2],
        padding=True,
        truncation=True,
        max_length=128,
        return_tensors="pt"
    )
    model(**warmup)

# Measure inference time
predicted_labels = []
start_time = time.perf_counter()

with torch.no_grad():
    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            max_length=128
        )
        inputs = {key: value.to(device) for key, value in inputs.items()}

        outputs = model(**inputs)
        prediction_id = torch.argmax(outputs.logits, dim=1).item()

        predicted_labels.append(
            model.config.id2label[prediction_id]
        )

total_time = time.perf_counter() - start_time
inference_ms = (total_time / len(texts)) * 1000

distilbert_accuracy = accuracy_score(true_labels, predicted_labels)
distilbert_f1 = f1_score(
    true_labels,
    predicted_labels,
    average="macro"
)

# Read actual saved metrics
tfidf_metrics = pd.read_csv(TFIDF_METRICS_PATH).iloc[0]
distilbert_metrics = json.loads(
    DISTILBERT_METRICS_PATH.read_text(encoding="utf-8")
)

comparison = pd.DataFrame([
    {
        "model": tfidf_metrics["model"],
        "accuracy": tfidf_metrics["accuracy"],
        "macro_f1": tfidf_metrics["macro_f1"],
        "training_time_seconds": tfidf_metrics["training_time_seconds"],
        "inference_time_ms_per_sample":
            tfidf_metrics["inference_time_ms_per_sample"]
    },
    {
        "model": "DistilBERT",
        "accuracy": distilbert_accuracy,
        "macro_f1": distilbert_f1,
        "training_time_seconds":
            distilbert_metrics["training_time_seconds"],
        "inference_time_ms_per_sample": inference_ms
    }
])

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
comparison.to_csv(OUTPUT_PATH, index=False)

print("=" * 65)
print("TF-IDF vs DISTILBERT MODEL COMPARISON")
print("=" * 65)
print(comparison.to_string(index=False))
print("\nValidation samples:", len(texts))
print("DistilBERT inference time per sample:", round(inference_ms, 3), "ms")
print("\nComparison saved:", OUTPUT_PATH)

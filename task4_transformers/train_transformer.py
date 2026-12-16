
import json
import time
import numpy as np
import pandas as pd
import torch

from pathlib import Path
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    DataCollatorWithPadding,
    TrainingArguments,
    Trainer
)

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


# ------------------------------------------------
# 1. Configuration
# ------------------------------------------------

SEED = 42
MODEL_NAME = "distilbert/distilbert-base-uncased"

EPOCHS = 2
BATCH_SIZE = 8
LEARNING_RATE = 2e-5

torch.manual_seed(SEED)
np.random.seed(SEED)

BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent

DATA_PATH = BASE_DIR.parent / "task3_classical_nlp" / "data" / "customer_feedback.csv"

MODEL_DIR = PROJECT_DIR / "models" / "task4_distilbert"
REPORT_DIR = PROJECT_DIR / "reports"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

print("=" * 60)
print("DISTILBERT FINE-TUNING")
print("=" * 60)

print("Device: CPU")
print("Model:", MODEL_NAME)


# ------------------------------------------------
# 2. Load Dataset
# ------------------------------------------------

df = pd.read_csv(DATA_PATH)

df = df.dropna(subset=["text", "category"]).copy()

labels = sorted(df["category"].unique())

label2id = {
    label: index
    for index, label in enumerate(labels)
}

id2label = {
    index: label
    for label, index in label2id.items()
}

df["label"] = df["category"].map(label2id)

print("\nDataset samples:", len(df))
print("Labels:", labels)


# ------------------------------------------------
# 3. Train Validation Split
# ------------------------------------------------

train_df, val_df = train_test_split(
    df[["text", "label"]],
    test_size=0.2,
    random_state=SEED,
    stratify=df["label"]
)

train_df = train_df.reset_index(drop=True)
val_df = val_df.reset_index(drop=True)

print("Training samples:", len(train_df))
print("Validation samples:", len(val_df))


# ------------------------------------------------
# 4. Load Tokenizer
# ------------------------------------------------

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)


# ------------------------------------------------
# 5. Convert to Hugging Face Dataset
# ------------------------------------------------

train_dataset = Dataset.from_pandas(train_df)
val_dataset = Dataset.from_pandas(val_df)


def tokenize_function(examples):

    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=128
    )


train_dataset = train_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

val_dataset = val_dataset.map(
    tokenize_function,
    batched=True,
    remove_columns=["text"]
)

train_dataset = train_dataset.rename_column(
    "label", "labels"
)

val_dataset = val_dataset.rename_column(
    "label", "labels"
)

data_collator = DataCollatorWithPadding(
    tokenizer=tokenizer
)


# ------------------------------------------------
# 6. Load DistilBERT Model
# ------------------------------------------------

print("\nLoading DistilBERT model...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=len(labels),
    id2label=id2label,
    label2id=label2id
)


# ------------------------------------------------
# 7. Metrics
# ------------------------------------------------

def compute_metrics(eval_pred):

    logits = eval_pred.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(
        logits,
        axis=-1
    )

    accuracy = accuracy_score(
        eval_pred.label_ids,
        predictions
    )

    macro_f1 = f1_score(
        eval_pred.label_ids,
        predictions,
        average="macro",
        zero_division=0
    )

    return {
        "accuracy": accuracy,
        "f1": macro_f1
    }


# ------------------------------------------------
# 8. Training Arguments
# ------------------------------------------------

training_args = TrainingArguments(

    output_dir=str(PROJECT_DIR / "models" / "task4_training"),

    num_train_epochs=EPOCHS,

    per_device_train_batch_size=BATCH_SIZE,
    per_device_eval_batch_size=BATCH_SIZE,

    learning_rate=LEARNING_RATE,
    weight_decay=0.01,

    eval_strategy="epoch",
    save_strategy="epoch",

    load_best_model_at_end=True,
    metric_for_best_model="f1",
    greater_is_better=True,

    logging_strategy="steps",
    logging_steps=10,

    save_total_limit=2,

    report_to="none",

    seed=SEED
)


# ------------------------------------------------
# 9. Trainer API
# ------------------------------------------------

trainer = Trainer(

    model=model,

    args=training_args,

    train_dataset=train_dataset,

    eval_dataset=val_dataset,

    processing_class=tokenizer,

    data_collator=data_collator,

    compute_metrics=compute_metrics
)


# ------------------------------------------------
# 10. Fine-tuning
# ------------------------------------------------

print("\nStarting DistilBERT training...")

start_time = time.time()

train_result = trainer.train()

training_time = time.time() - start_time


# ------------------------------------------------
# 11. Final Evaluation
# ------------------------------------------------

print("\nEvaluating model...")

eval_results = trainer.evaluate()

accuracy = eval_results["eval_accuracy"]
macro_f1 = eval_results["eval_f1"]


# ------------------------------------------------
# 12. Save Model and Tokenizer
# ------------------------------------------------

trainer.save_model(str(MODEL_DIR))

tokenizer.save_pretrained(str(MODEL_DIR))


# ------------------------------------------------
# 13. Save Metrics
# ------------------------------------------------

metrics = {

    "model": MODEL_NAME,

    "epochs": EPOCHS,

    "training_samples": len(train_dataset),

    "validation_samples": len(val_dataset),

    "accuracy": accuracy,

    "macro_f1": macro_f1,

    "training_time_seconds": training_time,

    "device": "CPU"
}

metrics_path = REPORT_DIR / "task4_distilbert_metrics.json"

with open(metrics_path, "w") as file:
    json.dump(metrics, file, indent=4)


# ------------------------------------------------
# 14. Print Results
# ------------------------------------------------

print("\n" + "=" * 60)
print("DISTILBERT TRAINING COMPLETED")
print("=" * 60)

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print(
    "Training Time:",
    round(training_time, 2),
    "seconds"
)

print("Model saved:", MODEL_DIR)
print("Metrics saved:", metrics_path)

print("\nTASK 4 FINE-TUNING COMPLETED")

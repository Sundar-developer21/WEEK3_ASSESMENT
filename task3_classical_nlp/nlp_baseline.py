
import re
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    confusion_matrix,
    classification_report
)


# Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "customer_feedback.csv"
REPORT_DIR = BASE_DIR / "reports"
MODEL_DIR = BASE_DIR.parent / "models"

REPORT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# 1. Text Cleaning
def clean_text(text):

    text = str(text).lower()

    text = re.sub(r"[^a-zA-Z\s]", " ", text)

    text = re.sub(r"\s+", " ", text).strip()

    return text


# 2. Load Dataset
df = pd.read_csv(DATA_PATH)

print("=" * 55)
print("CLASSICAL NLP - TF-IDF BASELINE")
print("=" * 55)

print("Dataset samples:", len(df))


# Clean text
df["cleaned_text"] = df["text"].apply(clean_text)

X = df["cleaned_text"]
y = df["category"]


# 3. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain samples:", len(X_train))
print("Test samples:", len(X_test))


# 4. TF-IDF + Logistic Regression
pipeline = Pipeline([

    (
        "tfidf",
        TfidfVectorizer(
            max_features=5000,
            ngram_range=(1, 2),
            stop_words="english"
        )
    ),

    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            random_state=42
        )
    )
])


# 5. Training
start_time = time.time()

pipeline.fit(X_train, y_train)

training_time = time.time() - start_time


# 6. Prediction
inference_start = time.time()

predictions = pipeline.predict(X_test)

inference_time = (
    time.time() - inference_start
) / len(X_test)


# 7. Evaluation
accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nMODEL EVALUATION")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))

print("Training Time:", round(training_time, 4), "seconds")

print(
    "Average Inference Time:",
    round(inference_time * 1000, 4),
    "ms per sample"
)


# 8. Classification Report
report = classification_report(
    y_test,
    predictions,
    output_dict=True,
    zero_division=0
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    REPORT_DIR / "task3_classification_report.csv"
)

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    zero_division=0
))


# 9. Confusion Matrix
labels = sorted(y.unique())

cm = confusion_matrix(
    y_test,
    predictions,
    labels=labels
)

cm_df = pd.DataFrame(
    cm,
    index=labels,
    columns=labels
)

cm_df.to_csv(
    REPORT_DIR / "task3_confusion_matrix.csv"
)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm_df,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("TF-IDF Confusion Matrix")
plt.xlabel("Predicted Category")
plt.ylabel("Actual Category")

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "task3_confusion_matrix.png",
    dpi=300
)

plt.show()


# 10. Top 10 Important Words Per Class
tfidf = pipeline.named_steps["tfidf"]

classifier = pipeline.named_steps["classifier"]

feature_names = tfidf.get_feature_names_out()

print("\nTOP 10 IMPORTANT WORDS PER CLASS")

importance_records = []

for index, category in enumerate(classifier.classes_):

    coefficients = classifier.coef_[index]

    top_indices = coefficients.argsort()[-10:][::-1]

    print(f"\n{category}:")

    for rank, feature_index in enumerate(
        top_indices, start=1
    ):

        word = feature_names[feature_index]

        score = coefficients[feature_index]

        print(f"{rank}. {word}: {score:.4f}")

        importance_records.append({
            "category": category,
            "rank": rank,
            "word": word,
            "importance": score
        })


importance_df = pd.DataFrame(importance_records)

importance_df.to_csv(
    REPORT_DIR / "task3_top_important_words.csv",
    index=False
)


# 11. Save Predictions
prediction_df = pd.DataFrame({

    "text": X_test.values,
    "actual_category": y_test.values,
    "predicted_category": predictions

})

prediction_df.to_csv(
    REPORT_DIR / "task3_predictions.csv",
    index=False
)


# 12. Save Model
joblib.dump(
    pipeline,
    MODEL_DIR / "task3_tfidf_model.pkl"
)


# 13. Save Metrics
metrics = pd.DataFrame([{

    "model": "TF-IDF + Logistic Regression",
    "accuracy": accuracy,
    "macro_f1": macro_f1,
    "training_time_seconds": training_time,
    "inference_time_ms_per_sample": inference_time * 1000

}])

metrics.to_csv(
    REPORT_DIR / "task3_baseline_metrics.csv",
    index=False
)


print("\n" + "=" * 55)
print("TASK 3 TF-IDF BASELINE COMPLETED")
print("=" * 55)

print("Model saved successfully.")
print("Confusion matrix saved.")
print("Top important words saved.")
print("Evaluation reports saved.")


import time
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path
from gensim.downloader import load
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score


# =====================================================
# 1. PATHS
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "data" / "customer_feedback.csv"
REPORT_DIR = BASE_DIR / "reports"

TFIDF_METRICS_PATH = REPORT_DIR / "task3_baseline_metrics.csv"

REPORT_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# 2. LOAD TF-IDF BASELINE METRICS
# =====================================================

if not TFIDF_METRICS_PATH.exists():
    raise FileNotFoundError(
        f"TF-IDF metrics file not found: {TFIDF_METRICS_PATH}. "
        "Run nlp_baseline.py first."
    )

tfidf_metrics = pd.read_csv(TFIDF_METRICS_PATH)

required_columns = {"accuracy", "macro_f1"}

if not required_columns.issubset(tfidf_metrics.columns):
    raise ValueError(
        "TF-IDF metrics CSV must contain accuracy and macro_f1 columns."
    )

if len(tfidf_metrics) != 1:
    raise ValueError(
        "Expected exactly one TF-IDF baseline metrics row."
    )

tfidf_accuracy = float(tfidf_metrics.loc[0, "accuracy"])
tfidf_macro_f1 = float(tfidf_metrics.loc[0, "macro_f1"])

print("=" * 55)
print("WORD EMBEDDINGS - GLOVE")
print("=" * 55)

print("\nTF-IDF baseline metrics loaded from CSV.")
print("TF-IDF Accuracy:", round(tfidf_accuracy, 6))
print("TF-IDF Macro F1:", round(tfidf_macro_f1, 6))


# =====================================================
# 3. LOAD GLOVE
# =====================================================

print("\nLoading pretrained GloVe vectors...")
print("First download may take some time.")

glove = load("glove-wiki-gigaword-50")

print("GloVe loaded successfully.")
print("Vector dimensions:", glove.vector_size)
print("Vocabulary size:", len(glove))


# =====================================================
# 4. NEAREST WORDS
# =====================================================

chosen_words = ["computer", "money"]

print("\nNEAREST 5 WORDS")

for word in chosen_words:

    print(f"\nWord: {word}")

    if word in glove:

        similar_words = glove.most_similar(
            word,
            topn=5
        )

        for similar_word, score in similar_words:
            print(f"{similar_word}: {score:.4f}")

    else:
        print(f"{word} is not in vocabulary.")


# =====================================================
# 5. WORD ANALOGY
# =====================================================

print("\nWORD ANALOGY")

analogy_words = ["king", "man", "woman"]

if all(word in glove for word in analogy_words):

    result = glove.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    print("king - man + woman")

    for word, score in result:
        print(f"{word}: {score:.4f}")

    print("Top analogy result:", result[0][0])

else:
    print("Some analogy words are missing.")


# =====================================================
# 6. LOAD DATASET
# =====================================================

df = pd.read_csv(DATA_PATH)

df["text"] = df["text"].astype(str).str.lower()

X = df["text"]
y = df["category"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# =====================================================
# 7. CREATE SENTENCE VECTORS
# =====================================================

def sentence_vector(sentence):

    words = re.findall(r"\b[a-z]+\b", sentence.lower())

    vectors = [
        glove[word]
        for word in words
        if word in glove
    ]

    if not vectors:
        return np.zeros(glove.vector_size)

    return np.mean(vectors, axis=0)


print("\nCreating sentence embeddings...")

X_train_vectors = np.array([
    sentence_vector(text)
    for text in X_train
])

X_test_vectors = np.array([
    sentence_vector(text)
    for text in X_test
])

print("Training embedding shape:", X_train_vectors.shape)
print("Testing embedding shape:", X_test_vectors.shape)


# =====================================================
# 8. TRAIN CLASSIFIER
# =====================================================

print("\nTraining sentence-vector classifier...")

model = LogisticRegression(
    max_iter=2000,
    random_state=42
)

start_time = time.time()

model.fit(X_train_vectors, y_train)

training_time = time.time() - start_time

predictions = model.predict(X_test_vectors)


# =====================================================
# 9. EVALUATION
# =====================================================

accuracy = accuracy_score(
    y_test,
    predictions
)

macro_f1 = f1_score(
    y_test,
    predictions,
    average="macro"
)

print("\nGLOVE SENTENCE VECTOR RESULTS")

print("Accuracy:", round(accuracy, 4))
print("Macro F1:", round(macro_f1, 4))
print("Training Time:", round(training_time, 4), "seconds")


# =====================================================
# 10. SAVE GLOVE PREDICTIONS
# =====================================================

prediction_df = pd.DataFrame({

    "text": X_test.values,
    "actual_category": y_test.values,
    "predicted_category": predictions

})

prediction_df.to_csv(
    REPORT_DIR / "task3_glove_predictions.csv",
    index=False
)


# =====================================================
# 11. MODEL COMPARISON
# =====================================================

comparison = pd.DataFrame({

    "Model": [
        "TF-IDF + Logistic Regression",
        "GloVe Sentence Vectors + Logistic Regression"
    ],

    "Accuracy": [
        tfidf_accuracy,
        accuracy
    ],

    "Macro F1": [
        tfidf_macro_f1,
        macro_f1
    ]

})

comparison.to_csv(
    REPORT_DIR / "task3_embedding_comparison.csv",
    index=False
)

print("\nMODEL COMPARISON")
print(comparison.to_string(index=False))


# =====================================================
# 12. COMPARISON GRAPH
# =====================================================

plt.figure(figsize=(9, 5))

plt.bar(
    comparison["Model"],
    comparison["Accuracy"]
)

plt.ylabel("Accuracy")
plt.title("TF-IDF vs GloVe Sentence Embeddings")
plt.ylim(0, 1.05)

plt.xticks(rotation=10, ha="right")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "task3_embedding_comparison.png",
    dpi=300
)

plt.close()


# =====================================================
# 13. FINAL SUMMARY
# =====================================================

print("\n" + "=" * 55)
print("TASK 3 WORD EMBEDDINGS COMPLETED")
print("=" * 55)

print("TF-IDF Accuracy:", round(tfidf_accuracy, 4))
print("GloVe Accuracy:", round(accuracy, 4))

print("TF-IDF Macro F1:", round(tfidf_macro_f1, 6))
print("GloVe Macro F1:", round(macro_f1, 6))

print("\nComparison report saved.")
print("Prediction report saved.")
print("Comparison graph saved.")

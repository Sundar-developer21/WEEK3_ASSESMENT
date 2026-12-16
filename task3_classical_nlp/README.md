
# Task 3 - Classical NLP and Word Embeddings

## Dataset
- Synthetic customer feedback dataset
- Total samples: 500
- Categories: Billing, Technical, Account, Delivery, Refund
- 100 samples per category
- Missing values: 0
- Duplicate rows: 0

## Text Preprocessing
- Lowercase conversion
- Punctuation removal
- Whitespace normalization
- Tokenization using TF-IDF and word processing

## TF-IDF Baseline
Model: TF-IDF + Logistic Regression

- Training samples: 400
- Testing samples: 100
- Accuracy: 0.9900
- Macro F1: 0.989994
- Training time: 0.0637 seconds
- Inference time: 0.0485 ms per sample

## Important Words
Top 10 important words extracted for each of
the five categories using Logistic Regression
coefficients.

## GloVe Embeddings
Pretrained model: glove-wiki-gigaword-50

- Vector dimensions: 50
- Vocabulary: 400,000 words
- Nearest 5 words demonstrated for computer and money.

## Word Analogy
king - man + woman = queen

Top result: queen
Similarity score: 0.8524

## Sentence Embeddings
- Average word vectors used to create sentence vectors.
- Training embedding shape: (400, 50)
- Testing embedding shape: (100, 50)
- Accuracy: 0.99
- Macro F1: 0.989994
- Training time: 0.0969 seconds

## Model Comparison

| Model | Accuracy | Macro F1 |
|---|---:|---:|
| TF-IDF | 0.9900 | 0.989994 |
| GloVe | 0.9900 | 0.989994 |

## Conclusion
Both TF-IDF and GloVe sentence embeddings
performed similarly on this synthetic dataset.

## Note
Results are based on synthetic customer feedback
and should not be treated as real-world performance.

## Saved Files

### Source Files
- generate_data.py
- nlp_baseline.py
- word_embeddings.py

### Dataset
- data/customer_feedback.csv

### Reports
- reports/task3_baseline_metrics.csv
- reports/task3_classification_report.csv
- reports/task3_confusion_matrix.csv
- reports/task3_confusion_matrix.png
- reports/task3_embedding_comparison.csv
- reports/task3_embedding_comparison.png
- reports/task3_glove_predictions.csv
- reports/task3_predictions.csv
- reports/task3_top_important_words.csv
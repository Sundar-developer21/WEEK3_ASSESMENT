# Task 4 – Transformers and BERT

## 1. Objective

The objective of this task is to understand Transformer models, demonstrate tokenization, perform sentiment analysis and Named Entity Recognition (NER), fine-tune DistilBERT for customer ticket classification, compare it with a TF-IDF baseline, and deploy the model using FastAPI.

## 2. Project Structure

```text
task4_transformers/
├── data/
├── tokenizer_demo.py
├── pipelines_demo.py
├── train_transformer.py
├── evaluate_models.py
├── app.py
├── test_api.py
└── README.md
```

Additional generated artifacts:

```text
models/
└── task4_distilbert/

reports/
└── task4_model_comparison.csv

screenshots/
├── task4_api_prediction.png
└── task4_api_validation_422.png
```

## 3. Tokenizer Demonstration

Used the `distilbert-base-uncased` tokenizer on two sample sentences.

Demonstrated:
- Original input sentences
- WordPiece tokens
- Input IDs
- Attention masks

Example: The word "deducted" was split into `de` and `##ducted`.

## 4. Sentiment Analysis

Used a pretrained DistilBERT sentiment analysis pipeline.

| Input | Predicted Sentiment |
|---|---|
| I am very happy with the customer service. | POSITIVE |
| The application is terrible and keeps crashing. | NEGATIVE |
| The payment process was quick and easy. | POSITIVE |

## 5. Named Entity Recognition (NER)

Used the pretrained `dslim/bert-base-NER` model.

Detected entity types:
- PER – Person
- ORG – Organization
- LOC – Location

Examples included Sundar, Google, Chennai, Microsoft, London, Apple, Steve Jobs, and California.

## 6. DistilBERT Fine-tuning

Model: `distilbert/distilbert-base-uncased`

Dataset: Customer feedback dataset

| Parameter | Value |
|---|---:|
| Total samples | 500 |
| Training samples | 400 |
| Validation samples | 100 |
| Number of classes | 5 |
| Epochs | 2 |
| Device | CPU |
| Training time | 99.8484 seconds |
| Accuracy | 95% |
| Macro F1 | 94.97% |

The fine-tuned model and tokenizer were saved in:

`models/task4_distilbert/`

## 7. TF-IDF vs DistilBERT Comparison

The models were evaluated using the same 100 validation samples.

| Metric | TF-IDF + Logistic Regression | DistilBERT |
|---|---:|---:|
| Accuracy | 0.99 | 0.95 |
| Macro F1 | 0.989994 | 0.949717 |
| Training time (seconds) | 0.140304 | 99.848433 |
| Inference time (ms/sample) | 0.083363 | 51.440509 |

### Observations

- TF-IDF achieved higher accuracy and Macro F1 on this dataset.
- TF-IDF had significantly lower training and inference time.
- DistilBERT provides contextual language representations but did not outperform TF-IDF on this particular dataset.
- DistilBERT inference took approximately 51.44 ms per sample, compared with 0.083 ms for TF-IDF.
- These results are based on a synthetic customer feedback dataset and should not be assumed to represent real-world performance.

Comparison report: `reports/task4_model_comparison.csv`

### Conclusion from Model Comparison

TF-IDF + Logistic Regression performed better than DistilBERT for this particular dataset in both predictive performance and execution speed. Therefore, model selection should depend on dataset characteristics, accuracy requirements, computational resources, and inference latency.

## 8. FastAPI Deployment

Created a FastAPI application using the fine-tuned DistilBERT model.

### API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API welcome message |
| GET | `/health` | Health check |
| POST | `/predict` | Predict customer ticket category |

The model and tokenizer are loaded once when the application starts.

### Example Request

```json
{
  "text": "I cannot access my account"
}
```

### Example Prediction Response

```json
{
  "text": "I cannot access my account",
  "predicted_label": "Account",
  "confidence": 0.49
}
```

Note: This is an example prediction response from the API demonstration.

### API Validation

The following validation tests were performed:

- Valid text: Successfully returned a category prediction.
- Empty text: HTTP 422 – Unprocessable Content.
- Whitespace-only text: HTTP 422 – Unprocessable Content.

All API tests passed successfully.

Screenshots:
- `screenshots/task4_api_prediction.png`
- `screenshots/task4_api_validation_422.png`

## 9. BERT Encoder vs GPT Decoder

1. BERT uses an encoder-only Transformer architecture.
2. BERT uses bidirectional context to understand words in a sentence.
3. GPT uses a decoder-only architecture and predicts the next token autoregressively.
4. BERT is commonly used for classification, NER, and text understanding.
5. GPT is commonly used for text generation and conversational applications.

### Model Selection

DistilBERT was selected for customer ticket classification because this is a text classification task. It provides contextual representations and is smaller than the original BERT model.

## 10. Conclusion

Successfully completed tokenizer demonstration, sentiment analysis, NER, DistilBERT fine-tuning, model comparison, and FastAPI deployment.

The API successfully returned category predictions and rejected empty and whitespace-only text with HTTP 422.

The model comparison showed that TF-IDF + Logistic Regression outperformed DistilBERT on this synthetic dataset in accuracy, Macro F1, training time, and inference time.
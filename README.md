# Week 3 Assessment – Deep Learning, PyTorch, NLP and Transformers

## Project Overview

This repository contains the completed Week 3 assessment tasks covering neural networks, PyTorch, classical NLP, word embeddings, Transformers, and FastAPI deployment.

## Project Structure

```text
WEEK3_ASSESMENT/
│
├── task1_neural_network/
│   ├── activations.py
│   ├── autograd_check.py
│   ├── learning_rate_experiment.py
│   ├── loss_functions.py
│   ├── xor_network.py
│   └── README.md
│
├── task2_pytorch_pipeline/
│   ├── train.py
│   ├── test_saved_model.py
│   ├── models/
│   ├── reports/
│   └── README.md
│
├── task3_classical_nlp/
│   ├── data/
│   ├── reports/
│   ├── generate_data.py
│   ├── nlp_baseline.py
│   ├── word_embeddings.py
│   └── README.md
│
├── task4_transformers/
│   ├── tokenizer_demo.py
│   ├── pipelines_demo.py
│   ├── train_transformer.py
│   ├── evaluate_models.py
│   ├── app.py
│   ├── test_api.py
│   └── README.md
│
├── models/
├── reports/
├── screenshots/
├── requirements.txt
├── .gitignore
└── README.md
```

## Task 1 – Neural Networks

- Implemented ReLU, Sigmoid, and Softmax activation functions.
- Implemented MSE and Cross-Entropy loss functions.
- Built a 2-4-1 neural network to solve the XOR problem.
- Verified manual gradients against PyTorch autograd.
- Compared different learning rates.

**XOR result:** Successfully learned XOR with predictions close to `[0, 1, 1, 0]`.

## Task 2 – PyTorch Pipeline

- Used the Breast Cancer dataset.
- Implemented a custom neural network using PyTorch.
- Used training and validation DataLoaders.
- Applied feature scaling, Batch Normalization, and Dropout.
- Used Adam optimizer and Early Stopping.
- Saved and independently reloaded the trained model.
- Compared the neural network with Logistic Regression.

**Validation results:**
- PyTorch MLP accuracy: 97.37%
- Logistic Regression accuracy: 98.25%
- Saved model reload verification: PASSED.

## Task 3 – Classical NLP and Word Embeddings

- Created a 500-record customer feedback dataset.
- Implemented text preprocessing and TF-IDF.
- Trained Logistic Regression for text classification.
- Evaluated accuracy, Macro F1, and confusion matrix.
- Identified important words for each category.
- Used GloVe 50-dimensional word embeddings.
- Implemented nearest-word search and word analogy.
- Compared TF-IDF and GloVe sentence vectors.

**Results:**
- TF-IDF accuracy: 99%
- GloVe accuracy: 99%
- Both models achieved Macro F1 of approximately 0.989994.

## Task 4 – Transformers and BERT

- Demonstrated DistilBERT tokenization.
- Implemented sentiment analysis and Named Entity Recognition.
- Fine-tuned DistilBERT for customer ticket classification.
- Compared DistilBERT with TF-IDF.
- Developed a FastAPI prediction endpoint.
- Tested valid and invalid API requests.

**DistilBERT results:**
- Accuracy: 95%
- Macro F1: 94.97%
- Training time: approximately 99.85 seconds.

**API testing:** 4 tests passed, including health check, valid prediction, empty text, and whitespace-only text.

## Model Comparison

| Metric | TF-IDF | DistilBERT |
|---|---:|---:|
| Accuracy | 99% | 95% |
| Macro F1 | 0.989994 | 0.949717 |
| Training time (seconds) | 0.140304 | 99.848433 |
| Inference time (ms/sample) | 0.083363 | 51.440509 |

TF-IDF performed better on this synthetic dataset in both predictive performance and execution speed.

## Installation

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

## Running the Tasks

Run individual scripts from the project root.

### Task 1

```bash
python task1_neural_network/xor_network.py
```

### Task 2

```bash
python task2_pytorch_pipeline/train.py
```

### Task 3

```bash
python task3_classical_nlp/nlp_baseline.py
python task3_classical_nlp/word_embeddings.py
```

### Task 4

Start the API:

```bash
uvicorn task4_transformers.app:app --host 127.0.0.1 --port 8000
```

Run API tests in another terminal:

```bash
python -m pytest task4_transformers/test_api.py -v
```

## Technologies Used

- Python
- NumPy
- Pandas
- Scikit-learn
- PyTorch
- Transformers
- GloVe
- Gensim
- FastAPI
- Uvicorn
- Pytest
- Matplotlib

## Final Status

All four assessment tasks have been implemented and their recorded outputs and reports have been generated. Task 4 API tests passed successfully.

This project was developed as part of a practical learning assessment covering Deep Learning, NLP, and Transformer-based applications.
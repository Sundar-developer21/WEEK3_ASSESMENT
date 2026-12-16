# Task 2 – PyTorch Deep Learning Pipeline

## 1. Objective

Build a complete deep learning pipeline using PyTorch and the Breast Cancer Wisconsin dataset.

This task demonstrates data preprocessing, feature scaling, custom PyTorch Dataset implementation, DataLoaders, neural network architecture, model training, validation, early stopping, model saving, model reloading, and comparison with Logistic Regression.

## 2. Dataset Information

**Dataset:** Breast Cancer Wisconsin Dataset

| Property | Value |
|---|---:|
| Total samples | 569 |
| Number of features | 30 |
| Number of classes | 2 |
| Training samples | 455 |
| Validation samples | 114 |

The dataset contains 30 numerical features used to classify breast cancer into two classes.

## 3. Data Preprocessing

The following preprocessing steps were implemented:

- Loaded the Breast Cancer Wisconsin dataset.
- Split the dataset into training and validation sets.
- Used an 80/20 train-validation split.
- Applied feature scaling using StandardScaler.
- Fitted the scaler only on training data to prevent data leakage.
- Transformed validation data using the training-fitted scaler.
- Saved the processed training and validation CSV files.

## 4. Custom Dataset

A custom `CsvDataset` class was implemented by extending PyTorch's `Dataset` class.

The class implements:

- `__init__()` – Initializes the dataset.
- `__len__()` – Returns the number of samples.
- `__getitem__()` – Returns a feature and its corresponding label.

## 5. DataLoaders

PyTorch DataLoaders were created for training and validation.

| Property | Training | Validation |
|---|---:|---:|
| Samples | 455 | 114 |
| Batch size | 32 | 32 |
| Number of batches | 15 | 4 |
| Shuffle | True | False |

Training data is shuffled to improve training performance. Validation data is not shuffled.

## 6. Model Architecture

A Multi-Layer Perceptron (MLP) was implemented using `torch.nn.Module`.

### Architecture

```text
Input Layer: 30 Features
        |
Linear: 30 → 64
        |
BatchNorm1d(64)
        |
ReLU
        |
Dropout(0.3)
        |
Linear: 64 → 32
        |
BatchNorm1d(32)
        |
ReLU
        |
Dropout(0.2)
        |
Linear: 32 → 2
        |
Output Layer
```

**Total trainable parameters:** 4,322

### Regularization

- Batch Normalization stabilizes the layer inputs.
- Dropout reduces overfitting by randomly disabling neurons during training.

## 7. Model Training

The model was trained using the following configuration:

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss function | CrossEntropyLoss |
| Maximum epochs | 40 |
| Batch size | 32 |
| Device | CPU |
| Early stopping | Enabled |
| Early stopping patience | 7 |

Training loss, validation loss, and validation accuracy were recorded for each epoch.

Early stopping monitors validation loss and stops training when it does not improve for the configured patience period.

## 8. Training Results

### Latest Training Run

| Metric | Result |
|---|---:|
| Best epoch | 26 |
| Best validation loss | 0.077124 |
| Best validation accuracy | 97.37% |
| Training time | 2.88 seconds |
| Early stopping triggered | Epoch 33 |

### Model Comparison

The PyTorch MLP was compared with Scikit-learn Logistic Regression using the same training and validation split.

| Model | Validation Accuracy |
|---|---:|
| PyTorch MLP | 97.37% |
| Logistic Regression | 98.25% |

**Observation:** Logistic Regression achieved slightly higher validation accuracy than the PyTorch MLP on this dataset.

This demonstrates that a more complex neural network does not necessarily outperform a simpler machine learning model.

## 9. Model Saving and Reload Verification

The best-performing model checkpoint was saved using PyTorch's `state_dict()`.

The fitted StandardScaler was also saved for future preprocessing.

A new model instance was created, the saved checkpoint was loaded, and validation performance was checked again.

### Reload Verification Results

| Metric | Original Best Model | Reloaded Model |
|---|---:|---:|
| Validation loss | 0.077124 | 0.077124 |
| Validation accuracy | 97.37% | 97.37% |

**Result:** Model reload verification passed.

The identical validation results confirm that the saved checkpoint was loaded successfully.

## 10. Generated Files

### Model Files

```text
models/
├── task2_best_model.pth
└── task2_scaler.pkl
```

### Reports

```text
reports/
├── task2_model_comparison.csv
├── task2_training_history.csv
├── task2_training_loss.png
└── task2_validation_accuracy.png
```

## 11. How to Run

Open the terminal in the main `WEEK3_ASSESMENT` project directory.

### Step 1 – Activate the virtual environment

```powershell
.venv\Scripts\activate
```

### Step 2 – Install dependencies

```powershell
pip install numpy pandas matplotlib scikit-learn torch
```

### Step 3 – Run the training pipeline

```powershell
python .\task2_pytorch_pipeline\train.py
```

The script performs data preprocessing, training, validation, early stopping, model saving, reload verification, and Logistic Regression comparison.

## 12. Conclusion

This task demonstrates a complete PyTorch deep learning workflow using the Breast Cancer Wisconsin dataset.

It covers custom Dataset implementation, DataLoaders, feature scaling, MLP architecture, Batch Normalization, Dropout, Adam optimization, early stopping, model checkpoint saving, model reload verification, and comparison with Logistic Regression.

The final PyTorch MLP achieved 97.37% validation accuracy, while Logistic Regression achieved 98.25% on the same validation split.
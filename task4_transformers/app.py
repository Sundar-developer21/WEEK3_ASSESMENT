
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field, field_validator
from transformers import AutoTokenizer, AutoModelForSequenceClassification


PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = PROJECT_DIR / "models" / "task4_distilbert"

app = FastAPI(
    title="Customer Ticket Classification API",
    description="Predicts customer support ticket categories using fine-tuned DistilBERT.",
    version="1.0.0"
)

# Load model only once when the application starts
tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

device = torch.device("cpu")
model.to(device)
model.eval()


class PredictionRequest(BaseModel):
    text: str = Field(..., min_length=1)

    @field_validator("text")
    @classmethod
    def validate_text(cls, value):
        value = value.strip()
        if not value:
            raise ValueError("Text cannot be empty or whitespace only")
        return value


@app.get("/")
def home():
    return {
        "message": "Customer Ticket Classification API is running"
    }


@app.get("/health")
def health():
    return {"status": "healthy", "model_loaded": True}


@app.post("/predict")
def predict(request: PredictionRequest):
    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128
    )

    inputs = {
        key: value.to(device)
        for key, value in inputs.items()
    }

    with torch.no_grad():
        outputs = model(**inputs)
        probabilities = torch.softmax(outputs.logits, dim=1)

        confidence, predicted_id = torch.max(
            probabilities, dim=1
        )

    label = model.config.id2label[predicted_id.item()]

    return {
        "text": request.text,
        "predicted_label": label,
        "confidence": round(confidence.item(), 4)
    }

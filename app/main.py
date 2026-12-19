import os
import time
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "model_dir"
MODEL_DIR = os.getenv("MODEL_DIR", str(DEFAULT_MODEL_DIR))

ml_state: dict = {"model": None, "tokenizer": None}


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = torch.device("cpu")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR)
    model.to(device)
    model.eval()

    ml_state["tokenizer"] = tokenizer
    ml_state["model"] = model
    yield
    ml_state.clear()


app = FastAPI(
    title="Sentiment Analysis API",
    description="REST API для анализа тональности текстов на базе дообученной модели DistilBERT",
    version="1.0.0",
    lifespan=lifespan,
)


class PredictRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Текст отзыва для анализа тональности",
        examples=["An unforgettable masterpiece with stunning visuals and deep emotions."],
    )


class PredictResponse(BaseModel):
    label: str = Field(..., description="Предсказанный класс тональности")
    confidence: float = Field(..., description="Уверенность модели (вероятность от 0 до 1)")
    inference_time_ms: float = Field(..., description="Время выполнения инференса в миллисекундах")


@app.get("/health")
def health():
    loaded = ml_state.get("model") is not None and ml_state.get("tokenizer") is not None
    return {"status": "ok", "model_loaded": loaded}


@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    model = ml_state.get("model")
    tokenizer = ml_state.get("tokenizer")

    if model is None or tokenizer is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")

    start_time = time.perf_counter()

    inputs = tokenizer(
        request.text,
        return_tensors="pt",
        truncation=True,
        max_length=128,
        return_token_type_ids=False,
    )

    with torch.no_grad():
        outputs = model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
        )
        probs = torch.softmax(outputs.logits, dim=-1)[0]

    pred_idx = int(torch.argmax(probs).item())
    confidence = round(float(probs[pred_idx].item()), 4)

    id2label = model.config.id2label or {0: "Negative", 1: "Positive"}
    label = str(id2label.get(pred_idx, id2label.get(str(pred_idx), pred_idx)))

    inference_time_ms = round((time.perf_counter() - start_time) * 1000, 2)

    return PredictResponse(
        label=label,
        confidence=confidence,
        inference_time_ms=inference_time_ms,
    )

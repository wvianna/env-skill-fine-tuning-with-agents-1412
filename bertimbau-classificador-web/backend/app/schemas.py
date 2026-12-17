"""Modelos de entrada e saída da API."""

from typing import Literal

from pydantic import BaseModel

ModelId = Literal["fine-tuned", "base"]


class ClassifyRequest(BaseModel):
    text: str
    model: ModelId = "fine-tuned"


class ClassifyResponse(BaseModel):
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]
    inference_time_ms: float
    model: ModelId


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    device: str
    models_loaded: dict[str, bool]


class ModelEntry(BaseModel):
    id: str
    label: str
    loaded: bool


class ModelInfoResponse(BaseModel):
    model_name: str
    architecture: str
    num_classes: int
    classes: list[str]
    model_loaded: bool
    device: str
    max_length: int
    max_text_chars: int
    models: list[ModelEntry]

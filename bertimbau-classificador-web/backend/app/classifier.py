"""Motor de inferência: BERTimbau refinado (LoRA) e original, carregados uma única vez."""

import logging
import time
from pathlib import Path

import torch

from . import config  # noqa: F401  (define defaults offline antes do transformers)

from peft import PeftModel
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# Mapeamento original do treinamento (hpc-finetuning-bert/src/train.py).
CLASSES = ("HARDWARE", "SOFTWARE", "REDE", "INFRAESTRUTURA")

DEFAULT_MODEL = "fine-tuned"
MODEL_LABELS = {
    "fine-tuned": "Modelo refinado (BERTimbau + LoRA)",
    "base": "Modelo original (BERTimbau sem fine-tuning)",
}

logger = logging.getLogger("bertimbau-web")


class ProblemClassifier:
    def __init__(
        self,
        model_dir: Path,
        base_model_name: str,
        max_length: int,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.base_model_name = base_model_name
        self.max_length = max_length
        self.tokenizer = None
        self.models: dict[str, object] = {}
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @property
    def is_loaded(self) -> bool:
        return self.is_model_loaded(DEFAULT_MODEL)

    def is_model_loaded(self, model_id: str) -> bool:
        return self.tokenizer is not None and model_id in self.models

    def load(self) -> None:
        if not self.model_dir.is_dir():
            raise FileNotFoundError(
                f"Adaptador não encontrado em {self.model_dir}"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(str(self.model_dir))
        for model_id in ("base", "fine-tuned"):
            try:
                self.models[model_id] = self._build_model(model_id)
            except Exception:
                logger.exception("Falha ao carregar o modelo '%s'", model_id)

    def _build_model(self, model_id: str):
        base_model = AutoModelForSequenceClassification.from_pretrained(
            self.base_model_name,
            num_labels=len(CLASSES),
            local_files_only=True,
        )
        if model_id == "fine-tuned":
            model = PeftModel.from_pretrained(base_model, str(self.model_dir))
        else:
            model = base_model
        if model.config.num_labels != len(CLASSES):
            raise ValueError(
                f"Modelo retorna {model.config.num_labels} classes; esperado {len(CLASSES)}"
            )
        model.to(self.device)
        model.eval()
        return model

    def predict(self, text: str, model_id: str = DEFAULT_MODEL) -> dict:
        if not self.is_model_loaded(model_id):
            raise RuntimeError(f"Modelo '{model_id}' não carregado")
        model = self.models[model_id]
        with torch.inference_mode():
            start = time.perf_counter()
            encoded = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            ).to(self.device)
            logits = model(**encoded).logits[0]
            probabilities = torch.softmax(logits, dim=-1).cpu().tolist()
            inference_time_ms = round((time.perf_counter() - start) * 1000, 2)
        if len(probabilities) != len(CLASSES):
            raise RuntimeError(
                f"Saída do modelo com {len(probabilities)} classes; esperado {len(CLASSES)}"
            )
        predicted_index = max(range(len(probabilities)), key=probabilities.__getitem__)
        prob_by_class = {
            label: float(prob) for label, prob in zip(CLASSES, probabilities)
        }
        return {
            "predicted_class": CLASSES[predicted_index],
            "confidence": prob_by_class[CLASSES[predicted_index]],
            "probabilities": prob_by_class,
            "inference_time_ms": inference_time_ms,
            "model": model_id,
        }

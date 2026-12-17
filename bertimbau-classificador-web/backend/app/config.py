"""Configuração do backend, carregada de variáveis de ambiente."""

import os
from dataclasses import dataclass
from pathlib import Path

# Defaults offline: o nó de execução pode não ter internet. Permitir override.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _resolve_model_dir(value: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    model_dir: Path
    base_model_name: str
    max_length: int
    max_text_chars: int
    host: str
    port: int
    cors_origins: list[str]


def load_settings() -> Settings:
    origins = [
        origin.strip()
        for origin in os.environ.get("CORS_ORIGINS", "*").split(",")
        if origin.strip()
    ]
    return Settings(
        model_dir=_resolve_model_dir(
            os.environ.get("MODEL_DIR", "../hpc-finetuning-bert/models/bertimbau-lora")
        ),
        base_model_name=os.environ.get(
            "BASE_MODEL_NAME", "neuralmind/bert-base-portuguese-cased"
        ),
        max_length=int(os.environ.get("MAX_LENGTH", "128")),
        max_text_chars=int(os.environ.get("MAX_TEXT_CHARS", "5000")),
        host=os.environ.get("HOST", "0.0.0.0"),
        port=int(os.environ.get("PORT", "8000")),
        cors_origins=origins or ["*"],
    )

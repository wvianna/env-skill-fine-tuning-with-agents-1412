"""Aplicação FastAPI do Laboratório de Classificação Inteligente."""

import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from .classifier import CLASSES, DEFAULT_MODEL, MODEL_LABELS, ProblemClassifier
from .config import PROJECT_ROOT, load_settings
from .dependencies import get_classifier
from .schemas import (
    ClassifyRequest,
    ClassifyResponse,
    HealthResponse,
    ModelEntry,
    ModelInfoResponse,
)

logging.basicConfig(
    level=logging.INFO, format="%(levelname)s:     %(name)s - %(message)s"
)
logger = logging.getLogger("bertimbau-web")
settings = load_settings()
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"


@asynccontextmanager
async def lifespan(app: FastAPI):
    classifier = ProblemClassifier(
        model_dir=settings.model_dir,
        base_model_name=settings.base_model_name,
        max_length=settings.max_length,
    )
    try:
        classifier.load()
        logger.info(
            "Modelo carregado em %s (device=%s)", settings.model_dir, classifier.device
        )
    except Exception:
        logger.exception("Falha ao carregar o modelo em %s", settings.model_dir)
        classifier = None
    app.state.classifier = classifier
    yield
    app.state.classifier = None


app = FastAPI(
    title="Laboratório de Classificação Inteligente",
    description="API de classificação de problemas técnicos com BERTimbau fine-tuned.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _device_name(request: Request) -> str:
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is not None:
        return str(classifier.device)
    return "indisponível"


@app.get("/api/health", response_model=HealthResponse)
def health(request: Request) -> HealthResponse:
    classifier = getattr(request.app.state, "classifier", None)
    models_loaded = {
        model_id: classifier is not None and classifier.is_model_loaded(model_id)
        for model_id in MODEL_LABELS
    }
    loaded = models_loaded[DEFAULT_MODEL]
    return HealthResponse(
        status="ok" if loaded else "degraded",
        model_loaded=loaded,
        device=_device_name(request),
        models_loaded=models_loaded,
    )


@app.get("/api/model-info", response_model=ModelInfoResponse)
def model_info(request: Request) -> ModelInfoResponse:
    classifier = getattr(request.app.state, "classifier", None)
    loaded = classifier is not None and classifier.is_loaded
    return ModelInfoResponse(
        model_name=settings.base_model_name,
        architecture=(
            "BERTimbau (neuralmind/bert-base-portuguese-cased) com adaptador LoRA PEFT "
            "para classificação de sequências; modelo original disponível sem adaptador"
        ),
        num_classes=len(CLASSES),
        classes=list(CLASSES),
        model_loaded=loaded,
        device=_device_name(request),
        max_length=settings.max_length,
        max_text_chars=settings.max_text_chars,
        models=[
            ModelEntry(
                id=model_id,
                label=label,
                loaded=classifier is not None and classifier.is_model_loaded(model_id),
            )
            for model_id, label in MODEL_LABELS.items()
        ],
    )


@app.post("/api/classify", response_model=ClassifyResponse)
def classify(
    payload: ClassifyRequest,
    classifier: ProblemClassifier = Depends(get_classifier),
) -> ClassifyResponse:
    text = payload.text
    if not text.strip():
        raise HTTPException(
            status_code=422,
            detail="O texto não pode estar vazio. Informe uma descrição do problema.",
        )
    if len(text) > settings.max_text_chars:
        raise HTTPException(
            status_code=422,
            detail=(
                f"Texto muito longo ({len(text)} caracteres). "
                f"Limite: {settings.max_text_chars} caracteres."
            ),
        )
    if not classifier.is_model_loaded(payload.model):
        raise HTTPException(
            status_code=503,
            detail=(
                f"Modelo '{payload.model}' não está disponível. "
                "Verifique os logs do servidor."
            ),
        )
    try:
        result = classifier.predict(text, payload.model)
    except Exception:
        logger.exception("Erro durante a inferência")
        raise HTTPException(
            status_code=500,
            detail="Erro durante a classificação. Tente novamente.",
        )
    return ClassifyResponse(**result)


if FRONTEND_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(FRONTEND_DIST), html=True),
        name="frontend",
    )
else:

    @app.get("/")
    def root() -> dict:
        return {
            "message": "API disponível. Frontend não compilado em frontend/dist.",
            "docs": "/docs",
        }

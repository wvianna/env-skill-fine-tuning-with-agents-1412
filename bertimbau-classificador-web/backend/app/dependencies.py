"""Dependências FastAPI compartilhadas."""

from fastapi import HTTPException, Request

from .classifier import ProblemClassifier


def get_classifier(request: Request) -> ProblemClassifier:
    classifier = getattr(request.app.state, "classifier", None)
    if classifier is None:
        raise HTTPException(
            status_code=503,
            detail="Modelo não carregado. Verifique os logs do servidor.",
        )
    return classifier

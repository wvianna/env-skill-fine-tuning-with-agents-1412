"""Testes dos endpoints com inferência real dos modelos BERTimbau."""

import math

from app.classifier import CLASSES
from app.main import app

EXAMPLES = [
    "O computador não liga e não apresenta nenhum sinal de funcionamento.",
    "O sistema operacional apresenta erro ao iniciar um determinado aplicativo.",
    "Não consigo acessar a internet, embora o computador esteja ligado.",
    "O servidor está desligando inesperadamente devido a problemas na alimentação elétrica.",
]


def _assert_valid_classification(body: dict, expected_model: str) -> None:
    assert body["model"] == expected_model
    assert body["predicted_class"] in CLASSES
    assert list(body["probabilities"].keys()) == list(CLASSES)
    probs = body["probabilities"]
    assert all(0.0 <= value <= 1.0 for value in probs.values())
    assert math.isclose(sum(probs.values()), 1.0, abs_tol=1e-4)
    assert body["predicted_class"] == max(probs, key=probs.get)
    assert math.isclose(
        body["confidence"], probs[body["predicted_class"]], abs_tol=1e-9
    )
    assert body["inference_time_ms"] > 0


def test_health_reports_model_loaded(client):
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True
    assert body["device"] in {"cpu", "cuda"}
    assert body["models_loaded"] == {"fine-tuned": True, "base": True}


def test_model_info_has_four_canonical_classes(client):
    response = client.get("/api/model-info")
    assert response.status_code == 200
    body = response.json()
    assert body["num_classes"] == 4
    assert body["classes"] == list(CLASSES)
    assert body["model_loaded"] is True
    assert "bert-base-portuguese-cased" in body["model_name"]
    assert "/home/" not in response.text
    models = {entry["id"]: entry for entry in body["models"]}
    assert set(models) == {"fine-tuned", "base"}
    assert models["fine-tuned"]["loaded"] is True
    assert models["base"]["loaded"] is True
    assert "LoRA" in models["fine-tuned"]["label"]
    assert "sem fine-tuning" in models["base"]["label"]


def test_classify_representative_examples(client):
    for text in EXAMPLES:
        response = client.post("/api/classify", json={"text": text})
        assert response.status_code == 200, response.text
        _assert_valid_classification(response.json(), "fine-tuned")

    for text in EXAMPLES:
        response = client.post(
            "/api/classify", json={"text": text, "model": "fine-tuned"}
        )
        assert response.status_code == 200, response.text
        _assert_valid_classification(response.json(), "fine-tuned")


def test_classify_with_base_model(client):
    response = client.post(
        "/api/classify", json={"text": EXAMPLES[0], "model": "base"}
    )
    assert response.status_code == 200, response.text
    _assert_valid_classification(response.json(), "base")


def test_classify_rejects_invalid_model(client):
    response = client.post(
        "/api/classify", json={"text": EXAMPLES[0], "model": "desconhecido"}
    )
    assert response.status_code == 422
    assert response.json()["detail"]


def test_unavailable_model_returns_503_without_affecting_other(client):
    classifier = app.state.classifier
    saved_base = classifier.models.pop("base")
    try:
        response = client.post("/api/classify", json={"text": EXAMPLES[0], "model": "base"})
        assert response.status_code == 503
        assert "base" in response.json()["detail"]
        health = client.get("/api/health").json()
        assert health["status"] == "ok"
        assert health["model_loaded"] is True
        assert health["models_loaded"] == {"fine-tuned": True, "base": False}
        response = client.post("/api/classify", json={"text": EXAMPLES[0]})
        assert response.status_code == 200
        assert response.json()["model"] == "fine-tuned"
    finally:
        classifier.models["base"] = saved_base


def test_classify_rejects_empty_and_whitespace(client):
    for text in ["", "   ", "\n\t "]:
        response = client.post("/api/classify", json={"text": text})
        assert response.status_code == 422
        assert response.json()["detail"]


def test_classify_rejects_too_long_text(client):
    response = client.post("/api/classify", json={"text": "a" * 5001})
    assert response.status_code == 422
    assert "longo" in response.json()["detail"]


def test_model_not_loaded_returns_503(client):
    original = app.state.classifier
    try:
        app.state.classifier = None
        response = client.post("/api/classify", json={"text": EXAMPLES[0]})
        assert response.status_code == 503
        health = client.get("/api/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is False
    finally:
        app.state.classifier = original


def test_model_is_loaded_once_and_reused(client):
    first = app.state.classifier
    assert first is not None and first.is_loaded
    assert set(first.models) == {"fine-tuned", "base"}
    fine_tuned_model = first.models["fine-tuned"]
    base_model = first.models["base"]
    client.post("/api/classify", json={"text": EXAMPLES[0]})
    client.post("/api/classify", json={"text": EXAMPLES[1], "model": "base"})
    assert app.state.classifier is first
    assert app.state.classifier.models["fine-tuned"] is fine_tuned_model
    assert app.state.classifier.models["base"] is base_model

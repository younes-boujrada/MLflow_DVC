import pytest
import requests

from app import api

MESSAGE = "Maison à Maarif de 120 m2, 3 chambres, 2 salles de bain, 10 ans, à 5.5 km du centre."
RAW_COMPLET = (
    '{"area_m2": 120, "bedrooms": 3, "bathrooms": 2, '
    '"age_years": 10, "distance_center_km": 5.5, "neighborhood": "Maarif"}'
)
RAW_INCOMPLET = (
    '{"area_m2": 90, "bedrooms": 2, "bathrooms": null, '
    '"age_years": null, "distance_center_km": null, "neighborhood": null}'
)


def test_health(client):
    assert client.get("/health").status_code == 200


def test_estimation_complete(client, monkeypatch):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: RAW_COMPLET)
    response = client.post("/estimate", json={"message": MESSAGE})
    assert response.status_code == 200


def test_estimation_incomplete(client, monkeypatch):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: RAW_INCOMPLET)
    response = client.post("/estimate", json={"message": MESSAGE})
    assert response.status_code in (200, 400, 422)


def test_llm_indisponible_renvoie_503(client, monkeypatch):
    def boom(message):
        raise requests.exceptions.ConnectionError("Ollama down")

    monkeypatch.setattr("app.nlp.extract_raw_features", boom)
    assert client.post("/estimate", json={"message": MESSAGE}).status_code == 503


@pytest.mark.parametrize("message", ["court", "x" * 501], ids=["trop court", "trop long"])
def test_message_hors_limites_refuse(client, message):
    assert client.post("/estimate", json={"message": message}).status_code == 422


def test_sans_modele_le_service_repond_503(client, monkeypatch):
    monkeypatch.setattr(api, "model", None)
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: RAW_COMPLET)
    assert client.post("/estimate", json={"message": MESSAGE}).status_code == 503


def test_a_completer(client, monkeypatch):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: "texte invalide")
    assert client.post("/estimate", json={"message": MESSAGE}).status_code == 422
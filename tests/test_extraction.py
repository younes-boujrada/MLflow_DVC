import pytest
from pydantic import ValidationError

from app.nlp import extract_features


def faux_llm(monkeypatch, reponse: str):
    monkeypatch.setattr("app.nlp.extract_raw_features", lambda message: reponse)


def test_description_complete_est_extraite(monkeypatch):
    faux_llm(
        monkeypatch,
        '{"area_m2": 120, "bedrooms": 3, "bathrooms": 2, '
        '"age_years": 10, "distance_center_km": 5.5, "neighborhood": "Maarif"}',
    )
    features = extract_features("Maison à Maarif")
    assert features.area_m2 == 120
    assert features.bedrooms == 3
    assert features.neighborhood == "Maarif"


def test_information_manquante_est_detectee(monkeypatch):
    faux_llm(
        monkeypatch,
        '{"area_m2": 90, "bedrooms": 2, "bathrooms": null, '
        '"age_years": null, "distance_center_km": null, "neighborhood": null}',
    )
    features = extract_features("Appartement de 90 m2 avec 2 chambres")
    assert features.bathrooms is None
    assert features.neighborhood is None


@pytest.mark.parametrize(
    "reponse",
    [
        '{"area_m2": -50}',
        '{"area_m2": 100, "champ_inconnu": 1}',
        "ceci n'est pas du JSON",
    ],
    ids=["surface négative", "champ inconnu", "texte au lieu de JSON"],
)
def test_reponse_invalide_refusee(monkeypatch, reponse):
    faux_llm(monkeypatch, reponse)
    with pytest.raises(ValidationError):
        extract_features("message")


def test_quartier_inconnu_refuse(monkeypatch):
    """Spécification : un quartier hors de la liste connue du modèle doit être refusé."""
    faux_llm(monkeypatch, '{"area_m2": 100, "neighborhood": "Casablanca"}')
    with pytest.raises(ValidationError):
        extract_features("message")


def test_a_completer(monkeypatch):
    faux_llm(monkeypatch, '{"area_m2": 100, "distance_center_km": -5}')
    with pytest.raises(ValidationError):
        extract_features("message")
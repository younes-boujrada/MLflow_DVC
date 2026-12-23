import pytest
from pydantic import ValidationError

from app.schemas import HouseFeatures


def faux_llm(description):
    return {
        "area_m2": 90,
        "bedrooms": 3,
        "bathrooms": 2,
        "age_years": 5,
        "distance_center_km": 4,
        "neighborhood": "Maarif"
    }

def test_valid_features():
    raw = faux_llm("Appartement de 90 m2 à Maarif")
    features = HouseFeatures.model_validate(raw)
    assert features.area_m2 == 90
    assert features.bedrooms == 3
    assert features.neighborhood == "Maarif"

def test_negative_distance_rejected():
    data = faux_llm("Test distance négative")
    data["distance_center_km"] = -4
    with pytest.raises(ValidationError):
        HouseFeatures.model_validate(data)
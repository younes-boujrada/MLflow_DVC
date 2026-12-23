import requests

from app.schemas import HouseFeatures

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL_NAME = "qwen2.5:1.5b"

def extract_raw_features(message: str) -> str:
    prompt = f"""
Tu es un assistant immobilier.
Extrais uniquement les informations présentes dans le message.
Retourne un JSON avec les champs :
area_m2, bedrooms, bathrooms, age_years,
distance_center_km, neighborhood (le nom du quartier, par exemple Maarif).
N'invente aucune valeur. Si une information manque, indique null.
Message : {message}
"""
    payload = {
        "model": MODEL_NAME,
        "messages": [{"role": "user", "content": prompt}],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0}
    }
    response = requests.post(OLLAMA_URL, json=payload, timeout=120)
    response.raise_for_status()
    return response.json()["message"]["content"]

def extract_features(message: str) -> HouseFeatures:
    raw = extract_raw_features(message)
    return HouseFeatures.model_validate_json(raw)
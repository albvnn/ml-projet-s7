"""Chargement du modèle sauvegardé et prédiction pour une ou plusieurs observations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import joblib
import pandas as pd

from .data import PROJECT_ROOT
from .preprocessing import PHYSICOCHEMICAL_FEATURES

DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"

# Plages observées dans le jeu de données (min, max) : servent à valider les saisies
FEATURE_RANGES = {
    "fixed_acidity": (3.8, 15.9),
    "volatile_acidity": (0.08, 1.58),
    "citric_acid": (0.0, 1.66),
    "residual_sugar": (0.6, 65.8),
    "chlorides": (0.009, 0.611),
    "free_sulfur_dioxide": (1.0, 289.0),
    "total_sulfur_dioxide": (6.0, 440.0),
    "density": (0.987, 1.039),
    "ph": (2.72, 4.01),
    "sulphates": (0.22, 2.0),
    "alcohol": (8.0, 14.9),
}


class InvalidInputError(ValueError):
    """Observation incomplète ou mal formée."""


def load_model(path: Path | str = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    bundle = joblib.load(path)
    for key in ("pipeline", "threshold", "features"):
        if key not in bundle:
            raise ValueError(f"Fichier modèle invalide : clé '{key}' absente")
    return bundle


def to_frame(observation: Mapping[str, Any]) -> pd.DataFrame:
    """Convertit une observation (dict) en DataFrame d'une ligne, avec contrôle des champs.

    Le type de vin peut être donné via `is_red` (0/1) ou `type` ("red"/"white").
    """
    obs = dict(observation)
    if "is_red" not in obs:
        wine_type = str(obs.get("type", "")).strip().lower()
        if wine_type not in {"red", "white", "rouge", "blanc"}:
            raise InvalidInputError("Champ 'type' attendu : 'red' ou 'white' (ou 'is_red' : 0/1)")
        obs["is_red"] = int(wine_type in {"red", "rouge"})

    row: dict[str, float] = {}
    missing = [f for f in PHYSICOCHEMICAL_FEATURES if f not in obs or obs[f] in (None, "")]
    if missing:
        raise InvalidInputError(f"Champs manquants : {', '.join(missing)}")
    for feature in PHYSICOCHEMICAL_FEATURES + ["is_red"]:
        try:
            value = float(obs[feature])
        except (TypeError, ValueError) as exc:
            raise InvalidInputError(f"Valeur non numérique pour '{feature}' : {obs[feature]!r}") from exc
        if value < 0:
            raise InvalidInputError(f"Valeur négative pour '{feature}' : {value}")
        row[feature] = value
    if row["is_red"] not in (0.0, 1.0):
        raise InvalidInputError("'is_red' doit valoir 0 ou 1")
    return pd.DataFrame([row])


def out_of_range(observation: pd.DataFrame) -> list[str]:
    """Variables dont la valeur sort de la plage observée pendant l'apprentissage."""
    row = observation.iloc[0]
    return [f for f, (lo, hi) in FEATURE_RANGES.items() if not lo <= row[f] <= hi]


def predict(bundle: Mapping[str, Any], observation: Mapping[str, Any]) -> dict[str, Any]:
    frame = to_frame(observation)
    proba = float(bundle["pipeline"].predict_proba(frame[bundle["features"]])[0, 1])
    threshold = float(bundle["threshold"])
    return {
        "probability_good": round(proba, 4),
        "threshold": round(threshold, 4),
        "prediction": int(proba >= threshold),
        "label": "bon vin" if proba >= threshold else "vin moyen / mauvais",
        "warnings": [f"'{f}' est en dehors de la plage observée dans les données" for f in out_of_range(frame)],
    }

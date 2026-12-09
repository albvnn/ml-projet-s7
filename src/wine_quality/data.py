"""Chargement et préparation du jeu de données Wine Quality (UCI)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"

QUALITY_THRESHOLD = 7  # qualité >= 7  =>  bon vin
TARGET = "good_quality"

COLUMN_RENAMING = {
    "fixed acidity": "fixed_acidity",
    "volatile acidity": "volatile_acidity",
    "citric acid": "citric_acid",
    "residual sugar": "residual_sugar",
    "chlorides": "chlorides",
    "free sulfur dioxide": "free_sulfur_dioxide",
    "total sulfur dioxide": "total_sulfur_dioxide",
    "density": "density",
    "pH": "ph",
    "sulphates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}


def load_raw(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    """Charge les deux fichiers (rouge et blanc) et les concatène avec une colonne `type`."""
    data_dir = Path(data_dir)
    red = pd.read_csv(data_dir / "winequality-red.csv", sep=";").assign(type="red")
    white = pd.read_csv(data_dir / "winequality-white.csv", sep=";").assign(type="white")
    return pd.concat([red, white], ignore_index=True).rename(columns=COLUMN_RENAMING)


def prepare(df: pd.DataFrame, drop_duplicates: bool = True) -> pd.DataFrame:
    """Supprime les doublons, encode `type` et crée la cible binaire."""
    out = df.copy()
    if drop_duplicates:
        out = out.drop_duplicates().reset_index(drop=True)
    out["is_red"] = (out["type"] == "red").astype(int)
    out[TARGET] = (out["quality"] >= QUALITY_THRESHOLD).astype(int)
    return out.drop(columns=["type"])


def load_dataset(data_dir: Path | str = DATA_DIR) -> pd.DataFrame:
    return prepare(load_raw(data_dir))

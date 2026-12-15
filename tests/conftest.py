import sys
from pathlib import Path

import joblib
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "app"))

from wine_quality.data import TARGET, load_dataset  # noqa: E402
from wine_quality.preprocessing import ALL_FEATURES, build_preprocessor  # noqa: E402


@pytest.fixture(scope="session")
def dataset():
    return load_dataset()


@pytest.fixture(scope="session")
def small_bundle(dataset):
    """Petit modèle rapide (régression logistique) pour tester la chaîne de prédiction."""
    pipe = Pipeline([("prep", build_preprocessor(ALL_FEATURES)),
                     ("model", LogisticRegression(max_iter=2000, class_weight="balanced"))])
    pipe.fit(dataset[ALL_FEATURES], dataset[TARGET])
    return {"pipeline": pipe, "threshold": 0.5, "features": ALL_FEATURES,
            "model_name": "Régression logistique (test)", "metrics": {"f1": 0.5, "roc_auc": 0.8}}


@pytest.fixture(scope="session")
def bundle_path(small_bundle, tmp_path_factory):
    path = tmp_path_factory.mktemp("model") / "model.joblib"
    joblib.dump(small_bundle, path)
    return path


@pytest.fixture
def red_wine():
    return {"type": "red", "fixed_acidity": 7.9, "volatile_acidity": 0.35, "citric_acid": 0.46,
            "residual_sugar": 3.6, "chlorides": 0.078, "free_sulfur_dioxide": 15, "total_sulfur_dioxide": 37,
            "density": 0.9973, "ph": 3.35, "sulphates": 0.86, "alcohol": 12.8}

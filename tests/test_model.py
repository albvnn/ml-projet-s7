"""Tests du modèle final sauvegardé (ignorés si `python src/train.py` n'a pas encore été lancé)."""

import pytest
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from wine_quality.data import TARGET
from wine_quality.final_model import FEATURES
from wine_quality.predict import DEFAULT_MODEL_PATH, load_model, predict

pytestmark = pytest.mark.skipif(not DEFAULT_MODEL_PATH.exists(), reason="modèle non entraîné")


@pytest.fixture(scope="module")
def bundle():
    return load_model()


def test_bundle_metadata(bundle):
    assert bundle["features"] == FEATURES
    assert 0 < bundle["threshold"] < 1
    assert bundle["metrics"]["f1"] > 0.5
    assert bundle["metrics"]["roc_auc"] > 0.8


def test_model_beats_trivial_baseline(bundle, dataset):
    # Sur le jeu de test (vu à l'entraînement final, donc score optimiste) le modèle doit être nettement
    # meilleur qu'un classifieur constant (F1 = 0 en prédisant toujours « mauvais »).
    _, X_test, _, y_test = train_test_split(dataset[FEATURES], dataset[TARGET], test_size=0.2,
                                            stratify=dataset[TARGET], random_state=42)
    proba = bundle["pipeline"].predict_proba(X_test)[:, 1]
    assert roc_auc_score(y_test, proba) > 0.8
    assert f1_score(y_test, (proba >= bundle["threshold"]).astype(int)) > 0.5


def test_example_wines(bundle, red_wine):
    poor_white = {"type": "white", "fixed_acidity": 6.2, "volatile_acidity": 0.45, "citric_acid": 0.26,
                  "residual_sugar": 4.4, "chlorides": 0.063, "free_sulfur_dioxide": 63, "total_sulfur_dioxide": 206,
                  "density": 0.994, "ph": 3.27, "sulphates": 0.52, "alcohol": 9.8}
    assert predict(bundle, red_wine)["prediction"] == 1  # rouge noté 8
    assert predict(bundle, poor_white)["prediction"] == 0  # blanc noté 4

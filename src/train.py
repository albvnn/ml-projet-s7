"""Entraîne le modèle final retenu dans le notebook et le sauvegarde dans models/best_model.joblib.

Usage :  python src/train.py
Les hyperparamètres et le seuil de décision sont ceux sélectionnés dans le notebook
(recherche par validation croisée sur le jeu d'apprentissage uniquement).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent))

from wine_quality.data import PROJECT_ROOT, TARGET, load_dataset  # noqa: E402
from wine_quality.final_model import FEATURES, MODEL_NAME, make_estimator  # noqa: E402
from wine_quality.preprocessing import build_preprocessor  # noqa: E402

SEED = 42
MODEL_PATH = PROJECT_ROOT / "models" / "best_model.joblib"


def choose_threshold(pipe: Pipeline, X, y) -> float:
    """Seuil qui maximise le F1 sur les prédictions hors-pli du jeu d'apprentissage."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    proba = cross_val_predict(pipe, X, y, cv=cv, method="predict_proba", n_jobs=-1)[:, 1]
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, (proba >= t).astype(int)) for t in grid]
    return float(grid[int(np.argmax(scores))])


def main() -> dict:
    df = load_dataset()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)

    pipe = Pipeline([("prep", build_preprocessor(FEATURES)), ("model", make_estimator())])
    threshold = choose_threshold(pipe, X_train, y_train)
    pipe.fit(X_train, y_train)

    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= threshold).astype(int)
    metrics = {
        "accuracy": accuracy_score(y_test, pred),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "f1": f1_score(y_test, pred),
        "roc_auc": roc_auc_score(y_test, proba),
    }
    metrics = {k: round(float(v), 4) for k, v in metrics.items()}

    # Le modèle livré est ré-entraîné sur toutes les données (train + test) avec les mêmes réglages
    final = Pipeline([("prep", build_preprocessor(FEATURES)), ("model", make_estimator())]).fit(X, y)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {"pipeline": final, "threshold": threshold, "features": FEATURES,
              "model_name": MODEL_NAME, "metrics": metrics}
    joblib.dump(bundle, MODEL_PATH)
    print(f"Modèle : {MODEL_NAME} | seuil = {threshold:.2f}")
    print("Métriques sur le jeu de test :", json.dumps(metrics))
    print("Sauvegardé dans", MODEL_PATH)
    return bundle


if __name__ == "__main__":
    main()

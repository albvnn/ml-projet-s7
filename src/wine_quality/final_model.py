"""Configuration du modèle final retenu dans le notebook (section 14).

SVM à noyau RBF optimisé par Grid Search (validation croisée stratifiée 5-fold, critère F1) :
C = 3, gamma = 0.03, classes pondérées. Toutes les variables sont conservées (section 9).
"""

from sklearn.svm import SVC

from .preprocessing import ALL_FEATURES

MODEL_NAME = "SVM à noyau RBF (C=3, gamma=0.03)"
FEATURES = list(ALL_FEATURES)
HYPERPARAMETERS = {"C": 3.0, "gamma": 0.03, "kernel": "rbf", "class_weight": "balanced"}


def make_estimator() -> SVC:
    return SVC(**HYPERPARAMETERS, probability=True, random_state=42)

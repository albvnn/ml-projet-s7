"""Transformations de prétraitement réutilisées par le notebook, l'entraînement et l'application web."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

# Variables physico-chimiques du jeu de données UCI (renommées en snake_case)
PHYSICOCHEMICAL_FEATURES = [
    "fixed_acidity",
    "volatile_acidity",
    "citric_acid",
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "total_sulfur_dioxide",
    "density",
    "ph",
    "sulphates",
    "alcohol",
]

# Variable catégorielle encodée en binaire (1 = vin rouge, 0 = vin blanc)
TYPE_FEATURE = "is_red"

ALL_FEATURES = PHYSICOCHEMICAL_FEATURES + [TYPE_FEATURE]

# Variables fortement asymétriques à droite (skewness > 1) : transformation log(1 + x)
SKEWED_FEATURES = [
    "residual_sugar",
    "chlorides",
    "free_sulfur_dioxide",
    "sulphates",
    "volatile_acidity",
    "fixed_acidity",
]


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Écrête chaque variable entre deux quantiles appris sur le jeu d'entraînement.

    Les valeurs extrêmes sont conservées (ce sont des mesures plausibles) mais leur
    influence est limitée, ce qui stabilise les modèles sensibles aux distances
    (k-NN, SVM) et la régression logistique.
    """

    def __init__(self, lower: float = 0.005, upper: float = 0.995):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X_df = pd.DataFrame(X)
        self.lower_bounds_ = X_df.quantile(self.lower).to_numpy()
        self.upper_bounds_ = X_df.quantile(self.upper).to_numpy()
        self.n_features_in_ = X_df.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        is_df = isinstance(X, pd.DataFrame)
        values = np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)
        if is_df:
            return pd.DataFrame(values, columns=X.columns, index=X.index)
        return values

    def get_feature_names_out(self, input_features=None):
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return getattr(self, "feature_names_in_", None)


def build_preprocessor(features: list[str]) -> Pipeline:
    """Écrêtage des extrêmes, log des variables asymétriques puis standardisation."""
    skewed = [f for f in features if f in SKEWED_FEATURES]
    others = [f for f in features if f not in SKEWED_FEATURES]
    log_or_passthrough = ColumnTransformer(
        transformers=[
            ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), skewed),
            ("raw", "passthrough", others),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline(
        steps=[
            ("clip", QuantileClipper()),
            ("log", log_or_passthrough),
            ("scale", StandardScaler()),
        ]
    )

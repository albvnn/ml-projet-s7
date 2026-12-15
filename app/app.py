"""Application web Flask : prédiction de la qualité d'un vin à partir de ses mesures.

Lancement :  python app/app.py   (puis http://127.0.0.1:5000)
API JSON  :  POST /api/predict   {"type": "red", "fixed_acidity": 7.4, ...}
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wine_quality.predict import (  # noqa: E402
    DEFAULT_MODEL_PATH,
    FEATURE_RANGES,
    InvalidInputError,
    load_model,
    predict,
)

FIELDS = [
    ("fixed_acidity", "Acidité fixe", "g(acide tartrique)/L", 0.1),
    ("volatile_acidity", "Acidité volatile", "g(acide acétique)/L", 0.01),
    ("citric_acid", "Acide citrique", "g/L", 0.01),
    ("residual_sugar", "Sucre résiduel", "g/L", 0.1),
    ("chlorides", "Chlorures", "g(NaCl)/L", 0.001),
    ("free_sulfur_dioxide", "SO₂ libre", "mg/L", 1),
    ("total_sulfur_dioxide", "SO₂ total", "mg/L", 1),
    ("density", "Densité", "g/cm³", 0.0001),
    ("ph", "pH", "", 0.01),
    ("sulphates", "Sulfates", "g(K₂SO₄)/L", 0.01),
    ("alcohol", "Alcool", "% vol.", 0.1),
]

# Vins réels du jeu de données, pour pré-remplir le formulaire
EXAMPLES = {
    "Rouge noté 8": {"type": "red", "fixed_acidity": 7.9, "volatile_acidity": 0.35, "citric_acid": 0.46,
                     "residual_sugar": 3.6, "chlorides": 0.078, "free_sulfur_dioxide": 15, "total_sulfur_dioxide": 37,
                     "density": 0.9973, "ph": 3.35, "sulphates": 0.86, "alcohol": 12.8},
    "Blanc noté 6": {"type": "white", "fixed_acidity": 7.0, "volatile_acidity": 0.27, "citric_acid": 0.36,
                     "residual_sugar": 20.7, "chlorides": 0.045, "free_sulfur_dioxide": 45, "total_sulfur_dioxide": 170,
                     "density": 1.001, "ph": 3.0, "sulphates": 0.45, "alcohol": 8.8},
    "Blanc noté 4": {"type": "white", "fixed_acidity": 6.2, "volatile_acidity": 0.45, "citric_acid": 0.26,
                     "residual_sugar": 4.4, "chlorides": 0.063, "free_sulfur_dioxide": 63, "total_sulfur_dioxide": 206,
                     "density": 0.994, "ph": 3.27, "sulphates": 0.52, "alcohol": 9.8},
}


def create_app(model_path: Path | str | None = None) -> Flask:
    app = Flask(__name__)
    bundle = load_model(model_path or os.environ.get("MODEL_PATH", DEFAULT_MODEL_PATH))
    app.config["MODEL"] = bundle

    @app.get("/")
    def index():
        example = request.args.get("exemple", "Rouge noté 8")
        values = EXAMPLES.get(example, EXAMPLES["Rouge noté 8"])
        return render_template("index.html", fields=FIELDS, values=values, examples=EXAMPLES,
                               ranges=FEATURE_RANGES, model=bundle, result=None, error=None)

    @app.post("/")
    def predict_form():
        values = request.form.to_dict()
        try:
            result = predict(bundle, values)
            error = None
        except InvalidInputError as exc:
            result, error = None, str(exc)
        return render_template("index.html", fields=FIELDS, values=values, examples=EXAMPLES,
                               ranges=FEATURE_RANGES, model=bundle, result=result, error=error)

    @app.post("/api/predict")
    def predict_api():
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return jsonify(error="Corps JSON attendu (objet)"), 400
        try:
            return jsonify(predict(bundle, payload))
        except InvalidInputError as exc:
            return jsonify(error=str(exc)), 400

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", model=bundle.get("model_name"), threshold=bundle["threshold"])

    return app


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    create_app().run(host="0.0.0.0", port=port, debug=False)

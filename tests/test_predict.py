import pytest

from wine_quality.predict import InvalidInputError, load_model, predict, to_frame


def test_to_frame_encodes_type(red_wine):
    assert to_frame(red_wine)["is_red"].iloc[0] == 1
    assert to_frame({**red_wine, "type": "white"})["is_red"].iloc[0] == 0
    assert to_frame({**red_wine, "type": "Rouge"})["is_red"].iloc[0] == 1


def test_to_frame_accepts_is_red_instead_of_type(red_wine):
    obs = {k: v for k, v in red_wine.items() if k != "type"} | {"is_red": 0}
    assert to_frame(obs)["is_red"].iloc[0] == 0


def test_to_frame_accepts_numeric_strings(red_wine):
    obs = {k: str(v) for k, v in red_wine.items()}
    assert to_frame(obs)["alcohol"].iloc[0] == pytest.approx(12.8)


@pytest.mark.parametrize(
    "change, message",
    [
        ({"alcohol": None}, "manquants"),
        ({"alcohol": "abc"}, "non numérique"),
        ({"ph": -1}, "négative"),
        ({"type": "rosé"}, "type"),
    ],
)
def test_to_frame_rejects_invalid_input(red_wine, change, message):
    with pytest.raises(InvalidInputError, match=message):
        to_frame({**red_wine, **change})


def test_predict_returns_probability_and_label(small_bundle, red_wine):
    out = predict(small_bundle, red_wine)
    assert 0.0 <= out["probability_good"] <= 1.0
    assert out["prediction"] in (0, 1)
    assert out["prediction"] == int(out["probability_good"] >= out["threshold"])
    assert out["warnings"] == []


def test_good_red_scores_higher_than_poor_white(small_bundle, red_wine):
    poor_white = {"type": "white", "fixed_acidity": 6.2, "volatile_acidity": 0.45, "citric_acid": 0.26,
                  "residual_sugar": 4.4, "chlorides": 0.063, "free_sulfur_dioxide": 63, "total_sulfur_dioxide": 206,
                  "density": 0.994, "ph": 3.27, "sulphates": 0.52, "alcohol": 9.8}
    assert predict(small_bundle, red_wine)["probability_good"] > predict(small_bundle, poor_white)["probability_good"]


def test_predict_warns_when_out_of_range(small_bundle, red_wine):
    out = predict(small_bundle, {**red_wine, "alcohol": 25})
    assert any("alcohol" in w for w in out["warnings"])


def test_threshold_changes_decision(small_bundle, red_wine):
    proba = predict(small_bundle, red_wine)["probability_good"]
    assert predict({**small_bundle, "threshold": 0.0}, red_wine)["prediction"] == 1
    assert predict({**small_bundle, "threshold": min(proba + 0.01, 1.0) if proba < 1 else 1.01}, red_wine)["prediction"] == 0


def test_load_model_roundtrip(bundle_path):
    bundle = load_model(bundle_path)
    assert {"pipeline", "threshold", "features"} <= set(bundle)


def test_load_model_rejects_incomplete_file(tmp_path):
    import joblib

    path = tmp_path / "bad.joblib"
    joblib.dump({"pipeline": None}, path)
    with pytest.raises(ValueError, match="threshold"):
        load_model(path)

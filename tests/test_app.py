import pytest

from app import create_app


@pytest.fixture
def client(bundle_path):
    app = create_app(bundle_path)
    app.config["TESTING"] = True
    return app.test_client()


def test_home_page_renders_form(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Prédiction de la qualité du vin" in html
    assert 'name="alcohol"' in html


def test_home_page_example_prefill(client):
    resp = client.get("/?exemple=Blanc noté 4")
    assert 'value="white" checked' in resp.get_data(as_text=True)


def test_form_submission_shows_result(client, red_wine):
    resp = client.post("/", data={k: str(v) for k, v in red_wine.items()})
    assert resp.status_code == 200
    assert "probabilité estimée" in resp.get_data(as_text=True)


def test_form_submission_with_error(client, red_wine):
    resp = client.post("/", data={**{k: str(v) for k, v in red_wine.items()}, "alcohol": "abc"})
    assert "Saisie invalide" in resp.get_data(as_text=True)


def test_api_predict(client, red_wine):
    resp = client.post("/api/predict", json=red_wine)
    assert resp.status_code == 200
    body = resp.get_json()
    assert set(body) >= {"probability_good", "prediction", "label", "threshold"}


def test_api_rejects_bad_payload(client, red_wine):
    assert client.post("/api/predict", data="pas du json").status_code == 400
    resp = client.post("/api/predict", json={**red_wine, "density": None})
    assert resp.status_code == 400
    assert "manquants" in resp.get_json()["error"]


def test_health(client):
    body = client.get("/api/health").get_json()
    assert body["status"] == "ok"

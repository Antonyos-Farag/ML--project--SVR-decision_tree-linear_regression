"""Tests for the 3-model Flask web application routes and API endpoints."""

from app.flask_app import create_app


def test_index_route_serves_english_gui():
    app = create_app()
    client = app.test_client()
    res = client.get("/")
    assert res.status_code == 200
    html = res.get_data(as_text=True)
    assert "Surge price estimator" in html
    assert "Decision Tree" in html
    assert "SVR (RBF)" in html
    assert "Linear Regression" in html


def test_predict_endpoint_returns_all_three_models():
    app = create_app()
    client = app.test_client()
    res = client.post(
        "/predict",
        json={"demand": 18, "supply": 10, "temp_c": 13.0, "rain": 1, "day_of_week": 4},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert set(data["predictions"].keys()) == {"linear", "tree", "svr"}
    assert abs(data["ratio"] - 1.8) < 1e-6
    assert data["warning"] is None
    for model_key, info in data["predictions"].items():
        assert 1.0 <= info["multiplier"] <= 2.5
        assert info["r2"] > 0.85


def test_predict_triggers_extrapolation_warning_outside_bounds():
    app = create_app()
    client = app.test_client()
    res = client.post(
        "/predict",
        json={"demand": 45, "supply": 6, "temp_c": 13.0, "rain": 0, "day_of_week": 4},
    )
    assert res.status_code == 200
    data = res.get_json()
    assert data["warning"] is not None
    assert "outside the training distribution" in data["warning"]


def test_predict_rejects_invalid_inputs():
    app = create_app()
    client = app.test_client()
    res = client.post(
        "/predict",
        json={"demand": 10, "supply": 0, "temp_c": 15.0, "rain": 0, "day_of_week": 1},
    )
    assert res.status_code == 400
    assert "error" in res.get_json()


def test_code_endpoint_serves_all_three_scripts_and_404_on_unknown():
    app = create_app()
    client = app.test_client()
    for key, fname in [("tree", "decision_tree.py"), ("svr", "svr.py"), ("linear", "linear_regression.py")]:
        res = client.get(f"/code/{key}")
        assert res.status_code == 200
        payload = res.get_json()
        assert payload["filename"] == fname
        assert len(payload["code"]) > 200

    bad = client.get("/code/nonexistent")
    assert bad.status_code == 404


def test_metrics_api_returns_holdout_benchmarks():
    app = create_app()
    client = app.test_client()
    res = client.get("/api/metrics")
    assert res.status_code == 200
    payload = res.get_json()
    assert "models" in payload
    assert set(payload["models"].keys()) == {"linear", "tree", "svr"}
    assert payload["models"]["tree"]["metrics"]["r2"] > payload["models"]["svr"]["metrics"]["r2"] > payload["models"]["linear"]["metrics"]["r2"]

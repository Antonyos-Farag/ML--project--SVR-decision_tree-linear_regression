"""End-to-end smoke tests using fast mode to verify all three models in the pipeline."""

import pytest

from src.pipeline import run_pipeline


@pytest.fixture(scope="module")
def fast_pipeline_result():
    return run_pipeline(
        fast_mode=True,
        save_artifacts=False,
        make_plots=False,
        run_deep_eval=False,
        verbose=False,
    )


def test_fast_pipeline_runs_all_three_models_and_beats_baseline(fast_pipeline_result):
    scores = fast_pipeline_result["scores"]
    for key in ("Mean baseline | test", "Linear Regression (clipped) | test", "Decision Tree | test", "SVR | test"):
        assert key in scores

    base_r2 = scores["Mean baseline | test"]["R2"]
    assert scores["Linear Regression (clipped) | test"]["R2"] > base_r2 + 0.8
    assert scores["SVR | test"]["R2"] > base_r2 + 0.9
    assert scores["Decision Tree | test"]["R2"] > base_r2 + 0.9
    assert 0.0 <= scores["Decision Tree | test"]["Acc5_pct"] <= 100.0


def test_fast_pipeline_predictions_are_valid_for_all_models(fast_pipeline_result):
    preds = fast_pipeline_result["test_predictions"]
    y_test = fast_pipeline_result["y_test"]
    assert set(preds.keys()) >= {"Linear Regression (clipped)", "Decision Tree", "SVR"}
    for name, arr in preds.items():
        assert len(arr) == len(y_test), f"Length mismatch for {name}"
        if "raw" not in name.lower():
            assert (arr >= 1.0).all(), f"Prediction below 1.0 for {name}"

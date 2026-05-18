"""
tests/test_agent.py — Unit tests for tools and agent logic.

Run:  pytest tests/ -v
"""

import json
import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.tools import (
    load_dataset,
    describe_dataset,
    visualize_data,
    train_model,
    predict,
    _STATE,
)


# ── fixture: fresh state before each test ────────────────────────────────────
@pytest.fixture(autouse=True)
def clear_state():
    _STATE.clear()
    yield
    _STATE.clear()


# ── load_dataset ──────────────────────────────────────────────────────────────
class TestLoadDataset:
    def test_load_iris(self):
        result = load_dataset("iris")
        assert result["status"] == "loaded"
        assert result["dataset"] == "iris"
        assert result["rows"] == 150
        assert "sepal length (cm)" in result["feature_names"]

    def test_load_wine(self):
        result = load_dataset("wine")
        assert result["status"] == "loaded"
        assert result["rows"] == 178

    def test_unknown_dataset(self):
        result = load_dataset("unknown_ds")
        assert "error" in result

    def test_state_populated(self):
        load_dataset("iris")
        assert "df" in _STATE
        assert "target_names" in _STATE


# ── describe_dataset ──────────────────────────────────────────────────────────
class TestDescribeDataset:
    def test_without_load(self):
        result = describe_dataset()
        assert "error" in result

    def test_with_iris(self):
        load_dataset("iris")
        result = describe_dataset()
        assert "shape" in result
        assert result["shape"] == [150, 6]   # 4 features + target + target_name
        assert "class_distribution" in result
        assert "setosa" in result["class_distribution"]


# ── visualize_data ────────────────────────────────────────────────────────────
class TestVisualizeData:
    def test_without_load(self):
        result = visualize_data("histogram")
        assert "error" in result

    def test_correlation(self, tmp_path, monkeypatch):
        # redirect save path to tmp
        load_dataset("iris")
        os.makedirs("data", exist_ok=True)
        result = visualize_data("correlation")
        assert result.get("status") == "saved"

    def test_unknown_plot(self):
        load_dataset("iris")
        result = visualize_data("unknown_plot")
        assert "error" in result


# ── train_model ───────────────────────────────────────────────────────────────
class TestTrainModel:
    def test_without_load(self):
        result = train_model()
        assert "error" in result

    def test_random_forest_iris(self):
        load_dataset("iris")
        result = train_model("random_forest", test_size=0.2)
        assert "accuracy" in result
        assert result["accuracy"] > 0.85
        assert "confusion_matrix" in result

    def test_logistic_regression(self):
        load_dataset("iris")
        result = train_model("logistic_regression")
        assert result["accuracy"] > 0.85

    def test_unknown_model(self):
        load_dataset("iris")
        result = train_model("svm_model")
        assert "error" in result


# ── predict ───────────────────────────────────────────────────────────────────
class TestPredict:
    def test_without_model(self):
        load_dataset("iris")
        result = predict([5.1, 3.5, 1.4, 0.2])
        assert "error" in result

    def test_after_training(self):
        load_dataset("iris")
        train_model("random_forest")
        result = predict([5.1, 3.5, 1.4, 0.2])
        assert "predicted_class" in result
        assert result["predicted_class"] == "setosa"

    def test_wrong_feature_count(self):
        load_dataset("iris")
        train_model("random_forest")
        result = predict([5.1, 3.5])   # only 2 features, need 4
        assert "error" in result

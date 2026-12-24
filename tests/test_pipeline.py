"""Tests for the leakage-free AWE-WQI classification pipeline."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import water_ml


def test_classify_wqi_boundaries():
    assert water_ml.classify_wqi(0) == "Excellent"
    assert water_ml.classify_wqi(25) == "Excellent"
    assert water_ml.classify_wqi(25.01) == "Good"
    assert water_ml.classify_wqi(50) == "Good"
    assert water_ml.classify_wqi(50.01) == "Moderate"
    assert water_ml.classify_wqi(75) == "Moderate"
    assert water_ml.classify_wqi(75.01) == "Poor"
    assert water_ml.classify_wqi(100) == "Poor"
    assert water_ml.classify_wqi(100.01) == "Very Poor"


def test_compute_awe_weights_normalization():
    weights = water_ml.compute_awe_weights({"A": 0.8, "B": 0.6, "C": 0.9, "D": 0.7})
    assert pytest.approx(sum(weights.values()), abs=1e-9) == 1.0
    assert weights["C"] > weights["A"] > weights["D"] > weights["B"]

    zero_weights = water_ml.compute_awe_weights({"A": 0.0, "B": 0.0})
    assert zero_weights == {"A": 0.5, "B": 0.5}


def test_load_dataset_preserves_nans_for_in_pipeline_imputation(tmp_path: Path):
    src = pd.read_csv(water_ml.DEFAULT_DATA_PATH).head(20).copy()
    src.loc[0, "pH"] = np.nan
    csv_path = tmp_path / "sample.csv"
    src.to_csv(csv_path, index=False)

    X, y, le = water_ml.load_dataset(csv_path)
    assert pd.isna(X.loc[0, "pH"])
    assert len(y) == 20
    assert len(le.classes_) >= 1


def test_build_pipeline_handles_nans_without_leakage():
    X, y, _ = water_ml.load_dataset(water_ml.DEFAULT_DATA_PATH)
    X_mod = X.copy()
    X_mod.iloc[0, 0] = np.nan

    pipe = water_ml.build_pipeline("Random Forest", use_smote=True)
    step_names = [name for name, _ in pipe.steps]
    assert step_names == ["imputer", "selector", "scaler", "smote", "model"]

    pipe.fit(X_mod.iloc[:200], y[:200])
    preds = pipe.predict(X_mod.iloc[200:])
    assert len(preds) == len(y[200:])


def test_end_to_end_pipeline(tmp_path: Path):
    summary = water_ml.run_pipeline(
        data_path=water_ml.DEFAULT_DATA_PATH,
        output_dir=tmp_path,
        show_plots=False,
    )

    assert set(summary["awe_weights"].keys()) == set(water_ml.MODEL_NAMES)
    assert pytest.approx(sum(summary["awe_weights"].values()), abs=1e-9) == 1.0
    assert 0.0 <= summary["awe_results"]["accuracy"] <= 1.0
    assert 0.0 <= summary["awe_results"]["f1_weighted"] <= 1.0

    for fname in [
        "confusion_matrix.png",
        "feature_importance.png",
        "roc_curve.png",
        "metrics_summary.json",
    ]:
        assert (tmp_path / fname).exists()

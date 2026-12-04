"""Tests for the baseline point-estimate bond valuation model."""

import numpy as np

from src.model import FEATURE_COLUMNS, split_dataset, load_or_generate_bonds, train_and_evaluate


def test_predictions_are_finite_and_match_input_length(tmp_path) -> None:
    """Model predictions must be finite and have the same length as the input DataFrame."""
    data_path = tmp_path / "bonds.csv"
    metrics_path = tmp_path / "metrics.json"

    model, _ = train_and_evaluate(data_path=data_path, metrics_path=metrics_path, seed=42)
    df = load_or_generate_bonds(data_path=data_path, seed=42)
    splits = split_dataset(df, seed=42)

    test_preds = model.predict(splits.X_test)
    illiquid_preds = model.predict(splits.X_illiquid)

    assert len(test_preds) == len(splits.X_test)
    assert len(illiquid_preds) == len(splits.X_illiquid)
    assert np.isfinite(test_preds).all()
    assert np.isfinite(illiquid_preds).all()


def test_same_seed_produces_identical_metrics(tmp_path) -> None:
    """Training with the same seed must yield identical evaluation metrics."""
    data_path = tmp_path / "bonds.csv"
    _, metrics_first = train_and_evaluate(
        data_path=data_path, metrics_path=tmp_path / "m1.json", seed=42
    )
    _, metrics_second = train_and_evaluate(
        data_path=data_path, metrics_path=tmp_path / "m2.json", seed=42
    )

    assert metrics_first == metrics_second
    assert FEATURE_COLUMNS == ["maturity", "coupon_rate", "issue_size", "rating", "sector"]

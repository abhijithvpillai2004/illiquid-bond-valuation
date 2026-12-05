"""Edge-case and failure-mode tests for bond pricing, modeling, and conformal intervals."""

import math

import numpy as np
import pandas as pd
import pytest

from src.conformal import (
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.generator import get_discount_rate, nelson_siegel_rate, price_fixed_rate_bond
from src.model import build_baseline_pipeline, load_or_generate_bonds, split_dataset
from src.mondrian import compute_rating_quantiles, predict_mondrian_intervals


def _fit_seed_42(tmp_path):
    """Helper returning (model, splits) for seed 42 in a temporary directory."""
    df = load_or_generate_bonds(data_path=tmp_path / "bonds.csv", seed=42)
    splits = split_dataset(df, seed=42)
    model = build_baseline_pipeline(seed=42)
    model.fit(splits.X_train, splits.y_train)
    return model, splits


def test_unseen_rating_predicts_finitely_and_falls_back_to_global_quantile(tmp_path) -> None:
    """A rating unseen in training must still yield finite predictions and use global_q."""
    model, splits = _fit_seed_42(tmp_path)
    residuals = compute_calibration_residuals(splits.y_cal, model.predict(splits.X_cal))
    global_q, rating_q_info = compute_rating_quantiles(
        splits.X_cal["rating"], residuals, alpha=0.1
    )

    unseen_bond = splits.X_test.iloc[[0]].copy()
    unseen_bond["rating"] = "CCC"

    y_hat = model.predict(unseen_bond)
    assert np.isfinite(y_hat).all()

    lower, upper = predict_mondrian_intervals(
        y_hat, unseen_bond["rating"], rating_q_info, global_q
    )
    assert len(lower) == 1
    assert (upper[0] - lower[0]) == pytest.approx(2.0 * global_q, abs=1e-12)


@pytest.mark.parametrize(
    ("column", "missing_value"),
    [
        ("maturity", np.nan),
        ("coupon_rate", np.nan),
        ("issue_size", np.nan),
        ("rating", None),
        ("sector", np.nan),
    ],
)
def test_missing_feature_values_raise_clear_error(tmp_path, column: str, missing_value) -> None:
    """Missing or NaN feature values must raise a clear ValueError rather than silently predicting."""
    model, splits = _fit_seed_42(tmp_path)
    row = splits.X_test.iloc[[0]].copy()
    row[column] = missing_value

    with pytest.raises(ValueError):
        model.predict(row)


def test_empty_and_tiny_calibration_sets() -> None:
    """Empty residuals raise ValueError; tiny calibration sets trigger inf / global fallback."""
    with pytest.raises(ValueError, match="empty"):
        compute_conformal_quantile(np.array([]), alpha=0.1)

    tiny_residuals = np.array([0.2, 0.4, 0.6, 0.8, 1.0])
    q_tiny, level_tiny = compute_conformal_quantile(tiny_residuals, alpha=0.05)
    assert math.isinf(q_tiny)
    assert level_tiny > 1.0

    cal_ratings = pd.Series(["AAA"] * 30 + ["BB"] * 5)
    residuals = np.linspace(0.1, 1.0, 35)
    global_q, per_rating = compute_rating_quantiles(
        cal_ratings, residuals, alpha=0.05, ratings=["AAA", "BB"]
    )
    assert per_rating["BB"]["fallback"] is True
    assert per_rating["BB"]["q"] == global_q


@pytest.mark.parametrize("bad_alpha", [-0.1, 0.0, 1.0, 1.5])
def test_alpha_outside_unit_interval_raises_value_error(bad_alpha: float) -> None:
    """alpha outside (0, 1) must raise a clear ValueError."""
    residuals = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    with pytest.raises(ValueError, match="alpha"):
        compute_conformal_quantile(residuals, alpha=bad_alpha)


def test_single_bond_input(tmp_path) -> None:
    """A single-row DataFrame produces length-1 finite predictions and valid intervals."""
    model, splits = _fit_seed_42(tmp_path)
    residuals = compute_calibration_residuals(splits.y_cal, model.predict(splits.X_cal))
    global_q, rating_q_info = compute_rating_quantiles(
        splits.X_cal["rating"], residuals, alpha=0.1
    )

    single = splits.X_test.iloc[[0]]
    y_hat = model.predict(single)
    assert y_hat.shape == (1,)
    assert np.isfinite(y_hat).all()

    g_low, g_high = predict_intervals(y_hat, global_q)
    m_low, m_high = predict_mondrian_intervals(
        y_hat, single["rating"], rating_q_info, global_q
    )
    assert len(g_low) == len(g_high) == 1
    assert len(m_low) == len(m_high) == 1
    assert g_low[0] <= y_hat[0] <= g_high[0]
    assert m_low[0] <= y_hat[0] <= m_high[0]


@pytest.mark.parametrize("maturity", [1, 10])
def test_maturity_extremes_1_and_10(tmp_path, maturity: int) -> None:
    """Pricing and model prediction work cleanly at maturity extremes 1 and 10."""
    rf = nelson_siegel_rate(float(maturity))
    disc = get_discount_rate(float(maturity), "BBB")
    price = price_fixed_rate_bond(maturity=maturity, coupon_rate=0.07, discount_rate=disc)
    assert np.isfinite(rf) and rf > 0.0
    assert np.isfinite(price) and price > 0.0

    model, _ = _fit_seed_42(tmp_path)
    sample = pd.DataFrame(
        [
            {
                "maturity": maturity,
                "coupon_rate": 0.07,
                "issue_size": 500.0,
                "rating": "BBB",
                "sector": "Energy",
            }
        ]
    )
    pred = model.predict(sample)
    assert np.isfinite(pred).all() and pred[0] > 0.0


@pytest.mark.parametrize(("maturity", "rate"), [(1, 0.05), (5, 0.065), (10, 0.09)])
def test_coupon_equal_to_discount_rate_prices_at_100(maturity: int, rate: float) -> None:
    """Coupon rate equal to discount rate must price at exactly 100."""
    assert price_fixed_rate_bond(maturity, rate, rate) == pytest.approx(100.0, abs=1e-9)


def test_same_seed_gives_identical_intervals(tmp_path) -> None:
    """Two independent runs with the same seed produce identical global and Mondrian intervals."""
    results = []
    for idx in range(2):
        model, splits = _fit_seed_42(tmp_path / f"run_{idx}")
        residuals = compute_calibration_residuals(splits.y_cal, model.predict(splits.X_cal))
        global_q, rating_q_info = compute_rating_quantiles(
            splits.X_cal["rating"], residuals, alpha=0.1
        )
        y_hat = model.predict(splits.X_test)
        g_low, g_high = predict_intervals(y_hat, global_q)
        m_low, m_high = predict_mondrian_intervals(
            y_hat, splits.X_test["rating"], rating_q_info, global_q
        )
        results.append((g_low, g_high, m_low, m_high))

    for arr1, arr2 in zip(results[0], results[1]):
        np.testing.assert_array_equal(arr1, arr2)

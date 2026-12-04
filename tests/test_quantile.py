"""Tests for explicit finite-sample conformal order-statistic quantiles."""

import math

import numpy as np
import pandas as pd

from src.conformal import compute_conformal_quantile
from src.mondrian import compute_rating_quantiles


def test_order_statistic_1_to_10_alpha_0_2() -> None:
    """Residuals 1..10 at alpha=0.2 must give k=ceil(11*0.8)=9 -> exactly 9."""
    residuals = np.arange(1, 11, dtype=float)[::-1]
    q, level = compute_conformal_quantile(residuals, alpha=0.2)
    assert q == 9.0
    assert level == 9 / 10


def test_order_statistic_1_to_100_alpha_0_1() -> None:
    """Residuals 1..100 at alpha=0.1 must give k=ceil(101*0.9)=91 -> exactly 91."""
    residuals = np.arange(1, 101, dtype=float)
    q, level = compute_conformal_quantile(residuals, alpha=0.1)
    assert q == 91.0
    assert level == 91 / 100


def test_k_greater_than_n_triggers_fallback() -> None:
    """When k > n, conformal.py returns math.inf and mondrian.py falls back to global_q."""
    small_residuals = np.arange(1, 11, dtype=float)
    q_inf, level = compute_conformal_quantile(small_residuals, alpha=0.05)
    assert math.isinf(q_inf)
    assert level == 11 / 10

    cal_ratings = pd.Series(["AAA"] * 30 + ["BB"] * 10)
    residuals = np.arange(1, 41, dtype=float)
    global_q, per_rating = compute_rating_quantiles(
        cal_ratings, residuals, alpha=0.05, ratings=["AAA", "BB"]
    )
    assert per_rating["AAA"]["fallback"] is False
    assert per_rating["BB"]["fallback"] is True
    assert per_rating["BB"]["q"] == global_q

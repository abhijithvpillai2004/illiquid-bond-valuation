"""Tests for rating-conditional (Mondrian) split conformal prediction."""

import numpy as np
import pandas as pd

from src.conformal import ALPHAS
from src.evaluate import RATING_ORDER
from src.mondrian import (
    compute_rating_quantiles,
    evaluate_seed_mondrian,
    run_mondrian_comparison,
)


def test_mondrian_same_seeds_identical_results(tmp_path) -> None:
    """Running Mondrian comparison with the same seeds yields identical results."""
    first = run_mondrian_comparison(
        n_seeds=2, n_samples=400, output_path=tmp_path / "m1.json"
    )
    second = run_mondrian_comparison(
        n_seeds=2, n_samples=400, output_path=tmp_path / "m2.json"
    )

    assert first == second


def test_mondrian_quantiles_finite_and_wider_at_higher_confidence() -> None:
    """Per-rating quantiles must be finite and non-decreasing as confidence increases."""
    single = evaluate_seed_mondrian(seed=42, n_samples=2000)

    for rating in RATING_ORDER:
        qs = []
        for alpha in ALPHAS:
            q_r = single["levels"][str(alpha)]["rating_quantiles"][rating]["q"]
            assert np.isfinite(q_r)
            qs.append(q_r)

        assert all(q_low <= q_high for q_low, q_high in zip(qs, qs[1:]))
        assert qs[-1] > qs[0]


def test_mondrian_falls_back_to_global_when_group_too_small() -> None:
    """Ratings with too few calibration samples for level <= 1 must fall back to global_q."""
    cal_ratings = pd.Series(["AAA"] * 30 + ["BB"] * 5)
    residuals = np.linspace(0.1, 1.0, 35)

    global_q, per_rating = compute_rating_quantiles(
        cal_ratings, residuals, alpha=0.05, ratings=["AAA", "BB"]
    )

    assert per_rating["AAA"]["fallback"] is False
    assert np.isfinite(per_rating["AAA"]["q"])

    assert per_rating["BB"]["fallback"] is True
    assert per_rating["BB"]["q"] == global_q

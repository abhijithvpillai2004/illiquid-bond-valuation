"""Tests for multi-seed baseline model MAE comparison."""

import numpy as np

from src.baselines import MODEL_NAMES, run_baseline_comparison


def test_baselines_reproducibility_and_positive_finite_mae(tmp_path) -> None:
    """Same seeds must produce identical outputs and all MAE values must be finite and positive."""
    first = run_baseline_comparison(
        n_seeds=3, n_samples=300, output_path=tmp_path / "b1.json"
    )
    second = run_baseline_comparison(
        n_seeds=3, n_samples=300, output_path=tmp_path / "b2.json"
    )

    assert first == second
    assert len(first["per_seed"]) == 3

    for entry in first["per_seed"]:
        for name in MODEL_NAMES:
            mae = entry["mae"][name]
            assert np.isfinite(mae)
            assert mae > 0.0

    for name in MODEL_NAMES:
        mean_mae = first["summary"][name]["mean_mae"]
        std_mae = first["summary"][name]["std_mae"]
        assert np.isfinite(mean_mae) and mean_mae > 0.0
        assert np.isfinite(std_mae) and std_mae >= 0.0

"""Tests for multi-seed conformal coverage stability evaluation."""

from src.conformal import ALPHAS
from src.multiseed import run_multiseed_study


def test_multiseed_reproducibility_coverage_bounds_and_entry_count(tmp_path) -> None:
    """Same seeds give identical summary/per-seed outputs, valid coverages, and one entry per seed."""
    n_seeds = 3
    first = run_multiseed_study(
        n_seeds=n_seeds, n_samples=300, output_path=tmp_path / "m1.json"
    )
    second = run_multiseed_study(
        n_seeds=n_seeds, n_samples=300, output_path=tmp_path / "m2.json"
    )

    assert first["per_seed"] == second["per_seed"]
    assert first["summary"] == second["summary"]

    assert len(first["per_seed"]) == n_seeds
    assert [entry["seed"] for entry in first["per_seed"]] == list(range(n_seeds))

    for entry in first["per_seed"]:
        for alpha in ALPHAS:
            for split_name in ("test", "illiquid_holdout"):
                cov = entry["levels"][str(alpha)][split_name]["coverage"]
                assert 0.0 <= cov <= 1.0

    for alpha in ALPHAS:
        for split_name in ("test", "illiquid_holdout"):
            stats = first["summary"][str(alpha)][split_name]
            assert 0.0 <= stats["min_coverage"] <= stats["mean_coverage"] <= stats["max_coverage"] <= 1.0

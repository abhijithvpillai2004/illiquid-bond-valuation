"""Tests for market-stress conformal interval evaluation."""

import numpy as np

from src.mondrian import run_mondrian_comparison
from src.stress import STRESS_ALPHAS, run_stress_study


def test_stress_base_scenario_reproduces_base_coverage_and_reproducibility(tmp_path) -> None:
    """Multiplier 1.0 + shift 0 reproduces base coverage; same seeds give identical results."""
    n_seeds = 2
    n_samples = 600
    base_name = "spread_1.00_shift_0.000"

    stress_first = run_stress_study(
        n_seeds=n_seeds,
        n_samples=n_samples,
        output_path=tmp_path / "s1.json",
    )
    stress_second = run_stress_study(
        n_seeds=n_seeds,
        n_samples=n_samples,
        output_path=tmp_path / "s2.json",
    )

    assert stress_first["summary"] == stress_second["summary"]
    assert stress_first["per_seed"] == stress_second["per_seed"]

    mondrian_ref = run_mondrian_comparison(
        n_seeds=n_seeds,
        n_samples=n_samples,
        alphas=STRESS_ALPHAS,
        output_path=tmp_path / "m.json",
    )

    base_summary = stress_first["summary"][base_name]["by_alpha"]
    for alpha in STRESS_ALPHAS:
        a_key = str(alpha)
        for method in ("global", "mondrian"):
            stress_stats = base_summary[a_key][method]["base_calibrated"]
            ref_stats = mondrian_ref["summary"][a_key][method]["test"]["overall"]
            assert stress_stats["mean_coverage"] == ref_stats["mean_coverage"]
            assert stress_stats["min_coverage"] == ref_stats["min_coverage"]
            assert stress_stats["mean_width"] == ref_stats["mean_width"]


def test_stress_coverages_in_unit_interval_and_recalibrated_widths_finite(tmp_path) -> None:
    """All coverages lie in [0, 1] and all recalibrated interval widths are finite and positive."""
    report = run_stress_study(
        n_seeds=2,
        n_samples=600,
        output_path=tmp_path / "s.json",
    )

    for scenario_data in report["summary"].values():
        assert np.isfinite(scenario_data["mean_mae"])
        assert scenario_data["mean_mae"] > 0.0
        for a_key in (str(a) for a in STRESS_ALPHAS):
            for method in ("global", "mondrian"):
                for variant in ("base_calibrated", "recalibrated"):
                    stats = scenario_data["by_alpha"][a_key][method][variant]
                    assert 0.0 <= stats["min_coverage"] <= stats["mean_coverage"] <= 1.0
                    assert np.isfinite(stats["mean_width"])
                    assert stats["mean_width"] > 0.0

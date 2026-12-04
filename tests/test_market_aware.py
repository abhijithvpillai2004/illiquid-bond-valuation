"""Tests for market-aware valuation with snapshot features."""

from src.market_aware import (
    EVAL_ALPHAS,
    MARKET_AWARE_FEATURES,
    MARKET_FEATURES,
    generate_multi_market_dataset,
    run_market_aware_study,
    split_by_snapshot,
)


def test_snapshot_splitting_and_market_feature_invariance() -> None:
    """Snapshots must not leak across splits, and market features are constant per snapshot."""
    df = generate_multi_market_dataset(n_snapshots=15, bonds_per_snapshot=30, seed=42)
    splits = split_by_snapshot(df, seed=42)

    train_snaps = set(splits.train_df["snapshot_id"].unique())
    cal_snaps = set(splits.cal_df["snapshot_id"].unique())
    test_snaps = set(splits.test_df["snapshot_id"].unique())

    assert train_snaps.isdisjoint(cal_snaps)
    assert train_snaps.isdisjoint(test_snaps)
    assert cal_snaps.isdisjoint(test_snaps)
    assert train_snaps | cal_snaps | test_snaps == set(df["snapshot_id"].unique())

    for feat in MARKET_FEATURES:
        per_snap_unique = df.groupby("snapshot_id")[feat].nunique()
        assert (per_snap_unique == 1).all()
        assert df[feat].nunique() > 1

    assert "spread_multiplier" not in MARKET_AWARE_FEATURES
    assert "curve_shift" not in MARKET_AWARE_FEATURES


def test_market_aware_reproducibility_and_coverage_bounds(tmp_path) -> None:
    """Same seeds yield identical results and all coverages lie in [0, 1]."""
    first = run_market_aware_study(
        n_seeds=2,
        n_snapshots=15,
        bonds_per_snapshot=30,
        output_path=tmp_path / "ma1.json",
    )
    second = run_market_aware_study(
        n_seeds=2,
        n_snapshots=15,
        bonds_per_snapshot=30,
        output_path=tmp_path / "ma2.json",
    )

    assert first["summary"] == second["summary"]
    assert first["per_seed"] == second["per_seed"]

    for regime_data in first["summary"].values():
        for model_name in ("market_aware", "market_blind"):
            for alpha in EVAL_ALPHAS:
                for method in ("global", "mondrian"):
                    stats = regime_data[model_name]["by_alpha"][str(alpha)][method]
                    assert 0.0 <= stats["min_coverage"] <= stats["mean_coverage"] <= 1.0

"""Tests for synthetic fixed-income dataset generation and bond pricing."""

import pandas as pd
import pytest

from src.generator import (
    RATING_SPREADS,
    SECTORS,
    generate_bond_dataset,
    price_fixed_rate_bond,
)


@pytest.mark.parametrize(
    ("maturity", "rate"),
    [
        (1, 0.045),
        (5, 0.06),
        (10, 0.0825),
    ],
)
def test_par_bond_prices_at_100(maturity: int, rate: float) -> None:
    """A bond with coupon rate equal to discount rate must price at par (100)."""
    price = price_fixed_rate_bond(maturity=maturity, coupon_rate=rate, discount_rate=rate)
    assert price == pytest.approx(100.0, abs=1e-9)


def test_same_seed_produces_identical_dataframe(tmp_path) -> None:
    """Calling generate_bond_dataset with the same seed yields identical DataFrames."""
    df_first = generate_bond_dataset(n_samples=200, seed=123, output_path=tmp_path / "b1.csv")
    df_second = generate_bond_dataset(n_samples=200, seed=123, output_path=tmp_path / "b2.csv")
    pd.testing.assert_frame_equal(df_first, df_second)


def test_generated_fields_and_prices_within_bounds(tmp_path) -> None:
    """All generated bond prices are positive and all fields lie within stated ranges."""
    df = generate_bond_dataset(n_samples=500, seed=42, output_path=tmp_path / "bonds.csv")

    assert len(df) == 500
    assert (df["true_price"] > 0).all()
    assert df["maturity"].between(1, 10).all()
    assert df["coupon_rate"].between(0.03, 0.14).all()
    assert df["issue_size"].between(50.0, 2000.0).all()
    assert set(df["rating"].unique()).issubset(set(RATING_SPREADS.keys()))
    assert set(df["sector"].unique()).issubset(set(SECTORS))

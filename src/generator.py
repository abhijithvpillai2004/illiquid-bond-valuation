"""Synthetic fixed-income dataset generator for illiquid bond valuation."""

from pathlib import Path
import numpy as np
import pandas as pd

FACE_VALUE = 100.0

# Fixed Nelson-Siegel yield curve parameters (rates in decimal form)
NELSON_SIEGEL_PARAMS = {
    "beta0": 0.065,
    "beta1": -0.025,
    "beta2": 0.015,
    "tau": 2.0,
}

# Credit spreads (in decimal form) added to the risk-free rate by rating
RATING_SPREADS: dict[str, float] = {
    "AAA": 0.0040,
    "AA": 0.0085,
    "A": 0.0145,
    "BBB": 0.0240,
    "BB": 0.0420,
}

RATING_WEIGHTS = [0.15, 0.25, 0.30, 0.20, 0.10]

SECTORS = (
    "Financials",
    "Infrastructure",
    "Energy",
    "Manufacturing",
    "Telecom",
    "Utilities",
)


def nelson_siegel_rate(
    maturity: float,
    beta0: float = NELSON_SIEGEL_PARAMS["beta0"],
    beta1: float = NELSON_SIEGEL_PARAMS["beta1"],
    beta2: float = NELSON_SIEGEL_PARAMS["beta2"],
    tau: float = NELSON_SIEGEL_PARAMS["tau"],
) -> float:
    """Compute the Nelson-Siegel risk-free spot rate for a given maturity in years."""
    if maturity <= 0:
        raise ValueError(f"Maturity must be positive, got {maturity}")
    if tau <= 0:
        raise ValueError(f"Decay parameter tau must be positive, got {tau}")

    x = maturity / tau
    factor1 = (1.0 - np.exp(-x)) / x
    factor2 = factor1 - np.exp(-x)
    return float(beta0 + beta1 * factor1 + beta2 * factor2)


def get_discount_rate(
    maturity: float,
    rating: str,
    spread_multiplier: float = 1.0,
    curve_shift: float = 0.0,
) -> float:
    """Return the bond discount rate as shifted risk-free rate plus scaled credit spread."""
    if rating not in RATING_SPREADS:
        raise ValueError(f"Unsupported rating '{rating}'. Expected one of {list(RATING_SPREADS)}")
    if spread_multiplier == 1.0 and curve_shift == 0.0:
        return nelson_siegel_rate(maturity) + RATING_SPREADS[rating]
    return (nelson_siegel_rate(maturity) + curve_shift) + spread_multiplier * RATING_SPREADS[rating]


def price_fixed_rate_bond(
    maturity: int,
    coupon_rate: float,
    discount_rate: float,
    face_value: float = FACE_VALUE,
) -> float:
    """Price an annual-coupon bond by discounting all cash flows at discount_rate."""
    if maturity < 1:
        raise ValueError(f"Maturity must be >= 1 year, got {maturity}")
    if discount_rate <= -1.0:
        raise ValueError(f"Discount rate must be > -1.0, got {discount_rate}")

    periods = np.arange(1, maturity + 1, dtype=float)
    cash_flows = np.full(maturity, face_value * coupon_rate, dtype=float)
    cash_flows[-1] += face_value
    discount_factors = (1.0 + discount_rate) ** periods
    return float(np.sum(cash_flows / discount_factors))


def generate_bond_dataset(
    n_samples: int = 2000,
    seed: int = 42,
    output_path: str | Path = "data/bonds.csv",
    spread_multiplier: float = 1.0,
    curve_shift: float = 0.0,
) -> pd.DataFrame:
    """Generate a reproducible synthetic bond dataset and save it to CSV."""
    if n_samples < 1:
        raise ValueError(f"n_samples must be >= 1, got {n_samples}")
    if spread_multiplier < 0.0:
        raise ValueError(f"spread_multiplier must be >= 0.0, got {spread_multiplier}")

    rng = np.random.default_rng(seed)
    ratings = list(RATING_SPREADS.keys())

    maturities = rng.integers(1, 11, size=n_samples)
    sampled_ratings = rng.choice(ratings, size=n_samples, p=RATING_WEIGHTS)
    sampled_sectors = rng.choice(SECTORS, size=n_samples)
    issue_sizes = np.round(np.exp(rng.uniform(np.log(50.0), np.log(2000.0), size=n_samples)), 2)

    coupon_rates = np.empty(n_samples, dtype=float)
    true_prices = np.empty(n_samples, dtype=float)

    for i in range(n_samples):
        mat = int(maturities[i])
        rating = str(sampled_ratings[i])
        base_rate = get_discount_rate(mat, rating)

        # Sample coupons near the base discount rate with realistic dispersion
        coupon = float(np.clip(base_rate + rng.normal(0.0, 0.012), 0.03, 0.14))
        coupon_rates[i] = round(coupon, 4)

        disc_rate = get_discount_rate(
            mat,
            rating,
            spread_multiplier=spread_multiplier,
            curve_shift=curve_shift,
        )
        true_prices[i] = round(price_fixed_rate_bond(mat, coupon_rates[i], disc_rate), 4)

    observed_prices = np.round(true_prices + rng.normal(0.0, 0.3, size=n_samples), 4)
    illiquid_cutoff = np.quantile(issue_sizes, 0.15)
    observed_prices[issue_sizes <= illiquid_cutoff] = np.nan

    df = pd.DataFrame(
        {
            "maturity": maturities,
            "coupon_rate": coupon_rates,
            "rating": sampled_ratings,
            "sector": sampled_sectors,
            "issue_size": issue_sizes,
            "true_price": true_prices,
            "observed_price": observed_prices,
        }
    )

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    dataset = generate_bond_dataset()
    print(f"Generated {len(dataset)} bonds -> data/bonds.csv")

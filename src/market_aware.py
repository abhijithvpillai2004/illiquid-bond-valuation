"""Market-aware valuation with macro snapshot features vs. market-blind baseline."""

import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.conformal import (
    compute_calibration_residuals,
    compute_conformal_quantile,
    predict_intervals,
)
from src.evaluate import compute_coverage_stats
from src.generator import RATING_SPREADS, generate_bond_dataset, nelson_siegel_rate
from src.model import (
    CATEGORICAL_FEATURES,
    EVAL_TARGET_COLUMN,
    FEATURE_COLUMNS,
    NUMERIC_FEATURES,
    TRAIN_TARGET_COLUMN,
    build_baseline_pipeline,
    split_dataset,
    validate_no_missing_features,
)
from src.mondrian import compute_rating_quantiles, predict_mondrian_intervals

MARKET_FEATURES: list[str] = ["rf_2y", "rf_5y", "rf_10y", "mean_spread"]
MARKET_AWARE_NUMERIC_FEATURES: list[str] = NUMERIC_FEATURES + MARKET_FEATURES
MARKET_AWARE_FEATURES: list[str] = MARKET_AWARE_NUMERIC_FEATURES + CATEGORICAL_FEATURES

EVAL_ALPHAS: tuple[float, ...] = (0.1, 0.05)

JUST_OUTSIDE_SPECS: tuple[tuple[float, float], ...] = (
    (1.8, -0.0125),
    (1.8, 0.0125),
)
FAR_OUTSIDE_SPECS: tuple[tuple[float, float], ...] = (
    (2.0, -0.02),
    (2.0, 0.02),
    (2.5, -0.02),
    (2.5, 0.02),
)


@dataclass(frozen=True)
class SnapshotSplits:
    """Train, calibration, and test splits partitioned strictly by snapshot_id."""

    train_df: pd.DataFrame
    cal_df: pd.DataFrame
    test_df: pd.DataFrame


def compute_snapshot_market_features(
    spread_multiplier: float,
    curve_shift: float,
) -> dict[str, float]:
    """Compute observable yield-curve rates (2y, 5y, 10y) and mean rating spread for a snapshot."""
    mean_spread = float(
        np.mean([spread * spread_multiplier for spread in RATING_SPREADS.values()])
    )
    return {
        "rf_2y": nelson_siegel_rate(2.0) + curve_shift,
        "rf_5y": nelson_siegel_rate(5.0) + curve_shift,
        "rf_10y": nelson_siegel_rate(10.0) + curve_shift,
        "mean_spread": mean_spread,
    }


def _generate_snapshot_df(
    snapshot_id: int,
    n_bonds: int,
    bond_seed: int,
    spread_multiplier: float,
    curve_shift: float,
) -> pd.DataFrame:
    """Generate bonds for one market snapshot and attach observable market features."""
    with tempfile.TemporaryDirectory() as tmpdir:
        df = generate_bond_dataset(
            n_samples=n_bonds,
            seed=bond_seed,
            output_path=Path(tmpdir) / "bonds.csv",
            spread_multiplier=spread_multiplier,
            curve_shift=curve_shift,
        )
    df["snapshot_id"] = snapshot_id
    for feat_name, value in compute_snapshot_market_features(
        spread_multiplier, curve_shift
    ).items():
        df[feat_name] = value
    return df


def generate_multi_market_dataset(
    n_snapshots: int = 40,
    bonds_per_snapshot: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate M market snapshots with Uniform(0.8, 1.6) spread mult and Uniform(-0.01, 0.01) shift."""
    if n_snapshots < 3:
        raise ValueError(f"n_snapshots must be >= 3 to split train/cal/test, got {n_snapshots}")

    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    for snap_id in range(n_snapshots):
        spread_mult = float(rng.uniform(0.8, 1.6))
        curve_shift = float(rng.uniform(-0.01, 0.01))
        bond_seed = int(rng.integers(0, 2**31 - 1))
        frames.append(
            _generate_snapshot_df(
                snapshot_id=snap_id,
                n_bonds=bonds_per_snapshot,
                bond_seed=bond_seed,
                spread_multiplier=spread_mult,
                curve_shift=curve_shift,
            )
        )
    return pd.concat(frames, ignore_index=True)


def generate_fixed_regime_snapshots(
    specs: tuple[tuple[float, float], ...],
    snapshots_per_spec: int,
    bonds_per_snapshot: int,
    seed: int,
) -> pd.DataFrame:
    """Generate test snapshots from fixed out-of-range (spread_multiplier, curve_shift) regimes."""
    rng = np.random.default_rng(seed)
    frames: list[pd.DataFrame] = []
    snap_id = 0
    for spread_mult, curve_shift in specs:
        for _ in range(snapshots_per_spec):
            bond_seed = int(rng.integers(0, 2**31 - 1))
            frames.append(
                _generate_snapshot_df(
                    snapshot_id=snap_id,
                    n_bonds=bonds_per_snapshot,
                    bond_seed=bond_seed,
                    spread_multiplier=spread_mult,
                    curve_shift=curve_shift,
                )
            )
            snap_id += 1
    return pd.concat(frames, ignore_index=True)


def split_by_snapshot(
    df: pd.DataFrame,
    seed: int = 42,
    cal_fraction: float = 0.20,
    test_fraction: float = 0.20,
) -> SnapshotSplits:
    """Partition dataset by snapshot_id so no snapshot appears in more than one split."""
    snapshot_ids = np.sort(df["snapshot_id"].unique())
    holdout_frac = cal_fraction + test_fraction
    train_ids, temp_ids = train_test_split(
        snapshot_ids, test_size=holdout_frac, random_state=seed
    )
    rel_test = test_fraction / holdout_frac
    cal_ids, test_ids = train_test_split(
        temp_ids, test_size=rel_test, random_state=seed
    )

    return SnapshotSplits(
        train_df=df[df["snapshot_id"].isin(train_ids)].reset_index(drop=True),
        cal_df=df[df["snapshot_id"].isin(cal_ids)].reset_index(drop=True),
        test_df=df[df["snapshot_id"].isin(test_ids)].reset_index(drop=True),
    )


def build_market_aware_pipeline(seed: int = 42) -> Pipeline:
    """Build GradientBoostingRegressor pipeline using bond features plus observable market rates."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", MARKET_AWARE_NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    regressor = GradientBoostingRegressor(
        n_estimators=200,
        learning_rate=0.05,
        max_depth=4,
        random_state=seed,
    )
    return Pipeline(
        steps=[
            ("validator", FunctionTransformer(validate_no_missing_features, validate=False)),
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def _score_model_on_regime(
    model: Pipeline,
    feature_cols: list[str],
    cal_ratings: pd.Series,
    cal_residuals: np.ndarray,
    regime_df: pd.DataFrame,
    alphas: tuple[float, ...],
) -> dict[str, object]:
    """Score MAE plus global and Mondrian conformal intervals on a test regime DataFrame."""
    y_true = regime_df[EVAL_TARGET_COLUMN]
    y_pred = model.predict(regime_df[feature_cols])
    mae = float(mean_absolute_error(y_true, y_pred))

    by_alpha: dict[str, object] = {}
    for alpha in alphas:
        global_q, _ = compute_conformal_quantile(cal_residuals, alpha)
        g_low, g_high = predict_intervals(y_pred, global_q)
        g_stats = compute_coverage_stats(y_true, g_low, g_high)

        _, rating_q_info = compute_rating_quantiles(cal_ratings, cal_residuals, alpha)
        m_low, m_high = predict_mondrian_intervals(
            y_pred, regime_df["rating"], rating_q_info, global_q
        )
        m_stats = compute_coverage_stats(y_true, m_low, m_high)

        by_alpha[str(alpha)] = {
            "global": {
                "coverage": float(g_stats["coverage"]),
                "mean_width": float(g_stats["mean_width"]),
            },
            "mondrian": {
                "coverage": float(m_stats["coverage"]),
                "mean_width": float(m_stats["mean_width"]),
            },
        }

    return {"mae": mae, "by_alpha": by_alpha}


def evaluate_seed_market_aware(
    seed: int,
    n_snapshots: int = 40,
    bonds_per_snapshot: int = 50,
    alphas: tuple[float, ...] = EVAL_ALPHAS,
) -> dict[str, object]:
    """Train market-aware and base-market-blind models for one seed and score on identical test regimes."""
    multi_df = generate_multi_market_dataset(
        n_snapshots=n_snapshots,
        bonds_per_snapshot=bonds_per_snapshot,
        seed=seed,
    )
    snap_splits = split_by_snapshot(multi_df, seed=seed)

    # Train only on traded bonds where observed_price is non-NaN; calibrate on true_price
    train_traded = snap_splits.train_df.dropna(subset=[TRAIN_TARGET_COLUMN])
    aware_model = build_market_aware_pipeline(seed=seed)
    aware_model.fit(train_traded[MARKET_AWARE_FEATURES], train_traded[TRAIN_TARGET_COLUMN])
    aware_cal_res = compute_calibration_residuals(
        snap_splits.cal_df[EVAL_TARGET_COLUMN],
        aware_model.predict(snap_splits.cal_df[MARKET_AWARE_FEATURES]),
    )

    # Old market-blind model trained and calibrated on base market only (multiplier=1.0, shift=0.0)
    with tempfile.TemporaryDirectory() as tmpdir:
        base_df = generate_bond_dataset(
            n_samples=n_snapshots * bonds_per_snapshot,
            seed=seed,
            output_path=Path(tmpdir) / "base.csv",
        )
    base_splits = split_dataset(base_df, seed=seed)
    blind_model = build_baseline_pipeline(seed=seed)
    blind_model.fit(base_splits.X_train, base_splits.y_train)
    blind_cal_res = compute_calibration_residuals(
        base_splits.y_cal,
        blind_model.predict(base_splits.X_cal),
    )

    test_regimes = {
        "in_range": snap_splits.test_df,
        "just_outside": generate_fixed_regime_snapshots(
            JUST_OUTSIDE_SPECS,
            snapshots_per_spec=4,
            bonds_per_snapshot=bonds_per_snapshot,
            seed=seed + 10_000,
        ),
        "far_outside": generate_fixed_regime_snapshots(
            FAR_OUTSIDE_SPECS,
            snapshots_per_spec=2,
            bonds_per_snapshot=bonds_per_snapshot,
            seed=seed + 20_000,
        ),
    }

    regimes_out: dict[str, object] = {}
    for regime_name, regime_df in test_regimes.items():
        regimes_out[regime_name] = {
            "market_aware": _score_model_on_regime(
                aware_model,
                MARKET_AWARE_FEATURES,
                snap_splits.cal_df["rating"],
                aware_cal_res,
                regime_df,
                alphas,
            ),
            "market_blind": _score_model_on_regime(
                blind_model,
                FEATURE_COLUMNS,
                base_splits.X_cal["rating"],
                blind_cal_res,
                regime_df,
                alphas,
            ),
        }

    return {"seed": seed, "regimes": regimes_out}


def summarize_market_aware(
    per_seed: list[dict[str, object]],
    alphas: tuple[float, ...] = EVAL_ALPHAS,
) -> dict[str, object]:
    """Aggregate MAE and conformal coverage/width across seeds for each regime and model."""
    summary: dict[str, object] = {}
    for regime_name in ("in_range", "just_outside", "far_outside"):
        regime_summary: dict[str, object] = {}
        for model_name in ("market_aware", "market_blind"):
            maes = [e["regimes"][regime_name][model_name]["mae"] for e in per_seed]
            by_alpha: dict[str, object] = {}
            for alpha in alphas:
                a_key = str(alpha)
                methods_out: dict[str, object] = {}
                for method in ("global", "mondrian"):
                    covs = [
                        e["regimes"][regime_name][model_name]["by_alpha"][a_key][method]["coverage"]
                        for e in per_seed
                    ]
                    widths = [
                        e["regimes"][regime_name][model_name]["by_alpha"][a_key][method]["mean_width"]
                        for e in per_seed
                    ]
                    methods_out[method] = {
                        "mean_coverage": float(np.mean(covs)),
                        "min_coverage": float(np.min(covs)),
                        "mean_width": float(np.mean(widths)),
                    }
                by_alpha[a_key] = methods_out
            regime_summary[model_name] = {
                "mean_mae": float(np.mean(maes)),
                "by_alpha": by_alpha,
            }
        summary[regime_name] = regime_summary
    return summary


def run_market_aware_study(
    n_seeds: int = 20,
    n_snapshots: int = 40,
    bonds_per_snapshot: int = 50,
    alphas: tuple[float, ...] = EVAL_ALPHAS,
    output_path: str | Path = "results/market_aware.json",
) -> dict[str, object]:
    """Run market-aware vs. market-blind evaluation across seeds 0..n_seeds-1."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    start = time.perf_counter()
    per_seed = [
        evaluate_seed_market_aware(
            seed=seed,
            n_snapshots=n_snapshots,
            bonds_per_snapshot=bonds_per_snapshot,
            alphas=alphas,
        )
        for seed in range(n_seeds)
    ]
    summary = summarize_market_aware(per_seed, alphas=alphas)
    runtime_seconds = float(time.perf_counter() - start)

    result: dict[str, object] = {
        "n_seeds": n_seeds,
        "n_snapshots": n_snapshots,
        "bonds_per_snapshot": bonds_per_snapshot,
        "features": MARKET_AWARE_FEATURES,
        "runtime_seconds": round(runtime_seconds, 4),
        "summary": summary,
        "per_seed": per_seed,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def format_market_aware_table(report: dict[str, object]) -> str:
    """Format one compact comparison table of market-aware vs. market-blind models."""
    header = (
        f"{'Regime':<12} | {'Model':<12} | {'MAE':>6} | {'Alpha':>5} | {'Method':<8} | "
        f"{'Mean Cov (Min)':>14} | {'Mean Width':>10}"
    )
    lines = [header, "-" * len(header)]
    for regime_name, rdata in report["summary"].items():
        for model_name in ("market_aware", "market_blind"):
            mdata = rdata[model_name]
            mae = mdata["mean_mae"]
            for a_key, methods in mdata["by_alpha"].items():
                for method in ("global", "mondrian"):
                    s = methods[method]
                    lines.append(
                        f"{regime_name:<12} | {model_name:<12} | {mae:>6.3f} | {a_key:>5} | "
                        f"{method:<8} | {s['mean_coverage']:.4f} ({s['min_coverage']:.3f}) | "
                        f"{s['mean_width']:>10.2f}"
                    )
    return "\n".join(lines)


if __name__ == "__main__":
    study = run_market_aware_study()
    print(format_market_aware_table(study))
    print(f"\nTotal runtime: {study['runtime_seconds']:.2f}s (n_seeds={study['n_seeds']})")

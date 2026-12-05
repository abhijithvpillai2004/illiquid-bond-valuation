"""Multi-seed test-set MAE comparison against simple baselines."""

import json
import tempfile
from pathlib import Path

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.generator import generate_bond_dataset
from src.model import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    build_baseline_pipeline,
    split_dataset,
    validate_no_missing_features,
)

MODEL_NAMES: tuple[str, ...] = (
    "mean_baseline",
    "linear_regression",
    "gradient_boosting",
)


def build_linear_pipeline() -> Pipeline:
    """Build a preprocessing + LinearRegression pipeline on desk-observable features."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    return Pipeline(
        steps=[
            ("validator", FunctionTransformer(validate_no_missing_features, validate=False)),
            ("preprocessor", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )


def evaluate_seed_baselines(seed: int, n_samples: int = 2000) -> dict[str, float]:
    """Compute test-set MAE against true_price for all three models on one seed."""
    with tempfile.TemporaryDirectory() as tmpdir:
        df = generate_bond_dataset(
            n_samples=n_samples,
            seed=seed,
            output_path=Path(tmpdir) / "bonds.csv",
        )

    splits = split_dataset(df, seed=seed)
    models = {
        "mean_baseline": DummyRegressor(strategy="mean"),
        "linear_regression": build_linear_pipeline(),
        "gradient_boosting": build_baseline_pipeline(seed=seed),
    }

    maes: dict[str, float] = {}
    for name, estimator in models.items():
        estimator.fit(splits.X_train, splits.y_train)
        preds = estimator.predict(splits.X_test)
        maes[name] = float(mean_absolute_error(splits.y_test, preds))
    return maes


def summarize_mae_across_seeds(per_seed: list[dict[str, object]]) -> dict[str, dict[str, float]]:
    """Compute mean and sample standard deviation of test-set MAE for each model."""
    summary: dict[str, dict[str, float]] = {}
    for name in MODEL_NAMES:
        values = np.array([entry["mae"][name] for entry in per_seed], dtype=float)
        std_val = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        summary[name] = {
            "mean_mae": float(np.mean(values)),
            "std_mae": std_val,
        }
    return summary


def run_baseline_comparison(
    n_seeds: int = 20,
    n_samples: int = 2000,
    output_path: str | Path = "results/baselines.json",
) -> dict[str, object]:
    """Compare test-set MAE across seeds 0..n_seeds-1 and save results to JSON."""
    if n_seeds < 1:
        raise ValueError(f"n_seeds must be >= 1, got {n_seeds}")

    per_seed = [
        {"seed": seed, "mae": evaluate_seed_baselines(seed=seed, n_samples=n_samples)}
        for seed in range(n_seeds)
    ]
    summary = summarize_mae_across_seeds(per_seed)

    result: dict[str, object] = {
        "n_seeds": n_seeds,
        "n_samples_per_seed": n_samples,
        "scoring_target": "true_price",
        "summary": summary,
        "per_seed": per_seed,
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    report = run_baseline_comparison()
    for model_name, stats in report["summary"].items():
        print(
            f"{model_name:<20} | mean_mae={stats['mean_mae']:.4f} | std_mae={stats['std_mae']:.4f}"
        )

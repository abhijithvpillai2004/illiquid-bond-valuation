"""Baseline point-estimate valuation model for illiquid bonds."""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

from src.generator import generate_bond_dataset

NUMERIC_FEATURES = ["maturity", "coupon_rate", "issue_size"]
CATEGORICAL_FEATURES = ["rating", "sector"]
FEATURE_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TRAIN_TARGET_COLUMN = "observed_price"
EVAL_TARGET_COLUMN = "true_price"


@dataclass(frozen=True)
class DatasetSplits:
    """Container for train, calibration, test, and illiquid holdout splits."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_cal: pd.DataFrame
    y_cal: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    X_illiquid: pd.DataFrame
    y_illiquid: pd.Series


def load_or_generate_bonds(
    data_path: str | Path = "data/bonds.csv",
    n_samples: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Load bond data from CSV, generating it first if missing or outdated."""
    path = Path(data_path)
    if path.exists():
        df = pd.read_csv(path)
        if TRAIN_TARGET_COLUMN in df.columns and EVAL_TARGET_COLUMN in df.columns:
            return df
    return generate_bond_dataset(n_samples=n_samples, seed=seed, output_path=path)


def split_dataset(
    df: pd.DataFrame,
    seed: int = 42,
    illiquid_quantile: float = 0.15,
    cal_size: float = 0.20,
    test_size: float = 0.20,
) -> DatasetSplits:
    """Hold out low-issue-size bonds as illiquid and split remaining data into train/cal/test."""
    cutoff = df["issue_size"].quantile(illiquid_quantile)
    illiquid_mask = df["issue_size"] <= cutoff

    df_liquid = df.loc[~illiquid_mask].reset_index(drop=True)
    df_illiquid = df.loc[illiquid_mask].reset_index(drop=True)

    holdout_frac = cal_size + test_size
    train_df, temp_df = train_test_split(
        df_liquid, test_size=holdout_frac, random_state=seed
    )
    relative_test_size = test_size / holdout_frac
    cal_df, test_df = train_test_split(
        temp_df, test_size=relative_test_size, random_state=seed
    )

    return DatasetSplits(
        X_train=train_df[FEATURE_COLUMNS].reset_index(drop=True),
        y_train=train_df[TRAIN_TARGET_COLUMN].reset_index(drop=True),
        X_cal=cal_df[FEATURE_COLUMNS].reset_index(drop=True),
        y_cal=cal_df[EVAL_TARGET_COLUMN].reset_index(drop=True),
        X_test=test_df[FEATURE_COLUMNS].reset_index(drop=True),
        y_test=test_df[EVAL_TARGET_COLUMN].reset_index(drop=True),
        X_illiquid=df_illiquid[FEATURE_COLUMNS].reset_index(drop=True),
        y_illiquid=df_illiquid[EVAL_TARGET_COLUMN].reset_index(drop=True),
    )


def validate_no_missing_features(X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
    """Reject missing, NaN, or None feature values with an explicit ValueError."""
    if isinstance(X, pd.DataFrame):
        missing_cols = [col for col in X.columns if X[col].isna().any()]
        if missing_cols:
            raise ValueError(
                f"Input features contain missing/NaN values in columns: {missing_cols}"
            )
        return X

    if pd.isna(X).any():
        raise ValueError("Input features contain missing/NaN values.")
    return X


def build_baseline_pipeline(seed: int = 42) -> Pipeline:
    """Build a validated preprocessing + GradientBoostingRegressor pipeline."""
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


def evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    """Compute MAE and RMSE for point-estimate bond price predictions."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(root_mean_squared_error(y_true, y_pred)),
    }


def train_and_evaluate(
    data_path: str | Path = "data/bonds.csv",
    metrics_path: str | Path = "results/baseline_metrics.json",
    seed: int = 42,
) -> tuple[Pipeline, dict[str, object]]:
    """Train the baseline model, evaluate on test and illiquid sets, and save metrics JSON."""
    df = load_or_generate_bonds(data_path=data_path, seed=seed)
    splits = split_dataset(df, seed=seed)

    model = build_baseline_pipeline(seed=seed)
    model.fit(splits.X_train, splits.y_train)

    test_preds = model.predict(splits.X_test)
    illiquid_preds = model.predict(splits.X_illiquid)

    test_metrics = evaluate_predictions(splits.y_test, test_preds)
    illiquid_metrics = evaluate_predictions(splits.y_illiquid, illiquid_preds)

    metrics: dict[str, object] = {
        "seed": seed,
        "features": FEATURE_COLUMNS,
        "split_sizes": {
            "train": len(splits.X_train),
            "calibration": len(splits.X_cal),
            "test": len(splits.X_test),
            "illiquid_holdout": len(splits.X_illiquid),
        },
        "test": test_metrics,
        "illiquid_holdout": illiquid_metrics,
    }

    out = Path(metrics_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return model, metrics


if __name__ == "__main__":
    _, summary = train_and_evaluate()
    print(json.dumps(summary, indent=2))

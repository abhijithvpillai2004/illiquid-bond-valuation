# Illiquid Bond Valuation & Uncertainty Calibration

A conformal prediction system for illiquid fixed-income valuation that produces point price estimates (`GradientBoostingRegressor` trained on noisy `observed_price` and scored against `true_price`) alongside finite-sample calibrated prediction intervals (global split conformal and rating-conditional Mondrian conformal), plus market-stress and market-aware snapshot experiments.

## Run the Pipeline

Execute the full end-to-end pipeline with a single command:

```bash
python -m src.run_all
```

This runs the base valuation, global and Mondrian conformal calibration, 20-seed stability and baseline comparisons, market-stress tests, and market-aware experiments in about 90 seconds on a standard laptop, writing JSON outputs to `results/`.

## Run Tests

```bash
pytest -v
```

## Optional (`make`)

Where `make` is installed, you can use:

```bash
make run
make test
```

## Docker

Build and run the full pipeline in a clean Python 3.11 container:

```bash
docker build -t illiquid-bond-valuation .
docker run --rm illiquid-bond-valuation
```

Verified on Docker 29.10.1 (Windows, Docker Desktop): build about 83 s, run about 45 s. Build time depends on network speed.

## Repository Layout

```text
.
├── .gitignore
├── Dockerfile
├── Makefile
├── README.md
├── SUBMISSION.md
├── pyproject.toml
├── requirements.lock
├── src/
│   ├── __init__.py
│   ├── baselines.py      # Mean, LinearRegression, GBR MAE comparison
│   ├── conformal.py      # Exact order-statistic split conformal quantiles
│   ├── evaluate.py       # Empirical coverage & rating/maturity breakdowns
│   ├── generator.py      # Nelson-Siegel synthetic bond & stress generator
│   ├── market_aware.py   # Multi-snapshot macro-feature experiment
│   ├── model.py          # Feature validator & GBR baseline pipeline
│   ├── mondrian.py       # Rating-conditional Mondrian conformal intervals
│   ├── multiseed.py      # 20-seed coverage stability evaluation
│   ├── run_all.py        # Single entry point for all stages
│   └── stress.py         # Spread-widening & curve-shift stress tests
└── tests/
    ├── __init__.py
    ├── test_baselines.py
    ├── test_conformal.py
    ├── test_edge_cases.py
    ├── test_evaluate.py
    ├── test_generator.py
    ├── test_market_aware.py
    ├── test_model.py
    ├── test_mondrian.py
    ├── test_multiseed.py
    ├── test_quantile.py
    └── test_stress.py
```

*Note: `data/` and `results/` are generated at runtime and excluded via `.gitignore`.*

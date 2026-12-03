# Yubi Engineering Campus Challenge — Problem 2: Illiquid Asset Valuation & Uncertainty Calibration

> **Status:** Repository skeleton initialized (Python 3.11). Model and test implementations pending.

## Repository Structure

```text
.
├── README.md          # Architectural execution flow and run commands
├── SUBMISSION.md      # Technical engineering write-up (800 words max)
├── Dockerfile         # Reproducible Python 3.11 container definition
├── pyproject.toml     # Exact pinned dependencies
├── src/               # Modular codebase
└── tests/             # Automated unit, edge-case, and invariant test suite
```

## Architectural Execution Flow

1. **Data & Market Curve Ingestion** *(TBD)*
2. **Feature Engineering & Domain Representations** *(TBD)*
3. **Point Valuation & Uncertainty Calibration** *(TBD)*
4. **Invariant Verification & Benchmark Reporting** *(TBD)*

## One-Command Execution

Using Docker (recommended for full reproducibility):

```bash
docker build -t yubi-illiquid-valuation . && docker run --rm yubi-illiquid-valuation
```

Local Python 3.11 environment:

```bash
pip install -e .
pytest -q
```

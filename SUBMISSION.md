<!-- Strict limit: 800 words max (excluding comments). -->

**Submission Header:** Problem 2 – Illiquid Asset Valuation & Uncertainty Calibration  
**Candidate Name:** Abhijith V Pillai  
**Institution & Roll Identifier:** VIT Chennai | 23BAI1318  
**GitHub Repository Link:** https://github.com/abhijithvpillai2004/illiquid-bond-valuation.git  
**Target Commit Hash:** [Exact 7-to-40 character SHA]  

## 1. Problem Definition
Illiquid bonds trade rarely, so a desk needs an estimated price and an honest range around it. The goal is a valuation with intervals whose confidence matches observed coverage, and evidence of when it fails.

## 2. Solution Approach with usecase
1. A user prices a bond from maturity, coupon, issue size, rating and sector.
2. A gradient boosting model returns the price.
3. Split conformal prediction adds an interval at 50, 80, 90 or 95%.
4. Rating-conditional (Mondrian) intervals widen ranges for harder ratings.
5. Stress studies show when the intervals should not be trusted.

Conformal prediction wraps any model and assumes no error distribution. Discount rate and spread are excluded from features, since using them would nearly reveal the price.

## 3. User Interface Design wherever applicable
Command line only: `python -m src.run_all` prints summary tables and writes JSON to `results/`. `pytest -v` runs the tests.

## 4. System Architecture & Technical Approach
**Data:** 2,000 synthetic annual-coupon bonds. Price is the sum of cash flows discounted at a Nelson-Siegel rate plus a rating spread. `observed_price` adds N(0, 0.3) noise.

**Splits:** the bottom 15% by issue size (300) form an illiquid holdout with no observed price. The rest is split into 1,020 train, 340 calibration and 340 test.

**Model:** scikit-learn GradientBoostingRegressor (200 trees, learning rate 0.05, depth 4) with one-hot rating and sector. It suits tabular, non-linear data. It trains on `observed_price` and is scored on `true_price`.

**Intervals:** with calibration residuals r_i = |y_i − ŷ_i|, q is the k-th smallest, k = ⌈(n+1)(1−α)⌉; the interval is ŷ ± q. If k > n, q is infinite. Mondrian computes q per rating and falls back to the global q when a group is too small. Under exchangeability, coverage is at least 1−α on average, not for every split or subgroup.

## 5. Invariants, Concurrency & Edge Conditions
Tested invariants (41 tests):
- Par bonds price at 100.
- Lower bound ≤ estimate ≤ upper bound.
- Higher confidence never narrows intervals.
- The same seed gives identical results.
- Corrupting non-training observed prices changes no coverage result.
- Market snapshots never cross splits.

Edge cases: missing values raise `ValueError`; an unseen rating gets the global quantile; empty calibration and invalid alpha are rejected; single bonds and maturities 1 and 10 work. An unseen rating or sector still returns a price without a warning.

The pipeline is single-process with no shared mutable service state. Concurrent runs would overwrite the same `results/` files.

## 6. Empirical Benchmarks & Performance Metrics
**MAE, 20 seeds:** mean predictor 3.98, linear regression 1.76, gradient boosting 0.49.

**Seed 42 global coverage:**

|Target|Test|Illiquid|Width|
|-|-|-|-|
|50%|43.8%|28.0%|0.67|
|80%|77.6%|57.3%|1.43|
|90%|88.5%|73.0%|2.05|
|95%|92.6%|81.7%|2.53|

**20 seeds at 90%:** global coverage is 90.3% on test and 88.9% on illiquid (minimum 72%). Mondrian gives 90.8% and 89.9%. It raises BB test coverage from 80.5% to 92.3%, with width 4.37 against 2.11.

**Stress at 90%:** spread ×1.25 cuts coverage to 43.8%; ×2.0 to 7.8%. Recalibrating on stressed data restores about 90%, but at ×2.0 width reaches 26.5.

**Market-aware model at 90%:** coverage is 89.9% in range, 58.5% just outside and 33.0% far outside the training range.

**Runtime:** in Docker (Windows, Python 3.11), build 83 s and run 45 s. Native runs took 86–108 s.

## 7. Trade-Off Analysis & Scalability Limits
- Constant global width is simple but ignores bond-level difficulty. Mondrian adapts only by rating, with about 9% more average width and smaller calibration groups.
- Data is synthetic and smooth, so results show method behaviour, not real-market accuracy.
- Calibration uses noise-free prices; a real desk has only observed trades.
- Issue size is only a proxy for liquidity.
- Exchangeability fails under regime change.
- The market-aware study lacks a control using multi-market data without market features.

**At 10× scale (expected, not benchmarked):** sequential tree fitting across seeds and studies, and per-bond data generation in Python, would dominate runtime. Remedies: run seeds in parallel, vectorise pricing, use histogram gradient boosting, and separate offline training from a stateless scoring service with versioned models, scheduled recalibration and drift alerts.

## 8. AI Assistance Audit Log (Mandatory)
**Tools:** Claude (planning, prompts, review), Gemini 4 Hydrogen in Antigravity (code and commits).

**Flaw 1, quantile off-by-one:** following Claude's instruction, Gemini used `np.quantile(..., method="higher")`. For n=53 at 90%, k should be 49, but NumPy chose the 50th value. A hand calculation exposed it. Fix: explicit sort-and-index with known-answer tests.

**Flaw 2, silent missing category:** `handle_unknown="ignore"` let `rating=None` return a price without error. Edge-case tests found it. Fix: a validator before encoding.

**Also corrected:** a wrong function name and unpinned dependencies.

# Causal Uplift & HTE Lab — Holdout Benchmark Report

## Experiment Snapshot
- **Dataset:** 12,000 synthetic randomized users (`seed=42`, 50/50 nudge assignment).
- **Split:** Stratified 70/30 train/test split (`n_train=8,400`, `n_test=3,600`) stratified on `(treatment, retained)`.
- **Unit Economics:** Intervention cost `c = $1.50`, retention value `v = $25.00`, breakeven CATE = `6.0 pp`.
- **Population ATE (Holdout True):** `+3.43 pp` (Empirical RCT ATE: `+3.75 pp`).

## Meta-Learner Benchmark (Holdout n = 3,600)

| Learner | PEHE (RMSE) | ATE Bias | Spearman ρ | Qini Coeff | Norm Qini | AUUC (Excess) | AUUC (Total) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| S-Learner | 0.0509 | +0.0008 | 0.9213 | 62.08 | 0.953 | +0.0341 | 0.0529 |
| T-Learner | 0.0941 | +0.0029 | 0.7840 | 52.26 | 0.802 | +0.0286 | 0.0473 |
| X-Learner | 0.0690 | +0.0052 | 0.8517 | 55.83 | 0.857 | +0.0309 | 0.0496 |
| Oracle (True CATE) | 0.0000 | +0.0000 | 1.0000 | 65.15 | 1.000 | +0.0361 | 0.0549 |

## Policy ROI Comparison (S-Learner)

| Strategy | % Targeted | Users Targeted | Empirical Net Profit | True-CATE Net Profit | ROI (Emp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Optimal Uplift Targeting** | 37% | 1,332 | **$4,468.88** | $3,625.75 | +223.7% |
| Breakeven Rule (`tau_hat > 0.06`) | 31.9% | 1,149 | $4,329.35 | $3,636.90 | +251.2% |
| Random Targeting (same %) | 37% | 1,332 | $-750.42 | $-856.46 | -37.6% |
| Treat-All (100%) | 100% | 3,600 | $-2,028.16 | $-2,314.76 | -37.6% |
| Treat-None (0%) | 0% | 0 | $0.00 | $0.00 | 0.0% |

**Net Lift vs. Treat-All:** `$+6,497.04` on the 3,600-user holdout set (annualized / scaled per 10,000 users: `$+18,047`).

## Engagement Decile Heterogeneity (Offline Validation)

| Decile | Engagement Range | True CATE | Predicted CATE | Empirical RCT Lift |
| :--- | :---: | ---: | ---: | ---: |
| D1 | 0.5–10.2 | -0.04 pp | +0.10 pp | +1.62 pp (±2.67) |
| D2 | 10.2–15.8 | +0.07 pp | +0.26 pp | -3.18 pp (±3.16) |
| D3 | 15.8–23.8 | +0.29 pp | +1.29 pp | -3.59 pp (±3.61) |
| D4 | 23.8–38.9 | +6.35 pp | +4.87 pp | +3.68 pp (±4.62) |
| D5 | 38.9–48.0 | +20.97 pp | +16.97 pp | +20.56 pp (±5.12) |
| D6 | 48.0–56.1 | +24.03 pp | +21.34 pp | +29.99 pp (±4.91) |
| D7 | 56.1–67.3 | +13.50 pp | +12.35 pp | +5.52 pp (±4.98) |
| D8 | 67.3–81.2 | -4.74 pp | -2.36 pp | +0.21 pp (±4.68) |
| D9 | 81.3–87.8 | -12.05 pp | -9.88 pp | -4.03 pp (±4.35) |
| D10 | 87.8–99.5 | -14.16 pp | -9.89 pp | -12.68 pp (±4.39) |

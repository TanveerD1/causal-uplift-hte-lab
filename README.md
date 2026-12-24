# Causal Uplift & HTE Lab

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/causal-uplift-hte-lab/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/causal-uplift-hte-lab](https://github.com/TanveerD1/causal-uplift-hte-lab)

Benchmarking CPU-only **LightGBM** causal meta-learners (**S-Learner**, **T-Learner**, and cross-fitted **X-Learner**) to estimate Conditional Average Treatment Effects (CATE) in a randomized behavioral retention nudge experiment and translate uplift predictions into a profit-maximizing targeting policy.

---

## Business Problem

Standard A/B testing measures the **Average Treatment Effect (ATE)** across all users. When treatment effects are strongly heterogeneous—some users are persuaded to stay, dormant users ignore the message, and power users become annoyed and churn—an average-effect decision rule fails:

- **Population ATE (Holdout True):** `+3.43 pp` (Empirical RCT: `+3.75 pp`)
- **Unit Economics:** `$1.50` nudge cost vs. `$25.00` retention value → **Breakeven CATE = `+6.0 pp`**
- **Treat-All Verdict:** **Loses `-$2,028`** on the 3,600-user holdout set (`-$0.56` per user). A naive A/B test would cancel the campaign entirely.
- **Uplift Targeting Verdict:** Concentrating nudges on predicted **Persuadables** (Top 37%, 1,332 users) generates **`+$4,469` empirical net profit** (`+$6,497` net lift vs. Treat-All, **+223.7% ROI**).

---

## Causal Methodology

1. **Leak-Free Data Split:** 12,000 simulated users (`seed=42`, `T ~ Bernoulli(0.5)`) split **70/30** (`8,400` train / `3,600` holdout) stratified on `(treatment, retained)`. Ground-truth `true_cate`, `baseline_prob`, and `archetype` are strictly excluded from all training features.
2. **Three CPU-Only LightGBM Meta-Learners:**
   - **S-Learner:** Single regularized `LGBMClassifier` fit on `[X, T]`; estimates `P(Y=1|X,T=1) - P(Y=1|X,T=0)`.
   - **T-Learner:** Separate treated (`T=1`) and control (`T=0`) `LGBMClassifier` models; estimates `μ₁(X) - μ₀(X)`.
   - **X-Learner** (Künzel et al., 2019): 5-fold cross-fitted Stage-1 outcome models produce unbiased imputed pseudo-outcomes (`D₁ = Y₁ - μ₀(X₁)`, `D₀ = μ₁(X₀) - Y₀`), modeled by Stage-2 `LGBMRegressor`s and weighted by standardized logistic regression propensity scores `e(X)`.
3. **Evaluation Metrics (Holdout `n = 3,600`):**
   - **Qini Curve & Coefficient:** Radcliffe (2007) treated-arm cumulative incremental saves `Yₜ - Yc·(Nₜ/Nc)` and area above random diagonal (plus normalized ratio vs. Oracle sorting).
   - **AUUC (Excess & Total):** Population-scaled cumulative uplift gain integral over targeted fraction `[0, 1]`.
   - **PEHE (RMSE):** `sqrt(mean((τ̂ - τ_true)²))` against latent ground-truth CATE.
   - **Policy ROI Sweep:** `net_profit = 25.00 * incremental_saves - 1.50 * targeted_users` across 0%–100% targeting thresholds.

---

## Simulated Benchmark Results

| Learner | PEHE (RMSE) | ATE Bias | Spearman ρ | Qini Coeff | Norm Qini | AUUC (Excess) | AUUC (Total) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **S-Learner** | **0.0509** | **+0.0008** | **0.9213** | **62.08** | **95.3%** | **+0.0341** | **0.0529** |
| X-Learner | 0.0690 | +0.0052 | 0.8517 | 55.83 | 85.7% | +0.0309 | 0.0496 |
| T-Learner | 0.0941 | +0.0029 | 0.7840 | 52.26 | 80.2% | +0.0286 | 0.0473 |
| *Oracle (True CATE)* | *0.0000* | *+0.0000* | *1.0000* | *65.15* | *100.0%* | *+0.0361* | *0.0549* |

> **Why S-Learner wins here:** In a balanced 50/50 RCT where both arms share a smooth baseline retention surface, pooling treated and control samples cuts outcome-model variance substantially relative to T-Learner's split-sample fits. Cross-fitted X-Learner recovers much of that gap (`PEHE 0.0690` vs. `0.0941`, +5.5 pp normalized Qini) and shines brightest when treatment ratios are heavily imbalanced.

### Policy ROI Comparison (`S-Learner`, Holdout `n = 3,600`)

| Targeting Policy | % Targeted | Users | Empirical Net Profit | True-CATE Net Profit | ROI (Emp) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| **Optimal Uplift Threshold** | **37%** | **1,332** | **+$4,468.88** | **+$3,625.75** | **+223.7%** |
| Theoretical Breakeven (`τ̂ > 0.06`) | 31.9% | 1,149 | +$4,329.35 | +$3,636.90 | +251.2% |
| Random Targeting (same %) | 37% | 1,332 | -$750.42 | -$856.46 | -37.6% |
| Treat-All (100%) | 100% | 3,600 | -$2,028.16 | -$2,314.76 | -37.6% |
| Treat-None (0%) | 0% | 0 | $0.00 | $0.00 | 0.0% |

---

## Visual Results

### 1. Qini & Cumulative Uplift Gain Curves
![Qini and Cumulative Gain Curves](outputs/qini_and_uplift_curves.png)

### 2. Net Policy Profit Sweep & Non-Linear CATE Heterogeneity
![Policy ROI and Heterogeneity](outputs/policy_roi_and_heterogeneity.png)

---

## Architecture Diagram

```mermaid
flowchart LR
    A["generate_synthetic_data.py<br/>12,000 Users · seed=42 · RCT 50/50"] --> B["data/uplift_experiment_users.csv"]
    B --> C["Stratified 70/30 Split<br/>(treatment, retained)"]
    C --> D1["S-Learner<br/>Single LightGBM"]
    C --> D2["T-Learner<br/>Dual LightGBM"]
    C --> D3["X-Learner<br/>5-Fold Cross-Fitted + Propensity"]
    D1 & D2 & D3 --> E["Offline Evaluation<br/>Qini · AUUC · PEHE · Spearman ρ"]
    E --> F["Policy ROI Sweep<br/>c=$1.50 · v=$25.00"]
    F --> G["outputs/*.png + *.csv + *.json + *.md"]
    F --> H["docs/index.html<br/>GitHub Pages Dashboard"]
```

---

## Data Provenance, Assumptions & Limitations

1. **Synthetic Data (`seed=42`):** All 12,000 user records are synthetically generated in `data/generate_synthetic_data.py` with known latent `true_cate` to enable exact offline PEHE and policy validation. No proprietary or personally identifiable user data is used.
2. **Unconfoundedness / Ignorability (`{Y(0), Y(1)} ⊥ T | X`):** Guaranteed by design in this simulated 50/50 randomized experiment. In **observational** deployments without randomization, unmeasured confounding can severely bias CATE estimates and flip targeting decisions—propensity diagnostics, sensitivity analyses (e.g., Rosenbaum bounds / E-values), or quasi-experimental designs (DiD/IV) are required before production rollout.
3. **Positivity / Overlap (`0 < P(T=1|X) < 1`):** Satisfied everywhere in this simulation (`e(X) ≈ 0.50`, clipped to `[0.05, 0.95]`). Observational data with deterministic treatment rules violates overlap and leads to extreme extrapolation.
4. **SUTVA (No Interference):** Assumes one user's nudge does not spill over to another user's retention (e.g., via referrals, social graphs, or team-level accounts). Team/workspace products should randomize and evaluate at the cluster level.
5. **Fixed Unit Economics (`c = $1.50`, `v = $25.00`):** Policy optimality depends critically on the breakeven threshold `c / v = 0.06`. Real deployments must calibrate `v` using cohort-specific LTV/margin, account for channel-specific contact costs, and re-estimate CATE periodically as nudge fatigue drifts.

---

## Quickstart Commands

```powershell
# 1. Install CPU-only dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Generate synthetic randomized experiment data
.venv\Scripts\python.exe data\generate_synthetic_data.py

# 3. Run causal meta-learner benchmark, charts, metrics & docs sync
.venv\Scripts\python.exe src\pipeline.py
```

---

*Portfolio project by **TanveerD1** (SFU B.A. Psych · USIU-Africa B.Sc. Data Science).*

# Causal Uplift & HTE Lab

[![Launch Live Interactive Dashboard](https://img.shields.io/badge/Live_Dashboard-Launch_Interactive-0284C7?style=for-the-badge)](https://tanveerd1.github.io/causal-uplift-hte-lab/)

**Portfolio Hub:** [tanveerd1.github.io](https://tanveerd1.github.io/) · **Flagship SaaS:** [BehaviorOS](https://github.com/TanveerD1/behavior-os-engine) · **Source:** [github.com/TanveerD1/causal-uplift-hte-lab](https://github.com/TanveerD1/causal-uplift-hte-lab)

### Quick-Jump Table of Contents
- [2. TL;DR Executive Summary (30-Second Read)](#2-tldr-executive-summary-30-second-read)
- [3. The Real-World Business Problem (In Plain English)](#3-the-real-world-business-problem-in-plain-english)
- [4. The Psychology Behind Human Behavior Here](#4-the-psychology-behind-human-behavior-here)
- [5. Data Science Translated (Zero-Jargon Dictionary)](#5-data-science-translated-zero-jargon-dictionary)
- [6. Step-by-Step Pipeline Walkthrough (Input → Output)](#6-step-by-step-pipeline-walkthrough-input--output)
- [7. Visual Results & "How to Read Every Chart" Guide](#7-visual-results--how-to-read-every-chart-guide)
- [8. Benchmark Results & Concrete ROI Impact](#8-benchmark-results--concrete-roi-impact)
- [9. Data Provenance, Honest Limitations & 3-Command Quickstart](#9-data-provenance-honest-limitations--3-command-quickstart)

---

## 2. TL;DR Executive Summary (30-Second Read)

- **What it is:** A targeting intelligence lab that finds *who* actually changes their mind because of a retention nudge, discount, or outreach message, so you stop wasting money on people who won't respond or annoying loyal customers who would have stayed anyway.
- **Who it is for:** CEOs, Lifecycle Marketing Directors, Customer Success Leads, Growth PMs, and NGO Outreach Heads running limited-budget retention, donation, or intervention campaigns.
- **What goes in:** A randomized test spreadsheet (`data/uplift_experiment_users.csv`) with 12,000 customer rows capturing engagement habits, whether they received the nudge (`treatment`), and whether they stayed (`retained`).
- **What comes out:** A head-to-head scorecard comparing three uplift algorithms (`outputs/learner_benchmark_table.csv`), a profit-by-budget sweep (`outputs/policy_roi_sweep.csv`), an interactive dashboard (`docs/index.html`), two static executive charts (`outputs/*.png`), and summary reports (`outputs/summary_metrics.json`, `outputs/summary_report.md`).
- **Bottom-line business impact:** A naive "send to everyone" campaign **loses `-$2,028`** on 3,600 holdout users (`-37.6%` ROI), so standard A/B testing would cancel it. Targeting only the **top 37% (`1,332` Persuadables)** flips the campaign to **`+$4,469` net profit (`+223.7%` ROI)**, a **`+$6,497` profit swing** (+`$18,047` per 10,000 users) while cutting outreach spend by **63%**.

---

## 3. The Real-World Business Problem (In Plain English)

Standard A/B testing only tells you the **average** effect across your entire audience. That single average hides a brutal financial trap whenever different groups of customers react in opposite ways:

- **Sending to everyone (`Treat-All`) loses money:** On average, our simulated retention nudge lifts retention by only `+3.43` percentage points (empirical RCT: `+3.75 pp`). At **`$1.50` per nudge** and **`$25.00` value per saved customer**, you need at least **`+6.0 pp`** lift just to break even. Sending the nudge to all 3,600 holdout customers **burns `-$2,028`**.
- **Canceling the campaign leaves massive profit on the table:** A traditional A/B test sees an average below break-even and kills the whole program, throwing away the huge subgroup of undecided customers who jump **+20 to +30 percentage points** when nudged!
- **Sending to happy power users actually causes churn:** Aggressive reminders and discounts frustrate loyal, highly engaged customers who were already planning to stay, actively pushing them away.

Instead of asking *"Did the message work on average?"*, this engine asks: **"For each individual person, how much extra chance of staying does this message create?"**

---

## 4. The Psychology Behind Human Behavior Here

Human beings do not respond uniformly to persuasion. This benchmark models three well-documented behavioral segments across the 12,000 users:

1. **Lost Causes, Dormant Users (`3,971` users, 33.1%, low engagement `0.5–23.8`):**
   - *Psychology:* **Disengagement & Attention Blindness.** Once someone has mentally checked out, a generic reminder or small incentive gets ignored or filtered out. Sending them nudges buys almost zero extra retention (`-0.04` to `+0.29 pp` true uplift).
2. **Persuadables, Moderately Engaged Users (`4,693` users, 39.1%, mid engagement `23.8–67.3`):**
   - *Psychology:* **Decision Ambivalence & Timely Salience.** These users see value in the product but haven't locked in a habit yet. A well-timed nudge resolves hesitation and pulls them across the commitment threshold, driving massive **+6.4 to +24.0 pp** true retention lift (peaking at **+29.99 pp** empirical lift in Decile D6).
3. **Sleeping Dogs, Power Users (`3,336` users, 27.8%, high engagement `67.3–99.5`):**
   - *Psychology:* **Psychological Reactance & Over-Justification.** Highly engaged customers already know the product and feel intrinsic ownership. Unsolicited nudges, especially frequent ones, feel intrusive, interrupt their flow, or remind them to cancel their subscription, creating **negative uplift** (`-4.7` to `-14.2 pp`).

Understanding these three mindsets explains why **less targeting creates dramatically higher profit**.

---

## 5. Data Science Translated (Zero-Jargon Dictionary)

**Everyday Analogy:** Imagine you run a café with a limited stack of free-pastry coupons (`$1.50` cost each). Handing coupons to people who never visit wastes paper (`Lost Causes`). Handing coupons to regulars who already buy coffee every morning just cuts your margin, or irritates them with spammy texts (`Sleeping Dogs`). The money lies strictly in handing coupons to the **undecided neighborhood walkers (`Persuadables`)** who only step inside *because* of the coupon.

| Technical Term | Plain-English Meaning | Why It Matters Financially |
| :--- | :--- | :--- |
| **ATE (Average Treatment Effect)** | The single overall lift across *everyone* combined (`+3.43 pp` true / `+3.75 pp` empirical). | Relying on ATE alone hides winning segments and tricks teams into killing profitable campaigns. |
| **CATE (Conditional Average Treatment Effect / Uplift)** | A personalized lift score predicted for *each individual* user based on their behavior profile. | Ranks users from "most persuadable" to "most annoyed," letting you spend budget only where it pays back. |
| **Breakeven CATE (`+6.0 pp`)** | The exact lift needed to pay for the nudge: `cost ÷ value = $1.50 ÷ $25.00 = 0.06`. | Any user below `+6.0 pp` literally costs more to nudge than they return in saved revenue. |
| **Meta-Learners (S-, T-, X-Learner)** | Three ways of training standard machine-learning models (`LightGBM`) to estimate hidden causal lift from an experiment. | Lets us benchmark which modeling strategy recovers the sharpest targeting ranking on real-world holdout data. |
| **Qini Curve & Normalized Qini** | A ranking score measuring how many extra customers you save by nudging your top-scored users first (compared to random picking and a theoretical perfect `Oracle`). | Our winner (`S-Learner`) hits **95.3% of theoretical perfection**, capturing nearly every dollar available. |
| **AUUC (Area Under Uplift Curve)** | Average extra retention saved across all possible budget levels (`0%` to `100%` of users). | Confirms the model isn't just lucky at one cutoff, it stays strong across any budget size. |
| **PEHE (RMSE)** | Average prediction error between the model's guessed lift and each user's true hidden lift (lower is better). | Lower error (`0.0509` for S-Learner vs. `0.0941` for T-Learner) means fewer misclassified Sleeping Dogs. |
| **Spearman ρ (Rank Correlation)** | How closely the model's user ranking matches the true order from best target to worst target (`1.0` = perfect). | S-Learner achieves **`0.9213`**, reliably putting Persuadables first and Sleeping Dogs last. |

---

## 6. Step-by-Step Pipeline Walkthrough (Input → Output)

```mermaid
flowchart LR
    A["Input CSV<br/>uplift_experiment_users.csv<br/>(12,000 users · 50/50 RCT)"] --> B["Leak-Free Split<br/>8,400 Train / 3,600 Holdout<br/>(Hides true_cate & archetype)"]
    B --> C1["S-Learner<br/>Single LightGBM model"]
    B --> C2["T-Learner<br/>Two separate models"]
    B --> C3["X-Learner<br/>5-fold cross-fitted + propensity"]
    C1 & C2 & C3 --> D["Holdout Scoring<br/>PEHE · Qini · AUUC · Spearman ρ"]
    D --> E["Profit Sweep<br/>$1.50 cost / $25.00 value<br/>0% → 100% targeted"]
    E --> F["Outputs Folder<br/>PNG charts, HTML dashboards,<br/>CSVs, JSON & MD reports"]
```

1. **Step 1, Ingest Experiment Data (`data/uplift_experiment_users.csv`):** Loads 12,000 simulated users with 7 observable features (`engagement_score`, `days_since_last_active`, `onboarding_steps_completed`, `session_depth_mins`, `support_tickets_30d`, `plan_tier`, `prior_nudge_fatigue`), the experiment flag (`treatment`: `1` = nudged, `0` = control), and outcome (`retained`: `1` = stayed, `0` = churned). *(Ground-truth columns `baseline_prob`, `true_cate`, and `archetype` are strictly locked out of training so models cannot cheat.)*
2. **Step 2, Stratified 70/30 Split:** Separates `8,400` users for learning and holds back `3,600` unseen users, balanced evenly on both `treatment` and `retained`, to mirror a real-world future rollout.
3. **Step 3, Train 3 CPU-Only LightGBM Meta-Learners:**
   - **S-Learner:** One combined model learns retention from `[features + treatment]` and compares its prediction with nudge ON vs. nudge OFF.
   - **T-Learner:** Trains two completely separate models, one on nudged users, one on un-nudged users, and subtracts their predictions.
   - **X-Learner:** Uses 5-fold cross-fitting to estimate missing counterfactual outcomes for each user, fits two second-stage uplift models, and blends them by propensity score (`e(X) ≈ 0.495`).
4. **Step 4, Evaluate Offline Accuracy:** Scores every model on the `3,600` holdout users using `Qini`, `AUUC`, `PEHE`, `ATE Bias`, and `Spearman ρ`, benchmarking each against a theoretical perfect `Oracle`.
5. **Step 5, Run Budget & Profit Sweep:** Sorts holdout users from highest predicted uplift to lowest and calculates net profit (`$25 × incremental saves − $1.50 × users nudged`) at every targeting percentage from `0%` to `100%`.
6. **Step 6, Export Deliverables (`outputs/`):**
   - `outputs/learner_benchmark_table.csv`, Full model comparison scorecard.
   - `outputs/policy_roi_sweep.csv`, Dollar profit, cost, and ROI for every budget slice (`0%–100%`).
   - `outputs/qini_and_uplift_curves.png` & `.html`, Static and interactive targeting ranking charts.
   - `outputs/policy_roi_and_heterogeneity.png` & `.html`, Static and interactive profit curve & behavioral segment charts.
   - `outputs/summary_metrics.json` & `outputs/summary_report.md`, Complete verified metrics and decile breakdown.

---

## 7. Visual Results & "How to Read Every Chart" Guide

### Chart 1: Qini & Cumulative Uplift Gain Curves

![Qini and Cumulative Gain Curves](outputs/qini_and_uplift_curves.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Both panels:* **Horizontal axis** = percentage of your customer base nudged (`0%` = nobody, `100%` = everybody), ordered from the model's *highest-ranked* users on the left to *lowest-ranked* on the right.
  - *Left panel (`Qini Curve`):* **Vertical axis** = extra customers saved inside the treated group.
  - *Right panel (`Cumulative Gain Curve`):* **Vertical axis** = total extra customers saved scaled to the full 3,600-user holdout population.
- **What to Look For:**
  - *Dotted straight diagonal line (`Random Baseline`):* What you get if you pick customers out of a hat. **Any curve soaring above this diagonal is creating real value.**
  - *Colors:* **Green dashed (`Oracle`)** = theoretical speed limit if you could read minds (`Qini 65.2`, `AUUC +0.0361`). **Gray dash-dot (`S-Learner`, winner)** = `Qini 62.1` (**95.3%** of Oracle). **Purple solid (`X-Learner`)** = `Qini 55.8`. **Blue solid (`T-Learner`)** = `Qini 52.3`.
  - *Notice the hump and plunge:* Every model climbs steeply to **~240-270 extra saves** around `35%–55%` targeted, then **crashes downward after `75%`** as the model starts nudging Sleeping Dogs who actively churn when bothered!
- **Business Decision Rule:**
  - **Pick the highest curve** (`S-Learner` here) to score your customer list before every campaign.
  - **Stop nudging once the curve flattens or bends downward**, everything past the peak is burning budget *and* eroding hard-won customer saves.

---

### Chart 2: Net Policy Profit Sweep & Non-Linear CATE Heterogeneity

![Policy ROI and Heterogeneity](outputs/policy_roi_and_heterogeneity.png)

- **X-Axis & Y-Axis (In Plain Words):**
  - *Left panel (Profit Sweep):* **Horizontal axis** = `%` of holdout customers targeted (`0%` to `100%`). **Vertical axis** = exact net profit in US dollars (`$`) on 3,600 holdout users after paying `$1.50` per nudge.
  - *Right panel (Behavioral Deciles):* **Horizontal axis** = 10 equal-sized customer engagement buckets from **D1 (lowest / dormant)** to **D10 (highest / power users)**. **Vertical axis** = retention uplift in percentage points (`+20%` = 20 extra customers saved per 100 nudged; `-10%` = 10 extra customers lost!).
- **What to Look For:**
  - *Left panel:* The **solid purple line** (real empirical RCT profit using `S-Learner`) rockets upward to the **gold dot peak: `Top 37%` → `+$4,469 net profit`**. The **green dashed line** confirms the underlying true profit curve peaks at virtually the same spot. Compare that to the **red dashed line (`Treat-All = -$2,028`)** and **gray dotted line (`Treat-None = $0`)**. Once you target beyond ~89% of users, profit sinks below zero!
  - *Right panel shaded zones:*
    - **Gray zone (`D1–D3`, Lost Causes):** Both **green true line** and **blue predicted line** sit flat near `0%`, below the **orange dashed breakeven line (`+6.0 pp`)**.
    - **Light green zone (`D4–D7`, Persuadables):** Huge upside mountain peaking at **D6 (`+24.0 pp` true / `+30.0 pp` empirical RCT / `+21.3 pp` predicted)**.
    - **Light pink zone (`D8–D10`, Sleeping Dogs):** Both lines plunge deeply below zero (`-4.7 pp` down to **`-14.2 pp`**), nudging these people *hurts* retention!
- **Business Decision Rule:**
  - **Only message the green zone (`D4–D7` / Top 32%-37% scored users).** Suppress both the gray zone (`D1–D3`, zero payback) and the pink zone (`D8–D10`, active churn risk).
  - **Use the stricter breakeven rule (`Top 31.9%`, `τ̂ > +6.0 pp`)** if your budget is tight, it returns slightly higher ROI (`+251.2%` vs. `+223.7%`) with virtually identical profit (`+$4,329` vs. `+$4,469`).

---

## 8. Benchmark Results & Concrete ROI Impact

### Meta-Learner Accuracy Scorecard (Holdout `n = 3,600`)

| Learner | PEHE (Error, ↓) | ATE Bias (↓) | Spearman ρ (↑) | Qini Coeff (↑) | % of Oracle Qini (↑) | AUUC Excess (↑) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`S-Learner` (Winner)** | **`0.0509`** | **`+0.0008`** | **`0.9213`** | **`62.08`** | **`95.3%`** | **`+0.0341`** |
| `X-Learner` | `0.0690` | `+0.0052` | `0.8517` | `55.83` | `85.7%` | `+0.0309` |
| `T-Learner` | `0.0941` | `+0.0029` | `0.7840` | `52.26` | `80.2%` | `+0.0286` |
| *`Oracle` (Theoretical Max)* | *`0.0000`* | *`0.0000`* | *`1.0000`* | *`65.15`* | *`100.0%`* | *`+0.0361`* |

> **Why `S-Learner` wins here:** In a balanced 50/50 randomized test with a smooth underlying baseline, pooling treated and control users into one shared model dramatically cuts estimation noise compared to splitting the data in half (`T-Learner`). `X-Learner` bridges most of that gap and shines brightest when treatment groups are heavily imbalanced (e.g., 90/10).

### Financial Policy Comparison (`S-Learner`, Holdout `n = 3,600`)

| Targeting Policy | % Targeted | Users Nudged | Campaign Cost | Empirical Net Profit | True-CATE Net Profit | ROI (Emp) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Optimal Uplift Cutoff (`τ̂ ≥ 0.0368`)** | **37.0%** | **1,332** | **`$1,998`** | **`+$4,468.88`** | **`+$3,625.75`** | **`+223.7%`** |
| Breakeven Cutoff (`τ̂ > 0.0600`) | 31.9% | 1,149 | `$1,724` | `+$4,329.35` | `+$3,636.90` | **`+251.2%`** |
| Random Targeting (same 37%) | 37.0% | 1,332 | `$1,998` | `-$750.42` | `-$856.46` | `-37.6%` |
| Treat-All (naive A/B blast) | 100.0% | 3,600 | `$5,400` | `-$2,028.16` | `-$2,314.76` | `-37.6%` |
| Treat-None (cancel campaign) | 0.0% | 0 | `$0` | `$0.00` | `$0.00` | `0.0%` |

### Bottom-Line Operational Impact
- **`+$6,497.04` net profit swing** versus Treat-All on just `3,600` users (`+$5,940.51` on true underlying CATE), scaling to **`+$18,047` per 10,000 users** (or **`+$180,473` per 100,000 users**).
- **63.0% outreach budget saved:** Cuts campaign spend from `$5,400` down to `$1,998` while generating positive profit instead of a loss.
- **Protects 100% of Power Users:** Stops annoying the top 3 engagement deciles (`D8–D10`) where outreach actively destroys retention.

---

## 9. Data Provenance, Honest Limitations & 3-Command Quickstart

### Data Provenance
- All 12,000 user records come from a **deterministic synthetic randomized experiment** (`data/generate_synthetic_data.py`, **`seed=42`**). Known latent uplift (`true_cate`) is included solely to enable honest offline validation (`PEHE` and `Oracle` benchmarks) and is strictly excluded from model training. No real customer or personally identifiable data is used.

### Honest Statistical Assumptions & Limitations
1. **Clean Randomization Needed (Unconfoundedness):** This benchmark uses a clean 50/50 random coin flip (`mean propensity = 0.4953`). If you train on messy historical data where agents hand-picked who got a discount, unmeasured bias can flip recommendations, always run a small randomized pilot (or formal causal sensitivity checks) before scaling.
2. **Overlap / Positivity:** Every type of customer must have a realistic chance of appearing in both the nudged and un-nudged groups. If a business rule *always* emails VIPs, models cannot reliably estimate what would have happened without the email.
3. **No Spillover Between Users (SUTVA):** Assumes nudging User A doesn't affect User B (e.g., through team accounts or referrals). For B2B workspace tools, randomize by *company/account*, not individual seat.
4. **Fixed Unit Economics (`$1.50` / `$25.00`):** Real customers have different lifetime values by plan tier (`free` vs. `enterprise`). Swap in segment-level margins and contact costs, and re-train periodically as nudge fatigue changes over time.
5. **High Variance in Small Subgroups:** Notice the gray error bars (`±1 SE`) on Chart 2's right panel, individual holdout deciles contain ~360 users, so empirical uplift fluctuates modestly around the smooth green truth curve. Larger pilot samples tighten those bars.

### 3-Command Quickstart

```powershell
# 1. Create virtual environment & install CPU-only dependencies
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt

# 2. Generate deterministic synthetic experiment data (seed=42)
.venv\Scripts\python.exe data\generate_synthetic_data.py

# 3. Run all 3 meta-learners, profit sweep, and regenerate charts & reports
.venv\Scripts\python.exe src\pipeline.py
```

---

*Built by [TanveerD1](https://github.com/TanveerD1) · Quantitative Behavioral Scientist & Psychometric Data Engineer (SFU B.A. Psych · USIU-Africa B.Sc. Data Science)*

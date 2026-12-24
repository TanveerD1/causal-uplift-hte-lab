"""Generate synthetic randomized behavioral nudge experiment data.

Simulates 12,000 users assigned 50/50 to a retention nudge (SMS/in-app) with
non-linear heterogeneous treatment effects across engagement regimes:
  - Dormant users ("Lost Causes"): near-zero lift.
  - Moderate engagement users ("Persuadables"): strong positive retention lift.
  - Power users ("Sleeping Dogs"): negative uplift due to nudge annoyance/fatigue.

Unit economics:
  - Intervention cost: c = $1.50 per targeted user
  - Retention value:   v = $25.00 per incremental retained user
  - Breakeven CATE:    c / v = 0.06 (6.0 percentage points)

Outputs `data/uplift_experiment_users.csv`, which includes `true_cate` strictly
for offline evaluation (NEVER used as a model training feature).
"""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


SEED = 42
N_USERS = 12_000
UNIT_COST = 1.50
RETENTION_VALUE = 25.00


def sigmoid(x: np.ndarray) -> np.ndarray:
    """Numerically stable logistic sigmoid."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_dataset(n_users: int = N_USERS, seed: int = SEED) -> pd.DataFrame:
    """Generate the synthetic randomized behavioral nudge dataset."""
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    # Engagement score spanning dormant (0-25), moderate (25-75), and power (75-100)
    # Mixture ensures realistic density in all three behavioral archetypes.
    segment_draw = rng.choice(["lost_cause", "persuadable", "sleeping_dog"], size=n_users, p=[0.32, 0.41, 0.27])
    engagement_score = np.empty(n_users, dtype=float)
    for seg, mu, sd, lo, hi in [
        ("lost_cause", 14.0, 7.0, 0.5, 29.0),
        ("persuadable", 50.0, 12.5, 24.0, 76.0),
        ("sleeping_dog", 86.0, 7.0, 72.0, 99.5),
    ]:
        mask = segment_draw == seg
        engagement_score[mask] = np.clip(rng.normal(mu, sd, size=mask.sum()), lo, hi)
    engagement_score = np.round(engagement_score, 2)

    # Correlated behavioral covariates
    days_since_last_active = np.clip(
        np.round(rng.gamma(shape=2.0, scale=np.maximum(0.6, (105.0 - engagement_score) / 6.0)), 1),
        0.0,
        120.0,
    )
    onboarding_steps_completed = np.clip(
        np.round(0.055 * engagement_score + rng.normal(0.5, 1.0, size=n_users)),
        0,
        6,
    ).astype(int)
    session_depth_mins = np.clip(
        np.round(np.exp(0.65 + 0.025 * engagement_score + rng.normal(0.0, 0.35, size=n_users)), 2),
        0.5,
        120.0,
    )
    # Moderate users and frustrated users generate slightly more support tickets
    ticket_rate = 0.25 + 0.9 * np.exp(-((engagement_score - 52.0) / 22.0) ** 2) + 0.12 * (6 - onboarding_steps_completed)
    support_tickets_30d = np.clip(rng.poisson(ticket_rate), 0, 10).astype(int)

    # Plan tier correlated mildly with engagement
    plan_probs = np.column_stack([
        0.52 - 0.0032 * engagement_score,
        0.28 + 0.0004 * engagement_score,
        0.15 + 0.0020 * engagement_score,
        0.05 + 0.0008 * engagement_score,
    ])
    plan_probs = np.clip(plan_probs, 0.02, None)
    plan_probs /= plan_probs.sum(axis=1, keepdims=True)
    tiers = np.array(["free", "starter", "pro", "enterprise"])
    u = rng.random(n_users)
    cum_probs = np.cumsum(plan_probs, axis=1)
    tier_idx = (u[:, None] > cum_probs).sum(axis=1)
    plan_tier = tiers[np.clip(tier_idx, 0, len(tiers) - 1)]

    # Prior nudge fatigue: higher for power users who receive frequent automated messages
    prior_nudge_fatigue = np.clip(
        np.round(0.065 * engagement_score + 0.35 * support_tickets_30d + rng.normal(0.0, 1.15, size=n_users), 2),
        0.0,
        10.0,
    )

    # Baseline retention probability P(Y=1 | X, T=0)
    tier_effect = np.select(
        [plan_tier == "free", plan_tier == "starter", plan_tier == "pro", plan_tier == "enterprise"],
        [-0.35, 0.05, 0.35, 0.60],
    )
    base_logit = (
        -2.05
        + 0.036 * engagement_score
        - 0.032 * days_since_last_active
        + 0.14 * onboarding_steps_completed
        + 0.012 * np.log1p(session_depth_mins) * 10.0
        - 0.10 * support_tickets_30d
        - 0.04 * prior_nudge_fatigue
        + tier_effect
    )
    baseline_prob = np.clip(sigmoid(base_logit), 0.04, 0.90)

    # Non-linear heterogeneous treatment effect (true_cate)
    # 1) Persuadable bell centered around moderate engagement (~50)
    persuadable_lift = 0.205 * np.exp(-((engagement_score - 50.0) / 14.5) ** 2)
    # 2) Sleeping Dogs penalty for high engagement power users (>72)
    sleeping_dog_penalty = -0.115 * sigmoid((engagement_score - 77.0) / 4.2)
    # 3) Interaction effects with behavioral readiness and fatigue
    onboarding_mod = 0.035 * np.exp(-((engagement_score - 50.0) / 18.0) ** 2) * (1.0 - onboarding_steps_completed / 6.0)
    fatigue_mod = -0.014 * np.maximum(0.0, prior_nudge_fatigue - 4.0) * sigmoid((engagement_score - 60.0) / 8.0)
    ticket_mod = 0.018 * np.minimum(support_tickets_30d, 3) * np.exp(-((engagement_score - 50.0) / 18.0) ** 2)
    dormant_damp = np.where(engagement_score < 22.0, 0.25, 1.0)
    tier_mod = np.select(
        [plan_tier == "free", plan_tier == "starter", plan_tier == "pro", plan_tier == "enterprise"],
        [0.00, 0.012, 0.018, 0.008],
    ) * np.exp(-((engagement_score - 50.0) / 16.0) ** 2)

    raw_cate = (persuadable_lift + onboarding_mod + ticket_mod + tier_mod) * dormant_damp + sleeping_dog_penalty + fatigue_mod
    # Add mild realistic unmodeled heterogeneity not completely determined by engagement alone
    raw_cate += rng.normal(0.0, 0.008, size=n_users)

    # Exact potential outcome probabilities so true_cate == p1 - p0 mathematically
    p1 = np.clip(baseline_prob + raw_cate, 0.01, 0.99)
    true_cate = p1 - baseline_prob

    # Randomized controlled trial assignment: T ~ Bernoulli(0.5)
    treatment = rng.binomial(1, 0.5, size=n_users).astype(int)

    # Observed retention outcome
    observed_prob = np.where(treatment == 1, p1, baseline_prob)
    retained = rng.binomial(1, observed_prob).astype(int)

    # Descriptive behavioral archetype strictly for offline reporting
    archetype = np.where(
        engagement_score < 28.0,
        "Lost Causes (Dormant)",
        np.where(engagement_score <= 72.0, "Persuadables (Moderate)", "Sleeping Dogs (Power Users)"),
    )

    df = pd.DataFrame(
        {
            "user_id": [f"USR_{i + 1:05d}" for i in range(n_users)],
            "engagement_score": engagement_score,
            "days_since_last_active": days_since_last_active,
            "onboarding_steps_completed": onboarding_steps_completed,
            "session_depth_mins": session_depth_mins,
            "support_tickets_30d": support_tickets_30d,
            "plan_tier": plan_tier,
            "prior_nudge_fatigue": prior_nudge_fatigue,
            "treatment": treatment,
            "retained": retained,
            "baseline_prob": np.round(baseline_prob, 6),
            "true_cate": np.round(true_cate, 6),
            "archetype": archetype,
        }
    )
    return df


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    out_path = project_root / "data" / "uplift_experiment_users.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    df = generate_dataset(n_users=N_USERS, seed=SEED)
    df.to_csv(out_path, index=False)

    ate_true = df["true_cate"].mean()
    treat_all_profit_per_user = RETENTION_VALUE * ate_true - UNIT_COST
    print(f"Saved {len(df):,} rows to {out_path}")
    print(f"Treatment rate: {df['treatment'].mean():.4f} | Overall retention: {df['retained'].mean():.4f}")
    print(f"Mean true CATE (ATE): {ate_true:+.4f} | Breakeven CATE: {UNIT_COST / RETENTION_VALUE:.4f}")
    print(f"Expected Treat-All profit/user: ${treat_all_profit_per_user:+.2f}")
    print("\nMean true_cate by archetype:")
    print(df.groupby("archetype")["true_cate"].agg(["count", "mean", "min", "max"]).to_string())


if __name__ == "__main__":
    main()

"""Causal Uplift & Heterogeneous Treatment Effect (HTE) Benchmarking Pipeline.

Compares three CPU-only LightGBM causal meta-learners (S-Learner, T-Learner,
and cross-fitted X-Learner) on a randomized behavioral retention nudge dataset.

Strict anti-leakage policy:
  `true_cate`, `baseline_prob`, `archetype`, `user_id`, `treatment`, and
  `retained` are NEVER passed into the feature matrix X. `true_cate` is used
  strictly post-prediction for offline PEHE, Oracle curve, and decile
  heterogeneity diagnostics.

Exports:
  - outputs/qini_and_uplift_curves.html & .png (1200x700)
  - outputs/policy_roi_and_heterogeneity.html & .png (1200x700)
  - outputs/learner_benchmark_table.csv
  - outputs/policy_roi_sweep.csv
  - outputs/summary_metrics.json
  - outputs/summary_report.md
  - docs/qini_and_uplift_curves.html & docs/policy_roi_and_heterogeneity.html
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from lightgbm import LGBMClassifier, LGBMRegressor
from plotly.subplots import make_subplots
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------------
# Constants & Configuration
# ---------------------------------------------------------------------------
SEED = 42
TEST_SIZE = 0.30
UNIT_COST = 1.50
RETENTION_VALUE = 25.00
BREAKEVEN_CATE = UNIT_COST / RETENTION_VALUE  # 0.06 (6.0 pp)
N_CURVE_POINTS = 101

NUMERIC_FEATURES: List[str] = [
    "engagement_score",
    "days_since_last_active",
    "onboarding_steps_completed",
    "session_depth_mins",
    "support_tickets_30d",
    "prior_nudge_fatigue",
]
CATEGORICAL_FEATURES: List[str] = ["plan_tier"]
FORBIDDEN_COLS = {"user_id", "treatment", "retained", "baseline_prob", "true_cate", "archetype"}

LEARNER_COLORS: Dict[str, str] = {
    "S-Learner": "#64748b",
    "T-Learner": "#0284c7",
    "X-Learner": "#4f46e5",
    "Oracle (True CATE)": "#10b981",
    "Random Baseline": "#94a3b8",
}


@dataclass
class CurveResult:
    frac: np.ndarray
    qini: np.ndarray
    qini_random: np.ndarray
    uplift_gain: np.ndarray
    uplift_random: np.ndarray
    qini_coeff: float
    auuc_excess: float
    auuc_total: float


# ---------------------------------------------------------------------------
# Feature Preparation
# ---------------------------------------------------------------------------
def build_feature_matrices(
    df_train: pd.DataFrame, df_test: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame, List[str]]:
    """Build strictly leak-free numeric feature matrices aligned on train columns."""
    raw_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    assert FORBIDDEN_COLS.isdisjoint(raw_cols), "Leakage detected: forbidden column in features!"

    X_train = pd.get_dummies(df_train[raw_cols], columns=CATEGORICAL_FEATURES, drop_first=True, dtype=float)
    X_test = pd.get_dummies(df_test[raw_cols], columns=CATEGORICAL_FEATURES, drop_first=True, dtype=float)
    X_test = X_test.reindex(columns=X_train.columns, fill_value=0.0)
    return X_train, X_test, list(X_train.columns)


# ---------------------------------------------------------------------------
# Causal Meta-Learners (CPU-only LightGBM)
# ---------------------------------------------------------------------------
def make_outcome_clf(seed: int = SEED, strong_reg: bool = True) -> LGBMClassifier:
    """Create a regularized CPU-only LightGBM binary outcome classifier."""
    if strong_reg:
        return LGBMClassifier(
            n_estimators=220,
            learning_rate=0.04,
            num_leaves=23,
            max_depth=5,
            min_child_samples=45,
            subsample=0.85,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_alpha=0.5,
            reg_lambda=3.0,
            random_state=seed,
            n_jobs=4,
            verbose=-1,
        )
    return LGBMClassifier(
        n_estimators=280,
        learning_rate=0.04,
        num_leaves=31,
        max_depth=6,
        min_child_samples=35,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=0.2,
        reg_lambda=2.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def make_cate_reg(seed: int = SEED) -> LGBMRegressor:
    """Create a regularized CPU-only LightGBM Stage-2 CATE regressor."""
    return LGBMRegressor(
        n_estimators=220,
        learning_rate=0.035,
        num_leaves=19,
        max_depth=5,
        min_child_samples=45,
        subsample=0.85,
        subsample_freq=1,
        colsample_bytree=0.85,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        n_jobs=4,
        verbose=-1,
    )


def fit_predict_s_learner(
    X_train: pd.DataFrame, t_train: np.ndarray, y_train: np.ndarray, X_test: pd.DataFrame
) -> np.ndarray:
    """S-Learner: single model with treatment indicator as a feature."""
    X_tr_s = X_train.copy()
    X_tr_s["__treatment__"] = t_train.astype(float)

    model = make_outcome_clf(seed=SEED, strong_reg=False)
    model.fit(X_tr_s, y_train)

    X_te_1 = X_test.copy()
    X_te_1["__treatment__"] = 1.0
    X_te_0 = X_test.copy()
    X_te_0["__treatment__"] = 0.0

    p1 = model.predict_proba(X_te_1)[:, 1]
    p0 = model.predict_proba(X_te_0)[:, 1]
    return p1 - p0


def fit_predict_t_learner(
    X_train: pd.DataFrame, t_train: np.ndarray, y_train: np.ndarray, X_test: pd.DataFrame
) -> np.ndarray:
    """T-Learner: separate treated and control outcome models."""
    mask1 = t_train == 1
    mask0 = t_train == 0

    mu1 = make_outcome_clf(seed=SEED + 1, strong_reg=True)
    mu0 = make_outcome_clf(seed=SEED + 2, strong_reg=True)
    mu1.fit(X_train.loc[mask1], y_train[mask1])
    mu0.fit(X_train.loc[mask0], y_train[mask0])

    return mu1.predict_proba(X_test)[:, 1] - mu0.predict_proba(X_test)[:, 1]


def fit_predict_x_learner(
    X_train: pd.DataFrame, t_train: np.ndarray, y_train: np.ndarray, X_test: pd.DataFrame
) -> Tuple[np.ndarray, float]:
    """X-Learner (Künzel et al., 2019) with 5-fold cross-fitted Stage-1 models."""
    n_train = len(X_train)
    mu0_oof = np.zeros(n_train, dtype=float)
    mu1_oof = np.zeros(n_train, dtype=float)

    strat_key = t_train * 2 + y_train
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    for fold_idx, (tr_idx, val_idx) in enumerate(skf.split(X_train, strat_key)):
        X_f_tr, X_f_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
        t_f_tr, y_f_tr = t_train[tr_idx], y_train[tr_idx]

        m1 = make_outcome_clf(seed=SEED + 10 + fold_idx, strong_reg=True)
        m0 = make_outcome_clf(seed=SEED + 20 + fold_idx, strong_reg=True)
        m1.fit(X_f_tr.iloc[t_f_tr == 1], y_f_tr[t_f_tr == 1])
        m0.fit(X_f_tr.iloc[t_f_tr == 0], y_f_tr[t_f_tr == 0])

        mu1_oof[val_idx] = m1.predict_proba(X_f_val)[:, 1]
        mu0_oof[val_idx] = m0.predict_proba(X_f_val)[:, 1]

    # Imputed pseudo-outcomes
    mask1 = t_train == 1
    mask0 = t_train == 0
    d1 = y_train[mask1] - mu0_oof[mask1]
    d0 = mu1_oof[mask0] - y_train[mask0]

    # Stage-2 CATE regressors
    tau1 = make_cate_reg(seed=SEED + 31)
    tau0 = make_cate_reg(seed=SEED + 32)
    tau1.fit(X_train.loc[mask1], d1)
    tau0.fit(X_train.loc[mask0], d0)

    # Propensity model e(X) = P(T=1 | X) via standardized Logistic Regression
    scaler = StandardScaler()
    X_tr_scaled = scaler.fit_transform(X_train)
    X_te_scaled = scaler.transform(X_test)
    prop_model = LogisticRegression(C=1.0, max_iter=500, random_state=SEED)
    prop_model.fit(X_tr_scaled, t_train)
    e_test = np.clip(prop_model.predict_proba(X_te_scaled)[:, 1], 0.05, 0.95)

    cate_pred = e_test * tau0.predict(X_test) + (1.0 - e_test) * tau1.predict(X_test)
    return cate_pred, float(np.mean(e_test))


# ---------------------------------------------------------------------------
# Uplift Curves, Metrics & Policy ROI Sweep
# ---------------------------------------------------------------------------
def compute_uplift_curves(
    y: np.ndarray, t: np.ndarray, scores: np.ndarray, n_points: int = N_CURVE_POINTS
) -> CurveResult:
    """Compute Radcliffe Qini curve and population-scaled Cumulative Uplift curve."""
    order = np.argsort(-scores, kind="mergesort")
    y_s = y[order]
    t_s = t[order]
    n = len(y_s)

    n_t_cum = np.cumsum(t_s)
    n_c_cum = np.cumsum(1 - t_s)
    y_t_cum = np.cumsum(y_s * t_s)
    y_c_cum = np.cumsum(y_s * (1 - t_s))

    # Treated-arm Qini curve: Y_t(k) - Y_c(k) * (N_t(k) / N_c(k))
    ratio = np.divide(n_t_cum, n_c_cum, out=np.zeros(n, dtype=float), where=n_c_cum > 0)
    qini_full = np.where((n_t_cum > 0) & (n_c_cum > 0), y_t_cum - y_c_cum * ratio, 0.0)

    # Population-scaled Cumulative Uplift Gain curve: (rate_t - rate_c) * k
    rate_t = np.divide(y_t_cum, n_t_cum, out=np.zeros(n, dtype=float), where=n_t_cum > 0)
    rate_c = np.divide(y_c_cum, n_c_cum, out=np.zeros(n, dtype=float), where=n_c_cum > 0)
    k_arr = np.arange(1, n + 1, dtype=float)
    gain_full = np.where((n_t_cum > 0) & (n_c_cum > 0), (rate_t - rate_c) * k_arr, 0.0)

    # Prepend origin (0 targeted)
    k_grid_idx = np.linspace(0, n, n_points).round().astype(int)
    qini_padded = np.concatenate([[0.0], qini_full])
    gain_padded = np.concatenate([[0.0], gain_full])

    frac = k_grid_idx / float(n)
    qini = qini_padded[k_grid_idx]
    uplift_gain = gain_padded[k_grid_idx]

    qini_random = frac * qini[-1]
    uplift_random = frac * uplift_gain[-1]

    qini_coeff = float(np.trapezoid(qini - qini_random, x=frac))
    auuc_total = float(np.trapezoid(uplift_gain / n, x=frac))
    auuc_excess = float(np.trapezoid((uplift_gain - uplift_random) / n, x=frac))

    return CurveResult(
        frac=frac,
        qini=qini,
        qini_random=qini_random,
        uplift_gain=uplift_gain,
        uplift_random=uplift_random,
        qini_coeff=qini_coeff,
        auuc_excess=auuc_excess,
        auuc_total=auuc_total,
    )


def compute_policy_roi_sweep(
    y: np.ndarray, t: np.ndarray, pred_cate: np.ndarray, true_cate: np.ndarray
) -> pd.DataFrame:
    """Sweep targeting percentage from 0% to 100% and evaluate net policy ROI."""
    order = np.argsort(-pred_cate, kind="mergesort")
    y_s = y[order]
    t_s = t[order]
    pred_s = pred_cate[order]
    true_s = true_cate[order]
    n = len(y_s)

    rows = []
    for pct in range(0, 101):
        k = int(round(n * pct / 100.0))
        if k == 0:
            rows.append(
                {
                    "pct_targeted": 0,
                    "n_targeted": 0,
                    "cate_threshold": float(pred_s[0]),
                    "n_treated": 0,
                    "n_control": 0,
                    "uplift_rate_emp": 0.0,
                    "incremental_saves_emp": 0.0,
                    "incremental_saves_true": 0.0,
                    "gross_value_emp": 0.0,
                    "campaign_cost": 0.0,
                    "net_profit_emp": 0.0,
                    "net_profit_true": 0.0,
                    "roi_pct_emp": 0.0,
                    "roi_pct_true": 0.0,
                }
            )
            continue

        yk, tk = y_s[:k], t_s[:k]
        n_t = int(tk.sum())
        n_c = k - n_t
        rate_t = float(yk[tk == 1].mean()) if n_t > 0 else 0.0
        rate_c = float(yk[tk == 0].mean()) if n_c > 0 else 0.0
        uplift_emp = rate_t - rate_c
        inc_saves_emp = uplift_emp * k
        inc_saves_true = float(true_s[:k].sum())

        cost = UNIT_COST * k
        gross_emp = RETENTION_VALUE * inc_saves_emp
        net_emp = gross_emp - cost
        net_true = RETENTION_VALUE * inc_saves_true - cost

        rows.append(
            {
                "pct_targeted": pct,
                "n_targeted": k,
                "cate_threshold": float(pred_s[k - 1]),
                "n_treated": n_t,
                "n_control": n_c,
                "uplift_rate_emp": round(uplift_emp, 6),
                "incremental_saves_emp": round(inc_saves_emp, 2),
                "incremental_saves_true": round(inc_saves_true, 2),
                "gross_value_emp": round(gross_emp, 2),
                "campaign_cost": round(cost, 2),
                "net_profit_emp": round(net_emp, 2),
                "net_profit_true": round(net_true, 2),
                "roi_pct_emp": round((net_emp / cost) * 100.0, 2) if cost > 0 else 0.0,
                "roi_pct_true": round((net_true / cost) * 100.0, 2) if cost > 0 else 0.0,
            }
        )
    return pd.DataFrame(rows)


def compute_decile_heterogeneity(
    engagement: np.ndarray, pred_cate: np.ndarray, true_cate: np.ndarray, t: np.ndarray, y: np.ndarray
) -> pd.DataFrame:
    """Summarize predicted, true, and empirical uplift across engagement deciles."""
    tmp = pd.DataFrame(
        {
            "engagement": engagement,
            "pred_cate": pred_cate,
            "true_cate": true_cate,
            "t": t,
            "y": y,
        }
    )
    tmp["decile"] = pd.qcut(tmp["engagement"], q=10, labels=[f"D{i}" for i in range(1, 11)])
    rows = []
    for dec, grp in tmp.groupby("decile", observed=False):
        y1 = grp.loc[grp["t"] == 1, "y"]
        y0 = grp.loc[grp["t"] == 0, "y"]
        emp = float(y1.mean() - y0.mean())
        # Standard error for difference in two proportions
        se = float(
            np.sqrt(
                y1.mean() * (1 - y1.mean()) / len(y1) + y0.mean() * (1 - y0.mean()) / len(y0)
            )
        )
        rows.append(
            {
                "decile": str(dec),
                "eng_min": round(float(grp["engagement"].min()), 1),
                "eng_max": round(float(grp["engagement"].max()), 1),
                "eng_mean": round(float(grp["engagement"].mean()), 1),
                "n": int(len(grp)),
                "true_cate_mean": round(float(grp["true_cate"].mean()), 4),
                "pred_cate_mean": round(float(grp["pred_cate"].mean()), 4),
                "emp_uplift": round(emp, 4),
                "emp_se": round(se, 4),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Visualization Helpers (Exact 1200x700 PNG + Interactive Plotly HTML)
# ---------------------------------------------------------------------------
def save_qini_and_uplift_charts(
    curves: Dict[str, CurveResult],
    metrics_map: Dict[str, Dict[str, float]],
    out_png: Path,
    out_html: Path,
) -> None:
    """Create dual Qini & Cumulative Uplift Gain figures (PNG + HTML)."""
    plot_order = ["Oracle (True CATE)", "X-Learner", "T-Learner", "S-Learner"]
    styles = {
        "Oracle (True CATE)": ("--", 2.0),
        "X-Learner": ("-", 2.6),
        "T-Learner": ("-", 2.1),
        "S-Learner": ("-.", 1.9),
    }

    # --- Matplotlib PNG (exact 1200x700 px) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")

    fig.suptitle(
        "Causal Uplift Model Benchmark: Qini & Cumulative Gain Curves",
        fontsize=15.5,
        fontweight="bold",
        color="#0f172a",
        y=0.955,
        parse_math=False,
    )
    fig.text(
        0.5,
        0.905,
        "Holdout set (n = 3,600 randomized users)  |  CPU-only LightGBM Meta-Learners  |  Higher curve above random = better targeting",
        ha="center",
        fontsize=9.8,
        color="#475569",
        parse_math=False,
    )

    ax1, ax2 = axes
    for name in plot_order:
        cr = curves[name]
        ls, lw = styles[name]
        col = LEARNER_COLORS[name]
        m = metrics_map[name]
        lbl_q = f"{name} (Qini: {m['qini_coeff']:.1f})"
        lbl_u = f"{name} (AUUC: {m['auuc_excess']:+.4f})"
        ax1.plot(cr.frac * 100.0, cr.qini, linestyle=ls, linewidth=lw, color=col, label=lbl_q)
        ax2.plot(cr.frac * 100.0, cr.uplift_gain, linestyle=ls, linewidth=lw, color=col, label=lbl_u)

    ref = curves["X-Learner"]
    ax1.plot(ref.frac * 100.0, ref.qini_random, linestyle=":", linewidth=1.5, color="#94a3b8", label="Random Baseline")
    ax2.plot(ref.frac * 100.0, ref.uplift_random, linestyle=":", linewidth=1.5, color="#94a3b8", label="Random Baseline")

    ax1.set_title("Qini Curve (Treated-Arm Incremental Saves)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    ax1.set_xlabel("% of Holdout Population Targeted", fontsize=10, color="#334155")
    ax1.set_ylabel("Cumulative Incremental Saves (Treated Arm)", fontsize=10, color="#334155")

    ax2.set_title("Cumulative Uplift Gain Curve (Population Scaled)", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10)
    ax2.set_xlabel("% of Holdout Population Targeted", fontsize=10, color="#334155")
    ax2.set_ylabel("Cumulative Incremental Saves (Full Holdout)", fontsize=10, color="#334155")

    for ax in axes:
        ax.set_facecolor("#f8fafc")
        ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.8)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.set_xlim(0, 100)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
        ax.tick_params(colors="#334155", labelsize=9)
        ax.legend(
            loc="lower right",
            fontsize=8.2,
            frameon=True,
            facecolor="#FFFFFF",
            edgecolor="#e2e8f0",
        )
        ax.axhline(0, color="#94a3b8", linewidth=0.8, alpha=0.7)

    fig.text(
        0.5,
        0.02,
        "Source: Synthetic RCT (seed=42, N=12,000, 70/30 stratified split). Oracle sorts by latent true_cate strictly for offline upper-bound reference.",
        ha="center",
        fontsize=8.2,
        color="#64748b",
        parse_math=False,
    )
    fig.subplots_adjust(left=0.075, right=0.975, top=0.835, bottom=0.12, wspace=0.22)
    fig.savefig(out_png, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Plotly Interactive HTML ---
    pfig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Qini Curve (Treated-Arm Incremental Saves)",
            "Cumulative Uplift Gain Curve (Population Scaled)",
        ),
        horizontal_spacing=0.08,
    )
    dash_map = {"Oracle (True CATE)": "dash", "X-Learner": "solid", "T-Learner": "solid", "S-Learner": "dashdot"}
    for name in plot_order:
        cr = curves[name]
        m = metrics_map[name]
        pfig.add_trace(
            go.Scatter(
                x=cr.frac * 100.0,
                y=np.round(cr.qini, 2),
                mode="lines",
                name=f"{name} (Qini {m['qini_coeff']:.1f})",
                line=dict(color=LEARNER_COLORS[name], width=2.6 if name == "X-Learner" else 2.0, dash=dash_map[name]),
                hovertemplate="%{x:.0f}% targeted<br>Qini saves: %{y:.1f}<extra>" + name + "</extra>",
            ),
            row=1,
            col=1,
        )
        pfig.add_trace(
            go.Scatter(
                x=cr.frac * 100.0,
                y=np.round(cr.uplift_gain, 2),
                mode="lines",
                name=f"{name} (AUUC {m['auuc_excess']:+.4f})",
                line=dict(color=LEARNER_COLORS[name], width=2.6 if name == "X-Learner" else 2.0, dash=dash_map[name]),
                showlegend=False,
                hovertemplate="%{x:.0f}% targeted<br>Gain saves: %{y:.1f}<extra>" + name + "</extra>",
            ),
            row=1,
            col=2,
        )

    pfig.add_trace(
        go.Scatter(
            x=ref.frac * 100.0,
            y=np.round(ref.qini_random, 2),
            mode="lines",
            name="Random Baseline",
            line=dict(color="#94a3b8", width=1.6, dash="dot"),
            hovertemplate="%{x:.0f}% targeted<br>Random: %{y:.1f}<extra>Random</extra>",
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Scatter(
            x=ref.frac * 100.0,
            y=np.round(ref.uplift_random, 2),
            mode="lines",
            name="Random Baseline",
            line=dict(color="#94a3b8", width=1.6, dash="dot"),
            showlegend=False,
            hovertemplate="%{x:.0f}% targeted<br>Random: %{y:.1f}<extra>Random</extra>",
        ),
        row=1,
        col=2,
    )

    pfig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        title=dict(
            text="Causal Uplift Model Benchmark: Qini & Cumulative Gain Curves<br>"
            "<sup>Holdout set (n = 3,600 randomized users) · LightGBM S-, T-, and X-Learners vs. Oracle & Random</sup>",
            x=0.5,
            font=dict(size=18, color="#f1f5f9"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.22, xanchor="center", x=0.5, font=dict(size=11)),
        margin=dict(l=60, r=30, t=95, b=95),
        height=620,
        hovermode="x unified",
    )
    pfig.update_xaxes(title_text="% of Holdout Population Targeted", ticksuffix="%", gridcolor="#1e293b")
    pfig.update_yaxes(title_text="Cumulative Incremental Saves", row=1, col=1, gridcolor="#1e293b")
    pfig.update_yaxes(title_text="Cumulative Incremental Saves (Scaled)", row=1, col=2, gridcolor="#1e293b")
    pfig.write_html(out_html, include_plotlyjs="cdn", full_html=True)


def save_policy_and_heterogeneity_charts(
    sweep_df: pd.DataFrame,
    decile_df: pd.DataFrame,
    best_name: str,
    opt_row: pd.Series,
    treat_all_row: pd.Series,
    out_png: Path,
    out_html: Path,
) -> None:
    """Create Net Policy Profit & CATE Decile Heterogeneity figures (PNG + HTML)."""
    # --- Matplotlib PNG (exact 1200x700 px) ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 7), dpi=100)
    fig.patch.set_facecolor("#FFFFFF")

    fig.suptitle(
        f"Optimal Targeting Policy ROI & Treatment Effect Heterogeneity ({best_name})",
        fontsize=14.8,
        fontweight="bold",
        color="#0f172a",
        y=0.955,
        parse_math=False,
    )
    fig.text(
        0.5,
        0.905,
        "Unit economics: $1.50 nudge cost vs. $25.00 retention value  |  Breakeven CATE = 6.0 pp  |  Holdout n = 3,600",
        ha="center",
        fontsize=9.8,
        color="#475569",
        parse_math=False,
    )

    ax1, ax2 = axes

    # Panel 1: Net Policy Profit Curve
    ax1.set_facecolor("#f8fafc")
    ax1.plot(
        sweep_df["pct_targeted"],
        sweep_df["net_profit_emp"],
        color="#4f46e5",
        linewidth=2.4,
        label=f"{best_name} (Empirical RCT)",
        zorder=3,
    )
    ax1.plot(
        sweep_df["pct_targeted"],
        sweep_df["net_profit_true"],
        color="#10b981",
        linewidth=1.9,
        linestyle="--",
        label="True CATE Validation Curve",
        zorder=2,
    )
    treat_all_val = float(treat_all_row["net_profit_emp"])
    treat_all_lbl = f"-${abs(treat_all_val):,.0f}" if treat_all_val < 0 else f"${treat_all_val:,.0f}"
    ax1.axhline(
        treat_all_val,
        color="#ef4444",
        linestyle="--",
        linewidth=1.6,
        label=f"Treat-All (100%): {treat_all_lbl}",
    )
    ax1.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.2, label="Treat-None (0%): $0")

    opt_pct = float(opt_row["pct_targeted"])
    opt_profit = float(opt_row["net_profit_emp"])
    ax1.scatter([opt_pct], [opt_profit], color="#f59e0b", edgecolor="#0f172a", s=95, zorder=5, linewidth=1.2)
    ax1.axvline(opt_pct, color="#f59e0b", linestyle=":", linewidth=1.2, alpha=0.85)

    ax1.annotate(
        f"Optimal: Top {opt_pct:.0f}%\n${opt_profit:,.0f} net profit",
        xy=(opt_pct, opt_profit),
        xytext=(min(opt_pct + 14, 62), opt_profit + 450),
        fontsize=8.6,
        fontweight="bold",
        color="#0f172a",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#fef3c7", edgecolor="#f59e0b", lw=1.1),
        arrowprops=dict(arrowstyle="->", color="#b45309", lw=1.3),
        parse_math=False,
    )

    ax1.set_title("Net Policy Profit Sweep vs. % Targeted", fontsize=11.5, fontweight="bold", color="#1e293b", pad=10, parse_math=False)
    ax1.set_xlabel("% of Holdout Population Targeted", fontsize=10, color="#334155")
    ax1.set_ylabel("Net Profit (USD, Holdout n=3,600)", fontsize=10, color="#334155", parse_math=False)
    ax1.set_xlim(0, 100)
    ymin = min(sweep_df["net_profit_emp"].min(), sweep_df["net_profit_true"].min(), treat_all_row["net_profit_emp"]) - 700
    ymax = max(sweep_df["net_profit_emp"].max(), sweep_df["net_profit_true"].max()) + 1500
    ax1.set_ylim(ymin, ymax)
    ax1.xaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax1.yaxis.set_major_formatter(mtick.FuncFormatter(lambda v, _: f"-${abs(v):,.0f}" if v < 0 else f"${v:,.0f}"))
    ax1.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.8)
    ax1.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="#FFFFFF", edgecolor="#e2e8f0")

    # Panel 2: Predicted vs True Non-Linear CATE by Engagement Decile
    ax2.set_facecolor("#f8fafc")
    x_idx = np.arange(len(decile_df))

    # Shaded behavioral regimes (D1-D3 Dormant, D4-D7 Moderate, D8-D10 Power)
    ax2.axvspan(-0.45, 2.5, color="#e2e8f0", alpha=0.55, zorder=0)
    ax2.axvspan(2.5, 6.5, color="#dcfce7", alpha=0.45, zorder=0)
    ax2.axvspan(6.5, 9.45, color="#fee2e2", alpha=0.45, zorder=0)

    ax2.text(1.0, 0.222, "Lost Causes\n(Dormant)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#475569")
    ax2.text(4.5, 0.222, "Persuadables\n(Moderate Engagement)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#166534")
    ax2.text(8.0, 0.222, "Sleeping Dogs\n(Power Users)", ha="center", va="top", fontsize=7.8, fontweight="bold", color="#991b1b")

    ax2.axhline(BREAKEVEN_CATE, color="#f59e0b", linestyle="--", linewidth=1.4, label="Breakeven (+6.0 pp)")
    ax2.axhline(0.0, color="#64748b", linestyle=":", linewidth=1.1)

    ax2.plot(
        x_idx,
        decile_df["true_cate_mean"] * 100.0,
        marker="o",
        markersize=6.2,
        linewidth=2.1,
        color="#10b981",
        label="True CATE (Latent Mean)",
        zorder=4,
    )
    ax2.plot(
        x_idx,
        decile_df["pred_cate_mean"] * 100.0,
        marker="s",
        markersize=5.6,
        linewidth=2.2,
        color="#4f46e5",
        label=f"{best_name} Predicted CATE",
        zorder=5,
    )
    ax2.errorbar(
        x_idx,
        decile_df["emp_uplift"] * 100.0,
        yerr=decile_df["emp_se"] * 100.0,
        fmt="^",
        color="#64748b",
        markersize=4.5,
        capsize=2.5,
        alpha=0.72,
        linewidth=1.0,
        label="Empirical RCT Lift (±1 SE)",
        zorder=3,
    )

    # Convert breakeven line above to percentage points to match y-axis!
    # Remove the raw 0.06 line and draw properly at 6.0 pp
    ax2.lines[0].set_ydata([BREAKEVEN_CATE * 100.0, BREAKEVEN_CATE * 100.0])

    ax2.set_title("Predicted vs. True Non-Linear CATE by Engagement Decile", fontsize=10.6, fontweight="bold", color="#1e293b", pad=10, parse_math=False)
    ax2.set_xlabel("Engagement Score Decile (Low → High)", fontsize=10, color="#334155")
    ax2.set_ylabel("Retention Uplift (percentage points)", fontsize=10, color="#334155")
    ax2.set_xticks(x_idx)
    ax2.set_xticklabels(decile_df["decile"], fontsize=8.8)
    ax2.set_xlim(-0.45, 9.45)
    ax2.set_ylim(-18.5, 39.0)
    # Reposition regime labels well above peak CATE markers and error bars
    for txt in ax2.texts:
        txt.set_position((txt.get_position()[0], 37.5))
    ax2.yaxis.set_major_formatter(mtick.PercentFormatter(decimals=0))
    ax2.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.75)
    ax2.legend(loc="lower left", fontsize=7.9, frameon=True, facecolor="#FFFFFF", edgecolor="#e2e8f0")

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#cbd5e1")
        ax.spines["bottom"].set_color("#cbd5e1")
        ax.tick_params(colors="#334155", labelsize=9)

    fig.text(
        0.5,
        0.02,
        "Positive targeting ROI stems from concentrating nudges on Persuadables while suppressing Sleeping Dogs and Lost Causes.",
        ha="center",
        fontsize=8.2,
        color="#64748b",
        parse_math=False,
    )
    fig.subplots_adjust(left=0.08, right=0.968, top=0.835, bottom=0.12, wspace=0.22)
    fig.savefig(out_png, dpi=100, facecolor="#FFFFFF")
    plt.close(fig)

    # --- Plotly Interactive HTML ---
    pfig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=(
            "Net Policy Profit Sweep vs. % Targeted",
            "Predicted vs. True Non-Linear CATE by Engagement Decile",
        ),
        horizontal_spacing=0.09,
    )

    pfig.add_trace(
        go.Scatter(
            x=sweep_df["pct_targeted"],
            y=sweep_df["net_profit_emp"],
            mode="lines",
            name=f"{best_name} Empirical Profit",
            line=dict(color="#818cf8", width=2.8),
            hovertemplate="Top %{x}% targeted<br>Empirical Profit: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Scatter(
            x=sweep_df["pct_targeted"],
            y=sweep_df["net_profit_true"],
            mode="lines",
            name="True CATE Validation Profit",
            line=dict(color="#34d399", width=2.0, dash="dash"),
            hovertemplate="Top %{x}% targeted<br>True-CATE Profit: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Scatter(
            x=[0, 100],
            y=[treat_all_val, treat_all_val],
            mode="lines",
            name=f"Treat-All ({treat_all_lbl})",
            line=dict(color="#f87171", width=1.8, dash="dash"),
        ),
        row=1,
        col=1,
    )
    pfig.add_trace(
        go.Scatter(
            x=[opt_pct],
            y=[opt_profit],
            mode="markers+text",
            name="Optimal Threshold",
            marker=dict(color="#fbbf24", size=12, line=dict(color="#0f172a", width=1.5)),
            text=[f"Top {opt_pct:.0f}%: ${opt_profit:,.0f}"],
            textposition="top center",
            textfont=dict(color="#fde68a", size=11),
            hovertemplate="Optimal: Top %{x}%<br>Profit: $%{y:,.0f}<extra></extra>",
        ),
        row=1,
        col=1,
    )

    pfig.add_trace(
        go.Scatter(
            x=decile_df["decile"],
            y=decile_df["true_cate_mean"] * 100.0,
            mode="lines+markers",
            name="True CATE Mean (pp)",
            line=dict(color="#34d399", width=2.3),
            marker=dict(size=7),
            hovertemplate="%{x}<br>True CATE: %{y:+.2f} pp<extra></extra>",
        ),
        row=1,
        col=2,
    )
    pfig.add_trace(
        go.Scatter(
            x=decile_df["decile"],
            y=decile_df["pred_cate_mean"] * 100.0,
            mode="lines+markers",
            name=f"{best_name} Predicted CATE (pp)",
            line=dict(color="#818cf8", width=2.5),
            marker=dict(size=7, symbol="square"),
            hovertemplate="%{x}<br>Predicted CATE: %{y:+.2f} pp<extra></extra>",
        ),
        row=1,
        col=2,
    )
    pfig.add_trace(
        go.Scatter(
            x=decile_df["decile"],
            y=decile_df["emp_uplift"] * 100.0,
            error_y=dict(type="data", array=decile_df["emp_se"] * 100.0, visible=True),
            mode="markers",
            name="Empirical RCT Lift (±1 SE)",
            marker=dict(color="#cbd5e1", size=7, symbol="triangle-up"),
            hovertemplate="%{x}<br>Empirical Lift: %{y:+.2f} pp<extra></extra>",
        ),
        row=1,
        col=2,
    )
    pfig.add_hline(
        y=BREAKEVEN_CATE * 100.0,
        line_dash="dash",
        line_color="#fbbf24",
        annotation_text="Breakeven (+6.0 pp)",
        annotation_position="top right",
        row=1,
        col=2,
    )
    pfig.add_hline(y=0.0, line_dash="dot", line_color="#64748b", row=1, col=2)

    pfig.update_layout(
        template="plotly_dark",
        paper_bgcolor="#0b1120",
        plot_bgcolor="#111827",
        title=dict(
            text=f"Optimal Targeting Policy ROI & Treatment Effect Heterogeneity ({best_name})<br>"
            "<sup>Unit cost: $1.50 · Retention value: $25.00 · Breakeven CATE: +6.0 pp · Holdout n = 3,600</sup>",
            x=0.5,
            font=dict(size=18, color="#f1f5f9"),
        ),
        legend=dict(orientation="h", yanchor="bottom", y=-0.24, xanchor="center", x=0.5, font=dict(size=10.8)),
        margin=dict(l=65, r=30, t=95, b=105),
        height=620,
        hovermode="x unified",
    )
    pfig.update_xaxes(title_text="% of Holdout Population Targeted", ticksuffix="%", row=1, col=1, gridcolor="#1e293b")
    pfig.update_yaxes(title_text="Net Profit (USD)", tickprefix="$", row=1, col=1, gridcolor="#1e293b")
    pfig.update_xaxes(title_text="Engagement Score Decile (Low → High)", row=1, col=2, gridcolor="#1e293b")
    pfig.update_yaxes(title_text="Retention Uplift (pp)", ticksuffix="%", row=1, col=2, gridcolor="#1e293b")
    pfig.write_html(out_html, include_plotlyjs="cdn", full_html=True)


# ---------------------------------------------------------------------------
# Report Generation
# ---------------------------------------------------------------------------
def write_summary_report(
    out_path: Path,
    benchmark_df: pd.DataFrame,
    best_name: str,
    summary: Dict,
    decile_df: pd.DataFrame,
) -> None:
    """Write a concise, decision-ready Markdown summary report."""
    lines = [
        "# Causal Uplift & HTE Lab — Holdout Benchmark Report",
        "",
        "## Experiment Snapshot",
        f"- **Dataset:** 12,000 synthetic randomized users (`seed=42`, 50/50 nudge assignment).",
        f"- **Split:** Stratified 70/30 train/test split (`n_train={summary['n_train']:,}`, `n_test={summary['n_test']:,}`) stratified on `(treatment, retained)`.",
        f"- **Unit Economics:** Intervention cost `c = ${UNIT_COST:.2f}`, retention value `v = ${RETENTION_VALUE:.2f}`, breakeven CATE = `{BREAKEVEN_CATE * 100:.1f} pp`.",
        f"- **Population ATE (Holdout True):** `{summary['holdout_ate_true'] * 100:+.2f} pp` (Empirical RCT ATE: `{summary['holdout_ate_empirical'] * 100:+.2f} pp`).",
        "",
        "## Meta-Learner Benchmark (Holdout n = 3,600)",
        "",
        "| Learner | PEHE (RMSE) | ATE Bias | Spearman ρ | Qini Coeff | Norm Qini | AUUC (Excess) | AUUC (Total) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, r in benchmark_df.iterrows():
        lines.append(
            f"| {r['learner']} | {r['pehe']:.4f} | {r['ate_bias']:+.4f} | "
            f"{r['spearman_r']:.4f} | {r['qini_coeff']:.2f} | {r['qini_normalized']:.3f} | "
            f"{r['auuc_excess']:+.4f} | {r['auuc_total']:.4f} |"
        )

    pol = summary["policy_comparison"]
    lines.extend(
        [
            "",
            f"## Policy ROI Comparison ({best_name})",
            "",
            "| Strategy | % Targeted | Users Targeted | Empirical Net Profit | True-CATE Net Profit | ROI (Emp) |",
            "| :--- | ---: | ---: | ---: | ---: | ---: |",
            f"| **Optimal Uplift Targeting** | {pol['optimal_pct_targeted']}% | {pol['optimal_n_targeted']:,} | "
            f"**${pol['optimal_net_profit_emp']:,.2f}** | ${pol['optimal_net_profit_true']:,.2f} | {pol['optimal_roi_pct_emp']:+.1f}% |",
            f"| Breakeven Rule (`tau_hat > 0.06`) | {pol['breakeven_pct_targeted']}% | {pol['breakeven_n_targeted']:,} | "
            f"${pol['breakeven_net_profit_emp']:,.2f} | ${pol['breakeven_net_profit_true']:,.2f} | {pol['breakeven_roi_pct_emp']:+.1f}% |",
            f"| Random Targeting (same %) | {pol['optimal_pct_targeted']}% | {pol['optimal_n_targeted']:,} | "
            f"${pol['random_same_pct_net_profit_emp']:,.2f} | ${pol['random_same_pct_net_profit_true']:,.2f} | {pol['random_same_pct_roi_pct_emp']:+.1f}% |",
            f"| Treat-All (100%) | 100% | {summary['n_test']:,} | "
            f"${pol['treat_all_net_profit_emp']:,.2f} | ${pol['treat_all_net_profit_true']:,.2f} | {pol['treat_all_roi_pct_emp']:+.1f}% |",
            f"| Treat-None (0%) | 0% | 0 | $0.00 | $0.00 | 0.0% |",
            "",
            f"**Net Lift vs. Treat-All:** `${pol['profit_gain_vs_treat_all_emp']:+,.2f}` on the 3,600-user holdout set "
            f"(annualized / scaled per 10,000 users: `${pol['profit_gain_vs_treat_all_emp'] * (10000 / summary['n_test']):+,.0f}`).",
            "",
            "## Engagement Decile Heterogeneity (Offline Validation)",
            "",
            "| Decile | Engagement Range | True CATE | Predicted CATE | Empirical RCT Lift |",
            "| :--- | :---: | ---: | ---: | ---: |",
        ]
    )
    for _, d in decile_df.iterrows():
        lines.append(
            f"| {d['decile']} | {d['eng_min']:.1f}–{d['eng_max']:.1f} | "
            f"{d['true_cate_mean'] * 100:+.2f} pp | {d['pred_cate_mean'] * 100:+.2f} pp | "
            f"{d['emp_uplift'] * 100:+.2f} pp (±{d['emp_se'] * 100:.2f}) |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# Main Orchestration
# ---------------------------------------------------------------------------
def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "uplift_experiment_users.csv"
    out_dir = project_root / "outputs"
    docs_dir = project_root / "docs"
    out_dir.mkdir(parents=True, exist_ok=True)
    docs_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    strat_key = df["treatment"] * 2 + df["retained"]
    df_train, df_test = train_test_split(
        df, test_size=TEST_SIZE, random_state=SEED, stratify=strat_key
    )
    df_train = df_train.reset_index(drop=True)
    df_test = df_test.reset_index(drop=True)

    X_train, X_test, feature_names = build_feature_matrices(df_train, df_test)
    t_train = df_train["treatment"].to_numpy(dtype=int)
    y_train = df_train["retained"].to_numpy(dtype=int)
    t_test = df_test["treatment"].to_numpy(dtype=int)
    y_test = df_test["retained"].to_numpy(dtype=int)
    true_cate_test = df_test["true_cate"].to_numpy(dtype=float)

    print(f"Loaded {len(df):,} rows | Features ({len(feature_names)}): {feature_names}")
    print(f"Train: {len(df_train):,} | Holdout Test: {len(df_test):,}")

    # Train & predict meta-learners (ZERO access to true_cate)
    preds: Dict[str, np.ndarray] = {}
    preds["S-Learner"] = fit_predict_s_learner(X_train, t_train, y_train, X_test)
    preds["T-Learner"] = fit_predict_t_learner(X_train, t_train, y_train, X_test)
    preds["X-Learner"], mean_propensity = fit_predict_x_learner(X_train, t_train, y_train, X_test)
    preds["Oracle (True CATE)"] = true_cate_test  # Strictly for offline upper-bound benchmark

    # Evaluate curves & metrics
    curves: Dict[str, CurveResult] = {}
    for name, p in preds.items():
        curves[name] = compute_uplift_curves(y_test, t_test, p)
    oracle_qini = curves["Oracle (True CATE)"].qini_coeff

    benchmark_rows = []
    metrics_map: Dict[str, Dict[str, float]] = {}
    for name in ["S-Learner", "T-Learner", "X-Learner", "Oracle (True CATE)"]:
        p = preds[name]
        cr = curves[name]
        pehe = float(np.sqrt(np.mean((p - true_cate_test) ** 2)))
        ate_bias = float(np.mean(p) - np.mean(true_cate_test))
        rho = float(spearmanr(p, true_cate_test).statistic)
        qini_norm = float(cr.qini_coeff / oracle_qini) if oracle_qini > 0 else 0.0

        row = {
            "learner": name,
            "pehe": round(pehe, 5),
            "ate_bias": round(ate_bias, 5),
            "spearman_r": round(rho, 4),
            "qini_coeff": round(cr.qini_coeff, 2),
            "qini_normalized": round(qini_norm, 4),
            "auuc_excess": round(cr.auuc_excess, 5),
            "auuc_total": round(cr.auuc_total, 5),
        }
        benchmark_rows.append(row)
        metrics_map[name] = row

    benchmark_df = pd.DataFrame(benchmark_rows)
    benchmark_df.to_csv(out_dir / "learner_benchmark_table.csv", index=False)

    # Select best learned model by lowest PEHE
    learned_df = benchmark_df[benchmark_df["learner"] != "Oracle (True CATE)"]
    best_name = str(learned_df.sort_values("pehe", ascending=True).iloc[0]["learner"])
    best_pred = preds[best_name]

    # Policy ROI sweep on best learner
    sweep_df = compute_policy_roi_sweep(y_test, t_test, best_pred, true_cate_test)
    sweep_df.to_csv(out_dir / "policy_roi_sweep.csv", index=False)

    # Exclude noisy tiny slices (<5%) when selecting empirical optimal peak
    valid_sweep = sweep_df[sweep_df["pct_targeted"] >= 5]
    opt_row = valid_sweep.loc[valid_sweep["net_profit_emp"].idxmax()]
    treat_all_row = sweep_df[sweep_df["pct_targeted"] == 100].iloc[0]

    # Theoretical breakeven rule: pred_cate > c / v = 0.06
    be_mask = best_pred > BREAKEVEN_CATE
    be_n = int(be_mask.sum())
    be_nt = int(t_test[be_mask].sum())
    be_nc = be_n - be_nt
    be_uplift_emp = float(y_test[be_mask & (t_test == 1)].mean() - y_test[be_mask & (t_test == 0)].mean())
    be_cost = UNIT_COST * be_n
    be_net_emp = RETENTION_VALUE * (be_uplift_emp * be_n) - be_cost
    be_net_true = RETENTION_VALUE * float(true_cate_test[be_mask].sum()) - be_cost

    # Random targeting at same % as optimal
    opt_pct = int(opt_row["pct_targeted"])
    opt_n = int(opt_row["n_targeted"])
    emp_ate = float(y_test[t_test == 1].mean() - y_test[t_test == 0].mean())
    true_ate = float(true_cate_test.mean())
    rand_cost = UNIT_COST * opt_n
    rand_net_emp = RETENTION_VALUE * (emp_ate * opt_n) - rand_cost
    rand_net_true = RETENTION_VALUE * (true_ate * opt_n) - rand_cost

    # Decile heterogeneity table
    decile_df = compute_decile_heterogeneity(
        df_test["engagement_score"].to_numpy(dtype=float),
        best_pred,
        true_cate_test,
        t_test,
        y_test,
    )

    # Save charts (PNG + HTML)
    qini_png = out_dir / "qini_and_uplift_curves.png"
    qini_html = out_dir / "qini_and_uplift_curves.html"
    roi_png = out_dir / "policy_roi_and_heterogeneity.png"
    roi_html = out_dir / "policy_roi_and_heterogeneity.html"

    save_qini_and_uplift_charts(curves, metrics_map, qini_png, qini_html)
    save_policy_and_heterogeneity_charts(sweep_df, decile_df, best_name, opt_row, treat_all_row, roi_png, roi_html)

    # Copy HTML dashboards to docs/ for GitHub Pages
    shutil.copy2(qini_html, docs_dir / qini_html.name)
    shutil.copy2(roi_html, docs_dir / roi_html.name)

    # Save summary_metrics.json
    best_metrics = metrics_map[best_name]
    summary = {
        "n_total": int(len(df)),
        "n_train": int(len(df_train)),
        "n_test": int(len(df_test)),
        "unit_cost_usd": UNIT_COST,
        "retention_value_usd": RETENTION_VALUE,
        "breakeven_cate": BREAKEVEN_CATE,
        "mean_estimated_propensity": round(mean_propensity, 4),
        "holdout_ate_true": round(true_ate, 5),
        "holdout_ate_empirical": round(emp_ate, 5),
        "best_learner": best_name,
        "best_learner_metrics": best_metrics,
        "benchmarks": benchmark_rows,
        "policy_comparison": {
            "optimal_pct_targeted": opt_pct,
            "optimal_n_targeted": opt_n,
            "optimal_cate_threshold": round(float(opt_row["cate_threshold"]), 4),
            "optimal_net_profit_emp": round(float(opt_row["net_profit_emp"]), 2),
            "optimal_net_profit_true": round(float(opt_row["net_profit_true"]), 2),
            "optimal_roi_pct_emp": round(float(opt_row["roi_pct_emp"]), 2),
            "breakeven_pct_targeted": round(be_n / len(df_test) * 100.0, 1),
            "breakeven_n_targeted": be_n,
            "breakeven_net_profit_emp": round(be_net_emp, 2),
            "breakeven_net_profit_true": round(be_net_true, 2),
            "breakeven_roi_pct_emp": round((be_net_emp / be_cost) * 100.0, 2) if be_cost > 0 else 0.0,
            "random_same_pct_net_profit_emp": round(rand_net_emp, 2),
            "random_same_pct_net_profit_true": round(rand_net_true, 2),
            "random_same_pct_roi_pct_emp": round((rand_net_emp / rand_cost) * 100.0, 2) if rand_cost > 0 else 0.0,
            "treat_all_net_profit_emp": round(float(treat_all_row["net_profit_emp"]), 2),
            "treat_all_net_profit_true": round(float(treat_all_row["net_profit_true"]), 2),
            "treat_all_roi_pct_emp": round(float(treat_all_row["roi_pct_emp"]), 2),
            "profit_gain_vs_treat_all_emp": round(float(opt_row["net_profit_emp"] - treat_all_row["net_profit_emp"]), 2),
            "profit_gain_vs_treat_all_true": round(float(opt_row["net_profit_true"] - treat_all_row["net_profit_true"]), 2),
        },
        "decile_heterogeneity": decile_df.to_dict(orient="records"),
    }
    (out_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.copy2(out_dir / "summary_metrics.json", docs_dir / "summary_metrics.json")
    write_summary_report(out_dir / "summary_report.md", benchmark_df, best_name, summary, decile_df)

    print("\n=== LEARNER BENCHMARK (HOLDOUT n=3,600) ===")
    print(benchmark_df.to_string(index=False))
    print(f"\nBest Learner (by PEHE): {best_name}")
    print(f"Optimal Policy: Top {opt_pct}% ({opt_n:,} users) -> Empirical Profit ${opt_row['net_profit_emp']:,.2f} "
          f"(True-CATE ${opt_row['net_profit_true']:,.2f}, ROI {opt_row['roi_pct_emp']:+.1f}%)")
    print(f"Treat-All (100%): Empirical Profit ${treat_all_row['net_profit_emp']:,.2f} "
          f"(True-CATE ${treat_all_row['net_profit_true']:,.2f})")
    print(f"Breakeven Rule (tau_hat > 0.06): {be_n:,} users ({be_n/len(df_test)*100:.1f}%) -> "
          f"Empirical Profit ${be_net_emp:,.2f} (True-CATE ${be_net_true:,.2f})")
    print(f"Net Profit Gain vs Treat-All: ${summary['policy_comparison']['profit_gain_vs_treat_all_emp']:+,.2f}")


if __name__ == "__main__":
    main()

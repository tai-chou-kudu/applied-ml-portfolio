"""
NBA Regularized Adjusted Plus-Minus (RAPM) Pipeline

Estimates individual player impact on point differential per 100 possessions
using ridge regression with cross-validated regularization and bootstrap
uncertainty quantification.

Data: 2022 NBA season stint-level data
Source: github.com/georgehagstrom/DATA622Spring2026
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.model_selection import KFold
from sklearn.utils import resample

RANDOM_STATE = 42
N_BOOTSTRAP = 200
STINT_URL = "https://raw.githubusercontent.com/georgehagstrom/DATA622Spring2026/main/website/assignments/labs/labData/nba_stint_data.csv"
PLAYER_URL = "https://raw.githubusercontent.com/georgehagstrom/DATA622Spring2026/main/website/assignments/labs/labData/player_id.csv"


def load_data(stint_url=STINT_URL, player_url=PLAYER_URL):
    """Load stint data and player ID lookup table."""
    stints = pd.read_csv(stint_url)
    players = pd.read_csv(player_url)
    players = players.rename(columns={"player_id": "PLAYER_ID", "player_name": "PLAYER_NAME"})
    return stints, players


def build_matrices(stints):
    """Extract design matrix X (player indicators), target y (margin), and n_pos weights.

    Columns are: game_id, stint_id, n_pos, home_points, away_points, minutes,
    margin, then one indicator column per player (1 = home, -1 = away, 0 = off court).
    """
    player_cols = stints.columns[7:]
    X = stints[player_cols].values
    y = stints["margin"].values
    n_pos = stints["n_pos"].values
    return X, y, n_pos, list(player_cols)


def fit_ols(X, y):
    """Fit OLS via RidgeCV with near-zero alpha (effectively unregularized)."""
    model = RidgeCV(alphas=[1e-8], fit_intercept=True, cv=5)
    model.fit(X, y)
    return model


def select_ridge_alpha(X, y, sample_weight=None):
    """Select alpha via generalized cross-validation (cv=None uses efficient SVD-based LOOCV)."""
    alphas = np.logspace(-2, 8, 200)
    model = RidgeCV(alphas=alphas, fit_intercept=True, cv=None)
    model.fit(X, y, sample_weight=sample_weight)
    return model.alpha_


def cross_validated_rmse(X, y, alphas, n_splits=5):
    """Compute CV RMSE for a given alpha grid."""
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    fold_rmses = []
    for train_idx, val_idx in kf.split(X):
        model = RidgeCV(alphas=alphas, fit_intercept=True)
        model.fit(X[train_idx], y[train_idx])
        preds = model.predict(X[val_idx])
        fold_rmses.append(np.sqrt(np.mean((y[val_idx] - preds) ** 2)))
    return np.mean(fold_rmses)


def bootstrap_coefficients(X, y, alpha, n_iter=N_BOOTSTRAP, sample_weight=None):
    """Bootstrap resampling for coefficient standard errors at a fixed alpha.

    Alpha is selected once via CV beforehand rather than re-tuned inside each
    resample, both for speed and because re-tuning per resample adds variance
    that isn't really part of what we're trying to measure here.
    """
    coefs = np.zeros((n_iter, X.shape[1]))
    for i in range(n_iter):
        idx = resample(np.arange(len(y)), random_state=RANDOM_STATE + i)
        model = Ridge(alpha=alpha, fit_intercept=True)
        if sample_weight is not None:
            model.fit(X[idx], y[idx], sample_weight=sample_weight[idx])
        else:
            model.fit(X[idx], y[idx])
        coefs[i] = model.coef_
    return coefs


def build_rapm_table(coefs, player_cols, players_df, stints_df):
    """Build a results table with RAPM and total minutes played per player."""
    rapm = pd.DataFrame({"PLAYER_ID": [int(c) for c in player_cols], "RAPM": coefs})
    rapm = rapm.merge(players_df, on="PLAYER_ID", how="left")

    indicator = stints_df[player_cols].values
    minutes = stints_df["minutes"].values
    total_minutes = np.abs(indicator).T @ minutes

    minutes_df = pd.DataFrame({
        "PLAYER_ID": [int(c) for c in player_cols],
        "MINUTES": total_minutes
    })
    rapm = rapm.merge(minutes_df, on="PLAYER_ID", how="left")
    return rapm.sort_values("RAPM", ascending=False)


def plot_rapm_vs_minutes(rapm_df, title="RAPM vs Minutes Played", filename=None):
    """Scatter plot of RAPM coefficients against total minutes played."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(rapm_df["MINUTES"], rapm_df["RAPM"], alpha=0.4, s=15, color="#2c7fb8")
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Total Minutes Played")
    ax.set_ylabel("RAPM Coefficient")
    ax.set_title(title)
    plt.tight_layout()
    if filename:
        fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


def plot_bootstrap_se_vs_minutes(rapm_df, title="Bootstrap SE vs Minutes", filename=None):
    """Scatter plot of bootstrap standard errors against total minutes played."""
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(rapm_df["MINUTES"], rapm_df["BOOTSTRAP_SE"], alpha=0.4, s=15, color="#d95f02")
    ax.set_xlabel("Total Minutes Played")
    ax.set_ylabel("Bootstrap Standard Error")
    ax.set_title(title)
    plt.tight_layout()
    if filename:
        fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


def main():
    print("Loading data...")
    stints, players = load_data()
    X, y, n_pos, player_cols = build_matrices(stints)
    print(f"  {X.shape[0]} stints, {X.shape[1]} players")

    # --- OLS baseline ---
    print("\nFitting OLS (unregularized)...")
    ols = fit_ols(X, y)
    rmse_in = np.sqrt(np.mean((y - ols.predict(X)) ** 2))
    rmse_cv = cross_validated_rmse(X, y, alphas=[1e-8])
    print(f"  In-sample RMSE:  {rmse_in:.4f}")
    print(f"  CV RMSE:         {rmse_cv:.4f}")

    ols_table = build_rapm_table(ols.coef_, player_cols, players, stints)
    print("\n  Top 10 by OLS RAPM:")
    print(ols_table[["PLAYER_NAME", "RAPM", "MINUTES"]].head(10).to_string(index=False))

    plot_rapm_vs_minutes(ols_table, title="OLS RAPM: Noise Dominates for Low-Minute Players")

    # --- Ridge regression ---
    print("\nSelecting ridge alpha via CV...")
    ridge_alpha = select_ridge_alpha(X, y)
    print(f"  Selected alpha: {ridge_alpha:.2f}")
    ridge = Ridge(alpha=ridge_alpha, fit_intercept=True).fit(X, y)

    ridge_table = build_rapm_table(ridge.coef_, player_cols, players, stints)
    print("\n  Top 10 by Ridge RAPM:")
    print(ridge_table[["PLAYER_NAME", "RAPM", "MINUTES"]].head(10).to_string(index=False))

    plot_rapm_vs_minutes(ridge_table, title="Ridge RAPM: Regularization Anchors Low-Minute Players")

    # --- Possession-weighted ridge ---
    print("\nSelecting possession-weighted ridge alpha via CV...")
    weighted_alpha = select_ridge_alpha(X, y, sample_weight=n_pos)
    print(f"  Selected alpha: {weighted_alpha:.2f}")
    ridge_w = Ridge(alpha=weighted_alpha, fit_intercept=True).fit(X, y, sample_weight=n_pos)

    weighted_table = build_rapm_table(ridge_w.coef_, player_cols, players, stints)
    print("\n  Top 10 by Weighted RAPM:")
    print(weighted_table[["PLAYER_NAME", "RAPM", "MINUTES"]].head(10).to_string(index=False))

    # --- Bootstrap (fixed alpha, much faster than re-tuning per resample) ---
    print(f"\nRunning bootstrap ({N_BOOTSTRAP} iterations, alpha fixed at {weighted_alpha:.2f})...")
    boot_coefs = bootstrap_coefficients(X, y, weighted_alpha, sample_weight=n_pos)
    boot_se = boot_coefs.std(axis=0)

    weighted_table["BOOTSTRAP_SE"] = boot_se
    print("\n  Most precisely estimated players (lowest SE, >500 min):")
    reliable = weighted_table[weighted_table["MINUTES"] > 500].nsmallest(10, "BOOTSTRAP_SE")
    print(reliable[["PLAYER_NAME", "RAPM", "BOOTSTRAP_SE", "MINUTES"]].to_string(index=False))

    plot_bootstrap_se_vs_minutes(
        weighted_table,
        title="Bootstrap SE: High Minutes Doesn't Mean Low Uncertainty"
    )

    print("\nDone.")


if __name__ == "__main__":
    main()

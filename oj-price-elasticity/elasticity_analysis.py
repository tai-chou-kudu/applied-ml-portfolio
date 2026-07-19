"""
Heterogeneous Price Elasticity Estimation via Double Machine Learning

Estimates how price sensitivity (elasticity) varies across customer segments
using EconML's LinearDML and CausalForestDML on observational retail data.

Data: Orange juice scanner data (~100 stores, weekly)
Source: py-why/EconML datasets
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LassoCV
from sklearn.model_selection import cross_val_predict
from econml.dml import LinearDML, CausalForestDML

RANDOM_STATE = 42
DATA_URL = "https://raw.githubusercontent.com/py-why/EconML/refs/heads/data/datasets/OrangeJuice/oj_large.csv"

CONFOUNDERS = [
    "feat", "AGE60", "EDUC", "ETHNIC", "HHLARGE", "WORKWOM",
    "HVAL150", "SSTRDIST", "SSTRVOL", "CPDIST5", "CPWVOL5"
]
EFFECT_MODIFIER = "INCOME"
TREATMENT = "logprice"
OUTCOME = "logmove"


def load_and_prepare(url=DATA_URL):
    """Load OJ data, compute log-price, one-hot encode brand."""
    df = pd.read_csv(url)
    df["logprice"] = np.log(df["price"])

    brand_dummies = pd.get_dummies(df["brand"], prefix="brand", drop_first=True)
    df = pd.concat([df, brand_dummies], axis=1)

    brand_cols = [c for c in df.columns if c.startswith("brand_")]
    confounder_cols = CONFOUNDERS + brand_cols

    Y = df[OUTCOME].values
    T = df[TREATMENT].values
    X = df[[EFFECT_MODIFIER]].values
    W = df[confounder_cols].values

    return df, Y, T, X, W, confounder_cols


def check_overlap(T, W):
    """Verify positivity: treatment-model R² should be < ~0.95."""
    T_hat = cross_val_predict(LassoCV(cv=5, random_state=RANDOM_STATE), W, T, cv=5)
    ss_res = np.sum((T - T_hat) ** 2)
    ss_tot = np.sum((T - T.mean()) ** 2)
    return 1 - ss_res / ss_tot


def fit_linear_dml(Y, T, X, W):
    """Fit LinearDML: parametric CATE, assumes linear effect modification."""
    model = LinearDML(
        model_y=LassoCV(cv=5, random_state=RANDOM_STATE),
        model_t=LassoCV(cv=5, random_state=RANDOM_STATE),
        random_state=RANDOM_STATE,
        cv=5
    )
    model.fit(Y, T, X=X, W=W)
    return model


def fit_causal_forest(Y, T, X, W):
    """Fit CausalForestDML: nonparametric CATE via honest causal forests."""
    model = CausalForestDML(
        model_y=LassoCV(cv=5, random_state=RANDOM_STATE),
        model_t=LassoCV(cv=5, random_state=RANDOM_STATE),
        n_estimators=200,
        random_state=RANDOM_STATE,
        cv=5
    )
    model.fit(Y, T, X=X, W=W)
    return model


def plot_cate_by_income(model, X, model_name="Model", filename=None):
    """Plot estimated CATE (elasticity) as a function of income with CIs.

    Note: model.ate() and model.effect_interval() need X passed explicitly
    here, since X was used during fit. Omitting it raises an AssertionError.
    """
    income_grid = np.linspace(X.min(), X.max(), 100).reshape(-1, 1)
    cate = model.effect(income_grid)
    ci = model.effect_interval(income_grid, alpha=0.05)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(income_grid, cate, color="#2c7fb8", linewidth=2, label="Estimated elasticity")
    ax.fill_between(
        income_grid.ravel(), ci[0].ravel(), ci[1].ravel(),
        alpha=0.2, color="#2c7fb8", label="95% CI"
    )
    ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xlabel("Income Level")
    ax.set_ylabel("Price Elasticity (CATE)")
    ax.set_title(f"{model_name}: Price Sensitivity by Income")
    ax.legend()
    plt.tight_layout()
    if filename:
        fig.savefig(filename, dpi=150, bbox_inches="tight")
    plt.show()


def print_feature_importances(model, feature_name=EFFECT_MODIFIER):
    """Print feature importances from CausalForestDML."""
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        print("\n  Feature importances for heterogeneity:")
        for i, imp in enumerate(importances):
            name = feature_name if i == 0 else f"X_{i}"
            print(f"    {name}: {imp:.4f}")


def main():
    print("Loading data...")
    df, Y, T, X, W, confounder_cols = load_and_prepare()
    print(f"  {len(Y)} observations, {len(confounder_cols)} confounders")

    print("\nChecking overlap (treatment-model R²)...")
    r2 = check_overlap(T, W)
    print(f"  Treatment R² = {r2:.3f}", end="")
    if r2 < 0.95:
        print(", adequate overlap, positivity holds")
    else:
        print(", WARNING: weak overlap, estimates may be unreliable")

    print("\nFitting LinearDML...")
    ldml = fit_linear_dml(Y, T, X, W)
    ate_linear = ldml.ate(X=X)
    print(f"  ATE (avg elasticity): {ate_linear:.3f}")

    plot_cate_by_income(ldml, X, model_name="LinearDML", filename="cate_linear.png")

    print("\nFitting CausalForestDML...")
    cfdml = fit_causal_forest(Y, T, X, W)
    ate_forest = cfdml.ate(X=X)
    print(f"  ATE (avg elasticity): {ate_forest:.3f}")

    plot_cate_by_income(cfdml, X, model_name="CausalForestDML", filename="cate_forest.png")
    print_feature_importances(cfdml)

    print("\n--- Summary ---")
    print(f"  LinearDML ATE:       {ate_linear:.3f}")
    print(f"  CausalForest ATE:    {ate_forest:.3f}")
    print(f"  Treatment overlap:   R² = {r2:.3f}")
    print("\nDone.")


if __name__ == "__main__":
    main()

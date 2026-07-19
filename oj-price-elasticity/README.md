# Heterogeneous Price Elasticity via Double Machine Learning

## What This Is
A price increase doesn't hit every customer the same way. This project estimates how price sensitivity varies across customer demographics using causal machine learning on observational retail scanner data (orange juice sales across roughly 100 stores).

The core challenge is that price isn't randomly assigned. Stores set prices based on local competition, demographics, and brand strategy, and all of that also affects sales. Naive regression ends up conflating the pricing decision itself with its effect. Double Machine Learning gets around this by residualizing both treatment and outcome against confounders before estimating the causal relationship.

## Why It Matters Beyond Juice
This is basically the same problem facing any platform that sets or recommends prices:
- **Heterogeneous treatment effects.** A 10% discount converts differently for a high-income urban customer than for a price-sensitive suburban one. Knowing who actually responds is what makes targeting worth doing.
- **Confounding in observational data.** You can't A/B test everything. When historical data is all you have, naive correlations can mislead you.
- **Continuous treatment.** Price is a lever, not a switch, so the coefficient here is a derivative (elasticity), not a binary lift number.

## Methods
- **LinearDML** (EconML): parametric CATE estimation, fast and interpretable, assumes linear effect modification
- **CausalForestDML** (EconML): nonparametric CATE via honest causal forests, picks up nonlinear heterogeneity
- Nuisance models: Lasso for outcome and treatment residualization
- Overlap diagnostics: treatment-model R² under 0.95 to check the positivity assumption
- CATE visualization by income level with confidence intervals
- Feature importance ranking for what actually drives treatment effect heterogeneity

## Key Findings
- Average price elasticity comes out to about -2.6 for both LinearDML and CausalForestDML, meaning a 1% price increase corresponds to roughly a 2.6% drop in sales. That's in the range typically reported for grocery staples.
- Elasticity varies meaningfully by income. Lower-income areas are noticeably more price-sensitive, and this direction is consistent across both models.
- The causal forest's CATE curve is noisier and less monotonic than the linear model's smooth downward trend. Some of that could be genuine nonlinearity, but with only one effect modifier and a moderate number of trees, it's honestly hard to separate real structure from estimation variance without more data. I treat the linear model as the headline result and the forest as a place to dig further, not the other way around.
- Overlap looks adequate (treatment R² around 0.57), so the positivity assumption holds up reasonably well here.

## Structure
```
oj-price-elasticity/
├── README.md
├── elasticity_analysis.py   # Core pipeline: data prep, DML fitting, CATE plots
├── elasticity_analysis.qmd  # Narrative walkthrough (renders to PDF via Quarto)
└── requirements.txt
```

## Reproduce
```bash
pip install -r requirements.txt
python elasticity_analysis.py
```

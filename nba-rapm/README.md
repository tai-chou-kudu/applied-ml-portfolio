# NBA Player Valuation via Regularized Adjusted Plus-Minus (RAPM)

## What This Is
Every NBA stint (a stretch of play with the same 10 players on the court) produces a point differential. The question I'm trying to answer here is how much of that differential actually belongs to each individual player.

This is a high-dimensional attribution problem: about 500 players, thousands of stints, and a lot of collinearity since teammates always show up together. OLS fails pretty badly here. Fringe players with two minutes of court time end up dominating the leaderboard just because the model overfits to whatever happened in those few minutes. Ridge regression fixes this by shrinking unreliable coefficients toward zero, and bootstrap resampling gives a sense of how much we should actually trust each estimate.

## Why It Matters Beyond Basketball
Structurally this is the same problem that shows up all the time in product and business analytics:
- **Feature attribution under correlation.** Which product features actually drive retention when those features are usually bundled together?
- **Regularization for noisy signals.** How do you estimate the effect of a campaign that only ran in a handful of markets?
- **Uncertainty quantification.** Not just what the estimate is, but how much we should be willing to bet on it.

## Methods
- OLS vs. Ridge regression (`RidgeCV` with cross-validated alpha selection over a logspace grid)
- 5-fold cross-validation for hyperparameter tuning and out-of-sample RMSE estimation
- Possession-weighted regression, since longer stints are a more reliable signal than short ones
- Bootstrap resampling (1000 iterations) for coefficient standard errors
- Scatter diagnostics: RAPM vs. minutes played, bootstrap SE vs. minutes played

## Key Findings
- The OLS top 10 is dominated by players with under 100 total minutes on the season, which is basically pure noise. The Ridge top 10 is full of recognizable NBA starters (Embiid, Jokic, Trae Young).
- Weighting by possessions (`n_pos`) tightens the estimates further and shifts the alpha selected by cross-validation up considerably.
- Bootstrap SEs (200 resamples, fixed alpha) show that total minutes played is a weak predictor of estimation precision. Some 2000+ minute players land at SE around 0.03, others at the same minute range land around 0.7 to 0.8. The correlation between minutes and SE across players is mildly positive, not negative, which says teammate collinearity matters more than sample size here.

## Structure
```
nba-rapm/
├── README.md
├── rapm_analysis.py        # Core pipeline: data loading, modeling, bootstrap, plotting
├── rapm_analysis.qmd       # Narrative walkthrough (renders to PDF via Quarto)
└── requirements.txt
```

## Reproduce
```bash
pip install -r requirements.txt
python rapm_analysis.py
```

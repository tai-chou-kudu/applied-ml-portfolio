# Applied ML Portfolio - Tai Chou-Kudu

Two projects that show how I think about statistical modeling and causal inference, and how I try to get from "the model runs" to "the model actually informs a decision."

## Projects

### [NBA Player Valuation via Regularized Regression](nba-rapm/)
Ridge regression on high-dimensional lineup data to isolate individual player impact. This one's really about regularization under heavy collinearity, cross-validation, and quantifying uncertainty with bootstrapping. It's the same toolkit you'd reach for in any product context where you need to credit individual features for an outcome when those features are all correlated with each other (think: which menu items actually drive repeat visits when they're usually ordered as part of a bundle).

### [Price Elasticity Estimation via Double Machine Learning](oj-price-elasticity/)
Causal inference on observational retail data using EconML's `LinearDML` and `CausalForestDML`. I estimate how price sensitivity differs across customer segments, which maps pretty directly to pricing strategy and discount targeting: knowing who actually responds to a price change is what makes targeting worth doing in the first place.

## Tools
Python, scikit-learn, EconML, statsmodels, pandas, matplotlib, Quarto

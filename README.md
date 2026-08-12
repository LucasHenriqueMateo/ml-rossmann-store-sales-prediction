# Rossmann Store Sales — Predictive Modeling

**XGBoost forecasts daily store-level sales within ~15.8% average error (RMSPE 0.158) — a 27% improvement over a linear baseline — using two leakage-free engineered features as the strongest predictors.**

## Problem Context

Rossmann operates over 3,000 stores across seven European countries. Reliable sales forecasts enable better decisions in inventory planning, workforce scheduling, and promotional budgeting. This dataset covers daily sales records per store from 2013 to 2015 (1,017,209 records across 1,115 stores, no missing values), enriched with structural store attributes.

## Objectives

- Build an end-to-end ML pipeline to predict `Sales` per store per day
- Compare four models: Linear Regression (baseline), Random Forest, XGBoost, and LightGBM
- Engineer features that add predictive signal without introducing data leakage
- Evaluate with RMSE, MAE, and RMSPE (the official competition metric)

## Key findings

- **Right-skewed sales with strong weekly/seasonal patterns**: mean daily sales €6,956 (median €6,369); Monday is consistently the lowest, climbing to a Thursday peak; December is the peak month.
- **Promotions are the single most controllable driver** of sales volume — a consistent uplift across stores.
- **`Customers` correlates strongly with `Sales`** (r = 0.82) but can't be used directly — in a real forecasting scenario future customer counts are unknown, so using it would be data leakage. It was replaced with a leakage-free historical average of customers per store and day-of-week, computed only from the training fold.

## Results

| Model | RMSPE |
|---|---|
| Linear Regression (baseline) | 0.2177 |
| **XGBoost (best)** | **0.1579** |

XGBoost: RMSE 1,016, MAE 735. LightGBM trails XGBoost by a narrow margin (~0.9 RMSPE points); both tree-based models beat the linear baseline by a wide margin, confirming the sales/feature relationship is fundamentally non-linear.

The two engineered features — `StoreMeanSales` (historical average sales per store) and `AvgCustomers` (historical customer volume per store and day-of-week) — dominate feature importance, ahead of every raw variable. `DayOfWeek`, `Promo`, and `Month` follow.

## Actionable takeaways

1. Promotional scheduling is a primary, quantified lever — prioritize promo days on historically high-traffic periods (Thursday–Saturday, December).
2. Stores with high `StoreMeanSales` are candidates for inventory buffer increases, since they carry larger absolute forecast errors even with controlled proportional error.
3. Adding store-level lagged sales (e.g. previous week's performance) is the most direct path to pushing RMSPE below 0.13 without changing model architecture.

## Tech stack

Python, pandas, scikit-learn, XGBoost, LightGBM, matplotlib/seaborn.

## Data

Rossmann Store Sales dataset (Kaggle) — daily sales records per store (2013–2015) plus store-level structural attributes.

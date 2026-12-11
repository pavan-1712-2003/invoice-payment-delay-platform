# Week 6: Invoice Risk Scoring & Cash-Flow Forecasting

## 1. Project Overview

**Project:** Invoice Payment Delay & Cash-Flow Intelligence Platform  
**Week:** 6 – Risk Scoring and Cash-Flow Forecasting  
**Dataset:** Global B2B Invoice & Payments Dataset

The objective of Week 6 was to develop invoice-level and customer-level payment risk scoring, estimate expected cash collections over 30, 60 and 90 days, and evaluate forecast performance using historical data.

**Important:** The dataset is historical and ends on 22 May 2020. The forecasts in this report are historical analytical estimates, not live forecasts for 2026.

## 2. Invoice-Level Risk Scoring

Each unpaid invoice receives:

- Predicted late-payment probability.
- Expected payment delay in days.
- Risk category: LOW, MEDIUM or HIGH.

### Risk Classification

| Category | Predicted late-payment probability |
|---|---:|
| LOW | Below 30% |
| MEDIUM | 30% to below 60% |
| HIGH | 60% or above |

The predicted probability is the primary risk indicator. Expected delay is reported separately rather than combined into an arbitrary composite score.

### Invoice Risk Results

| Risk category | Invoice count | Percentage |
|---|---:|---:|
| LOW | 5,342 | 55.18% |
| MEDIUM | 1,662 | 17.17% |
| HIGH | 2,677 | 27.65% |
| **Total** | **9,681** | **100%** |

The invoice-level predictions were generated for all 9,681 unpaid invoices.

## 3. Customer-Level Risk Scoring

Customers were grouped using their customer number.

The customer risk score is calculated from the average predicted late-payment probability of their open invoices.

**Formula:**

Customer Risk Score = Average Predicted Late-Payment Probability × 100

### Customer Risk Results

| Risk category | Customer count |
|---|---:|
| HIGH | 302 |
| MEDIUM | 194 |
| LOW | 198 |
| **Total** | **694** |

### Historical Data Confidence

| Confidence level | Customer count |
|---|---:|
| HIGH_HISTORY | 228 |
| MEDIUM_HISTORY | 205 |
| LOW_HISTORY | 189 |
| NO_HISTORY | 72 |
| **Total** | **694** |

Historical information was kept separate from the risk score. Missing historical payment information was not replaced with zero.

The detailed customer report is available in:

`customer_risk_scores.csv`

The simplified submission table is:

`customer_risk_submission.csv`

Outstanding amounts are reported with their respective currencies. USD and CAD exposures are not combined.

## 4. Cash-Flow Forecasting

Cash-flow forecasts were generated for 30, 60 and 90 days.

The forecast uses unpaid invoice amounts, historical collection behaviour, invoice due-date buckets and scenario-based collection probabilities.

Three scenarios were generated:

- **Worst:** Conservative historical collection probability.
- **Expected:** Median historical collection probability.
- **Best:** Optimistic historical collection probability.

Historical monthly collection-rate distributions were used to estimate the scenario probabilities. The 10th, 50th and 90th percentiles represent the worst, expected and best scenarios respectively.

### 4.1 USD Forecast

| Horizon | Worst | Expected | Best |
|---|---:|---:|---:|
| 30 days | $36,669,739.22 | $39,355,193.22 | $41,993,404.57 |
| 60 days | $41,726,384.28 | $42,949,219.49 | $44,030,900.75 |
| 90 days | $43,571,709.09 | $43,819,453.22 | $44,105,117.39 |

### 4.2 CAD Forecast

| Horizon | Worst | Expected | Best |
|---|---:|---:|---:|
| 30 days | CA$3,965,856.28 | CA$4,378,515.84 | CA$4,682,102.52 |
| 60 days | CA$4,632,296.29 | CA$4,795,800.10 | CA$4,939,867.70 |
| 90 days | CA$4,880,416.14 | CA$4,914,432.90 | CA$4,948,885.78 |

### Forecast Charts

- `charts/usd_forecast.png`
- `charts/cad_forecast.png`

The charts compare worst, expected and best collection scenarios at each forecast horizon.

## 5. Historical Backtesting

The forecast was evaluated against subsequent historical collections.

**Forecast error formula:**

Forecast Error = Forecast Amount − Actual Collection Amount

A negative error indicates underforecasting. A positive error indicates overforecasting.

### USD Backtest

| Horizon | Forecast | Actual | Forecast Error |
|---|---:|---:|---:|
| 30 days | $39,355,193.22 | $39,402,636.99 | -$47,443.77 |
| 60 days | $42,949,219.49 | $43,499,260.30 | -$550,040.81 |
| 90 days | $43,819,453.22 | $44,105,117.39 | -$285,664.17 |

### CAD Backtest

| Horizon | Forecast | Actual | Forecast Error |
|---|---:|---:|---:|
| 30 days | CA$4,378,515.84 | CA$4,619,163.58 | -CA$240,647.74 |
| 60 days | CA$4,795,800.10 | CA$4,835,856.22 | -CA$40,056.12 |
| 90 days | CA$4,914,432.90 | CA$4,948,885.78 | -CA$34,452.88 |

The forecasts underpredicted actual collections in all six currency-horizon comparisons.

The backtesting results are historical and should not be interpreted as proof of future forecasting accuracy.

## 6. Cash-Flow KPIs

### USD

- Open invoices: 1,487
- Outstanding amount: $44,105,117.39
- Expected 30-day collections: $39,355,193.22
- Expected 90-day collections: $43,819,453.22
- High-risk customers: 245

### CAD

- Open invoices: 123
- Outstanding amount: CA$4,948,885.78
- Expected 30-day collections: CA$4,378,515.84
- Expected 90-day collections: CA$4,914,432.90
- High-risk customers: 57

## 7. Assumptions and Limitations

1. The dataset is historical and ends on 22 May 2020.
2. Forecasts are based on historical collection patterns, not current business activity.
3. Worst, expected and best scenarios use historical collection-rate percentiles.
4. The 61+ days overdue bucket has limited historical observations, making its estimates less reliable.
5. Historical snapshots overlap, so they are not fully independent observations.
6. The invoice delay regression model was trained on cleared invoices. Applying it to unpaid invoices is an out-of-training-domain use and must be treated cautiously.
7. Risk thresholds of 30% and 60% are operational thresholds, not statistically optimized cutoffs.
8. Customer risk scores represent model-predicted late-payment probability, not confirmed defaults.
9. USD and CAD amounts are kept separate because no currency conversion was applied.
10. All 1,610 invoices in the historical cash-flow backtest eventually cleared by 22 May 2020. The resulting 90-day collection performance is specific to this dataset and should not be generalized.

## 8. Deliverables

| Deliverable | File |
|---|---|
| Invoice risk predictions | `invoice_predictions.csv` |
| Customer risk details | `customer_risk_scores.csv` |
| Customer submission table | `customer_risk_submission.csv` |
| Historical collection rates | `historical_collection_rates.csv` |
| Scenario probabilities | `collection_scenario_probabilities.csv` |
| Cash-flow invoice predictions | `cashflow_invoice_predictions.csv` |
| Cash-flow forecast | `cashflow_forecast.csv` |
| Historical backtest | `cashflow_backtest.csv` |
| Cash-flow KPIs | `cashflow_kpis.csv` |
| USD forecast chart | `charts/usd_forecast.png` |
| CAD forecast chart | `charts/cad_forecast.png` |

## 9. Conclusion

Week 6 implemented invoice-level payment risk scoring, customer-level risk aggregation, scenario-based cash-flow forecasting and historical backtesting.

The system generated predictions for 9,681 unpaid invoices and risk summaries for 694 customers. It produced separate USD and CAD forecasts for 30-, 60- and 90-day horizons and evaluated the expected scenario against historical collections.

The implementation provides a foundation for identifying higher-risk receivables and estimating potential cash collections. Its historical nature, model limitations and currency separation must be considered before operational use.

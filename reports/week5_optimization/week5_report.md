## Task 1 — Baseline Regression Evaluation

Two baseline regression models were established using the training dataset: Mean Baseline and Median Baseline.

The Mean Baseline predicted an average delay of 2.963 days, achieving an MAE of 3.646 days and RMSE of 7.133 days.

The Median Baseline predicted 0 days of delay, achieving an MAE of 2.389 days and RMSE of 7.500 days.

The Median Baseline performed better in terms of MAE, while the Mean Baseline performed better in terms of RMSE. This indicates that large delay values influence the squared-error metric.

These results will serve as reference benchmarks for evaluating the regression models developed in the next tasks.
## Task 2 — Regression Model Comparison

Three regression algorithms were trained and evaluated using the same chronological training and testing split.

The models included Ridge Regression, Random Forest Regressor, and Gradient Boosting Regressor.

Gradient Boosting achieved the best performance, with an MAE of 2.056 days, RMSE of 4.482 days, and R² of 0.603.

Compared with the median baseline, Gradient Boosting reduced MAE by approximately 13.9%. It also reduced RMSE by approximately 37.2% compared with the mean baseline.

Therefore, Gradient Boosting is the leading candidate for further evaluation. Residual analysis and feature leakage checks will be performed before final model selection.
### Task 3 — Handling Skewed Payment Delay Values

The payment delay target showed a strong right-skewed distribution, with a skewness of 7.216 and a maximum delay of 204 days. The 99th percentile was 56 days.

Three approaches were evaluated using Gradient Boosting Regression:

1. Original target: All delay values were retained.
2. Log transformation: The target was transformed using `log1p()` and predictions were converted back using `expm1()`.
3. Capping: Training target values above the 99th percentile (56 days) were capped at 56 days.

The original test target was retained for evaluation.

The capped-target model achieved the best RMSE (4.403) and R² (0.616), while the log-transformed model achieved the lowest MAE (1.622).

Therefore, 99th-percentile capping was selected as the leading approach for further validation. Extreme delays were not removed because they may represent genuine late payments. The original target and uncapped results were preserved for comparison.
### Task 4 — Expected Payment Date Calculation

The predicted payment delay was converted into an expected payment date by adding the predicted number of days to the invoice due date.

The `due_in_date` column was converted into a datetime format using error-safe date parsing. All 2,359 test invoices had valid due dates, with zero missing or invalid values.

Predicted delays were converted into non-negative whole numbers using ceiling rounding. The expected payment date was then calculated using the due date plus the predicted delay.

The output contains Invoice ID, Actual Delay Days, Predicted Delay Days, Due Date, and Expected Payment Date. Actual delay is included because the test dataset contains known payment outcomes. Dates were formatted as YYYY-MM-DD and exported to a CSV file.

The calculation was verified using sample invoices, and the expected payment date correctly reflected the predicted delay.

### Task 5 — Invoice Delay Bucketing

Invoices were grouped into four categories using actual payment delay:

- On time: 0 days
- 1–30 days: 1 to 30 days
- 31–60 days: 31 to 60 days
- More than 60 days: above 60 days

The test dataset contained 2,359 invoices. The distribution was:

| Delay Bucket | Invoice Count | Percentage |
|---|---:|---:|
| On time | 1,414 | 59.94% |
| 1–30 days | 894 | 37.90% |
| 31–60 days | 46 | 1.95% |
| More than 60 days | 5 | 0.21% |

The calculated buckets were compared against the existing binary `late_payment` column. All 2,359 invoices matched their corresponding binary classification, with no mismatches.

The distribution shows substantial class imbalance, particularly in the 60+ days category, which contains only five invoices. This imbalance should be considered before developing a multi-class delay prediction model.

### Task 6 — Residual Analysis

Residuals were calculated as actual payment delay minus predicted payment delay.

Country-level error analysis could not be performed because the processed feature dataset does not contain a country column. Therefore, model errors were investigated using customer, invoice amount, payment terms, and invoice currency instead.

The residual analysis on 2,359 test invoices showed a mean residual of -0.237 days and a median residual of -0.936 days. There were 1,805 overpredictions and 554 underpredictions, indicating a general tendency to overpredict delays. However, some extreme invoices were substantially underpredicted.

Additional error analysis identified the following patterns:

- **Customer:** Several customers had MAE values above 5 days, compared with the overall capped-model MAE of 1.932 days. This suggests customer-specific payment behaviour is not fully captured.
- **Invoice amount:** Prediction errors were relatively similar across the four invoice amount groups. No consistent relationship between higher invoice amounts and higher prediction errors was observed.
- **Payment terms:** Some payment-term categories showed substantially higher errors. Categories with very small sample sizes require further validation.
- **Currency:** CAD invoices had an MAE of 3.55 days, compared with 1.81 days for USD invoices. This indicates a possible difference in prediction performance across currency groups.

A country-level comparison could not be performed because the country column was unavailable in the modelling dataset.

Overall, the model performs reasonably on the majority of invoices but struggles with certain customers, payment terms, and extreme delays. These patterns should be considered in future feature engineering and model improvement.
### Investigation of the Largest Prediction Errors

The ten largest absolute prediction errors were examined to identify individual model failures.

Nine of the ten cases involved underprediction of actual payment delays. The largest error occurred for an invoice with an actual delay of 83 days, while the model predicted only 1.24 days, producing a residual of 81.76 days.

Payment term NAA8 appeared in three of the ten largest errors, suggesting a possible area for further investigation. One substantial overprediction was also identified for an invoice that was paid on time but received a predicted delay of 32.33 days.

These results demonstrate that the model struggles to predict extreme payment delays and occasionally overestimates delays for invoices paid on time. Further work should investigate customer payment histories, rare payment-term categories, and methods for improving predictions at the extremes.

## Task 7 — Invoice ID Lookup Function

A reusable Python function, `lookup_invoice()`, was developed to retrieve invoice details using an Invoice ID.

The function:
- Searches the complete invoice dataset for the requested Invoice ID.
- Handles unknown and duplicate Invoice IDs.
- Prepares invoice features using the same feature columns and fitted preprocessing pipeline used during model training.
- Uses the selected Gradient Boosting regression model to predict payment delay for eligible paid invoices.
- Calculates the expected payment date using the invoice due date and predicted delay.
- Returns an appropriate unavailable status for open invoices because the regression model was trained using paid-invoice records.

**Probability handling:** The selected model is a regression model and does not provide calibrated late-payment probabilities. Therefore, late probability is returned as unavailable (`None`).

**Testing:** A valid paid Invoice ID returned a predicted delay of 2 days and an expected payment date of 2020-03-10. An unknown Invoice ID was handled gracefully with an appropriate not-found status.

**Limitation:** Predictions are currently supported only for paid invoices. Open invoices can be found by the lookup function, but their predictions are marked unavailable. A model trained and validated for open invoices is required to support reliable predictions for them.
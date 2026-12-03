# WEEK 5: REGRESSION & PAYMENT DATE PREDICTION
# Invoice Payment Delay & Cash-Flow Intelligence Platform

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# --------------------------------------------------
# 1. PATHS AND DATA
# --------------------------------------------------

BASE_PATH = r"C:\invioce_data"
DATA_PATH = os.path.join(
    BASE_PATH, "datasets", "processed", "invoices_features_all.parquet"
)
REPORT_PATH = os.path.join(BASE_PATH, "reports")
MODEL_PATH = os.path.join(
    BASE_PATH, "models", "week5_gradient_boosting_capped.joblib"
)

os.makedirs(REPORT_PATH, exist_ok=True)
os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

all_invoices = pd.read_parquet(DATA_PATH)

# This regression target is based on invoices with recorded payment outcomes.
df = all_invoices.loc[all_invoices["is_open"] == 0].copy()
df["delay_days"] = df["payment_delay_days"].clip(lower=0)
df["posting_date"] = pd.to_datetime(df["posting_date"], errors="coerce")


# --------------------------------------------------
# 2. CHRONOLOGICAL TRAIN / TEST SPLIT
# --------------------------------------------------

train = df.loc[df["posting_date"] <= "2019-08-31"].copy()
test = df.loc[
    df["posting_date"].between("2020-02-01", "2020-02-29")
].copy()

feature_columns = [
    "business_code",
    "invoice_currency",
    "document_type",
    "cust_payment_terms",
    "total_open_amount",
    "invoice_year",
    "invoice_month",
    "invoice_day",
    "invoice_day_of_week",
    "payment_term_days",
    "posting_to_due_days",
    "is_due_date_anomaly",
    "has_customer_payment_history",
    "customer_previous_invoice_count",
    "customer_previous_cleared_count",
    "customer_previous_late_rate",
    "customer_previous_avg_delay",
    "customer_previous_median_delay",
]

X_train = train[feature_columns]
X_test = test[feature_columns]
y_train = train["delay_days"].astype(float)
y_test = test["delay_days"].astype(float)


# --------------------------------------------------
# 3. PREPROCESSING AND METRIC HELPER
# --------------------------------------------------

categorical_features = X_train.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_features = [
    column for column in feature_columns
    if column not in categorical_features
]


def build_preprocessor():
    numerical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("num", numerical_pipeline, numerical_features),
        ("cat", categorical_pipeline, categorical_features),
    ])


def calculate_metrics(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": np.sqrt(mean_squared_error(actual, predicted)),
        "R2": r2_score(actual, predicted),
    }


# --------------------------------------------------
# 4. TASK 1: BASELINE MODELS
# --------------------------------------------------

baseline_predictions = {
    "Mean Baseline": np.full(len(y_test), y_train.mean()),
    "Median Baseline": np.full(len(y_test), y_train.median()),
}

baseline_results = []

for name, predictions in baseline_predictions.items():
    baseline_results.append({
        "Model": name,
        **calculate_metrics(y_test, predictions),
    })

baseline_df = pd.DataFrame(baseline_results)
baseline_df.to_csv(
    os.path.join(REPORT_PATH, "week5_baseline.csv"), index=False
)

print("\nTASK 1: BASELINE RESULTS")
print(baseline_df.round(3).to_string(index=False))


# --------------------------------------------------
# 5. TASK 2: TRAIN AND COMPARE REGRESSION MODELS
# --------------------------------------------------

models = {
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=100,
        max_depth=12,
        random_state=42,
        n_jobs=-1,
    ),
    "Gradient Boosting": GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    ),
}

model_results = []

for name, model in models.items():
    pipeline = Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", model),
    ])

    pipeline.fit(X_train, y_train)
    predictions = np.maximum(pipeline.predict(X_test), 0)

    model_results.append({
        "Model": name,
        **calculate_metrics(y_test, predictions),
    })

model_results_df = pd.DataFrame(model_results)
model_results_df.to_csv(
    os.path.join(REPORT_PATH, "week5_model_comparison.csv"),
    index=False,
)

print("\nTASK 2: REGRESSION MODEL COMPARISON")
print(model_results_df.round(3).to_string(index=False))


# --------------------------------------------------
# 6. TASK 3: INSPECT SKEW AND COMPARE TARGET TREATMENTS
# --------------------------------------------------

print("\nTASK 3: TARGET DISTRIBUTION")
print(y_train.describe(
    percentiles=[0.50, 0.75, 0.90, 0.95, 0.99, 0.995, 0.999]
))
print("Target skewness:", round(y_train.skew(), 3))

for days in [30, 60, 90, 120]:
    count = int((y_train > days).sum())
    percentage = count / len(y_train) * 100
    print(f"Delays above {days} days: {count} ({percentage:.2f}%)")

cap_value = y_train.quantile(0.99)
print(f"99th percentile cap: {cap_value:.2f} days")
print("Values above cap:", int((y_train > cap_value).sum()))


def build_gradient_boosting_pipeline():
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("model", GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )),
    ])


# Original target
gb_original = build_gradient_boosting_pipeline()
gb_original.fit(X_train, y_train)
pred_original = np.maximum(gb_original.predict(X_test), 0)

# Log-transformed target
y_train_log = np.log1p(y_train)
gb_log = build_gradient_boosting_pipeline()
gb_log.fit(X_train, y_train_log)
pred_log = np.maximum(np.expm1(gb_log.predict(X_test)), 0)

# 99th-percentile capped target
y_train_capped = y_train.clip(upper=cap_value)
gb_capped = build_gradient_boosting_pipeline()
gb_capped.fit(X_train, y_train_capped)
pred_capped = np.maximum(gb_capped.predict(X_test), 0)

target_predictions = {
    "Original Target": pred_original,
    "Log Transformed": pred_log,
    "99th Percentile Capped": pred_capped,
}

target_results = []

for name, predictions in target_predictions.items():
    target_results.append({
        "Approach": name,
        **calculate_metrics(y_test, predictions),
    })

target_results_df = pd.DataFrame(target_results)
target_results_df.to_csv(
    os.path.join(REPORT_PATH, "week5_target_treatment_comparison.csv"),
    index=False,
)

print("\nTARGET TREATMENT COMPARISON")
print(target_results_df.round(3).to_string(index=False))
print(
    "\nSelected model: Gradient Boosting trained on the "
    "99th-percentile capped target."
)
print("The cap is applied to training targets only; test targets remain unchanged.")


# --------------------------------------------------
# 7. TASK 4: EXPECTED PAYMENT DATE
# --------------------------------------------------

due_dates = pd.to_datetime(test["due_in_date"], errors="coerce")
expected_delay = np.ceil(pred_capped).astype(int)
expected_dates = due_dates + pd.to_timedelta(expected_delay, unit="D")

payment_predictions = pd.DataFrame({
    "Invoice_ID": test["invoice_id"].values,
    "Actual_Delay_Days": y_test.values,
    "Predicted_Delay_Days": expected_delay,
    "Due_Date": due_dates,
    "Expected_Payment_Date": expected_dates,
})

payment_predictions["Due_Date"] = (
    payment_predictions["Due_Date"].dt.strftime("%Y-%m-%d")
)
payment_predictions["Expected_Payment_Date"] = (
    payment_predictions["Expected_Payment_Date"].dt.strftime("%Y-%m-%d")
)

payment_predictions.to_csv(
    os.path.join(REPORT_PATH, "week5_expected_payment_dates.csv"),
    index=False,
)

print("\nTASK 4: EXPECTED PAYMENT DATE SAMPLE")
print(payment_predictions.head(10).to_string(index=False))
print("Missing or invalid due dates:", int(due_dates.isna().sum()))


# --------------------------------------------------
# 8. TASK 5: DELAY BUCKETS
# --------------------------------------------------

residuals_df = test.copy()
residuals_df["actual_delay"] = y_test.to_numpy(dtype=float)
residuals_df["predicted_delay"] = pred_capped

residuals_df["delay_bucket"] = pd.cut(
    residuals_df["actual_delay"],
    bins=[-np.inf, 0, 30, 60, np.inf],
    labels=["On time", "1-30 days", "31-60 days", "More than 60 days"],
)

bucket_counts = (
    residuals_df["delay_bucket"]
    .value_counts(sort=False)
    .rename_axis("Delay Bucket")
    .reset_index(name="Invoice Count")
)

bucket_counts["Percentage"] = (
    bucket_counts["Invoice Count"] / len(residuals_df) * 100
).round(2)

bucket_counts.to_csv(
    os.path.join(REPORT_PATH, "week5_delay_bucket_distribution.csv"),
    index=False,
)

print("\nTASK 5: DELAY BUCKET DISTRIBUTION")
print(bucket_counts.to_string(index=False))

# Compare with the available direct binary late-payment label.
if "late_payment" in residuals_df.columns:
    bucket_comparison = pd.crosstab(
        residuals_df["delay_bucket"],
        residuals_df["late_payment"],
        dropna=False,
    )
    bucket_comparison.to_csv(
        os.path.join(REPORT_PATH, "week5_bucket_vs_late_payment.csv")
    )
    print("\nBUCKET VS BINARY LATE-PAYMENT LABEL")
    print(bucket_comparison)
else:
    print("late_payment column is unavailable; direct comparison was skipped.")


# --------------------------------------------------
# 9. TASK 6: RESIDUAL ANALYSIS AND PLOTS
# --------------------------------------------------

residuals_df["residual"] = (
    residuals_df["actual_delay"] - residuals_df["predicted_delay"]
)
residuals_df["absolute_error"] = residuals_df["residual"].abs()

print("\nTASK 6: RESIDUAL SUMMARY")
print(residuals_df["residual"].describe().round(3))
print("Mean residual:", round(residuals_df["residual"].mean(), 3))
print("Underpredictions:", int((residuals_df["residual"] > 0).sum()))
print("Overpredictions:", int((residuals_df["residual"] < 0).sum()))
print("Exact predictions:", int((residuals_df["residual"] == 0).sum()))

# Predicted versus actual
plot_limit = max(
    float(residuals_df["actual_delay"].max()),
    float(residuals_df["predicted_delay"].max()),
    1,
)

plt.figure(figsize=(8, 6))
plt.scatter(
    residuals_df["actual_delay"],
    residuals_df["predicted_delay"],
    alpha=0.4,
)
plt.plot([0, plot_limit], [0, plot_limit], linestyle="--")
plt.xlabel("Actual Delay (days)")
plt.ylabel("Predicted Delay (days)")
plt.title("Predicted vs Actual Payment Delay")
plt.tight_layout()
plt.savefig(
    os.path.join(REPORT_PATH, "week5_predicted_vs_actual.png"),
    dpi=150,
)
plt.close()

# Residuals versus predicted delay
plt.figure(figsize=(8, 6))
plt.scatter(
    residuals_df["predicted_delay"],
    residuals_df["residual"],
    alpha=0.4,
)
plt.axhline(0, linestyle="--")
plt.xlabel("Predicted Delay (days)")
plt.ylabel("Residual (Actual - Predicted)")
plt.title("Residuals vs Predicted Delay")
plt.tight_layout()
plt.savefig(
    os.path.join(REPORT_PATH, "week5_residual_plot.png"),
    dpi=150,
)
plt.close()

residuals_df.to_csv(
    os.path.join(REPORT_PATH, "week5_residuals.csv"),
    index=False,
)


# --------------------------------------------------
# 10. TASK 6: ERROR ANALYSIS BY BUSINESS FACTOR
# --------------------------------------------------

def save_group_error_analysis(data, group_column, output_name, min_count=1):
    if group_column not in data.columns:
        print(f"{group_column} is unavailable; analysis skipped.")
        return

    grouped = (
        data.groupby(group_column, dropna=False)
        .agg(
            invoice_count=("residual", "size"),
            mean_residual=("residual", "mean"),
            mae=("absolute_error", "mean"),
        )
        .query("invoice_count >= @min_count")
        .sort_values("mae", ascending=False)
    )

    grouped.to_csv(os.path.join(REPORT_PATH, output_name))
    print(f"\nERRORS BY {group_column.upper()}")
    print(grouped.head(15).round(2))


save_group_error_analysis(
    residuals_df, "cust_number", "week5_errors_by_customer.csv", min_count=5
)
save_group_error_analysis(
    residuals_df, "cust_payment_terms", "week5_errors_by_payment_terms.csv"
)
save_group_error_analysis(
    residuals_df, "country", "week5_errors_by_country.csv"
)
save_group_error_analysis(
    residuals_df, "invoice_currency", "week5_errors_by_currency.csv"
)

# Invoice amount quartiles
if "total_open_amount" in residuals_df.columns:
    residuals_df["amount_group"] = pd.qcut(
        residuals_df["total_open_amount"],
        q=4,
        duplicates="drop",
    )
    amount_errors = (
        residuals_df.groupby("amount_group", observed=True)
        .agg(
            invoice_count=("residual", "size"),
            mean_residual=("residual", "mean"),
            mae=("absolute_error", "mean"),
        )
    )
    amount_errors.to_csv(
        os.path.join(REPORT_PATH, "week5_errors_by_invoice_amount.csv")
    )
    print("\nERRORS BY INVOICE AMOUNT")
    print(amount_errors.round(2))

# Save the largest invoice-level errors
error_columns = [
    column for column in [
        "invoice_id",
        "cust_number",
        "country",
        "actual_delay",
        "predicted_delay",
        "residual",
        "total_open_amount",
        "cust_payment_terms",
        "invoice_currency",
    ]
    if column in residuals_df.columns
]

worst_predictions = residuals_df.nlargest(
    10, "absolute_error"
)[error_columns]

worst_predictions.to_csv(
    os.path.join(REPORT_PATH, "week5_top_prediction_errors.csv"),
    index=False,
)

print("\nTOP 10 LARGEST PREDICTION ERRORS")
print(worst_predictions.round(2).to_string(index=False))


# --------------------------------------------------
# 11. TASK 7: INVOICE ID LOOKUP
# --------------------------------------------------

def lookup_invoice(invoice_id):
    invoice = all_invoices.loc[
        all_invoices["invoice_id"].astype(str) == str(invoice_id)
    ]

    if invoice.empty:
        return {
            "Invoice ID": invoice_id,
            "Status": "Invoice not found",
            "Late Probability": None,
            "Expected Delay (Days)": None,
            "Expected Payment Date": None,
        }

    if len(invoice) > 1:
        return {
            "Invoice ID": invoice_id,
            "Status": "Duplicate Invoice ID",
            "Late Probability": None,
            "Expected Delay (Days)": None,
            "Expected Payment Date": None,
        }

    # The model was trained only on invoices with recorded payment outcomes.
    if bool(invoice["is_open"].iloc[0]):
        return {
            "Invoice ID": invoice_id,
            "Status": "Prediction unavailable: model trained on paid invoices only",
            "Late Probability": None,
            "Expected Delay (Days)": None,
            "Expected Payment Date": None,
        }

    invoice_features = invoice[feature_columns]
    predicted_delay = max(0, float(gb_capped.predict(invoice_features)[0]))
    expected_delay = int(np.ceil(predicted_delay))

    due_date = pd.to_datetime(
        invoice["due_in_date"].iloc[0], errors="coerce"
    )

    expected_date = (
        None if pd.isna(due_date)
        else (due_date + pd.Timedelta(days=expected_delay)).strftime("%Y-%m-%d")
    )

    return {
        "Invoice ID": invoice_id,
        "Status": "Success",
        "Late Probability": None,
        "Expected Delay (Days)": expected_delay,
        "Expected Payment Date": expected_date,
    }


print("\nTASK 7: INVOICE LOOKUP")
print(lookup_invoice(test["invoice_id"].iloc[0]))
print(lookup_invoice("UNKNOWN_INVOICE_ID"))


# --------------------------------------------------
# 12. SAVE SELECTED MODEL PIPELINE
# --------------------------------------------------

joblib.dump(gb_capped, MODEL_PATH)

print("\nWEEK 5 COMPLETED")
print("Selected model saved to:", MODEL_PATH)
print("Reports and plots saved to:", REPORT_PATH)

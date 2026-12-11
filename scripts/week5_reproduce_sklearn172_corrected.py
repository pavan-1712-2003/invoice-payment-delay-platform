
import os
import joblib
import numpy as np
import pandas as pd
import sklearn

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# --------------------------------------------------
# 1. PATHS AND VERSION CHECK
# --------------------------------------------------

DATA_PATH = "datasets/processed/invoices_features_all.parquet"
MODEL_PATH = "models/week5_gradient_boosting_capped_172_corrected.joblib"

print("Scikit-learn version:", sklearn.__version__)

if sklearn.__version__ != "1.7.2":
    raise RuntimeError("This script requires scikit-learn 1.7.2")


# --------------------------------------------------
# 2. LOAD AND PREPARE DATA
# --------------------------------------------------

df = pd.read_parquet(DATA_PATH)

df = df[df["is_open"] == 0].copy()

df["posting_date"] = pd.to_datetime(
    df["posting_date"], errors="coerce"
)

df["delay_days"] = df["payment_delay_days"].clip(lower=0)

train = df.loc[
    (df["posting_date"] <= "2019-08-31") &
    (df["clear_date"] <= "2019-08-31")
].copy()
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

print("\nTraining rows:", len(X_train))
print("Testing rows:", len(X_test))


# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

categorical_features = X_train.select_dtypes(
    include=["object", "string", "category"]
).columns.tolist()

numerical_features = [
    column for column in feature_columns
    if column not in categorical_features
]

numerical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("num", numerical_pipeline, numerical_features),
    ("cat", categorical_pipeline, categorical_features),
])


# --------------------------------------------------
# 4. TRAIN CAPPED GRADIENT BOOSTING MODEL
# --------------------------------------------------

cap_value = y_train.quantile(0.99)
y_train_capped = y_train.clip(upper=cap_value)

model = Pipeline([
    ("preprocessor", preprocessor),
    ("model", GradientBoostingRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=3,
        random_state=42,
    )),
])

print("\n99th percentile cap:", round(cap_value, 2))

model.fit(X_train, y_train_capped)

predictions = np.maximum(model.predict(X_test), 0)


# --------------------------------------------------
# 5. EVALUATION
# --------------------------------------------------

mae = mean_absolute_error(y_test, predictions)

rmse = np.sqrt(mean_squared_error(y_test, predictions))

r2 = r2_score(y_test, predictions)

print("\nREPRODUCED MODEL RESULTS")
print("------------------------")
print("MAE:", round(mae, 3))
print("RMSE:", round(rmse, 3))
print("R2:", round(r2, 3))

print("\nORIGINAL BENCHMARK")
print("------------------")
print("MAE: 1.932")
print("RMSE: 4.403")
print("R2: 0.616")


# --------------------------------------------------
# 6. SAVE AS A NEW MODEL
# --------------------------------------------------

os.makedirs("models", exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nNew model saved:", MODEL_PATH)
print("Original model was not modified.")

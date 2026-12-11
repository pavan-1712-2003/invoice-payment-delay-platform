import pandas as pd

results = pd.DataFrame([
    {
        "metric": "Mean Absolute Error (days)",
        "regression": 5.7682,
        "baseline": 8.1665
    },
    {
        "metric": "Median Absolute Error (days)",
        "regression": 2.0836,
        "baseline": 2.0000
    },
    {
        "metric": "Predictions Within 7 Days",
        "regression": 0.8311,
        "baseline": 0.7745
    },
    {
        "metric": "Predictions Within 14 Days",
        "regression": 0.9242,
        "baseline": 0.8621
    }
])

results.to_csv(
    "reports/week6/settlement_model_validation.csv",
    index=False
)

print(results.to_string(index=False))
print("\nValidation report saved successfully.")

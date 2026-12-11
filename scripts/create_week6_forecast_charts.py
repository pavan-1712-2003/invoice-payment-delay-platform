
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FuncFormatter


INPUT_FILE = Path("reports/week6/cashflow_forecast.csv")
OUTPUT_DIR = Path("reports/week6/charts")

SCENARIOS = ["worst", "expected", "best"]
HORIZONS = [30, 60, 90]


def create_currency_chart(df, currency):

    currency_data = df[df["currency"] == currency]

    pivot = currency_data.pivot(
        index="horizon_days",
        columns="scenario",
        values="estimated_collection_amount"
    ).reindex(index=HORIZONS, columns=SCENARIOS)

    x = np.arange(len(HORIZONS))
    width = 0.24

    fig, ax = plt.subplots(figsize=(10, 6))

    for i, scenario in enumerate(SCENARIOS):
        offset = (i - 1) * width

        bars = ax.bar(
            x + offset,
            pivot[scenario],
            width,
            label=scenario.capitalize()
        )

        ax.bar_label(
            bars,
            labels=[
                f"{value / 1_000_000:.2f}M"
                for value in pivot[scenario]
            ],
            padding=3,
            fontsize=8
        )

    symbol = "$" if currency == "USD" else "CA$"

    ax.yaxis.set_major_formatter(
        FuncFormatter(lambda value, _: f"{symbol}{value / 1_000_000:.0f}M")
    )

    ax.set_title(
        f"{currency} Cash-Flow Forecast",
        fontsize=14,
        fontweight="bold"
    )

    ax.set_xlabel("Forecast Horizon (Days)")
    ax.set_ylabel("Estimated Collections")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{day} Days" for day in HORIZONS])
    ax.grid(axis="y", alpha=0.3)

    ax.legend(
        title="Scenario",
        loc="upper left",
        bbox_to_anchor=(1.02, 1),
        borderaxespad=0
    )

    fig.tight_layout(rect=[0, 0, 0.82, 1])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output_file = OUTPUT_DIR / f"{currency.lower()}_forecast.png"

    plt.savefig(output_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Chart saved: {output_file}")


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    df = pd.read_csv(INPUT_FILE)

    for currency in ["USD", "CAD"]:
        create_currency_chart(df, currency)

    print("\nForecast charts created successfully.")


if __name__ == "__main__":
    main()

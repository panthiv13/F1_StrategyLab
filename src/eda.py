
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "2024_bahrain_cleaned.csv"
OUTPUT_DIR = ROOT / "data" / "processed"


def main():

    print("=" * 50)
    print("F1 STRATEGYLAB - EXPLORATORY DATA ANALYSIS")
    print("=" * 50)

    # 2. Load cleaned data
    if not DATA_FILE.exists():
        print("ERROR: Cleaned dataset not found!")
        return

    laps = pd.read_csv(DATA_FILE)

    # 3. Check required columns
    required = ["LapTimeSeconds", "TyreLife", "Compound"]

    missing = [col for col in required if col not in laps.columns]

    if missing:
        print("ERROR: Missing required columns:", missing)
        return

    # 4. Prepare data for plotting
    plot_data = laps[required].copy()

    plot_data["LapTimeSeconds"] = pd.to_numeric(
        plot_data["LapTimeSeconds"], errors="coerce"
    )

    plot_data["TyreLife"] = pd.to_numeric(
        plot_data["TyreLife"], errors="coerce"
    )

    plot_data = plot_data.dropna(subset=required)

    plot_data = plot_data[
        (plot_data["LapTimeSeconds"] > 0) &
        (plot_data["TyreLife"] > 0)
    ]

    if plot_data.empty:
        print("ERROR: No valid data available for plotting.")
        return

    # 5. Calculate median lap time for each tyre age and compound
    summary = (
        plot_data
        .groupby(["Compound", "TyreLife"], as_index=False)
        ["LapTimeSeconds"]
        .median()
    )
    # 5.1 Investigate unusually slow soft-tyre laps
    print("\nSLOWEST SOFT TYRE OBSERVATIONS:")

    slow_soft_laps = (
        plot_data[plot_data["Compound"] == "SOFT"]
        .sort_values("LapTimeSeconds", ascending=False)
        .head(5)
    )

    print(slow_soft_laps.to_string(index=False))

    # 6. Create visualisation
    plt.figure(figsize=(11, 6))

    for compound, group in summary.groupby("Compound"):
        plt.plot(
            group["TyreLife"],
            group["LapTimeSeconds"],
            marker="o",
            label=compound
        )

    plt.title("F1 Bahrain 2024: Tyre Age vs Median Lap Time")
    plt.xlabel("Tyre Age (Laps)")
    plt.ylabel("Median Lap Time (Seconds)")
    plt.legend(title="Tyre Compound")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    # 7. Save graph
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    output = OUTPUT_DIR / "tyre_age_vs_lap_time.png"

    plt.savefig(output, dpi=150)
    plt.show()

    print("\nGRAPH CREATED SUCCESSFULLY!")
    print("Valid observations:", len(plot_data))
    print("Graph saved at:", output)


if __name__ == "__main__":
    main()


from pathlib import Path
import pandas as pd


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]

RAW_FILE = ROOT / "data" / "raw" / "2024_bahrain_laps.csv"
PROCESSED_DIR = ROOT / "data" / "processed"


def main():

    print("=" * 55)
    print("F1 STRATEGYLAB - DATA PREPROCESSING")
    print("=" * 55)

    # 2. Load raw data
    if not RAW_FILE.exists():
        print("\nERROR: Raw dataset not found!")
        print("Expected location:", RAW_FILE)
        return

    laps = pd.read_csv(RAW_FILE)

    print("\nOriginal dataset shape:", laps.shape)

    # 3. Convert lap time into seconds
    if "LapTime" in laps.columns:
        laps["LapTimeSeconds"] = pd.to_timedelta(
            laps["LapTime"],
            errors="coerce"
        ).dt.total_seconds()

    elif "LapTimeSeconds" not in laps.columns:
        print("ERROR: No lap-time column found!")
        return

    # 4. Remove invalid lap times
    print("\nMissing lap times:")
    print(laps["LapTimeSeconds"].isna().sum())

    clean_laps = laps.dropna(
        subset=["LapTimeSeconds"]
    ).copy()

    clean_laps = clean_laps[
        clean_laps["LapTimeSeconds"] > 0
    ].copy()

    print("\nRows after removing invalid lap times:")
    print(clean_laps.shape)

    # 5. Remove pit-in and pit-out laps
    if "PitInTime" in clean_laps.columns:
        clean_laps = clean_laps[
            clean_laps["PitInTime"].isna()
        ].copy()

    if "PitOutTime" in clean_laps.columns:
        clean_laps = clean_laps[
            clean_laps["PitOutTime"].isna()
        ].copy()

    print("\nRows after removing pit-in/out laps:")
    print(clean_laps.shape)

    # 6. Save cleaned dataset
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output = PROCESSED_DIR / "2024_bahrain_cleaned.csv"

    clean_laps.to_csv(output, index=False)

    print("\nPREPROCESSING COMPLETED!")
    print("Final dataset shape:", clean_laps.shape)
    print("Saved at:", output)

    # 7. Cleaned data validation
    print("\n--- CLEANED DATA VALIDATION ---")

    important_columns = [
        "LapTimeSeconds",
        "Compound",
        "TyreLife",
        "TrackStatus"
    ]

    available_columns = [
        col for col in important_columns
        if col in clean_laps.columns
    ]

    print("\nMissing values:")
    print(clean_laps[available_columns].isna().sum())

    if "Compound" in clean_laps.columns:
        print("\nTyre compound distribution:")
        print(clean_laps["Compound"].value_counts(dropna=False))

    if "TrackStatus" in clean_laps.columns:
        print("\nTrack status distribution:")
        print(clean_laps["TrackStatus"].value_counts(dropna=False))

    print("\nLap time summary:")
    print(clean_laps["LapTimeSeconds"].describe())

    # 8. Feature inspection
    print("\n--- FEATURE INSPECTION ---")

    features = [
        "LapTimeSeconds",
        "TyreLife",
        "Compound",
        "LapNumber",
        "Stint",
        "TrackTemp",
        "TrackStatus"
    ]

    for feature in features:

        if feature in clean_laps.columns:
            print(f"\n{feature}:")
            print(clean_laps[feature].head())

        else:
            print(f"\n{feature}: NOT AVAILABLE")

    print("\n" + "=" * 55)
    print("DATA PREPROCESSING AND FEATURE INSPECTION COMPLETE!")
    print("=" * 55)


if __name__ == "__main__":
    main()

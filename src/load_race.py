
from pathlib import Path

import tif1
import pandas as pd


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"


# --------------------------------------------------
# 2. LOAD RACE DATA
# --------------------------------------------------

def main():

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 50)
    print("F1 STRATEGYLAB - DATA COLLECTION")
    print("=" * 50)

    print("\nLoading 2024 Bahrain Grand Prix...")

    session = tif1.get_session(
        2024,
        "Bahrain Grand Prix",
        "Race"
    )

    laps = session.laps.copy()

    if laps.empty:
        print("ERROR: No lap data was returned.")
        return

    print("\nDATA LOADED SUCCESSFULLY!")

    # --------------------------------------------------
    # 3. BASIC DATA INFORMATION
    # --------------------------------------------------

    print("\nDATASET SHAPE:")
    print("Rows and columns:", laps.shape)

    print("\nAVAILABLE COLUMNS:")
    print(laps.columns.tolist())

    print("\nDATA INFORMATION:")
    laps.info()

    # --------------------------------------------------
    # 4. MISSING VALUES
    # --------------------------------------------------

    print("\nMISSING VALUES:")
    print(laps.isnull().sum().to_string())

    # --------------------------------------------------
    # 5. TYRE COMPOUND ANALYSIS
    # --------------------------------------------------

    print("\nTYRE COMPOUNDS:")

    if "Compound" in laps.columns:
        print(laps["Compound"].value_counts(dropna=False))
    else:
        print("Compound column not found.")

    # --------------------------------------------------
    # 6. INVALID LAP CHECKS
    # --------------------------------------------------

    print("\nINVALID LAP CHECK:")

    if "LapTime" in laps.columns:
        print(
            "Missing lap times:",
            laps["LapTime"].isna().sum()
        )

    if "PitInTime" in laps.columns:
        print(
            "Pit-in laps:",
            laps["PitInTime"].notna().sum()
        )

    if "PitOutTime" in laps.columns:
        print(
            "Pit-out laps:",
            laps["PitOutTime"].notna().sum()
        )

    # --------------------------------------------------
    # 7. TRACK STATUS
    # --------------------------------------------------

    print("\nTRACK STATUS COUNTS:")

    if "TrackStatus" in laps.columns:
        print(laps["TrackStatus"].value_counts(dropna=False))
    else:
        print("TrackStatus column not found.")

    # --------------------------------------------------
    # 8. FIRST FIVE LAP RECORDS
    # --------------------------------------------------

    print("\nFIRST FIVE LAPS:")
    print(laps.head().to_string())

    # --------------------------------------------------
    # 9. SAVE RAW DATA
    # --------------------------------------------------

    output = RAW_DIR / "2024_bahrain_laps.csv"

    laps.to_csv(output, index=False)

    print("\n" + "=" * 50)
    print("DATA COLLECTION COMPLETED!")
    print("=" * 50)

    print("\nTotal laps:", len(laps))
    print("Total columns:", len(laps.columns))
    print("CSV saved at:", output)


# --------------------------------------------------
# 10. RUN PROGRAM
# --------------------------------------------------

if __name__ == "__main__":
    main()

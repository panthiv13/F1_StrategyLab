
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

input_path = ROOT / "data" / "raw" / "2024_saudi_laps.csv"
output_path = ROOT / "data" / "processed" / "2024_saudi_cleaned.csv"

print("Loading Saudi race data...")

df = pd.read_csv(input_path)

# Convert lap time into seconds
df["LapTimeSeconds"] = pd.to_timedelta(
    df["LapTime"], errors="coerce"
).dt.total_seconds()

# Remove missing lap times
df = df.dropna(subset=["LapTimeSeconds"])

# Remove pit-in and pit-out laps
for column in ["PitInTime", "PitOutTime"]:
    if column in df.columns:
        df = df[df[column].isna()]

# Keep valid lap times
df = df[df["LapTimeSeconds"] > 0]

output_path.parent.mkdir(parents=True, exist_ok=True)
df.to_csv(output_path, index=False)

print("\nSAUDI DATA CLEANED!")
print("Remaining laps:", len(df))
print("Saved to:", output_path)


import pandas as pd
import os

print("Loading Australian GP data...")

df = pd.read_csv("data/raw/2024_australia_laps.csv")

print("Original rows:", len(df))

# Convert lap time to seconds
df["LapTimeSeconds"] = pd.to_timedelta(
    df["LapTime"], errors="coerce"
).dt.total_seconds()

# Remove missing lap times
df = df.dropna(subset=["LapTimeSeconds"])

# Remove pit-in and pit-out laps
df = df[df["PitInTime"].isna()]
df = df[df["PitOutTime"].isna()]

# Keep valid positive lap times
df = df[df["LapTimeSeconds"] > 0]

os.makedirs("data/processed", exist_ok=True)

df.to_csv(
    "data/processed/2024_australia_cleaned.csv",
    index=False
)

print("\nAUSTRALIAN DATA CLEANED!")
print("Remaining rows:", len(df))
print("Saved successfully!")

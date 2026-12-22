
from pathlib import Path
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "random_forest_model.pkl"
DATA_PATH = ROOT / "data" / "processed" / "2024_saudi_cleaned.csv"

FEATURES = [
    "TyreLife",
    "Compound",
    "LapNumber",
    "Stint",
    "TrackTemp",
    "Driver",
    "Team"
]

print("Loading trained model...")
model = joblib.load(MODEL_PATH)

print("Loading Saudi validation data...")
df = pd.read_csv(DATA_PATH)

# Check required columns
missing = [col for col in FEATURES + ["LapTimeSeconds"]
           if col not in df.columns]

if missing:
    raise ValueError(f"Missing required columns: {missing}")

# Prepare features and actual lap times
X = df[FEATURES].copy()
y = df["LapTimeSeconds"]

# Predict lap times
predictions = model.predict(X)

# Calculate evaluation metrics
mae = mean_absolute_error(y, predictions)
rmse = mean_squared_error(y, predictions) ** 0.5
r2 = r2_score(y, predictions)

print("\n========== SAUDI MODEL VALIDATION ==========")
print(f"Total laps tested: {len(df)}")
print(f"MAE:  {mae:.3f} seconds")
print(f"RMSE: {rmse:.3f} seconds")
print(f"R2:   {r2:.3f}")

print("\nValidation completed!")

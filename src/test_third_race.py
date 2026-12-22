
import pandas as pd
import joblib

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error, r2_score

print("Loading multi-race model...")

model = joblib.load("models/multi_race_model.pkl")

print("Loading Australian GP data...")

df = pd.read_csv(
    "data/processed/2024_australia_cleaned.csv"
)

FEATURES = [
    "TyreLife",
    "Compound",
    "LapNumber",
    "Stint",
    "TrackTemp",
    "Driver",
    "Team"
]

X = df[FEATURES]
y = df["LapTimeSeconds"]

print("Predicting Australian lap times...")

predictions = model.predict(X)

mae = mean_absolute_error(y, predictions)
rmse = mean_squared_error(y, predictions) ** 0.5
r2 = r2_score(y, predictions)

print("\n========== AUSTRALIAN GP TEST ==========")
print("Total laps:", len(df))
print(f"MAE:  {mae:.3f} seconds")
print(f"RMSE: {rmse:.3f} seconds")
print(f"R2:   {r2:.3f}")

print("\nAUSTRALIAN GP TEST COMPLETED!")

results = pd.DataFrame({
    "ActualLapTime": y,
    "PredictedLapTime": predictions
})

results.to_csv(
    "data/processed/australia_predictions.csv",
    index=False
)

print("Predictions saved successfully!")

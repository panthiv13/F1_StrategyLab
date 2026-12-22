
from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "random_forest_model.pkl"

# Load the trained model
model = joblib.load(MODEL_PATH)

# Create one example lap
new_lap = pd.DataFrame([{
    "TyreLife": 5,
    "Compound": "MEDIUM",
    "LapNumber": 20,
    "Stint": 2,
    "TrackTemp": 30,
    "Driver": "VER",
    "Team": "Red Bull Racing"
}])

# Predict lap time
prediction = model.predict(new_lap)

print("F1 STRATEGYLAB")
print("-------------------------")
print("Predicted lap time:", round(prediction[0], 3), "seconds")

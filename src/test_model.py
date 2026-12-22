from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "random_forest_model.pkl"

model = joblib.load(MODEL_PATH)

print("MODEL LOADED SUCCESSFULLY!")
print("Model type:", type(model).__name__)
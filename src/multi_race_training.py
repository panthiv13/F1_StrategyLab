
from pathlib import Path

import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"

# Race datasets
RACE_FILES = [
    DATA_DIR / "2024_bahrain_cleaned.csv",
    DATA_DIR / "2024_saudi_cleaned.csv"
]

FEATURES = [
    "TyreLife",
    "Compound",
    "LapNumber",
    "Stint",
    "TrackTemp",
    "Driver",
    "Team"
]

TARGET = "LapTimeSeconds"


def main():

    print("=" * 55)
    print("F1 STRATEGYLAB - MULTI-RACE TRAINING")
    print("=" * 55)

    race_data = []

    # 1. Load both race datasets
    for file_path in RACE_FILES:

        if not file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {file_path}"
            )

        df = pd.read_csv(file_path)

        df["Race"] = file_path.stem

        race_data.append(df)

        print(f"Loaded {file_path.name}: {len(df)} laps")

    # 2. Combine datasets
    data = pd.concat(race_data, ignore_index=True)

    # 3. Check required columns
    missing = [
        col for col in FEATURES + [TARGET]
        if col not in data.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # 4. Clean essential values
    data[TARGET] = pd.to_numeric(
        data[TARGET], errors="coerce"
    )

    data = data.dropna(subset=[TARGET])

    X = data[FEATURES].copy()
    y = data[TARGET].copy()

    # 5. Preprocessing
    numeric_features = [
        "TyreLife",
        "LapNumber",
        "Stint",
        "TrackTemp"
    ]

    categorical_features = [
        "Compound",
        "Driver",
        "Team"
    ]

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_features),
        ("categorical", categorical_pipeline, categorical_features)
    ])

    # 6. Build Random Forest model
    model = Pipeline([
        ("preprocessor", preprocessor),
        ("regressor", RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        ))
    ])

    # 7. Random train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42
    )

    print("\nTraining improved model...")

    model.fit(X_train, y_train)

    # 8. Evaluate model
    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = mean_squared_error(y_test, predictions) ** 0.5
    r2 = r2_score(y_test, predictions)

    print("\n========== MULTI-RACE MODEL RESULTS ==========")
    print("Total laps:", len(data))
    print("Training laps:", len(X_train))
    print("Testing laps:", len(X_test))

    print(f"MAE:  {mae:.3f} seconds")
    print(f"RMSE: {rmse:.3f} seconds")
    print(f"R2:   {r2:.3f}")

    # 9. Save separate model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "multi_race_model.pkl"

    joblib.dump(model, model_path)

    print("\nNew model saved successfully!")
    print("Location:", model_path)

    print("\nOriginal Bahrain model was NOT changed.")
    print("EXPERIMENT COMPLETED!")


if __name__ == "__main__":
    main()

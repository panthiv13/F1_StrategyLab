
from pathlib import Path

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# 1. Project paths
ROOT = Path(__file__).resolve().parents[1]

DATA_FILE = ROOT / "data" / "processed" / "2024_bahrain_cleaned.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"


def main():

    print("=" * 55)
    print("F1 STRATEGYLAB - ML MODEL COMPARISON")
    print("=" * 55)

    # 2. Load cleaned data
    if not DATA_FILE.exists():
        print("ERROR: Cleaned dataset not found!")
        return

    data = pd.read_csv(DATA_FILE)

    # 3. Select available features
    possible_features = [
        "TyreLife",
        "Compound",
        "LapNumber",
        "Stint",
        "TrackTemp",
        "Driver",
        "Team"
    ]

    features = [
        col for col in possible_features
        if col in data.columns
    ]

    target = "LapTimeSeconds"

    if target not in data.columns or not features:
        print("ERROR: Required columns are missing!")
        return

    # 4. Prepare X and y
    X = data[features].copy()
    y = pd.to_numeric(data[target], errors="coerce")

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        col for col in features
        if col not in numeric_features
    ]

    for col in numeric_features:
        X[col] = pd.to_numeric(X[col], errors="coerce")

    # Remove invalid target values
    valid_rows = y.notna() & (y > 0)

    X = X.loc[valid_rows]
    y = y.loc[valid_rows]

    if len(X) < 10:
        print("ERROR: Not enough valid rows to train the models.")
        return

    print("\nFeatures used:", features)
    print("Dataset shape:", X.shape)

    # 5. Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("\nTraining rows:", len(X_train))
    print("Testing rows:", len(X_test))

    # 6. Create preprocessing pipeline
    def create_preprocessor():

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ])

        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])

        return ColumnTransformer([
            ("numeric", numeric_pipeline, numeric_features),
            ("categorical", categorical_pipeline, categorical_features)
        ])

    # 7. Define models
    models = {
        "Linear Regression": LinearRegression(),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            random_state=42,
            min_samples_leaf=2,
            n_jobs=-1
        )
    }

    results = []
    trained_models = {}

    # 8. Train and evaluate models
    for model_name, regressor in models.items():

        print(f"\nTraining {model_name}...")

        model = Pipeline([
            ("preprocessing", create_preprocessor()),
            ("regressor", regressor)
        ])

        model.fit(X_train, y_train)
        
        trained_models[model_name] = model

        # Save the trained Random Forest pipeline
        if model_name == "Random Forest":

            MODEL_DIR.mkdir(parents=True, exist_ok=True)

            model_path = MODEL_DIR / "random_forest_model.pkl"

            joblib.dump(model, model_path)

            print("\nRandom Forest model saved successfully!")
            print("Saved at:", model_path)

        # Make predictions
        predictions = model.predict(X_test)

        # Evaluate model
        mae = mean_absolute_error(y_test, predictions)

        rmse = mean_squared_error(
            y_test,
            predictions
        ) ** 0.5

        r2 = r2_score(y_test, predictions)

        results.append({
            "Model": model_name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2
        })

        print(f"{model_name} completed!")

    # 9. Display model comparison
    results_df = pd.DataFrame(results)

    print("\n" + "=" * 55)
    print("MODEL PERFORMANCE COMPARISON")
    print("=" * 55)

    print(results_df.to_string(index=False))

    # 10. Identify best model
    best_model = results_df.loc[
        results_df["MAE"].idxmin()
    ]

    print("\nBEST MODEL BASED ON MAE:")
    print(best_model["Model"])

    print(f"MAE:  {best_model['MAE']:.3f} seconds")
    print(f"RMSE: {best_model['RMSE']:.3f} seconds")
    print(f"R2:   {best_model['R2']:.3f}")

    # 11. Save comparison results
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    output_file = PROCESSED_DIR / "model_comparison.csv"

    results_df.to_csv(output_file, index=False)

    print("\nComparison saved at:", output_file)

    print("\n" + "=" * 55)
    print("MODEL COMPARISON COMPLETED SUCCESSFULLY!")
    print("=" * 55)


if __name__ == "__main__":
    main()


from pathlib import Path
import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "multi_race_model.pkl"
DATA_PATH = ROOT / "data" / "processed" / "2024_bahrain_cleaned.csv"

TOTAL_LAPS = 57
PIT_STOP_LOSS = 22

FEATURES = [
    "TyreLife",
    "Compound",
    "LapNumber",
    "Stint",
    "TrackTemp",
    "Driver",
    "Team"
]

STRATEGIES = {
    "Strategy A": {
        "tyres": ["MEDIUM", "HARD"],
        "laps": [25, 32]
    },
    "Strategy B": {
        "tyres": ["SOFT", "MEDIUM", "HARD"],
        "laps": [15, 20, 22]
    },
    "Strategy C": {
        "tyres": ["HARD", "MEDIUM"],
        "laps": [32, 25]
    }
}


def load_resources():
    model = joblib.load(MODEL_PATH)
    data = pd.read_csv(DATA_PATH)

    required = FEATURES + ["LapTimeSeconds"]
    missing = [col for col in required if col not in data.columns]

    if missing:
        raise ValueError(f"Missing dataset columns: {missing}")

    return model, data


def simulate_strategies():
    model, data = load_resources()

    data = data.dropna(subset=["Driver", "Team"])

    if data.empty:
        raise ValueError("No valid driver/team records found.")

    example = data.iloc[0]

    driver = example["Driver"]
    team = example["Team"]

    track_temp = pd.to_numeric(
        data["TrackTemp"], errors="coerce"
    ).median()

    if pd.isna(track_temp):
        track_temp = 30

    results = []
    lap_predictions = []

    for name, strategy in STRATEGIES.items():

        tyres = strategy["tyres"]
        stint_lengths = strategy["laps"]

        if sum(stint_lengths) != TOTAL_LAPS:
            continue

        if len(set(tyres)) < 2:
            continue

        lap_data = []
        current_lap = 1

        for stint_number, (tyre, stint_length) in enumerate(
            zip(tyres, stint_lengths), start=1
        ):

            for tyre_age in range(1, stint_length + 1):

                lap_data.append({
                    "TyreLife": tyre_age,
                    "Compound": tyre,
                    "LapNumber": current_lap,
                    "Stint": stint_number,
                    "TrackTemp": track_temp,
                    "Driver": driver,
                    "Team": team
                })

                current_lap += 1

        prediction_data = pd.DataFrame(lap_data)[FEATURES]

        predicted_times = model.predict(prediction_data)

        pit_stops = len(tyres) - 1
        pit_loss = pit_stops * PIT_STOP_LOSS

        driving_time = predicted_times.sum()
        total_time = driving_time + pit_loss

        results.append({
            "Strategy": name,
            "Pit Stops": pit_stops,
            "Driving Time": driving_time,
            "Pit Loss": pit_loss,
            "Total Time": total_time
        })

        for index, row in prediction_data.iterrows():
            lap_predictions.append({
                "Strategy": name,
                "Lap": row["LapNumber"],
                "Tyre": row["Compound"],
                "Tyre Age": row["TyreLife"],
                "Predicted Lap Time": predicted_times[index]
            })

    results_df = pd.DataFrame(results)
    laps_df = pd.DataFrame(lap_predictions)

    if results_df.empty:
        raise ValueError("No valid strategies were simulated.")

    results_df = results_df.sort_values("Total Time").reset_index(drop=True)

    output_dir = ROOT / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    results_df.to_csv(
        output_dir / "strategy_comparison.csv",
        index=False
    )

    laps_df.to_csv(
        output_dir / "lap_predictions.csv",
        index=False
    )

    return results_df, laps_df


if __name__ == "__main__":
    results, laps = simulate_strategies()

    print("\nF1 STRATEGYLAB RESULTS")
    print(results.round(2).to_string(index=False))

    best = results.iloc[0]

    print("\nBest predicted strategy:", best["Strategy"])
    print("Predicted total time:", round(best["Total Time"], 2), "seconds")
    print("\nSimulation completed!")


import pandas as pd
import numpy as np

df = pd.read_csv(
    "data/processed/australia_predictions.csv"
)

df["Error"] = df["ActualLapTime"] - df["PredictedLapTime"]
df["AbsoluteError"] = df["Error"].abs()

print("\n===== AUSTRALIA ERROR DIAGNOSTICS =====")

print("\nActual lap-time statistics:")
print(df["ActualLapTime"].describe())

print("\nPredicted lap-time statistics:")
print(df["PredictedLapTime"].describe())

print("\nError statistics:")
print(df["Error"].describe())

print("\nWorst 10 predictions:")
print(
    df.nlargest(10, "AbsoluteError")[
        ["ActualLapTime", "PredictedLapTime", "Error"]
    ].to_string(index=False)
)

print("\nAverage actual lap time:", 
      round(df["ActualLapTime"].mean(), 3))

print("Average predicted lap time:",
      round(df["PredictedLapTime"].mean(), 3))

print("\nDiagnostic completed!")


import tif1
import os

print("Loading 2024 Australian Grand Prix...")

session = tif1.get_session(
    2024,
    "Australian Grand Prix",
    "Race"
)

laps = session.laps.copy()

os.makedirs("data/raw", exist_ok=True)

laps.to_csv(
    "data/raw/2024_australia_laps.csv",
    index=False
)

print("\nAUSTRALIAN GP DATA LOADED!")
print("Total laps:", len(laps))
print("\nColumns:")
print(laps.columns.tolist())
print("\nFirst 5 rows:")
print(laps.head())

import tif1
import os

print("Loading 2024 Australian Grand Prix...")

session = tif1.get_session(
    2024,
    "Australian Grand Prix",
    "Race"
)

laps = session.laps.copy()

os.makedirs("data/raw", exist_ok=True)

laps.to_csv(
    "data/raw/2024_australia_laps.csv",
    index=False
)

print("\nAUSTRALIAN GP DATA LOADED!")
print("Total laps:", len(laps))
print("\nColumns:")
print(laps.columns.tolist())
print("\nFirst 5 rows:")
print(laps.head())

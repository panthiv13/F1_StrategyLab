
from pathlib import Path
import tif1

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "data" / "raw"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Loading 2024 Saudi Arabian Grand Prix...")

session = tif1.get_session(
    2024,
    "Saudi Arabian Grand Prix",
    "Race"
)

laps = session.laps.copy()

output_path = OUTPUT_DIR / "2024_saudi_laps.csv"
laps.to_csv(output_path, index=False)

print("\nSAUDI RACE DATA LOADED!")
print("Total laps:", len(laps))
print("Saved to:", output_path)
print("\nColumns:")
print(laps.columns.tolist())

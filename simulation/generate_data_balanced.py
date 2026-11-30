from pathlib import Path
import numpy as np
import pandas as pd
from crop_rules import CROP_RULES

ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = ROOT / "data" / "simulated_crop_data_balanced.csv"
ROOT.joinpath("data").mkdir(exist_ok=True)

rng = np.random.default_rng(42)

districts = ["Mukono", "Luweero", "Wakiso"]
seasons = ["First rains (Mar-May)", "Second rains (Sep-Nov)"]
records_per_crop = 300
OVERLAP = 0.25  # share of records borrowing another crop's rain/temp/N/K

crops = list(CROP_RULES)
rows = []

for crop, rule in CROP_RULES.items():
    for _ in range(records_per_crop):
        other = rule
        if rng.random() < OVERLAP:
            other = CROP_RULES[rng.choice([c for c in crops if c != crop])]

        rows.append([
            rng.choice(districts),
            rng.choice(seasons),
            rng.choice(rule["soil"]),
            round(rng.uniform(*rule["ph"]), 1),
            int(rng.uniform(*other["rain"])),
            round(rng.uniform(*other["temp"]), 1),
            round(rng.uniform(*rule["humidity"]), 1),
            int(rng.integers(other["N"][0], other["N"][1] + 1)),
            int(rng.integers(rule["P"][0], rule["P"][1] + 1)),
            int(rng.integers(other["K"][0], other["K"][1] + 1)),
            crop,
        ])

df = pd.DataFrame(rows, columns=[
    "district", "season", "soil_type", "ph", "rainfall_mm",
    "temperature_c", "humidity", "N", "P", "K", "recommended_crop",
])
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df.to_csv(OUTPUT_PATH, index=False)

print(f"Created {len(df)} balanced simulated records.")
print(f"Saved to: {OUTPUT_PATH}")
print(df["recommended_crop"].value_counts())
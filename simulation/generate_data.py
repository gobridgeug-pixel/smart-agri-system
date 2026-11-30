from pathlib import Path
import numpy as np
import pandas as pd
from crop_rules import CROP_RULES

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUTPUT_PATH = DATA_DIR / "simulated_crop_data.csv"

# Create the data folder automatically if it does not exist
DATA_DIR.mkdir(parents=True, exist_ok=True)

np.random.seed(42)

districts = ["Mukono", "Luweero", "Wakiso"]

seasons = [
    "First rains (Mar-May)",
    "Second rains (Sep-Nov)"
]

soils = [
    "Sandy",
    "Sandy loam",
    "Loamy",
    "Clay loam"
]

# Drainage levels:
# 1 = water stays for long
# 2 = sometimes
# 3 = water drains well
drainage_levels = [1, 2, 3]

# We want 300 examples for each crop
target_per_crop = 300
generated = 0

# Count how many examples each crop has
crop_counts = {
    crop: 0 for crop in CROP_RULES
}

rows = []

# Keep generating until every crop has enough examples
while generated < len(CROP_RULES) * target_per_crop:

    district = np.random.choice(districts)
    season = np.random.choice(seasons)
    soil = np.random.choice(soils)
    drainage = np.random.choice(drainage_levels)

    ph = round(np.random.uniform(4.5, 8.0), 1)
    rain = int(np.random.uniform(350, 1200))
    temp = round(np.random.uniform(17, 35), 1)
    humidity = round(np.random.uniform(50, 95), 1)

    n = np.random.randint(20, 140)
    p = np.random.randint(10, 80)
    k = np.random.randint(10, 120)

    suitable = []

    # Check which crops match the conditions
    for crop_name, rule in CROP_RULES.items():

        drainage_range = rule.get("drainage", (1, 3))
        if (
            rule["ph"][0] <= ph <= rule["ph"][1]
            and rule["rain"][0] <= rain <= rule["rain"][1]
            and rule["temp"][0] <= temp <= rule["temp"][1]
            and soil in rule["soil"]
            and drainage_range[0] <= drainage <= drainage_range[1]
        ):
            suitable.append(crop_name)

    if suitable:

        # Prefer crops that still need more examples
        available_crops = [
            crop_name for crop_name in suitable
            if crop_counts[crop_name] < target_per_crop
        ]

        if available_crops:
            crop = available_crops[0]
        else:
            crop = suitable[0]

    else:

        # If no crop matches perfectly,
        # choose the crop with the closest conditions
        best_crop = None
        best_score = -1

        for crop_name, rule in CROP_RULES.items():

            score = 0

            if rule["ph"][0] <= ph <= rule["ph"][1]:
                score += 1

            if rule["rain"][0] <= rain <= rule["rain"][1]:
                score += 1

            if rule["temp"][0] <= temp <= rule["temp"][1]:
                score += 1

            if soil in rule["soil"]:
                score += 1

            drainage_range = rule.get("drainage", (1, 3))
            if drainage_range[0] <= drainage <= drainage_range[1]:
                score += 1

            if score > best_score:
                best_score = score
                best_crop = crop_name

        crop = best_crop

    # Count the crop only if it is one of our real crops
    if crop in crop_counts:
        crop_counts[crop] += 1
        generated += 1

    rows.append([
        district,
        season,
        soil,
        drainage,
        ph,
        rain,
        temp,
        humidity,
        n,
        p,
        k,
        crop
    ])

# Create the final dataset
df = pd.DataFrame(rows, columns=[
    "district",
    "season",
    "soil_type",
    "drainage_score",
    "ph",
    "rainfall_mm",
    "temperature_c",
    "humidity",
    "N",
    "P",
    "K",
    "recommended_crop"
])

# Save the dataset
df.to_csv(
    OUTPUT_PATH,
    index=False
)

print("Created", len(df), "simulated records")

print("\nCrop balance:")
print(df["recommended_crop"].value_counts())
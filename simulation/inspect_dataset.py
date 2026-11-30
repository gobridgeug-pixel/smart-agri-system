from pathlib import Path
from datetime import datetime
import hashlib
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "data" / "simulated_crop_data.csv"
REPORT_PATH = ROOT / "dataset_inspection_report.txt"

if not CSV_PATH.is_file():
    raise FileNotFoundError(
        f"Dataset not found at:\n{CSV_PATH}\n"
        "Check that the CSV is inside your project's data folder."
    )

df = pd.read_csv(CSV_PATH)
report = []


def section(title, content):
    report.append(
        f"\n{'=' * 72}\n{title}\n{'=' * 72}\n{content}\n"
    )


section(
    "FILE INFORMATION",
    "\n".join([
        f"File: {CSV_PATH}",
        f"Size in bytes: {CSV_PATH.stat().st_size}",
        "Last modified: "
        + datetime.fromtimestamp(
            CSV_PATH.stat().st_mtime
        ).isoformat(timespec="seconds"),
        f"SHA-256: {hashlib.sha256(CSV_PATH.read_bytes()).hexdigest()}",
        f"Data records, excluding header: {len(df)}",
        f"Columns: {len(df.columns)}",
        f"Column names: {list(df.columns)}",
        f"Drainage column present: {'drainage_score' in df.columns}",
    ]),
)

section(
    "COLUMN TYPES",
    df.dtypes.to_string(),
)

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean().mul(100).round(2),
    "distinct_values": df.nunique(dropna=True),
})

section("MISSING AND DISTINCT VALUES", missing.to_string())

section(
    "DUPLICATE RECORDS",
    f"Duplicate full rows after the first occurrence: "
    f"{df.duplicated().sum()}",
)

target = "recommended_crop"
features = [column for column in df.columns if column != target]

if target in df.columns:
    counts = df[target].value_counts(dropna=False)

    distribution = pd.DataFrame({
        "records": counts,
        "percent": counts.div(len(df)).mul(100).round(2),
    })

    section("CROP DISTRIBUTION", distribution.to_string())

    conflicting = (
        df.groupby(features, dropna=False)[target]
        .nunique(dropna=False)
    )

    section(
        "IDENTICAL INPUTS WITH DIFFERENT CROP LABELS",
        "Number of input combinations assigned more than one crop: "
        f"{int((conflicting > 1).sum())}",
    )
else:
    section("WARNING", "recommended_crop column is missing.")

numeric_columns = df.select_dtypes(include="number").columns.tolist()
categorical_columns = [
    column for column in df.columns
    if column not in numeric_columns
]

if numeric_columns:
    section(
        "NUMERIC SUMMARY",
        df[numeric_columns].describe().round(3).to_string(),
    )

for column in categorical_columns:
    section(
        f"VALUE COUNTS: {column}",
        df[column].value_counts(dropna=False).head(50).to_string(),
    )

if target in df.columns and numeric_columns:
    section(
        "NUMERIC AVERAGES BY CROP",
        df.groupby(target)[numeric_columns].mean().round(3).to_string(),
    )

    for column in ["district", "season", "soil_type", "drainage_score"]:
        if column in df.columns:
            section(
                f"CROP COUNTS BY {column}",
                pd.crosstab(
                    df[column],
                    df[target],
                    margins=True,
                ).to_string(),
            )

section("FIRST 10 RECORDS", df.head(10).to_string(index=False))

section(
    "RANDOM SAMPLE OF UP TO 20 RECORDS",
    df.sample(n=min(20, len(df)), random_state=42).to_string(index=False),
)

section("LAST 10 RECORDS", df.tail(10).to_string(index=False))

csv_files = sorted(
    path for path in ROOT.rglob("simulated_crop_data.csv")
    if not any(
        part in {".venv", "venv", ".git", "node_modules"}
        for part in path.relative_to(ROOT).parts
    )
)

section(
    "MATCHING DATASET FILES INSIDE THIS PROJECT",
    "\n".join(str(path.relative_to(ROOT)) for path in csv_files)
    or "None found.",
)

section(
    "INTERPRETATION LIMITS",
    "This report describes the current CSV only. "
    "It cannot prove which script version generated it, "
    "whether it changed after model training, "
    "or whether its crop labels are agronomically valid.",
)

REPORT_PATH.write_text("\n".join(report), encoding="utf-8")

print(f"Inspection complete: {len(df)} records, {len(df.columns)} columns.")
print(f"Report saved to: {REPORT_PATH}")
print("The dataset and saved model were not modified.")
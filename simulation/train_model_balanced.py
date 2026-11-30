from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "simulated_crop_data_balanced.csv"
MODEL_PATH = ROOT / "models" / "crop_model_balanced.pkl"

ROOT.joinpath("models").mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

print("\nDATASET INFORMATION")
print("Dataset shape:", df.shape)
print("Columns:", list(df.columns))

print("\nCROP COUNTS")
print(df["recommended_crop"].value_counts().to_string())


X = pd.get_dummies(df.drop(columns=["recommended_crop"]))
y = df["recommended_crop"]

feature_names = list(X.columns)

print("\nENCODED FEATURE COUNT:", len(feature_names))
print("Encoded features:", feature_names)


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

print("\nSPLIT INFORMATION")
print("Training records:", len(X_train))
print("Test records:", len(X_test))

model = RandomForestClassifier(
    n_estimators=200,
    random_state=42,
)

model.fit(X_train, y_train)

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nEVALUATION RESULTS")
print("Accuracy:", accuracy)
print(f"Accuracy percentage: {accuracy:.2%}")

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_test,
        predictions,
        digits=4,
        zero_division=0,
    )
)

labels = list(model.classes_)

matrix = pd.DataFrame(
    confusion_matrix(
        y_test,
        predictions,
        labels=labels,
    ),
    index=pd.Index(labels, name="Actual crop"),
    columns=pd.Index(labels, name="Predicted crop"),
)

print("\nCONFUSION MATRIX")
print(matrix.to_string())

joblib.dump(
    (model, feature_names),
    MODEL_PATH,
)

print("\nMODEL SAVED")
print(f"Model file: {MODEL_PATH}")
print("The original crop_model.pkl was not changed.")

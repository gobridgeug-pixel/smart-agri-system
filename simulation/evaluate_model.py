from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parent.parent

DATA_PATH = ROOT / "data" / "simulated_crop_data.csv"
MODEL_PATH = ROOT / "models" / "crop_model.pkl"


df = pd.read_csv(DATA_PATH)

print("\nDATASET INFORMATION")
print("Dataset shape:", df.shape)
print("Columns:", list(df.columns))

print("\nCROP COUNTS")
print(df["recommended_crop"].value_counts().to_string())


X = pd.get_dummies(df.drop(columns=["recommended_crop"]))
y = df["recommended_crop"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


model, saved_features = joblib.load(MODEL_PATH)
saved_features = list(saved_features)


missing_features = [
    name for name in saved_features
    if name not in X.columns
]

extra_features = [
    name for name in X.columns
    if name not in saved_features
]

if missing_features or extra_features:
    raise ValueError(
        "The current dataset's encoded features differ from "
        "the saved model's feature list.\n"
        f"Missing features: {missing_features}\n"
        f"Extra features: {extra_features}\n"
        "Check that this CSV is the dataset used to train the model."
    )


X_test = X_test.reindex(columns=saved_features)
predictions = model.predict(X_test)


print("\nMODEL INFORMATION")
print("Model type:", type(model).__name__)
print("Number of trees:", getattr(model, "n_estimators", "Not applicable"))
print("Model classes:", list(model.classes_))
print("Saved features:", saved_features)

print("\nSPLIT INFORMATION")
print("Training records:", len(X_train))
print("Test records:", len(X_test))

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

print(
    "\nInterpretation: these results describe performance on a "
    "reconstructed split of the current simulated dataset. "
    "They are not evidence of real-farm accuracy."
)
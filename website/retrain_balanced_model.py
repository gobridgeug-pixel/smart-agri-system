from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils import resample


ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "simulated_crop_data_balanced.csv"
MODEL_FILE = ROOT / "models" / "crop_model_balanced.pkl"
TARGET = "recommended_crop"


def main():
    df = pd.read_csv(DATA_FILE)

    print("Original crop distribution:")
    print(df[TARGET].value_counts())

    X = pd.get_dummies(df.drop(columns=[TARGET]))
    y = df[TARGET]
    feature_names = list(X.columns)

    # Split before resampling so duplicated rows never leak into the test set.
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    train_df = X_train.copy()
    train_df[TARGET] = y_train

    class_groups = {
        crop: train_df[train_df[TARGET] == crop]
        for crop in train_df[TARGET].unique()
    }
    largest_size = max(len(group) for group in class_groups.values())

    balanced_parts = []
    for group in class_groups.values():
        if len(group) < largest_size:
            group = resample(
                group,
                replace=True,
                n_samples=largest_size,
                random_state=42,
            )
        balanced_parts.append(group)

    balanced_train = (
        pd.concat(balanced_parts)
        .sample(frac=1, random_state=42)
        .reset_index(drop=True)
    )

    X_train_bal = balanced_train[feature_names]
    y_train_bal = balanced_train[TARGET]

    print("\nBalanced training crop distribution:")
    print(y_train_bal.value_counts())

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
    )
    model.fit(X_train_bal, y_train_bal)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    weighted_f1 = f1_score(y_test, predictions, average="weighted")
    macro_f1 = f1_score(y_test, predictions, average="macro")

    print("\nNew model results:")
    print("Accuracy:", accuracy)
    print("Weighted F1-score:", weighted_f1)
    print("Macro F1-score:", macro_f1)
    print("\nClassification report:")
    print(classification_report(y_test, predictions, zero_division=0))

    MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump((model, feature_names), MODEL_FILE)
    print("\nNew model saved as:", MODEL_FILE)


if __name__ == "__main__":
    main()

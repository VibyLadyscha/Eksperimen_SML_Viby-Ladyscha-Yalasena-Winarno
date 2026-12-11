import argparse
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

TARGET = "diabetes"
NUMERIC_COLS = ["age", "bmi", "HbA1c_level", "blood_glucose_level"]
SMOKING_MAP = {
    "never": "never",
    "No Info": "no_info",
    "current": "current",
    "former": "past",
    "ever": "past",
    "not current": "past",
}

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE_DIR.parent / "diabetes_prediction_dataset_raw.csv"
DEFAULT_OUTPUT = BASE_DIR / "diabetes_prediction_dataset_preprocessing"


def load_data(path):
    return pd.read_csv(path)


def clean_data(df):
    df = df.drop_duplicates()
    df = df[df["gender"] != "Other"]
    return df.reset_index(drop=True)


def encode_features(df):
    df = df.copy()
    df["gender"] = (df["gender"] == "Male").astype(int)
    df["smoking_history"] = df["smoking_history"].map(SMOKING_MAP)
    df = pd.get_dummies(df, columns=["smoking_history"], prefix="smoking", dtype=int)
    return df


def cap_outliers(df, col="bmi"):
    df = df.copy()
    q1, q3 = df[col].quantile([0.25, 0.75])
    iqr = q3 - q1
    df[col] = df[col].clip(q1 - 1.5 * iqr, q3 + 1.5 * iqr)
    return df


def split_and_scale(df, test_size=0.2, random_state=42):
    X = df.drop(columns=TARGET)
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )
    scaler = StandardScaler()
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])
    train = pd.concat([X_train, y_train], axis=1).reset_index(drop=True)
    test = pd.concat([X_test, y_test], axis=1).reset_index(drop=True)
    return train, test


def preprocess(input_path=DEFAULT_INPUT, output_dir=DEFAULT_OUTPUT):
    df = load_data(input_path)
    df = clean_data(df)
    df = encode_features(df)
    df = cap_outliers(df)
    train, test = split_and_scale(df)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(output_dir / "diabetes_prediction_dataset_preprocessing_train.csv", index=False)
    test.to_csv(output_dir / "diabetes_prediction_dataset_preprocessing_test.csv", index=False)
    return train, test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated preprocessing for the diabetes dataset")
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    train, test = preprocess(args.input, args.output)
    print(f"Train shape: {train.shape} | Test shape: {test.shape}")
    print(f"Saved to: {Path(args.output).resolve()}")

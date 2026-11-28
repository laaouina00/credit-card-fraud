
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"

TARGET = "is_fraud"
ID_COLUMN = "id"


def load_data():
    train = pd.read_csv(DATA_DIR / "train.csv")
    test = pd.read_csv(DATA_DIR / "test.csv")

    return train, test


def prepare_features(df):
    X = df.drop(
        columns=[ID_COLUMN, TARGET],
        errors="ignore"
    ).copy()

    boolean_cols = X.select_dtypes(
        include=["bool"]
    ).columns

    X[boolean_cols] = X[boolean_cols].astype(int)

    return X


def split_data(train):
    X = prepare_features(train)
    y = train[TARGET].astype(int)

    return train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )


def build_preprocessor(X):
    numerical_cols = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_cols = X.select_dtypes(
        include=["object", "str", "category"]
    ).columns.tolist()

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                numerical_cols
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_cols
            )
        ]
    )

    return preprocessor



if __name__ == "__main__":
    train, test = load_data()

    X_train, X_val, y_train, y_val = split_data(train)

    preprocessor = build_preprocessor(X_train)

    X_train_processed = preprocessor.fit_transform(X_train)
    X_val_processed = preprocessor.transform(X_val)

    X_test = prepare_features(test)
    X_test_processed = preprocessor.transform(X_test)

    print("Training shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    print("\nAfter preprocessing:")

    print("Training:", X_train_processed.shape)
    print("Validation:", X_val_processed.shape)
    print("Testing:", X_test_processed.shape)

    print("\nTraining fraud rate:", y_train.mean())
    print("Validation fraud rate:", y_val.mean())

    print("\nPreprocessing completed successfully!")

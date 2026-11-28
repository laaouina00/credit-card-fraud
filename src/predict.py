
import joblib
import numpy as np
import pandas as pd

from preprocessing import (
    load_data,
    prepare_features,
    ROOT_DIR,
    DATA_DIR
)


MODEL_DIR = ROOT_DIR / "models"
SUBMISSION_DIR = ROOT_DIR / "submissions"

MODEL_PATH = MODEL_DIR / "logistic_regression.joblib"


def generate_predictions():
    print("Loading test dataset...")

    _, test = load_data()

    print("Loading trained model...")

    pipeline = joblib.load(MODEL_PATH)

    print("Preparing test features...")

    X_test = prepare_features(test)

    print("Generating fraud probabilities...")

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    submission = pd.DataFrame({
        "id": test["id"],
        "is_fraud": probabilities
    })

    sample = pd.read_csv(
        DATA_DIR / "sample_submission.csv"
    )

    assert submission.shape == sample.shape
    assert submission.columns.equals(sample.columns)
    assert submission["id"].equals(sample["id"])
    assert np.isfinite(probabilities).all()
    assert submission["is_fraud"].between(0, 1).all()

    SUBMISSION_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        SUBMISSION_DIR / "submission_logistic.csv"
    )

    submission.to_csv(output_path, index=False)

    print("\nFirst 5 predictions:")
    print(submission.head())

    print("\nPrediction statistics:")
    print(submission["is_fraud"].describe())

    print("\nSubmission shape:", submission.shape)
    print(f"Submission saved to: {output_path}")
    print("Predictions generated successfully!")


if __name__ == "__main__":
    generate_predictions()

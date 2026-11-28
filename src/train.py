
import joblib

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    classification_report,
    confusion_matrix,
    average_precision_score
)

from preprocessing import (
    load_data,
    split_data,
    build_preprocessor,
    ROOT_DIR
)


MODEL_DIR = ROOT_DIR / "models"


def train_model():
    print("Loading datasets...")
    train, _ = load_data()

    print("Splitting dataset...")
    X_train, X_val, y_train, y_val = split_data(train)

    print("Building preprocessor...")
    preprocessor = build_preprocessor(X_train)

    model = LogisticRegression(
        max_iter=1000,
        random_state=42
    )

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    print("Training Logistic Regression...")
    pipeline.fit(X_train, y_train)

    print("Evaluating model...")

    probabilities = pipeline.predict_proba(X_val)[:, 1]
    predictions = pipeline.predict(X_val)

    roc_auc = roc_auc_score(y_val, probabilities)
    accuracy = accuracy_score(y_val, predictions)
    avg_precision = average_precision_score(
        y_val, probabilities
    )

    print("\n--- Model Results ---")

    print(f"ROC-AUC: {roc_auc:.6f}")
    print(f"Accuracy: {accuracy:.6f}")
    print(f"Average Precision: {avg_precision:.6f}")

    print("\nClassification Report:")
    print(classification_report(
        y_val, predictions, zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_val, predictions))

    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    model_path = MODEL_DIR / "logistic_regression.joblib"

    joblib.dump(pipeline, model_path)

    print(f"\nModel saved to: {model_path}")
    print("Training completed successfully!")


if __name__ == "__main__":
    train_model()

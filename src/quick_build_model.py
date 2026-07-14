"""
Fast local model builder for the Flask app.

Use this when the original raw dataset/preprocessor artifact is unavailable but
the processed train/test CSV files are already present.
"""

import os

import joblib
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.pipeline import Pipeline

from src.inference_preprocessor import ProcessedFeatureAdapter


def main():
    x_train_path = os.path.join("dataset", "processed", "X_train.csv")
    x_test_path = os.path.join("dataset", "processed", "X_test.csv")
    y_train_path = os.path.join("dataset", "processed", "y_train.csv")
    y_test_path = os.path.join("dataset", "processed", "y_test.csv")

    X_train = pd.read_csv(x_train_path)
    X_test = pd.read_csv(x_test_path)
    y_train = pd.read_csv(y_train_path).squeeze()
    y_test = pd.read_csv(y_test_path).squeeze()

    numeric_stats = {
        column: {
            "min": float(X_train[column].min()),
            "max": float(X_train[column].max()),
        }
        for column in X_train.columns
        if column.startswith("num__")
    }
    preprocessor = ProcessedFeatureAdapter(
        output_columns=X_train.columns.tolist(),
        numeric_stats=numeric_stats,
    )

    classifier = LogisticRegression(random_state=42, max_iter=1000)
    classifier.fit(X_train, y_train)

    predictions = classifier.predict(X_test)
    probabilities = classifier.predict_proba(X_test)[:, 1]

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("classifier", classifier),
        ]
    )

    os.makedirs("model", exist_ok=True)
    joblib.dump(pipeline, os.path.join("model", "best_model.joblib"))
    joblib.dump(preprocessor, os.path.join("model", "preprocessor.joblib"))

    print("Saved model/best_model.joblib")
    print("Saved model/preprocessor.joblib")
    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print(f"F1 Score: {f1_score(y_test, predictions):.4f}")
    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")


if __name__ == "__main__":
    main()

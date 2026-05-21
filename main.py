from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from data_utils import load_dataset
from features import EmailFeatureExtractor

DEFAULT_DATA_PATH = Path("data") / "sample_emails.csv"
DEFAULT_MODEL_PATH = Path("artifacts") / "phishing_email_detector.joblib"
DEFAULT_PLOT_PATH = Path("reports") / "confusion_matrix.png"


def build_model() -> Pipeline:
    return Pipeline(
        steps=[
            (
                "features",
                FeatureUnion(
                    transformer_list=[
                        (
                            "tfidf",
                            TfidfVectorizer(
                                stop_words="english",
                                ngram_range=(1, 2),
                                max_features=4000,
                            ),
                        ),
                        ("heuristics", EmailFeatureExtractor()),
                    ]
                ),
            ),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=250,
                    random_state=42,
                    class_weight="balanced",
                ),
            ),
        ]
    )


def save_confusion_matrix(matrix: np.ndarray, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 4))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(2)
    plt.xticks(tick_marks, ["Safe", "Phishing"])
    plt.yticks(tick_marks, ["Safe", "Phishing"])

    threshold = matrix.max() / 2.0 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            plt.text(
                col,
                row,
                format(matrix[row, col], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, col] > threshold else "black",
            )

    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close()


def train_model(data_path: Path, model_path: Path, plot_path: Path, test_size: float, random_state: int):
    dataset = load_dataset(data_path)
    X = dataset["text"].tolist()
    y = dataset["label"].tolist()

    stratify = y if len(set(y)) > 1 else None
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify,
    )

    model = build_model()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)
    matrix = confusion_matrix(y_test, predictions)

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    save_confusion_matrix(matrix, plot_path)

    print("Phishing Email Detection Model")
    print(f"Dataset rows: {len(dataset)}")
    print(f"Train rows: {len(X_train)} | Test rows: {len(X_test)}")
    print(f"Accuracy: {accuracy:.4f}")
    print("\nClassification report:\n")
    print(classification_report(y_test, predictions, target_names=["Safe", "Phishing"]))
    print("Confusion matrix:\n")
    print(matrix)
    print(f"\nSaved model to: {model_path}")
    print(f"Saved confusion matrix to: {plot_path}")

    return model


def predict_email(model, email_text: str) -> str:
    prediction = int(model.predict([email_text])[0])
    probability = model.predict_proba([email_text])[0][prediction]
    label = "Phishing" if prediction == 1 else "Safe"
    print(f"Prediction: {label} (confidence: {probability:.2%})")
    return label


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phishing Email Detection Model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH, help="Path to the email dataset CSV")
    parser.add_argument("--model-out", type=Path, default=DEFAULT_MODEL_PATH, help="Where to save the trained model")
    parser.add_argument("--plot-out", type=Path, default=DEFAULT_PLOT_PATH, help="Where to save the confusion matrix image")
    parser.add_argument("--test-size", type=float, default=0.25, help="Test split ratio")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument("--email", type=str, default=None, help="Optional email text to classify after training")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = train_model(
        data_path=args.data,
        model_path=args.model_out,
        plot_path=args.plot_out,
        test_size=args.test_size,
        random_state=args.random_state,
    )

    if args.email:
        print("\nSingle email prediction:\n")
        predict_email(model, args.email)


if __name__ == "__main__":
    main()

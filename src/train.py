
import os
import yaml
import joblib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

TRAIN_FILE = ROOT / "data/processed/train.csv"
TEST_FILE = ROOT / "data/processed/test.csv"
MODEL_DIR = ROOT / "models"

TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "sqlite:////content/drive/MyDrive/TicketRouter-FDE/mlflow/mlflow.db"
)

mlflow.set_tracking_uri(TRACKING_URI)

EXPERIMENT_NAME = "ticket-router-fde"

ARTIFACT_DIR = Path(
    "/content/drive/MyDrive/TicketRouter-FDE/mlflow/artifacts/training"
)

ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

if mlflow.get_experiment_by_name(EXPERIMENT_NAME) is None:
    mlflow.create_experiment(
        EXPERIMENT_NAME,
        artifact_location=ARTIFACT_DIR.as_uri()
    )

mlflow.set_experiment(EXPERIMENT_NAME)


def main():

    train_df = pd.read_csv(TRAIN_FILE)
    test_df = pd.read_csv(TEST_FILE)

    X_train, y_train = train_df["text"], train_df["queue"]
    X_test, y_test = test_df["text"], test_df["queue"]

    config = params["train"]

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=config["max_features"],
            ngram_range=(
                config["ngram_min"],
                config["ngram_max"]
            ),
            sublinear_tf=True
        )),
        ("classifier", LogisticRegression(
            C=config["regularization_C"],
            max_iter=config["max_iter"],
            random_state=42
        ))
    ])

    with mlflow.start_run(run_name="tfidf-logistic-regression"):

        mlflow.log_params(config)

        model.fit(X_train, y_train)
        predictions = model.predict(X_test)

        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(
                y_test, predictions,
                average="weighted", zero_division=0
            ),
            "recall": recall_score(
                y_test, predictions,
                average="weighted", zero_division=0
            ),
            "f1_score": f1_score(
                y_test, predictions,
                average="weighted", zero_division=0
            )
        }

        mlflow.log_metrics(metrics)

        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / "ticket_router_model.pkl"

        joblib.dump(model, model_path)

        mlflow.log_artifact(
            str(model_path), artifact_path="model"
        )

        mlflow.sklearn.log_model(
            sk_model=model,
            name="ticket-router-model"
        )

        print("Model evaluation:")

        for name, value in metrics.items():
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()

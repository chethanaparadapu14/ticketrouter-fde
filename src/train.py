
import os
import yaml
import time
import joblib
import hashlib
import mlflow
import mlflow.sklearn
import pandas as pd

from pathlib import Path
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)

ROOT = Path(__file__).resolve().parents[1]

with open(ROOT / "params.yaml") as f:
    params = yaml.safe_load(f)

RAW_FILE = ROOT / "data/raw/tickets.csv"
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

    X_train = train_df["text"]
    y_train = train_df["queue"]

    X_test = test_df["text"]
    y_test = test_df["queue"]

    config = params["train"]
    algorithm = config["algorithm"]
    dataset_version = config["dataset_version"]

    # Select actual classification algorithm
    if algorithm == "LogisticRegression":

        classifier = LogisticRegression(
            C=config["regularization_C"],
            max_iter=config["max_iter"],
            random_state=42
        )

    elif algorithm == "SVM":

        classifier = LinearSVC(
            C=config["regularization_C"],
            max_iter=config["max_iter"],
            random_state=42
        )

    else:
        raise ValueError(f"Unsupported algorithm: {algorithm}")

    # TF-IDF feature extraction and classification
    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=config["max_features"],
            ngram_range=(
                config["ngram_min"],
                config["ngram_max"]
            ),
            sublinear_tf=True
        )),
        ("classifier", classifier)
    ])

    dataset_hash = hashlib.md5(
        RAW_FILE.read_bytes()
    ).hexdigest()

    test_hash = hashlib.sha256(
        TEST_FILE.read_bytes()
    ).hexdigest()

    run_name = f"{dataset_version}-TFIDF-{algorithm}"

    with mlflow.start_run(run_name=run_name):

        # Track hyperparameters
        mlflow.log_params(config)

        # Track dataset identity
        mlflow.log_params({
            "dataset_md5": dataset_hash,
            "test_sha256": test_hash,
            "train_size": len(train_df),
            "test_size": len(test_df),
            "total_samples": len(train_df) + len(test_df)
        })

        # Track actual training and testing datasets
        mlflow.log_input(
            mlflow.data.from_pandas(
                train_df,
                source=str(TRAIN_FILE),
                targets="queue",
                name=f"{dataset_version}-training"
            ),
            context="training"
        )

        mlflow.log_input(
            mlflow.data.from_pandas(
                test_df,
                source=str(TEST_FILE),
                targets="queue",
                name="fixed-test-v1"
            ),
            context="testing"
        )

        # Train model
        start_time = time.perf_counter()

        model.fit(X_train, y_train)

        training_seconds = time.perf_counter() - start_time

        predictions = model.predict(X_test)

        # Evaluate performance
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
            ),

            "macro_f1": f1_score(
                y_test, predictions,
                average="macro", zero_division=0
            ),

            "training_seconds": training_seconds
        }

        mlflow.log_metrics(metrics)

        # Save trained model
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

        print("\n===== MODEL EVALUATION =====")
        print("Dataset:", dataset_version)
        print("Dataset hash:", dataset_hash)
        print("Algorithm:", algorithm)
        print("Training tickets:", len(train_df))
        print("Testing tickets:", len(test_df))

        for name, value in metrics.items():
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()

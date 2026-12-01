import argparse
import json
from pathlib import Path

import keras

from src.data import (
    ARTIFACTS_DIR,
    RAW_DATA_DIR,
    prepare_training_data,
    save_preprocessing_artifacts,
)
from src.model import build_model


def train(
    data_dir: Path = RAW_DATA_DIR,
    artifacts_dir: Path = ARTIFACTS_DIR,
    epochs: int = 5,
    batch_size: int = 512,
    max_samples: int | None = 200_000,
) -> dict[str, float]:
    """Train the Keras Dense NN, evaluate on test data, and save artifacts."""
    keras.utils.set_random_seed(42)

    X_train, X_test, y_train, y_test, preprocessor, stats = prepare_training_data(
        data_dir=data_dir,
        max_samples=max_samples,
    )

    model = build_model(input_dim=X_train.shape[1])
    model.fit(
        X_train,
        y_train,
        validation_split=0.1,
        epochs=epochs,
        batch_size=batch_size,
        verbose=1,
    )

    metrics_dict = model.evaluate(
        X_test, y_test, batch_size=batch_size, verbose=0, return_dict=True
    )
    results = {name: round(float(val), 4) for name, val in metrics_dict.items()}

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    model.save(artifacts_dir / "model.keras")
    save_preprocessing_artifacts(preprocessor, stats, artifacts_dir=artifacts_dir)

    with (artifacts_dir / "metrics.json").open("w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    print("Test evaluation:", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train simple Keras Dense recommender.")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--max-samples", type=int, default=200_000)
    args = parser.parse_args()
    train(epochs=args.epochs, batch_size=args.batch_size, max_samples=args.max_samples)

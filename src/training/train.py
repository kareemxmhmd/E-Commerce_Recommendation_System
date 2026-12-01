import argparse
import json
import logging
from pathlib import Path
from typing import Any

import keras
import numpy as np
import polars as pl

from src.config import KerasNNConfig, PathsConfig
from src.data.dataset_builder import DatasetBuilder, DatasetBuilderConfig
from src.data.loader import ProcessedDatasetBundle, load_processed_datasets
from src.models.baseline import PopularityBaseline
from src.models.keras_nn import build_keras_recommender_nn

logger = logging.getLogger(__name__)


def build_feature_dict_from_impressions(
    impressions_df: pl.DataFrame,
    users_enriched: pl.DataFrame,
    items_enriched: pl.DataFrame,
    max_rows: int | None = None,
    seed: int = 42,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Join impressions with user and item features for Keras training."""
    df = impressions_df
    if max_rows is not None and df.height > max_rows:
        df = df.sample(n=max_rows, seed=seed)

    user_cols = users_enriched.select(["user_id", "city", "device", "language"])
    item_cols = items_enriched.select(
        [
            "item_id",
            "category_id",
            "seller_id",
            "log_price",
            "train_smoothed_ctr",
            "train_avg_rating",
        ]
    )

    joined = df.join(user_cols, on="user_id", how="inner").join(
        item_cols, on="item_id", how="inner"
    )

    inputs: dict[str, np.ndarray] = {
        "user_id": joined["user_id"].to_numpy().astype(np.int64),
        "city": joined["city"].cast(pl.Utf8).fill_null("").to_numpy().astype(object),
        "device": joined["device"].cast(pl.Utf8).fill_null("").to_numpy().astype(object),
        "language": joined["language"].cast(pl.Utf8).fill_null("").to_numpy().astype(object),
        "item_id": joined["item_id"].to_numpy().astype(np.int64),
        "category_id": joined["category_id"].to_numpy().astype(np.int64),
        "seller_id": joined["seller_id"].to_numpy().astype(np.int64),
        "log_price": joined["log_price"].to_numpy().astype(np.float32),
        "train_smoothed_ctr": joined["train_smoothed_ctr"].to_numpy().astype(np.float32),
        "train_avg_rating": joined["train_avg_rating"].to_numpy().astype(np.float32),
    }
    targets = joined["clicked"].to_numpy().astype(np.float32)
    return inputs, targets


def save_artifacts(
    model: keras.Model,
    bundle: ProcessedDatasetBundle,
    models_dir: Path,
    config: KerasNNConfig,
    training_history: dict[str, Any],
) -> dict[str, Any]:
    """Save the trained Keras model, popularity baseline, and metadata."""
    models_dir.mkdir(parents=True, exist_ok=True)

    keras_path = models_dir / "keras_recommender.keras"
    model.save(keras_path)

    baseline = PopularityBaseline().fit(
        train_interactions=bundle.train_interactions,
        items_enriched=bundle.items_enriched,
        users_enriched=bundle.users_enriched,
    )
    with (models_dir / "popularity_baseline.json").open("w", encoding="utf-8") as f:
        json.dump(baseline.to_dict(), f, indent=2)
        f.write("\n")

    meta = {
        "model_name": "simple_keras_dense_recommender",
        "keras_model_path": keras_path.name,
        "embedding_dim": config.embedding_dim,
        "hidden_units": list(config.hidden_units),
        "num_users": int(bundle.users_enriched.height),
        "num_items": int(bundle.items_enriched.height),
        "training_history": training_history,
    }
    with (models_dir / "model_metadata.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    logger.info("Saved Keras model and metadata to %s", models_dir)
    return meta


def run_training(
    paths: PathsConfig | None = None,
    nn_config: KerasNNConfig | None = None,
    max_train_samples: int | None = None,
) -> dict[str, Any]:
    """Run data loading, Keras Dense NN training, and artifact saving."""
    paths = paths or PathsConfig()
    nn_config = nn_config or KerasNNConfig()
    keras.utils.set_random_seed(nn_config.random_seed)

    if not (paths.processed_dir / "split_metadata.json").exists():
        logger.info("Processed splits not found; running DatasetBuilder...")
        builder = DatasetBuilder(
            DatasetBuilderConfig(raw_dir=paths.raw_dir, processed_dir=paths.processed_dir)
        )
        bundle = builder.build(save=True, validate_integrity=True)
    else:
        bundle = load_processed_datasets(processed_dir=paths.processed_dir)

    train_inputs, train_y = build_feature_dict_from_impressions(
        bundle.train_impressions,
        bundle.users_enriched,
        bundle.items_enriched,
        max_rows=max_train_samples,
        seed=nn_config.random_seed,
    )
    val_inputs, val_y = build_feature_dict_from_impressions(
        bundle.val_impressions,
        bundle.users_enriched,
        bundle.items_enriched,
        max_rows=(max_train_samples // 4) if max_train_samples else None,
        seed=nn_config.random_seed,
    )

    model = build_keras_recommender_nn(
        users_df=bundle.users_enriched,
        items_df=bundle.items_enriched,
        config=nn_config,
    )

    callbacks: list[keras.callbacks.Callback] = [
        keras.callbacks.EarlyStopping(
            monitor="val_roc_auc",
            mode="max",
            patience=nn_config.early_stopping_patience,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        x=train_inputs,
        y=train_y,
        validation_data=(val_inputs, val_y),
        batch_size=nn_config.batch_size,
        epochs=nn_config.epochs,
        callbacks=callbacks,
        verbose=1,
    )

    history_dict = {
        k: [round(float(v), 6) for v in vals] for k, vals in history.history.items()
    }

    return save_artifacts(
        model=model,
        bundle=bundle,
        models_dir=paths.models_dir,
        config=nn_config,
        training_history=history_dict,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the simple Keras Dense Neural Network Recommender."
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--embedding-dim", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--max-train-samples", type=int, default=None)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )
    args = parse_args()
    cfg = KerasNNConfig(
        embedding_dim=args.embedding_dim,
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        epochs=args.epochs,
    )
    meta = run_training(nn_config=cfg, max_train_samples=args.max_train_samples)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()

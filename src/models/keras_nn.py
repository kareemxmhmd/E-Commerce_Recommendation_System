import keras
from keras import layers
import polars as pl

from src.config import KerasNNConfig
from src.data.preprocessing import ItemPreprocessor, UserPreprocessor


def build_keras_recommender_nn(
    users_df: pl.DataFrame,
    items_df: pl.DataFrame,
    config: KerasNNConfig | None = None,
) -> keras.Model:
    """Build a simple Keras Dense Neural Network for click prediction."""
    cfg = config or KerasNNConfig()

    user_preprocessor = UserPreprocessor(user_df=users_df, name="user_preprocessor")
    item_preprocessor = ItemPreprocessor(item_df=items_df, name="item_preprocessor")

    inputs = {
        "user_id": keras.Input(shape=(), dtype="int64", name="user_id"),
        "city": keras.Input(shape=(), dtype="string", name="city"),
        "device": keras.Input(shape=(), dtype="string", name="device"),
        "language": keras.Input(shape=(), dtype="string", name="language"),
        "item_id": keras.Input(shape=(), dtype="int64", name="item_id"),
        "category_id": keras.Input(shape=(), dtype="int64", name="category_id"),
        "seller_id": keras.Input(shape=(), dtype="int64", name="seller_id"),
        "log_price": keras.Input(shape=(), dtype="float32", name="log_price"),
        "train_smoothed_ctr": keras.Input(shape=(), dtype="float32", name="train_smoothed_ctr"),
        "train_avg_rating": keras.Input(shape=(), dtype="float32", name="train_avg_rating"),
    }

    user_proc = user_preprocessor(
        {k: inputs[k] for k in ("user_id", "city", "device", "language")}
    )
    item_proc = item_preprocessor(
        {
            k: inputs[k]
            for k in (
                "item_id",
                "category_id",
                "seller_id",
                "log_price",
                "train_smoothed_ctr",
                "train_avg_rating",
            )
        }
    )

    user_vocab = user_preprocessor.vocab_sizes
    item_vocab = item_preprocessor.vocab_sizes

    features: list[keras.KerasTensor] = []

    # Categorical embeddings
    features.append(
        layers.Flatten()(
            layers.Embedding(user_vocab["user_id"] + 1, cfg.embedding_dim, name="user_emb")(
                user_proc["user_idx"]
            )
        )
    )
    if "city_idx" in user_proc:
        features.append(
            layers.Flatten()(
                layers.Embedding(user_vocab["city"] + 1, 8, name="city_emb")(
                    user_proc["city_idx"]
                )
            )
        )
    if "device_idx" in user_proc:
        features.append(
            layers.Flatten()(
                layers.Embedding(user_vocab["device"] + 1, 4, name="device_emb")(
                    user_proc["device_idx"]
                )
            )
        )
    if "language_idx" in user_proc:
        features.append(
            layers.Flatten()(
                layers.Embedding(user_vocab["language"] + 1, 4, name="language_emb")(
                    user_proc["language_idx"]
                )
            )
        )

    features.append(
        layers.Flatten()(
            layers.Embedding(item_vocab["item_id"] + 1, cfg.embedding_dim, name="item_emb")(
                item_proc["item_idx"]
            )
        )
    )
    if "category_idx" in item_proc:
        features.append(
            layers.Flatten()(
                layers.Embedding(item_vocab["category_id"] + 1, 8, name="category_emb")(
                    item_proc["category_idx"]
                )
            )
        )
    if "seller_idx" in item_proc:
        features.append(
            layers.Flatten()(
                layers.Embedding(item_vocab["seller_id"] + 1, 8, name="seller_emb")(
                    item_proc["seller_idx"]
                )
            )
        )

    # Normalized numeric item features
    for num_key in ("log_price_norm", "ctr_norm", "rating_norm"):
        if num_key in item_proc:
            features.append(layers.Reshape((1,))(item_proc[num_key]))

    # Simple Dense MLP stack
    x = layers.Concatenate(name="concat_features")(features)
    for i, units in enumerate(cfg.hidden_units):
        x = layers.Dense(units, activation="relu", name=f"dense_{i}")(x)
        x = layers.Dropout(cfg.dropout_rate, name=f"dropout_{i}")(x)

    output = layers.Dense(1, activation="sigmoid", name="click_prob")(x)

    model = keras.Model(inputs=inputs, outputs=output, name="simple_keras_dense_recommender")
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=cfg.learning_rate),
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[
            keras.metrics.AUC(name="roc_auc"),
            keras.metrics.BinaryAccuracy(name="accuracy"),
        ],
    )
    return model

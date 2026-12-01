from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

CATEGORICAL_COLS = ["city", "device", "language", "category_id", "brand"]
NUMERIC_COLS = ["price", "stock", "item_click_rate", "user_click_rate"]


def load_raw_tables(data_dir: Path = RAW_DATA_DIR) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load users, items, and impressions parquet files with Pandas."""
    users = pd.read_parquet(data_dir / "users.parquet")
    items = pd.read_parquet(data_dir / "items.parquet")
    impressions = pd.read_parquet(data_dir / "impressions.parquet")
    return users, items, impressions


def _build_feature_dataframe(
    impressions_df: pd.DataFrame,
    users_df: pd.DataFrame,
    items_df: pd.DataFrame,
    item_ctr: dict[int, float],
    user_ctr: dict[int, float],
    global_ctr: float,
) -> pd.DataFrame:
    """Merge impressions with user/item tables and attach CTR features."""
    df = impressions_df[["user_id", "item_id"]].merge(
        users_df[["user_id", "city", "device", "language"]],
        on="user_id",
        how="left",
    ).merge(
        items_df[["item_id", "category_id", "brand", "price", "stock"]],
        on="item_id",
        how="left",
    )

    df["city"] = df["city"].fillna("unknown").astype(str)
    df["device"] = df["device"].fillna("unknown").astype(str)
    df["language"] = df["language"].fillna("en").astype(str)
    df["category_id"] = df["category_id"].fillna(-1).astype(int).astype(str)
    df["brand"] = df["brand"].fillna("unknown").astype(str)

    df["price"] = df["price"].fillna(0.0).astype(float)
    df["stock"] = df["stock"].fillna(0).astype(float)
    df["item_click_rate"] = df["item_id"].map(item_ctr).fillna(global_ctr).astype(float)
    df["user_click_rate"] = df["user_id"].map(user_ctr).fillna(global_ctr).astype(float)
    return df[CATEGORICAL_COLS + NUMERIC_COLS]


def prepare_training_data(
    data_dir: Path = RAW_DATA_DIR,
    max_samples: int | None = 200_000,
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ColumnTransformer, dict[str, Any]]:
    """Load data, split train/test, fit sklearn preprocessor, and return numpy arrays."""
    users_df, items_df, impressions_df = load_raw_tables(data_dir)

    if max_samples is not None and len(impressions_df) > max_samples:
        impressions_df = impressions_df.sample(n=max_samples, random_state=random_state)

    train_imp, test_imp = train_test_split(
        impressions_df,
        test_size=test_size,
        random_state=random_state,
        stratify=impressions_df["clicked"],
    )

    # Compute click-rate stats from the training split only
    global_ctr = float(train_imp["clicked"].mean())
    item_ctr = train_imp.groupby("item_id")["clicked"].mean().to_dict()
    user_ctr = train_imp.groupby("user_id")["clicked"].mean().to_dict()

    X_train_df = _build_feature_dataframe(
        train_imp, users_df, items_df, item_ctr, user_ctr, global_ctr
    )
    X_test_df = _build_feature_dataframe(
        test_imp, users_df, items_df, item_ctr, user_ctr, global_ctr
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_COLS),
            ("num", StandardScaler(), NUMERIC_COLS),
        ]
    )

    X_train = preprocessor.fit_transform(X_train_df).astype(np.float32)
    X_test = preprocessor.transform(X_test_df).astype(np.float32)
    y_train = train_imp["clicked"].to_numpy(dtype=np.float32)
    y_test = test_imp["clicked"].to_numpy(dtype=np.float32)

    stats: dict[str, Any] = {
        "global_ctr": global_ctr,
        "item_ctr": {int(k): float(v) for k, v in item_ctr.items()},
        "user_ctr": {int(k): float(v) for k, v in user_ctr.items()},
    }
    return X_train, X_test, y_train, y_test, preprocessor, stats


def save_preprocessing_artifacts(
    preprocessor: ColumnTransformer,
    stats: dict[str, Any],
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> None:
    """Save fitted sklearn preprocessor and CTR stats."""
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(preprocessor, artifacts_dir / "preprocessor.joblib")
    joblib.dump(stats, artifacts_dir / "stats.joblib")

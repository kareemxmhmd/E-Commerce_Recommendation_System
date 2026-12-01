from pathlib import Path
from typing import Any

import joblib
import keras
import numpy as np
import pandas as pd

from src.data import ARTIFACTS_DIR, CATEGORICAL_COLS, NUMERIC_COLS, RAW_DATA_DIR


class Recommender:
    """Simple inference class that loads model.keras and recommends items."""

    def __init__(
        self,
        data_dir: Path = RAW_DATA_DIR,
        artifacts_dir: Path = ARTIFACTS_DIR,
    ) -> None:
        self.data_dir = data_dir
        self.artifacts_dir = artifacts_dir
        self.model: keras.Model | None = None
        self.preprocessor: Any = None
        self.stats: dict[str, Any] = {}
        self.users_map: dict[int, dict[str, Any]] = {}
        self.items_df: pd.DataFrame | None = None

    def load(self) -> "Recommender":
        """Load Keras model, sklearn preprocessor, and user/item catalog."""
        model_path = self.artifacts_dir / "model.keras"
        prep_path = self.artifacts_dir / "preprocessor.joblib"
        stats_path = self.artifacts_dir / "stats.joblib"

        if not model_path.exists() or not prep_path.exists():
            raise FileNotFoundError(
                "Model artifacts not found. Run `python -m src.train` first."
            )

        self.model = keras.models.load_model(model_path)
        self.preprocessor = joblib.load(prep_path)
        self.stats = joblib.load(stats_path) if stats_path.exists() else {}

        users_df = pd.read_parquet(self.data_dir / "users.parquet")
        self.users_map = {
            int(row["user_id"]): row for row in users_df.to_dict(orient="records")
        }

        items_df = pd.read_parquet(self.data_dir / "items.parquet")
        cats_path = self.data_dir / "categories.parquet"
        if cats_path.exists():
            cats_df = pd.read_parquet(cats_path)[["category_id", "name"]].rename(
                columns={"name": "category_name"}
            )
            items_df = items_df.merge(cats_df, on="category_id", how="left")
        else:
            items_df["category_name"] = "Unknown"

        items_df["category_name"] = items_df["category_name"].fillna("Unknown")
        self.items_df = items_df
        return self

    def is_known_user(self, user_id: int | None) -> bool:
        return user_id is not None and int(user_id) in self.users_map

    def _score_dataframe(
        self,
        user_id: int | None,
        candidate_items: pd.DataFrame,
        city: str | None = None,
        device: str | None = None,
        language: str | None = None,
    ) -> np.ndarray:
        """Build feature matrix for (user, candidate_items) and predict click probabilities."""
        assert self.model is not None and self.preprocessor is not None

        user = self.users_map.get(int(user_id), {}) if user_id is not None else {}
        global_ctr = float(self.stats.get("global_ctr", 0.1))
        item_ctr = self.stats.get("item_ctr", {})
        user_ctr = self.stats.get("user_ctr", {})

        df = candidate_items.copy()
        df["city"] = str(city or user.get("city", "unknown"))
        df["device"] = str(device or user.get("device", "unknown"))
        df["language"] = str(language or user.get("language", "en"))
        df["category_id"] = df["category_id"].fillna(-1).astype(int).astype(str)
        df["brand"] = df["brand"].fillna("unknown").astype(str)
        df["price"] = df["price"].fillna(0.0).astype(float)
        df["stock"] = df["stock"].fillna(0).astype(float)
        df["item_click_rate"] = df["item_id"].map(item_ctr).fillna(global_ctr).astype(float)
        df["user_click_rate"] = (
            float(user_ctr.get(int(user_id), global_ctr)) if user_id is not None else global_ctr
        )

        X = self.preprocessor.transform(df[CATEGORICAL_COLS + NUMERIC_COLS]).astype(np.float32)
        preds = self.model.predict(X, batch_size=1024, verbose=0)
        return np.asarray(preds, dtype=np.float32).reshape(-1)

    def recommend(
        self,
        user_id: int | None = None,
        top_k: int = 10,
        filter_out_of_stock: bool = True,
        city: str | None = None,
        device: str | None = None,
        language: str | None = None,
    ) -> list[dict[str, Any]]:
        """Return top-K recommended items sorted by predicted click probability."""
        assert self.items_df is not None

        candidates = self.items_df
        if filter_out_of_stock:
            candidates = candidates[candidates["stock"] > 0]
        if candidates.empty:
            return []

        scores = self._score_dataframe(
            user_id=user_id,
            candidate_items=candidates,
            city=city,
            device=device,
            language=language,
        )

        top_idx = np.argsort(scores)[::-1][:top_k]
        selected = candidates.iloc[top_idx]
        selected_scores = scores[top_idx]

        return [
            self._format_item(row, float(score))
            for row, score in zip(selected.to_dict(orient="records"), selected_scores)
        ]

    def predict_items(
        self,
        user_id: int,
        candidate_item_ids: list[int],
    ) -> list[dict[str, Any]]:
        """Score and rank a specific list of item IDs for a user."""
        assert self.items_df is not None

        candidates = self.items_df[self.items_df["item_id"].isin(candidate_item_ids)]
        if candidates.empty:
            return []

        scores = self._score_dataframe(user_id=user_id, candidate_items=candidates)
        order = np.argsort(scores)[::-1]
        return [
            self._format_item(candidates.iloc[i].to_dict(), float(scores[i]))
            for i in order
        ]

    @staticmethod
    def _format_item(row: dict[str, Any], score: float) -> dict[str, Any]:
        return {
            "item_id": int(row["item_id"]),
            "title": str(row["title"]),
            "category_id": int(row["category_id"]),
            "category_name": str(row.get("category_name", "Unknown")),
            "brand": str(row["brand"]),
            "price": round(float(row["price"]), 2),
            "stock": int(row["stock"]),
            "score": round(score, 6),
        }

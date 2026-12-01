from __future__ import annotations

from dataclasses import dataclass
import json
import logging
from typing import Any

import keras
import numpy as np
import polars as pl

from src.config import PathsConfig
from src.data.loader import ProcessedDatasetBundle, load_processed_datasets
import src.data.preprocessing  # noqa: F401 - registers custom Keras layers
from src.models.baseline import PopularityBaseline

logger = logging.getLogger(__name__)


@dataclass
class RecommendedItem:
    """Single recommended item returned by the predictor."""

    item_id: int
    title: str
    category_id: int
    category_name: str
    brand: str
    price: float
    seller_id: int
    seller_name: str
    stock: int
    score: float
    source: str = "keras_dense_nn"

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "title": self.title,
            "category_id": self.category_id,
            "category_name": self.category_name,
            "brand": self.brand,
            "price": round(self.price, 2),
            "seller_id": self.seller_id,
            "seller_name": self.seller_name,
            "stock": self.stock,
            "score": round(self.score, 6),
            "source": self.source,
        }


class RecommenderPredictor:
    """Simple Keras inference wrapper with popularity fallback for cold-start users."""

    def __init__(self, paths: PathsConfig | None = None) -> None:
        self.paths = paths or PathsConfig()
        self.model: keras.Model | None = None
        self.bundle: ProcessedDatasetBundle | None = None
        self.baseline: PopularityBaseline | None = None

        self.user_profiles: dict[int, dict[str, Any]] = {}
        self.user_seen_items: dict[int, set[int]] = {}
        self.catalog_map: dict[int, dict[str, Any]] = {}
        self.item_id_to_idx: dict[int, int] = {}

        # Pre-built NumPy arrays for all catalog items to make batch scoring fast
        self._item_ids: np.ndarray | None = None
        self._item_category_ids: np.ndarray | None = None
        self._item_seller_ids: np.ndarray | None = None
        self._item_log_prices: np.ndarray | None = None
        self._item_ctrs: np.ndarray | None = None
        self._item_ratings: np.ndarray | None = None
        self._in_stock_mask: np.ndarray | None = None

        self.metadata: dict[str, Any] = {}

    def load(self) -> RecommenderPredictor:
        """Load processed catalog/users, popularity baseline, and trained .keras model."""
        model_path = self.paths.models_dir / "keras_recommender.keras"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Trained Keras model not found at {model_path}. "
                "Run `python -m src.training.train` first."
            )

        self.model = keras.models.load_model(model_path)
        self.bundle = load_processed_datasets(self.paths.processed_dir)
        self.baseline = PopularityBaseline().fit(
            train_interactions=self.bundle.train_interactions,
            items_enriched=self.bundle.items_enriched,
            users_enriched=self.bundle.users_enriched,
        )
        self.user_seen_items = self.baseline.user_seen_items

        for row in self.bundle.users_enriched.iter_rows(named=True):
            self.user_profiles[int(row["user_id"])] = dict(row)

        items_df = self.bundle.items_enriched.sort("item_id")
        self._item_ids = items_df["item_id"].to_numpy().astype(np.int64)
        self._item_category_ids = items_df["category_id"].to_numpy().astype(np.int64)
        self._item_seller_ids = items_df["seller_id"].to_numpy().astype(np.int64)
        self._item_log_prices = items_df["log_price"].to_numpy().astype(np.float32)
        self._item_ctrs = items_df["train_smoothed_ctr"].to_numpy().astype(np.float32)
        self._item_ratings = items_df["train_avg_rating"].to_numpy().astype(np.float32)
        self._in_stock_mask = (items_df["stock"].to_numpy() > 0)

        self.item_id_to_idx = {int(iid): idx for idx, iid in enumerate(self._item_ids)}
        for row in items_df.iter_rows(named=True):
            self.catalog_map[int(row["item_id"])] = dict(row)

        meta_path = self.paths.models_dir / "model_metadata.json"
        if meta_path.exists():
            with meta_path.open("r", encoding="utf-8") as f:
                self.metadata = json.load(f)

        logger.info(
            "Loaded RecommenderPredictor: %d users, %d items",
            len(self.user_profiles),
            len(self.catalog_map),
        )
        return self

    def is_cold_start_user(self, user_id: int | None) -> bool:
        if user_id is None:
            return True
        profile = self.user_profiles.get(int(user_id))
        if profile is None:
            return True
        return bool(profile.get("is_cold_start_user", False))

    def _resolve_user_features(
        self,
        user_id: int | None,
        city: str | None = None,
        device: str | None = None,
        language: str | None = None,
    ) -> tuple[int, str, str, str]:
        profile = self.user_profiles.get(int(user_id), {}) if user_id is not None else {}
        uid = int(user_id) if user_id is not None else 0
        u_city = city or str(profile.get("city", "unknown"))
        u_device = device or str(profile.get("device", "unknown"))
        u_lang = language or str(profile.get("language", "en"))
        return uid, u_city, u_device, u_lang

    def score_items(
        self,
        user_id: int | None,
        item_indices: np.ndarray,
        city: str | None = None,
        device: str | None = None,
        language: str | None = None,
    ) -> np.ndarray:
        """Run Keras model.predict() on the requested item indices for a user."""
        assert self.model is not None
        assert self._item_ids is not None
        assert self._item_category_ids is not None
        assert self._item_seller_ids is not None
        assert self._item_log_prices is not None
        assert self._item_ctrs is not None
        assert self._item_ratings is not None

        n = len(item_indices)
        if n == 0:
            return np.array([], dtype=np.float32)

        uid, u_city, u_device, u_lang = self._resolve_user_features(
            user_id=user_id, city=city, device=device, language=language
        )

        inputs = {
            "user_id": np.full(n, uid, dtype=np.int64),
            "city": np.full(n, u_city, dtype=object),
            "device": np.full(n, u_device, dtype=object),
            "language": np.full(n, u_lang, dtype=object),
            "item_id": self._item_ids[item_indices],
            "category_id": self._item_category_ids[item_indices],
            "seller_id": self._item_seller_ids[item_indices],
            "log_price": self._item_log_prices[item_indices],
            "train_smoothed_ctr": self._item_ctrs[item_indices],
            "train_avg_rating": self._item_ratings[item_indices],
        }
        preds = self.model.predict(inputs, batch_size=2048, verbose=0)
        return np.asarray(preds, dtype=np.float32).reshape(-1)

    def predict_for_items(
        self,
        user_id: int | None,
        candidate_item_ids: list[int],
        city: str | None = None,
        device: str | None = None,
        language: str | None = None,
    ) -> list[RecommendedItem]:
        """Score and rank an explicit list of candidate item IDs."""
        valid_ids = [int(iid) for iid in candidate_item_ids if int(iid) in self.item_id_to_idx]
        if not valid_ids:
            return []

        indices = np.array([self.item_id_to_idx[iid] for iid in valid_ids], dtype=np.int64)
        scores = self.score_items(
            user_id=user_id,
            item_indices=indices,
            city=city,
            device=device,
            language=language,
        )

        paired = sorted(zip(valid_ids, scores.tolist()), key=lambda x: x[1], reverse=True)
        return [
            self._build_item(iid, score, source="keras_dense_nn")
            for iid, score in paired
        ]

    def recommend(
        self,
        user_id: int | None = None,
        top_k: int = 10,
        exclude_seen: bool = True,
        filter_out_of_stock: bool = True,
        city: str | None = None,
        device: str | None = None,
        language: str | None = None,
    ) -> list[RecommendedItem]:
        """Return top-K recommended items for a user."""
        assert self._item_ids is not None
        assert self._in_stock_mask is not None
        assert self.baseline is not None

        seen = (
            self.user_seen_items.get(int(user_id), set())
            if (exclude_seen and user_id is not None)
            else set()
        )

        if self.is_cold_start_user(user_id):
            pop_ids = self.baseline.recommend(
                user_id=user_id,
                top_k=top_k * 2,
                city=city,
                language=language,
                exclude_seen=exclude_seen,
            )
            results: list[RecommendedItem] = []
            for iid in pop_ids:
                meta = self.catalog_map.get(iid)
                if meta is None:
                    continue
                if filter_out_of_stock and int(meta.get("stock", 0)) <= 0:
                    continue
                score = float(self.baseline.item_scores.get(iid, 0.0))
                results.append(self._build_item(iid, score, source="popularity_fallback"))
                if len(results) >= top_k:
                    break
            return results

        mask = self._in_stock_mask.copy() if filter_out_of_stock else np.ones(len(self._item_ids), dtype=bool)
        if seen:
            for s_id in seen:
                idx = self.item_id_to_idx.get(s_id)
                if idx is not None:
                    mask[idx] = False

        cand_indices = np.where(mask)[0]
        if len(cand_indices) == 0:
            return []

        scores = self.score_items(
            user_id=user_id,
            item_indices=cand_indices,
            city=city,
            device=device,
            language=language,
        )
        top_order = np.argsort(scores)[::-1][:top_k]
        return [
            self._build_item(
                int(self._item_ids[cand_indices[pos]]),
                float(scores[pos]),
                source="keras_dense_nn",
            )
            for pos in top_order
        ]

    def _build_item(self, item_id: int, score: float, source: str) -> RecommendedItem:
        meta = self.catalog_map[int(item_id)]
        return RecommendedItem(
            item_id=int(meta["item_id"]),
            title=str(meta.get("title", f"Item #{item_id}")),
            category_id=int(meta.get("category_id", 0)),
            category_name=str(meta.get("category_name", "Unknown")),
            brand=str(meta.get("brand", "Generic")),
            price=float(meta.get("price", 0.0)),
            seller_id=int(meta.get("seller_id", 0)),
            seller_name=str(meta.get("seller_name", "Marketplace Seller")),
            stock=int(meta.get("stock", 0)),
            score=float(score),
            source=source,
        )

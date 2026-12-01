import unittest

from src.config import PathsConfig
from src.inference.predictor import RecommenderPredictor

_PATHS = PathsConfig()
_HAS_SERVING_ARTIFACTS = (
    (_PATHS.processed_dir / "split_metadata.json").exists()
    and (_PATHS.models_dir / "keras_recommender.keras").exists()
)


class TestModelAndInference(unittest.TestCase):

    @unittest.skipUnless(
        _HAS_SERVING_ARTIFACTS,
        "Requires processed datasets and trained keras_recommender.keras.",
    )
    def test_recommender_predictor_serves_warm_and_cold_users(self) -> None:
        svc = RecommenderPredictor(paths=PathsConfig()).load()

        warm_recs = svc.recommend(user_id=1, top_k=10, exclude_seen=True)
        self.assertEqual(len(warm_recs), 10)
        for r in warm_recs:
            self.assertGreater(r.stock, 0, "Out-of-stock items must never be recommended")

        cold_recs = svc.recommend(user_id=999999, top_k=10, city="Cairo", language="ar")
        self.assertEqual(len(cold_recs), 10)
        for r in cold_recs:
            self.assertGreater(r.stock, 0)

        ranked = svc.predict_for_items(user_id=1, candidate_item_ids=[1, 2, 3, 10, 20])
        self.assertGreaterEqual(len(ranked), 1)
        scores = [r.score for r in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()

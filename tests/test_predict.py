import unittest

from src.data import ARTIFACTS_DIR
from src.predict import Recommender


@unittest.skipUnless(
    (ARTIFACTS_DIR / "model.keras").exists()
    and (ARTIFACTS_DIR / "preprocessor.joblib").exists(),
    "Run `python -m src.train` first.",
)
class TestRecommenderPredictor(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.recommender = Recommender().load()

    def test_recommend_known_user_in_stock(self) -> None:
        items = self.recommender.recommend(user_id=1, top_k=5, filter_out_of_stock=True)
        self.assertEqual(len(items), 5)
        for item in items:
            self.assertGreater(item["stock"], 0)
            self.assertGreaterEqual(item["score"], 0.0)
            self.assertLessEqual(item["score"], 1.0)

        scores = [item["score"] for item in items]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_recommend_unknown_user_cold_start(self) -> None:
        self.assertFalse(self.recommender.is_known_user(999999))
        items = self.recommender.recommend(user_id=999999, top_k=5, city="Cairo")
        self.assertEqual(len(items), 5)
        for item in items:
            self.assertGreater(item["stock"], 0)

    def test_predict_items_ranking(self) -> None:
        ranked = self.recommender.predict_items(
            user_id=1, candidate_item_ids=[1, 2, 3, 10, 20]
        )
        self.assertEqual(len(ranked), 5)
        scores = [item["score"] for item in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))


if __name__ == "__main__":
    unittest.main()

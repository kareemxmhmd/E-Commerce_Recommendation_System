import unittest
from fastapi.testclient import TestClient

from api.main import app
from src.model import build_model
from src.predict import ARTIFACTS_DIR, Recommender


class TestSimpleRecommender(unittest.TestCase):
    def test_build_dense_model(self) -> None:
        model = build_model(input_dim=16)
        self.assertEqual(model.input_shape, (None, 16))
        self.assertEqual(model.output_shape, (None, 1))

    @unittest.skipUnless(
        (ARTIFACTS_DIR / "model.keras").exists(),
        "Run `python -m src.train` first.",
    )
    def test_predictor_recommend_and_predict(self) -> None:
        rec = Recommender().load()
        items = rec.recommend(user_id=1, top_k=5)
        self.assertEqual(len(items), 5)
        for item in items:
            self.assertGreater(item["stock"], 0)

        # Also works for an unknown (new) user
        cold_items = rec.recommend(user_id=999999, top_k=5, city="Cairo")
        self.assertEqual(len(cold_items), 5)

        ranked = rec.predict_items(user_id=1, candidate_item_ids=[1, 2, 3, 10])
        self.assertGreaterEqual(len(ranked), 1)
        scores = [x["score"] for x in ranked]
        self.assertEqual(scores, sorted(scores, reverse=True))

    @unittest.skipUnless(
        (ARTIFACTS_DIR / "model.keras").exists(),
        "Run `python -m src.train` first.",
    )
    def test_fastapi_endpoints(self) -> None:
        client = TestClient(app)

        health = client.get("/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["model_loaded"])

        rec_get = client.get("/recommend/42?top_k=5")
        self.assertEqual(rec_get.status_code, 200)
        self.assertEqual(rec_get.json()["count"], 5)

        rec_post = client.post("/recommend", json={"user_id": 42, "top_k": 3})
        self.assertEqual(rec_post.status_code, 200)
        self.assertEqual(len(rec_post.json()["recommendations"]), 3)

        pred = client.post(
            "/predict",
            json={"user_id": 42, "candidate_item_ids": [1, 2, 3, 10]},
        )
        self.assertEqual(pred.status_code, 200)
        self.assertGreaterEqual(len(pred.json()), 1)


if __name__ == "__main__":
    unittest.main()

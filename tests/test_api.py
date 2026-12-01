import unittest
from fastapi.testclient import TestClient

from api.main import app
from src.config import PathsConfig

_PATHS = PathsConfig()
_HAS_API_ARTIFACTS = (
    (_PATHS.processed_dir / "split_metadata.json").exists()
    and (_PATHS.models_dir / "keras_recommender.keras").exists()
)


@unittest.skipUnless(
    _HAS_API_ARTIFACTS,
    "Requires processed data and trained keras_recommender.keras.",
)
class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "healthy")
        self.assertTrue(data["model_loaded"])
        self.assertGreater(data["catalog_size"], 0)
        self.assertGreater(data["in_stock_items"], 0)

    def test_recommend_post_and_get(self) -> None:
        resp = self.client.post(
            "/recommend",
            json={
                "user_id": 42,
                "top_k": 5,
                "exclude_seen": True,
                "filter_out_of_stock": True,
            },
        )
        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["user_id"], 42)
        self.assertEqual(body["count"], 5)
        self.assertEqual(len(body["recommendations"]), 5)

        get_resp = self.client.get("/recommend/42?top_k=5")
        self.assertEqual(get_resp.status_code, 200)
        self.assertEqual(len(get_resp.json()["recommendations"]), 5)

    def test_predict_endpoint(self) -> None:
        pred_resp = self.client.post(
            "/predict",
            json={
                "user_id": 15,
                "candidate_item_ids": [1, 2, 3, 10, 20],
            },
        )
        self.assertEqual(pred_resp.status_code, 200)
        self.assertGreaterEqual(len(pred_resp.json()), 3)


if __name__ == "__main__":
    unittest.main()

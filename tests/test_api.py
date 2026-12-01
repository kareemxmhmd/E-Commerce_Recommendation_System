import unittest

from fastapi.testclient import TestClient

from api.main import app
from src.data import ARTIFACTS_DIR


@unittest.skipUnless(
    (ARTIFACTS_DIR / "model.keras").exists()
    and (ARTIFACTS_DIR / "preprocessor.joblib").exists(),
    "Run `python -m src.train` first.",
)
class TestFastAPIEndpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_root_and_health_endpoints(self) -> None:
        root = self.client.get("/")
        self.assertEqual(root.status_code, 200)
        self.assertIn("message", root.json())

        health = self.client.get("/health")
        self.assertEqual(health.status_code, 200)
        body = health.json()
        self.assertEqual(body["status"], "healthy")
        self.assertTrue(body["model_loaded"])
        self.assertGreater(body["total_items"], 0)
        self.assertGreater(body["known_users"], 0)

    def test_recommend_get_and_post(self) -> None:
        get_resp = self.client.get("/recommend/42?top_k=5")
        self.assertEqual(get_resp.status_code, 200)
        get_body = get_resp.json()
        self.assertEqual(get_body["user_id"], 42)
        self.assertTrue(get_body["is_known_user"])
        self.assertEqual(get_body["count"], 5)
        self.assertEqual(len(get_body["recommendations"]), 5)

        post_resp = self.client.post(
            "/recommend",
            json={"user_id": 999999, "top_k": 3, "city": "Cairo"},
        )
        self.assertEqual(post_resp.status_code, 200)
        post_body = post_resp.json()
        self.assertFalse(post_body["is_known_user"])
        self.assertEqual(post_body["count"], 3)

    def test_predict_endpoint_valid_and_invalid_items(self) -> None:
        valid_resp = self.client.post(
            "/predict",
            json={"user_id": 42, "candidate_item_ids": [1, 2, 3, 10]},
        )
        self.assertEqual(valid_resp.status_code, 200)
        items = valid_resp.json()
        self.assertEqual(len(items), 4)
        scores = [x["score"] for x in items]
        self.assertEqual(scores, sorted(scores, reverse=True))

        invalid_resp = self.client.post(
            "/predict",
            json={"user_id": 42, "candidate_item_ids": [-1, -2]},
        )
        self.assertEqual(invalid_resp.status_code, 400)


if __name__ == "__main__":
    unittest.main()

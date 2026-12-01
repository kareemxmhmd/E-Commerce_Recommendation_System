import unittest

import numpy as np

from src.data import RAW_DATA_DIR, load_raw_tables, prepare_training_data


class TestDataPipeline(unittest.TestCase):
    @unittest.skipUnless(
        (RAW_DATA_DIR / "impressions.parquet").exists(),
        "Requires raw parquet files in data/raw.",
    )
    def test_load_raw_tables(self) -> None:
        users, items, impressions = load_raw_tables()
        self.assertGreater(len(users), 0)
        self.assertGreater(len(items), 0)
        self.assertGreater(len(impressions), 0)
        self.assertIn("user_id", users.columns)
        self.assertIn("item_id", items.columns)
        self.assertIn("clicked", impressions.columns)

    @unittest.skipUnless(
        (RAW_DATA_DIR / "impressions.parquet").exists(),
        "Requires raw parquet files in data/raw.",
    )
    def test_prepare_training_data_shapes_and_types(self) -> None:
        X_train, X_test, y_train, y_test, preprocessor, stats = prepare_training_data(
            max_samples=500,
            test_size=0.2,
            random_state=42,
        )
        self.assertEqual(len(X_train), 400)
        self.assertEqual(len(X_test), 100)
        self.assertEqual(len(y_train), 400)
        self.assertEqual(len(y_test), 100)
        self.assertEqual(X_train.shape[1], X_test.shape[1])
        self.assertEqual(X_train.dtype, np.float32)
        self.assertIsNotNone(preprocessor)
        self.assertIn("global_ctr", stats)
        self.assertIn("item_ctr", stats)
        self.assertIn("user_ctr", stats)


if __name__ == "__main__":
    unittest.main()

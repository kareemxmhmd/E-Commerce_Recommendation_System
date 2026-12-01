import unittest

import numpy as np

from src.model import build_model


class TestKerasDenseModel(unittest.TestCase):
    def test_model_architecture_and_shapes(self) -> None:
        model = build_model(input_dim=20)
        self.assertEqual(model.input_shape, (None, 20))
        self.assertEqual(model.output_shape, (None, 1))

        # Should contain Dense layers and a sigmoid output in [0, 1]
        layer_types = [type(layer).__name__ for layer in model.layers]
        self.assertIn("Dense", layer_types)

        X_dummy = np.random.randn(8, 20).astype(np.float32)
        preds = model.predict(X_dummy, verbose=0)
        self.assertEqual(preds.shape, (8, 1))
        self.assertTrue(np.all((preds >= 0.0) & (preds <= 1.0)))

    def test_model_can_fit_one_step(self) -> None:
        model = build_model(input_dim=10)
        X = np.random.randn(32, 10).astype(np.float32)
        y = np.random.randint(0, 2, size=(32,)).astype(np.float32)
        history = model.fit(X, y, epochs=1, batch_size=16, verbose=0)
        self.assertIn("loss", history.history)
        self.assertEqual(len(history.history["loss"]), 1)


if __name__ == "__main__":
    unittest.main()

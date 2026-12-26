"""Unit tests for CNN inference fallback behavior."""
import os
import unittest

from ml import inference as cnn_inference
from tests.test_helpers import make_minimal_pdf


class TestCNNInferenceFallback(unittest.TestCase):
    def setUp(self):
        self._orig_enabled = os.environ.get("CNN_ENABLED")
        self._orig_model_path = os.environ.get("CNN_MODEL_PATH")

    def tearDown(self):
        if self._orig_enabled is None:
            os.environ.pop("CNN_ENABLED", None)
        else:
            os.environ["CNN_ENABLED"] = self._orig_enabled
        if self._orig_model_path is None:
            os.environ.pop("CNN_MODEL_PATH", None)
        else:
            os.environ["CNN_MODEL_PATH"] = self._orig_model_path

    def test_disabled_cnn_returns_disabled_status(self):
        os.environ["CNN_ENABLED"] = "false"
        status = cnn_inference.get_model_status()
        self.assertFalse(status["enabled"])
        self.assertFalse(status["loaded"])
        self.assertEqual(status["model_version"], "disabled")

    def test_missing_checkpoint_falls_back_gracefully(self):
        os.environ["CNN_ENABLED"] = "true"
        os.environ["CNN_MODEL_PATH"] = "/nonexistent/path/tamper_cnn.pt"
        model, _meta, err = cnn_inference.load_model(force=True)
        self.assertIsNone(model)
        self.assertIn("not found", err)

        res = cnn_inference.predict_pdf_bytes(make_minimal_pdf())
        self.assertFalse(res["available"])
        self.assertEqual(res["label"], "UNAVAILABLE")


if __name__ == "__main__":
    unittest.main()

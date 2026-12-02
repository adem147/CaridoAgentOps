import json
import onnxruntime as ort
import numpy as np
import os
from pathlib import Path

class ModelRegistry:
    def __init__(self, model_path: str | Path | None = None):
        models_dir = Path(__file__).parent / "models"
        self.model_path = Path(model_path) if model_path else models_dir / "best_model.onnx"
        self.metadata_path = models_dir / "model_metadata.json"
        self.metadata = self._load_metadata()
        self.feature_mode = self.metadata.get("feature_mode", "all")
        self.session = self._load_model()

    def _load_metadata(self):
        if not self.metadata_path.exists():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _load_model(self):
        if not self.model_path.exists():
            print(f"Warning: Model file {self.model_path} not found. Inference will fail.")
            return None

        # Load the ONNX model into the runtime session
        return ort.InferenceSession(str(self.model_path))

    def predict(self, features: np.ndarray):
        predictions, _ = self.predict_with_scores(features)
        return predictions

    def predict_with_scores(self, features: np.ndarray):
        """Return predicted labels and their ONNX classifier scores."""
        if self.session is None:
            raise FileNotFoundError("Model not loaded. Please run benchmark.py first.")

        # Ensure features is a numpy array and has the correct shape [1, input_dim]
        if features.ndim == 1:
            features = features.reshape(1, -1)

        # Get input name from session
        input_name = self.session.get_inputs()[0].name

        # Run inference
        outputs = self.session.run(None, {input_name: features.astype(np.float32)})
        predictions = np.asarray(outputs[0]).reshape(-1)
        score_maps = outputs[1] if len(outputs) > 1 else [{} for _ in predictions]
        scores = [
            float(score_map.get(int(label), 0.0))
            for label, score_map in zip(predictions, score_maps)
        ]
        return predictions, scores

# Singleton instance
registry = ModelRegistry()

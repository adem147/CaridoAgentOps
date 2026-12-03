import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort


class ModelRegistry:
    def __init__(
        self,
        model_path: str | Path | None = None,
        scaler_path: str | Path | None = None,
    ):
        models_dir = Path(__file__).resolve().parent / "models"
        configured_model_path = model_path or os.getenv("AUDIO_MODEL_PATH")
        self.model_path = (
            Path(configured_model_path)
            if configured_model_path
            else models_dir / "best_model.onnx"
        )
        configured_scaler = scaler_path or os.getenv("AUDIO_SCALER_PATH")
        self.scaler_path = (
            Path(configured_scaler)
            if configured_scaler
            else self.model_path.with_name("cardio_audio_scaler.joblib")
        )
        self.metadata_path = self.model_path.with_name("model_metadata.json")
        self.metadata = self._load_metadata()
        self.feature_mode = self.metadata.get("feature_mode", "all")
        self.input_dim = self.metadata.get("input_dim")
        labels = self.metadata.get("class_labels", {})
        self.class_names = (
            [labels[str(index)] for index in range(len(labels))]
            if labels
            else ["normal", "abnormal"]
        )
        self.model = None
        self.scaler = None
        self.session = self._load_model()

    def _load_metadata(self) -> dict:
        if not self.metadata_path.is_file():
            return {}
        return json.loads(self.metadata_path.read_text(encoding="utf-8"))

    def _load_model(self):
        if not self.model_path.is_file():
            print(f"Warning: Model file {self.model_path} not found. Inference will fail.")
            return None

        if self.model_path.suffix.lower() in {".pt", ".pth"}:
            import joblib
            import torch
            from models.custom_cnn import CustomCNN

            checkpoint = torch.load(
                self.model_path,
                map_location="cpu",
                weights_only=True,
            )
            self.input_dim = int(checkpoint["input_dim"])
            self.class_names = checkpoint.get(
                "class_names",
                ["normal", "abnormal"],
            )
            self.model = CustomCNN(self.input_dim, num_classes=len(self.class_names))
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.scaler = joblib.load(self.scaler_path)
            self.feature_mode = "mfcc"
            return self.model

        return ort.InferenceSession(str(self.model_path))

    def _prepare_features(self, features: np.ndarray) -> np.ndarray:
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if features.ndim != 2:
            raise ValueError(f"Expected a 2D feature array, received {features.ndim}D")
        if self.input_dim is not None and features.shape[1] != int(self.input_dim):
            raise ValueError(
                f"Expected {self.input_dim} features, received {features.shape[1]}"
            )
        return features.astype(np.float32)

    def predict(self, features: np.ndarray) -> np.ndarray:
        if self.model is not None:
            import torch

            prepared = self._prepare_features(features)
            scaled = self.scaler.transform(prepared).astype(np.float32)
            with torch.no_grad():
                logits = self.model(torch.from_numpy(scaled))
                return torch.argmax(logits, dim=1).cpu().numpy()

        predictions, _ = self.predict_with_scores(features)
        return predictions

    def predict_with_scores(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted labels and their ONNX classifier scores."""
        if self.model is not None:
            import torch

            prepared = self._prepare_features(features)
            scaled = self.scaler.transform(prepared).astype(np.float32)
            with torch.no_grad():
                probabilities = torch.softmax(
                    self.model(torch.from_numpy(scaled)),
                    dim=1,
                ).cpu().numpy()
            predictions = probabilities.argmax(axis=1)
            scores = probabilities[np.arange(len(predictions)), predictions]
            return predictions, scores

        if self.session is None:
            raise FileNotFoundError(
                f"Model not loaded at {self.model_path}. "
                "Set AUDIO_MODEL_PATH to a trained .pt or .onnx artifact."
            )

        prepared = self._prepare_features(features)
        input_name = self.session.get_inputs()[0].name
        outputs = self.session.run(None, {input_name: prepared})
        predictions = np.asarray(outputs[0]).reshape(-1)
        if len(outputs) < 2:
            return predictions, np.full(predictions.shape, np.nan, dtype=np.float32)

        score_maps = outputs[1]
        if isinstance(score_maps, (list, tuple)) and score_maps and isinstance(score_maps[0], dict):
            scores = np.asarray(
                [
                    float(score_map.get(int(label), np.nan))
                    for label, score_map in zip(predictions, score_maps)
                ],
                dtype=np.float32,
            )
        else:
            score_array = np.asarray(score_maps)
            if score_array.ndim != 2 or score_array.shape[0] != predictions.shape[0]:
                raise ValueError("ONNX classifier returned an unsupported score output")
            scores = score_array[
                np.arange(predictions.shape[0]),
                predictions.astype(int),
            ].astype(np.float32)
        return predictions, scores


registry = ModelRegistry()

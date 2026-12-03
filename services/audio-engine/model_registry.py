import json
import joblib
import onnxruntime as ort
import numpy as np
import os
from pathlib import Path
import torch

from models.custom_cnn import CustomCNN

class ModelRegistry:
    def __init__(
        self,
        model_path: str | Path | None = None,
        scaler_path: str | Path | None = None,
    ):
        default_model_path = Path(__file__).resolve().parent / "models" / "best_model.onnx"
        configured_model_path = model_path or os.getenv("AUDIO_MODEL_PATH")
        self.model_path = Path(configured_model_path) if configured_model_path else default_model_path
        configured_scaler = scaler_path or os.getenv("AUDIO_SCALER_PATH")
        self.scaler_path = (
            Path(configured_scaler)
            if configured_scaler
            else self.model_path.with_name("cardio_audio_scaler.joblib")
        )
        self.model = None
        self.scaler = None
        self.input_dim = None
        self.class_names = ["normal", "abnormal"]
        self.feature_mode = "all"
        self.session = self._load_model()

    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"Warning: Model file {self.model_path} not found. Inference will fail.")
            return None

        if self.model_path.suffix.lower() in {".pt", ".pth"}:
            checkpoint = torch.load(
                self.model_path,
                map_location="cpu",
                weights_only=True,
            )
            input_dim = int(checkpoint["input_dim"])
            self.class_names = checkpoint.get(
                "class_names",
                ["normal", "abnormal"],
            )
            self.model = CustomCNN(input_dim, num_classes=len(self.class_names))
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            self.scaler = joblib.load(self.scaler_path)
            self.input_dim = input_dim
            self.feature_mode = "mfcc"
            print(f"Loaded CNN checkpoint from {self.model_path}")
            return self.model

        # Load deployment metadata when available so the service extracts the
        # same feature representation used to train the exported model.
        metadata_path = self.model_path.with_name("model_metadata.json")
        if metadata_path.is_file():
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.input_dim = int(metadata["input_dim"])
            self.feature_mode = metadata["feature_mode"]
            labels = metadata["class_labels"]
            self.class_names = [labels[str(index)] for index in range(len(labels))]

        return ort.InferenceSession(str(self.model_path))

    def predict(self, features: np.ndarray):
        if self.model is not None:
            if features.ndim == 1:
                features = features.reshape(1, -1)
            if features.shape[1] != self.input_dim:
                raise ValueError(
                    f"Expected {self.input_dim} features, received {features.shape[1]}"
                )
            scaled = self.scaler.transform(features).astype(np.float32)
            with torch.no_grad():
                logits = self.model(torch.from_numpy(scaled))
                return torch.argmax(logits, dim=1).numpy()

        if self.session is None:
            raise FileNotFoundError(
                f"Model not loaded at {self.model_path}. "
                "Set AUDIO_MODEL_PATH to a trained .pt or .onnx artifact."
            )

        # Ensure features is a numpy array and has the correct shape [1, input_dim]
        if features.ndim == 1:
            features = features.reshape(1, -1)
        if self.input_dim is not None and features.shape[1] != self.input_dim:
            raise ValueError(
                f"Expected {self.input_dim} features, received {features.shape[1]}"
            )

        # Get input name from session
        input_name = self.session.get_inputs()[0].name

        # Run inference
        predictions = self.session.run(
            None,
            {input_name: features.astype(np.float32)},
        )[0]
        if predictions.ndim == 2 and predictions.shape[1] > 1:
            return predictions.argmax(axis=1)
        return predictions.reshape(-1)

# Singleton instance
registry = ModelRegistry()

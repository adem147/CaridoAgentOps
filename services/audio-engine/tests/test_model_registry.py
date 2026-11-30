import joblib
import numpy as np
import torch
from sklearn.preprocessing import StandardScaler

from model_registry import ModelRegistry
from models.custom_cnn import CustomCNN


def test_registry_loads_colab_cnn_checkpoint_and_predicts(tmp_path):
    features = np.random.default_rng(42).normal(size=(12, 20)).astype(np.float32)
    scaler = StandardScaler().fit(features)
    scaler_path = tmp_path / "cardio_audio_scaler.joblib"
    joblib.dump(scaler, scaler_path)

    model = CustomCNN(input_dim=20, num_classes=2)
    checkpoint_path = tmp_path / "cardio_audio_cnn.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "input_dim": 20,
            "num_classes": 2,
            "class_names": ["normal", "abnormal"],
        },
        checkpoint_path,
    )

    registry = ModelRegistry(checkpoint_path, scaler_path)
    predictions = registry.predict(features[:2])

    assert registry.feature_mode == "mfcc"
    assert registry.class_names == ["normal", "abnormal"]
    assert predictions.shape == (2,)
    assert set(predictions.tolist()) <= {0, 1}

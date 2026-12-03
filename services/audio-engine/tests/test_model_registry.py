import json
from pathlib import Path

import joblib
import numpy as np
import pytest
import torch
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType

from model_registry import ModelRegistry
from models.custom_cnn import AudioCustomCNN, CustomCNN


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


def test_registry_loads_onnx_deployment_metadata_and_checks_input_size(tmp_path):
    features = np.array([[-1, 0], [1, 1]], dtype=np.float32)
    labels = np.array([0, 1], dtype=np.int64)
    estimator = DecisionTreeClassifier(max_depth=2).fit(features, labels)
    onnx_model = convert_sklearn(
        estimator,
        initial_types=[("float_input", FloatTensorType([None, 2]))],
    )
    model_path = tmp_path / "best_model.onnx"
    model_path.write_bytes(onnx_model.SerializeToString())
    (tmp_path / "model_metadata.json").write_text(
        json.dumps(
            {
                "input_dim": 2,
                "feature_mode": "mfcc",
                "class_labels": {"0": "normal", "1": "abnormal"},
            }
        ),
        encoding="utf-8",
    )

    registry = ModelRegistry(model_path)

    assert registry.feature_mode == "mfcc"
    assert registry.class_names == ["normal", "abnormal"]
    assert registry.predict(features).tolist() == [0, 1]

    with np.testing.assert_raises_regex(ValueError, "Expected 2 features"):
        registry.predict(np.zeros((1, 1), dtype=np.float32))


def test_registry_default_model_path_is_independent_of_working_directory(tmp_path, monkeypatch):
    monkeypatch.delenv("AUDIO_MODEL_PATH", raising=False)
    monkeypatch.chdir(tmp_path)

    registry = ModelRegistry()

    expected_path = Path(__file__).resolve().parents[1] / "models" / "best_model.onnx"
    assert registry.model_path == expected_path


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_custom_cnn_predict_returns_numpy_from_cuda():
    model = AudioCustomCNN(input_dim=20)
    model.device = torch.device("cuda")
    model.model = model.model.to(model.device)

    predictions = model.predict(np.zeros((2, 20), dtype=np.float32))

    assert predictions.shape == (2,)

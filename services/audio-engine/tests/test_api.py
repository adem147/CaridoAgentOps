import io
import wave

from fastapi.testclient import TestClient
import main

client = TestClient(main.app)


def _valid_wav():
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(4000)
        wav.writeframes(b"\0\0" * 8000)
    return audio.getvalue()


def test_predict_endpoint_reports_missing_model(monkeypatch):
    monkeypatch.setattr(main.registry, "session", None)
    response = client.post(
        "/predict",
        files={"file": ("test.wav", _valid_wav(), "audio/wav")},
    )

    assert response.status_code == 500
    assert "Model not loaded" in response.json()["detail"]


def test_predict_endpoint_runs_deployed_onnx_model():
    response = client.post(
        "/predict",
        files={"file": ("test.wav", _valid_wav(), "audio/wav")},
    )

    assert response.status_code == 200
    assert response.json()["label"] in {"normal", "abnormal"}
    assert response.json()["analysis_scope"] == "full_recording"

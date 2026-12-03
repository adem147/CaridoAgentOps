import io
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

import main


def _upload():
    return SimpleNamespace(
        file=io.BytesIO(b"audio bytes"),
        filename="recording.wav",
        content_type="audio/wav",
    )


def test_analyze_pcg_forwards_to_orchestrator(monkeypatch):
    calls = {}
    result = {
        "status": "validated",
        "audio_result": {
            "prediction": 1,
            "label": "abnormal",
            "model": "SVM",
        },
        "classification": "pathological",
        "analysis": {
            "audio_assessment": "Abnormal sound.",
            "guideline_context": "Relevant guidance.",
            "recommendation": "Review clinically.",
            "limitations": "Not diagnostic.",
        },
    }

    class FakeResponse:
        def raise_for_status(self):
            return None

        def json(self):
            return result

    def fake_post(url, **kwargs):
        calls["url"] = url
        calls.update(kwargs)
        return FakeResponse()

    monkeypatch.setattr(main.requests, "post", fake_post)

    response = main.analyze_pcg(_upload(), prompt="What should I review?")

    assert calls["url"] == f"{main.ORCHESTRATOR_URL}/analyze"
    assert calls["files"]["file"] == (
        "recording.wav",
        b"audio bytes",
        "audio/wav",
    )
    assert calls["data"] == {"question": "What should I review?"}
    assert response["label"] == "pathological"
    assert response["model"] == "SVM"
    assert "Recommendation: Review clinically." in response["message"]


def test_analyze_pcg_reports_orchestrator_unavailable(monkeypatch):
    def fail_request(*_args, **_kwargs):
        raise main.requests.ConnectionError("offline")

    monkeypatch.setattr(main.requests, "post", fail_request)

    with pytest.raises(HTTPException) as error:
        main.analyze_pcg(_upload(), prompt="")

    assert error.value.status_code == 502
    assert "offline" in error.value.detail

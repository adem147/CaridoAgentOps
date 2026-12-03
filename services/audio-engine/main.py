import logging

from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import librosa
from preprocessing import resample_audio
from features import extract_features
from model_registry import registry

app = FastAPI(title="Audio Engine Service")
logger = logging.getLogger("uvicorn.error")


@app.get("/health")
async def health():
    """Report API availability and whether the mounted ONNX model is ready."""
    model_loaded = registry.session is not None
    return {
        "status": "healthy" if model_loaded else "degraded",
        "model_loaded": model_loaded,
        "model_name": registry.metadata.get("model_name"),
        "feature_mode": registry.feature_mode,
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    try:
        # 1. Read and Load Audio
        audio_bytes = await file.read()
        # Note: In production, use a temporary file or io.BytesIO for librosa
        import io
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=None)

        # 2. Preprocessing
        resampled = resample_audio(audio, sr)

        # 3. Feature extraction must match training: the SVM was trained on
        # one feature vector computed from each full resampled recording.
        features = extract_features(resampled, sr=2000, mode=registry.feature_mode)

        # 4. Inference via Model Registry
        prediction, scores = registry.predict_with_scores(features)
        prediction_value = int(prediction[0])
        score = scores[0]
        label = registry.metadata.get("class_labels", {}).get(
            str(prediction_value), "unknown"
        )
        logger.info(
            "Audio prediction | file=%s | prediction=%s (%s) | score=%.4f",
            file.filename,
            prediction_value,
            label,
            score,
        )

        return {
            "prediction": prediction_value,
            "label": label,
            "status": "success",
            "model": registry.metadata.get("model_name"),
            "analysis_scope": "full_recording",
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

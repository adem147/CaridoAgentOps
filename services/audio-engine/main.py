from fastapi import FastAPI, UploadFile, File, HTTPException
import uvicorn
import numpy as np
import librosa
from preprocessing import resample_audio, get_windows
from features import extract_features, FeatureConfig
from model_registry import registry

app = FastAPI(title="Audio Engine Service")


@app.get("/health")
async def health():
    if registry.model is None and registry.session is None:
        raise HTTPException(status_code=503, detail="Audio model not loaded")
    return {"service": "audio-engine", "status": "ok"}


@app.post("/predict")
async def predict(file: UploadFile = File(...), window_size: int = 2):
    try:
        # 1. Read and Load Audio
        audio_bytes = await file.read()
        # Note: In production, use a temporary file or io.BytesIO for librosa
        import io
        audio, sr = librosa.load(io.BytesIO(audio_bytes), sr=None)

        # 2. Preprocessing
        resampled = resample_audio(audio, sr)

        # The trained CNN uses MFCC means over the complete recording.
        if registry.feature_mode == "mfcc":
            analysis_audio = resampled
            analysis_scope = "full_recording"
        else:
            analysis_audio = next(get_windows(resampled, window_size))
            analysis_scope = f"first_{window_size}s_window"

        features = extract_features(
            analysis_audio,
            sr=2000,
            mode=registry.feature_mode,
        )

        # 4. Inference via Model Registry
        prediction = registry.predict(features)
        predicted_class = int(prediction[0])

        return {
            "prediction": predicted_class,
            "label": registry.class_names[predicted_class],
            "status": "success",
            "window_size": f"{window_size}s",
            "analysis_scope": analysis_scope,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)

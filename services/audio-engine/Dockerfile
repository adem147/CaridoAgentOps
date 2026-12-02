FROM python:3.11-slim

WORKDIR /app

# Librosa/SoundFile needs libsndfile to decode WAV audio in the Linux image.
RUN apt-get update && apt-get install --no-install-recommends -y libsndfile1 && rm -rf /var/lib/apt/lists/*

COPY requirements-runtime.txt .
RUN pip install --no-cache-dir -r requirements-runtime.txt

# Copy only inference code. Training, MLflow, PyTorch, and evaluation scripts
# deliberately stay out of this runtime image.
COPY main.py model_registry.py preprocessing.py features.py ./

# Docker Compose mounts the latest host-trained ONNX model here at runtime.
RUN mkdir -p /app/models


CMD ["python", "main.py"]

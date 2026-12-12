FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PORT=8080

# System dependencies for audio processing (ffmpeg, libsndfile1)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-warm basic-pitch ONNX model path during Docker build to minimize Cloud Run cold starts
RUN python -c "import basic_pitch; print('basic-pitch ready:', basic_pitch.ICASSP_2022_MODEL_PATH)"

COPY neo4j/ ./neo4j/
COPY backend/ ./backend/
COPY frontend/ ./frontend/
COPY demos/ ./demos/

EXPOSE 8080

CMD ["uvicorn", "backend.main:app", "--host", "0.0.0.0", "--port", "8080"]

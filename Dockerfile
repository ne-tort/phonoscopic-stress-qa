# syntax=docker/dockerfile:1
# HTTP-сервис phonoscopic-stress-v3 для book-voice.
#
# Образ самодостаточный: CPU-колесо torch, ffmpeg и веса модели внутри.
# Веса (CC BY-NC 4.0) в git не входят — скачиваются `scripts/download-model.py`
# до сборки. Версии зафиксированы по проверенному набору из requirements.txt.
#
#   docker build -t book-qa-v3:local .
#   docker run --rm -p 127.0.0.1:8191:8190 book-qa-v3:local

FROM python:3.12-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    OMP_NUM_THREADS=2 \
    MKL_NUM_THREADS=2

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Сначала зависимости — слой переиспользуется, пока не менялись версии.
RUN pip install --no-cache-dir numpy==2.5.4 scipy==1.16.2 transformers==5.24.1 \
    && pip install --no-cache-dir \
        --extra-index-url https://download.pytorch.org/whl/cpu \
        torch==2.14.1+cpu

COPY stress_audio_qa ./stress_audio_qa
COPY tools/qa_service.py ./tools/qa_service.py
COPY models/phonoscopic-stress-v3 ./models/phonoscopic-stress-v3
COPY LICENSE-MODEL.txt NOTICE ./

RUN useradd --create-home --uid 10001 app
USER app

EXPOSE 8190
HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8190/health', timeout=3)"

ENTRYPOINT ["python", "tools/qa_service.py", \
    "--model", "models/phonoscopic-stress-v3", \
    "--device", "cpu", \
    "--host", "0.0.0.0", \
    "--port", "8190", \
    "--ffmpeg", "ffmpeg"]

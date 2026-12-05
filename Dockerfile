FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    PYTHONPATH=/app/src MLFLOW_DISABLE_AGENT_HINT=1 \
    DATASET_PATH=/data/nvda.csv EVIDENCE_PATH=/evidence MODEL_DIR=/models \
    BUNDLED_MODELS=/app/models MANIFEST_PATH=/evidence/model_manifest.json

RUN apt-get update && apt-get install -y --no-install-recommends make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements-app.txt .
RUN pip install --retries 10 --timeout 60 -r requirements-app.txt

COPY . .
ARG GIT_SHA=unknown
ENV GIT_SHA=${GIT_SHA}
# restore the DVC-tracked dataset from the packaged cache and place it at DATASET_PATH
RUN python scripts/restore_data.py && mkdir -p /data /evidence /models \
    && cp data/nvda.csv /data/nvda.csv

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=3 \
  CMD python -c "import urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)" || exit 1
CMD ["uvicorn", "nvda.api:app", "--host", "0.0.0.0", "--port", "8000"]

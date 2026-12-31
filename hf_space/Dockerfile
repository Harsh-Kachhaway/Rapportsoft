# syntax=docker/dockerfile:1.7
# Build context: repository root (`docker build -f hf_space/Dockerfile -t contract-hf-space .`)
# Defaults to CPU-only PyTorch wheels (~2.5 GB smaller & ~5x faster build on free HF CPU Spaces).
# For GPU Spaces, pass: --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
FROM python:3.11-slim

ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/tmp/hf_cache \
    SAMPLES_DIR=/app/data/samples \
    ADAPTER_PATH=/app/models/lora_adapter

WORKDIR /app

COPY hf_space/requirements.txt ./requirements.txt
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --extra-index-url ${TORCH_INDEX_URL} -r requirements.txt

COPY services/api/schemas.py services/api/chains.py ./services/api/
COPY services/model_server/rope_utils.py ./services/model_server/
COPY data/samples ./data/samples
COPY models/lora_adapter ./models/lora_adapter
COPY hf_space/app.py ./hf_space/app.py

EXPOSE 7860
CMD ["uvicorn", "hf_space.app:app", "--host", "0.0.0.0", "--port", "7860"]

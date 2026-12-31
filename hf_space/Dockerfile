# Build context: repository root (`docker build -f hf_space/Dockerfile -t contract-hf-space .`)
# Also works directly when pushed as a Hugging Face Space (sdk: docker, app_port: 7860)
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/tmp/hf_cache \
    SAMPLES_DIR=/app/data/samples \
    ADAPTER_PATH=/app/models/lora_adapter

WORKDIR /app

COPY hf_space/requirements.txt ./requirements.txt
RUN pip install --upgrade pip && pip install -r requirements.txt

COPY services/api/schemas.py services/api/chains.py ./services/api/
COPY services/model_server/rope_utils.py ./services/model_server/
COPY data/samples ./data/samples
COPY models/lora_adapter ./models/lora_adapter
COPY hf_space/app.py ./hf_space/app.py

EXPOSE 7860
CMD ["uvicorn", "hf_space.app:app", "--host", "0.0.0.0", "--port", "7860"]

# syntax=docker/dockerfile:1.7
FROM pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements.txt

# Remove mismatched preinstalled torchvision/torchaudio (unused by text-only LLM server)
RUN pip uninstall -y torchvision torchaudio || true

# transformers 5.x apply_chat_template requires jinja2>=3.1.6 (base image ships 3.1.4)
RUN pip install --no-cache-dir -U "jinja2>=3.1.6"

# Provide gcc + libc headers so Triton can JIT-compile CudaUtils on first /generate
RUN apt-get update && apt-get install -y --no-install-recommends gcc libc6-dev && rm -rf /var/lib/apt/lists/*

COPY rope_utils.py app.py ./

EXPOSE 8001
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8001"]

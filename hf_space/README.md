---
title: Contract & SLA AI Assistant (RoPE + LoRA)
emoji: 📄
colorFrom: teal
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# Contract & SLA AI Assistant — Hugging Face Space

All-in-one container running:
- **Gradio side-by-side Testing UI** at `/`
- **LangChain + FastAPI REST API** at `/docs`, `/health`, `/api/analyze`, `/api/compare`, `/api/upload`
- **4 live modes** on a single model: `base` (No-RoPE), `rope` (`yarn ×2.0`), `lora` (No-RoPE), `rope_lora` (`yarn ×2.0`).

> **Note for Free CPU Spaces:** Set `MODEL_ID` in Space Variables (defaults to `Qwen/Qwen2.5-3B-Instruct` in `bfloat16`; on free 2-vCPU Spaces, inference is slower than GPU — `Qwen/Qwen2.5-1.5B-Instruct` can be set for quicker interactive demos, or attach a T4 GPU Space).

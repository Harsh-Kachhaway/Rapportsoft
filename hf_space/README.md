---
title: ClauseInk — Contract & SLA AI Studio
emoji: "\U0001F4C4"
colorFrom: green
colorTo: gray
sdk: gradio
sdk_version: 5.20.0
app_file: hf_space/app.py
suggested_hardware: zero-a10g
pinned: false
license: apache-2.0
---

# ClauseInk — Contract & SLA AI Studio (Free Gradio Space)

Split-screen **Contract & SLA AI Assistant** powered by **Qwen2.5-3B**, **RoPE scaling (`YaRN x2.0`)**, **QLoRA** ([`harsh8001/qwen2.5-3b-contract-lora`](https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora)), and **LangChain LCEL**, styled with the [`harsh8001/skymist`](https://huggingface.co/spaces/gradio/theme-gallery) theme.

- **Product Tab:** Upload PDF/TXT or pick a sample contract on the left; chat or extract all 14 structured terms on the right.
  - Smart task routing from held-out benchmarks: **Extract → `rope_lora` (96.7% ext accuracy)** · **QA → `rope` (100% multi-part recall & ~2× faster)**.
- **Evaluator Lab Tab:** Toggle all 4 modes side by side (`base`, `rope`, `lora`, `rope_lora`) with token budgets (`2K / 4K / 6K`), latency, speed, VRAM, and schema validation.

### Space Variables (Optional)
| Variable | Default | Notes |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen2.5-1.5B-Instruct` (CPU) / `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` (CUDA) | Auto-picks fast CPU-friendly or 4-bit GPU model |
| `ADAPTER_PATH` | `harsh8001/qwen2.5-3b-contract-lora` | Local folder or Hugging Face Hub repo ID |
| `ROPE_SCALING_TYPE` | `yarn` | `yarn`, `dynamic`, `linear`, or `none` |
| `ROPE_FACTOR` | `2.0` | Scaling factor when RoPE is active |

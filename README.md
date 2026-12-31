# ClauseInk — Long-Context Contract & SLA AI Assistant

<p align="left">
  <img alt="Python" src="https://img.shields.io/badge/Python-3.11%20%7C%203.13-1F6E5D?style=flat-square&logo=python&logoColor=white" />
  <img alt="Model" src="https://img.shields.io/badge/Base%20Model-Qwen2.5--3B--Instruct-3F4750?style=flat-square" />
  <img alt="Quantization" src="https://img.shields.io/badge/Quantization-4--bit%20NF4-5F6770?style=flat-square" />
  <img alt="Adaptation" src="https://img.shields.io/badge/Adaptation-RoPE%20(YaRN%20%C3%972)%20%2B%20QLoRA-1F6E5D?style=flat-square" />
  <img alt="LangChain" src="https://img.shields.io/badge/Orchestration-LangChain%20LCEL-3F4750?style=flat-square" />
  <img alt="FastAPI" src="https://img.shields.io/badge/API-FastAPI-5F6770?style=flat-square&logo=fastapi&logoColor=white" />
  <img alt="React" src="https://img.shields.io/badge/UI-React%20%2B%20Vite-3F4750?style=flat-square&logo=react&logoColor=white" />
  <img alt="Gradio" src="https://img.shields.io/badge/HF%20Space-Gradio%20ZeroGPU-5F6770?style=flat-square&logo=gradio&logoColor=white" />
  <img alt="Docker" src="https://img.shields.io/badge/Deploy-Docker%20Compose-1F6E5D?style=flat-square&logo=docker&logoColor=white" />
  <a href="https://huggingface.co/spaces/harsh8001/clauseink"><img alt="Live Demo" src="https://img.shields.io/badge/Live%20Demo-HF%20ZeroGPU%20Space-1F6E5D?style=flat-square&logo=huggingface&logoColor=white" /></a>
  <img alt="VRAM" src="https://img.shields.io/badge/VRAM-2.5%E2%80%932.7%20GB%20(RTX%202050)-3F4750?style=flat-square" />
</p>

End-to-end **Commercial Contract & SaaS SLA AI Assistant** built to run locally on a **4 GB VRAM GPU**. Pairs a **4-bit NF4 `unsloth/Qwen2.5-3B-Instruct-bnb-4bit`** backbone with a **QLoRA adapter** ([`harsh8001/qwen2.5-3b-contract-lora`](https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora)), a **zero-reload runtime `RoPESwitcher`** (`default` vs `YaRN ×2.0`), a **LangChain LCEL orchestration pipeline** with TF-IDF overflow retrieval and Pydantic repair retries, **two polished UIs** (React Studio + Gradio ZeroGPU), and **complete evaluation reports**.

**[Live Demo (HF Space)](https://huggingface.co/spaces/harsh8001/clauseink)** · **[LoRA Adapter](https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora)** · **[Dataset](https://huggingface.co/datasets/harsh8001/contract-sla-msa-dataset)** · **[RoPE & LoRA Report (PDF)](evaluation/RoPE_and_LoRA_Report.pdf)** · **[Full App Report (PDF)](evaluation/Contract_AI_Assistant_Report.pdf)** · **[Colab Notebook](notebooks/train_lora_colab.ipynb)**

---

## Quick Start

### Option A — Docker Compose with NVIDIA GPU *(Recommended)*

```powershell
Copy-Item .env.example .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build
```

Check startup logs once ready:
```powershell
docker logs contract-orchestration-api
```

| Endpoint | URL |
|---|---|
| **ClauseInk UI (Studio + Evaluator Lab)** | http://localhost:3000 |
| **API Swagger Docs** | http://localhost:8000/docs |
| **Health Check** | http://localhost:8000/health |

*(CPU-only fallback: run `docker compose up -d --build` without `-f docker-compose.gpu.yml`. If `models/lora_adapter/` is empty, the model server automatically pulls [`harsh8001/qwen2.5-3b-contract-lora`](https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora) from Hugging Face Hub.)*

### Option B — Local Python + Vite *(No Docker)*

Run each service in its own PowerShell terminal:

```powershell
# Terminal 1 — Model Server (:8001)
$env:MODEL_ID="unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
$env:ADAPTER_PATH="$PWD\models\lora_adapter"
$env:DEVICE="cuda"
$env:QUANTIZE_4BIT="true"
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir services\model_server --host 127.0.0.1 --port 8001

# Terminal 2 — LangChain API (:8000)
$env:MODEL_SERVER_URL="http://127.0.0.1:8001"
.\.venv\Scripts\python.exe -m uvicorn app:app --app-dir services\api --host 127.0.0.1 --port 8000

# Terminal 3 — React UI (:5173)
Set-Location services\ui; npm run dev
```

### Option C — Free Cloud Demo *(Hugging Face ZeroGPU Space)*

`hf_space/` ships a Gradio UI styled with [`harsh8001/skymist`](https://huggingface.co/spaces/gradio/theme-gallery) and configured for **`zero-a10g`** (`sdk: gradio`, `app_file: hf_space/app.py`).

---

## Links & Artifacts

| Resource | Link / Path |
|---|---|
| **Live Cloud Demo (ZeroGPU)** | [`harsh8001/clauseink`](https://huggingface.co/spaces/harsh8001/clauseink) |
| **Trained QLoRA Adapter** | [`harsh8001/qwen2.5-3b-contract-lora`](https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora) |
| **MSA / SLA Dataset** | [`harsh8001/contract-sla-msa-dataset`](https://huggingface.co/datasets/harsh8001/contract-sla-msa-dataset) |
| **4-bit Base Model (Serving)** | [`unsloth/Qwen2.5-3B-Instruct-bnb-4bit`](https://huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit) |
| **Original Base Model (Training)** | [`Qwen/Qwen2.5-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct) |
| **Public Legal QA Mix (CUAD)** | [`theatticusproject/cuad-qa`](https://huggingface.co/datasets/theatticusproject/cuad-qa) |
| **RoPE & LoRA Report** | [`evaluation/RoPE_and_LoRA_Report.pdf`](evaluation/RoPE_and_LoRA_Report.pdf) · [`ROPE_LORA_REPORT.md`](evaluation/ROPE_LORA_REPORT.md) |
| **Full Application Report** | [`evaluation/Contract_AI_Assistant_Report.pdf`](evaluation/Contract_AI_Assistant_Report.pdf) · [`report.md`](evaluation/report.md) |
| **Colab T4 Training Notebook** | [`notebooks/train_lora_colab.ipynb`](notebooks/train_lora_colab.ipynb) |

---

## System Architecture

![ClauseInk System Architecture](docs/diagrams/system_architecture.png)

- **Single resident GPU model:** All 4 ablation modes (`base`, `rope`, `lora`, `rope_lora`) share **one** 4-bit NF4 base instance (`~2.05 GB` weights, `2.50–2.68 GB` peak VRAM) with **0 ms switching** via `RoPESwitcher` and PEFT `disable_adapter()`.
- **Dual UIs:**
  - **Studio View (Product):** Left PDF/Text viewer + right Chat / Key Terms / JSON assistant with **smart task routing** (`Extract → rope_lora` · `QA → rope`).
  - **Evaluator Lab:** Side-by-side comparison across all 4 modes, token budgets (`2K / 4K / 6K`), latency, throughput, peak VRAM, and schema validation.
- **LangChain LCEL Orchestration:** Validates uploads (`413` / `415` / `422`), routes oversized documents via `RecursiveCharacterTextSplitter` + TF-IDF chunk ranking (`context_strategy: "chunked_retrieval"`), validates 14 typed fields with `PydanticOutputParser`, and performs a **1-shot automatic JSON repair retry** before graceful fallback.

![LangChain LCEL Pipeline](docs/diagrams/langchain_pipeline.png)

---

## RoPE Scaling & QLoRA Adaptation

![RoPE + QLoRA Workflow](docs/diagrams/rope_lora_workflow.png)

| Parameter | Value |
|---|---|
| **Dataset** | `240` synthetic MSA/SLA + `220` real CUAD QA (zero entity / title / clause overlap) |
| **Validation / Test Splits** | `val=40` · `test_short=24` · `test_extended=24` · `test_needle=24` (`1K–3.8K` × B/M/E) |
| **QLoRA Config** | `r=16`, `lora_alpha=32`, `lora_dropout=0.05`, 7 attn+MLP projections, assistant-only loss |
| **Training Loss (Colab T4)** | `val: 1.0756 → 0.2625` (−75.6%) · `last train: 0.1748` (`46` optimizer steps) |
| **Adapter Artifact** | `adapter_model.safetensors` (`114.25 MB`, `peft 0.22.0`, unmerged) |
| **RoPESwitcher** | `default` (`attn_scale=1.0000`, `inv_freq_norm=1.688817`) ↔ `yarn ×2.0` (`1.0693`, `1.688813`) |

*Honest note:* `Qwen2.5-3B-Instruct` already ships with **32,768 native context**. `YaRN ×2.0` extends the theoretical ceiling to 65,536 tokens (beyond 4 GB VRAM KV capacity), so our benchmark reports honestly whether enabling scaling at 1K–4K helps, stays neutral, or shifts recall.

---

## Benchmark Results *(RTX 2050 · 4 GB VRAM · 4-bit NF4)*

| Mode | Short JSON | Ext JSON | Short Acc | Ext Acc | Short QA | Ext QA | Needle | p50 (ms) | p95 (ms) | Tok/s | Peak VRAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 100.0% | 100.0% | 83.3% | 80.8% | **100.0%** | **100.0%** | 100.0% | 3,819 | 20,931 | **6.15** | **2,503 MB** |
| `rope` | 100.0% | 100.0% | 83.3% | 83.3% | **100.0%** | **100.0%** | 100.0% | 4,023 | 23,036 | 5.51 | **2,503 MB** |
| `lora` | 100.0% | 100.0% | **93.3%** | **96.7%** | 75.0% | 75.0% | 100.0% | 3,968 | 36,952 | 2.73 | 2,680 MB |
| `rope_lora` | 100.0% | 100.0% | **93.3%** | **96.7%** | 75.0% | 75.0% | 100.0% | 3,998 | 35,616 | 2.99 | 2,680 MB |

![Task Quality Comparison](evaluation/results/quality_comparison.png)

### Key Takeaways & Smart Routing
- **Extraction win:** QLoRA jumped extended field accuracy **`80.8% → 96.7%` (+15.9 pts)** and short **`83.3% → 93.3%` (+10.0 pts)** with **`100%` valid JSON** and only `+177 MB` VRAM.
- **RoPE gain:** `yarn ×2.0` nudged base extended accuracy **`80.8% → 83.3%` (+2.5 pts)** at zero extra VRAM.
- **Tradeoffs documented honestly:** Short CUAD spans caused early EOS on multi-part QA (`100% → 75%`), and unmerged PEFT halved throughput (`6.15 → 2.73–2.99 tok/s`).
- **Smart task routing (live in both UIs):** `Extract → rope_lora` (96.7% accuracy) · `QA → rope` (100% recall, ~2× faster).

---

## Regenerate Visuals, Reports & Benchmarks

```powershell
# 1. Regenerate all minimal charts & workflow diagrams
.\.venv\Scripts\python.exe docs\generate_minimal_visuals.py

# 2. Rebuild BOTH PDF reports (RoPE & LoRA + Full App)
.\.venv\Scripts\python.exe evaluation\build_rope_lora_report.py
.\.venv\Scripts\python.exe evaluation\build_pdf_report.py

# 3. (Optional) Re-run the live 4-mode GPU benchmark
.\.venv\Scripts\python.exe evaluation\evaluate.py --model-server-url http://127.0.0.1:8001 --max-per-split 4
```

---

## Configuration (`.env`)

| Variable | Default | Purpose |
|---|---|---|
| `MODEL_ID` | `unsloth/Qwen2.5-3B-Instruct-bnb-4bit` | Pre-quantized 4-bit base model (~2.05 GB) |
| `ADAPTER_PATH` | `/models/lora_adapter` | Local PEFT adapter directory |
| `ADAPTER_HUB_FALLBACK` | `harsh8001/qwen2.5-3b-contract-lora` | Auto-downloaded via `snapshot_download` if local mount missing |
| `DEVICE` | `auto` | `auto`, `cuda`, or `cpu` |
| `QUANTIZE_4BIT` | `true` | Enables 4-bit NF4 on CUDA |
| `ROPE_SCALING_TYPE` | `yarn` | `yarn`, `dynamic`, `linear`, or `none` |
| `ROPE_FACTOR` | `2.0` | RoPE scaling multiplier |
| `MAX_CONTEXT_LENGTH` | `4096` | Default GPU token budget |
| `DEFAULT_MODE` | `rope_lora` | Default mode for Evaluator Lab |
| `API_PORT` / `UI_PORT` | `8000` / `3000` | Exposed host ports |

---

## Project Layout

```text
Rapportsoft/
├── data/
│   ├── schemas.py                        # Pydantic ContractExtraction (14 typed fields)
│   ├── generate_dataset.py               # Zero-leakage MSA/SLA generator
│   ├── generate_demo_pdfs.py             # Formatted short / extended / overflow PDFs
│   ├── train.jsonl / val.jsonl           # Training & validation splits
│   ├── test_short / extended / needle    # Held-out evaluation suites
│   └── samples/                          # Built-in sample contracts for UI
├── notebooks/
│   └── train_lora_colab.ipynb            # Colab T4 QLoRA notebook (MSA/SLA + CUAD)
├── models/lora_adapter/                  # Trained adapter (safetensors gitignored; meta tracked)
├── services/
│   ├── model_server/                     # FastAPI 4-bit server + RoPESwitcher + LoRA toggle
│   ├── api/                              # LangChain LCEL + PyMuPDF + overflow RAG + repair retry
│   └── ui/                               # ClauseInk React + Vite + Nginx UI (Studio + Lab)
├── hf_space/                             # Free Gradio ZeroGPU Space (harsh8001/skymist theme)
├── docs/
│   ├── generate_minimal_visuals.py       # Minimal editorial chart & diagram generator
│   └── diagrams/                         # Generated PNG workflows & plots
├── evaluation/
│   ├── evaluate.py                       # 4-mode benchmark runner
│   ├── build_rope_lora_report.py         # Dedicated RoPE & LoRA PDF generator
│   ├── build_pdf_report.py               # Full-application PDF generator
│   ├── ROPE_LORA_REPORT.md               # Dedicated RoPE & LoRA Markdown report
│   ├── report.md                         # Evaluation report + 4 observed failure cases
│   └── results/                          # Metrics JSON/CSV + minimal evaluation charts
├── docker-compose.yml                    # Single-command multi-service stack
├── docker-compose.gpu.yml                # NVIDIA GPU reservation override
└── .env.example                          # Runtime configuration template
```

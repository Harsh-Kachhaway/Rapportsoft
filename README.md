# Long-Context Contract & SLA AI Assistant

End-to-end AI assistant for **Commercial Contracts & SaaS SLAs**, pairing a **4-bit QLoRA-adapted `Qwen/Qwen2.5-3B-Instruct`** model with a **LangChain LCEL orchestration API**, **multi-container Docker Compose deployment**, **automated evaluation suite**, and a **React + Vite + Nginx side-by-side Testing UI**.

---

## 1. Architecture

```text
React + Vite + Nginx UI (:3000)
        │  /api/* (proxied internally)
        ▼
LangChain + FastAPI Orchestration API (:8000)
  • Document loading (.txt / .md / .pdf via PyMuPDF) + size validation
  • Token budget check & overflow router (direct vs TF-IDF chunked retrieval)
  • ChatPromptTemplate (+ bounded session memory for QA)
  • PydanticOutputParser + 1-shot automatic JSON repair retry
        │  internal Docker DNS (http://model-server:8001)
        ▼
Model Server (:8001, internal only)
  • Single Qwen/Qwen2.5-3B-Instruct instance (4-bit NF4 on CUDA, FP16/CPU fallback)
  • Zero-duplication Base vs LoRA toggle via PEFT disable_adapter()
  • Env-configurable context limit & optional RoPE scaling config
```

---

## 2. Design Choices & Justifications

### Why `Qwen/Qwen2.5-3B-Instruct` + QLoRA (instead of TinyLlama-1.1B + RoPE)?
- **Real QA & LangChain reliability:** Compact 1B models like TinyLlama-1.1B struggle with unseen real-world contract prose, multi-clause reasoning, and LangChain structured parsing / repair loops. `Qwen2.5-3B-Instruct` offers dramatically stronger reading comprehension and instruction following.
- **Fits inside 4 GB VRAM locally:** Using **4-bit NF4 quantization** (`bitsandbytes` with `float16` compute dtype for Turing `sm_75` / RTX 2050), the model takes **~2.2–2.6 GB VRAM**, leaving comfortable headroom for a 4,096-token KV cache.
- **Honest RoPE positioning:** Because `Qwen2.5-3B-Instruct` already ships with a **32,768 native context window**, enabling artificial RoPE scaling (`ROPE_SCALING_TYPE=dynamic`) is unnecessary by default. We keep `ROPE_SCALING_TYPE` and `ROPE_FACTOR` cleanly configurable in `services/model_server/rope_utils.py` for shorter-context models (e.g., TinyLlama-1.1B with 2,048 native context), while focusing this deployment on **Option B (LoRA)** + **explicit context-budget / chunked-retrieval overflow handling**.

### Training Recipe (Google Colab T4 → Local Docker)
- **Adapter:** QLoRA `r=16`, `lora_alpha=32`, `lora_dropout=0.05` on attention + MLP projections (`q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj`).
- **Dataset (`data/` + CUAD):**
  - Clean, **zero-leakage** synthetic MSA/SLA contracts (`240` train / `40` val / `24` short test / `24` extended test / `24` needle-in-a-haystack) with **disjoint vendor/customer pools, boilerplate clauses, and wording templates** between train and test.
  - Real public commercial contract QA clauses from **`theatticusproject/cuad-qa`** (~220 concise samples) loaded directly inside the Colab notebook so the adapter generalizes to real uploaded PDFs.
- **Assistant-only loss masking:** Cross-entropy loss is computed strictly on target JSON / answer tokens (not contract boilerplate).

### Failure & Overflow Handling in LangChain (`services/api/chains.py`)
- **Oversized or invalid uploads:** Enforces MIME/extension (`.txt`, `.md`, `.pdf`), file size (`MAX_UPLOAD_BYTES=5MB` → `413`), empty/corrupt PDF checks (`422`), and max text length (`250,000` chars).
- **Inputs exceeding active token budget:** Uses `RecursiveCharacterTextSplitter` + TF-IDF ranked chunk selection (`context_strategy: "chunked_retrieval"`), forcing beginning/end clause coverage for extraction and question relevance for QA while preserving reading order.
- **Schema validation failures:** Isolates JSON from markdown fences/chatter, validates with LangChain's `PydanticOutputParser` against `ContractExtraction`, triggers **1 targeted repair retry** feeding the exact Pydantic validation errors back to the model, and falls back gracefully to partial parsed output + `schema_valid: false` + `validation_errors[]` (never a 500 error).

---

## 3. Quick Start

### Step 1 — Train the QLoRA Adapter on Google Colab (Free T4 GPU)
1. Open [`notebooks/train_lora_colab.ipynb`](notebooks/train_lora_colab.ipynb) in Google Colab (Runtime → Change runtime type → **T4 GPU**).
2. Run all cells. When prompted in Step 2, upload:
   - `data/train.jsonl`
   - `data/val.jsonl`
3. At the end, Colab downloads `lora_adapter.zip`. Extract its contents (`adapter_config.json`, `adapter_model.safetensors`, `adapter_meta.json`) into:
   ```text
   models/lora_adapter/
   ```
*(Tip: Even before uploading the adapter, Docker starts cleanly in **Base-only** mode so you can verify the stack immediately!)*

### Step 2 — Configure & Launch Everything with One Command
```powershell
Copy-Item .env.example .env

# With NVIDIA GPU (recommended — RTX 2050 4 GB VRAM, requires NVIDIA Container Toolkit):
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build

# Or CPU-only fallback:
docker compose up --build
```
- **Testing UI:** http://localhost:3000
- **API Docs (Swagger):** http://localhost:8000/docs
- **Health Check:** http://localhost:8000/health

### Key Environment Variables (`.env`)
| Variable | Default | Purpose |
|---|---|---|
| `MODEL_ID` | `Qwen/Qwen2.5-3B-Instruct` | HuggingFace base model ID |
| `ADAPTER_PATH` | `/models/lora_adapter` | Directory containing PEFT adapter weights |
| `DEVICE` | `auto` | `auto`, `cuda`, or `cpu` |
| `QUANTIZE_4BIT` | `true` | Enables 4-bit NF4 on CUDA |
| `MAX_CONTEXT_LENGTH` | `4096` | Default token budget |
| `ROPE_SCALING_TYPE` | `none` | Optional: `none`, `linear`, `dynamic`, `yarn` |
| `ROPE_FACTOR` | `1.0` | Scaling factor when RoPE scaling is enabled |
| `API_PORT` / `UI_PORT` | `8000` / `3000` | Exposed host ports |

---

## 4. Running Evaluation

After the model server is running (locally or inside Docker with port `8001` published):
```powershell
# Full comparison (base_2k, base_4k, lora_2k, lora_4k):
.\.venv\Scripts\python.exe evaluation\evaluate.py --model-server-url http://localhost:8001

# Base-only baseline (before adapter is mounted):
.\.venv\Scripts\python.exe evaluation\evaluate.py --model-server-url http://localhost:8001 --only-base
```
Outputs are saved to:
- `evaluation/report.md` (summary table, B/M/E needle recall table, **3+ concrete failure cases & improvements**)
- `evaluation/results/summary_metrics.json`, `summary_table.csv`, `raw_predictions.jsonl`
- `evaluation/results/quality_comparison.png`, `needle_heatmap.png`, `latency_vram.png`

---

## 5. Project Layout

```text
Rapportsoft/
├── data/
│   ├── schemas.py              # Pydantic ContractExtraction schema
│   ├── generate_dataset.py     # Seeded zero-leakage MSA/SLA generator
│   ├── train.jsonl / val.jsonl # Training & validation splits
│   ├── test_short.jsonl        # Held-out short contracts (0.8–1.3K tok)
│   ├── test_extended.jsonl     # Held-out extended contracts (2.3–3.5K tok)
│   ├── test_needle.jsonl       # Beginning/Middle/End needle recall suite
│   └── samples/                # One-click sample contracts for the UI
├── notebooks/
│   ├── build_notebook.py       # Notebook builder script
│   └── train_lora_colab.ipynb  # Ready-to-run Colab T4 QLoRA notebook (MSA + CUAD)
├── models/lora_adapter/        # Drop downloaded Colab adapter files here
├── services/
│   ├── model_server/           # FastAPI 4-bit serving layer + LoRA toggle + RoPE utils
│   ├── api/                    # LangChain LCEL orchestration + PyMuPDF upload + repair loop
│   └── ui/                     # React + Vite + Nginx side-by-side comparison UI
├── evaluation/evaluate.py      # Full benchmark & chart/report generator
├── docker-compose.yml          # Single-command multi-service deployment
├── docker-compose.gpu.yml      # NVIDIA GPU reservation override
└── .env.example                # Configurable runtime env vars
```

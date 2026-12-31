# RoPE Scaling & QLoRA Adaptation Report

A focused technical report covering **only** the model adaptation layer of **ClauseInk**: **Rotary Position Embedding (RoPE) scaling** (`default` vs `YaRN ×2.0`) and **4-bit QLoRA fine-tuning** on `Qwen2.5-3B-Instruct`.

> For the full application report (LangChain orchestration, dual React/Gradio UIs, Docker architecture, and deployment), see [`evaluation/Contract_AI_Assistant_Report.pdf`](Contract_AI_Assistant_Report.pdf) and [`README.md`](../README.md).

---

## 1. Links & Artifacts

| Resource | Link |
|---|---|
| **Live Demo (HF ZeroGPU Space)** | https://huggingface.co/spaces/harsh8001/clauseink |
| **Trained LoRA Adapter (HF Hub)** | https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora |
| **Contract MSA/SLA Dataset (HF Hub)** | https://huggingface.co/datasets/harsh8001/contract-sla-msa-dataset |
| **Pre-quantized Base Model (Serving)** | https://huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit |
| **Original Base Model (Training)** | https://huggingface.co/Qwen/Qwen2.5-3B-Instruct |
| **Public Legal QA Mix (CUAD)** | https://huggingface.co/datasets/theatticusproject/cuad-qa |
| **Gradio Theme (HF Space)** | https://huggingface.co/spaces/gradio/theme-gallery (`harsh8001/skymist`) |
| **Colab Training Notebook** | [`notebooks/train_lora_colab.ipynb`](../notebooks/train_lora_colab.ipynb) |
| **Runtime RoPE Switcher Source** | [`services/model_server/rope_utils.py`](../services/model_server/rope_utils.py) |
| **Adapter Metadata** | [`models/lora_adapter/adapter_meta.json`](../models/lora_adapter/adapter_meta.json) |
| **RoPE Paper (Su et al., 2021)** | https://arxiv.org/abs/2104.09864 |
| **YaRN Paper (Peng et al., 2023)** | https://arxiv.org/abs/2309.00071 |
| **LoRA Paper (Hu et al., 2021)** | https://arxiv.org/abs/2106.09685 |
| **QLoRA Paper (Dettmers et al., 2023)** | https://arxiv.org/abs/2305.14314 |

---

## 2. Adaptation Workflow

![RoPE and QLoRA Workflow](../docs/diagrams/rope_lora_workflow.png)

A single frozen 4-bit NF4 base model (`~2.05 GB` weights) serves **all four ablation modes** (`base`, `rope`, `lora`, `rope_lora`) in **zero reload time** inside 4 GB VRAM (NVIDIA RTX 2050):
- **LoRA toggle:** `self.model.disable_adapter()` disables/enables the unmerged FP16 adapter in 0 ms (`+177 MB` peak VRAM).
- **RoPE toggle:** `RoPESwitcher` swaps `Qwen2RotaryEmbedding` buffers (`inv_freq`, `original_inv_freq`, `attention_scaling`, `rope_type`, `max_seq_len_cached`) between native `default` and scaled `yarn ×2.0`, restoring bit-for-bit after every call.

---

## 3. Dataset Composition & Zero-Leakage Audit

| Split | Samples | Composition | Purpose |
|---|---:|---|---|
| `train.jsonl` | 240 | 140 structured extraction + 100 multi-clause QA | Synthetic MSA/SLA training |
| CUAD mix (`cuad-qa`) | 220 | Real public commercial contract QA spans (≤3,800 char window) | Generalization to unseen PDFs |
| `val.jsonl` | 40 | 24 extraction + 16 QA | Validation checkpoint loss |
| `test_short.jsonl` | 24 | 0.8–1.3K tokens | Held-out short evaluation |
| `test_extended.jsonl` | 24 | 2.3–3.5K tokens | Held-out extended evaluation |
| `test_needle.jsonl` | 24 | 1K / 2K / 3K / 3.8K tok × Beginning (10%) / Middle (50%) / End (90%) | Position recall check |

**Verified audit checks:** `0` vendor overlap, `0` customer overlap, `0` agreement-title overlap, and disjoint boilerplate clause pools between `train`/`val` and all `test_*` splits; `100%` Pydantic schema & grounding compliance.

---

## 4. QLoRA Fine-Tuning Recipe & Loss Progression

| Parameter | Value |
|---|---|
| Base model | `Qwen/Qwen2.5-3B-Instruct` |
| Quantization | 4-bit NF4 double-quant (`bitsandbytes`), `bfloat16` / `float16` compute |
| Rank & Alpha | `r = 16`, `lora_alpha = 32`, `lora_dropout = 0.05` |
| Target modules | `q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj` |
| Loss masking | Assistant-only cross-entropy (contract text masked with `-100`) |
| Optimizer steps | `46` (15 initial + 31 length-sorted, Colab Tesla T4) |
| Saved artifact | `adapter_model.safetensors` (`114.25 MB`, `peft 0.22.0`, unmerged) |

| Milestone | Cross-Entropy Loss |
|---|---:|
| Initial base (`val_loss`) | `1.0756` |
| Mid-run (`train_loss`, step 15) | `0.6840` |
| Checkpoint (`val_loss`) | **`0.2625`** (−75.6%) |
| Final recorded (`train_loss`, step 46) | **`0.1748`** |

![QLoRA Training Loss](../docs/diagrams/lora_training_loss.png)

---

## 5. RoPE Scaling Mechanics (`RoPESwitcher`)

`services/model_server/rope_utils.py` supports both **`transformers 4.x`** (`rope_scaling`, 2-arg `ROPE_INIT_FUNCTIONS`) and **`transformers 5.x`** (`rope_parameters`, 1-arg `ROPE_INIT_FUNCTIONS`, no `'default'` key).

| Setting | Native (`default`, No-RoPE) | Scaled (`yarn ×2.0`) |
|---|---:|---:|
| `rope_type` | `default` | `yarn` |
| `factor` | `1.0` | `2.0` |
| `attention_scaling` | `1.0000` | `1.0693` |
| `inv_freq_norm` | `1.688817` | `1.688813` |
| Effective `max_position_embeddings` | `32,768` | `65,536` |

![RoPE Frequency Comparison](../docs/diagrams/rope_frequency_comparison.png)

**Honest caveat:** Because `Qwen2.5-3B-Instruct` already ships with a **32,768 native context window**, `YaRN ×2.0` stretches the theoretical limit to `65,536` tokens (beyond a 4 GB GPU's KV cache). Our benchmark therefore tests honestly whether enabling YaRN at `1K–4K` helps, stays neutral, or shifts accuracy compared to untouched native embeddings.

---

## 6. Controlled 4-Mode Ablation (RTX 2050 4 GB VRAM)

| Mode | Short JSON % | Ext JSON % | Short Field Acc % | Ext Field Acc % | Short QA KW % | Ext QA KW % | Needle % | p50 (ms) | p95 (ms) | Tok/s | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 100.0% | 100.0% | 83.3% | 80.8% | **100.0%** | **100.0%** | 100.0% | 3,819 | 20,931 | **6.15** | **2,503** |
| `rope` | 100.0% | 100.0% | 83.3% | 83.3% | **100.0%** | **100.0%** | 100.0% | 4,023 | 23,036 | 5.51 | **2,503** |
| `lora` | 100.0% | 100.0% | **93.3%** | **96.7%** | 75.0% | 75.0% | 100.0% | 3,968 | 36,952 | 2.73 | 2,680 |
| `rope_lora` | 100.0% | 100.0% | **93.3%** | **96.7%** | 75.0% | 75.0% | 100.0% | 3,998 | 35,616 | 2.99 | 2,680 |

![Task Quality Comparison](../evaluation/results/quality_comparison.png)

![Latency and VRAM](../evaluation/results/latency_vram.png)

---

## 7. Key Takeaways & Smart Task Routing

1. **LoRA strongly boosts structured extraction:** Extended-context field accuracy rose **`80.8% → 96.7%` (+15.9 pts)** and short-context rose **`83.3% → 93.3%` (+10.0 pts)** at `100%` JSON validity for only **`+177 MB` VRAM**.
2. **RoPE (`yarn ×2.0`) nudged base extended extraction:** `80.8% → 83.3%` (+2.5 pts) at identical VRAM (`2,503 MB`), with `100%` needle recall at Beginning, Middle, and End.
3. **Observed tradeoff (early EOS on multi-part QA):** Short single-span CUAD examples biased LoRA toward terse 1-sentence answers, lowering multi-part QA keyword recall (`100% → 75%`).
4. **Observed latency tradeoff:** Unmerged runtime PEFT adds A/B matmuls across 7 projections × 36 layers (`6.15 → 2.73–2.99 tok/s`). Merging LoRA into **`Q5_K_M` GGUF** is the recommended single-model production upgrade.
5. **Implemented smart routing in ClauseInk UIs (React & Gradio):**
   - **Structured Extraction (`Extract`) → `rope_lora`** (`96.7%` extended field accuracy)
   - **Open-ended / Multi-part QA (`Ask`) → `rope`** (`100%` keyword recall & ~2× faster)

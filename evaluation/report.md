# Evaluation Report — Qwen2.5-3B-Instruct (Base vs RoPE vs LoRA vs RoPE+LoRA)

Model: `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 local inference on RTX 2050 4 GB VRAM; 32,768 native context).
All 4 modes (`base`, `rope`, `lora`, `rope_lora`) share one base model in VRAM with instant runtime `RoPESwitcher` + PEFT adapter toggling.
*(Engineering note: Qwen2.5-3B already supports 32K natively, so this report measures honestly whether enabling RoPE scaling at 1K–4K helps, stays flat, or slightly shifts recall/perplexity compared to native No-RoPE.)*
Held-out test sets use **disjoint vendor/customer entities, boilerplate clauses, and wording templates** from training.

## 1. Summary Benchmark Table

| Config | Short JSON Valid % | Ext JSON Valid % | Short Field Acc % | Ext Field Acc % | Short QA KW % | Ext QA KW % | Needle Recall % | p50 (ms) | p95 (ms) | Tok/s | Peak VRAM (MB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `base` | 100.0% | 100.0% | 83.3% | 80.8% | 100.0% | 100.0% | 100.0% | 3819 | 20931 | 6.2 | 2503 |
| `rope` | 100.0% | 100.0% | 83.3% | 83.3% | 100.0% | 100.0% | 100.0% | 4022 | 23036 | 5.5 | 2503 |
| `lora` | 100.0% | 100.0% | 93.3% | 96.7% | 75.0% | 75.0% | 100.0% | 3968 | 36952 | 2.7 | 2680 |
| `rope_lora` | 100.0% | 100.0% | 93.3% | 96.7% | 75.0% | 75.0% | 100.0% | 3998 | 35616 | 3.0 | 2680 |

![Task Quality Comparison](results/quality_comparison.png)

## 2. Position & Length Recall (Needle-in-a-Haystack)

| Config | Length | Beginning (10%) | Middle (50%) | End (90%) |
|---|---|---:|---:|---:|
| `base` | 1024 | 100% | 100% | 100% |
| `base` | 2048 | 100% | 100% | 100% |
| `base` | 3072 | 100% | 100% | 100% |
| `base` | 3840 | 100% | 100% | 100% |
| `rope` | 1024 | 100% | 100% | 100% |
| `rope` | 2048 | 100% | 100% | 100% |
| `rope` | 3072 | 100% | 100% | 100% |
| `rope` | 3840 | 100% | 100% | 100% |
| `lora` | 1024 | 100% | 100% | 100% |
| `lora` | 2048 | 100% | 100% | 100% |
| `lora` | 3072 | 100% | 100% | 100% |
| `lora` | 3840 | 100% | 100% | 100% |
| `rope_lora` | 1024 | 100% | 100% | 100% |
| `rope_lora` | 2048 | 100% | 100% | 100% |
| `rope_lora` | 3072 | 100% | 100% | 100% |
| `rope_lora` | 3840 | 100% | 100% | 100% |

![Needle Heatmap](results/needle_heatmap.png)

## 3. Inference Latency & Memory Usage

![Latency and VRAM](results/latency_vram.png)

## 4. Documented Failure Cases & Possible Improvements

### Failure Case 1: Base / RoPE Dropped `key_penalties` & `notable_risks` (`base` on `ext_ext_00`, 2,476 prompt tokens)
- **Observation:** Base returned valid JSON but emitted empty arrays `"key_penalties": []` and `"notable_risks": []`, plus verbose `liability_cap` prose (`field_acc = 0.7333`).
- **Model output snippet:** `"liability_cap": "18 months of aggregate fees paid prior to the first claim", "termination_notice_days": 30, "key_penalties": [], "notable_risks": []`
- **Root cause & improvement:** Without domain adaptation, the base model under-extracts middle/end list clauses on longer contracts (`rope` recovered `key_penalties` but still returned `"notable_risks": []`). **QLoRA fixed this completely**: both `lora` and `rope_lora` achieved **`field_acc = 1.0000` (100%)** on `ext_ext_00`.

### Failure Case 2: LoRA Premature Stopping on Multi-Part QA (`lora` & `rope_lora` on `short_qa_01` and `ext_qa_01`)
- **Observation:** QA keyword recall dropped from `100.0%` (`base`/`rope`) to `75.0%` (`lora`/`rope_lora`). Asked *"What are the initial contract term and payment terms?"*, LoRA answered only the first half and emitted EOS early (`kw_recall = 0.50`).
- **Model output snippet:** `"The committed initial term runs for 48 consecutive months from the Effective Date."` *(omitted Net 45 payment terms completely)*
- **Root cause & improvement:** Mixing in short single-span CUAD extractive QA examples biased LoRA toward terse 1-sentence answers and early EOS. Fix: rebalance training data toward multi-part QA, train longer on paired QA, or dynamically disable LoRA for open-ended QA while keeping it enabled for structured extraction.

### Failure Case 3: LoRA Hallucinated Currency/Phrase Blending on Unseen Clauses (`lora` & `rope_lora` on `short_ext_00`, `ext_ext_01`)
- **Observation:** On unseen test `liability_cap` wordings, LoRA normalized incorrectly into `"$240,000 fixed cap"` / `"$240,000 paid monthly credit"` and blended labels (`"15% Sev-1 credit for Sev-2 SLA breach"`). Similarly, `base` confused insurance limits (`"$2,000,000 per occurrence, $5,000,000 in aggregate"`) with the liability cap on `ext_ext_01`.
- **Root cause & improvement:** Small template pool for `liability_cap` caused over-normalization of unseen dollar clauses. Fix: train with broader numerical/currency diversity, preserve verbatim spans for monetary amounts, and add a deterministic post-extraction grounding check that verifies extracted numbers appear verbatim in the source document.

### Failure Case 4: Unmerged Runtime LoRA Latency Overhead (`lora` & `rope_lora`, RTX 2050 4 GB VRAM)
- **Observation:** Average generation speed dropped from `6.15 tok/s` (`base`, `p95 = 20.9s`) to `2.73 tok/s` (`lora`, `p95 = 37.0s`) and `2.99 tok/s` (`rope_lora`, `p95 = 35.6s`), with a single tail spike on `needle_020` (`38.5s`).
- **Root cause & improvement:** Unmerged PEFT adapters run extra A/B matmuls across all 7 linear layers x 36 blocks under eager `bitsandbytes` NF4 kernels on Windows (no `triton`). Fix: merge LoRA weights and export to **`Q5_K_M` GGUF (`llama.cpp` / Ollama)** for single-model production serving (~6-10x faster throughput while still fitting inside 4 GB VRAM).

## 5. Key Takeaways
- **QLoRA strongly improved structured extraction:** Extended-context field accuracy rose **`80.8% -> 96.7%` (+15.9 pts)** and short-context rose **`83.3% -> 93.3%` (+10.0 pts)** with **`100%` JSON schema compliance** and only **`+177 MB` VRAM**.
- **RoPE scaling impact on Qwen2.5-3B:** At 1K-4K tokens, `rope` (`yarn x2.0`) nudged base extended field accuracy **`80.8% -> 83.3%` (+2.5 pts)** at identical VRAM (`2,503 MB`) with `100%` Beginning/Middle/End needle recall.
- **Best production architecture:** Use **LoRA/RoPE+LoRA for structured JSON extraction**, route **multi-part QA** with broader training data (or Base mode), and use **`Q5_K_M` GGUF** when zero-reload 4-mode toggling is no longer needed.

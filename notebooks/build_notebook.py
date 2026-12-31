"""Generate notebooks/train_lora_colab.ipynb cleanly with valid JSON structure."""

from __future__ import annotations

import json
from pathlib import Path

OUT_PATH = Path(__file__).resolve().parent / "train_lora_colab.ipynb"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": text.splitlines(keepends=True),
    }


cells = [
    md(
        "# Qwen2.5-3B-Instruct QLoRA Fine-Tuning — Contract & SLA Assistant\n\n"
        "Train a lightweight **4-bit QLoRA adapter** (~40–60 MB) on **Google Colab (T4 16 GB GPU)** "
        "combining:\n"
        "1. Our clean, zero-leakage **MSA/SLA JSON extraction + multi-clause QA** dataset (`data/train.jsonl`, `data/val.jsonl`)\n"
        "2. Real commercial contract QA from public **CUAD** (`theatticusproject/cuad-qa`)\n\n"
        "**After training:** Download `lora_adapter.zip`, unzip it into `Rapportsoft/models/lora_adapter/`, "
        "and run the entire stack locally inside Docker with `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build`."
    ),
    md("## 1. Check GPU & Install Dependencies"),
    code(
        "!nvidia-smi\n"
        "!pip -q install -U transformers>=4.48.0 peft>=0.13.0 bitsandbytes>=0.43.0 accelerate>=0.34.0 datasets>=2.20.0 safetensors\n"
    ),
    md(
        "## 2. Upload `train.jsonl` and `val.jsonl` from Your Local Repo\n"
        "Upload both files from `Rapportsoft/data/`: `train.jsonl` and `val.jsonl`."
    ),
    code(
        "import os\n"
        "from pathlib import Path\n"
        "from google.colab import files\n\n"
        "DATA_DIR = Path('/content/data')\n"
        "DATA_DIR.mkdir(parents=True, exist_ok=True)\n\n"
        "if not (DATA_DIR / 'train.jsonl').exists() or not (DATA_DIR / 'val.jsonl').exists():\n"
        "    print('Please select train.jsonl and val.jsonl from your local Rapportsoft/data/ folder:')\n"
        "    uploaded = files.upload()\n"
        "    for name, content in uploaded.items():\n"
        "        (DATA_DIR / Path(name).name).write_bytes(content)\n"
        "        print(f'Saved {name} ({len(content):,} bytes)')\n"
        "else:\n"
        "    print('train.jsonl and val.jsonl already present.')"
    ),
    md(
        "## 3. Load Synthetic MSA/SLA Dataset + Real Public CUAD Contract QA\n"
        "We mix in **up to 250 concise, answered real-world clauses from CUAD** so the adapter generalizes "
        "to real PDFs uploaded in the Testing UI while preserving strict JSON formatting on extraction tasks.\n\n"
        "*(Handles both standard loading and Parquet fallback cleanly.)*"
    ),
    code(
        "import json\n"
        "import random\n"
        "from datasets import load_dataset\n\n"
        "def load_jsonl(path):\n"
        "    with open(path, 'r', encoding='utf-8') as f:\n"
        "        return [json.loads(line) for line in f]\n\n"
        "train_rows = load_jsonl('/content/data/train.jsonl')\n"
        "val_rows = load_jsonl('/content/data/val.jsonl')\n"
        "print(f'Synthetic MSA/SLA: train={len(train_rows)}, val={len(val_rows)}')\n\n"
        "cuad_rows = []\n"
        "USE_CUAD = True\n"
        "MAX_CUAD_SAMPLES = 220\n"
        "MAX_CUAD_CONTEXT_CHARS = 3800  # keep concise around answer span for T4 speed & focus\n\n"
        "if USE_CUAD:\n"
        "    try:\n"
        "        try:\n"
        "            ds_cuad = load_dataset('theatticusproject/cuad-qa', split='train')\n"
        "        except Exception as e1:\n"
        "            print(f'Primary CUAD load failed ({e1}); trying parquet branch...')\n"
        "            ds_cuad = load_dataset('theatticusproject/cuad-qa', revision='refs/convert/parquet', split='train')\n\n"
        "        rng = random.Random(42)\n"
        "        indices = list(range(len(ds_cuad)))\n"
        "        rng.shuffle(indices)\n"
        "        for i in indices:\n"
        "            ex = ds_cuad[i]\n"
        "            answers = ex.get('answers', {})\n"
        "            texts = answers.get('text', []) if isinstance(answers, dict) else []\n"
        "            starts = answers.get('answer_start', []) if isinstance(answers, dict) else []\n"
        "            if not texts or not starts:\n"
        "                continue\n"
        "            ans_text = texts[0].strip()\n"
        "            if len(ans_text) < 8 or len(ans_text) > 450:\n"
        "                continue\n"
        "            ctx = ex['context']\n"
        "            st = int(starts[0])\n"
        "            # Extract a natural window centered on the real clause so model learns real legal prose\n"
        "            if len(ctx) > MAX_CUAD_CONTEXT_CHARS:\n"
        "                half = MAX_CUAD_CONTEXT_CHARS // 2\n"
        "                lo = max(0, st - half)\n"
        "                hi = min(len(ctx), lo + MAX_CUAD_CONTEXT_CHARS)\n"
        "                ctx = ctx[lo:hi]\n"
        "            q = ex['question'].strip()\n"
        "            cuad_rows.append({\n"
        "                'id': f'cuad_{len(cuad_rows):03d}',\n"
        "                'task': 'cuad_qa',\n"
        "                'system': 'You are a precise legal contract QA assistant. Answer concisely using only facts from the contract.',\n"
        "                'user': f'Answer the question using ONLY facts stated in the contract below. Be concise and exact.\\n\\nCONTRACT:\\n{ctx}\\n\\nQUESTION: {q}',\n"
        "                'assistant': ans_text,\n"
        "            })\n"
        "            if len(cuad_rows) >= MAX_CUAD_SAMPLES:\n"
        "                break\n"
        "        print(f'Loaded {len(cuad_rows)} real CUAD contract QA examples!')\n"
        "    except Exception as exc:\n"
        "        print(f'WARNING: Could not load CUAD ({exc}). Continuing with synthetic MSA/SLA dataset only.')\n\n"
        "all_train = train_rows + cuad_rows\n"
        "random.Random(42).shuffle(all_train)\n"
        "print(f'Combined train set: {len(all_train)} examples | val set: {len(val_rows)} examples')"
    ),
    md("## 4. Load `Qwen/Qwen2.5-3B-Instruct` in 4-bit NF4 & Attach QLoRA Adapter"),
    code(
        "import torch\n"
        "from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig\n"
        "from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training\n\n"
        "MODEL_ID = 'Qwen/Qwen2.5-3B-Instruct'\n"
        "MAX_SEQ_LEN = 2048\n"
        "OUTPUT_DIR = '/content/lora_adapter'\n\n"
        "# Check whether GPU supports bf16 (A100/L4) or fp16 (T4)\n"
        "compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16\n"
        "print(f'Using compute_dtype={compute_dtype}')\n\n"
        "tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)\n"
        "if tokenizer.pad_token is None:\n"
        "    tokenizer.pad_token = tokenizer.eos_token\n\n"
        "bnb_config = BitsAndBytesConfig(\n"
        "    load_in_4bit=True,\n"
        "    bnb_4bit_quant_type='nf4',\n"
        "    bnb_4bit_use_double_quant=True,\n"
        "    bnb_4bit_compute_dtype=compute_dtype,\n"
        ")\n\n"
        "model = AutoModelForCausalLM.from_pretrained(\n"
        "    MODEL_ID,\n"
        "    quantization_config=bnb_config,\n"
        "    device_map='auto',\n"
        "    attn_implementation='sdpa',\n"
        ")\n"
        "model.config.use_cache = False\n"
        "model = prepare_model_for_kbit_training(model)\n\n"
        "lora_config = LoraConfig(\n"
        "    r=16,\n"
        "    lora_alpha=32,\n"
        "    lora_dropout=0.05,\n"
        "    target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj'],\n"
        "    bias='none',\n"
        "    task_type='CAUSAL_LM',\n"
        ")\n"
        "model = get_peft_model(model, lora_config)\n"
        "model.print_trainable_parameters()"
    ),
    md("## 5. Tokenize with Assistant-Only Loss Masking"),
    code(
        "from torch.utils.data import Dataset, DataLoader\n\n"
        "def format_pair(row):\n"
        "    prompt_msgs = [\n"
        "        {'role': 'system', 'content': row['system']},\n"
        "        {'role': 'user', 'content': row['user']},\n"
        "    ]\n"
        "    full_msgs = prompt_msgs + [{'role': 'assistant', 'content': row['assistant']}]\n"
        "    prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)\n"
        "    full_txt = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)\n"
        "    prompt_ids = tokenizer(prompt_txt, add_special_tokens=False)['input_ids']\n"
        "    full_ids = tokenizer(full_txt, add_special_tokens=False)['input_ids']\n"
        "    mask_len = min(len(prompt_ids), len(full_ids))\n"
        "    labels = [-100] * mask_len + full_ids[mask_len:]\n"
        "    return full_ids, labels\n\n"
        "class SFTDataset(Dataset):\n"
        "    def __init__(self, rows, max_len):\n"
        "        self.items = []\n"
        "        skipped = 0\n"
        "        for r in rows:\n"
        "            ids, labels = format_pair(r)\n"
        "            if len(ids) > max_len:\n"
        "                skipped += 1\n"
        "                continue\n"
        "            self.items.append({'input_ids': ids, 'labels': labels})\n"
        "        print(f'Prepared {len(self.items)} examples (skipped {skipped} > {max_len} tok)')\n"
        "    def __len__(self):\n"
        "        return len(self.items)\n"
        "    def __getitem__(self, idx):\n"
        "        return self.items[idx]\n\n"
        "def collate(batch):\n"
        "    max_l = max(len(x['input_ids']) for x in batch)\n"
        "    pad_id = tokenizer.pad_token_id\n"
        "    ids, mask, lbls = [], [], []\n"
        "    for x in batch:\n"
        "        p = max_l - len(x['input_ids'])\n"
        "        ids.append(x['input_ids'] + [pad_id] * p)\n"
        "        mask.append([1] * len(x['input_ids']) + [0] * p)\n"
        "        lbls.append(x['labels'] + [-100] * p)\n"
        "    return {\n"
        "        'input_ids': torch.tensor(ids, dtype=torch.long),\n"
        "        'attention_mask': torch.tensor(mask, dtype=torch.long),\n"
        "        'labels': torch.tensor(lbls, dtype=torch.long),\n"
        "    }\n\n"
        "train_ds = SFTDataset(all_train, MAX_SEQ_LEN)\n"
        "val_ds = SFTDataset(val_rows, MAX_SEQ_LEN)\n"
        "train_loader = DataLoader(train_ds, batch_size=2, shuffle=True, collate_fn=collate)\n"
        "val_loader = DataLoader(val_ds, batch_size=2, shuffle=False, collate_fn=collate)"
    ),
    md("## 6. Train QLoRA Adapter (3 Epochs, Cosine Schedule, Best Val Checkpoint)"),
    code(
        "import math, time\n"
        "from transformers import get_cosine_schedule_with_warmup\n\n"
        "EPOCHS = 3\n"
        "GRAD_ACCUM = 4  # effective batch size = 2 * 4 = 8\n"
        "LR = 2e-4\n\n"
        "optimizer = torch.optim.AdamW(\n"
        "    [p for p in model.parameters() if p.requires_grad],\n"
        "    lr=LR,\n"
        "    weight_decay=0.01,\n"
        ")\n"
        "total_steps = math.ceil(len(train_loader) / GRAD_ACCUM) * EPOCHS\n"
        "scheduler = get_cosine_schedule_with_warmup(optimizer, max(1, total_steps // 10), total_steps)\n\n"
        "@torch.no_grad()\n"
        "def eval_loss():\n"
        "    model.eval()\n"
        "    tot, n = 0.0, 0\n"
        "    for batch in val_loader:\n"
        "        batch = {k: v.to(model.device) for k, v in batch.items()}\n"
        "        tot += float(model(**batch).loss.item())\n"
        "        n += 1\n"
        "    model.train()\n"
        "    return tot / max(1, n)\n\n"
        "os.makedirs(OUTPUT_DIR, exist_ok=True)\n"
        "init_val = eval_loss()\n"
        "print(f'[Epoch 0] initial_val_loss={init_val:.4f}')\n\n"
        "best_val = float('inf')\n"
        "history = []\n"
        "global_step = 0\n"
        "t0 = time.perf_counter()\n\n"
        "for epoch in range(1, EPOCHS + 1):\n"
        "    model.train()\n"
        "    running = 0.0\n"
        "    optimizer.zero_grad(set_to_none=True)\n"
        "    for step, batch in enumerate(train_loader, start=1):\n"
        "        batch = {k: v.to(model.device) for k, v in batch.items()}\n"
        "        out = model(**batch)\n"
        "        (out.loss / GRAD_ACCUM).backward()\n"
        "        running += float(out.loss.item())\n"
        "        if step % GRAD_ACCUM == 0 or step == len(train_loader):\n"
        "            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)\n"
        "            optimizer.step()\n"
        "            scheduler.step()\n"
        "            optimizer.zero_grad(set_to_none=True)\n"
        "            global_step += 1\n"
        "            if global_step % 15 == 0 or global_step == total_steps:\n"
        "                print(f'  step {global_step}/{total_steps} | epoch {epoch} | train_loss={running/step:.4f} | lr={scheduler.get_last_lr()[0]:.2e} | elapsed={time.perf_counter()-t0:.0f}s')\n"
        "    val_loss = eval_loss()\n"
        "    history.append({'epoch': epoch, 'train_loss': running / len(train_loader), 'val_loss': val_loss})\n"
        "    print(f'[Epoch {epoch}/{EPOCHS}] train_loss={running/len(train_loader):.4f} | val_loss={val_loss:.4f}')\n"
        "    if val_loss < best_val:\n"
        "        best_val = val_loss\n"
        "        model.save_pretrained(OUTPUT_DIR)\n"
        "        print(f'  -> Saved best adapter to {OUTPUT_DIR}')\n\n"
        "trainable, total = model.get_nb_trainable_parameters()\n"
        "meta = {\n"
        "    'base_model': MODEL_ID,\n"
        "    'dataset': f'synthetic_msa_sla ({len(train_rows)}) + cuad_qa ({len(cuad_rows)})',\n"
        "    'lora_r': 16,\n"
        "    'lora_alpha': 32,\n"
        "    'trainable_params': trainable,\n"
        "    'total_params': total,\n"
        "    'trainable_percent': round(100 * trainable / total, 4),\n"
        "    'epochs': EPOCHS,\n"
        "    'initial_val_loss': round(init_val, 4),\n"
        "    'best_val_loss': round(best_val, 4),\n"
        "    'history': history,\n"
        "    'training_seconds': round(time.perf_counter() - t0, 1),\n"
        "}\n"
        "Path(OUTPUT_DIR, 'adapter_meta.json').write_text(json.dumps(meta, indent=2))\n"
        "print('Training complete!', json.dumps(meta, indent=2))"
    ),
    md("## 7. Quick Sanity Check — Base vs LoRA on Held-Out Validation Example"),
    code(
        "sample = next(r for r in val_rows if r['task'] == 'extract')\n"
        "msgs = [\n"
        "    {'role': 'system', 'content': sample['system']},\n"
        "    {'role': 'user', 'content': sample['user']},\n"
        "]\n"
        "prompt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)\n"
        "inputs = tokenizer(prompt, return_tensors='pt').to(model.device)\n\n"
        "model.config.use_cache = True\n"
        "model.eval()\n\n"
        "print('--- BASE OUTPUT ---')\n"
        "with torch.inference_mode(), model.disable_adapter():\n"
        "    out_b = model.generate(**inputs, max_new_tokens=320, do_sample=False)\n"
        "print(tokenizer.decode(out_b[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))\n\n"
        "print('\\n--- LORA OUTPUT ---')\n"
        "with torch.inference_mode():\n"
        "    out_l = model.generate(**inputs, max_new_tokens=320, do_sample=False)\n"
        "print(tokenizer.decode(out_l[0, inputs['input_ids'].shape[1]:], skip_special_tokens=True))\n\n"
        "print('\\n--- GOLD ---')\n"
        "print(sample['assistant'])"
    ),
    md(
        "## 8. Zip & Download `lora_adapter.zip`\n"
        "Extract its contents directly into **`Rapportsoft/models/lora_adapter/`** so Docker mounts it cleanly."
    ),
    code(
        "import shutil\n"
        "from google.colab import files\n\n"
        "zip_path = shutil.make_archive('/content/lora_adapter', 'zip', OUTPUT_DIR)\n"
        "print('Created:', zip_path)\n"
        "files.download(zip_path)"
    ),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
    },
    "cells": cells,
}

OUT_PATH.write_text(json.dumps(notebook, indent=2), encoding="utf-8")
print(f"Wrote {OUT_PATH} ({len(cells)} cells)")

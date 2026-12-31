"""Model Serving Layer for Qwen2.5-3B-Instruct (4-bit NF4 / FP16 / CPU) + PEFT LoRA Toggle.

Shares a SINGLE base model in VRAM (~2.2-2.6 GB in 4-bit NF4) and toggles:
  - base : Unmodified base model (LoRA adapter disabled)
  - lora : Base model + trained LoRA adapter (domain JSON extraction + grounded QA)

Also supports optional RoPE scaling via env vars (ROPE_SCALING_TYPE, ROPE_FACTOR)
for shorter-context base models, while defaulting cleanly to 'none' for Qwen2.5 (32K native).
"""

from __future__ import annotations

import logging
import os
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Literal

import torch
from fastapi import FastAPI, HTTPException
from peft import PeftModel
from pydantic import BaseModel, Field
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from rope_utils import build_rope_scaling_config

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("model-server")

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", "/models/lora_adapter")
DEVICE_PREF = os.getenv("DEVICE", "auto").strip().lower()
QUANTIZE_4BIT = os.getenv("QUANTIZE_4BIT", "true").strip().lower() in ("1", "true", "yes")
ROPE_SCALING_TYPE = os.getenv("ROPE_SCALING_TYPE", "none").strip().lower()
ROPE_FACTOR = float(os.getenv("ROPE_FACTOR", "1.0"))
NATIVE_MAX_CONTEXT = int(os.getenv("NATIVE_MAX_CONTEXT", "32768"))
MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "4096"))
DEFAULT_MODE = os.getenv("DEFAULT_MODE", "lora").strip().lower()

ModeName = Literal["base", "lora"]


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class TokenizeRequest(BaseModel):
    text: str
    mode: ModeName = "lora"
    context_limit: int | None = Field(default=None, ge=256, le=32768)


class GenerateRequest(BaseModel):
    mode: ModeName = "lora"
    messages: list[Message] = Field(..., min_length=1)
    max_new_tokens: int = Field(default=384, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    context_limit: int | None = Field(default=None, ge=256, le=32768)
    truncate_to_context: bool = True


class ModelRuntime:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.device = self._resolve_device()
        self.quantized = False
        self.adapter_loaded = False
        self.adapter_meta: dict[str, Any] | None = None
        self.rope_config: dict[str, Any] | None = None
        self.native_max_pos = NATIVE_MAX_CONTEXT
        self.tokenizer: AutoTokenizer | None = None
        self.model: Any = None
        self._load()

    def _resolve_device(self) -> torch.device:
        if DEVICE_PREF == "cpu":
            return torch.device("cpu")
        if DEVICE_PREF == "cuda":
            if not torch.cuda.is_available():
                logger.warning("DEVICE=cuda requested but CUDA unavailable; falling back to CPU.")
                return torch.device("cpu")
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def _load(self) -> None:
        logger.info("Loading tokenizer for %s ...", MODEL_ID)
        self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        config = AutoConfig.from_pretrained(MODEL_ID)
        self.native_max_pos = int(getattr(config, "max_position_embeddings", NATIVE_MAX_CONTEXT))

        # Apply optional RoPE scaling if configured via env vars
        self.rope_config = build_rope_scaling_config(
            ROPE_SCALING_TYPE, ROPE_FACTOR, self.native_max_pos
        )
        if self.rope_config is not None:
            logger.info("Applying RoPE scaling config: %s", self.rope_config)
            config.rope_scaling = self.rope_config

        use_4bit = False
        quant_cfg = None
        if self.device.type == "cuda" and QUANTIZE_4BIT:
            try:
                from transformers import BitsAndBytesConfig

                # RTX 2050 is Turing (sm_75): use float16 compute dtype (no native bfloat16 tensor cores)
                quant_cfg = BitsAndBytesConfig(
                    load_in_4bit=True,
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.float16,
                )
                use_4bit = True
            except Exception as exc:
                logger.warning("bitsandbytes 4-bit unavailable (%s); falling back to FP16.", exc)

        logger.info(
            "Loading %s (device=%s, 4bit=%s, max_context=%d) ...",
            MODEL_ID,
            self.device,
            use_4bit,
            MAX_CONTEXT_LENGTH,
        )
        load_kwargs: dict[str, Any] = {
            "config": config,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }
        if use_4bit:
            load_kwargs["quantization_config"] = quant_cfg
            load_kwargs["device_map"] = {"": 0}
            self.quantized = True
        elif self.device.type == "cuda":
            load_kwargs["dtype"] = torch.float16
            load_kwargs["device_map"] = {"": 0}
        else:
            load_kwargs["dtype"] = torch.float32

        base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **load_kwargs)
        if self.device.type == "cpu":
            base_model = base_model.to(self.device)
        base_model.eval()

        # Conditionally attach trained LoRA adapter if present on disk
        adapter_dir = Path(ADAPTER_PATH)
        if (adapter_dir / "adapter_config.json").exists():
            logger.info("Loading LoRA adapter from %s ...", adapter_dir)
            self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
            self.model.eval()
            self.adapter_loaded = True
            meta_file = adapter_dir / "adapter_meta.json"
            if meta_file.exists():
                import json

                self.adapter_meta = json.loads(meta_file.read_text(encoding="utf-8"))
        else:
            logger.warning(
                "No LoRA adapter found at %s (adapter_config.json missing). Serving base model only until adapter is mounted.",
                adapter_dir,
            )
            self.model = base_model

        logger.info("Model ready. adapter_loaded=%s, quantized_4bit=%s", self.adapter_loaded, self.quantized)

    def effective_context_limit(self, requested: int | None) -> int:
        if requested is not None:
            return min(int(requested), self.native_max_pos if self.rope_config is None else max(MAX_CONTEXT_LENGTH, int(requested)))
        return MAX_CONTEXT_LENGTH

    def count_tokens(self, text: str) -> int:
        assert self.tokenizer is not None
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def generate(self, req: GenerateRequest) -> dict[str, Any]:
        assert self.tokenizer is not None and self.model is not None

        if req.mode == "lora" and not self.adapter_loaded:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"LoRA adapter is not loaded yet (expected adapter_config.json in {ADAPTER_PATH}). "
                    "Train with notebooks/train_lora_colab.ipynb and place the adapter files there, or use mode='base'."
                ),
            )

        ctx_limit = self.effective_context_limit(req.context_limit)
        max_prompt_len = max(128, ctx_limit - req.max_new_tokens)

        msgs = [{"role": m.role, "content": m.content} for m in req.messages]
        prompt_text = self.tokenizer.apply_chat_template(
            msgs,
            tokenize=False,
            add_generation_prompt=True,
        )

        with self.lock:
            encoded = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            raw_prompt_tokens = int(input_ids.shape[1])
            truncated = False

            if raw_prompt_tokens > max_prompt_len:
                if not req.truncate_to_context:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Prompt has {raw_prompt_tokens} tokens, exceeding allowed limit {max_prompt_len}.",
                    )
                # Keep the trailing tokens (most recent instructions/question) plus leading system header
                head_keep = min(192, max_prompt_len // 5)
                tail_keep = max_prompt_len - head_keep
                input_ids = torch.cat([input_ids[:, :head_keep], input_ids[:, -tail_keep:]], dim=1)
                attention_mask = torch.cat([attention_mask[:, :head_keep], attention_mask[:, -tail_keep:]], dim=1)
                truncated = True

            prompt_tokens = int(input_ids.shape[1])
            input_ids = input_ids.to(self.device)
            attention_mask = attention_mask.to(self.device)

            if self.device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()

            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": req.max_new_tokens,
                "do_sample": req.temperature > 0.0,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if req.temperature > 0.0:
                gen_kwargs["temperature"] = req.temperature
                gen_kwargs["top_p"] = 0.9

            adapter_ctx = (
                self.model.disable_adapter()
                if (req.mode == "base" and self.adapter_loaded)
                else nullcontext()
            )

            t0 = time.perf_counter()
            with torch.inference_mode(), adapter_ctx:
                output_ids = self.model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    **gen_kwargs,
                )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            new_tokens = output_ids[0, prompt_tokens:]
            completion_tokens = int(new_tokens.shape[0])
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

            peak_vram_mb = (
                float(torch.cuda.max_memory_allocated() / 1e6) if self.device.type == "cuda" else 0.0
            )
            tps = round(completion_tokens / max(elapsed_ms / 1000.0, 1e-3), 2)

        return {
            "text": text,
            "mode": req.mode,
            "model_id": MODEL_ID,
            "quantized_4bit": self.quantized,
            "active_max_context": ctx_limit,
            "original_prompt_tokens": raw_prompt_tokens,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "truncated": truncated,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_per_sec": tps,
            "peak_vram_mb": round(peak_vram_mb, 1),
        }


app = FastAPI(title="Contract Assistant — Model Server", version="1.0.0")
runtime = ModelRuntime()


@app.get("/health")
def health():
    vram_alloc = (
        round(float(torch.cuda.memory_allocated() / 1e6), 1)
        if runtime.device.type == "cuda"
        else 0.0
    )
    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "device": str(runtime.device),
        "quantized_4bit": runtime.quantized,
        "native_max_context": runtime.native_max_pos,
        "max_context_length": MAX_CONTEXT_LENGTH,
        "rope_scaling": runtime.rope_config,
        "adapter_loaded": runtime.adapter_loaded,
        "adapter_path": ADAPTER_PATH,
        "vram_allocated_mb": vram_alloc,
    }


@app.get("/modes")
def modes():
    return {
        "model_id": MODEL_ID,
        "quantized_4bit": runtime.quantized,
        "native_max_context": runtime.native_max_pos,
        "default_max_context": MAX_CONTEXT_LENGTH,
        "default_mode": DEFAULT_MODE if (DEFAULT_MODE != "lora" or runtime.adapter_loaded) else "base",
        "rope_scaling": runtime.rope_config,
        "adapter_loaded": runtime.adapter_loaded,
        "adapter_meta": runtime.adapter_meta,
        "modes": [
            {
                "id": "base",
                "label": "Base (Unmodified)",
                "available": True,
                "description": f"Unmodified {MODEL_ID} ({'4-bit NF4' if runtime.quantized else 'FP16/CPU'})",
            },
            {
                "id": "lora",
                "label": "LoRA Adapted (MSA + CUAD)",
                "available": runtime.adapter_loaded,
                "description": "QLoRA fine-tuned adapter for strict JSON extraction & grounded contract QA",
            },
        ],
    }


@app.post("/tokenize")
def tokenize(req: TokenizeRequest):
    return {
        "token_count": runtime.count_tokens(req.text),
        "active_max_context": runtime.effective_context_limit(req.context_limit),
    }


@app.post("/generate")
def generate(req: GenerateRequest):
    return runtime.generate(req)

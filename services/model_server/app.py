"""Model Serving Layer for Qwen2.5-3B-Instruct (4-bit NF4 / FP16 / CPU).

Shares a SINGLE base model in VRAM (~2.2-2.6 GB in 4-bit NF4) and toggles ALL 4 modes
instantly with zero weight duplication:
  - base      : Unmodified base model, native RoPE (no scaling), LoRA disabled
  - rope      : Unmodified base model, scaled RoPE (yarn/dynamic/linear), LoRA disabled
  - lora      : Base model + LoRA adapter, native RoPE (no scaling)
  - rope_lora : Base model + LoRA adapter, scaled RoPE (yarn/dynamic/linear)
"""

from __future__ import annotations

import json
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

from rope_utils import RoPESwitcher

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("model-server")

_DEFAULT_ADAPTER = "/models/lora_adapter"
if not Path(_DEFAULT_ADAPTER).exists():
    _LOCAL_ADAPTER = Path(__file__).resolve().parent.parent.parent / "models" / "lora_adapter"
    if _LOCAL_ADAPTER.exists():
        _DEFAULT_ADAPTER = str(_LOCAL_ADAPTER)

MODEL_ID = os.getenv("MODEL_ID", "unsloth/Qwen2.5-3B-Instruct-bnb-4bit")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", _DEFAULT_ADAPTER)
ADAPTER_HUB_FALLBACK = os.getenv("ADAPTER_HUB_FALLBACK", "harsh8001/qwen2.5-3b-contract-lora").strip()
DEVICE_PREF = os.getenv("DEVICE", "auto").strip().lower()
QUANTIZE_4BIT = os.getenv("QUANTIZE_4BIT", "true").strip().lower() in ("1", "true", "yes")
ROPE_SCALING_TYPE = os.getenv("ROPE_SCALING_TYPE", "yarn").strip().lower()
ROPE_FACTOR = float(os.getenv("ROPE_FACTOR", "2.0"))
NATIVE_MAX_CONTEXT = int(os.getenv("NATIVE_MAX_CONTEXT", "32768"))
MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "4096"))
DEFAULT_MODE = os.getenv("DEFAULT_MODE", "rope_lora").strip().lower()

ModeName = Literal["base", "rope", "lora", "rope_lora"]


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class TokenizeRequest(BaseModel):
    text: str
    mode: ModeName = "rope_lora"
    context_limit: int | None = Field(default=None, ge=256, le=32768)


class GenerateRequest(BaseModel):
    mode: ModeName = "rope_lora"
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
        self.native_max_pos = NATIVE_MAX_CONTEXT
        self.tokenizer: AutoTokenizer | None = None
        self.model: Any = None
        self.rope_switcher: RoPESwitcher | None = None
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
        # Keep native untouched RoPE state without wiping transformers 5.x `rope_parameters` to None
        if hasattr(config, "rope_parameters"):
            if not isinstance(getattr(config, "rope_parameters", None), dict):
                theta = getattr(config, "rope_theta", 1000000.0)
                config.rope_parameters = {"rope_type": "default", "rope_theta": float(theta)}
        else:
            config.rope_scaling = None
        self.native_max_pos = int(getattr(config, "max_position_embeddings", NATIVE_MAX_CONTEXT))

        pre_quantized = bool(getattr(config, "quantization_config", None))
        use_4bit = False
        quant_cfg = None
        if self.device.type == "cuda" and pre_quantized:
            self.quantized = True
            logger.info("Detected pre-quantized 4-bit checkpoint (%s); skipping extra BitsAndBytesConfig.", MODEL_ID)
        elif self.device.type == "cuda" and QUANTIZE_4BIT:
            try:
                from transformers import BitsAndBytesConfig

                # RTX 2050 is Turing (sm_75): float16 compute dtype (no native bf16 tensor cores)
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
            "Loading %s (device=%s, 4bit=%s, rope_config=%s x%.2f) ...",
            MODEL_ID,
            self.device,
            use_4bit or pre_quantized,
            ROPE_SCALING_TYPE,
            ROPE_FACTOR,
        )
        load_kwargs: dict[str, Any] = {
            "config": config,
            "attn_implementation": "sdpa",
            "low_cpu_mem_usage": True,
        }
        if pre_quantized and self.device.type == "cuda":
            load_kwargs["device_map"] = {"": 0}
        elif use_4bit:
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

        # Load LoRA adapter from local folder if present, else auto-pull from Hugging Face Hub
        adapter_dir = Path(ADAPTER_PATH)
        def _is_hub_id(val: str) -> bool:
            if not val or val.startswith("/") or "\\" in val or (len(val) > 1 and val[1] == ":"):
                return False
            return len([x for x in val.split("/") if x]) == 2

        adapter_source: str | None = None
        if (adapter_dir / "adapter_config.json").exists():
            adapter_source = str(adapter_dir)
        elif _is_hub_id(ADAPTER_PATH):
            adapter_source = ADAPTER_PATH
        elif _is_hub_id(ADAPTER_HUB_FALLBACK):
            logger.info("Local adapter missing at %s; auto-loading from HF Hub: %s", adapter_dir, ADAPTER_HUB_FALLBACK)
            adapter_source = ADAPTER_HUB_FALLBACK

        if adapter_source is not None:
            try:
                if _is_hub_id(adapter_source):
                    from huggingface_hub import snapshot_download

                    logger.info("Downloading LoRA adapter from HF Hub: %s ...", adapter_source)
                    adapter_source = snapshot_download(repo_id=adapter_source)
                logger.info("Loading LoRA adapter from %s ...", adapter_source)
                self.model = PeftModel.from_pretrained(base_model, adapter_source)
                self.model.eval()
                self.adapter_loaded = True
                meta_file = Path(adapter_source) / "adapter_meta.json"
                if meta_file.exists():
                    self.adapter_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to load LoRA adapter from '%s' (%s). Serving base & rope modes only.", adapter_source, exc)
                self.model = base_model
        else:
            logger.warning(
                "No LoRA adapter found at %s and no HF Hub fallback set. Serving base & rope modes only.",
                adapter_dir,
            )
            self.model = base_model

        # Initialize runtime RoPE vs No-RoPE switcher
        self.rope_switcher = RoPESwitcher(
            model=self.model,
            base_config=config,
            rope_scaling_type=ROPE_SCALING_TYPE,
            rope_factor=ROPE_FACTOR,
            native_max_context=self.native_max_pos,
        )
        logger.info(
            "Model ready. adapter_loaded=%s, quantized_4bit=%s, rope_scaled=%s",
            self.adapter_loaded,
            self.quantized,
            self.rope_switcher.scaled_info,
        )

    def effective_context_limit(self, requested: int | None) -> int:
        if requested is not None:
            return max(256, min(int(requested), self.native_max_pos))
        return MAX_CONTEXT_LENGTH

    def count_tokens(self, text: str) -> int:
        assert self.tokenizer is not None
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def generate(self, req: GenerateRequest) -> dict[str, Any]:
        assert self.tokenizer is not None and self.model is not None and self.rope_switcher is not None

        use_lora = req.mode in ("lora", "rope_lora")
        use_rope = req.mode in ("rope", "rope_lora")

        if use_lora and not self.adapter_loaded:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"LoRA adapter is not loaded yet (expected adapter_config.json in {ADAPTER_PATH}). "
                    "Train with notebooks/train_lora_colab.ipynb and extract into models/lora_adapter/, "
                    "or select mode='base' / mode='rope'."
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
                if (not use_lora and self.adapter_loaded)
                else nullcontext()
            )

            with self.rope_switcher.use(use_rope) as rope_state:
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
            "rope_enabled": rope_state["rope_enabled"],
            "rope_type": rope_state["rope_type"],
            "rope_factor": rope_state["rope_factor"],
            "attention_scaling": rope_state["attention_scaling"],
            "inv_freq_norm": rope_state["inv_freq_norm"],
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
        "rope_scaling": runtime.rope_switcher.scaled_info if runtime.rope_switcher else None,
        "adapter_loaded": runtime.adapter_loaded,
        "adapter_path": ADAPTER_PATH,
        "vram_allocated_mb": vram_alloc,
    }


@app.get("/modes")
def modes():
    rope_info = runtime.rope_switcher.scaled_info if runtime.rope_switcher else {}
    r_label = f"{rope_info.get('rope_type', 'none')} ×{rope_info.get('factor', 1.0)}"
    return {
        "model_id": MODEL_ID,
        "quantized_4bit": runtime.quantized,
        "native_max_context": runtime.native_max_pos,
        "default_max_context": MAX_CONTEXT_LENGTH,
        "default_mode": DEFAULT_MODE if (DEFAULT_MODE in ("base", "rope") or runtime.adapter_loaded) else "rope",
        "rope_scaling": rope_info,
        "adapter_loaded": runtime.adapter_loaded,
        "adapter_meta": runtime.adapter_meta,
        "modes": [
            {"id": "base", "label": "Base (No-RoPE)", "available": True, "description": "Unmodified base model with native RoPE"},
            {"id": "rope", "label": f"Base + RoPE ({r_label})", "available": bool(rope_info.get("enabled")), "description": "Base model with scaled RoPE frequencies"},
            {"id": "lora", "label": "LoRA (No-RoPE)", "available": runtime.adapter_loaded, "description": "LoRA-adapted model with native RoPE"},
            {"id": "rope_lora", "label": f"LoRA + RoPE ({r_label})", "available": runtime.adapter_loaded and bool(rope_info.get("enabled")), "description": "LoRA-adapted model with scaled RoPE"},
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

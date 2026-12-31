"""ClauseInk — Free Hugging Face Gradio Space (+ optional FastAPI mount).

Works directly with HF Spaces `sdk: gradio` (free tier) using the `harsh8001/skymist` theme:
  - Product Tab       : Split-screen Document/PDF Left + Chat / Key Terms / JSON Right
                        with smart routing (extract -> rope_lora, qa -> rope)
  - Evaluator Lab Tab : 4-mode side-by-side comparison (base / rope / lora / rope_lora)
  - Adapter Loading   : Supports BOTH local `models/lora_adapter` AND HF Hub repo IDs
                        (e.g. `harsh8001/qwen2.5-3b-contract-lora`)
"""

from __future__ import annotations

import base64
import html
import json
import logging
import os
import sys
import threading
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import gradio as gr
import pymupdf
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from langchain_core.runnables import RunnableLambda
from peft import PeftModel
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
if not (ROOT / "services" / "api" / "chains.py").exists():
    ROOT = Path(__file__).resolve().parent

API_DIR = ROOT / "services" / "api"
MS_DIR = ROOT / "services" / "model_server"
SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", str(ROOT / "data" / "samples")))

sys.path.insert(0, str(API_DIR))
sys.path.insert(0, str(MS_DIR))

from chains import (  # noqa: E402
    EXTRACT_PROMPT,
    QA_PROMPT,
    REPAIR_PROMPT,
    parse_contract_json,
    select_relevant_chunks,
)
from rope_utils import RoPESwitcher  # noqa: E402
from schemas import (  # noqa: E402
    AnalyzeRequest,
    AnalyzeResponse,
    CompareRequest,
    CompareResponse,
    get_extraction_schema_prompt,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("clauseink-gradio")

# Optional Hugging Face ZeroGPU support (safe no-op fallback when running locally)
try:
    import spaces
    gpu_decorator = spaces.GPU
except ImportError:
    def gpu_decorator(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        def _wrap(fn):
            return fn
        return _wrap

# Auto-pick full bfloat16 Qwen2.5-3B on ZeroGPU (fast & clean), 4-bit on local 4 GB GPU, or 1.5B on CPU
_IS_ZEROGPU = bool(os.getenv("SPACES_ZERO_GPU", ""))
_HAS_CUDA = torch.cuda.is_available()
if _IS_ZEROGPU:
    _DEFAULT_MODEL = "Qwen/Qwen2.5-3B-Instruct"
elif _HAS_CUDA:
    _DEFAULT_MODEL = "unsloth/Qwen2.5-3B-Instruct-bnb-4bit"
else:
    _DEFAULT_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
_LOCAL_ADAPTER = ROOT / "models" / "lora_adapter"
_DEFAULT_ADAPTER = (
    str(_LOCAL_ADAPTER)
    if (_LOCAL_ADAPTER / "adapter_config.json").exists()
    else "harsh8001/qwen2.5-3b-contract-lora"
)

MODEL_ID = os.getenv("MODEL_ID", _DEFAULT_MODEL)
ADAPTER_PATH = os.getenv("ADAPTER_PATH", _DEFAULT_ADAPTER)
DEVICE_PREF = os.getenv("DEVICE", "auto").strip().lower()
QUANTIZE_4BIT = os.getenv("QUANTIZE_4BIT", "true").strip().lower() in ("1", "true", "yes")
ROPE_SCALING_TYPE = os.getenv("ROPE_SCALING_TYPE", "yarn").strip().lower()
ROPE_FACTOR = float(os.getenv("ROPE_FACTOR", "2.0"))
NATIVE_MAX_CONTEXT = int(os.getenv("NATIVE_MAX_CONTEXT", "32768"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))

STARTER_QUESTIONS = [
    "Who is the vendor and what is the effective date of this agreement?",
    "What monthly SLA uptime is guaranteed, and within how many hours must a data breach be reported?",
    "What is the governing law, termination notice period, and limitation of liability cap?",
]


def _is_hf_repo_id(path_str: str) -> bool:
    p = Path(path_str)
    if p.exists():
        return False
    # Reject Windows/POSIX absolute paths; accept "owner/repo"
    if path_str.startswith("/") or "\\" in path_str or (len(path_str) > 1 and path_str[1] == ":"):
        return False
    parts = [x for x in path_str.split("/") if x]
    return len(parts) == 2


def load_samples() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    mapping = [
        ("Sample 1K", "sample_short_1k.txt"),
        ("Sample 3K", "sample_extended_3k.txt"),
        ("Sample 5K", "sample_overflow_5k.txt"),
    ]
    for label, fname in mapping:
        p = SAMPLES_DIR / fname
        if p.exists():
            txt = p.read_text(encoding="utf-8")
            out[label] = {"filename": fname, "text": txt, "approx_tokens": max(1, int(len(txt) / 3.8))}
    return out


SAMPLES = load_samples()


class InProcessRuntime:
    """Lazy-loading single-process runtime with zero-duplication 4-mode toggling."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.loaded = False
        self.device = self._resolve_device()
        self.quantized = False
        self.adapter_loaded = False
        self.native_max_pos = NATIVE_MAX_CONTEXT
        self.tokenizer: AutoTokenizer | None = None
        self.model: Any = None
        self.rope_switcher: RoPESwitcher | None = None

    def _resolve_device(self) -> torch.device:
        if DEVICE_PREF == "cpu":
            return torch.device("cpu")
        if DEVICE_PREF == "cuda" and torch.cuda.is_available():
            return torch.device("cuda")
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def ensure_loaded(self) -> None:
        if self.loaded:
            return
        with self.lock:
            if self.loaded:
                return
            # Re-resolve device INSIDE @spaces.GPU (ZeroGPU attaches CUDA only during call)
            self.device = self._resolve_device()
            logger.info("Loading tokenizer & model %s on %s ...", MODEL_ID, self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            config = AutoConfig.from_pretrained(MODEL_ID)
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
            elif self.device.type == "cuda" and QUANTIZE_4BIT and not _IS_ZEROGPU:
                try:
                    from transformers import BitsAndBytesConfig

                    quant_cfg = BitsAndBytesConfig(
                        load_in_4bit=True,
                        bnb_4bit_quant_type="nf4",
                        bnb_4bit_use_double_quant=True,
                        bnb_4bit_compute_dtype=torch.float16,
                    )
                    use_4bit = True
                except Exception as exc:
                    logger.warning("4-bit unavailable (%s); falling back to FP16.", exc)

            kwargs: dict[str, Any] = {
                "config": config,
                "attn_implementation": "sdpa",
                "low_cpu_mem_usage": True,
            }
            if pre_quantized and self.device.type == "cuda":
                kwargs["device_map"] = {"": 0}
            elif use_4bit:
                kwargs["quantization_config"] = quant_cfg
                kwargs["device_map"] = {"": 0}
                self.quantized = True
            elif self.device.type == "cuda":
                kwargs["dtype"] = torch.bfloat16 if _IS_ZEROGPU else torch.float16
                kwargs["device_map"] = {"": 0}
            else:
                kwargs["dtype"] = torch.bfloat16

            base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
            if self.device.type == "cpu":
                base_model = base_model.to(self.device)
            base_model.eval()

            # Load LoRA from local directory OR Hugging Face Hub repo ID (only when base matches 3B!)
            adapter_is_local = (Path(ADAPTER_PATH) / "adapter_config.json").exists()
            adapter_is_hub = _is_hf_repo_id(ADAPTER_PATH)
            compatible_base = "3B" in MODEL_ID or "3b" in MODEL_ID

            if (adapter_is_local or adapter_is_hub) and compatible_base:
                try:
                    resolved_adapter = ADAPTER_PATH
                    if adapter_is_hub and not adapter_is_local:
                        from huggingface_hub import snapshot_download

                        logger.info("Downloading LoRA adapter from HF Hub: %s ...", ADAPTER_PATH)
                        resolved_adapter = snapshot_download(repo_id=ADAPTER_PATH)
                    logger.info("Loading LoRA adapter from %s ...", resolved_adapter)
                    self.model = PeftModel.from_pretrained(base_model, resolved_adapter)
                    self.model.eval()
                    self.adapter_loaded = True
                except Exception as exc:
                    logger.warning("Could not load LoRA adapter '%s' (%s). Serving base & rope modes.", ADAPTER_PATH, exc)
                    self.model = base_model
            else:
                if not compatible_base:
                    logger.info("Skipping 3B LoRA adapter because MODEL_ID=%s (CPU demo mode).", MODEL_ID)
                self.model = base_model

            self.rope_switcher = RoPESwitcher(
                model=self.model,
                base_config=config,
                rope_scaling_type=ROPE_SCALING_TYPE,
                rope_factor=ROPE_FACTOR,
                native_max_context=self.native_max_pos,
            )
            self.loaded = True
            logger.info("Ready! adapter_loaded=%s, quantized=%s", self.adapter_loaded, self.quantized)

    def count_tokens(self, text: str) -> int:
        self.ensure_loaded()
        assert self.tokenizer is not None
        return len(self.tokenizer(text, add_special_tokens=False)["input_ids"])

    def generate(
        self,
        mode: str,
        messages: list[dict[str, str]],
        max_new_tokens: int,
        temperature: float,
        context_limit: int,
    ) -> dict[str, Any]:
        self.ensure_loaded()
        assert self.tokenizer is not None and self.model is not None and self.rope_switcher is not None

        use_lora = mode in ("lora", "rope_lora")
        use_rope = mode in ("rope", "rope_lora")
        if use_lora and not self.adapter_loaded:
            use_lora = False

        ctx_limit = max(256, min(int(context_limit), self.native_max_pos))
        max_prompt_len = max(128, ctx_limit - max_new_tokens)
        prompt_text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

        with self.lock:
            enc = self.tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            input_ids = enc["input_ids"]
            attention_mask = enc["attention_mask"]
            truncated = False
            if input_ids.shape[1] > max_prompt_len:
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
                "max_new_tokens": max_new_tokens,
                "do_sample": temperature > 0.0,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
                "use_cache": True,
            }
            if temperature > 0.0:
                gen_kwargs["temperature"] = temperature
                gen_kwargs["top_p"] = 0.9

            adapter_ctx = (
                self.model.disable_adapter()
                if (not use_lora and self.adapter_loaded)
                else nullcontext()
            )
            with self.rope_switcher.use(use_rope) as rope_state:
                t0 = time.perf_counter()
                with torch.inference_mode(), adapter_ctx:
                    out_ids = self.model.generate(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        **gen_kwargs,
                    )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0

            new_tokens = out_ids[0, prompt_tokens:]
            completion_tokens = int(new_tokens.shape[0])
            text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            peak_vram_mb = float(torch.cuda.max_memory_allocated() / 1e6) if self.device.type == "cuda" else 0.0

        return {
            "text": text,
            "rope_enabled": rope_state["rope_enabled"],
            "rope_type": rope_state["rope_type"],
            "rope_factor": rope_state["rope_factor"],
            "attention_scaling": rope_state["attention_scaling"],
            "active_max_context": ctx_limit,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "truncated": truncated,
            "latency_ms": round(elapsed_ms, 1),
            "tokens_per_sec": round(completion_tokens / max(elapsed_ms / 1000.0, 1e-3), 2),
            "peak_vram_mb": round(peak_vram_mb, 1),
        }


runtime = InProcessRuntime()


def _to_msgs(lc_msgs) -> list[dict[str, str]]:
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map.get(m.type, "user"), "content": str(m.content)} for m in lc_msgs]


def run_analysis(req: AnalyzeRequest) -> AnalyzeResponse:
    def _prep(r: AnalyzeRequest) -> dict[str, Any]:
        orig_doc_tokens = runtime.count_tokens(r.document)
        if r.task == "extract":
            lc_msgs = EXTRACT_PROMPT.format_messages(schema=get_extraction_schema_prompt(), document=r.document)
        else:
            lc_msgs = QA_PROMPT.format_messages(
                history_block="",
                document=r.document,
                question=r.question or STARTER_QUESTIONS[0],
            )
        full_msgs = _to_msgs(lc_msgs)
        est_prompt = runtime.count_tokens("\n".join(m["content"] for m in full_msgs)) + 32
        budget = max(512, r.context_limit - r.max_new_tokens - 64)
        warnings: list[str] = []
        chunks_total, chunks_selected = 1, 1
        doc_use = r.document
        if est_prompt <= budget:
            strategy = "direct"
        elif r.allow_overflow_fallback:
            strategy = "chunked_retrieval"
            doc_use, chunks_total, chunks_selected = select_relevant_chunks(
                r.document, r.question, r.task, max(1200, int((budget - 280) * 3.5))
            )
            warnings.append(
                f"Document ({est_prompt} tok) exceeded budget ({r.context_limit}). Selected {chunks_selected}/{chunks_total} chunks."
            )
            if r.task == "extract":
                full_msgs = _to_msgs(EXTRACT_PROMPT.format_messages(schema=get_extraction_schema_prompt(), document=doc_use))
            else:
                full_msgs = _to_msgs(QA_PROMPT.format_messages(history_block="", document=doc_use, question=r.question or STARTER_QUESTIONS[0]))
        else:
            strategy = "truncated_direct"
            warnings.append(f"Overflow fallback disabled: {est_prompt} tok exceeds budget ({r.context_limit}).")
        return {
            "messages": full_msgs,
            "orig_doc_tokens": orig_doc_tokens,
            "strategy": strategy,
            "chunks_total": chunks_total,
            "chunks_selected": chunks_selected,
            "warnings": warnings,
        }

    ctx = RunnableLambda(_prep).invoke(req)
    gen = runtime.generate(req.mode, ctx["messages"], req.max_new_tokens, req.temperature, req.context_limit)
    raw = gen["text"]
    total_ms = gen["latency_ms"]
    comp_tok = gen["completion_tokens"]
    peak_vram = gen["peak_vram_mb"]
    warnings = list(ctx["warnings"])
    if gen["truncated"]:
        warnings.append(f"Input truncated to {gen['active_max_context']} tokens.")

    parsed, valid, errs, repaired = None, None, [], False
    if req.task == "extract":
        parsed, valid, errs = parse_contract_json(raw)
        if not valid and req.enable_repair_retry:
            repaired = True
            rep_msgs = _to_msgs(
                REPAIR_PROMPT.format_messages(
                    schema=get_extraction_schema_prompt(),
                    errors="\n".join(f"- {e}" for e in errs[:6]),
                    bad_output=raw[:1600],
                )
            )
            rep_gen = runtime.generate(req.mode, rep_msgs, req.max_new_tokens, 0.0, req.context_limit)
            total_ms += rep_gen["latency_ms"]
            comp_tok += rep_gen["completion_tokens"]
            peak_vram = max(peak_vram, rep_gen["peak_vram_mb"])
            rp, rv, re_errs = parse_contract_json(rep_gen["text"])
            if rv or (rp is not None and parsed is None):
                raw, parsed, valid, errs = rep_gen["text"], rp, rv, re_errs
                if rv:
                    warnings.append("Schema validation succeeded after 1 automatic repair retry.")

    return AnalyzeResponse(
        mode=req.mode,
        task=req.task,
        raw_output=raw,
        parsed_output=parsed,
        schema_valid=valid,
        validation_errors=errs,
        repair_attempted=repaired,
        rope_enabled=gen["rope_enabled"],
        rope_type=gen["rope_type"],
        rope_factor=gen["rope_factor"],
        attention_scaling=gen["attention_scaling"],
        context_strategy=ctx["strategy"],
        active_max_context=gen["active_max_context"],
        original_doc_tokens=ctx["orig_doc_tokens"],
        prompt_tokens=gen["prompt_tokens"],
        completion_tokens=comp_tok,
        total_tokens=gen["prompt_tokens"] + comp_tok,
        truncated=gen["truncated"],
        chunks_total=ctx["chunks_total"],
        chunks_selected=ctx["chunks_selected"],
        latency_ms=round(total_ms, 1),
        tokens_per_sec=round(comp_tok / max(total_ms / 1000.0, 1e-3), 2),
        peak_vram_mb=round(peak_vram, 1),
        warnings=warnings,
    )


def _extract_file_text(file_obj) -> tuple[str, str, str]:
    if file_obj is None:
        return "", "", ""
    path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    raw = path.read_bytes()
    if len(raw) > MAX_UPLOAD_BYTES:
        return "", f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.", ""
    ext = path.suffix.lower()
    pdf_html = ""
    if ext == ".pdf":
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            txt = "\n\n".join(page.get_text("text") for page in pdf).strip()
        if len(raw) <= 3 * 1024 * 1024:
            b64 = base64.b64encode(raw).decode("ascii")
            pdf_html = (
                f'<iframe class="ci-pdf-frame" '
                f'src="data:application/pdf;base64,{b64}" '
                f'title="{html.escape(path.name)}"></iframe>'
            )
    elif ext in (".txt", ".md"):
        txt = raw.decode("utf-8", errors="replace").strip()
    else:
        return "", f"Unsupported extension '{ext}'. Upload .pdf, .txt, or .md.", ""
    return txt, f"Loaded **{path.name}** · ~{max(1, int(len(txt) / 3.8)):,} tokens", pdf_html


def _format_card(res: AnalyzeResponse) -> tuple[str, str, str]:
    rope_badge = f"RoPE **{res.rope_type} ×{res.rope_factor}** (scale `{res.attention_scaling}`)" if res.rope_enabled else "**No-RoPE**"
    schema_badge = ""
    if res.task == "extract":
        schema_badge = " · **Valid**" if res.schema_valid else " · **Invalid**"
    strat = f"RAG {res.chunks_selected}/{res.chunks_total}" if res.context_strategy == "chunked_retrieval" else res.context_strategy
    meta_md = (
        f"### `{res.mode.upper()}` · {rope_badge}{schema_badge}\n"
        f"| Latency | Speed | Prompt Tok | Output Tok | Strategy | Peak VRAM |\n"
        f"|---:|---:|---:|---:|---|---:|\n"
        f"| {res.latency_ms/1000:.2f}s | {res.tokens_per_sec:.1f} tok/s | "
        f"{res.prompt_tokens:,}{' (trunc)' if res.truncated else ''} | {res.completion_tokens:,} | {strat} | {res.peak_vram_mb:.0f} MB |"
    )
    if res.warnings:
        meta_md += "\n\n" + " · ".join(res.warnings)
    if res.validation_errors:
        meta_md += "\n\n**Errors:** " + "; ".join(res.validation_errors[:4])
    parsed_str = json.dumps(res.parsed_output, indent=2) if res.parsed_output is not None else "null"
    return meta_md, parsed_str, res.raw_output


def _render_terms_html(p: dict[str, Any]) -> str:
    rows = [
        ("Agreement Title", p.get("agreement_title")),
        ("Vendor", p.get("vendor_name")),
        ("Customer", p.get("customer_name")),
        ("Effective Date", p.get("effective_date")),
        ("Initial Term", f"{p.get('initial_term_months')} months" if p.get("initial_term_months") is not None else None),
        ("Payment Terms", f"Net {p.get('payment_terms_days')} days" if p.get("payment_terms_days") is not None else None),
        ("SLA Uptime", f"{p.get('sla_uptime_percent')}%" if p.get("sla_uptime_percent") is not None else None),
        ("Breach Notice", f"{p.get('data_breach_notice_hours')} hours" if p.get("data_breach_notice_hours") is not None else None),
        ("Auto-Renewal", "Yes" if p.get("auto_renewal") is True else ("No" if p.get("auto_renewal") is False else None)),
        ("Governing Law", p.get("governing_law")),
        ("Liability Cap", p.get("liability_cap")),
        ("Termination Notice", f"{p.get('termination_notice_days')} days" if p.get("termination_notice_days") is not None else None),
    ]
    kv_html = "".join(
        f'<div class="ci-term-row"><span class="ci-term-k">{html.escape(k)}</span>'
        f'<span class="ci-term-v">{html.escape(str(v))}</span></div>'
        for k, v in rows if v is not None
    )
    penalties = p.get("key_penalties") or []
    pen_html = (
        '<div class="ci-callout"><strong>Penalties &amp; Service Credits</strong><ul>'
        + "".join(f"<li>{html.escape(str(x))}</li>" for x in penalties)
        + "</ul></div>"
        if penalties else ""
    )
    risks = p.get("notable_risks") or []
    risk_html = (
        '<div class="ci-callout ci-risk"><strong>Notable Risks</strong><ul>'
        + "".join(f"<li>{html.escape(str(x))}</li>" for x in risks)
        + "</ul></div>"
        if risks else ""
    )
    return f'<div class="ci-terms-sheet"><div class="ci-term-grid">{kv_html}</div>{pen_html}{risk_html}</div>'


@gpu_decorator(duration=120)
def ui_product_extract(doc_text: str):
    if not doc_text or len(doc_text.strip()) < 20:
        return '<div class="ci-empty">Upload a PDF/TXT contract or paste text on the left first.</div>', "{}"
    res = run_analysis(
        AnalyzeRequest(
            document=doc_text,
            task="extract",
            mode="rope_lora",
            context_limit=4096,
            max_new_tokens=384,
            allow_overflow_fallback=True,
            enable_repair_retry=True,
        )
    )
    p = res.parsed_output or {}
    if not p:
        return f'<div class="ci-empty">{html.escape(res.raw_output[:400])}</div>', res.raw_output
    return _render_terms_html(p), json.dumps(p, indent=2)


@gpu_decorator(duration=90)
def ui_product_chat(message: str, history: list[dict[str, str]], doc_text: str):
    if not doc_text or len(doc_text.strip()) < 20:
        return "", history + [
            {"role": "user", "content": message},
            {"role": "assistant", "content": "Upload a PDF/TXT contract or paste text on the left first."},
        ]
    if not message or not message.strip():
        return "", history
    res = run_analysis(
        AnalyzeRequest(
            document=doc_text,
            task="qa",
            mode="rope",  # Smart routing: 100% multi-part recall & ~2x faster
            question=message.strip(),
            context_limit=4096,
            max_new_tokens=180,
            allow_overflow_fallback=True,
            enable_repair_retry=False,
        )
    )
    strat = f"RAG {res.chunks_selected}/{res.chunks_total}" if res.context_strategy == "chunked_retrieval" else "Direct"
    answer = f"{res.raw_output}\n\n*({res.latency_ms/1000:.1f}s · {strat})*"
    return "", history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer},
    ]


@gpu_decorator(duration=180)
def ui_compare(
    doc_text: str,
    task_label: str,
    question: str,
    left_mode: str,
    right_mode: str,
    left_ctx: int,
    right_ctx: int,
    allow_overflow: bool,
    enable_repair: bool,
):
    if not doc_text or len(doc_text.strip()) < 20:
        return "Please paste or upload a contract first.", "", "", "", "", "", ""
    task = "extract" if task_label.startswith("Structured") else "qa"
    if task == "qa" and not (question and question.strip()):
        return "Please enter a question.", "", "", "", "", "", ""
    try:
        l_res = run_analysis(
            AnalyzeRequest(
                document=doc_text, task=task, mode=left_mode,
                question=question if task == "qa" else None,
                context_limit=int(left_ctx), max_new_tokens=384 if task == "extract" else 160,
                allow_overflow_fallback=allow_overflow, enable_repair_retry=enable_repair,
            )
        )
        r_res = run_analysis(
            AnalyzeRequest(
                document=doc_text, task=task, mode=right_mode,
                question=question if task == "qa" else None,
                context_limit=int(right_ctx), max_new_tokens=384 if task == "extract" else 160,
                allow_overflow_fallback=allow_overflow, enable_repair_retry=enable_repair,
            )
        )
        lm, lp, lr = _format_card(l_res)
        rm, rp, rr = _format_card(r_res)
        banner = f"**Delta (Right − Left):** Latency `{(r_res.latency_ms - l_res.latency_ms)/1000:+.2f}s` · Prompt tokens `{r_res.prompt_tokens - l_res.prompt_tokens:+d}`"
        return banner, lm, lp, lr, rm, rp, rr
    except Exception as exc:
        return f"**Error:** {exc}", "", "", "", "", "", ""


def _load_theme():
    try:
        return gr.Theme.from_hub("harsh8001/skymist")
    except Exception as exc:
        logger.warning("Could not load theme 'harsh8001/skymist' (%s); using Base.", exc)
        return gr.themes.Base()


default_sample_text = next(iter(SAMPLES.values()), {}).get("text", "")
default_modes = ["base", "rope", "lora", "rope_lora"]

CUSTOM_CSS = """
footer { display: none !important; }
* { scrollbar-width: none; -ms-overflow-style: none; }
*::-webkit-scrollbar { display: none; }

gradio-app,
.gradio-container {
  width: 100% !important;
  max-width: 100% !important;
  margin: 0 !important;
}

.gradio-container {
  padding: 14px 22px 24px !important;
}

/* Guaranteed 50/50 side-by-side desktop split */
@media (min-width: 860px) {
  .ci-split {
    display: flex !important;
    flex-direction: row !important;
    flex-wrap: nowrap !important;
    gap: 18px !important;
    align-items: stretch !important;
  }
  .ci-split > .column {
    flex: 1 1 50% !important;
    min-width: 0 !important;
    width: 50% !important;
  }
}

/* Native theme-aware header (follows harsh8001/skymist cleanly in light & dark) */
.ci-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  padding: 14px 18px;
  border-radius: 14px;
  background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary);
  margin-bottom: 12px;
}
.ci-brand { display: flex; align-items: center; gap: 12px; }
.ci-logo-box {
  width: 38px; height: 38px; border-radius: 10px;
  display: flex; align-items: center; justify-content: center;
  background: var(--color-accent-soft);
  color: var(--color-accent);
  flex: none;
}
.ci-brand-name {
  font-size: 17px; font-weight: 700; letter-spacing: -0.02em;
  color: var(--body-text-color); line-height: 1.15;
}
.ci-brand-sub {
  font-size: 12px; color: var(--body-text-color-subdued); margin-top: 2px;
}
.ci-ready {
  display: inline-flex; align-items: center; gap: 7px;
  padding: 5px 12px; border-radius: 999px;
  background: var(--color-accent-soft);
  color: var(--color-accent);
  font-size: 12px; font-weight: 600;
}
.ci-dot {
  width: 7px; height: 7px; border-radius: 999px;
  background: var(--color-accent);
  animation: ciPulse 2.2s ease-in-out infinite;
}

/* Subtle polish on buttons without fighting theme palette */
.gradio-container button {
  transition: transform 120ms cubic-bezier(0.22, 1, 0.36, 1), opacity 140ms ease !important;
}
.gradio-container button:active {
  transform: scale(0.97) !important;
}

/* PDF Preview Frame */
.ci-pdf-frame {
  width: 100%; height: 480px;
  border: 1px solid var(--border-color-primary);
  border-radius: 10px;
  background: var(--background-fill-secondary);
}

/* Theme-native Key Terms Sheet */
.ci-terms-sheet {
  display: flex; flex-direction: column; gap: 10px;
  animation: ciFade 240ms cubic-bezier(0.22, 1, 0.36, 1);
}
.ci-term-grid { display: flex; flex-direction: column; gap: 6px; }
.ci-term-row {
  display: grid; grid-template-columns: 38% 62%; gap: 10px;
  padding: 8px 12px; border-radius: 8px;
  background: var(--background-fill-secondary);
  border: 1px solid var(--border-color-primary);
  font-size: 13px;
}
.ci-term-k { color: var(--body-text-color); opacity: 0.72; font-weight: 600; }
.ci-term-v { color: var(--body-text-color); font-weight: 500; }
.ci-callout {
  padding: 10px 14px;
  border-left: 3px solid var(--color-accent);
  border-radius: 0 8px 8px 0;
  background: var(--color-accent-soft);
  color: var(--body-text-color);
  font-size: 13px; line-height: 1.5;
}
.ci-callout.ci-risk {
  border-left-color: #dc2626;
  background: rgba(220, 38, 38, 0.08);
}
.ci-callout ul { margin: 4px 0 0; padding-left: 18px; }
.ci-empty {
  padding: 24px 18px; border-radius: 10px;
  background: var(--background-fill-secondary);
  border: 1px dashed var(--border-color-primary);
  color: var(--body-text-color-subdued);
  font-size: 13px; text-align: center;
}

@keyframes ciFade {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
@keyframes ciPulse {
  0%, 100% { opacity: 1; }
  50% { opacity: 0.45; }
}
"""

HEADER_HTML = """
<div class="ci-header">
  <div class="ci-brand">
    <div class="ci-logo-box">
      <svg width="20" height="20" viewBox="0 0 24 24" fill="none" aria-hidden="true">
        <rect x="4" y="3" width="12" height="16" rx="2.5" stroke="currentColor" stroke-width="1.8"/>
        <line x1="7.5" y1="8" x2="12.5" y2="8" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
        <line x1="7.5" y1="11.5" x2="11" y2="11.5" stroke="currentColor" stroke-width="1.7" stroke-linecap="round"/>
        <path d="M8 15.5 C11 15.5, 12.5 19.5, 18.5 18" stroke="currentColor" stroke-width="1.9" stroke-linecap="round"/>
        <circle cx="19.5" cy="17.8" r="1.6" fill="currentColor"/>
      </svg>
    </div>
    <div>
      <div class="ci-brand-name">ClauseInk</div>
      <div class="ci-brand-sub">Contract &amp; SLA AI Studio · Extract (RoPE + LoRA) · QA (RoPE)</div>
    </div>
  </div>
  <span class="ci-ready"><span class="ci-dot"></span>Ready</span>
</div>
"""

with gr.Blocks(title="ClauseInk — Contract & SLA Studio", theme=_load_theme(), css=CUSTOM_CSS, fill_width=True) as demo:
    gr.HTML(HEADER_HTML)

    with gr.Tabs():
        with gr.Tab("Studio"):
            with gr.Row(elem_classes=["ci-split"]):
                with gr.Column(scale=1):
                    p_file = gr.File(label="Upload PDF / TXT / MD", file_types=[".pdf", ".txt", ".md"], height=110)
                    p_status = gr.Markdown("")
                    with gr.Tabs():
                        with gr.Tab("Text"):
                            p_doc = gr.Textbox(label="Contract Document", value=default_sample_text, lines=17, max_lines=28)
                        with gr.Tab("PDF Preview"):
                            p_pdf = gr.HTML('<div class="ci-empty">Upload a PDF above to preview it side by side with the chat.</div>')
                    with gr.Row():
                        p_sample_btns = [gr.Button(lbl, size="sm") for lbl in SAMPLES.keys()]

                with gr.Column(scale=1):
                    with gr.Tabs():
                        with gr.Tab("Chat"):
                            chatbot = gr.Chatbot(type="messages", height=440, label="ClauseInk Assistant")
                            with gr.Row():
                                chat_in = gr.Textbox(placeholder="Ask a question about this contract...", show_label=False, scale=5)
                                chat_send = gr.Button("Ask", variant="primary", scale=1)
                            with gr.Row():
                                quick_btns = [
                                    gr.Button("Start Clause", size="sm"),
                                    gr.Button("Middle Clause", size="sm"),
                                    gr.Button("End Clause", size="sm"),
                                ]
                        with gr.Tab("Key Terms"):
                            p_extract_btn = gr.Button("Extract Key Terms", variant="primary")
                            p_summary_html = gr.HTML('<div class="ci-empty">Click <strong>Extract Key Terms</strong> to pull all 14 structured fields, penalties, and risks.</div>')
                        with gr.Tab("JSON"):
                            p_json_out = gr.Code(language="json", label="Extracted JSON")

            for btn, lbl in zip(p_sample_btns, SAMPLES.keys()):
                btn.click(lambda t=SAMPLES[lbl]["text"]: (t, '<div class="ci-empty">Sample text loaded (no PDF file).</div>'), outputs=[p_doc, p_pdf])
            p_file.change(_extract_file_text, inputs=p_file, outputs=[p_doc, p_status, p_pdf])
            p_extract_btn.click(ui_product_extract, inputs=[p_doc], outputs=[p_summary_html, p_json_out])
            chat_send.click(ui_product_chat, inputs=[chat_in, chatbot, p_doc], outputs=[chat_in, chatbot])
            chat_in.submit(ui_product_chat, inputs=[chat_in, chatbot, p_doc], outputs=[chat_in, chatbot])
            for btn, q in zip(quick_btns, STARTER_QUESTIONS):
                btn.click(lambda hist, doc, text=q: ui_product_chat(text, hist, doc), inputs=[chatbot, p_doc], outputs=[chat_in, chatbot])

        with gr.Tab("Evaluator Lab"):
            gr.Markdown(
                f"**Model:** `{MODEL_ID}` · **Adapter:** `{ADAPTER_PATH}` · "
                f"**RoPE:** `{ROPE_SCALING_TYPE} ×{ROPE_FACTOR}` vs `default` · "
                f"**Device:** `{'ZeroGPU (A10G)' if _IS_ZEROGPU else runtime.device}`"
            )
            with gr.Row():
                with gr.Column(scale=3):
                    with gr.Row():
                        sample_btns = [gr.Button(lbl, size="sm") for lbl in SAMPLES.keys()]
                        file_in = gr.File(label="Upload .pdf / .txt / .md", file_types=[".pdf", ".txt", ".md"], height=110)
                    file_status = gr.Markdown("")
                    doc_box = gr.Textbox(label="Contract Document", value=default_sample_text, lines=11, max_lines=22)

                with gr.Column(scale=2):
                    task_radio = gr.Radio(["Structured Extraction (JSON)", "Contract QA"], value="Structured Extraction (JSON)", label="Task")
                    q_box = gr.Textbox(label="Question (for Contract QA)", value=STARTER_QUESTIONS[2])
                    with gr.Row():
                        left_mode_dd = gr.Dropdown(default_modes, value="base", label="Left Mode")
                        right_mode_dd = gr.Dropdown(default_modes, value="rope_lora", label="Right Mode")
                    with gr.Row():
                        left_ctx_dd = gr.Dropdown([2048, 4096, 6144], value=2048, label="Left Budget")
                        right_ctx_dd = gr.Dropdown([2048, 4096, 6144], value=4096, label="Right Budget")
                    with gr.Row():
                        overflow_chk = gr.Checkbox(value=True, label="Chunked RAG overflow")
                        repair_chk = gr.Checkbox(value=True, label="Auto JSON repair")
                    run_btn = gr.Button("Run Side-by-Side Comparison", variant="primary")

            delta_md = gr.Markdown("")
            with gr.Row():
                with gr.Column():
                    left_meta = gr.Markdown("Left panel output will appear here.")
                    with gr.Tabs():
                        with gr.Tab("JSON"):
                            left_json = gr.Code(language="json")
                        with gr.Tab("Raw / Answer"):
                            left_raw = gr.Textbox(lines=10)
                with gr.Column():
                    right_meta = gr.Markdown("Right panel output will appear here.")
                    with gr.Tabs():
                        with gr.Tab("JSON"):
                            right_json = gr.Code(language="json")
                        with gr.Tab("Raw / Answer"):
                            right_raw = gr.Textbox(lines=10)

            for btn, lbl in zip(sample_btns, SAMPLES.keys()):
                btn.click(lambda t=SAMPLES[lbl]["text"]: t, outputs=doc_box)
            file_in.change(lambda f: _extract_file_text(f)[:2], inputs=file_in, outputs=[doc_box, file_status])
            run_btn.click(
                ui_compare,
                inputs=[doc_box, task_radio, q_box, left_mode_dd, right_mode_dd, left_ctx_dd, right_ctx_dd, overflow_chk, repair_chk],
                outputs=[delta_md, left_meta, left_json, left_raw, right_meta, right_json, right_raw],
            )

# Mount FastAPI only outside ZeroGPU (local Docker/uvicorn); keep ZeroGPU `demo` untouched
api = FastAPI(title="ClauseInk — Service", version="1.0.0")


@api.get("/health")
def health():
    return {"status": "ok", "model_id": MODEL_ID, "loaded": runtime.loaded, "adapter_loaded": runtime.adapter_loaded}


@api.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_api(req: AnalyzeRequest):
    return run_analysis(req)


app = api if _IS_ZEROGPU else gr.mount_gradio_app(api, demo, path="/")

if __name__ == "__main__":
    if _IS_ZEROGPU:
        # Let Hugging Face Spaces / ZeroGPU bind its managed host & port
        demo.queue().launch(show_api=False)
    else:
        demo.queue().launch(server_name="0.0.0.0", server_port=int(os.getenv("PORT", "7860")))

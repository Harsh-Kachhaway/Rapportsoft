"""All-in-one Hugging Face Spaces app: FastAPI REST API + Gradio side-by-side UI on port 7860.

Reuses the exact same LangChain LCEL pipeline, Pydantic schemas, overflow chunked retrieval,
and runtime RoPESwitcher as the multi-container local Docker Compose stack — packaged into
a single process for Hugging Face Spaces free tier (16 GB RAM, port 7860).
"""

from __future__ import annotations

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
logger = logging.getLogger("hf-space")

MODEL_ID = os.getenv("MODEL_ID", "Qwen/Qwen2.5-3B-Instruct")
ADAPTER_PATH = os.getenv("ADAPTER_PATH", str(ROOT / "models" / "lora_adapter"))
DEVICE_PREF = os.getenv("DEVICE", "auto").strip().lower()
QUANTIZE_4BIT = os.getenv("QUANTIZE_4BIT", "true").strip().lower() in ("1", "true", "yes")
ROPE_SCALING_TYPE = os.getenv("ROPE_SCALING_TYPE", "yarn").strip().lower()
ROPE_FACTOR = float(os.getenv("ROPE_FACTOR", "2.0"))
NATIVE_MAX_CONTEXT = int(os.getenv("NATIVE_MAX_CONTEXT", "32768"))
MAX_CONTEXT_LENGTH = int(os.getenv("MAX_CONTEXT_LENGTH", "4096"))
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))

PRESET_QUESTIONS = [
    "Who is the vendor and what is the effective date of this agreement?",
    "What monthly SLA uptime is guaranteed, and within how many hours must a data breach be reported?",
    "What is the governing law, termination notice period, and limitation of liability cap?",
]


def load_samples() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    mapping = [
        ("Short (~1.1K tok)", "sample_short_1k.txt"),
        ("Extended (~3.3K tok)", "sample_extended_3k.txt"),
        ("Overflow (~5.1K tok)", "sample_overflow_5k.txt"),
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
        self.adapter_meta: dict[str, Any] | None = None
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
            logger.info("Loading tokenizer & model %s on %s ...", MODEL_ID, self.device)
            self.tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=False)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token

            config = AutoConfig.from_pretrained(MODEL_ID)
            config.rope_scaling = None
            self.native_max_pos = int(getattr(config, "max_position_embeddings", NATIVE_MAX_CONTEXT))

            use_4bit = False
            quant_cfg = None
            if self.device.type == "cuda" and QUANTIZE_4BIT:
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
            if use_4bit:
                kwargs["quantization_config"] = quant_cfg
                kwargs["device_map"] = {"": 0}
                self.quantized = True
            elif self.device.type == "cuda":
                kwargs["dtype"] = torch.float16
                kwargs["device_map"] = {"": 0}
            else:
                # On HF Spaces 16 GB CPU, bfloat16/float16 cuts RAM in half vs float32 (~6 GB vs ~12 GB)
                kwargs["dtype"] = torch.bfloat16

            base_model = AutoModelForCausalLM.from_pretrained(MODEL_ID, **kwargs)
            if self.device.type == "cpu":
                base_model = base_model.to(self.device)
            base_model.eval()

            adapter_dir = Path(ADAPTER_PATH)
            if (adapter_dir / "adapter_config.json").exists():
                logger.info("Loading LoRA adapter from %s ...", adapter_dir)
                self.model = PeftModel.from_pretrained(base_model, str(adapter_dir))
                self.model.eval()
                self.adapter_loaded = True
                meta_p = adapter_dir / "adapter_meta.json"
                if meta_p.exists():
                    self.adapter_meta = json.loads(meta_p.read_text(encoding="utf-8"))
            else:
                logger.warning("No LoRA adapter at %s; serving base & rope modes only.", adapter_dir)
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
            raise ValueError(
                f"LoRA adapter not found in {ADAPTER_PATH}. Upload your Colab adapter files or use 'base' / 'rope'."
            )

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
                question=r.question or PRESET_QUESTIONS[0],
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
                full_msgs = _to_msgs(QA_PROMPT.format_messages(history_block="", document=doc_use, question=r.question or PRESET_QUESTIONS[0]))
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


def _extract_file_text(file_obj) -> tuple[str, str]:
    if file_obj is None:
        return "", "No file selected."
    path = Path(file_obj if isinstance(file_obj, str) else file_obj.name)
    raw = path.read_bytes()
    if len(raw) > MAX_UPLOAD_BYTES:
        return "", f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
    ext = path.suffix.lower()
    if ext == ".pdf":
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            txt = "\n\n".join(page.get_text("text") for page in pdf).strip()
    elif ext in (".txt", ".md"):
        txt = raw.decode("utf-8", errors="replace").strip()
    else:
        return "", f"Unsupported extension '{ext}'. Use .txt, .md, or .pdf."
    return txt, f"Loaded `{path.name}` (~{max(1, int(len(txt)/3.8)):,} tokens)"


def _format_card(res: AnalyzeResponse) -> tuple[str, str, str]:
    rope_badge = f"RoPE: **{res.rope_type} ×{res.rope_factor}** (scale `{res.attention_scaling}`)" if res.rope_enabled else "**No-RoPE** (native)"
    schema_badge = ""
    if res.task == "extract":
        schema_badge = " · **Schema VALID**" if res.schema_valid else " · **Schema INVALID**"
        if res.repair_attempted:
            schema_badge += " (repair retry used)"
    strat = f"RAG ({res.chunks_selected}/{res.chunks_total} chunks)" if res.context_strategy == "chunked_retrieval" else res.context_strategy
    meta_md = (
        f"### `{res.mode.upper()}` · {rope_badge}{schema_badge}\n"
        f"| Latency | Speed | Prompt Tok | Output Tok | Strategy | Peak VRAM |\n"
        f"|---:|---:|---:|---:|---|---:|\n"
        f"| {res.latency_ms/1000:.2f}s | {res.tokens_per_sec:.1f} tok/s | "
        f"{res.prompt_tokens:,}{' (trunc)' if res.truncated else ''} | {res.completion_tokens:,} | {strat} | {res.peak_vram_mb:.0f} MB |"
    )
    if res.warnings:
        meta_md += "\n\n**Notes:** " + " · ".join(res.warnings)
    if res.validation_errors:
        meta_md += "\n\n**Validation errors:** " + "; ".join(res.validation_errors[:4])
    parsed_str = json.dumps(res.parsed_output, indent=2) if res.parsed_output is not None else "null"
    return meta_md, parsed_str, res.raw_output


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
        msg = "Please paste or upload a contract (minimum 20 characters)."
        return msg, "", "", "", "", "", ""
    task = "extract" if task_label.startswith("Structured") else "qa"
    if task == "qa" and not (question and question.strip()):
        msg = "Please enter a question for Contract QA."
        return msg, "", "", "", "", "", ""
    try:
        l_res = run_analysis(
            AnalyzeRequest(
                document=doc_text,
                task=task,
                mode=left_mode,
                question=question if task == "qa" else None,
                context_limit=int(left_ctx),
                max_new_tokens=384 if task == "extract" else 160,
                allow_overflow_fallback=allow_overflow,
                enable_repair_retry=enable_repair,
            )
        )
        r_res = run_analysis(
            AnalyzeRequest(
                document=doc_text,
                task=task,
                mode=right_mode,
                question=question if task == "qa" else None,
                context_limit=int(right_ctx),
                max_new_tokens=384 if task == "extract" else 160,
                allow_overflow_fallback=allow_overflow,
                enable_repair_retry=enable_repair,
            )
        )
        lm, lp, lr = _format_card(l_res)
        rm, rp, rr = _format_card(r_res)
        delta_s = (r_res.latency_ms - l_res.latency_ms) / 1000.0
        delta_t = r_res.prompt_tokens - l_res.prompt_tokens
        banner = f"**Delta (Right − Left):** Latency `{delta_s:+.2f}s` · Prompt tokens `{delta_t:+d}`"
        return banner, lm, lp, lr, rm, rp, rr
    except Exception as exc:
        err = f"**Error:** {exc}"
        return err, "", "", "", "", "", ""


# --- FastAPI app + Gradio mounted at "/" ---
api = FastAPI(title="Contract & SLA Assistant — HF Space (API + Gradio)", version="1.0.0")


@api.get("/health")
def health():
    return {
        "status": "ok",
        "model_id": MODEL_ID,
        "loaded": runtime.loaded,
        "device": str(runtime.device),
        "quantized_4bit": runtime.quantized,
        "adapter_loaded": runtime.adapter_loaded,
        "rope_scaling_type": ROPE_SCALING_TYPE,
        "rope_factor": ROPE_FACTOR,
    }


@api.post("/api/upload")
async def upload_api(file: UploadFile = File(...)):
    ext = Path(file.filename or "doc.txt").suffix.lower()
    if ext not in (".txt", ".md", ".pdf"):
        raise HTTPException(status_code=415, detail=f"Unsupported file type '{ext}'.")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File exceeds 5 MB limit.")
    if ext == ".pdf":
        with pymupdf.open(stream=raw, filetype="pdf") as pdf:
            txt = "\n\n".join(p.get_text("text") for p in pdf).strip()
    else:
        txt = raw.decode("utf-8", errors="replace").strip()
    return {"filename": file.filename, "chars": len(txt), "approx_tokens": max(1, int(len(txt) / 3.8)), "text": txt}


@api.post("/api/analyze", response_model=AnalyzeResponse)
def analyze_api(req: AnalyzeRequest):
    try:
        return run_analysis(req)
    except ValueError as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})


@api.post("/api/compare", response_model=CompareResponse)
def compare_api(req: CompareRequest):
    try:
        l_res = run_analysis(
            AnalyzeRequest(
                document=req.document, task=req.task, mode=req.left_mode, question=req.question,
                context_limit=req.left_context_limit, max_new_tokens=req.max_new_tokens,
                temperature=req.temperature, allow_overflow_fallback=req.allow_overflow_fallback,
                enable_repair_retry=req.enable_repair_retry,
            )
        )
        r_res = run_analysis(
            AnalyzeRequest(
                document=req.document, task=req.task, mode=req.right_mode, question=req.question,
                context_limit=req.right_context_limit, max_new_tokens=req.max_new_tokens,
                temperature=req.temperature, allow_overflow_fallback=req.allow_overflow_fallback,
                enable_repair_retry=req.enable_repair_retry,
            )
        )
        return CompareResponse(
            left=l_res,
            right=r_res,
            delta_latency_ms=round(r_res.latency_ms - l_res.latency_ms, 1),
            delta_prompt_tokens=r_res.prompt_tokens - l_res.prompt_tokens,
        )
    except ValueError as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})


adapter_present = (Path(ADAPTER_PATH) / "adapter_config.json").exists()
default_sample_text = next(iter(SAMPLES.values()), {}).get("text", "")
default_modes = ["base", "rope", "lora", "rope_lora"]

with gr.Blocks(title="Contract & SLA AI Assistant — RoPE + LoRA Lab", theme=gr.themes.Soft(primary_hue="teal")) as demo:
    gr.Markdown(
        f"# Contract & SLA AI Assistant\n"
        f"**Model:** `{MODEL_ID}` · **Device:** `{runtime.device}` · "
        f"**RoPE Toggle:** `{ROPE_SCALING_TYPE} ×{ROPE_FACTOR}` vs `default (No-RoPE)` · "
        f"**LoRA Adapter:** `{'Loaded' if adapter_present else 'Not mounted (Base & RoPE ready)'}` · "
        f"**REST API Docs:** `/docs`"
    )

    with gr.Row():
        with gr.Column(scale=3):
            with gr.Row():
                sample_btns = [gr.Button(lbl, size="sm") for lbl in SAMPLES.keys()]
                file_in = gr.File(label="Upload .txt / .md / .pdf", file_types=[".txt", ".md", ".pdf"], height=64)
            file_status = gr.Markdown("")
            doc_box = gr.Textbox(label="Contract Document", value=default_sample_text, lines=11, max_lines=22)

        with gr.Column(scale=2):
            task_radio = gr.Radio(
                ["Structured Extraction (JSON)", "Contract QA"],
                value="Structured Extraction (JSON)",
                label="Task",
            )
            q_box = gr.Textbox(label="Question (for Contract QA)", value=PRESET_QUESTIONS[2])
            with gr.Row():
                preset_btns = [
                    gr.Button("Start Clause", size="sm"),
                    gr.Button("Middle Clause", size="sm"),
                    gr.Button("End Clause", size="sm"),
                ]
            with gr.Row():
                left_mode_dd = gr.Dropdown(default_modes, value="base", label="Left Mode")
                right_mode_dd = gr.Dropdown(default_modes, value="rope_lora" if adapter_present else "rope", label="Right Mode")
            with gr.Row():
                left_ctx_dd = gr.Dropdown([2048, 4096, 6144], value=2048, label="Left Token Budget")
                right_ctx_dd = gr.Dropdown([2048, 4096, 6144], value=4096, label="Right Token Budget")
            with gr.Row():
                overflow_chk = gr.Checkbox(value=True, label="Overflow chunked retrieval")
                repair_chk = gr.Checkbox(value=True, label="Auto JSON repair retry")
            run_btn = gr.Button("Run Side-by-Side Comparison", variant="primary", size="lg")

    delta_md = gr.Markdown("")

    with gr.Row():
        with gr.Column():
            left_meta = gr.Markdown("Left panel results will appear here.")
            with gr.Tabs():
                with gr.Tab("Parsed JSON"):
                    left_json = gr.Code(language="json", label="Parsed Structured Output")
                with gr.Tab("Raw Output / Answer"):
                    left_raw = gr.Textbox(lines=10, label="Raw Response")
        with gr.Column():
            right_meta = gr.Markdown("Right panel results will appear here.")
            with gr.Tabs():
                with gr.Tab("Parsed JSON"):
                    right_json = gr.Code(language="json", label="Parsed Structured Output")
                with gr.Tab("Raw Output / Answer"):
                    right_raw = gr.Textbox(lines=10, label="Raw Response")

    for btn, lbl in zip(sample_btns, SAMPLES.keys()):
        btn.click(lambda t=SAMPLES[lbl]["text"]: t, outputs=doc_box)
    for btn, q in zip(preset_btns, PRESET_QUESTIONS):
        btn.click(lambda text=q: text, outputs=q_box)
    file_in.change(_extract_file_text, inputs=file_in, outputs=[doc_box, file_status])
    run_btn.click(
        ui_compare,
        inputs=[doc_box, task_radio, q_box, left_mode_dd, right_mode_dd, left_ctx_dd, right_ctx_dd, overflow_chk, repair_chk],
        outputs=[delta_md, left_meta, left_json, left_raw, right_meta, right_json, right_raw],
    )

app = gr.mount_gradio_app(api, demo, path="/")

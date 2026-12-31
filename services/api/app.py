"""LangChain + FastAPI Orchestration API for the Contract & SLA AI Assistant."""

from __future__ import annotations

import os
from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from chains import ContractOrchestrator
from schemas import AnalyzeRequest, AnalyzeResponse, CompareRequest, CompareResponse, UploadResponse

MODEL_SERVER_URL = os.getenv("MODEL_SERVER_URL", "http://localhost:8001")
MAX_UPLOAD_BYTES = int(os.getenv("MAX_UPLOAD_BYTES", str(5 * 1024 * 1024)))  # 5 MB
SAMPLES_DIR = Path(os.getenv("SAMPLES_DIR", "/app/data/samples"))
if not SAMPLES_DIR.exists():
    SAMPLES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "samples"

app = FastAPI(
    title="Contract & SLA Assistant — Orchestration API",
    version="1.0.0",
    description="LangChain-orchestrated API wrapping Qwen2.5-3B-Instruct (Base vs QLoRA Adapted).",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

orchestrator = ContractOrchestrator(model_server_url=MODEL_SERVER_URL)


@app.exception_handler(RuntimeError)
async def runtime_error_handler(_, exc: RuntimeError):
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.get("/health")
async def health():
    try:
        ms_health = await orchestrator.get_health()
        return {"status": "ok", "model_server": ms_health}
    except Exception as exc:
        return JSONResponse(
            status_code=503,
            content={"status": "degraded", "model_server_error": str(exc)},
        )


@app.get("/api/modes")
async def list_modes():
    try:
        return await orchestrator.get_modes()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Model server unavailable: {exc}") from exc


@app.get("/api/samples")
async def list_samples():
    if not SAMPLES_DIR.exists():
        return {"samples": []}
    mapping = [
        ("short", "Short Contract (~1.1K tok)", "sample_short_1k.txt", "Fits comfortably inside 2K & 4K windows"),
        ("extended", "Extended Contract (~3.3K tok)", "sample_extended_3k.txt", "Exceeds 2K budget; fits directly inside 4K window"),
        ("overflow", "Overflow Contract (~5.1K tok)", "sample_overflow_5k.txt", "Exceeds 4K budget; triggers chunked retrieval"),
    ]
    out = []
    for key, label, fname, desc in mapping:
        p = SAMPLES_DIR / fname
        if p.exists():
            text = p.read_text(encoding="utf-8")
            out.append({
                "id": key,
                "label": label,
                "filename": fname,
                "description": desc,
                "approx_tokens": max(1, int(len(text) / 3.8)),
                "text": text,
            })
    return {"samples": out}


@app.post("/api/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    filename = file.filename or "uploaded.txt"
    ext = Path(filename).suffix.lower()
    if ext not in (".txt", ".md", ".pdf"):
        raise HTTPException(
            status_code=415,
            detail=f"Unsupported file type '{ext}'. Upload a .txt, .md, or .pdf document.",
        )

    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413,
            detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
        )
    if len(raw) == 0:
        raise HTTPException(status_code=422, detail="Uploaded file is empty.")

    if ext == ".pdf":
        try:
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                text = "\n\n".join(page.get_text("text") for page in pdf)
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Failed to parse PDF: {exc}") from exc
    else:
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            text = raw.decode("latin-1", errors="replace")

    text = text.strip()
    if len(text) < 20:
        raise HTTPException(status_code=422, detail="Extracted text is too short (minimum 20 characters).")
    if len(text) > 250_000:
        raise HTTPException(status_code=413, detail="Extracted document text exceeds 250,000 character limit.")

    return UploadResponse(
        filename=filename,
        chars=len(text),
        approx_tokens=max(1, int(len(text) / 3.8)),
        text=text,
    )


@app.post("/api/analyze", response_model=AnalyzeResponse)
async def analyze(req: AnalyzeRequest):
    if req.task == "qa" and not (req.question and req.question.strip()):
        raise HTTPException(status_code=422, detail="'question' is required when task='qa'.")
    try:
        return await orchestrator.run(req)
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


@app.post("/api/compare", response_model=CompareResponse)
async def compare(req: CompareRequest):
    if req.task == "qa" and not (req.question and req.question.strip()):
        raise HTTPException(status_code=422, detail="'question' is required when task='qa'.")
    left_req = AnalyzeRequest(
        document=req.document,
        task=req.task,
        mode=req.left_mode,
        question=req.question,
        context_limit=req.left_context_limit,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        allow_overflow_fallback=req.allow_overflow_fallback,
        enable_repair_retry=req.enable_repair_retry,
    )
    right_req = AnalyzeRequest(
        document=req.document,
        task=req.task,
        mode=req.right_mode,
        question=req.question,
        context_limit=req.right_context_limit,
        max_new_tokens=req.max_new_tokens,
        temperature=req.temperature,
        allow_overflow_fallback=req.allow_overflow_fallback,
        enable_repair_retry=req.enable_repair_retry,
    )
    # Run sequentially because model-server shares a single 4 GB GPU lock cleanly
    left_res = await orchestrator.run(left_req)
    right_res = await orchestrator.run(right_req)
    return CompareResponse(
        left=left_res,
        right=right_res,
        delta_latency_ms=round(right_res.latency_ms - left_res.latency_ms, 1),
        delta_prompt_tokens=right_res.prompt_tokens - left_res.prompt_tokens,
    )

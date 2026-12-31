"""LangChain (LCEL) orchestration chains for contract QA and structured extraction.

Pipeline:
  1. Count exact tokens via model-server /tokenize
  2. Route context strategy:
       - direct            : full document fits inside active_max_context
       - chunked_retrieval : overflow fallback using RecursiveCharacterTextSplitter + ranked retrieval
       - truncated_direct  : overflow fallback disabled (model-server truncates oldest/tail tokens)
  3. Construct chat prompt with ChatPromptTemplate (+ optional bounded session memory for QA)
  4. Invoke model-server /generate
  5. Parse & validate structured JSON with Pydantic (+ 1 targeted repair retry on validation failure)
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, deque
from typing import Any

import httpx
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import ValidationError

from schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    ContractExtraction,
    get_extraction_schema_prompt,
)

EXTRACT_SYSTEM = (
    "You are a precise legal contract extraction assistant. "
    "Output strictly valid JSON with no extra text."
)
QA_SYSTEM = (
    "You are a precise legal contract QA assistant. "
    "Answer concisely using only facts from the contract."
)

EXTRACT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", EXTRACT_SYSTEM),
    (
        "user",
        "Extract the structured fields from the commercial contract below and return ONLY valid JSON "
        "matching this exact schema:\n{schema}\n\nCONTRACT:\n{document}",
    ),
])

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", QA_SYSTEM),
    (
        "user",
        "{history_block}"
        "Answer the question using ONLY facts stated in the contract below. "
        "Be concise, exact, and cite specific numbers/dates/jurisdictions.\n\n"
        "CONTRACT:\n{document}\n\n"
        "QUESTION: {question}",
    ),
])

REPAIR_PROMPT = ChatPromptTemplate.from_messages([
    ("system", EXTRACT_SYSTEM),
    (
        "user",
        "Fix the JSON below so it strictly validates against this schema:\n{schema}\n\n"
        "Validation errors:\n{errors}\n\n"
        "Invalid output:\n{bad_output}\n\n"
        "Return ONLY the corrected valid JSON object.",
    ),
])

EXTRACTION_QUERY_KEYWORDS = [
    "effective date", "vendor", "customer", "initial term", "months", "payment", "net",
    "uptime", "sla", "breach", "hours", "renew", "credit", "penalty", "late fee",
    "termination", "notice", "liability", "cap", "governing law", "laws of", "risk",
    "indemnif", "special conditions",
]

STOPWORDS = {
    "the", "a", "an", "of", "to", "in", "for", "and", "or", "is", "are", "was", "were",
    "be", "by", "on", "at", "as", "with", "that", "this", "what", "who", "how", "does",
    "do", "from", "into", "about", "under", "contract", "agreement", "please",
}


def _tokenize_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9.%$-]+", text.lower()) if w not in STOPWORDS and len(w) > 1]


def _score_chunk_tfidf(chunk: str, query_terms: list[str], idf: dict[str, float]) -> float:
    if not query_terms:
        return 0.0
    counts = Counter(_tokenize_words(chunk))
    score = 0.0
    chunk_lower = chunk.lower()
    for term in query_terms:
        if " " in term:
            if term in chunk_lower:
                score += 2.5
        elif term in counts:
            tf = 1.0 + math.log(counts[term])
            score += tf * idf.get(term, 1.0)
    return score


def select_relevant_chunks(
    document: str,
    query: str | None,
    task: str,
    max_chunk_budget_chars: int,
) -> tuple[str, int, int]:
    """Split oversized document and select top-ranked chunks in original reading order."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1100,
        chunk_overlap=180,
        separators=["\n\n", "\n", ". ", " "],
    )
    chunks = splitter.split_text(document)
    total = len(chunks)
    if total <= 1:
        return document, 1, 1

    # Build IDF across chunks
    doc_freq: Counter[str] = Counter()
    for ch in chunks:
        for tok in set(_tokenize_words(ch)):
            doc_freq[tok] += 1
    idf = {t: math.log((1 + total) / (1 + df)) + 1.0 for t, df in doc_freq.items()}

    if task == "qa" and query:
        q_terms = _tokenize_words(query)
        scored = [(_score_chunk_tfidf(ch, q_terms, idf), i) for i, ch in enumerate(chunks)]
        # Always include chunk 0 lightly as fallback anchor if scores tie at 0
        if all(s == 0.0 for s, _ in scored):
            selected_indices = [0, total // 2, total - 1]
        else:
            scored.sort(key=lambda x: x[0], reverse=True)
            selected_indices = []
            used_chars = 0
            for _, idx in scored:
                ch_len = len(chunks[idx]) + 20
                if used_chars + ch_len > max_chunk_budget_chars and selected_indices:
                    continue
                selected_indices.append(idx)
                used_chars += ch_len
                if used_chars >= max_chunk_budget_chars:
                    break
    else:
        # Extraction: score against contract clause keywords AND force beginning/end coverage
        scored = [(_score_chunk_tfidf(ch, EXTRACTION_QUERY_KEYWORDS, idf), i) for i, ch in enumerate(chunks)]
        scored.sort(key=lambda x: x[0], reverse=True)
        mandatory = [0, total - 1]
        selected_indices = []
        used_chars = 0
        for idx in mandatory + [i for _, i in scored]:
            if idx in selected_indices:
                continue
            ch_len = len(chunks[idx]) + 20
            if used_chars + ch_len > max_chunk_budget_chars and selected_indices:
                continue
            selected_indices.append(idx)
            used_chars += ch_len
            if used_chars >= max_chunk_budget_chars:
                break

    selected_indices = sorted(set(selected_indices))
    merged = "\n\n[...]\n\n".join(chunks[i] for i in selected_indices)
    return merged, total, len(selected_indices)


def extract_json_object(raw_text: str) -> str:
    """Strip markdown fences / surrounding chatter and isolate the outermost JSON object."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*\})\s*```", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence_match:
        return fence_match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1].strip()
    return cleaned


def parse_contract_json(raw_text: str) -> tuple[dict[str, Any] | None, bool, list[str]]:
    """Validate model output using LangChain's PydanticOutputParser with partial-dict fallback."""
    parser = PydanticOutputParser(pydantic_object=ContractExtraction)
    candidate = extract_json_object(raw_text)
    try:
        parsed = parser.parse(candidate)
        return parsed.model_dump(), True, []
    except Exception as exc:
        errors: list[str] = []
        partial: dict[str, Any] | None = None
        if isinstance(exc, ValidationError):
            errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in exc.errors()]
        else:
            errors = [str(exc).splitlines()[0][:240]]

        # Try recovering raw JSON dictionary for partial UI inspection
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                partial = obj
                if not isinstance(exc, ValidationError):
                    try:
                        ContractExtraction.model_validate(obj)
                    except ValidationError as ve:
                        errors = [f"{'.'.join(str(p) for p in e['loc'])}: {e['msg']}" for e in ve.errors()]
        except json.JSONDecodeError as je:
            errors = [f"JSON syntax error: {je.msg} (line {je.lineno}, col {je.colno})"]
        return partial, False, errors


class SessionMemoryStore:
    """Bounded in-memory QA turn history per session_id."""

    def __init__(self, max_turns: int = 3) -> None:
        self.max_turns = max_turns
        self._store: dict[str, deque[tuple[str, str]]] = {}

    def format_history(self, session_id: str | None) -> str:
        if not session_id or session_id not in self._store or not self._store[session_id]:
            return ""
        lines = ["Previous conversation:"]
        for q, a in self._store[session_id]:
            lines.append(f"Q: {q}\nA: {a}")
        lines.append("")
        return "\n".join(lines) + "\n"

    def append(self, session_id: str | None, question: str, answer: str) -> None:
        if not session_id:
            return
        if session_id not in self._store:
            self._store[session_id] = deque(maxlen=self.max_turns)
        self._store[session_id].append((question[:300], answer[:400]))


class ContractOrchestrator:
    """Executes LangChain LCEL pipelines against the containerized model-server."""

    def __init__(self, model_server_url: str, timeout_seconds: float = 180.0) -> None:
        self.model_server_url = model_server_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.memory = SessionMemoryStore(max_turns=3)

    async def _post(self, path: str, payload: dict[str, Any]) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
            resp = await client.post(f"{self.model_server_url}{path}", json=payload)
            if resp.status_code >= 400:
                detail = resp.text
                try:
                    detail = resp.json().get("detail", detail)
                except Exception:
                    pass
                raise RuntimeError(f"model-server {path} returned {resp.status_code}: {detail}")
            return resp.json()

    async def get_health(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.model_server_url}/health")
            resp.raise_for_status()
            return resp.json()

    async def get_modes(self) -> dict[str, Any]:
        async with httpx.AsyncClient(timeout=5.0) as client:
            resp = await client.get(f"{self.model_server_url}/modes")
            resp.raise_for_status()
            return resp.json()

    def _build_messages(self, req: AnalyzeRequest, document: str) -> list[dict[str, str]]:
        if req.task == "extract":
            lc_msgs = EXTRACT_PROMPT.format_messages(
                schema=get_extraction_schema_prompt(),
                document=document,
            )
        else:
            history_block = self.memory.format_history(req.session_id)
            lc_msgs = QA_PROMPT.format_messages(
                history_block=history_block,
                document=document,
                question=req.question or "Summarize the key commercial terms of this agreement.",
            )
        role_map = {"system": "system", "human": "user", "ai": "assistant"}
        return [{"role": role_map.get(m.type, "user"), "content": str(m.content)} for m in lc_msgs]

    async def run(self, req: AnalyzeRequest) -> AnalyzeResponse:
        # Step 1: LCEL-wrapped preparation & overflow routing
        prepare_step = RunnableLambda(self._prepare_context)
        ctx = await prepare_step.ainvoke(req)

        # Step 2: Generate from model-server
        gen_payload = {
            "mode": req.mode,
            "messages": ctx["messages"],
            "max_new_tokens": req.max_new_tokens,
            "temperature": req.temperature,
            "context_limit": req.context_limit,
            "truncate_to_context": True,
        }
        gen = await self._post("/generate", gen_payload)

        raw_output = gen["text"]
        total_latency_ms = float(gen["latency_ms"])
        prompt_tokens = int(gen["prompt_tokens"])
        completion_tokens = int(gen["completion_tokens"])
        total_tokens = int(gen["total_tokens"])
        truncated = bool(gen["truncated"])
        peak_vram_mb = float(gen["peak_vram_mb"])
        warnings: list[str] = list(ctx["warnings"])

        if truncated:
            warnings.append(
                f"Input exceeded active context limit ({gen['active_max_context']} tokens) and was truncated."
            )

        parsed_output: dict[str, Any] | None = None
        schema_valid: bool | None = None
        validation_errors: list[str] = []
        repair_attempted = False

        # Step 3: Parse / Validate (+ optional 1-shot repair retry)
        if req.task == "extract":
            parsed_output, schema_valid, validation_errors = parse_contract_json(raw_output)
            if not schema_valid and req.enable_repair_retry:
                repair_attempted = True
                repair_lc = REPAIR_PROMPT.format_messages(
                    schema=get_extraction_schema_prompt(),
                    errors="\n".join(f"- {e}" for e in validation_errors[:6]),
                    bad_output=raw_output[:1600],
                )
                role_map = {"system": "system", "human": "user", "ai": "assistant"}
                repair_msgs = [{"role": role_map.get(m.type, "user"), "content": str(m.content)} for m in repair_lc]
                repair_gen = await self._post(
                    "/generate",
                    {
                        "mode": req.mode,
                        "messages": repair_msgs,
                        "max_new_tokens": req.max_new_tokens,
                        "temperature": 0.0,
                        "context_limit": req.context_limit,
                        "truncate_to_context": True,
                    },
                )
                total_latency_ms += float(repair_gen["latency_ms"])
                completion_tokens += int(repair_gen["completion_tokens"])
                total_tokens = prompt_tokens + completion_tokens
                peak_vram_mb = max(peak_vram_mb, float(repair_gen["peak_vram_mb"]))
                rep_parsed, rep_valid, rep_errors = parse_contract_json(repair_gen["text"])
                if rep_valid or (rep_parsed is not None and parsed_output is None):
                    raw_output = repair_gen["text"]
                    parsed_output = rep_parsed
                    schema_valid = rep_valid
                    validation_errors = rep_errors
                    if rep_valid:
                        warnings.append("Schema validation succeeded after 1 automatic repair retry.")
                else:
                    warnings.append("Automatic repair retry did not resolve schema validation errors.")
        else:
            if req.session_id and req.question:
                self.memory.append(req.session_id, req.question, raw_output)

        tps = round(completion_tokens / max(total_latency_ms / 1000.0, 1e-3), 2)
        return AnalyzeResponse(
            mode=req.mode,
            task=req.task,
            raw_output=raw_output,
            parsed_output=parsed_output,
            schema_valid=schema_valid,
            validation_errors=validation_errors,
            repair_attempted=repair_attempted,
            rope_enabled=bool(gen.get("rope_enabled", False)),
            rope_type=str(gen.get("rope_type", "default")),
            rope_factor=float(gen.get("rope_factor", 1.0)),
            attention_scaling=float(gen.get("attention_scaling", 1.0)),
            context_strategy=ctx["context_strategy"],
            active_max_context=int(gen["active_max_context"]),
            original_doc_tokens=int(ctx["original_doc_tokens"]),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            truncated=truncated,
            chunks_total=int(ctx["chunks_total"]),
            chunks_selected=int(ctx["chunks_selected"]),
            latency_ms=round(total_latency_ms, 1),
            tokens_per_sec=tps,
            peak_vram_mb=round(peak_vram_mb, 1),
            warnings=warnings,
        )

    async def _prepare_context(self, req: AnalyzeRequest) -> dict[str, Any]:
        doc_tokens_info = await self._post(
            "/tokenize", {"text": req.document, "mode": req.mode, "context_limit": req.context_limit}
        )
        original_doc_tokens = int(doc_tokens_info["token_count"])
        active_max_context = int(doc_tokens_info["active_max_context"])

        full_messages = self._build_messages(req, req.document)
        prompt_text = "\n".join(m["content"] for m in full_messages)
        prompt_info = await self._post(
            "/tokenize", {"text": prompt_text, "mode": req.mode, "context_limit": req.context_limit}
        )
        est_prompt_tokens = int(prompt_info["token_count"]) + 32  # chat template overhead margin
        budget = max(512, active_max_context - req.max_new_tokens - 64)

        warnings: list[str] = []
        chunks_total = 1
        chunks_selected = 1
        document_to_use = req.document

        if est_prompt_tokens <= budget:
            context_strategy = "direct"
        elif req.allow_overflow_fallback:
            context_strategy = "chunked_retrieval"
            # Leave ~280 tokens for system/schema/question overhead
            doc_budget_chars = max(1200, int((budget - 280) * 3.5))
            document_to_use, chunks_total, chunks_selected = select_relevant_chunks(
                req.document,
                req.question,
                req.task,
                doc_budget_chars,
            )
            warnings.append(
                f"Document ({est_prompt_tokens} prompt tokens) exceeded {req.mode} context limit "
                f"({active_max_context}). Applied chunked retrieval ({chunks_selected}/{chunks_total} chunks)."
            )
        else:
            context_strategy = "truncated_direct"
            warnings.append(
                f"Overflow fallback disabled: {est_prompt_tokens} prompt tokens exceed "
                f"{req.mode} context limit ({active_max_context})."
            )

        messages = full_messages if context_strategy != "chunked_retrieval" else self._build_messages(req, document_to_use)
        return {
            "messages": messages,
            "context_strategy": context_strategy,
            "original_doc_tokens": original_doc_tokens,
            "chunks_total": chunks_total,
            "chunks_selected": chunks_selected,
            "warnings": warnings,
        }

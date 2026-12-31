"""Pydantic schemas for the LangChain Orchestration API."""

from __future__ import annotations

from typing import Any, Literal
from pydantic import BaseModel, Field

ModeName = Literal["base", "rope", "lora", "rope_lora"]
TaskName = Literal["extract", "qa"]


class ContractExtraction(BaseModel):
    """Structured commercial contract / SaaS SLA extraction schema."""

    agreement_title: str = Field(..., description="Exact title of the agreement.")
    vendor_name: str = Field(..., description="Legal name of the vendor / service provider.")
    customer_name: str = Field(..., description="Legal name of the customer / client.")
    effective_date: str = Field(..., description="Effective date in YYYY-MM-DD format.")
    initial_term_months: int = Field(..., ge=1, le=240, description="Initial term in whole months.")
    payment_terms_days: int = Field(..., ge=0, le=365, description="Invoice due period in days.")
    sla_uptime_percent: float = Field(..., ge=50.0, le=100.0, description="Monthly SLA uptime %.")
    data_breach_notice_hours: int = Field(..., ge=1, le=720, description="Breach notice window in hours.")
    auto_renewal: bool = Field(..., description="Whether the contract auto-renews.")
    governing_law: str = Field(..., description="Governing jurisdiction.")
    liability_cap: str = Field(..., description="Summary of limitation of liability cap.")
    termination_notice_days: int = Field(..., ge=0, le=365, description="Advance termination notice in days.")
    key_penalties: list[str] = Field(default_factory=list, description="Service credits or penalties.")
    notable_risks: list[str] = Field(default_factory=list, description="Notable commercial/legal risks.")


def get_extraction_schema_prompt() -> str:
    return (
        '{\n'
        '  "agreement_title": string,\n'
        '  "vendor_name": string,\n'
        '  "customer_name": string,\n'
        '  "effective_date": "YYYY-MM-DD",\n'
        '  "initial_term_months": integer,\n'
        '  "payment_terms_days": integer,\n'
        '  "sla_uptime_percent": number,\n'
        '  "data_breach_notice_hours": integer,\n'
        '  "auto_renewal": boolean,\n'
        '  "governing_law": string,\n'
        '  "liability_cap": string,\n'
        '  "termination_notice_days": integer,\n'
        '  "key_penalties": [string],\n'
        '  "notable_risks": [string]\n'
        '}'
    )


class AnalyzeRequest(BaseModel):
    document: str = Field(..., min_length=20, max_length=250_000, description="Raw contract text.")
    task: TaskName = Field(default="extract")
    mode: ModeName = Field(default="rope_lora")
    question: str | None = Field(default=None, max_length=1000)
    session_id: str | None = Field(default=None, max_length=128)
    context_limit: int = Field(default=4096, ge=512, le=16384, description="Token budget cap for this request.")
    max_new_tokens: int = Field(default=384, ge=32, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    allow_overflow_fallback: bool = Field(
        default=True,
        description="If true, uses chunked retrieval when prompt exceeds context_limit.",
    )
    enable_repair_retry: bool = Field(
        default=True,
        description="If true, runs 1 targeted repair retry on JSON schema validation failure.",
    )


class CompareRequest(BaseModel):
    document: str = Field(..., min_length=20, max_length=250_000)
    task: TaskName = Field(default="extract")
    question: str | None = Field(default=None, max_length=1000)
    left_mode: ModeName = Field(default="base")
    right_mode: ModeName = Field(default="rope_lora")
    left_context_limit: int = Field(default=4096, ge=512, le=16384)
    right_context_limit: int = Field(default=4096, ge=512, le=16384)
    max_new_tokens: int = Field(default=384, ge=32, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=1.5)
    allow_overflow_fallback: bool = Field(default=True)
    enable_repair_retry: bool = Field(default=True)


class AnalyzeResponse(BaseModel):
    mode: ModeName
    task: TaskName
    raw_output: str
    parsed_output: dict[str, Any] | None = None
    schema_valid: bool | None = None
    validation_errors: list[str] = Field(default_factory=list)
    repair_attempted: bool = False
    rope_enabled: bool = False
    rope_type: str = "default"
    rope_factor: float = 1.0
    attention_scaling: float = 1.0
    context_strategy: Literal["direct", "chunked_retrieval", "truncated_direct"]
    active_max_context: int
    original_doc_tokens: int
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    truncated: bool
    chunks_total: int = 1
    chunks_selected: int = 1
    latency_ms: float
    tokens_per_sec: float
    peak_vram_mb: float
    warnings: list[str] = Field(default_factory=list)


class CompareResponse(BaseModel):
    left: AnalyzeResponse
    right: AnalyzeResponse
    delta_latency_ms: float
    delta_prompt_tokens: int


class UploadResponse(BaseModel):
    filename: str
    chars: int
    approx_tokens: int
    text: str

"""Shared Pydantic schemas for the Contract & SLA AI Assistant."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, Field


class ContractExtraction(BaseModel):
    """Structured commercial contract / SaaS SLA extraction schema."""

    agreement_title: str = Field(
        ..., description="Exact title of the agreement, e.g. 'Master SaaS Services Agreement'."
    )
    vendor_name: str = Field(..., description="Legal name of the service provider / vendor.")
    customer_name: str = Field(..., description="Legal name of the customer / client.")
    effective_date: str = Field(
        ..., description="Effective date of the agreement in ISO format YYYY-MM-DD."
    )
    initial_term_months: int = Field(
        ..., ge=1, le=240, description="Initial contract term length in whole months."
    )
    payment_terms_days: int = Field(
        ..., ge=0, le=365, description="Invoice payment due period in days (e.g. 30 for Net 30)."
    )
    sla_uptime_percent: float = Field(
        ..., ge=50.0, le=100.0, description="Guaranteed monthly service uptime percentage."
    )
    data_breach_notice_hours: int = Field(
        ..., ge=1, le=720, description="Hours within which Vendor must notify Customer of a security breach."
    )
    auto_renewal: bool = Field(
        ..., description="Whether the agreement automatically renews at the end of the term."
    )
    governing_law: str = Field(
        ..., description="Jurisdiction/state/country governing the agreement."
    )
    liability_cap: str = Field(
        ..., description="Summary of the limitation of liability cap (e.g. '12 months of fees paid')."
    )
    termination_notice_days: int = Field(
        ..., ge=0, le=365, description="Advance written notice required to terminate or opt out of renewal (days)."
    )
    key_penalties: list[str] = Field(
        default_factory=list,
        description="List of specific SLA service credits, late fees, or financial penalties.",
    )
    notable_risks: list[str] = Field(
        default_factory=list,
        description="List of notable legal or commercial risks flagged in the agreement.",
    )


ModeName = Literal["base", "rope", "lora", "rope_lora"]
TaskName = Literal["extract", "qa"]


def get_extraction_schema_prompt() -> str:
    """Compact JSON template prompt for 1.1B models (lower token overhead than full JSON Schema)."""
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

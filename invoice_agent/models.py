"""Domain models shared by every stage of the pipeline.

These Pydantic models double as the JSON schemas handed to the LLM for
structured output, so field descriptions here are part of the prompt.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Ingestion
# --------------------------------------------------------------------------- #


class LineItem(BaseModel):
    item: str = Field(description="Product name exactly as billed, without qualifiers like '(rush order)'")
    quantity: Optional[float] = Field(None, description="Billed quantity. Keep the sign as written (negative stays negative).")
    unit_price: Optional[float] = Field(None, description="Price per unit in the invoice currency")
    amount: Optional[float] = Field(None, description="Line total as printed on the invoice, if present")
    note: Optional[str] = Field(None, description="Qualifier for the line, e.g. 'rush order', 'Volume discount'")


class Invoice(BaseModel):
    invoice_number: Optional[str] = Field(None, description="Normalised as 'INV-<digits>' when possible")
    revision: Optional[str] = Field(None, description="Revision marker such as 'R1' if the invoice says it is revised")
    vendor: Optional[str] = Field(None, description="Vendor / supplier legal name. Null if blank.")
    vendor_address: Optional[str] = None
    vendor_email: Optional[str] = Field(None, description="Sender or remittance email if present")
    bill_to: Optional[str] = Field(None, description="The customer the invoice is addressed to ('Bill To' / 'TO'), verbatim; null if not printed")
    invoice_date: Optional[str] = Field(None, description="ISO date YYYY-MM-DD, or the raw text if it cannot be parsed")
    due_date: Optional[str] = Field(None, description="ISO date YYYY-MM-DD, or the raw text if it cannot be parsed (e.g. 'yesterday')")
    currency: str = Field("USD", description="ISO 4217 currency code")
    line_items: list[LineItem] = Field(default_factory=list)
    subtotal: Optional[float] = None
    tax_amount: Optional[float] = None
    tax_rate: Optional[float] = Field(None, description="Fraction, e.g. 0.05 for 5%")
    shipping: Optional[float] = None
    total: Optional[float] = Field(None, description="Grand total exactly as printed (do not recompute)")
    payment_terms: Optional[str] = None
    notes: Optional[str] = Field(None, description="Free-text notes / messages on the invoice, verbatim")
    extraction_notes: list[str] = Field(
        default_factory=list,
        description="Corrections or interpretations you made while reading, e.g. \"read '2O26' as 2026 (OCR)\"",
    )


class SourceDocument(BaseModel):
    path: str
    format: Literal["txt", "pdf", "json", "csv", "xml", "unknown"]
    text: str = Field(description="Human-readable text of the document (what the LLM sees)")
    structured: Optional[dict] = Field(None, description="Machine-parsed fields for structured formats")
    content_sha256: str


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #


class Severity(str, Enum):
    ERROR = "error"  # hard block: invoice cannot be paid as-is
    WARNING = "warning"  # needs scrutiny by the approval agent
    INFO = "info"  # noted for the audit trail


class Finding(BaseModel):
    code: str
    severity: Severity
    message: str
    category: Literal["integrity", "arithmetic", "inventory", "pricing", "duplicate", "vendor", "fraud", "dates", "currency", "extraction"]
    evidence: dict = Field(default_factory=dict)


class RiskAssessment(BaseModel):
    risk_level: Literal["low", "medium", "high"]
    signals: list[str] = Field(default_factory=list, description="Concrete red flags, each quoting the evidence")
    rationale: str


# --------------------------------------------------------------------------- #
# Approval
# --------------------------------------------------------------------------- #


class DecisionType(str, Enum):
    APPROVE = "APPROVE"
    REJECT = "REJECT"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"


class Decision(BaseModel):
    decision: DecisionType
    rationale: str = Field(description="2-5 sentences a VP of Finance could sign off on, citing specific findings")
    cited_findings: list[str] = Field(default_factory=list, description="Finding codes this decision relies on")
    conditions: list[str] = Field(default_factory=list, description="Follow-ups required if approved (may be empty)")
    confidence: float = Field(ge=0, le=1)


class Critique(BaseModel):
    verdict: Literal["accept", "revise"]
    issues: list[str] = Field(default_factory=list, description="Specific problems with the draft; empty if accepted")
    suggested_decision: Optional[DecisionType] = None


class PolicyRoute(str, Enum):
    AUTO_REJECT = "auto_reject"  # hard errors - no LLM involved
    STANDARD = "standard"  # clean & small - single-pass approval
    SCRUTINY = "scrutiny"  # VP-level review with draft/critique loop
    HUMAN = "human"  # policy mandates a person (e.g. revision of a paid invoice)


class PolicyResult(BaseModel):
    route: PolicyRoute
    reasons: list[str]
    total_usd: Optional[float] = None
    approve_allowed: bool = True  # guardrail: False means the LLM may not approve


# --------------------------------------------------------------------------- #
# Outcome
# --------------------------------------------------------------------------- #


class PaymentResult(BaseModel):
    status: Literal["success", "failed", "skipped_duplicate", "nothing_due"]
    payment_id: Optional[int] = None
    vendor: str
    amount: float  # amount actually remitted (after any early-payment discount)
    currency: str
    message: str = ""
    scheduled_for: Optional[str] = None  # bank value date (ISO)
    discount_amount: float = 0.0  # early-payment discount captured
    schedule_reason: str = ""
    previously_settled: float = 0.0  # paid against earlier revisions of this invoice


class VendorNotice(BaseModel):
    """Message to the vendor explaining a rejection and what to send back."""

    subject: str
    body: str = Field(description="Polite, specific email body listing each problem and the correction needed")


class FinalStatus(str, Enum):
    PAID = "PAID"
    REJECTED = "REJECTED"
    NEEDS_HUMAN_REVIEW = "NEEDS_HUMAN_REVIEW"
    FAILED = "FAILED"  # pipeline error (e.g. unreadable file)

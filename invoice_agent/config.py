"""Runtime configuration, read from environment variables with sane defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class ApprovalPolicy:
    """Business rules for the approval stage. Also rendered verbatim into the
    approval agent's prompt so the LLM reasons against the same numbers the
    code enforces."""

    vp_review_threshold_usd: float = 10_000.0  # above this: VP-level scrutiny
    human_review_threshold_usd: float = 50_000.0  # above this: a person must sign, always
    price_variance_pct: float = 0.10  # unit price > catalog by more than this -> warning
    max_critique_rounds: int = 3

    def as_text(self) -> str:
        return (
            "ACME CORP ACCOUNTS-PAYABLE APPROVAL POLICY\n"
            "1. Any ERROR-severity finding blocks payment: the invoice is rejected and the vendor asked for a corrected invoice.\n"
            f"2. Invoices above ${self.vp_review_threshold_usd:,.0f} (USD equivalent) require VP-level scrutiny.\n"
            f"3. Invoices above ${self.human_review_threshold_usd:,.0f} always require a human signature.\n"
            "4. WARNING findings must each be explicitly addressed in the decision rationale. Approve only if every "
            "warning has a benign, documented explanation; otherwise route to human review.\n"
            "5. High fraud risk can never be approved by an automated reviewer.\n"
            f"6. Unit prices more than {self.price_variance_pct:.0%} above catalog need a business justification "
            "(e.g. rush/expedite fee stated on the invoice).\n"
            "7. Foreign-currency invoices are converted at the treasury reference rate; approval is in USD terms.\n"
            "8. Revisions of an invoice that was already paid or approved go to a human.\n"
        )


@dataclass(frozen=True)
class Settings:
    db_path: Path = field(default_factory=lambda: Path(os.getenv("INVOICE_DB_PATH", PROJECT_ROOT / "data" / "acme.db")))
    runs_dir: Path = field(default_factory=lambda: Path(os.getenv("INVOICE_RUNS_DIR", PROJECT_ROOT / "runs")))
    log_path: Path = field(default_factory=lambda: Path(os.getenv("INVOICE_LOG_PATH", PROJECT_ROOT / "logs" / "pipeline.jsonl")))
    # "auto" picks claude if ANTHROPIC_API_KEY is set, grok if XAI_API_KEY is set, else offline.
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "auto"))
    claude_model: str = field(default_factory=lambda: os.getenv("CLAUDE_MODEL", "claude-opus-5-5"))
    grok_model: str = field(default_factory=lambda: os.getenv("GROK_MODEL", "grok-3"))
    max_extraction_attempts: int = 3
    policy: ApprovalPolicy = field(default_factory=ApprovalPolicy)

    # Treasury reference FX rates (to USD). Static because the runtime is offline.
    fx_to_usd: dict = field(default_factory=lambda: {"USD": 1.0, "EUR": 1.08, "GBP": 1.27, "CAD": 0.73})


def get_settings() -> Settings:
    return Settings()

"""Fraud / anomaly screen.

The LLM reads the raw document the way an experienced AP clerk would - tone,
pressure tactics, odd payment instructions - which regexes can't do well.
A keyword heuristic is the offline fallback.
"""

from __future__ import annotations

import re
from typing import Optional

from ..llm import LLMClient, LLMError
from ..models import Finding, Invoice, RiskAssessment, Severity, SourceDocument

SYSTEM = """You are a fraud analyst on Acme Corp's accounts-payable team. Assess the risk that this invoice is
fraudulent or a payment-diversion attempt. Look for: pressure/urgency language, unusual payment instructions
(wire transfer, gift cards, crypto, new bank details), impossible or past due dates, vendors not in the master,
vague or fictitious products, mismatched addresses or email domains, round-number or unusually large amounts.
Base every signal on concrete evidence from the document or findings; quote it. Do not penalise ordinary
typos or formatting mess - legitimate small vendors produce messy invoices.
risk_level: low = nothing notable; medium = needs a human eye; high = likely fraud, must not be auto-paid."""

_PATTERNS = [
    (r"\burgent\b|\bimmediately\b|asap|avoid penalt", "Pressure language: '{m}'"),
    (r"wire transfer|gift card|bitcoin|crypto|new bank|updated bank|change of bank", "Unusual payment instruction: '{m}'"),
    (r"\bfraud|\bfake|\bdummy\b|\btest\b", "Suspicious name/content: '{m}'"),
]


def screen(doc: SourceDocument, inv: Invoice, findings: list[Finding], llm: Optional[LLMClient]) -> tuple[RiskAssessment, str, Optional[dict]]:
    """Returns (assessment, method, llm_trace)."""
    if llm is not None:
        prompt = "\n".join(
            [
                "<document>",
                doc.text or "(no text)",
                "</document>",
                "",
                "Extracted record:",
                inv.model_dump_json(exclude_none=True),
                "",
                "Deterministic validation findings:",
                *([f"- [{f.severity.value}] {f.code}: {f.message}" for f in findings] or ["- none"]),
            ]
        )
        try:
            result = llm.structured(system=SYSTEM, prompt=prompt, schema=RiskAssessment, effort="medium")
            return result.output, "llm", result.trace()
        except LLMError:
            pass  # fall through to heuristic
    return heuristic_screen(doc, inv, findings), "heuristic", None


def heuristic_screen(doc: SourceDocument, inv: Invoice, findings: list[Finding]) -> RiskAssessment:
    text = f"{doc.text}\n{inv.notes or ''}\n{inv.vendor or ''}"
    signals: list[str] = []
    for pattern, label in _PATTERNS:
        m = re.search(pattern, text, re.IGNORECASE)
        if m:
            signals.append(label.format(m=m.group(0)))
    if (inv.payment_terms or "").strip().lower() in ("immediate", "due on receipt", "due immediately"):
        signals.append(f"Payment terms '{inv.payment_terms}'")
    codes = {f.code for f in findings}
    if "unparseable_due_date" in codes:
        signals.append(f"Due date given as '{inv.due_date}'")
    if "zero_stock_item" in codes:
        signals.append("Bills for an item Acme has never stocked")
    if "vendor_address_mismatch" in codes:
        signals.append("Remit-to address differs from vendor master")
    if "unknown_vendor" in codes and (inv.total or 0) >= 10_000:
        signals.append(f"Unregistered vendor billing ${inv.total:,.0f}")

    level = "high" if len(signals) >= 3 else "medium" if signals else "low"
    rationale = "No fraud indicators found." if not signals else f"{len(signals)} indicator(s): " + "; ".join(signals)
    return RiskAssessment(risk_level=level, signals=signals, rationale=rationale)


def risk_finding(risk: RiskAssessment) -> Optional[Finding]:
    if risk.risk_level == "low":
        return None
    return Finding(
        code=f"fraud_risk_{risk.risk_level}",
        severity=Severity.WARNING,
        category="fraud",
        message=f"Fraud screen: {risk.risk_level} risk. {risk.rationale}",
        evidence={"signals": risk.signals},
    )

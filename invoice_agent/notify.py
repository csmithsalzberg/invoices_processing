"""Vendor communication agent: when an invoice is rejected, draft the email
asking the vendor for a corrected invoice - the step that, done by hand, is a
big part of the 5-day cycle time.

Suspected fraud is deliberately NOT answered (don't tip off an attacker);
it goes to internal escalation instead.
"""

from __future__ import annotations

from typing import Optional

from .llm import LLMClient, LLMError
from .models import Decision, Finding, Invoice, Severity, VendorNotice

NO_CONTACT = {"prompt_injection_attempt", "fraud_risk_high", "zero_stock_item"}

SYSTEM = """You write accounts-payable emails for Acme Corp to vendors whose invoice was rejected.
Be courteous, specific and brief. For each problem, state what is wrong in plain language and exactly what a
corrected invoice must contain. Never mention internal fraud scoring, policies, AI, or approval thresholds.
Do not promise payment. Sign off as 'Acme Corp Accounts Payable'."""

# Vendor-friendly phrasing for internal finding codes.
ASK = {
    "quantity_exceeds_stock": "The billed quantity is more than we have on record for this order. Please confirm the delivered quantity and reissue.",
    "unknown_item": "We could not match this item to our catalog. Please reference our item code or the purchase order line.",
    "total_mismatch": "The invoice total does not equal the subtotal plus tax and charges. Please correct the arithmetic.",
    "subtotal_mismatch": "The line items do not add up to the stated subtotal. Please correct the arithmetic.",
    "line_amount_mismatch": "A line amount does not equal quantity times unit price.",
    "missing_vendor": "The invoice does not show your company name.",
    "invalid_quantity": "A line has a zero or negative quantity. If this is a credit, please issue a separate credit memo.",
    "non_positive_total": "The total is zero or negative. Credits should be issued as a credit memo.",
    "missing_invoice_number": "The invoice has no invoice number.",
    "duplicate_invoice": "We have already received this invoice and processed it, so no further action is needed and it will not be paid twice.",
    "previously_rejected": "This invoice was previously returned for correction and was resubmitted unchanged.",
    "unsupported_currency": "We can only pay in USD, EUR, GBP or CAD. Please reissue in one of these currencies.",
    "vendor_inactive": "Your vendor account is not currently active with us. Please contact our procurement team.",
}


def should_notify(inv: Invoice, findings: list[Finding]) -> bool:
    codes = {f.code for f in findings}
    return bool((inv.vendor or "").strip()) and not (codes & NO_CONTACT)


def draft_vendor_notice(inv: Invoice, findings: list[Finding], decision: Decision, llm: Optional[LLMClient]) -> tuple[Optional[VendorNotice], str, Optional[dict]]:
    if not should_notify(inv, findings):
        return None, "suppressed", None
    errors = [f for f in findings if f.severity == Severity.ERROR]
    if llm is not None:
        prompt = "\n".join(
            [
                f"Vendor: {inv.vendor}  Invoice: {inv.invoice_number}  Total: {inv.total} {inv.currency}  Dated: {inv.invoice_date}",
                "Problems found (internal wording - rephrase for the vendor):",
                *[f"- {f.code}: {f.message}" for f in errors],
            ]
        )
        try:
            res = llm.structured(system=SYSTEM, prompt=prompt, schema=VendorNotice, effort="low")
            return res.output, "llm", res.trace()
        except LLMError:
            pass
    return template_notice(inv, errors), "template", None


def template_notice(inv: Invoice, errors: list[Finding]) -> VendorNotice:
    grouped: dict[str, list[str]] = {}
    for f in errors:  # one request per problem type, specifics listed under it
        details = grouped.setdefault(f.code, [])
        if f.category in ("arithmetic", "inventory", "integrity") and f.message not in details:
            details.append(f.message)
    bullets = []
    for code, details in grouped.items():
        bullets.append(f"- {ASK.get(code, details[0] if details else code)}")
        bullets += [f"    • {d}" for d in details if d != ASK.get(code)]
    only_duplicate = set(grouped) <= {"duplicate_invoice"}
    body = [f"Hello {inv.vendor} team,", ""]
    if only_duplicate:
        body += [f"Thank you for invoice {inv.invoice_number}. " + ASK["duplicate_invoice"]]
    else:
        opener = f"Thank you for invoice {inv.invoice_number} dated {inv.invoice_date or 'n/a'} ({inv.total:,.2f} {inv.currency})." if inv.total is not None else f"Thank you for invoice {inv.invoice_number}."
        body += [opener, "We are unable to process it as submitted:", "", *bullets, "",
                 "Please send a corrected invoice (you may keep the same invoice number with a revision marker) and we will process it promptly."]
    body += ["", "Kind regards,", "Acme Corp Accounts Payable"]
    subject = f"Invoice {inv.invoice_number}: " + ("already received" if only_duplicate else "correction needed")
    return VendorNotice(subject=subject, body="\n".join(body))

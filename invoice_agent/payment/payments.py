"""Payment stage: the mock banking API plus an idempotent wrapper around it."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from .. import db
from ..models import Invoice, PaymentResult
from ..validation.checks import vendor_key

log = logging.getLogger("invoice_agent.payment")


def mock_payment(vendor: str, amount: float) -> dict:
    """Mock banking API from the case brief (prints replaced by logging so the
    CLI output stays clean)."""
    log.info(json.dumps({"stage": "payment", "event": "bank_api_called", "data": {"vendor": vendor, "amount": amount}}))
    return {"status": "success"}


def idempotency_key(inv: Invoice) -> str:
    return f"{vendor_key(inv.vendor or '')}|{inv.invoice_number}|{inv.revision or 'R0'}"


def execute_payment(db_path: Path, inv: Invoice) -> PaymentResult:
    """Pay at most once per (vendor, invoice number, revision).

    The ledger row is claimed *before* calling the bank so a crash or retry
    can never produce a second payment.
    """
    key = idempotency_key(inv)
    amount = round(inv.total or 0, 2)
    vendor = inv.vendor or ""
    payment_id = db.insert_payment(db_path, key, inv.invoice_number or "", vendor, amount, inv.currency, "pending")
    if payment_id is None:
        return PaymentResult(status="skipped_duplicate", vendor=vendor, amount=amount, currency=inv.currency, message=f"Payment {key} already exists - not paying twice.")
    try:
        response = mock_payment(vendor, amount)
    except Exception as exc:  # bank errors must not crash the pipeline
        _set_status(db_path, payment_id, "failed")
        return PaymentResult(status="failed", payment_id=payment_id, vendor=vendor, amount=amount, currency=inv.currency, message=str(exc))
    status = "success" if response.get("status") == "success" else "failed"
    _set_status(db_path, payment_id, status)
    return PaymentResult(status=status, payment_id=payment_id, vendor=vendor, amount=amount, currency=inv.currency, message=f"Bank response: {response}")


def _set_status(db_path: Path, payment_id: int, status: str) -> None:
    with db.connect(db_path) as conn:
        conn.execute("UPDATE payments SET status = ? WHERE id = ?", (status, payment_id))

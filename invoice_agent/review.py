"""Human-in-the-loop: resolve invoices the agents escalated."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional

from . import db
from .config import Settings
from .models import Invoice
from .payment.payments import execute_payment


class ReviewError(ValueError):
    pass


def resolve_review(settings: Settings, invoice_id: int, approve: bool, reviewer: str, note: str = "") -> dict:
    row = db.get_invoice(settings.db_path, invoice_id)
    if row is None:
        raise ReviewError(f"No invoice with id {invoice_id}")
    if row["status"] != "NEEDS_HUMAN_REVIEW":
        raise ReviewError(f"Invoice {invoice_id} is {row['status']}, not awaiting review")
    if not reviewer.strip():
        raise ReviewError("A reviewer name is required for the audit trail")

    payment: Optional[dict] = None
    if approve:
        inv = Invoice.model_validate_json(row["extracted_json"])
        result = execute_payment(settings.db_path, inv, settings.today())
        payment = result.model_dump()
        status = {"success": "PAID", "skipped_duplicate": "REJECTED", "nothing_due": "PAID"}.get(result.status, "FAILED")
        if result.status in ("skipped_duplicate", "nothing_due") or result.previously_settled:
            note = f"{note} [{result.message if result.status != 'success' else result.schedule_reason}]".strip()
    else:
        status = "REJECTED"

    db.update_invoice_status(settings.db_path, invoice_id, status, reviewer, note)
    db.write_events(
        settings.db_path,
        row["run_id"],
        [{"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "stage": "human_review", "event": "approved" if approve else "rejected", "data": {"reviewer": reviewer, "note": note, "status": status, "payment": payment}}],
    )
    return {"invoice_id": invoice_id, "invoice_number": row["invoice_number"], "status": status, "payment": payment}

from __future__ import annotations

import pytest

from invoice_agent import db
from invoice_agent.graph import build_graph, process_invoice
from invoice_agent.ingestion.loaders import load_document
from invoice_agent.ingestion.parsers import map_structured
from invoice_agent.payment.payments import execute_payment
from invoice_agent.review import ReviewError, resolve_review

from .conftest import INVOICES


def test_payment_is_idempotent(settings):
    doc = load_document(INVOICES / "invoice_1004.json")
    inv = map_structured(doc.format, doc.structured)
    assert execute_payment(settings.db_path, inv).status == "success"
    assert execute_payment(settings.db_path, inv).status == "skipped_duplicate"
    assert len(db.list_payments(settings.db_path)) == 1


def test_human_review_approve_pays_once(settings):
    graph = build_graph(settings, None)
    process_invoice(INVOICES / "invoice_1004.json", settings, None, graph=graph)
    r = process_invoice(INVOICES / "invoice_1004_revised.json", settings, None, graph=graph)
    assert r["status"] == "NEEDS_HUMAN_REVIEW"
    row = db.list_invoices(settings.db_path, "NEEDS_HUMAN_REVIEW")[0]

    with pytest.raises(ReviewError, match="reviewer"):
        resolve_review(settings, row["id"], approve=True, reviewer="")
    out = resolve_review(settings, row["id"], approve=True, reviewer="J. Doe", note="PO amendment verified")
    assert out["status"] == "PAID"
    assert len(db.list_payments(settings.db_path)) == 2  # original R0 + revision R1
    with pytest.raises(ReviewError, match="not awaiting review"):
        resolve_review(settings, row["id"], approve=True, reviewer="J. Doe")


def test_missing_file_fails_gracefully(settings):
    r = process_invoice(INVOICES / "does_not_exist.pdf", settings, None)
    assert r["status"] == "FAILED" and "not found" in r["error"]

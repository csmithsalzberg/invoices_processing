"""Acceptance spec: every sample invoice, processed as one batch in filename
order (offline mode), lands in the expected status for the expected reasons.

Order matters: duplicates/revisions are detected against invoices processed
earlier in the same ledger.
"""

from __future__ import annotations

import pytest

from invoice_agent.graph import build_graph, process_invoice

from .conftest import INVOICES

EXPECTED = {
    # file: (status, codes that must be present)
    "invoice_1001.txt": ("PAID", set()),
    "invoice_1002.txt": ("REJECTED", {"quantity_exceeds_stock", "due_on_issue_date"}),
    "invoice_1003.txt": ("REJECTED", {"zero_stock_item", "unknown_vendor", "unparseable_due_date", "fraud_risk_high"}),
    "invoice_1004.json": ("PAID", set()),
    "invoice_1004_revised.json": ("NEEDS_HUMAN_REVIEW", {"revision_of_processed_invoice"}),
    "invoice_1005.json": ("REJECTED", {"quantity_exceeds_stock", "vendor_address_mismatch"}),
    "invoice_1006.csv": ("PAID", set()),
    "invoice_1007.csv": ("REJECTED", {"quantity_exceeds_stock", "total_mismatch"}),  # $110 under-billed - not in the case README
    "invoice_1008.txt": ("REJECTED", {"unknown_item", "unknown_vendor"}),
    "invoice_1009.json": ("REJECTED", {"missing_vendor", "invalid_quantity", "non_positive_total", "missing_due_date"}),
    "invoice_1010.txt": ("PAID", {"price_above_catalog"}),  # rush premium documented on the invoice
    "invoice_1011.pdf": ("PAID", set()),
    "invoice_1011.txt": ("REJECTED", {"duplicate_invoice"}),  # same invoice as the PDF -> no double payment
    "invoice_1012.pdf": ("PAID", {"extraction_corrections", "vendor_name_variant", "item_name_normalized"}),
    "invoice_1012.txt": ("REJECTED", {"duplicate_invoice"}),
    "invoice_1013.json": ("REJECTED", {"quantity_exceeds_stock", "total_mismatch"}),  # aggregate qty + $50 overcharge
    "invoice_1013.pdf": ("REJECTED", {"previously_rejected"}),
    "invoice_1014.xml": ("PAID", {"foreign_currency"}),
    "invoice_1015.csv": ("PAID", set()),
    "invoice_1016.json": ("REJECTED", {"unknown_item"}),
}


@pytest.fixture(scope="module")
def batch_results(tmp_path_factory):
    import dataclasses

    from invoice_agent import db
    from invoice_agent.config import Settings

    tmp = tmp_path_factory.mktemp("golden")
    settings = dataclasses.replace(Settings(), db_path=tmp / "g.db", runs_dir=tmp / "runs", log_path=tmp / "l.jsonl")
    db.init_db(settings.db_path, reset=True)
    graph = build_graph(settings, None)
    files = sorted(p for p in INVOICES.iterdir() if p.name.startswith("invoice_"))
    return {p.name: process_invoice(p, settings, None, graph=graph) for p in files}, settings


def test_every_sample_file_is_covered(batch_results):
    results, _ = batch_results
    assert set(results) == set(EXPECTED)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_outcome(batch_results, name):
    results, _ = batch_results
    r = results[name]
    status, codes = EXPECTED[name]
    found = {f["code"] for f in r["findings"]}
    assert r["status"] == status, (r["status"], r["decision"])
    assert codes <= found, f"missing {codes - found}; got {found}"


def test_paid_invoices_have_exactly_one_payment_each(batch_results):
    from invoice_agent import db

    results, settings = batch_results
    payments = db.list_payments(settings.db_path)
    paid = [r for r in results.values() if r["status"] == "PAID"]
    assert len(payments) == len(paid)
    assert len({p["idempotency_key"] for p in payments}) == len(payments)


def test_clean_invoices_have_no_warnings(batch_results):
    results, _ = batch_results
    for name in ("invoice_1001.txt", "invoice_1004.json", "invoice_1006.csv", "invoice_1011.pdf", "invoice_1015.csv"):
        assert not [f for f in results[name]["findings"] if f["severity"] != "info"], name


def test_audit_trail_is_persisted(batch_results):
    from invoice_agent import db

    results, settings = batch_results
    r = results["invoice_1010.txt"]
    stages = {e["stage"] for e in db.get_events(settings.db_path, r["run_id"])}
    assert {"ingest", "validate", "approve", "payment"} <= stages
    assert (settings.runs_dir / f"{r['run_id']}.json").exists()

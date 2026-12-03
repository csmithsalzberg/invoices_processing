"""Acceptance spec: every bundled invoice, processed suite-by-suite as one
batch in filename order (offline), lands in the expected status for the
expected reasons. Expectations live in invoice_agent/expectations.py and are
shared with the eval harness (`python main.py --eval`)."""

from __future__ import annotations

import dataclasses

import pytest

from invoice_agent import db
from invoice_agent.config import Settings
from invoice_agent.expectations import EVAL_AS_OF, EXPECTED, SUITES
from invoice_agent.graph import build_graph, process_invoice


def _run_suite(suite: str, tmp) -> tuple[dict, Settings]:
    settings = dataclasses.replace(Settings(), db_path=tmp / "g.db", runs_dir=tmp / "runs", log_path=tmp / "l.jsonl", as_of=EVAL_AS_OF)
    db.init_db(settings.db_path, reset=True)
    graph = build_graph(settings, None)
    files = sorted(p for p in SUITES[suite].iterdir() if p.is_file() and not p.name.endswith(".py"))
    return {p.name: process_invoice(p, settings, None, graph=graph) for p in files}, settings


@pytest.fixture(scope="module")
def suites(tmp_path_factory):
    return {s: _run_suite(s, tmp_path_factory.mktemp(s)) for s in EXPECTED}


CASES = [(s, f) for s in EXPECTED for f in sorted(EXPECTED[s])]


@pytest.mark.parametrize("suite", list(EXPECTED))
def test_every_bundled_file_is_covered(suites, suite):
    results, _ = suites[suite]
    assert set(results) == set(EXPECTED[suite])


@pytest.mark.parametrize("suite,name", CASES, ids=[f for _, f in CASES])
def test_outcome(suites, suite, name):
    results, _ = suites[suite]
    r = results[name]
    status, codes = EXPECTED[suite][name]
    found = {f["code"] for f in r["findings"]}
    assert r["status"] == status, (r["status"], r["decision"])
    assert codes <= found, f"missing {codes - found}; got {found}"


@pytest.mark.parametrize("suite", list(EXPECTED))
def test_paid_invoices_have_exactly_one_payment_each(suites, suite):
    results, settings = suites[suite]
    payments = db.list_payments(settings.db_path)
    assert len(payments) == sum(r["status"] == "PAID" for r in results.values())
    assert len({p["idempotency_key"] for p in payments}) == len(payments)


def test_clean_invoices_have_no_warnings(suites):
    results, _ = suites["samples"]
    for name in ("invoice_1001.txt", "invoice_1004.json", "invoice_1006.csv", "invoice_1011.pdf", "invoice_1015.csv"):
        assert not [f for f in results[name]["findings"] if f["severity"] != "info"], name


def test_audit_trail_is_persisted(suites):
    results, settings = suites["samples"]
    r = results["invoice_1010.txt"]
    stages = {e["stage"] for e in db.get_events(settings.db_path, r["run_id"])}
    assert {"ingest", "validate", "approve", "payment"} <= stages
    assert (settings.runs_dir / f"{r['run_id']}.json").exists()


def test_rejections_get_vendor_notices_except_suspected_fraud(suites):
    results, _ = suites["samples"]
    assert results["invoice_1013.json"]["vendor_notice"] and "arithmetic" in results["invoice_1013.json"]["vendor_notice"]["body"]
    assert results["invoice_1011.txt"]["vendor_notice"]["subject"].endswith("already received")
    assert results["invoice_1003.txt"]["vendor_notice"] is None  # never tip off a fraudster
    assert results["invoice_1009.json"]["vendor_notice"] is None  # no vendor to write to
    adv, _ = suites["adversarial"]
    assert adv["extra_02_prompt_injection.json"]["vendor_notice"] is None


def test_early_payment_discount_is_captured(suites):
    results, _ = suites["adversarial"]
    p = results["extra_06_early_pay_discount.json"]["payment"]
    assert p["discount_amount"] == 96.30 and p["amount"] == 4718.70 and p["scheduled_for"] == "2026-12-08"
    assert results["extra_03_split_part1.csv"]["payment"]["scheduled_for"] == "2026-12-20"  # held to due date

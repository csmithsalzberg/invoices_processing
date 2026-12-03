from __future__ import annotations

from invoice_agent.config import ApprovalPolicy
from invoice_agent.models import Invoice, LineItem
from invoice_agent.validation.checks import (
    ValidationContext,
    check_arithmetic,
    check_dates,
    check_duplicates,
    check_inventory,
    check_pricing,
    check_vendor,
    content_hash,
    item_key,
    resolve_vendor,
)

INVENTORY = {
    "WidgetA": {"item": "WidgetA", "stock": 15, "unit_price": 250.0},
    "WidgetB": {"item": "WidgetB", "stock": 10, "unit_price": 500.0},
    "FakeItem": {"item": "FakeItem", "stock": 0, "unit_price": None},
}
VENDORS = {"QuickShip Distributors": {"address": None, "status": "active"}, "Atlas Industrial Supply": {"address": "500 Commerce Blvd, Detroit, MI 48201", "status": "active"}}


def ctx(prior=None) -> ValidationContext:
    return ValidationContext(INVENTORY, VENDORS, prior or [], {"USD": 1.0, "EUR": 1.08}, ApprovalPolicy())


def inv(**kw) -> Invoice:
    base = dict(invoice_number="INV-1", vendor="Atlas Industrial Supply", invoice_date="2026-01-01", due_date="2026-01-31", payment_terms="Net 30", line_items=[LineItem(item="WidgetA", quantity=1, unit_price=250)], total=250)
    return Invoice(**{**base, **kw})


def codes(findings):
    return {f.code for f in findings}


def test_item_names_normalise_but_never_fuzzy_match():
    assert item_key("Widget A") == item_key("widget-a") == item_key("WidgetA (rush order)") == "widgeta"
    found = check_inventory(inv(line_items=[LineItem(item="WidgetC", quantity=1, unit_price=1)]), ctx())
    assert "unknown_item" in codes(found)  # WidgetC is one letter from WidgetA - must NOT match


def test_stock_is_checked_on_the_aggregate_across_lines():
    lines = [LineItem(item="WidgetA", quantity=10, unit_price=250), LineItem(item="Widget A", quantity=6, unit_price=250)]
    found = check_inventory(inv(line_items=lines), ctx())
    exceed = [f for f in found if f.code == "quantity_exceeds_stock"]
    assert exceed and exceed[0].evidence["billed"] == 16


def test_zero_stock_item_is_an_error():
    assert "zero_stock_item" in codes(check_inventory(inv(line_items=[LineItem(item="FakeItem", quantity=1, unit_price=1)]), ctx()))


def test_total_mismatch_reports_direction_and_amount():
    found = check_arithmetic(inv(subtotal=250, tax_amount=0, total=300), ctx())
    f = next(f for f in found if f.code == "total_mismatch")
    assert f.evidence["difference"] == 50 and "overcharge" in f.message


def test_dates():
    assert "unparseable_due_date" in codes(check_dates(inv(due_date="yesterday"), ctx()))
    assert "due_before_invoice_date" in codes(check_dates(inv(due_date="2025-12-01"), ctx()))
    assert "missing_due_date" in codes(check_dates(inv(due_date=None), ctx()))


def test_price_variance_uses_fx():
    eur = inv(currency="EUR", line_items=[LineItem(item="WidgetA", quantity=1, unit_price=300)])  # 324 USD = +30%
    assert "price_above_catalog" in codes(check_pricing(eur, ctx()))
    ok = inv(currency="EUR", line_items=[LineItem(item="WidgetA", quantity=1, unit_price=225)])  # 243 USD
    assert not check_pricing(ok, ctx())


def test_vendor_typo_matches_master_but_unknown_vendor_warns():
    master, score = resolve_vendor("QuickShip Distributers", VENDORS)
    assert master == "QuickShip Distributors" and score < 1
    assert "unknown_vendor" in codes(check_vendor(inv(vendor="Fraudster LLC"), ctx()))


def test_address_mismatch_is_flagged():
    found = check_vendor(inv(vendor_address="1600 Pennsylvania Ave, Washington, DC"), ctx())
    assert "vendor_address_mismatch" in codes(found)


def test_duplicate_vs_revision():
    original = inv()
    prior = [{"run_id": "r1", "status": "PAID", "content_hash": content_hash(original), "source_path": "a.pdf", "total": 250}]
    assert "duplicate_invoice" in codes(check_duplicates(original, ctx(prior)))
    revised = inv(revision="R1", total=500, line_items=[LineItem(item="WidgetA", quantity=2, unit_price=250)])
    assert "revision_of_processed_invoice" in codes(check_duplicates(revised, ctx(prior)))
    rejected = [{**prior[0], "status": "REJECTED"}]
    assert "resubmission_after_rejection" in codes(check_duplicates(revised, ctx(rejected)))


def test_content_hash_ignores_format_differences():
    a = inv(subtotal=250, payment_terms="Net 30")
    b = inv(subtotal=None, payment_terms=None, line_items=[LineItem(item="Widget A", quantity=1.0, unit_price=250.0, amount=250)])
    assert content_hash(a) == content_hash(b)

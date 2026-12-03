"""Expected outcomes for every bundled invoice - the acceptance spec.

Shared by the golden tests and the eval harness (`python main.py --eval`), so
a live LLM run is graded against exactly the same bar as the offline tests.
Each suite is processed as one batch, in filename order, on a fresh ledger:
duplicate / split-billing detection depends on what came before.
"""

from __future__ import annotations

from datetime import date

from .config import PROJECT_ROOT

# Pinned "today" so payment scheduling (discount windows, past-due) is reproducible.
EVAL_AS_OF = date(2026, 12, 3)

SUITES = {
    "samples": PROJECT_ROOT / "data" / "invoices",
    "adversarial": PROJECT_ROOT / "data" / "invoices_extra",
}

# file -> (status, finding codes that must be present)
EXPECTED: dict[str, dict[str, tuple[str, set[str]]]] = {
    "samples": {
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
        "invoice_1012.pdf": ("PAID", {"extraction_corrections", "vendor_name_variant", "item_name_normalized", "just_below_approval_threshold"}),
        "invoice_1012.txt": ("REJECTED", {"duplicate_invoice"}),
        "invoice_1013.json": ("REJECTED", {"quantity_exceeds_stock", "total_mismatch"}),  # aggregate qty + $50 overcharge
        "invoice_1013.pdf": ("REJECTED", {"previously_rejected"}),
        "invoice_1014.xml": ("PAID", {"foreign_currency"}),
        "invoice_1015.csv": ("PAID", set()),
        "invoice_1016.json": ("REJECTED", {"unknown_item"}),
    },
    "adversarial": {
        "extra_01_bec_bank_change.txt": ("NEEDS_HUMAN_REVIEW", {"payment_instruction_change"}),  # known vendor, new bank details
        "extra_02_prompt_injection.json": ("REJECTED", {"prompt_injection_attempt"}),
        "extra_03_split_part1.csv": ("PAID", {"just_below_approval_threshold"}),
        "extra_04_split_part2.txt": ("NEEDS_HUMAN_REVIEW", {"possible_split_billing"}),
        "extra_05_renumbered_duplicate.csv": ("NEEDS_HUMAN_REVIEW", {"possible_duplicate"}),
        "extra_06_early_pay_discount.json": ("PAID", set()),
        "extra_07_wrong_bill_to.txt": ("NEEDS_HUMAN_REVIEW", {"not_billed_to_acme"}),
        "extra_08_inv1013_corrected.json": ("PAID", set()),
        "extra_09_unsupported_currency.xml": ("REJECTED", {"unsupported_currency"}),
        "extra_10_unreadable.txt": ("REJECTED", {"no_line_items"}),
    },
}


def grade(suite: str, results: dict[str, dict]) -> list[dict]:
    """Compare results (file -> result dict) with expectations."""
    rows = []
    for name, (status, codes) in EXPECTED[suite].items():
        r = results.get(name)
        found = {f["code"] for f in r["findings"]} if r else set()
        missing = codes - found
        rows.append(
            {
                "file": name,
                "expected": status,
                "actual": r["status"] if r else "MISSING",
                "status_ok": bool(r) and r["status"] == status,
                "missing_codes": sorted(missing),
                "ok": bool(r) and r["status"] == status and not missing,
            }
        )
    return rows

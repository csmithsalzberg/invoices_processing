"""Deterministic validation checks.

Every check is a pure function of (invoice, context) -> findings so it can be
unit-tested in isolation. The LLM never decides whether arithmetic is right or
whether stock is available - this code does.
"""

from __future__ import annotations

import difflib
import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Callable, Optional

from ..config import ApprovalPolicy
from ..models import Finding, Invoice, Severity

E, W, I = Severity.ERROR, Severity.WARNING, Severity.INFO
TOL = 0.02


@dataclass
class ValidationContext:
    inventory: dict[str, dict]  # item -> {stock, unit_price, ...}
    vendors: dict[str, dict]  # name -> {address, status}
    prior_invoices: list[dict]  # ledger rows with the same invoice number
    fx_to_usd: dict[str, float]
    policy: ApprovalPolicy = field(default_factory=ApprovalPolicy)
    ledger: list[dict] = field(default_factory=list)  # all prior ledger rows (for cross-invoice controls)

    def same_vendor_history(self, inv: Invoice) -> list[tuple[dict, Invoice]]:
        """Prior invoices from the same vendor, with a *different* invoice number."""
        key = vendor_key(inv.vendor or "")
        out = []
        for row in self.ledger:
            if not key or vendor_key(row.get("vendor") or "") != key or row.get("invoice_number") == inv.invoice_number:
                continue
            try:
                out.append((row, Invoice.model_validate_json(row["extracted_json"])))
            except ValueError:
                continue
        return out


# --------------------------------------------------------------------------- #
# Normalisation helpers
# --------------------------------------------------------------------------- #


def item_key(name: str) -> str:
    """'Widget A' / 'widget-a' / 'WidgetA (rush)' -> 'widgeta'.

    Exact match on the normalised key only - NO fuzzy matching: 'WidgetC' is
    one character from 'WidgetA' and must stay an unknown item.
    """
    name = re.sub(r"\([^)]*\)", "", name)
    return re.sub(r"[^a-z0-9]", "", name.lower())


def resolve_sku(name: str, inventory: dict[str, dict]) -> Optional[str]:
    by_key = {item_key(k): k for k in inventory}
    return by_key.get(item_key(name))


def vendor_key(name: str) -> str:
    name = re.sub(r"\([^)]*\)", "", name.lower())
    name = re.sub(r"\b(inc|llc|ltd|co|corp|corporation|company|limited)\b\.?", "", name)
    return re.sub(r"[^a-z0-9]", "", name)


def resolve_vendor(name: str, vendors: dict[str, dict]) -> tuple[Optional[str], float]:
    """Exact (normalised) match, else fuzzy match >= 0.85 (catches typos like
    'Distributers'). Returns (master name, similarity)."""
    keys = {vendor_key(v): v for v in vendors}
    k = vendor_key(name)
    if k in keys:
        return keys[k], 1.0
    best = difflib.get_close_matches(k, keys.keys(), n=1, cutoff=0.85)
    if best:
        return keys[best[0]], difflib.SequenceMatcher(None, k, best[0]).ratio()
    return None, 0.0


def parse_iso(s: Optional[str]) -> Optional[date]:
    if not s:
        return None
    try:
        return date.fromisoformat(s)
    except ValueError:
        return None


def content_hash(inv: Invoice, include_number: bool = True) -> str:
    """Format-independent fingerprint: the same invoice as .txt and .pdf hashes the same.
    With include_number=False it detects the same bill re-sent under a new number."""
    payload = {
        "vendor": vendor_key(inv.vendor or ""),
        "number": inv.invoice_number if include_number else None,
        "items": sorted((item_key(li.item), li.quantity, li.unit_price) for li in inv.line_items),
        "total": round(inv.total or 0, 2),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def total_usd(inv: Invoice, fx: dict[str, float]) -> Optional[float]:
    if inv.total is None:
        return None
    rate = fx.get((inv.currency or "USD").upper())
    return round(inv.total * rate, 2) if rate else None


# --------------------------------------------------------------------------- #
# Checks
# --------------------------------------------------------------------------- #


def check_integrity(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    f: list[Finding] = []
    if not inv.invoice_number:
        f.append(Finding(code="missing_invoice_number", severity=E, category="integrity", message="Invoice number is missing."))
    if not (inv.vendor or "").strip():
        f.append(Finding(code="missing_vendor", severity=E, category="integrity", message="Vendor name is missing - cannot determine who to pay."))
    if not inv.line_items:
        f.append(Finding(code="no_line_items", severity=E, category="integrity", message="No line items found on the invoice."))
    if inv.total is None:
        f.append(Finding(code="missing_total", severity=E, category="integrity", message="Invoice total is missing."))
    elif inv.total <= 0:
        f.append(Finding(code="non_positive_total", severity=E, category="integrity", message=f"Invoice total is {inv.total:,.2f}; a payable invoice must be positive.", evidence={"total": inv.total}))
    for li in inv.line_items:
        if li.quantity is None:
            f.append(Finding(code="missing_quantity", severity=E, category="integrity", message=f"{li.item}: quantity is missing.", evidence={"item": li.item}))
        elif li.quantity <= 0:
            f.append(Finding(code="invalid_quantity", severity=E, category="integrity", message=f"{li.item}: quantity {li.quantity:g} is not positive (data integrity issue).", evidence={"item": li.item, "quantity": li.quantity}))
        elif li.quantity != int(li.quantity):
            f.append(Finding(code="fractional_quantity", severity=W, category="integrity", message=f"{li.item}: fractional quantity {li.quantity:g}.", evidence={"item": li.item}))
        if li.unit_price is None:
            f.append(Finding(code="missing_unit_price", severity=W, category="integrity", message=f"{li.item}: unit price is missing.", evidence={"item": li.item}))
        elif li.unit_price < 0:
            f.append(Finding(code="negative_unit_price", severity=E, category="integrity", message=f"{li.item}: negative unit price {li.unit_price:,.2f}.", evidence={"item": li.item}))
    return f


def check_dates(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    f: list[Finding] = []
    issued, due = parse_iso(inv.invoice_date), parse_iso(inv.due_date)
    if inv.invoice_date and not issued:
        f.append(Finding(code="unparseable_invoice_date", severity=W, category="dates", message=f"Invoice date '{inv.invoice_date}' is not a valid date."))
    if not inv.due_date:
        f.append(Finding(code="missing_due_date", severity=W, category="dates", message="Due date is missing."))
    elif not due:
        f.append(Finding(code="unparseable_due_date", severity=W, category="dates", message=f"Due date '{inv.due_date}' is not a real date - a common pressure tactic.", evidence={"due_date": inv.due_date}))
    if issued and due:
        if due < issued:
            f.append(Finding(code="due_before_invoice_date", severity=W, category="dates", message=f"Due date {due} is before the invoice date {issued}."))
        elif due == issued and "immediate" not in (inv.payment_terms or "").lower():
            f.append(Finding(code="due_on_issue_date", severity=W, category="dates", message=f"Due date equals invoice date ({due}) but terms say '{inv.payment_terms}'.", evidence={"terms": inv.payment_terms}))
        m = re.search(r"net\s*(\d+)", inv.payment_terms or "", re.IGNORECASE)
        if m and due != issued:
            expected = issued + timedelta(days=int(m.group(1)))
            if abs((due - expected).days) > 3:
                f.append(Finding(code="terms_mismatch", severity=I, category="dates", message=f"Terms {inv.payment_terms} imply due {expected}, invoice says {due}."))
    return f


def check_arithmetic(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    f: list[Finding] = []
    for li in inv.line_items:
        if None not in (li.quantity, li.unit_price, li.amount) and abs(li.quantity * li.unit_price - li.amount) > TOL:
            f.append(Finding(code="line_amount_mismatch", severity=E, category="arithmetic", message=f"{li.item}: {li.quantity:g} x {li.unit_price:,.2f} = {li.quantity * li.unit_price:,.2f}, invoice says {li.amount:,.2f}.", evidence={"item": li.item}))
    if not inv.line_items:
        return f
    line_sum = round(sum((li.quantity or 0) * (li.unit_price or 0) for li in inv.line_items), 2)
    if inv.subtotal is not None and abs(line_sum - inv.subtotal) > TOL:
        f.append(Finding(code="subtotal_mismatch", severity=E, category="arithmetic", message=f"Line items sum to {line_sum:,.2f} but subtotal says {inv.subtotal:,.2f}.", evidence={"computed": line_sum, "printed": inv.subtotal}))
    base = inv.subtotal if inv.subtotal is not None else line_sum
    if inv.tax_rate is not None and inv.tax_amount is not None and abs(base * inv.tax_rate - inv.tax_amount) > max(TOL, 0.01 * inv.tax_amount):
        f.append(Finding(code="tax_mismatch", severity=W, category="arithmetic", message=f"Tax {inv.tax_amount:,.2f} is not {inv.tax_rate:.0%} of {base:,.2f}.", evidence={"expected": round(base * inv.tax_rate, 2)}))
    if inv.total is not None:
        expected = round(base + (inv.tax_amount or 0) + (inv.shipping or 0), 2)
        if abs(expected - inv.total) > TOL:
            diff = inv.total - expected
            f.append(
                Finding(
                    code="total_mismatch",
                    severity=E,
                    category="arithmetic",
                    message=f"Subtotal + tax + shipping = {expected:,.2f} but invoice total is {inv.total:,.2f} ({'over' if diff > 0 else 'under'}charge of {abs(diff):,.2f}).",
                    evidence={"computed": expected, "printed": inv.total, "difference": round(diff, 2)},
                )
            )
    return f


def check_inventory(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    f: list[Finding] = []
    totals: dict[str, float] = defaultdict(float)
    for li in inv.line_items:
        sku = resolve_sku(li.item, ctx.inventory)
        if sku is None:
            f.append(Finding(code="unknown_item", severity=E, category="inventory", message=f"'{li.item}' is not in the inventory catalog.", evidence={"item": li.item}))
            continue
        if sku != li.item.strip():
            f.append(Finding(code="item_name_normalized", severity=I, category="inventory", message=f"Matched '{li.item}' to catalog item {sku}.", evidence={"item": li.item, "sku": sku}))
        if li.quantity and li.quantity > 0:
            totals[sku] += li.quantity
    for sku, qty in totals.items():
        stock = ctx.inventory[sku]["stock"]
        if stock <= 0:
            f.append(Finding(code="zero_stock_item", severity=E, category="inventory", message=f"{sku} has zero stock on record - billing for it is suspicious.", evidence={"item": sku, "billed": qty, "stock": stock}))
        elif qty > stock:
            lines = sum(1 for li in inv.line_items if resolve_sku(li.item, ctx.inventory) == sku)
            where = f" across {lines} lines" if lines > 1 else ""
            f.append(Finding(code="quantity_exceeds_stock", severity=E, category="inventory", message=f"{sku}: billed {qty:g}{where} but only {stock} on record.", evidence={"item": sku, "billed": qty, "stock": stock, "lines": lines}))
    return f


def check_pricing(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    f: list[Finding] = []
    rate = ctx.fx_to_usd.get((inv.currency or "USD").upper())
    if rate is None:
        return f
    for li in inv.line_items:
        sku = resolve_sku(li.item, ctx.inventory)
        catalog = ctx.inventory.get(sku, {}).get("unit_price") if sku else None
        if not catalog or li.unit_price is None or li.unit_price <= 0:
            continue
        usd = li.unit_price * rate
        variance = (usd - catalog) / catalog
        if variance > ctx.policy.price_variance_pct:
            f.append(
                Finding(
                    code="price_above_catalog",
                    severity=W,
                    category="pricing",
                    message=f"{li.item}{f' ({li.note})' if li.note else ''}: ${usd:,.2f}/unit is {variance:.0%} above catalog ${catalog:,.2f}.",
                    evidence={"item": sku, "unit_price_usd": round(usd, 2), "catalog": catalog, "variance": round(variance, 3), "note": li.note},
                )
            )
        elif variance < -ctx.policy.price_variance_pct:
            f.append(Finding(code="price_below_catalog", severity=I, category="pricing", message=f"{li.item}: ${usd:,.2f}/unit is {-variance:.0%} below catalog (favourable).", evidence={"item": sku}))
    return f


def check_currency(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    cur = (inv.currency or "USD").upper()
    if cur == "USD":
        return []
    rate = ctx.fx_to_usd.get(cur)
    if rate is None:
        return [Finding(code="unsupported_currency", severity=E, category="currency", message=f"No treasury rate for {cur}; cannot pay.")]
    usd = total_usd(inv, ctx.fx_to_usd)
    return [Finding(code="foreign_currency", severity=I, category="currency", message=f"Invoice in {cur}; {inv.total:,.2f} {cur} = ${usd:,.2f} at reference rate {rate}.", evidence={"currency": cur, "rate": rate, "total_usd": usd})]


def check_vendor(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    if not (inv.vendor or "").strip():
        return []  # already an integrity error
    f: list[Finding] = []
    master, score = resolve_vendor(inv.vendor, ctx.vendors)
    if master is None:
        return [Finding(code="unknown_vendor", severity=W, category="vendor", message=f"'{inv.vendor}' is not in the approved vendor master.", evidence={"vendor": inv.vendor})]
    rec = ctx.vendors[master]
    if score < 1.0:
        f.append(Finding(code="vendor_name_variant", severity=I, category="vendor", message=f"'{inv.vendor}' matched approved vendor '{master}' ({score:.0%} similar).", evidence={"vendor": inv.vendor, "master": master}))
    if rec.get("status") != "active":
        f.append(Finding(code="vendor_inactive", severity=E, category="vendor", message=f"Vendor '{master}' is {rec.get('status')}."))
    if rec.get("address") and inv.vendor_address and _addr_key(rec["address"]) != _addr_key(inv.vendor_address):
        f.append(
            Finding(
                code="vendor_address_mismatch",
                severity=W,
                category="vendor",
                message=f"Remit address '{inv.vendor_address}' differs from address on file '{rec['address']}' (possible payment-redirection fraud).",
                evidence={"invoice_address": inv.vendor_address, "address_on_file": rec["address"]},
            )
        )
    return f


def _addr_key(a: str) -> str:
    return re.sub(r"[^a-z0-9]", "", a.lower())


def check_duplicates(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    """Duplicate / revision detection against the AP ledger."""
    f: list[Finding] = []
    h = content_hash(inv)
    for prior in ctx.prior_invoices:
        if prior["status"] == "FAILED":
            continue
        same = prior["content_hash"] == h
        ev = {"prior_run": prior["run_id"], "prior_status": prior["status"], "prior_file": prior["source_path"]}
        if same and prior["status"] == "REJECTED":
            f.append(Finding(code="previously_rejected", severity=E, category="duplicate", message=f"Identical invoice was already rejected (from {_name(prior)}).", evidence=ev))
        elif same:
            f.append(Finding(code="duplicate_invoice", severity=E, category="duplicate", message=f"Duplicate of {inv.invoice_number} already processed from {_name(prior)} (status {prior['status']}). Paying it would be a double payment.", evidence=ev))
        elif prior["status"] in ("PAID", "NEEDS_HUMAN_REVIEW"):
            f.append(Finding(code="revision_of_processed_invoice", severity=W, category="duplicate", message=f"{inv.invoice_number}{' rev ' + inv.revision if inv.revision else ''} differs from a version already {prior['status'].lower().replace('_', ' ')} ({_name(prior)}, total {prior['total']}). A person must reconcile the two.", evidence=ev))
        else:
            f.append(Finding(code="resubmission_after_rejection", severity=I, category="duplicate", message=f"Corrected resubmission of a previously rejected {inv.invoice_number}.", evidence=ev))
    return f


def check_bill_to(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    if inv.bill_to and "acme" not in inv.bill_to.lower():
        return [Finding(code="not_billed_to_acme", severity=W, category="integrity", message=f"Invoice is addressed to '{inv.bill_to}', not Acme Corp - possibly misdirected or another company's bill.", evidence={"bill_to": inv.bill_to})]
    return []


def check_renumbered_duplicate(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    """Same vendor, same lines, same total - but a new invoice number. Classic
    duplicate-payment leak that number-based duplicate checks miss."""
    mine = content_hash(inv, include_number=False)
    for row, prior in ctx.same_vendor_history(inv):
        if row["status"] != "REJECTED" and content_hash(prior, include_number=False) == mine:
            return [Finding(code="possible_duplicate", severity=W, category="duplicate", message=f"Identical lines and total to {prior.invoice_number} ({row['status'].lower().replace('_', ' ')}, from {_name(row)}) but a different invoice number.", evidence={"prior_invoice": prior.invoice_number, "prior_status": row["status"]})]
    return []


def check_threshold_gaming(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    """Invoices just under the VP threshold, and split billing across invoices."""
    usd = total_usd(inv, ctx.fx_to_usd)
    thr = ctx.policy.vp_review_threshold_usd
    if usd is None or usd <= 0 or usd > thr:
        return []
    f: list[Finding] = []
    if usd >= thr * (1 - ctx.policy.near_threshold_pct):
        f.append(Finding(code="just_below_approval_threshold", severity=I, category="integrity", message=f"${usd:,.2f} is within {ctx.policy.near_threshold_pct:.0%} of the ${thr:,.0f} VP-review threshold."))
    issued = parse_iso(inv.invoice_date)
    if issued is None:
        return f
    related = []
    for row, prior in ctx.same_vendor_history(inv):
        d = parse_iso(prior.invoice_date)
        if row["status"] == "REJECTED" or d is None or row.get("total_usd") is None or row["total_usd"] > thr:
            continue
        if abs((d - issued).days) <= ctx.policy.split_billing_window_days:
            related.append((prior.invoice_number, row["total_usd"]))
    combined = usd + sum(t for _, t in related)
    if related and combined > thr:
        names = ", ".join(n or "?" for n, _ in related)
        f.append(
            Finding(
                code="possible_split_billing",
                severity=W,
                category="integrity",
                message=f"With {names} from the same vendor within {ctx.policy.split_billing_window_days} days, the combined ${combined:,.2f} exceeds the ${thr:,.0f} VP threshold that each invoice stays under.",
                evidence={"related": related, "combined_usd": round(combined, 2)},
            )
        )
    return f


def _name(prior: dict) -> str:
    return (prior.get("source_path") or "?").split("/")[-1]


CHECKS: list[Callable[[Invoice, ValidationContext], list[Finding]]] = [
    check_integrity,
    check_dates,
    check_arithmetic,
    check_inventory,
    check_pricing,
    check_currency,
    check_vendor,
    check_duplicates,
    check_renumbered_duplicate,
    check_threshold_gaming,
    check_bill_to,
]


def run_checks(inv: Invoice, ctx: ValidationContext) -> list[Finding]:
    findings: list[Finding] = []
    for check in CHECKS:
        findings.extend(check(inv, ctx))
    order = {E: 0, W: 1, I: 2}
    return sorted(findings, key=lambda x: order[x.severity])

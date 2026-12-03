"""Payment terms -> payment plan.

Expanded assumption: approved invoices are not paid the moment they are
approved. Cash stays in Acme's account until the due date, unless the vendor
offers an early-payment discount (e.g. "2/10 Net 30"), which is almost always
worth taking (2% for paying 20 days early is ~37% annualised).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Optional

from ..validation.checks import parse_iso


@dataclass(frozen=True)
class Terms:
    net_days: Optional[int] = None
    discount_pct: float = 0.0
    discount_days: Optional[int] = None


@dataclass(frozen=True)
class PaymentPlan:
    pay_on: date
    amount: float
    discount: float
    reason: str


def parse_terms(text: Optional[str]) -> Terms:
    """Understands 'Net 30', '2/10 Net 30', '2% 10 Net 30', '1.5/15, n/45', 'Immediate', 'Due on receipt'."""
    if not text:
        return Terms()
    t = text.lower()
    if any(k in t for k in ("immediate", "receipt", "upon delivery")):
        return Terms(net_days=0)
    net = re.search(r"\bn(?:et)?\s*/?\s*(\d+)", t)
    disc = re.search(r"(\d+(?:\.\d+)?)\s*%?\s*/\s*(\d+)|(\d+(?:\.\d+)?)\s*%\s+(\d+)", t)
    pct = days = None
    if disc:
        pct = float(disc.group(1) or disc.group(3)) / 100
        days = int(disc.group(2) or disc.group(4))
    return Terms(net_days=int(net.group(1)) if net else None, discount_pct=pct or 0.0, discount_days=days)


def plan_payment(total: float, invoice_date: Optional[str], due_date: Optional[str], terms_text: Optional[str], today: date) -> PaymentPlan:
    terms = parse_terms(terms_text)
    issued, due = parse_iso(invoice_date), parse_iso(due_date)
    if due is None and issued and terms.net_days is not None:
        due = issued + timedelta(days=terms.net_days)

    if terms.discount_pct and terms.discount_days is not None and issued:
        deadline = issued + timedelta(days=terms.discount_days)
        if today <= deadline:
            discount = round(total * terms.discount_pct, 2)
            return PaymentPlan(deadline, round(total - discount, 2), discount, f"Early-payment discount: {terms.discount_pct:.0%} if paid by {deadline} (saves {discount:,.2f})")
        missed = f"Discount window closed {deadline}; "
    else:
        missed = ""

    if due is None:
        return PaymentPlan(today, round(total, 2), 0.0, missed + "No usable due date - paying now")
    if due < today:
        return PaymentPlan(today, round(total, 2), 0.0, missed + f"Past due since {due} - paying immediately")
    return PaymentPlan(due, round(total, 2), 0.0, missed + f"Scheduled for the due date {due} to hold cash as long as terms allow")

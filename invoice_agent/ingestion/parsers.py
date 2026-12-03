"""Deterministic parsers.

- `map_structured`: JSON / XML / CSV dict -> Invoice (no LLM needed).
- `heuristic_text_parse`: regex parser for text/PDF invoices. Used in offline
  mode and as a fallback if the LLM is unavailable. It handles the common
  layouts in the sample set, including OCR artefacts ('2O26' -> 2026).
"""

from __future__ import annotations

import re
from typing import Any, Optional

from dateutil import parser as dateparser

from ..models import Invoice, LineItem

# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def to_float(v: Any) -> Optional[float]:
    if v is None or v == "":
        return None
    if isinstance(v, (int, float)):
        return float(v)
    s = str(v).strip().replace("$", "").replace("€", "").replace(",", "")
    s = re.sub(r"(?<=\d)[Oo]|[Oo](?=\d)", "0", s)
    try:
        return float(s)
    except ValueError:
        return None


def normalize_date(v: Any) -> Optional[str]:
    """ISO date if parseable, else the raw string (so validation can flag it)."""
    if v is None:
        return None
    s = str(v).strip()
    if not s:
        return None
    fixed = re.sub(r"(?<=\d)O|O(?=\d)", "0", s)
    try:
        return dateparser.parse(fixed, fuzzy=False).date().isoformat()
    except (ValueError, OverflowError):
        return s


def normalize_invoice_number(v: Any) -> Optional[str]:
    if v is None:
        return None
    s = str(v).strip()
    m = re.search(r"(\d{3,})", s)
    return f"INV-{m.group(1)}" if m else (s or None)


def split_qualifier(name: str) -> tuple[str, Optional[str]]:
    """'WidgetA (rush order)' -> ('WidgetA', 'rush order')."""
    m = re.match(r"^\s*(.*?)\s*\(([^)]*)\)\s*$", name)
    if m:
        return m.group(1), m.group(2)
    return name.strip(), None


# --------------------------------------------------------------------------- #
# Structured formats
# --------------------------------------------------------------------------- #


def map_structured(fmt: str, data: Any) -> Optional[Invoice]:
    """Map a parsed JSON/XML/CSV document to an Invoice. Returns None if the
    shape is unrecognised (caller then falls back to LLM extraction)."""
    if not isinstance(data, dict) or "_parse_error" in data:
        return None
    if fmt == "csv":
        return _map_csv(data)
    if fmt == "xml":
        header = data.get("header", {})
        totals = data.get("totals", {})
        items = data.get("line_items", {}).get("item", [])
        items = items if isinstance(items, list) else [items]
        data = {
            **header,
            "line_items": [{"item": i.get("name"), "quantity": i.get("quantity"), "unit_price": i.get("unit_price")} for i in items],
            **totals,
            "payment_terms": data.get("payment_terms"),
        }
    return _map_flat(data)


def _first(d: dict, *keys: str) -> Any:
    """First key present with a non-empty value (0 counts as a value)."""
    for k in keys:
        if d.get(k) not in (None, ""):
            return d[k]
    return None


def _map_flat(d: dict) -> Optional[Invoice]:
    if "line_items" not in d and "invoice_number" not in d:
        return None
    vendor = d.get("vendor")
    address = None
    if isinstance(vendor, dict):
        address = vendor.get("address")
        vendor = vendor.get("name")
    items = []
    for li in d.get("line_items") or []:
        name, qual = split_qualifier(str(li.get("item") or li.get("name") or ""))
        items.append(
            LineItem(
                item=name,
                quantity=to_float(li.get("quantity")),
                unit_price=to_float(li.get("unit_price")),
                amount=to_float(li.get("amount")),
                note=li.get("note") or qual,
            )
        )
    return Invoice(
        invoice_number=normalize_invoice_number(d.get("invoice_number")),
        revision=d.get("revision"),
        vendor=(vendor or "").strip() or None,
        vendor_address=address,
        bill_to=d.get("bill_to") or None,
        invoice_date=normalize_date(_first(d, "date", "invoice_date")),
        due_date=normalize_date(d.get("due_date")),
        currency=(d.get("currency") or "USD").upper(),
        line_items=items,
        subtotal=to_float(d.get("subtotal")),
        tax_amount=to_float(_first(d, "tax_amount", "tax")),
        tax_rate=to_float(d.get("tax_rate")),
        shipping=to_float(d.get("shipping")),
        total=to_float(d.get("total")),
        payment_terms=d.get("payment_terms") or None,
        notes=d.get("notes"),
    )


def _map_csv(d: dict) -> Optional[Invoice]:
    if d.get("_shape") == "key_value":
        flat: dict = {"line_items": []}
        current: dict = {}
        for key, val in d["pairs"]:
            k = key.lower()
            if k == "item":
                if current:
                    flat["line_items"].append(current)
                current = {"item": val}
            elif k in ("quantity", "unit_price", "amount") and current:
                current[k] = val
            else:
                flat[k] = val
        if current:
            flat["line_items"].append(current)
        return _map_flat(flat)

    header, rows = d.get("header", []), d.get("rows", [])
    col = {name: i for i, name in enumerate(header)}
    needed = {"invoice number", "vendor", "item", "qty", "unit price"}
    if not needed.issubset(col):
        return None
    flat = {"line_items": []}
    for r in rows:
        r = r + [""] * (len(header) - len(r))
        if r[col["item"]]:
            flat.setdefault("invoice_number", r[col["invoice number"]])
            flat.setdefault("vendor", r[col["vendor"]])
            flat.setdefault("date", r[col.get("date", 0)] if "date" in col else None)
            flat.setdefault("due_date", r[col["due date"]] if "due date" in col else None)
            flat["line_items"].append(
                {"item": r[col["item"]], "quantity": r[col["qty"]], "unit_price": r[col["unit price"]], "amount": r[col["line total"]] if "line total" in col else None}
            )
        else:
            # Totals rows: label in the second-to-last cell, value in the last.
            label, value = (r[-2] or "").lower(), r[-1]
            if label.startswith("subtotal"):
                flat["subtotal"] = value
            elif label.startswith("tax"):
                flat["tax_amount"] = value
                m = re.search(r"([\d.]+)\s*%", label)
                if m:
                    flat["tax_rate"] = float(m.group(1)) / 100
            elif label.startswith("total"):
                flat["total"] = value
    return _map_flat(flat)


# --------------------------------------------------------------------------- #
# Free text (offline fallback for the LLM extractor)
# --------------------------------------------------------------------------- #

_MONEY = r"\$?\s*(-?[\d,]+(?:\.\d+)?)"

_LINE_RE = re.compile(
    r"^\s*[-•*]?\s*(?P<name>[A-Za-z][A-Za-z0-9\-]*(?:\s[A-Za-z0-9\-]+)*?(?:\s*\([^)]*\))?)\s+"
    r"(?:qty:?\s*|x)?(?P<qty>-?\d+)\s+"
    r"(?:unit\s+price:\s*|@\s*)?\$(?P<price>[\d,]+(?:\.\d+)?)(?:\s*ea(?:ch)?)?"
    r"(?:\s+\$(?P<amount>-?[\d,]+\.\d{2}))?"
    r"(?:\s+(?P<note>[A-Za-z][\w ]*))?\s*$",
    re.IGNORECASE,
)


_OCR_O = r"(?<=[\d.,])O|O(?=\d)"  # letter O where a digit zero belongs


def _fix_ocr(text: str) -> tuple[str, list[str]]:
    suspects = sorted(set(re.findall(r"\S*(?:[\d.,]O|O\d)\S*", text)))
    notes = [f"OCR: read '{t}' as '{re.sub(_OCR_O, '0', t)}'" for t in suspects]
    return re.sub(_OCR_O, "0", text), notes


def _field(text: str, pattern: str) -> Optional[str]:
    m = re.search(pattern, text, re.IGNORECASE | re.MULTILINE)
    return m.group(1).strip() if m else None


def heuristic_text_parse(text: str) -> Invoice:
    text, notes = _fix_ocr(text)

    number = _field(text, r"\bINV[-\s]?(\d{3,})") or _field(text, r"\bInv(?:oice)?\s*(?:#|No\.?|Number)?\s*:?\s*#?(\d{3,})")
    vendor = (
        _field(text, r"^\s*(?:Vendor|Vndr)\s*:\s*(.+?)(?:\s{2,}|\s+Due\b.*)?$")
        or _field(text, r"^\s*FROM\s*:\s*([^@\n]+?)\s*$")
    )
    if vendor and re.fullmatch(r"\S+@\S+", vendor):
        vendor = None
    invoice_date = _field(text, r"(?<!Due\s)(?<!Due)\b(?:Date|Dt)\s*:\s*(.+?)(?:\s{2,}|$)")
    due_date = _field(text, r"\bDue(?:\s+(?:Date|Dt))?\s*:\s*(.+?)(?:\s{2,}|$)")

    items: list[LineItem] = []
    for line in text.splitlines():
        m = _LINE_RE.match(line)
        if not m or ":" in m.group("name"):
            continue
        name, qual = split_qualifier(m.group("name"))
        items.append(
            LineItem(
                item=name,
                quantity=float(m.group("qty")),
                unit_price=to_float(m.group("price")),
                amount=to_float(m.group("amount")),
                note=qual or (m.group("note") or None),
            )
        )

    total = None
    for m in re.finditer(r"\b(?:Grand\s+Total|Total(?:\s+Amount)?|Amt)\s*:\s*" + _MONEY, text, re.IGNORECASE):
        total = to_float(m.group(1))  # last one wins (grand total is printed last)

    tax_line = re.search(r"\b(?:Sales\s+)?Tax\b([^:\n]*):\s*" + _MONEY, text, re.IGNORECASE)
    tax_rate = None
    if tax_line:
        pct = re.search(r"([\d.]+)\s*%", tax_line.group(1))
        tax_rate = float(pct.group(1)) / 100 if pct else None

    currency = "EUR" if ("€" in text or re.search(r"\bEUR\b", text)) else "USD"
    email = _field(text, r"\b([\w.+-]+@[\w-]+\.[\w.]+)")

    return Invoice(
        invoice_number=normalize_invoice_number(number),
        vendor=vendor,
        vendor_email=email if email and "acme" not in email.lower() else None,
        bill_to=_field(text, r"^\s*Bill\s+To\s*:\s*(.+?)\s*$") or _field(text, r"^\s*TO\s*:\s*(.+?)\s*$"),
        invoice_date=normalize_date(invoice_date),
        due_date=normalize_date(due_date),
        currency=currency,
        line_items=items,
        subtotal=to_float(_field(text, r"\bSub\s*total\s*:\s*" + _MONEY)),
        tax_amount=to_float(tax_line.group(2)) if tax_line else None,
        tax_rate=tax_rate,
        shipping=to_float(_field(text, r"\bShipping\s*:\s*" + _MONEY)),
        total=total,
        payment_terms=_field(text, r"^\s*(?:Payment\s+|Pymnt\s+)?Terms\s*:\s*(.+)$"),
        notes=_field(text, r"^\s*Notes?\s*:\s*(.+)$"),
        extraction_notes=notes,
    )

"""SQLite persistence: inventory + vendor master data, and the AP ledger
(processed invoices, findings, payments, audit events).

Every function takes an explicit path so tests can use a temp database.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS inventory (
    item       TEXT PRIMARY KEY,
    stock      INTEGER NOT NULL,
    unit_price REAL,             -- catalog price in USD (extension of the starter schema)
    category   TEXT
);
CREATE TABLE IF NOT EXISTS vendors (
    name     TEXT PRIMARY KEY,
    address  TEXT,              -- address on file; a mismatch is a classic BEC fraud signal
    status   TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE IF NOT EXISTS invoices (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id         TEXT NOT NULL,
    invoice_number TEXT,
    revision       TEXT,
    vendor         TEXT,
    total          REAL,
    currency       TEXT,
    total_usd      REAL,
    status         TEXT NOT NULL,   -- PAID | REJECTED | NEEDS_HUMAN_REVIEW | FAILED
    route          TEXT,
    decision       TEXT,
    rationale      TEXT,
    content_hash   TEXT,            -- hash of normalised invoice content (format-independent)
    source_path    TEXT,
    extracted_json TEXT,
    result_json    TEXT,
    reviewer       TEXT,
    review_note    TEXT,
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_invoices_number ON invoices(invoice_number);
CREATE TABLE IF NOT EXISTS payments (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    idempotency_key TEXT NOT NULL UNIQUE,  -- guarantees an invoice can never be paid twice
    invoice_number  TEXT,
    vendor          TEXT,
    amount          REAL,
    currency        TEXT,
    status          TEXT,
    scheduled_for   TEXT,           -- bank value date
    discount        REAL DEFAULT 0, -- early-payment discount captured
    created_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit_events (
    id      INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id  TEXT NOT NULL,
    ts      TEXT NOT NULL,
    stage   TEXT NOT NULL,
    event   TEXT NOT NULL,
    payload TEXT
);
CREATE INDEX IF NOT EXISTS idx_audit_run ON audit_events(run_id);
"""

# Starter seed from the case README, extended with catalog prices/categories.
SEED_INVENTORY = [
    ("WidgetA", 15, 250.00, "widgets"),
    ("WidgetB", 10, 500.00, "widgets"),
    ("GadgetX", 5, 750.00, "gadgets"),
    ("FakeItem", 0, None, "unknown"),
]

# Approved vendor master. Vendors that appear on the sample invoices but are NOT
# here (Fraudster LLC, NoProd Industries, ...) are deliberately unregistered.
SEED_VENDORS = [
    ("Widgets Inc.", "100 Main St, Chicago, IL 60601"),
    ("Gadgets Co.", None),
    ("Precision Parts Ltd.", "742 Evergreen Terrace, Springfield, IL 62704"),
    ("Global Supply Chain Partners", "4100 Harbor Blvd, Long Beach, CA 90802"),
    ("Acme Industrial Supplies", None),
    ("MegaWidgets Corp", None),
    ("Consolidated Materials Group", None),
    ("Summit Manufacturing Co.", None),
    ("QuickShip Distributors", None),
    ("Atlas Industrial Supply", "500 Commerce Blvd, Detroit, MI 48201"),
    ("TechParts International", None),
    ("Reliable Components Inc.", None),
]


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@contextmanager
def connect(db_path: Path) -> Iterator[sqlite3.Connection]:
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path, reset: bool = False) -> None:
    """Create tables and seed master data. `reset=True` wipes the AP ledger too."""
    db_path = Path(db_path)
    if reset and db_path.exists():
        db_path.unlink()
    with connect(db_path) as conn:
        conn.executescript(SCHEMA)
        _migrate(conn)
        conn.executemany("INSERT OR IGNORE INTO inventory VALUES (?, ?, ?, ?)", SEED_INVENTORY)
        conn.executemany("INSERT OR IGNORE INTO vendors (name, address) VALUES (?, ?)", SEED_VENDORS)


def _migrate(conn: sqlite3.Connection) -> None:
    """Additive migrations for ledgers created by older versions."""
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(payments)")}
    for col, ddl in (("scheduled_for", "TEXT"), ("discount", "REAL DEFAULT 0")):
        if col not in cols:
            conn.execute(f"ALTER TABLE payments ADD COLUMN {col} {ddl}")


# --------------------------------------------------------------------------- #
# Master data
# --------------------------------------------------------------------------- #


def get_inventory(db_path: Path) -> dict[str, dict]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT item, stock, unit_price, category FROM inventory").fetchall()
    return {r["item"]: dict(r) for r in rows}


def get_vendors(db_path: Path) -> dict[str, dict]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT name, address, status FROM vendors").fetchall()
    return {r["name"]: dict(r) for r in rows}


# --------------------------------------------------------------------------- #
# AP ledger
# --------------------------------------------------------------------------- #


def find_prior_invoices(db_path: Path, invoice_number: str) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, run_id, invoice_number, revision, vendor, total, status, content_hash, source_path, created_at "
            "FROM invoices WHERE invoice_number = ? ORDER BY id",
            (invoice_number,),
        ).fetchall()
    return [dict(r) for r in rows]


def invoices_for_vendor(db_path: Path) -> list[dict]:
    """All ledger rows with their extracted invoice (callers filter by normalised vendor)."""
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT id, run_id, invoice_number, vendor, total_usd, status, source_path, extracted_json FROM invoices "
            "WHERE extracted_json IS NOT NULL AND status != 'FAILED' ORDER BY id"
        ).fetchall()
    return [dict(r) for r in rows]


def vendor_history(db_path: Path, vendor: str) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute(
            "SELECT invoice_number, total, currency, status, decision, created_at FROM invoices "
            "WHERE lower(vendor) = lower(?) ORDER BY id DESC LIMIT 20",
            (vendor,),
        ).fetchall()
    return [dict(r) for r in rows]


def record_invoice(db_path: Path, **fields) -> int:
    ts = now_iso()
    fields = {**fields, "created_at": ts, "updated_at": ts}
    cols = ", ".join(fields)
    marks = ", ".join("?" for _ in fields)
    with connect(db_path) as conn:
        cur = conn.execute(f"INSERT INTO invoices ({cols}) VALUES ({marks})", list(fields.values()))
        return int(cur.lastrowid)


def update_invoice_status(db_path: Path, invoice_id: int, status: str, reviewer: str, note: str) -> None:
    with connect(db_path) as conn:
        conn.execute(
            "UPDATE invoices SET status = ?, reviewer = ?, review_note = ?, updated_at = ? WHERE id = ?",
            (status, reviewer, note, now_iso(), invoice_id),
        )


def list_invoices(db_path: Path, status: Optional[str] = None) -> list[dict]:
    sql = "SELECT * FROM invoices"
    args: tuple = ()
    if status:
        sql += " WHERE status = ?"
        args = (status,)
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute(sql + " ORDER BY id", args).fetchall()]


def get_invoice(db_path: Path, invoice_id: int) -> Optional[dict]:
    with connect(db_path) as conn:
        row = conn.execute("SELECT * FROM invoices WHERE id = ?", (invoice_id,)).fetchone()
    return dict(row) if row else None


def insert_payment(
    db_path: Path, idempotency_key: str, invoice_number: str, vendor: str, amount: float, currency: str, status: str,
    scheduled_for: Optional[str] = None, discount: float = 0.0,
) -> Optional[int]:
    """Returns the payment id, or None if this idempotency key was already paid."""
    try:
        with connect(db_path) as conn:
            cur = conn.execute(
                "INSERT INTO payments (idempotency_key, invoice_number, vendor, amount, currency, status, scheduled_for, discount, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (idempotency_key, invoice_number, vendor, amount, currency, status, scheduled_for, discount, now_iso()),
            )
            return int(cur.lastrowid)
    except sqlite3.IntegrityError:
        return None


def settled_amount(db_path: Path, invoice_number: str, idempotency_prefix: str) -> float:
    """Gross amount (remitted + discount taken) already settled for this
    vendor+invoice number across all revisions."""
    with connect(db_path) as conn:
        row = conn.execute(
            "SELECT COALESCE(SUM(amount + COALESCE(discount, 0)), 0) FROM payments "
            "WHERE invoice_number = ? AND substr(idempotency_key, 1, ?) = ? AND status = 'success'",
            (invoice_number, len(idempotency_prefix), idempotency_prefix),
        ).fetchone()
    return float(row[0])


def list_payments(db_path: Path) -> list[dict]:
    with connect(db_path) as conn:
        return [dict(r) for r in conn.execute("SELECT * FROM payments ORDER BY id").fetchall()]


def write_events(db_path: Path, run_id: str, events: list[dict]) -> None:
    with connect(db_path) as conn:
        conn.executemany(
            "INSERT INTO audit_events (run_id, ts, stage, event, payload) VALUES (?, ?, ?, ?, ?)",
            [(run_id, e["ts"], e["stage"], e["event"], json.dumps(e.get("data", {}), default=str)) for e in events],
        )


def get_events(db_path: Path, run_id: str) -> list[dict]:
    with connect(db_path) as conn:
        rows = conn.execute("SELECT ts, stage, event, payload FROM audit_events WHERE run_id = ? ORDER BY id", (run_id,)).fetchall()
    return [{**dict(r), "payload": json.loads(r["payload"] or "{}")} for r in rows]

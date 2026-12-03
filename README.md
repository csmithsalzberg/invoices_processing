# Acme Invoice Agent

A multi-agent system that takes Acme Corp's invoices from **raw document to paid (or rejected) with
a full audit trail**: ingestion → validation → VP-level approval → payment. Built for the Galatiq
invoice-processing case (original brief in [`CASE_README.md`](CASE_README.md)).

```bash
uv venv .venv -p 3.10 && uv pip install -p .venv -r requirements.txt   # or: pip install -r requirements.txt
python main.py --invoice_path=data/invoices/invoice_1001.txt          # one invoice
python main.py --invoice_path=data/invoices --reset-db                # the whole sample set + KPIs
streamlit run app.py                                                  # dashboard + human review queue
```

Runs fully offline out of the box. Set `ANTHROPIC_API_KEY` to put Claude in the loop. The case
brief names Grok, but no xAI key was available, so Claude is the main engine and Grok
(`XAI_API_KEY`) is supported through the same interface.

---

## Why it matters

Acme loses **~$2M/year** to manual invoice handling, with a 30% error rate and 5-day cycle times.
On the 20 sample documents the system:

| | |
|---|---|
| **Decides 19 of 20 without a human** | 8 paid, 11 blocked, 1 escalated, with the reasoning written down |
| **Prevents 2 double payments** | INV-1011 and INV-1012 arrive as both `.txt` and `.pdf`, so naive processing pays twice |
| **Catches errors the brief doesn't mention** | INV-1013's grand total is **$50 over** subtotal + tax. INV-1007's total is **$110 under**. INV-1013 also breaks stock limits only when its 8 lines are summed per item |
| **Stops the fraud attempt** | INV-1003 (FakeItem, "due: yesterday", "URGENT… wire transfer"): blocked, fraud risk high |
| **Flags payment redirection** | INV-1005's remit-to address (1600 Pennsylvania Ave) doesn't match the vendor master |
| **Seconds, not days** | ~50 ms per invoice offline, a few seconds per LLM call when Claude is on |

Every decision cites the specific findings behind it, so the 30% error rate becomes an exception
queue a person can actually work through. Run `python main.py --invoice_path=data/invoices --reset-db`
to reproduce these numbers.

## Architecture

```mermaid
flowchart LR
    A[Ingest<br/>txt·pdf·json·csv·xml] --> B[Extract<br/>LLM structured output]
    B --> C{Self-check<br/>math & completeness}
    C -- inconsistent, retry ≤3 --> B
    C --> D[Validate<br/>deterministic checks vs SQLite]
    D --> E[Fraud screen<br/>LLM analyst]
    E --> F{Policy engine}
    F -- ERROR findings --> R[Reject + log]
    F -- revision / > $50K --> H[Human review queue]
    F -- clean < $10K --> G[VP agent<br/>single pass]
    F -- > $10K or warnings --> V[VP agent + tools] --> K[Auditor critique]
    K -- revise ≤3 rounds --> V
    K --> Z{Guardrails}
    G --> Z
    Z -- APPROVE --> P[Idempotent payment]
    Z -- REJECT --> R
    Z -- unsure / not allowed --> H
```

**Design principle: the LLM reads and reasons; code checks facts and moves money.**

| Stage | Agent / component | What the LLM does | What code guarantees |
|---|---|---|---|
| Ingestion | Extraction agent | Reads messy text/PDF into a Pydantic `Invoice` (structured output), fixes OCR artefacts (`2O26`, `$3,500.O0`) and notes each fix | Structured formats are parsed deterministically. A self-check (line math, subtotal, total) sends inconsistencies back to the LLM for a re-read and stops once a re-read confirms what's printed |
| Validation | 8 deterministic checks + fraud analyst | Judges tone and pressure tactics, unusual payment instructions, suspicious context | Integrity, dates/terms, arithmetic, inventory (summed per item, exact name matching), catalog price variance (FX-aware), currency, vendor master (fuzzy name, address mismatch), duplicates/revisions |
| Approval | Policy engine → VP drafter ⇄ auditor critic | VP drafts a decision citing findings, using tools (`lookup_inventory`, `get_vendor_profile`, `convert_to_usd`). The auditor critiques it against policy and the loop revises up to 3 times | Blocking errors never reach the LLM. Guardrails can only make a decision stricter (e.g. a high-fraud-risk APPROVE becomes human review). If the reviewer and auditor don't converge, the invoice is escalated |
| Payment | Payment step | – | `mock_payment` (from the brief) behind an idempotency key (vendor+invoice+revision) claimed before calling the bank. Rejections are logged with reasons |
| Human in the loop | Review queue (CLI + UI) | – | Named reviewer and a note are required. The decision is written to the same audit trail |

**Observability:** each run emits typed events (stage, event, data) that go to `logs/pipeline.jsonl`,
the `audit_events` table and `runs/<run_id>.json`, together with every LLM call's tokens, latency,
tool calls and request IDs.

**Resilience:** every LLM step has a deterministic fallback. If the API is down, refuses, or returns
invalid JSON, the pipeline degrades instead of failing, and the run is tagged `llm_fallback`.

## Results on the sample set

| File | Outcome | Why |
|---|---|---|
| 1001, 1004, 1006, 1015 | ✅ Paid | Clean |
| 1002 | ⛔ Rejected | 20× GadgetX vs 5 in stock. Due date equals issue date despite Net 30 |
| 1003 | ⛔ Rejected | FakeItem (0 stock), unregistered vendor, due "yesterday", high fraud risk |
| 1004_revised | 🧑‍💼 Human | Revision R1 of an invoice that was already paid. Needs reconciling |
| 1005 | ⛔ Rejected | 8× GadgetX vs 5 in stock. Remit-to address ≠ vendor master |
| 1007 | ⛔ Rejected | WidgetA/B over stock. Printed total is $110 below subtotal + tax |
| 1008 | ⛔ Rejected | SuperGizmo / MegaSprocket not in catalog. Unregistered vendor |
| 1009 | ⛔ Rejected | Blank vendor, quantity −5, negative total, subtotal mismatch, no due date |
| 1010 | ✅ Paid (VP review) | $300 "rush order" WidgetA is 20% over catalog, documented on the invoice. Approved with a follow-up condition |
| 1011 pdf / 1012 pdf | ✅ Paid | 1012 needed OCR repair, "Widget A" → WidgetA, and "Distributers" → QuickShip Distributors |
| 1011 txt / 1012 txt | ⛔ Rejected | Duplicate of the PDF already paid |
| 1013 json / pdf | ⛔ Rejected | Stock exceeded when the 8 lines are summed per item. $50 overcharge in the grand total. The PDF is the same invoice |
| 1014 | ✅ Paid | EUR 4,125 ≈ $4,455 at the treasury rate, under catalog price |
| 1016 | ⛔ Rejected | WidgetC is unknown. It is deliberately *not* fuzzy-matched to WidgetA |

This table is the acceptance test: `tests/test_golden.py`.

## Using it

**CLI**
```bash
python main.py --invoice_path=PATH            # file or directory
    --llm auto|claude|grok|offline            # default auto (Claude if ANTHROPIC_API_KEY)
    --reset-db                                # wipe ledger, reseed master data
    --json                                    # machine-readable result
    -v                                        # stream structured logs to stderr
python main.py --review                       # escalated invoices
python main.py --approve ID --reviewer "Jane Doe" --note "PO amendment verified"
python main.py --reject ID --reviewer "Jane Doe" --note "..."
python main.py --ledger                       # AP ledger + disbursements
```
A single invoice shows each stage as it completes, then the extracted invoice, the findings, each
review round (draft → critique) and the outcome. A batch prints one line per invoice and a KPI summary.

**Dashboard** (`streamlit run app.py`)
- *Process an invoice*: drag in a file or pick a sample and watch each stage run. Shows findings,
  the approval reasoning including tool calls, the audit timeline and the raw JSON.
- *Review queue*: approve and pay, or reject, with your name and a note.
- *Ledger & impact*: KPIs, issues caught by type, the ledger, and a drill-down into any run.

## Key decisions & trade-offs

- **LangGraph** maps directly onto the workflow: conditional routing plus the two loops (extraction
  self-correction and approval reflection) are explicit edges, and they show up in the code the way
  they do in the diagram.
- **Deterministic first, LLM where it adds judgment.** JSON/CSV/XML never need an LLM to read them.
  Arithmetic and stock checks must be exactly right, so they're code. The LLM is used for unstructured
  reading, fraud intuition and writing a defensible rationale.
- **Seed data extended** (as the brief allows): catalog `unit_price`/`category` on inventory, plus a
  `vendors` master with addresses. Unregistered vendors (Fraudster LLC, NoProd Industries) are
  deliberately left out.
- **Stock is a reference, not a counter.** Approving an invoice doesn't decrement it, so outcomes
  don't depend on processing order.
- **Severity model:** ERROR means it can't be paid as-is (auto-reject and ask the vendor for a
  corrected invoice). WARNING means the VP agent must explicitly address it. INFO is an audit note.
- **Cut for the MVP:** real email intake, OCR for image-only scans in offline mode (Claude reads them
  natively), partial approval of invoices with some bad lines, PO/receipt three-way matching,
  stock decrementing, authentication.

## Testing

```bash
python -m pytest -q      # 47 tests, offline, ~7 s
```
- `test_golden.py`: end-to-end outcome for every sample file, exactly one payment per paid invoice,
  and the audit trail is persisted.
- `test_checks.py`: unit tests per check (aggregate stock, no fuzzy item matching, FX pricing,
  duplicate vs revision, format-independent hashing).
- `test_agent_loops.py`: scripted-LLM tests for the extraction self-correction loop and its
  convergence, the draft → critique → revise reflection loop with tool use, escalation when there's
  no consensus, the high-risk guardrail, graceful degradation during an LLM outage, and auto-reject
  never calling the LLM.
- `test_claude_adapter.py`: the Claude adapter against a stubbed SDK (tool loop, structured output,
  refusal, invalid JSON).
- `test_payment_review.py`: payment idempotency, the human-review flow, missing files.

**Honest status:** the Claude integration is exercised through stubbed-SDK and scripted-LLM tests,
but it hasn't been run against the live API yet (no key during development). The Grok adapter
hasn't been run against the live xAI API either.

## Project layout

```
main.py                  CLI entry point (python main.py --invoice_path=...)
app.py                   Streamlit dashboard
invoice_agent/
  graph.py               LangGraph workflow, runner, persistence
  models.py              Pydantic domain models = LLM output schemas
  config.py              settings + approval policy
  db.py                  SQLite: inventory, vendors, invoices, payments, audit events
  ingestion/             loaders, deterministic parsers, LLM extractor + self-check
  validation/            deterministic checks, fraud screen
  approval/              policy engine + guardrails, VP drafter / auditor critic + tools
  payment/               mock bank API + idempotent payment
  llm/                   provider-neutral interface; Claude and Grok adapters
  review.py  cli.py      human-in-the-loop; rich CLI
tests/                   47 offline tests incl. golden acceptance suite
data/invoices/           sample invoices from the case
```

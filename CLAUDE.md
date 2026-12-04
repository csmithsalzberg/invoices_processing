# CLAUDE.md

Guidance for Claude Code (and humans) working in this repo.

## What this is
Multi-agent invoice-processing prototype for the Galatiq case (brief: `CASE_README.md`).
Pipeline: **ingest → validate → approve → pay**, orchestrated with LangGraph, LLM = Claude
(Anthropic SDK) with optional Grok, plus a fully offline deterministic mode.
Evaluation criteria we optimise for: functionality, code quality, agentic sophistication,
shipping mindset, presentation/business impact, above-and-beyond, UI/UX.

## Commands
```bash
uv venv .venv -p 3.10 && uv pip install -p .venv -r requirements.txt   # setup
.venv/bin/python main.py --invoice_path=data/invoices/invoice_1001.txt # one invoice (rich report)
.venv/bin/python main.py --invoice_path=data/invoices --reset-db       # whole batch + KPIs
.venv/bin/python main.py --review | --ledger                           # human queue / AP ledger
.venv/bin/python main.py --approve ID --reviewer NAME --note "..."     # resolve escalation
.venv/bin/python main.py ... --llm offline|claude|grok --json          # provider / JSON output
.venv/bin/python main.py --watch DIR                                   # inbox mode
.venv/bin/python main.py --eval [--llm claude] [--suite adversarial]   # grade vs expectations (temp ledger)
.venv/bin/streamlit run app.py                                         # dashboard
.venv/bin/python -m pytest -q                                          # tests (100, offline, ~10s)
```
`.env` in the repo root is loaded at import (`config.load_dotenv`; real env vars win; gitignored). Tests strip LLM keys via an autouse fixture in `conftest.py`, so they never hit the API.
LLM provider is auto-detected: `ANTHROPIC_API_KEY` → Claude (`claude-opus-5-5`, override with
`CLAUDE_MODEL`), else `XAI_API_KEY` → Grok (`grok-4.7`, override with `GROK_MODEL`; xAI's error body is surfaced via `grok._error_detail`), else offline. Env overrides for paths:
`INVOICE_DB_PATH`, `INVOICE_RUNS_DIR`, `INVOICE_LOG_PATH` (use a scratch DB when experimenting
so you don't pollute `data/acme.db`). `INVOICE_AS_OF=YYYY-MM-DD` pins "today" for payment
scheduling (tests/eval pin 2026-12-03 via `expectations.EVAL_AS_OF`).

## Layout
- `invoice_agent/graph.py` – LangGraph state machine + `process_invoice()` runner + persistence. Start here.
- `invoice_agent/models.py` – Pydantic models; they double as LLM structured-output schemas (field descriptions are prompt text).
- `invoice_agent/ingestion/` – `loaders.py` (file → `SourceDocument`), `parsers.py` (deterministic JSON/XML/CSV mapping + regex text parser), `extractor.py` (LLM extraction + `extraction_issues` self-check).
- `invoice_agent/validation/` – `checks.py` (pure deterministic checks, each `(Invoice, ValidationContext) -> [Finding]`), `fraud.py` (LLM fraud screen + heuristic fallback).
- `invoice_agent/approval/` – `policy.py` (routing + guardrails), `reviewer.py` (VP drafter with tools, auditor critic, heuristic fallbacks).
- `invoice_agent/payment/payments.py` – `mock_payment` (from brief) + idempotent `execute_payment`.
- `invoice_agent/llm/` – provider-neutral `LLMClient.structured(system, prompt, schema, tools)`; `claude.py`, `grok.py`.
- `invoice_agent/review.py` – human-in-the-loop resolution. `cli.py` – rich CLI. `app.py` – Streamlit UI.
- `invoice_agent/config.py` – settings + `ApprovalPolicy` (thresholds; `as_text()` is fed to the LLM so prose and code never disagree).
- `invoice_agent/expectations.py` – **acceptance spec**: expected status + finding codes for every bundled file, per suite (`samples` = case data, `adversarial` = `data/invoices_extra/`). Used by `tests/test_golden.py` and `evaluate.py`.
- `invoice_agent/notify.py` – vendor correction-email agent (LLM + template; suppressed for suspected fraud).
- `invoice_agent/payment/terms.py` – payment terms parsing → payment plan (value date, early-pay discount).
- `invoice_agent/evaluate.py` – eval harness over the suites in an isolated temp ledger.

## Design rules (keep these true)
- **LLM reads and reasons; code checks facts and moves money.** Arithmetic, stock, duplicates, thresholds are deterministic. Never let an LLM output decide those.
- **Guardrails only tighten.** `apply_guardrails` turns a disallowed APPROVE into NEEDS_HUMAN_REVIEW; ERROR findings route to `auto_reject` and never reach the LLM.
- **Every LLM call has a deterministic fallback** (catch `LLMError`). Offline mode must keep passing the golden test.
- **Severity semantics:** ERROR = cannot pay as-is (auto-reject); WARNING = approval agent must address it; INFO = audit note.
- Item matching is exact on a normalised key (`item_key`) – **no fuzzy matching** (WidgetC ≈ WidgetA). Vendor matching *is* fuzzy (≥0.85) because vendor typos are common, and it emits an INFO finding.
- Payments are idempotent on `vendor|invoice_number|revision`; the ledger row is claimed *before* calling the bank.
- Stock is a static reference (approving an invoice does not decrement it) – decided with the user so batch order can't change outcomes.
- A revision of an already paid/pending invoice → human review (user decision).
- Cross-invoice controls (`check_renumbered_duplicate`, `check_threshold_gaming`) read the whole ledger via `ValidationContext.ledger`; they only compare same-vendor invoices with a *different* number (same-number cases belong to `check_duplicates`).
- Prompt injection is detected deterministically (`fraud.detect_prompt_injection`) and is an ERROR, so it auto-rejects before any LLM approval step. All system prompts state that document text is untrusted data.
- Payments carry a value date from `plan_payment`; `mock_payment` is still called at approval time (it stands in for submitting the bank instruction).
- Never send a vendor notice for suspected fraud (`notify.NO_CONTACT`).
- Payments net out earlier revisions: `execute_payment` pays `total - settled_amount(vendor, number)`; a revision below what was paid returns `nothing_due` (vendor owes a credit).
- Controls that need out-of-band verification (`policy.HUMAN_REQUIRED`: revisions, possible duplicates, split billing, wrong bill-to, bank-detail changes) always route to a human - never left to LLM judgment.
- Error taxonomy: `LLMError` = one call failed → agent falls back to heuristics. `LLMConfigError` (bad key/model/request, 400/401/403/404) = abort the run loudly; never fall back, or a broken setup looks healthy. Any other exception inside the graph → that invoice is recorded FAILED and the batch continues.

## Adding things
- **New validation check:** write `check_x(inv, ctx) -> list[Finding]` in `checks.py`, append to `CHECKS`, add a unit test in `tests/test_checks.py`; if it changes a bundled file's outcome update `invoice_agent/expectations.py`.
- **New test invoice:** drop it in `data/invoices_extra/` (sorted filename order = processing order) and add its expectation to the `adversarial` suite.
- **New agent/LLM step:** add a node in `build_graph`, emit events with `_ev(stage, event, **data)`, append LLM traces to `llm_calls`, give it a heuristic fallback, and test it with `FakeLLM` (`tests/conftest.py`) – script responses per schema; callables can invoke tools.
- **New policy rule:** `ApprovalPolicy` (+ its `as_text`) and `policy.route`.
- **New LLM provider:** implement `structured()` like `llm/claude.py`, register in `llm/__init__.py:build_llm`.

## Claude API notes (anthropic SDK 2.16)
- Uses `client.beta.messages.create` with `betas=["server-side-fallback-2026-07-01"]`, `fallbacks="default"` (refusal fallback), `output_config={"effort": ..., "format": {"type": "json_schema", "schema": anthropic.transform_schema(Model.model_json_schema())}}`, tools with `strict: True`.
- Opus 5.5: thinking is always on (don't send `thinking: disabled`/`budget_tokens`), no forced `tool_choice`, no assistant prefill. Control depth with `effort` (extraction/fraud/critic `medium`, VP draft `high`).
- Check `stop_reason` (`refusal`, `max_tokens`) before parsing; adapter raises `LLMError`.

## End-to-end test with a real key (next step)
```bash
export ANTHROPIC_API_KEY=...
.venv/bin/python main.py --eval --llm claude --suite adversarial   # ~10 invoices, cheaper first pass
.venv/bin/python main.py --eval --llm claude                       # both suites (~30 invoices, ~70 LLM calls)
INVOICE_AS_OF=2026-12-03 .venv/bin/python main.py --invoice_path=data/invoices/invoice_1012.pdf --llm claude --reset-db
```
If it aborts with "account has no credits", the key is valid but billing needs topping up (console.anthropic.com → Plans & Billing).
Check: pass count vs the 30/30 offline baseline, `heuristic fallback(s)` should be 0, review rounds/tool calls appear in single-invoice output. Mismatches on judgment calls (e.g. 1010 rush premium, fraud screen rating a clean invoice "medium") are prompt-tuning items, not bugs - decide per case whether to adjust prompts or expectations.

## Status / known gaps
- The Claude path is covered by stubbed-SDK tests (`tests/test_claude_adapter.py`) and FakeLLM agent tests but has **not yet been run against the live API** (no key during development) - see the E2E section above.
- `invoices_for_vendor` loads the whole ledger per invoice (fine for a prototype; index/filter by vendor for scale).
- Streamlit file upload isn't covered by the scripted UI test (AppTest can't drive it); it uses the same `process_invoice` path.
- Grok adapter (OpenAI-compatible endpoint) is untested against the live xAI API.
- Scanned PDFs with no text layer are sent to Claude as a native PDF document; offline mode can't read them.

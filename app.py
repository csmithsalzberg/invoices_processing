"""Streamlit dashboard for the invoice agent.

    streamlit run app.py
"""

from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

import pandas as pd
import streamlit as st

from invoice_agent import db
from invoice_agent.config import PROJECT_ROOT, get_settings
from invoice_agent.graph import build_graph, process_invoice
from invoice_agent.llm import LLMConfigError, build_llm
from invoice_agent.logging_setup import configure_logging
from invoice_agent.review import ReviewError, resolve_review

SAMPLES = PROJECT_ROOT / "data" / "invoices"
EXTRA = PROJECT_ROOT / "data" / "invoices_extra"
SUITE_DIRS = {"Case samples (20)": SAMPLES, "Adversarial set (10)": EXTRA}


def invoice_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in {".txt", ".pdf", ".json", ".csv", ".xml", ".eml"})
UPLOADS = PROJECT_ROOT / "uploads"
SERIES = "#2a78d6"  # single-series chart colour
STATUS = {  # status always shown as icon + label, never colour alone
    "PAID": ("✅", "Paid"),
    "REJECTED": ("⛔", "Rejected"),
    "NEEDS_HUMAN_REVIEW": ("🧑‍💼", "Needs human review"),
    "FAILED": ("⚠️", "Failed"),
}
SEV = {"error": ("✖", "Error"), "warning": ("▲", "Warning"), "info": ("·", "Info")}
STAGE_NAMES = {"ingest": "Ingestion", "validate": "Validation", "approve": "Approval", "payment": "Payment", "human_review": "Human review"}

st.set_page_config(page_title="Acme Invoice Agent", page_icon="🧾", layout="wide")
settings = get_settings()
configure_logging(settings.log_path)
db.init_db(settings.db_path)


def status_label(s: str) -> str:
    icon, label = STATUS.get(s, ("", s))
    return f"{icon} {label}"


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.title("🧾 Acme Invoice Agent")
    st.caption("Ingest → Validate → Approve → Pay, with a full audit trail.")
    providers = ["auto", "claude", "offline"] + (["grok"] if os.getenv("XAI_API_KEY") else [])
    provider = st.selectbox("Reasoning engine", providers, help="auto = Claude if ANTHROPIC_API_KEY is set, otherwise offline deterministic agents")
    llm = build_llm(settings, provider)
    if llm:
        st.success(f"LLM: {llm.provider} · `{llm.model}`")
    else:
        st.info("Offline mode: deterministic agents. Set `ANTHROPIC_API_KEY` to use Claude.")
    reviewer = st.text_input("Your name (for approvals)", key="reviewer")

    st.divider()
    suite = st.selectbox("Batch", list(SUITE_DIRS))
    if st.button("▶ Process batch", width="stretch"):
        files = invoice_files(SUITE_DIRS[suite])
        graph = build_graph(settings, llm)
        bar = st.progress(0.0, text="Starting…")
        try:
            for i, f in enumerate(files, 1):
                bar.progress(i / len(files), text=f"{f.name}")
                process_invoice(f, settings, llm, graph=graph)
            st.toast(f"Processed {len(files)} invoices")
        except LLMConfigError as exc:
            st.error(f"LLM configuration problem: {exc}")
        bar.empty()
    with st.expander("Danger zone"):
        if st.checkbox("I understand this deletes the ledger") and st.button("Reset ledger"):
            db.init_db(settings.db_path, reset=True)
            st.session_state.pop("last_result", None)
            st.toast("Ledger reset")
            st.rerun()


# --------------------------------------------------------------------------- #
# Result view (shared by the Process tab and the Ledger drill-down)
# --------------------------------------------------------------------------- #


def show_result(r: dict) -> None:
    dec = r.get("decision") or {}
    banner = {"PAID": st.success, "REJECTED": st.error, "NEEDS_HUMAN_REVIEW": st.warning}.get(r["status"], st.info)
    banner(f"**{status_label(r['status'])}** — {dec.get('rationale') or r.get('error') or ''}")
    for c in dec.get("conditions", []):
        st.caption(f"Follow-up: {c}")

    inv = r.get("invoice")
    if not inv:
        return
    risk = r.get("risk") or {}
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Invoice", inv.get("invoice_number") or "—", inv.get("revision"))
    c2.metric("Total", f"{inv['total']:,.2f} {inv['currency']}" if inv.get("total") is not None else "—", f"≈ ${r['total_usd']:,.2f}" if inv.get("currency") != "USD" and r.get("total_usd") else None, delta_color="off")
    c3.metric("Review route", (r.get("route") or "—").replace("_", " "))
    c4.metric("Fraud risk", risk.get("risk_level", "—"))
    c5.metric("Processing time", f"{r['duration_ms'] / 1000:.1f}s")

    left, right = st.columns([3, 2])
    with left:
        st.subheader(inv.get("vendor") or "(no vendor)")
        st.caption(f"Issued {inv.get('invoice_date')} · Due {inv.get('due_date')} · Terms {inv.get('payment_terms') or '—'} · extracted by {r['extraction']['method']} ({r['extraction']['attempts']} attempt(s))")
        lines = pd.DataFrame(inv["line_items"]).rename(columns={"item": "Item", "quantity": "Qty", "unit_price": "Unit price", "amount": "Amount", "note": "Note"})
        st.dataframe(lines, hide_index=True, width="stretch")
        if inv.get("notes"):
            st.caption(f"Invoice note: “{inv['notes']}”")
    with right:
        st.subheader("Findings")
        if not r["findings"]:
            st.write("No issues found.")
        for f in r["findings"]:
            icon, label = SEV[f["severity"]]
            text = f"{icon} **{label}** · `{f['code']}` — {f['message']}"
            {"error": st.error, "warning": st.warning}.get(f["severity"], st.caption)(text)

    if r.get("review_rounds"):
        st.subheader("Approval reasoning")
        st.caption("VP-of-Finance agent drafts a decision; internal-audit agent critiques it until it is sound (max 3 rounds).")
        calls = {(c.get("stage"), c.get("round")): c for c in r["llm"]["trace"]}
        for rnd in r["review_rounds"]:
            d, c = rnd["draft"], rnd.get("critique")
            with st.expander(f"Round {rnd['round']}: draft **{d['decision']}**" + (f" → auditor **{c['verdict']}**" if c else ""), expanded=True):
                st.markdown(f"**Draft ({rnd['method']}):** {d['rationale']}")
                tools = calls.get(("approve_draft", rnd["round"]), {}).get("tool_calls", [])
                for t in tools:
                    st.caption(f"🔧 `{t['name']}({json.dumps(t['input'])})` → {t['output'][:200]}")
                if c:
                    st.markdown(f"**Auditor:** {c['verdict']}" + "".join(f"\n- {i}" for i in c["issues"]))
    pay = r.get("payment")
    if pay:
        st.subheader("Payment")
        p1, p2, p3 = st.columns(3)
        p1.metric("Remitted", f"{pay['amount']:,.2f} {pay['currency']}")
        p2.metric("Value date", pay.get("scheduled_for") or "—")
        p3.metric("Discount captured", f"{pay.get('discount_amount', 0):,.2f}")
        st.caption(pay.get("schedule_reason", ""))
    notice = r.get("vendor_notice")
    if notice:
        st.subheader("Draft email to vendor")
        st.caption(f"Subject: **{notice['subject']}** · review and send")
        st.code(notice["body"], language=None)
    elif r["status"] == "REJECTED":
        st.caption("No vendor email drafted: suspected fraud is escalated internally rather than answered, or there is no vendor to contact.")
    if r.get("guardrail_note"):
        st.warning(f"🛡️ {r['guardrail_note']}")

    with st.expander("Audit timeline"):
        events = pd.DataFrame([{"time": e["ts"][11:23], "stage": STAGE_NAMES.get(e["stage"], e["stage"]), "event": e["event"].replace("_", " "), "details": json.dumps(e.get("data") or e.get("payload"), default=str)[:300]} for e in r["events"]])
        st.dataframe(events, hide_index=True, width="stretch")
    if r["llm"]["calls"]:
        st.caption(f"{r['llm']['calls']} LLM calls · {r['llm']['input_tokens']:,} in / {r['llm']['output_tokens']:,} out tokens · {r['llm']['provider']} {r['llm']['model']}")
    with st.expander("Raw result JSON"):
        st.json(r, expanded=False)


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #

queue = db.list_invoices(settings.db_path, "NEEDS_HUMAN_REVIEW")
tab_process, tab_review, tab_ledger = st.tabs(["Process an invoice", f"Review queue ({len(queue)})", "Ledger & impact"])

with tab_process:
    c1, c2 = st.columns([1, 1])
    with c1:
        upload = st.file_uploader("Drop an invoice", type=["txt", "pdf", "json", "csv", "xml", "eml"])
    with c2:
        options = {f"{d.name}/{p.name}": p for d in (SAMPLES, EXTRA) for p in invoice_files(d)}
        sample = st.selectbox("…or pick a sample", [""] + list(options), help="invoices_extra/ holds adversarial cases: BEC bank change, prompt injection, split billing, renumbered duplicate, early-pay discount…")
    target = None
    if upload is not None:
        UPLOADS.mkdir(exist_ok=True)
        target = UPLOADS / Path(upload.name).name
        target.write_bytes(upload.getvalue())
    elif sample:
        target = options[sample]

    if st.button("Process invoice", type="primary", disabled=target is None):
        with st.status(f"Processing {target.name}…", expanded=True) as status:
            def on_update(node, update):
                for e in update.get("events", []):
                    st.write(f"**{STAGE_NAMES.get(e['stage'], e['stage'])}** · {e['event'].replace('_', ' ')}")

            try:
                result = process_invoice(target, settings, llm, on_update=on_update)
                status.update(label=f"{target.name}: {status_label(result['status'])}", state="complete", expanded=False)
                st.session_state["last_result"] = result
            except LLMConfigError as exc:
                status.update(label="LLM configuration problem", state="error")
                st.error(f"{exc}")
    if st.session_state.get("last_result"):
        show_result(st.session_state["last_result"])

with tab_review:
    if not queue:
        st.success("Nothing waiting for review.")
    for row in queue:
        res = json.loads(row["result_json"] or "{}")
        with st.container(border=True):
            st.markdown(f"### {row['invoice_number']}{' · rev ' + row['revision'] if row['revision'] else ''} — {row['vendor']} — {row['total']:,.2f} {row['currency']}")
            st.write(row["rationale"])
            for f in res.get("findings", []):
                if f["severity"] != "info":
                    icon, label = SEV[f["severity"]]
                    st.caption(f"{icon} {label} · `{f['code']}` — {f['message']}")
            note = st.text_input("Decision note", key=f"note-{row['id']}", placeholder="e.g. PO amendment verified with purchasing")
            a, b, _ = st.columns([1, 1, 4])
            for col, approve, label in ((a, True, "✅ Approve & pay"), (b, False, "⛔ Reject")):
                if col.button(label, key=f"{'ok' if approve else 'no'}-{row['id']}", disabled=not reviewer.strip(), help=None if reviewer.strip() else "Enter your name in the sidebar first"):
                    try:
                        out = resolve_review(settings, row["id"], approve=approve, reviewer=reviewer, note=note)
                        st.toast(f"{out['invoice_number']} → {status_label(out['status'])}")
                        st.rerun()
                    except ReviewError as exc:
                        st.error(str(exc))

with tab_ledger:
    rows = db.list_invoices(settings.db_path)
    if not rows:
        st.info("No invoices processed yet. Use **Process batch** in the sidebar to see the system at work.")
    else:
        results = [json.loads(r["result_json"]) for r in rows if r["result_json"]]
        n = len(rows)
        by = Counter(r["status"] for r in rows)
        usd = lambda status: sum(r["total_usd"] or 0 for r in rows if r["status"] == status)
        dupes = sum(1 for res in results for f in res["findings"] if f["code"] in ("duplicate_invoice", "possible_duplicate"))
        discounts = sum((res.get("payment") or {}).get("discount_amount", 0) for res in results)
        notices = sum(1 for res in results if res.get("vendor_notice"))
        avg_ms = sum(res["duration_ms"] for res in results) / max(len(results), 1)
        auto = sum(1 for r in rows if r["reviewer"] is None and r["status"] in ("PAID", "REJECTED"))

        k = st.columns(7)
        k[0].metric("Invoices processed", n)
        k[1].metric("Decided without a human", f"{auto / n:.0%}")
        k[2].metric("Paid", f"${usd('PAID'):,.0f}", f"{by['PAID']} invoices", delta_color="off")
        k[3].metric("Blocked from payment", f"${usd('REJECTED'):,.0f}", f"{by['REJECTED']} invoices", delta_color="off")
        k[4].metric("Double payments prevented", dupes)
        k[5].metric("Early-pay discounts", f"${discounts:,.2f}")
        k[6].metric("Vendor emails drafted", notices)
        st.caption(f"Average {avg_ms / 1000:.1f}s per invoice, end to end (manual baseline: ~5 days).")

        left, right = st.columns([2, 3])
        with left:
            st.markdown("**Issues caught, by type**")
            caught = Counter(f["code"] for res in results for f in res["findings"] if f["severity"] in ("error", "warning"))
            if caught:
                df = pd.DataFrame(caught.most_common(), columns=["issue", "count"])
                st.bar_chart(df, x="issue", y="count", horizontal=True, color=SERIES, height=36 * len(df) + 40)
        with right:
            st.markdown("**AP ledger**")
            table = pd.DataFrame(
                [{"id": r["id"], "invoice": r["invoice_number"], "vendor": r["vendor"], "total": r["total"], "cur": r["currency"], "status": status_label(r["status"]), "route": r["route"], "file": Path(r["source_path"]).name, "reviewer": r["reviewer"]} for r in rows]
            )
            st.dataframe(table, hide_index=True, width="stretch")

        pick = st.selectbox("Inspect a run", [""] + [f"{r['id']} · {Path(r['source_path']).name} · {r['status']}" for r in rows])
        if pick:
            row = next(r for r in rows if str(r["id"]) == pick.split(" · ")[0])
            res = json.loads(row["result_json"])
            res["events"] = res["events"] + [e for e in db.get_events(settings.db_path, row["run_id"]) if e["stage"] == "human_review"]
            if row["reviewer"]:
                st.info(f"Human review by **{row['reviewer']}**: {status_label(row['status'])} — {row['review_note'] or ''}")
            show_result(res)

        pays = db.list_payments(settings.db_path)
        if pays:
            with st.expander(f"Payments ({len(pays)})"):
                st.dataframe(pd.DataFrame(pays), hide_index=True, width="stretch")

"""Command-line interface (rich console output)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

from rich import box
from rich.console import Console, Group
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from . import db
from .config import Settings, get_settings
from .graph import build_graph, process_invoice
from .llm import LLMConfigError, build_llm
from .logging_setup import configure_logging
from .review import ReviewError, resolve_review

console = Console()

STATUS_STYLE = {"PAID": "bold green", "REJECTED": "bold red", "NEEDS_HUMAN_REVIEW": "bold yellow", "FAILED": "bold magenta"}
SEV_STYLE = {"error": "red", "warning": "yellow", "info": "dim"}
SEV_ICON = {"error": "✖", "warning": "▲", "info": "·"}
STAGE_LABEL = {
    "ingest": "Ingest", "extract": "Extract", "self_check": "Self-check", "validate": "Validate",
    "risk_screen": "Fraud screen", "policy": "Policy", "reject_decision": "Decision", "human_decision": "Decision",
    "draft": "VP draft", "critique": "Audit critique", "finalize": "Finalize", "pay": "Payment", "notify": "Vendor email", "record": "Record",
}
INVOICE_EXTS = {".txt", ".pdf", ".json", ".csv", ".xml", ".eml"}


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Acme Corp multi-agent invoice processing: ingest -> validate -> approve -> pay.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="examples:\n"
        "  python main.py --invoice_path=data/invoices/invoice_1001.txt\n"
        "  python main.py --invoice_path=data/invoices --reset-db\n"
        "  python main.py --review\n"
        "  python main.py --approve 5 --reviewer 'J. Doe' --note 'PO amendment verified'\n"
        "  python main.py --watch data/inbox\n"
        "  python main.py --eval --llm claude\n",
    )
    p.add_argument("--invoice_path", "--invoice-path", dest="invoice_path", help="Invoice file, or a directory to process every invoice in it")
    p.add_argument("--llm", choices=["auto", "claude", "grok", "offline"], default=None, help="LLM provider (default: auto-detect from API keys)")
    p.add_argument("--reset-db", action="store_true", help="Wipe the AP ledger and re-seed master data before running")
    p.add_argument("--json", action="store_true", help="Print the full JSON result(s) instead of the formatted report")
    p.add_argument("--verbose", "-v", action="store_true", help="Also stream structured logs to stderr")
    p.add_argument("--review", action="store_true", help="List invoices waiting for human review")
    p.add_argument("--approve", type=int, metavar="ID", help="Approve (and pay) an escalated invoice by ledger id")
    p.add_argument("--reject", type=int, metavar="ID", help="Reject an escalated invoice by ledger id")
    p.add_argument("--reviewer", default="", help="Your name, recorded in the audit trail")
    p.add_argument("--note", default="", help="Reason for the review decision")
    p.add_argument("--ledger", action="store_true", help="Show the AP ledger and KPIs")
    p.add_argument("--eval", action="store_true", help="Grade the system on the bundled invoice suites (isolated temp ledger)")
    p.add_argument("--suite", choices=["samples", "adversarial"], action="append", help="Limit --eval to a suite (repeatable)")
    p.add_argument("--watch", metavar="DIR", help="Inbox mode: process every new invoice dropped into DIR until Ctrl-C")
    p.add_argument("--interval", type=float, default=3.0, help="Polling interval for --watch, seconds")
    return p.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    try:
        return _main(argv)
    except LLMConfigError as exc:
        console.print(f"\n[bold red]LLM configuration problem:[/] {exc}")
        console.print("Nothing further was processed. Fix the setting, or run with [cyan]--llm offline[/].")
        return 2


def _main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_path, args.verbose)
    db.init_db(settings.db_path, reset=args.reset_db)

    if args.review:
        return show_review_queue(settings)
    if args.approve or args.reject:
        return do_review(settings, args)
    if args.ledger:
        return show_ledger(settings)
    if args.eval:
        return run_eval_cmd(settings, args)
    if args.watch:
        return watch(settings, args)
    if not args.invoice_path:
        console.print("[red]Nothing to do.[/] Pass --invoice_path (or --review / --ledger). See --help.")
        return 2

    path = Path(args.invoice_path)
    files = sorted(f for f in path.iterdir() if f.suffix.lower() in INVOICE_EXTS) if path.is_dir() else [path]
    if not files:
        console.print(f"[red]No invoice files found in {path}")
        return 2

    llm = build_llm(settings, args.llm)
    if not args.json:
        mode = f"{llm.provider} · {llm.model}" if llm else "offline (deterministic agents - set ANTHROPIC_API_KEY to use Claude)"
        console.print(Panel.fit(f"[bold]Acme Invoice Agent[/]  ·  LLM: {mode}  ·  ledger: {settings.db_path}", border_style="cyan"))

    graph = build_graph(settings, llm)
    results = []
    for f in files:
        if args.json:
            results.append(process_invoice(f, settings, llm, graph=graph))
            continue
        if len(files) == 1:
            console.rule(f"[bold]{f.name}")
            results.append(process_invoice(f, settings, llm, on_update=_live_printer(), graph=graph))
            render_result(results[-1])
        else:
            with console.status(f"Processing {f.name}..."):
                r = process_invoice(f, settings, llm, graph=graph)
            results.append(r)
            render_batch_line(r)

    if args.json:
        print(json.dumps(results if len(results) > 1 else results[0], indent=2, default=str))
    elif len(files) > 1:
        render_batch_summary(results)
    return 0 if all(r["status"] != "FAILED" for r in results) else 1


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #


def _live_printer():
    def on_update(node: str, update: dict) -> None:
        for e in update.get("events", []):
            console.print(f"  [cyan]●[/] [bold]{STAGE_LABEL.get(node, node):<14}[/] {_describe(e)}")

    return on_update


def _describe(e: dict) -> str:
    d, ev = e["data"], e["event"]
    if ev == "loaded":
        return f"read {d['format']} document ({d['chars']} chars)"
    if ev == "load_failed":
        return f"[red]{d['error']}"
    if ev == "extracted":
        return f"attempt {d['attempt']} via [magenta]{d['method']}[/]: {d['invoice_number']} · {d['vendor']} · total {d['total']} · {d['lines']} lines"
    if ev == "self_check":
        return "[green]consistent" if d["passed"] else f"[yellow]{len(d['issues'])} inconsistency(ies)[/] - " + "; ".join(d["issues"])
    if ev == "self_check_converged":
        return "[green]re-read confirmed printed values"
    if ev == "llm_fallback":
        return f"[yellow]{d['warning']}"
    if ev == "checks_complete":
        return f"[red]{d['error']} error[/] · [yellow]{d['warning']} warning[/] · [dim]{d['info']} info"
    if ev == "fraud_screen":
        style = {"low": "green", "medium": "yellow", "high": "red"}[d["risk_level"]]
        return f"[{style}]{d['risk_level']} risk[/] ({d['method']})" + (f" - {'; '.join(d['signals'])}" if d["signals"] else "")
    if ev == "policy_routed":
        return f"route [bold]{d['route']}[/] - {'; '.join(d['reasons'])}"
    if ev == "draft":
        tools = f" · tools: {', '.join(d['tools'])}" if d.get("tools") else ""
        return f"round {d['round']} ({d['method']}): [bold]{d['decision']}[/]{tools}"
    if ev == "critique":
        return f"round {d['round']}: [{'green' if d['verdict'] == 'accept' else 'yellow'}]{d['verdict']}[/]" + (f" - {'; '.join(d['issues'])}" if d["issues"] else "")
    if ev == "auto_rejected":
        return "blocked by policy rule 1: " + ", ".join(dict.fromkeys(d["errors"]))
    if ev == "final_decision":
        return f"[bold]{d['decision']}[/] (confidence {d['confidence']:.0%})"
    if ev.startswith("payment_"):
        extra = f" · value date {d['scheduled_for']}" if d.get("scheduled_for") else ""
        extra += f" · [green]discount {d['discount']:,.2f} captured[/]" if d.get("discount") else ""
        return f"{ev.removeprefix('payment_')}: {d['amount']:,.2f} {d['currency']} -> {d['vendor']}{extra}"
    if ev == "vendor_notice_drafted":
        return f"drafted correction request to vendor ({d['method']}): “{d['subject']}”"
    if ev == "vendor_notice_suppressed":
        return "[yellow]no vendor contact (suspected fraud or no vendor identified)"
    if ev == "prompt_injection_blocked":
        return f"[red]prompt injection blocked:[/] {', '.join(repr(m) for m in d['matches'])}"
    if ev in ("recorded", "rejection_logged", "queued_for_review"):
        return f"[{STATUS_STYLE.get(d.get('status'), '')}]{d.get('status')}[/] saved to ledger"
    return ev.replace("_", " ") + (f" - {d}" if d else "")


def render_result(r: dict) -> None:
    inv = r.get("invoice")
    parts = []
    if inv:
        t = Table(box=box.SIMPLE_HEAD, show_edge=False, title=f"{inv.get('invoice_number')} · {inv.get('vendor') or '(no vendor)'}", title_justify="left")
        for col, just in [("Item", "left"), ("Qty", "right"), ("Unit", "right"), ("Amount", "right"), ("Note", "left")]:
            t.add_column(col, justify=just)
        for li in inv["line_items"]:
            q, u = li.get("quantity"), li.get("unit_price")
            amt = li.get("amount") if li.get("amount") is not None else (q * u if q is not None and u is not None else None)
            t.add_row(li["item"], _num(q, 0), _num(u), _num(amt), li.get("note") or "")
        meta = f"Issued {inv.get('invoice_date')} · Due {inv.get('due_date')} · Terms {inv.get('payment_terms')} · Total [bold]{_num(inv.get('total'))} {inv.get('currency')}[/]"
        if r.get("total_usd") and inv.get("currency") != "USD":
            meta += f" (≈ ${r['total_usd']:,.2f})"
        parts += [t, Text.from_markup(meta)]

    findings = [f for f in r["findings"]]
    if findings:
        ft = Table(box=None, show_header=False, padding=(0, 1))
        for f in findings:
            sev = f["severity"]
            ft.add_row(Text(SEV_ICON[sev], style=SEV_STYLE[sev]), Text(f["code"], style=SEV_STYLE[sev]), f["message"])
        parts += [Text("\nFindings", style="bold"), ft]

    for rnd in r.get("review_rounds", []):
        d, c = rnd["draft"], rnd.get("critique")
        parts.append(Text.from_markup(f"\n[bold]Review round {rnd['round']}[/] ({rnd['method']}): {d['decision']} - {d['rationale']}"))
        if c:
            parts.append(Text.from_markup(f"  Auditor: [{'green' if c['verdict'] == 'accept' else 'yellow'}]{c['verdict']}[/]" + ("".join(f"\n   - {i}" for i in c["issues"]))))

    dec = r.get("decision")
    body = Text()
    body.append(f"{r['status']}\n", style=STATUS_STYLE.get(r["status"], "bold"))
    if r.get("error"):
        body.append(r["error"])
    if dec:
        body.append(dec["rationale"])
        for cond in dec.get("conditions", []):
            body.append(f"\n • {cond}", style="italic")
    if r.get("payment"):
        p = r["payment"]
        body.append(f"\n\nPayment #{p['payment_id']}: {p['amount']:,.2f} {p['currency']} to {p['vendor']} ({p['status']}), value date {p.get('scheduled_for')}", style="green")
        if p.get("schedule_reason"):
            body.append(f"\n{p['schedule_reason']}", style="green")
    if r.get("vendor_notice"):
        n = r["vendor_notice"]
        parts.append(Panel(n["body"], title=f"Draft email to vendor · {n['subject']}", border_style="blue"))
    llm = r["llm"]
    footer = f"run {r['run_id']} · {r['duration_ms']} ms · {llm['provider']}" + (f" · {llm['calls']} LLM calls · {llm['input_tokens'] + llm['output_tokens']:,} tokens" if llm["calls"] else "")
    parts.append(Text())
    parts.append(Panel(body, title="Outcome", subtitle=footer, border_style=STATUS_STYLE.get(r["status"], "white").split()[-1]))
    console.print(Group(*parts))


def render_batch_line(r: dict) -> None:
    inv = r.get("invoice") or {}
    key = [f["code"] for f in r["findings"] if f["severity"] == "error"] or [f["code"] for f in r["findings"] if f["severity"] == "warning"]
    total = f"{inv['total']:,.2f} {inv.get('currency', '')}" if inv.get("total") is not None else "-"
    fixed = f"{_fit(r['file'], 25)} {_fit(inv.get('vendor') or '-', 22)} {total:>15} "
    codes = _fit(", ".join(dict.fromkeys(key)), max(console.width - len(fixed) - 21, 10))
    console.print(f"[{STATUS_STYLE.get(r['status'], '')}]{r['status']:<19}[/]{escape(fixed)}[dim]{escape(codes)}", no_wrap=True, overflow="ellipsis")


def _fit(s: str, n: int) -> str:
    return (s[: n - 1] + "…" if len(s) > n else s).ljust(n)


def render_batch_summary(results: list[dict]) -> None:
    n = len(results)
    by = lambda s: [r for r in results if r["status"] == s]
    paid, rejected, review = by("PAID"), by("REJECTED"), by("NEEDS_HUMAN_REVIEW")
    usd = lambda rs: sum(r.get("total_usd") or 0 for r in rs)
    t = Table(title="Batch summary", box=box.ROUNDED)
    t.add_column("Outcome")
    t.add_column("Invoices", justify="right")
    t.add_column("Value (USD)", justify="right")
    for label, rs, style in [("Paid automatically", paid, "green"), ("Rejected / blocked", rejected, "red"), ("Escalated to a human", review, "yellow"), ("Failed to process", by("FAILED"), "magenta")]:
        t.add_row(Text(label, style=style), str(len(rs)), f"${usd(rs):,.2f}")
    console.print()
    console.print(t)
    errors = sum(1 for r in results for f in r["findings"] if f["severity"] == "error")
    dupes = sum(1 for r in results for f in r["findings"] if f["code"] in ("duplicate_invoice", "possible_duplicate"))
    discounts = sum((r.get("payment") or {}).get("discount_amount", 0) for r in results)
    notices = sum(1 for r in results if r.get("vendor_notice"))
    avg = sum(r["duration_ms"] for r in results) / n
    console.print(
        f"  [bold]{(len(paid) + len(rejected)) / n:.0%}[/] decided without a human · "
        f"[bold]{errors}[/] blocking issues caught · [bold]{dupes}[/] double payment(s) prevented · "
        f"[bold]{notices}[/] vendor correction emails drafted · [bold]${discounts:,.2f}[/] early-pay discounts captured · "
        f"avg [bold]{avg / 1000:.1f}s[/] per invoice (vs. ~5 days manual)" if avg >= 1000 else f"avg [bold]{avg:.0f} ms[/] per invoice (vs. ~5 days manual)"
    )
    if review:
        console.print("  Next: [cyan]python main.py --review[/] to work the human-review queue.")


def _num(v, decimals: int = 2) -> str:
    if v is None:
        return "-"
    return f"{v:,.{decimals}f}" if decimals else f"{v:g}"


# --------------------------------------------------------------------------- #
# Review queue / ledger
# --------------------------------------------------------------------------- #


def show_review_queue(settings: Settings) -> int:
    rows = db.list_invoices(settings.db_path, "NEEDS_HUMAN_REVIEW")
    if not rows:
        console.print("[green]Review queue is empty.")
        return 0
    t = Table(title="Awaiting human review", box=box.ROUNDED)
    for c in ("ID", "Invoice", "Vendor", "Total", "Why"):
        t.add_column(c)
    for r in rows:
        t.add_row(str(r["id"]), f"{r['invoice_number']}{' ' + r['revision'] if r['revision'] else ''}", r["vendor"] or "-", f"{r['total']:,.2f} {r['currency']}", r["rationale"] or "")
    console.print(t)
    console.print("Resolve with: [cyan]python main.py --approve ID --reviewer NAME --note '...'[/] (or --reject ID)")
    return 0


def do_review(settings: Settings, args: argparse.Namespace) -> int:
    invoice_id = args.approve or args.reject
    try:
        out = resolve_review(settings, invoice_id, approve=bool(args.approve), reviewer=args.reviewer, note=args.note)
    except ReviewError as exc:
        console.print(f"[red]{exc}")
        return 2
    console.print(f"[{STATUS_STYLE.get(out['status'], '')}]{out['invoice_number']} -> {out['status']}[/]" + (f" · payment #{out['payment']['payment_id']}" if out.get("payment") and out["payment"].get("payment_id") else ""))
    return 0


def run_eval_cmd(settings: Settings, args: argparse.Namespace) -> int:
    from .evaluate import run_eval

    llm = build_llm(settings, args.llm)
    console.print(Panel.fit(f"[bold]Eval[/] · LLM: {f'{llm.provider} · {llm.model}' if llm else 'offline'} · isolated temp ledger", border_style="cyan"))
    with console.status("Running suites..."):
        reports = run_eval(settings, llm, args.suite)
    exit_code = 0
    for rep in reports:
        t = Table(title=f"Suite: {rep['suite']}", box=box.SIMPLE_HEAD)
        for c in ("File", "Expected", "Actual", "Result"):
            t.add_column(c)
        for row in rep["rows"]:
            mark = Text("✔ pass", style="green") if row["ok"] else Text("✖ " + ("wrong status" if not row["status_ok"] else "missing " + ", ".join(row["missing_codes"])), style="red")
            t.add_row(row["file"], row["expected"], row["actual"], mark)
        console.print(t)
        console.print(
            f"  [bold]{rep['passed']}/{rep['total']}[/] pass · status accuracy {rep['status_accuracy']:.0%} · {rep['seconds']}s · "
            f"{rep['llm_calls']} LLM calls · {rep['input_tokens'] + rep['output_tokens']:,} tokens · {rep['fallbacks']} heuristic fallback(s)\n"
        )
        exit_code |= int(rep["passed"] != rep["total"])
    if args.json:
        print(json.dumps(reports, indent=2, default=str))
    return exit_code


def pending_files(inbox: Path, seen: set[str]) -> list[Path]:
    """Invoice files in the inbox not yet processed (by path + size + mtime)."""
    out = []
    for f in sorted(inbox.iterdir()):
        if f.is_file() and f.suffix.lower() in INVOICE_EXTS:
            sig = f"{f.resolve()}:{f.stat().st_size}:{f.stat().st_mtime_ns}"
            if sig not in seen:
                seen.add(sig)
                out.append(f)
    return out


def watch(settings: Settings, args: argparse.Namespace) -> int:
    """Inbox mode - stands in for the email intake: drop files in a folder and
    they are processed as they arrive. Files already in the ledger are skipped."""
    inbox = Path(args.watch)
    inbox.mkdir(parents=True, exist_ok=True)
    llm = build_llm(settings, args.llm)
    graph = build_graph(settings, llm)
    known = {str(Path(r["source_path"]).resolve()) for r in db.list_invoices(settings.db_path)}
    seen: set[str] = set()
    for f in pending_files(inbox, seen):  # prime: skip what the ledger already has
        if str(f.resolve()) not in known:
            seen.discard(f"{f.resolve()}:{f.stat().st_size}:{f.stat().st_mtime_ns}")
    console.print(Panel.fit(f"Watching [bold]{inbox}[/] every {args.interval:g}s · LLM: {llm.provider if llm else 'offline'} · Ctrl-C to stop", border_style="cyan"))
    try:
        while True:
            for f in pending_files(inbox, seen):
                time.sleep(0.2)  # let the writer finish
                render_batch_line(process_invoice(f, settings, llm, graph=graph))
            time.sleep(args.interval)
    except KeyboardInterrupt:
        console.print("\nStopped watching.")
    return 0


def show_ledger(settings: Settings) -> int:
    rows = db.list_invoices(settings.db_path)
    t = Table(title="AP ledger", box=box.ROUNDED)
    for c in ("ID", "Invoice", "Vendor", "Total", "Status", "Route", "Source", "Reviewer"):
        t.add_column(c)
    for r in rows:
        t.add_row(str(r["id"]), r["invoice_number"] or "-", (r["vendor"] or "-")[:28], f"{r['total']:,.2f} {r['currency']}" if r["total"] is not None else "-", Text(r["status"], style=STATUS_STYLE.get(r["status"], "")), r["route"] or "-", Path(r["source_path"]).name, r["reviewer"] or "")
    console.print(t)
    pays = db.list_payments(settings.db_path)
    by_cur: dict[str, float] = {}
    for p in pays:
        if p["status"] == "success":
            by_cur[p["currency"]] = by_cur.get(p["currency"], 0) + p["amount"]
    console.print(f"{len(pays)} payment(s) disbursed: " + (", ".join(f"{v:,.2f} {c}" for c, v in sorted(by_cur.items())) or "none"))
    return 0


if __name__ == "__main__":
    sys.exit(main())

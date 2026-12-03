r"""LangGraph orchestration of the four-stage workflow.

    ingest -> extract <-> self_check -> validate -> risk_screen -> policy
        policy --auto_reject--> reject_decision -----------------\               /-> pay ----\
        policy --human--------> human_decision ------------------+-> finalize --+-> notify --+-> record
        policy --standard-----> draft ---------------------------/              \-----------/
        policy --scrutiny-----> draft <-> critique (reflection) -/

Nodes return partial state updates; `events` and `llm_calls` are append-only
channels that form the audit trail.
"""

from __future__ import annotations

import json
import logging
import operator
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Callable, Optional, TypedDict

from langgraph.graph import END, START, StateGraph

from . import db
from .approval import policy as policy_engine
from .approval.reviewer import ReviewContext, critique_decision, draft_decision
from .config import Settings
from .ingestion.extractor import extract_invoice, extraction_issues
from .ingestion.loaders import IngestionError, load_document
from .llm import LLMClient, LLMConfigError
from .models import (
    Decision,
    DecisionType,
    FinalStatus,
    Finding,
    Invoice,
    PaymentResult,
    PolicyResult,
    PolicyRoute,
    RiskAssessment,
    Severity,
    SourceDocument,
    VendorNotice,
)
from .notify import draft_vendor_notice
from .payment.payments import execute_payment
from .validation.checks import ValidationContext, content_hash, run_checks, total_usd
from .validation.fraud import injection_finding, payment_change_finding, risk_finding, screen

log = logging.getLogger("invoice_agent")


class PipelineState(TypedDict, total=False):
    run_id: str
    invoice_path: str
    doc: SourceDocument
    invoice: Invoice
    extraction_method: str
    extraction_attempts: int
    extraction_issues: list[str]
    findings: list[Finding]
    risk: RiskAssessment
    risk_method: str
    total_usd: Optional[float]
    content_hash: str
    policy: PolicyResult
    review_rounds: list[dict]  # [{"draft": {...}, "critique": {...}|None, "method": str}]
    decision: Decision
    guardrail_note: Optional[str]
    payment: PaymentResult
    vendor_notice: Optional[VendorNotice]
    status: FinalStatus
    error: Optional[str]
    events: Annotated[list[dict], operator.add]
    llm_calls: Annotated[list[dict], operator.add]


def _ev(stage: str, event: str, **data: Any) -> dict:
    e = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "stage": stage, "event": event, "data": data}
    log.info(json.dumps(e, default=str))
    return e


def build_graph(settings: Settings, llm: Optional[LLMClient]):
    pol = settings.policy

    # ---------------------------------------------------------------- ingest
    def ingest(state: PipelineState) -> dict:
        try:
            doc = load_document(state["invoice_path"])
        except IngestionError as exc:
            return {"error": str(exc), "status": FinalStatus.FAILED, "events": [_ev("ingest", "load_failed", error=str(exc))]}
        return {"doc": doc, "extraction_attempts": 0, "events": [_ev("ingest", "loaded", format=doc.format, chars=len(doc.text), structured=doc.structured is not None)]}

    def extract(state: PipelineState) -> dict:
        attempt = state.get("extraction_attempts", 0) + 1
        previous = state.get("invoice") if attempt > 1 else None
        out = extract_invoice(state["doc"], llm, previous=previous, issues=state.get("extraction_issues"))
        events = [_ev("ingest", "extracted", attempt=attempt, method=out.method, invoice_number=out.invoice.invoice_number, vendor=out.invoice.vendor, total=out.invoice.total, lines=len(out.invoice.line_items), notes=out.invoice.extraction_notes)]
        events += [_ev("ingest", "llm_fallback", warning=w) for w in out.warnings]
        update: dict = {"invoice": out.invoice, "extraction_method": out.method, "extraction_attempts": attempt, "events": events}
        if out.llm_trace:
            update["llm_calls"] = [{"stage": "extract", "attempt": attempt, **out.llm_trace}]
        if previous is not None and _same_reading(previous, out.invoice):
            update["extraction_issues"] = []  # LLM re-read and confirmed: the inconsistency is in the source
            update["events"].append(_ev("ingest", "self_check_converged", detail="Re-reading confirmed the printed values; issues are in the source document."))
        return update

    def self_check(state: PipelineState) -> dict:
        if state.get("extraction_attempts", 0) > 1 and state.get("extraction_issues") == []:
            return {}
        issues = extraction_issues(state["invoice"])
        return {"extraction_issues": issues, "events": [_ev("ingest", "self_check", issues=issues, passed=not issues)]}

    def after_self_check(state: PipelineState) -> str:
        retry = (
            state.get("extraction_method") == "llm"
            and state.get("extraction_issues")
            and state.get("extraction_attempts", 0) < settings.max_extraction_attempts
        )
        return "extract" if retry else "validate"

    # -------------------------------------------------------------- validate
    def validate(state: PipelineState) -> dict:
        inv = state["invoice"]
        ctx = ValidationContext(
            inventory=db.get_inventory(settings.db_path),
            vendors=db.get_vendors(settings.db_path),
            prior_invoices=db.find_prior_invoices(settings.db_path, inv.invoice_number) if inv.invoice_number else [],
            fx_to_usd=settings.fx_to_usd,
            policy=pol,
            ledger=db.invoices_for_vendor(settings.db_path),
        )
        findings = run_checks(inv, ctx)
        if inv.extraction_notes:
            findings.append(Finding(code="extraction_corrections", severity=Severity.INFO, category="extraction", message="; ".join(inv.extraction_notes)))
        counts = {s.value: sum(1 for f in findings if f.severity == s) for s in Severity}
        return {
            "findings": findings,
            "total_usd": total_usd(inv, settings.fx_to_usd),
            "content_hash": content_hash(inv),
            "events": [_ev("validate", "checks_complete", **counts, codes=[f.code for f in findings])],
        }

    def risk_screen(state: PipelineState) -> dict:
        risk, method, trace = screen(state["doc"], state["invoice"], state["findings"], llm)
        update: dict = {"risk": risk, "risk_method": method, "events": [_ev("validate", "fraud_screen", method=method, risk_level=risk.risk_level, signals=risk.signals)]}
        extras = [f for f in (risk_finding(risk), injection_finding(state["doc"], state["invoice"]), payment_change_finding(state["doc"])) if f]
        if extras:
            update["findings"] = [*state["findings"], *extras]
            if any(f.code == "prompt_injection_attempt" for f in extras):
                update["events"].append(_ev("validate", "prompt_injection_blocked", matches=extras[-1].evidence.get("matches")))
        if trace:
            update["llm_calls"] = [{"stage": "fraud_screen", **trace}]
        return update

    # -------------------------------------------------------------- approval
    def policy_node(state: PipelineState) -> dict:
        result = policy_engine.route(state["findings"], state.get("risk"), state.get("total_usd"), pol)
        return {"policy": result, "review_rounds": [], "events": [_ev("approve", "policy_routed", route=result.route.value, reasons=result.reasons, approve_allowed=result.approve_allowed)]}

    def after_policy(state: PipelineState) -> str:
        r = state["policy"].route
        return {PolicyRoute.AUTO_REJECT: "reject_decision", PolicyRoute.HUMAN: "human_decision"}.get(r, "draft")

    def reject_decision(state: PipelineState) -> dict:
        errors = [f for f in state["findings"] if f.severity == Severity.ERROR]
        rationale = "Rejected by policy rule 1 (blocking findings): " + " ".join(f"[{f.code}] {f.message}" for f in errors)
        d = Decision(decision=DecisionType.REJECT, rationale=rationale, cited_findings=[f.code for f in errors], conditions=["Request a corrected invoice from the vendor."], confidence=1.0)
        return {"decision": d, "events": [_ev("approve", "auto_rejected", errors=[f.code for f in errors])]}

    def human_decision(state: PipelineState) -> dict:
        p = state["policy"]
        why = [f.message for f in state["findings"] if f.code in policy_engine.HUMAN_REQUIRED] or p.reasons
        d = Decision(decision=DecisionType.NEEDS_HUMAN_REVIEW, rationale="Needs a person: " + " ".join(why), cited_findings=sorted({f.code for f in state["findings"] if f.severity != Severity.INFO}), confidence=1.0)
        return {"decision": d, "events": [_ev("approve", "routed_to_human", reasons=p.reasons)]}

    def _ctx(state: PipelineState) -> ReviewContext:
        return ReviewContext(state["invoice"], state["findings"], state.get("risk"), state["policy"], pol, settings.db_path, settings.fx_to_usd)

    def draft(state: PipelineState) -> dict:
        rounds = list(state.get("review_rounds", []))
        history = [{"draft": r["draft"], "critique": r["critique"]} for r in rounds]
        decision, method, trace = draft_decision(_ctx(state), llm, history)
        rounds.append({"round": len(rounds) + 1, "draft": decision.model_dump(mode="json"), "critique": None, "method": method})
        update: dict = {"decision": decision, "review_rounds": rounds, "events": [_ev("approve", "draft", round=len(rounds), method=method, decision=decision.decision.value, rationale=decision.rationale, tools=[c["name"] for c in (trace or {}).get("tool_calls", [])])]}
        if trace:
            update["llm_calls"] = [{"stage": "approve_draft", "round": len(rounds), **trace}]
        return update

    def after_draft(state: PipelineState) -> str:
        return "critique" if state["policy"].route == PolicyRoute.SCRUTINY else "finalize"

    def critique(state: PipelineState) -> dict:
        rounds = list(state["review_rounds"])
        crit, method, trace = critique_decision(_ctx(state), state["decision"], llm)
        rounds[-1] = {**rounds[-1], "critique": crit.model_dump(mode="json")}
        update: dict = {"review_rounds": rounds, "events": [_ev("approve", "critique", round=len(rounds), method=method, verdict=crit.verdict, issues=crit.issues)]}
        if trace:
            update["llm_calls"] = [{"stage": "approve_critique", "round": len(rounds), **trace}]
        return update

    def after_critique(state: PipelineState) -> str:
        last = state["review_rounds"][-1]["critique"]
        if last["verdict"] == "revise" and len(state["review_rounds"]) < pol.max_critique_rounds:
            return "draft"
        return "finalize"

    def finalize(state: PipelineState) -> dict:
        decision = state["decision"]
        events = []
        rounds = state.get("review_rounds") or []
        if rounds and rounds[-1].get("critique") and rounds[-1]["critique"]["verdict"] == "revise" and decision.decision == DecisionType.APPROVE:
            decision = decision.model_copy(update={"decision": DecisionType.NEEDS_HUMAN_REVIEW, "rationale": decision.rationale + " [Reviewer and auditor did not converge; escalated.]"})
            events.append(_ev("approve", "no_consensus_escalation"))
        decision, note = policy_engine.apply_guardrails(decision, state["policy"])
        if note:
            events.append(_ev("approve", "guardrail_override", note=note))
        events.append(_ev("approve", "final_decision", decision=decision.decision.value, confidence=decision.confidence))
        return {"decision": decision, "guardrail_note": note, "events": events}

    def after_finalize(state: PipelineState) -> str:
        return {DecisionType.APPROVE: "pay", DecisionType.REJECT: "notify"}.get(state["decision"].decision, "record")

    def notify(state: PipelineState) -> dict:
        notice, method, trace = draft_vendor_notice(state["invoice"], state["findings"], state["decision"], llm)
        update: dict = {"vendor_notice": notice, "events": [_ev("payment", "vendor_notice_drafted" if notice else "vendor_notice_suppressed", method=method, subject=notice.subject if notice else None)]}
        if trace:
            update["llm_calls"] = [{"stage": "vendor_notice", **trace}]
        return update

    # --------------------------------------------------------------- payment
    def pay(state: PipelineState) -> dict:
        result = execute_payment(settings.db_path, state["invoice"], settings.today())
        status = {"success": FinalStatus.PAID, "nothing_due": FinalStatus.PAID, "skipped_duplicate": FinalStatus.REJECTED}.get(result.status, FinalStatus.FAILED)
        return {"payment": result, "status": status, "events": [_ev("payment", "payment_" + result.status, amount=result.amount, currency=result.currency, vendor=result.vendor, payment_id=result.payment_id, scheduled_for=result.scheduled_for, discount=result.discount_amount, reason=result.schedule_reason)]}

    def record(state: PipelineState) -> dict:
        status = state.get("status")
        if status is None:
            status = {DecisionType.REJECT: FinalStatus.REJECTED, DecisionType.NEEDS_HUMAN_REVIEW: FinalStatus.NEEDS_HUMAN_REVIEW}.get(state["decision"].decision, FinalStatus.FAILED)
        event = {FinalStatus.REJECTED: "rejection_logged", FinalStatus.NEEDS_HUMAN_REVIEW: "queued_for_review"}.get(status, "recorded")
        return {"status": status, "events": [_ev("payment", event, status=status.value)]}

    g = StateGraph(PipelineState)
    for name, fn in [
        ("ingest", ingest), ("extract", extract), ("self_check", self_check), ("validate", validate),
        ("risk_screen", risk_screen), ("policy", policy_node), ("reject_decision", reject_decision),
        ("human_decision", human_decision), ("draft", draft), ("critique", critique),
        ("finalize", finalize), ("pay", pay), ("notify", notify), ("record", record),
    ]:
        g.add_node(name, fn)
    g.add_edge(START, "ingest")
    g.add_conditional_edges("ingest", lambda s: "record" if s.get("error") else "extract", ["extract", "record"])
    g.add_edge("extract", "self_check")
    g.add_conditional_edges("self_check", after_self_check, ["extract", "validate"])
    g.add_edge("validate", "risk_screen")
    g.add_edge("risk_screen", "policy")
    g.add_conditional_edges("policy", after_policy, ["reject_decision", "human_decision", "draft"])
    g.add_edge("reject_decision", "finalize")
    g.add_edge("human_decision", "finalize")
    g.add_conditional_edges("draft", after_draft, ["critique", "finalize"])
    g.add_conditional_edges("critique", after_critique, ["draft", "finalize"])
    g.add_conditional_edges("finalize", after_finalize, ["pay", "notify", "record"])
    g.add_edge("pay", "record")
    g.add_edge("notify", "record")
    g.add_edge("record", END)
    return g.compile()


def _same_reading(a: Invoice, b: Invoice) -> bool:
    key = lambda i: (i.total, i.subtotal, i.tax_amount, i.shipping, [(li.item, li.quantity, li.unit_price, li.amount) for li in i.line_items])
    return key(a) == key(b)


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #


def process_invoice(
    path: str | Path,
    settings: Settings,
    llm: Optional[LLMClient],
    on_update: Optional[Callable[[str, dict], None]] = None,
    graph=None,
) -> dict:
    """Run one invoice end-to-end, persist the outcome, return a JSON-safe result."""
    run_id = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:6]}"
    graph = graph or build_graph(settings, llm)
    started = time.monotonic()
    state: dict = {"run_id": run_id, "invoice_path": str(path), "events": [], "llm_calls": []}
    try:
        for chunk in graph.stream(state, stream_mode="updates"):
            for node, update in chunk.items():
                if not update:
                    continue
                for k, v in update.items():
                    state[k] = state.get(k, []) + v if k in ("events", "llm_calls") else v
                if on_update:
                    on_update(node, update)
    except LLMConfigError:
        raise  # a broken setup must stop the run, not be recorded invoice by invoice
    except Exception as exc:  # safety net: one bad invoice never takes down a batch
        log.exception("pipeline crashed on %s", path)
        state["status"] = FinalStatus.FAILED
        state["error"] = f"Internal error ({type(exc).__name__}: {exc}) - nothing was paid; please retry or process manually."
        state["events"] = state["events"] + [_ev("pipeline", "crashed", error=state["error"])]
    result = build_result(state, llm, int((time.monotonic() - started) * 1000))
    _persist(settings, state, result)
    return result


def build_result(state: dict, llm: Optional[LLMClient], duration_ms: int) -> dict:
    inv: Optional[Invoice] = state.get("invoice")
    decision: Optional[Decision] = state.get("decision")
    calls = state.get("llm_calls", [])
    return {
        "run_id": state["run_id"],
        "file": Path(state["invoice_path"]).name,
        "source_path": state["invoice_path"],
        "status": state["status"].value,
        "error": state.get("error"),
        "invoice": inv.model_dump(mode="json") if inv else None,
        "total_usd": state.get("total_usd"),
        "extraction": {"method": state.get("extraction_method"), "attempts": state.get("extraction_attempts", 0)},
        "findings": [f.model_dump(mode="json") for f in state.get("findings", [])],
        "risk": state["risk"].model_dump(mode="json") if state.get("risk") else None,
        "route": state["policy"].route.value if state.get("policy") else None,
        "route_reasons": state["policy"].reasons if state.get("policy") else [],
        "review_rounds": state.get("review_rounds", []),
        "decision": decision.model_dump(mode="json") if decision else None,
        "guardrail_note": state.get("guardrail_note"),
        "payment": state["payment"].model_dump(mode="json") if state.get("payment") else None,
        "vendor_notice": state["vendor_notice"].model_dump(mode="json") if state.get("vendor_notice") else None,
        "llm": {
            "provider": llm.provider if llm else "offline",
            "model": llm.model if llm else None,
            "calls": len(calls),
            "input_tokens": sum(c.get("input_tokens", 0) for c in calls),
            "output_tokens": sum(c.get("output_tokens", 0) for c in calls),
            "trace": calls,
        },
        "duration_ms": duration_ms,
        "events": state.get("events", []),
    }


def _persist(settings: Settings, state: dict, result: dict) -> None:
    inv: Optional[Invoice] = state.get("invoice")
    decision: Optional[Decision] = state.get("decision")
    db.record_invoice(
        settings.db_path,
        run_id=result["run_id"],
        invoice_number=inv.invoice_number if inv else None,
        revision=inv.revision if inv else None,
        vendor=inv.vendor if inv else None,
        total=inv.total if inv else None,
        currency=inv.currency if inv else None,
        total_usd=result["total_usd"],
        status=result["status"],
        route=result["route"],
        decision=decision.decision.value if decision else None,
        rationale=decision.rationale if decision else result.get("error"),
        content_hash=state.get("content_hash"),
        source_path=result["source_path"],
        extracted_json=inv.model_dump_json() if inv else None,
        result_json=json.dumps(result, default=str),
    )
    db.write_events(settings.db_path, result["run_id"], result["events"])
    settings.runs_dir.mkdir(parents=True, exist_ok=True)
    (settings.runs_dir / f"{result['run_id']}.json").write_text(json.dumps(result, indent=2, default=str))

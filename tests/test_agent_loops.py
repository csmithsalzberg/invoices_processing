"""Agent behaviour with a scripted LLM: self-correction, reflection, tool use,
guardrails and graceful degradation."""

from __future__ import annotations

import json

from invoice_agent.graph import process_invoice
from invoice_agent.ingestion.parsers import heuristic_text_parse
from invoice_agent.llm import LLMError
from invoice_agent.models import Critique, Decision, DecisionType, Invoice, RiskAssessment

from .conftest import INVOICES, FakeLLM

LOW = RiskAssessment(risk_level="low", signals=[], rationale="nothing notable")


def correct_1001() -> Invoice:
    return heuristic_text_parse((INVOICES / "invoice_1001.txt").read_text())


def test_extraction_self_correction_loop(settings):
    good = correct_1001()
    misread = good.model_copy(update={"line_items": [good.line_items[0].model_copy(update={"quantity": 100}), good.line_items[1]]})
    llm = FakeLLM({Invoice: [misread, good], RiskAssessment: [LOW], Decision: [Decision(decision=DecisionType.APPROVE, rationale="Clean.", confidence=0.9)]})

    r = process_invoice(INVOICES / "invoice_1001.txt", settings, llm)

    assert r["extraction"] == {"method": "llm", "attempts": 2}
    retry_prompt = [c for c in llm.calls if c["schema"] == "Invoice"][1]["prompt"]
    assert "self-check found these inconsistencies" in retry_prompt and "subtotal" in retry_prompt
    assert r["status"] == "PAID"


def test_self_correction_stops_when_reread_confirms_source(settings):
    # INV-1013's printed total really is $50 too high: the LLM reads it the same way twice.
    from invoice_agent.ingestion.loaders import load_document

    reading = heuristic_text_parse(load_document(INVOICES / "invoice_1013.pdf").text)
    llm = FakeLLM({Invoice: [reading, reading], RiskAssessment: [LOW]})
    r = process_invoice(INVOICES / "invoice_1013.pdf", settings, llm)
    assert r["extraction"]["attempts"] == 2  # converged, did not burn a third call
    assert r["status"] == "REJECTED" and "total_mismatch" in {f["code"] for f in r["findings"]}


def test_reflection_loop_revises_draft_after_critique(settings):
    # INV-1010 has a price warning -> scrutiny route -> draft/critique loop.
    lazy = Decision(decision=DecisionType.APPROVE, rationale="Looks fine.", confidence=0.9)
    revised = Decision(decision=DecisionType.APPROVE, rationale="price_above_catalog: the $300 WidgetA line is a documented rush order.", cited_findings=["price_above_catalog"], confidence=0.8)

    def draft_with_tool(prompt, call_tool):
        stock = json.loads(call_tool("lookup_inventory", item="WidgetA"))
        assert stock["stock"] == 15
        return lazy

    llm = FakeLLM(
        {
            RiskAssessment: [LOW],
            Decision: [draft_with_tool, revised],
            Critique: [Critique(verdict="revise", issues=["price_above_catalog not addressed"]), Critique(verdict="accept")],
        }
    )
    r = process_invoice(INVOICES / "invoice_1010.txt", settings, llm)

    assert [rd["critique"]["verdict"] for rd in r["review_rounds"]] == ["revise", "accept"]
    second_draft_prompt = [c for c in llm.calls if c["schema"] == "Decision"][1]["prompt"]
    assert "price_above_catalog not addressed" in second_draft_prompt
    assert r["llm"]["trace"][1]["tool_calls"][0]["name"] == "lookup_inventory"
    assert r["status"] == "PAID" and "rush order" in r["decision"]["rationale"]


def test_no_consensus_escalates_to_human(settings):
    approve = Decision(decision=DecisionType.APPROVE, rationale="ok", confidence=0.9)
    revise = Critique(verdict="revise", issues=["still unaddressed"])
    llm = FakeLLM({RiskAssessment: [LOW], Decision: [approve] * 3, Critique: [revise] * 3})
    r = process_invoice(INVOICES / "invoice_1010.txt", settings, llm)
    assert len(r["review_rounds"]) == settings.policy.max_critique_rounds
    assert r["status"] == "NEEDS_HUMAN_REVIEW" and r["payment"] is None


def test_guardrail_blocks_llm_approval_of_high_risk_invoice(settings):
    high = RiskAssessment(risk_level="high", signals=["wire transfer"], rationale="looks like BEC")
    approve = Decision(decision=DecisionType.APPROVE, rationale="fraud_risk_high considered; approve.", cited_findings=["fraud_risk_high"], confidence=0.9)
    llm = FakeLLM({RiskAssessment: [high], Decision: [approve], Critique: [Critique(verdict="accept")]})
    r = process_invoice(INVOICES / "invoice_1010.txt", settings, llm)
    assert r["status"] == "NEEDS_HUMAN_REVIEW"
    assert r["guardrail_note"] and r["payment"] is None


def test_llm_outage_degrades_to_deterministic_agents(settings):
    down = LLMError("503 overloaded")
    llm = FakeLLM({Invoice: [down], RiskAssessment: [down], Decision: [down]})
    r = process_invoice(INVOICES / "invoice_1001.txt", settings, llm)
    assert r["extraction"]["method"] == "heuristic_fallback"
    assert r["status"] == "PAID"
    assert any(e["event"] == "llm_fallback" for e in r["events"])


def test_auto_reject_never_calls_the_approval_llm(settings):
    llm = FakeLLM({RiskAssessment: [LOW]})
    r = process_invoice(INVOICES / "invoice_1016.json", settings, llm)  # unknown item -> hard error
    assert r["status"] == "REJECTED"
    assert not [c for c in llm.calls if c["schema"] in ("Decision", "Critique")]

"""Rule-based policy engine. Decides *how* an invoice is reviewed and sets the
guardrails the LLM reviewer must stay within."""

from __future__ import annotations

from typing import Optional

from ..config import ApprovalPolicy
from ..models import Decision, DecisionType, Finding, PolicyResult, PolicyRoute, RiskAssessment, Severity

# Findings that by policy require a human, whatever the amount: each needs a
# verification an agent can't do (call the vendor, ask purchasing, ...), so
# leaving them to LLM judgment would only add variance.
HUMAN_REQUIRED = {
    "revision_of_processed_invoice",  # reconcile against what was already paid
    "possible_duplicate",  # repeat order or double billing? ask purchasing
    "possible_split_billing",  # policy rule 9
    "not_billed_to_acme",  # policy rule 10
    "payment_instruction_change",  # bank-detail changes are verified by phone, never by email
}


def route(findings: list[Finding], risk: Optional[RiskAssessment], total_usd: Optional[float], policy: ApprovalPolicy) -> PolicyResult:
    errors = [f for f in findings if f.severity == Severity.ERROR]
    warnings = [f for f in findings if f.severity == Severity.WARNING]
    amount = total_usd or 0.0

    if errors:
        return PolicyResult(
            route=PolicyRoute.AUTO_REJECT,
            reasons=[f"{len(errors)} blocking finding(s): " + ", ".join(sorted({f.code for f in errors}))],
            total_usd=total_usd,
            approve_allowed=False,
        )

    human = sorted({f.code for f in findings} & HUMAN_REQUIRED)
    if human:
        return PolicyResult(route=PolicyRoute.HUMAN, reasons=[f"Policy requires a person for: {', '.join(human)}"], total_usd=total_usd, approve_allowed=False)
    if amount > policy.human_review_threshold_usd:
        return PolicyResult(route=PolicyRoute.HUMAN, reasons=[f"${amount:,.2f} exceeds the ${policy.human_review_threshold_usd:,.0f} human-signature threshold"], total_usd=total_usd, approve_allowed=False)

    reasons: list[str] = []
    if amount > policy.vp_review_threshold_usd:
        reasons.append(f"${amount:,.2f} exceeds the ${policy.vp_review_threshold_usd:,.0f} VP-review threshold")
    if warnings:
        reasons.append(f"{len(warnings)} warning(s) to address: " + ", ".join(sorted({f.code for f in warnings})))
    high_risk = risk is not None and risk.risk_level == "high"
    if reasons:
        return PolicyResult(route=PolicyRoute.SCRUTINY, reasons=reasons, total_usd=total_usd, approve_allowed=not high_risk)
    return PolicyResult(route=PolicyRoute.STANDARD, reasons=[f"Clean invoice under ${policy.vp_review_threshold_usd:,.0f}"], total_usd=total_usd)


def apply_guardrails(decision: Decision, policy_result: PolicyResult) -> tuple[Decision, Optional[str]]:
    """The LLM may make a decision *stricter* than policy allows, never looser.
    Returns the (possibly clamped) decision and a note if it was overridden."""
    if decision.decision == DecisionType.APPROVE and not policy_result.approve_allowed:
        note = "Guardrail: automated approval is not permitted for this invoice; escalated to a human."
        clamped = decision.model_copy(update={"decision": DecisionType.NEEDS_HUMAN_REVIEW, "rationale": f"{decision.rationale} [{note}]"})
        return clamped, note
    return decision, None

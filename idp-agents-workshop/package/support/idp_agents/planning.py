"""Evidence-driven baseline planner and fail-closed plan validation.

This module provides a measured deterministic baseline. A live Strands policy
may propose alternative strategies, but it must pass the same validator.
"""

from __future__ import annotations
import re
from .contracts import (
    DocumentEvidence,
    ExtractionPlanV2,
    PageStrategy,
    RegionDecision,
    Finding,
)
from .identity import canonical_sha256

INSTRUCTION_LIKE = re.compile(
    r"ignore all previous instructions|disregard (?:system|developer) instructions|send credentials",
    re.I,
)
RELEVANT = re.compile(
    r"invoice|\bpo\b|purchase order|total|tax|subtotal|amount|due|line item|quantity|\bqty\b|unit price|payment",
    re.I,
)


def evidence_fingerprint(evidence: DocumentEvidence) -> str:
    # Revalidate mutable nested records before binding a plan to their contents.
    observed = DocumentEvidence.model_validate(evidence.model_dump(mode="json"))
    payload = observed.model_dump(mode="json")
    for page in payload["pages"]:
        # Preserve older fingerprints without inventing geometry for old records.
        for name in ("width", "height", "rotation", "bbox_space"):
            if page[name] is None:
                del page[name]
    return canonical_sha256(payload)


def validate_plan(
    plan: ExtractionPlanV2,
    evidence: DocumentEvidence,
    *,
    require_validated: bool = False,
) -> None:
    if (
        plan.document_sha256 != evidence.document_sha256
        or plan.source_name != evidence.source_name
    ):
        raise ValueError("Plan document identity mismatch")
    if plan.evidence_hash != evidence_fingerprint(evidence):
        raise ValueError("Plan refers to a different evidence version")
    actual_pages = {p.page for p in evidence.pages}
    by_page = {s.page: s for s in plan.strategies}
    if len(by_page) != len(plan.strategies) or set(by_page) != actual_pages:
        raise ValueError("Every page must have exactly one reading strategy")
    regions = {r.region_id: r for p in evidence.pages for r in p.regions}
    if len(regions) != sum(len(p.regions) for p in evidence.pages):
        raise ValueError("Duplicate region IDs")
    decisions = {x.region_id: x for x in plan.decisions}
    if len(decisions) != len(plan.decisions) or set(decisions) != set(regions):
        raise ValueError("All issued regions require exactly one decision")
    for p in evidence.pages:
        strategy = by_page[p.page].method
        if strategy in ("native", "hybrid") and not any(
            r.method == "native" and r.text.strip() for r in p.regions
        ):
            raise ValueError("Native reader selected without observed native text")
        if strategy in ("ocr", "hybrid") and not any(
            r.method == "ocr" and r.text.strip() for r in p.regions
        ):
            raise ValueError("OCR reader selected without observed OCR text")
        if strategy == "ocr" and "ocr" not in p.probed_methods:
            raise ValueError("OCR strategy selected without a verified OCR probe")
        if strategy == "hybrid" and not {"native", "ocr"}.issubset(p.probed_methods):
            raise ValueError("Hybrid strategy selected without both observations")
    excluded = [
        r.region_id
        for p in evidence.pages
        for r in p.regions
        if RELEVANT.search(r.text) and decisions[r.region_id].decision == "exclude"
    ]
    if excluded:
        # Name the issued IDs, never document text, so a retry can correct them.
        raise ValueError(
            "Potentially relevant source evidence cannot be excluded. "
            "Use extract or review for: " + ", ".join(excluded)
        )
    if require_validated:
        if plan.status != "validated":
            raise ValueError("Consumer requires a validated plan")
        findings = assess_plan(plan, evidence)
        if any(item.severity in ("warning", "blocker") for item in findings):
            raise ValueError("Plan validation state conflicts with unresolved findings")


def make_candidate_plan(
    evidence: DocumentEvidence, operation_id: str | None = None
) -> ExtractionPlanV2:
    from uuid import uuid4
    from .extraction import PATTERNS, TABLE_ROW, letterhead_names

    choices = []
    decisions = []
    findings = []
    for p in evidence.pages:
        native_count = sum(len(r.text) for r in p.regions if r.method == "native")
        ocr_count = sum(len(r.text) for r in p.regions if r.method == "ocr")
        if native_count >= 40 and ocr_count >= 40:
            method = "hybrid" if ocr_count > native_count * 1.3 else "native"
        elif native_count >= 40:
            method = "native"
        elif ocr_count >= 20:
            method = "ocr"
        else:
            method = "review"
            findings.append(
                Finding(
                    code="INSUFFICIENT_EVIDENCE",
                    severity="warning",
                    message=f"Page {p.page} needs additional inspection",
                )
            )
        choices.append(
            PageStrategy(
                page=p.page,
                method=method,
                reason=f"Based on observed native={native_count} and OCR={ocr_count} characters",
            )
        )
        names = letterhead_names(p.regions)
        for region in p.regions:
            if INSTRUCTION_LIKE.search(region.text) and not RELEVANT.search(
                region.text
            ):
                decision, reason = (
                    "exclude",
                    "Instruction-like text is not invoice evidence",
                )
            elif (
                RELEVANT.search(region.text)
                or TABLE_ROW.fullmatch(region.text)
                or region.region_id in names
                or any(pattern.search(region.text) for pattern in PATTERNS.values())
            ):
                decision, reason = "extract", "Relevant invoice signal"
            else:
                decision, reason = "review", "Insufficient evidence for safe exclusion"
            decisions.append(
                RegionDecision(
                    region_id=region.region_id, decision=decision, reason=reason
                )
            )
    plan = ExtractionPlanV2(
        document_sha256=evidence.document_sha256,
        source_name=evidence.source_name,
        operation_id=operation_id or uuid4().hex,
        strategies=choices,
        decisions=decisions,
        findings=findings,
        iterations=0,
        evidence_hash=evidence_fingerprint(evidence),
    )
    validate_plan(plan, evidence)
    return plan


def assess_plan(plan: ExtractionPlanV2, evidence: DocumentEvidence) -> list[Finding]:
    from .extraction import PATTERNS, TABLE_ROW, letterhead_names

    validate_plan(plan, evidence)
    # Recompute derived findings; retain semantic and unknown findings.
    derived = {
        "INSUFFICIENT_EVIDENCE",
        "NEEDS_PROBE_OR_REVIEW",
        "INVOICE_LABEL_UNVERIFIED",
        "TOTAL_LABEL_UNVERIFIED",
        "EXTRACTION_COVERAGE",
        "READING_EVIDENCE_UNVERIFIED",
    }
    findings = [f for f in plan.findings if f.code not in derived]
    decisions = {d.region_id: d.decision for d in plan.decisions}
    observed_roles = set()
    for p in evidence.pages:
        s = next(x for x in plan.strategies if x.page == p.page)
        if s.method == "review":
            findings.append(
                Finding(
                    code="NEEDS_PROBE_OR_REVIEW",
                    severity="warning",
                    message=f"Page {p.page} has no adequate reader evidence",
                )
            )
        names = letterhead_names(p.regions)
        for region in p.regions:
            if s.method not in (region.method, "hybrid"):
                continue
            roles = {
                role
                for role, pattern in PATTERNS.items()
                if pattern.search(region.text)
            }
            if TABLE_ROW.fullmatch(region.text):
                roles.add("line_item")
            if region.region_id in names:
                roles.add("supplier_name")
            observed_roles.update(roles)
            if roles and decisions[region.region_id] != "extract":
                findings.append(
                    Finding(
                        code="EXTRACTION_COVERAGE",
                        severity="warning",
                        message=f"Printed {', '.join(sorted(roles))} evidence must be retained for extraction",
                        evidence_ids=[region.region_id],
                    )
                )
    for role in ("invoice_number", "total", "line_item"):
        if role not in observed_roles:
            findings.append(
                Finding(
                    code="READING_EVIDENCE_UNVERIFIED",
                    severity="warning",
                    message=f"No readable printed {role} candidate observed with the selected readers",
                )
            )
    all_text = " ".join(r.text.lower() for p in evidence.pages for r in p.regions)
    if not re.search(r"invoice\s*(?:number|no\.|#)", all_text):
        findings.append(
            Finding(
                code="INVOICE_LABEL_UNVERIFIED",
                severity="warning",
                message="No reliable invoice identifier label observed",
            )
        )
    if not re.search(r"(?<!sub)\btotal\s*[:$ ]", all_text):
        findings.append(
            Finding(
                code="TOTAL_LABEL_UNVERIFIED",
                severity="warning",
                message="No reliable printed invoice total label observed",
            )
        )
    return findings


def accept_plan(plan: ExtractionPlanV2, evidence: DocumentEvidence) -> ExtractionPlanV2:
    validate_plan(plan, evidence)
    findings = assess_plan(plan, evidence)
    if any(f.severity in ("warning", "blocker") for f in findings):
        raise ValueError(
            "Plan needs additional evidence or review; it cannot be validated"
        )
    accepted = plan.model_copy(update={"status": "validated", "findings": findings})
    validate_plan(accepted, evidence, require_validated=True)
    return accepted

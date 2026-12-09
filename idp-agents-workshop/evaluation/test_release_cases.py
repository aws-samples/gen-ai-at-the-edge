"""Offline check: the deterministic pipeline meets the release criterion on all five cases.

Run from workshop-studio-dev with the dev suite: pytest tests evaluation
Deterministic plans and selections stand in for the agents, so this checks the cases,
readers and validators. The live release evaluation in Lab 2 checks the agents.
"""

import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import workshop  # noqa: E402  The completed package copy.
from app.lab2_extraction import check_selection
from idp_agents import release_evaluation as rel
from idp_agents.contracts import RegionDecision
from idp_agents.extraction import TABLE_ROW, candidate_catalog, select_fields
from idp_agents.extraction import finalize_export
from idp_agents.pdf_worker import add_ocr_evidence, probe_ocr, profile_document
from idp_agents.planning import accept_plan, make_candidate_plan

EVALUATION = rel.load_cases(workshop.ROOT)


def deterministic_run(case):
    """Plan with OCR on image-only pages, then extract with deterministic selection."""
    pdf = rel.case_pdf(workshop.ROOT, case)
    evidence = profile_document(pdf, pdf.parent, case["sha256"])
    for page in evidence.pages:
        if not page.native_text_present:
            probe = probe_ocr(pdf, pdf.parent, case["sha256"], page.page)
            evidence = add_ocr_evidence(evidence, page.page, probe)
    plan = make_candidate_plan(evidence)
    rows = {r.region_id for p in evidence.pages for r in p.regions}
    rows = {r for r in rows if TABLE_ROW.fullmatch(_text(evidence, r))}
    plan.decisions = [
        (
            RegionDecision(
                region_id=d.region_id, decision="extract", reason="Table row"
            )
            if d.region_id in rows
            else d
        )
        for d in plan.decisions
    ]
    reasons = rel.review_reasons(plan, evidence)
    if reasons:
        return rel.outcome("planning", [], reasons=reasons)["output"]
    plan = accept_plan(plan, evidence)
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    route = check_selection(selection, catalog, plan, evidence)
    if route["route"] != "export":
        return rel.outcome("extraction", [], reasons=[route["feedback"]])["output"]
    export = finalize_export(
        plan, evidence, catalog, selection, reviewed_evidence_hash=plan.evidence_hash
    )
    return rel.outcome("export", [], fields=export.values)["output"]


def _text(evidence, region_id):
    return next(
        r.text for p in evidence.pages for r in p.regions if r.region_id == region_id
    )


@pytest.mark.parametrize("case", EVALUATION["cases"], ids=lambda c: c["id"])
def test_deterministic_pipeline_meets_the_release_criterion(case):
    if shutil.which("tesseract") is None:
        pytest.skip("Native Tesseract is required for the OCR check")
    actual, expected = deterministic_run(case), case["expected"]
    if expected["route"] == "export":
        assert rel.amount_mismatches(actual, case, EVALUATION["amount_fields"]) == []
    else:
        assert actual["stage"] == expected["stage"]
        assert expected["reason"] in actual["reasons"]

"""Offline check: the reference pipeline routes both evaluation invoices to review.

Run from workshop-studio-dev with the dev suite: pytest tests evaluation
The dev suite's workshop module supplies the package and the Lab 2 module that the
notebook writes. This is a deterministic routing check, not a live agent evaluation.
"""

import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import workshop  # noqa: E402,F401  The completed package copy.
from idp_agents.contracts import RegionDecision
from idp_agents.extraction import TABLE_ROW, candidate_catalog, select_fields
from idp_agents.pdf_worker import add_ocr_evidence, probe_ocr, profile_document
from idp_agents.planning import accept_plan, assess_plan, make_candidate_plan
from app.lab2_extraction import check_selection

INVOICES = Path(__file__).resolve().parent / "invoices"
CASES = ["invoice-missing-number", "invoice-inconsistent-total"]


def observe(pdf: Path):
    """Profile and OCR both pages, then propose a plan that extracts the printed rows."""
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    evidence = profile_document(pdf, pdf.parent, digest)
    for page in (1, 2):
        evidence = add_ocr_evidence(
            evidence, page, probe_ocr(pdf, pdf.parent, digest, page)
        )
    plan = make_candidate_plan(evidence)
    rows = {
        r.region_id
        for p in evidence.pages
        for r in p.regions
        if TABLE_ROW.fullmatch(r.text)
    }
    plan.decisions = [
        (
            RegionDecision(
                region_id=d.region_id, decision="extract", reason="Printed table row"
            )
            if d.region_id in rows
            else d
        )
        for d in plan.decisions
    ]
    return plan, evidence


@pytest.fixture(scope="module", params=CASES)
def case(request):
    if shutil.which("tesseract") is None:
        pytest.skip("Native Tesseract is required for the OCR check")
    pdf = INVOICES / f"{request.param}.pdf"
    truth = json.loads(pdf.with_suffix(".json").read_text())
    assert hashlib.sha256(pdf.read_bytes()).hexdigest() == truth["document_sha256"]
    return truth, *observe(pdf)


def test_planning_stops_for_review_when_the_invoice_number_is_missing(case):
    truth, plan, evidence = case
    if truth["expected"]["stage"] != "planning":
        pytest.skip("Plan is expected to pass")
    findings = assess_plan(plan, evidence)
    assert [f.code for f in findings] == truth["expected"]["finding_codes"]
    assert truth["expected"]["reason"] in {f.message for f in findings}
    with pytest.raises(ValueError, match="cannot be validated"):
        accept_plan(plan, evidence)


def test_extraction_reads_the_printed_values_and_routes_the_total_to_review(case):
    truth, plan, evidence = case
    if truth["expected"]["stage"] != "extraction":
        pytest.skip("Planning stops this case")
    plan = accept_plan(plan, evidence)
    catalog = candidate_catalog(plan, evidence)
    values = truth["values"]
    role = lambda r: {c.value for c in catalog if c.role == r}  # noqa: E731
    assert role("invoice_number") == {values["invoice_number"]}
    assert role("purchase_order") == {values["purchase_order"]}
    assert role("total") == {values["printed_invoice_total"]}
    lines = sorted(role("line_item"))
    assert [line.split()[0] for line in lines] == ["ITEM-A", "ITEM-B"]
    for line, item in zip(lines, values["line_items"]):
        assert line.split()[-3:] == [
            item["quantity"],
            item["unit_price"],
            item["printed_line_amount"],
        ]
    route = check_selection(select_fields(catalog), catalog, plan, evidence)
    assert route == {"route": "review", "feedback": truth["expected"]["reason"]}

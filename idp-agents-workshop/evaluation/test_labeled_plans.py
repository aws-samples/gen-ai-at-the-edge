"""Offline check: the labeled calibration plans agree with the deterministic validators.

Run from workshop-studio-dev with the dev suite: pytest tests evaluation
This checks the labels, not the live plan evaluator. Lab 1 measures the evaluator.
"""

import hashlib
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
import workshop  # noqa: E402  The completed package copy.
from idp_agents.pdf_worker import add_ocr_evidence, probe_ocr, profile_document
from idp_agents.planning import accept_plan, assess_plan, validate_plan

from idp_agents.calibration import (
    agreement,
    build_plan,
    changed_regions,
    load_labels,
    verdict_of,
)
from idp_agents.contracts import Finding

LABELS = load_labels(workshop.PACKAGE / "labs/calibration/labeled-plans.json")
CASES = {case["id"]: case for case in LABELS["cases"]}


@pytest.fixture(scope="module")
def evidence():
    if shutil.which("tesseract") is None:
        pytest.skip("Native Tesseract is required for the OCR check")
    pdf = workshop.INVOICES / LABELS["invoice"]
    digest = hashlib.sha256(pdf.read_bytes()).hexdigest()
    assert digest == LABELS["document_sha256"]
    observed = profile_document(pdf, pdf.parent, digest)
    for page in observed.pages:
        if not page.native_text_present:
            probe = probe_ocr(pdf, pdf.parent, digest, page.page)
            observed = add_ocr_evidence(observed, page.page, probe)
    return observed


def test_the_set_is_balanced_with_unique_ids():
    labels = [case["label"] for case in LABELS["cases"]]
    assert len(CASES) == len(labels) == 10
    assert labels.count("pass") == labels.count("fail") == 5


@pytest.mark.parametrize("case_id", CASES)
def test_every_case_reaches_the_plan_evaluator(case_id, evidence):
    # validate_plan runs before semantic review, so each case must pass it.
    plan = build_plan(CASES[case_id], evidence)
    validate_plan(plan, evidence)
    assert CASES[case_id]["changes"] == [] or changed_regions(CASES[case_id], evidence)


@pytest.mark.parametrize(
    "case_id", [k for k, c in CASES.items() if c["label"] == "pass"]
)
def test_pass_cases_are_accepted(case_id, evidence):
    accept_plan(build_plan(CASES[case_id], evidence), evidence)


@pytest.mark.parametrize(
    "case_id", [k for k, c in CASES.items() if c["label"] == "fail"]
)
def test_fail_cases_have_a_coverage_finding_on_the_changed_regions(case_id, evidence):
    case = CASES[case_id]
    findings = assess_plan(build_plan(case, evidence), evidence)
    flagged = {
        rid
        for f in findings
        if f.code == "EXTRACTION_COVERAGE" and f.severity == "warning"
        for rid in f.evidence_ids
    }
    assert changed_regions(case, evidence) <= flagged
    with pytest.raises(ValueError, match="cannot be validated"):
        accept_plan(build_plan(case, evidence), evidence)


def test_agreement_counts_false_passes_and_false_fails():
    verdicts = {case["id"]: case["label"] for case in LABELS["cases"]}
    verdicts["pass-baseline"], verdicts["fail-total-reviewed"] = "fail", "pass"
    result = agreement(LABELS, verdicts)
    assert result["agreement"] == 0.8 and result["false_pass"] == 1
    assert result["false_fail"] == 1 and result["fail_detection"] == 0.8
    assert result["disagreements"] == ["pass-baseline", "fail-total-reviewed"]
    with pytest.raises(ValueError, match="exactly one evaluator verdict"):
        agreement(LABELS, {"pass-baseline": "pass"})


def test_verdict_requires_exactly_one_pass_or_fail():
    verdict = Finding(
        code="SEMANTIC_VERDICT", severity="info", message="Evaluator verdict: fail"
    )
    advisory = Finding(code="SEMANTIC_ADVISORY", severity="info", message="note")
    assert verdict_of([advisory, verdict]) == "fail"
    for findings in ([advisory], [verdict, verdict]):
        with pytest.raises(ValueError, match="single pass or fail"):
            verdict_of(findings)

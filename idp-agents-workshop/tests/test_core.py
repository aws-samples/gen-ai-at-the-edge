import json
from pathlib import Path
import pytest
from idp_agents.identity import sha256_file
from idp_agents.pdf_worker import profile_document, add_ocr_evidence
from idp_agents.planning import (
    RELEVANT,
    make_candidate_plan,
    validate_plan,
    accept_plan,
)
from idp_agents.artifacts import atomic_json, load_plan
from idp_agents.extraction import (
    candidate_catalog,
    select_fields,
    resolve_and_validate,
    finalize_export,
)
from idp_agents.contracts import Region

from workshop import FIXTURES, ROOT  # completed copy of the participant package

F = FIXTURES


def electronic():
    p = FIXTURES / "invoice-electronic.pdf"
    ev = profile_document(p, F, sha256_file(p))
    plan = accept_plan(make_candidate_plan(ev), ev)
    return ev, plan


def test_electronic_profile_and_plan():
    ev, plan = electronic()
    assert ev.pages[0].native_text_present
    assert plan.strategies[0].method == "native"
    assert plan.status == "validated"


def test_scanned_requires_more_evidence():
    p = FIXTURES / "invoice-scanned.pdf"
    ev = profile_document(p, FIXTURES, sha256_file(p))
    plan = make_candidate_plan(ev)
    assert plan.strategies[0].method == "review"
    with pytest.raises(ValueError):
        accept_plan(plan, ev)


def test_source_mismatch_and_invented_region_rejected():
    ev, plan = electronic()
    bad = plan.model_copy(deep=True)
    bad.decisions[0].region_id = "invented"
    with pytest.raises(ValueError):
        validate_plan(bad, ev)
    with pytest.raises(PermissionError):
        profile_document(FIXTURES / "invoice-electronic.pdf", FIXTURES, "0" * 64)


def test_wrongly_excluded_regions_are_named():
    ev, plan = electronic()
    relevant = [
        r.region_id for p in ev.pages for r in p.regions if RELEVANT.search(r.text)
    ]
    assert len(relevant) >= 2
    bad = plan.model_copy(deep=True)
    for decision in bad.decisions:
        if decision.region_id in relevant[:2]:
            decision.decision = "exclude"
    with pytest.raises(ValueError) as error:
        validate_plan(bad, ev)
    assert str(error.value).endswith("for: " + ", ".join(relevant[:2]))
    assert len(str(error.value)) <= 500
    validate_plan(plan, ev)


def test_export_validation_and_review_binding():
    ev, plan = electronic()
    candidates = candidate_catalog(plan, ev)
    selection = select_fields(candidates)
    payload, checks = resolve_and_validate(selection, candidates)
    assert all(checks.values())
    assert payload["values"]["total"] == "220.00"
    with pytest.raises(PermissionError):
        finalize_export(plan, ev, candidates, selection, reviewed_evidence_hash="bad")
    artifact = finalize_export(
        plan, ev, candidates, selection, reviewed_evidence_hash=plan.evidence_hash
    )
    assert artifact.values["invoice_number"] == "INV-2026-1842"
    assert artifact.values["purchase_order"] == "PO-884210"


def test_export_fails_on_wrong_total():
    ev, plan = electronic()
    catalog = candidate_catalog(plan, ev)
    changed = [c.model_copy() for c in catalog]
    total = next(c for c in changed if c.role == "total")
    total.value = "999.00"
    with pytest.raises(ValueError):
        resolve_and_validate(select_fields(changed), changed)


def test_atomic_plan_load(tmp_path):
    ev, plan = electronic()
    path = tmp_path / "plan.json"
    atomic_json(path, plan)
    assert load_plan(path, ev, require_validated=True).plan_id == plan.plan_id
    modified = ev.model_copy(deep=True)
    modified.pages[0].regions[0].text = "different"
    with pytest.raises(ValueError):
        load_plan(path, modified, require_validated=True)


def test_export_rejects_forged_catalog_even_with_balanced_arithmetic():
    ev, plan = electronic()
    catalog = candidate_catalog(plan, ev)
    changed = [c.model_copy(deep=True) for c in catalog]
    # Tampered candidate values are not issued source observations.
    next(c for c in changed if c.role == "invoice_number").value = "FORGED-123"
    selection = select_fields(changed)
    with pytest.raises(PermissionError):
        finalize_export(
            plan, ev, changed, selection, reviewed_evidence_hash=plan.evidence_hash
        )


def test_cannot_promote_scanned_review_plan_by_editing_status():
    path = FIXTURES / "invoice-scanned.pdf"
    ev = profile_document(path, FIXTURES, sha256_file(path))
    candidate = make_candidate_plan(ev)
    candidate.status = "validated"
    with pytest.raises(ValueError):
        validate_plan(candidate, ev, require_validated=True)


@pytest.mark.parametrize("field", ["subtotal_id", "tax_id"])
def test_printed_optional_fields_cannot_be_omitted(field):
    ev, plan = electronic()
    catalog = candidate_catalog(plan, ev)
    selection = select_fields(catalog).model_copy(update={field: None})
    with pytest.raises(ValueError, match="must be selected"):
        resolve_and_validate(selection, catalog)

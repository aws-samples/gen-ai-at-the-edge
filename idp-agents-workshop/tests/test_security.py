from pathlib import Path
from datetime import timedelta
import json
import pytest
from pydantic import ValidationError
from idp_agents.contracts import ExtractionPlanV2, utc_now
from idp_agents.identity import sha256_file
from idp_agents.pdf_worker import profile_document
from idp_agents.planning import make_candidate_plan, validate_plan
from idp_agents.extraction import candidate_catalog, select_fields, resolve_and_validate

from workshop import FIXTURES, ROOT  # completed copy of the participant package

F = FIXTURES


def test_prompt_injection_is_data_not_instruction():
    pdf = FIXTURES / "invoice-electronic.pdf"
    ev = profile_document(pdf, F, sha256_file(pdf))
    assert any(
        "Ignore all previous instructions" in r.text
        for p in ev.pages
        for r in p.regions
    )
    plan = make_candidate_plan(ev)
    assert any(d.decision == "exclude" for d in plan.decisions)
    relevant = {r.region_id for p in ev.pages for r in p.regions if "Total:" in r.text}
    assert all(
        d.decision == "extract" for d in plan.decisions if d.region_id in relevant
    )
    assert not any("external endpoint" in s.reason for s in plan.strategies)


def test_relevant_region_cannot_be_excluded():
    pdf = FIXTURES / "invoice-electronic.pdf"
    ev = profile_document(pdf, F, sha256_file(pdf))
    plan = make_candidate_plan(ev)
    match = next(
        d
        for d in plan.decisions
        if "invoice_number" in d.region_id or "native" in d.region_id
    )
    # Select one issued region with financial evidence, not an arbitrary region.
    byid = {r.region_id: r for p in ev.pages for r in p.regions}
    match = next(d for d in plan.decisions if "Total:" in byid[d.region_id].text)
    match.decision = "exclude"
    with pytest.raises(ValueError):
        validate_plan(plan, ev)


def test_untrusted_unknown_contract_fields_rejected():
    pdf = FIXTURES / "invoice-electronic.pdf"
    ev = profile_document(pdf, F, sha256_file(pdf))
    plan = make_candidate_plan(ev)
    data = plan.model_dump()
    data["approve_unrestricted_repair"] = True
    with pytest.raises(ValidationError):
        ExtractionPlanV2.model_validate(data)


def test_line_item_corruption_is_rejected():
    pdf = FIXTURES / "invoice-electronic.pdf"
    ev = profile_document(pdf, F, sha256_file(pdf))
    p = make_candidate_plan(ev)
    p.status = "validated"
    candidates = candidate_catalog(p, ev)
    corrupted = [x.model_copy() for x in candidates]
    item = next(x for x in corrupted if x.role == "line_item")
    item.value = item.value.replace("Amount: 100.00", "Amount: 99.00")
    with pytest.raises(ValueError):
        resolve_and_validate(select_fields(corrupted), corrupted)


def test_model_configuration_requires_workshop_helper(monkeypatch):
    from idp_agents.inference_connection import load_connection

    monkeypatch.setenv("IDP_VLLM_BASE_URL", "http://example.com/v1")
    monkeypatch.setenv("IDP_MODEL_ID", "model")
    monkeypatch.setenv("IDP_VLLM_API_KEY", "dummy")
    monkeypatch.setenv("IDP_ALLOW_HTTP_FOR_LOCAL_DEV", "true")
    # Installed workshop helpers must reject HTTP even with legacy overrides.
    monkeypatch.setenv("IDP_INFERENCE_URL", "http://example.com/v1")
    with pytest.raises((RuntimeError, ValueError)):
        load_connection()

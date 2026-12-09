"""Normal invoice acceptance and isolated human review, not live-model evidence."""

from pathlib import Path
import json
import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from idp_agents.artifacts import record_incident
from idp_agents.contracts import Finding
from idp_agents.extraction import (
    PATTERNS,
    TABLE_ROW,
    candidate_catalog,
    select_fields,
    resolve_and_validate,
)
from idp_agents.identity import sha256_file
from idp_agents.pdf_worker import profile_document
from idp_agents.planning import (
    make_candidate_plan,
    accept_plan,
    assess_plan,
    evidence_fingerprint,
)
from scripts import check_happy_flow as qualification
from test_deployment_contract import checkpoint, deployed

from workshop import FIXTURES, ROOT  # completed copy of the participant package

SOURCE = FIXTURES / "invoice-electronic.pdf"


def test_qualification_stops_without_leaking_provider_errors(
    tmp_path, monkeypatch, capsys
):
    def missing():
        raise ValueError("Provider token must never appear")

    monkeypatch.setattr(qualification, "load_connection", missing)
    assert asyncio.run(qualification.check(1, root=tmp_path)) == 1
    reports = list((tmp_path / "outputs/qualification").glob("*.json"))
    assert len(reports) == 1
    report = json.loads(reports[0].read_text())
    assert report["last_attempt"]["status"] == "blocked"
    assert report["last_attempt"]["step"] == "load assigned inference configuration"
    assert report["build_runs"] == [] and report["deployments"] == {}
    assert not (tmp_path / "outputs/lab1-execution-mode.json").exists()
    assert "Provider token" not in reports[0].read_text() + capsys.readouterr().out


@pytest.mark.parametrize(
    "zone,state,accepted",
    [
        ("us-west-2-lax-1b", "running", True),
        ("us-west-2-lax-1b", "running", True),
        ("us-west-2-phx-2a", "running", False),
        ("us-west-2a", "running", False),
        ("us-west-2-lax-1b", "stopped", False),
    ],
)
def test_qualification_requires_running_los_angeles_assignment(
    monkeypatch, zone, state, accepted
):
    placement = {"zone": zone, "state": state}
    session = SimpleNamespace(
        client=lambda *args, **kwargs: SimpleNamespace(close=lambda: None)
    )
    monkeypatch.setattr(qualification.publisher, "_session", lambda: session)
    monkeypatch.setattr(
        qualification, "verify_local_zone_instance", lambda *args: placement
    )
    if accepted:
        assert (
            qualification.assigned_placement({"instance_id": "assigned"}) == placement
        )
    else:
        with pytest.raises(ValueError, match="Los Angeles"):
            qualification.assigned_placement({"instance_id": "assigned"})


def test_qualification_builds_real_tar_pair_and_reloads_checkpoint(
    deployed, monkeypatch
):
    """Only automated control-flow doubles. This does not attest live inference."""
    from idp_agents.contracts import DocumentEvidence, ExtractionPlanV2
    from idp_agents.extraction import finalize_export
    from idp_agents.lab1_support import DocumentWorkspace

    root, target, _, _ = deployed
    evidence = DocumentEvidence.model_validate_json(
        (root / "outputs/lab1-evidence.json").read_text()
    )
    plan = ExtractionPlanV2.model_validate_json(
        (root / "outputs/lab1-validated-plan.json").read_text()
    )
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    exported = finalize_export(
        plan, evidence, catalog, selection, reviewed_evidence_hash=plan.evidence_hash
    )
    audit = {
        "activated": True,
        "events": [
            {"name": name, "phase": "after", "status": "success"}
            for name in ("inspect_invoice", "probe_invoice_page")
        ],
    }

    @asynccontextmanager
    async def model():
        yield object()

    async def evaluator(*args, **kwargs):
        return evidence, plan, []

    async def extraction(*args, **kwargs):
        return {"export": exported, "attempts": []}

    async def readiness(*args):
        return "READY"

    monkeypatch.setattr(qualification, "open_vllm_model", model)
    authored = {
        "lab1_tools": SimpleNamespace(DocumentWorkspace=DocumentWorkspace),
        "lab1_agent": SimpleNamespace(
            build_planning_agent=lambda *args: (object(), audit)
        ),
        "lab1_planning": SimpleNamespace(
            evaluator_optimizer=evaluator, semantic_review=None
        ),
        "lab2_extraction": SimpleNamespace(run_extraction=extraction),
    }
    monkeypatch.setattr(
        qualification, "load_participant_module", lambda root, name: authored[name]
    )
    monkeypatch.setattr(
        qualification, "load_connection", lambda: SimpleNamespace(model_id="test-only")
    )
    monkeypatch.setattr(qualification, "verify_connection", lambda *args: None)
    monkeypatch.setattr(qualification, "check_live_inference", readiness)
    monkeypatch.setattr(qualification.publisher, "load_deployment", lambda: target)
    monkeypatch.setattr(
        qualification, "assigned_placement", lambda *args: {"zone": "us-west-2-lax-1b"}
    )
    assert asyncio.run(qualification.check(1, root=root)) == 0
    record = json.loads(
        next((root / "outputs/qualification").glob("*.json")).read_text()
    )
    assert record["last_attempt"]["status"] == "passed"
    assert not record["deployments"]
    planning = record["build_runs"][0]["releases"]["planning"]
    extracted = record["build_runs"][0]["releases"]["extraction"]
    assert extracted["parent_release_sha256"] == planning["sha256"]
    for release in (planning, extracted):
        assert Path(release["path"]).name == release["sha256"] + ".tar.gz"
        assert qualification.publisher._release(root, target, release).is_file()

    changed = json.loads((FIXTURES / "reference-ocr-invoice.json").read_text())
    changed["values"]["line_items"][1]["quantity"] = "3"
    with pytest.raises(ValueError, match="line items"):
        qualification.verify_checkpoint(plan, evidence, changed)

    async def failed_evaluator(*args, **kwargs):
        raise RuntimeError("Never record this provider credential")

    authored["lab1_planning"].evaluator_optimizer = failed_evaluator
    assert asyncio.run(qualification.check(1, root=root)) == 1
    receipt = json.loads((root / "outputs/lab1-execution-mode.json").read_text())
    assert receipt["status"] == "blocked" and receipt["incident"]
    assert (
        json.loads((root / "outputs/lab2-execution-mode.json").read_text())["status"]
        == "pending"
    )
    incident = (root / "outputs/incidents" / receipt["incident"]).read_text()
    reports = [p.read_text() for p in (root / "outputs/qualification").glob("*.json")]
    assert "provider credential" not in incident + "".join(reports)


def test_failed_parent_requalification_invalidates_previous_passes(
    tmp_path, monkeypatch
):
    from idp_agents.artifacts import atomic_json

    path = tmp_path / "outputs/qualification" / ("a" * 32 + ".json")
    atomic_json(
        path,
        {
            "schema_version": "idp-qualification-v1",
            "build_runs": [],
            "deployments": {"planning": {"old": True}, "extraction": {"old": True}},
        },
    )

    def missing():
        raise ValueError("No assigned inference")

    monkeypatch.setattr(qualification, "load_connection", missing)
    assert (
        asyncio.run(
            qualification.check(root=tmp_path, phase="planning", record_path=path)
        )
        == 1
    )
    report = json.loads(path.read_text())
    assert not report["deployments"] and report["last_attempt"]["status"] == "blocked"


def test_qualification_rejects_unsafe_report_and_unqualified_parent(tmp_path):
    with pytest.raises(ValueError, match="outputs/qualification"):
        asyncio.run(
            qualification.check(
                root=tmp_path, phase="planning", record_path=tmp_path / "untrusted.json"
            )
        )
    record = {"build_runs": [{"releases": {"extraction": {}}}], "deployments": {}}
    with pytest.raises(ValueError, match="planning deployment"):
        asyncio.run(
            qualification.deployed_check(
                tmp_path, "extraction", {}, {}, record, tmp_path / "unused.json"
            )
        )


@pytest.fixture
def normal():
    evidence = profile_document(SOURCE, SOURCE.parent, sha256_file(SOURCE))
    return evidence, accept_plan(make_candidate_plan(evidence), evidence)


@pytest.mark.parametrize(
    "role", ["invoice_number", "total", "line_item", "purchase_order"]
)
def test_omitted_printed_candidates_block_acceptance(normal, role):
    evidence, original = normal
    target = next(
        r for p in evidence.pages for r in p.regions if PATTERNS[role].search(r.text)
    )
    changed = original.model_copy(deep=True)
    next(d for d in changed.decisions if d.region_id == target.region_id).decision = (
        "review"
    )
    findings = assess_plan(changed, evidence)
    assert any(
        f.code == "EXTRACTION_COVERAGE" and target.region_id in f.evidence_ids
        for f in findings
    )
    with pytest.raises(ValueError):
        accept_plan(changed, evidence)


def test_advisory_feedback_is_retained_without_blocking(normal):
    evidence, original = normal
    candidate = original.model_copy(
        update={
            "status": "candidate",
            "findings": [
                Finding(
                    code="SEMANTIC_ADVISORY",
                    severity="info",
                    message="Branding is not a required extraction field",
                )
            ],
        }
    )
    accepted = accept_plan(candidate, evidence)
    assert accepted.status == "validated"
    assert accepted.findings == candidate.findings


def test_acceptance_report_explains_outcomes_and_escapes_source_feedback(
    normal, tmp_path
):
    from idp_agents.artifacts import atomic_json, load_plan
    from idp_agents.progress import plan_acceptance_report

    evidence, original = normal
    advisory = Finding(
        code="SEMANTIC_ADVISORY",
        severity="info",
        message="<script>untrusted observation</script>",
        evidence_ids=[evidence.pages[0].regions[0].region_id],
    )
    candidate = original.model_copy(
        update={"status": "candidate", "findings": [advisory]}
    )
    initial = plan_acceptance_report(candidate, evidence, candidate.findings).data
    assert "Ready for acceptance checks" in initial and "Advisory" in initial
    assert "<script>untrusted observation</script>" not in initial
    assert "&lt;script&gt;untrusted observation&lt;/script&gt;" in initial
    assert advisory.evidence_ids[0] in initial
    assert (
        "No findings were reported"
        in plan_acceptance_report(original, evidence, []).data
    )
    accepted = accept_plan(candidate, evidence)
    checkpoint = tmp_path / "lab1-validated-plan.json"
    atomic_json(checkpoint, accepted)
    reloaded = load_plan(checkpoint, evidence, require_validated=True)
    final = plan_acceptance_report(
        reloaded, evidence, reloaded.findings, checkpoint=checkpoint
    ).data
    assert "Validated reading plan" in final and "ready for field extraction" in final
    assert accepted.plan_id in final and str(checkpoint) in final
    warning = advisory.model_copy(update={"severity": "warning"})
    assert (
        "Acceptance blocked"
        in plan_acceptance_report(candidate, evidence, [warning]).data
    )
    with pytest.raises(ValueError, match="validated, unblocked"):
        plan_acceptance_report(candidate, evidence, [warning], checkpoint=checkpoint)


def test_unknown_warning_still_blocks(normal):
    evidence, original = normal
    original.findings = [
        Finding(code="UNRESOLVED", severity="warning", message="Unresolved issue")
    ]
    with pytest.raises(ValueError):
        accept_plan(original, evidence)


def test_printed_po_and_conflicting_values_require_resolution(normal):
    evidence, plan = normal
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    with pytest.raises(ValueError, match="Printed purchase_order"):
        resolve_and_validate(
            selection.model_copy(update={"purchase_order_id": None}), catalog
        )
    invoice = next(c for c in catalog if c.role == "invoice_number")
    conflict = invoice.model_copy(
        update={"candidate_id": "other-source", "value": "CONFLICT"}
    )
    with pytest.raises(ValueError, match="FIELD_AMBIGUITY"):
        resolve_and_validate(selection, catalog + [conflict])

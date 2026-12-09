"""Workflow and rejection checks. Model doubles do not certify live inference."""

import asyncio
from contextlib import asynccontextmanager
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from opentelemetry import trace

from app import lab2_extraction as extraction
from app.lab1_tools import DocumentWorkspace
from idp_agents.contracts import Region
from idp_agents.extraction import (
    PATTERNS,
    candidate_catalog,
    select_fields,
    finalize_export,
)
from idp_agents.identity import sha256_file
from idp_agents.tracing import trace_id_of
from idp_agents.pdf_worker import profile_document
from idp_agents.planning import accept_plan, make_candidate_plan, validate_plan

from pdf_fixtures import text_pdf
from workshop import FIXTURES, ROOT  # completed copy of the participant package

SOURCE = FIXTURES / "invoice-electronic.pdf"


def accepted(source=SOURCE):
    evidence = profile_document(source, source.parent, sha256_file(source))
    return evidence, accept_plan(make_candidate_plan(evidence), evidence)


def generated(tmp_path, lines):
    return text_pdf(tmp_path / "invoice.pdf", [((30, 40), "\n".join(lines))])


def test_catalog_applies_accepted_reader_and_preserves_optional_absence():
    evidence, _ = accepted()
    evidence.pages[0].regions = [
        r
        for r in evidence.pages[0].regions
        if not any(
            PATTERNS[role].search(r.text) for role in ("purchase_order", "subtotal")
        )
    ]
    evidence.pages[0].probed_methods.append("ocr")
    evidence.pages[0].regions.append(
        Region(region_id="other-reader", page=1, method="ocr", text="Total: 999.00")
    )
    plan = accept_plan(make_candidate_plan(evidence), evidence)
    assert plan.strategies[0].method == "native"
    catalog = candidate_catalog(plan, evidence)
    assert all(c.region_id != "other-reader" for c in catalog)
    selection = select_fields(catalog)
    assert selection.purchase_order_id is None and selection.subtotal_id is None
    route = extraction.check_selection(selection, catalog, plan, evidence)
    assert route["route"] == "export"
    assert "purchase_order" not in route["resolved"]["values"]
    assert "subtotal" not in route["resolved"]["values"]
    assert route["checks"]["SEMANTIC_CONTEXT"] and route["checks"]["SOURCE_BINDING"]


@pytest.mark.parametrize("fault", ["invented", "role", "omitted_optional"])
def test_only_selection_errors_can_be_corrected(fault):
    evidence, plan = accepted()
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    changes = {
        "invented": {"total_id": "never-issued"},
        "role": {"total_id": selection.invoice_number_id},
        "omitted_optional": {"tax_id": None},
    }
    changed = selection.model_copy(update=changes[fault])
    assert (
        extraction.check_selection(changed, catalog, plan, evidence)["route"]
        == "correct"
    )
    with pytest.raises(ValueError):
        finalize_export(
            plan, evidence, catalog, changed, reviewed_evidence_hash=plan.evidence_hash
        )


@pytest.mark.parametrize("fault", ["catalog", "region", "stale_evidence", "plan"])
def test_source_substitution_stops_before_selection_correction(fault):
    evidence, plan = accepted()
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    if fault == "catalog":
        catalog[0].value = "FORGED"
    elif fault == "region":
        catalog[0].region_id = "invented-region"
    elif fault == "stale_evidence":
        evidence.pages[0].regions[0].text += " replaced"
    else:
        plan.document_sha256 = "0" * 64
    with pytest.raises((PermissionError, ValueError)):
        extraction.check_selection(selection, catalog, plan, evidence)
    with pytest.raises((PermissionError, ValueError)):
        finalize_export(
            plan,
            evidence,
            catalog,
            selection,
            reviewed_evidence_hash=plan.evidence_hash,
        )


@pytest.mark.parametrize(
    "lines",
    [
        [
            "Invoice number: INV-1",
            "Total: 21.00",
            "Item: Widgets | Qty: 2 | Unit: 10.00 | Amount: 20.00",
        ],
        [
            "Invoice number: INV-1",
            "Invoice number: INV-2",
            "Total: 20.00",
            "Item: Widgets | Qty: 2 | Unit: 10.00 | Amount: 20.00",
        ],
    ],
)
def test_conflicting_evidence_routes_to_review_without_retry(
    tmp_path, monkeypatch, lines
):
    source = generated(tmp_path, lines)
    evidence, plan = accepted(source)
    catalog = candidate_catalog(plan, evidence)
    from idp_agents.contracts import FieldSelection

    selection = FieldSelection(
        invoice_number_id=next(
            c.candidate_id for c in catalog if c.role == "invoice_number"
        ),
        total_id=next(c.candidate_id for c in catalog if c.role == "total"),
    )
    calls, events = [], []

    async def select(model, prompt):
        calls.append(prompt)
        return selection

    monkeypatch.setattr(extraction, "select_candidates", select)
    with pytest.raises(ValueError, match="EXTRACTION_REVIEW_REQUIRED"):
        asyncio.run(
            extraction.run_extraction(
                None,
                plan,
                evidence,
                source,
                source.parent,
                progress=lambda *args, **kwargs: events.append((args, kwargs)),
            )
        )
    assert len(calls) == 1
    assert events[-1][0][0] == "Review"
    assert events[-1][1]["state"] == "error"
    assert events[-2][1]["attempts"][-1]["route"] == "review"


@pytest.mark.parametrize("successful_correction", [True, False])
def test_correction_chain_is_bounded_and_keeps_checkpoint_identity(
    monkeypatch, successful_correction
):
    evidence, plan = accepted()
    selection = select_fields(candidate_catalog(plan, evidence))
    prompts, events = [], []

    async def select(model, prompt):
        prompts.append(prompt)
        if successful_correction and len(prompts) > 1:
            return selection
        return selection.model_copy(update={"total_id": "unissued-total"})

    monkeypatch.setattr(extraction, "select_candidates", select)
    invocation = extraction.run_extraction(
        None,
        plan,
        evidence,
        SOURCE,
        SOURCE.parent,
        progress=lambda *args, **kwargs: events.append((args, kwargs)),
    )
    if successful_correction:
        result = asyncio.run(invocation)
        assert len(prompts) == 2
        assert [x["route"] for x in result["attempts"]] == ["correct", "export"]
        assert result["export"].plan_id == plan.plan_id
        assert result["export"].operation_id == plan.operation_id
        assert all(result["export"].validations.values())
    else:
        with pytest.raises(ValueError, match="EXTRACTION_REVIEW_REQUIRED"):
            asyncio.run(invocation)
        assert len(prompts) == 3
        assert events[-2][1]["attempts"][-1]["route"] == "review"
    assert "Previous selection:" in prompts[1] and "SELECTION_INVALID:" in prompts[1]


def test_source_is_readmitted_after_inference_before_finalization(
    tmp_path, monkeypatch
):
    source = tmp_path / SOURCE.name
    source.write_bytes(SOURCE.read_bytes())
    evidence, plan = accepted(source)
    selection = select_fields(candidate_catalog(plan, evidence))

    async def select(model, prompt):
        source.write_bytes(source.read_bytes() + b"changed during inference")
        return selection

    def no_export(*args, **kwargs):
        raise AssertionError("Substituted source reached finalization")

    monkeypatch.setattr(extraction, "select_candidates", select)
    monkeypatch.setattr(extraction, "finalize_export", no_export)
    with pytest.raises(PermissionError):
        asyncio.run(
            extraction.run_extraction(None, plan, evidence, source, source.parent)
        )


@pytest.mark.parametrize("limit", [True, -1, 3, 1.0])
def test_correction_limits_reject_invalid_inputs_before_inference(limit):
    evidence, plan = accepted()
    with pytest.raises(ValueError, match="at most two"):
        asyncio.run(
            extraction.run_extraction(
                None, plan, evidence, SOURCE, SOURCE.parent, max_refinements=limit
            )
        )


def test_integrated_notebook_run_starts_fresh_on_every_invocation():
    book = json.loads(next((ROOT / "labs").glob("Lab 1*.ipynb")).read_text())
    cell = next(
        c for c in book["cells"] if "async def run_live_plan" in "".join(c["source"])
    )
    sources = []

    @asynccontextmanager
    async def provider():
        yield object()

    async def run(agent, audit, model, progress):
        workspace = namespace["LIVE_WORKSPACE"]
        assert workspace.probes_used == 0
        assert all("ocr" not in p.probed_methods for p in workspace.evidence.pages)
        sources.append(workspace)
        workspace.probes_used = (
            2  # Simulate prior activity only to challenge isolation.
        )
        return workspace.evidence, None, []

    namespace = {
        "lab1_tools": SimpleNamespace(DocumentWorkspace=DocumentWorkspace),
        "lab1_agent": SimpleNamespace(
            build_planning_agent=lambda *args, **kwargs: (None, {})
        ),
        "scanned": ROOT / "labs/invoices/invoice-ocr.pdf",
        "SOURCE_DIR": ROOT / "labs/invoices",
        "scanned_hash": sha256_file(ROOT / "labs/invoices/invoice-ocr.pdf"),
        "planning_ui": None,
        "open_vllm_model": provider,
        "run_planner": run,
        "tracer": trace.get_tracer("test"),
        "trace_id_of": trace_id_of,
    }
    exec(
        "".join(cell["source"]), namespace
    )  # nosec B102: repository-owned instructional code.
    for _ in range(2):
        asyncio.run(namespace["run_live_plan"]())
    assert sources[0] is not sources[1]


@pytest.mark.parametrize("blocked", [False, True])
def test_notebook_acceptance_writes_verified_checkpoint_or_blocks(tmp_path, blocked):
    from idp_agents.artifacts import (
        atomic_json,
        capture_incident,
        load_evidence,
        load_plan,
    )
    from idp_agents.contracts import Finding

    evidence, plan = accepted()
    candidate = plan.model_copy(update={"status": "candidate"})
    if blocked:
        candidate.findings = [
            Finding(code="UNRESOLVED", severity="warning", message="Needs review")
        ]
    execution = tmp_path / "lab1-execution-mode.json"
    atomic_json(execution, {"status": "running"})
    namespace = {
        "ROOT": ROOT,
        "OUTPUTS": tmp_path,
        "execution_file": execution,
        "planning_module_hashes": {
            name: sha256_file(ROOT / "localzone/app" / f"{name}.py")
            for name in ("lab1_tools", "lab1_agent", "lab1_planning")
        },
        "live_evidence": evidence,
        "live_plan": candidate,
        "capture_incident": capture_incident,
        "display": lambda *args: None,
        "observe": lambda *args: None,
        "validate_plan": validate_plan,
        "sha256_file": sha256_file,
        "LIVE_WORKSPACE": DocumentWorkspace(
            SOURCE, SOURCE.parent, evidence.document_sha256
        ),
    }
    book = json.loads(next((ROOT / "labs").glob("Lab 1*.ipynb")).read_text())
    cells = {c["id"]: "".join(c["source"]) for c in book["cells"]}

    def execute():
        for identity in (
            "lab1c0094",
            "lab1c0096",
            "lab1c0098",
            "lab1-accepted-receipt",
        ):
            exec(
                cells[identity], namespace
            )  # nosec B102: repository-owned instructional code.

    if blocked:
        with pytest.raises(ValueError, match="cannot be validated"):
            execute()
        assert not (tmp_path / "lab1-validated-plan.json").exists()
        assert json.loads(execution.read_text())["status"] == "blocked"
    else:
        execute()
        restored = load_plan(
            tmp_path / "lab1-validated-plan.json",
            load_evidence(tmp_path / "lab1-evidence.json"),
            require_validated=True,
        )
        receipt = json.loads(execution.read_text())
        assert receipt["status"] == "validated"
        assert restored.operation_id == candidate.operation_id
        assert receipt["evidence_hash"] == restored.evidence_hash
        assert receipt["module_sha256"] == namespace["planning_module_hashes"]

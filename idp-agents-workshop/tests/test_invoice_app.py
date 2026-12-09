"""Source rendering, progress and browser checks. Fixtures do not attest inference."""

import asyncio
import io
import json
import os
import threading
import sys
from contextlib import asynccontextmanager
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from PIL import Image

from app.deployment_runtime import Runtime, handler_for
from app import deployment_runtime
from app import lab2_extraction
from idp_agents.artifacts import atomic_json, load_evidence, load_plan
from idp_agents.contracts import ExtractionPlanV2
from idp_agents.extraction import (
    candidate_catalog,
    finalize_export,
    line_item_rows,
    select_fields,
    selection_validation_view,
)
from idp_agents.identity import sha256_file
from idp_agents.lab1_support import DocumentWorkspace
from idp_agents.pdf_worker import profile_document, render_page
from scripts import check_happy_flow as qualification
from pdf_fixtures import text_pdf
from workshop import FIXTURES, ROOT
from test_deployment_contract import (
    browser_auth,
    checkpoint,
    deployed,
    extraction_release,
)


@pytest.mark.parametrize("rotation", [0, 90, 180, 270])
def test_preview_keeps_rotated_crop_and_measured_source_alignment(tmp_path, rotation):
    source = text_pdf(
        tmp_path / "invoice.pdf",
        [((110, 150), "Invoice total 120.00")],
        size=(500, 700),
        crop=(60, 80, 450, 650),
        rotation=rotation,
        fontsize=20,
    )
    digest = sha256_file(source)
    page = profile_document(source, tmp_path, digest).pages[0]
    image = Image.open(io.BytesIO(render_page(source, tmp_path, digest, 1)))
    assert max(image.size) <= 1601
    assert abs(image.width / image.height - page.width / page.height) < 0.002
    x0, y0, x1, y1 = page.regions[0].bbox
    pixels = image.convert("L")
    bounds = tuple(
        round(value)
        for value in (
            x0 * image.width / page.width,
            y0 * image.height / page.height,
            x1 * image.width / page.width,
            y1 * image.height / page.height,
        )
    )
    assert pixels.crop(bounds).getextrema()[0] < 50
    outside = pixels.copy()
    outside.paste(255, bounds)
    assert outside.getextrema()[0] > 240
    with pytest.raises(ValueError, match="Page outside"):
        render_page(source, tmp_path, digest, 2)
    source.write_bytes(source.read_bytes() + b"changed")
    with pytest.raises(PermissionError, match="SHA-256"):
        render_page(source, tmp_path, digest, 1)


def test_ocr_activity_reports_execution_without_replaying_cached_reads(checkpoint):
    source = ROOT / "labs/invoices/invoice-ocr.pdf"
    events = []
    workspace = DocumentWorkspace(
        source,
        source.parent,
        sha256_file(source),
        progress=lambda *args, **metadata: events.append((args, metadata)),
    )
    workspace.probe_page(workspace.sha256, 1)
    assert [event[1]["reader_active"] for event in events] == [True, False]
    assert events[1][1]["region_ids"]
    workspace.probe_page(workspace.sha256, 1)
    assert len(events) == 2


def test_extraction_progress_preserves_discovery_selection_and_scoped_findings(
    checkpoint, monkeypatch
):
    from idp_agents.contracts import DocumentEvidence, ExtractionPlanV2

    evidence = DocumentEvidence.model_validate(checkpoint[0])
    plan = ExtractionPlanV2.model_validate(checkpoint[1])
    catalog = candidate_catalog(plan, evidence)
    correct = select_fields(catalog)
    wrong = correct.model_copy(update={"subtotal_id": None, "purchase_order_id": None})
    events = []

    async def selection_double(*_):
        return wrong

    monkeypatch.setattr(lab2_extraction, "select_candidates", selection_double)
    source = ROOT / "labs/invoices/invoice-ocr.pdf"
    with pytest.raises(ValueError, match="REVIEW_REQUIRED"):
        asyncio.run(
            lab2_extraction.run_extraction(
                object(),
                plan,
                evidence,
                source,
                source.parent,
                max_refinements=0,
                progress=lambda stage, detail, **metadata: events.append(
                    (stage, metadata)
                ),
            )
        )
    metadata = {stage: data for stage, data in events}
    assert metadata["Candidates"]["candidates"]
    assert metadata["Candidates"]["line_items"] == line_item_rows(catalog)
    assert metadata["Selected fields"]["selection"] == wrong.model_dump()
    assert metadata["Validation"]["validation"]["failed_region_ids"] == [
        candidate.region_id
        for candidate in catalog
        if candidate.role == "purchase_order"
    ]
    assert "Export" not in metadata


@pytest.mark.parametrize("failure", ["role", "unknown", "ambiguity", "financial"])
def test_validation_markers_never_guess_a_source(checkpoint, failure):
    from idp_agents.contracts import DocumentEvidence, ExtractionPlanV2

    evidence = DocumentEvidence.model_validate(checkpoint[0])
    plan = ExtractionPlanV2.model_validate(checkpoint[1])
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    total = next(c for c in catalog if c.candidate_id == selection.total_id)
    feedback = ""
    if failure == "role":
        selection = selection.model_copy(
            update={"invoice_number_id": total.candidate_id}
        )
    elif failure == "unknown":
        selection = selection.model_copy(update={"invoice_number_id": "unissued"})
    elif failure == "ambiguity":
        feedback = "FIELD_AMBIGUITY: conflicting printed total values"
    else:
        feedback = "Printed subtotal + tax != printed total"
    markers = selection_validation_view(
        selection, catalog, {"route": "review", "feedback": feedback}
    )
    assert markers["failed_region_ids"] == (
        [total.region_id] if failure == "role" else []
    )
    assert markers["review_region_ids"] == (
        [total.region_id] if failure == "ambiguity" else []
    )


def test_failed_planning_retains_proposal_and_evaluator_findings(
    deployed, checkpoint, tmp_path, monkeypatch
):
    import idp_agents.inference_transport as transport
    from idp_agents.contracts import DocumentEvidence, ExtractionPlanV2

    @asynccontextmanager
    async def model_double():
        yield object()

    async def failed_evaluator(agent, audit, workspace, *, progress, **kwargs):
        workspace.evidence = DocumentEvidence.model_validate(checkpoint[0])
        candidate = ExtractionPlanV2.model_validate(
            {**checkpoint[1], "status": "candidate"}
        )
        progress(
            "Proposal",
            "Proposed source-bound decisions.",
            plan=candidate.model_dump(mode="json"),
        )
        progress(
            "Evaluation",
            "One source-grounded concern.",
            findings=[
                {
                    "code": "READING_REVIEW",
                    "severity": "warning",
                    "message": "Review the printed identifier.",
                    "evidence_ids": [candidate.decisions[0].region_id],
                }
            ],
        )
        raise RuntimeError("Provider secret must not be recorded")

    monkeypatch.setattr(transport, "open_vllm_model", model_double)
    monkeypatch.setitem(
        sys.modules,
        "lab1_agent",
        SimpleNamespace(build_planning_agent=lambda *args, **kwargs: (object(), {})),
    )
    monkeypatch.setitem(
        sys.modules,
        "lab1_planning",
        SimpleNamespace(evaluator_optimizer=failed_evaluator, semantic_review=object()),
    )
    monkeypatch.setitem(
        sys.modules, "lab1_tools", SimpleNamespace(DocumentWorkspace=DocumentWorkspace)
    )
    output = tmp_path / "failed-run"
    result = asyncio.run(deployment_runtime.run_invoice(deployed[3], output))
    assert result["status"] == "blocked" and result["plan"]["status"] == "candidate"
    assert result["plan"]["findings"][0]["code"] == "READING_REVIEW"
    incident = json.loads(next((output / "incidents").glob("*.json")).read_text())
    assert incident["plan"] == result["plan"] and incident["findings"]
    assert "Provider secret" not in json.dumps(incident)
    assert not (output / "export.json").exists()


@pytest.fixture
def invoice_server(deployed, tmp_path, monkeypatch):
    _, destination = extraction_release(deployed)
    runtime = Runtime(destination, tmp_path / "state", browser_auth(tmp_path))
    evidence = load_evidence(destination / "app/checkpoints/evidence.json")
    plan = load_plan(
        destination / "app/checkpoints/plan.json", evidence, require_validated=True
    )
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    exported = finalize_export(
        plan, evidence, catalog, selection, reviewed_evidence_hash=plan.evidence_hash
    )
    run = {
        **runtime.status(),
        "run_id": "a" * 32,
        "release_sha256": runtime.archive_sha256,
        "capability": "extraction",
        "document_sha256": plan.document_sha256,
        "status": "complete",
        "mode": "unit-test-fixture",
        "plan": plan.model_dump(mode="json"),
        "evidence": evidence.model_dump(mode="json"),
        "candidates": [candidate.model_dump(mode="json") for candidate in catalog],
        "selection": selection.model_dump(mode="json"),
        "line_items": line_item_rows(catalog),
        "export": exported.model_dump(mode="json"),
        "events": [],
        "active_pages": [],
        "operation": "extraction",
        "cycle_id": "c" * 32,
    }
    # Unit-only state fixtures exercise rendering separately from checkpoint validation.
    monkeypatch.setattr(runtime, "planning_checkpoint", lambda cycle: run)
    atomic_json(
        runtime.state / "workflow.json",
        {
            "cycle_id": run["cycle_id"],
            "release_sha256": runtime.archive_sha256,
            "document_sha256": run["document_sha256"],
            "planning": {"release_sha256": runtime.archive_sha256, "run_id": "b" * 32},
            "extraction": {
                "release_sha256": runtime.archive_sha256,
                "run_id": run["run_id"],
            },
            "active": {
                "release_sha256": runtime.archive_sha256,
                "run_id": run["run_id"],
            },
        },
    )
    runtime.save(run)
    atomic_json(runtime.output / run["run_id"] / "export.json", exported)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield runtime, run, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_source_preview_and_export_require_authentication_and_accepted_identity(
    invoice_server,
):
    runtime, run, url = invoice_server
    paths = [
        "/api/document",
        "/api/invoices/sample-b/pages/1/image",
        f"/api/runs/{run['run_id']}/export",
    ]
    with httpx.Client(base_url=url, trust_env=False) as client:
        for path in paths:
            assert client.get(path).status_code == 401
            assert (
                client.get(
                    path, headers={"Authorization": "Bearer " + runtime.operator}
                ).status_code
                == 401
            )
        client.auth = ("operator", "test-password")
        assert client.get(paths[0]).json()["plan"]["status"] == "validated"
        image = client.get(paths[1])
        assert image.status_code == 200 and image.headers["content-type"] == "image/png"
        assert client.get("/api/invoices/sample-b/pages/3/image").status_code == 409
        export = client.get(paths[2])
        assert export.status_code == 200
        assert "attachment" in export.headers["content-disposition"]
        assert export.json() == run["export"]
        runtime.save({**run, "status": "blocked"})
        assert client.get(paths[2]).status_code == 409
        runtime.save(run)
        path = runtime.output / run["run_id"] / "export.json"
        saved = json.loads(path.read_text())
        saved["values"]["total"] = "0.00"
        atomic_json(path, saved)
        assert client.get(paths[2]).status_code == 409
        source = runtime.root / "app/samples/invoice-ocr.pdf"
        source.write_bytes(source.read_bytes() + b"changed")
        for path in paths[:2] + ["/api/invoices/sample-b/pdf"]:
            assert client.get(path).status_code == 409


@pytest.mark.parametrize(
    "fault", ["fixture", "release", "parent", "operation", "replan", "value"]
)
def test_live_qualification_rejects_stale_or_forged_results(invoice_server, fault):
    runtime, original, _ = invoice_server
    reference = json.loads((FIXTURES / "reference-ocr-invoice.json").read_text())
    frozen = load_plan(
        runtime.root / "app/checkpoints/plan.json",
        load_evidence(runtime.root / "app/checkpoints/evidence.json"),
        require_validated=True,
    )
    release = runtime.status()
    run = json.loads(json.dumps({**release, **original, "mode": "live-strands"}))
    run.pop("operation")  # Retain coverage for legacy frozen-checkpoint receipts.
    run.update(
        {
            key: getattr(frozen, key)
            for key in ("plan_id", "operation_id", "evidence_hash")
        }
    )
    qualification.verify_run(run, release, reference, frozen)
    if fault == "fixture":
        run["mode"] = "unit-test-fixture"
    elif fault == "release":
        run["release_sha256"] = "0" * 64
    elif fault == "parent":
        run["parent_release_sha256"] = "0" * 64
    elif fault == "operation":
        run["operation_id"] = "different"
    elif fault == "replan":
        run["plan"]["operation_id"] = run["operation_id"] = "different"
    else:
        run["export"]["values"]["total"] = "0.00"
    with pytest.raises(ValueError):
        qualification.verify_run(run, release, reference, frozen)


@pytest.mark.parametrize(
    ("capability", "single_deployment"),
    [("planning", False), ("extraction", False), ("extraction", True)],
)
def test_deployed_qualification_browser_checks_actual_runtime(
    deployed, tmp_path, monkeypatch, capability, single_deployment
):
    """Actual HTTP and DOM, controlled test workflow, no live-inference evidence."""
    from uuid import uuid4

    browser_api = pytest.importorskip("playwright.async_api")
    chrome = os.environ.get("IDP_TEST_CHROME")
    if not chrome or not Path(chrome).is_file():
        pytest.skip("Supply an installed Chrome for browser regression")
    response_json = browser_api.Response.json

    async def readable_response_json(response):
        # Reproduce the live browser's unavailable, unconsumed kickoff body.
        if response.request.method == "POST" and response.status == 202:
            raise AssertionError("Read the fresh invocation from the status API")
        return await response_json(response)

    monkeypatch.setattr(browser_api.Response, "json", readable_response_json)
    destination = (
        deployed[3] if capability == "planning" else extraction_release(deployed)[1]
    )
    runtime = Runtime(
        destination, tmp_path / "qualification-state", browser_auth(tmp_path)
    )
    evidence = load_evidence(destination / "app/checkpoints/evidence.json")
    frozen = load_plan(
        destination / "app/checkpoints/plan.json", evidence, require_validated=True
    )
    reference = json.loads((FIXTURES / "reference-ocr-invoice.json").read_text())
    real_verify = qualification.verify_run

    def verify_fixture(run, *args):
        assert run["mode"] == "unit-test-fixture"
        # Test the verifier separately from its live-mode gate, never production.
        real_verify({**run, "mode": "live-strands"}, *args)

    async def workflow(root, output, *, progress, operation, checkpoint=None):
        plan = (
            frozen.model_copy(
                update={"operation_id": uuid4().hex, "plan_id": uuid4().hex}
            )
            if operation == "planning"
            else ExtractionPlanV2.model_validate(checkpoint["plan"])
        )
        result = {
            "status": "complete",
            "mode": "unit-test-fixture",
            "plan": plan.model_dump(mode="json"),
            "evidence": evidence.model_dump(mode="json"),
            **{
                key: getattr(plan, key)
                for key in ("plan_id", "operation_id", "evidence_hash")
            },
        }
        if operation == "planning":
            for detail in (
                "PDF skill activated",
                "inspect_invoice: completed",
                "probe_invoice_page: completed",
            ):
                progress("Tool", detail, state="success")
            progress(
                "Reader",
                "Measured source observations",
                page_number=1,
                reader_active=True,
            )
            progress(
                "Reader",
                "Returned source observations",
                page_number=1,
                reader_active=False,
            )
        else:
            catalog = candidate_catalog(plan, evidence)
            selection = select_fields(catalog)
            exported = finalize_export(
                plan,
                evidence,
                catalog,
                selection,
                reviewed_evidence_hash=plan.evidence_hash,
            )
            result.update(
                export=exported.model_dump(mode="json"),
                candidates=[c.model_dump(mode="json") for c in catalog],
                selection=selection.model_dump(mode="json"),
            )
            progress(
                "Candidates",
                "Source-bound candidates",
                candidates=result["candidates"],
                line_items=line_item_rows(catalog),
            )
            atomic_json(output / "export.json", exported)
        progress(
            "Checkpoint",
            "Accepted checkpoint",
            plan=result["plan"],
            evidence=result["evidence"],
        )
        return result

    monkeypatch.setattr(deployment_runtime, "run_invoice", workflow)
    monkeypatch.setattr(qualification, "verify_run", verify_fixture)
    monkeypatch.setattr(
        runtime,
        "planning_checkpoint",
        lambda cycle: runtime.invocation(**cycle["planning"]),
    )
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}/"

    async def exercise():
        async with browser_api.async_playwright() as playwright:
            browser = await playwright.chromium.launch(
                executable_path=chrome, headless=True
            )
            try:
                context = await browser.new_context(
                    http_credentials={
                        "username": "operator",
                        "password": "test-password",
                    }
                )
                page = await context.new_page()

                async def assigned_origin(route):
                    if route.request.method != "POST":
                        return await route.continue_()
                    # Only the local HTTP test maps the assigned HTTPS origin.
                    response = await asyncio.to_thread(
                        httpx.post,
                        url + "api/run",
                        content=route.request.post_data,
                        headers={
                            "Origin": "https://" + runtime.release["cloudfront_domain"],
                            "Content-Type": "application/json",
                        },
                        auth=("operator", "test-password"),
                        trust_env=False,
                    )
                    await route.fulfill(
                        status=response.status_code,
                        body=response.content,
                        content_type="application/json",
                    )

                await page.route("**/api/run", assigned_origin)
                return await qualification.exercise_browser(
                    page,
                    url,
                    runtime.status(),
                    reference,
                    frozen,
                    action_origin="https://" + runtime.release["cloudfront_domain"],
                    repetitions=1 if single_deployment else 2,
                    require_current_planning=single_deployment,
                )
            finally:
                await browser.close()

    try:
        runs = asyncio.run(exercise())
        assert len(runs) == (1 if single_deployment else 2)
        if single_deployment:
            assert (
                runs[0]["planning_origin"]["release_sha256"] == runtime.archive_sha256
            )
        else:
            assert runs[0]["run_id"] != runs[1]["run_id"]
        assert all(
            r["refresh_preserved"]
            and r["invalid_origin_rejected"]
            and r["source_views_verified"]
            for r in runs
        )
        assert all(r["export_verified"] == (capability == "extraction") for r in runs)
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_browser_source_navigation_alignment_keyboard_and_honest_states(
    invoice_server, deployed, tmp_path
):
    browser_api = pytest.importorskip("playwright.sync_api")
    chrome = os.environ.get("IDP_TEST_CHROME")
    if not chrome or not Path(chrome).is_file():
        pytest.skip(
            "Set IDP_TEST_CHROME to an installed headless Chrome for browser qualification"
        )
    runtime, run, url = invoice_server
    with browser_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch(executable_path=chrome, headless=True)
        context = browser.new_context(
            http_credentials={"username": "operator", "password": "test-password"},
            viewport={"width": 1440, "height": 1100},
            reduced_motion="reduce",
        )
        page = context.new_page()

        # The local test maps the assigned HTTPS origin without relaxing server checks.
        def assigned_origin(route):
            if route.request.method != "POST":
                return route.continue_()
            response = httpx.post(
                url + "/api/run",
                content=route.request.post_data,
                headers={
                    "Origin": "https://" + runtime.release["cloudfront_domain"],
                    "Content-Type": "application/json",
                },
                auth=("operator", "test-password"),
                trust_env=False,
            )
            route.fulfill(
                status=response.status_code,
                body=response.content,
                content_type="application/json",
            )

        page.route("**/api/run", assigned_origin)
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        requests = []
        page.on(
            "request", lambda request: requests.append((request.method, request.url))
        )
        page.goto(url)
        page.locator("#run-planning").wait_for(state="visible")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('Invoice accepted')"
        )
        # A completed run opens the next-step pop-up once; OK returns to the page.
        page.wait_for_function("document.querySelector('#next-step').open")
        assert (
            "Return to the workshop notebook" in page.locator("#next-step").inner_text()
        )
        assert page.locator("#progress-track").get_attribute("aria-valuenow") == "100"
        page.locator("#next-step-ok").click()
        page.wait_for_function("!document.querySelector('#next-step').open")
        assert not any(method == "POST" for method, _ in requests)
        page.wait_for_function(
            "document.querySelector('#invoice-page').naturalWidth > 0"
        )
        assert page.locator(".region.accepted").count() > 0
        assert page.locator(".region.not-exported").count() > 0
        assert page.locator("#region-legend .not-exported").is_visible()
        assert page.locator("#region-legend .planned").is_hidden()
        assert page.locator(".region.planned").count() == 0
        assert (
            page.locator("#plan-content .region-choice .planned").first.inner_text()
            == "Selected in plan"
        )
        excluded_count = page.locator(".region.excluded").count()
        page.locator("#tab-plan").focus()
        page.keyboard.press("ArrowRight")
        assert page.locator("#tab-results").get_attribute("aria-selected") == "true"
        assert page.locator("#result .field-card").count() == 10
        assert page.locator("#result tbody tr").count() == len(run["line_items"])
        assert page.locator(".region.accepted").count() > 0
        assert (
            page.locator(".region.accepted .box-label").first.inner_text()
            == "Used in results"
        )
        assert page.locator(".region.excluded").count() == excluded_count
        unused = page.locator(".region.not-exported").first
        assert unused.locator(".box-label").inner_text() == "Not used in results"
        unused_id = unused.get_attribute("data-region-id")
        assert (
            next(d for d in run["plan"]["decisions"] if d["region_id"] == unused_id)[
                "decision"
            ]
            == "extract"
        )
        assert (
            unused.evaluate("node => getComputedStyle(node).borderTopStyle") == "dotted"
        )
        unused.click(force=True)
        details = page.locator("#source-details").inner_text()
        assert "Not used in results" in details
        for heading in ("Outcome", "Why", "Source text", "Original planning decision"):
            assert (
                page.locator("#source-details")
                .get_by_role("heading", name=heading, exact=True)
                .count()
                == 1
            )
        original_decision = next(
            d for d in run["plan"]["decisions"] if d["region_id"] == unused_id
        )
        assert original_decision["reason"] in details
        assert any(
            reason in details
            for reason in (
                "The accepted plan uses",
                "No value for a supported invoice field was recognized",
                "Values were found here, but none were selected",
            )
        )
        # Outcomes stay current in both views. The original decision stays visible.
        page.locator("#tab-plan").click()
        assert (
            page.locator(".region.selected .box-label").inner_text()
            == "Not used in results"
        )
        assert "Not used in results" in page.locator("#source-details").inner_text()
        assert (
            original_decision["reason"] in page.locator("#source-details").inner_text()
        )
        page.locator("#tab-results").click()
        assert "Not used in results" in page.locator("#source-details").inner_text()
        # UI fixtures exercise each explanation without pretending to run an agent.
        page.evaluate(
            """id => {
                const region = regions().find(r => r.region_id === id);
                const reader = sourceData().plan.strategies.find(s => s.page === region.page).method;
                region.method = reader === "hybrid" ? "native" : reader;
                state.run.candidates = state.run.candidates.filter(c => c.region_id !== id);
                render();
            }""",
            unused_id,
        )
        assert (
            "No value for a supported invoice field was recognized in this region."
            in page.locator("#source-details").inner_text()
        )
        page.evaluate(
            """id => {
                state.run.candidates.push({
                    candidate_id: "ui-unselected-value", region_id: id,
                    role: "total", value: "210.00"
                });
                render();
            }""",
            unused_id,
        )
        assert (
            "Values were found here, but none were selected for the validated results."
            in page.locator("#source-details").inner_text()
        )
        page.evaluate(
            """id => {
                const decision = decisionFor(id);
                decision.decision = "exclude";
                decision.reason = "Excluded because this region repeats the page footer.";
                render();
            }""",
            unused_id,
        )
        assert (
            page.locator(".region.selected .box-label").inner_text()
            == "Excluded by plan"
        )
        assert (
            "Excluded because this region repeats the page footer."
            in page.locator("#source-details").inner_text()
        )
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('.region.selected .box-label').textContent === 'Not used in results'"
        )
        page.evaluate(
            """() => {
                state.run.export = null;
                state.run.status = "running";
                render();
            }"""
        )
        assert (
            page.locator(".region.selected .box-label").inner_text()
            == "Selected in plan"
        )
        assert page.locator("#region-legend .not-exported").is_hidden()
        assert page.locator(".region.accepted, .region.not-exported").count() == 0
        assert (
            "It has not supplied an accepted result yet."
            in page.locator("#source-details").inner_text()
        )
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('.region.selected .box-label').textContent === 'Not used in results'"
        )
        # Verify contrast on the actual rendered source labels.
        colors = page.locator(".box-label").evaluate_all(
            "(labels) => labels.map(label => {const s = getComputedStyle(label); return [s.color, s.backgroundColor]})"
        )
        import re

        def luminance(rgb):
            channels = [int(value) / 255 for value in re.findall(r"\d+", rgb)[:3]]
            return sum(
                weight
                * (
                    value / 12.92
                    if value <= 0.04045
                    else ((value + 0.055) / 1.055) ** 2.4
                )
                for weight, value in zip((0.2126, 0.7152, 0.0722), channels)
            )

        for foreground, background in colors:
            light, dark = sorted(
                (luminance(foreground), luminance(background)), reverse=True
            )
            assert (light + 0.05) / (dark + 0.05) >= 4.5
        page.locator("#result .field-card").filter(
            has_text="Invoice total"
        ).get_by_role("button", name="View source and reason").click()
        candidate = next(
            item
            for item in run["candidates"]
            if item["candidate_id"] == run["selection"]["total_id"]
        )
        source = next(
            region
            for p in run["evidence"]["pages"]
            for region in p["regions"]
            if region["region_id"] == candidate["region_id"]
        )
        page.wait_for_function("document.querySelector('#invoice-page').complete")
        assert page.locator("#page-label").inner_text() == f"Page {source['page']} of 2"
        assert source["text"] in page.locator("#source-details").inner_text()
        assert (
            f"This region supplied the selected invoice total: {candidate['value']}."
            in page.locator("#source-details").inner_text()
        )
        assert (
            "Source and applicable acceptance checks passed."
            in page.locator("#source-details").inner_text()
        )
        for zoom in ["100", "150", "200"]:
            page.locator("#zoom").select_option(zoom)
            image = page.locator("#invoice-page").bounding_box()
            box = page.locator(".region.selected").bounding_box()
            frame = run["evidence"]["pages"][source["page"] - 1]
            assert (
                abs(
                    box["x"]
                    - image["x"]
                    - image["width"] * source["bbox"][0] / frame["width"]
                )
                < 1
            )
            assert (
                abs(
                    box["y"]
                    - image["y"]
                    - image["height"] * source["bbox"][1] / frame["height"]
                )
                < 1
            )
        page.locator("#zoom").select_option("100")
        page.screenshot(path="/tmp/idp-section5-desktop.png", full_page=True)
        descriptor = runtime.claim_target()
        try:
            with page.expect_response(
                lambda response: response.request.method == "POST"
            ) as busy_response:
                page.locator("#restart").click()
            response = busy_response.value
            assert response.status == 409
            assert runtime.status()["status"] == "complete"
            page.wait_for_function(
                "document.querySelector('#status').textContent.includes('target is busy')"
            )
            assert not page.locator("#restart").is_disabled()
        finally:
            os.close(descriptor)
        # Internal fixture snapshots test UI states, never model execution.
        stopped = {
            **run,
            "status": "blocked",
            "export": None,
            "message": "Invoice reconciliation requires review.",
            "validation": {
                "feedback": "Printed subtotal + tax != printed total",
                "checks": {},
                "failed_region_ids": [],
                "review_region_ids": [],
            },
        }
        runtime.save(stopped)
        focused = (
            page.locator("#result .field-card")
            .filter(has_text="Invoice total")
            .get_by_role("button")
        )
        focused.focus()
        key = focused.get_attribute("data-focus-key")
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('requires review')"
        )
        assert page.evaluate("document.activeElement.dataset.focusKey") == key
        assert page.locator(".region.failed, .region.accepted").count() == 0
        assert page.locator(".region.not-exported").count() == 0
        assert page.locator("#region-legend .not-exported").is_hidden()
        assert page.get_by_role("link", name="Download invoice export").count() == 0
        assert page.locator("#result tbody tr").count() == len(run["line_items"])
        scoped = {
            **stopped,
            "validation": {
                **stopped["validation"],
                "failed_region_ids": [source["region_id"]],
            },
        }
        runtime.save(scoped)
        page.evaluate("refresh()")
        page.locator(".region.failed").wait_for()
        assert page.locator(".region.failed").count() == 1
        review = {
            **stopped,
            "validation": {
                **stopped["validation"],
                "route": "review",
                "review_region_ids": [source["region_id"]],
            },
        }
        runtime.save(review)
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('.region.selected').classList.contains('review')"
        )
        assert page.locator("#status.review").count() == 1
        # Corrections can change or reject a field's source while its control is focused.
        total_card = page.locator("#result .field-card").filter(
            has_text="Invoice total"
        )
        total_card.get_by_role("button").focus()
        moved = {
            **stopped,
            "selection": {
                **run["selection"],
                "total_id": run["selection"]["invoice_number_id"],
            },
        }
        runtime.save(moved)
        page.evaluate("refresh()")
        assert "field role mismatch" in total_card.inner_text()
        assert (
            page.evaluate("document.activeElement.dataset.focusKey")
            == "field-source-total"
        )
        runtime.save(
            {**moved, "selection": {**moved["selection"], "total_id": "unissued"}}
        )
        page.evaluate("refresh()")
        assert "Unresolved selection" in total_card.inner_text()
        assert total_card.get_by_role("button").count() == 0
        assert page.evaluate("document.activeElement.id") == "tab-results"
        # Missing geometry stays source-linked without inventing a rectangle.
        missing = json.loads(json.dumps(stopped))
        for p in missing["evidence"]["pages"]:
            for region in p["regions"]:
                if region["region_id"] == source["region_id"]:
                    region["bbox"] = None
                    region["text"] = '<img src=x onerror="window.injected=true">'
        runtime.save(missing)
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('#source-details').textContent.includes('geometry unavailable')"
        )
        assert page.locator("#source-details img").count() == 0
        assert page.evaluate("window.injected") is None
        assert page.locator(".region.selected").count() == 0
        runtime.save({**missing, "status": "running", "active_pages": [source["page"]]})
        page.evaluate("refresh()")
        page.locator(".paper.reader-active").wait_for()
        assert page.locator("#run-planning").is_disabled()
        assert page.locator("#run-extraction").is_disabled()
        assert page.locator("#restart").is_disabled()
        interrupted = {
            **missing,
            "status": "interrupted",
            "active_pages": [source["page"]],
        }
        runtime.save(interrupted)
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('#status').textContent.includes('interrupted')"
        )
        assert page.locator(".paper.reader-active").count() == 0
        page.set_viewport_size({"width": 390, "height": 844})
        assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
        page.screenshot(path="/tmp/idp-section5-mobile.png", full_page=True)
        page.locator("#show-overlays").uncheck()
        assert page.locator("#overlays").is_hidden()
        # A planning fixture exposes page frames, without a pre-probed plan.
        planning = Runtime(
            deployed[3], tmp_path / "planning-state", browser_auth(tmp_path)
        )
        preview = planning.document()
        assert preview["plan"] is None and preview["evidence"] is None
        page.route(
            "**/api/workflow", lambda route: route.fulfill(json=planning.workflow())
        )
        page.route("**/api/document", lambda route: route.fulfill(json=preview))
        page.evaluate("refresh()")
        page.wait_for_function(
            "document.querySelector('#capability').textContent.includes('Planning release')"
        )
        page.locator("#show-overlays").check()
        assert page.locator(".region").count() == 0
        assert (
            "stops at the accepted reading plan" in page.locator("#result").inner_text()
        )
        assert "Export awaiting" not in page.locator("#result").inner_text()
        assert page.get_by_role("link", name="Download invoice export").count() == 0
        assert errors == []
        context.close()
        browser.close()

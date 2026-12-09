"""Archive and HTTP boundary checks, independent of AWS or live-model execution."""

import hashlib
import asyncio
from contextlib import asynccontextmanager
import importlib.util
import json
import re
import shutil
import tarfile
import threading
import time
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from infra.locks.build_locks import FILE_HEADER, block
from workshop import DEV, FIXTURES, ROOT  # completed copy of the participant package
from app import idp_publish as publisher
from app import deployment_runtime as deployed_runtime
from app.deployment_runtime import Runtime, handler_for, verified_release
from app.lab1_tools import DocumentWorkspace
from idp_agents.artifacts import atomic_json, load_evidence, load_plan
from idp_agents.contracts import DocumentEvidence, ExtractionPlanV2
from idp_agents.extraction import candidate_catalog, select_fields, finalize_export
from idp_agents.identity import sha256_file
from idp_agents.planning import accept_plan, make_candidate_plan
from idp_agents.progress import ParticipantActionRequired


@pytest.mark.parametrize(
    "planning_run, cycle_id, message",
    [
        ({}, None, "invalid cycle"),
        ({"cycle_id": None}, None, "invalid cycle"),
        ({"cycle_id": "c" * 32}, "d" * 32, "another cycle"),
    ],
)
def test_required_planning_rejects_invalid_receipt_before_remote_access(
    planning_run, cycle_id, message, tmp_path
):
    with pytest.raises(ValueError, match=message):
        publisher.verify_deployed_run(
            tmp_path,
            {},
            {},
            {},
            operation="extraction",
            planning_run=planning_run,
            cycle_id=cycle_id,
            require_verified_planning=True,
        )


@pytest.mark.parametrize(
    "state",
    [
        "idle",
        "complete",
        "failed",
        "running",
        "wrong_release",
        "wrong_document",
        "stale_restart",
        "restart_error",
        "reset_unconfirmed",
        "readback_running",
        "oversized",
    ],
)
def test_publication_prepares_fresh_workflow_without_starting_agents(
    state, tmp_path, monkeypatch
):
    target = {"domain": "example.cloudfront.net"}
    release = {"sha256": "a" * 64}
    login = {"username": "operator", "password": "test-password"}
    verified = {
        "capability": "extraction",
        "parent_release_sha256": "b" * 64,
        "artifacts_verified": {"app/samples/invoice-ocr.pdf": "d" * 64},
    }
    checks = []

    def verify(*args):
        checks.append(args)
        return verified

    monkeypatch.setattr(publisher, "verify_deployed_agent", verify)
    workflow = {
        "release_sha256": release["sha256"],
        "parent_release_sha256": verified["parent_release_sha256"],
        "capability": "extraction",
        "document_sha256": "d" * 64,
        "cycle_id": "c" * 32,
        "planning": {"release_sha256": "a" * 64, "run_id": "1" * 32},
        "extraction": None,
        "active": {"release_sha256": "a" * 64, "run_id": "1" * 32},
        "run": {"status": "running" if state == "running" else "complete"},
        "available_actions": ["extraction", "restart"],
    }
    if state == "idle":
        workflow.update(
            planning=None, active=None, run=None, available_actions=["planning"]
        )
    elif state == "failed":
        workflow["run"]["status"] = "failed"
    elif state == "wrong_release":
        workflow["release_sha256"] = "e" * 64
    elif state == "wrong_document":
        workflow["document_sha256"] = "e" * 64
    requests = []
    real_client = httpx.Client

    def respond(request):
        requests.append((request.method, request.url.path))
        assert request.headers["Authorization"].startswith("Basic ")
        if request.method == "POST":
            assert request.url.path == "/api/run"
            assert request.headers["Origin"] == "https://example.cloudfront.net"
            assert json.loads(request.content) == {
                "action": "restart",
                "cycle_id": "c" * 32,
            }
            if state == "stale_restart":
                return httpx.Response(409, json={"action_required": True})
            if state == "restart_error":
                return httpx.Response(500, json={"error": "test failure"})
            if state != "reset_unconfirmed":
                workflow.update(
                    cycle_id="e" * 32,
                    planning=None,
                    extraction=None,
                    active=None,
                    run=None,
                    available_actions=["planning"],
                )
        else:
            assert request.url.path == "/api/workflow"
            if state == "oversized":
                return httpx.Response(200, content=b"x" * (5 * 1024 * 1024 + 1))
            if state == "readback_running" and len(requests) == 3:
                workflow.update(active={"run_id": "2" * 32}, run={"status": "running"})
        return httpx.Response(202 if request.method == "POST" else 200, json=workflow)

    monkeypatch.setattr(
        publisher.httpx,
        "Client",
        lambda **options: real_client(
            **options, transport=httpx.MockTransport(respond)
        ),
    )
    error = {
        "running": ParticipantActionRequired,
        "wrong_release": ValueError,
        "wrong_document": ValueError,
        "stale_restart": ParticipantActionRequired,
        "restart_error": httpx.HTTPStatusError,
        "reset_unconfirmed": ParticipantActionRequired,
        "readback_running": ParticipantActionRequired,
        "oversized": ValueError,
    }.get(state)
    if error:
        with pytest.raises(error) as rejected:
            publisher.prepare_deployed_workflow(tmp_path, target, release, login)
        assert login["password"] not in str(rejected.value)
    else:
        result = publisher.prepare_deployed_workflow(tmp_path, target, release, login)
        assert result == {
            "cycle_id": "c" * 32 if state == "idle" else "e" * 32,
            "restarted": state != "idle",
        }
    assert checks == [(tmp_path, target, release, login)]
    posts = [r for r in requests if r[0] == "POST"]
    assert len(posts) == (
        0
        if state in {"idle", "running", "wrong_release", "wrong_document", "oversized"}
        else 1
    )


@pytest.fixture(scope="module")
def checkpoint():
    source = ROOT / "labs/invoices/invoice-ocr.pdf"
    workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
    for page in (1, 2):
        workspace.probe_page(workspace.sha256, page)
    evidence = workspace.evidence
    plan = accept_plan(make_candidate_plan(evidence), evidence)
    return evidence.model_dump(mode="json"), plan.model_dump(mode="json")


@pytest.fixture
def deployed(tmp_path, checkpoint):
    root = tmp_path / "workshop"
    for name in ("localzone", "support", "labs/invoices", "labs/evaluation"):
        shutil.copytree(
            ROOT / name,
            root / name,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
    evidence = DocumentEvidence.model_validate(checkpoint[0])
    plan = ExtractionPlanV2.model_validate(checkpoint[1])
    atomic_json(root / "outputs/lab1-evidence.json", evidence)
    atomic_json(root / "outputs/lab1-validated-plan.json", plan)
    target = {
        "region": "us-west-2",
        "account": "123456789012",
        "stack_id": "arn:aws:cloudformation:us-west-2:123456789012:stack/workshop/abc",
        "bucket": "workshop-artifacts",
        "instance_id": "i-0123456789abcdef0",
        "document": "workshop-publish",
        "latency_document": "workshop-latency",
        "domain": "example.cloudfront.net",
        "requirements_sha256": sha256_file(root / "localzone/requirements.lock"),
    }
    identities = {
        "mode": "live-strands",
        "status": "validated",
        "document_sha256": plan.document_sha256,
        "evidence_hash": plan.evidence_hash,
        "plan_id": plan.plan_id,
        "operation_id": plan.operation_id,
    }
    # Test-only receipts exercise packaging gates. They do not attest live inference.
    atomic_json(
        root / "outputs/lab1-execution-mode.json",
        {
            **identities,
            "module_sha256": {
                name: sha256_file(root / f"localzone/app/{name}.py")
                for name in ("lab1_agent", "lab1_tools", "lab1_planning")
            },
        },
    )
    catalog = candidate_catalog(plan, evidence)
    exported = finalize_export(
        plan,
        evidence,
        catalog,
        select_fields(catalog),
        reviewed_evidence_hash=plan.evidence_hash,
    )
    export_path = root / "outputs/lab2-validated-invoice.json"
    atomic_json(export_path, exported)
    atomic_json(
        root / "outputs/lab2-execution-mode.json",
        {
            **identities,
            "module_sha256": {
                "lab2_extraction": sha256_file(
                    root / "localzone/app/lab2_extraction.py"
                )
            },
            "export_sha256": sha256_file(export_path),
        },
    )
    # A test-only evaluation report exercises the release gate, not a live evaluation.
    atomic_json(
        root / "outputs/lab2-release-evaluation.json",
        {
            "schema": "idp-release-evaluation-report-v1",
            "criterion": "release_criterion",
            "criterion_met": True,
            "evaluation_sha256": sha256_file(root / "labs/evaluation/cases.json"),
            "cases": [
                {
                    "id": "scanned-reference",
                    "evaluators": {"release_criterion": {"passed": True}},
                }
            ],
        },
    )
    # Participants build the planning release before Lab 2 writes its controller.
    extraction_module = root / "localzone/app/lab2_extraction.py"
    extraction_source = extraction_module.read_bytes()
    extraction_module.unlink()
    release = publisher.build_release(root, target, lab=1)
    assert publisher.build_release(root, target, lab=1)["sha256"] == release["sha256"]
    extraction_module.write_bytes(extraction_source)
    extracted = tmp_path / "releases" / release["sha256"]
    with tarfile.open(release["path"], "r:gz") as archive:
        archive.extractall(extracted, filter="data")
    return root, target, release, extracted


def test_archive_matches_fixed_ec2_publisher_and_rejects_corruption(deployed, tmp_path):
    root, target, release, extracted = deployed
    # The EC2 publisher runs as the base template embeds it.
    template = (DEV / "infra/idp-agents-base.yaml").read_text()
    script = tmp_path / "publish.py"
    script.write_text(block(template, FILE_HEADER.format("publish.py"), 16)[2])
    spec = importlib.util.spec_from_file_location("native_publisher", script)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native.validate_archive(Path(release["path"]), target["requirements_sha256"])
    manifest = verified_release(extracted)
    assert manifest["lab"] == 1
    assert manifest["capability"] == "planning"
    assert manifest["parent_release_sha256"] is None
    assert "app/idp_agents/lab1_support.py" in manifest["files"]
    assert "app/lab2_extraction.py" not in manifest["files"]
    assert not any(".token" in name or ".env" in name for name in manifest["files"])
    manifest_path = extracted / "release.json"
    original = manifest_path.read_text()
    manifest_path.write_text(json.dumps({**manifest, "code_sha256": "../invalid"}))
    with pytest.raises(ValueError, match="code identity"):
        verified_release(extracted)
    manifest_path.write_text(original)
    (extracted / "frontend/app.js").write_text("corrupted")
    with pytest.raises(ValueError, match="integrity"):
        verified_release(extracted)
    with pytest.raises(ValueError, match="dependency lock"):
        publisher.build_release(root, {**target, "requirements_sha256": "0" * 64})


def test_http_authentication_and_request_boundaries(deployed, tmp_path):
    _, _, release, extracted = deployed
    auth_file = tmp_path / "browser.json"
    auth_file.write_text(
        json.dumps({"username": "operator", "password": "test-password"})
    )
    auth_file.chmod(0o600)
    runtime = Runtime(extracted, tmp_path / "state", auth_file)
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{server.server_port}"
    try:
        with httpx.Client(base_url=url, trust_env=False) as client:
            assert client.get("/api/health").status_code == 401
            assert (
                client.get(
                    "/api/health",
                    headers={"Authorization": "Bearer " + runtime.operator},
                ).status_code
                == 200
            )
            assert (
                client.get(
                    "/api/run", headers={"Authorization": "Bearer " + runtime.operator}
                ).status_code
                == 401
            )
            client.auth = httpx.BasicAuth("operator", "test-password")
            assert client.get("/api/run").json()["status"] == "idle"
            assert (
                client.post(
                    "/api/run",
                    content=b"{}",
                    headers={
                        "Origin": "https://attacker.example",
                        "Content-Type": "application/json",
                    },
                ).status_code
                == 400
            )
            assert client.get("/../../config/requirements.lock").status_code == 404
            assert (
                hashlib.sha256(client.get("/app.js").content).hexdigest()
                == json.loads((extracted / "release.json").read_text())["files"][
                    "frontend/app.js"
                ]
            )
            atomic_json(runtime.receipt, {"status": "running"})
            response = client.post(
                "/api/run",
                content=b"{}",
                headers={
                    "Origin": "https://example.cloudfront.net",
                    "Content-Type": "application/json",
                },
            )
            # Only explicit {action, cycle_id} requests can start an agent.
            assert response.status_code == 400
            assert json.loads(runtime.receipt.read_text()) == {"status": "running"}
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def extraction_release(deployed):
    root, target, planning, extracted = deployed
    release = publisher.build_release(root, target, lab=2, parent_release=planning)
    destination = extracted.parent / release["sha256"]
    with tarfile.open(release["path"], "r:gz") as archive:
        archive.extractall(destination, filter="data")
    return release, destination


def test_explicit_cycle_handoff_restart_and_immutable_notebook_baseline(
    deployed, tmp_path, monkeypatch
):
    """Boundary doubles isolate state transitions; live qualification remains required."""
    from uuid import uuid4

    root, target, planning, planning_root = deployed
    state = tmp_path / "state"
    auth = browser_auth(tmp_path)
    runtime = Runtime(planning_root, state, auth)
    calls = []

    async def workflow(root, output, *, progress, operation, checkpoint):
        calls.append(operation)
        if operation == "planning":
            evidence = load_evidence(root / "app/checkpoints/evidence.json")
            plan = load_plan(
                root / "app/checkpoints/plan.json", evidence, require_validated=True
            ).model_copy(update={"plan_id": uuid4().hex, "operation_id": uuid4().hex})
            for detail in (
                "PDF skill activated",
                "inspect_invoice: completed",
                "probe_invoice_page: completed",
            ):
                progress("Tool", detail, state="success")
        else:
            evidence = DocumentEvidence.model_validate(checkpoint["evidence"])
            plan = ExtractionPlanV2.model_validate(checkpoint["plan"])
        result = {
            "status": "complete",
            "mode": "live-strands",
            **{
                key: getattr(plan, key)
                for key in (
                    "plan_id",
                    "operation_id",
                    "evidence_hash",
                )
            },
            "plan": plan.model_dump(mode="json"),
            "evidence": evidence.model_dump(mode="json"),
        }
        if operation == "extraction":
            catalog = candidate_catalog(plan, evidence)
            selection = select_fields(catalog)
            exported = finalize_export(
                plan,
                evidence,
                catalog,
                selection,
                reviewed_evidence_hash=plan.evidence_hash,
            )
            atomic_json(output / "export.json", exported)
            result.update(
                selection=selection.model_dump(mode="json"),
                export=exported.model_dump(mode="json"),
            )
        return result

    monkeypatch.setattr(deployed_runtime, "run_invoice", workflow)
    initial = runtime.workflow()
    cycle_id = initial["cycle_id"]
    assert initial["available_actions"] == ["planning"]
    with pytest.raises(ParticipantActionRequired):
        runtime.start("extraction", cycle_id)
    first = runtime.start("planning", cycle_id)
    assert wait_terminal(runtime)["status"] == "complete"
    assert runtime.workflow()["available_actions"] == ["restart"]
    with pytest.raises(ParticipantActionRequired):
        runtime.start("planning", cycle_id)

    real_client = httpx.Client
    active = runtime

    def response(request):
        if request.method == "POST":
            assert request.url.path == "/api/run"
            assert request.headers["Origin"] == f"https://{target['domain']}"
            requested = json.loads(request.content)
            assert requested == {"action": "restart", "cycle_id": cycle_id}
            return httpx.Response(
                202, json=active.restart_workflow(requested["cycle_id"])
            )
        if request.url.path == "/api/workflow":
            return httpx.Response(200, json=active.workflow())
        matched = re.fullmatch(
            r"/api/releases/([a-f0-9]{64})/runs/([a-f0-9]{32})", request.url.path
        )
        assert matched, request.url.path
        return httpx.Response(200, json=active.invocation(matched[1], matched[2]))

    monkeypatch.setattr(
        publisher.httpx,
        "Client",
        lambda **options: real_client(
            **options, transport=httpx.MockTransport(response)
        ),
    )
    login = {"username": "operator", "password": "test-password"}
    planning_receipt = publisher.verify_deployed_run(
        root, target, planning, login, operation="planning"
    )
    extraction, extraction_root = extraction_release(deployed)
    active = Runtime(extraction_root, state, auth)
    carried = active.workflow()
    assert carried["cycle_id"] == cycle_id
    assert carried["planning"]["run_id"] == first["run_id"]
    assert carried["available_actions"] == ["extraction", "restart"]
    assert "Return to the workshop notebook" in carried["message"]
    assert (
        publisher.verify_deployed_run(
            root, target, extraction, login, operation="planning"
        )
        == planning_receipt
    )
    with pytest.raises(
        ParticipantActionRequired, match="Restart invoice workflow"
    ) as pending:
        publisher.verify_deployed_run(
            root,
            target,
            extraction,
            login,
            operation="planning",
            require_current_release=True,
        )
    assert pending.value.application_login == login
    started = active.start("extraction", cycle_id)
    assert wait_terminal(active)["status"] == "complete"
    accepted = publisher.verify_deployed_run(
        root,
        target,
        extraction,
        login,
        operation="extraction",
        planning_run=planning_receipt,
        cycle_id=cycle_id,
    )
    snapshot = publisher.load_run_snapshot(root, accepted)
    snapshot_path = root / accepted["snapshot_path"]
    before = snapshot_path.read_bytes()
    assert (
        snapshot["plan"] == publisher.load_run_snapshot(root, planning_receipt)["plan"]
    )
    assert active.workflow()["available_actions"] == ["restart"]
    rollback_state = tmp_path / "rollback-state"
    shutil.copytree(state, rollback_state)
    rolled_back = Runtime(planning_root, rollback_state, auth).workflow()
    assert rolled_back["cycle_id"] != cycle_id
    assert rolled_back["run"] is None
    assert rolled_back["available_actions"] == ["planning"]
    assert (rollback_state / "cycles" / f"{cycle_id}.json").is_file()
    rolled_forward = Runtime(extraction_root, rollback_state, auth)
    assert rolled_forward.workflow()["run"] is None
    assert rolled_forward.exported_invoice(started["run_id"]) == snapshot["export"]
    with pytest.raises(ParticipantActionRequired):
        active.start("extraction", cycle_id)
    assert Runtime(extraction_root, state, auth).workflow() == active.workflow()
    with monkeypatch.context() as preparation:
        preparation.setattr(
            publisher,
            "verify_deployed_agent",
            lambda *args: {
                "capability": "extraction",
                "parent_release_sha256": planning["sha256"],
                "artifacts_verified": {
                    "app/samples/invoice-ocr.pdf": active.release["files"][
                        "app/samples/invoice-ocr.pdf"
                    ]
                },
            },
        )
        prepared = publisher.prepare_deployed_workflow(root, target, extraction, login)
    assert prepared["restarted"] is True
    reset = active.workflow()
    assert reset["cycle_id"] == prepared["cycle_id"]
    assert reset["cycle_id"] != cycle_id
    assert reset["run"] is None and reset["planning"] is None
    assert reset["extraction"] is None and reset["available_actions"] == ["planning"]
    with pytest.raises(
        ParticipantActionRequired, match="Run the planning agent"
    ) as pending:
        publisher.verify_deployed_run(
            root, target, extraction, login, operation="planning"
        )
    assert pending.value.application_login == login
    assert login["password"] not in str(pending.value)
    assert calls == [
        "planning",
        "extraction",
    ]  # Restart and refresh start no inference.
    assert active.exported_invoice(started["run_id"]) == snapshot["export"]
    with pytest.raises(ParticipantActionRequired, match="earlier cycle"):
        active.start("planning", cycle_id)
    with pytest.raises(ParticipantActionRequired, match="new cycle"):
        publisher.verify_deployed_run(
            root, target, extraction, login, operation="extraction", cycle_id=cycle_id
        )
    assert snapshot_path.read_bytes() == before
    assert publisher.load_run_snapshot(root, accepted) == snapshot
    fresh_planning = active.start("planning", reset["cycle_id"])
    assert wait_terminal(active)["status"] == "complete"
    fresh_plan_receipt = publisher.verify_deployed_run(
        root,
        target,
        extraction,
        login,
        operation="planning",
        require_current_release=True,
    )
    assert fresh_plan_receipt["run_id"] == fresh_planning["run_id"]
    assert fresh_plan_receipt["release_sha256"] == extraction["sha256"]
    fresh_extraction = active.start("extraction", reset["cycle_id"])
    assert wait_terminal(active)["status"] == "complete"
    fresh_export_receipt = publisher.verify_deployed_run(
        root,
        target,
        extraction,
        login,
        operation="extraction",
        planning_run=fresh_plan_receipt,
        require_verified_planning=True,
    )
    assert fresh_export_receipt["run_id"] == fresh_extraction["run_id"]
    assert fresh_export_receipt["planning_origin"] == {
        "release_sha256": extraction["sha256"],
        "run_id": fresh_planning["run_id"],
    }
    assert calls == ["planning", "extraction", "planning", "extraction"]
    assert snapshot_path.read_bytes() == before
    atomic_json(snapshot_path, {**snapshot, "run_id": "f" * 32})
    with pytest.raises(ValueError, match="has changed"):
        publisher.load_run_snapshot(root, accepted)


def test_explicit_cycle_busy_retry_and_http_request_validation(
    deployed, tmp_path, monkeypatch
):
    runtime = Runtime(deployed[3], tmp_path / "state", browser_auth(tmp_path))
    started, finish = threading.Event(), threading.Event()
    calls = []

    async def stopped(root, output, *, progress, operation, checkpoint):
        calls.append(operation)
        started.set()
        assert finish.wait(timeout=5)
        return {"status": "blocked", "message": "Planning needs source review."}

    monkeypatch.setattr(deployed_runtime, "run_invoice", stopped)
    cycle_id = runtime.workflow()["cycle_id"]
    first = runtime.start("planning", cycle_id)
    assert started.wait(timeout=3)
    assert runtime.workflow()["available_actions"] == []
    for action in (
        lambda: runtime.start("planning", cycle_id),
        lambda: runtime.restart_workflow(cycle_id),
    ):
        with pytest.raises((ParticipantActionRequired, ValueError)):
            action()
    finish.set()
    assert wait_terminal(runtime)["status"] == "blocked"
    retry = runtime.start("planning", cycle_id)
    assert retry["run_id"] != first["run_id"]
    assert wait_terminal(runtime)["status"] == "blocked"
    assert runtime.workflow()["available_actions"] == ["planning", "restart"]
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler_for(runtime))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with httpx.Client(
            base_url=f"http://127.0.0.1:{server.server_port}",
            auth=httpx.BasicAuth("operator", "test-password"),
            trust_env=False,
        ) as client:
            headers = {"Origin": "https://example.cloudfront.net"}
            for payload in (
                {"action": [], "cycle_id": cycle_id},
                {"action": "planning", "cycle_id": "../other"},
                {"action": "unknown", "cycle_id": cycle_id},
                {"action": "planning", "cycle_id": cycle_id, "extra": True},
                [],
            ):
                assert (
                    client.post("/api/run", json=payload, headers=headers).status_code
                    == 400
                )
            assert (
                client.post(
                    "/api/run",
                    content=b"{",
                    headers={**headers, "Content-Type": "application/json"},
                ).status_code
                == 400
            )
            required = client.post(
                "/api/run",
                json={"action": "extraction", "cycle_id": cycle_id},
                headers=headers,
            )
            assert required.status_code == 409 and required.json()["action_required"]
            assert calls == ["planning", "planning"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def browser_auth(tmp_path):
    path = tmp_path / "browser.json"
    path.write_text(json.dumps({"username": "operator", "password": "test-password"}))
    path.chmod(0o600)
    return path


def wait_terminal(runtime):
    deadline = time.monotonic() + 5
    while time.monotonic() < deadline:
        status = runtime.status()
        if status["status"] != "running":
            return status
        time.sleep(0.01)
    raise AssertionError("Runtime did not finish")


def test_extraction_extends_exact_frozen_planning_archive(deployed):
    root, target, planning, extracted = deployed
    extraction, destination = extraction_release(deployed)
    manifest = verified_release(destination)
    assert manifest["capability"] == "extraction" and manifest["lab"] == 2
    assert manifest["parent_release_sha256"] == planning["sha256"]
    # The extraction release adds only the Lab 2 controller to the planning files.
    assert manifest["files"]["app/lab2_extraction.py"] == sha256_file(
        root / "localzone/app/lab2_extraction.py"
    )
    assert extraction["code_sha256"] != planning["code_sha256"]
    assert extraction["sha256"] != planning["sha256"]
    for name in ("evidence.json", "plan.json"):
        assert (destination / "app/checkpoints" / name).read_bytes() == (
            extracted / "app/checkpoints" / name
        ).read_bytes()
    receipt = json.loads((root / "outputs/lab2-bundle-receipt.json").read_text())
    assert receipt == extraction and receipt["target"] == target
    with pytest.raises(ValueError, match="parent release"):
        publisher.build_release(root, target, lab=2)
    with pytest.raises(ValueError, match="parent release"):
        publisher.build_release(root, target, lab=1, parent_release=planning)
    with pytest.raises(ValueError, match="another target"):
        publisher.build_release(
            root,
            {**target, "instance_id": "i-1123456789abcdef0"},
            lab=2,
            parent_release=planning,
        )


@pytest.mark.parametrize(
    "fault",
    [
        "planning_module",
        "extraction_module",
        "running",
        "identity",
        "export",
        "forged_export",
    ],
)
def test_freeze_rejects_untested_or_changed_workflows(deployed, fault):
    root, target, parent, _ = deployed
    if fault.endswith("_module"):
        module = "lab1_agent" if fault == "planning_module" else "lab2_extraction"
        path = root / f"localzone/app/{module}.py"
        path.write_text(
            path.read_text() + "\n# Changed after the recorded execution.\n"
        )
    elif fault in ("export", "forged_export"):
        path = root / "outputs/lab2-validated-invoice.json"
        if fault == "export":
            path.write_text(path.read_text() + "\n")
        else:
            exported = json.loads(path.read_text())
            exported["values"]["total"] = "0.00"
            atomic_json(path, exported)
            receipt_path = root / "outputs/lab2-execution-mode.json"
            receipt = json.loads(receipt_path.read_text())
            receipt["export_sha256"] = sha256_file(path)
            atomic_json(receipt_path, receipt)
    else:
        path = root / "outputs/lab2-execution-mode.json"
        receipt = json.loads(path.read_text())
        receipt["status" if fault == "running" else "plan_id"] = "unverified"
        atomic_json(path, receipt)
    with pytest.raises(ValueError, match="live receipt"):
        publisher.build_release(root, target, lab=2, parent_release=parent)


@pytest.mark.parametrize("fault", ["not_met", "changed_set"])
def test_freeze_requires_the_release_criterion(deployed, fault):
    root, target, parent, _ = deployed
    path = root / "outputs/lab2-release-evaluation.json"
    report = json.loads(path.read_text())
    if fault == "not_met":
        report["criterion_met"] = False
        report["cases"][0]["evaluators"]["release_criterion"]["passed"] = False
    else:
        cases = root / "labs/evaluation/cases.json"
        cases.write_text(cases.read_text() + "\n")
    atomic_json(path, report)
    named = "scanned-reference" if fault == "not_met" else "report or evaluation set"
    with pytest.raises(ValueError, match=f"release criterion: {named}"):
        publisher.build_release(root, target, lab=2, parent_release=parent)


def test_extraction_archive_carries_the_release_evaluation(deployed):
    root, target, parent, _ = deployed
    release = publisher.build_release(root, target, lab=2, parent_release=parent)
    with tarfile.open(release["path"], "r:gz") as archive:
        manifest = json.load(archive.extractfile("release.json"))
        packed = archive.extractfile("app/checkpoints/evaluation.json").read()
    report = root / "outputs/lab2-release-evaluation.json"
    assert packed == report.read_bytes()
    assert manifest["files"]["app/checkpoints/evaluation.json"] == sha256_file(report)


def test_parent_checkpoint_cannot_be_replaced_even_with_updated_receipts(deployed):
    root, target, parent, _ = deployed
    path = root / "outputs/lab1-validated-plan.json"
    plan = json.loads(path.read_text())
    plan["plan_id"] = "replacement-plan"
    atomic_json(path, plan)
    for owner in (1, 2):
        path = root / f"outputs/lab{owner}-execution-mode.json"
        receipt = json.loads(path.read_text())
        receipt["plan_id"] = plan["plan_id"]
        if owner == 2:
            export_path = root / "outputs/lab2-validated-invoice.json"
            exported = json.loads(export_path.read_text())
            exported["plan_id"] = plan["plan_id"]
            atomic_json(export_path, exported)
            receipt["export_sha256"] = sha256_file(export_path)
        atomic_json(path, receipt)
    with pytest.raises(ValueError, match="frozen planning checkpoint"):
        publisher.build_release(root, target, lab=2, parent_release=parent)


@pytest.mark.parametrize(
    "changes",
    [
        {"capability": None},
        {"capability": "other"},
        {"lab": 2},
        {"parent_release_sha256": "a" * 64},
        {"capability": "extraction", "lab": 2, "parent_release_sha256": "../other"},
    ],
)
def test_runtime_rejects_invalid_capability_and_ownership(deployed, changes):
    extracted = deployed[3]
    path = extracted / "release.json"
    manifest = json.loads(path.read_text())
    atomic_json(path, {**manifest, **changes})
    with pytest.raises(ValueError, match="capability"):
        verified_release(extracted)


def test_planning_runtime_starts_fresh_and_stops_before_extraction(
    deployed, tmp_path, monkeypatch
):
    import sys
    import idp_agents.inference_transport as transport

    extracted = deployed[3]
    events, model_calls = [], []

    @asynccontextmanager
    async def model():
        model_calls.append(1)
        yield object()

    def build(_, workspace, *, progress):
        assert workspace.probes_used == 0
        assert all("ocr" not in p.probed_methods for p in workspace.evidence.pages)
        return object(), {}

    async def optimize(agent, audit, workspace, *, semantic_evaluator, progress):
        # A controller double isolates capability dispatch from model execution.
        workspace.evidence = load_evidence(extracted / "app/checkpoints/evidence.json")
        progress("Planning", "Test controller generated a candidate.")
        return workspace.evidence, make_candidate_plan(workspace.evidence), []

    monkeypatch.setattr(transport, "open_vllm_model", model)
    monkeypatch.setitem(
        sys.modules, "lab1_agent", SimpleNamespace(build_planning_agent=build)
    )
    monkeypatch.setitem(
        sys.modules,
        "lab1_planning",
        SimpleNamespace(evaluator_optimizer=optimize, semantic_review=object()),
    )
    monkeypatch.setitem(
        sys.modules, "lab1_tools", SimpleNamespace(DocumentWorkspace=DocumentWorkspace)
    )
    # Importing extraction would fail, so planning cannot silently fall through.
    monkeypatch.setitem(sys.modules, "lab2_extraction", SimpleNamespace())
    output = tmp_path / "planning-run"
    result = asyncio.run(
        deployed_runtime.run_invoice(
            extracted, output, progress=lambda *args, **kwargs: events.append(args[0])
        )
    )
    assert result["status"] == "complete"
    assert "export" not in result and not (output / "export.json").exists()
    evidence = load_evidence(output / "evidence.json")
    plan = load_plan(output / "plan.json", evidence, require_validated=True)
    assert (
        plan.plan_id
        != json.loads((extracted / "app/checkpoints/plan.json").read_text())["plan_id"]
    )
    assert len(model_calls) == 1 and "Acceptance" in events


@pytest.mark.parametrize("failure", [None, "timeout", "incomplete"])
def test_extraction_runtime_reuses_checkpoint_and_retains_failed_evidence(
    deployed, tmp_path, monkeypatch, failure
):
    import sys
    import idp_agents.inference_transport as transport
    from app import lab2_extraction as extraction

    _, extracted = extraction_release(deployed)
    before = {
        name: (extracted / "app/checkpoints" / name).read_bytes()
        for name in ("plan.json", "evidence.json")
    }
    selections = []

    @asynccontextmanager
    async def model():
        if failure == "timeout":
            raise TimeoutError("Provider detail must not enter receipts")
        yield object()

    async def select(_, prompt):
        if failure == "incomplete":
            raise RuntimeError("Secret provider response must not enter receipts")
        evidence = load_evidence(extracted / "app/checkpoints/evidence.json")
        plan = load_plan(
            extracted / "app/checkpoints/plan.json", evidence, require_validated=True
        )
        selections.append(1)
        return select_fields(candidate_catalog(plan, evidence))

    monkeypatch.setattr(transport, "open_vllm_model", model)
    monkeypatch.setattr(extraction, "select_candidates", select)
    monkeypatch.setitem(sys.modules, "lab2_extraction", extraction)
    for name in ("lab1_agent", "lab1_tools", "lab1_planning"):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace())
    events = []
    output = tmp_path / "extraction-run"
    result = asyncio.run(
        deployed_runtime.run_invoice(
            extracted,
            output,
            progress=lambda stage, detail, **kwargs: events.append((stage, detail)),
        )
    )
    original = json.loads(before["plan.json"])
    assert result["plan_id"] == original["plan_id"]
    assert result["operation_id"] == original["operation_id"]
    assert result["evidence_hash"] == original["evidence_hash"]
    assert json.loads((output / "plan.json").read_text()) == original
    assert all(
        (extracted / "app/checkpoints" / name).read_bytes() == data
        for name, data in before.items()
    )
    assert any("Reusing its reader observations" in detail for _, detail in events)
    if failure:
        assert result["status"] == "blocked" and not (output / "export.json").exists()
        incident = json.loads(next((output / "incidents").glob("*.json")).read_text())
        assert incident["stage"] == "extraction"
        assert incident["plan"]["plan_id"] == original["plan_id"]
        assert "Provider detail" not in json.dumps(incident)
        assert "Secret provider" not in json.dumps(incident)
    else:
        assert result["status"] == "complete" and len(selections) == 1
        assert result["export"]["plan_id"] == original["plan_id"]
        assert all(result["export"]["validations"].values())
        candidates = json.loads((output / "candidates.json").read_text())
        assert candidates == result["candidates"]
        assert (
            json.loads((output / "selection.json").read_text()) == result["selection"]
        )


def test_reruns_refresh_locking_progress_and_release_isolation(
    deployed, tmp_path, monkeypatch
):
    _, _, planning, extracted = deployed
    auth = browser_auth(tmp_path)
    runtime = Runtime(extracted, tmp_path / "state", auth)
    _, other_root = extraction_release(deployed)
    started, finish = threading.Event(), threading.Event()
    calls = []

    async def workflow(root, output, *, progress):
        calls.append(output)
        atomic_json(output / "evidence.json", {"retained": True})
        progress(
            "Reading",
            "Observed test transition.",
            page_number=1,
            region_ids=["source-region"],
        )
        started.set()
        assert finish.wait(timeout=5)
        return {"status": "complete", "mode": "live-strands"}

    monkeypatch.setattr(deployed_runtime, "run_invoice", workflow)
    first = runtime.start()
    assert started.wait(timeout=3)
    current = runtime.status()
    assert current["run_id"] == first["run_id"]
    assert runtime.start()["run_id"] == first["run_id"] and len(calls) == 1
    peer = Runtime(extracted, tmp_path / "state", auth)
    assert peer.status()["status"] == "running"
    other = Runtime(other_root, tmp_path / "state", auth)
    with pytest.raises(ValueError, match="operation is active"):
        other.start()
    assert current["release_sha256"] == planning["sha256"]
    finish.set()
    complete = wait_terminal(runtime)
    assert [e["sequence"] for e in complete["events"]] == [1, 2, 3]
    assert all(
        e["run_id"] == first["run_id"] and e["recorded_at"] and e["document_sha256"]
        for e in complete["events"]
    )
    assert complete["events"][1]["page_number"] == 1
    assert complete["events"][1]["region_ids"] == ["source-region"]
    assert len(calls) == 1  # Reading status and refreshing never invoke the workflow.
    second = runtime.start()
    assert second["run_id"] != first["run_id"]
    assert wait_terminal(runtime)["status"] == "complete"
    first_path = runtime.output / first["run_id"]
    assert json.loads((first_path / "run.json").read_text())["status"] == "complete"
    assert (first_path / "evidence.json").exists()
    assert other.output != runtime.output
    assert other.status()["status"] == "idle"


def test_restart_marks_orphaned_run_interrupted_and_preserves_artifacts(
    deployed, tmp_path
):
    auth = browser_auth(tmp_path)
    runtime = Runtime(deployed[3], tmp_path / "state", auth)
    run = {
        "run_id": "a" * 32,
        "release_sha256": deployed[2]["sha256"],
        "document_sha256": json.loads(
            (deployed[3] / "app/checkpoints/plan.json").read_text()
        )["document_sha256"],
        "status": "running",
        "mode": "live-strands",
        "events": [],
        "active_pages": [1],
    }
    runtime.save(run)
    atomic_json(runtime.output / run["run_id"] / "evidence.json", {"retained": True})
    # Restart under a new archive also recovers the orphaned earlier invocation.
    _, destination = extraction_release(deployed)
    newer = Runtime(destination, tmp_path / "state", auth)
    recovered = runtime.status()
    assert recovered["status"] == "interrupted" and recovered["run_id"] == run["run_id"]
    assert recovered["active_pages"] == []
    assert recovered["events"][-1]["stage"] == "Interrupted"
    assert (runtime.output / run["run_id"] / "evidence.json").exists()
    assert (
        json.loads((runtime.output / run["run_id"] / "run.json").read_text())["status"]
        == "interrupted"
    )
    assert newer.status()["status"] == "idle"


def test_worker_failure_stops_without_exposing_exception_details(
    deployed, tmp_path, monkeypatch
):
    runtime = Runtime(deployed[3], tmp_path / "state", browser_auth(tmp_path))

    async def failure(*args, **kwargs):
        raise RuntimeError("Credential-bearing upstream details")

    monkeypatch.setattr(deployed_runtime, "run_invoice", failure)
    runtime.start()
    result = wait_terminal(runtime)
    assert result["status"] == "blocked"
    assert result["failure_code"] == "RuntimeError"
    assert result["events"][-1]["stage"] == "Stopped"
    assert "Credential-bearing" not in json.dumps(result)
    descriptor = runtime.claim_target()
    import os

    os.close(descriptor)


def test_startup_recovery_waits_for_publication_checkpoint(deployed, tmp_path):
    import os

    auth = browser_auth(tmp_path)
    original = Runtime(deployed[3], tmp_path / "state", auth)
    run = {
        "run_id": "b" * 32,
        "release_sha256": deployed[2]["sha256"],
        "document_sha256": original.release["files"]["app/samples/invoice-ocr.pdf"],
        "status": "running",
        "mode": "live-strands",
        "events": [],
        "active_pages": [1],
    }
    original.save(run)
    descriptor = original.claim_target()
    try:
        restarted = Runtime(deployed[3], tmp_path / "state", auth)
        # Startup remains available for the publisher's health check.
        assert restarted.status()["status"] == "running"
        assert restarted.operator == original.operator
    finally:
        os.close(descriptor)
    recovered = wait_terminal(restarted)
    assert recovered["status"] == "interrupted"
    assert recovered["active_pages"] == []
    assert recovered["run_id"] == run["run_id"]
    assert recovered["events"][-1]["stage"] == "Interrupted"


def test_upgrade_preserves_older_run_without_inventing_invocation_identity(
    deployed, tmp_path
):
    old_path = tmp_path / "state/releases" / deployed[2]["code_sha256"] / "run.json"
    atomic_json(
        old_path,
        {"status": "running", "mode": "live-strands", "incident_id": "retained"},
    )
    runtime = Runtime(deployed[3], tmp_path / "state", browser_auth(tmp_path))
    older = json.loads(old_path.read_text())
    assert older["status"] == "interrupted" and older["incident_id"] == "retained"
    assert "run_id" not in older
    assert runtime.status()["status"] == "idle"
    assert runtime.output != old_path.parent


def test_cancellation_is_interrupted_and_releases_target_lock(
    deployed, tmp_path, monkeypatch
):
    runtime = Runtime(deployed[3], tmp_path / "state", browser_auth(tmp_path))

    async def cancelled(*args, **kwargs):
        raise asyncio.CancelledError()

    monkeypatch.setattr(deployed_runtime, "run_invoice", cancelled)
    runtime.start()
    result = wait_terminal(runtime)
    assert result["status"] == "interrupted"
    assert result["events"][-1]["stage"] == "Interrupted"
    descriptor = runtime.claim_target()
    import os

    os.close(descriptor)


def test_source_change_after_startup_is_blocked_before_model_invocation(
    deployed, tmp_path, monkeypatch
):
    import idp_agents.inference_transport as transport

    runtime = Runtime(deployed[3], tmp_path / "state", browser_auth(tmp_path))
    expected = runtime.release["files"]["app/samples/invoice-ocr.pdf"]

    def refuse_model(*args, **kwargs):
        raise AssertionError("A changed source must not reach live inference")

    monkeypatch.setattr(transport, "open_vllm_model", refuse_model)
    (deployed[3] / "app/samples/invoice-ocr.pdf").write_bytes(b"substituted source")
    runtime.start()
    result = wait_terminal(runtime)
    assert result["status"] == "blocked" and result["failure_code"] == "ValueError"
    assert result["document_sha256"] == expected
    assert not (runtime.output / result["run_id"] / "export.json").exists()


@pytest.mark.parametrize(
    "fault", [None, "release_sha256", "capability", "parent_release_sha256"]
)
def test_deployment_checks_do_not_attest_live_workflow(deployed, monkeypatch, fault):
    root, target, release, extracted = deployed
    manifest = verified_release(extracted)
    health = {
        "status": "ready",
        "lab": 1,
        "code_sha256": manifest["code_sha256"],
        "release_sha256": release["sha256"],
        "capability": "planning",
        "parent_release_sha256": None,
        "skills": manifest["skills"],
    }
    if fault:
        health[fault] = "incorrect"
    paths = []
    artifacts = {
        "/": "frontend/index.html",
        "/app.js": "frontend/app.js",
        "/style.css": "frontend/style.css",
        "/api/invoices/sample-b/pdf": "app/samples/invoice-ocr.pdf",
    }

    def respond(request):
        paths.append(request.url.path)
        assert request.method == "GET"
        assert request.headers["Authorization"].startswith("Basic ")
        if request.url.path == "/deployment.json":
            return httpx.Response(
                200,
                json={
                    "status": "active",
                    "lab": 1,
                    "release_sha256": release["sha256"],
                },
            )
        if request.url.path == "/api/health":
            return httpx.Response(200, json=health)
        return httpx.Response(
            200, content=(extracted / artifacts[request.url.path]).read_bytes()
        )

    client = httpx.Client
    monkeypatch.setattr(
        publisher.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    login = {"username": "operator", "password": "test-password"}
    if fault:
        with pytest.raises(ValueError, match="reviewed agent"):
            publisher.verify_deployed_agent(root, target, release, login)
    else:
        receipt = publisher.verify_deployed_agent(root, target, release, login)
        assert receipt["inference_tested"] is False
        assert receipt["capability"] == "planning"
        assert receipt["release_sha256"] == release["sha256"]
    assert "/api/run" not in paths


@pytest.mark.parametrize(
    "fault",
    [
        None,
        "unknown_release",
        "parent_release_sha256",
        "code_sha256",
        "skills",
        "health_status",
        "deployment_status",
        "frontend",
        "source_pdf",
        "local_archive",
    ],
)
def test_planning_check_recognizes_only_verified_extraction_transition(
    deployed, monkeypatch, fault
):
    from idp_agents.progress import ParticipantActionRequired

    root, target, planning, _ = deployed
    extraction, extracted = extraction_release(deployed)
    manifest = verified_release(extracted)
    deployment = {
        "status": "active",
        "lab": 2,
        "release_sha256": extraction["sha256"],
    }
    health = {
        "status": "ready",
        "lab": 2,
        "release_sha256": extraction["sha256"],
        **{
            key: manifest[key]
            for key in (
                "code_sha256",
                "capability",
                "parent_release_sha256",
                "skills",
            )
        },
    }
    if fault == "unknown_release":
        deployment["release_sha256"] = health["release_sha256"] = "f" * 64
    elif fault in ("parent_release_sha256", "code_sha256", "skills"):
        health[fault] = "incorrect"
    elif fault == "health_status":
        health["status"] = "blocked"
    elif fault == "deployment_status":
        deployment["status"] = "inactive"
    elif fault == "local_archive":
        Path(extraction["path"]).write_bytes(b"changed archive")
    paths = []
    artifacts = {
        "/": "frontend/index.html",
        "/app.js": "frontend/app.js",
        "/style.css": "frontend/style.css",
        "/api/invoices/sample-b/pdf": "app/samples/invoice-ocr.pdf",
    }

    def respond(request):
        paths.append(request.url.path)
        assert request.method == "GET"
        assert request.headers["Authorization"].startswith("Basic ")
        if request.url.path == "/deployment.json":
            return httpx.Response(200, json=deployment)
        if request.url.path == "/api/health":
            return httpx.Response(200, json=health)
        if (fault == "frontend" and request.url.path == "/app.js") or (
            fault == "source_pdf" and request.url.path == "/api/invoices/sample-b/pdf"
        ):
            return httpx.Response(200, content=b"changed artifact")
        return httpx.Response(
            200, content=(extracted / artifacts[request.url.path]).read_bytes()
        )

    client = httpx.Client
    monkeypatch.setattr(
        publisher.httpx,
        "Client",
        lambda **kwargs: client(transport=httpx.MockTransport(respond), **kwargs),
    )
    login = {"username": "operator", "password": "test-password"}
    error_type = ValueError if fault else ParticipantActionRequired
    with pytest.raises(error_type) as caught:
        publisher.verify_deployed_agent(root, target, planning, login)
    if not fault:
        assert "extraction release is already active" in str(caught.value)
        assert "section 3.2" in str(caught.value)
        assert caught.value.application_url == f"https://{target['domain']}/"
        assert caught.value.application_login == login
    assert "/api/run" not in paths
    assert not list((root / "outputs/releases").glob("*.verified.json"))
    if not fault:
        receipt = publisher.verify_deployed_agent(root, target, extraction, login)
        assert receipt["capability"] == "extraction"
        assert receipt["release_sha256"] == extraction["sha256"]
        assert receipt["inference_tested"] is False
        assert "/api/run" not in paths


def test_notebook_callers_preserve_ownership_and_app_avoids_raw_results():
    notebooks = {
        lab: json.loads(next((ROOT / "labs").glob(f"Lab {lab}*.ipynb")).read_text())
        for lab in (1, 2, 3)
    }
    planning = "\n".join("".join(c["source"]) for c in notebooks[1]["cells"])
    extraction = "\n".join("".join(c["source"]) for c in notebooks[2]["cells"])
    deployment = "\n".join("".join(c["source"]) for c in notebooks[3]["cells"])
    assert "publisher.build_release(ROOT, target, lab=1)" in planning
    assert "publisher.load_release(ROOT, target, lab=1)" in extraction
    assert "ROOT, target, lab=2, parent_release=parent_release" in extraction
    assert "publisher.build_release" not in deployment
    assert "publisher.load_release(ROOT, target, lab=1)" in deployment
    assert "publisher.load_release(ROOT, target, lab=2)" in deployment
    deployment_cells = [c for c in notebooks[3]["cells"] if c["cell_type"] == "code"]
    publication_cells = [
        c for c in deployment_cells if "show_publish_control" in "".join(c["source"])
    ]
    assert len(publication_cells) == 1
    assert "ROOT, target, extraction_release" in "".join(publication_cells[0]["source"])
    planning_check = next(c for c in deployment_cells if c["id"] == "lab3-planning-run")
    assert "extraction_release" in "".join(planning_check["source"])
    assert "require_current_release=True" in "".join(planning_check["source"])
    frontend = (ROOT / "localzone/frontend/app.js").read_text()
    assert "innerHTML" not in frontend and "outerHTML" not in frontend
    assert "replaceChildren" in frontend and "textContent = value" in frontend
    assert "<pre" not in (ROOT / "localzone/frontend/index.html").read_text()


def test_frozen_receipt_loads_without_rebuilding_and_rejects_changed_bytes(
    deployed, monkeypatch
):
    root, target, release, _ = deployed
    monkeypatch.setattr(
        publisher,
        "build_release",
        lambda *args, **kwargs: pytest.fail("Deployment must not rebuild a package"),
    )
    assert publisher.load_release(root, target, lab=1) == release
    with pytest.raises(ValueError, match="another target"):
        publisher.load_release(root, {**target, "bucket": "other-bucket"}, lab=1)
    with pytest.raises(ValueError, match="package owner"):
        publisher.load_release(root, target, lab=True)
    Path(release["path"]).write_bytes(b"changed archive")
    with pytest.raises(ValueError, match="changed"):
        publisher.load_release(root, target, lab=1)


@pytest.mark.parametrize(
    ("zone", "state", "accepted"),
    [
        ("us-west-2-lax-1b", "running", True),
        ("us-west-2-lax-1b", "stopped", False),
        ("us-west-2-phx-2a", "running", False),
    ],
)
def test_target_readiness_requires_running_los_angeles_instance(
    deployed, monkeypatch, zone, state, accepted
):
    _, target, _, _ = deployed
    client = SimpleNamespace(close=lambda: None)
    monkeypatch.setattr(
        publisher, "_session", lambda: SimpleNamespace(client=lambda *a, **kw: client)
    )
    placement = {"zone": zone, "state": state}
    monkeypatch.setattr(
        "idp_agents.aws_edge.verify_local_zone_instance", lambda *args: placement
    )
    if accepted:
        assert publisher.verify_target(target) == placement
    else:
        with pytest.raises(ValueError, match="Los Angeles"):
            publisher.verify_target(target)


@pytest.mark.parametrize("capability", ["planning", "extraction"])
@pytest.mark.parametrize(
    "fault",
    [
        None,
        "idle",
        "idle_wrong_archive",
        "running",
        "blocked",
        "failed",
        "review_required",
        "interrupted",
        "unknown_status",
        "wrong_archive",
        "wrong_code",
        "wrong_capability",
        "wrong_parent",
        "wrong_mode",
        "wrong_run_id",
        "wrong_identity",
        "frozen_planning",
        "bad_tool_outcome",
        "replanned_extraction",
        "forged_export",
        "oversize",
    ],
)
def test_deployed_invocation_checks_actual_checkpoint_and_export(
    deployed, monkeypatch, capability, fault
):
    root, target, release, extracted = deployed
    evidence = load_evidence(root / "outputs/lab1-evidence.json")
    plan = load_plan(
        root / "outputs/lab1-validated-plan.json", evidence, require_validated=True
    )
    frozen_plan_id = plan.plan_id
    if capability == "extraction":
        release = publisher.build_release(root, target, lab=2, parent_release=release)
        with tarfile.open(release["path"], "r:gz") as archive:
            manifest = json.load(archive.extractfile("release.json"))
    else:
        manifest = verified_release(extracted)
        plan = plan.model_copy(update={"plan_id": "new-plan", "operation_id": "new-op"})
    catalog = candidate_catalog(plan, evidence)
    selection = select_fields(catalog)
    exported = finalize_export(
        plan, evidence, catalog, selection, reviewed_evidence_hash=plan.evidence_hash
    )
    # Boundary tests use deterministic fixtures, never evidence of live inference.
    run = {
        "status": "complete",
        "mode": "live-strands",
        "run_id": "a" * 32,
        "release_sha256": release["sha256"],
        "code_sha256": manifest["code_sha256"],
        "capability": capability,
        "parent_release_sha256": manifest["parent_release_sha256"],
        **{
            name: getattr(plan, name)
            for name in ("document_sha256", "evidence_hash", "plan_id", "operation_id")
        },
        "plan": plan.model_dump(mode="json"),
        "evidence": evidence.model_dump(mode="json"),
        "selection": selection.model_dump(mode="json"),
        "export": (
            exported.model_dump(mode="json") if capability == "extraction" else None
        ),
        "events": [
            {"outcome": "success", "detail": detail}
            for detail in (
                "PDF skill activated",
                "inspect_invoice: completed",
                "probe_invoice_page: completed",
            )
        ],
    }
    applicable = fault in (
        None,
        "idle",
        "idle_wrong_archive",
        "running",
        "blocked",
        "failed",
        "review_required",
        "interrupted",
        "unknown_status",
        "wrong_archive",
        "wrong_code",
        "wrong_capability",
        "wrong_parent",
        "wrong_mode",
        "wrong_run_id",
        "wrong_identity",
        "oversize",
    )
    if fault in ("idle", "idle_wrong_archive"):
        run = {
            key: value
            for key, value in run.items()
            if key
            in (
                "release_sha256",
                "code_sha256",
                "capability",
                "parent_release_sha256",
            )
        }
        run["status"] = "idle"
        if fault == "idle_wrong_archive":
            run["release_sha256"] = "b" * 64
    elif fault in ("running", "blocked", "failed", "review_required", "interrupted"):
        run["status"] = fault
    elif fault == "unknown_status":
        run["status"] = "unexpected"
    elif fault == "wrong_archive":
        run["release_sha256"] = "b" * 64
    elif fault == "wrong_code":
        run["code_sha256"] = "b" * 64
    elif fault == "wrong_capability":
        run["capability"] = "unreviewed"
    elif fault == "wrong_parent":
        run["parent_release_sha256"] = "b" * 64
    elif fault == "wrong_mode":
        run["mode"] = "offline"
    elif fault == "wrong_run_id":
        run["run_id"] = "../other"
    elif fault == "wrong_identity":
        run["document_sha256"] = "b" * 64
    elif capability == "planning" and fault == "frozen_planning":
        applicable = True
        run["plan"]["plan_id"] = frozen_plan_id
        run["plan_id"] = frozen_plan_id
    elif capability == "planning" and fault == "bad_tool_outcome":
        applicable = True
        run["events"][2]["outcome"] = "warning"
    elif capability == "extraction" and fault == "replanned_extraction":
        applicable = True
        run["plan"]["plan_id"] = run["plan_id"] = "another-plan"
    elif capability == "extraction" and fault == "forged_export":
        applicable = True
        run["export"]["values"]["total"] = "0.01"
    paths = []

    def respond(request):
        paths.append(request.url.path)
        assert request.method == "GET"
        assert request.headers["Authorization"].startswith("Basic ")
        assert request.url.scheme == "https"
        return (
            httpx.Response(200, content=b"x" * (5 * 1024 * 1024 + 1))
            if fault == "oversize"
            else httpx.Response(200, json=run)
        )

    client = httpx.Client

    def connected(**kwargs):
        assert kwargs["follow_redirects"] is False and kwargs["trust_env"] is False
        assert kwargs.get("verify", True) is True
        return client(transport=httpx.MockTransport(respond), **kwargs)

    monkeypatch.setattr(publisher.httpx, "Client", connected)
    login = {"username": "operator", "password": "test-password"}
    snapshot = root / f"outputs/lab3-{capability}-run.json"
    if fault and applicable:
        message = {
            "idle": "No invocation has started.*choose Run agent",
            "idle_wrong_archive": "does not match the reviewed release",
            "running": "still running.*Wait for completion",
            "blocked": "did not complete successfully.*resolve the cause",
            "failed": "did not complete successfully.*resolve the cause",
            "review_required": "did not complete successfully.*resolve the cause",
            "interrupted": "did not complete successfully.*resolve the cause",
            "unknown_status": "did not complete successfully.*resolve the cause",
            "wrong_archive": "does not match the reviewed release",
            "wrong_code": "does not match the reviewed release",
            "wrong_capability": "does not match the reviewed release",
            "wrong_parent": "does not match the reviewed release",
        }.get(fault)
        error_type = ValueError
        if fault == "idle" and capability == "planning":
            from idp_agents.progress import ParticipantActionRequired

            error_type = ParticipantActionRequired
            message = (
                "Planning has not started.*choose Run planning agent.*"
                "Reading plan accepted.*rerun this cell"
            )
        with pytest.raises(error_type, match=message):
            publisher.verify_deployed_run(root, target, release, login)
        assert not snapshot.exists()
    else:
        result = publisher.verify_deployed_run(root, target, release, login)
        assert result["run_id"] == run["run_id"]
        assert result["snapshot_sha256"] == sha256_file(snapshot)
        assert json.loads(snapshot.read_text()) == run
        assert result["live_inference_verified"] is True
        assert "test-password" not in snapshot.read_text()
    assert paths == ["/api/run"]

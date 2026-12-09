"""Fixed-invoice live runtime behind the provisioned Nginx and CloudFront."""

import asyncio
import base64
import fcntl
import hashlib
import json
import os
import re
import secrets
import stat
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

from idp_agents.artifacts import (
    atomic_json,
    load_evidence,
    load_plan,
    load_export,
    record_incident,
)
from idp_agents.contracts import DocumentEvidence, ExtractionPlanV2, Finding, utc_now
from idp_agents.identity import sha256_file, admitted_pdf
from idp_agents.planning import accept_plan, validate_plan
from idp_agents.progress import ParticipantActionRequired
from idp_agents.pdf_worker import profile_document, render_page


def verified_release(root):
    """Refuse a corrupt release or a checkpoint from another document."""
    release = json.loads((root / "release.json").read_text())
    capability = release.get("capability")
    parent = release.get("parent_release_sha256")
    if (
        capability not in {"planning", "extraction"}
        or type(release.get("lab")) is not int
        or release["lab"] != (1 if capability == "planning" else 2)
        or "parent_release_sha256" not in release
        or (capability == "planning" and parent is not None)
        or (
            capability == "extraction"
            and (
                not isinstance(parent, str) or not re.fullmatch("[a-f0-9]{64}", parent)
            )
        )
    ):
        raise ValueError("Invalid release capability, ownership or planning parent")
    required = {
        "app/checkpoints/evidence.json",
        "app/checkpoints/plan.json",
        "app/samples/invoice-ocr.pdf",
    }
    if not required <= release["files"].keys():
        raise ValueError("Release manifest must bind source and checkpoint files")
    expected = hashlib.sha256(
        json.dumps(release["files"], sort_keys=True).encode()
    ).hexdigest()
    if release["code_sha256"] != expected:
        raise ValueError("Release code identity differs from its file manifest")
    for name, expected in release["files"].items():
        path = root / name
        if (
            not path.resolve().is_relative_to(root.resolve())
            or any(p.is_symlink() for p in (path, *path.parents) if p != root)
            or not path.is_file()
        ):
            raise ValueError("Unsafe release path")
        if sha256_file(path) != expected:
            raise ValueError("Release integrity check failed")
    evidence = load_evidence(root / "app/checkpoints/evidence.json")
    plan = load_plan(
        root / "app/checkpoints/plan.json", evidence, require_validated=True
    )
    if sha256_file(root / "app/samples/invoice-ocr.pdf") != plan.document_sha256:
        raise ValueError("Release source and validated plan differ")
    return release


async def run_invoice(root, output, *, progress=None, operation=None, checkpoint=None):
    """Run an explicit stage; retain the packaged-checkpoint legacy interface."""
    from idp_agents.inference_transport import open_vllm_model

    release = verified_release(root)
    notify = progress or (lambda *args, **kwargs: None)
    source = root / "app/samples/invoice-ocr.pdf"
    evidence = load_evidence(root / "app/checkpoints/evidence.json")
    plan = load_plan(
        root / "app/checkpoints/plan.json", evidence, require_validated=True
    )
    workspace = None
    stage = operation or release["capability"]
    if stage not in {"planning", "extraction"} or (
        stage == "extraction" and release["capability"] != "extraction"
    ):
        raise ValueError("Unsupported release operation")
    if operation == "extraction":
        if checkpoint is None:
            raise ValueError(
                "Explicit extraction requires an accepted runtime checkpoint"
            )
        evidence = DocumentEvidence.model_validate(checkpoint["evidence"])
        plan = ExtractionPlanV2.model_validate(checkpoint["plan"])
        validate_plan(plan, evidence, require_validated=True)
        admitted_pdf(source, source.parent, plan.document_sha256)
    try:
        async with asyncio.timeout(300):
            attempts = []
            if stage == "planning":
                from lab1_agent import build_planning_agent
                from lab1_planning import evaluator_optimizer, semantic_review
                from lab1_tools import DocumentWorkspace

                plan = None
                workspace = DocumentWorkspace(
                    source, source.parent, sha256_file(source)
                )

                def planning_progress(label, detail, **metadata):
                    nonlocal plan
                    if "plan" in metadata:
                        plan = ExtractionPlanV2.model_validate(metadata["plan"])
                    if label == "Evaluation" and plan is not None:
                        plan = plan.model_copy(
                            update={
                                "findings": [
                                    Finding.model_validate(f)
                                    for f in metadata["findings"]
                                ]
                            }
                        )
                    notify(
                        label,
                        detail,
                        evidence=workspace.evidence.model_dump(mode="json"),
                        **metadata,
                    )

                workspace.progress = planning_progress
                planning_progress("Workspace", "Opened a fresh planning workspace.")
                async with open_vllm_model() as model:
                    agent, audit = build_planning_agent(
                        model, workspace, progress=planning_progress
                    )

                    async def critique(candidate, observed):
                        return await semantic_review(model, candidate, observed)

                    evidence, plan, attempts = await evaluator_optimizer(
                        agent,
                        audit,
                        workspace,
                        semantic_evaluator=critique,
                        progress=planning_progress,
                    )
                stage = "acceptance"
                notify(
                    "Acceptance", "Checking the source and accepting the reading plan."
                )
                workspace.check_document(evidence.document_sha256)
                plan = accept_plan(plan, evidence)
            else:
                notify(
                    "Checkpoint",
                    "Verified the accepted plan. Reusing its reader observations.",
                    plan_id=plan.plan_id,
                    operation_id=plan.operation_id,
                    evidence_hash=plan.evidence_hash,
                )
            atomic_json(output / "evidence.json", evidence)
            atomic_json(output / "plan.json", plan)
            notify(
                "Checkpoint",
                "Saved this invocation's accepted checkpoint.",
                state="success",
                plan_id=plan.plan_id,
                operation_id=plan.operation_id,
                evidence_hash=plan.evidence_hash,
                plan=plan.model_dump(mode="json"),
                evidence=evidence.model_dump(mode="json"),
            )
            result = {
                "status": "complete",
                "mode": "live-strands",
                "plan_id": plan.plan_id,
                "operation_id": plan.operation_id,
                "evidence_hash": plan.evidence_hash,
                "plan": plan.model_dump(mode="json"),
                "evidence": evidence.model_dump(mode="json"),
                "attempts": attempts,
            }
            if (operation or release["capability"]) == "extraction":
                from lab2_extraction import run_extraction

                async with open_vllm_model() as model:
                    extraction = await run_extraction(
                        model, plan, evidence, source, source.parent, progress=notify
                    )
                exported = extraction["export"]
                candidates = [c.model_dump(mode="json") for c in extraction["catalog"]]
                selection = extraction["selection"].model_dump(mode="json")
                atomic_json(output / "candidates.json", candidates)
                atomic_json(output / "selection.json", selection)
                atomic_json(output / "export.json", exported)
                result.update(
                    export=exported.model_dump(mode="json"),
                    candidates=candidates,
                    selection=selection,
                    extraction_attempts=extraction["attempts"],
                )
            return result
    except Exception as exc:
        evidence = workspace.evidence if workspace is not None else evidence
        atomic_json(output / "evidence.json", evidence)
        if plan is not None:
            atomic_json(output / "plan.json", plan)
        incident = record_incident(
            output / "incidents",
            stage=stage,
            evidence=evidence,
            plan=plan,
            failure_code=type(exc).__name__,
            findings=plan.findings if plan is not None else (),
        )
        return {
            "status": "blocked",
            "failure_code": type(exc).__name__,
            "incident_id": incident.stem,
            "message": (
                "The live workflow exceeded its time limit."
                if isinstance(exc, TimeoutError)
                else (
                    "Unresolved reading findings require review."
                    if plan is not None and plan.status == "review_required"
                    else (
                        "Source or invoice validation stopped the workflow."
                        if isinstance(exc, (ValueError, PermissionError))
                        else "Live agent execution did not complete."
                    )
                )
            ),
            "plan_id": plan.plan_id if plan is not None else None,
            "operation_id": plan.operation_id if plan is not None else None,
            "evidence_hash": plan.evidence_hash if plan is not None else None,
            "evidence": evidence.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json") if plan is not None else None,
        }


class Runtime:
    def __init__(self, root, state, auth_file):
        self.root, self.state = root, state
        self.release = verified_release(root)
        # The fixed publisher verifies the TAR digest before creating this directory.
        self.archive_sha256 = root.resolve().name
        if not re.fullmatch("[a-f0-9]{64}", self.archive_sha256):
            raise ValueError(
                "Runtime requires the publisher's archive SHA-256 directory"
            )
        if (
            auth_file.is_symlink()
            or not stat.S_ISREG(auth_file.stat().st_mode)
            or auth_file.stat().st_mode & 0o077
        ):
            raise ValueError("Browser credentials require a protected regular file")
        auth = json.loads(auth_file.read_text())
        if set(auth) != {"username", "password"} or any(
            not isinstance(v, str) or not v or not v.isascii() for v in auth.values()
        ):
            raise ValueError("Invalid browser authentication configuration")
        self.basic = base64.b64encode(
            f"{auth['username']}:{auth['password']}".encode()
        ).decode()
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        credentials = state / "credentials"
        credentials.mkdir(exist_ok=True, mode=0o700)
        token = credentials / "operator.token"
        if not token.exists():
            descriptor = os.open(
                token, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
            )
            with os.fdopen(descriptor, "w") as stream:
                stream.write(secrets.token_urlsafe(32))
        if (
            token.is_symlink()
            or not stat.S_ISREG(token.stat().st_mode)
            or token.stat().st_mode & 0o077
        ):
            raise ValueError("Invalid operator token permissions")
        self.operator = token.read_text().strip()
        self.output = state / "releases" / self.archive_sha256
        self.output.mkdir(parents=True, exist_ok=True, mode=0o700)
        self.receipt = self.output / "run.json"
        # One invoice job per process; scale with a durable queue if needed.
        self.lock = threading.Lock()
        try:
            descriptor = self.claim_target()
        except ValueError:
            # The publisher holds the checkpoint through the new service health check.
            threading.Thread(target=self.recover_after_checkpoint, daemon=True).start()
        else:
            try:
                self.recover_interrupted()
            finally:
                os.close(descriptor)

    def recover_interrupted(self):
        """Call only while owning the target checkpoint, so live runs stay intact."""
        for receipt in (self.state / "releases").glob("*/run.json"):
            previous = json.loads(receipt.read_text())
            if previous.get("status") != "running":
                continue
            if "run_id" not in previous:
                # Preserve older runs in their original code-hash namespace.
                previous.update(
                    status="interrupted",
                    active_pages=[],
                    finished_at=utc_now().isoformat(),
                )
                atomic_json(receipt, previous)
                continue
            if not re.fullmatch("[a-f0-9]{32}", previous.get("run_id", "")):
                raise ValueError("Invalid persisted invocation identity")
            previous.update(
                status="interrupted", active_pages=[], finished_at=utc_now().isoformat()
            )
            previous["events"].append(
                {
                    "sequence": len(previous["events"]) + 1,
                    "recorded_at": previous["finished_at"],
                    "run_id": previous["run_id"],
                    "release_sha256": previous["release_sha256"],
                    "document_sha256": previous["document_sha256"],
                    "stage": "Interrupted",
                    "outcome": "error",
                    "detail": "The previous process stopped before completion.",
                }
            )
            atomic_json(receipt.parent / previous["run_id"] / "run.json", previous)
            atomic_json(receipt, previous)

    def recover_after_checkpoint(self):
        """Finish startup recovery after the publisher releases its bounded lock."""
        deadline = time.monotonic() + 310
        while time.monotonic() < deadline:
            with self.lock:
                try:
                    descriptor = self.claim_target()
                except ValueError:
                    descriptor = None
                if descriptor is not None:
                    try:
                        self.recover_interrupted()
                    finally:
                        os.close(descriptor)
                    return
            time.sleep(0.25)

    def status(self):
        result = (
            json.loads(self.receipt.read_text())
            if self.receipt.exists()
            else {"status": "idle"}
        )
        return {
            **result,
            "code_sha256": self.release["code_sha256"],
            "release_sha256": self.archive_sha256,
            "capability": self.release["capability"],
            "parent_release_sha256": self.release["parent_release_sha256"],
        }

    def document(self):
        """Preview the fixed source. Only extraction previews its frozen checkpoint."""
        verified_release(self.root)
        source = self.root / "app/samples/invoice-ocr.pdf"
        digest = self.release["files"]["app/samples/invoice-ocr.pdf"]
        preview = profile_document(source, source.parent, digest)
        evidence = load_evidence(self.root / "app/checkpoints/evidence.json")
        plan = load_plan(
            self.root / "app/checkpoints/plan.json", evidence, require_validated=True
        )
        extraction = self.release["capability"] == "extraction"
        return {
            "release_sha256": self.archive_sha256,
            "document_sha256": digest,
            "source_name": source.name,
            "pages": [
                page.model_dump(
                    include={"page", "width", "height", "rotation", "bbox_space"}
                )
                for page in preview.pages
            ],
            "plan": plan.model_dump(mode="json") if extraction else None,
            "evidence": evidence.model_dump(mode="json") if extraction else None,
        }

    def invocation(self, release_sha256, run_id):
        """Read a bounded receipt from this release or its reviewed planning parent."""
        if release_sha256 not in {
            self.archive_sha256,
            self.release["parent_release_sha256"],
        } or not re.fullmatch("[a-f0-9]{32}", run_id):
            raise ValueError("Invocation is outside the reviewed release relationship")
        path = self.state / "releases" / release_sha256 / run_id / "run.json"
        if any(p.is_symlink() for p in (path, *path.parents) if p != self.state.parent):
            raise ValueError("Unsafe invocation path")
        if path.stat().st_size > 5 * 1024 * 1024:
            raise ValueError("Invocation receipt exceeds its bounded size")
        result = json.loads(path.read_text())
        if (
            result.get("release_sha256") != release_sha256
            or result.get("run_id") != run_id
        ):
            raise ValueError("Invocation identity differs from its path")
        return result

    def _cycle(self):
        path = self.state / "workflow.json"
        if path.is_symlink():
            raise ValueError("Unsafe workflow state")
        cycle = json.loads(path.read_text()) if path.exists() else None
        if cycle is not None:
            if (
                not isinstance(cycle, dict)
                or set(cycle)
                != {
                    "cycle_id",
                    "release_sha256",
                    "document_sha256",
                    "planning",
                    "extraction",
                    "active",
                }
                or any(
                    not isinstance(cycle.get(key), str)
                    or not re.fullmatch(pattern, cycle[key])
                    for key, pattern in (
                        ("cycle_id", "[a-f0-9]{32}"),
                        ("release_sha256", "[a-f0-9]{64}"),
                        ("document_sha256", "[a-f0-9]{64}"),
                    )
                )
            ):
                raise ValueError("Invalid cycle identity")
            for key in ("planning", "extraction", "active"):
                reference = cycle[key]
                if reference is not None and (
                    not isinstance(reference, dict)
                    or set(reference) != {"release_sha256", "run_id"}
                    or any(
                        not isinstance(reference.get(name), str)
                        or not re.fullmatch(pattern, reference[name])
                        for name, pattern in (
                            ("release_sha256", "[a-f0-9]{64}"),
                            ("run_id", "[a-f0-9]{32}"),
                        )
                    )
                ):
                    raise ValueError("Invalid cycle invocation reference")
            allowed_releases = {
                self.archive_sha256,
                self.release["parent_release_sha256"],
            }
            compatible = cycle["release_sha256"] in allowed_releases and all(
                cycle[key] is None or cycle[key]["release_sha256"] in allowed_releases
                for key in ("planning", "extraction", "active")
            )
            if (
                compatible
                and cycle.get("document_sha256")
                == self.release["files"]["app/samples/invoice-ocr.pdf"]
            ):
                return cycle
            atomic_json(self.state / "cycles" / f"{cycle['cycle_id']}.json", cycle)
        # One durable cycle pointer per target. Runs retain their history.
        cycle = {
            "cycle_id": uuid4().hex,
            "release_sha256": self.archive_sha256,
            "document_sha256": self.release["files"]["app/samples/invoice-ocr.pdf"],
            "planning": None,
            "extraction": None,
            "active": None,
        }
        atomic_json(path, cycle)
        return cycle

    def planning_checkpoint(self, cycle):
        origin = cycle["planning"]
        if not origin:
            raise ParticipantActionRequired(
                "Run the planning agent and obtain an accepted plan first."
            )
        run = self.invocation(origin["release_sha256"], origin["run_id"])
        origin_root = self.root.parent / origin["release_sha256"]
        manifest = verified_release(origin_root)
        if any(
            manifest["files"][name] != self.release["files"][name]
            for name in (
                "app/samples/invoice-ocr.pdf",
                "app/lab1_agent.py",
                "app/lab1_tools.py",
                "app/lab1_planning.py",
            )
        ):
            raise ValueError(
                "Planning origin differs from the deployed planner or source"
            )
        if run.get("status") != "complete":
            raise ParticipantActionRequired(
                "Planning has not completed acceptance. Inspect its status before extracting."
            )
        if (
            run.get("operation") != "planning"
            or run.get("cycle_id") != cycle["cycle_id"]
            or run.get("mode") != "live-strands"
            or run.get("code_sha256") != manifest["code_sha256"]
            or run.get("capability") != manifest["capability"]
        ):
            raise ValueError("Planning origin identity or execution mode is invalid")
        evidence = DocumentEvidence.model_validate(run["evidence"])
        plan = ExtractionPlanV2.model_validate(run["plan"])
        validate_plan(plan, evidence, require_validated=True)
        admitted_pdf(
            self.root / "app/samples/invoice-ocr.pdf",
            self.root / "app/samples",
            plan.document_sha256,
        )
        if any(
            run.get(key) != getattr(plan, key)
            for key in (
                "document_sha256",
                "evidence_hash",
                "plan_id",
                "operation_id",
            )
        ):
            raise ValueError("Planning receipt and checkpoint identities differ")
        return run

    def workflow(self):
        """Describe availability without invoking either agent."""
        with self.lock:
            cycle = self._cycle()
            run = self.invocation(**cycle["active"]) if cycle["active"] else None
            busy = run is not None and run["status"] == "running"
            actions = []
            message = (
                "Ready to plan. Run the planning agent to start this invoice cycle."
            )
            if not busy:
                if cycle["planning"] is None:
                    actions.append("planning")
                else:
                    try:
                        self.planning_checkpoint(cycle)
                    except ParticipantActionRequired as exc:
                        actions.append("planning")
                        message = str(exc)
                    else:
                        if self.release["capability"] == "extraction":
                            previous = (
                                self.invocation(**cycle["extraction"])
                                if cycle["extraction"]
                                else None
                            )
                            if previous is None or previous["status"] != "complete":
                                actions.append("extraction")
                                message = (
                                    "Reading plan accepted. Return to the workshop "
                                    "notebook to verify the plan, then choose Run "
                                    "extraction agent."
                                )
                            else:
                                message = "Invoice data exported. Restart invoice workflow to begin a new cycle."
                        else:
                            message = "Reading plan accepted. Publish the Lab 2 package to enable extraction."
                if cycle["active"]:
                    actions.append("restart")
            else:
                message = "An agent is running. Follow its progress before continuing."
            return {
                **cycle,
                "release_sha256": self.archive_sha256,
                "capability": self.release["capability"],
                "parent_release_sha256": self.release["parent_release_sha256"],
                "available_actions": actions,
                "message": message,
                "run": run,
            }

    def restart_workflow(self, cycle_id):
        with self.lock:
            descriptor = self.claim_target()
            try:
                cycle = self._cycle()
                if cycle_id != cycle["cycle_id"]:
                    raise ParticipantActionRequired(
                        "This browser tab references an earlier cycle. Refresh the application."
                    )
                if (
                    cycle["active"]
                    and self.invocation(**cycle["active"])["status"] == "running"
                ):
                    raise ParticipantActionRequired(
                        "An agent is running. Wait for it to finish before restarting."
                    )
                if not cycle["active"]:
                    raise ParticipantActionRequired(
                        "This invoice cycle has not started. Run the planning agent first."
                    )
                atomic_json(self.state / "cycles" / f"{cycle_id}.json", cycle)
                atomic_json(
                    self.state / "workflow.json",
                    {
                        **cycle,
                        "cycle_id": uuid4().hex,
                        "release_sha256": self.archive_sha256,
                        "planning": None,
                        "extraction": None,
                        "active": None,
                    },
                )
            finally:
                os.close(descriptor)
        return self.workflow()

    def exported_invoice(self, run_id):
        """Download only a completed, source-bound result from this release."""
        if not re.fullmatch("[a-f0-9]{32}", run_id):
            raise ValueError("Invalid invocation")
        directory = self.output / run_id
        for path in (directory, directory / "run.json", directory / "export.json"):
            if path.is_symlink():
                raise ValueError("Invalid result path")
        receipt = json.loads((directory / "run.json").read_text())
        if (
            receipt.get("status") != "complete"
            or receipt.get("capability") != "extraction"
            or receipt.get("release_sha256") != self.archive_sha256
            or receipt.get("run_id") != run_id
        ):
            raise ValueError("No accepted export for this invocation")
        exported = load_export(directory / "export.json")
        if (
            exported.model_dump(mode="json") != receipt.get("export")
            or exported.document_sha256
            != self.release["files"]["app/samples/invoice-ocr.pdf"]
        ):
            raise ValueError("Export differs from its accepted result")
        source = self.root / "app/samples/invoice-ocr.pdf"
        admitted_pdf(source, source.parent, exported.document_sha256)
        return exported.model_dump(mode="json")

    def save(self, result):
        """Preserve each run before updating the current status snapshot."""
        if not re.fullmatch("[a-f0-9]{32}", result["run_id"]):
            raise ValueError("Invalid invocation identity")
        atomic_json(self.output / result["run_id"] / "run.json", result)
        atomic_json(self.receipt, result)

    def claim_target(self):
        workspace = self.state.parent / "idp-agents-workshop"
        workspace.mkdir(exist_ok=True, mode=0o700)
        descriptor = os.open(
            workspace / "active-run.lock",
            os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
            0o600,
        )
        try:
            fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(descriptor)
            raise ValueError("A publication or invoice operation is active") from None
        return descriptor

    def start(self, operation=None, cycle_id=None):
        with self.lock:
            previous = self.status()
            if operation is None and previous["status"] == "running":
                return previous
            descriptor = self.claim_target()
            try:
                cycle, checkpoint = None, None
                if operation is not None:
                    if operation not in {"planning", "extraction"}:
                        raise ValueError("Unsupported invoice operation")
                    cycle = self._cycle()
                    if cycle_id != cycle["cycle_id"]:
                        raise ParticipantActionRequired(
                            "This browser tab references an earlier cycle. Refresh the application."
                        )
                    if (
                        cycle["active"]
                        and self.invocation(**cycle["active"])["status"] == "running"
                    ):
                        raise ParticipantActionRequired(
                            "An agent is already running. Wait for completion."
                        )
                    if operation == "extraction":
                        if self.release["capability"] != "extraction":
                            raise ParticipantActionRequired(
                                "Publish the Lab 2 package before running extraction."
                            )
                        checkpoint = self.planning_checkpoint(cycle)
                        if (
                            cycle["extraction"]
                            and self.invocation(**cycle["extraction"])["status"]
                            == "complete"
                        ):
                            raise ParticipantActionRequired(
                                "Extraction is complete. Restart the invoice workflow for another cycle."
                            )
                    elif cycle["planning"]:
                        prior = self.invocation(**cycle["planning"])
                        if prior["status"] == "complete":
                            raise ParticipantActionRequired(
                                "Planning is accepted. Continue to extraction or restart the invoice workflow."
                            )
                if previous["status"] == "running":
                    raise ParticipantActionRequired(
                        "An operation is already running. Wait for completion."
                    )
                self.recover_interrupted()
                run_id = uuid4().hex
                output = self.output / run_id
                result = {
                    "status": "running",
                    "mode": "live-strands",
                    "run_id": run_id,
                    "release_sha256": self.archive_sha256,
                    "code_sha256": self.release["code_sha256"],
                    "capability": self.release["capability"],
                    "parent_release_sha256": self.release["parent_release_sha256"],
                    "document_sha256": self.release["files"][
                        "app/samples/invoice-ocr.pdf"
                    ],
                    "started_at": utc_now().isoformat(),
                    "events": [],
                    "active_pages": [],
                }
                if cycle is not None:
                    result.update(operation=operation, cycle_id=cycle["cycle_id"])
                    if checkpoint is not None:
                        result["planning_origin"] = cycle["planning"]
                        result.update(
                            {
                                key: checkpoint[key]
                                for key in (
                                    "plan",
                                    "evidence",
                                    "plan_id",
                                    "operation_id",
                                    "evidence_hash",
                                )
                            }
                        )
                    reference = {
                        "release_sha256": self.archive_sha256,
                        "run_id": run_id,
                    }
                    cycle[operation] = reference
                    cycle["active"] = reference
                self.save(result)
                if cycle is not None:
                    atomic_json(self.state / "workflow.json", cycle)
            except Exception:
                os.close(descriptor)
                raise

            progress_lock = threading.Lock()

            def record_progress(stage, detail, *, state="running", **metadata):
                event = {
                    "sequence": len(result["events"]) + 1,
                    "recorded_at": utc_now().isoformat(),
                    "run_id": run_id,
                    "release_sha256": self.archive_sha256,
                    "document_sha256": result["document_sha256"],
                    "stage": stage,
                    "outcome": state,
                    "detail": detail[:500],
                }
                for key in (
                    "page_number",
                    "region_ids",
                    "attempt",
                    "total",
                    "reader_active",
                ):
                    if key in metadata:
                        event[key] = metadata[key]
                for key in (
                    "plan_id",
                    "operation_id",
                    "evidence_hash",
                    "plan",
                    "evidence",
                    "attempts",
                    "findings",
                    "candidates",
                    "selection",
                    "validation",
                    "line_items",
                ):
                    if key in metadata:
                        result[key] = metadata[key]
                result["events"].append(event)
                result["stage"] = stage
                if "reader_active" in metadata:
                    active = set(result["active_pages"])
                    if metadata["reader_active"]:
                        active.add(metadata["page_number"])
                    else:
                        active.discard(metadata["page_number"])
                    result["active_pages"] = sorted(active)
                self.save(result)

            def progress(*args, **kwargs):
                with progress_lock:
                    record_progress(*args, **kwargs)

            def work():
                outcome = {"status": "interrupted"}
                try:
                    progress("Starting", "Starting the live release workflow.")
                    options = {"progress": progress}
                    if operation is not None:
                        options.update(operation=operation, checkpoint=checkpoint)
                    outcome = asyncio.run(run_invoice(self.root, output, **options))
                except asyncio.CancelledError:
                    outcome = {
                        "status": "interrupted",
                        "failure_code": "CancelledError",
                    }
                except Exception as exc:
                    outcome = {"status": "blocked", "failure_code": type(exc).__name__}
                finally:
                    with self.lock:
                        try:
                            result.update(
                                outcome,
                                active_pages=[],
                                finished_at=utc_now().isoformat(),
                            )
                            progress(
                                (
                                    "Complete"
                                    if outcome["status"] == "complete"
                                    else (
                                        "Interrupted"
                                        if outcome["status"] == "interrupted"
                                        else "Stopped"
                                    )
                                ),
                                (
                                    "Workflow completed."
                                    if outcome["status"] == "complete"
                                    else outcome.get(
                                        "message", "Workflow stopped before completion."
                                    )
                                ),
                                state=(
                                    "success"
                                    if outcome["status"] == "complete"
                                    else "error"
                                ),
                            )
                        finally:
                            os.close(descriptor)

            try:
                threading.Thread(target=work, daemon=True).start()
            except Exception:
                os.close(descriptor)
                result.update(status="interrupted", finished_at=utc_now().isoformat())
                self.save(result)
                raise
            return self.status()


def handler_for(runtime):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass  # Request headers and credentials never enter application logs.

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def authorized(self, health=False):
            supplied = self.headers.get("Authorization", "").encode("utf-8")
            return secrets.compare_digest(
                supplied, ("Basic " + runtime.basic).encode()
            ) or (
                health
                and secrets.compare_digest(
                    supplied, ("Bearer " + runtime.operator).encode()
                )
            )

        def send(self, code, value, content_type="application/json", *, download=False):
            data = (
                json.dumps(value).encode()
                if content_type == "application/json"
                else value
            )
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            if code == 401:
                self.send_header(
                    "WWW-Authenticate", 'Basic realm="Invoice application"'
                )
            if download:
                self.send_header(
                    "Content-Disposition", 'attachment; filename="invoice-export.json"'
                )
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if not self.authorized(health=self.path == "/api/health"):
                return self.send(401, {"error": "Authentication required"})
            if self.path == "/api/health":
                return self.send(
                    200,
                    {
                        "status": "ready",
                        "lab": runtime.release["lab"],
                        "code_sha256": runtime.release["code_sha256"],
                        "skills": runtime.release["skills"],
                        "capability": runtime.release["capability"],
                        "parent_release_sha256": runtime.release[
                            "parent_release_sha256"
                        ],
                        "release_sha256": runtime.archive_sha256,
                    },
                )
            if self.path == "/api/run":
                return self.send(200, runtime.status())
            if self.path == "/api/workflow":
                try:
                    return self.send(200, runtime.workflow())
                except (ValueError, PermissionError, OSError):
                    return self.send(
                        409, {"error": "The workflow checkpoint could not be verified."}
                    )
            invocation = re.fullmatch(
                r"/api/releases/([a-f0-9]{64})/runs/([a-f0-9]{32})", self.path
            )
            if invocation:
                try:
                    return self.send(
                        200, runtime.invocation(invocation[1], invocation[2])
                    )
                except (ValueError, PermissionError, OSError):
                    return self.send(
                        409, {"error": "The invocation could not be verified."}
                    )
            if self.path == "/api/document":
                try:
                    return self.send(200, runtime.document())
                except (ValueError, PermissionError, OSError):
                    return self.send(
                        409, {"error": "The source preview could not be verified."}
                    )
            page = re.fullmatch(
                r"/api/invoices/sample-b/pages/([1-6])/image", self.path
            )
            if page:
                source = runtime.root / "app/samples/invoice-ocr.pdf"
                try:
                    image = render_page(
                        source,
                        source.parent,
                        runtime.release["files"]["app/samples/invoice-ocr.pdf"],
                        int(page[1]),
                    )
                    return self.send(200, image, "image/png")
                except (ValueError, PermissionError, OSError):
                    return self.send(409, {"error": "The invoice page is unavailable."})
            export = re.fullmatch(r"/api/runs/([a-f0-9]{32})/export", self.path)
            if export:
                try:
                    return self.send(
                        200, runtime.exported_invoice(export[1]), download=True
                    )
                except (ValueError, PermissionError, OSError):
                    return self.send(409, {"error": "No verified export is available."})
            routes = {
                "/": ("frontend/index.html", "text/html; charset=utf-8"),
                "/app.js": ("frontend/app.js", "text/javascript"),
                "/style.css": ("frontend/style.css", "text/css"),
                "/api/invoices/sample-b/pdf": (
                    "app/samples/invoice-ocr.pdf",
                    "application/pdf",
                ),
            }
            if self.path not in routes:
                return self.send(404, {"error": "Unknown resource"})
            name, mime = routes[self.path]
            data = (runtime.root / name).read_bytes()
            if (
                mime == "application/pdf"
                and hashlib.sha256(data).hexdigest() != runtime.release["files"][name]
            ):
                return self.send(
                    409, {"error": "The source document could not be verified."}
                )
            return self.send(200, data, mime)

        def do_POST(self):
            if not self.authorized():
                return self.send(401, {"error": "Authentication required"})
            if (
                self.path != "/api/run"
                or self.headers.get("Origin")
                != "https://" + runtime.release["cloudfront_domain"]
                or self.headers.get("Content-Type") != "application/json"
                or self.headers.get("Transfer-Encoding") is not None
            ):
                return self.send(400, {"error": "Invalid invoice request"})
            length = self.headers.get("Content-Length", "")
            if not length.isdigit() or not 2 <= int(length) <= 256:
                return self.send(400, {"error": "Invalid invoice request"})
            try:
                raw_request = self.rfile.read(int(length))
                try:
                    request = json.loads(raw_request)
                except (ValueError, UnicodeError):
                    return self.send(400, {"error": "Invalid invoice request"})
                if (
                    isinstance(request, dict)
                    and set(request) == {"action", "cycle_id"}
                    and isinstance(request["action"], str)
                    and request["action"] in {"planning", "extraction", "restart"}
                    and isinstance(request["cycle_id"], str)
                    and re.fullmatch("[a-f0-9]{32}", request["cycle_id"])
                ):
                    result = (
                        runtime.restart_workflow(request["cycle_id"])
                        if request["action"] == "restart"
                        else runtime.start(request["action"], request["cycle_id"])
                    )
                else:
                    return self.send(400, {"error": "Invalid invoice request"})
            except ParticipantActionRequired as exc:
                return self.send(409, {"action_required": True, "message": str(exc)})
            except ValueError as exc:
                if str(exc) == "A publication or invoice operation is active":
                    return self.send(
                        409,
                        {
                            "action_required": True,
                            "message": "The target is busy. Wait for the current operation before retrying.",
                        },
                    )
                return self.send(
                    409, {"error": "The operation checkpoint could not be verified."}
                )
            except (PermissionError, OSError):
                return self.send(
                    409, {"error": "The operation checkpoint could not be verified."}
                )
            return self.send(202, result)

    return Handler


def serve():
    root = Path(__file__).resolve().parents[1]
    runtime = Runtime(
        root,
        Path(os.environ["IDP_STATE_DIR"]),
        Path(os.environ["IDP_BROWSER_AUTH_FILE"]),
    )
    # The provisioned Nginx is the only network-facing listener.
    with ThreadingHTTPServer(("127.0.0.1", 8765), handler_for(runtime)) as server:
        server.serve_forever()

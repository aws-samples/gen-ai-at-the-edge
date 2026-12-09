"""Content-addressed artifacts with atomic writes and explicit state."""

from __future__ import annotations
import json, os, tempfile
from contextlib import contextmanager
from pathlib import Path
from .identity import canonical_sha256
from .contracts import DocumentEvidence, ExtractionPlanV2, ExportV1
from .planning import validate_plan


def atomic_json(path: Path, obj) -> str:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    value = obj.model_dump(mode="json") if hasattr(obj, "model_dump") else obj
    body = json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False).encode()
    with tempfile.NamedTemporaryFile(
        mode="wb", dir=path.parent, prefix=".staging-", delete=False
    ) as fp:
        fp.write(body)
        fp.flush()
        os.fsync(fp.fileno())
        temp_name = fp.name
    try:
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return canonical_sha256(value)


def load_evidence(path: Path) -> DocumentEvidence:
    return DocumentEvidence.model_validate_json(Path(path).read_text())


def load_plan(
    path: Path, evidence: DocumentEvidence, *, require_validated=False
) -> ExtractionPlanV2:
    plan = ExtractionPlanV2.model_validate_json(Path(path).read_text())
    validate_plan(plan, evidence, require_validated=require_validated)
    return plan


def load_export(path: Path) -> ExportV1:
    return ExportV1.model_validate_json(Path(path).read_text())


def record_incident(
    directory: Path,
    *,
    stage: str,
    evidence: DocumentEvidence,
    plan: ExtractionPlanV2 | None = None,
    failure_code: str,
    findings=(),
) -> Path:
    """Preserve a source-bound failure for Lab 4 without recording provider secrets."""
    from uuid import uuid4
    from .contracts import utc_now
    from .planning import evidence_fingerprint

    if stage not in {"planning", "acceptance", "extraction", "plan_review"}:
        raise ValueError("Unsupported incident stage")
    if not failure_code or len(failure_code) > 80 or not failure_code.isidentifier():
        raise ValueError("A short failure code is required")
    incident_id = uuid4().hex
    path = Path(directory) / f"{incident_id}.json"
    atomic_json(
        path,
        {
            "schema_version": "idp-incident-v1",
            "incident_id": incident_id,
            "stage": stage,
            "failure_code": failure_code,
            "recorded_at": utc_now().isoformat(),
            "document_sha256": evidence.document_sha256,
            "evidence_hash": evidence_fingerprint(evidence),
            "evidence": evidence.model_dump(mode="json"),
            "plan": plan.model_dump(mode="json") if plan is not None else None,
            "findings": [f.model_dump(mode="json") for f in findings],
        },
    )
    return path


@contextmanager
def capture_incident(directory, *, stage, evidence, plan=None, checkpoint=None):
    """Keep persistence outside the participant's visible agent and validation steps."""
    try:
        yield
    except Exception as exc:
        path = record_incident(
            directory,
            stage=stage,
            evidence=evidence,
            plan=plan,
            failure_code=type(exc).__name__,
        )
        if checkpoint is not None:
            atomic_json(
                checkpoint,
                {
                    "mode": "live-strands",
                    "status": "blocked",
                    "document_sha256": evidence.document_sha256,
                    "incident": path.name,
                },
            )
        print("Processing stopped. Incident saved:", path)
        raise

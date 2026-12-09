"""Supporting PDF bookkeeping and reporting for the participant-authored Lab 1 code."""

import importlib.util
import sys
from pathlib import Path

from .contracts import Finding
from .identity import admitted_pdf
from .pdf_worker import profile_document, probe_ocr, add_ocr_evidence


class DocumentWorkspace:
    """One admitted PDF and at most two unique page OCR probes."""

    def __init__(
        self,
        path: Path,
        allowed_dir: Path,
        sha256: str,
        probe_budget=2,
        *,
        progress=None,
    ):
        self.path = Path(path)
        self.allowed_dir = Path(allowed_dir)
        self.sha256 = sha256
        self.probe_budget = probe_budget
        self.probes_used = 0
        self.progress = progress or (lambda *args, **kwargs: None)
        self.evidence = profile_document(self.path, self.allowed_dir, self.sha256)

    def check_document(self, document_sha256: str):
        if document_sha256 != self.sha256:
            raise PermissionError("Document SHA-256 not authorized")
        # Revalidate at tool-use time to reject replacement of the source PDF.
        admitted_pdf(self.path, self.allowed_dir, self.sha256)

    def inspect(self, document_sha256: str) -> dict:
        self.check_document(document_sha256)
        return self.evidence.model_dump(mode="json")

    def probe_page(self, document_sha256: str, page_number: int) -> dict:
        self.check_document(document_sha256)
        if not (1 <= page_number <= len(self.evidence.pages)):
            raise ValueError("Page outside the admitted PDF")
        page = self.evidence.pages[page_number - 1]
        if "ocr" in page.probed_methods:
            return page.model_dump(mode="json")  # cached, no additional probe
        if self.probes_used >= self.probe_budget:
            raise RuntimeError("OCR probe budget exhausted")
        self.progress(
            "Reader",
            f"Running OCR on page {page_number}.",
            page_number=page_number,
            reader_active=True,
        )
        try:
            observed = probe_ocr(self.path, self.allowed_dir, self.sha256, page_number)
        except Exception:
            self.progress(
                "Reader",
                f"OCR stopped on page {page_number}.",
                state="error",
                page_number=page_number,
                reader_active=False,
            )
            raise
        self.evidence = add_ocr_evidence(self.evidence, page_number, observed)
        self.probes_used += 1
        self.progress(
            "Reader",
            f"OCR completed on page {page_number}.",
            state="success",
            page_number=page_number,
            reader_active=False,
            region_ids=[r.region_id for r in observed],
        )
        return self.evidence.pages[page_number - 1].model_dump(mode="json")


def page_observations(workspace, pages, context):
    """Keep complete region text, with one unchanged page payload per invocation."""
    sent = context.invocation_state.setdefault("pdf_pages_sent", {})
    changed, unchanged = [], []
    for page in pages:
        signature = page.model_dump_json()
        if sent.get(page.page) == signature:
            unchanged.append(page.page)
            continue
        sent[page.page] = signature
        changed.append(
            {
                "page": page.page,
                "native_text_present": page.native_text_present,
                "image_count": page.image_count,
                "probed_methods": page.probed_methods,
                "regions": [
                    {"region_id": r.region_id, "method": r.method, "text": r.text}
                    for r in page.regions
                ],
            }
        )
    return {
        "document_sha256": workspace.sha256,
        "pages": changed,
        "unchanged_pages": unchanged,
    }


def load_participant_module(root, name):
    """Load a workshop module by location, independently of the notebook directory."""
    if name not in {"lab1_tools", "lab1_agent", "lab1_planning", "lab2_extraction"}:
        raise ValueError("Unknown participant module")
    path = Path(root) / "localzone/app" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def report_tool_request(notify, name, blocked):
    notify(
        "Tool",
        f"{name}: blocked until PDF skill activation" if blocked else f"Started {name}",
        state="warning" if blocked else "running",
    )


def report_tool_outcome(notify, event, workspace):
    name = event.tool_use.get("name")
    successful = (
        event.exception is None
        and isinstance(event.result, dict)
        and event.result.get("status") == "success"
    )
    detail = f"{name}: {'completed' if successful else 'failed'}"
    if successful and name in {"inspect_invoice", "probe_invoice_page"}:
        regions = sum(len(p.regions) for p in workspace.evidence.pages)
        detail += f"; {len(workspace.evidence.pages)} pages, {regions} source regions"
    page_number = event.tool_use.get("input", {}).get("page_number")
    pages = [
        page
        for page in workspace.evidence.pages
        if page_number is None or page.page == page_number
    ]
    notify(
        "Tool",
        detail,
        state="success" if successful else "warning",
        page_number=page_number,
        region_ids=(
            [r.region_id for page in pages for r in page.regions] if successful else []
        ),
    )


def corroborate_semantic_issues(issues, findings):
    """Map issued evaluator concerns to independently assessed evidence findings."""
    blocking_ids = {
        region_id
        for finding in findings
        if finding.severity in ("warning", "blocker")
        for region_id in finding.evidence_ids
    }
    return [
        Finding(
            code=(
                "SEMANTIC_CONCERN"
                if issue.region_id in blocking_ids
                else "SEMANTIC_ADVISORY"
            ),
            severity="warning" if issue.region_id in blocking_ids else "info",
            message=issue.explanation,
            evidence_ids=[issue.region_id],
        )
        for issue in issues
    ]


def record_contract_failure(attempts, iteration, feedback, notify, max_refinements):
    notify("Validation", feedback, state="warning")
    attempts.append(
        {
            "iteration": iteration,
            "accepted": False,
            "reason": "contract_failed",
            "feedback": feedback,
        }
    )
    if iteration < max_refinements:
        notify("Refinement", "Sending validation feedback to the planner.")


def record_evaluation(attempts, iteration, findings, blocking, notify):
    """Record the controller's observed decision and format its refinement feedback."""
    advisory = sum(f.severity == "info" for f in findings)
    notify(
        "Evaluation",
        f"{len(blocking)} blocking findings; {advisory} advisory observations.",
        state="warning" if blocking else "success",
        findings=[f.model_dump() for f in findings],
    )
    attempts.append(
        {
            "iteration": iteration,
            "accepted": not bool(blocking),
            "finding_codes": [f.code for f in findings],
        }
    )
    return "; ".join(
        f"{f.code} [{', '.join(f.evidence_ids)}]: {f.message}" for f in blocking
    )[:800]


def report_candidate_ready(notify, workspace, candidate, attempts, max_refinements):
    notify(
        "Ready",
        "Candidate ready for deterministic acceptance.",
        state="success",
        attempts=attempts,
        summary={
            "Result": "Candidate, ready for acceptance",
            "Attempts used": f"{len(attempts)} of {max_refinements + 1}",
            "Pages / source regions": f"{len(workspace.evidence.pages)} / "
            f"{sum(len(p.regions) for p in workspace.evidence.pages)}",
            "Region decisions": len(candidate.decisions),
            "Blocking / advisory findings": f"0 / {sum(f.severity == 'info' for f in candidate.findings)}",
            "OCR probes used": f"{workspace.probes_used} of {workspace.probe_budget}",
        },
    )

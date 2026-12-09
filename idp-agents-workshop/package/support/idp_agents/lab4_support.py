"""Local scan recovery. Notebook confirmation is not independent operator authentication."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from html import escape
import io
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4
from urllib.parse import quote

from PIL import Image, ImageOps
import pypdfium2
import pytesseract
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen.canvas import Canvas

from .artifacts import atomic_json
from .contracts import DocumentEvidence, utc_now
from .extraction import (
    PATTERNS,
    TABLE_ROW,
    issue_candidates,
    line_item_rows,
    resolve_and_validate,
    select_fields,
)
from .identity import admitted_pdf, canonical_sha256, sha256_file
from .pdf_worker import _pdfium
from .pdf_worker import add_ocr_evidence, probe_ocr, profile_document
from .progress import ParticipantActionRequired, cell_feedback_report

TOTAL_BOX = (352, 397, 554, 501)
OPERATIONS = {"page": 2, "rotation_degrees": 180, "contrast": "autocontrast_total"}


def start_case(root):
    """Admit only the supplied fixture and create an isolated notebook attempt."""
    root = Path(root).resolve(strict=True)
    entry = [
        line.split("  ", 1)[0]
        for line in (root / "SHA256SUMS").read_text().splitlines()
        if line.endswith("  labs/invoices/invoice-hitl.pdf")
    ]
    if len(entry) != 1 or not re.fullmatch("[a-f0-9]{64}", entry[0]):
        raise ValueError("The HITL invoice requires one valid participant checksum.")
    source = admitted_pdf(
        root / "labs/invoices/invoice-hitl.pdf", root / "labs/invoices", entry[0]
    )
    directory = root / "outputs/lab4" / uuid4().hex
    directory.mkdir(parents=True, mode=0o700)
    case = {
        "source": str(source),
        "source_sha256": entry[0],
        "directory": str(directory),
    }
    atomic_json(directory / "case.json", case)
    with sqlite3.connect(directory / "review.sqlite") as cx:
        cx.execute(
            "CREATE TABLE reviews (id TEXT PRIMARY KEY, body TEXT NOT NULL, "
            "status TEXT NOT NULL, decision TEXT, rationale TEXT, receipt TEXT UNIQUE)"
        )
    (directory / "review.sqlite").chmod(0o600)
    return case


def source_path(case):
    """Reject a changed source before every observation, decision and execution."""
    saved = json.loads((Path(case["directory"]) / "case.json").read_text())
    if saved != case:
        raise PermissionError("The admitted case identity has changed.")
    source = Path(case["source"])
    return admitted_pdf(source, source.parent, case["source_sha256"])


def _images(path):
    with _pdfium(path) as pdf:
        if len(pdf) != 2:
            raise ValueError("This reviewed scan procedure supports exactly two pages.")
        images, sizes = [], []
        for page in pdf:
            scans = list(page.get_objects(filter=(pypdfium2.raw.FPDF_PAGEOBJ_IMAGE,)))
            text = page.get_textpage().get_text_bounded().strip()
            if page.get_rotation() or text or len(scans) != 1:
                raise ValueError("Expected image-only pages without PDF rotation.")
            width, height = scans[0].get_px_size()
            if width * height > 10_000_000:
                raise ValueError("Source scan exceeds the image limit.")
            # The stored pixels, not a rendering, so that page 1 compares exactly.
            images.append(scans[0].get_bitmap(render=False).to_pil().convert("L"))
            sizes.append(page.get_size())
    return images, sizes


def _box(image, size):
    # One reviewed total block. Other layouts require a new scoped procedure.
    box = tuple(
        round(value * image.size[index % 2] / size[index % 2])
        for index, value in enumerate(TOTAL_BOX)
    )
    if not (
        0 <= box[0] < box[2] <= image.width and 0 <= box[1] < box[3] <= image.height
    ):
        raise ValueError("The reviewed total region is outside this page.")
    return box


def read_document(path, allowed_dir, digest):
    """Issue real OCR observations with page, region and document identities."""
    evidence = profile_document(path, allowed_dir, digest)
    for page in evidence.pages:
        regions = probe_ocr(path, allowed_dir, digest, page.page)
        evidence = add_ocr_evidence(evidence, page.page, regions)
    return evidence.model_dump(mode="json")


def observe_case(case):
    """Measure orientation and the reading gap without prescribing a correction."""
    source = source_path(case)
    evidence = read_document(source, source.parent, case["source_sha256"])
    images, sizes = _images(source)
    orientation = pytesseract.image_to_osd(
        images[1], output_type=pytesseract.Output.DICT, timeout=12
    )
    rotation = orientation["rotate"]
    view = images[1].rotate(rotation)
    extrema = view.crop(_box(view, sizes[1])).getextrema()
    with _pdfium(source) as pdf:
        width, height = pdf[1].get_size()
        if (int(width * 1.5) + 1) * (int(height * 1.5) + 1) > 10_000_000:
            raise ValueError("Diagnostic preview exceeds the image limit.")
        preview = pdf[1].render(scale=1.5).to_pil().convert("RGB").rotate(rotation)
    upright_text = pytesseract.image_to_string(
        preview, lang="eng", config="--psm 6", timeout=12
    )
    observation = {
        "attempt_id": Path(case["directory"]).name,
        "source_sha256": case["source_sha256"],
        "evidence": evidence,
        "orientation": {
            "page": 2,
            "suggested_rotation_degrees": rotation,
            "confidence": orientation["orientation_conf"],
            "confidence_kind": "Tesseract OSD score, not a percentage or probability",
            "measurement_role": (
                "The rotation suggestion concerns text orientation. "
                "The score has no calibrated high or low threshold in this lab. "
                "It is not a defect that causes OCR failure."
            ),
        },
        "total_region": {
            "upright_bbox_points": list(TOTAL_BOX),
            "grayscale_min": extrema[0],
            "grayscale_max": extrema[1],
            "grayscale_span": extrema[1] - extrema[0],
            "grayscale_scale": "0 is black and 255 is white",
            "measurement_role": (
                "Coordinates locate the upright total region. "
                "Grayscale measures brightness and contrast, not orientation. "
                "A narrow range near white supports faint printing. "
                "It does not establish OCR readability."
            ),
        },
        "orientation_only_probe": {
            "page": 2,
            "pixel_rotation_degrees": rotation,
            "method": "Tesseract psm 6 on a 108-dpi preview",
            "source_sha256": case["source_sha256"],
            "source_unchanged": True,
            "contrast_changed": False,
            "ocr_text": upright_text[:2400],
            "supported_item_rows_count": sum(
                bool(TABLE_ROW.fullmatch(line.strip()))
                for line in upright_text.splitlines()
            ),
            "supported_printed_total_observed": bool(
                PATTERNS["total"].search(upright_text)
            ),
        },
        "permitted_operations": OPERATIONS,
    }
    source_path(case)
    atomic_json(Path(case["directory"]) / "observation.json", observation)
    return observation


def observed_candidates(evidence):
    """Reuse the workshop field patterns without supplying expected invoice values."""
    return issue_candidates(DocumentEvidence.model_validate(evidence).pages)


def reading_summary(evidence):
    candidates = observed_candidates(evidence)
    return {
        "invoice_numbers": sorted(
            {c.value for c in candidates if c.role == "invoice_number"}
        ),
        "observed_item_rows": line_item_rows(candidates),
        "printed_totals": sorted({c.value for c in candidates if c.role == "total"}),
    }


def register_proposal(case, diagnosis):
    """Bind the live proposal to persisted observations and a ten-minute expiry."""
    source_path(case)
    observation = json.loads((Path(case["directory"]) / "observation.json").read_text())
    if (
        diagnosis["route"] != "human_review"
        or diagnosis["evidence_hash"] != canonical_sha256(observation)
        or observation["orientation"]["suggested_rotation_degrees"] != 180
        or observation["attempt_id"] != Path(case["directory"]).name
        or observation["source_sha256"] != case["source_sha256"]
        or observation["evidence"]["document_sha256"] != case["source_sha256"]
        or not isinstance(diagnosis.get("reason"), str)
        or not 1 <= len(diagnosis["reason"].strip()) <= 600
    ):
        raise ValueError(
            "The diagnosis does not support the permitted scan correction."
        )
    if any(
        type(diagnosis.get(key)) is not type(value) or diagnosis.get(key) != value
        for key, value in OPERATIONS.items()
    ):
        raise ParticipantActionRequired(
            "The agent's proposed correction is outside this exercise's supported "
            "procedure. Stop here and run the diagnosis cell again to obtain a new proposal. "
            "Do not replace the agent's proposal with a prescribed answer."
        )
    root_cause = diagnosis.get("root_cause")
    if root_cause is not None and (
        not isinstance(root_cause, str) or not 1 <= len(root_cause.strip()) <= 600
    ):
        raise ValueError("The root-cause hypothesis must contain 1 to 600 characters.")
    proposal = {
        "proposal_id": uuid4().hex,
        "source_sha256": case["source_sha256"],
        "evidence_hash": canonical_sha256(observation),
        **OPERATIONS,
        "total_bbox_points": list(TOTAL_BOX),
        "expires_at": (utc_now() + timedelta(minutes=10)).isoformat(),
        "reason": diagnosis["reason"],
        "approval_scope": "local_notebook_confirmation",
    }
    if root_cause is not None:
        proposal["root_cause"] = root_cause
    with sqlite3.connect(Path(case["directory"]) / "review.sqlite") as cx:
        cx.execute(
            "INSERT INTO reviews(id,body,status) VALUES (?,?,'proposed')",
            (proposal["proposal_id"], json.dumps(proposal, sort_keys=True)),
        )
    return proposal


def proposal_status(case, proposal):
    """Check exact proposal identity and freshness, not a participant supplied flag."""
    source_path(case)
    with sqlite3.connect(Path(case["directory"]) / "review.sqlite") as cx:
        row = cx.execute(
            "SELECT body,status,decision,rationale,receipt FROM reviews WHERE id=?",
            (proposal["proposal_id"],),
        ).fetchone()
    if row is None or json.loads(row[0]) != proposal:
        raise PermissionError("Proposal is unknown or has changed.")
    if (
        row[1] in {"proposed", "approved"}
        and utc_now().isoformat() >= proposal["expires_at"]
    ):
        raise ParticipantActionRequired(
            "Proposal expired. Create and review a fresh proposal."
        )
    observation = json.loads((Path(case["directory"]) / "observation.json").read_text())
    if canonical_sha256(observation) != proposal["evidence_hash"]:
        raise PermissionError(
            "Source observations changed. Investigate before continuing."
        )
    return {
        "status": row[1],
        "decision": row[2],
        "rationale": row[3],
        "receipt_id": row[4],
        "proposal_id": proposal["proposal_id"],
        "reviewer_authenticated": False,
        "approval_scope": "local_notebook_confirmation",
    }


def record_decision(case, proposal, decision, rationale):
    """Record an explicit local participant decision. The agent has no such tool."""
    proposal_status(case, proposal)
    if decision not in {"approve", "deny"} or not isinstance(rationale, str):
        raise ValueError("Choose Approve or Deny and provide your reason.")
    rationale = rationale.strip()
    if not rationale or len(rationale) > 240 or not rationale.isprintable():
        raise ValueError("Provide a printable rationale of 1 to 240 characters.")
    with sqlite3.connect(Path(case["directory"]) / "review.sqlite") as cx:
        changed = cx.execute(
            "UPDATE reviews SET status=?,decision=?,rationale=?,receipt=? "
            "WHERE id=? AND status='proposed'",
            (
                "approved" if decision == "approve" else "denied",
                decision,
                rationale,
                uuid4().hex,
                proposal["proposal_id"],
            ),
        ).rowcount
        if changed != 1:
            raise PermissionError("This proposal already has a decision.")
    return proposal_status(case, proposal)


def execute_reprocessing(case, proposal):
    """Consume confirmation before creating one corrected copy. Never edit the source."""
    status = proposal_status(case, proposal)
    if status["status"] != "approved":
        raise ParticipantActionRequired(
            "Review the source and approve this proposal before running reprocessing."
        )
    directory = Path(case["directory"])
    with sqlite3.connect(directory / "review.sqlite") as cx:
        if (
            cx.execute(
                "UPDATE reviews SET status='consumed' WHERE id=? AND status='approved'",
                (proposal["proposal_id"],),
            ).rowcount
            != 1
        ):
            raise PermissionError("Confirmation was already consumed.")
    output = directory / f"corrected-{proposal['proposal_id']}.pdf"
    try:
        images, sizes = _images(source_path(case))
        images[1] = images[1].transpose(Image.Transpose.ROTATE_180)
        box = _box(images[1], sizes[1])
        images[1].paste(ImageOps.autocontrast(images[1].crop(box)), box)
        buffer = io.BytesIO()
        # reportlab stores the grayscale pages losslessly with Flate compression.
        pdf = Canvas(buffer, pageCompression=1, invariant=1)
        for image, size in zip(images, sizes, strict=True):
            pdf.setPageSize(size)
            pdf.drawImage(ImageReader(image), 0, 0, *size)
            pdf.showPage()
        pdf.save()
        with output.open("xb") as stream:
            stream.write(buffer.getvalue())
        source_path(case)
        return {"path": str(output), "sha256": sha256_file(output)}
    except Exception:
        with sqlite3.connect(directory / "review.sqlite") as cx:
            cx.execute(
                "UPDATE reviews SET status='failed' WHERE id=?",
                (proposal["proposal_id"],),
            )
        raise


def verify_recovery(case, proposal, corrected):
    """Independently reread source and copy, check scope, then validate observed money."""
    status = proposal_status(case, proposal)
    if status["status"] != "consumed":
        raise PermissionError(
            "Verification requires consumed participant confirmation."
        )
    path = Path(corrected["path"])
    expected = Path(case["directory"]) / f"corrected-{proposal['proposal_id']}.pdf"
    if path != expected or path.is_symlink():
        raise PermissionError("The corrected file is outside this proposal's scope.")
    admitted_pdf(path, expected.parent, corrected["sha256"])
    original, sizes = _images(source_path(case))
    output, output_sizes = _images(path)
    if sizes != output_sizes or original[0].tobytes() != output[0].tobytes():
        raise PermissionError("Page 1 or the page dimensions changed.")
    upright = original[1].transpose(Image.Transpose.ROTATE_180)
    box = _box(upright, sizes[1])
    upright.paste(ImageOps.autocontrast(upright.crop(box)), box)
    if upright.tobytes() != output[1].tobytes():
        raise PermissionError("Page 2 differs from the confirmed transformations.")
    evidence = read_document(path, path.parent, corrected["sha256"])
    catalog = observed_candidates(evidence)
    resolved, checks = resolve_and_validate(select_fields(catalog), catalog)
    if len(line_item_rows(catalog)) != 2:
        raise ValueError("Both printed item rows must be observed.")
    source_path(case)
    admitted_pdf(path, path.parent, corrected["sha256"])
    record = {
        "schema_version": "idp-local-scan-recovery-v1",
        "proposal": proposal,
        "participant_decision": status,
        "source_sha256": case["source_sha256"],
        "corrected_sha256": corrected["sha256"],
        "source_preserved": True,
        "evidence": evidence,
        **resolved,
        "line_items": line_item_rows(catalog),
        "checks": checks,
        "recorded_at": utc_now().isoformat(),
    }
    atomic_json(Path(case["directory"]) / "recovery-evidence.json", record)
    with sqlite3.connect(Path(case["directory"]) / "review.sqlite") as cx:
        cx.execute(
            "UPDATE reviews SET status='verified' WHERE id=?",
            (proposal["proposal_id"],),
        )
    return record


def show_connection(feedback, check):
    """Report observed service metrics, preserving missing measurements."""
    feedback.observe("Workshop model", check["model_id"])
    feedback.observe("Model response", check["response"])
    feedback.observe("Verification duration", f"{check['elapsed_seconds']:.3f} seconds")
    feedback.observe("HTTP requests", check["http_requests"])
    feedback.observe("Model calls", check["model_calls"])
    usage = check.get("token_usage")
    if usage is None:
        feedback.observe("Token usage", "Not reported by the inference service")
    else:
        feedback.observe_table(
            "Reported token usage",
            ("Input tokens", "Output tokens", "Total tokens"),
            [
                [
                    usage.get("prompt_tokens", "Not reported"),
                    usage.get("completion_tokens", "Not reported"),
                    usage.get("total_tokens", "Not reported"),
                ]
            ],
        )


def show_case(feedback, case):
    feedback.observe("Input document", Path(case["source"]).name)
    feedback.observe("File identity", "Matched the supplied participant checksum")
    feedback.observe("Attempt workspace", "A separate folder under outputs/lab4")
    feedback.observe("Invoice contents", "Not yet evaluated")
    feedback.observe(
        "Technical details",
        {
            "Source SHA-256": case["source_sha256"],
            "Attempt identifier": Path(case["directory"]).name,
            "Attempt directory": case["directory"],
        },
    )


def _pages_by_region(evidence):
    return {r["region_id"]: p["page"] for p in evidence["pages"] for r in p["regions"]}


def show_reading(feedback, evidence, summary):
    """Display reader observations without claiming field acceptance."""
    items = summary["observed_item_rows"]
    feedback.observe("Item rows observed", f"{len(items)} of 2 in the supplied invoice")
    feedback.observe(
        "Printed total observations", ", ".join(summary["printed_totals"]) or "Not read"
    )
    feedback.observe(
        "Invoice number observations",
        ", ".join(summary["invoice_numbers"]) or "Not read",
    )
    pages = _pages_by_region(evidence)
    if items:
        feedback.observe_table(
            "Item rows read from the scan",
            ("Page", "Description", "Quantity", "Unit price", "Printed amount"),
            [
                [
                    pages[row["region_id"]],
                    row["description"],
                    row["quantity"],
                    row["unit_price"],
                    row["amount"],
                ]
                for row in items
            ],
        )


def show_orientation(feedback, observation):
    orientation, region = observation["orientation"], observation["total_region"]
    feedback.observe("Page measured", orientation["page"])
    feedback.observe(
        "Suggested pixel rotation",
        f"{orientation['suggested_rotation_degrees']} degrees",
    )
    feedback.observe(
        "Orientation diagnostic score",
        f"{orientation['confidence']:.2f} (no calibrated high or low threshold)",
    )
    feedback.observe(
        "Total block grayscale range",
        f"{region['grayscale_min']} to {region['grayscale_max']} on a 0 to 255 scale",
    )
    feedback.observe(
        "Measurement interpretation",
        "0 is black and 255 is white. A range near white can indicate faint printing.",
    )
    feedback.observe(
        "Technical details",
        {"Upright total region in PDF points": region["upright_bbox_points"]},
    )
    if "orientation_only_probe" in observation:
        probe = observation["orientation_only_probe"]
        total_read = probe.get("supported_printed_total_observed")
        feedback.observe(
            "Orientation-only diagnostic probe",
            "OCR read a rotated preview in memory with the original contrast",
        )
        feedback.observe(
            "Technical details",
            {"Orientation-only preview OCR": probe},
        )
        feedback.observe_table(
            "Orientation-only diagnostic reading on page 2",
            ("Evidence in this preview", "Reader result"),
            [
                ("Supported item rows", probe.get("supported_item_rows_count")),
                (
                    "Supported printed invoice total",
                    (
                        "Read"
                        if total_read is True
                        else "Not read" if total_read is False else None
                    ),
                ),
                ("Contrast", "Original scan contrast"),
            ],
        )


def show_gaps(feedback, summary):
    feedback.observe_table(
        "Evidence needed before acceptance",
        ("Required evidence", "Observed reading"),
        [
            (
                "Both printed item rows",
                f"{len(summary['observed_item_rows'])} of 2 read",
            ),
            (
                "Printed invoice total",
                ", ".join(summary["printed_totals"]) or "Not read",
            ),
        ],
    )
    feedback.observe(
        "Processing decision",
        "Diagnose the reading problem before accepting any invoice values",
    )


def show_regions(feedback, page):
    regions = page["regions"]
    feedback.observe("OCR observations on this page", len(regions))
    feedback.observe(
        "Text shown",
        f"First {min(5, len(regions))} of {len(regions)} observations. Full text is in technical details.",
    )
    feedback.observe_table(
        "Page-linked OCR sample",
        ("Page", "Source region", "Reader observation"),
        [[page["page"], r["region_id"], r["text"]] for r in regions[:5]],
    )
    feedback.observe(
        "Technical details", {"Page": page["page"], "OCR regions": regions}
    )


def show_diagnosis(feedback, diagnosis, inspection_calls):
    route = (
        "Human review proposed"
        if diagnosis.route == "human_review"
        else "Escalation requested"
    )
    feedback.observe("Agent recommendation", route)
    feedback.observe("Read-only inspection calls", len(inspection_calls))
    feedback.observe("Agent's root-cause hypothesis", diagnosis.root_cause)
    feedback.observe("Evidence and expected verification", diagnosis.reason)
    if diagnosis.route == "human_review":
        feedback.observe_table(
            "Agent-proposed correction",
            ("Parameter", "Proposed value"),
            [
                (
                    "Page",
                    diagnosis.page if diagnosis.page is not None else "Not proposed",
                ),
                (
                    "Pixel rotation",
                    (
                        f"{diagnosis.rotation_degrees} degrees"
                        if diagnosis.rotation_degrees is not None
                        else "Not proposed"
                    ),
                ),
                (
                    "Contrast correction",
                    {
                        "none": "No contrast correction",
                        "autocontrast_total": "Autocontrast in the measured total block",
                    }.get(diagnosis.contrast, "Not proposed"),
                ),
            ],
        )
        feedback.observe(
            "Execution eligibility", "Not yet checked against the supported procedure"
        )
    feedback.observe(
        "Authorization", "No participant decision has been recorded by this agent"
    )
    feedback.observe(
        "Technical details",
        {"Observation SHA-256 in the proposal": diagnosis.evidence_hash},
    )


def show_proposal(feedback, proposal):
    expires = datetime.fromisoformat(proposal["expires_at"]).astimezone(timezone.utc)
    feedback.observe_table(
        "Correction awaiting your review",
        ("Boundary", "Registered proposal"),
        [
            ("Page", proposal["page"]),
            ("Pixel rotation", f"{proposal['rotation_degrees']} degrees"),
            ("Contrast correction", "Autocontrast only in the upright total block"),
            ("Execution allowance", "One corrected copy, after an explicit approval"),
            ("Review expiry", expires.strftime("%d %b %Y, %H:%M:%S UTC")),
            ("Confirmation scope", "Local notebook confirmation"),
        ],
    )
    feedback.observe("Reason to review", proposal["reason"])
    if "root_cause" in proposal:
        feedback.observe("Agent's root-cause hypothesis", proposal["root_cause"])
    feedback.observe("Technical details", proposal)


def show_decision(feedback, decision, *, cell_id=None):
    """Present recorded state without turning a selection into permission."""
    statuses = {
        "proposed": ("No decision recorded", "Blocked until you approve"),
        "approved": ("Approval recorded", "One execution permitted"),
        "denied": ("Denial recorded", "Correction blocked"),
        "consumed": ("Confirmation consumed", "Another execution is blocked"),
        "verified": ("Recovery verified", "Another execution is blocked"),
        "failed": (
            "Execution failed",
            "A fresh review is required before another execution",
        ),
    }
    result, permission = statuses[decision["status"]]
    feedback.observe("Recorded review", result, cell_id=cell_id, reset=True)
    feedback.observe("Execution permission", permission, cell_id=cell_id)
    feedback.observe(
        "Participant rationale",
        decision["rationale"] or "No rationale recorded",
        cell_id=cell_id,
    )
    feedback.observe(
        "Confirmation scope", "Local notebook confirmation", cell_id=cell_id
    )
    feedback.observe(
        "Independent operator authentication",
        (
            "Not performed"
            if decision["reviewer_authenticated"] is False
            else "Reported as authenticated"
        ),
        cell_id=cell_id,
    )
    feedback.observe("Technical details", decision, cell_id=cell_id)
    if decision["status"] == "approved":
        return "Run the decision gate, then create the approved corrected copy."
    if decision["status"] == "denied":
        return "Stop this correction attempt. To reconsider, repeat observation and diagnosis and review a fresh proposal."
    if decision["status"] == "proposed":
        return "Inspect the proposed correction, choose Approve or Deny and record your rationale."
    if decision["status"] == "verified":
        return "Retain the recovery evidence and corrected copy. This confirmation cannot be reused."
    if decision["status"] == "consumed":
        return "Another execution is blocked. Verify an existing corrected copy or obtain a fresh review before retrying."
    return "Stop this failed attempt. Repeat observation and diagnosis and review a fresh proposal before retrying."


def show_review_error(feedback, error, *, cell_id="lab4-connect-review", status=None):
    next_step = (
        "Choose Approve or Deny and provide a printable reason of 1 to 240 characters, then submit again."
        if isinstance(error, ValueError)
        else "Stop this review. Investigate changed evidence or repeat observation and diagnosis for a fresh proposal."
    )
    feedback.update("action", str(error), next_step, cell_id=cell_id)
    if status is not None:
        status.value = cell_feedback_report(
            "Decision not recorded", "action", str(error), next_step, guided=True
        ).data


def show_review_result(feedback, decision, status, navigation=None):
    """Confirm the saved receipt beside the button before optional navigation."""
    next_step = show_decision(feedback, decision, cell_id="lab4-connect-review")
    approved = decision["status"] == "approved"
    state = "success" if approved else "action"
    result = (
        "Approval recorded." if approved else "Denial recorded. Correction blocked."
    )
    feedback.update(state, result, next_step, cell_id="lab4-connect-review")
    status.value = cell_feedback_report(
        "Recorded decision", state, result, next_step, guided=True
    ).data
    if approved and navigation is not None:
        _advance_review(navigation, feedback)


def _advance_review(navigation, feedback):
    """Select the next gate in the originating notebook without executing it."""
    from IPython.display import Javascript

    fallback = "Select and run step 23 to check the saved approval before correction."
    try:
        gate = feedback.by_id["lab4-decision-gate"]
        position = feedback.positions[gate["id"]]
        source = feedback._source(gate["source"])
        # Use the existing trusted JavaScript renderer. If the notebook
        # layout changed, source verification keeps selection manual.
        script = """
        const position = POSITION, source = SOURCE, fallback = FALLBACK;
        const deadline = Date.now() + 2000;
        const normalize = text => text.replace(/\\s+/g, '');
        const stop = () => { element.textContent = fallback; };
        function selectGate() {
            const notebook = element.closest('.jp-Notebook');
            const cell = notebook?.querySelector(
                `[data-windowed-list-index="${position}"]`);
            if (cell) {
                cell.scrollIntoView({block: 'center'});
                const input = cell.querySelector('.jp-InputArea');
                const code = cell.querySelector('.cm-content');
                if (input && code) {
                    if (normalize(code.textContent) !== normalize(source)) return stop();
                    input.dispatchEvent(new MouseEvent('mousedown',
                        {bubbles: true, button: 0, buttons: 1}));
                    input.dispatchEvent(new MouseEvent('mouseup',
                        {bubbles: true, button: 0}));
                    requestAnimationFrame(() => requestAnimationFrame(() => {
                        if (!cell.classList.contains('jp-mod-active')) stop();
                    }));
                    return;
                }
            }
            if (Date.now() < deadline) requestAnimationFrame(selectGate);
            else stop();
        }
        requestAnimationFrame(selectGate);
        """
        script = (
            script.replace("POSITION", json.dumps(position))
            .replace("SOURCE", json.dumps(source))
            .replace("FALLBACK", json.dumps(fallback))
        )
        navigation.append_display_data(Javascript(script))
    except Exception:
        # Frontend navigation cannot undo or repeat a persisted decision.
        navigation.append_stdout(fallback)


def show_copy(feedback, corrected):
    feedback.observe("Execution result", "A separate corrected PDF was created")
    feedback.observe(
        "Original document",
        "Its SHA-256 still matches the admitted source after execution",
    )
    feedback.observe("Recovery acceptance", "Pending independent verification")
    feedback.observe(
        "Technical details",
        {
            "Corrected filename": Path(corrected["path"]).name,
            "Corrected SHA-256": corrected["sha256"],
        },
    )


def show_verification(feedback, verified, initial):
    fresh = reading_summary(verified["evidence"])
    feedback.observe_table(
        "Reading before and after correction",
        ("Evidence", "Original scan", "Corrected scan"),
        [
            (
                "Item rows observed",
                len(initial["observed_item_rows"]),
                len(fresh["observed_item_rows"]),
            ),
            (
                "Printed total observations",
                ", ".join(initial["printed_totals"]) or "Not read",
                ", ".join(fresh["printed_totals"]) or "Not read",
            ),
        ],
    )
    labels = {
        "FIELD_ROLE": "Issued candidate identity and field roles",
        "COVERAGE": "Supported field coverage",
        "SUPPORTED_POLICY": "Supported field selection policy",
        "LINE_AMOUNT": "Item arithmetic and observed item sum",
        "INVOICE_TOTAL": "Printed invoice total reconciliation",
    }
    feedback.observe_table(
        "Independent financial checks",
        ("Check", "Result"),
        [
            [labels.get(name, name), "Passed" if value is True else "Not passed"]
            for name, value in verified["checks"].items()
        ],
    )
    feedback.observe(
        "Original source preserved",
        "Yes" if verified["source_preserved"] is True else "Not established",
    )


def show_fields(feedback, verified):
    catalog = {c.candidate_id: c for c in observed_candidates(verified["evidence"])}
    regions = {
        r["region_id"]: (p["page"], r["text"])
        for p in verified["evidence"]["pages"]
        for r in p["regions"]
    }
    rows = []
    for field, value in verified["values"].items():
        candidate = catalog[verified["selected_candidate_ids"][field]]
        page, text = regions[candidate.region_id]
        rows.append((field.replace("_", " ").capitalize(), value, page, text))
    feedback.observe_table(
        "Verified fields and their source",
        ("Field", "Value", "Page", "Observed source text"),
        rows,
    )
    items = verified["line_items"]
    feedback.observe_table(
        "Verified printed item rows",
        ("Page", "Description", "Quantity", "Unit price", "Printed amount"),
        [
            [
                regions[row["region_id"]][0],
                row["description"],
                row["quantity"],
                row["unit_price"],
                row["amount"],
            ]
            for row in items
        ],
    )
    feedback.observe(
        "Technical details",
        {
            "Selected candidate identifiers": verified["selected_candidate_ids"],
            "Item source identifiers": [r["region_id"] for r in items],
        },
    )


def show_arithmetic(feedback, verified, observed_sum, printed_total):
    rows = []
    for row in verified["line_items"]:
        quantity, unit, amount = (
            Decimal(row["quantity"]),
            Decimal(row["unit_price"]),
            Decimal(row["amount"]),
        )
        calculated = quantity * unit
        rows.append(
            (
                row["description"],
                f"{quantity} × {unit}",
                f"{calculated:.2f}",
                f"{amount:.2f}",
                "Matches" if calculated == amount else "Mismatch",
            )
        )
    feedback.observe_table(
        "Reproduce each printed line amount",
        ("Item", "Calculation", "Calculated amount", "Printed amount", "Result"),
        rows,
    )
    feedback.observe("Sum of printed line amounts", f"{observed_sum:.2f}")
    feedback.observe("Printed invoice total", f"{printed_total:.2f}")
    feedback.observe("Difference", f"{observed_sum - printed_total:.2f}")


def recovery_downloads(case, root, corrected):
    """Link retained artifacts using escaped, source-scoped workspace paths."""
    from IPython.display import HTML

    root = Path(root).resolve(strict=True)
    directory = Path(case["directory"]).resolve(strict=True)
    directory.relative_to(root / "outputs/lab4")
    record = (directory / "recovery-evidence.json").resolve(strict=True)
    record.relative_to(directory)
    artifacts = [
        ("Original invoice (PDF)", source_path(case)),
        (
            "Corrected copy (PDF)",
            admitted_pdf(Path(corrected["path"]), directory, corrected["sha256"]),
        ),
        ("Recovery evidence (JSON)", record),
    ]
    links = []
    for label, path in artifacts:
        relative = "../" + path.relative_to(root).as_posix()
        links.append(
            f'<li><a href="{escape(quote(relative, safe="/"))}" download>{escape(label)}</a></li>'
        )
    return HTML(
        '<nav aria-label="Recovery artifacts"><strong>Retain your evidence</strong><ul>'
        + "".join(links)
        + "</ul></nav>"
    )

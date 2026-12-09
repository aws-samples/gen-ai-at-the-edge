"""Real scan verification and confirmation boundaries. No model success claims."""

from copy import deepcopy
import asyncio
from datetime import timedelta
import json
from pathlib import Path
import shutil
import sqlite3
from types import SimpleNamespace

import nbformat
import pytest

from idp_agents import lab4_support as recovery
from idp_agents.artifacts import atomic_json
from idp_agents.identity import canonical_sha256, sha256_file
from idp_agents.progress import (
    NotebookFeedback,
    ParticipantActionRequired,
    cell_feedback_report,
)

from workshop import FIXTURES, ROOT  # completed copy of the participant package


@pytest.mark.parametrize("cell_id", ["lab4-inspect-corrected", "lab4-verify-recovery"])
def test_missing_corrected_copy_explains_the_prerequisite_before_reading(cell_id):
    book = nbformat.read(next((ROOT / "labs").glob("Lab 4*.ipynb")), 4)
    cell = next(c for c in book.cells if c.id == cell_id)
    # No reader or executor is available. The guard must stop before calling either.
    with pytest.raises(
        ParticipantActionRequired,
        match="No corrected copy is available.*step 24",
    ):
        exec(cell.source, {"ParticipantActionRequired": ParticipantActionRequired})


@pytest.fixture(scope="module")
def measured_scan(tmp_path_factory):
    root = tmp_path_factory.mktemp("hitl")
    (root / "labs/invoices").mkdir(parents=True)
    shutil.copyfile(
        ROOT / "labs/invoices/invoice-hitl.pdf",
        root / "labs/invoices/invoice-hitl.pdf",
    )
    digest = sha256_file(root / "labs/invoices/invoice-hitl.pdf")
    (root / "SHA256SUMS").write_text(f"{digest}  labs/invoices/invoice-hitl.pdf\n")
    case = recovery.start_case(root)
    return root, recovery.observe_case(case)


@pytest.fixture
def review(measured_scan):
    root, measured = measured_scan
    case = recovery.start_case(root)
    observation = deepcopy(measured)
    observation["attempt_id"] = Path(case["directory"]).name
    atomic_json(Path(case["directory"]) / "observation.json", observation)
    diagnosis = {
        "route": "human_review",
        **recovery.OPERATIONS,
        "evidence_hash": canonical_sha256(observation),
        "reason": "Deterministic confirmation test, not a live agent diagnosis.",
        "root_cause": "Deterministic test hypothesis, not a live model conclusion.",
    }
    return case, recovery.register_proposal(case, diagnosis)


@pytest.mark.parametrize(
    "change",
    [{"page": 1}, {"rotation_degrees": 90}, {"contrast": "none"}, {"page": None}],
)
def test_alternative_agent_proposals_cannot_expand_execution(review, change):
    case, proposal = review
    diagnosis = {
        "route": "human_review",
        **recovery.OPERATIONS,
        "evidence_hash": proposal["evidence_hash"],
        "root_cause": "Deterministic alternative proposal test, not a model claim.",
        "reason": "Test that a valid diagnostic choice cannot expand execution.",
        **change,
    }
    with pytest.raises(ParticipantActionRequired, match="outside.*supported"):
        recovery.register_proposal(case, diagnosis)
    with sqlite3.connect(Path(case["directory"]) / "review.sqlite") as cx:
        assert cx.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] == 1
    assert recovery.proposal_status(case, proposal)["status"] == "proposed"
    assert not list(Path(case["directory"]).glob("corrected-*.pdf"))


@pytest.mark.parametrize("hypothesis", ["", " " * 10, "a" * 601, 42])
def test_registered_hypotheses_are_bounded_and_cannot_change_after_review(
    review, hypothesis
):
    case, proposal = review
    assert proposal["root_cause"].startswith("Deterministic test hypothesis")
    diagnosis = {
        "route": "human_review",
        **recovery.OPERATIONS,
        "evidence_hash": proposal["evidence_hash"],
        "reason": "Test hypothesis bounds.",
        "root_cause": hypothesis,
    }
    with pytest.raises(ValueError, match="root-cause hypothesis"):
        recovery.register_proposal(case, diagnosis)
    recovery.record_decision(case, proposal, "approve", "Test hypothesis binding.")
    proposal["root_cause"] = "Changed after approval."
    with pytest.raises(PermissionError, match="changed"):
        recovery.execute_reprocessing(case, proposal)


def test_real_ocr_failure_and_scoped_recovery_preserve_source(review, measured_scan):
    case, proposal = review
    initial = recovery.reading_summary(measured_scan[1]["evidence"])
    assert len(initial["observed_item_rows"]) == 1
    assert not initial["printed_totals"]
    assert measured_scan[1]["orientation"]["suggested_rotation_degrees"] == 180
    assert "not a percentage" in measured_scan[1]["orientation"]["confidence_kind"]
    assert measured_scan[1]["total_region"]["grayscale_scale"] == (
        "0 is black and 255 is white"
    )
    probe = measured_scan[1]["orientation_only_probe"]
    assert probe["source_sha256"] == case["source_sha256"]
    assert probe["source_unchanged"] is True and probe["contrast_changed"] is False
    assert probe["pixel_rotation_degrees"] == 180
    assert "ITEM-B" in probe["ocr_text"] and len(probe["ocr_text"]) <= 2400
    assert probe["supported_item_rows_count"] == 1
    assert probe["supported_printed_total_observed"] is False
    with pytest.raises(ParticipantActionRequired):
        recovery.execute_reprocessing(case, proposal)
    receipt = recovery.record_decision(case, proposal, "approve", "Reviewed scan test.")
    assert receipt["reviewer_authenticated"] is False
    assert receipt["approval_scope"] == "local_notebook_confirmation"
    corrected = recovery.execute_reprocessing(case, proposal)
    with pytest.raises(ParticipantActionRequired):
        recovery.execute_reprocessing(case, proposal)
    record = recovery.verify_recovery(case, proposal, corrected)
    assert record["values"]["total"] == "210.00"
    assert record["values"]["supplier_name"] == "HARBORLINE INDUSTRIAL SUPPLY"
    assert len(record["line_items"]) == 2
    assert all(record["checks"].values())
    assert record["source_preserved"]
    assert record["proposal"]["root_cause"] == proposal["root_cause"]
    assert sha256_file(case["source"]) == case["source_sha256"]
    assert corrected["sha256"] != case["source_sha256"]
    assert recovery.proposal_status(case, proposal)["status"] == "verified"
    assert (
        json.loads((Path(case["directory"]) / "recovery-evidence.json").read_text())
        == record
    )
    details = []
    feedback = SimpleNamespace(
        observe=lambda title, value: details.append((title, value)),
        observe_table=lambda title, columns, rows: details.append(
            (title, {"columns": columns, "rows": rows})
        ),
    )
    recovery.show_verification(feedback, record, initial)
    recovery.show_fields(feedback, record)
    html = cell_feedback_report(
        "Verification",
        "success",
        "Verified.",
        "Keep the evidence.",
        details=details,
        guided=True,
    ).data
    assert "Reading before and after correction" in html
    assert "Not read" in html and "210.00" in html
    assert "Verified fields and their source" in html
    assert "Page" in html and "Observed source text" in html
    assert "199.00" in html and "11.00" in html
    assert "Subtotal" not in html and "Tax" not in html
    root = measured_scan[0]
    links = recovery.recovery_downloads(case, root, corrected).data
    assert "Original invoice (PDF)" in links and "Recovery evidence (JSON)" in links
    record_path = Path(case["directory"]) / "recovery-evidence.json"
    record_path.unlink()
    record_path.symlink_to(ROOT / "pyproject.toml")
    with pytest.raises(ValueError):
        recovery.recovery_downloads(case, root, corrected)


def test_denial_cannot_execute_and_decisions_are_single_use(review):
    case, proposal = review
    with pytest.raises(ValueError):
        recovery.record_decision(case, proposal, None, "")
    recovery.record_decision(
        case, proposal, "deny", "Source is not sufficiently clear."
    )
    with pytest.raises(ParticipantActionRequired):
        recovery.execute_reprocessing(case, proposal)
    with pytest.raises(PermissionError, match="already has a decision"):
        recovery.record_decision(case, proposal, "approve", "Attempted override.")
    assert not list(Path(case["directory"]).glob("corrected-*.pdf"))


@pytest.mark.parametrize("decision", ["approve", "deny"])
def test_review_button_saves_explicit_decision_without_reprocessing(
    review, decision, monkeypatch
):
    case, proposal = review
    book = nbformat.read(next((ROOT / "labs").glob("Lab 4*.ipynb")), 4)
    cells = {cell.id: cell for cell in book.cells if cell.cell_type == "code"}
    displayed, updates, navigation = [], [], []

    def navigate(output, feedback):
        navigation.append(recovery.proposal_status(case, proposal))

    monkeypatch.setattr(recovery, "_advance_review", navigate)
    feedback = SimpleNamespace(
        observe=lambda *args, **kwargs: None,
        update=lambda *args, **kwargs: updates.append(args),
    )
    scope = {
        "case": case,
        "proposal": proposal,
        "recovery": recovery,
        "ParticipantActionRequired": ParticipantActionRequired,
        "lab_feedback": feedback,
        "observe": feedback.observe,
        "display": displayed.append,
    }
    exec(cells["lab4-review-controls"].source, scope)
    button, choice, rationale = scope["submit"], scope["choice"], scope["rationale"]
    status = scope["review_status"]
    assert not displayed and button.disabled and choice.value is None
    assert not button._click_handlers.callbacks
    button.click()
    assert recovery.proposal_status(case, proposal)["status"] == "proposed"
    for cell_id in (
        "lab4-decision-function",
        "lab4-review-callback",
        "lab4-connect-review",
    ):
        exec(cells[cell_id].source, scope)
    assert not button.disabled and len(displayed) == 1
    assert displayed[0].children == (
        choice,
        rationale,
        button,
        status,
        scope["navigation"],
    )
    assert len(button._click_handlers.callbacks) == 1
    exec(cells["lab4-connect-review"].source, scope)
    assert len(displayed) == 2 and len(button._click_handlers.callbacks) == 1
    button.click()
    assert updates[-1][0] == "action" and not button.disabled
    assert "Decision not recorded" in status.value
    assert recovery.proposal_status(case, proposal)["status"] == "proposed"
    choice.value = decision
    button.click()
    assert updates[-1][0] == "action" and not button.disabled
    assert recovery.proposal_status(case, proposal)["status"] == "proposed"
    for invalid_choice, reason in (
        (None, "A reason without a selected decision."),
        (decision, "   "),
        (decision, "x" * 241),
        (decision, "Reason\nwith a line break."),
    ):
        choice.value, rationale.value = invalid_choice, reason
        button.click()
        assert "Decision not recorded" in status.value and not button.disabled
        assert recovery.proposal_status(case, proposal)["status"] == "proposed"
        assert not navigation
    choice.value = decision
    rationale.value = "Reviewed the scan during a deterministic widget check."
    updates.clear()

    async def save():
        button.click()
        await asyncio.sleep(0)

    asyncio.run(save())
    saved = recovery.proposal_status(case, proposal)
    assert saved["status"] == ("approved" if decision == "approve" else "denied")
    assert saved["decision"] == decision and saved["rationale"] == rationale.value
    assert saved["receipt_id"] and saved["reviewer_authenticated"] is False
    assert saved["approval_scope"] == "local_notebook_confirmation"
    assert button.disabled and len(updates) == 1
    assert updates[0][0] == ("success" if decision == "approve" else "action")
    assert ("Approval recorded" if decision == "approve" else "Denial recorded") in (
        status.value
    )
    assert navigation == ([saved] if decision == "approve" else [])
    button.click()
    assert recovery.proposal_status(case, proposal) == saved
    exec(cells["lab4-connect-review"].source, scope)
    assert button.disabled and len(displayed) == 3
    assert len(button._click_handlers.callbacks) == 1
    assert not list(Path(case["directory"]).glob("corrected-*.pdf"))
    assert sha256_file(case["source"]) == proposal["source_sha256"]


def test_review_navigation_is_scoped_source_checked_and_independent_of_timing():
    import ipywidgets as widgets

    path = next((ROOT / "labs").glob("Lab 4*.ipynb"))
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    navigation = widgets.Output()
    # No execution metadata or current cell is needed to locate the gate.
    recovery._advance_review(navigation, feedback)
    script = navigation.outputs[0]["data"]["application/javascript"]
    assert f"position = {feedback.positions['lab4-decision-gate']}" in script
    assert "element.closest('.jp-Notebook')" in script
    assert "normalize(code.textContent) !== normalize(source)" in script
    assert "requestAnimationFrame" in script and "Date.now() + 2000" in script
    assert "select-last-run-cell" not in script and "execute" not in script
    assert (
        json.dumps(feedback._source(feedback.by_id["lab4-decision-gate"]["source"]))
        in script
    )
    feedback.by_id.clear()
    navigation = widgets.Output()
    recovery._advance_review(navigation, feedback)
    assert len(navigation.outputs) == 1
    assert "Select and run step 23" in navigation.outputs[0]["text"]


@pytest.mark.parametrize("change", ["expiry", "observation", "source"])
def test_invalid_review_preconditions_show_inline_error_without_saving(
    review, monkeypatch, change
):
    case, proposal = review
    if change == "expiry":
        now = recovery.utc_now()
        monkeypatch.setattr(recovery, "utc_now", lambda: now + timedelta(minutes=11))
    elif change == "observation":
        atomic_json(Path(case["directory"]) / "observation.json", {})
    else:
        case = {**case, "source_sha256": "0" * 64}
    book = nbformat.read(next((ROOT / "labs").glob("Lab 4*.ipynb")), 4)
    callback = next(c.source for c in book.cells if c.id == "lab4-review-callback")
    status, button = SimpleNamespace(value=""), SimpleNamespace(disabled=False)
    scope = {
        "recovery": recovery,
        "ParticipantActionRequired": ParticipantActionRequired,
        "lab_feedback": SimpleNamespace(update=lambda *args, **kwargs: None),
    }
    exec(callback, scope)
    scope["review_callback"](
        button,
        save_decision=lambda: recovery.record_decision(
            case, proposal, "approve", "This stale review must not be saved."
        ),
        review_status=status,
    )
    assert "Decision not recorded" in status.value and not button.disabled
    assert "fresh proposal" in status.value
    with sqlite3.connect(Path(case["directory"]) / "review.sqlite") as cx:
        assert cx.execute("SELECT status,receipt FROM reviews").fetchone() == (
            "proposed",
            None,
        )


@pytest.mark.parametrize("change", ["proposal", "observation", "source"])
def test_changed_preconditions_block_execution(review, change):
    case, proposal = review
    recovery.record_decision(case, proposal, "approve", "Test precondition binding.")
    if change == "proposal":
        proposal["page"] = 1
    elif change == "observation":
        path = Path(case["directory"]) / "observation.json"
        observation = json.loads(path.read_text())
        observation["orientation"]["suggested_rotation_degrees"] = 0
        atomic_json(path, observation)
    else:
        case = {**case, "source_sha256": "0" * 64}
    with pytest.raises((PermissionError, ValueError)):
        recovery.execute_reprocessing(case, proposal)
    assert not list(Path(case["directory"]).glob("corrected-*.pdf"))


def test_expiration_blocks_confirmation_and_execution(review, monkeypatch):
    case, proposal = review
    recovery.record_decision(case, proposal, "approve", "Review before expiry.")
    now = recovery.utc_now()
    monkeypatch.setattr(recovery, "utc_now", lambda: now + timedelta(minutes=11))
    with pytest.raises(ParticipantActionRequired, match="expired"):
        recovery.execute_reprocessing(case, proposal)


@pytest.mark.parametrize("change", ["digest", "pixels"])
def test_changed_output_cannot_produce_recovery_record(review, change):
    case, proposal = review
    recovery.record_decision(
        case, proposal, "approve", "Test independent verification."
    )
    corrected = recovery.execute_reprocessing(case, proposal)
    output = Path(corrected["path"])
    if change == "digest":
        output.write_bytes(output.read_bytes() + b"\nchanged")
    else:
        output.write_bytes(Path(case["source"]).read_bytes())
        corrected["sha256"] = sha256_file(output)
    with pytest.raises(PermissionError):
        recovery.verify_recovery(case, proposal, corrected)
    assert not (Path(case["directory"]) / "recovery-evidence.json").exists()


def test_changed_original_pdf_blocks_confirmation(review):
    case, proposal = review
    source = Path(case["source"])
    original = source.read_bytes()
    try:
        source.write_bytes(original + b"\nchanged")
        with pytest.raises(PermissionError, match="SHA-256 mismatch"):
            recovery.record_decision(case, proposal, "approve", "Test changed source.")
    finally:
        source.write_bytes(original)


def test_notebook_requires_live_diagnosis_and_explicit_local_decision():
    book = nbformat.read(next((ROOT / "labs").glob("Lab 4*.ipynb")), 4)
    code = "\n".join(c.source for c in book.cells if c.cell_type == "code")
    assert "Agent(" in code and "diagnostic_agent.invoke_async(" in code
    assert "tools=[inspect_scan]" in code
    assert "await asyncio.wait_for(" in code
    assert '("Choose a decision", None)' in code
    assert "recovery.record_decision(" in code
    assert "recovery.verify_recovery(" in code
    assert "lab3-deployment-report" not in code
    for cell in book.cells:
        if cell.cell_type == "code":
            assert len(cell.source.splitlines()) <= 15, cell.id


def test_notebook_traces_the_diagnosis_before_the_review_window():
    book = nbformat.read(next((ROOT / "labs").glob("Lab 4*.ipynb")), 4)
    ids = [c.id for c in book.cells]
    source = {c.id: c.source for c in book.cells}
    assert (
        'enable_cloudwatch_traces(service_name="idp-agents-lab4")'
        in source["lab4-trace-enable"]
    )
    live = source["lab4-live-diagnosis"]
    assert 'tracer.start_as_current_span("lab4-diagnosis")' in live
    assert "build_diagnostic_agent(model)" in live
    assert "tools=[inspect_scan]" in source["lab4-diagnostic-agent"]
    review = source["lab4-trace-review"]
    assert "traces.flush()" in review and 'exported["failed"] == 0' in review
    # The trace review runs after validation and before the review window opens.
    assert (
        ids.index("lab4-validate-diagnosis")
        < ids.index("lab4-trace-review")
        < ids.index("lab4-register-proposal")
    )


def test_step_references_name_the_cells_they_describe():
    book = nbformat.read(next((ROOT / "labs").glob("Lab 4*.ipynb")), 4)
    guided = [
        c.id
        for c in book.cells
        if c.cell_type == "code" and "idp_feedback" in c.metadata
    ]
    number = {cell_id: index + 1 for index, cell_id in enumerate(guided)}
    assert number["lab4-decision-function"] == 20
    assert number["lab4-review-callback"] == 21
    assert number["lab4-connect-review"] == 22
    assert number["lab4-decision-gate"] == 23
    assert number["lab4-execute-recovery"] == 24
    assert number["lab4-inspect-corrected"] == 25
    assert number["lab4-verify-recovery"] == 26

"""Verify real cell execution and interactive feedback without model or AWS claims."""

import ast
import asyncio
import json
import re
import sys
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import nbformat
import pytest
from IPython.core.interactiveshell import InteractiveShell

from idp_agents.progress import (
    NotebookFeedback,
    ParticipantActionRequired,
    cell_feedback_report,
)

from workshop import FIXTURES, ROOT  # completed copy of the participant package

BROWSER_LOGIN = {"username": "WorkshopUser", "password": "p" * 32}


def test_all_cells_have_task_guidance_and_keep_instructional_code_visible():
    from scripts.format_lab1_black import format_notebook

    counts = []
    for lab, path in enumerate(sorted((ROOT / "labs").glob("Lab [1-4]*.ipynb")), 1):
        book = nbformat.read(path, 4)
        nbformat.validate(book)
        counts.append(sum(c.cell_type == "code" for c in book.cells))
        assert book.metadata.idp_agents.lab == lab
        assert format_notebook(check=True, path=path)[0] == 0
        for index, cell in enumerate(book.cells):
            if cell.cell_type != "code":
                continue
            assert len(cell.source.splitlines()) <= 15, cell.id
            assert book.cells[index - 1].cell_type == "markdown", cell.id
            assert book.cells[index - 1].source.strip(), cell.id
            metadata = cell.metadata.idp_feedback
            assert all(metadata.get(k) for k in ("title", "result", "next", "failure"))
            if lab == 4:
                assert metadata.get("meaning"), cell.id
                assert "Action required:" not in json.dumps(metadata) + cell.source
            assert metadata.get("state", "success") in ("success", "action", "waiting")
            if cell.id in (
                "8018e968",
                "lab3-publish-release",
                "lab4-connect-review",
            ):
                assert metadata.state == "action", cell.id
            if cell.id == "lab4-review-controls":
                assert metadata.state == "success", cell.id
            outcome_variables = {
                "lab1c0004": "packages",
                "2fae6bdb": "recognized_total",
                "lab1c0060": "scan_findings",
                "lab1c0090": "live_plan",
                "lab1-blocking-context": "blocking",
                "lab2-acceptance-assessment": "findings",
                "05ecd1f3": "route",
                "3407c5bf": "route",
            }
            if cell.id in outcome_variables:
                assert metadata.outcome.variable == outcome_variables[cell.id]
            if cell.source.startswith("%%writefile"):
                assert "lab_feedback" not in cell.source
            else:
                # Raw prints are replaced, while domain calls and checks remain visible.
                source = "\n".join(
                    line
                    for line in cell.source.splitlines()
                    if not line.startswith("%")
                )
                assert not any(
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                    for node in ast.walk(ast.parse(source))
                ), cell.id
        first = next(c for c in book.cells if c.cell_type == "code")
        assert first.source.startswith("%pip install --require-hashes")
        assert f"enable_notebook_feedback({lab})" in first.source
        assert "observe = lab_feedback.observe" in first.source
        assert not any(
            "Verify versions and enable progress feedback" in c.source
            or "verify_workshop_dependencies" in c.source
            for c in book.cells
        )
    assert all(count > 0 for count in counts)


def test_notebook_cells_do_not_launch_or_manage_processes():
    for path in (ROOT / "labs").glob("Lab [1-4]*.ipynb"):
        for cell in nbformat.read(path, 4).cells:
            if cell.cell_type != "code":
                continue
            source = cell.source
            if source.startswith("%pip"):
                assert [
                    line for line in source.splitlines() if line.startswith("%")
                ] == [
                    "%pip install --require-hashes -r ../support/studio-requirements.lock",
                    "%pip install --no-deps --no-build-isolation -e ..",
                ]
                source = "\n".join(
                    line for line in source.splitlines() if not line.startswith("%")
                )
            if source.startswith("%%writefile"):
                # Append fragments are incomplete Python; assembled modules are
                # validated by test_lab1_cell_structure.
                assert "subprocess" not in source and "os.system" not in source
                continue
            tree = ast.parse(source)
            assert not any(
                isinstance(node, (ast.Import, ast.ImportFrom))
                and (
                    getattr(node, "module", "") == "subprocess"
                    or any(alias.name == "subprocess" for alias in node.names)
                )
                for node in ast.walk(tree)
            ), cell.id
            assert not any(
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("system", "popen", "get_ipython")
                for node in ast.walk(tree)
            ), cell.id
            assert "%run" not in source, cell.id


@pytest.mark.parametrize(
    ("outputs_saved", "execution_count"), [(True, None), (False, 1), (True, 1)]
)
def test_saved_notebook_execution_is_allowed(
    tmp_path, monkeypatch, outputs_saved, execution_count
):
    labs = tmp_path / "labs"
    labs.mkdir()
    for path in (ROOT / "labs").glob("Lab [1-4]*.ipynb"):
        book = nbformat.read(path, 4)
        for cell in book.cells:
            if cell.cell_type == "code":
                cell.execution_count = execution_count
                cell.outputs = (
                    [
                        nbformat.v4.new_output(
                            "stream", name="stdout", text="Saved output\n"
                        )
                    ]
                    if outputs_saved
                    else []
                )
        nbformat.write(book, labs / path.name)
    monkeypatch.setitem(globals(), "ROOT", tmp_path)
    test_all_cells_have_task_guidance_and_keep_instructional_code_visible()


def test_tool_activity_reports_observed_order_activation_and_exceptions():
    from idp_agents.progress import tool_activity_report

    events = [
        {"tool": "<inspect>", "event": "requested"},
        {"tool": "<inspect>", "event": "completed", "failed": True},
    ]
    html = tool_activity_report(events).data
    assert "&lt;inspect&gt;" in html and "<inspect>" not in html
    assert html.index("Requested") < html.index("Returned")
    assert "<td>Returned</td><td>Yes</td>" in html
    assert "PDF skill active" not in html

    events = [
        {"name": "skills", "phase": "before"},
        {"name": "skills", "phase": "after", "failed": False},
    ]
    html = tool_activity_report(events, skill_active=True).data
    assert "<td>PDF skill active</td><td>Yes</td>" in html
    assert "<td>Returned</td><td>No</td>" in html


def test_deployment_target_report_shows_observed_placement_and_escapes_values():
    from idp_agents.progress import deployment_target_report

    # Synthetic value verifies redaction, not an authentication credential.
    target = {"region": "us-west-2", "password": "private-login"}  # nosec B105
    placement = {
        "instance_id": "i-0123456789abcdef0",
        "zone": "us-west-2-lax-1b",
        "state": "running",
        "zone_type": "local-zone",
        "subnet_id": "internal-subnet",
    }
    html = deployment_target_report(target, placement).data
    for label, value in (
        ("EC2 instance", placement["instance_id"]),
        ("AWS Region", target["region"]),
        ("Local Zone", placement["zone"]),
        ("Instance state", "Running"),
    ):
        assert f"<td>{label}</td><td>{value}</td>" in html
    assert 'aria-label="Application instance"' in html
    assert "Los Angeles Local Zone" in html
    assert "Continue to archive verification." in html
    assert "private-login" not in html and "internal-subnet" not in html
    escaped = deployment_target_report(
        {**target, "region": "<script>untrusted value</script>"}, placement
    ).data
    assert "<script>untrusted value</script>" not in escaped
    assert "&lt;script&gt;untrusted value&lt;/script&gt;" in escaped


def test_deployment_access_shows_assigned_login():
    from idp_agents.progress import deployment_access_report

    url = "https://example.cloudfront.net/"
    publication = {"status": "Success", "cloudfront_url": url}
    login = BROWSER_LOGIN.copy()
    before_login = login.copy()
    html = deployment_access_report(
        publication, login, {"release_sha256": "a" * 64}
    ).data
    assert f'href="{url}"' in html
    assert f'<strong>Username:</strong> <code>{login["username"]}</code>' in html
    assert f'<code>{login["password"]}</code>' in html
    assert '<details aria-label="Application password">' in html
    assert "Password: •••••••• (show)</summary>" in html
    assert "<details open" not in html
    assert login == before_login
    for invalid in ("javascript:alert(1)", "https://example.com/"):
        with pytest.raises(ValueError, match="CloudFront"):
            deployment_access_report(
                {**publication, "cloudfront_url": invalid}, login, {}
            )
    with pytest.raises(ValueError, match="verified"):
        deployment_access_report({**publication, "status": "Pending"}, login, {})


def test_ocr_report_separates_observations_and_marks_truncated_text():
    from idp_agents.progress import ocr_probe_report

    page = {
        "page": 1,
        "regions": [{"text": "<script>alert(1)</script>"}, {"text": "Invoice total"}],
    }
    html = ocr_probe_report(page, 1, 2).data
    assert "Page 1 OCR observations" in html
    assert "<td>Detected regions</td><td>2</td>" in html
    assert "<td>Page probes used</td><td>1 of 2</td>" in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;\nInvoice total" in html
    assert "<script>" not in html
    assert "first 320" not in html
    assert "Compare these observations with the source invoice" in html

    page["regions"] = [{"text": "x" * 320 + "hidden tail"}]
    html = ocr_probe_report(page, 1, 2).data
    assert "Showing the first 320 of 331 characters." in html
    assert "x" * 320 + "…" in html and "hidden tail" not in html

    page["regions"] = []
    html = ocr_probe_report(page, 0, 2).data
    assert "No text observations returned." in html
    assert "<td>Detected regions</td><td>0</td>" in html


def test_renderer_escapes_content_redacts_explicit_secrets_and_keeps_financial_values():
    class PrivateObject:
        def __repr__(self):
            raise AssertionError("Arbitrary objects must not be inspected")

    html = cell_feedback_report(
        "<task>",
        "failed",
        "<error>",
        "Correct <input>.",
        details=[
            (
                "Evidence",
                {
                    "amount": Decimal("210.00"),
                    "path": Path("output/invoice.json"),
                    # Synthetic value verifies recursive secret redaction.
                    "nested": {"AWS_SESSION_TOKEN": "private-value"},  # nosec B105
                    "prompt_tokens": 18,
                    "object": PrivateObject(),
                },
            )
        ],
    ).data
    assert 'role="alert"' in html and 'aria-live="polite"' in html
    for text in ("Failed:", "Correct &lt;input&gt;.", "Cell output", "210.00", "18"):
        assert text in html
    assert "<table" not in html and "<h3" not in html and "<details" not in html
    for state, color in (
        ("running", "#075fbd"),
        ("waiting", "#075fbd"),
        ("success", "#5b21b6"),
        ("action", "#805400"),
        ("failed", "#b42318"),
    ):
        message = cell_feedback_report("Task", state, "Result.", "Continue.").data
        assert f"color:#fff;background:{color}" in message
    assert "Elapsed" not in html
    assert "&lt;task&gt;" in html and "&lt;error&gt;" in html
    assert "private-value" not in html and "[redacted]" in html
    assert "PrivateObject" in html


@pytest.fixture
def display_log(monkeypatch):
    records = []

    def display(report, *, display_id):
        assert display_id is True
        record = [report.data]
        records.append(record)
        return SimpleNamespace(update=lambda report: record.append(report.data))

    monkeypatch.setattr("IPython.display.display", display)
    return records


def make_notebook(path, sources):
    book = nbformat.v4.new_notebook(metadata={"idp_agents": {"lab": 1}})
    for index, source in enumerate(sources):
        cell = nbformat.v4.new_code_cell(source, id=f"step-{index}")
        cell.metadata.idp_feedback = {
            "title": f"Task {index}",
            "result": f"Task {index} completed.",
            "next": "Continue after inspecting the result.",
            "failure": "Resolve the error and rerun this step.",
        }
        book.cells.extend([nbformat.v4.new_markdown_cell("Explanation."), cell])
    nbformat.write(book, path)
    return [c for c in book.cells if c.cell_type == "code"]


@pytest.mark.parametrize("source", ["", " \n\t", [], [" \n", "\t"]])
def test_feedback_accepts_unannotated_participant_cells(tmp_path, source, display_log):
    path = tmp_path / "Lab 1 - Feedback.ipynb"
    cells = make_notebook(path, ["value = 1"])
    document = json.loads(path.read_text())
    extra = {
        "cell_type": "code",
        "id": "empty-scratch",
        "metadata": {"trusted": True},
        "source": source,
        "outputs": [],
        "execution_count": None,
    }
    document["cells"].append(extra)
    path.write_text(json.dumps(document))
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    assert list(feedback.by_id) == [cells[0].id]
    assert feedback.numbers == {cells[0].id: 1}

    extra["source"] = "value = 2"
    path.write_text(json.dumps(document))
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    assert list(feedback.by_id) == [cells[0].id]
    info = SimpleNamespace(raw_cell="value = 2", cell_id=extra["id"], silent=False)
    feedback._before(info)
    feedback._after(
        SimpleNamespace(info=info, error_before_exec=None, error_in_exec=None)
    )
    assert feedback.panels["additional-cell"]["state"] == "success"
    assert "Additional participant code" in display_log[-1][-1]
    feedback._before(info)
    feedback._after(
        SimpleNamespace(
            info=info, error_before_exec=None, error_in_exec=ValueError("test failure")
        )
    )
    assert feedback.panels["additional-cell"]["state"] == "failed"

    extra["source"] = source
    extra["metadata"]["idp_feedback"] = {}
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match="no title guidance"):
        NotebookFeedback(SimpleNamespace(user_ns={}), path)


def test_feedback_rejects_a_notebook_with_no_guided_cells(tmp_path):
    path = tmp_path / "Lab 1 - Feedback.ipynb"
    book = nbformat.v4.new_notebook(
        cells=[nbformat.v4.new_code_cell("value = 2")],
        metadata={"idp_agents": {"lab": 1}},
    )
    nbformat.write(book, path)
    with pytest.raises(ValueError, match="no guided workshop cells"):
        NotebookFeedback(SimpleNamespace(user_ns={}), path)


def test_feedback_rejects_a_participant_cell_with_a_duplicate_identifier(tmp_path):
    path = tmp_path / "Lab 1 - Feedback.ipynb"
    cells = make_notebook(path, ["value = 1"])
    book = json.loads(path.read_text())
    book["cells"].append(
        {"cell_type": "code", "id": cells[0].id, "metadata": {}, "source": "value = 2"}
    )
    path.write_text(json.dumps(book))
    with pytest.raises(ValueError, match="identifiers must be unique"):
        NotebookFeedback(SimpleNamespace(user_ns={}), path)


def test_feedback_starts_on_its_enabling_cell_after_installation(
    tmp_path, monkeypatch, display_log
):
    from idp_agents.progress import enable_notebook_feedback

    path = tmp_path / "Lab 1 - Setup.ipynb"
    cells = make_notebook(path, ["%pip --version", "enable_notebook_feedback(1)"])
    shell = SimpleNamespace(
        events=SimpleNamespace(register=lambda *args: None),
        set_custom_exc=lambda *args: None,
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    feedback = enable_notebook_feedback(1)
    assert feedback.current_id == cells[1].id
    assert cells[0].id not in feedback.panels
    assert cells[1].id in feedback.panels


@pytest.mark.parametrize("failed_install", [0, 1, None])
def test_lab1_startup_stops_on_pip_failure_and_preserves_results(
    tmp_path, monkeypatch, display_log, failed_install
):
    book = nbformat.read(next((ROOT / "labs").glob("Lab 1*.ipynb")), 4)
    cell = next(c for c in book.cells if c.cell_type == "code")
    workspace = tmp_path / "workshop"
    labs = workspace / "labs"
    labs.mkdir(parents=True)
    (workspace / "pyproject.toml").touch()
    nbformat.write(book, labs / "Lab 1 - Setup.ipynb")
    monkeypatch.chdir(labs)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    source = cell.source
    commands = [line for line in source.splitlines() if line.startswith("%pip")]
    for index, command in enumerate(commands):
        # Exercise native IPython pip status handling without installing test packages.
        replacement = (
            "%pip --invalid-startup-test-flag"
            if index == failed_install
            else "%pip --version"
        )
        source = source.replace(command, replacement)
    shell = InteractiveShell()
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    run_magic = shell.run_line_magic
    pip_calls = []

    def record_magic(name, arguments, **kwargs):
        if name == "pip":
            pip_calls.append(arguments)
        return run_magic(name, arguments, **kwargs)

    monkeypatch.setattr(shell, "run_line_magic", record_magic)
    try:
        result = shell.run_cell(source, cell_id=cell.id)
        if failed_install is not None:
            assert isinstance(result.error_in_exec, AssertionError)
            message = (
                "Dependency installation failed"
                if failed_install == 0
                else "Workshop package installation failed"
            )
            assert message in str(result.error_in_exec)
            assert len(pip_calls) == failed_install + 1
            assert not (workspace / "outputs").exists()
            assert not hasattr(shell, "_idp_feedback")
        else:
            assert result.success
            evidence = workspace / "outputs/existing-result.json"
            evidence.write_text('{"preserve": true}')
            assert shell.run_cell(source, cell_id=cell.id).success
            assert evidence.read_text() == '{"preserve": true}'
            feedback = shell._idp_feedback
            assert feedback.panels[cell.id]["state"] == "success"
    finally:
        feedback = getattr(shell, "_idp_feedback", None)
        if feedback:
            shell.events.unregister("pre_run_cell", feedback._before)
            shell.events.unregister("post_run_cell", feedback._after)


def test_native_hooks_cover_definitions_magics_async_errors_and_bootstrap_reruns(
    tmp_path, monkeypatch, display_log
):
    from idp_agents.progress import enable_notebook_feedback

    monkeypatch.chdir(tmp_path)
    bootstrap = (
        "%pip --version\n"
        "lab_feedback = enable_notebook_feedback(1)\n"
        "observe = lab_feedback.observe\n"
        'assert get_ipython().user_ns.get("_exit_code", 1) == 0'
    )
    cells = make_notebook(
        tmp_path / "Lab 1 - Feedback.ipynb",
        [
            bootstrap,
            "def answer():\n    return 7",
            "%%writefile generated.py\ndef answer():\n    return 7\n",
            'observe("Value", answer())\nassert answer() == 7',
            "try:\n    raise ValueError('Expected rejection')\n"
            "except ValueError:\n    observe('Negative test passed')",
            "import asyncio\nawait asyncio.sleep(0)\nassert answer() == 7",
            "if:",
            "raise RuntimeError('Original error remains visible')",
            "%pip --invalid-feedback-test-flag\n"
            'assert get_ipython().user_ns.get("_exit_code", 1) == 0',
        ],
    )
    shell = InteractiveShell()
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    shell.user_ns["enable_notebook_feedback"] = enable_notebook_feedback
    try:
        results = [shell.run_cell(cell.source, cell_id=cell.id) for cell in cells]
        feedback = shell._idp_feedback
        assert len(display_log) == len(cells)
        assert all(feedback.panels[c.id]["state"] == "success" for c in cells[:6])
        assert feedback.panels[cells[3].id]["details"] == [("Value", 7)]
        assert (tmp_path / "generated.py").read_text() == (
            "def answer():\n    return 7\n"
        )
        assert isinstance(results[6].error_before_exec, SyntaxError)
        assert isinstance(results[7].error_in_exec, RuntimeError)
        assert isinstance(results[8].error_in_exec, AssertionError)
        assert all(feedback.panels[c.id]["state"] == "failed" for c in cells[6:])
        assert "Original error remains visible" not in display_log[7][-1]
        before = len(display_log)
        result = shell.run_cell(bootstrap, cell_id=cells[0].id)
        assert result.success
        assert len(display_log) == before + 1
        current = shell._idp_feedback
        for event in ("pre_run_cell", "post_run_cell"):
            handlers = [
                handler
                for handler in shell.events.callbacks[event]
                if isinstance(getattr(handler, "__self__", None), NotebookFeedback)
            ]
            assert len(handlers) == 1 and handlers[0].__self__ is current
    finally:
        feedback = getattr(shell, "_idp_feedback", None)
        if feedback:
            shell.events.unregister("pre_run_cell", feedback._before)
            shell.events.unregister("post_run_cell", feedback._after)


def test_domain_outcomes_and_callbacks_update_the_originating_cell(
    tmp_path, display_log
):
    path = tmp_path / "Lab 1 - Outcomes.ipynb"
    cells = make_notebook(path, ["route = {'route': 'correct'}", "other = 1"])
    document = json.loads(path.read_text())
    document["cells"][1]["metadata"]["idp_feedback"]["outcome"] = {
        "variable": "route",
        "path": ["route"],
        "states": {
            "export": {"state": "success", "result": "Validated.", "next": "Export."},
            "correct": {
                "state": "action",
                "result": "Correction needed.",
                "next": "Refine.",
            },
        },
    }
    path.write_text(json.dumps(document))
    shell = SimpleNamespace(user_ns={"route": {"route": "correct"}})
    feedback = NotebookFeedback(shell, path)

    def execute(cell):
        info = SimpleNamespace(raw_cell=cell.source, cell_id=cell.id, silent=False)
        feedback._before(info)
        feedback._after(
            SimpleNamespace(info=info, error_before_exec=None, error_in_exec=None)
        )

    execute(cells[0])
    assert feedback.panels[cells[0].id]["state"] == "action"
    execute(cells[1])
    feedback.observe("Receipt", "verified", cell_id=cells[0].id)
    feedback.update("success", "Verified receipt.", "Proceed.", cell_id=cells[0].id)
    assert "Verified receipt." in display_log[0][-1]
    assert "Receipt" in display_log[0][-1]
    assert feedback.panels[cells[1].id]["result"] == "Task 1 completed."
    shell.user_ns.clear()
    execute(cells[0])
    assert feedback.panels[cells[0].id]["state"] == "action"
    assert "needs inspection" in display_log[-1][-1]
    states = {"clear": {"state": "success"}, "blocked": {"state": "action"}}
    for kind, variable, clear, blocked in (
        (
            "findings",
            "findings",
            [SimpleNamespace(severity="info")],
            [SimpleNamespace(severity="warning")],
        ),
        (
            "packages",
            "packages",
            {"strands-agents": "1.62.0"},
            {"strands-agents": "not-installed"},
        ),
    ):
        rule = {"outcome": {"kind": kind, "variable": variable, "states": states}}
        shell.user_ns[variable] = clear
        assert feedback._outcome(rule)["state"] == "success"
        shell.user_ns[variable] = blocked
        assert feedback._outcome(rule)["state"] == "action"
    info = SimpleNamespace(raw_cell=cells[1].source, cell_id=cells[1].id, silent=False)
    feedback._before(info)
    feedback.update("action", "A participant click is required.")
    feedback.observe("Assigned application", "https://example.test")
    feedback._after(
        SimpleNamespace(info=info, error_before_exec=None, error_in_exec=None)
    )
    assert "Action required" in display_log[-1][-1]
    details = re.findall(r">([^<]*)</pre>", display_log[-1][-1])
    assert details[-1] == "Assigned application: https://example.test"


@pytest.mark.parametrize(
    "outcome", ["verified", "invalid_receipt", "idle", "extraction_invalid_receipt"]
)
def test_single_browser_invocations_preserve_verified_snapshot(
    display_log, outcome, monkeypatch, tmp_path, capsys
):
    from idp_agents.artifacts import atomic_json
    from idp_agents.identity import sha256_file
    from idp_agents.progress import ParticipantActionRequired, enable_notebook_feedback

    path = next((ROOT / "labs").glob("Lab 3*.ipynb"))
    book = nbformat.read(path, 4)
    assert not any(c.id == "lab3-planning-rerun" for c in book.cells)
    assert not any(c.id == "lab3-extraction-rerun" for c in book.cells)
    cell = next(c for c in book.cells if c.id == "lab3-planning-run")
    extraction_cell = next(c for c in book.cells if c.id == "lab3-extraction-run")
    report_cell = next(c for c in book.cells if c.id == "lab3-deployment-report")
    binding_cell = next(c for c in book.cells if c.id == "lab3-cycle-binding")
    planning = {
        "run_id": "1" * 32,
        "release_sha256": "b" * 64,
        "cycle_id": "c" * 32,
        "plan_id": "plan",
    }
    extraction = {
        "run_id": "2" * 32,
        "release_sha256": "b" * 64,
        "cycle_id": planning["cycle_id"],
        "operation": "extraction",
        "document_sha256": "d" * 64,
        "evidence_hash": "e" * 64,
        "plan_id": "plan",
        "operation_id": "operation",
        "planning_origin": {
            "release_sha256": planning["release_sha256"],
            "run_id": planning["run_id"],
        },
    }
    calls = []

    def verify(root, target, release, login, **options):
        calls.append((root, target, release, login))
        assert release["sha256"] == "b" * 64
        if options["operation"] == "extraction":
            assert options["planning_run"] == planning
            assert options["require_verified_planning"] is True
            if outcome == "extraction_invalid_receipt":
                raise ValueError("Extraction release identity mismatch")
            relative = f"outputs/invocations/{extraction['release_sha256']}/{extraction['run_id']}.json"
            snapshot = tmp_path / relative
            atomic_json(snapshot, extraction)
            extraction["snapshot_sha256"] = sha256_file(snapshot)
            extraction["snapshot_path"] = relative
            return extraction
        assert options["require_current_release"] is True
        if outcome == "invalid_receipt":
            raise ValueError("Release identity mismatch")
        if outcome == "idle":
            raise ParticipantActionRequired(
                "Planning has not started. Run planning agent, wait for "
                "Reading plan accepted, then rerun this cell."
            )
        return planning

    shell = InteractiveShell()
    monkeypatch.chdir(path.parent)
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    feedback = enable_notebook_feedback(3)
    shell.user_ns.update(
        ROOT=tmp_path,
        OUT=tmp_path,
        json=json,
        target="assigned-target",
        placement={"zone": "us-west-2-lax-1b"},
        planning_release={"sha256": "a" * 64},
        extraction_release={"sha256": "b" * 64},
        extraction_run={"run_id": "stale-extraction"},
        planning_run={"run_id": "stale-planning"},
        publisher=SimpleNamespace(
            load_browser_login=lambda target: "test-login",
            verify_deployed_run=verify,
        ),
        atomic_json=atomic_json,
        observe=feedback.observe,
    )
    try:
        result = shell.run_cell(cell.source, cell_id=cell.id)
        captured = capsys.readouterr()
        assert len(calls) == 1 and calls[0][-1] == "test-login"
        assert "login" not in shell.user_ns and "planning_first" not in shell.user_ns
        if outcome == "invalid_receipt":
            assert isinstance(result.error_in_exec, ValueError)
            assert shell.user_ns["planning_run"] is None
            assert feedback.panels[cell.id]["state"] == "failed"
            assert not (tmp_path / "lab3-deployment-report.json").exists()
            assert "ValueError" in captured.out + captured.err
        elif outcome == "idle":
            assert isinstance(result.error_in_exec, ParticipantActionRequired)
            assert shell.user_ns["planning_run"] is None
            assert feedback.panels[cell.id]["state"] == "action"
            html = display_log[-1][-1]
            assert "Action required:" in html and "Failed:" not in html
            assert "Run planning agent" in html and "Reading plan accepted" in html
            assert "rerun this cell" in html
            assert "Traceback" not in captured.out + captured.err
            assert "ParticipantActionRequired" not in captured.out + captured.err
            assert not (tmp_path / "lab3-deployment-report.json").exists()
            # Skipping the pending planning check must pause extraction, not fail.
            from app import idp_publish as publisher

            shell.user_ns["publisher"] = SimpleNamespace(
                load_browser_login=lambda target: BROWSER_LOGIN,
                verify_deployed_run=publisher.verify_deployed_run,
            )
            shell.user_ns["target"] = {"domain": "example.cloudfront.net"}
            extracted = shell.run_cell(
                extraction_cell.source, cell_id=extraction_cell.id
            )
            captured = capsys.readouterr()
            assert isinstance(extracted.error_in_exec, ParticipantActionRequired)
            assert shell.user_ns["extraction_run"] is None
            assert "login" not in shell.user_ns and len(calls) == 1
            assert feedback.panels[extraction_cell.id]["state"] == "action"
            html = display_log[-1][-1]
            assert "Action required:" in html and "Failed:" not in html
            assert "Complete 3.2" in html and "Run planning agent" in html
            assert "Return here after verification succeeds" in html
            assert 'href="https://example.cloudfront.net/"' in html
            assert BROWSER_LOGIN["username"] in html
            assert "<details" in html and BROWSER_LOGIN["password"] in html
            assert "Traceback" not in captured.out + captured.err
            assert "NoneType" not in captured.out + captured.err
            assert "ParticipantActionRequired" not in captured.out + captured.err
            assert not (tmp_path / "lab3-deployment-report.json").exists()
        else:
            assert result.success
            extracted = shell.run_cell(
                extraction_cell.source, cell_id=extraction_cell.id
            )
            assert len(calls) == 2 and calls[-1][2]["sha256"] == "b" * 64
            assert (
                "login" not in shell.user_ns and "extraction_first" not in shell.user_ns
            )
            if outcome == "extraction_invalid_receipt":
                assert isinstance(extracted.error_in_exec, ValueError)
                assert shell.user_ns["extraction_run"] is None
                assert feedback.panels[extraction_cell.id]["state"] == "failed"
                # Continuing past the failed check pauses instead of a TypeError.
                bound = shell.run_cell(binding_cell.source, cell_id=binding_cell.id)
                assert isinstance(bound.error_in_exec, ParticipantActionRequired)
                assert feedback.panels[binding_cell.id]["state"] == "action"
                assert "Rerun the section 3.4 cell" in str(bound.error_in_exec)
                assert not (tmp_path / "lab3-deployment-report.json").exists()
                return
            assert extracted.success
            assert shell.run_cell(binding_cell.source, cell_id=binding_cell.id).success
            assert shell.run_cell(report_cell.source, cell_id=report_cell.id).success
            report = json.loads((tmp_path / "lab3-deployment-report.json").read_text())
            assert report["planning"]["run"] == planning
            assert report["planning"]["archive"] == extraction["release_sha256"]
            assert report["build_archives"] == {
                "planning": "a" * 64,
                "extraction": "b" * 64,
            }
            assert report["extraction"]["run"] == extraction
            assert report["first_run_ids"] == [planning["run_id"], extraction["run_id"]]
            assert report["workflow_planning"] == planning
            assert report["remote_inference_verified"] is True
            assert report["failure_state_verified"] is False
            monkeypatch.syspath_prepend(str(ROOT / "localzone/app"))
            import idp_publish as publisher

            monkeypatch.setattr(publisher, "load_deployment", lambda: "assigned-target")
            monkeypatch.setattr(
                publisher,
                "load_release",
                lambda root, target, *, lab: {"sha256": "b" * 64},
            )
            snapshot = publisher.load_run_snapshot(tmp_path, extraction)
            assert snapshot["run_id"] == extraction["run_id"]
            atomic_json(tmp_path / extraction["snapshot_path"], {"run_id": "tampered"})
            with pytest.raises(ValueError, match="has changed"):
                publisher.load_run_snapshot(tmp_path, extraction)
    finally:
        shell.events.unregister("pre_run_cell", feedback._before)
        shell.events.unregister("post_run_cell", feedback._after)


@pytest.mark.parametrize("application_url", [None, "https://example.cloudfront.net/"])
def test_pending_participant_action_still_pauses_without_a_traceback(
    display_log, monkeypatch, capsys, application_url
):
    from idp_agents.progress import ParticipantActionRequired, enable_notebook_feedback

    shell = InteractiveShell()
    monkeypatch.chdir(ROOT / "labs")
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    feedback = enable_notebook_feedback(3)
    shell.user_ns["ParticipantActionRequired"] = ParticipantActionRequired
    login = BROWSER_LOGIN if application_url else None
    try:
        result = shell.run_cell(
            'raise ParticipantActionRequired("Complete the browser task.", '
            f"application_url={application_url!r}, application_login={login!r})"
        )
        captured = capsys.readouterr()
        assert isinstance(result.error_in_exec, ParticipantActionRequired)
        assert "Action required:" in display_log[-1][-1]
        assert "Complete the browser task." in display_log[-1][-1]
        if application_url:
            html = display_log[-1][-1]
            assert f'href="{application_url}" target="_blank"' in html
            assert 'rel="noopener noreferrer"' in html
            assert (
                'style="color:#075fbd;text-decoration:underline;cursor:pointer">'
                in html
            )
            assert f"Open application (new tab): {application_url}</a>" in html
            assert f'<code>{login["username"]}</code>' in html
            assert f'<code>{login["password"]}</code>' in html
            assert "<details open" not in html
            assert login["password"] not in captured.out + captured.err
        else:
            assert "Open application" not in display_log[-1][-1]
        assert "Traceback" not in captured.out + captured.err
        assert "ParticipantActionRequired" not in captured.out + captured.err
    finally:
        shell.events.unregister("pre_run_cell", feedback._before)
        shell.events.unregister("post_run_cell", feedback._after)


@pytest.mark.parametrize(
    "url",
    [
        "javascript:alert(1)",
        "http://example.cloudfront.net/",
        "https://example.com/",
        "https://user:password@example.cloudfront.net/",
        "https://example.cloudfront.net/?token=private",
        'https://example.cloudfront.net/"><script>',
        123,
    ],
)
def test_action_application_link_rejects_unsafe_urls(url):
    with pytest.raises(ValueError, match="verified CloudFront URL"):
        cell_feedback_report(
            "Task", "action", "Run the application.", "", application_url=url
        )


@pytest.mark.parametrize(
    "login",
    [
        {"username": "<script>x</script>", "password": "p" * 32},
        # Deliberate HTML injection fixture, not an authentication credential.
        {
            "username": "WorkshopUser",
            "password": '"><script>alert(1)</script>',
        },  # nosec B105
        {"username": "WorkshopUser"},
        # Dummy AWS-shaped field must never enter the browser login panel.
        {**BROWSER_LOGIN, "aws_secret_access_key": "not-browser-access"},  # nosec B105
        None,
    ],
)
def test_application_access_rejects_invalid_or_unrelated_credentials(login):
    from idp_agents.progress import application_access_html

    if login is None:
        assert "Password:" not in application_access_html(
            "https://example.cloudfront.net/"
        )
    else:
        with pytest.raises(ValueError, match="browser login of this stack"):
            application_access_html("https://example.cloudfront.net/", login)
    # General progress output retains its credential redaction.
    html = cell_feedback_report(
        "Task", "success", "Complete.", "", details=[("Login", BROWSER_LOGIN)]
    ).data
    assert BROWSER_LOGIN["password"] not in html
    assert "[redacted]" in html


@pytest.mark.parametrize("final_status", ["Success", "Failed"])
@pytest.mark.parametrize(
    "navigation",
    [
        "stay",
        "later_cell",
        "other_notebook",
        "unavailable",
        "frontend_error",
        "command_error",
    ],
)
def test_publication_waits_for_actual_receipt_and_updates_its_original_panel(
    tmp_path, monkeypatch, display_log, final_status, navigation
):
    import sys

    sys.path.insert(0, str(ROOT / "localzone/app"))
    import idp_publish as publisher

    path = tmp_path / "Lab 1 - Publication.ipynb"
    cells = make_notebook(path, ["publish_control()", "later_step()"])
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    feedback._start(cells[0])
    shell = SimpleNamespace(_idp_feedback=feedback)
    monkeypatch.setattr("IPython.get_ipython", lambda: shell)
    login_requests = []

    def load_browser_login(target):
        login_requests.append(target)
        return BROWSER_LOGIN.copy()

    monkeypatch.setattr(publisher, "load_browser_login", load_browser_login)
    preparations = []

    def prepare(*args):
        assert len(publications) > len(preparations)
        assert not commands, "Prepare the cycle before advancing notebook focus"
        preparations.append(args)
        return {"cycle_id": "c" * 32, "restarted": True}

    monkeypatch.setattr(publisher, "prepare_deployed_workflow", prepare)
    controls = []
    from IPython.display import display as display_panel

    def display(*items, **kwargs):
        if kwargs:
            return display_panel(*items, **kwargs)
        controls.extend(items)

    monkeypatch.setattr("IPython.display.display", display)
    commands = []
    sessions = SimpleNamespace(current_session={"id": "publication-notebook"})

    async def ready():
        if navigation == "unavailable":
            raise TimeoutError

    def execute(command):
        if navigation == "command_error":
            raise RuntimeError("Frontend disconnected")
        commands.append(command)

    frontends = []

    def new_frontend():
        if navigation == "frontend_error":
            raise RuntimeError("Frontend unavailable")
        frontend = SimpleNamespace(
            ready=ready,
            sessions=sessions,
            commands=SimpleNamespace(execute=execute),
        )
        frontends.append(frontend)
        return frontend

    monkeypatch.setattr("ipylab.JupyterFrontEnd", new_frontend)
    publications = []

    def publish_release(*args, **kwargs):
        publications.append(kwargs)
        return {"command_id": "command-1"}

    monkeypatch.setattr(
        publisher,
        "publish_release",
        publish_release,
    )
    statuses = iter(["InProgress", final_status] * 2)
    target = {"domain": "example.cloudfront.net"}
    url = f"https://{target['domain']}/"
    monkeypatch.setattr(
        publisher,
        "verify_publication",
        lambda *args: {"status": next(statuses), "cloudfront_url": url},
    )
    original_sleep = asyncio.sleep

    async def pause(_):
        assert feedback.panels[cells[0].id]["state"] == "waiting"
        assert not status.value, "Publication must not display application access"
        assert not commands, "Pending publication must not advance the notebook"
        if navigation == "later_cell":
            feedback._start(cells[1])
        elif navigation == "other_notebook":
            sessions.current_session = {"id": "another-notebook"}
        await original_sleep(0)

    monkeypatch.setattr(publisher.asyncio, "sleep", pause)
    publisher.show_publish_control(ROOT, target, {})
    assert not frontends, "Create the bridge on click, not during cell rendering"
    assert feedback.panels[cells[0].id]["state"] == "action"
    button, status = controls
    assert not status.value

    async def run():
        button.click()
        assert button.disabled
        button.click()  # Ignore additional clicks while publication is pending.
        assert feedback.panels[cells[0].id]["state"] == "running"
        for _ in range(100):
            await original_sleep(0.002)
            if feedback.panels[cells[0].id]["state"] in ("success", "failed"):
                return
        raise AssertionError("Publication did not finish")

    asyncio.run(run())
    assert feedback.panels[cells[0].id]["state"] == (
        "success" if final_status == "Success" else "failed"
    )
    assert len(publications) == 1, "Publish even if navigation is unavailable"
    assert button.disabled is (final_status == "Success")
    rendered = status.value + "".join(html for record in display_log for html in record)
    assert url not in rendered and "Open application" not in rendered
    assert BROWSER_LOGIN["username"] not in rendered
    assert BROWSER_LOGIN["password"] not in rendered
    if final_status == "Success":
        assert not status.value
        assert len(login_requests) == 1
        assert len(preparations) == 1
        assert (
            "Earlier invoice workflow restarted"
            in feedback.panels[cells[0].id]["result"]
        )
        assert "Ready to plan" in feedback.panels[cells[0].id]["result"]
    else:
        assert not status.value
        assert not login_requests, "Only a successful publication may load credentials"
        assert not preparations
    if navigation == "later_cell":
        assert feedback.panels[cells[1].id]["state"] == "running"
    if final_status == "Success" and navigation != "stay":
        assert (
            "Select the following instructions" in feedback.panels[cells[0].id]["next"]
        )
        assert "Publication error" not in str(feedback.panels[cells[0].id]["details"])
    assert commands == (
        ["notebook:select-last-run-cell", "notebook:move-cursor-down"]
        if final_status == "Success" and navigation == "stay"
        else []
    )
    assert button.description == (
        "Retry failed publication" if final_status == "Failed" else "Publish to EC2"
    )
    if final_status == "Success":
        button.click()
        assert len(publications) == 1, "A successful control cannot publish again"
    if navigation == "stay":
        commands.clear()
        if final_status == "Success":
            feedback._start(cells[0])
            publisher.show_publish_control(ROOT, target, {})
            button, status = controls[-2:]  # Rerender a fresh publication control.
            assert not button.disabled
        asyncio.run(run())
        assert len(frontends) == 2 and frontends[0] is not frontends[1]
        assert len(publications) == 2
        assert publications[1]["retry_failed"] is (final_status == "Failed")
        assert feedback.panels[cells[0].id]["state"] == (
            "success" if final_status == "Success" else "failed"
        )
        assert button.disabled is (final_status == "Success")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.cloudfront.net/",
        "javascript:alert(1)",
        "https://another.cloudfront.net/",
    ],
)
@pytest.mark.parametrize("login_available", [True, False])
@pytest.mark.parametrize("preparation", ["ready", "busy", "failed"])
def test_publication_validates_assigned_url_without_showing_browser_access(
    monkeypatch, url, login_available, preparation
):
    sys.path.insert(0, str(ROOT / "localzone/app"))
    import idp_publish as publisher

    controls = []
    monkeypatch.setattr("IPython.get_ipython", lambda: None)
    monkeypatch.setattr(
        "IPython.display.display", lambda *items: controls.extend(items)
    )

    def unavailable_frontend():
        raise RuntimeError("Qualification frontend unavailable")

    monkeypatch.setattr("ipylab.JupyterFrontEnd", unavailable_frontend)
    monkeypatch.setattr(
        publisher, "publish_release", lambda *args, **kwargs: {"command_id": "test"}
    )
    monkeypatch.setattr(
        publisher,
        "verify_publication",
        lambda *args: {"status": "Success", "cloudfront_url": url},
    )

    def load_browser_login(target):
        if not login_available:
            raise RuntimeError("test credential retrieval failure")
        return BROWSER_LOGIN.copy()

    monkeypatch.setattr(publisher, "load_browser_login", load_browser_login)

    def prepare(*args):
        assert login_available and url == "https://example.cloudfront.net/"
        if preparation == "busy":
            from idp_agents.progress import ParticipantActionRequired

            raise ParticipantActionRequired(
                "Release activated. An agent is running. Wait for it to finish."
            )
        if preparation == "failed":
            raise ValueError("Workflow differs from the reviewed release")
        return {"cycle_id": "c" * 32, "restarted": False}

    monkeypatch.setattr(publisher, "prepare_deployed_workflow", prepare)
    publisher.show_publish_control(ROOT, {"domain": "example.cloudfront.net"}, {})
    button, status = controls
    assert "href=" not in status.value

    async def complete():
        button.click()
        for _ in range(100):
            await asyncio.sleep(0.002)
            if any(
                state in status.value
                for state in ("Success:", "Failed:", "Action required:")
            ):
                return
        raise AssertionError("Publication did not finish")

    asyncio.run(complete())
    assert url not in status.value and "Open application" not in status.value
    assert "href=" not in status.value
    assert BROWSER_LOGIN["username"] not in status.value
    assert BROWSER_LOGIN["password"] not in status.value
    if url == "https://example.cloudfront.net/":
        expected = (
            "Action required:"
            if not login_available or preparation == "busy"
            else "Failed:" if preparation == "failed" else "Success:"
        )
        assert expected in status.value
        assert button.disabled
        if login_available:
            if preparation == "busy":
                assert "An agent is running" in status.value
            elif preparation == "failed":
                assert "Invoice preparation failed" in status.value
                assert "Publication has already succeeded" in status.value
        else:
            assert (
                "Application login could not be retrieved (RuntimeError)"
                in status.value
            )
            assert "section 2.2" in status.value
        assert "test credential retrieval failure" not in status.value
    else:
        assert "Failed:" in status.value
        assert "href=" not in status.value and "Open application" not in status.value
        assert url not in status.value
        assert not button.disabled


def test_local_review_feedback_records_explicit_choice_and_preserves_other_cells(
    display_log,
):
    path = next((ROOT / "labs").glob("Lab 4*.ipynb"))
    book = nbformat.read(path, 4)
    cells = {cell.id: cell for cell in book.cells if cell.cell_type == "code"}
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    feedback._start(cells["lab4-connect-review"])
    feedback._start(cells["lab4-live-diagnosis"])
    from idp_agents import lab4_support as recovery

    decision = {
        "status": "approved",
        "rationale": "Checked the proposed correction.",
        "reviewer_authenticated": False,
    }
    button = SimpleNamespace(disabled=False)
    review_status = SimpleNamespace(value="")
    scope = {
        "lab_feedback": feedback,
        "observe": feedback.observe,
        "ParticipantActionRequired": RuntimeError,
        "recovery": recovery,
    }
    # Execute the fixed repository-owned callback cell, not participant input.
    exec(cells["lab4-review-callback"].source, scope)  # nosec B102

    def reject():
        raise ValueError("A rationale is required")

    scope["review_callback"](button, save_decision=reject, review_status=review_status)
    assert not button.disabled
    assert feedback.panels["lab4-connect-review"]["state"] == "action"
    assert "Decision not recorded" in review_status.value
    assert "A rationale is required" in review_status.value
    assert "<h3" in review_status.value and "Next step" in review_status.value
    assert "Action required:" not in review_status.value
    scope["review_callback"](
        button, save_decision=lambda: decision, review_status=review_status
    )
    assert button.disabled
    assert feedback.panels["lab4-connect-review"]["state"] == "success"
    html = display_log[0][-1]
    assert "Approval recorded" in html and "One execution permitted" in html
    assert "Independent operator authentication" in html and "Not performed" in html
    assert "Next step" in html and "Run the decision gate" in html
    assert "Approval recorded" in review_status.value
    assert "<h3" in review_status.value and "Next step" in review_status.value
    decision = {**decision, "status": "denied", "rationale": "Insufficient clarity."}
    scope["review_callback"](
        button, save_decision=lambda: decision, review_status=review_status
    )
    assert feedback.panels["lab4-connect-review"]["state"] == "action"
    assert feedback.panels["lab4-live-diagnosis"]["state"] == "running"
    html = display_log[0][-1]
    assert "Denial recorded" in html and "Correction blocked" in html
    assert "Stop this correction attempt" in html
    assert "Approval recorded" not in html
    assert "Denial recorded" in review_status.value
    assert "Action required:" not in review_status.value
    assert "Correction blocked" in review_status.value


def test_lab4_guided_tables_escape_evidence_and_keep_identifiers_collapsed(display_log):
    path = next((ROOT / "labs").glob("Lab 4*.ipynb"))
    book = nbformat.read(path, 4)
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    feedback._start(next(c for c in book.cells if c.id == "lab4-start-case"))
    feedback.observe_table(
        "Untrusted <text>",
        ("Observed text", "AWS_SESSION_TOKEN", "Measurement"),
        [("<script>alert(1)</script>", "private-value", None)],
    )
    feedback.observe("Technical details", {"Source SHA-256": "a" * 64})
    feedback.update("success", "File admitted.", "Inspect the original pages.")
    html = display_log[-1][-1]
    assert "What this means" in html and "Next step" in html
    assert "<caption" in html and "Untrusted &lt;text&gt;" in html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in html
    assert "<script>" not in html and "private-value" not in html
    assert "[redacted]" in html and "Not reported" in html
    assert "<details>" in html and "<details open" not in html
    assert "a" * 64 in html
    assert "Action required:" not in html
    for columns, rows in [
        (("Value", "Value"), [(1, 2)]),
        (("Value",), [(1, 2)]),
        (("Value",), [(1,)] * 103),
    ]:
        with pytest.raises(ValueError):
            feedback.observe_table("Invalid", columns, rows)


@pytest.mark.parametrize("route", ["human_review", "escalate"])
def test_diagnosis_output_displays_the_actual_proposal_without_substitution(
    display_log, route
):
    from idp_agents import lab4_support as recovery

    path = next((ROOT / "labs").glob("Lab 4*.ipynb"))
    book = nbformat.read(path, 4)
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    cell = next(c for c in book.cells if c.id == "lab4-validate-diagnosis")
    feedback._start(cell)
    scope = {}
    # Execute the fixed repository-owned schema cell.
    exec(
        next(c.source for c in book.cells if c.id == "lab4-diagnosis-contract"), scope
    )  # nosec B102
    diagnosis = scope["Diagnosis"](
        route=route,
        root_cause="Unverified <hypothesis> from reader observations.",
        page=1 if route == "human_review" else None,
        rotation_degrees=90 if route == "human_review" else None,
        contrast="none" if route == "human_review" else None,
        evidence_hash="a" * 64,
        reason="Deterministic presentation test, not a live inference claim.",
    )
    recovery.show_diagnosis(feedback, diagnosis, ["a" * 64])
    feedback.update("success", "Structure checked.", "Check execution eligibility.")
    html = display_log[-1][-1]
    assert "Unverified &lt;hypothesis&gt;" in html and "<hypothesis>" not in html
    assert "180 degrees" not in html and "Rotate page 2" not in html
    if route == "human_review":
        assert "90 degrees" in html and "No contrast correction" in html
        assert "Not yet checked against the supported procedure" in html
    else:
        assert (
            "Escalation requested" in html and "Agent-proposed correction" not in html
        )


@pytest.mark.parametrize(
    "usage",
    [None, {"prompt_tokens": None, "completion_tokens": 2, "total_tokens": None}],
)
def test_lab4_connection_does_not_invent_missing_metrics(display_log, usage):
    from idp_agents import lab4_support as recovery

    path = next((ROOT / "labs").glob("Lab 4*.ipynb"))
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    book = nbformat.read(path, 4)
    feedback._start(next(c for c in book.cells if c.id == "lab4-connection"))
    recovery.show_connection(
        feedback,
        {
            "model_id": "assigned-model",
            "response": "READY",
            "elapsed_seconds": 0.228,
            "http_requests": 2,
            "model_calls": 1,
            "token_usage": usage,
        },
    )
    feedback.update("success", "Connection verified.", "Admit the invoice.")
    html = display_log[-1][-1]
    assert "assigned-model" in html and "0.228 seconds" in html
    assert "Not reported" in html and ">None<" not in html and ">0<" not in html


@pytest.mark.parametrize(
    "status, instruction",
    [
        ("proposed", "choose Approve or Deny"),
        ("approved", "Run the decision gate"),
        ("denied", "Stop this correction attempt"),
        ("consumed", "Another execution is blocked"),
        ("verified", "Retain the recovery evidence"),
        ("failed", "Stop this failed attempt"),
    ],
)
def test_lab4_review_instructions_match_the_recorded_status(
    display_log, status, instruction
):
    from idp_agents import lab4_support as recovery

    path = next((ROOT / "labs").glob("Lab 4*.ipynb"))
    feedback = NotebookFeedback(SimpleNamespace(user_ns={}), path)
    book = nbformat.read(path, 4)
    cell = next(c for c in book.cells if c.id == "lab4-decision-gate")
    feedback._start(cell)
    decision = {"status": status, "rationale": "", "reviewer_authenticated": False}
    next_step = recovery.show_decision(feedback, decision)
    assert instruction in next_step
    if status != "approved":
        scope = {
            "recovery": SimpleNamespace(
                proposal_status=lambda *args: decision,
                show_decision=recovery.show_decision,
            ),
            "case": None,
            "proposal": None,
            "lab_feedback": feedback,
            "ParticipantActionRequired": ParticipantActionRequired,
        }
        with pytest.raises(ParticipantActionRequired):
            # The test selects fixed repository-owned Lab 4 exercise cells.
            exec(cell.source, scope)  # nosec B102
        feedback._after(
            SimpleNamespace(
                info=SimpleNamespace(
                    cell_id=cell.id, raw_cell=cell.source, silent=False
                ),
                error_before_exec=None,
                error_in_exec=ParticipantActionRequired("No unused approval."),
            )
        )
        html = display_log[-1][-1]
        assert instruction in html
        assert "Continue only after this check succeeds" not in html

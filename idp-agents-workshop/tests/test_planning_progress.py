"""Check progress rendering with observed event fixtures, without live-model claims."""

from types import SimpleNamespace

from idp_agents.progress import (
    model_preflight_report,
    planning_progress,
    tool_activity_report,
)


def test_tool_activity_distinguishes_cancellation_errors_and_success_without_text():
    events = [
        {"name": "<inspect>", "phase": "before", "blocked": True},
        {
            "name": "<inspect>",
            "phase": "after",
            "failed": False,
            "status": "error",
            "cancelled": True,
            "content": "private invoice text",
        },
        {
            "name": "inspect_invoice",
            "phase": "after",
            "failed": False,
            "status": "error",
        },
        {
            "name": "inspect_invoice",
            "phase": "after",
            "failed": True,
            "status": "error",
        },
        {
            "name": "inspect_invoice",
            "phase": "after",
            "failed": False,
            "status": "success",
            "cancelled": False,
        },
    ]
    html = tool_activity_report(events).data
    assert "<td>No</td><td>Cancelled</td>" in html
    assert "<td>No</td><td>Failed</td>" in html
    assert "<td>Yes</td><td>Failed</td>" in html
    assert "<td>No</td><td>Succeeded</td>" in html
    assert html.index("<td>Blocked</td>") < html.index("<td>Cancelled</td>")
    assert "&lt;inspect&gt;" in html and "<inspect>" not in html
    assert "private invoice text" not in html


def test_model_preflight_distinguishes_live_results_and_protects_display_content():
    connection = SimpleNamespace(
        model_id="Qwen/Qwen3.5-9B",
        base_url="http://10.0.128.10:8080/v1",
        token_file="/private/inference-token",
    )
    packages = {"strands-agents": "1.69.0", "pypdfium2": "5.13.0"}
    configured = model_preflight_report(connection, packages).data
    assert "Configuration loaded" in configured and "2 of 2 available" in configured
    assert connection.model_id in configured and connection.base_url in configured
    assert (
        "Ready to create" not in configured and "Live check results" not in configured
    )
    assert (
        "Checking the live service"
        in model_preflight_report(connection, packages, state="checking").data
    )
    assert (
        "Verification stopped"
        in model_preflight_report(connection, packages, state="failed").data
    )
    result = {
        "model_id": connection.model_id,
        "response": "<script>untrusted model text</script>",
        "http_requests": 2,
        "model_calls": 1,
        "elapsed_seconds": 0.394,
        "token_usage": {
            "prompt_tokens": 19,
            "completion_tokens": 2,
            "total_tokens": 21,
        },
    }
    verified = model_preflight_report(connection, packages, result=result).data
    for text in (
        "Ready to create the Strands agent",
        "Guard accepted the API key",
        "Workshop model listed by the guard",
        "0.394 s",
        "Prompt tokens",
        "Completion tokens",
        "Total tokens",
        "<td>19</td>",
        "<td>2</td>",
        "<td>21</td>",
        'aria-live="polite"',
    ):
        assert text in verified
    assert result["response"] not in verified
    assert "&lt;script&gt;untrusted model text&lt;/script&gt;" in verified
    assert connection.token_file not in verified
    result["token_usage"] = None
    assert (
        model_preflight_report(connection, packages, result=result).data.count(
            "Not reported"
        )
        == 3
    )
    packages["strands-agents"] = "not-installed"
    incomplete = model_preflight_report(connection, packages, result=result).data
    assert "Dependencies need attention" in incomplete and "Missing" in incomplete
    assert "Ready to create" not in incomplete


def test_progress_updates_one_display_and_escapes_untrusted_messages(monkeypatch):
    initial, updates = [], []

    def display(value, *, display_id):
        assert display_id is True
        initial.append(value.data)
        return SimpleNamespace(update=lambda value: updates.append(value.data))

    monkeypatch.setattr("IPython.display.display", display)
    notify = planning_progress()
    notify("Planning", "Generating a reading plan.", attempt=1, total=3)
    notify("Tool", "Started inspect_invoice")
    assert "Generating a reading plan." in updates[-1]
    assert "In progress" in updates[-1]
    notify("Validation", "<script>untrusted</script>", state="warning")
    notify("Refinement", "Sending validation feedback.")
    notify("Planning", "Generating a reading plan.", attempt=2, total=3)
    findings = [
        {
            "code": "SEMANTIC_ADVISORY",
            "severity": "info",
            "message": "<b>Branding is optional</b>",
            "evidence_ids": ["p01-ocr-001"],
        }
    ]
    attempts = [
        {"iteration": 0, "accepted": False, "feedback": "Missing printed evidence"},
        {"iteration": 1, "accepted": True, "finding_codes": ["SEMANTIC_ADVISORY"]},
    ]
    notify("Evaluation", "No blocking findings.", state="success", findings=findings)
    notify(
        "Ready",
        "Candidate ready for Lab 2.",
        state="success",
        attempts=attempts,
        summary={"Result": "Candidate", "Attempts used": "2 of 3"},
    )
    assert len(initial) == 1 and len(updates) == 7
    final = updates[-1]
    for text in (
        "Attempt 2 of 3",
        "Passed",
        "Failed",
        "2 of 3",
        "Candidate",
        "Evaluated findings",
        "p01-ocr-001",
        'scope="col"',
        'aria-live="polite"',
    ):
        assert text in final
    assert "<script>untrusted</script>" not in final
    assert "&lt;script&gt;untrusted&lt;/script&gt;" in final
    assert "<b>Branding is optional</b>" not in final
    assert "&lt;b&gt;Branding is optional&lt;/b&gt;" in final
    for _ in range(4):
        notify("Tool", "Observed tool activity", state="success")
    assert "Earlier activity" in updates[-1]
    notify("Stopped", "Workflow interrupted.", state="error")
    assert "Stopped" in updates[-1] and "Workflow interrupted." in updates[-1]
    assert "Plan summary" not in updates[-1]


def test_progress_accepts_tool_observations_and_extraction_attempts(monkeypatch):
    from idp_agents.lab1_support import report_tool_outcome

    updates = []
    monkeypatch.setattr(
        "IPython.display.display",
        lambda value, **kwargs: SimpleNamespace(
            update=lambda rendered: updates.append(rendered.data)
        ),
    )
    notify = planning_progress()
    event = SimpleNamespace(
        tool_use={"name": "inspect_invoice", "input": {}},
        exception=None,
        result={"status": "success"},
    )
    workspace = SimpleNamespace(
        evidence=SimpleNamespace(
            pages=[SimpleNamespace(page=1, regions=[SimpleNamespace(region_id="r1")])]
        )
    )
    report_tool_outcome(notify, event, workspace)
    assert "inspect_invoice: completed; 1 pages, 1 source regions" in updates[-1]
    notify("Proposal", "Reading decisions received.", plan={"private": "payload"})
    notify(
        "Candidates",
        "Source candidates ready.",
        candidates=[{"text": "private invoice text"}],
        line_items=[],
    )
    notify("Selected fields", "Candidate IDs received.", selection={"total_id": "r1"})
    notify(
        "Validation",
        "Source and financial checks passed.",
        state="success",
        validation={"private": "validation details"},
        attempts=[
            {"attempt": 1, "route": "correct", "feedback": "<missing source ID>"},
            {"attempt": 2, "route": "export", "feedback": ""},
        ],
    )
    assert "<td>1</td><td>Failed</td>" in updates[-1]
    assert "<td>2</td><td>Passed</td>" in updates[-1]
    assert "&lt;missing source ID&gt;" in updates[-1]
    assert "private invoice text" not in updates[-1]
    assert "private" not in updates[-1]
    assert "Checks passed" in updates[-1]

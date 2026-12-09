"""Notebook reports from observed model, planning and acceptance checks."""

from html import escape
from decimal import Decimal
import json
import re
from pathlib import Path
from pprint import pformat
from time import monotonic

_STYLE = (
    "<style>"
    ".idp-progress{background:#fff;color:#172b4d;border:1px solid #ccd5df;"
    "border-radius:8px;padding:16px;font:14px/1.5 system-ui,sans-serif}"
    ".idp-progress h3{margin:0 0 8px}.idp-progress table{width:100%;"
    "border-collapse:collapse;margin:10px 0}.idp-progress th,"
    ".idp-progress td{text-align:left;padding:8px;border-bottom:1px solid"
    " #dce2e9;vertical-align:top;overflow-wrap:anywhere}"
    ".idp-progress th{background:#f3f6f9;white-space:nowrap}"
    ".idp-progress summary{cursor:pointer}"
    "</style>"
)

_CELL_STATES = {
    "running": ("In progress", "#075fbd"),
    "success": ("Success", "#5b21b6"),
    "waiting": ("Waiting", "#075fbd"),
    "action": ("Action required", "#805400"),
    "failed": ("Failed", "#b42318"),
}


class ParticipantActionRequired(RuntimeError):
    """Pause verification until the participant completes a required action."""

    def __init__(self, message, *, application_url=None, application_login=None):
        super().__init__(message)
        self.application_url = application_url
        self.application_login = application_login


def _observation(value):
    """Render explicitly supplied observations without inspecting arbitrary objects."""
    if isinstance(value, dict):
        sensitive = {
            "api_key",
            "password",
            "secret",
            "token",
            "authorization",
            "aws_access_key_id",
            "aws_secret_access_key",
            "aws_session_token",
        }
        return {
            str(key): (
                "[redacted]" if str(key).lower() in sensitive else _observation(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        items = [_observation(item) for item in value]
        return tuple(items) if isinstance(value, tuple) else items
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, (Path, Decimal)):
        return str(value)
    return f"<{type(value).__name__}>"


def application_access_html(url, login=None):
    """Render the browser login of this stack only in explicitly requested access output."""
    if not isinstance(url, str) or not re.fullmatch(
        r"https://[a-z0-9]+\.cloudfront\.net/", url
    ):
        raise ValueError("Application access requires a verified CloudFront URL.")
    body = (
        f'<p><a href="{escape(url)}" target="_blank" rel="noopener noreferrer" '
        'style="color:#075fbd;text-decoration:underline;cursor:pointer">'
        f"Open application (new tab): {escape(url)}</a></p>"
    )
    if login is not None:
        if (
            not isinstance(login, dict)
            or set(login) != {"username", "password"}
            or any(
                not isinstance(login[name], str)
                or not re.fullmatch(f"[A-Za-z0-9]{{{length}}}", login[name])
                for name, length in (("username", 12), ("password", 32))
            )
        ):
            raise ValueError(
                "Application access requires the browser login of this stack."
            )
        body += (
            f'<p><strong>Username:</strong> <code>{escape(login["username"])}</code></p>'
            '<details aria-label="Application password">'
            '<summary style="cursor:pointer">Password: •••••••• (show)</summary>'
            f'<p><code>{escape(login["password"])}</code></p></details>'
        )
    return body


def cell_feedback_report(
    title,
    state,
    result,
    next_action,
    *,
    details=(),
    elapsed=None,
    application_url=None,
    application_login=None,
    guided=False,
    meaning=None,
):
    """Show one short colored status message followed by visible output."""
    from IPython.display import HTML

    if guided:
        return _guided_feedback_report(
            title,
            state,
            result,
            next_action,
            details,
            meaning,
            application_url,
            application_login,
        )
    label, color = _CELL_STATES[state]
    role = "alert" if state == "failed" else "status"
    body = (
        f'<div aria-label="{escape(title)}">'
        f'<p role="{role}" aria-live="polite" aria-atomic="true">'
        f'<strong style="color:#fff;background:{color};padding:2px 6px;'
        f'border-radius:3px">{label}:</strong> '
        f"{escape(result)} {escape(next_action)}</p>"
    )
    if details:
        output = []
        for name, value in details:
            observed = _observation(value)
            text = (
                pformat(observed, sort_dicts=False, width=88)
                if isinstance(observed, (dict, list, tuple))
                else str(observed)
            )
            output.append(f"{name}: {text}")
        body += (
            '<pre aria-label="Cell output" style="white-space:pre-wrap;overflow-wrap:anywhere;'
            'max-height:320px;overflow:auto">' + escape("\n".join(output)) + "</pre>"
        )
    if application_url is not None:
        body += application_access_html(application_url, application_login)
    return HTML(body + "</div>")


def _guided_feedback_report(
    title,
    state,
    result,
    next_action,
    details,
    meaning,
    application_url,
    application_login,
):
    """Present Lab 4 observations separately from acceptance and instructions."""
    from IPython.display import HTML

    label, color = _CELL_STATES[state]
    role = "alert" if state == "failed" else "status"
    body = (
        _STYLE
        + f'<section class="idp-progress" aria-label="{escape(title)}">'
        + f"<h3>{escape(title)}</h3>"
        + f'<p role="{role}" aria-live="polite"><strong style="color:#fff;'
        + f'background:{color};padding:2px 6px;border-radius:3px">{label}</strong>'
        + f" {escape(result)}</p>"
    )
    if meaning:
        body += f"<p><strong>What this means</strong><br>{escape(meaning)}</p>"
    rows, tables, technical = [], [], []
    for name, value in details:
        observed = _observation(value)
        is_table = isinstance(observed, dict) and set(observed) == {"columns", "rows"}
        if name.casefold().startswith("technical") or (
            isinstance(observed, (dict, list, tuple)) and not is_table
        ):
            technical.append(f"{name}: {pformat(observed, sort_dicts=False, width=88)}")
        elif is_table:
            values = [
                ["Not reported" if item is None else item for item in row]
                for row in observed["rows"]
            ]
            table = _table(observed["columns"], values)
            caption = f'<caption style="text-align:left;font-weight:600">{escape(name)}</caption>'
            tables.append(table.replace("<table>", "<table>" + caption, 1))
        else:
            rows.append((name, "Not reported" if observed is None else observed))
    if rows:
        body += _table(("Observation", "Result"), rows)
    body += "".join(tables)
    if technical:
        body += (
            "<details><summary>Technical details and source identifiers</summary>"
            '<pre style="white-space:pre-wrap;overflow-wrap:anywhere;'
            'max-height:320px;overflow:auto">'
            + escape("\n\n".join(technical))
            + "</pre></details>"
        )
    if next_action:
        body += f"<p><strong>Next step</strong><br>{escape(next_action)}</p>"
    if application_url is not None:
        body += application_access_html(application_url, application_login)
    return HTML(body + "</section>")


class NotebookFeedback:
    """Observe native cell execution; never execute cells or change their results."""

    def __init__(self, shell, notebook):
        self.shell = shell
        document = json.loads(notebook.read_text(encoding="utf-8"))
        self.positions = {c["id"]: i for i, c in enumerate(document["cells"])}
        if len(self.positions) != len(document["cells"]):
            raise ValueError("Notebook cell identifiers must be unique")
        # Added participant cells use the existing generic feedback handler.
        self.cells = [
            c
            for c in document["cells"]
            if c["cell_type"] == "code" and "idp_feedback" in c["metadata"]
        ]
        if not self.cells:
            raise ValueError("Notebook has no guided workshop cells")
        self.by_id = {c["id"]: c for c in self.cells}
        self.numbers = {c["id"]: index + 1 for index, c in enumerate(self.cells)}
        self.by_source = {self._source(c["source"]): c for c in self.cells}
        self.panels = {}
        self.current_id = None
        self.lab = document["metadata"]["idp_agents"]["lab"]
        for cell in self.cells:
            metadata = cell["metadata"]["idp_feedback"]
            for field in ("title", "result", "next", "failure"):
                if (
                    not isinstance(metadata.get(field), str)
                    or not metadata[field].strip()
                ):
                    raise ValueError(f"Cell {cell['id']} has no {field} guidance")
            if metadata.get("state", "success") not in _CELL_STATES:
                raise ValueError("Unsupported cell completion state")

    @staticmethod
    def _source(source):
        return ("".join(source) if isinstance(source, list) else source).strip()

    def _cell(self, info):
        cell_id = getattr(info, "cell_id", None)
        if cell_id in self.by_id:
            return self.by_id[cell_id]
        return self.by_source.get(self._source(info.raw_cell))

    def _start(self, cell):
        from IPython.display import display

        if cell is None:
            cell = {
                "id": "additional-cell",
                "metadata": {
                    "idp_feedback": {
                        "title": "Additional participant code",
                        "result": "Cell completed.",
                        "next": "Inspect the result before continuing.",
                        "failure": "Resolve the error below before continuing.",
                    }
                },
            }
        self.current_id = cell["id"]
        metadata = cell["metadata"]["idp_feedback"]
        number = (
            f"{self.numbers[cell['id']]} of {len(self.cells)}"
            if cell["id"] in self.numbers
            else "additional"
        )
        panel = {
            "metadata": metadata,
            "title": f"Lab {self.lab} · Step {number} · {metadata['title']}",
            "details": [],
            "state": "running",
            "result": "Please wait.",
            "next": "",
            "manual": False,
        }
        self.panels[self.current_id] = panel
        panel["handle"] = display(self._report(panel), display_id=True)

    def _report(self, panel):
        return cell_feedback_report(
            panel["title"],
            panel["state"],
            panel["result"],
            panel["next"],
            details=panel["details"],
            application_url=panel.get("application_url"),
            application_login=panel.get("application_login"),
            guided=self.lab == 4,
            meaning=panel["metadata"].get("meaning"),
        )

    def _before(self, info):
        if not info.silent:
            self._start(self._cell(info))

    def _after(self, execution):
        if execution.info.silent:
            return
        cell = self._cell(execution.info)
        cell_id = cell["id"] if cell else "additional-cell"
        if cell_id != self.current_id:
            self._start(cell)
        panel = self.panels[cell_id]
        metadata = panel["metadata"]
        error = execution.error_before_exec or execution.error_in_exec
        if isinstance(error, ParticipantActionRequired):
            panel["application_url"] = error.application_url
            panel["application_login"] = error.application_login
            next_step = "Continue only after this check succeeds."
            if self.lab == 4:
                next_step = panel["next"] if panel["manual"] else metadata["failure"]
            self.update("action", str(error), next_step)
        elif error is not None:
            panel["details"].append(("Error type", type(error).__name__))
            self.update(
                "failed", "Execution stopped with an error.", metadata["failure"]
            )
        elif not panel["manual"]:
            outcome = self._outcome(metadata)
            self.update(
                outcome.get("state", metadata.get("state", "success")),
                outcome.get("result", metadata["result"]),
                outcome.get("next", metadata["next"]),
            )
        else:
            panel["handle"].update(self._report(panel))

    def _outcome(self, metadata):
        """Read declared result fields only; metadata contains no executable expressions."""
        rule = metadata.get("outcome")
        if not rule:
            return {}
        value = self.shell.user_ns.get(rule["variable"])
        for field in rule.get("path", []):
            value = (
                value.get(field)
                if isinstance(value, dict)
                else getattr(value, field, None)
            )
        if value is None:
            key = "unknown"
        elif rule.get("kind") == "findings":
            blocked = any(
                getattr(finding, "severity", None) in ("warning", "blocker")
                for finding in (value or [])
            )
            key = "blocked" if blocked else "clear"
        elif rule.get("kind") == "nonempty":
            key = "blocked" if value else "clear"
        elif rule.get("kind") == "packages":
            key = "blocked" if "not-installed" in value.values() else "clear"
        else:
            key = str(value) if isinstance(value, (str, bool)) else "unknown"
        return rule["states"].get(
            key,
            {
                "state": "action",
                "result": "The result needs inspection.",
                "next": "Inspect the output before continuing.",
            },
        )

    def observe(
        self, *values, sep=" ", end="\n", flush=False, cell_id=None, reset=False
    ):
        """Replace raw print output with structured, escaped observations."""
        panel = self.panels[cell_id or self.current_id]
        if reset:
            panel["details"].clear()
        if not values:
            return
        label = (
            values[0].rstrip(":")
            if len(values) > 1 and isinstance(values[0], str)
            else "Observation"
        )
        data = (
            values[1]
            if len(values) == 2
            else list(values[1:]) if len(values) > 2 else values[0]
        )
        panel["details"].append((label, data))

    def update(self, state, result, next_action=None, *, cell_id=None):
        """Update the originating cell when an interactive callback reports an outcome."""
        if state not in _CELL_STATES:
            raise ValueError("Unsupported feedback state")
        panel = self.panels[cell_id or self.current_id]
        panel.update(
            state=state,
            result=result,
            next=next_action or panel["metadata"]["next"],
            manual=True,
        )
        panel["handle"].update(self._report(panel))

    def observe_table(self, title, columns, rows, *, cell_id=None, reset=False):
        """Record bounded, escaped observations with named columns."""
        columns, rows = list(columns), list(rows)
        if (
            not 1 <= len(columns) <= 8
            or len(rows) > 102
            or any(not isinstance(name, str) or not name for name in columns)
            or len(set(columns)) != len(columns)
            or any(len(row) != len(columns) for row in rows)
        ):
            raise ValueError("Expected a bounded table with matching named columns.")
        rows = [
            list(_observation(dict(zip(columns, row, strict=True))).values())
            for row in rows
        ]
        self.observe(
            title, {"columns": columns, "rows": rows}, cell_id=cell_id, reset=reset
        )


def enable_notebook_feedback(lab):
    """Register native hooks for the cell that enables feedback and later cells."""
    from IPython import get_ipython

    shell = get_ipython()
    if shell is None:
        raise RuntimeError("Notebook feedback requires the Jupyter kernel")
    if lab not in (1, 2, 3, 4):
        raise ValueError("Expected one of the four workshop labs")
    paths = list(Path.cwd().glob(f"Lab {lab}*.ipynb"))
    if len(paths) != 1:
        raise ValueError(
            "Open the canonical participant notebook from the labs directory"
        )
    previous = getattr(shell, "_idp_feedback", None)
    if previous is not None:
        shell.events.unregister("pre_run_cell", previous._before)
        shell.events.unregister("post_run_cell", previous._after)
    feedback = NotebookFeedback(shell, paths[0])
    shell._idp_feedback = feedback
    shell.events.register("pre_run_cell", feedback._before)
    shell.events.register("post_run_cell", feedback._after)
    # Keep expected actions paused without publishing an error traceback.
    shell.set_custom_exc(
        (ParticipantActionRequired,),
        lambda shell, etype, value, tb, tb_offset=None: [],
    )
    # Installation can precede feedback. Start the panel for its enabling cell.
    first = next(
        (
            c
            for c in feedback.cells
            if f"enable_notebook_feedback({lab})" in feedback._source(c["source"])
        ),
        feedback.cells[0],
    )
    if (
        previous is not None
        and previous.lab == lab
        and previous.current_id == first["id"]
    ):
        feedback.panels = previous.panels
        feedback.current_id = first["id"]
        feedback.panels[first["id"]]["metadata"] = first["metadata"]["idp_feedback"]
    else:
        feedback._start(first)
    return feedback


def _table(headers, rows):
    heading = "".join(f'<th scope="col">{escape(str(x))}</th>' for x in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>"
        for row in rows
    )
    return f"<table><thead><tr>{heading}</tr></thead><tbody>{body}</tbody></table>"


def deployment_target_report(target, placement):
    """Display selected observations after the independent EC2 placement check."""
    from IPython.display import HTML

    return HTML(
        '<section class="idp-progress" aria-label="Application instance">'
        f"{_STYLE}<h3>Application instance</h3>"
        "<p>Placement verified: the application instance of this stack is running in the "
        "Los Angeles Local Zone.</p>"
        + _table(
            ("Detail", "Observed value"),
            [
                ("EC2 instance", placement["instance_id"]),
                ("AWS Region", target["region"]),
                ("Local Zone", placement["zone"]),
                ("Instance state", placement["state"].capitalize()),
            ],
        )
        + "<p>Continue to archive verification.</p></section>"
    )


def deployment_access_report(publication, login, remote):
    """Show the verified link and the explicitly requested workshop browser login."""
    from IPython.display import HTML

    url = publication["cloudfront_url"]
    if publication["status"] != "Success" or not re.fullmatch(
        r"https://[a-z0-9]+\.cloudfront\.net/", url
    ):
        raise ValueError("Application access requires a verified CloudFront URL.")
    body = (
        '<section class="idp-progress" aria-label="Application access">'
        f"{_STYLE}<h3>Application access</h3>"
        + application_access_html(url, login)
        + _table(
            ("Access details", "Value"),
            [
                ("Verified release SHA-256", remote["release_sha256"]),
            ],
        )
        + "<p>Sign in using the username and password above. "
        "Run the supplied invoice agent to exercise live inference and validation."
        "</p></section>"
    )
    return HTML(body)


def ocr_probe_report(page, probes_used, probe_limit):
    """Display page observations separately from probe usage and validation."""
    from IPython.display import HTML

    text = "\n".join(region["text"] for region in page["regions"])
    preview = text[:320] + ("…" if len(text) > 320 else "")
    truncation = (
        f"<p>Showing the first 320 of {len(text)} characters.</p>"
        if len(text) > 320
        else ""
    )
    return HTML(
        _STYLE + '<section class="idp-progress" aria-label="OCR probe results">'
        f"<h3>Page {escape(str(page['page']))} OCR observations</h3>"
        + _table(
            ("Measurement", "Observed result"),
            [
                ("Page", page["page"]),
                ("Detected regions", len(page["regions"])),
                ("Page probes used", f"{probes_used} of {probe_limit}"),
            ],
        )
        + "<h4>Recognized text preview</h4>"
        + truncation
        + '<pre style="white-space:pre-wrap;overflow-wrap:anywhere">'
        + escape(preview or "No text observations returned.")
        + "</pre><p>Compare these observations with the source invoice "
        "before using them as fields.</p></section>"
    )


def tool_activity_report(events, *, skill_active=None):
    """Show hook observations in execution order without interpreting tool text."""
    from IPython.display import HTML

    body = (
        _STYLE + '<section class="idp-progress" aria-label="Agent tool activity">'
        "<h3>Agent tool activity</h3>"
    )
    if skill_active is not None:
        body += _table(
            ("Check", "Observed result"),
            [("PDF skill active", "Yes" if skill_active else "No")],
        )
    rows = []
    for index, event in enumerate(events, 1):
        phase = event.get("phase", event.get("event"))
        requested = phase in ("before", "requested")
        outcome = "Pending" if requested else "Not recorded"
        if event.get("blocked"):
            outcome = "Blocked"
        elif event.get("cancelled"):
            outcome = "Cancelled"
        elif event.get("failed") or event.get("status") == "error":
            outcome = "Failed"
        elif event.get("status") == "success":
            outcome = "Succeeded"
        rows.append(
            (
                index,
                event.get("name", event.get("tool")),
                "Requested" if requested else "Returned",
                (
                    ("Yes" if event["failed"] else "No")
                    if "failed" in event
                    else "Not applicable"
                ),
                outcome,
            )
        )
    return HTML(
        body
        + _table(("Order", "Tool", "Event", "Exception", "Outcome"), rows)
        + "</section>"
    )


def model_preflight_report(connection, packages, *, result=None, state="configured"):
    """Show local settings and the shared helper's observed live check."""
    from IPython.display import HTML

    missing = [name for name, version in packages.items() if version == "not-installed"]
    statuses = {
        "configured": (
            "Configuration loaded",
            "#075fbd",
            "Run the live check to confirm that the workshop model responds.",
        ),
        "checking": (
            "Checking the live service",
            "#075fbd",
            "Checking the guard, listing the workshop model and requesting a short response.",
        ),
        "failed": (
            "Verification stopped",
            "#b42318",
            "Resolve the error below, then rerun the live check.",
        ),
    }
    title, color, detail = statuses[state]
    if result is not None:
        title, color = "Ready to create the Strands agent", "#5b21b6"
        detail = "The workshop model responded through the inference guard."
    if missing and state != "failed":
        title, color = "Dependencies need attention", "#805400"
        detail = "Install the missing packages before constructing the Strands agent."
    body = (
        '<section class="idp-progress idp-preflight" aria-label="Model preflight">'
        f"{_STYLE}<style>"
        ".idp-preflight pre{white-space:pre-wrap;overflow-wrap:anywhere;"
        "background:#f3f6f9;padding:12px;border-radius:6px}"
        ".idp-preflight h4{margin:18px 0 8px}"
        "</style><h3>Model configuration and live verification</h3>"
        f'<p role="status" aria-live="polite"><strong style="color:{color}">'
        f"{title}</strong><br>{detail}</p>"
        + _table(
            ("Configuration", "Value"),
            [
                ("Model", connection.model_id),
                ("Inference endpoint", connection.base_url),
            ],
        )
        + "<details><summary>Installed dependencies "
        f"({len(packages) - len(missing)} of {len(packages)} available)</summary>"
        + _table(
            ("Package", "Installed version", "Availability"),
            [
                (
                    name,
                    version,
                    "Missing" if version == "not-installed" else "Available",
                )
                for name, version in packages.items()
            ],
        )
        + "</details>"
    )
    if result is not None:
        body += "<h4>Live check results</h4>" + _table(
            ("Check or measurement", "Observed result"),
            [
                ("Guard accepted the API key", "Passed"),
                ("Workshop model listed by the guard", "Passed"),
                ("Text generation", "Completed"),
                ("HTTP requests", result["http_requests"]),
                ("Model calls", result["model_calls"]),
                ("Elapsed time", f"{result['elapsed_seconds']:.3f} s"),
            ],
        )
        usage = result.get("token_usage") or {}
        body += "<h4>Token usage for this check</h4>" + _table(
            ("Prompt tokens", "Completion tokens", "Total tokens"),
            [
                [
                    usage.get(key) if usage.get(key) is not None else "Not reported"
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens")
                ]
            ],
        )
        body += (
            "<h4>Model response</h4>"
            f"<pre>{escape(str(result['response']))}</pre>"
            "<p>This preflight uses one short text generation. "
            "The Strands agent workflow starts in the following exercises.</p>"
        )
    return HTML(body + "</section>")


def _panel(current, events):
    colors = {
        "idle": "#425466",
        "running": "#075fbd",
        "success": "#5b21b6",
        "warning": "#805400",
        "error": "#b42318",
    }
    labels = {
        "idle": "Ready to run",
        "running": "Running",
        "success": "Checks passed",
        "warning": "Refinement needed",
        "error": "Stopped",
    }
    status = current["state"]
    attempt = (
        f'Attempt {current["attempt"]} of {current["total"]}'
        if current["attempt"]
        else "Planning has not started"
    )
    header = (
        '<section class="idp-progress" aria-label="Invoice planning progress">'
        f"{_STYLE}<h3>Invoice planning</h3>"
        f'<p role="status" aria-live="polite" aria-atomic="true">'
        f'<strong style="color:{colors[status]}">{labels[status]}</strong>'
        f" · {escape(attempt)} · Last update at {current['elapsed']:.1f} s<br>"
        f"{escape(current['detail'])}</p>"
    )
    if current["summary"]:
        summary = current["summary"]
        header += _table(("Plan summary", "Observed result"), summary.items())
    if current["attempts"]:
        header += _table(
            ("Attempt", "Check result", "Feedback"),
            [
                (
                    a["iteration"] + 1 if "iteration" in a else a["attempt"],
                    (
                        "Passed"
                        if a.get("accepted", a.get("route") == "export")
                        else "Failed"
                    ),
                    a.get("feedback")
                    or ", ".join(sorted(set(a.get("finding_codes", []))))
                    or "No blocking findings",
                )
                for a in current["attempts"]
            ],
        )
    rows = [
        (
            f'{event["attempt"] or "—"}',
            event["stage"],
            event["detail"],
            {
                "idle": "Ready",
                "running": "In progress",
                "success": "Completed",
                "warning": "Needs attention",
                "error": "Stopped",
            }[event["state"]],
            f'{event["elapsed"]:.1f} s',
        )
        for event in events
    ]
    header += (
        '<div style="overflow-x:auto">'
        + _table(("Attempt", "Stage", "What happened", "Outcome", "Elapsed"), rows[-8:])
        + "</div>"
    )
    if len(rows) > 8:
        header += "<details><summary>Earlier activity</summary>"
        header += (
            _table(
                ("Attempt", "Stage", "What happened", "Outcome", "Elapsed"), rows[:-8]
            )
            + "</details>"
        )
    if current["findings"]:
        header += (
            "<details><summary>Evaluated findings</summary>"
            + _table(
                ("Severity", "Finding", "Source regions", "Explanation"),
                [
                    (
                        f["severity"],
                        f["code"],
                        ", ".join(f["evidence_ids"]),
                        f["message"],
                    )
                    for f in current["findings"]
                ],
            )
            + "</details>"
        )
    return header + "</section>"


def planning_progress():
    """Create one updating Jupyter display; return the optional workflow callback."""
    from IPython.display import HTML, display

    started = monotonic()
    current = dict(
        attempt=0,
        total=3,
        elapsed=0.0,
        detail="Run the live planning workflow.",
        state="idle",
        summary=None,
        findings=[],
        attempts=[],
    )
    events = []
    handle = display(HTML(_panel(current, events)), display_id=True)

    def notify(
        stage,
        detail,
        *,
        state="running",
        attempt=None,
        total=None,
        summary=None,
        findings=None,
        attempts=None,
        **context,
    ):
        # The compact notebook panel uses summaries, not full workflow payloads.
        if state not in {"idle", "running", "success", "warning", "error"}:
            raise ValueError("Unsupported progress state")
        if attempt is not None:
            current["attempt"] = attempt
        if total is not None:
            current["total"] = total
        current["elapsed"] = monotonic() - started
        if stage != "Tool":
            current.update(detail=detail, state=state)
            if state == "error":
                current["summary"] = None
        if summary is not None:
            current["summary"] = summary
        if findings is not None:
            current["findings"] = findings
        if attempts is not None:
            current["attempts"] = attempts
        events.append(
            {
                "attempt": current["attempt"],
                "stage": stage,
                "detail": detail,
                "state": state,
                "elapsed": current["elapsed"],
            }
        )
        handle.update(HTML(_panel(current, events)))

    return notify


def plan_acceptance_report(plan, evidence, findings, *, checkpoint=None):
    """Render assessment or a verified checkpoint; acceptance stays in the notebook."""
    from IPython.display import HTML

    blocking = sum(f.severity in ("warning", "blocker") for f in findings)
    advisory = sum(f.severity == "info" for f in findings)
    if checkpoint is not None and (plan.status != "validated" or blocking):
        raise ValueError("A successful report requires a validated, unblocked plan")
    if checkpoint is not None:
        outcome, color = "Validated reading plan", "#5b21b6"
        detail = "The saved plan is ready for field extraction."
    elif blocking:
        outcome, color = "Acceptance blocked", "#b42318"
        detail = (
            "The acceptance check will stop and save an incident for Lab 4. "
            "Additional evidence is needed before this plan can be validated."
        )
    else:
        outcome, color = "Ready for acceptance checks", "#075fbd"
        detail = (
            "No blocking findings remain. Run the acceptance cell to save the plan."
        )
    metrics = "".join(
        f'<div class="metric"><strong>{value}</strong><span>{label}</span></div>'
        for value, label in (
            (blocking, "Blocking findings"),
            (advisory, "Advisory observations"),
            (len(evidence.pages), "Pages assessed"),
        )
    )
    summary = [
        ("Document", evidence.source_name),
        ("Plan ID", plan.plan_id),
        ("Plan status", plan.status),
        (
            "Page readers",
            ", ".join(f"Page {s.page}: {s.method}" for s in plan.strategies),
        ),
        ("Source regions", sum(len(p.regions) for p in evidence.pages)),
        (
            "Region decisions",
            ", ".join(
                f"{sum(d.decision == choice for d in plan.decisions)} {choice}"
                for choice in ("extract", "exclude", "review")
            ),
        ),
    ]
    if checkpoint is not None:
        summary.append(("Saved checkpoint", checkpoint))
    body = (
        '<section class="idp-progress idp-acceptance" aria-label="Plan acceptance">'
        f"{_STYLE}<style>"
        ".idp-acceptance .metrics{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}"
        ".idp-acceptance .metric{flex:1;min-width:130px;background:#f3f6f9;"
        "border-radius:6px;padding:12px}.idp-acceptance .metric strong{display:block;"
        "font-size:24px}.idp-acceptance .metric span{display:block}"
        ".idp-acceptance h4{margin:18px 0 8px}"
        ".idp-acceptance .findings td:nth-child(-n+3){white-space:nowrap}"
        "</style><h3>Reading plan acceptance</h3>"
        f'<p role="status"><strong style="color:{color}">{outcome}</strong><br>'
        f'{escape(detail)}</p><div class="metrics">{metrics}</div>'
        + _table(("Plan details", "Observed result"), summary)
        + "<p>Region decisions describe how each source region will be handled. "
        "Field extraction builds candidates from regions marked extract. These decisions "
        "are separate from the overall plan status.</p>"
        "<h4>Findings and their effect</h4>"
        "<p>Advisory observations (info) are retained for traceability. "
        "Blocking findings (warning or blocker) prevent acceptance.</p>"
    )
    if findings:
        body += (
            '<div class="findings" style="overflow-x:auto">'
            + _table(
                ("Effect", "Severity", "Finding", "Explanation", "Source regions"),
                [
                    (
                        "Advisory" if f.severity == "info" else "Blocking",
                        f.severity,
                        f.code,
                        f.message,
                        ", ".join(f.evidence_ids) or "Not specified",
                    )
                    for f in findings
                ],
            )
            + "</div>"
        )
    else:
        body += "<p>No findings were reported.</p>"
    body += (
        "<p>These checks validate the reading plan. Field extraction validates the extracted "
        "invoice fields and financial totals.</p></section>"
    )
    return HTML(body)

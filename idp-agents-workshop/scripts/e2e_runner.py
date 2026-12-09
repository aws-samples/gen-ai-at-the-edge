"""Execute the participant notebooks live, cell by cell, on fresh workshop kernels.

Usage, inside the JupyterLab space: python e2e_runner.py ~/idp-agents-workshop [0,1,2,3,4]
Lab 0 is the Getting started notebook. Each notebook runs on a new kernel of the
stack's idp-agents kernelspec, exactly as a participant opens it. The steps a participant
performs by hand (publish click, application runs, review decision) are sent as
silent requests, so the notebook's own feedback hooks and state are untouched.
The report keeps cell status, feedback panels and error text, never display output.
"""

import ast
import asyncio
import hashlib
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient

ROOT = Path(sys.argv[1]).resolve()
LABS = (
    [int(n) for n in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0, 1, 2, 3, 4]
)
REPORT = ROOT.parent / "execution-report.json"
record = {
    "started_at": datetime.now(timezone.utc).isoformat(),
    "workspace": str(ROOT),
    "labs": LABS,
    "notebooks": [],
    "operator_actions": [],
    "status": "running",
}

PUBLISH = """
import asyncio as _aio, ipywidgets as _iw
from ipywidgets.widgets import widget as _wm
_b = [w for w in _wm._instances.values()
      if isinstance(w, _iw.Button) and w.description == "Publish to EC2"]
assert len(_b) == 1, f"{len(_b)} publish buttons"
_b[0].click()
_t = [t for t in _aio.all_tasks()
      if "show_publish_control" in getattr(t.get_coro(), "__qualname__", "")]
assert len(_t) == 1, f"{len(_t)} publication tasks"
await _aio.wait_for(_t[0], 420)
_e2e = {"button_disabled": _b[0].disabled}
"""
APP_RUN = """
import asyncio as _aio, time as _time, httpx as _httpx
async def _e2e_app_run(action):
    login = await _aio.to_thread(publisher.load_browser_login, target)
    url = f"https://{target['domain']}/"
    auth = _httpx.BasicAuth(login["username"], login["password"])
    async with _httpx.AsyncClient(auth=auth, timeout=15, trust_env=False) as client:
        workflow = (await client.get(url + "api/workflow")).json()
        started = await client.post(
            url + "api/run",
            headers={"Origin": url.rstrip("/")},
            json={"action": action, "cycle_id": workflow["cycle_id"]},
        )
        assert started.status_code == 202, f"start returned {started.status_code}: {started.text[:300]}"
        deadline = _time.monotonic() + 330
        while True:
            run = (await client.get(url + "api/run")).json()
            if run.get("status") != "running":
                break
            assert _time.monotonic() < deadline, "application run did not finish"
            await _aio.sleep(2)
        after = (await client.get(url + "api/workflow")).json()
    out = {k: run.get(k) for k in ("status", "operation", "run_id", "failure_code", "cycle_id")}
    out["available_before"] = workflow.get("available_actions")
    out["available_after"] = after.get("available_actions")
    out["message_after"] = after.get("message")
    out["events"] = [str(e.get("detail"))[:160] for e in run.get("events", [])]
    return out
_e2e = await _e2e_app_run(%r)
"""
REVIEW = """
choice.value = "approve"
rationale.value = "End-to-end test. Page 2 is upside down. The proposal corrects a copy only."
submit.click()
_e2e = {"submit_disabled": submit.disabled, "review_status": review_status.value[:600]}
"""
# (lab, when, cell id) -> (label, silent code)
OPERATOR = {
    (3, "after", "lab3-publish-extraction"): ("click Publish to EC2", PUBLISH),
    (3, "before", "lab3-planning-run"): (
        "run planning in the application",
        APP_RUN % "planning",
    ),
    (3, "before", "lab3-extraction-run"): (
        "run extraction in the application",
        APP_RUN % "extraction",
    ),
    (4, "before", "lab4-decision-gate"): (
        "record an approval in the review panel",
        REVIEW,
    ),
}
PANEL = (
    "__import__('json').dumps((lambda f, i: None if f is None or i not in f.panels else "
    "{**{k: str(f.panels[i][k])[:400] for k in ('state', 'result', 'next')}, "
    "'details': [[str(a)[:80], str(b)[:400]] for a, b in f.panels[i]['details']]})"
    "(getattr(get_ipython(), '_idp_feedback', None), %r))"
)


def save():
    pending = REPORT.with_suffix(".pending")
    pending.write_text(json.dumps(record, indent=2) + "\n")
    pending.replace(REPORT)


def plain(text):
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


async def quiet(client, code, expression=None):
    """Run silently: no feedback hooks fire. Return the evaluated JSON expression."""
    msg_id = client.kc.execute(
        code, silent=True, user_expressions={"r": expression} if expression else {}
    )
    reply = (await client.async_wait_for_reply(msg_id))["content"]
    if reply["status"] != "ok":
        raise RuntimeError(
            f"{reply.get('ename')}: {plain(str(reply.get('evalue')))[:600]}"
        )
    if not expression:
        return None
    value = reply["user_expressions"]["r"]
    if value["status"] != "ok":
        raise RuntimeError(f"{value.get('ename')}: {str(value.get('evalue'))[:300]}")
    return json.loads(ast.literal_eval(value["data"]["text/plain"]))


async def operate(client, lab_number, when, identifier):
    action = OPERATOR.get((lab_number, when, identifier))
    if action is None:
        return
    entry = {"cell": identifier, "when": when, "action": action[0], "status": "running"}
    record["operator_actions"].append(entry)
    save()
    started = time.monotonic()
    try:
        entry["result"] = await quiet(
            client, action[1], "__import__('json').dumps(_e2e)"
        )
        entry["status"] = "done"
    except Exception as exc:
        entry["status"] = "failed"
        entry["error"] = str(exc)[:900]
        raise
    finally:
        entry["seconds"] = round(time.monotonic() - started, 1)
        save()


def outputs_summary(cell):
    summary = {
        "output_types": sorted({o["output_type"] for o in cell.get("outputs", [])})
    }
    for output in cell.get("outputs", []):
        if output["output_type"] == "stream":
            key = output["name"]
            summary[key] = (summary.get(key, "") + plain(output["text"]))[-700:]
        elif output["output_type"] == "error":
            summary["error"] = {
                "ename": output.get("ename"),
                "evalue": plain(str(output.get("evalue")))[:900],
                "traceback_tail": plain("\n".join(output.get("traceback", [])))[-1800:],
            }
    return summary


async def run_lab(path, lab_number):
    notebook = nbformat.read(path, as_version=4)
    original_cells = list(notebook.cells)
    lab = {
        "name": path.name,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "status": "running",
        "cells": [],
    }
    record["notebooks"].append(lab)
    save()
    manager = AsyncKernelManager(kernel_name="idp-agents")
    interpreter = manager.kernel_spec.argv[0]
    client = NotebookClient(
        notebook,
        km=manager,
        timeout=600,
        record_timing=True,
        store_widget_state=False,
        resources={"metadata": {"path": str(ROOT / "labs")}},
    )
    started = time.monotonic()
    first_code = next(i for i, c in enumerate(original_cells) if c.cell_type == "code")
    try:
        async with client.async_setup_kernel():
            await quiet(
                client,
                f"import sys\nassert sys.executable == {interpreter!r}",
            )
            for index, cell in enumerate(original_cells):
                if cell.cell_type != "code":
                    continue
                identifier = cell.get("id", str(index))
                await operate(client, lab_number, "before", identifier)
                result = {"index": index, "id": identifier, "status": "running"}
                lab["cells"].append(result)
                save()
                cell_started = time.monotonic()
                try:
                    await client.async_execute_cell(cell, index, store_history=False)
                    result["status"] = "passed"
                except Exception as exc:
                    result["status"] = "failed"
                    result["error_type"] = type(exc).__name__
                    raise
                finally:
                    result["seconds"] = round(time.monotonic() - cell_started, 3)
                    result.update(outputs_summary(cell))
                    try:
                        result["panel"] = await quiet(client, "", PANEL % identifier)
                    except Exception as exc:
                        result["panel_error"] = str(exc)[:300]
                    save()
                if index == first_code and lab_number == 1:
                    await quiet(
                        client,
                        "import idp_agents\n"
                        f"assert idp_agents.__file__.startswith({str(ROOT)!r}), idp_agents.__file__",
                    )
                await operate(client, lab_number, "after", identifier)
                if (lab_number, "after", identifier) in OPERATOR:
                    result["panel_after_operator"] = await quiet(
                        client, "", PANEL % identifier
                    )
                    save()
            lab["status"] = "passed"
    except Exception as exc:
        lab["status"] = "failed"
        lab["error_type"] = type(exc).__name__
        lab["error"] = plain(str(exc))[:900]
        record["status"] = "failed"
        raise
    finally:
        lab["seconds"] = round(time.monotonic() - started, 3)
        if manager.has_kernel:
            await manager.shutdown_kernel(now=True)
        save()


async def run():
    notebooks = sorted((ROOT / "labs").glob("Lab [1-4]*.ipynb"))
    for path in [
        ROOT / "labs/Getting started - Verify the environment.ipynb",
        *notebooks,
    ]:
        lab_number = int(path.name.split()[1]) if path.name.startswith("Lab") else 0
        if lab_number in LABS:
            await run_lab(path, lab_number)
    record["status"] = "passed"
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()


if __name__ == "__main__":
    if not (ROOT / "labs").is_dir():
        raise ValueError("Workspace is missing.")
    try:
        asyncio.run(run())
    except Exception as exc:
        record["finished_at"] = datetime.now(timezone.utc).isoformat()
        record.setdefault(
            "runner_error", f"{type(exc).__name__}: {plain(str(exc))[:900]}"
        )
        save()
        print("Run stopped. Read execution-report.json.")
        sys.exit(1)

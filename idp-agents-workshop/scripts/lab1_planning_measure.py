"""Measure the live Lab 1 planning step: attempts, rejections, finish reasons and tokens.

Usage, inside the JupyterLab space: python lab1_planning_measure.py ~/idp-agents-workshop [RUNS]
Runs Lab 1 on a fresh idp-agents kernel up to the live planning cell, then repeats that
cell RUNS times in total (default 20). Each model request's finish reason and token usage
are recorded by wrapping the OpenAI client inside the kernel. The report keeps counts,
attempt outcomes and validator feedback, which names region IDs only, never invoice text.
"""

import ast
import asyncio
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import nbformat
from jupyter_client import AsyncKernelManager
from nbclient import NotebookClient

ROOT = Path(sys.argv[1]).resolve()
RUNS = int(sys.argv[2]) if len(sys.argv) > 2 else 20
NOTEBOOK = ROOT / "labs/Lab 1 - Build Test and Package the Planning Agent.ipynb"
PLANNING_CELL = "lab1c0090"
REPORT = ROOT.parent / "lab1-planning-measure.json"

RECORD_CALLS = """
import time as _t, openai.resources.chat.completions as _occ
_MEASURE = []
if not hasattr(_occ.AsyncCompletions, "_measure_original"):
    _occ.AsyncCompletions._measure_original = _occ.AsyncCompletions.create
async def _measure_create(self, *args, **kwargs):
    first = str((kwargs.get("messages") or [{}])[0].get("content", ""))
    rec = {"role": "reviewer" if "You evaluate" in first else "planner",
           "messages": len(kwargs.get("messages") or []), "max_tokens": kwargs.get("max_tokens")}
    _MEASURE.append(rec)
    start = _t.monotonic()
    response = await _occ.AsyncCompletions._measure_original(self, *args, **kwargs)
    async def stream():
        async for chunk in response:
            if chunk.choices and chunk.choices[0].finish_reason:
                rec["finish"] = chunk.choices[0].finish_reason
            if getattr(chunk, "usage", None):
                rec["usage"] = {k: chunk.usage.completion_tokens if k == "out" else chunk.usage.prompt_tokens
                                for k in ("in", "out")}
            yield chunk
        rec["seconds"] = round(_t.monotonic() - start, 2)
    if kwargs.get("stream"):
        return stream()
    rec.update(finish=response.choices[0].finish_reason, seconds=round(_t.monotonic() - start, 2),
               usage={"in": response.usage.prompt_tokens, "out": response.usage.completion_tokens})
    return response
_occ.AsyncCompletions.create = _measure_create
"""
COLLECT = (
    "__import__('json').dumps({'calls': _MEASURE, "
    "'attempts': globals().get('attempt_log'), "
    "'plan_status': getattr(globals().get('live_plan'), 'status', None)}, default=str)"
)
record = {
    "started_at": datetime.now(timezone.utc).isoformat(),
    "runs": [],
    "status": "running",
}


def save():
    pending = REPORT.with_suffix(".pending")
    pending.write_text(json.dumps(record, indent=2) + "\n")
    pending.replace(REPORT)


async def quiet(client, code, expression=None):
    msg_id = client.kc.execute(
        code, silent=True, user_expressions={"r": expression} if expression else {}
    )
    reply = (await client.async_wait_for_reply(msg_id))["content"]
    if reply["status"] != "ok":
        raise RuntimeError(f"{reply.get('ename')}: {str(reply.get('evalue'))[:600]}")
    if expression:
        value = reply["user_expressions"]["r"]
        if value["status"] != "ok":
            raise RuntimeError(f"{value.get('ename')}: {value.get('evalue')}")
        return json.loads(ast.literal_eval(value["data"]["text/plain"]))


async def main():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    cells = notebook.cells  # nbclient indexes cells by notebook position.
    stop = next(i for i, c in enumerate(cells) if c.get("id") == PLANNING_CELL)
    client = NotebookClient(
        notebook,
        km=AsyncKernelManager(kernel_name="idp-agents"),
        timeout=900,
        resources={"metadata": {"path": str(ROOT / "labs")}},
    )
    async with client.async_setup_kernel():
        for index, cell in enumerate(cells[:stop]):
            if cell.cell_type != "code":
                continue
            await client.async_execute_cell(cell, index, store_history=False)
        await quiet(client, RECORD_CALLS)
        for run in range(1, RUNS + 1):
            await quiet(
                client, "_MEASURE.clear(); attempt_log = None; live_plan = None"
            )
            entry = {"run": run, "status": "running"}
            record["runs"].append(entry)
            save()
            started = time.monotonic()
            try:
                await client.async_execute_cell(cells[stop], stop, store_history=False)
                entry["status"] = "passed"
            except Exception as exc:
                entry["status"] = "failed"
                entry["error"] = str(exc).splitlines()[-1][:600]
            entry["seconds"] = round(time.monotonic() - started, 1)
            entry.update(await quiet(client, "", COLLECT))
            save()
            print(f"run {run}: {entry['status']} {entry['seconds']} s", flush=True)


try:
    asyncio.run(main())
    record["status"] = "complete"
except Exception as exc:
    record["status"] = "failed"
    record["runner_error"] = f"{type(exc).__name__}: {str(exc)[:900]}"
    raise
finally:
    record["finished_at"] = datetime.now(timezone.utc).isoformat()
    save()

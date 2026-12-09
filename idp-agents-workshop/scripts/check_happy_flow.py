"""Qualify fresh live builds, then separately qualify each reviewed deployment.

Run in the assigned SageMaker environment. Publication uses the existing approved
notebook workflow. This instructor check never uploads or activates a release.
Browser qualification requires an existing Playwright and Chromium installation.
"""

import argparse
import asyncio
import json
import os
import re
import sys
import tarfile
import time
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4
from urllib.parse import urljoin

DEV = Path(__file__).resolve().parents[1]
ROOT = Path(
    os.environ.get("IDP_WORKSHOP", DEV.parent / "idp-agents-workshop")
).resolve()
sys.path[:0] = [str(ROOT / "localzone/app"), str(ROOT / "support")]
import idp_publish as publisher
from idp_agents.artifacts import atomic_json, capture_incident, load_evidence, load_plan
from idp_agents.aws_edge import verify_local_zone_instance
from idp_agents.contracts import (
    DocumentEvidence,
    ExtractionPlanV2,
    ExportV1,
    FieldSelection,
)
from idp_agents.extraction import candidate_catalog, finalize_export, line_item_rows
from idp_agents.identity import sha256_file
from idp_agents.inference_connection import load_connection, verify_connection
from idp_agents.inference_transport import open_inference_client, open_vllm_model
from idp_agents.lab1_support import load_participant_module
from idp_agents.planning import accept_plan, validate_plan


def verify_output(exported, reference):
    """The independent fixture is a qualification oracle, never model input."""
    printed = reference["values"]
    expected = {
        "invoice_number": printed["invoice_number"],
        "purchase_order": printed["purchase_order"],
        "total": printed["printed_invoice_total"],
        "supplier_name": printed["supplier"],
        "supplier_address": printed["supplier_address"],
        "issued_date": printed["issued_date"],
        "due_date": printed["due_date"],
    }
    # The email is exported only when every OCR copy of it agrees.
    if "supplier_email" in exported.values:
        expected["supplier_email"] = printed["supplier_email"]
    if exported.values != expected or not all(exported.validations.values()):
        raise ValueError(
            "Accepted export differs from the independent invoice reference"
        )


def verify_checkpoint(plan, evidence, reference):
    validate_plan(plan, evidence, require_validated=True)
    if (
        evidence.document_sha256 != reference["document_sha256"]
        or len(evidence.pages) != reference["pages"]
        or any(
            not page.width
            or not page.regions
            or "ocr" not in page.probed_methods
            or any(region.bbox is None for region in page.regions)
            for page in evidence.pages
        )
    ):
        raise ValueError("Scanned invoice lacks source-bound OCR or overlay geometry")
    rows = line_item_rows(candidate_catalog(plan, evidence))
    region_pages = {r.region_id: r.page for p in evidence.pages for r in p.regions}
    expected = reference["values"]["line_items"]
    if len(rows) != len(expected) or any(
        not any(
            region_pages[row["region_id"]] == item["page"]
            and item["item"] in row["description"]
            and (row["quantity"], row["unit_price"], row["amount"])
            == (item["quantity"], item["unit_price"], item["printed_line_amount"])
            for row in rows
        )
        for item in expected
    ):
        raise ValueError("Supported line items differ from the independent reference")


def assigned_placement(target):
    session = publisher._session()
    with closing(session.client("ec2", config=publisher.CLIENT_CONFIG)) as ec2:
        placement = verify_local_zone_instance(ec2, target["instance_id"])
    if placement["state"] != "running" or not re.fullmatch(
        r"us-west-2-lax-\d+[a-z]", placement["zone"]
    ):
        raise ValueError("Assigned application must run in a Los Angeles Local Zone")
    return placement


async def check_live_inference(connection, prompt="Reply with READY."):
    """Make one real inference request via the same transport as Strands."""
    async with open_inference_client(connection) as client:
        reply = await client.chat.completions.create(
            model=connection.model_id,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=64,
            stream=False,
        )
    return reply.choices[0].message.content


async def build_runs(root, runs, target, reference, record, path):
    source = root / "labs/invoices/invoice-ocr.pdf"
    modules = ("lab1_tools", "lab1_agent", "lab1_planning", "lab2_extraction")
    hashes = {name: sha256_file(root / f"localzone/app/{name}.py") for name in modules}
    authored = {name: load_participant_module(root, name) for name in modules}
    if any(
        sha256_file(root / f"localzone/app/{name}.py") != hashes[name]
        for name in modules
    ):
        raise ValueError("Authored modules changed while loading their tested code")
    for number in range(1, runs + 1):
        started = time.monotonic()
        workspace = authored["lab1_tools"].DocumentWorkspace(
            source, source.parent, sha256_file(source)
        )
        identities = {"document_sha256": workspace.sha256}
        for owner in (1, 2):
            # Invalidate prior live receipts before starting a fresh invocation.
            atomic_json(
                root / f"outputs/lab{owner}-execution-mode.json",
                {
                    "mode": "live-strands",
                    "status": "running" if owner == 1 else "pending",
                    **identities,
                },
            )
        with capture_incident(
            root / "outputs/incidents",
            stage="planning",
            evidence=workspace.evidence,
            checkpoint=root / "outputs/lab1-execution-mode.json",
        ):
            async with asyncio.timeout(300):
                async with open_vllm_model() as model:
                    agent, audit = authored["lab1_agent"].build_planning_agent(
                        model, workspace
                    )

                    async def critique(plan, evidence):
                        return await authored["lab1_planning"].semantic_review(
                            model, plan, evidence
                        )

                    evidence, plan, attempts = await authored[
                        "lab1_planning"
                    ].evaluator_optimizer(
                        agent, audit, workspace, semantic_evaluator=critique
                    )
                successful = {
                    event["name"]
                    for event in audit["events"]
                    if event["phase"] == "after"
                    and event.get("status") == "success"
                    and not event.get("failed")
                    and not event.get("cancelled")
                }
                if (
                    not audit["activated"]
                    or not {"inspect_invoice", "probe_invoice_page"} <= successful
                ):
                    raise ValueError(
                        "Live planning did not execute the required skill and tools"
                    )
                workspace.check_document(evidence.document_sha256)
                accepted = accept_plan(plan, evidence)
                atomic_json(root / "outputs/lab1-evidence.json", evidence)
                atomic_json(root / "outputs/lab1-validated-plan.json", accepted)
                evidence = load_evidence(root / "outputs/lab1-evidence.json")
                accepted = load_plan(
                    root / "outputs/lab1-validated-plan.json",
                    evidence,
                    require_validated=True,
                )
                verify_checkpoint(accepted, evidence, reference)
                identities = {
                    key: getattr(accepted, key)
                    for key in (
                        "document_sha256",
                        "evidence_hash",
                        "plan_id",
                        "operation_id",
                    )
                }
                for name in modules:
                    if sha256_file(root / f"localzone/app/{name}.py") != hashes[name]:
                        raise ValueError(
                            "Authored modules changed during live qualification"
                        )
                atomic_json(
                    root / "outputs/lab1-execution-mode.json",
                    {
                        "mode": "live-strands",
                        "status": "validated",
                        **identities,
                        "module_sha256": {name: hashes[name] for name in modules[:3]},
                    },
                )
                planning = publisher.build_release(root, target, lab=1)
        planning_seconds = time.monotonic() - started
        started = time.monotonic()
        atomic_json(
            root / "outputs/lab2-execution-mode.json",
            {"mode": "live-strands", "status": "running", **identities},
        )
        with capture_incident(
            root / "outputs/incidents",
            stage="extraction",
            evidence=evidence,
            plan=accepted,
            checkpoint=root / "outputs/lab2-execution-mode.json",
        ):
            async with asyncio.timeout(300):
                async with open_vllm_model() as model:
                    extraction = await authored["lab2_extraction"].run_extraction(
                        model, accepted, evidence, source, source.parent
                    )
                exported = extraction["export"]
                verify_output(exported, reference)
                output = root / "outputs/lab2-validated-invoice.json"
                atomic_json(output, exported)
                atomic_json(
                    root / "outputs/lab2-execution-mode.json",
                    {
                        "mode": "live-strands",
                        "status": "validated",
                        **identities,
                        "module_sha256": {"lab2_extraction": hashes["lab2_extraction"]},
                        "export_sha256": sha256_file(output),
                        "attempts": extraction["attempts"],
                    },
                )
                extracted = publisher.build_release(
                    root, target, lab=2, parent_release=planning
                )
        record["build_runs"].append(
            {
                "run": number,
                "mode": "live-strands",
                **identities,
                "attempts": attempts,
                "tool_audit": audit,
                "extraction_attempts": extraction["attempts"],
                "planning_seconds": planning_seconds,
                "extraction_seconds": time.monotonic() - started,
                "releases": {"planning": planning, "extraction": extracted},
            }
        )
        atomic_json(path, record)
        print(
            f"Live build {number}: accepted plan, verified export and two TAR releases."
        )


def verify_run(run, release, reference, frozen_plan, planning_checkpoint=None):
    if (
        run.get("status") != "complete"
        or run.get("mode") != "live-strands"
        or not re.fullmatch(r"[a-f0-9]{32}", run.get("run_id", ""))
        or any(
            run.get(key) != release.get(key)
            for key in ("release_sha256", "capability", "parent_release_sha256")
        )
    ):
        raise ValueError("Invocation is incomplete or belongs to a different release")
    evidence = DocumentEvidence.model_validate(run["evidence"])
    plan = ExtractionPlanV2.model_validate(run["plan"])
    verify_checkpoint(plan, evidence, reference)
    if any(
        run.get(key) != getattr(plan, key)
        for key in ("document_sha256", "plan_id", "operation_id", "evidence_hash")
    ):
        raise ValueError("Invocation receipt differs from its accepted checkpoint")
    if (run.get("operation") or release["capability"]) == "planning":
        if (
            run.get("export")
            or plan.operation_id == frozen_plan.operation_id
            or plan.plan_id == frozen_plan.plan_id
        ):
            raise ValueError(
                "Planning must produce a fresh plan and stop before export"
            )
        details = [event["detail"] for event in run["events"]]
        if not all(
            any(text in detail for detail in details)
            for text in (
                "PDF skill activated",
                "inspect_invoice: completed",
                "probe_invoice_page: completed",
            )
        ):
            raise ValueError(
                "Deployed planning lacks successful tool and skill evidence"
            )
    else:
        if run.get("operation") == "extraction":
            if (
                planning_checkpoint is None
                or run.get("cycle_id") != planning_checkpoint.get("cycle_id")
                or run.get("planning_origin")
                != {
                    key: planning_checkpoint[key]
                    for key in ("release_sha256", "run_id")
                }
                or run["plan"] != planning_checkpoint["plan"]
                or run["evidence"] != planning_checkpoint["evidence"]
            ):
                raise ValueError("Extraction differs from its accepted runtime plan")
        elif plan != frozen_plan:
            raise ValueError(
                "Extraction replanned instead of using its frozen checkpoint"
            )
        exported = ExportV1.model_validate(run["export"])
        selection = FieldSelection.model_validate(run["selection"])
        expected = finalize_export(
            plan,
            evidence,
            candidate_catalog(plan, evidence),
            selection,
            reviewed_evidence_hash=plan.evidence_hash,
        )
        if exported != expected:
            raise ValueError("Deployed export differs from independent validation")
        verify_output(exported, reference)


async def inspect_completed(page, run, reference):
    """Inspect real DOM geometry and source links, without injecting UI state."""
    await page.locator("#tab-plan").click()
    await page.locator("#plan-content .reader-row").first.wait_for()
    while not await page.locator("#previous").is_disabled():
        await page.locator("#previous").click()
    for number in range(1, reference["pages"] + 1):
        if number > 1:
            await page.locator("#next").click()
        await page.wait_for_function(
            "n => document.querySelector('#invoice-page').complete && "
            "document.querySelector('#invoice-page').naturalWidth > 0 && "
            "document.querySelector('#page-label').textContent.startsWith(`Page ${n} of`)",
            arg=number,
        )
        observed = run["evidence"]["pages"][number - 1]
        for zoom in ("100", "150", "200"):
            await page.locator("#zoom").select_option(zoom)
            image = await page.locator("#invoice-page").bounding_box()
            boxes = page.locator("#overlays .region")
            if await boxes.count() != len(observed["regions"]):
                raise ValueError("Overlay count differs from measured source regions")
            for region in observed["regions"]:
                box = await page.locator(
                    f'[data-region-id="{region["region_id"]}"]'
                ).bounding_box()
                x0, y0, x1, y1 = region["bbox"]
                expected = (
                    image["x"] + image["width"] * x0 / observed["width"],
                    image["y"] + image["height"] * y0 / observed["height"],
                    image["width"] * (x1 - x0) / observed["width"],
                    image["height"] * (y1 - y0) / observed["height"],
                )
                if box is None or any(
                    abs(box[key] - value) > 1
                    for key, value in zip(("x", "y", "width", "height"), expected)
                ):
                    raise ValueError(
                        "Source rectangle differs from trusted page geometry"
                    )
    await page.locator("#zoom").select_option("100")
    await page.locator("#tab-results").click()
    export_link = page.get_by_role("link", name="Download invoice export")
    if (run.get("operation") or run["capability"]) == "planning":
        if await export_link.count():
            raise ValueError("Planning incorrectly offers an invoice export")
        return
    await export_link.wait_for()
    for label, role in (
        ("Invoice number", "invoice_number"),
        ("Purchase order", "purchase_order"),
        ("Invoice total", "total"),
        ("Supplier name", "supplier_name"),
        ("Supplier address", "supplier_address"),
        ("Issue date", "issued_date"),
        ("Due date", "due_date"),
    ):
        card = page.locator("#result .field-card").filter(has_text=label)
        if run["export"]["values"][role] not in await card.inner_text():
            raise ValueError("Displayed field differs from the accepted invoice")
        await card.get_by_role("button").click()
        await page.locator("#overlays .region.selected.accepted").wait_for()
        candidate = next(
            item
            for item in run["candidates"]
            if item["candidate_id"] == run["export"]["selected_candidate_ids"][role]
        )
        selected = await page.locator("#overlays .region.selected").get_attribute(
            "data-region-id"
        )
        source = next(
            r
            for p in run["evidence"]["pages"]
            for r in p["regions"]
            if r["region_id"] == candidate["region_id"]
        )
        if (
            selected != source["region_id"]
            or source["text"] not in await page.locator("#source-details").inner_text()
        ):
            raise ValueError("Displayed field links to a different source observation")
    expected_rows = line_item_rows(
        candidate_catalog(
            ExtractionPlanV2.model_validate(run["plan"]),
            DocumentEvidence.model_validate(run["evidence"]),
        )
    )
    if await page.locator("#result tbody tr").count() != len(expected_rows):
        raise ValueError("Displayed line-item rows differ from source evidence")
    for index, row in enumerate(expected_rows):
        cells = (
            await page.locator("#result tbody tr")
            .nth(index)
            .locator("td")
            .all_text_contents()
        )
        if cells[:4] != [
            row[key] for key in ("description", "quantity", "unit_price", "amount")
        ]:
            raise ValueError("Displayed line-item values differ from source evidence")
    checks = await page.locator("#result .checks li").all_text_contents()
    if len(checks) != len(run["export"]["validations"]) or any(
        not text.startswith("Passed") for text in checks
    ):
        raise ValueError("Displayed validation outcomes differ from accepted checks")
    href = await export_link.get_attribute("href")
    if href != f"/api/runs/{run['run_id']}/export":
        raise ValueError("Download link belongs to another invocation")
    response = await page.request.get(urljoin(page.url, href))
    if response.status != 200 or await response.json() != run["export"]:
        raise ValueError("Download differs from the accepted invocation export")


# Each completed agent must send the participant back to the Lab 3 notebook.
RETURN_TO_NOTEBOOK = (
    "document.querySelector('#status').textContent"
    ".includes('Return to the workshop notebook')"
)


async def acknowledge_next_step(page, title):
    """Require the once-per-run pop-up and a full progress bar, then press OK."""
    await page.wait_for_function(RETURN_TO_NOTEBOOK)
    await page.wait_for_function("document.querySelector('#next-step').open")
    dialog = page.locator("#next-step")
    if await dialog.locator("h2").inner_text() != title or (
        "Return to the workshop notebook" not in await dialog.inner_text()
    ):
        raise ValueError("The next-step message does not name the notebook")
    if await page.locator("#progress-track").get_attribute("aria-valuenow") != "100":
        raise ValueError("A completed agent leaves the progress bar unfinished")
    await page.locator("#next-step-ok").click()
    await page.wait_for_function("!document.querySelector('#next-step').open")


async def exercise_browser(
    page,
    url,
    release,
    reference,
    frozen_plan,
    *,
    action_origin=None,
    repetitions=2,
    require_current_planning=False,
):
    if type(repetitions) is not int or not 1 <= repetitions <= 5:
        raise ValueError("Choose one to five browser workflow repetitions")
    if require_current_planning and release["capability"] != "extraction":
        raise ValueError(
            "The single-deployment exercise requires the Lab 2 application"
        )
    runs, observed_ids = [], set()
    posts = []
    page.on(
        "request",
        lambda request: posts.append(request.url) if request.method == "POST" else None,
    )
    await page.goto(url)
    await page.wait_for_function(
        "[...document.querySelectorAll('.workflow-controls button')].some(b => !b.disabled)"
    )
    workflow = await (await page.request.get(url + "api/workflow")).json()
    previous = workflow["run"] or {"status": "idle"}
    if previous["status"] == "running":
        raise ValueError("Assigned target already has an active workflow")
    if posts:
        raise ValueError("Loading the application unexpectedly started a workflow")

    async def click_action(action):
        await page.locator(f"#{action}").wait_for()
        async with page.expect_response(
            lambda response: response.request.method == "POST"
            and response.url == url + "api/run"
        ) as pending:
            await page.locator(f"#{action}").click()
        if (await pending.value).status != 202:
            raise ValueError("Browser could not start the requested workflow action")

    for _ in range(repetitions):
        started = time.monotonic()
        async with asyncio.timeout(330):
            workflow = await (await page.request.get(url + "api/workflow")).json()
            restart_verified = False
            if workflow["active"] and (
                release["capability"] == "planning"
                or workflow["extraction"]
                or require_current_planning
            ):
                old_cycle = workflow["cycle_id"]
                old_run = workflow["run"]
                old_posts = len(posts)
                await click_action("restart")
                await page.wait_for_function(
                    "!document.querySelector('#run-planning').disabled"
                )
                workflow = await (await page.request.get(url + "api/workflow")).json()
                if (
                    workflow["cycle_id"] == old_cycle
                    or workflow["run"] is not None
                    or workflow["planning"] is not None
                    or workflow["extraction"] is not None
                    or workflow["available_actions"] != ["planning"]
                    or len(posts) != old_posts + 1
                    or await page.locator("#overlays .region").count()
                    or await page.get_by_role(
                        "link", name="Download invoice export"
                    ).count()
                ):
                    raise ValueError("Restart did not leave a cleared, idle cycle")
                stale = await page.request.post(
                    url + "api/run",
                    data=json.dumps({"action": "planning", "cycle_id": old_cycle}),
                    headers={
                        "Content-Type": "application/json",
                        "Origin": action_origin or url.rstrip("/"),
                    },
                )
                unchanged = await (await page.request.get(url + "api/workflow")).json()
                if stale.status != 409 or unchanged != workflow:
                    raise ValueError(
                        "A stale browser action changed the restarted cycle"
                    )
                if old_run.get("export"):
                    retained = await page.request.get(
                        url + f"api/runs/{old_run['run_id']}/export"
                    )
                    if (
                        retained.status != 200
                        or await retained.json() != old_run["export"]
                    ):
                        raise ValueError("Restart changed an earlier accepted export")
                restart_verified = True
            planning_checkpoint = None
            if release["capability"] == "extraction":
                if workflow["planning"] is None:
                    await click_action("run-planning")
                    await page.wait_for_function(
                        "!document.querySelector('#run-extraction').disabled",
                        timeout=300000,
                    )
                    await acknowledge_next_step(page, "Reading plan accepted")
                    workflow = await (
                        await page.request.get(url + "api/workflow")
                    ).json()
                origin = workflow["planning"]
                response = await page.request.get(
                    url
                    + f"api/releases/{origin['release_sha256']}/runs/{origin['run_id']}"
                )
                if response.status != 200:
                    raise ValueError("Accepted planning origin is unavailable")
                planning_checkpoint = await response.json()
                if (
                    planning_checkpoint.get("status") != "complete"
                    or planning_checkpoint.get("operation") != "planning"
                    or planning_checkpoint.get("cycle_id") != workflow["cycle_id"]
                    or planning_checkpoint.get("release_sha256")
                    not in {release["release_sha256"], release["parent_release_sha256"]}
                ):
                    raise ValueError("Planning origin is outside the reviewed cycle")
                if require_current_planning:
                    if (
                        planning_checkpoint["release_sha256"]
                        != release["release_sha256"]
                    ):
                        raise ValueError(
                            "Planning did not run under the deployed application"
                        )
                    await inspect_completed(page, planning_checkpoint, reference)
                verify_checkpoint(
                    ExtractionPlanV2.model_validate(planning_checkpoint["plan"]),
                    DocumentEvidence.model_validate(planning_checkpoint["evidence"]),
                    reference,
                )
            await click_action("run-" + release["capability"])
            # Read status without awaiting the frontend's unconsumed kickoff body.
            initial = await (await page.request.get(url + "api/run")).json()
            run_id = initial["run_id"]
            if run_id in observed_ids or run_id == previous.get("run_id"):
                raise ValueError("A new invocation reused prior state")
            observed_ids.add(run_id)
            displayed = set()
            max_delay = 0.0
            seen = {}
            while True:
                response = await page.request.get(url + "api/run")
                if response.status != 200:
                    raise ValueError("Application status became unavailable")
                run = await response.json()
                if run.get("run_id") != run_id:
                    raise ValueError(
                        "Another invocation replaced this qualification run"
                    )
                if run["status"] == "running" and not await page.locator(
                    ".workflow-controls button"
                ).evaluate_all("buttons => buttons.every(button => button.disabled)"):
                    raise ValueError("An active agent leaves another action enabled")
                for event in run.get("events", []):
                    if (
                        event["run_id"] != run_id
                        or event["release_sha256"] != release["release_sha256"]
                        or event["document_sha256"] != reference["document_sha256"]
                    ):
                        raise ValueError("Progress contains another invocation's event")
                    seen.setdefault(
                        event["sequence"],
                        (time.monotonic(), event["detail"], event["recorded_at"]),
                    )
                visible = await page.locator("#events li").evaluate_all(
                    "rows => rows.map(row => ({time: row.querySelector('time').dateTime, "
                    "text: row.querySelector('span').textContent}))"
                )
                for sequence, (when, detail, recorded_at) in seen.items():
                    if (
                        sequence not in displayed
                        and len(visible) >= sequence
                        and (
                            visible[sequence - 1]["time"] == recorded_at
                            and visible[sequence - 1]["text"].startswith(detail)
                        )
                    ):
                        max_delay = max(max_delay, time.monotonic() - when)
                        displayed.add(sequence)
                    elif sequence not in displayed and time.monotonic() - when > 5:
                        raise ValueError(
                            "Observed progress was not displayed within five seconds"
                        )
                if run["status"] != "running" and len(displayed) == len(seen):
                    break
                await asyncio.sleep(0.25)
            verify_run(run, release, reference, frozen_plan, planning_checkpoint)
            await page.wait_for_function(
                "document.querySelector('#status').classList.contains('success')"
            )
            if release["capability"] == "extraction":
                await acknowledge_next_step(page, "Invoice accepted")
            await inspect_completed(page, run, reference)
            count = len(posts)
            await page.reload()
            await page.wait_for_function("!document.querySelector('#restart').disabled")
            if await page.evaluate("document.querySelector('#next-step').open"):
                raise ValueError("A refresh repeated the next-step message")
            refreshed = await (await page.request.get(url + "api/run")).json()
            if refreshed != run or len(posts) != count:
                raise ValueError(
                    "Refresh changed invocation state or started another workflow"
                )
            # A malformed authenticated request must fail before starting an agent.
            rejected = await page.request.post(
                url + "api/run",
                data="{}",
                headers={
                    "Content-Type": "application/json",
                    "Origin": "https://invalid.example",
                },
            )
            unchanged = await (await page.request.get(url + "api/run")).json()
            if rejected.status != 400 or unchanged != run:
                raise ValueError(
                    "Controlled invalid-origin request changed accepted state"
                )
            runs.append(
                {
                    "run_id": run_id,
                    "plan_id": run["plan_id"],
                    "operation_id": run["operation_id"],
                    "seconds": time.monotonic() - started,
                    "observed_api_to_dom_seconds": max_delay,
                    "event_count": len(seen),
                    "refresh_preserved": True,
                    "invalid_origin_rejected": True,
                    "source_views_verified": True,
                    "export_verified": run["capability"] == "extraction",
                    "cycle_id": run["cycle_id"],
                    "restart_verified": restart_verified,
                    "planning_origin": run.get("planning_origin"),
                }
            )
            previous = run
    if release["capability"] == "planning" and (
        runs[0]["operation_id"] == runs[1]["operation_id"]
        or runs[0]["plan_id"] == runs[1]["plan_id"]
    ):
        raise ValueError("Planning rerun reused its previous operation")
    return runs


async def deployed_check(root, phase, target, reference, record, path):
    if not record["build_runs"]:
        raise ValueError("Deployment qualification requires a successful fresh build")
    releases = record["build_runs"][-1]["releases"]
    release = releases[phase]
    if phase == "extraction" and not record["deployments"].get("planning"):
        raise ValueError("Qualify this report's planning deployment before extraction")
    if (
        releases["extraction"]["parent_release_sha256"]
        != releases["planning"]["sha256"]
        or releases["planning"]["capability"] != "planning"
        or releases["extraction"]["capability"] != "extraction"
        or (
            phase == "extraction"
            and record["deployments"]["planning"]["publication"]["release_sha256"]
            != releases["planning"]["sha256"]
        )
    ):
        raise ValueError(
            "Qualification release pair or previously tested parent differs"
        )
    if any(item["target"] != target for item in releases.values()):
        raise ValueError("Qualification releases belong to a different assigned target")
    publication = await asyncio.to_thread(
        publisher.verify_publication, root, target, release
    )
    if publication["status"] != "Success":
        raise ValueError("Reviewed release has not completed the approved publication")
    login = await asyncio.to_thread(publisher.load_browser_login, target)
    health = await asyncio.to_thread(
        publisher.verify_deployed_agent, root, target, release, login
    )
    with tarfile.open(publisher._release(root, target, release), "r:gz") as archive:
        frozen_plan = ExtractionPlanV2.model_validate_json(
            archive.extractfile("app/checkpoints/plan.json").read()
        )
    from playwright.async_api import async_playwright

    async with async_playwright() as playwright:
        browser = await playwright.chromium.launch(
            executable_path=os.environ.get("IDP_TEST_CHROME"), headless=True
        )
        try:
            context = await browser.new_context(
                http_credentials=login, viewport={"width": 1440, "height": 1100}
            )
            page = await context.new_page()
            errors = []
            page.on("pageerror", lambda error: errors.append(type(error).__name__))
            runs = await exercise_browser(
                page,
                f"https://{target['domain']}/",
                {**health, "release_sha256": release["sha256"]},
                reference,
                frozen_plan,
            )
            if errors:
                raise ValueError("Deployed frontend reported a browser execution error")
        finally:
            await browser.close()
    record["deployments"][phase] = {
        "publication": publication,
        "health": health,
        "browser_runs": runs,
        "live_inference_verified": True,
    }
    atomic_json(path, record)


async def check(runs=3, *, root=ROOT, phase="build", record_path=None):
    root = publisher._root(root)
    directory = root / "outputs/qualification"
    if any(p.is_symlink() for p in (root / "outputs", directory)):
        raise ValueError("Qualification directories must not be symlinks")
    if (
        phase not in ("build", "planning", "extraction")
        or type(runs) is not int
        or not 1 <= runs <= 5
    ):
        raise ValueError("Choose a valid qualification phase and one to five builds")
    if (phase == "build") != (record_path is None):
        raise ValueError("Use a new build report, or specify --record for deployment")
    path = (
        directory / f"{uuid4().hex}.json" if record_path is None else Path(record_path)
    )
    if (
        path.parent.resolve() != directory.resolve()
        or path.is_symlink()
        or not re.fullmatch(r"[a-f0-9]{32}\.json", path.name)
    ):
        raise ValueError("Use an existing report in outputs/qualification")
    record = (
        {
            "schema_version": "idp-qualification-v1",
            "build_runs": [],
            "deployments": {},
        }
        if phase == "build"
        else json.loads(publisher._read_file(path, 1024 * 1024))
    )
    if (
        not isinstance(record, dict)
        or record.get("schema_version") != "idp-qualification-v1"
        or not isinstance(record.get("build_runs"), list)
        or not isinstance(record.get("deployments"), dict)
    ):
        raise ValueError("Unsupported qualification report")
    record["last_attempt"] = {
        "phase": phase,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "step": "load assigned inference configuration",
    }
    if phase == "planning":
        record["deployments"].clear()
    elif phase == "extraction":
        record["deployments"].pop("extraction", None)
    try:
        connection = await asyncio.to_thread(load_connection)
        record["last_attempt"]["step"] = "load assigned participant stack"
        target = await asyncio.to_thread(publisher.load_deployment)
        if (
            record.get("target", target) != target
            or record.get("model_id", connection.model_id) != connection.model_id
        ):
            raise ValueError(
                "Assigned target or inference model changed since the build"
            )
        record.update(target=target, model_id=connection.model_id)
        record["last_attempt"]["step"] = "verify Los Angeles target placement"
        record["placement"] = await asyncio.to_thread(assigned_placement, target)
        record["last_attempt"]["step"] = "verify the guard and live inference"
        await asyncio.to_thread(verify_connection, connection)
        answer = await check_live_inference(connection)
        if not answer or "READY" not in answer.upper():
            raise RuntimeError("Live inference readiness response failed")
        reference = json.loads(
            (DEV / "tests/fixtures/reference-ocr-invoice.json").read_text()
        )
        if (
            sha256_file(root / "labs/invoices/invoice-ocr.pdf")
            != reference["document_sha256"]
        ):
            raise ValueError("Supplied invoice differs from its independent reference")
        if phase == "build":
            record["last_attempt"][
                "step"
            ] = "build live planning and extraction releases"
            await build_runs(root, runs, target, reference, record, path)
        else:
            record["last_attempt"][
                "step"
            ] = f"verify publication and live {phase} browser runs"
            await deployed_check(root, phase, target, reference, record, path)
    except Exception as exc:
        record["last_attempt"].update(status="blocked", failure_code=type(exc).__name__)
        atomic_json(path, record)
        # Provider, AWS and browser exception messages can contain credentials.
        print(
            f"Qualification stopped at {record['last_attempt']['step']} "
            f"({type(exc).__name__}). Report: {path}"
        )
        return 1
    record["last_attempt"]["status"] = "passed"
    atomic_json(path, record)
    print(f"{phase.capitalize()} qualification passed. Report: {path}")
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=int, default=3, choices=range(1, 6))
    parser.add_argument(
        "--phase", choices=("build", "planning", "extraction"), default="build"
    )
    parser.add_argument("--record", type=Path)
    args = parser.parse_args()
    raise SystemExit(
        asyncio.run(check(args.runs, phase=args.phase, record_path=args.record))
    )

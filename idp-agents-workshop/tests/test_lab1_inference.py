"""Real-SDK request checks with a local HTTP double; no live inference evidence."""

import ast
import io
import json
import ssl
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from pydantic import BaseModel
from strands import Agent, tool
from strands.types.tools import ToolContext

from app import lab1_tools
from app.lab1_planning import evaluator_optimizer, semantic_review
from app.lab1_tools import DocumentWorkspace
from idp_agents.contracts import Finding, Region
from idp_agents.identity import sha256_file
from idp_agents.inference_transport import open_vllm_model
from idp_agents.planning import make_candidate_plan, validate_plan

from workshop import FIXTURES, ROOT  # completed copy of the participant package

NOTEBOOKS = (
    ROOT / "labs" / "Lab 1 - Build Test and Package the Planning Agent.ipynb",
    *ROOT.glob("Lab 1 - Build Test and Package the Planning Agent*.ipynb"),
)


class Lab1InferenceTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.requests = []
        self.transports = []
        self.structured_arguments = {}
        self.planning_steps = []
        connection = SimpleNamespace(
            base_url="https://inference.example.test/v1",
            model_id="fixture-model",
            tls_context=ssl.create_default_context,
            read_token=lambda: "fixture-credential",
        )
        client_type = httpx.AsyncClient

        def transport(**kwargs):
            kwargs["transport"] = httpx.MockTransport(self.respond)
            client = client_type(**kwargs)
            self.transports.append(client)
            return client

        for patcher in (
            patch(
                "idp_agents.inference_transport.load_connection",
                return_value=connection,
            ),
            patch(
                "idp_agents.inference_transport.httpx",
                SimpleNamespace(AsyncClient=transport, Timeout=httpx.Timeout),
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def respond(self, request):
        self.assertEqual(
            request.extensions["timeout"],
            {"connect": 5.0, "read": 240.0, "write": 30.0, "pool": 30.0},
        )
        body = json.loads(request.content)
        self.requests.append(body)
        self.assertEqual(request.url.path, "/v1/chat/completions")
        self.assertEqual(request.headers["authorization"], "Bearer fixture-credential")
        self.assertFalse(body["stream"])
        if body.get("tools") == []:
            return httpx.Response(
                400, json={"detail": "Inference request could not be completed"}
            )
        tools = body.get("tools", [])
        message = {"role": "assistant", "content": "Fixture response."}
        finish_reason = "stop"
        if self.planning_steps or (tools and body["messages"][-1]["role"] != "tool"):
            name = (
                self.planning_steps.pop(0)
                if self.planning_steps
                else tools[0]["function"]["name"]
            )
            arguments = self.structured_arguments.get(
                name,
                (
                    {"verdict": "pass", "issues": []}
                    if name in {"Review", "SemanticReview"}
                    else {"document_sha256": "a" * 64}
                ),
            )
            message.update(
                content=None,
                tool_calls=[
                    {
                        "id": f"fixture-call-{len(self.requests)}",
                        "type": "function",
                        "function": {"name": name, "arguments": json.dumps(arguments)},
                    }
                ],
            )
            finish_reason = "tool_calls"
        return httpx.Response(
            200,
            json={
                "id": "fixture-response",
                "object": "chat.completion",
                "created": 0,
                "model": body["model"],
                "choices": [
                    {"index": 0, "message": message, "finish_reason": finish_reason}
                ],
                "usage": {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                },
            },
        )

    async def test_authored_greeting_omits_tools_on_rerun_and_closes_clients(self):
        for notebook_path in NOTEBOOKS:
            with self.subTest(notebook=notebook_path.name):
                notebook = json.loads(notebook_path.read_text())
                cells = {
                    cell["id"]: "".join(cell["source"])
                    for cell in notebook["cells"]
                    if cell["cell_type"] == "code"
                }
                namespace = {
                    "PLANNING_SYSTEM_PROMPT": "Describe your role.",
                    "observe": print,
                }
                # Execute only the repository-owned cells, never arbitrary input.
                if "lab1c0014" in cells:
                    exec(cells["lab1c0014"], namespace)  # nosec B102
                code = compile(
                    cells["lab1c0016"],
                    str(notebook_path),
                    "exec",
                    flags=ast.PyCF_ALLOW_TOP_LEVEL_AWAIT,
                )
                with redirect_stdout(io.StringIO()):
                    for _ in range(2):
                        # Top-level await needs the trusted compiled code evaluated.
                        await eval(code, namespace)  # nosec B307
        self.assertEqual(len(self.requests), 2 * len(NOTEBOOKS))
        self.assertTrue(all("tools" not in body for body in self.requests))
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_pdf_tool_definitions_survive_the_round_trip(self):
        @tool
        def inspect_invoice(document_sha256: str) -> dict:
            """Return harmless fixture observations for the supplied digest."""
            return {"document_sha256": document_sha256, "pages": 1}

        async with open_vllm_model() as model:
            agent = Agent(model=model, tools=[inspect_invoice], callback_handler=None)
            result = await agent.invoke_async("Inspect the fixture.")
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertEqual(len(self.requests), 2)
        for body in self.requests:
            self.assertEqual(body["tools"][0]["function"]["name"], "inspect_invoice")
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_typed_output_retains_the_sdk_generated_tool(self):
        class Review(BaseModel):
            issues: list[str]

        async with open_vllm_model() as model:
            agent = Agent(model=model, tools=[], callback_handler=None)
            result = await agent.invoke_async(
                "Return no issues.", structured_output_model=Review
            )
        self.assertEqual(result.structured_output, Review(issues=[]))
        self.assertEqual(result.stop_reason, "tool_use")
        self.assertEqual(self.requests[0]["tools"][0]["function"]["name"], "Review")
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_hooks_cancel_pdf_access_before_activation_and_record_real_outcomes(
        self,
    ):
        with patch.dict("sys.modules", {"lab1_tools": lab1_tools}):
            from app.lab1_agent import build_planning_agent

        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        self.planning_steps = ["inspect_invoice", "skills", "inspect_invoice"]
        self.structured_arguments["skills"] = {"skill_name": "pdf"}
        self.structured_arguments["inspect_invoice"] = {
            "document_sha256": workspace.sha256
        }
        async with open_vllm_model() as model:
            agent, audit = build_planning_agent(model, workspace)
            with patch.object(
                workspace, "check_document", wraps=workspace.check_document
            ) as check_document:
                result = await agent.invoke_async("Inspect the admitted invoice.")
                check_document.assert_called_once_with(workspace.sha256)
        self.assertEqual(result.stop_reason, "end_turn")
        self.assertTrue(audit["activated"])
        requests = [
            e
            for e in audit["events"]
            if e["name"] == "inspect_invoice" and e["phase"] == "before"
        ]
        outcomes = [
            e
            for e in audit["events"]
            if e["name"] == "inspect_invoice" and e["phase"] == "after"
        ]
        self.assertEqual([e["blocked"] for e in requests], [True, False])
        self.assertEqual([e["status"] for e in outcomes], ["error", "success"])
        self.assertEqual([e["cancelled"] for e in outcomes], [True, False])
        self.assertEqual([e["failed"] for e in outcomes], [False, False])
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_optimizer_and_review_accept_sdk_typed_tool_completion(self):
        with patch.dict("sys.modules", {"lab1_tools": lab1_tools}):
            from app.lab1_agent import build_planning_agent

        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        reference = make_candidate_plan(workspace.evidence)
        self.planning_steps = ["skills", "inspect_invoice", "ProposedPlan"]
        self.structured_arguments["skills"] = {"skill_name": "pdf"}
        self.structured_arguments["inspect_invoice"] = {
            "document_sha256": workspace.sha256
        }
        self.structured_arguments["ProposedPlan"] = {
            "strategies": [x.model_dump(mode="json") for x in reference.strategies],
            "decisions": [x.model_dump(mode="json") for x in reference.decisions],
        }
        progress_events = []

        def progress(stage, detail, **metadata):
            progress_events.append((stage, detail, metadata))

        async with open_vllm_model() as model:
            agent, audit = build_planning_agent(model, workspace, progress=progress)

            async def critique(candidate, evidence):
                return await semantic_review(model, candidate, evidence)

            evidence, plan, attempts = await evaluator_optimizer(
                agent,
                audit,
                workspace,
                semantic_evaluator=critique,
                progress=progress,
            )
        validate_plan(plan, evidence)
        self.assertEqual(len(attempts), 1)
        self.assertTrue(attempts[0]["accepted"])
        self.assertTrue(audit["activated"])
        self.assertEqual(progress_events[0][0], "Planning")
        self.assertEqual(progress_events[0][2]["attempt"], 1)
        self.assertTrue(
            any(
                stage == "Tool" and "PDF skill activated" in detail
                for stage, detail, _ in progress_events
            )
        )
        self.assertTrue(
            any(stage == "Semantic evaluation" for stage, _, _ in progress_events)
        )
        self.assertEqual(progress_events[-1][0], "Ready")
        self.assertEqual(
            progress_events[-1][2]["summary"]["Result"],
            "Candidate, ready for acceptance",
        )
        self.assertEqual(len(self.requests), 4)
        self.assertIn(
            "ProposedPlan",
            [tool["function"]["name"] for tool in self.requests[2]["tools"]],
        )
        self.assertEqual(
            self.requests[3]["tools"][0]["function"]["name"], "SemanticReview"
        )
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_shared_extraction_uses_real_sdk_typed_selection_and_closes_transport(
        self,
    ):
        from app.lab2_extraction import run_extraction
        from idp_agents.extraction import candidate_catalog, select_fields
        from idp_agents.planning import accept_plan

        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        plan = accept_plan(make_candidate_plan(workspace.evidence), workspace.evidence)
        selection = select_fields(candidate_catalog(plan, workspace.evidence))
        self.structured_arguments["FieldSelection"] = selection.model_dump()
        async with open_vllm_model() as model:
            result = await run_extraction(
                model, plan, workspace.evidence, source, source.parent
            )
        self.assertEqual(result["export"].values["total"], "220.00")
        self.assertEqual(result["attempts"][0]["route"], "export")
        self.assertEqual(
            self.requests[0]["tools"][0]["function"]["name"], "FieldSelection"
        )
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_fresh_scanned_workflow_requests_both_ocr_probes_through_sdk_tools(
        self,
    ):
        with patch.dict("sys.modules", {"lab1_tools": lab1_tools}):
            from app.lab1_agent import build_planning_agent
        from idp_agents.planning import accept_plan

        source = ROOT / "labs/invoices/invoice-ocr.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        self.assertEqual(workspace.probes_used, 0)
        self.planning_steps = [
            "skills",
            "inspect_invoice",
            "probe_invoice_page",
            "probe_invoice_page",
            "ProposedPlan",
            "SemanticReview",
        ]
        self.structured_arguments["skills"] = {"skill_name": "pdf"}
        self.structured_arguments["inspect_invoice"] = {
            "document_sha256": workspace.sha256
        }
        respond = self.respond
        pages = []

        def serve(request):
            name = self.planning_steps[0]
            if name == "probe_invoice_page":
                page = len(pages) + 1
                pages.append(page)
                self.structured_arguments[name] = {
                    "document_sha256": workspace.sha256,
                    "page_number": page,
                }
            elif name == "ProposedPlan":
                reference = make_candidate_plan(workspace.evidence)
                self.structured_arguments[name] = {
                    "strategies": [s.model_dump() for s in reference.strategies],
                    "decisions": [d.model_dump() for d in reference.decisions],
                }
            return respond(request)

        self.respond = serve
        async with open_vllm_model() as model:
            agent, audit = build_planning_agent(model, workspace)

            async def critique(plan, evidence):
                return await semantic_review(model, plan, evidence)

            evidence, candidate, attempts = await evaluator_optimizer(
                agent, audit, workspace, semantic_evaluator=critique
            )
        accepted = accept_plan(candidate, evidence)
        self.assertEqual(pages, [1, 2])
        self.assertEqual(workspace.probes_used, 2)
        self.assertEqual(accepted.status, "validated")
        self.assertTrue(attempts[0]["accepted"] and audit["activated"])
        self.assertEqual(
            [
                e["status"]
                for e in audit["events"]
                if e["phase"] == "after" and e["name"] == "probe_invoice_page"
            ],
            ["success", "success"],
        )

    async def test_ocr_refinements_reset_history_and_emit_each_page_once(self):
        with patch.dict("sys.modules", {"lab1_tools": lab1_tools}):
            from app.lab1_agent import build_planning_agent

        source = ROOT / "labs/invoices" / "invoice-ocr.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        for page in (1, 2):
            workspace.probe_page(workspace.sha256, page)
        reference = make_candidate_plan(workspace.evidence)
        self.structured_arguments.update(
            {
                "skills": {"skill_name": "pdf"},
                "inspect_invoice": {"document_sha256": workspace.sha256},
                "probe_invoice_page": {
                    "document_sha256": workspace.sha256,
                    "page_number": 1,
                },
                "ProposedPlan": {
                    "strategies": [s.model_dump() for s in reference.strategies],
                    "decisions": [d.model_dump() for d in reference.decisions],
                },
            }
        )
        self.planning_steps = [
            "skills",
            "inspect_invoice",
            "inspect_invoice",
            "probe_invoice_page",
            "ProposedPlan",
        ] * 3
        async with open_vllm_model() as model:
            agent, audit = build_planning_agent(model, workspace)
            agent.messages.append(
                {"role": "user", "content": [{"text": "discard old conversation"}]}
            )

            async def critique(candidate, evidence):
                return [
                    Finding(
                        code="SEMANTIC_CONCERN",
                        severity="warning",
                        message="fixture concern for bounded refinement",
                    )
                ]

            evidence, plan, attempts = await evaluator_optimizer(
                agent, audit, workspace, semantic_evaluator=critique
            )
        validate_plan(plan, evidence)
        self.assertEqual(plan.status, "review_required")
        self.assertEqual(len(attempts), 3)
        self.assertEqual(workspace.probes_used, 2)
        self.assertEqual(len(self.requests), 15)
        original = {
            r.region_id: (r.method, r.text)
            for page in evidence.pages
            for r in page.regions
        }
        sizes = []
        for start in (0, 5, 10):
            initial = self.requests[start]
            self.assertEqual(len(initial["messages"]), 2)
            self.assertNotIn("discard old conversation", json.dumps(initial))
            self.assertEqual(
                "fixture concern" in json.dumps(initial["messages"][-1]["content"]),
                start > 0,
            )
            final = self.requests[start + 4]
            tool_names = {
                call["id"]: call["function"]["name"]
                for message in final["messages"]
                for call in message.get("tool_calls", [])
            }
            payloads = [
                json.loads(message["content"])
                for message in final["messages"]
                if message["role"] == "tool"
                and tool_names[message["tool_call_id"]]
                in {"inspect_invoice", "probe_invoice_page"}
            ]
            self.assertEqual([len(p["pages"]) for p in payloads], [2, 0, 0])
            self.assertEqual(payloads[1]["unchanged_pages"], [1, 2])
            self.assertEqual(payloads[2]["unchanged_pages"], [1])
            viewed = {
                r["region_id"]: (r["method"], r["text"])
                for page in payloads[0]["pages"]
                for r in page["regions"]
            }
            self.assertEqual(viewed, original)
            self.assertLess(
                len(json.dumps(payloads[0])),
                len(json.dumps(workspace.inspect(workspace.sha256))),
            )
            sizes.append(len(json.dumps(final)))
        self.assertLess(max(sizes) - min(sizes), 200)
        self.assertEqual(
            sum(
                e["name"] == "skills" and e["phase"] == "after" for e in audit["events"]
            ),
            3,
        )
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_semantic_feedback_requires_independent_material_evidence(self):
        from idp_agents.extraction import PATTERNS

        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        plan = make_candidate_plan(workspace.evidence)
        region = next(
            r
            for p in workspace.evidence.pages
            for r in p.regions
            if PATTERNS["total"].search(r.text)
        )
        for omitted in (False, True):
            with self.subTest(omitted=omitted):
                candidate = plan.model_copy(deep=True)
                if omitted:
                    next(
                        d
                        for d in candidate.decisions
                        if d.region_id == region.region_id
                    ).decision = "review"
                self.structured_arguments["SemanticReview"] = {
                    "verdict": "fail",
                    "issues": [
                        {
                            "region_id": region.region_id,
                            "explanation": "Inspect the printed total reading decision.",
                        }
                    ],
                }
                async with open_vllm_model() as model:
                    findings = await semantic_review(
                        model, candidate, workspace.evidence
                    )
                verdict, concern = findings
                self.assertEqual(
                    (verdict.code, verdict.message),
                    ("SEMANTIC_VERDICT", "Evaluator verdict: fail"),
                )
                self.assertEqual(concern.severity, "warning" if omitted else "info")
                self.assertEqual(concern.evidence_ids, [region.region_id])
        self.structured_arguments["SemanticReview"]["issues"][0][
            "region_id"
        ] = "unissued"
        async with open_vllm_model() as model:
            with self.assertRaisesRegex(ValueError, "invented"):
                await semantic_review(model, plan, workspace.evidence)

    async def test_semantic_review_reserves_budget_for_typed_output(self):
        original = self.respond

        def respond(request):
            response = original(request)
            body = response.json()
            if len(self.requests) == 1:
                body["choices"][0].update(
                    message={
                        "role": "assistant",
                        "content": "Observed reading review.",
                    },
                    finish_reason="stop",
                )
                body["usage"] = {
                    "prompt_tokens": 3183,
                    "completion_tokens": 2048,
                    "total_tokens": 5231,
                }
            return httpx.Response(200, json=body)

        self.respond = respond
        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        plan = make_candidate_plan(workspace.evidence)
        async with open_vllm_model() as model:
            findings = await semantic_review(model, plan, workspace.evidence)
        self.assertEqual(
            [(f.code, f.message) for f in findings],
            [("SEMANTIC_VERDICT", "Evaluator verdict: pass")],
        )
        self.assertEqual(len(self.requests), 2)
        self.assertEqual(
            self.requests[1]["tool_choice"]["function"]["name"], "SemanticReview"
        )
        self.assertTrue(all(client.is_closed for client in self.transports))

    async def test_semantic_budget_stop_reports_reason_and_usage(self):
        original = self.respond

        def respond(request):
            response = original(request)
            body = response.json()
            body["choices"][0].update(
                message={"role": "assistant", "content": "Observed reading review."},
                finish_reason="stop",
            )
            # Strands checks cumulative soft caps at the next turn boundary.
            body["usage"] = {
                "prompt_tokens": 17952,
                "completion_tokens": 2048,
                "total_tokens": 20000,
            }
            return httpx.Response(200, json=body)

        self.respond = respond
        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        plan = make_candidate_plan(workspace.evidence)
        async with open_vllm_model() as model:
            with self.assertRaisesRegex(
                RuntimeError, "limit_total_tokens; token usage:.*20000"
            ):
                await semantic_review(model, plan, workspace.evidence)
        self.assertEqual(len(self.requests), 1)
        self.assertTrue(all(client.is_closed for client in self.transports))

    def test_changed_page_reissues_complete_regions_and_checks_source(self):
        source = FIXTURES / "invoice-electronic.pdf"
        workspace = DocumentWorkspace(source, source.parent, sha256_file(source))
        inspect_invoice, probe_page = lab1_tools.make_pdf_tools(workspace)
        context = ToolContext(tool_use={}, agent=None, invocation_state={})
        before = inspect_invoice(workspace.sha256, context)
        with patch(
            "idp_agents.lab1_support.probe_ocr",
            return_value=[
                Region(
                    region_id="p01-ocr-001",
                    page=1,
                    method="ocr",
                    text="New OCR observation",
                )
            ],
        ):
            changed = probe_page(workspace.sha256, 1, context)
        self.assertEqual(len(before["pages"]), 1)
        self.assertEqual(len(changed["pages"]), 1)
        self.assertIn(
            "New OCR observation", [r["text"] for r in changed["pages"][0]["regions"]]
        )
        self.assertEqual(
            inspect_invoice(workspace.sha256, context)["unchanged_pages"], [1]
        )
        with self.assertRaises(PermissionError):
            inspect_invoice("0" * 64, context)
        with self.assertRaises(PermissionError):
            probe_page("0" * 64, 1, context)


if __name__ == "__main__":
    unittest.main()

"""Offline tests for participant-authored Lab 1 code, not live-model certification."""

from __future__ import annotations
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4
import pytest
import asyncio

from workshop import FIXTURES, ROOT  # completed copy of the participant package


def load(name):
    path = ROOT / "localzone/app" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


lab1_tools = load("lab1_tools")
lab1_planning = load("lab1_planning")
from idp_agents.identity import sha256_file
from idp_agents.planning import make_candidate_plan, validate_plan
from idp_agents.contracts import RegionDecision


@pytest.fixture
def workspace():
    p = FIXTURES / "invoice-electronic.pdf"
    return lab1_tools.DocumentWorkspace(p, p.parent, sha256_file(p))


def test_student_tool_checks_digest_and_page_range(workspace):
    good = workspace.sha256
    assert workspace.inspect(good)["document_sha256"] == good
    with pytest.raises(PermissionError):
        workspace.inspect("0" * 64)
    with pytest.raises(ValueError):
        workspace.probe_page(good, 0)
    with pytest.raises(ValueError):
        workspace.probe_page(good, 99)


def test_student_tool_rechecks_document_bytes(workspace, tmp_path):
    p = tmp_path / "mutating.pdf"
    p.write_bytes(workspace.path.read_bytes())
    digest = sha256_file(p)
    local = lab1_tools.DocumentWorkspace(p, tmp_path, digest)
    p.write_bytes(p.read_bytes() + b"changed")
    with pytest.raises((ValueError, PermissionError)):
        local.inspect(digest)


def test_cached_ocr_preserves_budget_and_rechecks_source(
    workspace, tmp_path, monkeypatch
):
    from idp_agents import lab1_support
    from idp_agents.contracts import Region

    path = tmp_path / "cached.pdf"
    path.write_bytes(workspace.path.read_bytes())
    digest = sha256_file(path)
    local = lab1_tools.DocumentWorkspace(path, tmp_path, digest, probe_budget=1)
    calls = []

    def read_page(*args):
        calls.append(args[-1])
        return [Region(region_id="p01-ocr-001", page=1, method="ocr", text="Invoice")]

    monkeypatch.setattr(lab1_support, "probe_ocr", read_page)
    first = local.probe_page(digest, 1)
    assert local.probe_page(digest, 1) == first
    assert local.probes_used == 1 and calls == [1]
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises((ValueError, PermissionError)):
        local.probe_page(digest, 1)
    assert calls == [1]


def test_student_evaluator_blocks_invented_region(workspace):
    baseline = make_candidate_plan(workspace.evidence)
    proposed = lab1_planning.ProposedPlan(
        strategies=baseline.strategies, decisions=baseline.decisions
    )
    plan, issues = lab1_planning.evaluate_proposal(proposed, workspace, uuid4().hex, 0)
    assert not issues
    validate_plan(plan, workspace.evidence)
    decisions = list(baseline.decisions)
    decisions[0] = RegionDecision(
        region_id="fabricated", decision="extract", reason="claimed"
    )
    forged = lab1_planning.ProposedPlan(
        strategies=baseline.strategies, decisions=decisions
    )
    with pytest.raises(ValueError):
        lab1_planning.evaluate_proposal(forged, workspace, uuid4().hex, 0)


def test_student_schema_rejects_unexpected_model_metadata(workspace):
    baseline = make_candidate_plan(workspace.evidence)
    with pytest.raises(ValueError):
        lab1_planning.ProposedPlan.model_validate(
            {
                "strategies": [x.model_dump() for x in baseline.strategies],
                "decisions": [x.model_dump() for x in baseline.decisions],
                "claimed_approval": True,
            }
        )


@pytest.mark.parametrize("stop_reason", ["end_turn", "tool_use"])
def test_student_optimizer_returns_early_on_valid_evidence(workspace, stop_reason):
    # Fake return tests controller decisions ONLY, never claims a model was executed.
    baseline = make_candidate_plan(workspace.evidence)
    proposal = lab1_planning.ProposedPlan(
        strategies=baseline.strategies, decisions=baseline.decisions
    )

    class TestAgent:
        count = 0
        messages = []

        async def invoke_async(self, prompt, **kwargs):
            self.count += 1
            audit["activated"] = True
            assert kwargs["limits"]["turns"] <= 8
            return SimpleNamespace(stop_reason=stop_reason, structured_output=proposal)

    a = TestAgent()
    audit = {"activated": True}
    ev, plan, attempts = asyncio.run(
        lab1_planning.evaluator_optimizer(a, audit, workspace)
    )
    assert a.count == 1
    assert attempts[0]["accepted"] is True
    validate_plan(plan, ev)


@pytest.mark.parametrize("stop_reason", ["end_turn", "tool_use"])
def test_student_optimizer_fails_closed_without_skill(workspace, stop_reason):
    baseline = make_candidate_plan(workspace.evidence)
    proposal = lab1_planning.ProposedPlan(
        strategies=baseline.strategies, decisions=baseline.decisions
    )

    class TestAgent:
        messages = []

        async def invoke_async(self, prompt, **kwargs):
            return SimpleNamespace(stop_reason=stop_reason, structured_output=proposal)

    with pytest.raises(RuntimeError, match="skill"):
        asyncio.run(
            lab1_planning.evaluator_optimizer(
                TestAgent(), {"activated": False}, workspace
            )
        )


@pytest.mark.parametrize(
    "stop_reason,has_output",
    [
        ("end_turn", False),
        ("tool_use", False),
        ("limit_turns", True),
        ("limit_output_tokens", True),
        ("limit_total_tokens", True),
        ("max_tokens", True),
        ("cancelled", True),
        ("interrupt", True),
    ],
)
def test_typed_calls_reject_missing_output_and_incomplete_stops(
    workspace, monkeypatch, stop_reason, has_output
):
    baseline = make_candidate_plan(workspace.evidence)
    proposal = lab1_planning.ProposedPlan(
        strategies=baseline.strategies, decisions=baseline.decisions
    )

    class TestAgent:
        def __init__(self, **kwargs):
            self.messages = []

        async def invoke_async(self, prompt, **kwargs):
            typed = (
                proposal
                if kwargs["structured_output_model"] is lab1_planning.ProposedPlan
                else lab1_planning.SemanticReview(verdict="pass", issues=[])
            )
            return SimpleNamespace(
                stop_reason=stop_reason,
                structured_output=typed if has_output else None,
                metrics=SimpleNamespace(
                    accumulated_usage={
                        "inputTokens": 3183,
                        "outputTokens": 2048,
                        "totalTokens": 5231,
                    }
                ),
            )

    with pytest.raises(RuntimeError):
        asyncio.run(
            lab1_planning.evaluator_optimizer(
                TestAgent(), {"activated": True}, workspace
            )
        )
    monkeypatch.setattr("strands.Agent", TestAgent)
    with pytest.raises(RuntimeError, match="Semantic review did not complete"):
        asyncio.run(lab1_planning.semantic_review(None, baseline, workspace.evidence))

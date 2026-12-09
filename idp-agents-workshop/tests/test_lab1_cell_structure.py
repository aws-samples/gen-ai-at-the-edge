"""Guard Lab 1 cell structure and module reconstruction."""

from pathlib import Path
import ast
import nbformat
import pytest
from IPython.core.inputtransformer2 import TransformerManager

from workshop import FIXTURES, ROOT  # completed copy of the participant package

NOTEBOOK = ROOT / "labs" / "Lab 1 - Build Test and Package the Planning Agent.ipynb"


def test_code_cells_are_small_and_preceded_by_description():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    code_cells = [c for c in notebook.cells if c.cell_type == "code"]
    assert len(code_cells) >= 30
    for index, cell in enumerate(notebook.cells):
        if cell.cell_type != "code":
            continue
        assert len(cell.source.splitlines()) <= 15, f"Cell {index} is too long"
        assert index > 0
        previous = notebook.cells[index - 1]
        assert previous.cell_type == "markdown"
        assert previous.source.strip(), index
        assert "Next code cell —" not in previous.source, index
    # Agent requests span coherent cells; retain the complete workflow assertions.
    source = "\n".join(cell.source for cell in code_cells)
    assert all(
        step in source
        for step in (
            "reviewer = Agent(",
            "await reviewer.invoke_async(",
            "Semantic review did not complete: {result.stop_reason}",
            'limits={"turns": 3, "output_tokens": 20000, "total_tokens": 20000}',
            "SemanticReview.model_validate(result.structured_output)",
            "prompt = (",
            "Activate the PDF skill before reading anything.",
            "Previous deterministic feedback: {feedback}",
            "await agent.invoke_async(",
            "structured_output_model=ProposedPlan",
        )
    )


def test_every_agent_invocation_has_the_approved_cumulative_budgets():
    import re

    invocations = 0
    for path in sorted((ROOT / "labs").glob("Lab [1-4]*.ipynb")):
        notebook = nbformat.read(path, as_version=4)
        source = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )
        for match in re.finditer(r"limits=(\{[^}]+\})", source):
            limits = ast.literal_eval(match[1])
            assert limits["output_tokens"] == limits["total_tokens"] == 20000
            assert limits["turns"] > 0
            invocations += 1
    assert invocations == 7


@pytest.mark.parametrize(
    ("notebook_path", "modules"),
    [
        (NOTEBOOK, ("lab1_tools", "lab1_agent", "lab1_planning")),
        (
            ROOT / "labs/Lab 2 - Extract Validate and Export Invoice Data.ipynb",
            ("lab2_extraction",),
        ),
    ],
)
def test_incremental_modules_start_clean_and_append_in_order(notebook_path, modules):
    notebook = nbformat.read(notebook_path, as_version=4)
    for module in modules:
        paths = []
        fragments = []
        for cell in notebook.cells:
            if cell.cell_type == "code" and cell.source.startswith("%%writefile"):
                header = cell.source.splitlines()[0]
                if header.endswith(f"../localzone/app/{module}.py"):
                    paths.append(header)
                    transformed = TransformerManager().transform_cell(cell.source)
                    call = ast.parse(transformed).body[0].value
                    fragments.append(ast.literal_eval(call.args[2]))
        assert len(paths) >= 3
        assert paths[0] == f"%%writefile ../localzone/app/{module}.py"
        assert all(
            line == f"%%writefile -a ../localzone/app/{module}.py" for line in paths[1:]
        )
        assert (
            "".join(fragments) == (ROOT / "localzone/app" / f"{module}.py").read_text()
        )


def test_first_cell_installs_locked_dependencies_and_initializes_feedback():
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    first = next(c for c in notebook.cells if c.cell_type == "code")
    assert "lab1-dependency-install" in first.metadata.get("tags", [])
    assert first.source.splitlines()[:4] == [
        "%pip install --require-hashes -r ../support/studio-requirements.lock",
        'assert _exit_code == 0, "Dependency installation failed. Stop here."',
        "%pip install --no-deps --no-build-isolation -e ..",
        'assert _exit_code == 0, "Workshop package installation failed. Stop here."',
    ]
    assert "enable_notebook_feedback(1)" in first.source
    assert "observe = lab_feedback.observe" in first.source
    assert "OUTPUTS.mkdir(exist_ok=True)" in first.source
    assert "verify_workshop_dependencies" not in "\n".join(
        c.source for c in notebook.cells
    )


def test_notebooks_do_not_offer_model_free_workflows():
    import re

    for path in (ROOT / "labs").glob("*.ipynb"):
        notebook = nbformat.read(path, as_version=4)
        source = "\n".join(cell.source for cell in notebook.cells)
        assert not re.search(
            r"RUN_LIVE_STRANDS|SIMULATED_OPERATOR_APPROVAL|OFFLINE\s+ONLY|offline.baseline",
            source,
            re.I,
        ), path.name


def test_all_labs_select_the_provisioned_workshop_kernel():
    paths = sorted((ROOT / "labs").glob("Lab [1-4]*.ipynb"))
    assert len(paths) == 4
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        assert notebook.metadata.kernelspec == {
            "display_name": "IDP agents (Python 3.12)",
            "language": "python",
            "name": "idp-agents",
        }, path.name


def test_forged_region_exercise_uses_observed_plan_and_matching_workspace():
    from types import SimpleNamespace

    from idp_agents.contracts import Region
    from idp_agents.identity import sha256_file
    from idp_agents.lab1_support import load_participant_module
    from idp_agents.pdf_worker import add_ocr_evidence, profile_document
    from idp_agents.planning import make_candidate_plan

    source = ROOT / "labs/invoices/invoice-ocr.pdf"
    initial = profile_document(source, source.parent, sha256_file(source))
    deterministic = make_candidate_plan(initial)
    assert deterministic.decisions == []
    observed = add_ocr_evidence(
        initial.model_copy(deep=True),
        1,
        [Region(region_id="p1-ocr-1", page=1, method="ocr", text="Invoice: INV-1")],
    )
    live_workspace = SimpleNamespace(evidence=observed)
    planning = load_participant_module(ROOT, "lab1_planning")
    observations = []

    def evaluate(proposal, workspace, *args):
        assert workspace is live_workspace
        return planning.evaluate_proposal(proposal, workspace, *args)

    scope = {
        "deterministic": deterministic,
        "workspace": SimpleNamespace(evidence=initial),
        "live_plan": make_candidate_plan(observed),
        "LIVE_WORKSPACE": live_workspace,
        "lab1_planning": SimpleNamespace(
            ProposedPlan=planning.ProposedPlan, evaluate_proposal=evaluate
        ),
        "observe": lambda *args: observations.append(args),
    }
    notebook = nbformat.read(NOTEBOOK, as_version=4)
    for identifier in ("lab1c0086", "lab1-invented-region-check"):
        cell = next(c for c in notebook.cells if c.get("id") == identifier)
        # Execute only the two repository-owned exercise cells selected above.
        exec(cell.source, scope)  # nosec B102
    assert len(observations) == 1
    assert observations[0][0] == "PASS — invented evidence blocked:"

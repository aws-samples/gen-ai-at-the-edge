"""The Lab 2 release evaluation: cases, the deterministic criterion and field metrics.

These tests use fake task results. They check the evaluation code, not the live agents.
"""

import asyncio
import json
import shutil

import pytest

from idp_agents import release_evaluation as rel
from workshop import DEV, ROOT  # completed copy of the participant package

NOTEBOOK = next((ROOT / "labs").glob("Lab 2*.ipynb"))
EVALUATION = rel.load_cases(ROOT)
CASES = {case["id"]: case for case in EVALUATION["cases"]}


def cell(cell_id):
    book = json.loads(NOTEBOOK.read_text())
    return "".join(next(c for c in book["cells"] if c["id"] == cell_id)["source"])


def passing_output(case):
    """The outcome that a correct run of both agents produces for a case."""
    expected = case["expected"]
    if expected["route"] == "export":
        fields = {k: v for k, v in case["fields"].items() if v is not None}
        return rel.outcome("export", case["trajectory"], fields=fields)
    return rel.outcome(
        expected["stage"], case["trajectory"], reasons=[expected["reason"]]
    )


def test_the_set_has_three_exports_and_two_reviews_with_checked_invoices():
    routes = [c["expected"]["route"] for c in EVALUATION["cases"]]
    assert routes.count("export") == 3 and routes.count("review") == 2
    stages = {
        c["expected"]["stage"] for c in EVALUATION["cases"] if "reason" in c["expected"]
    }
    assert stages == {"planning", "extraction"}
    for case in EVALUATION["cases"]:
        assert rel.case_pdf(ROOT, case).is_file()
        assert list(case["fields"]) == EVALUATION["fields"]


def test_ground_truth_matches_the_generated_invoices():
    generated = DEV / "evaluation/invoices"
    for case_id, name in (
        ("second-scan", "invoice-second-scan"),
        ("missing-invoice-number", "invoice-missing-number"),
        ("inconsistent-total", "invoice-inconsistent-total"),
    ):
        truth = json.loads((generated / f"{name}.json").read_text())
        assert truth["document_sha256"] == CASES[case_id]["sha256"]
        assert (
            truth["values"]["printed_invoice_total"]
            == CASES[case_id]["fields"]["total"]
        )


def test_case_pdf_rejects_changed_invoices_and_paths_outside_labs(tmp_path):
    case = dict(CASES["native-text"])
    with pytest.raises(ValueError, match="inside labs"):
        rel.case_pdf(ROOT, {**case, "file": "../pyproject.toml"})
    root = tmp_path / "workshop"
    shutil.copytree(ROOT / "labs/evaluation", root / "labs/evaluation")
    (root / "labs" / case["file"]).write_bytes(b"%PDF-1.4 changed")
    with pytest.raises(ValueError, match="SHA-256 differs"):
        rel.case_pdf(root, case)


def test_amounts_compare_as_decimals_and_name_each_mismatch():
    case, amounts = CASES["native-text"], EVALUATION["amount_fields"]
    output = passing_output(case)["output"]
    assert rel.amount_mismatches(output, case, amounts) == []
    output["fields"]["total"] = "220.0"
    assert rel.amount_mismatches(output, case, amounts) == []
    output["fields"].update(total="22.00", tax=None)
    assert rel.amount_mismatches(output, case, amounts) == [
        "total: exported 22.00, printed 220.00",
        "tax: exported None, printed 20.00",
    ]
    stopped = rel.outcome("planning", [], reasons=["No plan"])["output"]
    assert "stopped at planning" in rel.amount_mismatches(stopped, case, amounts)[0]


def test_field_metrics_count_true_false_positives_and_false_negatives():
    outputs = {c: passing_output(CASES[c])["output"] for c in CASES}
    perfect = rel.field_metrics(EVALUATION, outputs)
    assert perfect["overall"]["fp"] == perfect["overall"]["fn"] == 0
    assert set(perfect["per_invoice"]) == {
        "scanned-reference",
        "native-text",
        "second-scan",
    }
    # A partly read supplier name is one false positive and one false negative.
    outputs["second-scan"]["fields"]["supplier_name"] = "FACILITY PRODUCTS"
    # An extra value for a field that is not printed is a false positive only.
    outputs["native-text"]["fields"]["due_date"] = "01 Jan 2027"
    metrics = rel.field_metrics(EVALUATION, outputs)
    assert metrics["per_field"]["supplier_name"]["fp"] == 1
    assert metrics["per_field"]["supplier_name"]["fn"] == 1
    assert metrics["per_field"]["due_date"] == {
        **metrics["per_field"]["due_date"],
        "fp": 1,
        "fn": 0,
    }
    second = metrics["per_invoice"]["second-scan"]
    assert second["precision"] == second["recall"] == 7 / 8  # 8 printed fields.


def run_notebook_experiment(outputs):
    """Run the notebook's Case and ReleaseCriterion cells with a fake task."""
    namespace = {"evaluation": EVALUATION, "observe": lambda *args: None}
    exec(cell("lab2-eval-modules").split("\n# The release")[0], namespace)
    for cell_id in ("lab2-eval-cases", "lab2-eval-criterion"):
        exec(cell(cell_id), namespace)
    from strands_evals import Experiment

    async def task(case):
        assert case.metadata["sha256"] == CASES[case.name]["sha256"]
        return outputs[case.name]

    experiment = Experiment(
        cases=namespace["cases"],
        evaluators=[namespace["ReleaseCriterion"](name="release_criterion")],
    )
    report = asyncio.run(experiment.run_evaluations_async(task, max_workers=1))
    return rel.release_summary(report, EVALUATION, "release_criterion")


def test_notebook_criterion_passes_correct_runs_and_names_each_failure():
    outputs = {c: passing_output(CASES[c]) for c in CASES}
    summary = run_notebook_experiment(outputs)
    assert summary["criterion_met"] is True
    assert summary["evaluation_sha256"] == EVALUATION["sha256"]
    outputs["scanned-reference"]["output"]["fields"]["total"] = "201.00"
    outputs["missing-invoice-number"] = rel.outcome("extraction", [], reasons=["other"])
    failed = run_notebook_experiment(outputs)
    assert failed["criterion_met"] is False
    verdicts = {c["id"]: c["evaluators"]["release_criterion"] for c in failed["cases"]}
    assert not verdicts["scanned-reference"]["passed"]
    assert "total: exported 201.00" in verdicts["scanned-reference"]["reason"]
    assert not verdicts["missing-invoice-number"]["passed"]
    assert all(verdicts[c]["passed"] for c in ("native-text", "second-scan"))


def test_report_renders_routes_and_metrics_without_color_alone():
    outputs = {c: passing_output(CASES[c]) for c in CASES}
    html = rel.release_report(run_notebook_experiment(outputs)).data
    assert "Release criterion met" in html and "Field metrics" in html
    assert "release_criterion" in html and "Pass" in html


def test_planner_trajectory_keeps_admitted_calls_in_order():
    audit = {
        "events": [
            {"name": "inspect_invoice", "phase": "before", "blocked": True},
            {"name": "skills", "phase": "before", "blocked": False},
            {"name": "skills", "phase": "after", "blocked": False},
            {"name": "inspect_invoice", "phase": "before", "blocked": False},
        ]
    }
    assert rel.planner_trajectory(audit) == ["skills", "inspect_invoice"]


def test_the_output_judge_sees_key_values_only_for_exports():
    export = rel.judge_expectation(CASES["native-text"])
    assert export == {
        "stage": "export",
        "route": "export",
        "invoice_number": "INV-2026-1842",
        "total": "220.00",
    }
    review = rel.judge_expectation(CASES["inconsistent-total"])
    assert review == CASES["inconsistent-total"]["expected"]

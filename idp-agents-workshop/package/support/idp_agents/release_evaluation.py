"""Support for the Lab 2 release evaluation: cases, amount checks, field metrics, report.

The evaluation set holds five fictional invoices with the values each one prints and the
outcome it must reach. The agents receive only the PDF. Python compares the exported
amounts as Decimal values, so the release criterion never depends on a model's judgment.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .planning import assess_plan

CASES_FILE = "labs/evaluation/cases.json"
REVIEW_PREFIX = "EXTRACTION_REVIEW_REQUIRED: "


def load_cases(root: Path) -> dict:
    """Load the evaluation set and confirm the SHA-256 of every invoice."""
    data = json.loads((Path(root) / CASES_FILE).read_text())
    if data.get("schema") != "idp-release-evaluation-v1":
        raise ValueError("Unsupported release evaluation schema")
    for case in data["cases"]:
        if case_pdf(root, case) is None:
            raise ValueError(f"Case {case['id']} has no invoice")
    data["sha256"] = hashlib.sha256((Path(root) / CASES_FILE).read_bytes()).hexdigest()
    return data


def case_pdf(root: Path, case: dict) -> Path:
    """Return the case's invoice inside labs/ after checking its SHA-256."""
    labs = (Path(root) / "labs").resolve()
    pdf = (labs / case["file"]).resolve()
    if not pdf.is_relative_to(labs) or pdf.suffix != ".pdf":
        raise ValueError(f"Case {case['id']} must name a PDF inside labs/")
    if hashlib.sha256(pdf.read_bytes()).hexdigest() != case["sha256"]:
        raise ValueError(f"Case {case['id']}: invoice SHA-256 differs from the case")
    return pdf


def planner_trajectory(audit: dict) -> list[str]:
    """Tool calls that the planning agent's hooks admitted, in order."""
    return [
        event["name"]
        for event in audit["events"]
        if event["phase"] == "before" and not event["blocked"]
    ]


def judge_expectation(case: dict) -> dict:
    """What the output judge compares: key values for an export, the reason for a review."""
    keys = ("invoice_number", "total") if case["expected"]["route"] == "export" else ()
    return {**case["expected"], **{k: case["fields"][k] for k in keys}}


def review_reasons(plan, evidence) -> list[str]:
    """Independent findings that keep a plan from acceptance."""
    return [
        f.message
        for f in assess_plan(plan, evidence)
        if f.severity in ("warning", "blocker")
    ]


def outcome(stage: str, trajectory: list[str], *, reasons=(), fields=None) -> dict:
    """The task result that Strands Evals passes to every evaluator."""
    route = "export" if stage == "export" else "review"
    output = {"stage": stage, "route": route, "reasons": list(reasons)}
    if fields is not None:
        output["fields"] = dict(fields)
    return {"output": output, "trajectory": trajectory}


def _amount(value) -> Decimal | None:
    if value is None:
        return None
    try:
        return Decimal(str(value).replace(",", "")).quantize(Decimal("0.01"))
    except InvalidOperation:
        return None


def amount_mismatches(actual: dict, case: dict, amount_fields: list[str]) -> list[str]:
    """Name each exported amount that differs from the printed value, as Decimal."""
    if actual.get("route") != "export":
        return [f"Expected an export, the run stopped at {actual.get('stage')}"]
    exported = actual.get("fields", {})
    problems = []
    for name in amount_fields:
        printed, value = case["fields"][name], exported.get(name)
        if printed is None and value is None:
            continue
        if _amount(value) is None or _amount(value) != _amount(printed):
            problems.append(f"{name}: exported {value}, printed {printed}")
    return problems


def _scores(tp: int, fp: int, fn: int) -> dict:
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _same(name, value, printed, amount_fields) -> bool:
    if name in amount_fields:
        return _amount(value) is not None and _amount(value) == _amount(printed)
    return value == printed


def field_metrics(evaluation: dict, outputs: dict[str, dict]) -> dict:
    """Precision, recall and F1 for each field and each invoice that should export.

    A correct exported value is a true positive. A wrong value, or a value for a field
    the invoice does not print, is a false positive. A printed value that is missing or
    wrong in the export is a false negative.
    """
    amount_fields = evaluation["amount_fields"]
    counts = {}
    for case in evaluation["cases"]:
        if case["expected"]["route"] != "export":
            continue
        exported = (outputs.get(case["id"]) or {}).get("fields", {})
        for name in evaluation["fields"]:
            value, printed = exported.get(name), case["fields"][name]
            correct = value is not None and _same(name, value, printed, amount_fields)
            row = (
                int(correct),
                int(value is not None and not correct),
                int(printed is not None and not correct),
            )
            for key in ((case["id"], None), (None, name), (None, None)):
                counts[key] = [a + b for a, b in zip(counts.get(key, (0, 0, 0)), row)]
    result = {key: _scores(*value) for key, value in counts.items()}
    return {
        "per_invoice": {k[0]: v for k, v in result.items() if k[0]},
        "per_field": {k[1]: v for k, v in result.items() if k[1]},
        "overall": result.get((None, None)),
    }


def release_summary(report, evaluation: dict, criterion_name: str) -> dict:
    """Collect each case's outcome, every evaluator result and the field metrics."""
    cases = {
        c["id"]: {"id": c["id"], "expected": c["expected"]} for c in evaluation["cases"]
    }
    for row, score, passed, reason in zip(
        report.cases, report.scores, report.test_passes, report.reasons
    ):
        entry = cases[row["name"]]
        entry["outcome"] = row.get("actual_output")
        entry["trajectory"] = row.get("actual_trajectory")
        entry.setdefault("evaluators", {})[row["evaluator"]] = {
            "score": score,
            "passed": bool(passed),
            "reason": str(reason)[:600],
        }
    met = [
        case.get("evaluators", {}).get(criterion_name, {}).get("passed") is True
        for case in cases.values()
    ]
    outputs = {k: v.get("outcome") for k, v in cases.items()}
    return {
        "schema": "idp-release-evaluation-report-v1",
        "evaluation_sha256": evaluation["sha256"],
        "criterion": criterion_name,
        "criterion_met": len(met) == len(evaluation["cases"]) and all(met),
        "cases": list(cases.values()),
        "field_metrics": field_metrics(evaluation, outputs),
    }


def release_report(summary: dict):
    """Render the evaluator results and field metrics as accessible tables."""
    from html import escape

    from IPython.display import HTML

    from .progress import _STYLE, _table

    names = sorted({n for c in summary["cases"] for n in c.get("evaluators", {})})
    rows = [
        (
            case["id"],
            case["expected"]["route"],
            (case.get("outcome") or {}).get("route", "error"),
            *(
                (
                    "Pass"
                    if case.get("evaluators", {}).get(n, {}).get("passed")
                    else "Fail"
                )
                for n in names
            ),
        )
        for case in summary["cases"]
    ]
    metrics = summary["field_metrics"]
    fields = [
        (
            name,
            s["tp"],
            s["fp"],
            s["fn"],
            f"{s['precision']:.2f}",
            f"{s['recall']:.2f}",
            f"{s['f1']:.2f}",
        )
        for name, s in {
            **metrics["per_field"],
            "All fields": metrics["overall"],
        }.items()
    ]
    verdict = (
        "Release criterion met"
        if summary["criterion_met"]
        else "Release criterion not met"
    )
    return HTML(
        '<section class="idp-progress" aria-label="Release evaluation">'
        f'{_STYLE}<h3>Release evaluation</h3><p role="status"><strong>'
        f"{escape(verdict)}</strong></p>"
        + _table(("Case", "Expected route", "Actual route", *names), rows)
        + "<h4>Field metrics for the invoices that should export</h4>"
        + _table(("Field", "TP", "FP", "FN", "Precision", "Recall", "F1"), fields)
        + "</section>"
    )

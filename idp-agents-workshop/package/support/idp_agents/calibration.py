"""Labeled extraction plans for calibrating the Lab 1 plan evaluator.

Each case is the accepted baseline plan with decision changes. Changes select
regions by printed role or text, never by region ID, so the cases apply to the
evidence that the participant's own OCR run produces.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from .contracts import DocumentEvidence, ExtractionPlanV2, Finding, RegionDecision
from .extraction import PATTERNS, TABLE_ROW, letterhead_names
from .planning import make_candidate_plan

# Planner-style reasons, so the evaluator never reads the label rationale.
REASONS = {
    "extract": "Relevant invoice signal",
    "review": "Needs review",
    "exclude": "Not invoice evidence",
}


def load_labels(path: Path) -> dict:
    labels = json.loads(Path(path).read_text())
    if labels.get("schema") != "idp-labeled-plans-v1":
        raise ValueError("Unsupported labeled plan schema")
    for case in labels["cases"]:
        if case["label"] not in ("pass", "fail"):
            raise ValueError(f"Case {case['id']} needs a pass or fail label")
    return labels


def roles(evidence: DocumentEvidence) -> dict[str, set[str]]:
    """Printed roles per region, detected as assess_plan detects them."""
    found = {}
    for page in evidence.pages:
        names = letterhead_names(page.regions)
        for region in page.regions:
            role = {k for k, p in PATTERNS.items() if p.search(region.text)}
            if TABLE_ROW.fullmatch(region.text):
                role.add("line_item")
            if region.region_id in names:
                role.add("supplier_name")
            found[region.region_id] = role
    return found


def build_plan(case: dict, evidence: DocumentEvidence) -> ExtractionPlanV2:
    """Apply one case's changes to the baseline plan; every change must match."""
    plan = make_candidate_plan(evidence)
    texts = {r.region_id: r.text for p in evidence.pages for r in p.regions}
    found = roles(evidence)
    decisions = {d.region_id: d for d in plan.decisions}
    for change in case["changes"]:
        selected = [
            rid
            for rid, d in decisions.items()
            if ("role" not in change or change["role"] in found[rid])
            and ("text" not in change or re.search(change["text"], texts[rid]))
            and ("from" not in change or d.decision == change["from"])
        ]
        if not selected:
            raise ValueError(f"Case {case['id']}: a change matched no region")
        for rid in selected:
            decisions[rid] = RegionDecision(
                region_id=rid,
                decision=change["decision"],
                reason=REASONS[change["decision"]],
            )
    return plan.model_copy(update={"decisions": list(decisions.values())})


def changed_regions(case: dict, evidence: DocumentEvidence) -> set[str]:
    baseline = {
        d.region_id: d.decision for d in make_candidate_plan(evidence).decisions
    }
    plan = build_plan(case, evidence)
    return {d.region_id for d in plan.decisions if d.decision != baseline[d.region_id]}


def verdict_of(findings: list[Finding]) -> str:
    """Return the evaluator's recorded verdict; exactly one must be present."""
    verdicts = [f.message for f in findings if f.code == "SEMANTIC_VERDICT"]
    allowed = {f"Evaluator verdict: {v}": v for v in ("pass", "fail")}
    if len(verdicts) != 1 or verdicts[0] not in allowed:
        raise ValueError("The evaluator returned no single pass or fail verdict")
    return allowed[verdicts[0]]


def agreement(labels: dict, verdicts: dict[str, str]) -> dict:
    """Compare evaluator verdicts with the labels as binary pass and fail decisions."""
    cases = labels["cases"]
    if set(verdicts) != {case["id"] for case in cases}:
        raise ValueError("Every labeled case needs exactly one evaluator verdict")
    counts = {
        (label, judged): 0 for label in ("pass", "fail") for judged in ("pass", "fail")
    }
    for case in cases:
        counts[(case["label"], verdicts[case["id"]])] += 1
    labeled = {
        label: sum(counts[(label, j)] for j in ("pass", "fail"))
        for label in ("pass", "fail")
    }
    return {
        "cases": len(cases),
        "agreement": (counts[("pass", "pass")] + counts[("fail", "fail")]) / len(cases),
        # A false pass lets a defective plan through the evaluator: the costly error.
        "false_pass": counts[("fail", "pass")],
        "false_fail": counts[("pass", "fail")],
        "fail_detection": counts[("fail", "fail")] / labeled["fail"],
        "pass_retention": counts[("pass", "pass")] / labeled["pass"],
        "disagreements": [
            case["id"] for case in cases if verdicts[case["id"]] != case["label"]
        ],
    }


def calibration_report(labels: dict, verdicts: dict[str, str], result: dict):
    """Render each case beside its verdict, then the agreement measures."""
    from IPython.display import HTML

    from .progress import _STYLE, _table

    rows = [
        (
            case["id"],
            case["label"],
            verdicts[case["id"]],
            "Agree" if verdicts[case["id"]] == case["label"] else "Disagree",
        )
        for case in labels["cases"]
    ]
    measures = [
        ("Agreement", f"{result['agreement']:.0%} of {result['cases']} cases"),
        ("Labeled fail cases judged fail", f"{result['fail_detection']:.0%}"),
        ("Labeled pass cases judged pass", f"{result['pass_retention']:.0%}"),
        ("False pass (defective plan judged pass)", result["false_pass"]),
        ("False fail (sound plan judged fail)", result["false_fail"]),
    ]
    return HTML(
        '<section class="idp-progress" aria-label="Evaluator calibration">'
        f"{_STYLE}<h3>Evaluator calibration</h3>"
        + _table(("Case", "Label", "Evaluator verdict", "Comparison"), rows)
        + _table(("Measure", "Value"), measures)
        + "</section>"
    )

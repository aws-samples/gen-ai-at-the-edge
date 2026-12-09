"""Chained, evidence-bound invoice selection and deterministic validation."""

from __future__ import annotations
from decimal import Decimal, InvalidOperation
import re
from .contracts import (
    DocumentEvidence,
    ExtractionPlanV2,
    Candidate,
    FieldSelection,
    ExportV1,
)
from .planning import INSTRUCTION_LIKE, validate_plan

DATE = r"(\d{1,2}\s+[A-Za-z]{3,9}\s+\d{4})"
PATTERNS = {
    "invoice_number": re.compile(
        r"(?:invoice\s*number\s*[:#-]|invoice\s*no\b\.?\s*[:#-]?|invoice\s*#)"
        r"\s*([A-Za-z0-9][A-Za-z0-9./_-]*)",
        re.I,
    ),
    "purchase_order": re.compile(
        r"(?:purchase\s*order\s*[:#-]|po\s*number\s*[:#-]|po\s*no\b\.?\s*[:#-]?|po\s*#)"
        r"\s*([A-Za-z0-9][A-Za-z0-9./_-]*)",
        re.I,
    ),
    "subtotal": re.compile(r"\bsubtotal\s*[:$ ]+([\d,]+\.\d{2})\b", re.I),
    "tax": re.compile(r"\btax\s*[:$ ]+([\d,]+\.\d{2})\b", re.I),
    "total": re.compile(r"(?<!sub)\btotal\s*[:$ ]+([\d,]+\.\d{2})\b", re.I),
    "line_item": re.compile(
        r"\bItem:\s*(.+?\|\s*Qty:\s*\d+\s*\|\s*Unit:\s*[\d,]+\.\d{2}\s*\|\s*Amount:\s*[\d,]+\.\d{2})",
        re.I,
    ),
    "issued_date": re.compile(r"\bissued?(?:\s+date)?\s*:\s*" + DATE, re.I),
    "due_date": re.compile(r"\bdue(?:\s+date)?\s*:\s*" + DATE, re.I),
    "supplier_address": re.compile(
        r"\b(\d+\s[^,|]{2,60},\s[^,|]{2,40},\s[A-Z]{2}\s\d{5})\b"
    ),
}
# Contact details also appear in running text, so planning does not require them.
CONTACT_PATTERNS = {"supplier_email": re.compile(r"\b([\w.+-]+@[\w-]+(?:\.[\w-]+)+)\b")}
NAME = re.compile(r"[A-Za-z][A-Za-z0-9 &.,'-]{1,79}")
HEADER_ROLES = (
    "supplier_name",
    "supplier_address",
    "supplier_email",
    "issued_date",
    "due_date",
)

TABLE_ROW = re.compile(
    r"^(ITEM-[A-Za-z0-9_-]+)[,:]?\s+(.+?)\s+"
    r"(?P<quantity>\d+)\s+(?P<unit>[\d,]+\.\d{2})\s+"
    r"(?P<amount>[\d,]+\.\d{2})$",
    re.I,
)
LABELED_ROW = re.compile(
    r"Qty:\s*(?P<quantity>\d+)\s*\|\s*Unit:\s*(?P<unit>[\d,]+\.\d{2})"
    r"\s*\|\s*Amount:\s*(?P<amount>[\d,]+\.\d{2})",
    re.I,
)


def letterhead_names(regions) -> set[str]:
    """Identify lines that read as a name directly above a supplier address."""
    return {
        above.region_id
        for above, below in zip(regions, regions[1:])
        if above.method == below.method
        and PATTERNS["supplier_address"].search(below.text)
        and NAME.fullmatch(above.text)
        and not INSTRUCTION_LIKE.search(above.text)
    }


def issue_candidates(pages, keep=lambda page, region: True) -> list[Candidate]:
    """Issue each supported printed value with the region that shows it."""
    result = []
    for page in pages:
        names = letterhead_names(page.regions)
        for r in page.regions:
            if not keep(page, r):
                continue
            for role, pattern in (PATTERNS | CONTACT_PATTERNS).items():
                for match in pattern.finditer(r.text):
                    result.append(
                        Candidate(
                            candidate_id=f"{r.region_id}:{role}:{match.start()}",
                            region_id=r.region_id,
                            role=role,
                            value=match.group(1),
                            source_label=r.text[:120],
                        )
                    )
            for role, issued in (
                ("line_item", TABLE_ROW.fullmatch(r.text)),
                ("supplier_name", r.region_id in names),
            ):
                if issued:
                    result.append(
                        Candidate(
                            candidate_id=f"{r.region_id}:{role}:0",
                            region_id=r.region_id,
                            role=role,
                            value=r.text,
                            source_label=r.text[:120],
                        )
                    )
    # Header copies that disagree are not issued; the financial export continues.
    for role in HEADER_ROLES:
        if len({c.value for c in result if c.role == role}) > 1:
            result = [c for c in result if c.role != role]
    return result


def candidate_catalog(
    plan: ExtractionPlanV2, evidence: DocumentEvidence
) -> list[Candidate]:
    validate_plan(plan, evidence, require_validated=True)
    decisions = {d.region_id: d.decision for d in plan.decisions}
    readers = {s.page: s.method for s in plan.strategies}
    return issue_candidates(
        evidence.pages,
        lambda page, r: decisions[r.region_id] == "extract"
        and readers[page.page] in (r.method, "hybrid"),
    )


def validate_catalog(plan, evidence, catalog) -> None:
    """Check source binding and label context against the accepted reading policy."""
    if catalog != candidate_catalog(plan, evidence):
        raise PermissionError(
            "Candidate catalog is not the trusted catalog derived from admitted evidence"
        )


def line_item_rows(catalog: list[Candidate]) -> list[dict]:
    """Present supported printed rows without changing the export or its checks."""
    rows = []
    for candidate in catalog:
        if candidate.role != "line_item":
            continue
        table = TABLE_ROW.fullmatch(candidate.value)
        match = table or LABELED_ROW.search(candidate.value)
        if match is None:
            raise ValueError("Unsupported line item presentation")
        rows.append(
            {
                "candidate_id": candidate.candidate_id,
                "region_id": candidate.region_id,
                "description": (
                    f"{table[1]} {table[2]}"
                    if table
                    else candidate.value.split("|")[0].strip()
                ),
                "quantity": match["quantity"],
                "unit_price": match["unit"],
                "amount": match["amount"],
            }
        )
    return rows


def selection_validation_view(selection, catalog, route):
    """Attribute UI markers only where the failed selection identifies a source."""
    feedback = route.get("feedback", "")
    failed = []
    for field, cid in selection.model_dump().items():
        role = field.removesuffix("_id")
        for candidate in catalog:
            if (candidate.candidate_id == cid and candidate.role != role) or (
                cid is None
                and candidate.role == role
                and feedback.startswith(f"SELECTION_MISSING: Printed {role} must be")
            ):
                failed.append(candidate.region_id)
    return {
        "route": route["route"],
        "feedback": feedback,
        "checks": route.get("checks", {}),
        "failed_region_ids": sorted(set(failed)),
        "review_region_ids": sorted(
            {
                c.region_id
                for c in catalog
                if feedback == f"FIELD_AMBIGUITY: conflicting printed {c.role} values"
            }
        ),
    }


def select_fields(catalog: list[Candidate]) -> FieldSelection:
    """Deterministic baseline. Live Strands may propose IDs through the same contract."""
    chosen = {}
    for role in ("invoice_number", "total", "subtotal", "tax"):
        matches = [x for x in catalog if x.role == role]
        if not matches and role in ("subtotal", "tax"):
            chosen[role + "_id"] = None
            continue
        distinct = {c.value for c in matches}
        if len(distinct) != 1:
            raise ValueError(
                f"{role}: expected one unambiguous printed value, got {len(distinct)}"
            )
        chosen[role + "_id"] = matches[0].candidate_id
    po = [x for x in catalog if x.role == "purchase_order"]
    if len({x.value for x in po}) > 1:
        raise ValueError("Ambiguous purchase order")
    chosen["purchase_order_id"] = po[0].candidate_id if po else None
    for role in HEADER_ROLES:  # Issued header candidates already agree.
        found = [x for x in catalog if x.role == role]
        chosen[role + "_id"] = found[0].candidate_id if found else None
    return FieldSelection(**chosen)


def _amount(value: str) -> Decimal:
    try:
        x = Decimal(value.replace(",", ""))
    except InvalidOperation as exc:
        raise ValueError("Invalid financial amount") from exc
    if not x.is_finite() or x < 0 or x.as_tuple().exponent < -2:
        raise ValueError("Unsupported monetary amount")
    return x.quantize(Decimal("0.01"))


def resolve_and_validate(
    selection: FieldSelection, catalog: list[Candidate]
) -> tuple[dict, dict]:
    selection = FieldSelection.model_validate(selection.model_dump())
    catalog = [Candidate.model_validate(c.model_dump()) for c in catalog]
    by_id = {c.candidate_id: c for c in catalog}
    if len(by_id) != len(catalog):
        raise ValueError("Duplicate candidate ID")
    values, ids = {}, {}
    for field, cid in selection.model_dump().items():
        if cid is None:
            continue
        role = field.removesuffix("_id")
        if cid not in by_id or by_id[cid].role != role:
            raise ValueError(
                f"SELECTION_INVALID: Unissued candidate or field-role mismatch: {field}"
            )
        values[role] = by_id[cid].value
        ids[role] = cid
    for role in ("invoice_number", "total", "subtotal", "tax", "purchase_order"):
        issued = {c.value for c in catalog if c.role == role}
        if len(issued) > 1:
            raise ValueError(f"FIELD_AMBIGUITY: conflicting printed {role} values")
    for role in ("subtotal", "tax", "purchase_order", *HEADER_ROLES):
        issued = [c.candidate_id for c in catalog if c.role == role]
        if issued and role not in values:
            # Name the issued IDs so a correction can select one. Values stay in Python.
            raise ValueError(
                f"SELECTION_MISSING: Printed {role} must be selected. "
                f"Issued {role} candidate IDs: {issued}"
            )
    total = _amount(values["total"])
    if "subtotal" in values and "tax" in values:
        if _amount(values["subtotal"]) + _amount(values["tax"]) != total:
            raise ValueError("Printed subtotal + tax != printed total")
    # Prove each printed line amount and reconcile all issued lines to subtotal.
    lines = [c.value for c in catalog if c.role == "line_item"]
    if not lines:
        raise ValueError("LINE_AMOUNT cannot pass without observed line-item evidence")
    line_total = Decimal("0.00")
    for text in lines:
        match = LABELED_ROW.search(text) or TABLE_ROW.fullmatch(text)
        if not match:
            raise ValueError("LINE_AMOUNT source cannot be interpreted")
        qty = Decimal(match["quantity"])
        unit = _amount(match["unit"])
        printed = _amount(match["amount"])
        if qty * unit != printed:
            raise ValueError("LINE_AMOUNT printed amount mismatch")
        line_total += printed
    if "subtotal" in values and line_total != _amount(values["subtotal"]):
        raise ValueError("LINE_AMOUNT sum does not match printed subtotal")
    expected_total = line_total
    if "tax" in values:
        expected_total += _amount(values["tax"])
    if expected_total != total:
        raise ValueError("LINE_AMOUNT sum and printed tax do not match printed total")
    validations = {
        "FIELD_ROLE": True,
        "COVERAGE": True,
        "SUPPORTED_POLICY": True,
        "LINE_AMOUNT": True,
        "INVOICE_TOTAL": True,
    }
    return {"values": values, "selected_candidate_ids": ids}, validations


def finalize_export(
    plan: ExtractionPlanV2,
    evidence: DocumentEvidence,
    catalog: list[Candidate],
    selection: FieldSelection,
    *,
    reviewed_evidence_hash: str,
) -> ExportV1:
    validate_plan(plan, evidence, require_validated=True)
    if reviewed_evidence_hash != plan.evidence_hash:
        raise PermissionError("Evidence confirmation does not match current evidence")
    validate_catalog(plan, evidence, catalog)
    result, validations = resolve_and_validate(selection, catalog)
    # These gates require the independent plan and evidence, not only catalog IDs.
    validations.update(SOURCE_BINDING=True, SEMANTIC_CONTEXT=True)
    return ExportV1(
        operation_id=plan.operation_id,
        plan_id=plan.plan_id,
        document_sha256=plan.document_sha256,
        evidence_hash=plan.evidence_hash,
        selected_candidate_ids=result["selected_candidate_ids"],
        values=result["values"],
        validations=validations,
    )

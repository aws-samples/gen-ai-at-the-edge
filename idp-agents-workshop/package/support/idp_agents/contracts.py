"""Strict, versioned contracts shared across all four workshop labs."""

from __future__ import annotations
from datetime import datetime, timezone
from math import isfinite
from typing import Literal
from uuid import uuid4
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Region(Contract):
    region_id: str
    page: int = Field(ge=1)
    method: Literal["native", "ocr"]
    text: str = Field(max_length=1200)
    bbox: tuple[float, float, float, float] | None = None

    @field_validator("bbox")
    @classmethod
    def valid_bbox(cls, value):
        if value is not None:
            x0, y0, x1, y1 = value
            if (
                not all(isfinite(v) for v in value)
                or not 0 <= x0 < x1
                or not 0 <= y0 < y1
            ):
                raise ValueError("Region bbox must be finite, positive and ordered")
        return value


class PageEvidence(Contract):
    page: int = Field(ge=1)
    native_text_present: bool
    image_count: int = Field(ge=0)
    regions: list[Region] = Field(default_factory=list)
    probed_methods: list[Literal["native", "ocr"]] = Field(default_factory=list)
    # Optional only for older checkpoints. Fresh readers supply the complete frame.
    width: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    height: float | None = Field(default=None, gt=0, allow_inf_nan=False)
    rotation: Literal[0, 90, 180, 270] | None = None
    bbox_space: Literal["displayed-page-points"] | None = None

    @model_validator(mode="after")
    def valid_geometry(self):
        frame = (self.width, self.height, self.rotation, self.bbox_space)
        if any(v is not None for v in frame) and any(v is None for v in frame):
            raise ValueError("Page geometry requires a complete coordinate frame")
        for region in self.regions:
            if region.page != self.page:
                raise ValueError("Region page differs from its containing page")
            if self.width is not None and region.bbox is not None:
                if region.bbox[2] > self.width or region.bbox[3] > self.height:
                    raise ValueError("Region bbox is outside its page bounds")
        return self


class DocumentEvidence(Contract):
    document_sha256: str
    source_name: str
    pages: list[PageEvidence]

    @field_validator("document_sha256")
    @classmethod
    def digest(cls, v):
        if len(v) != 64 or any(c not in "0123456789abcdef" for c in v):
            raise ValueError("document_sha256 must be a lowercase SHA-256 hex digest")
        return v

    @model_validator(mode="after")
    def unique_source_references(self):
        if len({page.page for page in self.pages}) != len(self.pages):
            raise ValueError("Duplicate page numbers")
        identifiers = [r.region_id for page in self.pages for r in page.regions]
        if len(set(identifiers)) != len(identifiers):
            raise ValueError("Duplicate region IDs")
        return self


class PageStrategy(Contract):
    page: int = Field(ge=1)
    method: Literal["native", "ocr", "hybrid", "review"]
    reason: str = Field(min_length=5, max_length=240)


class RegionDecision(Contract):
    region_id: str
    decision: Literal["extract", "exclude", "review"]
    reason: str = Field(min_length=3, max_length=240)


class Finding(Contract):
    code: str
    severity: Literal["info", "warning", "blocker"]
    message: str
    evidence_ids: list[str] = Field(default_factory=list)


class ExtractionPlanV2(Contract):
    schema_version: Literal["idp-extraction-plan-v2"] = "idp-extraction-plan-v2"
    plan_id: str = Field(default_factory=lambda: uuid4().hex)
    operation_id: str = Field(default_factory=lambda: uuid4().hex)
    document_sha256: str
    source_name: str
    strategies: list[PageStrategy]
    decisions: list[RegionDecision]
    findings: list[Finding] = Field(default_factory=list)
    iterations: int = Field(ge=0, le=10)
    status: Literal["candidate", "validated", "review_required", "rejected"] = (
        "candidate"
    )
    evidence_hash: str
    application_version: str = "0.1.0"


class Candidate(Contract):
    candidate_id: str
    region_id: str
    role: Literal[
        "invoice_number",
        "purchase_order",
        "subtotal",
        "tax",
        "total",
        "line_item",
        "other",
        "supplier_name",
        "supplier_address",
        "supplier_email",
        "issued_date",
        "due_date",
    ]
    value: str
    source_label: str


class FieldSelection(Contract):
    invoice_number_id: str
    total_id: str
    subtotal_id: str | None = None
    tax_id: str | None = None
    purchase_order_id: str | None = None
    supplier_name_id: str | None = None
    supplier_address_id: str | None = None
    supplier_email_id: str | None = None
    issued_date_id: str | None = None
    due_date_id: str | None = None


class ExportV1(Contract):
    schema_version: Literal["idp-invoice-export-v1"] = "idp-invoice-export-v1"
    operation_id: str
    plan_id: str
    document_sha256: str
    evidence_hash: str
    selected_candidate_ids: dict[str, str]
    values: dict[str, str]
    validations: dict[str, bool]
    # A synthetic reference fixture is NOT authenticated human confirmation.
    review_status: Literal["fixture_verified", "confirmed"] = "fixture_verified"


def utc_now():
    return datetime.now(timezone.utc)

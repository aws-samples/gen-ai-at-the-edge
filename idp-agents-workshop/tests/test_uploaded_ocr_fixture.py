"""Ensure the participant OCR fixture is genuinely scanned and source-bound."""

import json
from pathlib import Path
import pypdfium2
import pytest
from idp_agents.identity import sha256_file
from idp_agents.pdf_worker import profile_document, add_ocr_evidence, probe_ocr
from idp_agents.planning import make_candidate_plan, validate_plan

from workshop import FIXTURES, ROOT  # completed copy of the participant package

PDF = ROOT / "labs/invoices" / "invoice-ocr.pdf"
REF = FIXTURES / "reference-ocr-invoice.json"


def test_scanned_fixture_two_pages_no_native_text():
    expected = json.loads(REF.read_text(encoding="utf-8"))
    assert sha256_file(PDF) == expected["document_sha256"]
    with pypdfium2.PdfDocument(PDF) as doc:
        assert len(doc) == expected["pages"] == 2
        assert all(not page.get_textpage().get_text_bounded().strip() for page in doc)
        image = (pypdfium2.raw.FPDF_PAGEOBJ_IMAGE,)
        assert all(list(page.get_objects(filter=image)) for page in doc)
    evidence = profile_document(PDF, PDF.parent, sha256_file(PDF))
    assert [p.page for p in evidence.pages] == [1, 2]
    assert not any(p.native_text_present for p in evidence.pages)
    assert all(s.method == "review" for s in make_candidate_plan(evidence).strategies)


def test_ocr_reference_financial_consistency_is_not_invented():
    from decimal import Decimal

    expected = json.loads(REF.read_text(encoding="utf-8"))["values"]
    items = expected["line_items"]
    for item in items:
        assert Decimal(item["quantity"]) * Decimal(item["unit_price"]) == Decimal(
            item["printed_line_amount"]
        )
    assert sum(
        (Decimal(x["printed_line_amount"]) for x in items), Decimal(0)
    ) == Decimal(expected["printed_invoice_total"])
    assert expected["invoice_number"] != expected["purchase_order"]


def test_tesseract_observes_both_pages_when_available():
    import shutil

    if shutil.which("tesseract") is None:
        pytest.skip("Tesseract is a SageMaker system prerequisite")
    evidence = profile_document(PDF, PDF.parent, sha256_file(PDF))
    for page_number in (1, 2):
        regions = probe_ocr(PDF, PDF.parent, sha256_file(PDF), page_number)
        assert regions and all(
            r.method == "ocr" and r.page == page_number for r in regions
        )
        evidence = add_ocr_evidence(evidence, page_number, regions)
    candidate = make_candidate_plan(evidence)
    validate_plan(candidate, evidence)
    assert [s.method for s in candidate.strategies] == ["ocr", "ocr"]
    # Do not assert OCR correctly transcribes money; it varies with engine and PSM.


def test_participant_labs_use_uploaded_ocr_example():
    import nbformat

    labs = ROOT / "labs"
    lab1 = nbformat.read(
        labs / "Lab 1 - Build Test and Package the Planning Agent.ipynb", as_version=4
    )
    lab4 = nbformat.read(
        labs / "Lab 4 - Recover Document Operations with Human Oversight.ipynb",
        as_version=4,
    )
    code1 = "\n".join(c.source for c in lab1.cells if c.cell_type == "code")
    code4 = "\n".join(c.source for c in lab4.cells if c.cell_type == "code")
    assert 'SOURCE_DIR / "invoice-ocr.pdf"' in code1
    assert "recovery.start_case(ROOT)" in code4
    text4 = "\n".join(c.source for c in lab4.cells if c.cell_type == "markdown")
    assert "invoices/invoice-hitl.pdf" in text4
    assert "lab3-deployment-report.json" not in code4
    assert "scanned_workspace.probe_page(scanned_hash, 2)" in code1
    assert (
        "printed total"
        in "\n".join(c.source for c in lab1.cells if c.cell_type == "markdown").lower()
    )

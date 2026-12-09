"""Source geometry and checkpoint compatibility, independent of live inference."""

import json
from math import floor, ceil, isclose
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pypdfium2
from reportlab.pdfgen.canvas import Canvas

from idp_agents.contracts import DocumentEvidence, Region
from idp_agents.identity import canonical_sha256, sha256_file
from idp_agents.pdf_worker import add_ocr_evidence, probe_ocr, profile_document
from idp_agents.planning import (
    accept_plan,
    evidence_fingerprint,
    make_candidate_plan,
    validate_plan,
)
from idp_agents.artifacts import load_evidence, load_plan

from pdf_fixtures import text_pdf
from workshop import FIXTURES, ROOT  # completed copy of the participant package

INVOICES = ROOT / "labs/invoices"
NATIVE = FIXTURES / "invoice-electronic.pdf"
SCANNED = INVOICES / "invoice-ocr.pdf"
GEOMETRY_FIELDS = ("width", "height", "rotation", "bbox_space")


def test_native_regions_preserve_issued_text_and_have_source_boxes():
    evidence = profile_document(NATIVE, FIXTURES, sha256_file(NATIVE))
    # PDFium reads the text independently of the pdfplumber reader under test.
    with pypdfium2.PdfDocument(NATIVE) as document:
        for number, (page, observed) in enumerate(zip(document, evidence.pages), 1):
            text = page.get_textpage()
            lines = [
                line.strip()
                for line in text.get_text_bounded().splitlines()
                if line.strip()
            ][:100]
            assert [r.text for r in observed.regions] == lines
            assert [r.region_id for r in observed.regions] == [
                f"p{number:02d}-native-{i:03d}" for i in range(1, len(lines) + 1)
            ]
            assert (observed.width, observed.height) == page.get_size()
            assert observed.rotation == page.get_rotation()
            assert observed.bbox_space == "displayed-page-points"
            assert all(r.bbox is not None for r in observed.regions)
            # The glyph boxes of the first line lie inside its region box.
            start, count = text.search(lines[0]).get_next()
            glyphs = [text.get_charbox(i) for i in range(start, start + count)]
            glyphs = [g for g in glyphs if g[2] > g[0]]
            height = page.get_size()[1]
            x0, y0, x1, y1 = observed.regions[0].bbox
            assert x0 - 0.5 <= min(g[0] for g in glyphs)
            assert max(g[2] for g in glyphs) <= x1 + 0.5
            assert y0 - 0.5 <= height - max(g[3] for g in glyphs)
            assert height - min(g[1] for g in glyphs) <= y1 + 0.5


def test_cropped_rotated_native_box_contains_rendered_ink_at_different_zooms():
    with TemporaryDirectory() as directory:
        for rotation in (0, 90, 180, 270):
            path = text_pdf(
                Path(directory) / f"rotated-{rotation}.pdf",
                [((75, 90), "Invoice number: CHECK-1")],
                size=(300.3, 400.7),
                crop=(25.1, 30.2, 275.2, 370.7),
                rotation=rotation,
            )
            evidence = profile_document(path, path.parent, sha256_file(path))
            observed = evidence.pages[0]
            assert observed.rotation == rotation
            assert len(observed.regions) == 1
            x0, y0, x1, y1 = observed.regions[0].bbox
            with pypdfium2.PdfDocument(path) as document:
                for zoom in (1.0, 1.3, 2.25):
                    image = document[0].render(scale=zoom).to_pil()
                    ink = image.convert("L").point(lambda p: 255 if p < 128 else 0)
                    left, top, right, bottom = ink.getbbox()
                    # One pixel accommodates integer raster rounding at the edges.
                    assert floor(x0 * image.width / observed.width) - 1 <= left
                    assert floor(y0 * image.height / observed.height) - 1 <= top
                    assert ceil(x1 * image.width / observed.width) + 1 >= right
                    assert ceil(y1 * image.height / observed.height) + 1 >= bottom


def test_crop_box_past_the_media_box_maps_like_the_rendered_page(tmp_path):
    for rotation in (0, 90, 180, 270):
        # reportlab's own rotation swaps the media box, so this crop overhangs it.
        path = tmp_path / f"overhang-{rotation}.pdf"
        pdf = Canvas(str(path), pagesize=(300.3, 400.7))
        pdf.setFont("Helvetica", 11)
        pdf.drawString(75, 150, "Invoice number: CHECK-1")
        pdf.setCropBox((25.1, 30, 275.2, 370.5))
        pdf.setPageRotation(rotation)
        pdf.showPage()
        pdf.save()
        observed = profile_document(path, tmp_path, sha256_file(path)).pages[0]
        with pypdfium2.PdfDocument(path) as document:
            assert (observed.width, observed.height) == document[0].get_size()
            image = document[0].render(scale=2).to_pil()
        ink = image.convert("L").point(lambda p: 255 if p < 128 else 0).getbbox()
        x0, y0, x1, y1 = (
            v * image.width / observed.width for v in observed.regions[0].bbox
        )
        assert floor(x0) - 1 <= ink[0] and floor(y0) - 1 <= ink[1]
        assert ceil(x1) + 1 >= ink[2] and ceil(y1) + 1 >= ink[3]


def test_ocr_line_box_maps_to_actual_pixels_after_crop_and_rotation():
    data = {
        "text": ["Amount:", "10.00"],
        "block_num": [1, 1],
        "par_num": [1, 1],
        "line_num": [1, 1],
        "left": [18, 81],
        "top": [30, 32],
        "width": [40, 45],
        "height": [20, 22],
    }
    with TemporaryDirectory() as directory:
        for rotation in (0, 90, 180, 270):
            path = text_pdf(
                Path(directory) / f"ocr-{rotation}.pdf",
                size=(300.3, 400.7),
                crop=(25.1, 30.2, 275.2, 370.7),
                rotation=rotation,
            )
            digest = sha256_file(path)
            evidence = profile_document(path, path.parent, digest)
            with patch("pytesseract.image_to_data", return_value=data):
                regions = probe_ocr(path, path.parent, digest, 1)
            assert len(regions) == 1
            assert regions[0].region_id == "p01-ocr-001"
            assert regions[0].text == "Amount: 10.00"
            combined = add_ocr_evidence(evidence, 1, regions)
            assert combined.pages[0].regions[0].bbox == regions[0].bbox
            assert not evidence.pages[0].regions
            with pypdfium2.PdfDocument(path) as document:
                pix = document[0].render(scale=1.5).to_pil()
                observed = combined.pages[0]
                x0, y0, x1, y1 = regions[0].bbox
                for actual, expected in zip(
                    (
                        x0 * pix.width / observed.width,
                        y0 * pix.height / observed.height,
                        x1 * pix.width / observed.width,
                        y1 * pix.height / observed.height,
                    ),
                    (18, 30, 126, 54),
                ):
                    assert isclose(actual, expected, abs_tol=1e-9)


def test_total_probe_box_matches_the_observed_crop():
    data = {
        "text": ["Invoice", "total:"],
        "block_num": [1, 1],
        "par_num": [1, 1],
        "line_num": [1, 1],
        "left": [550, 610],
        "top": [620, 620],
        "width": [55, 50],
        "height": [16, 16],
    }
    crops = []

    def read_crop(image, **kwargs):
        crops.append(image.size)
        return "210.00"

    with (
        patch("pytesseract.image_to_data", return_value=data),
        patch("pytesseract.image_to_string", side_effect=read_crop),
    ):
        regions = probe_ocr(SCANNED, INVOICES, sha256_file(SCANNED), 2)
    total = next(r for r in regions if r.region_id == "p02-ocr-total")
    with pypdfium2.PdfDocument(SCANNED) as document:
        width, height = document[1].get_size()
        pix = document[1].render(scale=1.5).to_pil()
    x0, y0, x1, y1 = total.bbox
    assert isclose((x1 - x0) * pix.width / width, crops[0][0], abs_tol=1e-9)
    assert isclose((y1 - y0) * pix.height / height, crops[0][1], abs_tol=1e-9)


def test_malformed_ocr_word_box_cannot_hide_inside_a_valid_line_union():
    data = {
        "text": ["Amount:", "10.00"],
        "block_num": [1, 1],
        "par_num": [1, 1],
        "line_num": [1, 1],
        "left": [18, 81],
        "top": [30, 32],
        "width": [0, 45],
        "height": [20, 22],
    }
    with patch("pytesseract.image_to_data", return_value=data):
        try:
            probe_ocr(SCANNED, INVOICES, sha256_file(SCANNED), 1)
        except ValueError:
            return
    raise AssertionError("Invalid word geometry was hidden by the other word")


def test_invalid_geometry_and_source_associations_are_rejected():
    evidence = profile_document(NATIVE, FIXTURES, sha256_file(NATIVE))
    bad_payloads = []
    for box in (
        (-1, 1, 2, 3),
        (1, 1, 1, 3),
        (2, 1, 1, 3),
        (1, 3, 2, 1),
        (1, 1, float("nan"), 3),
        (1, 1, float("inf"), 3),
        (1, 1, evidence.pages[0].width + 1, 3),
        (1, 1, 2, evidence.pages[0].height + 1),
    ):
        payload = evidence.model_dump()
        payload["pages"][0]["regions"][0]["bbox"] = box
        bad_payloads.append(payload)
    for field, value in (
        ("width", 0),
        ("height", float("inf")),
        ("rotation", 45),
        ("bbox_space", "guessed"),
        ("width", None),
    ):
        payload = evidence.model_dump()
        payload["pages"][0][field] = value
        bad_payloads.append(payload)
    payload = evidence.model_dump()
    payload["pages"][0]["regions"][0]["page"] = 2
    bad_payloads.append(payload)
    payload = evidence.model_dump()
    payload["pages"][0]["regions"].append(payload["pages"][0]["regions"][0])
    bad_payloads.append(payload)
    payload = evidence.model_dump()
    payload["pages"].append(payload["pages"][0])
    bad_payloads.append(payload)
    for payload in bad_payloads:
        try:
            DocumentEvidence.model_validate(payload)
        except ValueError:
            continue
        raise AssertionError("Invalid geometry or source reference was accepted")


def test_legacy_checkpoint_hashes_and_fresh_geometry_binding():
    evidence = profile_document(NATIVE, FIXTURES, sha256_file(NATIVE))
    legacy = evidence.model_dump(mode="json")
    for page in legacy["pages"]:
        for name in GEOMETRY_FIELDS:
            del page[name]
        for region in page["regions"]:
            region["bbox"] = None
    old = DocumentEvidence.model_validate(legacy)
    assert old.pages[0].width is None
    assert old.pages[0].regions[0].bbox is None
    assert evidence_fingerprint(old) == canonical_sha256(legacy)
    legacy_with_box = json.loads(json.dumps(legacy))
    legacy_with_box["pages"][0]["regions"][0]["bbox"] = (
        evidence.pages[0].regions[0].bbox
    )
    assert evidence_fingerprint(
        DocumentEvidence.model_validate(legacy_with_box)
    ) == canonical_sha256(legacy_with_box)
    accepted = accept_plan(make_candidate_plan(old), old)
    with TemporaryDirectory() as directory:
        source = Path(directory) / "evidence.json"
        plan = Path(directory) / "plan.json"
        source.write_text(json.dumps(legacy))
        plan.write_text(accepted.model_dump_json())
        assert load_plan(plan, load_evidence(source), require_validated=True)
    fresh_plan = accept_plan(make_candidate_plan(evidence), evidence)
    for field in ("bbox", "width", "rotation"):
        changed = evidence.model_dump()
        page = changed["pages"][0]
        if field == "bbox":
            page["regions"][0]["bbox"] = (41, *page["regions"][0]["bbox"][1:])
        elif field == "width":
            page["width"] += 1
        else:
            page["rotation"] = 180
        try:
            validate_plan(fresh_plan, DocumentEvidence.model_validate(changed))
        except ValueError:
            continue
        raise AssertionError("Plan accepted altered source geometry")


def test_ocr_admission_revalidates_bounds_and_page_associations():
    evidence = profile_document(NATIVE, FIXTURES, sha256_file(NATIVE))
    valid = Region(
        region_id="p01-ocr-001", page=1, method="ocr", text="Invoice", bbox=(1, 1, 5, 5)
    )
    invalid = [
        valid.model_copy(update={"page": 2}),
        valid.model_copy(update={"bbox": (-1, 1, 5, 5)}),
        valid.model_copy(update={"bbox": (1, 1, evidence.pages[0].width + 1, 5)}),
        valid.model_copy(update={"region_id": evidence.pages[0].regions[0].region_id}),
    ]
    before = evidence.model_dump()
    for region in invalid:
        try:
            add_ocr_evidence(evidence, 1, [region])
        except ValueError:
            continue
        raise AssertionError("OCR admission accepted invalid geometry or binding")
    for page_number in (0, 2, True, 1.0):
        try:
            add_ocr_evidence(evidence, page_number, [valid])
        except ValueError:
            continue
        raise AssertionError("OCR admission accepted an invalid page")
    assert evidence.model_dump() == before
    admitted = add_ocr_evidence(evidence, 1, [valid])
    assert admitted.pages[0].regions[-1] == valid
    missing = add_ocr_evidence(evidence, 1, [valid.model_copy(update={"bbox": None})])
    assert missing.pages[0].width is not None
    assert missing.pages[0].regions[-1].bbox is None

"""Build the three fictional evaluation invoices and their ground truth JSON.

Run: python build_evaluation_invoices.py
Each invoice is a two-page, image-only scan at 300 DPI, in the layout of the
reference scanned invoice. Ground truth comes from the values drawn here.
"""

from __future__ import annotations

import hashlib
import io
import json
from decimal import Decimal
from pathlib import Path

import pdfplumber
import pypdfium2 as pdfium
from reportlab.lib import colors
from reportlab.lib.enums import TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.utils import ImageReader
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT = Path(__file__).resolve().parent / "invoices"
NAVY = colors.HexColor("#1F3A5F")
ACCENT = colors.HexColor("#5B4B8A")
INK = colors.HexColor("#223442")
MUTED = colors.HexColor("#61727F")
LIGHT = colors.HexColor("#F2F3F7")
BORDER = colors.HexColor("#D8DDE8")
WIDTH = A4[0] - 84
BODY = ParagraphStyle(
    "body", fontName="Helvetica", fontSize=9.5, leading=14, textColor=INK
)
SMALL = ParagraphStyle("small", parent=BODY, fontSize=8.5, leading=13, textColor=MUTED)
SECTION = ParagraphStyle(
    "section",
    parent=BODY,
    fontName="Helvetica-Bold",
    fontSize=9,
    textColor=ACCENT,
    spaceAfter=9,
)
AMOUNT = ParagraphStyle(
    "amount",
    parent=BODY,
    fontName="Helvetica-Bold",
    fontSize=27,
    leading=34,
    alignment=TA_RIGHT,
    textColor=NAVY,
)
SUPPLIER = {
    "initials": "LT",
    "name": ("LAKESHORE", "TECHNICAL SUPPLY"),
    "address": "275 Harbor View Road, Long Beach, CA 90802",
    "email": "billing@lakeshore-supply.example",
    "web": "lakeshore-supply.example",
    "supplier_id": "SUP-LTS-0417",
}
SECOND_SUPPLIER = {
    "initials": "CR",
    "name": ("CEDAR RIDGE", "FACILITY PRODUCTS"),
    "address": "1180 Orchard Avenue, Riverside, CA 92501",
    "email": "invoices@cedarridge-products.example",
    "web": "cedarridge-products.example",
    "supplier_id": "SUP-CRF-0288",
}
CASES = [
    {
        "fixture": "evaluation-missing-invoice-number",
        "file": "invoice-missing-number.pdf",
        "purpose": "A required field is absent: no invoice number is printed on either page.",
        "invoice_number": None,
        "customer_number": "CUST-5530",
        "purchase_order": "002317",
        "issued": "12 Oct 2026",
        "due": "11 Nov 2026",
        "lines": [
            (
                "ITEM-A",
                "Safety glove packs",
                "Nitrile gloves, 50 pairs per pack.",
                "4",
                "25.00",
                "100.00",
            ),
            (
                "ITEM-B",
                "Floor marking tape rolls",
                "Yellow vinyl tape for storeroom aisles.",
                "2",
                "37.50",
                "75.00",
            ),
        ],
        "total": "175.00",
        "expected": {
            "stage": "planning",
            "route": "review",
            "finding_codes": [
                "READING_EVIDENCE_UNVERIFIED",
                "INVOICE_LABEL_UNVERIFIED",
            ],
            "reason": "No readable printed invoice_number candidate observed with the selected readers",
        },
    },
    {
        "fixture": "evaluation-inconsistent-total",
        "file": "invoice-inconsistent-total.pdf",
        "purpose": "The printed total differs from the sum of correct printed line amounts.",
        "invoice_number": "002961",
        "customer_number": None,
        "purchase_order": "002619",
        "issued": "19 Oct 2026",
        "due": "18 Nov 2026",
        "lines": [
            (
                "ITEM-A",
                "Hinge repair kits",
                "Steel hinges with fixings for cabinet doors.",
                "3",
                "42.00",
                "126.00",
            ),
            (
                "ITEM-B",
                "Cable label cartridges",
                "Printer cartridges for cable identification.",
                "5",
                "12.80",
                "64.00",
            ),
        ],
        "total": "196.00",
        "expected": {
            "stage": "extraction",
            "route": "review",
            "reason": "LINE_AMOUNT sum and printed tax do not match printed total",
        },
    },
    {
        "fixture": "evaluation-second-scan",
        "file": "invoice-second-scan.pdf",
        "purpose": "A legible scanned invoice from a second supplier whose values all export.",
        "supplier": SECOND_SUPPLIER,
        "invoice_number": "003148",
        "customer_number": None,
        "purchase_order": "003152",
        "issued": "26 Oct 2026",
        "due": "25 Nov 2026",
        "lines": [
            (
                "ITEM-A",
                "Air filter cartridges",
                "Pleated filters for rooftop ventilation units.",
                "6",
                "18.50",
                "111.00",
            ),
            (
                "ITEM-B",
                "Door closer arms",
                "Replacement arms for fire door closers.",
                "3",
                "29.00",
                "87.00",
            ),
        ],
        "total": "198.00",
        "expected": {"stage": "export", "route": "export"},
    },
]


def supplier_of(case):
    return case.get("supplier", SUPPLIER)


def header_footer(pdf, doc):
    SUPPLIER = supplier_of(doc.case)  # noqa: N806  The case's own letterhead.
    pdf.saveState()
    pdf.setFillColor(ACCENT)
    pdf.roundRect(42, A4[1] - 86, 34, 34, 5, fill=1, stroke=0)
    pdf.setFillColor(colors.white)
    pdf.setFont("Helvetica-Bold", 16)
    pdf.drawCentredString(59, A4[1] - 74, SUPPLIER["initials"])
    pdf.setFillColor(NAVY)
    pdf.setFont("Helvetica-Bold", 19)
    pdf.drawString(88, A4[1] - 66, SUPPLIER["name"][0])
    pdf.setFont("Helvetica", 9)
    pdf.drawString(89, A4[1] - 81, SUPPLIER["name"][1])
    pdf.setFont("Helvetica-Bold", 25)
    pdf.drawRightString(A4[0] - 42, A4[1] - 67, "INVOICE")
    pdf.setFillColor(MUTED)
    pdf.setFont("Helvetica", 8.5)
    pdf.drawString(42, A4[1] - 105, SUPPLIER["address"])
    pdf.drawString(42, A4[1] - 119, f"{SUPPLIER['email']}  |  {SUPPLIER['web']}")
    pdf.drawRightString(A4[0] - 42, A4[1] - 103, f"Issued: {doc.case['issued']}")
    pdf.drawRightString(A4[0] - 42, A4[1] - 118, f"Due: {doc.case['due']}")
    pdf.setStrokeColor(BORDER)
    pdf.line(42, A4[1] - 134, A4[0] - 42, A4[1] - 134)
    pdf.line(42, 57, A4[0] - 42, 57)
    pdf.setFont("Helvetica", 7.5)
    pdf.drawString(
        42, 42, "Sample invoice - all parties and contact details are fictional."
    )
    pdf.setFillColor(NAVY)
    pdf.drawRightString(A4[0] - 42, 41, f"Page {doc.page} of 2")
    pdf.restoreState()


def item_table(line):
    item, title, detail, quantity, unit, amount = line
    description = Paragraph(f'{title}<br/><font color="#61727F">{detail}</font>', BODY)
    table = Table(
        [
            ["Item", "Description", "Quantity", "Unit price", "Line amount"],
            [item, description, quantity, unit, amount],
        ],
        colWidths=[66, WIDTH - 306, 56, 78, 106],
        rowHeights=[30, 92],
    )
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), LIGHT),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.5),
                ("FONTSIZE", (0, 1), (-1, -1), 9.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), INK),
                ("ALIGN", (2, 0), (-1, -1), "RIGHT"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, 0), 9),
                ("TOPPADDING", (0, 1), (-1, -1), 17),
                ("LINEBELOW", (0, 1), (-1, -1), 0.7, BORDER),
            ]
        )
    )
    return table


def reference(case):
    """Name the document by invoice number, or by customer number when none is printed."""
    if case["invoice_number"]:
        return "Invoice No.:", case["invoice_number"], "the invoice number"
    return "Customer No.:", case["customer_number"], "your customer number"


def native_invoice(case) -> bytes:
    SUPPLIER = supplier_of(case)  # noqa: N806  The case's own letterhead.
    label, value, phrase = reference(case)
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        leftMargin=42,
        rightMargin=42,
        topMargin=157,
        bottomMargin=72,
        title=f"{' '.join(SUPPLIER['name']).title()} - sample invoice",
        author="Fictional supplier",
    )
    doc.case = case
    details = Table(
        [
            ["Supplier ID:", SUPPLIER["supplier_id"], label, value],
            ["Currency:", "USD", "PO No.:", case["purchase_order"]],
        ],
        colWidths=[80, WIDTH / 2 - 80, 80, WIDTH / 2 - 80],
        rowHeights=[26, 26],
    )
    details.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), LIGHT),
                ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
                ("FONTNAME", (1, 0), (1, -1), "Helvetica-Bold"),
                ("FONTNAME", (3, 0), (3, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("TEXTCOLOR", (0, 0), (-1, -1), INK),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    bill = (
        "Bayfront Property Services<br/>{}<br/>820 Marina Street<br/>Irvine, CA 92614"
    )
    addresses = Table(
        [
            [
                Paragraph(
                    "<b>BILL TO</b><br/><br/>" + bill.format("Accounts Payable"), BODY
                ),
                Paragraph(
                    "<b>SHIP TO</b><br/><br/>" + bill.format("Facilities Storeroom"),
                    BODY,
                ),
            ]
        ],
        colWidths=[WIDTH / 2, WIDTH / 2],
    )
    addresses.setStyle(
        TableStyle(
            [("VALIGN", (0, 0), (-1, -1), "TOP"), ("LEFTPADDING", (0, 0), (-1, -1), 0)]
        )
    )
    summary = Table(
        [
            [
                Paragraph(
                    f"<b>PAYMENT TERMS</b><br/><br/>Net 30 days<br/>Due date: {case['due']}"
                    "<br/>Settlement currency: USD",
                    BODY,
                ),
                [
                    Paragraph("<b>Invoice total:</b>", BODY),
                    Spacer(1, 8),
                    Paragraph(case["total"], AMOUNT),
                ],
            ]
        ],
        colWidths=[WIDTH * 0.61, WIDTH * 0.39],
    )
    summary.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("BACKGROUND", (1, 0), (1, 0), LIGHT),
                ("LINEABOVE", (1, 0), (1, 0), 2, ACCENT),
                ("LEFTPADDING", (0, 0), (0, 0), 0),
                ("LEFTPADDING", (1, 0), (1, 0), 15),
                ("RIGHTPADDING", (1, 0), (1, 0), 15),
                ("TOPPADDING", (0, 0), (-1, -1), 15),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 17),
            ]
        )
    )
    story = [
        Paragraph("DOCUMENT DETAILS", SECTION),
        details,
        Spacer(1, 22),
        addresses,
        Spacer(1, 26),
        Paragraph("LINE ITEMS", SECTION),
        item_table(case["lines"][0]),
        Spacer(1, 12),
        Paragraph("Line items continue on page 2.", SMALL),
        Spacer(1, 32),
        Paragraph("ORDER AND FULFILMENT", SECTION),
        Paragraph(
            "<b>Order type:</b> Maintenance supplies<br/><b>Delivery method:</b> "
            "Standard ground<br/><b>Receiving location:</b> Facilities Storeroom",
            BODY,
        ),
        PageBreak(),
        Paragraph("DOCUMENT CONTINUED", SECTION),
        Paragraph(
            f"<b>{label}</b> {value} &nbsp;&nbsp;&nbsp; <b>Currency:</b> USD", BODY
        ),
        Spacer(1, 25),
        Paragraph("LINE ITEMS - CONTINUED", SECTION),
        item_table(case["lines"][1]),
        Spacer(1, 27),
        summary,
        Spacer(1, 30),
        Paragraph("REMITTANCE INFORMATION", SECTION),
        Paragraph(
            f"Use your established vendor remittance channel and quote {phrase} "
            "as the payment reference. Send remittance advice and billing enquiries to "
            f"<b>{SUPPLIER['email']}</b>.",
            BODY,
        ),
    ]
    doc.build(story, onFirstPage=header_footer, onLaterPages=header_footer)
    return buffer.getvalue()


def scan(native: bytes) -> bytes:
    """Rasterize every page at 300 DPI into an image-only PDF with no text layer."""
    source = pdfium.PdfDocument(native)
    out = io.BytesIO()
    pdf = canvas.Canvas(out, pagesize=A4, invariant=1)
    pdf.setTitle("Fictional supplier - scanned sample invoice")
    try:
        for page in source:
            image = io.BytesIO()
            page.render(scale=300 / 72).to_pil().convert("L").save(image, format="PNG")
            pdf.drawImage(ImageReader(image), 0, 0, width=A4[0], height=A4[1])
            pdf.showPage()
    finally:
        source.close()
    pdf.save()
    return out.getvalue()


def ground_truth(case, data: bytes) -> dict:
    SUPPLIER = supplier_of(case)  # noqa: N806  The case's own letterhead.
    values = {
        "supplier": " ".join(SUPPLIER["name"]),
        "supplier_address": SUPPLIER["address"],
        "supplier_email": SUPPLIER["email"],
        "invoice_number": case["invoice_number"],
        "purchase_order": case["purchase_order"],
        "currency": "USD",
        "issued_date": case["issued"],
        "due_date": case["due"],
        "line_items": [
            {
                "item": item,
                "page": page,
                "quantity": qty,
                "unit_price": unit,
                "printed_line_amount": amount,
            }
            for page, (item, _, _, qty, unit, amount) in enumerate(
                case["lines"], start=1
            )
        ],
        "printed_invoice_total": case["total"],
    }
    return {
        "fixture": case["fixture"],
        "source_file": case["file"],
        "document_sha256": hashlib.sha256(data).hexdigest(),
        "purpose": case["purpose"],
        "pages": 2,
        "values": values,
        "expected": case["expected"],
        "notes": "Fictional invoice. Both pages are image-only. Values are the printed values "
        "drawn by build_evaluation_invoices.py; the agent never receives this file.",
    }


def main():
    OUT.mkdir(exist_ok=True)
    for case in CASES:
        # Every printed line is correct; only the inconsistent case has a wrong total.
        if any(Decimal(q) * Decimal(u) != Decimal(a) for *_, q, u, a in case["lines"]):
            raise SystemExit(f"{case['file']}: line arithmetic must hold")
        line_sum = sum(Decimal(line[5]) for line in case["lines"])
        consistent = case["expected"]["stage"] != "extraction"
        if (line_sum == Decimal(case["total"])) != consistent:
            raise SystemExit(f"{case['file']}: total does not match the case intent")
        data = scan(native_invoice(case))
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            if len(pdf.pages) != 2 or any(
                p.chars or len(p.images) != 1 for p in pdf.pages
            ):
                raise SystemExit(f"{case['file']}: expected 2 image-only pages")
        (OUT / case["file"]).write_bytes(data)
        truth = OUT / case["file"].replace(".pdf", ".json")
        truth.write_text(json.dumps(ground_truth(case, data), indent=2) + "\n")
        print(f"PASS: {case['file']}: 2 image-only pages, SHA-256 in {truth.name}")


if __name__ == "__main__":
    main()

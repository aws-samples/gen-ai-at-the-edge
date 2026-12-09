"""Test PDFs written with reportlab in the top-left point frame that the reader reports."""

import pypdfium2
from reportlab.pdfgen.canvas import Canvas


def text_pdf(path, items=(), *, size=(595, 842), crop=None, rotation=0, fontsize=11):
    """Write one page with each text baseline at a top-left (x, y) point.

    A crop is (x0, y0, x1, y1) in the same top-left frame. Lines split on newlines.
    """
    width, height = size
    pdf = Canvas(str(path), pagesize=size, invariant=1)
    pdf.setFont("Helvetica", fontsize)
    for (x, y), text in items:
        for number, line in enumerate(text.split("\n")):
            pdf.drawString(x, height - y - number * fontsize * 1.2, line)
    if crop:
        x0, y0, x1, y1 = crop
        pdf.setCropBox((x0, height - y1, x1, height - y0))
    pdf.showPage()
    pdf.save()
    if rotation:
        # reportlab also swaps the media box, so set only /Rotate, as viewers do.
        with pypdfium2.PdfDocument(path.read_bytes()) as document:
            document[0].set_rotation(rotation)
            document.save(path)
    return path

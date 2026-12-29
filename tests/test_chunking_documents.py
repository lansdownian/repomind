import io

import pytest

from repomind.chunking import chunk_sections
from repomind.documents import DocumentError, parse_document
from repomind.models import Section


def test_chunking_overlap_and_line_locators():
    text = "\n".join(f"line {i} with some content here" for i in range(200))
    chunks = chunk_sections(
        [Section(text=text)], source_id="s", source_name="r", path="a.py",
        chunk_chars=400, overlap=80, line_numbers=True,
    )
    assert len(chunks) > 3
    assert chunks[0].locator.startswith("lines 1-")
    assert all(len(c.text) <= 500 for c in chunks)
    # Overlap: consecutive chunks share at least one line.
    first = set(chunks[0].text.split("\n"))
    second = set(chunks[1].text.split("\n"))
    assert first & second


def test_chunking_empty():
    assert chunk_sections([Section(text="  \n ")], source_id="s",
                          source_name="r", path="a.txt") == []


def _minimal_pdf(text: str) -> bytes:
    stream = f"BT /F1 12 Tf 72 720 Td ({text}) Tj ET".encode()
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n"
        + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objects, start=1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n".encode() + body + b"\nendobj\n")
    xref = out.tell()
    out.write(f"xref\n0 {len(objects) + 1}\n".encode())
    out.write(b"0000000000 65535 f \n")
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(b"trailer\n<< /Size " + str(len(objects) + 1).encode()
              + b" /Root 1 0 R >>\nstartxref\n" + str(xref).encode()
              + b"\n%%EOF")
    return out.getvalue()


def test_parse_pdf():
    pytest.importorskip("pypdf")
    sections = parse_document("doc.pdf", _minimal_pdf("Refunds take five days"))
    assert sections and "Refunds take five days" in sections[0].text
    assert sections[0].locator == "page 1"


def test_parse_docx():
    docx = pytest.importorskip("docx")
    buf = io.BytesIO()
    doc = docx.Document()
    doc.add_paragraph("The warranty covers two years of repairs.")
    table = doc.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Plan"
    table.rows[0].cells[1].text = "Price"
    doc.save(buf)
    sections = parse_document("warranty.docx", buf.getvalue())
    assert "warranty covers two years" in sections[0].text
    assert "Plan | Price" in sections[0].text


def test_parse_pptx_and_xlsx():
    pptx = pytest.importorskip("pptx")
    from pptx.util import Inches

    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[6])
    box = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    box.text_frame.text = "Quarterly revenue grew 12 percent"
    buf = io.BytesIO()
    prs.save(buf)
    sections = parse_document("deck.pptx", buf.getvalue())
    assert sections[0].locator == "slide 1"
    assert "revenue grew" in sections[0].text

    openpyxl = pytest.importorskip("openpyxl")
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Region", "Revenue"])
    ws.append(["North", 1200])
    buf = io.BytesIO()
    wb.save(buf)
    sections = parse_document("sales.xlsx", buf.getvalue())
    assert sections[0].locator == "sheet 'Sales'"
    assert "North | 1200" in sections[0].text


def test_parse_csv_html_json_text():
    assert "a | b" in parse_document("x.csv", b"a,b\n1,2\n")[0].text
    html = parse_document("x.html", b"<html><body><h1>Title</h1>"
                                    b"<script>evil()</script>"
                                    b"<p>Hello world</p></body></html>")[0].text
    assert "Hello world" in html and "evil" not in html
    assert '"key": "value"' in parse_document("x.json", b'{"key":"value"}')[0].text
    assert "plain" in parse_document("x.txt", b"plain text")[0].text


def test_parse_unsupported():
    with pytest.raises(DocumentError):
        parse_document("archive.rar", b"whatever")

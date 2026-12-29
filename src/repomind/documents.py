"""Document parsers: PDF, Word, PowerPoint, Excel, CSV and plain text/code.

Heavy parsers are imported lazily so the app still runs (with a clear error
for that one file type) if an optional dependency is missing.
"""

from __future__ import annotations

import csv
import io
import json
import re
from html.parser import HTMLParser
from pathlib import Path

from .models import Section


class DocumentError(ValueError):
    """Raised when a document cannot be parsed (shown to the user)."""


TEXT_EXTENSIONS = {
    ".txt", ".md", ".markdown", ".rst", ".log",
    ".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".c", ".h", ".cpp", ".hpp",
    ".cs", ".go", ".rs", ".rb", ".php", ".swift", ".kt", ".scala", ".sh",
    ".bash", ".zsh", ".sql", ".yaml", ".yml", ".toml", ".ini", ".cfg",
    ".xml", ".css", ".scss", ".vue", ".svelte",
}
SUPPORTED_EXTENSIONS = TEXT_EXTENSIONS | {
    ".pdf", ".docx", ".pptx", ".xlsx", ".csv", ".tsv", ".html", ".htm", ".json",
}


def _missing(pkg: str, ext: str) -> DocumentError:
    return DocumentError(
        f"Cannot read {ext} files: the '{pkg}' package is not installed. "
        f"Install it with: pip install {pkg}"
    )


def parse_document(filename: str, data: bytes) -> list[Section]:
    """Parse uploaded bytes into sections with citation locators."""
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        return _parse_pdf(data)
    if ext == ".docx":
        return _parse_docx(data)
    if ext == ".pptx":
        return _parse_pptx(data)
    if ext == ".xlsx":
        return _parse_xlsx(data)
    if ext in {".csv", ".tsv"}:
        return _parse_csv(data, delimiter="\t" if ext == ".tsv" else ",")
    if ext in {".html", ".htm"}:
        return [Section(text=_html_to_text(_decode(data)))]
    if ext == ".json":
        return [Section(text=_pretty_json(_decode(data)))]
    if ext in TEXT_EXTENSIONS or ext == "":
        return [Section(text=_decode(data))]
    raise DocumentError(
        f"Unsupported file type '{ext}'. Supported: "
        + ", ".join(sorted(SUPPORTED_EXTENSIONS))
    )


def _decode(data: bytes) -> str:
    for enc in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", "replace")


def _parse_pdf(data: bytes) -> list[Section]:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise _missing("pypdf", ".pdf")
    try:
        reader = PdfReader(io.BytesIO(data))
        sections = []
        for i, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                sections.append(Section(text=text, locator=f"page {i}"))
    except DocumentError:
        raise
    except Exception as exc:  # corrupt / encrypted PDF
        raise DocumentError(f"Could not read this PDF: {exc}") from exc
    if not sections:
        raise DocumentError(
            "No extractable text found in this PDF (it may be scanned images)."
        )
    return sections


def _parse_docx(data: bytes) -> list[Section]:
    try:
        import docx
    except ImportError:
        raise _missing("python-docx", ".docx")
    try:
        doc = docx.Document(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"Could not read this Word document: {exc}") from exc
    parts: list[str] = []
    for para in doc.paragraphs:
        if para.text.strip():
            parts.append(para.text.strip())
    for table in doc.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    if not parts:
        raise DocumentError("No text found in this Word document.")
    return [Section(text="\n\n".join(parts))]


def _parse_pptx(data: bytes) -> list[Section]:
    try:
        from pptx import Presentation
    except ImportError:
        raise _missing("python-pptx", ".pptx")
    try:
        prs = Presentation(io.BytesIO(data))
    except Exception as exc:
        raise DocumentError(f"Could not read this PowerPoint file: {exc}") from exc
    sections = []
    for i, slide in enumerate(prs.slides, start=1):
        texts = []
        for shape in slide.shapes:
            if shape.has_text_frame and shape.text.strip():
                texts.append(shape.text.strip())
            if shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        texts.append(" | ".join(cells))
        if texts:
            sections.append(Section(text="\n".join(texts), locator=f"slide {i}"))
    if not sections:
        raise DocumentError("No text found in this PowerPoint file.")
    return sections


def _parse_xlsx(data: bytes) -> list[Section]:
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise _missing("openpyxl", ".xlsx")
    try:
        wb = load_workbook(io.BytesIO(data), read_only=True, data_only=True)
    except Exception as exc:
        raise DocumentError(f"Could not read this Excel file: {exc}") from exc
    sections = []
    for ws in wb.worksheets:
        rows = []
        for row in ws.iter_rows(values_only=True):
            cells = ["" if c is None else str(c) for c in row]
            if any(c.strip() for c in cells):
                rows.append(" | ".join(cells))
        if rows:
            sections.append(
                Section(text="\n".join(rows), locator=f"sheet '{ws.title}'")
            )
    if not sections:
        raise DocumentError("No data found in this Excel file.")
    return sections


def _parse_csv(data: bytes, delimiter: str = ",") -> list[Section]:
    text = _decode(data)
    try:
        rows = list(csv.reader(io.StringIO(text), delimiter=delimiter))
    except csv.Error:
        return [Section(text=text)]
    lines = [" | ".join(r) for r in rows if any(c.strip() for c in r)]
    return [Section(text="\n".join(lines) if lines else text)]


class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style", "noscript"}:
            self._skip += 1
        if tag in {"p", "br", "li", "h1", "h2", "h3", "h4", "tr", "div"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"script", "style", "noscript"} and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip() + " ")


def _html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
    except Exception:
        return re.sub(r"<[^>]+>", " ", html)
    text = "".join(parser.parts)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _pretty_json(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=2, ensure_ascii=False)
    except (json.JSONDecodeError, ValueError):
        return text

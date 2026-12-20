"""
Extracts plain text from an uploaded file's raw bytes, dispatching on file
extension. Covers every source format spec §3.2 lists for local upload:
PDF, DOCX, TXT, CSV, MD, XLSX.

PDF pages with no stored text (scanned / image-only) are read with Qwen
on the Document AI Assist server
when OCR_ENABLED is on -- see app/services/ocr.py.
"""

import io
import logging

import pandas as pd
from docx import Document as DocxDocument
from fastapi import HTTPException, status
from pypdf import PdfReader

from app.services import ocr

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md", ".csv", ".xlsx"}

# pypdf logs a warning for every flaw it repairs while reading a PDF (e.g.
# "Ignoring wrong pointing object 671 0 (offset 0)" for a damaged cross-
# reference table). The text is still read, so keep the console for real
# errors only. A PDF that cannot be read at all still raises an exception.
logging.getLogger("pypdf").setLevel(logging.ERROR)


def extract_text(filename: str, content: bytes) -> str:
    ext = _extension(filename)

    if ext == ".pdf":
        return _extract_pdf(filename, content)
    if ext == ".docx":
        return _extract_docx(content)
    if ext in (".txt", ".md"):
        return _extract_plain_text(content)
    if ext == ".csv":
        return _extract_csv(content)
    if ext == ".xlsx":
        return _extract_xlsx(content)

    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"Unsupported file type '{ext or filename}'. Supported types: "
            f"{', '.join(sorted(SUPPORTED_EXTENSIONS))}."
        ),
    )


def _extension(filename: str) -> str:
    return "." + filename.rsplit(".", 1)[-1].lower() if "." in filename else ""


def _extract_pdf(filename: str, content: bytes) -> str:
    reader = PdfReader(io.BytesIO(content))
    pages = [page.extract_text() or "" for page in reader.pages]
    if ocr.enabled():
        # scanned / image-only pages are read with Qwen; typed pages are kept as they are
        pages = ocr.fill_image_pages(filename, content, pages)
    return "\n\n".join(pages)


def _extract_docx(content: bytes) -> str:
    doc = DocxDocument(io.BytesIO(content))
    return "\n".join(paragraph.text for paragraph in doc.paragraphs)


def _extract_plain_text(content: bytes) -> str:
    return content.decode("utf-8", errors="replace")


def _extract_csv(content: bytes) -> str:
    df = pd.read_csv(io.BytesIO(content))
    return df.to_csv(index=False)


def _extract_xlsx(content: bytes) -> str:
    sheets = pd.read_excel(io.BytesIO(content), sheet_name=None)
    parts = [f"# Sheet: {name}\n{df.to_csv(index=False)}" for name, df in sheets.items()]
    return "\n\n".join(parts)

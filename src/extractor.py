from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import pdfplumber

from src.utils import normalize_whitespace


@dataclass
class ExtractedDocument:
    name: str
    text: str
    pages: List[str]


def extract_text_from_pdf(uploaded_file) -> ExtractedDocument:
    pages: List[str] = []
    name = getattr(uploaded_file, "name", None)
    if isinstance(uploaded_file, (str, Path)):
        name = Path(uploaded_file).name

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            pages.append(normalize_whitespace(page_text))

    full_text = "\n".join(page for page in pages if page).strip()
    return ExtractedDocument(name=name or "uploaded_policy.pdf", text=full_text, pages=pages)

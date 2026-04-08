from __future__ import annotations

from dataclasses import dataclass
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

    with pdfplumber.open(uploaded_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            pages.append(normalize_whitespace(page_text))

    full_text = "\n".join(page for page in pages if page).strip()
    return ExtractedDocument(name=uploaded_file.name, text=full_text, pages=pages)

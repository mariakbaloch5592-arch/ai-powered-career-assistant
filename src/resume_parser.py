"""Resume reading (PDF/TXT) and lightweight section detection."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

from pypdf import PdfReader

SECTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "Summary": ("summary", "objective", "profile", "about me"),
    "Skills": ("skills", "technical skills", "core competencies", "technologies"),
    "Experience": ("experience", "work experience", "employment", "internship", "internships"),
    "Projects": ("projects", "academic projects", "personal projects", "key projects"),
    "Education": ("education", "academic background", "qualifications", "degrees"),
    "Certifications": ("certifications", "certificates", "courses", "licenses"),
}


def extract_pdf_text(source: str | Path | bytes | Any) -> str:
    """Extract plain text from a PDF file path, bytes, or file-like object."""
    if isinstance(source, (str, Path)):
        reader = PdfReader(str(source))
    elif isinstance(source, bytes):
        reader = PdfReader(io.BytesIO(source))
    else:
        reader = PdfReader(source)

    pages: list[str] = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages).strip()


def read_resume_bytes(filename: str, raw_bytes: bytes) -> str:
    """Decode TXT or extract PDF resume content from raw file bytes."""
    lower_name = filename.lower()
    if lower_name.endswith(".txt"):
        return raw_bytes.decode("utf-8", errors="ignore").strip()
    if lower_name.endswith(".pdf"):
        return extract_pdf_text(raw_bytes)
    return ""


def read_resume(uploaded_file: Any) -> str:
    """Read an uploaded Streamlit file object (.pdf or .txt)."""
    if uploaded_file is None:
        return ""
    return read_resume_bytes(uploaded_file.name, uploaded_file.getvalue())


def detect_sections(text: str) -> dict[str, str]:
    """Group resume lines into recognized sections for user review."""
    if not text or not text.strip():
        return {}

    heading_lookup: list[tuple[str, str]] = []
    for section_name, keywords in SECTION_PATTERNS.items():
        for kw in keywords:
            heading_lookup.append((kw, section_name))

    sections: dict[str, list[str]] = {}
    current_section = "General / Header"

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        cleaned = re.sub(r"[:\-–—•|]+", " ", line).strip().lower()
        matched_section = None
        if len(cleaned.split()) <= 4:
            for kw, sec_name in heading_lookup:
                if cleaned == kw:
                    matched_section = sec_name
                    break

        if matched_section:
            current_section = matched_section
            sections.setdefault(current_section, [])
        else:
            sections.setdefault(current_section, []).append(line)

    return {sec: "\n".join(lines) for sec, lines in sections.items() if lines}

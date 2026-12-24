"""Resume text extraction + section / contact parsing."""
import io
import re

import pdfplumber
from docx import Document

SECTION_HEADS = {
    "summary": ["summary", "profile", "objective", "about me"],
    "skills": ["skills", "technical skills", "core competencies"],
    "education": ["education", "academics"],
    "projects": ["projects", "personal projects"],
    "experience": ["experience", "work experience", "internships", "employment"],
    "certifications": ["certifications", "certificates", "courses"],
}
BULLET_START = ("-", "•", "*", "–", "▪")


def extract_text(data: bytes, filename: str):
    """Returns (text, page_count) for PDF / DOCX / TXT."""
    name = filename.lower()
    if name.endswith(".pdf"):
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            pages = [p.extract_text() or "" for p in pdf.pages]
        return "\n".join(pages).strip(), len(pages)
    if name.endswith(".docx"):
        doc = Document(io.BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs).strip(), 1
    return data.decode("utf-8", errors="ignore"), 1


def split_sections(text: str) -> dict:
    sections, current = {}, "header"
    for line in text.splitlines():
        key = line.strip().lower().rstrip(":")
        hit = next((s for s, alts in SECTION_HEADS.items() if key in alts), None)
        if hit:
            current = hit
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items()}


def contact_info(text: str) -> dict:
    low = text.lower()
    return {
        "email": bool(re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", text)),
        "phone": bool(re.search(r"(\+?\d[\d\s-]{8,}\d)", text)),
        "linkedin": "linkedin.com" in low,
        "portfolio": "github" in low or "portfolio" in low,
    }


def extract_bullets(text: str) -> list:
    """Joins wrapped bullet lines back into single bullets."""
    bullets, cur = [], None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith(BULLET_START):
            if cur:
                bullets.append(cur)
            cur = line.lstrip("-•*–▪ ").strip()
        elif cur and not line.isupper() and not re.match(r"^\d+\.", line) and "|" not in line:
            cur += " " + line
        else:
            if cur:
                bullets.append(cur)
            cur = None
    if cur:
        bullets.append(cur)
    return bullets

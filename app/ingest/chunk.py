"""Split pages into retrieval chunks that never cross a page boundary (so every citation has
an exact page) and that start at clause boundaries where possible (so a chunk is a rule)."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from app.ingest.extract import Page

# Lines that are page furniture, not content.
_BOILERPLATE = [
    re.compile(r"^Page \d+ of \d+$", re.I),
    re.compile(r"^Non-Confidential$", re.I),
    re.compile(r"^National Stock Exchange of India Limited$", re.I),
    re.compile(r"^Securities and Exchange Board of India$", re.I),
    re.compile(r"[ऀ-ॿ]"),  # Devanagari letterhead on SEBI pages
]

# A line starting with a clause marker begins a new unit: "8.4.8.16.", "6.2.4", "1.", "(a)", "a)", "iv.", "Q3", bullets.
_CLAUSE = re.compile(
    r"^(\d+(\.\d+){0,6}\.?\s|\(?[a-z]{1,3}\)\s|\(?[ivxlc]{1,6}[.)]\s|[A-Z]\.\s|Q\d+|\d+\)\s|[••-]\s?)"
)
_CLAUSE_ID = re.compile(r"^(\d+(\.\d+){1,6})\.?")

MAX_WORDS = 220
MIN_WORDS = 40
MIN_PAGE_WORDS = 20     # pages with less content (blank, all struck out, a lone heading) are never cited


@dataclass
class Chunk:
    id: str
    doc: str
    page: int
    clause: str | None
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def _units(text: str, page_no: int, paragraph_breaks: bool = False) -> list[str]:
    """Split a page into clause units. On OCR pages a blank line also ends a unit: OCR keeps
    paragraph breaks reliably but sometimes drops hanging list numbers ("2.", "3.")."""
    lines = [ln.strip() for ln in text.split("\n")]
    # a bare number equal to the page number is a page footer/header; other bare numbers are content
    lines = [ln for ln in lines if ln != str(page_no) and not any(p.search(ln) for p in _BOILERPLATE)]
    units: list[list[str]] = []
    new_para = True
    for ln in lines:
        if not ln:
            new_para = paragraph_breaks or new_para
            continue
        if not units or _CLAUSE.match(ln) or (paragraph_breaks and new_para):
            units.append([ln])
        else:
            units[-1].append(ln)
        new_para = False
    out = []
    for u in units:
        s = " ".join(u)
        s = re.sub(r"\s+", " ", s).strip()
        if s:
            out.append(s)
    return out


def content_words(text: str, page_no: int) -> int:
    """Words on a page after removing page furniture (headers, footers, letterheads)."""
    return sum(len(u.split()) for u in _units(text, page_no))


def _split_long(unit: str) -> list[str]:
    words = unit.split()
    if len(words) <= MAX_WORDS:
        return [unit]
    sentences = re.split(r"(?<=[.;:])\s+", unit)
    parts, cur = [], []
    for s in sentences:
        if cur and len(" ".join(cur + [s]).split()) > MAX_WORDS:
            parts.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        parts.append(" ".join(cur))
    # a single giant "sentence" (tables) -> hard split
    final = []
    for p in parts:
        w = p.split()
        for i in range(0, len(w), MAX_WORDS):
            final.append(" ".join(w[i:i + MAX_WORDS]))
    return final


def chunk_pages(pages: list[Page], doc_no: str) -> list[Chunk]:
    chunks: list[Chunk] = []
    for page in pages:
        if content_words(page.text, page.page) < MIN_PAGE_WORDS:
            continue
        units = [p for u in _units(page.text, page.page, page.extraction == "ocr") for p in _split_long(u)]
        groups: list[list[str]] = []
        for u in units:
            if groups and len(" ".join(groups[-1] + [u]).split()) <= MAX_WORDS \
                    and (len(" ".join(groups[-1]).split()) < MIN_WORDS or len(u.split()) < MIN_WORDS):
                groups[-1].append(u)
            elif groups and len(" ".join(groups[-1] + [u]).split()) <= MAX_WORDS // 2:
                groups[-1].append(u)
            else:
                groups.append([u])
        for i, g in enumerate(groups):
            text = "\n".join(g)
            m = _CLAUSE_ID.match(g[0])
            chunks.append(Chunk(id=f"{doc_no}-p{page.page}-{i}", doc=page.doc, page=page.page,
                                clause=m.group(1) if m else None, text=text))
    return chunks

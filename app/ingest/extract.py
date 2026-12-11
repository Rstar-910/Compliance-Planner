"""Page-aware text extraction.

PDF: PyMuPDF gives true page numbers.
DOCX: Word has no fixed pages; we walk the body in order (paragraphs and tables) and advance
the page counter at Word's stored `w:lastRenderedPageBreak` and explicit page breaks, which
Word writes when it last laid the document out. Page numbers are therefore those a reader
sees when opening the file in Word.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf

from app.ingest import ocr
from app.ingest.clean import CleanState, clean_page

log = logging.getLogger("extract")

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class Page:
    doc: str
    page: int
    text: str
    extraction: str = "text"      # text | ocr | docx
    text_layer: str = ""          # the PDF text layer, kept when OCR text replaced it
    cleaned: bool = False         # struck-out text or old-wording footnotes were removed


def _clean(text: str) -> str:
    text = text.replace(" ", " ").replace("​", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: Path) -> list[Page]:
    state = CleanState()
    with pymupdf.open(path) as d:
        pages = []
        for i, p in enumerate(d):
            cleaned = clean_page(p, state)
            text = ocr.join_markers(_clean(cleaned or p.get_text()))   # "1." alone on a line -> "1. Clients..."
            pages.append(Page(path.name, i + 1, text, cleaned=cleaned is not None))
    if state.struck_chars:
        log.info("%s: dropped %d struck-out (deleted) characters on %d pages",
                 path.name, state.struck_chars, len(state.pages_changed))
    if state.prior_footnotes:
        log.info("%s: cut %d 'prior to substitution' footnotes", path.name, state.prior_footnotes)
    return pages


def extract_docx(path: Path) -> list[Page]:
    d = docx.Document(str(path))
    pages: list[list[str]] = [[]]

    def text_of(el) -> str:
        return "".join(t.text or "" for t in el.iter(_W + "t"))

    def breaks_in(el) -> int:
        n = len(list(el.iter(_W + "lastRenderedPageBreak")))
        n += sum(1 for br in el.iter(_W + "br") if br.get(_W + "type") == "page")
        return n

    for el in d.element.body.iterchildren():
        tag = el.tag.replace(_W, "")
        if tag not in ("p", "tbl"):
            continue
        for _ in range(breaks_in(el)):
            pages.append([])
        if tag == "p":
            t = text_of(el)
            if t.strip():
                pages[-1].append(t)
        else:
            for row in el.iter(_W + "tr"):
                cells = [text_of(c).strip() for c in row.iter(_W + "tc")]
                line = " | ".join(c for c in cells if c)
                if line:
                    pages[-1].append(line)
    out = [Page(path.name, i + 1, _clean("\n".join(lines)), "docx") for i, lines in enumerate(pages)]
    return [p for p in out if p.text]


def apply_ocr(path: Path, pages: list[Page], ocr_texts: list[str], vocab: set[str]) -> list[int]:
    """Replace the text of pages whose text layer misses words that OCR sees.
    Returns the page numbers that now use OCR text."""
    used = []
    with pymupdf.open(path) as d:
        for page, raw in zip(pages, ocr_texts, strict=True):
            # judged on the raw text layer: a page whose text is all struck out is not "blank"
            near_blank = len(d[page.page - 1].get_text().split()) < ocr.NEAR_BLANK_WORDS
            if page.cleaned and not near_blank:
                continue    # OCR would bring back the struck-out text / old footnote wording we removed
            ocr_text = _clean(ocr.join_markers(ocr.clean_ocr(raw, vocab)))
            if len(ocr.missing_words(page.text, ocr_text, vocab)) >= ocr.MIN_MISSING_WORDS \
                    or (near_blank and len(ocr_text.split()) > len(page.text.split()) + 5):
                page.text_layer, page.text, page.extraction = page.text, ocr_text, "ocr"
                used.append(page.page)
    return used


def extract(path: Path) -> list[Page]:
    if path.suffix.lower() == ".pdf":
        return extract_pdf(path)
    if path.suffix.lower() == ".docx":
        return extract_docx(path)
    raise ValueError(f"unsupported file type: {path}")

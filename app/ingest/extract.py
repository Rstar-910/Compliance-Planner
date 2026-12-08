"""Page-aware text extraction.

PDF: PyMuPDF gives true page numbers.
DOCX: Word has no fixed pages; we walk the body in order (paragraphs and tables) and advance
the page counter at Word's stored `w:lastRenderedPageBreak` and explicit page breaks, which
Word writes when it last laid the document out. Page numbers are therefore those a reader
sees when opening the file in Word.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import docx
import pymupdf

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


@dataclass
class Page:
    doc: str
    page: int
    text: str


def _clean(text: str) -> str:
    text = text.replace(" ", " ").replace("​", "")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf(path: Path) -> list[Page]:
    with pymupdf.open(path) as d:
        return [Page(path.name, i + 1, _clean(p.get_text())) for i, p in enumerate(d)]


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
    out = [Page(path.name, i + 1, _clean("\n".join(lines))) for i, lines in enumerate(pages)]
    return [p for p in out if p.text]


def extract(path: Path) -> list[Page]:
    if path.suffix.lower() == ".pdf":
        return extract_pdf(path)
    if path.suffix.lower() == ".docx":
        return extract_docx(path)
    raise ValueError(f"unsupported file type: {path}")

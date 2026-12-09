"""Text cleaning that needs the PDF page itself, not just its text.

1. Tracked changes (doc 16). The redline marks deleted text with a coloured line through the
   middle of the words, and inserted text with a coloured line under them. Characters crossed by a
   horizontal line in the middle band of their box are dropped, so only the current wording is
   indexed (character level, because a strike line can cover part of a span).

2. "Prior text" footnotes (docs 13, 14). Consolidated regulations keep the old wording in
   footnotes: "Substituted by ... w.e.f. 17-1-2023. Prior to the substitution, clause (f) read as
   under: ...". The old wording must never be cited as current, so each such footnote is cut at
   "Prior to ..." (the "Substituted by ... w.e.f." part stays). A footnote that continues on the next
   page is followed there.

clean_page() returns None when a page needs neither, so ordinary pages keep PyMuPDF's plain text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import pymupdf

_BLACK = 0
_PRIOR = re.compile(r"Prior to (?:its|the|this) (?:substitution|omission|amendment|insertion|deletion)", re.I)
_PAGE_FOOTER = re.compile(r"^\s*Page \d+ of \d+\s*$", re.I)
_FOOTNOTE_MAX_PT = 10.5     # footnote text is 10pt in docs 13/14; body text is 12pt
_BODY_MIN_PT = 11.5
_MARKER_MAX_PT = 8.0        # footnote numbers are 6.5pt superscripts


@dataclass
class CleanState:
    """Carried from one page to the next of the same document."""
    dropping_footnote: bool = False     # the last footnote of the previous page was old wording
    struck_chars: int = 0
    prior_footnotes: int = 0
    pages_changed: list[int] = field(default_factory=list)


def _hlines(page: pymupdf.Page) -> list[tuple[float, float, float]]:
    """Horizontal lines on the page as (x0, x1, y): drawn lines and very thin rectangles."""
    out = []
    for d in page.get_drawings():
        for it in d["items"]:
            if it[0] == "l" and abs(it[1].y - it[2].y) < 0.5 and abs(it[1].x - it[2].x) > 3:
                out.append((min(it[1].x, it[2].x), max(it[1].x, it[2].x), it[1].y))
            elif it[0] == "re" and it[1].height < 1.5 and it[1].width > 3:
                r = it[1]
                out.append((r.x0, r.x1, (r.y0 + r.y1) / 2))
    return out


def _struck(bbox, lines) -> bool:
    x0, y0, x1, y1 = bbox
    h, cx = max(y1 - y0, 1.0), (x0 + x1) / 2
    return any(lx0 <= cx <= lx1 and 0.3 < (ly - y0) / h < 0.75 for lx0, lx1, ly in lines)


def _line_text(line: dict, lines) -> tuple[str, int]:
    """Text of a rawdict line without struck characters; returns (text, n_struck)."""
    parts, n = [], 0
    for s in line["spans"]:
        colored = s["color"] != _BLACK
        for ch in s["chars"]:
            if colored and lines and _struck(ch["bbox"], lines):
                n += 1
                continue
            parts.append(ch["c"])
    return "".join(parts), n


def clean_page(page: pymupdf.Page, state: CleanState) -> str | None:
    """Page text without struck-out characters and old-wording footnotes, or None if unchanged."""
    lines = _hlines(page)
    raw = page.get_text("rawdict")
    rows = []   # (y, text, max_size, starts_with_marker, n_struck)
    for b in raw["blocks"]:
        for ln in b.get("lines", []):
            text, n = _line_text(ln, lines)
            sizes = [s["size"] for s in ln["spans"] if "".join(c["c"] for c in s["chars"]).strip()]
            first = next((s for s in ln["spans"] if "".join(c["c"] for c in s["chars"]).strip()), None)
            rows.append((ln["bbox"][1], text, max(sizes, default=0.0),
                         bool(first and first["size"] <= _MARKER_MAX_PT), n, b["number"]))
    struck = sum(r[4] for r in rows)

    # footnote zone: small-font lines below the last body line
    body_y = max((r[0] for r in rows if r[2] >= _BODY_MIN_PT and not _PAGE_FOOTER.match(r[1])), default=None)
    drop: set[int] = set()
    cut: dict[int, str] = {}
    dropping = state.dropping_footnote
    in_zone_started = False
    prior_here = 0
    for i, (y, text, size, marker, _, _) in enumerate(rows):
        is_foot = body_y is not None and y > body_y and 0 < size <= _FOOTNOTE_MAX_PT and text.strip()
        if not is_foot:
            continue
        if marker:
            dropping = False            # a new footnote starts
        elif not in_zone_started and not state.dropping_footnote:
            dropping = False
        in_zone_started = True
        if dropping:
            drop.add(i)
            continue
        m = _PRIOR.search(text)
        if m:
            cut[i] = text[: m.start()].rstrip()
            dropping = True
            prior_here += 1
    state.dropping_footnote = dropping if in_zone_started else state.dropping_footnote

    if not struck and not drop and not cut:
        return None
    state.struck_chars += struck
    state.prior_footnotes += prior_here
    state.pages_changed.append(page.number + 1)
    out, block = [], None
    for i, (_, text, _, _, _, bno) in enumerate(rows):
        if i in drop:
            continue
        text = cut.get(i, text)
        if block is not None and bno != block:
            out.append("")
        block = bno
        out.append(text)
    return "\n".join(out)

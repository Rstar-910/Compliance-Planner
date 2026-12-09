"""Text cleaning that needs the PDF page itself (not just its text).

Tracked changes (doc 16): the redline marks deleted text with a coloured line through the middle
of the words, and inserted text with a coloured line under them. A span is "struck" when a
horizontal line crosses the middle band of its box.
"""
from __future__ import annotations

import pymupdf

_BLACK = 0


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


def struck_spans(page: pymupdf.Page) -> list[dict]:
    """Coloured text spans with a line through their middle (tracked-change deletions)."""
    lines = _hlines(page)
    if not lines:
        return []
    out = []
    for b in page.get_text("dict")["blocks"]:
        for ln in b.get("lines", []):
            for s in ln["spans"]:
                if s["color"] == _BLACK or not s["text"].strip():
                    continue
                x0, y0, x1, y1 = s["bbox"]
                h = max(y1 - y0, 1.0)
                for lx0, lx1, ly in lines:
                    if lx0 < x1 - 1 and lx1 > x0 + 1 and 0.3 < (ly - y0) / h < 0.75:
                        out.append(s)
                        break
    return out


def has_tracked_changes(page: pymupdf.Page) -> bool:
    return bool(struck_spans(page))

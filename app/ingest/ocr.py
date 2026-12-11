"""OCR fallback for PDF pages whose text layer is missing words.

Some PDFs show text that their text layer does not contain. In doc 03, rule I.h comes out as
"should be hosted servers" while the page shows "should be hosted on brokers' cloud servers", and
whole sentences of C.3/C.4 are missing. A word-count check cannot see that, so for every PDF page we:

  1. render it (200 DPI) and OCR it with the `tesseract` command;
  2. align the OCR words with the text-layer words and keep the words OCR inserts that the text
     layer has nowhere on the page (so a different reading order is not mistaken for a gap);
  3. count only words found in the corpus vocabulary (this drops OCR garbage from the Hindi
     letterhead and table-of-contents dot leaders) and not in letterhead/logo text;
  4. use the OCR text for that page when at least MIN_MISSING_WORDS such words are missing.

Pages that app/ingest/clean.py changed (doc 16 tracked changes, old-wording footnotes in docs
13/14) are never replaced, unless their text layer is near-blank: OCR cannot tell struck-out text
from current text, and it would bring the removed footnote wording back.

OCR text is cached per file hash in data/ocr_cache/, so rebuilding the index is fast.
OCR_MODE=auto (default; skipped with a warning if tesseract is not installed) or off.
"""
from __future__ import annotations

import difflib
import json
import logging
import os
import re
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pymupdf
from rapidfuzz import fuzz

log = logging.getLogger("ocr")

DPI = 200
MIN_MISSING_WORDS = 2      # missing real words that make a page use OCR
NEAR_BLANK_WORDS = 40      # a text layer this short is OCR'd even on tracked-change pages
_LOGO = {"nse", "continuation", "sheet", "nifty", "circular", "page", "non", "confidential"}
_NOISE_LINE = re.compile(r"\.{4,}|securities and exchange board of india|national stock exchange of india", re.I)
_TOC_RUN = re.compile(r"(?:\b[ces]{2,}\b\s*){4,}|\b[ce]{6,}\b")
_FOOTER = re.compile(r"\bpage \d+ of \d+\b")
_LETTERHEAD = re.compile(r"exchange board of india|stock exchange of india|continuation sheet", re.I)


def mode() -> str:
    """'auto' or 'off' (OCR_MODE). 'auto' turns itself off if tesseract is not installed."""
    m = os.environ.get("OCR_MODE", "auto").strip().lower() or "auto"
    if m not in ("auto", "off"):
        raise ValueError(f"OCR_MODE must be auto or off, got {m!r}")
    if m == "auto" and not shutil.which("tesseract"):
        log.warning("tesseract not found: OCR fallback is off, so text missing from PDF text layers "
                    "(e.g. doc 03 rules C.3, C.4, I.h) will not be indexed")
        return "off"
    return m


def words(text: str) -> list[str]:
    text = "\n".join(line for line in text.split("\n") if not _NOISE_LINE.search(line))
    return re.findall(r"[a-z0-9]+", text.lower().replace("’", "'"))


def vocabulary(texts) -> set[str]:
    v: set[str] = set()
    for t in texts:
        v.update(re.findall(r"[a-z]{3,}", t.lower()))
    return v


def missing_words(text: str, ocr: str, vocab: set[str]) -> list[str]:
    """Real words OCR sees on the page that the text layer has nowhere on the page."""
    a, b = words(text), words(ocr)
    page = " ".join(a)
    out: list[str] = []
    for op, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        inserted = (op == "insert" and j2 - j1 >= 2) or (op == "replace" and (j2 - j1) - (i2 - i1) >= 3)
        if not inserted:
            continue
        run = _FOOTER.sub(" ", " ".join(b[j1:j2]))
        if _TOC_RUN.search(run):
            continue
        long_words = re.findall(r"[a-z]{3,}", run)
        good = [w for w in long_words if w in vocab and w not in _LOGO]
        if len(good) < 2 or len(good) < 0.6 * len(long_words):
            continue
        if fuzz.partial_ratio(run, page) >= 85:     # same words elsewhere: reading order, not a gap
            continue
        out += good
    return out


def clean_ocr(text: str, vocab: set[str]) -> str:
    """Drop OCR lines that are mostly not words (letterhead logos, stamps, dot leaders)."""
    keep = []
    for line in text.split("\n"):
        if _LETTERHEAD.search(line) and len(line.split()) <= 10:
            continue
        ws = re.findall(r"[A-Za-z]{3,}", line)
        if len(ws) >= 2 and sum(w.lower() in vocab for w in ws) < 0.5 * len(ws):
            continue
        if _TOC_RUN.search(line.lower()):
            continue
        keep.append(line)
    return "\n".join(keep)


_LONE_MARKER = re.compile(r"^\(?([0-9]{1,2}(\.[0-9]+)*|[a-zA-Z]|[ivxlc]{1,6})[.)]$")


def join_markers(text: str) -> str:
    """A hanging clause number sits on its own line ("1." / blank / "Clients can..."): Tesseract does this, and so
    does PyMuPDF's text layer for most circulars here (992 such lines in the index before this ran on every page).
    Join it to the next text line so the chunker sees "1. Clients can..." as a clause start and a quote keeps its
    clause number."""
    lines, out, pending = text.split("\n"), [], None
    for line in lines:
        st = line.strip()
        if pending is not None:
            if not st:
                continue
            out.append(f"{pending} {st}")
            pending = None
        elif _LONE_MARKER.match(st):
            pending = st
        else:
            out.append(line)
    if pending is not None:
        out.append(pending)
    return "\n".join(out)


def _tesseract(png: bytes) -> str:
    env = {**os.environ, "OMP_THREAD_LIMIT": "1"}   # one thread each; we run pages in parallel
    r = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "3"], input=png,
                       capture_output=True, env=env, check=False)
    if r.returncode != 0:
        raise RuntimeError(f"tesseract failed: {r.stderr.decode(errors='replace')[:200]}")
    return r.stdout.decode("utf-8", errors="replace")


def ocr_pdf(path: Path, file_hash: str, cache_dir: Path) -> list[str]:
    """OCR text of every page of a PDF (cached by file hash)."""
    cache = cache_dir / f"{path.stem}.{file_hash}.{DPI}dpi.json"
    if cache.exists():
        return json.loads(cache.read_text())
    with pymupdf.open(path) as d:
        pngs = [p.get_pixmap(dpi=DPI).tobytes("png") for p in d]
    with ThreadPoolExecutor(max_workers=os.cpu_count() or 2) as ex:
        texts = list(ex.map(_tesseract, pngs))
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(texts))
    return texts

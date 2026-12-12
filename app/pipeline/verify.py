"""Deterministic citation checking.

The model cites a chunk label and a quote. We never trust the model for document names or page
numbers: those come from the chunk. The quote must actually appear on the cited page (fuzzy match
tolerates PDF whitespace/hyphenation noise). Matching quotes are replaced with the exact source text;
quotes that cannot be found are dropped, and an item left without any valid citation is removed.
Citations to blank pages (fewer than MIN_PAGE_WORDS words of content) are never accepted.

Superseded documents are never cited as current: a citation to one is moved to the same wording in
the document that replaced it (doc 10 -> doc 11 kept most clauses, renumbered), or dropped. An item
left with no citation that way is returned separately, so the planner can turn it into an open
question instead of silently losing it.
"""
from __future__ import annotations

import re
import unicodedata

from rapidfuzz import fuzz

from app.ingest.chunk import MIN_PAGE_WORDS, content_words

QUOTE_THRESHOLD = 90.0
MAX_QUOTE_WORDS = 25
_TRANS = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-",
                        "—": "-", " ": " ", "": " ", "•": " "})


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKC", s or "").translate(_TRANS).lower()
    s = re.sub(r"-\s+", "-", s)
    return re.sub(r"\s+", " ", s).strip()


def _display(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def find_quote(quote: str, text: str, threshold: float = QUOTE_THRESHOLD) -> str | None:
    """Return the exact source span matching `quote` in `text`, or None."""
    q, t = norm(quote), norm(text)
    if len(q) < 12:
        return None
    if q in t:
        return _exact_span(text, q) or _display(quote)
    al = fuzz.partial_ratio_alignment(q, t, score_cutoff=threshold)
    if al is None:
        return None
    return _exact_span(text, t[al.dest_start:al.dest_end]) or _display(quote)


def _norm_map(s: str) -> tuple[str, list[int]]:
    """norm(s), plus for each of its characters the index in `s` it came from."""
    chars: list[str] = []
    pos: list[int] = []
    for i, ch in enumerate(s):
        for c in unicodedata.normalize("NFKC", ch).translate(_TRANS).lower():
            chars.append(c)
            pos.append(i)
    out: list[str] = []
    out_pos: list[int] = []
    k = 0
    while k < len(chars):
        if chars[k].isspace():
            start = k
            while k < len(chars) and chars[k].isspace():
                k += 1
            if out and out[-1] != "-":           # "-\s+" -> "-", other whitespace runs -> " "
                out.append(" ")
                out_pos.append(pos[start])
            continue
        out.append(chars[k])
        out_pos.append(pos[k])
        k += 1
    while out and out[-1] == " ":
        out.pop()
        out_pos.pop()
    return "".join(out), out_pos


def _exact_span(original: str, normalized_span: str) -> str | None:
    """Map a span found in normalized text back to the original text: the returned quote keeps the source's
    case, curly quotes, dashes and line-break hyphens (only whitespace runs are collapsed)."""
    t, pos = _norm_map(original)
    i = t.find(normalized_span) if normalized_span and t == norm(original) else -1
    if i >= 0:
        return _display(original[pos[i]: pos[i + len(normalized_span) - 1] + 1])
    words = normalized_span.split()
    if not words:
        return None
    # Build a regex that matches the words separated by any whitespace/hyphen noise.
    pattern = r"[\s\-]*".join(re.escape(w) for w in words)
    m = re.search(pattern, unicodedata.normalize("NFKC", original).translate(_TRANS), flags=re.I)
    return _display(m.group(0)) if m else _display(normalized_span)


def trim_quote(span: str, claim: str, max_words: int = MAX_QUOTE_WORDS) -> str:
    """Cut a long verbatim quote to the `max_words` window that shares the most words with the claim
    (earliest window on ties). The result is still a contiguous piece of the source text."""
    words = span.split()
    if len(words) <= max_words:
        return span
    want = {w for w in re.findall(r"[a-z0-9]+", claim.lower()) if len(w) > 2}
    def score(i: int) -> int:
        return len(want & {w for x in words[i:i + max_words] for w in re.findall(r"[a-z0-9]+", x.lower())})
    best = max(range(len(words) - max_words + 1), key=lambda i: (score(i), -i))
    return " ".join(words[best:best + max_words])


def quote_context(quote: str, page: str, chars: int = 200) -> str:
    """The source text around a (verified, verbatim) quote: `chars` characters on each side, so the
    LLM check sees what a bare heading or clause number introduces. Empty if it cannot be located."""
    text = _display(page)
    i = text.find(_display(quote))
    if i < 0:                                  # fall back to the first words (case/spacing noise)
        head = " ".join(_display(quote).split()[:6])
        i = text.lower().find(head.lower()) if head else -1
    if i < 0:
        return ""
    start, end = max(0, i - chars), min(len(text), i + len(_display(quote)) + chars)
    return ("..." if start else "") + text[start:end] + ("..." if end < len(text) else "")


_CLAUSE_START = re.compile(r"^\s*[\(\[]?\d+(\.\d+)*[.)\]]?")


def extend_heading(span: str, page: str, max_words: int = 40) -> str:
    """A quote that is only a heading or clause title ("2.2.5.3. Addition of segment/ Version change") shows
    no rule. Extend it with the text that follows it on the page (verbatim, contiguous), up to
    `max_words`; trim_citations later keeps the 25 words that best match the claim."""
    words = span.split()
    alpha = [w for w in words if w[:1].isalpha()]
    title_case = bool(alpha) and sum(w[0].isupper() for w in alpha) >= 0.5 * len(alpha)
    # a clause number at the start, or a short Title Case phrase - not any quote without a full stop
    # (models often quote rule fragments such as "Brokers shall keep audit logs")
    heading_like = len(words) <= 10 and (bool(_CLAUSE_START.match(span))
                                         or (title_case and not span.rstrip().endswith((".", ";", ":"))))
    if not heading_like:
        return span
    text = _display(page)
    i = text.find(_display(span))
    if i < 0:
        return span
    longer = " ".join(text[i:].split()[:max_words])
    return longer if len(longer.split()) > len(words) else span


def trim_citations(items: list[dict], stats: dict) -> None:
    """Cut quotes over MAX_QUOTE_WORDS for the response, in place. Runs after the LLM support check,
    so that check judges the full quote; the response still only shows <= 25 verbatim words."""
    for item in items:
        claim = " ".join(str(item.get(k, "")) for k in ("step", "why", "what", "alternative"))
        for c in item.get("citations") or []:
            if len(c["quote"].split()) > MAX_QUOTE_WORDS:
                c["quote"] = trim_quote(c["quote"], claim)
                stats["quotes_trimmed"] = stats.get("quotes_trimmed", 0) + 1


def parse_label(label: str) -> list[str]:
    return re.findall(r"C\d+", label or "")


def check_citations(items: list[dict], labels: dict, page_text, stats: dict,
                    doc_pages=None) -> tuple[list[dict], list[tuple[dict, list]]]:
    """Validate the citations of plan / not_allowed items in place.

    labels: "C3" -> Retrieved; page_text(doc, page) -> full page text;
    doc_pages(doc) -> [(page, text), ...] of a whole document (to find a quote in a replacing document).
    Returns (kept, superseded_only):
      kept: the items that still have at least one valid citation; each citation becomes
            {"document", "page", "quote"} with the quote snapped to the source text;
      superseded_only: [(item, [(superseded document, replaced_by), ...])] for items whose only valid
            quotes are in superseded documents.
    """
    def blank(r) -> bool:   # never cite a blank page (e.g. from an index built before the page rule)
        return content_words(page_text(r.chunk.document, r.chunk.page), r.chunk.page) < MIN_PAGE_WORDS

    def redirect(r, quote: str):
        """Same wording in the replacing document -> (document, page, span), else None."""
        if not (doc_pages and r.replaced_by):
            return None
        for page, text in doc_pages(r.replaced_by):
            if content_words(text, page) < MIN_PAGE_WORDS:
                continue
            span = find_quote(quote, text)
            if span:
                return r.replaced_by, page, span
        return None

    kept, superseded_only = [], []
    for item in items:
        valid = []
        superseded_from = set()
        for cit in item.get("citations") or []:
            stats["citations"] += 1
            quote = (cit.get("quote") or "").strip().strip('"').strip("“”")
            found = None
            for lab in parse_label(str(cit.get("chunk", ""))):
                r = labels.get(lab)
                if r is None or blank(r):
                    continue
                span = find_quote(quote, r.chunk.text) or find_quote(quote, page_text(r.chunk.document, r.chunk.page))
                if span:
                    found = (r, span)
                    break
            if found is None:
                # The model may have cited the wrong label: search every retrieved excerpt.
                for r in labels.values():
                    if blank(r):
                        continue
                    span = find_quote(quote, r.chunk.text)
                    if span:
                        found = (r, span)
                        stats["relabelled"] += 1
                        break
            if found is None:
                stats["bad_quotes"] += 1
                continue
            r, span = found
            longer = extend_heading(span, page_text(r.chunk.document, r.chunk.page))
            if longer != span:
                span = longer
                stats["headings_extended"] = stats.get("headings_extended", 0) + 1
            c = {"document": r.chunk.document, "page": r.chunk.page, "quote": span}
            if getattr(r, "status", "") == "superseded":
                moved = redirect(r, span)
                if moved is None:
                    stats["superseded_dropped"] = stats.get("superseded_dropped", 0) + 1
                    superseded_from.add((r.chunk.document, r.replaced_by))
                    continue
                c = {"document": moved[0], "page": moved[1], "quote": moved[2]}
                stats["superseded_redirected"] = stats.get("superseded_redirected", 0) + 1
            if c not in valid:
                valid.append(c)
        if valid:
            item["citations"] = valid
            kept.append(item)
        elif superseded_from:
            superseded_only.append((item, sorted(superseded_from)))
        else:
            stats["dropped_items"] += 1
            stats.setdefault("dropped", []).append(item.get("step") or item.get("what"))
    return kept, superseded_only

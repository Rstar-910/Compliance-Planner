"""Ingestion: OCR gap detection and OCR text handling (no tesseract needed)."""
import pytest

from app.ingest import ocr
from app.ingest.chunk import chunk_pages
from app.ingest.extract import Page
from tests.paths import HAS_INDEX, INDEX_DIR

VOCAB = ocr.vocabulary(["all retail algorithms including those provided by empanelled algo providers "
                        "should be hosted on brokers cloud servers notes these standards clients "
                        "technology platform tech savvy investors developed through third parties"])


def test_missing_words_finds_text_dropped_mid_line():
    # doc 03 rule I.h: the text layer lacks "on brokers' cloud"
    layer = "h. All Retail Algorithms, including those provided by empanelled Algo providers should be hosted\nservers."
    seen = "h. All Retail Algorithms, including those provided by empanelled Algo providers should be hosted\non brokers’ cloud servers."
    assert ocr.missing_words(layer, seen, VOCAB) == ["brokers", "cloud"]


def test_missing_words_ignores_reading_order_and_garbage():
    layer = "Tech savvy investors developed through third parties.\nThese standards apply to clients."
    reordered = "These standards apply to clients.\nTech savvy investors developed through third parties."
    assert ocr.missing_words(layer, reordered, VOCAB) == []
    letterhead = "anda oftyft atx fata ate\n" + layer      # OCR of the Hindi letterhead
    assert ocr.missing_words(layer, letterhead, VOCAB) == []
    footer = layer + "\nPage 6 of 6"
    assert ocr.missing_words(layer, footer, VOCAB) == []


def test_clean_ocr_drops_letterhead_and_dot_leaders():
    text = ("Sep LE 2s bere | eee apa and Exchange Board of India\n"
            "Section 8: Algorithmic Trading eee eee neces nee nesessess 33\n"
            "These standards apply to clients.")
    assert ocr.clean_ocr(text, VOCAB) == "These standards apply to clients."


def test_join_markers_reattaches_hanging_clause_numbers():
    text = "B. Standards\n\n1.\n\nClients can use API connectivity\nonly for automation.\n\n(iv)\nNext rule"
    assert ocr.join_markers(text) == ("B. Standards\n\n1. Clients can use API connectivity\n"
                                      "only for automation.\n\n(iv) Next rule")


def test_ocr_pages_split_at_paragraph_breaks():
    body = "word " * 60
    text = f"1. First rule {body}\n\nThe threshold is 10 orders per second {body}\n\nBelow it orders {body}"
    as_text = chunk_pages([Page("d.pdf", 3, text, "text")], "03")
    as_ocr = chunk_pages([Page("d.pdf", 3, text, "ocr")], "03")
    assert len(as_text) == 1          # no clause markers: one unit
    assert len(as_ocr) == 3           # OCR dropped the "2." / "3." markers; paragraphs still split


def test_mode(monkeypatch):
    monkeypatch.setenv("OCR_MODE", "off")
    assert ocr.mode() == "off"
    monkeypatch.setenv("OCR_MODE", "auto")
    monkeypatch.setattr(ocr.shutil, "which", lambda _: None)
    assert ocr.mode() == "off"        # no tesseract: skipped with a warning, not a crash


# ---------------------------------------------------------------- cleaners (synthetic PDFs)
import pymupdf  # noqa: E402

from app.ingest.clean import CleanState, clean_page  # noqa: E402

RED = (0.71, 0.03, 0.18)


def _redline_page(doc):
    p = doc.new_page()
    p.insert_text((72, 100), "Brokers shall keep audit logs.", fontsize=12)
    p.insert_text((72, 130), "Old rule that was deleted.", fontsize=12, color=RED)
    w = pymupdf.get_text_length("Old rule that was deleted.", fontsize=12)
    p.draw_line((72, 126), (72 + w, 126), color=RED)          # through the middle: deletion
    p.insert_text((72, 160), "New rule that was inserted.", fontsize=12, color=RED)
    w = pymupdf.get_text_length("New rule that was inserted.", fontsize=12)
    p.draw_line((72, 162), (72 + w, 162), color=RED)          # underline: insertion
    return p


def test_clean_page_drops_struck_text_keeps_inserted():
    doc = pymupdf.open()
    state = CleanState()
    text = clean_page(_redline_page(doc), state)
    assert "Brokers shall keep audit logs." in text
    assert "New rule that was inserted." in text
    assert "deleted" not in text and state.struck_chars > 0


def test_clean_page_cuts_prior_text_footnotes_across_pages():
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 100), "(f) Change in control means the following.", fontsize=12)
    p1.insert_text((72, 700), "1", fontsize=6.5)
    p1.insert_text((78, 703), "Substituted by the Amendment Regulations, 2023 w.e.f. 17-1-2023. "
                              "Prior to the substitution,", fontsize=10)
    p1.insert_text((72, 716), "clause (f) read as under: old control wording", fontsize=10)
    p2 = doc.new_page()
    p2.insert_text((72, 100), "(g) Next definition.", fontsize=12)
    p2.insert_text((72, 700), "continued old wording from the last page", fontsize=10)
    p2.insert_text((72, 713), "2", fontsize=6.5)
    p2.insert_text((78, 716), "Inserted by the Second Amendment Regulations, 2024.", fontsize=10)
    state = CleanState()
    t1, t2 = clean_page(doc[0], state), clean_page(doc[1], state)   # handles change after new_page()
    assert "w.e.f. 17-1-2023." in t1 and "Change in control" in t1
    assert "Prior to" not in t1 and "old control wording" not in t1
    assert "continued old wording" not in t2 and "Inserted by the Second Amendment" in t2
    assert "(g) Next definition." in t2 and state.prior_footnotes == 1


def test_clean_page_leaves_ordinary_pages_alone():
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text((72, 100), "Plain rule text.", fontsize=12)
    p.draw_line((72, 110), (300, 110))                         # a black rule line, not a strike
    assert clean_page(p, CleanState()) is None


# ---------------------------------------------------------------- blank pages
from types import SimpleNamespace  # noqa: E402

from app.pipeline.verify import check_citations  # noqa: E402


def test_blank_and_heading_only_pages_make_no_chunks():
    rule = "1. Brokers shall keep audit logs of every order placed through the API for five years. " * 2
    pages = [Page("d.pdf", 1, ""), Page("d.pdf", 2, "SECOND SCHEDULE\nFEES\nPage 2 of 9"), Page("d.pdf", 3, rule)]
    assert [c.page for c in chunk_pages(pages, "d")] == [3]


def test_verifier_rejects_citations_to_blank_pages():
    quote = "Brokers shall keep audit logs"
    pages = {("d.pdf", 1): "Brokers shall keep audit logs.", ("d.pdf", 2): "Brokers shall keep audit logs. " * 5}
    labels = {f"C{n}": SimpleNamespace(chunk=SimpleNamespace(document="d.pdf", page=n, text=pages[("d.pdf", n)]))
              for n in (1, 2)}
    items = [{"step": "keep logs", "citations": [{"chunk": "C1", "quote": quote}]}]
    stats = {"citations": 0, "bad_quotes": 0, "relabelled": 0, "dropped_items": 0}
    kept, _ = check_citations(items, labels, lambda d, p: pages[(d, p)], stats)
    assert kept[0]["citations"] == [{"document": "d.pdf", "page": 2, "quote": "Brokers shall keep audit logs"}]


def test_chunk_record_has_guide_fields():
    rule = "10.8. Trading members shall ensure that open APIs are not permitted for any client. " * 3
    meta = {"issuer": "NSE", "doc_type": "nse_circular", "date": "2025-07-22", "status": "amended_in_part"}
    [c] = chunk_pages([Page("05_x.pdf", 11, rule, "ocr")], "05", meta)
    assert c.to_dict() == {"chunk_id": "05#p11#10.8", "document": "05_x.pdf", "page": 11, "clause": "10.8",
                           "issuer": "NSE", "doc_type": "nse_circular", "date": "2025-07-22",
                           "status": "amended_in_part", "text": c.text, "extraction": "ocr"}


# ---------------------------------------------------------------- superseded citations
RULE = "Algo orders with order type as Market Order are not permitted for retail clients. " * 3


def _sup(doc, page, text, status="current", replaced_by=None):
    return SimpleNamespace(chunk=SimpleNamespace(document=doc, page=page, text=text), status=status,
                           replaced_by=replaced_by)


def _check(items, labels, docs):
    pages = {(d, p): t for d, ps in docs.items() for p, t in ps}
    stats = {"citations": 0, "bad_quotes": 0, "relabelled": 0, "dropped_items": 0}
    kept, superseded_only = check_citations(items, labels, lambda d, p: pages.get((d, p), ""), stats,
                                            lambda d: docs.get(d, []))
    return kept, superseded_only, stats


def test_superseded_citation_moves_to_the_replacing_document():
    labels = {"C1": _sup("10.pdf", 40, RULE, "superseded", "11.pdf")}
    docs = {"10.pdf": [(40, RULE)], "11.pdf": [(1, "Cover page " * 30), (55, "8.1.12. " + RULE)]}
    items = [{"what": "Market orders", "citations": [{"chunk": "C1", "quote": "Market Order are not permitted"}]}]
    kept, _, stats = _check(items, labels, docs)
    assert kept[0]["citations"] == [{"document": "11.pdf", "page": 55, "quote": "Market Order are not permitted"}]
    assert stats["superseded_redirected"] == 1


def test_item_only_in_a_superseded_document_is_reported_not_cited():
    old_rule = "Members shall obtain prior written permission for every CTCL terminal they install. " * 3
    labels = {"C1": _sup("10.pdf", 6, old_rule, "superseded", "11.pdf"), "C2": _sup("11.pdf", 55, RULE)}
    docs = {"10.pdf": [(6, old_rule)], "11.pdf": [(55, RULE)]}
    items = [{"step": "Get CTCL permission", "citations": [{"chunk": "C1", "quote": "obtain prior written permission"}]},
             {"step": "No market orders", "citations": [{"chunk": "C2", "quote": "Market Order are not permitted"}]}]
    kept, superseded_only, stats = _check(items, labels, docs)
    assert [i["step"] for i in kept] == ["No market orders"]
    [(item, sources)] = superseded_only
    assert item["step"] == "Get CTCL permission" and sources == [("10.pdf", "11.pdf")]
    assert stats["superseded_dropped"] == 1


# ---------------------------------------------------------------- quote length
from app.pipeline.verify import trim_quote  # noqa: E402


def test_long_quotes_are_cut_to_the_window_that_supports_the_claim():
    span = ("The trading member shall ensure that the systems are audited every year by an independent auditor "
            "and that orders from clients using API access are tagged with the unique algo ID issued by the exchange")
    out = trim_quote(span, "Tag API orders with the exchange-issued algo ID")
    assert len(out.split()) == 25 and out in span and "algo ID issued by the exchange" in out
    assert trim_quote("short quote stays as it is", "anything") == "short quote stays as it is"


def test_quote_context_shows_the_rule_under_a_heading():
    from app.pipeline.verify import quote_context
    page = ("9. Modifications\n9.1. Change in logic of the algo needs a fresh registration of the strategy.\n9.2. Change in API.\n9.3. Addition of segment/ Version change\nAny such change requires re-registration "
            "of the algo with the Exchange before use.\n10. Other matters")
    ctx = quote_context("9.3. Addition of segment/ Version change", page, chars=60)
    assert "requires re-registration" in ctx and ctx.startswith("...") and "10. Other" not in ctx
    assert quote_context("text that is not on the page at all", page) == ""


def test_heading_quotes_are_extended_with_the_rule_below():
    from app.pipeline.verify import extend_heading, find_quote
    page = ("2.2.5. Changes requiring re-registration\n2.2.5.3.Addition of segment/ Version change\nAny addition of a "
            "segment or a change of API version requires fresh registration of each algo with the Exchange.")
    out = extend_heading("2.2.5.3.Addition of segment/ Version change", page)
    assert "requires fresh registration" in out and find_quote(out, page)              # still verbatim on the page
    rule = "Algo orders with order type as Market Order are not permitted for retail clients."
    assert extend_heading(rule, rule + " More text follows here.") == rule              # a sentence is left alone
    assert extend_heading("Brokers shall keep audit logs", page + " Brokers shall keep audit logs of orders.") \
        == "Brokers shall keep audit logs"                                               # a rule fragment too
    assert "re-registration" in extend_heading("Changes Requiring Re-registration",
                                               "Changes Requiring Re-registration\nAny change needs re-registration.")


def test_pdf_text_layer_keeps_clause_numbers_on_their_rule(tmp_path):
    import pymupdf

    from app.ingest.extract import extract_pdf
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "1.")                                  # number set apart from its text, as in
    page.insert_text((72, 100), "Clients can use API connectivity")   # most of the circulars
    doc.save(tmp_path / "c.pdf")
    assert extract_pdf(tmp_path / "c.pdf")[0].text == "1. Clients can use API connectivity"


@pytest.mark.skipif(not HAS_INDEX, reason="index not built")
def test_built_index_keeps_known_hard_passages():
    """Pages where extraction once went wrong: text missing from the text layer (doc 03, restored by OCR),
    struck-out text in a redline (doc 16) and a footnote quoting the replaced rule (doc 14)."""
    import json
    import re
    pages = {(r["document"][:2], r["page"]): r["text"] for r in map(json.loads, open(INDEX_DIR / "pages.jsonl"))}
    assert re.search(r"on brokers.?\s*cloud", pages[("03", 6)])
    assert re.search(r"developed\s+through third parties", pages[("03", 4)])
    assert "Automatic expiry of passwords" not in pages[("16", 10)]
    assert "Prior to the substitution" not in pages[("14", 1)]
    lone = re.compile(r"^\(?([0-9]{1,2}(\.[0-9]+)*|[a-zA-Z]|[ivxlc]{1,6})[.)]$")
    assert sum(bool(lone.match(ln.strip())) for t in pages.values() for ln in t.split("\n")) < 20


def test_matched_quotes_come_back_exactly_as_the_source_has_them():
    """The match is made on normalised text (case, curly quotes, dashes, line-break hyphens), but the quote
    returned to the user must be the source's own text: a reviewer checks quotes against the PDF."""
    from app.pipeline.verify import find_quote
    page = ("informs all market participants that:\n1. The Static IP is intended only for ‘Tech-savvy Retail\n"
            "Investors’ who develop (As per SEBI circular SEBI/HO/MIRSD/MIRSD-\nPoD/P/CIR/2025/13) – see")
    model_quote = ("the static ip is intended only for 'tech-savvy retail investors' who develop "
                   "(as per sebi circular sebi/ho/mirsd/mirsd-pod/p/cir/2025/13) - see")
    got = find_quote(model_quote, page)
    assert got == ("The Static IP is intended only for ‘Tech-savvy Retail Investors’ who develop "
                   "(As per SEBI circular SEBI/HO/MIRSD/MIRSD- PoD/P/CIR/2025/13) – see")
    assert find_quote("Static IP is intended only for 'Tech-savy Retail Investors'", page).startswith("Static IP")

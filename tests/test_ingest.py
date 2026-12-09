"""Ingestion: OCR gap detection and OCR text handling (no tesseract needed)."""
from app.ingest import ocr
from app.ingest.chunk import chunk_pages
from app.ingest.extract import Page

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

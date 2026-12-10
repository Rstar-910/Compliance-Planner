from datetime import date
from pathlib import Path

import pytest

from app.ingest.index import load_supersession
from tests.paths import DOCS_DIR, HAS_INDEX, INDEX_DIR

ROOT = Path(__file__).resolve().parent.parent
LATEST = date(2026, 12, 9)      # after every document: statuses as written in the file
DOCS = {p.name for p in (ROOT / "documents").iterdir() if p.suffix in (".pdf", ".docx")}


@pytest.fixture(scope="module")
def sup():
    return load_supersession(ROOT / "data/supersession.yaml", as_of=LATEST)


def test_every_document_is_mapped_with_a_valid_status(sup):
    assert set(sup["documents"]) == DOCS
    assert {m["status"] for m in sup["documents"].values()} <= {"current", "amended_in_part", "superseded",
                                                                  "uncertain"}
    assert all(m["doc_type"] in sup["authority_order"] for m in sup["documents"].values())


def test_known_replacements_and_amendments(sup):
    d = sup["documents"]
    assert d["10_NSE_2025-04-29_Trading-Software-Circular.pdf"]["replaced_by"] == \
        "11_NSE_2026-04-30_Trading-Software-Circular.pdf"
    assert d["13_SEBI_RA-Regulations_as-of-2025-11-25.pdf"]["replaced_by"] == \
        "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf"
    assert "12_NSE_2026-11-20_Static-IP-Undertaking.pdf" in \
        d["03_NSE_2025-05-05_Implementation-Standards.pdf"]["amended_by"]
    assert "08_NSE_2025-09-19_Corrigendum.pdf" in \
        d["05_NSE_2025-07-22_Annexure-I_Operational-Modalities.pdf"]["amended_by"]
    assert d["16_SEBI_2026-06_Trading-Software-and-2FA.pdf"]["status"] == "uncertain"


def test_amendment_links_point_at_real_documents(sup):
    for a in sup["amendments"]:
        assert a["target"] in DOCS
        assert a["by"] in DOCS or a["by"] == "any_circular"


def test_authority_order_matches_the_guide(sup):
    assert sup["authority_order"] == ["sebi_regulation", "sebi_circular", "nse_circular", "nse_faq"]


# ---------------------------------------------------------------- AS_OF_DATE
D10, D11 = "10_NSE_2025-04-29_Trading-Software-Circular.pdf", "11_NSE_2026-04-30_Trading-Software-Circular.pdf"
D12, D03 = "12_NSE_2026-11-20_Static-IP-Undertaking.pdf", "03_NSE_2025-05-05_Implementation-Standards.pdf"
D13, D14 = "13_SEBI_RA-Regulations_as-of-2025-11-25.pdf", "14_SEBI_RA-Regulations_as-of-2026-10-10.pdf"
D01, D02 = "01_SEBI_2025-02-04_Retail-Algo-Framework.pdf", "02_SEBI_2025-09-30_Glide-Path.pdf"


def statuses(on: date) -> dict:
    return {f: m["status"] for f, m in load_supersession(ROOT / "data/supersession.yaml", as_of=on)["documents"].items()}


def test_latest_date_matches_the_file(sup):
    s = {f: m["status"] for f, m in sup["documents"].items()}
    assert s[D10] == s[D13] == "superseded" and s[D11] == s[D12] == s[D14] == "current"
    assert s[D03] == "amended_in_part"


def test_before_doc_11_doc_10_is_current_and_later_documents_do_not_apply():
    s = statuses(date(2026, 4, 1))
    assert s[D10] == "current" and s[D11] == "not_in_force" and s[D12] == "not_in_force"
    d = load_supersession(ROOT / "data/supersession.yaml", as_of=date(2026, 4, 1))["documents"]
    assert d[D10]["replaced_by"] is None                       # nothing to pull in yet
    assert D12 not in d[D03]["amended_by"] and d[D03]["status"] == "amended_in_part"   # FAQ (09) applies


def test_effective_date_not_issue_date_decides():
    # doc 14 was issued 2026-10-10 but its amendment applies from 2026-11-09
    s = statuses(date(2026, 10, 20))
    assert s[D14] == "not_in_force" and s[D13] == "current"
    s = statuses(date(2026, 11, 9))
    assert s[D14] == "current" and s[D13] == "superseded"


def test_amendment_counts_only_once_the_amending_document_applies():
    s = statuses(date(2025, 6, 1))
    assert s[D02] == "not_in_force" and s[D01] == "current"     # glide path not issued yet
    assert statuses(date(2025, 10, 1))[D01] == "amended_in_part"


@pytest.mark.skipif(not HAS_INDEX, reason="index not built")
def test_retrieval_never_returns_documents_not_yet_in_force():
    from app.ingest.index import Index
    from app.retrieve import Retriever
    index = Index(INDEX_DIR, DOCS_DIR, as_of=date(2026, 4, 1))
    got = Retriever(index, max_chunks=24).search(["static IP undertaking from tech-savvy client",
                                                  "NNF algo order tagging consolidated circular"])
    docs = {r.chunk.document for r in got}
    assert docs and not docs & {D11, D12, D14}
    assert {r.status for r in got if r.chunk.document == D10} <= {"current"}

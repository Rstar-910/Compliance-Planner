from pathlib import Path

import pytest

from app.ingest.index import load_supersession

ROOT = Path(__file__).resolve().parent.parent
DOCS = {p.name for p in (ROOT / "documents").iterdir() if p.suffix in (".pdf", ".docx")}


@pytest.fixture(scope="module")
def sup():
    return load_supersession(ROOT / "data/supersession.yaml")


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

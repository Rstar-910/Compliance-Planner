"""Build and load the hybrid (BM25 + dense) index.

Built once (`ingest`, run at Docker build time) and stored in data/index/:
  chunks.jsonl  - chunk records (chunk_id, document, page, clause, issuer, doc_type, date, status,
                  text, extraction)
  pages.jsonl   - full page text (+ how it was extracted), used to verify quotes against the page
  emb.npy       - L2-normalised dense vectors (fastembed, local ONNX - no API key needed)
  meta.json     - embedding model, OCR mode, pages that use OCR text, source file hashes
                  (to detect stale indexes). OCR output itself is cached in data/ocr_cache/.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from datetime import date
from pathlib import Path

import numpy as np
import yaml
from rank_bm25 import BM25Okapi

from app.ingest import ocr
from app.ingest.chunk import Chunk, chunk_pages
from app.ingest.extract import apply_ocr, extract

log = logging.getLogger("index")

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
INDEX_FORMAT = 2        # bump when chunk/page records change shape (2: guide field names)
_STOP = set("""a an the of to in for on and or is are be by with as at from that this which shall
such any all it its their them they will may can not no under per than other into""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)*", text.lower()) if t not in _STOP]


def _embedder():
    from fastembed import TextEmbedding
    return TextEmbedding(model_name=EMBED_MODEL)


def _file_hash(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def in_force_from(meta: dict) -> date:
    """The day a document starts to apply: its `effective` date if given, else its issue date."""
    v = meta.get("effective") or meta.get("date")
    return date.fromisoformat(str(v)) if v else date.min


def load_supersession(path: Path | None = None, as_of: date | None = None) -> dict:
    """data/supersession.yaml -> {"documents": {file: meta}, "amendments", "authority_order", "as_of"}.

    "Currently in force" depends on the date, so each document's status is worked out for `as_of`
    (AS_OF_DATE, default today). The file records the status as of the newest document; for an
    earlier date:
      - a document that does not apply yet (date or `effective` after as_of) -> "not_in_force";
      - "superseded" only once the replacing document applies, else "current";
      - an amendment counts only once the amending document applies; "amended_in_part" with no
        amendment in force yet -> "current".
    Each document's meta gains "file", "status" (for as_of), "base_status" (as written in the
    file), "in_force_from" and "amended_by" (amending documents in force on as_of)."""
    from app.config import as_of_date, supersession_path
    path = path or supersession_path()
    as_of = as_of or as_of_date()
    data = yaml.safe_load(path.read_text()) if path.exists() else {}
    raw = {f: dict(m or {}) for f, m in (data.get("documents") or {}).items()}

    def applies(f: str) -> bool:
        return f == "any_circular" or (f in raw and in_force_from(raw[f]) <= as_of)

    docs = {}
    for f, m in raw.items():
        base = m.get("status", "current")
        amended_by = []
        for a in data.get("amendments") or []:
            if a.get("target") == f and applies(a.get("by")) and a.get("by") not in amended_by:
                amended_by.append(a.get("by"))
        if not applies(f):
            status = "not_in_force"
        elif base == "superseded":
            status = "superseded" if m.get("replaced_by") and applies(m["replaced_by"]) else "current"
        elif base == "amended_in_part":
            status = "amended_in_part" if amended_by else "current"
        else:
            status = base
        docs[f] = {**m, "file": f, "base_status": base, "status": status,
                   "in_force_from": str(in_force_from(m)), "amended_by": amended_by,
                   "replaced_by": m.get("replaced_by") if status == "superseded" else None}
    return {"documents": docs, "amendments": data.get("amendments") or [],
            "authority_order": data.get("authority_order") or [], "as_of": as_of}


def build_index(docs_dir: Path, out_dir: Path) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in docs_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
    extracted = {f: extract(f) for f in files}
    ocr_mode = ocr.mode()
    ocr_pages: dict[str, list[int]] = {}
    if ocr_mode != "off":
        vocab = ocr.vocabulary(p.text for pages in extracted.values() for p in pages)
        cache_dir = Path(os.environ.get("OCR_CACHE_DIR", out_dir.parent / "ocr_cache"))
        for f, pages in extracted.items():
            if f.suffix.lower() == ".pdf":
                used = apply_ocr(f, pages, ocr.ocr_pdf(f, _file_hash(f), cache_dir), vocab)
                if used:
                    ocr_pages[f.name] = used
                    log.info("%s: OCR text used on pages %s", f.name, used)
    registry = load_supersession()["documents"]
    chunks: list[Chunk] = []
    pages_out = []
    for f, pages in extracted.items():
        doc_no = f.name.split("_")[0]
        chunks += chunk_pages(pages, doc_no, registry.get(f.name))
        pages_out += [{"document": p.doc, "page": p.page, "text": p.text, "extraction": p.extraction,
                       **({"text_layer": p.text_layer} if p.text_layer else {})} for p in pages]
        log.info("%s: %d pages", f.name, len(pages))
    texts = [_embed_text(c, registry) for c in chunks]
    emb = np.array(list(_embedder().embed(texts, batch_size=64)), dtype=np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    np.save(out_dir / "emb.npy", emb)
    with open(out_dir / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c.to_dict()) + "\n")
    with open(out_dir / "pages.jsonl", "w") as f:
        for p in pages_out:
            f.write(json.dumps(p) + "\n")
    meta = {"format": INDEX_FORMAT, "embed_model": EMBED_MODEL, "n_chunks": len(chunks), "ocr_mode": ocr_mode,
            "ocr_pages": ocr_pages, "files": {f.name: _file_hash(f) for f in files}}
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def _embed_text(c: Chunk, registry: dict) -> str:
    title = registry.get(c.document, {}).get("title", c.document)
    return f"{title}\n{c.text}"


class Index:
    """In-memory hybrid index. Loaded once per process."""

    def __init__(self, index_dir: Path, docs_dir: Path, load_embedder: bool = True,
                 supersession_path: Path | None = None, as_of: date | None = None):
        self.chunks = [Chunk(**json.loads(line)) for line in open(index_dir / "chunks.jsonl")]
        self.by_id = {c.chunk_id: c for c in self.chunks}
        # A quote is checked against the page text and, on OCR pages, the original text layer too.
        self.pages = {(r["document"], r["page"]): "\n\n".join(filter(None, [r["text"], r.get("text_layer")]))
                      for r in map(json.loads, open(index_dir / "pages.jsonl"))}
        self.emb = np.load(index_dir / "emb.npy")
        self.supersession = load_supersession(supersession_path, as_of)
        self.as_of: date = self.supersession["as_of"]
        self.registry = self.supersession["documents"]
        self.authority_order = self.supersession["authority_order"]
        self.bm25 = BM25Okapi([tokenize(_embed_text(c, self.registry)) for c in self.chunks])
        self._embedder = _embedder() if load_embedder else None

    def embed_queries(self, queries: list[str]) -> np.ndarray:
        assert self._embedder is not None
        # bge models work best with this query instruction prefix
        q = np.array(list(self._embedder.embed(
            [f"Represent this sentence for searching relevant passages: {x}" for x in queries])), dtype=np.float32)
        return q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)

    def bm25_scores(self, query: str) -> np.ndarray:
        return self.bm25.get_scores(tokenize(query))

    def dense_scores(self, qvec: np.ndarray) -> np.ndarray:
        return self.emb @ qvec

    def doc_pages(self, doc: str) -> list[tuple[int, str]]:
        """(page, text) of every page of one document, in page order."""
        if not hasattr(self, "_by_doc"):
            self._by_doc: dict[str, list[tuple[int, str]]] = {}
            for (d, p), text in sorted(self.pages.items()):
                self._by_doc.setdefault(d, []).append((p, text))
        return self._by_doc.get(doc, [])

    def doc_meta(self, doc: str) -> dict:
        return self.registry.get(doc, {"file": doc, "status": "current", "amended_by": []})


def is_stale(index_dir: Path, docs_dir: Path) -> bool:
    meta_path = index_dir / "meta.json"
    if not meta_path.exists():
        return True
    meta = json.loads(meta_path.read_text())
    files = sorted(p for p in docs_dir.iterdir() if p.suffix.lower() in (".pdf", ".docx"))
    return (meta.get("files") != {f.name: _file_hash(f) for f in files}
            or meta.get("embed_model") != EMBED_MODEL or meta.get("ocr_mode") != ocr.mode()
            or meta.get("format") != INDEX_FORMAT)

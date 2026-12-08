"""Hybrid retrieval: BM25 + dense, fused with reciprocal rank fusion (RRF), then
status-aware re-ranking so the rule currently in force wins.

For every query from the analyze step:
  rank chunks by BM25 and by cosine similarity; RRF score = sum 1/(k + rank).
Scores are summed across queries (a chunk relevant to several sub-questions rises).
Then:
  - superseded documents are down-weighted (still retrievable, to explain what changed);
  - for each superseded chunk kept, the closest chunk of the replacing document is pulled in,
    so the drafting model sees both versions side by side with their dates and status;
  - at most `per_page` chunks per page, `max_chunks` total, to keep the prompt small.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.ingest.chunk import Chunk
from app.ingest.index import Index

RRF_K = 60


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    status: str
    date: str
    issuer: str
    replaced_by: str | None = None


class Retriever:
    def __init__(self, index: Index, top_per_query: int = 30, max_chunks: int = 14,
                 per_page: int = 2, superseded_weight: float = 0.5):
        self.index = index
        self.top_per_query = top_per_query
        self.max_chunks = max_chunks
        self.per_page = per_page
        self.superseded_weight = superseded_weight

    def _rrf(self, queries: list[str]) -> np.ndarray:
        n = len(self.index.chunks)
        fused = np.zeros(n, dtype=np.float64)
        qvecs = self.index.embed_queries(queries)
        for q, qv in zip(queries, qvecs):
            for scores in (self.index.bm25_scores(q), self.index.dense_scores(qv)):
                top = np.argsort(-scores)[: self.top_per_query]
                for rank, i in enumerate(top):
                    fused[i] += 1.0 / (RRF_K + rank + 1)
        return fused

    def _weight(self, doc: str) -> float:
        status = self.index.doc_meta(doc).get("status", "in_force")
        return self.superseded_weight if status == "superseded" else 1.0

    def search(self, queries: list[str], max_chunks: int | None = None) -> list[Retrieved]:
        queries = [q for q in queries if q and q.strip()][:8] or ["algorithmic trading"]
        max_chunks = max_chunks or self.max_chunks
        fused = self._rrf(queries)
        for i, c in enumerate(self.index.chunks):
            fused[i] *= self._weight(c.doc)
        order = np.argsort(-fused)

        picked: list[int] = []
        per_page: dict[tuple[str, int], int] = {}
        for i in order:
            if fused[i] <= 0 or len(picked) >= max_chunks:
                break
            c = self.index.chunks[i]
            key = (c.doc, c.page)
            if per_page.get(key, 0) >= self.per_page:
                continue
            per_page[key] = per_page.get(key, 0) + 1
            picked.append(int(i))

        # Pull in the in-force counterpart of any superseded chunk.
        extra: list[int] = []
        for i in picked:
            c = self.index.chunks[i]
            replaced_by = self.index.doc_meta(c.doc).get("superseded_by")
            if not replaced_by:
                continue
            cand = [j for j, x in enumerate(self.index.chunks) if x.doc == replaced_by]
            if not cand:
                continue
            sims = self.index.emb[cand] @ self.index.emb[i]
            j = cand[int(np.argmax(sims))]
            if j not in picked and j not in extra:
                extra.append(j)

        out = []
        for i in picked + extra:
            c = self.index.chunks[i]
            meta = self.index.doc_meta(c.doc)
            out.append(Retrieved(c, float(fused[i]), meta.get("status", "in_force"), str(meta.get("date", "")),
                                 meta.get("issuer", ""), meta.get("superseded_by")))
        return out

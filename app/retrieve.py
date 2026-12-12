"""Hybrid retrieval: BM25 + dense, fused with reciprocal rank fusion (RRF), then
status-aware re-ranking so the rule currently in force wins.

For every query from the understand step:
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
MAX_SEARCH_QUERIES = 8     # queries searched per request: the scenario first, then the understand step's


@dataclass
class Retrieved:
    chunk: Chunk
    score: float
    status: str
    date: str
    issuer: str
    replaced_by: str | None = None
    doc_type: str = ""
    amended_by: tuple = ()


class Retriever:
    def __init__(self, index: Index, top_per_query: int = 30, max_chunks: int = 14,
                 per_page: int = 2, superseded_weight: float = 0.5, neighbors: int = 0,
                 uncertain_weight: float = 0.8,
                 per_query_k: int = 2):
        self.index = index
        self.top_per_query = top_per_query
        self.max_chunks = max_chunks
        self.per_page = per_page
        self.superseded_weight = superseded_weight
        self.uncertain_weight = uncertain_weight
        self.neighbors = neighbors  # extra adjacent chunks to add around the best hits
        self.per_query_k = per_query_k

    def _rrf(self, queries: list[str]) -> tuple[np.ndarray, list[np.ndarray]]:
        """Fused score over all queries, plus each query's own fused ranking."""
        n = len(self.index.chunks)
        fused = np.zeros(n, dtype=np.float64)
        per_query = []
        qvecs = self.index.embed_queries(queries)
        for q, qv in zip(queries, qvecs, strict=True):
            mine = np.zeros(n, dtype=np.float64)
            for scores in (self.index.bm25_scores(q), self.index.dense_scores(qv)):
                top = np.argsort(-scores)[: self.top_per_query]
                for rank, i in enumerate(top):
                    mine[i] += 1.0 / (RRF_K + rank + 1)
            fused += mine
            per_query.append(mine)
        return fused, per_query

    def _weight(self, doc: str) -> float:
        status = self.index.doc_meta(doc).get("status", "current")
        return {"superseded": self.superseded_weight, "uncertain": self.uncertain_weight,
                "not_in_force": 0.0}.get(status, 1.0)    # not issued / not effective on AS_OF_DATE

    def search(self, queries: list[str], max_chunks: int | None = None) -> list[Retrieved]:
        queries = [q for q in queries if q and q.strip()][:MAX_SEARCH_QUERIES] or ["algorithmic trading"]
        max_chunks = max_chunks or self.max_chunks
        fused, per_query = self._rrf(queries)
        weights = np.array([self._weight(c.document) for c in self.index.chunks])
        fused *= weights

        picked: list[int] = []
        per_page: dict[tuple[str, int], int] = {}

        def take(i) -> bool:
            c = self.index.chunks[i]
            key = (c.document, c.page)
            if i in picked or weights[i] == 0 or per_page.get(key, 0) >= self.per_page:
                return False
            per_page[key] = per_page.get(key, 0) + 1
            picked.append(int(i))
            return True

        # 1. every query keeps its own best hits (a sub-question matched by one query only is not
        #    crowded out by chunks that match many queries a little), 2. fill by fused score.
        for mine in per_query:
            got = 0
            for i in np.argsort(-(mine * weights)):
                if got >= self.per_query_k or len(picked) >= max_chunks or mine[i] <= 0:
                    break
                got += take(i)
        for i in np.argsort(-fused):
            if fused[i] <= 0 or len(picked) >= max_chunks:
                break
            take(i)

        # 3. same-page neighbours of the best hits, 4. the in-force version of any superseded hit
        extra = self._neighbours(picked)
        extra += [j for j in self._in_force_versions(picked) if j not in extra]
        return [self._retrieved(i, float(fused[i])) for i in picked + extra]

    def _neighbours(self, picked: list[int]) -> list[int]:
        """Rules often continue in the next clause (e.g. "2. threshold is 10 OPS" / "3. below it..."): the chunk
        next to each of the best hits on the same page, for up to `neighbors` hits."""
        extra: list[int] = []
        for i in picked[: self.neighbors]:
            if len(extra) >= self.neighbors:
                break
            for j in (i + 1, i - 1):
                if 0 <= j < len(self.index.chunks) and j not in picked and j not in extra:
                    a, b = self.index.chunks[i], self.index.chunks[j]
                    if a.document == b.document and a.page == b.page:
                        extra.append(j)
                        break
        return extra

    def _in_force_versions(self, picked: list[int]) -> list[int]:
        """For each hit in a superseded document, the most similar chunk of the document that replaced it."""
        out: list[int] = []
        for i in picked:
            replaced_by = self.index.doc_meta(self.index.chunks[i].document).get("replaced_by")
            if not replaced_by:
                continue
            cand = [j for j, x in enumerate(self.index.chunks) if x.document == replaced_by]
            if not cand:
                continue
            j = cand[int(np.argmax(self.index.emb[cand] @ self.index.emb[i]))]
            if j not in picked and j not in out:
                out.append(j)
        return out

    def _retrieved(self, i: int, score: float) -> Retrieved:
        c = self.index.chunks[i]
        meta = self.index.doc_meta(c.document)
        return Retrieved(c, score, meta.get("status", "current"), str(meta.get("date", "")), meta.get("issuer", ""),
                         meta.get("replaced_by"), meta.get("doc_type", ""), tuple(meta.get("amended_by") or ()))

    def from_ids(self, chunk_ids: list[str]) -> list[Retrieved]:
        """The excerpts of an earlier run, in its order (to replay later steps on frozen inputs). Statuses are
        those of the current AS_OF_DATE. Raises KeyError for an id the index does not have (index rebuilt)."""
        pos = {c.chunk_id: n for n, c in enumerate(self.index.chunks)}
        return [self._retrieved(pos[cid], 0.0) for cid in chunk_ids]

"""OpenSearch store: BM25 + k-NN vector search fused with reciprocal rank fusion (RRF)."""

from __future__ import annotations

from typing import Protocol, Sequence

from .models import Chunk, Hit
from .rrf import reciprocal_rank_fusion


class IndexingError(RuntimeError):
    pass


class Store(Protocol):
    def ensure_index(self) -> None: ...
    def add(self, items: Sequence[tuple[Chunk, list[float]]]) -> int: ...
    def search(self, query: str, vector: list[float], k: int, doc_id: str | None = None) -> list[Hit]: ...


def index_body(dims: int) -> dict:
    return {
        "settings": {"index": {"knn": True}},
        "mappings": {
            "properties": {
                "text": {"type": "text"},
                "doc_id": {"type": "keyword"},
                "page": {"type": "integer"},
                "kind": {"type": "keyword"},
                "source": {"type": "keyword"},
                "embedding": {
                    "type": "knn_vector",
                    "dimension": dims,
                    "method": {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"},
                },
            }
        },
    }


def _to_hit(raw: dict) -> Hit:
    src = raw["_source"]
    return Hit(
        id=raw["_id"], text=src["text"], doc_id=src["doc_id"], page=int(src["page"]),
        kind=src["kind"], score=float(raw.get("_score") or 0.0), source=src.get("source", ""),
    )


class OpenSearchStore:
    def __init__(self, client, index: str, dims: int = 1024, candidate_factor: int = 3):
        self.client = client
        self.index = index
        self.dims = dims
        self.candidate_factor = candidate_factor

    def ensure_index(self) -> None:
        if not self.client.indices.exists(index=self.index):
            self.client.indices.create(index=self.index, body=index_body(self.dims))

    def add(self, items: Sequence[tuple[Chunk, list[float]]]) -> int:
        if not items:
            return 0
        operations: list[dict] = []
        for chunk, vector in items:
            if len(vector) != self.dims:
                raise IndexingError(f"Chunk {chunk.id} has a {len(vector)}-dimension vector, index expects {self.dims}")
            operations.append({"index": {"_index": self.index, "_id": chunk.id}})
            operations.append({**chunk.fields(), "embedding": vector})
        response = self.client.bulk(body=operations, refresh=True)
        if response.get("errors"):
            failures = [i["index"]["error"] for i in response["items"] if i["index"].get("error")]
            raise IndexingError(f"{len(failures)} documents failed to index; first error: {failures[0]}")
        return len(items)

    def _bm25(self, query: str, size: int, doc_id: str | None) -> list[Hit]:
        must: dict = {"match": {"text": {"query": query}}}
        body: dict = {"size": size, "_source": {"excludes": ["embedding"]}}
        body["query"] = {"bool": {"must": [must], "filter": [{"term": {"doc_id": doc_id}}] if doc_id else []}}
        return [_to_hit(h) for h in self.client.search(index=self.index, body=body)["hits"]["hits"]]

    def _vector(self, vector: list[float], size: int, doc_id: str | None) -> list[Hit]:
        knn: dict = {"vector": vector, "k": size}
        if doc_id:
            knn["filter"] = {"term": {"doc_id": doc_id}}
        body = {"size": size, "_source": {"excludes": ["embedding"]}, "query": {"knn": {"embedding": knn}}}
        return [_to_hit(h) for h in self.client.search(index=self.index, body=body)["hits"]["hits"]]

    def search(self, query: str, vector: list[float], k: int, doc_id: str | None = None) -> list[Hit]:
        size = k * self.candidate_factor
        return reciprocal_rank_fusion(
            [self._bm25(query, size, doc_id), self._vector(vector, size, doc_id)], limit=k
        )

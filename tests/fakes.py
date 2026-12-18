"""Offline stand-ins for Bedrock, OpenSearch and the vector store."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Callable, Sequence

from ragaws.models import Chunk, Hit
from ragaws.rrf import reciprocal_rank_fusion

DIMS = 64


def _tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def fake_vector(text: str) -> list[float]:
    vec = [0.0] * DIMS
    for tok in _tokens(text):
        vec[int(hashlib.md5(tok.encode()).hexdigest(), 16) % DIMS] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeBedrock:
    """embed() is a hashed bag of words. complete() and describe_image() are scripted by the test."""

    def __init__(self, llm: Callable[[str, str], str] | None = None, image_text: str = "a bar chart"):
        self.llm = llm or (lambda system, user: "")
        self.image_text = image_text
        self.calls: list[tuple[str, str]] = []
        self.embed_calls: list[str] = []
        self.image_calls = 0
        self.fail_images = False

    def embed(self, text: str) -> list[float]:
        self.embed_calls.append(text)
        return fake_vector(text)

    def complete(self, system: str, user: str, max_tokens: int = 700, temperature: float = 0.0) -> str:
        self.calls.append((system, user))
        return self.llm(system, user)

    def describe_image(self, data: bytes, fmt: str) -> str:
        self.image_calls += 1
        if self.fail_images:
            raise RuntimeError("vision model unavailable")
        return self.image_text


class MemoryStore:
    """Same interface as OpenSearchStore: lexical overlap ranking plus cosine ranking, fused with RRF."""

    def __init__(self):
        self.items: dict[str, tuple[Chunk, list[float]]] = {}
        self.index_created = False

    def ensure_index(self) -> None:
        self.index_created = True

    def add(self, items: Sequence[tuple[Chunk, list[float]]]) -> int:
        for chunk, vec in items:
            self.items[chunk.id] = (chunk, vec)
        return len(items)

    def search(self, query: str, vector: list[float], k: int, doc_id: str | None = None) -> list[Hit]:
        pool = [(c, v) for c, v in self.items.values() if doc_id in (None, c.doc_id)]
        q = set(_tokens(query))
        lexical = sorted(pool, key=lambda cv: (-len(q & set(_tokens(cv[0].text))), cv[0].id))
        semantic = sorted(pool, key=lambda cv: (-sum(a * b for a, b in zip(vector, cv[1])), cv[0].id))

        def hit(c: Chunk) -> Hit:
            return Hit(c.id, c.text, c.doc_id, c.page, c.kind, 0.0, c.source)

        lexical = [hit(c) for c, _ in lexical if q & set(_tokens(c.text))]
        return reciprocal_rank_fusion([lexical, [hit(c) for c, _ in semantic]], limit=k)


class FakeOpenSearchClient:
    """Records requests and returns canned responses."""

    def __init__(self, search_responses: list[dict] | None = None, bulk_response: dict | None = None):
        self.created: list[dict] = []
        self.exists_value = False
        self.bulk_calls: list[dict] = []
        self.searches: list[dict] = []
        self._search_responses = list(search_responses or [])
        self._bulk_response = bulk_response or {"errors": False, "items": []}
        self.indices = self._Indices(self)

    class _Indices:
        def __init__(self, outer):
            self.outer = outer

        def exists(self, index):
            return self.outer.exists_value

        def create(self, index, body):
            self.outer.created.append({"index": index, "body": body})

    def bulk(self, body, refresh=False):
        self.bulk_calls.append({"body": body, "refresh": refresh})
        return self._bulk_response

    def search(self, index, body):
        self.searches.append({"index": index, "body": body})
        return self._search_responses.pop(0) if self._search_responses else {"hits": {"hits": []}}


def os_hit(id: str, text: str, page: int = 1, kind: str = "text", doc_id: str = "d", score: float = 1.0) -> dict:
    return {"_id": id, "_score": score, "_source": {"text": text, "doc_id": doc_id, "page": page, "kind": kind, "source": ""}}

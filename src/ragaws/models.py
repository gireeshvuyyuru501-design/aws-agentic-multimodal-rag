from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    text: str
    doc_id: str
    page: int
    kind: str  # "text" or "image"
    source: str = ""

    def fields(self) -> dict:
        return {"text": self.text, "doc_id": self.doc_id, "page": self.page, "kind": self.kind, "source": self.source}


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    doc_id: str
    page: int
    kind: str
    score: float = 0.0
    source: str = ""

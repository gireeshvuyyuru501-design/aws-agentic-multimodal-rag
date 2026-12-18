from __future__ import annotations

from dataclasses import replace
from typing import Sequence

from .models import Hit


def reciprocal_rank_fusion(rankings: Sequence[Sequence[Hit]], k: int = 60, limit: int | None = None) -> list[Hit]:
    """Fuse several ranked lists. A document ranked well in any list floats up; no score scaling is needed.

    score(d) = sum over lists of 1 / (k + rank), rank starting at 1. Ties break by best rank, then id (deterministic).
    """
    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    first: dict[str, Hit] = {}
    for ranking in rankings:
        for rank, hit in enumerate(ranking, start=1):
            scores[hit.id] = scores.get(hit.id, 0.0) + 1.0 / (k + rank)
            best_rank[hit.id] = min(best_rank.get(hit.id, rank), rank)
            first.setdefault(hit.id, hit)
    order = sorted(scores, key=lambda i: (-scores[i], best_rank[i], i))
    fused = [replace(first[i], score=round(scores[i], 6)) for i in order]
    return fused[:limit] if limit else fused

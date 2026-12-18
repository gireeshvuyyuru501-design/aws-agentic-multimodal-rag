"""Deterministic retrieval metrics (no LLM needed): did the right page come back, and how high?"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Iterable, Sequence

from .models import Hit


def load_golden(path: str | Path) -> list[dict]:
    items = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    for item in items:
        if not {"id", "question", "expect"} <= item.keys():
            raise ValueError(f"Golden item missing id/question/expect: {item}")
    return items


def matches(hit: Hit, expect: dict) -> bool:
    if "doc_id" in expect and hit.doc_id != expect["doc_id"]:
        return False
    if "pages" in expect and hit.page not in expect["pages"]:
        return False
    if "kind" in expect and hit.kind != expect["kind"]:
        return False
    return True


def evaluate_retrieval(golden: Iterable[dict], search: Callable[[str], Sequence[Hit]]) -> dict:
    rows = []
    for item in golden:
        hits = list(search(item["question"]))
        rank = next((i for i, h in enumerate(hits, start=1) if matches(h, item["expect"])), None)
        rows.append({"id": item["id"], "question": item["question"], "rank": rank, "hit": rank is not None})
    total = len(rows)
    return {
        "questions": total,
        "hit_rate": sum(r["hit"] for r in rows) / total if total else 0.0,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / total if total else 0.0,
        "rows": rows,
    }

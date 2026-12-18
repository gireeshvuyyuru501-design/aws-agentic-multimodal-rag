"""Agentic RAG as a LangGraph flow:

    retrieve -> grade -> (relevant?) -> generate -> check_citations -> END
                  |-- none relevant, rewrites left --> rewrite -> retrieve
                  |-- none relevant, no rewrites left --> no_answer -> END
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from .grader import (
    ANSWER_SYSTEM,
    NOT_FOUND_MESSAGE,
    UNVERIFIED_MESSAGE,
    fence_passages,
    grade_hits,
    rewrite_query,
)


class RagState(TypedDict, total=False):
    question: str
    query: str
    hits: list
    relevant: list
    rewrites: int
    grader_ok: bool
    queries_tried: list
    answer: str
    sources: list
    grounded: bool


_CITATION = re.compile(r"\[(\d+)\]")


def check_citations(answer: str, passage_count: int) -> tuple[str, list[int]]:
    """Drop citation markers that point at passages that do not exist; return (clean answer, valid numbers used)."""
    used: list[int] = []

    def keep(match: re.Match) -> str:
        number = int(match.group(1))
        if 1 <= number <= passage_count:
            if number not in used:
                used.append(number)
            return match.group(0)
        return ""

    return _CITATION.sub(keep, answer).strip(), sorted(used)


def build_graph(bedrock, store, *, top_k: int = 6, max_rewrites: int = 2, doc_id: str | None = None):
    def retrieve(state: RagState) -> dict[str, Any]:
        query = state["query"]
        hits = store.search(query, bedrock.embed(query), top_k, doc_id)
        return {"hits": hits, "queries_tried": [*state.get("queries_tried", []), query]}

    def grade(state: RagState) -> dict[str, Any]:
        relevant, ok = grade_hits(bedrock, state["question"], state["hits"])
        return {"relevant": relevant, "grader_ok": ok}

    def rewrite(state: RagState) -> dict[str, Any]:
        return {"query": rewrite_query(bedrock, state["question"], state["query"]), "rewrites": state.get("rewrites", 0) + 1}

    def generate(state: RagState) -> dict[str, Any]:
        passages = state["relevant"]
        user = f"<question>{state['question']}</question>\n{fence_passages(passages)}"
        return {"answer": bedrock.complete(ANSWER_SYSTEM, user, max_tokens=700)}

    def cite(state: RagState) -> dict[str, Any]:
        raw = state["answer"].strip()
        if raw.upper().startswith("NOT_FOUND"):
            return {"answer": NOT_FOUND_MESSAGE, "sources": [], "grounded": False}
        clean, used = check_citations(raw, len(state["relevant"]))
        if not used:
            return {"answer": UNVERIFIED_MESSAGE, "sources": [], "grounded": False}
        sources = [
            {"n": n, "doc_id": state["relevant"][n - 1].doc_id, "page": state["relevant"][n - 1].page,
             "kind": state["relevant"][n - 1].kind}
            for n in used
        ]
        return {"answer": clean, "sources": sources, "grounded": True}

    def no_answer(state: RagState) -> dict[str, Any]:
        return {"answer": NOT_FOUND_MESSAGE, "sources": [], "grounded": False}

    def after_grade(state: RagState) -> str:
        if state["relevant"]:
            return "generate"
        return "rewrite" if state.get("rewrites", 0) < max_rewrites else "no_answer"

    graph = StateGraph(RagState)
    for name, fn in (("retrieve", retrieve), ("grade", grade), ("rewrite", rewrite), ("generate", generate),
                     ("cite", cite), ("no_answer", no_answer)):
        graph.add_node(name, fn)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "grade")
    graph.add_conditional_edges("grade", after_grade, {"generate": "generate", "rewrite": "rewrite", "no_answer": "no_answer"})
    graph.add_edge("rewrite", "retrieve")
    graph.add_edge("generate", "cite")
    graph.add_edge("cite", END)
    graph.add_edge("no_answer", END)
    return graph.compile()


def ask(graph, question: str) -> RagState:
    return graph.invoke({"question": question, "query": question, "rewrites": 0, "queries_tried": []})

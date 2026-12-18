"""RAGAS evaluation (ragas 0.4.x): faithfulness, context precision, context recall over the golden set.

    python -m ragaws.ragas_eval --golden eval/golden.jsonl --out eval/results.json

The judge model runs on Bedrock through the Anthropic SDK's Bedrock client (ragas 0.4 needs a client that
exposes `messages.create`, which a plain boto3 client does not). It uses LLM_MODEL_ID, so enable model access first.

Status: the metric objects are constructed and their signatures are checked in tests, but a real scoring run
needs AWS credentials and has not been executed by the author of this file. Treat the first run as a shakedown.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean

os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")  # no usage telemetry from an evaluation run

from .graph import ask, build_graph  # noqa: E402
from .retrieval_metrics import load_golden  # noqa: E402

METRIC_NAMES = ("faithfulness", "context_precision", "context_recall")


def build_metrics(llm_model_id: str, region: str) -> dict:
    from anthropic import AsyncAnthropicBedrock
    from ragas.llms.base import llm_factory
    from ragas.metrics.collections import ContextPrecision, ContextRecall, Faithfulness

    llm = llm_factory(llm_model_id, provider="anthropic", client=AsyncAnthropicBedrock(aws_region=region))
    return {
        "faithfulness": Faithfulness(llm=llm),
        "context_precision": ContextPrecision(llm=llm),
        "context_recall": ContextRecall(llm=llm),
    }


def collect_rows(golden: list[dict], graph) -> list[dict]:
    """Run every golden question through the RAG graph and keep what RAGAS needs."""
    rows = []
    for item in golden:
        state = ask(graph, item["question"])
        rows.append({
            "id": item["id"],
            "question": item["question"],
            "reference": item.get("reference", ""),
            "answer": state["answer"],
            "contexts": [h.text for h in state.get("relevant", [])],
            "grounded": bool(state.get("grounded")),
            "rewrites": state.get("rewrites", 0),
        })
    return rows


async def score_rows(rows: list[dict], metrics: dict) -> list[dict]:
    scored = []
    for row in rows:
        out = {"id": row["id"], "grounded": row["grounded"], "scores": {}, "errors": {}}
        if not row["contexts"]:
            out["errors"]["all"] = "no relevant passages were retrieved, nothing to score"
            scored.append(out)
            continue
        calls = {
            "faithfulness": dict(user_input=row["question"], response=row["answer"], retrieved_contexts=row["contexts"]),
            "context_precision": dict(user_input=row["question"], reference=row["reference"], retrieved_contexts=row["contexts"]),
            "context_recall": dict(user_input=row["question"], reference=row["reference"], retrieved_contexts=row["contexts"]),
        }
        for name, kwargs in calls.items():
            try:
                out["scores"][name] = float((await metrics[name].ascore(**kwargs)).value)
            except Exception as exc:  # one failed judgement must not lose the whole run
                out["errors"][name] = f"{type(exc).__name__}: {exc}"[:300]
        scored.append(out)
    return scored


def summarize(scored: list[dict]) -> dict:
    summary = {"questions": len(scored)}
    for name in METRIC_NAMES:
        values = [s["scores"][name] for s in scored if name in s["scores"]]
        summary[name] = round(mean(values), 3) if values else None
        summary[f"{name}_n"] = len(values)
    summary["grounded_rate"] = round(sum(s["grounded"] for s in scored) / len(scored), 3) if scored else None
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragaws.ragas_eval")
    parser.add_argument("--golden", default="eval/golden.jsonl")
    parser.add_argument("--out", default="eval/results.json")
    parser.add_argument("--doc-id")
    args = parser.parse_args(argv)

    from .config import Settings
    from .runtime import build_runtime

    settings = Settings.from_env()
    runtime = build_runtime(settings)
    graph = build_graph(runtime.bedrock, runtime.store, top_k=settings.top_k,
                        max_rewrites=settings.max_rewrites, doc_id=args.doc_id)
    rows = collect_rows(load_golden(args.golden), graph)
    scored = asyncio.run(score_rows(rows, build_metrics(settings.llm_model_id, settings.region)))
    report = {"summary": summarize(scored), "items": scored}
    Path(args.out).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

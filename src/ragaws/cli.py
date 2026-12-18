"""Command line: init-index, ingest, ask, eval-retrieval.   python -m ragaws.cli --help"""

from __future__ import annotations

import argparse
import json
import sys

from .config import Settings
from .graph import ask, build_graph
from .ingest import ingest_pdf
from .retrieval_metrics import evaluate_retrieval, load_golden
from .runtime import build_runtime


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="ragaws")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("init-index", help="create the OpenSearch index if it does not exist")
    p_ingest = sub.add_parser("ingest", help="extract text and figures from a PDF and index them")
    p_ingest.add_argument("pdf")
    p_ingest.add_argument("--doc-id", required=True)
    p_ingest.add_argument("--max-images", type=int, default=20)
    p_ask = sub.add_parser("ask", help="ask a question through the agentic RAG graph")
    p_ask.add_argument("question")
    p_ask.add_argument("--doc-id")
    p_ask.add_argument("--json", action="store_true", help="print the full result as JSON")
    p_eval = sub.add_parser("eval-retrieval", help="hit rate and MRR on a golden JSONL file (no LLM calls beyond embeddings)")
    p_eval.add_argument("--golden", default="eval/golden.jsonl")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    runtime = build_runtime(settings)

    if args.command == "init-index":
        runtime.store.ensure_index()
        print(f"index '{settings.index_name}' ready")
    elif args.command == "ingest":
        stats = ingest_pdf(args.pdf, args.doc_id, runtime.bedrock, runtime.store, max_images=args.max_images)
        print(json.dumps(stats, indent=2))
    elif args.command == "ask":
        graph = build_graph(runtime.bedrock, runtime.store, top_k=settings.top_k,
                            max_rewrites=settings.max_rewrites, doc_id=args.doc_id)
        state = ask(graph, args.question)
        if args.json:
            print(json.dumps({k: state.get(k) for k in ("answer", "sources", "grounded", "rewrites", "queries_tried")}, indent=2))
        else:
            print(state["answer"])
            for source in state.get("sources", []):
                print(f"  [{source['n']}] {source['doc_id']} page {source['page']} ({source['kind']})")
            print(f"  queries tried: {state.get('queries_tried')}  rewrites: {state.get('rewrites', 0)}")
    elif args.command == "eval-retrieval":
        golden = load_golden(args.golden)
        report = evaluate_retrieval(
            golden, lambda q: runtime.store.search(q, runtime.bedrock.embed(q), settings.top_k)
        )
        for row in report["rows"]:
            print(f"{row['id']:<4} rank={row['rank']}  {row['question']}")
        print(f"hit_rate@{settings.top_k} = {report['hit_rate']:.2f}   MRR = {report['mrr']:.2f}   ({report['questions']} questions)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

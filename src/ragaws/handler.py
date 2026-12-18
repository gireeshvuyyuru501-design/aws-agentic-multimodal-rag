"""AWS Lambda entry point for API Gateway (REST, proxy integration): POST /query {"question": "..."}"""

from __future__ import annotations

import base64
import json
import logging
import time
import uuid
from typing import Callable

from .graph import ask, build_graph

logger = logging.getLogger()
logger.setLevel(logging.INFO)

MAX_QUESTION_CHARS = 1000
MIN_QUESTION_CHARS = 3
MAX_BODY_BYTES = 8 * 1024


def _response(status: int, payload: dict, request_id: str) -> dict:
    return {
        "statusCode": status,
        "headers": {"Content-Type": "application/json", "X-Request-Id": request_id, "Cache-Control": "no-store"},
        "body": json.dumps({**payload, "request_id": request_id}),
    }


def parse_question(event: dict) -> str:
    """Return a validated question or raise ValueError with a safe message."""
    body = event.get("body")
    if body is None:
        raise ValueError("Request body is required")
    if event.get("isBase64Encoded"):
        try:
            body = base64.b64decode(body).decode("utf-8")
        except Exception as exc:
            raise ValueError("Body is not valid base64 UTF-8") from exc
    if len(body.encode("utf-8")) > MAX_BODY_BYTES:
        raise ValueError("Request body is too large")
    try:
        data = json.loads(body)
    except ValueError as exc:
        raise ValueError("Body must be JSON") from exc
    question = data.get("question") if isinstance(data, dict) else None
    if not isinstance(question, str):
        raise ValueError('JSON field "question" (string) is required')
    question = question.strip()
    if not (MIN_QUESTION_CHARS <= len(question) <= MAX_QUESTION_CHARS):
        raise ValueError(f"Question must be {MIN_QUESTION_CHARS}-{MAX_QUESTION_CHARS} characters")
    return question


def make_handler(get_graph: Callable[[], object]) -> Callable[[dict, object], dict]:
    def handler(event: dict, context: object = None) -> dict:
        request_id = getattr(context, "aws_request_id", None) or uuid.uuid4().hex
        started = time.perf_counter()
        try:
            question = parse_question(event)
        except ValueError as exc:
            return _response(400, {"error": str(exc)}, request_id)
        try:
            state = ask(get_graph(), question)
        except Exception:
            logger.exception("request %s failed", request_id)  # details stay in CloudWatch, not in the response
            return _response(502, {"error": "The answer service is unavailable. Try again shortly."}, request_id)
        logger.info(json.dumps({
            "request_id": request_id, "question_chars": len(question), "rewrites": state.get("rewrites", 0),
            "grounded": state.get("grounded", False), "grader_ok": state.get("grader_ok", True),
            "latency_ms": round((time.perf_counter() - started) * 1000),
        }))
        return _response(200, {
            "answer": state["answer"], "sources": state.get("sources", []),
            "grounded": state.get("grounded", False), "rewrites": state.get("rewrites", 0),
        }, request_id)

    return handler


_graph = None


def _default_graph():
    global _graph
    if _graph is None:  # built once per warm container
        from .config import Settings
        from .runtime import build_runtime

        runtime = build_runtime(Settings.from_env())
        s = runtime.settings
        _graph = build_graph(runtime.bedrock, runtime.store, top_k=s.top_k, max_rewrites=s.max_rewrites)
    return _graph


lambda_handler = make_handler(_default_graph)

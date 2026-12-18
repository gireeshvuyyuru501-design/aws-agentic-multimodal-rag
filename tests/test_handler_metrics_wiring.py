import asyncio
import base64
import importlib.util
import json
import os
import re
from pathlib import Path
from types import SimpleNamespace

import pytest

from fakes import FakeBedrock, MemoryStore, fake_vector
from ragaws.graph import build_graph
from ragaws.grader import ANSWER_SYSTEM, GRADER_SYSTEM
from ragaws.handler import MAX_BODY_BYTES, make_handler, parse_question
from ragaws.models import Chunk, Hit
from ragaws.retrieval_metrics import evaluate_retrieval, load_golden, matches

ROOT = Path(__file__).resolve().parents[1]


# ---- Lambda handler --------------------------------------------------------

def good_graph():
    store = MemoryStore()
    text = "Refrigerated trailers must hold 2 to 4 degrees Celsius."
    store.add([(Chunk("d-p1-t0", text, "d", 1, "text"), fake_vector(text))])

    def llm(system, user):
        if system == GRADER_SYSTEM:
            return '{"relevant": []}' if "zzzz" in user else '{"relevant": [1]}'
        return "2 to 4 degrees [1]."

    return build_graph(FakeBedrock(llm), store, top_k=3)


def event(body, **extra):
    return {"body": body if isinstance(body, str) else json.dumps(body), **extra}


CTX = SimpleNamespace(aws_request_id="req-123")


def call(handler, ev):
    out = handler(ev, CTX)
    return out["statusCode"], json.loads(out["body"]), out["headers"]


def test_handler_returns_answer_sources_and_request_id():
    status, body, headers = call(make_handler(good_graph), event({"question": "What temperature range for trailers?"}))
    assert status == 200 and body["grounded"] and body["sources"][0]["page"] == 1
    assert body["request_id"] == "req-123" == headers["X-Request-Id"] and headers["Cache-Control"] == "no-store"


@pytest.mark.parametrize("body,fragment", [
    (None, "required"), ("not json", "JSON"), ("[]", "question"), ('{"question": 5}', "question"),
    ('{"question": "hi"}', "characters"), (json.dumps({"question": "x" * 1001}), "characters"),
    ("x" * (MAX_BODY_BYTES + 1), "too large"),
])
def test_handler_rejects_bad_requests_with_400(body, fragment):
    status, payload, _ = call(make_handler(good_graph), {"body": body})
    assert status == 400 and fragment in payload["error"]


def test_base64_body_is_decoded():
    encoded = base64.b64encode(json.dumps({"question": "trailer temperature?"}).encode()).decode()
    assert parse_question({"body": encoded, "isBase64Encoded": True}) == "trailer temperature?"
    with pytest.raises(ValueError):
        parse_question({"body": "%%%", "isBase64Encoded": True})


def test_internal_errors_become_502_without_leaking_details():
    def broken():
        raise RuntimeError("OpenSearch password is hunter2")

    status, payload, _ = call(make_handler(broken), event({"question": "anything at all"}))
    assert status == 502 and "hunter2" not in json.dumps(payload) and "unavailable" in payload["error"]


# ---- retrieval metrics -----------------------------------------------------

def hit(page, kind="text", doc="d"):
    return Hit(f"{doc}-{page}-{kind}", "t", doc, page, kind)


def test_matches_checks_doc_page_and_kind():
    expect = {"doc_id": "d", "pages": [3], "kind": "image"}
    assert matches(hit(3, "image"), expect)
    assert not matches(hit(3, "text"), expect) and not matches(hit(2, "image"), expect) and not matches(hit(3, "image", "x"), expect)


def test_hit_rate_and_mrr():
    golden = [{"id": "a", "question": "qa", "expect": {"pages": [1]}}, {"id": "b", "question": "qb", "expect": {"pages": [2]}},
              {"id": "c", "question": "qc", "expect": {"pages": [9]}}]
    results = {"qa": [hit(1)], "qb": [hit(5), hit(2)], "qc": [hit(1)]}
    report = evaluate_retrieval(golden, lambda q: results[q])
    assert [r["rank"] for r in report["rows"]] == [1, 2, None]
    assert report["hit_rate"] == pytest.approx(2 / 3) and report["mrr"] == pytest.approx((1 + 0.5) / 3)


def test_golden_file_is_valid_and_matches_the_sample_document():
    golden = load_golden(ROOT / "eval" / "golden.jsonl")
    assert len(golden) == 5 and {g["expect"]["kind"] for g in golden} == {"text", "image"}
    assert all(g["expect"]["doc_id"] == "coldchain-handbook" and g["reference"] for g in golden)


def test_end_to_end_retrieval_on_the_sample_pdf_with_fakes():
    from ragaws.ingest import ingest_pdf

    bedrock = FakeBedrock(image_text="Bar chart: Monthly spoilage rate (%). Mar 3.4%, Jun 1.9%, Jan 2.1%, Feb 1.8%")
    store = MemoryStore()
    ingest_pdf(str(ROOT / "data" / "sample" / "coldchain_handbook.pdf"), "coldchain-handbook", bedrock, store, log=lambda _: None)
    report = evaluate_retrieval(
        load_golden(ROOT / "eval" / "golden.jsonl"), lambda q: store.search(q, bedrock.embed(q), 3)
    )
    assert report["hit_rate"] >= 0.8, report["rows"]  # offline word-overlap retrieval; real embeddings do better


# ---- RAGAS wiring ---------------------------------------------------------

def test_collect_rows_and_scoring_with_fake_metrics():
    from ragaws.ragas_eval import collect_rows, score_rows, summarize

    class FakeMetric:
        def __init__(self, value):
            self.value, self.calls = value, []

        async def ascore(self, **kwargs):
            self.calls.append(kwargs)
            if self.value is None:
                raise RuntimeError("judge failed")
            return SimpleNamespace(value=self.value)

    graph = good_graph()
    golden = [{"id": "q1", "question": "What temperature range for trailers?", "reference": "2 to 4 degrees Celsius"},
              {"id": "q2", "question": "zzzz qqqq", "reference": "unknown"}]
    rows = collect_rows(golden, graph)
    assert rows[0]["grounded"] and rows[0]["contexts"] and not rows[1]["contexts"]

    metrics = {"faithfulness": FakeMetric(1.0), "context_precision": FakeMetric(0.5), "context_recall": FakeMetric(None)}
    scored = asyncio.run(score_rows(rows, metrics))
    assert scored[0]["scores"] == {"faithfulness": 1.0, "context_precision": 0.5}
    assert "context_recall" in scored[0]["errors"] and "judge failed" in scored[0]["errors"]["context_recall"]
    assert "all" in scored[1]["errors"]  # nothing retrieved, nothing scored
    assert metrics["faithfulness"].calls[0]["retrieved_contexts"] == rows[0]["contexts"]
    summary = summarize(scored)
    assert summary["faithfulness"] == 1.0 and summary["context_recall"] is None and summary["grounded_rate"] == 0.5


@pytest.mark.skipif(importlib.util.find_spec("ragas") is None or importlib.util.find_spec("anthropic") is None,
                    reason="ragas and anthropic[bedrock] not installed (see requirements.txt)")
def test_ragas_metrics_can_be_constructed_over_the_bedrock_client(monkeypatch):
    import inspect

    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    from ragaws.ragas_eval import build_metrics

    metrics = build_metrics("some.model-id", "us-east-1")
    assert set(metrics) == {"faithfulness", "context_precision", "context_recall"}
    assert {"user_input", "response", "retrieved_contexts"} <= set(inspect.signature(metrics["faithfulness"].ascore).parameters)
    assert {"user_input", "reference", "retrieved_contexts"} <= set(inspect.signature(metrics["context_precision"].ascore).parameters)
    assert {"user_input", "reference", "retrieved_contexts"} <= set(inspect.signature(metrics["context_recall"].ascore).parameters)


# ---- real clients can be constructed (no network) ---------------------------

def test_runtime_builds_boto3_and_opensearch_clients_without_connecting(monkeypatch):
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "test")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test")
    from ragaws.config import Settings
    from ragaws.runtime import build_runtime

    settings = Settings.from_env({"AWS_REGION": "us-east-1", "OPENSEARCH_ENDPOINT": "search-x.us-east-1.es.amazonaws.com", "LLM_MODEL_ID": "m"})
    rt = build_runtime(settings)
    assert rt.store.dims == 1024 and rt.bedrock.llm_model_id == "m"


def test_bedrock_wrapper_builds_the_expected_requests():
    from ragaws.bedrock import Bedrock

    seen = {}

    class Body:
        def read(self):
            return json.dumps({"embedding": [0.0] * 8}).encode()

    class Runtime:
        def invoke_model(self, **kw):
            seen["invoke"] = kw
            return {"body": Body()}

        def converse(self, **kw):
            seen.setdefault("converse", []).append(kw)
            return {"output": {"message": {"content": [{"text": " hi "}]}}}

    b = Bedrock(Runtime(), "llm", "vision", "embed-model", embed_dims=8)
    assert len(b.embed("x" * 20000)) == 8
    sent = json.loads(seen["invoke"]["body"])
    assert sent["dimensions"] == 8 and sent["normalize"] is True and len(sent["inputText"]) == 8000
    assert seen["invoke"]["modelId"] == "embed-model"
    assert b.complete("sys", "user") == "hi"
    assert seen["converse"][0]["system"] == [{"text": "sys"}] and seen["converse"][0]["modelId"] == "llm"
    assert b.describe_image(b"\x89PNG", "JPG") == "hi"
    content = seen["converse"][1]["messages"][0]["content"]
    assert content[0]["image"]["format"] == "jpeg" and seen["converse"][1]["modelId"] == "vision"
    with pytest.raises(ValueError):
        b.describe_image(b"x", "bmp")
    b.embed_dims = 16
    with pytest.raises(ValueError, match="dimensions"):
        b.embed("x")


# ---- infrastructure template ------------------------------------------------

def test_template_has_the_guardrails_this_project_promises():
    text = (ROOT / "template.yaml").read_text()
    assert "ApiKeyRequired: true" in text and "Quota:" in text and "Throttle:" in text
    assert "EnforceHTTPS: true" in text and "EncryptionAtRestOptions" in text
    assert not re.search(r"Resource:\s*['\"]?\*['\"]?\s*$", text, re.MULTILINE), "no wildcard-only IAM resources"
    assert "AdminPrincipalArn" in text and "Principal: \"*\"" not in text and "AWS: \"*\"" not in text


@pytest.mark.skipif(importlib.util.find_spec("cfnlint") is None, reason="cfn-lint not installed")
def test_template_passes_cfn_lint():
    import shutil
    import subprocess
    import sys

    exe = shutil.which(
        "cfn-lint",
        path=os.pathsep.join((str(Path(sys.executable).parent), os.environ.get("PATH", ""))),
    )
    assert exe, "cfn-lint is installed as a package but its command was not found"
    result = subprocess.run([exe, str(ROOT / "template.yaml")], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr

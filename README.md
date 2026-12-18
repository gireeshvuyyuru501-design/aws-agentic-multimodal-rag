# ragaws: agentic multimodal RAG on AWS

Ask questions about PDFs that contain **text and charts**. Figures are described by a vision model at ingestion time, so a question like "which month had the highest spoilage?" can be answered from a bar chart whose numbers never appear in the page text.

```
PDF --> PyMuPDF --> text chunks ----------------------+
                \-> figures --> Bedrock vision --> description chunk
                                                      |  Titan Text Embeddings V2 (1024-d)
                                                      v
                                   OpenSearch (BM25 text field + k-NN vector field)

POST /query (API key, usage plan)  -->  API Gateway  -->  Lambda  -->  LangGraph:
    retrieve (BM25 + vector, fused with RRF)
      -> grade (LLM keeps only passages that help)
          -> none relevant? rewrite the query and retrieve again (max 2 rewrites)
          -> else generate an answer with [n] citations
              -> check citations (drop invented numbers; withhold the answer if nothing is cited)
```

## What is implemented

| Piece | File | Notes |
| --- | --- | --- |
| PDF extraction | `pdf_extract.py` | Text per page; embedded images above a size floor; de-duplicated across pages; capped per document. |
| Chunking | `chunking.py` | Paragraph-aware, size-bounded, word-aligned overlap. |
| Ingestion | `ingest.py` | Stable chunk ids (`doc-p3-img0`), so re-ingesting overwrites instead of duplicating. One failed image does not abort the document. |
| Hybrid retrieval | `store.py`, `rrf.py` | BM25 and k-NN queries, fused client-side with reciprocal rank fusion. Optional per-document filter on both. |
| Agent loop | `graph.py`, `grader.py` | Retrieve, grade, rewrite, answer, citation check. Passages are fenced as untrusted data in every prompt. |
| API | `handler.py`, `template.yaml` | Input validation, size limits, generic 502 on internal errors (details stay in CloudWatch), request ids. |
| Infrastructure | `template.yaml` | SAM: API key and usage plan (2 req/s, 500/day), least-privilege Lambda role, OpenSearch with encryption at rest, node-to-node encryption, HTTPS only, IAM-only access policy. |
| Evaluation | `retrieval_metrics.py`, `ragas_eval.py` | Hit rate and MRR (no LLM). RAGAS faithfulness, context precision, context recall. |

## Cost and safety first (read before deploying)

- **The OpenSearch domain bills by the hour while it exists**, even when idle. This stack uses one `t3.small.search` node and 10 GB of storage. Check the current AWS free-tier terms for your account age; a new account may qualify, an older one will not.
- **Delete the stack when you are done**: `./scripts/teardown.sh rag-demo`, then look at the Billing console the next day.
- **Create a budget alarm before you deploy**: Billing console > Budgets > Create budget > Cost budget, a monthly amount you are comfortable losing (for example $10), alerts at 50% and 100% to your email.
- Bedrock charges per token and per image. Ingesting the sample PDF costs a few cents. Large PDFs cost more: `--max-images` caps vision calls (default 20).
- The API is protected by an API key with a throttle and a daily quota, so a leaked key cannot run up unbounded Bedrock spend. It is **not** user authentication. Do not put the key in a public repo or a browser app.

## Prerequisites

- AWS account, AWS CLI configured (`aws sts get-caller-identity` works), AWS SAM CLI, Python 3.12.
- **Bedrock model access enabled** in your region (Bedrock console > Model access) for Titan Text Embeddings V2 and for one Claude model that supports images. Copy that model's id or inference-profile id from the console. No id is hard-coded here because they differ by region and change over time.

## Deploy

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q                                      # 75 tests, no AWS needed

aws sts get-caller-identity                              # copy the Arn: it becomes AdminPrincipalArn
sam build                                                # add --use-container if you do not have Python 3.12 locally
sam deploy --guided --stack-name rag-demo \
  --parameter-overrides LlmModelId=<your-model-id> AdminPrincipalArn=<your-arn>
```

Outputs to note: `OpenSearchEndpoint`, `ApiUrl`, `ApiKeyId`. OpenSearch takes 10-20 minutes to create.

## Ingest and ask (from your machine, using your own AWS credentials)

```bash
cp .env.example .env          # fill AWS_REGION, OPENSEARCH_ENDPOINT, LLM_MODEL_ID, then:
set -a; source .env; set +a    # Windows PowerShell: set each variable with $env:NAME="value"

python -m ragaws.cli init-index
python -m ragaws.cli ingest data/sample/coldchain_handbook.pdf --doc-id coldchain-handbook
python -m ragaws.cli ask "Which month had the highest spoilage rate in the chart?"
python -m ragaws.cli ask "What probe reading triggers a quarantine tag?" --json
```

The sample PDF is synthetic (a fictional company) and was generated by `scripts/make_sample_pdf.py`. The spoilage chart is an embedded image whose values appear nowhere in the text.

## Call the deployed API

```bash
KEY=$(aws apigateway get-api-key --api-key <ApiKeyId> --include-value --query value --output text)
curl -s -X POST "<ApiUrl>" -H "x-api-key: $KEY" -H "Content-Type: application/json" \
  -d '{"question": "How often do drivers record the trailer temperature?"}'
```

The response has `answer`, `sources` (document, page, text or image), `grounded`, `rewrites` and `request_id`.

## Evaluate

```bash
python -m ragaws.cli eval-retrieval                       # hit rate@k and MRR on eval/golden.jsonl
python -m ragaws.ragas_eval --doc-id coldchain-handbook   # RAGAS scores, written to eval/results.json
```

Report whatever the numbers are. Five golden questions is a smoke test, not a benchmark: grow `eval/golden.jsonl` with questions from your own documents before quoting any score.

## Known limits

- Vector-drawn charts are not embedded images, so they are not extracted. Scanned pages without a text layer are not OCR'd.
- The vision step reads what is visible; a small or low-contrast chart can be misread. Check `eval-retrieval` and spot-check answers.
- The grader makes one extra LLM call per retrieval round. If its reply cannot be parsed, all retrieved passages are kept and the case is logged as `grader_ok: false`.
- Single-node OpenSearch with no replicas: fine for a demo, not for production.
- API key only; no per-user authentication or tenancy.

Screenshots in docs/screenshots are rendered from run logs, not captured screenshots.

## Status checklist (update after running on your machine)

- [x] Offline tests passed in the build environment (75 passed: chunking, RRF, OpenSearch request shapes, ingestion on a real PDF, agent loop with a fake LLM, handler, metrics)
- [x] `template.yaml` passes `cfn-lint`
- [x] Tests passed on my machine
- [ ] `sam build` and `sam deploy` succeeded
- [ ] Sample PDF ingested, questions answered through the CLI (screenshots saved)
- [ ] Deployed API answered a `curl` request (screenshot saved)
- [ ] `eval-retrieval` run (numbers recorded below)
- [ ] `ragas_eval` run (numbers recorded below)
- [ ] Stack deleted with `scripts/teardown.sh`

Results (fill in from your own runs): hit_rate@6 = ___  MRR = ___  faithfulness = ___  context precision = ___  context recall = ___

License: MIT

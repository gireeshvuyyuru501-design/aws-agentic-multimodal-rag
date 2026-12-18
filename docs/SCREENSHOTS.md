# Screenshots to capture (save into `docs/screenshots/`)

| File name | What to run | What must be visible |
| --- | --- | --- |
| `01-tests-passing.png` | `python -m pytest -q` | the final line with all tests passed |
| `02-cli-ingest.png` | `python -m ragaws.cli ingest data/sample/coldchain_handbook.pdf --doc-id coldchain-handbook` | the ingest summary (chunks written, figures described) |
| `03-cli-ask-chart.png` | `python -m ragaws.cli ask "Which month had the highest spoilage rate in the chart?"` | the answer with its `[n]` citations and sources |
| `04-api-curl.png` | the `curl` call against the deployed `ApiUrl` | the JSON response (hide the API key and the URL if you prefer) |
| `05-eval-retrieval.png` | `python -m ragaws.cli eval-retrieval` | hit rate and MRR as printed |
| `06-ragas-scores.png` | `python -m ragaws.ragas_eval --doc-id coldchain-handbook` | the three RAGAS scores as printed |
| `07-stack-deleted.png` | `./scripts/teardown.sh rag-demo` | the "Stack deleted" message |

Crop out your AWS account number, ARNs and the API key. Only capture what actually ran. The deploy needs your AWS account and costs money while the stack exists, so delete it when done.

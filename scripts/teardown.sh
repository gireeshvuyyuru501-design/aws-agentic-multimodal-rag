#!/usr/bin/env bash
# Deletes everything the stack created (OpenSearch domain, Lambda, API Gateway, key, usage plan, role).
set -euo pipefail
STACK="${1:-rag-demo}"
read -r -p "Delete stack '${STACK}'? This destroys the OpenSearch domain and all indexed data. Type the stack name to confirm: " answer
[ "${answer}" = "${STACK}" ] || { echo "Cancelled."; exit 1; }
sam delete --stack-name "${STACK}" --no-prompts
if aws cloudformation describe-stacks --stack-name "${STACK}" >/dev/null 2>&1; then
  echo "The stack still exists. Check the CloudFormation console." >&2
  exit 1
fi
echo "Stack '${STACK}' deleted. Also check the Billing console tomorrow to confirm charges have stopped."

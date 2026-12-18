"""Builds real AWS clients. Kept separate so that everything else is testable with fakes."""

from __future__ import annotations

from dataclasses import dataclass

from .bedrock import Bedrock
from .config import Settings
from .store import OpenSearchStore


@dataclass
class Runtime:
    settings: Settings
    bedrock: Bedrock
    store: OpenSearchStore


def build_runtime(settings: Settings) -> Runtime:
    import boto3
    from opensearchpy import AWSV4SignerAuth, OpenSearch, RequestsHttpConnection

    session = boto3.Session(region_name=settings.region)
    runtime_client = session.client("bedrock-runtime")
    auth = AWSV4SignerAuth(session.get_credentials(), settings.region, "es")
    search_client = OpenSearch(
        hosts=[{"host": settings.opensearch_endpoint, "port": 443}],
        http_auth=auth,
        use_ssl=True,
        verify_certs=True,
        connection_class=RequestsHttpConnection,
        timeout=30,
    )
    return Runtime(
        settings,
        Bedrock(runtime_client, settings.llm_model_id, settings.vision_model_id, settings.embed_model_id, settings.embed_dims),
        OpenSearchStore(search_client, settings.index_name, settings.embed_dims),
    )

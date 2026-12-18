import pytest

from fakes import FakeOpenSearchClient, os_hit
from ragaws.models import Chunk
from ragaws.store import IndexingError, OpenSearchStore, index_body

DIMS = 4


def store(client):
    return OpenSearchStore(client, "idx", dims=DIMS)


def test_index_mapping_has_knn_vector_with_configured_dimension():
    body = index_body(1024)
    emb = body["mappings"]["properties"]["embedding"]
    assert body["settings"]["index"]["knn"] is True
    assert emb["type"] == "knn_vector" and emb["dimension"] == 1024
    assert emb["method"] == {"name": "hnsw", "space_type": "cosinesimil", "engine": "lucene"}
    assert body["mappings"]["properties"]["doc_id"]["type"] == "keyword"


def test_ensure_index_creates_only_when_missing():
    client = FakeOpenSearchClient()
    store(client).ensure_index()
    assert len(client.created) == 1 and client.created[0]["body"]["mappings"]["properties"]["embedding"]["dimension"] == DIMS
    client.exists_value = True
    store(client).ensure_index()
    assert len(client.created) == 1


def test_bulk_body_alternates_action_and_document_with_stable_ids():
    client = FakeOpenSearchClient()
    chunk = Chunk("doc-p1-t0", "hello", "doc", 1, "text")
    assert store(client).add([(chunk, [0.1] * DIMS)]) == 1
    action, doc = client.bulk_calls[0]["body"]
    assert action == {"index": {"_index": "idx", "_id": "doc-p1-t0"}}
    assert doc["text"] == "hello" and doc["embedding"] == [0.1] * DIMS and doc["page"] == 1
    assert client.bulk_calls[0]["refresh"] is True


def test_wrong_vector_size_is_rejected_before_any_request():
    client = FakeOpenSearchClient()
    with pytest.raises(IndexingError, match="dimension"):
        store(client).add([(Chunk("a", "t", "d", 1, "text"), [0.1, 0.2])])
    assert client.bulk_calls == []


def test_bulk_errors_are_raised_with_the_first_reason():
    client = FakeOpenSearchClient(bulk_response={"errors": True, "items": [{"index": {"error": {"type": "mapper_parsing_exception"}}}]})
    with pytest.raises(IndexingError, match="mapper_parsing_exception"):
        store(client).add([(Chunk("a", "t", "d", 1, "text"), [0.0] * DIMS)])


def test_search_sends_bm25_and_knn_queries_and_fuses_results():
    bm25 = {"hits": {"hits": [os_hit("a", "alpha"), os_hit("b", "beta")]}}
    knn = {"hits": {"hits": [os_hit("b", "beta"), os_hit("c", "gamma")]}}
    client = FakeOpenSearchClient([bm25, knn])
    hits = store(client).search("what is beta", [0.5] * DIMS, k=2)
    first, second = (s["body"] for s in client.searches)
    assert first["query"]["bool"]["must"] == [{"match": {"text": {"query": "what is beta"}}}]
    assert second["query"]["knn"]["embedding"]["vector"] == [0.5] * DIMS
    assert first["size"] == second["size"] == 6  # k * candidate_factor
    assert "embedding" in first["_source"]["excludes"]  # vectors never come back
    assert hits[0].id == "b" and len(hits) == 2  # b is in both lists


def test_doc_filter_is_applied_to_both_queries():
    client = FakeOpenSearchClient()
    store(client).search("q", [0.0] * DIMS, k=3, doc_id="handbook")
    first, second = (s["body"] for s in client.searches)
    assert first["query"]["bool"]["filter"] == [{"term": {"doc_id": "handbook"}}]
    assert second["query"]["knn"]["embedding"]["filter"] == {"term": {"doc_id": "handbook"}}


def test_no_filter_means_no_filter_key():
    client = FakeOpenSearchClient()
    store(client).search("q", [0.0] * DIMS, k=3)
    first, second = (s["body"] for s in client.searches)
    assert first["query"]["bool"]["filter"] == [] and "filter" not in second["query"]["knn"]["embedding"]

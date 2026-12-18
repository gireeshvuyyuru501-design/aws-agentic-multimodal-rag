import pytest

from ragaws.chunking import chunk_text
from ragaws.config import ConfigError, Settings
from ragaws.models import Hit
from ragaws.rrf import reciprocal_rank_fusion


# ---- chunking ---------------------------------------------------------------

LONG = " ".join(f"Sentence number {i} talks about trailers and temperatures." for i in range(80))


def test_chunks_respect_max_size_and_are_never_empty():
    chunks = chunk_text(LONG, max_chars=300, overlap=40)
    assert len(chunks) > 5
    assert all(0 < len(c) <= 300 for c in chunks)


def test_every_word_survives_chunking():
    text = "Alpha beta gamma.\n\nDelta epsilon zeta eta theta.\n\n" + LONG
    joined = " ".join(chunk_text(text, max_chars=250, overlap=30))
    assert set(text.split()) <= set(joined.split())


def test_neighbouring_chunks_overlap():
    chunks = chunk_text(LONG, max_chars=300, overlap=60)
    shared = [set(a.split()[-4:]) & set(b.split()[:12]) for a, b in zip(chunks, chunks[1:])]
    assert sum(bool(s) for s in shared) >= len(shared) // 2


def test_short_text_is_a_single_chunk_and_blank_is_empty():
    assert chunk_text("One short paragraph.") == ["One short paragraph."]
    assert chunk_text("   \n\n  ") == []
    assert chunk_text("") == []


def test_a_single_unbroken_token_is_hard_split():
    chunks = chunk_text("x" * 1000, max_chars=200, overlap=0)
    assert all(len(c) <= 200 for c in chunks) and "".join(chunks) == "x" * 1000


@pytest.mark.parametrize("max_chars,overlap", [(50, 0), (300, 150), (300, -1)])
def test_bad_parameters_are_rejected(max_chars, overlap):
    with pytest.raises(ValueError):
        chunk_text("text", max_chars, overlap)


# ---- reciprocal rank fusion ------------------------------------------------

def h(i):
    return Hit(i, f"text {i}", "d", 1, "text")


def test_rrf_rewards_agreement_between_lists():
    fused = reciprocal_rank_fusion([[h("a"), h("b"), h("c")], [h("c"), h("b"), h("d")]])
    assert {x.id for x in fused[:2]} == {"b", "c"}  # both lists found b and c, so they beat a and d
    assert fused[0].id == "c"  # c: ranks 3 and 1 (1/63 + 1/61) edges out b: ranks 2 and 2 (2/62)
    assert {x.id for x in fused} == {"a", "b", "c", "d"}


def test_rrf_scores_match_the_formula():
    fused = reciprocal_rank_fusion([[h("a")], [h("a")]], k=60)
    assert fused[0].score == pytest.approx(2 / 61, abs=1e-6)


def test_rrf_limit_and_determinism():
    lists = [[h("a"), h("b")], [h("c"), h("d")]]
    first = reciprocal_rank_fusion(lists, limit=3)
    assert len(first) == 3 and first == reciprocal_rank_fusion(lists, limit=3)


def test_rrf_handles_empty_input():
    assert reciprocal_rank_fusion([]) == [] and reciprocal_rank_fusion([[], []]) == []


# ---- settings ---------------------------------------------------------------

ENV = {"AWS_REGION": "us-east-1", "OPENSEARCH_ENDPOINT": "https://search-x.us-east-1.es.amazonaws.com/", "LLM_MODEL_ID": "m1"}


def test_settings_from_env_cleans_endpoint_and_defaults_vision_model():
    s = Settings.from_env(ENV)
    assert s.opensearch_endpoint == "search-x.us-east-1.es.amazonaws.com"
    assert s.vision_model_id == "m1" and s.embed_dims == 1024 and s.top_k == 6


def test_settings_missing_values_are_named():
    with pytest.raises(ConfigError, match="LLM_MODEL_ID"):
        Settings.from_env({"AWS_REGION": "us-east-1", "OPENSEARCH_ENDPOINT": "x"})


@pytest.mark.parametrize("bad", [{"TOP_K": "0"}, {"TOP_K": "abc"}, {"MAX_REWRITES": "9"}, {"EMBED_DIMS": "999"}])
def test_settings_reject_out_of_range_values(bad):
    with pytest.raises(ConfigError):
        Settings.from_env({**ENV, **bad})

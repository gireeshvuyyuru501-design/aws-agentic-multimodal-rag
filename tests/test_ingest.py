from pathlib import Path

import pytest

from fakes import FakeBedrock, MemoryStore
from ragaws.ingest import ingest_pdf, safe_doc_id
from ragaws.pdf_extract import extract_pages

SAMPLE = Path(__file__).resolve().parents[1] / "data" / "sample" / "coldchain_handbook.pdf"


def test_extraction_finds_text_on_every_page_and_one_chart_on_page_three():
    pages = extract_pages(str(SAMPLE))
    assert [p.number for p in pages] == [1, 2, 3]
    assert "2 to 4 degrees" in pages[0].text and "quarantine" in pages[1].text
    assert [len(p.images) for p in pages] == [0, 0, 1]
    assert pages[2].images[0].fmt == "png" and pages[2].images[0].width >= 800
    assert "3.4" not in pages[2].text  # the chart values exist only inside the image


def test_ingest_indexes_text_and_figure_chunks_with_page_metadata():
    bedrock, store = FakeBedrock(image_text="Bar chart of monthly spoilage, March 3.4%"), MemoryStore()
    stats = ingest_pdf(str(SAMPLE), "Cold Chain!", bedrock, store, log=lambda _: None)
    assert stats == {"doc_id": "cold-chain", "pages": 3, "text_chunks": 3, "image_chunks": 1, "image_errors": 0}
    assert store.index_created
    image_chunks = [c for c, _ in store.items.values() if c.kind == "image"]
    assert len(image_chunks) == 1 and image_chunks[0].page == 3
    assert image_chunks[0].text.startswith("Figure on page 3:") and "3.4%" in image_chunks[0].text
    assert {c.page for c, _ in store.items.values() if c.kind == "text"} == {1, 2, 3}
    assert bedrock.image_calls == 1 and len(bedrock.embed_calls) == 4


def test_ingest_is_idempotent_because_ids_are_stable():
    bedrock, store = FakeBedrock(), MemoryStore()
    ingest_pdf(str(SAMPLE), "doc", bedrock, store, log=lambda _: None)
    first = set(store.items)
    ingest_pdf(str(SAMPLE), "doc", bedrock, store, log=lambda _: None)
    assert set(store.items) == first


def test_a_failing_image_is_skipped_not_fatal():
    bedrock, store = FakeBedrock(), MemoryStore()
    bedrock.fail_images = True
    stats = ingest_pdf(str(SAMPLE), "doc", bedrock, store, log=lambda _: None)
    assert stats["image_errors"] == 1 and stats["image_chunks"] == 0 and stats["text_chunks"] == 3


def test_retrieval_finds_the_chart_by_its_description_and_the_text_by_its_words():
    from ragaws.graph import ask  # noqa: F401  (imported to prove the module loads with the fakes)

    bedrock, store = FakeBedrock(image_text="Bar chart monthly spoilage rate March highest 3.4%"), MemoryStore()
    ingest_pdf(str(SAMPLE), "doc", bedrock, store, log=lambda _: None)
    q = "highest spoilage rate month chart"
    top = store.search(q, bedrock.embed(q), 2)
    assert any(h.kind == "image" and h.page == 3 for h in top)
    q = "dock door open minutes per pallet row"
    assert store.search(q, bedrock.embed(q), 1)[0].page == 2


@pytest.mark.parametrize("raw,clean", [("My File (v2).pdf", "my-file-v2-.pdf"), ("  A/B  ", "a-b")])
def test_safe_doc_id(raw, clean):
    assert safe_doc_id(raw) == clean


def test_safe_doc_id_rejects_empty():
    with pytest.raises(ValueError):
        safe_doc_id("///")

"""PDF -> text chunks and figure descriptions -> embeddings -> index."""

from __future__ import annotations

import re
from typing import Callable

from .chunking import chunk_text
from .models import Chunk
from .pdf_extract import extract_pages


def safe_doc_id(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "-", value).strip("-").lower()
    if not cleaned:
        raise ValueError("doc id is empty after cleaning")
    return cleaned[:80]


def ingest_pdf(
    path: str,
    doc_id: str,
    bedrock,
    store,
    *,
    max_images: int = 20,
    chunk_chars: int = 1200,
    overlap: int = 150,
    batch_size: int = 25,
    log: Callable[[str], None] = print,
    pages=None,
) -> dict:
    doc_id = safe_doc_id(doc_id)
    pages = pages if pages is not None else extract_pages(path, max_images=max_images)
    store.ensure_index()

    pending: list[tuple[Chunk, list[float]]] = []
    stats = {"doc_id": doc_id, "pages": len(pages), "text_chunks": 0, "image_chunks": 0, "image_errors": 0}

    def flush() -> None:
        if pending:
            store.add(list(pending))
            pending.clear()

    for page in pages:
        for number, text in enumerate(chunk_text(page.text, chunk_chars, overlap)):
            chunk = Chunk(f"{doc_id}-p{page.number}-t{number}", text, doc_id, page.number, "text", path)
            pending.append((chunk, bedrock.embed(text)))
            stats["text_chunks"] += 1
            if len(pending) >= batch_size:
                flush()
        for image in page.images:
            try:
                description = bedrock.describe_image(image.data, image.fmt)
            except Exception as exc:  # one bad image must not abort the whole document
                stats["image_errors"] += 1
                log(f"  page {page.number}: image {image.index} skipped ({type(exc).__name__})")
                continue
            if not description:
                continue
            text = f"Figure on page {page.number}: {description}"
            chunk = Chunk(f"{doc_id}-p{page.number}-img{image.index}", text, doc_id, page.number, "image", path)
            pending.append((chunk, bedrock.embed(text)))
            stats["image_chunks"] += 1
            if len(pending) >= batch_size:
                flush()
        log(f"  page {page.number}: done")
    flush()
    return stats

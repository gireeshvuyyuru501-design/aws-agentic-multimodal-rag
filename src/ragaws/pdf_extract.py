"""Pull text and embedded raster images out of a PDF with PyMuPDF.

Limits to know: scanned pages without a text layer are not OCR'd, and charts drawn as vector graphics
(rather than embedded images) are not extracted. Export such charts as images or add a page-render step.
"""

from __future__ import annotations

from dataclasses import dataclass, field

SUPPORTED = {"png", "jpeg", "jpg", "gif", "webp"}


@dataclass
class PageImage:
    index: int
    data: bytes
    fmt: str
    width: int
    height: int


@dataclass
class PageContent:
    number: int  # 1-based
    text: str
    images: list[PageImage] = field(default_factory=list)


def extract_pages(path: str, min_image_px: int = 120, max_images: int = 20) -> list[PageContent]:
    import pymupdf

    pages: list[PageContent] = []
    seen_xrefs: set[int] = set()
    image_count = 0
    with pymupdf.open(path) as doc:
        for page_index, page in enumerate(doc, start=1):
            content = PageContent(number=page_index, text=page.get_text("text") or "")
            for position, info in enumerate(page.get_images(full=True)):
                xref = info[0]
                if xref in seen_xrefs or image_count >= max_images:
                    continue
                seen_xrefs.add(xref)
                extracted = doc.extract_image(xref)
                if not extracted:
                    continue
                width, height = extracted.get("width", 0), extracted.get("height", 0)
                if width < min_image_px or height < min_image_px:
                    continue  # icons, rules, logos
                fmt, data = extracted["ext"].lower(), extracted["image"]
                if fmt not in SUPPORTED:
                    pix = pymupdf.Pixmap(doc, xref)
                    if pix.n - pix.alpha >= 4:  # CMYK and similar
                        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
                    data, fmt = pix.tobytes("png"), "png"
                content.images.append(PageImage(position, data, fmt, width, height))
                image_count += 1
            pages.append(content)
    return pages

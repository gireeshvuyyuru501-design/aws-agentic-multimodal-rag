"""Generate a small synthetic sample document (fictional company and numbers) and a matching golden question set.

    python scripts/make_sample_pdf.py

Writes data/sample/coldchain_handbook.pdf and eval/golden.jsonl. The chart on page 3 is an embedded image whose
values appear nowhere in the page text, so questions about it can only be answered by the vision step.
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pymupdf  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DOC_ID = "coldchain-handbook"
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun"]
SPOILAGE = [2.1, 1.8, 3.4, 2.2, 2.6, 1.9]  # percent

PAGE1 = """Northwind Cold Chain Handbook (synthetic sample, fictional company)

1. Temperature requirements

Refrigerated trailers must hold 2 to 4 degrees Celsius when carrying chilled produce. Frozen goods must stay at or below minus 18 degrees Celsius for the whole journey.

Drivers record the trailer temperature every 30 minutes in the route log. A missing entry is treated as a failed check."""

PAGE2 = """2. Unloading and staging

A dock door may stay open for no more than 10 minutes per pallet row. Pallets that wait on the dock for more than 15 minutes must be moved to the chiller before unloading continues.

A probe reading above 5 degrees Celsius on arrival triggers a quarantine tag. Tagged pallets are held until the quality team releases them in writing."""

PAGE3 = """3. Spoilage review

The chart below summarizes the monthly spoilage rate for the trailer fleet in the first half of the year."""

GOLDEN = [
    ("What temperature range must refrigerated trailers hold for chilled produce?",
     "2 to 4 degrees Celsius", {"doc_id": DOC_ID, "pages": [1], "kind": "text"}),
    ("How often do drivers record the trailer temperature?",
     "Every 30 minutes", {"doc_id": DOC_ID, "pages": [1], "kind": "text"}),
    ("What probe reading on arrival triggers a quarantine tag?",
     "A reading above 5 degrees Celsius", {"doc_id": DOC_ID, "pages": [2], "kind": "text"}),
    ("Which month had the highest spoilage rate in the chart?",
     "March, at 3.4 percent", {"doc_id": DOC_ID, "pages": [3], "kind": "image"}),
    ("What was the spoilage rate in June?",
     "1.9 percent", {"doc_id": DOC_ID, "pages": [3], "kind": "image"}),
]


def chart_png() -> bytes:
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=110)
    bars = ax.bar(MONTHS, SPOILAGE, color="#3b6ea5")
    ax.set_title("Monthly spoilage rate (%), trailer fleet")
    ax.set_ylabel("Spoilage rate (%)")
    ax.set_ylim(0, 4.2)
    for bar, value in zip(bars, SPOILAGE):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.07, f"{value}%", ha="center", fontsize=11)
    buffer = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buffer, format="png")
    plt.close(fig)
    return buffer.getvalue()


def build() -> None:
    out_dir = ROOT / "data" / "sample"
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open()
    for text in (PAGE1, PAGE2, PAGE3):
        page = doc.new_page()
        page.insert_textbox(pymupdf.Rect(60, 60, 535, 400), text, fontsize=11, fontname="helv")
        if text is PAGE3:
            page.insert_image(pymupdf.Rect(60, 200, 535, 470), stream=chart_png())
    pdf_path = out_dir / "coldchain_handbook.pdf"
    doc.save(pdf_path, garbage=3, deflate=True)
    doc.close()

    golden_path = ROOT / "eval" / "golden.jsonl"
    golden_path.parent.mkdir(exist_ok=True)
    with golden_path.open("w", encoding="utf-8") as handle:
        for number, (question, reference, expect) in enumerate(GOLDEN, start=1):
            handle.write(json.dumps({"id": f"q{number}", "question": question, "reference": reference, "expect": expect}) + "\n")
    print(f"wrote {pdf_path} and {golden_path}")


if __name__ == "__main__":
    build()

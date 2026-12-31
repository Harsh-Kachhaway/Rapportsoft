"""Render realistic, professionally formatted demo PDF contracts from data/samples/*.txt.

Uses PyMuPDF (zero extra dependencies) to produce clean multi-page PDFs with:
  - Dark slate masthead & agreement title
  - Proper legal article/section typography & comfortable margins
  - Running header & page numbers ("Page X of Y")
  - Signature block on the final page

Outputs:
  - data/samples/Demo_SaaS_Agreement_Short.pdf      (~1.1K tokens)
  - data/samples/Demo_Enterprise_MSA_Extended.pdf   (~3.3K tokens)
  - data/samples/Demo_Enterprise_MSA_Overflow.pdf   (~5.1K tokens)
"""

from __future__ import annotations

from pathlib import Path

import pymupdf

SAMPLES_DIR = Path(__file__).resolve().parent / "samples"
PAGE_W, PAGE_H = 595.0, 842.0  # A4 portrait (pt)
MARGIN = 50.0
CONTENT_W = PAGE_W - 2 * MARGIN
TOP_Y = 58.0
BOTTOM_LIMIT = PAGE_H - 54.0


def render_contract_pdf(src_txt: Path, out_pdf: Path, doc_label: str) -> None:
    text = src_txt.read_text(encoding="utf-8").strip()
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    doc = pymupdf.open()
    page = doc.new_page(width=PAGE_W, height=PAGE_H)
    y = MARGIN

    # Cover masthead on page 1
    page.draw_rect(pymupdf.Rect(0, 0, PAGE_W, 88), fill=(0.06, 0.14, 0.13), color=None)
    page.insert_text((MARGIN, 38), "COMMERCIAL CONTRACT  |  FOR EVALUATION & DEMO", fontsize=8.0, fontname="hebo", color=(0.43, 0.91, 0.72))
    page.insert_text((MARGIN, 62), doc_label, fontsize=15.0, fontname="hebo", color=(0.96, 0.98, 0.97))
    page.draw_line((MARGIN, 88), (PAGE_W - MARGIN, 88), color=(0.09, 0.50, 0.35), width=2.0)
    y = 112.0

    def new_page() -> None:
        nonlocal page, y
        page = doc.new_page(width=PAGE_W, height=PAGE_H)
        page.insert_text((MARGIN, 30), doc_label, fontsize=7.8, fontname="heit", color=(0.45, 0.50, 0.55))
        page.draw_line((MARGIN, 36), (PAGE_W - MARGIN, 36), color=(0.82, 0.85, 0.88), width=0.6)
        y = TOP_Y

    def write_block(block: str) -> None:
        nonlocal y
        lines = block.splitlines()
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if not stripped:
                continue
            is_heading = (
                stripped.startswith("===")
                or stripped.startswith("Article ")
                or stripped.startswith("Section ")
                or stripped.startswith("Schedule ")
            )
            if is_heading:
                cleaned = stripped.replace("===", "").strip()
                if y + 36 > BOTTOM_LIMIT:
                    new_page()
                if idx == 0:
                    y += 8.0
                page.insert_text((MARGIN, y + 11), cleaned[:95], fontsize=10.2, fontname="hebo", color=(0.06, 0.25, 0.22))
                y += 17.0
            else:
                # Word-wrap accurately using PyMuPDF textbox
                fs = 9.4
                lh = 1.42
                est_lines = max(1, (len(stripped) // 88) + 1)
                est_h = est_lines * fs * lh + 4
                if y + est_h > BOTTOM_LIMIT:
                    new_page()
                rect = pymupdf.Rect(MARGIN, y, PAGE_W - MARGIN, BOTTOM_LIMIT + 10)
                rc = page.insert_textbox(rect, stripped, fontsize=fs, fontname="helv", color=(0.13, 0.16, 0.20), lineheight=lh)
                if rc < 0:
                    new_page()
                    rect = pymupdf.Rect(MARGIN, y, PAGE_W - MARGIN, BOTTOM_LIMIT + 10)
                    rc = page.insert_textbox(rect, stripped, fontsize=fs, fontname="helv", color=(0.13, 0.16, 0.20), lineheight=lh)
                y = (BOTTOM_LIMIT + 10) - rc + 4.0
        y += 5.0

    for para in paragraphs:
        write_block(para)

    # Clean signature block at end
    if y + 100 > BOTTOM_LIMIT:
        new_page()
    y += 14.0
    page.draw_line((MARGIN, y), (PAGE_W - MARGIN, y), color=(0.75, 0.80, 0.82), width=0.8)
    y += 18.0
    page.insert_text((MARGIN, y), "IN WITNESS WHEREOF, the parties have executed this Agreement as of the Effective Date.", fontsize=9.0, fontname="heit", color=(0.25, 0.30, 0.35))
    y += 34.0
    page.draw_line((MARGIN, y), (MARGIN + 200, y), color=(0.20, 0.25, 0.30), width=0.8)
    page.draw_line((PAGE_W - MARGIN - 200, y), (PAGE_W - MARGIN, y), color=(0.20, 0.25, 0.30), width=0.8)
    page.insert_text((MARGIN, y + 13), "Authorized Signatory - Vendor", fontsize=8.0, fontname="helv", color=(0.35, 0.40, 0.45))
    page.insert_text((PAGE_W - MARGIN - 200, y + 13), "Authorized Signatory - Customer", fontsize=8.0, fontname="helv", color=(0.35, 0.40, 0.45))

    # Running footer with page numbers on every page
    total_pages = len(doc)
    for i, pg in enumerate(doc, start=1):
        pg.draw_line((MARGIN, PAGE_H - 36), (PAGE_W - MARGIN, PAGE_H - 36), color=(0.84, 0.87, 0.89), width=0.5)
        pg.insert_text((MARGIN, PAGE_H - 22), "Fictional Evaluation Contract  |  ClauseInk Contract & SLA Studio", fontsize=7.5, fontname="helv", color=(0.45, 0.50, 0.55))
        pg.insert_text((PAGE_W - MARGIN - 54, PAGE_H - 22), f"Page {i} of {total_pages}", fontsize=7.5, fontname="helv", color=(0.45, 0.50, 0.55))

    doc.save(str(out_pdf), garbage=4, deflate=True, clean=True)
    doc.close()
    print(f"Generated {out_pdf.name} ({total_pages} pages, {out_pdf.stat().st_size/1024:.1f} KB)")


def main() -> None:
    jobs = [
        ("sample_short_1k.txt", "Demo_SaaS_Agreement_Short.pdf", "SaaS Subscription Agreement (Short)"),
        ("sample_extended_3k.txt", "Demo_Enterprise_MSA_Extended.pdf", "Enterprise MSA & SLA (Extended)"),
        ("sample_overflow_5k.txt", "Demo_Enterprise_MSA_Overflow.pdf", "Enterprise MSA & SLA (Overflow)"),
    ]
    for src, dst, label in jobs:
        src_p = SAMPLES_DIR / src
        if src_p.exists():
            render_contract_pdf(src_p, SAMPLES_DIR / dst, label)


if __name__ == "__main__":
    main()

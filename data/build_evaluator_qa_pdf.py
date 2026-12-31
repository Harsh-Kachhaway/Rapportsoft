"""Build a clean, minimal 2-page PDF cheat-sheet of Evaluation Questions & Expected Answers.

Reads exact ground-truth terms from data/samples/samples_meta.json so every expected
answer matches the generated Demo_*.pdf contracts verbatim.

Output: data/samples/Demo_Evaluation_Questions_and_Answers.pdf
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
SAMPLES_DIR = ROOT / "data" / "samples"
META_PATH = SAMPLES_DIR / "samples_meta.json"
OUT_PDF = SAMPLES_DIR / "Demo_Evaluation_Questions_and_Answers.pdf"

PAGE_W, PAGE_H = 595.0, 842.0  # A4 portrait
MARGIN = 38.0
CONTENT_W = PAGE_W - 2 * MARGIN

INK = (0.09, 0.10, 0.11)
MUTED = (0.35, 0.39, 0.43)
SUBTLE = (0.56, 0.60, 0.64)
RULE = (0.89, 0.90, 0.92)
SURF = (0.96, 0.965, 0.97)
ACCENT = (0.12, 0.43, 0.36)       # muted sage-teal #1F6E5D
ACCENT_SOFT = (0.918, 0.949, 0.941)

_CHAR_MAP = str.maketrans({
    "\u2192": "->",
    "\u2194": "<->",
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": " - ",
    "\u2022": "-",
    "\u2026": "...",
    "\u201c": '"',
    "\u201d": '"',
    "\u2018": "'",
    "\u2019": "'",
})


def safe(text: str) -> str:
    return str(text).translate(_CHAR_MAP)


class MinimalPDF:
    def __init__(self, footer_left: str) -> None:
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = MARGIN
        self.page_num = 1
        self.footer_left = safe(footer_left)

    def _footer(self) -> None:
        self.page.draw_line((MARGIN, PAGE_H - 28), (PAGE_W - MARGIN, PAGE_H - 28), color=RULE, width=0.6)
        self.page.insert_text((MARGIN, PAGE_H - 16), self.footer_left, fontsize=6.9, fontname="helv", color=SUBTLE)
        self.page.insert_text((PAGE_W - MARGIN - 30, PAGE_H - 16), f"Page {self.page_num}", fontsize=6.9, fontname="helv", color=SUBTLE)

    def new_page(self) -> None:
        self._footer()
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.page_num += 1
        self.y = MARGIN

    def h1(self, tag: str, title: str, badge: str = "") -> None:
        self.page.insert_text((MARGIN, self.y + 10), safe(tag), fontsize=8.0, fontname="hebo", color=ACCENT)
        self.page.insert_text((MARGIN + 18, self.y + 10), safe(title), fontsize=11.0, fontname="hebo", color=INK)
        if badge:
            bw = pymupdf.get_text_length(safe(badge), fontname="hebo", fontsize=6.6) + 12
            bx = PAGE_W - MARGIN - bw
            self.page.draw_rect(pymupdf.Rect(bx, self.y - 1, PAGE_W - MARGIN, self.y + 13), color=None, fill=ACCENT_SOFT)
            self.page.insert_text((bx + 6, self.y + 8.5), safe(badge), fontsize=6.6, fontname="hebo", color=ACCENT)
        self.page.draw_line((MARGIN, self.y + 16), (PAGE_W - MARGIN, self.y + 16), color=RULE, width=0.7)
        self.y += 23

    def qa_card(self, label: str, question: str, expected: str, note: str = "") -> None:
        est_h = 56.0 if not note else 68.0
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + est_h), color=None, fill=SURF)
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, MARGIN + 2.5, self.y + est_h), color=None, fill=ACCENT)
        self.page.insert_text((MARGIN + 10, self.y + 12), safe(label).upper(), fontsize=6.4, fontname="hebo", color=ACCENT)
        self.page.insert_textbox(
            pymupdf.Rect(MARGIN + 10, self.y + 16, PAGE_W - MARGIN - 10, self.y + 34),
            safe(f'Q: "{question}"'),
            fontsize=8.0,
            fontname="hebo",
            color=INK,
            lineheight=1.22,
        )
        self.page.insert_textbox(
            pymupdf.Rect(MARGIN + 10, self.y + 35, PAGE_W - MARGIN - 10, self.y + 53),
            safe(f"Expected: {expected}"),
            fontsize=7.3,
            fontname="helv",
            color=MUTED,
            lineheight=1.24,
        )
        if note:
            self.page.insert_text((MARGIN + 10, self.y + est_h - 6), safe(note), fontsize=6.6, fontname="heit", color=SUBTLE)
        self.y += est_h + 7.5

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float], fs: float = 6.55, row_h: float = 15.8) -> None:
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + row_h), fill=SURF, color=None)
        x = MARGIN
        for h, w in zip(headers, col_widths):
            self.page.insert_text((x + 4, self.y + row_h * 0.68), safe(h), fontsize=fs, fontname="hebo", color=INK)
            x += w
        self.y += row_h
        self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=(0.78, 0.80, 0.83), width=0.6)
        for r in rows:
            x = MARGIN
            for ci, (cell, w) in enumerate(zip(r, col_widths)):
                self.page.insert_text((x + 4, self.y + row_h * 0.68), safe(cell), fontsize=fs, fontname="helv", color=INK if ci == 0 else MUTED)
                x += w
            self.y += row_h
            self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=RULE, width=0.45)
        self.y += 10

    def save(self, out_path: Path) -> None:
        self._footer()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(out_path), garbage=4, deflate=True, clean=True)
        self.doc.close()


def main() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8"))
    s = meta["short"]["expected"]
    e = meta["extended"]["expected"]
    o = meta["overflow"]["expected"]

    pdf = MinimalPDF("ClauseInk  ·  Evaluator Questions & Ground-Truth Answer Key  ·  Demo PDFs")

    # ── PAGE 1: Header, Quick Links, Ground-Truth Table & Short PDF Q&A ──────
    pdf.page.draw_rect(pymupdf.Rect(MARGIN, pdf.y + 2, MARGIN + 3.0, pdf.y + 44), color=None, fill=ACCENT)
    pdf.page.insert_text((MARGIN + 11, pdf.y + 9), "EVALUATOR TESTING GUIDE", fontsize=7.0, fontname="hebo", color=ACCENT)
    pdf.page.insert_text((MARGIN + 11, pdf.y + 27), "Demo Questions & Answer Key", fontsize=19.0, fontname="hebo", color=INK)
    pdf.page.insert_text((MARGIN + 11, pdf.y + 41), "Copy-paste prompts & exact ground-truth answers for all 3 ClauseInk evaluation PDFs.", fontsize=8.3, fontname="helv", color=MUTED)
    pdf.y += 52

    # Clickable quick links bar
    strip = pymupdf.Rect(MARGIN, pdf.y, PAGE_W - MARGIN, pdf.y + 21)
    pdf.page.draw_rect(strip, color=None, fill=SURF)
    pdf.page.insert_text((MARGIN + 8, pdf.y + 13.5), "Live Demo: ", fontsize=7.0, fontname="hebo", color=INK)
    space_url = "https://huggingface.co/spaces/harsh8001/clauseink"
    pdf.page.insert_text((MARGIN + 52, pdf.y + 13.5), "huggingface.co/spaces/harsh8001/clauseink", fontsize=7.0, fontname="helv", color=ACCENT)
    pdf.page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(MARGIN + 50, pdf.y, MARGIN + 245, pdf.y + 21), "uri": space_url})
    pdf.page.insert_text((MARGIN + 260, pdf.y + 13.5), "·   Local Docker UI: http://localhost:3000   ·   Extract -> rope_lora  |  QA -> rope", fontsize=6.9, fontname="helv", color=MUTED)
    pdf.y += 32

    pdf.h1("A", "Ground-Truth Extraction Reference (All 3 Demo PDFs)", "14 Typed Fields")
    comp_rows = [
        ["Agreement Title", s["agreement_title"], e["agreement_title"], o["agreement_title"]],
        ["Vendor", s["vendor_name"], e["vendor_name"], o["vendor_name"]],
        ["Customer", s["customer_name"], e["customer_name"], o["customer_name"]],
        ["Effective Date", s["effective_date"], e["effective_date"], o["effective_date"]],
        ["Initial Term", f"{s['initial_term_months']} months", f"{e['initial_term_months']} months", f"{o['initial_term_months']} months"],
        ["Payment Terms", f"Net {s['payment_terms_days']} days", f"Net {e['payment_terms_days']} days", f"Net {o['payment_terms_days']} days"],
        ["SLA Uptime", f"{s['sla_uptime_percent']}%", f"{e['sla_uptime_percent']}%", f"{o['sla_uptime_percent']}%"],
        ["Breach Notice", f"{s['data_breach_notice_hours']} hours", f"{e['data_breach_notice_hours']} hours", f"{o['data_breach_notice_hours']} hours"],
        ["Auto-Renewal", "Yes" if s["auto_renewal"] else "No", "Yes" if e["auto_renewal"] else "No", "Yes" if o["auto_renewal"] else "No"],
        ["Governing Law", s["governing_law"], e["governing_law"], o["governing_law"]],
        ["Liability Cap", s["liability_cap"], e["liability_cap"], o["liability_cap"]],
        ["Termination Notice", f"{s['termination_notice_days']} days", f"{e['termination_notice_days']} days", f"{o['termination_notice_days']} days"],
    ]
    w_field = 84.0
    w_col = (CONTENT_W - w_field) / 3.0
    pdf.table(
        ["Field", "Short (~1.1K tok)", "Extended (~3.3K tok)", "Overflow (~5.1K tok)"],
        comp_rows,
        [w_field, w_col, w_col, w_col],
        fs=6.05,
        row_h=15.0,
    )

    pdf.y += 4
    pdf.h1("1", "Demo_SaaS_Agreement_Short.pdf", "~1,096 tok · Direct")
    pdf.qa_card(
        "Q1 · Beginning Clause (Entities & Date)",
        "Who is the vendor, who is the customer, and what is the effective date?",
        f"{s['vendor_name']} (vendor), {s['customer_name']} (customer), effective {s['effective_date']}.",
    )
    pdf.qa_card(
        "Q2 · Middle Clause (SLA & Breach)",
        "What monthly SLA uptime is guaranteed, and within how many hours must a data breach be reported?",
        f"{s['sla_uptime_percent']}% monthly uptime; breach must be reported within {s['data_breach_notice_hours']} hours.",
    )
    pdf.qa_card(
        "Q3 · End Clause (Law, Cap & Notice)",
        "What is the governing law, liability cap, and termination notice period?",
        f"{s['governing_law']}; liability cap {s['liability_cap']}; {s['termination_notice_days']} days notice.",
        note="Also test Key Terms -> Extract: verify penalties (2% monthly late fee; $5,000 per regulatory deadline) and 2 notable risks.",
    )

    # ── PAGE 2: Extended PDF, Overflow RAG PDF & Evaluator Lab Checklist ─────
    pdf.new_page()
    pdf.h1("2", "Demo_Enterprise_MSA_Extended.pdf", "~3,271 tok · Direct")
    pdf.qa_card(
        "Q1 · Beginning Clause (Parties, Date & Term)",
        "Who are the vendor and customer, and what is the effective date and initial term?",
        f"{e['vendor_name']} (vendor), {e['customer_name']} (customer), effective {e['effective_date']}, {e['initial_term_months']}-month term.",
    )
    pdf.qa_card(
        "Q2 · Middle Clause (SLA & Breach)",
        "What monthly SLA uptime applies, and within how many hours must a data breach be reported?",
        f"{e['sla_uptime_percent']}% monthly uptime; breach must be reported within {e['data_breach_notice_hours']} hours.",
    )
    pdf.qa_card(
        "Q3 · End Clause (Law, Cap & Notice)",
        "What is the governing law, liability cap, and termination notice period?",
        f"{e['governing_law']}; liability cap {e['liability_cap']}; {e['termination_notice_days']} days notice.",
        note="Recommended for live demo video & Evaluator Lab: compare Base (No-RoPE) vs LoRA + RoPE (yarn x2) on Structured Extraction.",
    )

    pdf.y += 4
    pdf.h1("3", "Demo_Enterprise_MSA_Overflow.pdf", "~5,091 tok · Triggers RAG")
    pdf.qa_card(
        "Q1 · Beginning Clause (Term & Billing)",
        "What is the effective date, initial term, and payment terms?",
        f"Effective {o['effective_date']}; {o['initial_term_months']}-month initial term; Net {o['payment_terms_days']} days payment terms.",
        note="Expect strategy badge 'RAG 12-13/24' because the document exceeds the 4,096-token budget.",
    )
    pdf.qa_card(
        "Q2 · Middle Clause (SLA & Breach)",
        "What monthly SLA uptime applies, and within how many hours must a data breach be reported?",
        f"{o['sla_uptime_percent']}% monthly uptime; breach must be reported within {o['data_breach_notice_hours']} hours.",
    )
    pdf.qa_card(
        "Q3 · End Clause (Law, Cap & Notice)",
        "What is the governing law, liability cap, and termination notice period?",
        f"{o['governing_law']}; liability cap {o['liability_cap']}; {o['termination_notice_days']} days notice.",
        note="Penalties to check via Extract: 10% credit if uptime < 99.5%; 5% credit for 99.5%-99.89%.",
    )

    pdf.y += 4
    pdf.h1("4", "Quick Evaluator Lab Checklist (4-Mode Comparison)")
    steps = [
        ("1. Extract Comparison (Extended 3.3K)", "Run Left = Base (2048 tok) vs Right = LoRA + RoPE yarn x2 (4096 tok). Check RAG fallback on left, Direct on right, Schema Valid, RoPE telemetry, VRAM, and all 14 parsed fields."),
        ("2. Smart Routing Verification (Studio)", "Studio automatically routes Extract -> rope_lora (96.7% extended accuracy) and Ask/QA -> rope (100% multi-part recall & ~2x faster)."),
        ("3. Overflow Recovery Check", "Upload Demo_Enterprise_MSA_Overflow.pdf (~5.1K tok). Confirm LangChain triggers chunked_retrieval ('RAG') with zero HTTP 500 or truncation crashes."),
        ("4. Honest Tradeoffs & Failure Cases", "Full benchmark metrics, RoPE YaRN caveats (Qwen2.5-3B native 32K), and 4 real observed failure cases are documented in evaluation/Contract_AI_Assistant_Report.pdf and RoPE_and_LoRA_Report.pdf."),
    ]
    for title, desc in steps:
        pdf.page.draw_circle((MARGIN + 3.5, pdf.y + 6.0), 1.5, color=None, fill=ACCENT)
        pdf.page.insert_text((MARGIN + 10, pdf.y + 8.5), safe(title), fontsize=7.8, fontname="hebo", color=INK)
        rect = pymupdf.Rect(MARGIN + 10, pdf.y + 11.2, PAGE_W - MARGIN, PAGE_H - 36)
        rc = pdf.page.insert_textbox(rect, safe(desc), fontsize=7.3, fontname="helv", color=MUTED, lineheight=1.28)
        pdf.y += 11.2 + max(11.0, rect.height - max(0.0, rc)) + 6.0

    # Subtle bottom disclaimer strip
    strip_y = PAGE_H - 64
    pdf.page.draw_rect(pymupdf.Rect(MARGIN, strip_y, PAGE_W - MARGIN, strip_y + 24), color=None, fill=ACCENT_SOFT)
    pdf.page.insert_text(
        (MARGIN + 9, strip_y + 14.5),
        "Note: All three Demo_*.pdf contracts contain fictional companies and terms generated strictly for zero-leakage evaluation.",
        fontsize=6.9,
        fontname="helv",
        color=ACCENT,
    )

    pdf.save(OUT_PDF)
    print(f"Saved Evaluator Q&A PDF -> {OUT_PDF} ({OUT_PDF.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()

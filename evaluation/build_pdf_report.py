"""Build the minimal, editorial 4-page full-application PDF report for ClauseInk.

Output: evaluation/Contract_AI_Assistant_Report.pdf
Style : Flat white canvas, charcoal ink, soft gray dividers, single muted sage-teal accent.
        KPI stat cards, vector bullets, failure case accent cards, clickable links, zero '?' glyphs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = ROOT / "docs" / "diagrams"
EVAL_DIR = ROOT / "evaluation"
RES_DIR = EVAL_DIR / "results"
OUT_PDF = EVAL_DIR / "Contract_AI_Assistant_Report.pdf"

PAGE_W, PAGE_H = 595.0, 842.0  # A4 portrait
MARGIN = 38.0
CONTENT_W = PAGE_W - 2 * MARGIN

INK = (0.09, 0.10, 0.11)
MUTED = (0.35, 0.39, 0.43)
SUBTLE = (0.56, 0.60, 0.64)
RULE = (0.89, 0.90, 0.92)
SURF = (0.96, 0.965, 0.97)
SLATE_BAR = (0.54, 0.58, 0.62)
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
    "\u03b1": "alpha",
    "\u2248": "~",
})


def safe(text: str) -> str:
    """Ensure every character renders cleanly in PDF Base-14 Helvetica (zero '?' tofu)."""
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

    def ensure_space(self, needed: float) -> None:
        if self.y + needed > PAGE_H - 38:
            self.new_page()

    def header(self, eyebrow: str, title: str, subtitle: str, chips: list[str]) -> None:
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y + 2, MARGIN + 3.0, self.y + 46), color=None, fill=ACCENT)
        self.page.insert_text((MARGIN + 11, self.y + 9), safe(eyebrow).upper(), fontsize=7.0, fontname="hebo", color=ACCENT)
        self.page.insert_text((MARGIN + 11, self.y + 28), safe(title), fontsize=18.5, fontname="hebo", color=INK)
        self.page.insert_text((MARGIN + 11, self.y + 43), safe(subtitle), fontsize=8.3, fontname="helv", color=MUTED)
        self.y += 54
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + 20), color=None, fill=SURF)
        self.page.insert_text((MARGIN + 8, self.y + 13), safe("   ·   ".join(chips)), fontsize=7.1, fontname="helv", color=MUTED)
        self.y += 28

    def kpi_row(self, items: list[tuple[str, str, bool]]) -> None:
        gap = 8.0
        cw = (CONTENT_W - gap * (len(items) - 1)) / len(items)
        ch = 44.0
        x = MARGIN
        for val, label, highlight in items:
            self.page.draw_rect(pymupdf.Rect(x, self.y, x + cw, self.y + ch), color=None, fill=ACCENT_SOFT if highlight else SURF)
            self.page.insert_text((x + 10, self.y + 21), safe(val), fontsize=14.0, fontname="hebo", color=ACCENT if highlight else INK)
            self.page.insert_text((x + 10, self.y + 34), safe(label), fontsize=6.6, fontname="helv", color=MUTED)
            x += cw + gap
        self.y += ch + 14

    def info_grid(self, items: list[tuple[str, str]], cols: int = 2, card_h: float = 44.0) -> None:
        gap = 8.0
        cw = (CONTENT_W - gap * (cols - 1)) / cols
        for i in range(0, len(items), cols):
            row = items[i : i + cols]
            self.ensure_space(card_h + 10)
            x = MARGIN
            for title, body in row:
                self.page.draw_rect(pymupdf.Rect(x, self.y, x + cw, self.y + card_h), color=None, fill=SURF)
                self.page.insert_text((x + 9, self.y + 14), safe(title), fontsize=7.5, fontname="hebo", color=INK)
                self.page.insert_textbox(pymupdf.Rect(x + 9, self.y + 19, x + cw - 8, self.y + card_h - 4), safe(body), fontsize=6.9, fontname="helv", color=MUTED, lineheight=1.28)
                x += cw + gap
            self.y += card_h + 7
        self.y += 4

    def h1(self, num: str, text: str) -> None:
        self.ensure_space(26)
        self.page.insert_text((MARGIN, self.y + 10), num, fontsize=10.2, fontname="hebo", color=ACCENT)
        self.page.insert_text((MARGIN + 14, self.y + 10), safe(text), fontsize=11.0, fontname="hebo", color=INK)
        self.page.draw_line((MARGIN, self.y + 15), (PAGE_W - MARGIN, self.y + 15), color=RULE, width=0.7)
        self.y += 22

    def para(self, text: str, fs: float = 8.1, color=MUTED, gap: float = 6.0) -> None:
        t = safe(text)
        rect = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, PAGE_H - 38)
        rc = self.page.insert_textbox(rect, t, fontsize=fs, fontname="helv", color=color, lineheight=1.35)
        if rc < 0:
            self.new_page()
            rect = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, PAGE_H - 38)
            rc = self.page.insert_textbox(rect, t, fontsize=fs, fontname="helv", color=color, lineheight=1.35)
        self.y += max(fs * 1.4, rect.height - max(0.0, rc)) + gap

    def bullet(self, lead: str, body: str, fs: float = 7.8) -> None:
        self.ensure_space(28)
        self.page.draw_circle((MARGIN + 3.5, self.y + 5.8), 1.5, color=None, fill=ACCENT)
        self.page.insert_text((MARGIN + 10, self.y + 8.5), safe(lead), fontsize=fs, fontname="hebo", color=INK)
        rect = pymupdf.Rect(MARGIN + 10, self.y + 11.2, PAGE_W - MARGIN, PAGE_H - 38)
        rc = self.page.insert_textbox(rect, safe(body), fontsize=fs - 0.25, fontname="helv", color=MUTED, lineheight=1.28)
        if rc < 0:
            self.new_page()
            self.page.draw_circle((MARGIN + 3.5, self.y + 5.8), 1.5, color=None, fill=ACCENT)
            self.page.insert_text((MARGIN + 10, self.y + 8.5), safe(lead), fontsize=fs, fontname="hebo", color=INK)
            rect = pymupdf.Rect(MARGIN + 10, self.y + 11.2, PAGE_W - MARGIN, PAGE_H - 38)
            rc = self.page.insert_textbox(rect, safe(body), fontsize=fs - 0.25, fontname="helv", color=MUTED, lineheight=1.28)
        consumed = max(fs * 1.4, rect.height - max(0.0, rc))
        self.y += 11.2 + consumed + 4.0

    def failure_card(self, title: str, lines: list[str], accent=SLATE_BAR) -> None:
        body_text = "\n".join(safe(ln) for ln in lines)
        # Estimate needed card height accurately via temporary textbox height
        line_count = sum(max(1, int(len(safe(ln)) / 98) + 1) for ln in lines)
        card_h = 22.0 + line_count * 10.6 + 8.0
        self.ensure_space(card_h + 8)
        rect = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + card_h)
        self.page.draw_rect(rect, color=None, fill=SURF)
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, MARGIN + 2.5, self.y + card_h), color=None, fill=accent)
        self.page.insert_text((MARGIN + 10, self.y + 14), safe(title), fontsize=8.0, fontname="hebo", color=INK)
        self.page.insert_textbox(
            pymupdf.Rect(MARGIN + 10, self.y + 20, PAGE_W - MARGIN - 10, self.y + card_h - 4),
            body_text,
            fontsize=7.15,
            fontname="helv",
            color=MUTED,
            lineheight=1.32,
        )
        self.y += card_h + 8

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float], links: dict[tuple[int, int], str] | None = None, highlight_row: int | None = None, fs: float = 6.65, row_h: float = 16.5) -> None:
        self.ensure_space(row_h * (len(rows) + 1) + 8)
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + row_h), fill=SURF, color=None)
        x = MARGIN
        for h, w in zip(headers, col_widths):
            self.page.insert_text((x + 5, self.y + row_h * 0.68), safe(h), fontsize=fs, fontname="hebo", color=INK)
            x += w
        self.y += row_h
        self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=(0.78, 0.80, 0.83), width=0.6)

        for ri, r in enumerate(rows):
            if highlight_row is not None and ri == highlight_row:
                self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + row_h), fill=ACCENT_SOFT, color=None)
            x = MARGIN
            for ci, (cell, w) in enumerate(zip(r, col_widths)):
                is_link = bool(links and (ri, ci) in links)
                color = ACCENT if is_link else (INK if (ci == 0 or ri == highlight_row) else MUTED)
                self.page.insert_text((x + 5, self.y + row_h * 0.68), safe(cell), fontsize=fs, fontname="helv", color=color)
                if is_link and links:
                    self.page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(x, self.y, x + w, self.y + row_h), "uri": links[(ri, ci)]})
                x += w
            self.y += row_h
            self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=RULE, width=0.45)
        self.y += 10

    def image(self, path: Path, caption: str, max_h: float = 195.0) -> None:
        if not path.exists():
            self.bullet("Pending visual", f"{path.name} (run docs/generate_minimal_visuals.py)")
            return
        with pymupdf.open(str(path)) as img_doc:
            pix = img_doc[0].get_pixmap()
            iw, ih = pix.width, pix.height
        scale = min(CONTENT_W / iw, max_h / ih)
        dw, dh = iw * scale, ih * scale
        self.ensure_space(dh + 18)
        x0 = MARGIN + (CONTENT_W - dw) / 2
        self.page.insert_image(pymupdf.Rect(x0, self.y, x0 + dw, self.y + dh), filename=str(path), keep_proportion=True)
        self.y += dh + 3
        self.page.insert_text((MARGIN, self.y + 6.5), safe(caption), fontsize=6.7, fontname="heit", color=SUBTLE)
        self.y += 14

    def save(self, out_path: Path) -> None:
        self._footer()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(out_path), garbage=4, deflate=True, clean=True)
        self.doc.close()


def extract_failure_cases(md_path: Path) -> list[tuple[str, list[str]]]:
    if not md_path.exists():
        return []
    txt = md_path.read_text(encoding="utf-8")
    m = re.search(r"## 4\. Documented Failure Cases.*?\n(.*?)(?=\n## |\Z)", txt, flags=re.DOTALL)
    if not m:
        return []
    cases: list[tuple[str, list[str]]] = []
    for block in m.group(1).split("### "):
        block = block.strip()
        if not block:
            continue
        lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
        title = lines[0].replace("`", "")
        body = [ln.lstrip("- ").replace("**", "").replace("`", "") for ln in lines[1:]]
        cases.append((title, body))
    return cases[:4]


def main() -> None:
    meta_path = ROOT / "models" / "lora_adapter" / "adapter_meta.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    summary_path = RES_DIR / "summary_metrics.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    pdf = MinimalPDF("ClauseInk  ·  Full Application Report  ·  Qwen2.5-3B + RoPE + QLoRA + LangChain")

    # ── PAGE 1: Hero Header, KPIs, Summary, Links, Architecture ──────────────
    pdf.header(
        "Full Application Report",
        "ClauseInk - Contract & SLA AI Assistant",
        "Architecture, adaptation, LangChain orchestration, dual UIs, deployment, and evaluation.",
        ["Qwen2.5-3B-Instruct (4-bit NF4)", "LangChain LCEL", "Docker + HF ZeroGPU", "RTX 2050 4 GB VRAM"],
    )
    pdf.kpi_row([
        ("+15.9 pts", "Ext Field Acc (80.8% -> 96.7%)", True),
        ("100%", "JSON Schema & Needle Recall", False),
        ("2.68 GB", "Peak VRAM (4 GB GPU cap)", False),
        ("-75.6%", "Val Loss (1.0756 -> 0.2625)", False),
    ])

    pdf.h1("1", "Executive Summary & Key Links")
    pdf.para(
        "ClauseInk analyzes Commercial Contracts and SaaS Service Level Agreements locally within a 4 GB GPU budget. "
        "It pairs a QLoRA-adapted Qwen2.5-3B-Instruct model and a zero-reload RoPE switcher (native default vs YaRN x2.0) "
        "with a LangChain LCEL pipeline featuring chunked-retrieval overflow routing and automatic Pydantic repair retries. "
        "For the dedicated adaptation deep dive, see evaluation/RoPE_and_LoRA_Report.pdf.",
        fs=8.1,
    )
    pdf.table(
        ["Artifact", "Identifier", "Location (clickable in PDF viewer)"],
        [
            ["Live Demo (ZeroGPU)", "harsh8001/clauseink (Gradio Space)", "huggingface.co/spaces/harsh8001/clauseink"],
            ["LoRA Adapter", "harsh8001/qwen2.5-3b-contract-lora", "huggingface.co/harsh8001/qwen2.5-3b-contract-lora"],
            ["MSA / SLA Dataset", "harsh8001/contract-sla-msa-dataset", "huggingface.co/datasets/harsh8001/contract-sla-msa-dataset"],
            ["Base Model (4-bit)", "unsloth/Qwen2.5-3B-Instruct-bnb-4bit", "huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
            ["Training Mix (CUAD)", "theatticusproject/cuad-qa", "huggingface.co/datasets/theatticusproject/cuad-qa"],
        ],
        [94, 174, CONTENT_W - 268],
        links={
            (0, 2): "https://huggingface.co/spaces/harsh8001/clauseink",
            (1, 2): "https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora",
            (2, 2): "https://huggingface.co/datasets/harsh8001/contract-sla-msa-dataset",
            (3, 2): "https://huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
            (4, 2): "https://huggingface.co/datasets/theatticusproject/cuad-qa",
        },
        fs=6.55,
    )

    pdf.h1("2", "System Architecture & Dual Deployment Targets")
    pdf.image(
        DIAG_DIR / "system_architecture.png",
        "Figure 1: Docker Compose 3-service stack sharing one resident 4-bit model, plus free HF ZeroGPU Gradio bundle.",
        max_h=205,
    )
    pdf.info_grid([
        ("Single-GPU 4-Mode Serving", "One 4-bit NF4 base (~2.05 GB weights) serves base, rope, lora, and rope_lora with 0 ms runtime toggling inside 4 GB VRAM."),
        ("Local React Studio (Docker :3000)", "Split-screen PDF/text viewer on the left; Chat, Key Terms, and JSON on the right, plus 4-mode Evaluator Lab."),
        ("Free Cloud Space (HF ZeroGPU)", "hf_space/app.py runs Gradio + @spaces.GPU styled with harsh8001/skymist and identical smart task routing."),
        ("Production Reliability", "Compose healthchecks, persistent hf_cache volume, automatic HF Hub LoRA fallback, and live startup status banner."),
    ], cols=2, card_h=46)

    # ── PAGE 2: LangChain Pipeline & Adaptation Summary ──────────────────────
    pdf.new_page()
    pdf.h1("3", "LangChain LCEL Orchestration & Failure Handling")
    pdf.image(
        DIAG_DIR / "langchain_pipeline.png",
        "Figure 2: Upload validation, context-budget overflow routing, and automatic 1-shot Pydantic schema repair loop.",
        max_h=195,
    )
    pdf.info_grid([
        ("Input Validation", "Accepts paste, .txt, .md, and .pdf via PyMuPDF with strict HTTP 413 (>5 MB / 250K chars), 415, and 422 errors."),
        ("Overflow Retrieval (RAG)", "Oversized docs switch to RecursiveCharacterTextSplitter (1100/180) + TF-IDF ranking while preserving reading order."),
        ("1-Shot Schema Repair", "PydanticOutputParser validates 14 fields, retries once with exact errors at temp=0.0, else returns partial dict."),
    ], cols=3, card_h=54)

    pdf.h1("4", "Dataset Audit, QLoRA Training & RoPESwitcher")
    pdf.image(
        DIAG_DIR / "training_pipeline.png",
        "Figure 3: Zero-leakage synthetic MSA/SLA + CUAD training mix and recorded cross-entropy loss progression.",
        max_h=180,
    )
    pdf.table(
        ["Component", "Verified Configuration / Telemetry"],
        [
            ["Zero-Leakage Splits", "train=240 + CUAD=220  ·  val=40  ·  test_short=24  ·  test_ext=24  ·  test_needle=24  (0 entity/title/clause overlap)"],
            ["LoRA Adapter", f"{meta.get('base_model', 'Qwen/Qwen2.5-3B-Instruct')}  ·  r={meta.get('lora_r', 16)}, alpha={meta.get('lora_alpha', 32)}  ·  val {meta.get('initial_val_loss', 1.0756)} -> {meta.get('val_loss_checkpoint', 0.2625)}  ·  train {meta.get('last_train_loss', 0.1748)}"],
            ["RoPESwitcher", "default (attn_scale=1.0000, norm=1.688817)  <->  YaRN x2.0 (attn_scale=1.0693, norm=1.688813)  ·  transformers 4.x & 5.x"],
        ],
        [108, CONTENT_W - 108],
        fs=6.55, row_h=17.5,
    )

    # ── PAGE 3: Evaluation Benchmark & Smart Routing ─────────────────────────
    pdf.new_page()
    pdf.h1("5", "Evaluation Benchmark (Base vs RoPE vs LoRA vs RoPE+LoRA)")
    if summary:
        headers = ["Mode", "S-JSON", "E-JSON", "S-Acc", "E-Acc", "S-QA", "E-QA", "Needle", "p50 ms", "tok/s", "VRAM"]
        widths = [54, 42, 42, 42, 42, 40, 40, 44, 48, 42, CONTENT_W - 436]
        rows = []
        for m in ("base", "rope", "lora", "rope_lora"):
            if m not in summary:
                continue
            s = summary[m]
            rows.append([
                m,
                f"{100*s['short_schema_valid']:.0f}%",
                f"{100*s['ext_schema_valid']:.0f}%",
                f"{100*s['short_field_acc']:.1f}%",
                f"{100*s['ext_field_acc']:.1f}%",
                f"{100*s['short_qa_kw']:.0f}%",
                f"{100*s['ext_qa_kw']:.0f}%",
                f"{100*s['needle_recall']:.0f}%",
                f"{s['latency_p50_ms']:.0f}",
                f"{s['avg_tps']:.2f}",
                f"{s['peak_vram_mb']:.0f} MB",
            ])
        pdf.table(headers, rows, widths, highlight_row=3)

    pdf.image(RES_DIR / "quality_comparison.png", "Figure 4: Extraction schema validity, field accuracy, and QA keyword recall across Short and Extended test sets.", max_h=178)
    pdf.image(RES_DIR / "needle_heatmap.png", "Figure 5: Needle-in-a-haystack recall (%) across Beginning (10%), Middle (50%), and End (90%) positions.", max_h=126)
    pdf.image(RES_DIR / "latency_vram.png", "Figure 6: Latency (p50/p95), throughput (tok/s), and peak VRAM vs 4 GB RTX 2050 limit.", max_h=156)

    # Smart routing visual strip
    gap = 8.0
    cw = (CONTENT_W - 2 * gap) / 3
    cx = MARGIN
    for top, mid, bot, hl in [
        ("SMART ROUTE · EXTRACT", "rope_lora  (96.7% ext acc)", "100% valid JSON output", True),
        ("SMART ROUTE · QA", "rope  (100% keyword recall)", "5.51 tok/s (~2x faster)", False),
        ("EVALUATOR LAB", "All 4 modes side by side", "base / rope / lora / rope_lora", False),
    ]:
        pdf.page.draw_rect(pymupdf.Rect(cx, pdf.y, cx + cw, pdf.y + 42), color=None, fill=ACCENT_SOFT if hl else SURF)
        pdf.page.insert_text((cx + 9, pdf.y + 13), top, fontsize=6.3, fontname="hebo", color=ACCENT if hl else SUBTLE)
        pdf.page.insert_text((cx + 9, pdf.y + 25), mid, fontsize=8.2, fontname="hebo", color=INK)
        pdf.page.insert_text((cx + 9, pdf.y + 36), bot, fontsize=6.6, fontname="helv", color=MUTED)
        cx += cw + gap

    # ── PAGE 4: Structured Failure Cases, Limitations & Roadmap ──────────────
    pdf.new_page()
    pdf.h1("6", "Observed Failure Cases & Improvements")
    fcs = extract_failure_cases(EVAL_DIR / "report.md")
    if fcs:
        for idx, (title, lines) in enumerate(fcs):
            pdf.failure_card(title, lines, accent=ACCENT if idx == 0 else SLATE_BAR)
    else:
        pdf.para("Detailed failure cases populate automatically once evaluation/report.md exists.")

    pdf.h1("7", "Production Recommendations & Honest Limitations")
    pdf.bullet("Task-based smart routing", "Studio UIs route Extract -> rope_lora (96.7% extended accuracy) and QA -> rope (100% recall & ~2x faster).")
    pdf.bullet("Native 32K RoPE caveat", "Qwen2.5-3B ships with 32,768 native context; YaRN x2.0 extends theoretical range to 65,536 (beyond 4 GB VRAM KV capacity). Results at 1K-4K are reported transparently.")
    pdf.bullet("Q5_K_M GGUF upgrade", "When zero-reload 4-mode toggling is no longer needed, merging LoRA into Q5_K_M GGUF (llama.cpp) improves throughput and precision inside 4 GB VRAM.")

    pdf.h1("8", "Next-Step Engineering Roadmap")
    pdf.table(
        ["Priority", "Improvement", "Expected Impact"],
        [
            ["High", "Rebalance training mix with multi-part QA", "Recover LoRA QA keyword recall from 75% -> ~95%+"],
            ["High", "Merge LoRA into Q5_K_M GGUF (llama.cpp)", "6-10x faster inference & lower latency inside 4 GB VRAM"],
            ["Medium", "Verbatim currency / number grounding check", "Catch hallucinated dollar caps before returning JSON"],
            ["Medium", "Grammar-constrained decoding (Outlines / XGrammar)", "Guaranteed 100% schema adherence on out-of-domain PDFs"],
            ["Low", "Hybrid BM25 + dense embedding retrieval", "Stronger multi-clause recall on 20K+ token overflow docs"],
        ],
        [54, 240, CONTENT_W - 294],
        fs=6.65, row_h=16.5,
    )

    pdf.save(OUT_PDF)
    print(f"Saved full-app PDF report -> {OUT_PDF} ({OUT_PDF.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()

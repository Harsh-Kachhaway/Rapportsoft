"""Build the minimal, editorial 3-page PDF report for RoPE Scaling & QLoRA Adaptation.

Output: evaluation/RoPE_and_LoRA_Report.pdf
Style : Flat white canvas, charcoal ink, soft gray dividers, single muted sage-teal accent.
        Zero gradients, zero box borders, pure vector bullets, zero missing glyphs, clickable links.
"""

from __future__ import annotations

import json
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = ROOT / "docs" / "diagrams"
EVAL_DIR = ROOT / "evaluation"
RES_DIR = EVAL_DIR / "results"
META_PATH = ROOT / "models" / "lora_adapter" / "adapter_meta.json"
SUMMARY_PATH = RES_DIR / "summary_metrics.json"
OUT_PDF = EVAL_DIR / "RoPE_and_LoRA_Report.pdf"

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
        # Crisp thin left accent bar beside title block
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y + 2, MARGIN + 3.0, self.y + 46), color=None, fill=ACCENT)
        self.page.insert_text((MARGIN + 11, self.y + 9), safe(eyebrow).upper(), fontsize=7.0, fontname="hebo", color=ACCENT)
        self.page.insert_text((MARGIN + 11, self.y + 28), safe(title), fontsize=19.0, fontname="hebo", color=INK)
        self.page.insert_text((MARGIN + 11, self.y + 43), safe(subtitle), fontsize=8.4, fontname="helv", color=MUTED)
        self.y += 54
        strip = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + 20)
        self.page.draw_rect(strip, color=None, fill=SURF)
        self.page.insert_text((MARGIN + 8, self.y + 13), safe("   ·   ".join(chips)), fontsize=7.1, fontname="helv", color=MUTED)
        self.y += 28

    def kpi_row(self, items: list[tuple[str, str, bool]]) -> None:
        gap = 8.0
        cw = (CONTENT_W - gap * (len(items) - 1)) / len(items)
        ch = 44.0
        x = MARGIN
        for val, label, highlight in items:
            bg = ACCENT_SOFT if highlight else SURF
            vc = ACCENT if highlight else INK
            self.page.draw_rect(pymupdf.Rect(x, self.y, x + cw, self.y + ch), color=None, fill=bg)
            self.page.insert_text((x + 10, self.y + 21), safe(val), fontsize=14.0, fontname="hebo", color=vc)
            self.page.insert_text((x + 10, self.y + 34), safe(label), fontsize=6.6, fontname="helv", color=MUTED)
            x += cw + gap
        self.y += ch + 14

    def h1(self, num: str, text: str) -> None:
        self.ensure_space(26)
        self.page.insert_text((MARGIN, self.y + 10), num, fontsize=10.2, fontname="hebo", color=ACCENT)
        self.page.insert_text((MARGIN + 14, self.y + 10), safe(text), fontsize=11.0, fontname="hebo", color=INK)
        self.page.draw_line((MARGIN, self.y + 15), (PAGE_W - MARGIN, self.y + 15), color=RULE, width=0.7)
        self.y += 22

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

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float], links: dict[tuple[int, int], str] | None = None, highlight_row: int | None = None, fs: float = 6.75, row_h: float = 16.5) -> None:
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
                txt = safe(cell)
                is_link = bool(links and (ri, ci) in links)
                color = ACCENT if is_link else (INK if (ci == 0 or ri == highlight_row) else MUTED)
                self.page.insert_text((x + 5, self.y + row_h * 0.68), txt, fontsize=fs, fontname="helv", color=color)
                if is_link and links:
                    self.page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(x, self.y, x + w, self.y + row_h), "uri": links[(ri, ci)]})
                x += w
            self.y += row_h
            self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=RULE, width=0.45)
        self.y += 9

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


def main() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}

    pdf = MinimalPDF("ClauseInk  ·  RoPE Scaling & QLoRA Adaptation Report  ·  Qwen2.5-3B-Instruct")

    # ── PAGE 1: Header, KPI Strip, Links & Adaptation Workflow ───────────────
    pdf.header(
        "Technical Adaptation Report",
        "RoPE Scaling & QLoRA Fine-Tuning",
        "Model adaptation layer powering ClauseInk: zero-reload runtime RoPE switching and 4-bit QLoRA.",
        ["Qwen2.5-3B-Instruct (4-bit NF4)", "LoRA r=16 / alpha=32", "RoPE YaRN x2.0", "Colab T4 -> RTX 2050 4 GB"],
    )
    pdf.kpi_row([
        ("+15.9 pts", "Ext Field Acc (80.8% -> 96.7%)", True),
        ("-75.6%", "Val Loss (1.0756 -> 0.2625)", False),
        ("114.25 MB", "Unmerged LoRA Adapter", False),
        ("0 ms", "4-Mode Runtime Toggle", False),
    ])

    pdf.h1("1", "Links & Published Artifacts")
    link_rows = [
        ["Live Demo (ZeroGPU)", "harsh8001/clauseink (Gradio Space)", "huggingface.co/spaces/harsh8001/clauseink"],
        ["Trained LoRA Adapter", "harsh8001/qwen2.5-3b-contract-lora", "huggingface.co/harsh8001/qwen2.5-3b-contract-lora"],
        ["MSA / SLA Dataset", "harsh8001/contract-sla-msa-dataset", "huggingface.co/datasets/harsh8001/contract-sla-msa-dataset"],
        ["4-bit Base (Serving)", "unsloth/Qwen2.5-3B-Instruct-bnb-4bit", "huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
        ["Base Model (Training)", "Qwen/Qwen2.5-3B-Instruct", "huggingface.co/Qwen/Qwen2.5-3B-Instruct"],
        ["Public Legal QA (CUAD)", "theatticusproject/cuad-qa", "huggingface.co/datasets/theatticusproject/cuad-qa"],
        ["RoPE Paper (2021)", "RoFormer: Rotary Position Embedding", "arxiv.org/abs/2104.09864"],
        ["YaRN Paper (2023)", "Efficient Context Window Extension", "arxiv.org/abs/2309.00071"],
        ["QLoRA Paper (2023)", "4-bit NF4 Quantized LoRA", "arxiv.org/abs/2305.14314"],
        ["Training & Switcher", "train_lora_colab.ipynb · rope_utils.py", "notebooks/ & services/model_server/ (local repo)"],
    ]
    link_map = {
        (0, 2): "https://huggingface.co/spaces/harsh8001/clauseink",
        (1, 2): "https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora",
        (2, 2): "https://huggingface.co/datasets/harsh8001/contract-sla-msa-dataset",
        (3, 2): "https://huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        (4, 2): "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
        (5, 2): "https://huggingface.co/datasets/theatticusproject/cuad-qa",
        (6, 2): "https://arxiv.org/abs/2104.09864",
        (7, 2): "https://arxiv.org/abs/2309.00071",
        (8, 2): "https://arxiv.org/abs/2305.14314",
    }
    pdf.table(["Resource", "Identifier", "Link (clickable in PDF viewer)"], link_rows, [102, 168, CONTENT_W - 270], links=link_map, fs=6.55)

    pdf.h1("2", "Adaptation Workflow (Training to Zero-Reload Serving)")
    pdf.image(
        DIAG_DIR / "rope_lora_workflow.png",
        "Figure 1: QLoRA training on Colab T4 and instant 4-mode runtime toggling on one resident 4-bit base model.",
        max_h=215,
    )
    pdf.bullet("Zero weight duplication", "All four modes (base, rope, lora, rope_lora) share one ~2.05 GB 4-bit NF4 checkpoint inside 4 GB VRAM.")
    pdf.bullet("Auto adapter resolution", "Docker mounts ./models/lora_adapter locally; if missing, model-server auto-pulls from Hugging Face Hub via snapshot_download().")
    pdf.bullet("Unmerged FP16 adapter", "Keeps LoRA weights outside 4-bit quantization to prevent double-quantization loss and allow instant disable_adapter() toggling.")

    # ── PAGE 2: Dataset, QLoRA Recipe & RoPE Mechanics (all balanced!) ───────
    pdf.new_page()
    pdf.h1("3", "Zero-Leakage Dataset & QLoRA Training Recipe")
    pdf.table(
        ["Split", "Count", "Composition", "Audit Status"],
        [
            ["train.jsonl", "240", "140 extraction + 100 multi-clause QA", "0 entity / title / clause overlap"],
            ["CUAD real QA", "220", "Public commercial clauses (<=3.8K chars)", "Window centered on answer span"],
            ["val.jsonl", "40", "24 extraction + 16 QA", "Disjoint held-out validation"],
            ["test_short / ext", "48", "24 short (0.8-1.3K) + 24 ext (2.3-3.5K)", "100% Pydantic & grounding pass"],
            ["test_needle", "24", "1K-3.8K x Beg (10%), Mid (50%), End (90%)", "Exact position offsets verified"],
        ],
        [86, 38, 214, CONTENT_W - 338],
        fs=6.55, row_h=15.5,
    )
    pdf.table(
        ["QLoRA Setting", "Value", "Engineering Reason"],
        [
            ["Quantization", "4-bit NF4 double-quant (bnb)", "Fits model + 4K KV cache inside 4 GB VRAM"],
            ["Rank / Alpha / Drop", "r=16 · alpha=32 · dropout=0.05", "Strong JSON capacity without overfitting"],
            ["Target Modules", "q, k, v, o, gate, up, down proj", "Full attn + MLP across all 36 blocks"],
            ["Loss Masking", "Assistant-only cross-entropy", "Gradients focus on JSON & answers only"],
            ["Optimizer Steps", "46 (15 init + 31 length-sorted)", "Colab T4 · saved unmerged (PEFT 0.22.0)"],
            ["Recorded Loss", f"{meta.get('initial_val_loss', 1.0756)} -> {meta.get('val_loss_checkpoint', 0.2625)} val | {meta.get('last_train_loss', 0.1748)} train", "-75.6% validation loss vs base model"],
        ],
        [98, 198, CONTENT_W - 296],
        highlight_row=5, fs=6.55, row_h=15.5,
    )
    pdf.image(
        DIAG_DIR / "lora_training_loss.png",
        "Figure 2: Recorded cross-entropy loss progression from initial Qwen2.5-3B base checkpoint to optimizer step 46.",
        max_h=142,
    )

    pdf.h1("4", "RoPE Scaling Mechanics (RoPESwitcher)")
    pdf.table(
        ["Telemetry Field", "Native (default / No-RoPE)", "Scaled (YaRN x2.0)"],
        [
            ["rope_type / factor", "default  ·  1.0x", "yarn  ·  2.0x"],
            ["attention_scaling", "1.0000", "1.0693  (0.1 * ln(2) + 1)"],
            ["inv_freq L2 norm", "1.688817", "1.688813"],
            ["max_position_embeddings", "32,768 (native)", "65,536 (theoretical)"],
            ["transformers compat", "4.x rope_scaling & 5.x rope_parameters", "Bit-for-bit restore after each call"],
        ],
        [142, 188, CONTENT_W - 330],
        fs=6.55, row_h=15.5,
    )
    pdf.image(
        DIAG_DIR / "rope_frequency_comparison.png",
        "Figure 3: Exact Qwen2.5-3B rotary inverse frequencies (head_dim=128, theta=1e6): high frequencies stay intact; low frequencies stretch 2x.",
        max_h=168,
    )

    # ── PAGE 3: Controlled 4-Mode Ablation & Smart Routing ───────────────────
    pdf.new_page()
    pdf.h1("5", "Controlled 4-Mode Ablation Results (RTX 2050 4 GB)")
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

    pdf.image(
        RES_DIR / "quality_comparison.png",
        "Figure 4: Held-out extraction accuracy jumps +15.9 pts with QLoRA on extended contracts; QA recall favors native/RoPE base.",
        max_h=190,
    )
    pdf.image(
        RES_DIR / "latency_vram.png",
        "Figure 5: Unmerged runtime PEFT adds matmul overhead (6.15 -> 2.73-2.99 tok/s) with only +177 MB extra VRAM.",
        max_h=168,
    )

    pdf.h1("6", "Honest Findings, Tradeoffs & Smart Routing")
    pdf.bullet("Extraction gain", "QLoRA lifted extended-context field accuracy from 80.8% -> 96.7% (+15.9 pts) and short from 83.3% -> 93.3% (+10.0 pts) with 100% valid JSON.")
    pdf.bullet("RoPE honesty", "Qwen2.5-3B already supports 32K natively. At 1K-4K, YaRN x2.0 nudged base extended accuracy 80.8% -> 83.3% (+2.5 pts) at zero extra VRAM (2,503 MB).")
    pdf.bullet("QA early-EOS regression", "Short single-span CUAD training samples caused LoRA to stop early on 2-part questions (100% -> 75% keyword recall). Fix: rebalance training mix with multi-part QA.")
    pdf.bullet("Unmerged PEFT latency", "Running separate A/B matrices in eager bitsandbytes halved throughput. Fix: merge LoRA into Q5_K_M GGUF for single-model production serving.")
    pdf.bullet("Deployed smart routing", "Both ClauseInk UIs automatically route Extract -> rope_lora (96.7% accuracy) and QA -> rope (100% recall, ~2x faster), while keeping all 4 modes open in Evaluator Lab.")

    # Compact visual routing bar
    pdf.y += 6
    gap = 10.0
    cw = (CONTENT_W - 2 * gap) / 3
    cards = [
        ("EXTRACT TASK", "rope_lora  (96.7% ext acc)", "100% valid JSON schema", True),
        ("QA / CHAT TASK", "rope  (100% recall)", "5.51 tok/s (~2x faster)", False),
        ("EVALUATOR LAB", "All 4 modes side by side", "base / rope / lora / rope_lora", False),
    ]
    cx = MARGIN
    for top, mid, bot, hl in cards:
        pdf.page.draw_rect(pymupdf.Rect(cx, pdf.y, cx + cw, pdf.y + 44), color=None, fill=ACCENT_SOFT if hl else SURF)
        pdf.page.insert_text((cx + 9, pdf.y + 13), top, fontsize=6.4, fontname="hebo", color=ACCENT if hl else SUBTLE)
        pdf.page.insert_text((cx + 9, pdf.y + 26), mid, fontsize=8.4, fontname="hebo", color=INK)
        pdf.page.insert_text((cx + 9, pdf.y + 38), bot, fontsize=6.7, fontname="helv", color=MUTED)
        cx += cw + gap

    pdf.save(OUT_PDF)
    print(f"Saved RoPE & LoRA PDF report -> {OUT_PDF} ({OUT_PDF.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()

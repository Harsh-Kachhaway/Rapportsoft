"""Build the dedicated minimal editorial PDF report for RoPE Scaling & QLoRA Adaptation.

Output: evaluation/RoPE_and_LoRA_Report.pdf
Style : Flat white canvas, charcoal ink, soft gray dividers, single muted sage-teal accent.
        Zero gradients, zero outer borders, clickable hyperlinks to HF Hub & papers.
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
MARGIN = 40.0
CONTENT_W = PAGE_W - 2 * MARGIN

INK = (0.09, 0.10, 0.11)
MUTED = (0.37, 0.40, 0.44)
SUBTLE = (0.58, 0.62, 0.66)
RULE = (0.89, 0.90, 0.92)
SURF = (0.96, 0.965, 0.97)
ACCENT = (0.12, 0.43, 0.36)       # muted sage-teal #1F6E5D
ACCENT_SOFT = (0.918, 0.949, 0.941)


class MinimalPDF:
    def __init__(self, footer_left: str) -> None:
        self.doc = pymupdf.open()
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.y = MARGIN
        self.page_num = 1
        self.footer_left = footer_left

    def _footer(self) -> None:
        self.page.draw_line((MARGIN, PAGE_H - 30), (PAGE_W - MARGIN, PAGE_H - 30), color=RULE, width=0.6)
        self.page.insert_text((MARGIN, PAGE_H - 18), self.footer_left, fontsize=7.0, fontname="helv", color=SUBTLE)
        self.page.insert_text((PAGE_W - MARGIN - 34, PAGE_H - 18), f"Page {self.page_num}", fontsize=7.0, fontname="helv", color=SUBTLE)

    def new_page(self) -> None:
        self._footer()
        self.page = self.doc.new_page(width=PAGE_W, height=PAGE_H)
        self.page_num += 1
        self.y = MARGIN

    def ensure_space(self, needed: float) -> None:
        if self.y + needed > PAGE_H - 42:
            self.new_page()

    def header(self, eyebrow: str, title: str, subtitle: str, chips: list[str]) -> None:
        self.page.insert_text((MARGIN, self.y + 8), eyebrow.upper(), fontsize=7.2, fontname="hebo", color=ACCENT)
        self.y += 18
        self.page.insert_text((MARGIN, self.y + 18), title, fontsize=19.5, fontname="hebo", color=INK)
        self.y += 28
        self.para(subtitle, fs=9.2, color=MUTED, gap=6)
        # Flat subtle metadata strip (no border, no gradient)
        strip = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + 22)
        self.page.draw_rect(strip, color=None, fill=SURF)
        self.page.insert_text((MARGIN + 8, self.y + 14), "   ·   ".join(chips), fontsize=7.4, fontname="helv", color=MUTED)
        self.y += 32

    def h1(self, num: str, text: str) -> None:
        self.ensure_space(30)
        self.page.insert_text((MARGIN, self.y + 11), f"{num}  ", fontsize=11.0, fontname="hebo", color=ACCENT)
        self.page.insert_text((MARGIN + 18, self.y + 11), text, fontsize=11.5, fontname="hebo", color=INK)
        self.page.draw_line((MARGIN, self.y + 17), (PAGE_W - MARGIN, self.y + 17), color=RULE, width=0.7)
        self.y += 25

    def para(self, text: str, fs: float = 8.6, color=MUTED, gap: float = 5.0) -> None:
        self.ensure_space(fs * 2.2)
        rect = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, PAGE_H - 42)
        rc = self.page.insert_textbox(rect, text, fontsize=fs, fontname="helv", color=color, lineheight=1.35)
        if rc < 0:
            self.new_page()
            rect = pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, PAGE_H - 42)
            rc = self.page.insert_textbox(rect, text, fontsize=fs, fontname="helv", color=color, lineheight=1.35)
        consumed = max(fs * 1.45, rect.height - max(0.0, rc))
        self.y += consumed + gap

    def bullet(self, lead: str, body: str, fs: float = 8.2) -> None:
        self.ensure_space(fs * 2.2)
        text = f"•  {lead}: {body}"
        rect = pymupdf.Rect(MARGIN + 2, self.y, PAGE_W - MARGIN, PAGE_H - 42)
        rc = self.page.insert_textbox(rect, text, fontsize=fs, fontname="helv", color=MUTED, lineheight=1.32)
        if rc < 0:
            self.new_page()
            rect = pymupdf.Rect(MARGIN + 2, self.y, PAGE_W - MARGIN, PAGE_H - 42)
            rc = self.page.insert_textbox(rect, text, fontsize=fs, fontname="helv", color=MUTED, lineheight=1.32)
        self.y += max(fs * 1.45, rect.height - max(0.0, rc)) + 3.0

    def table(self, headers: list[str], rows: list[list[str]], col_widths: list[float], links: dict[tuple[int, int], str] | None = None, highlight_row: int | None = None) -> None:
        row_h = 17.5
        self.ensure_space(row_h * (len(rows) + 1) + 10)
        # Clean header row (soft flat fill, zero box borders)
        self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + row_h), fill=SURF, color=None)
        x = MARGIN
        for h, w in zip(headers, col_widths):
            self.page.insert_text((x + 5, self.y + 12), h, fontsize=7.0, fontname="hebo", color=INK)
            x += w
        self.y += row_h
        self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=(0.78, 0.80, 0.83), width=0.6)

        for ri, r in enumerate(rows):
            if highlight_row is not None and ri == highlight_row:
                self.page.draw_rect(pymupdf.Rect(MARGIN, self.y, PAGE_W - MARGIN, self.y + row_h), fill=ACCENT_SOFT, color=None)
            x = MARGIN
            for ci, (cell, w) in enumerate(zip(r, col_widths)):
                max_ch = max(10, int((w - 6) / 3.95))
                txt = str(cell)
                if len(txt) > max_ch:
                    txt = txt[: max_ch - 1] + "…"
                is_link = bool(links and (ri, ci) in links)
                color = ACCENT if is_link else (INK if (ci == 0 or ri == highlight_row) else MUTED)
                self.page.insert_text((x + 5, self.y + 12), txt, fontsize=7.0, fontname="helv", color=color)
                if is_link and links:
                    link_rect = pymupdf.Rect(x, self.y, x + w, self.y + row_h)
                    self.page.insert_link({"kind": pymupdf.LINK_URI, "from": link_rect, "uri": links[(ri, ci)]})
                x += w
            self.y += row_h
            self.page.draw_line((MARGIN, self.y), (PAGE_W - MARGIN, self.y), color=RULE, width=0.45)
        self.y += 10

    def image(self, path: Path, caption: str, max_h: float = 220.0) -> None:
        if not path.exists():
            self.para(f"[Pending image: {path.name} — run docs/generate_minimal_visuals.py]", fs=8.0, color=SUBTLE)
            return
        with pymupdf.open(str(path)) as img_doc:
            pix = img_doc[0].get_pixmap()
            iw, ih = pix.width, pix.height
        scale = min(CONTENT_W / iw, max_h / ih)
        dw, dh = iw * scale, ih * scale
        self.ensure_space(dh + 22)
        x0 = MARGIN + (CONTENT_W - dw) / 2
        rect = pymupdf.Rect(x0, self.y, x0 + dw, self.y + dh)
        # Zero outer border around image
        self.page.insert_image(rect, filename=str(path), keep_proportion=True)
        self.y += dh + 4
        self.page.insert_text((MARGIN, self.y + 7), caption, fontsize=7.0, fontname="heit", color=SUBTLE)
        self.y += 17

    def save(self, out_path: Path) -> None:
        self._footer()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        self.doc.save(str(out_path), garbage=4, deflate=True, clean=True)
        self.doc.close()


def main() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8")) if SUMMARY_PATH.exists() else {}

    pdf = MinimalPDF("ClauseInk  ·  RoPE Scaling & QLoRA Adaptation Report  ·  Qwen2.5-3B-Instruct")

    # ── PAGE 1: Header, Links, Workflow ──────────────────────────────────────
    pdf.header(
        "Technical Adaptation Report",
        "RoPE Scaling & QLoRA Fine-Tuning",
        "A focused report on the model adaptation layer powering ClauseInk: zero-reload runtime RoPE switching "
        "(native default vs YaRN ×2.0) and a 4-bit QLoRA adapter trained on zero-leakage MSA/SLA + CUAD contracts.",
        ["Base: Qwen2.5-3B-Instruct (4-bit NF4)", "LoRA: r=16, alpha=32", "RoPE: YaRN ×2.0", "GPU: T4 (train) / RTX 2050 4 GB (eval)"],
    )

    pdf.h1("1", "Links & Published Artifacts")
    link_rows = [
        ["Trained LoRA Adapter", "harsh8001/qwen2.5-3b-contract-lora", "huggingface.co/harsh8001/qwen2.5-3b-contract-lora"],
        ["MSA / SLA Dataset", "harsh8001/contract-sla-msa-dataset", "huggingface.co/datasets/harsh8001/contract-sla-msa-dataset"],
        ["4-bit Base (Serving)", "unsloth/Qwen2.5-3B-Instruct-bnb-4bit", "huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit"],
        ["Base Model (Training)", "Qwen/Qwen2.5-3B-Instruct", "huggingface.co/Qwen/Qwen2.5-3B-Instruct"],
        ["Public Legal QA (CUAD)", "theatticusproject/cuad-qa", "huggingface.co/datasets/theatticusproject/cuad-qa"],
        ["RoPE Paper (2021)", "RoFormer: Rotary Position Embedding", "arxiv.org/abs/2104.09864"],
        ["YaRN Paper (2023)", "Efficient Context Window Extension", "arxiv.org/abs/2309.00071"],
        ["LoRA / QLoRA Papers", "Low-Rank Adaptation & 4-bit NF4", "arxiv.org/abs/2305.14314"],
        ["Notebook & Switcher", "train_lora_colab.ipynb · rope_utils.py", "Local repository (notebooks/ & services/model_server/)"],
    ]
    link_map = {
        (0, 2): "https://huggingface.co/harsh8001/qwen2.5-3b-contract-lora",
        (1, 2): "https://huggingface.co/datasets/harsh8001/contract-sla-msa-dataset",
        (2, 2): "https://huggingface.co/unsloth/Qwen2.5-3B-Instruct-bnb-4bit",
        (3, 2): "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct",
        (4, 2): "https://huggingface.co/datasets/theatticusproject/cuad-qa",
        (5, 2): "https://arxiv.org/abs/2104.09864",
        (6, 2): "https://arxiv.org/abs/2309.00071",
        (7, 2): "https://arxiv.org/abs/2305.14314",
    }
    pdf.table(["Resource", "Identifier", "Link (clickable in PDF viewer)"], link_rows, [118, 178, CONTENT_W - 296], links=link_map)

    pdf.h1("2", "Adaptation Workflow (Training to Zero-Reload Serving)")
    pdf.image(
        DIAG_DIR / "rope_lora_workflow.png",
        "Figure 1: End-to-end QLoRA training on Colab T4 and instant 4-mode runtime toggling on one resident 4-bit base model.",
        max_h=215,
    )
    pdf.bullet("Zero weight duplication", "All four modes (base, rope, lora, rope_lora) share one ~2.05 GB 4-bit NF4 checkpoint inside 4 GB VRAM.")
    pdf.bullet("Automatic adapter fallback", "Docker mounts ./models/lora_adapter locally; if missing, model-server auto-pulls harsh8001/qwen2.5-3b-contract-lora via snapshot_download().")

    # ── PAGE 2: Dataset, QLoRA Recipe & RoPE Mechanics ───────────────────────
    pdf.new_page()
    pdf.h1("3", "Zero-Leakage Dataset & QLoRA Training Recipe")
    pdf.table(
        ["Split", "Count", "Composition", "Audit Status"],
        [
            ["train.jsonl", "240", "140 extraction + 100 multi-clause QA", "0 entity / title / clause overlap"],
            ["CUAD real QA", "220", "Public commercial clauses (<=3.8K chars)", "Window centered on answer span"],
            ["val.jsonl", "40", "24 extraction + 16 QA", "Disjoint held-out validation"],
            ["test_short / ext", "48", "24 short (0.8–1.3K) + 24 ext (2.3–3.5K)", "100% Pydantic & grounding pass"],
            ["test_needle", "24", "1K/2K/3K/3.8K × Beg (10%), Mid (50%), End (90%)", "Exact position offsets verified"],
        ],
        [92, 42, 210, CONTENT_W - 344],
    )
    pdf.table(
        ["QLoRA Setting", "Value", "Engineering Reason"],
        [
            ["Quantization", "4-bit NF4 double-quant (bitsandbytes)", "Fits Qwen2.5-3B + 4K KV cache inside 4 GB RTX 2050"],
            ["Rank / Alpha / Dropout", "r=16 · alpha=32 · dropout=0.05", "Balanced capacity for 14-field JSON without overfitting"],
            ["Target Modules", "q, k, v, o, gate, up, down proj", "Full attention + MLP adaptation across all 36 blocks"],
            ["Loss Masking", "Assistant-only cross-entropy (-100 prompt)", "Focuses gradients on structured JSON & answer tokens"],
            ["Optimizer Steps", "46 (15 initial + 31 length-sorted)", "Colab T4; saved unmerged (114.25 MB, PEFT 0.22.0)"],
            ["Loss Drop", f"{meta.get('initial_val_loss', 1.0756)} → {meta.get('val_loss_checkpoint', 0.2625)} val  |  {meta.get('last_train_loss', 0.1748)} train", "−75.6% validation loss vs base checkpoint"],
        ],
        [118, 186, CONTENT_W - 304],
        highlight_row=5,
    )
    pdf.image(
        DIAG_DIR / "lora_training_loss.png",
        "Figure 2: Recorded cross-entropy loss progression from initial Qwen2.5-3B base checkpoint to step 46.",
        max_h=175,
    )

    pdf.h1("4", "RoPE Scaling Mechanics (RoPESwitcher)")
    pdf.table(
        ["Telemetry Field", "Native (default / No-RoPE)", "Scaled (YaRN ×2.0)"],
        [
            ["rope_type / factor", "default  ·  1.0×", "yarn  ·  2.0×"],
            ["attention_scaling", "1.0000", "1.0693  (0.1·ln(2) + 1)"],
            ["inv_freq L2 norm", "1.688817", "1.688813"],
            ["max_position_embeddings", "32,768 (native)", "65,536 (theoretical)"],
            ["transformers compat", "4.x rope_scaling & 5.x rope_parameters", "Bit-for-bit restore after each call"],
        ],
        [145, 185, CONTENT_W - 330],
    )
    pdf.image(
        DIAG_DIR / "rope_frequency_comparison.png",
        "Figure 3: Exact Qwen2.5-3B rotary inverse frequencies (head_dim=128, theta=1e6): high frequencies stay intact; low frequencies stretch 2×.",
        max_h=175,
    )

    # ── PAGE 3: 4-Mode Ablation, Charts & Smart Routing ──────────────────────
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
        "Figure 5: Unmerged runtime PEFT adds matmul overhead (6.15 → 2.73–2.99 tok/s) with only +177 MB extra VRAM.",
        max_h=170,
    )

    pdf.h1("6", "Honest Findings, Tradeoffs & Smart Routing")
    pdf.bullet("Extraction gain", "QLoRA lifted extended-context field accuracy from 80.8% → 96.7% (+15.9 pts) and short from 83.3% → 93.3% (+10.0 pts) with 100% valid JSON.")
    pdf.bullet("RoPE honesty", "Qwen2.5-3B already supports 32K natively. At 1K–4K, YaRN ×2.0 nudged base extended accuracy 80.8% → 83.3% (+2.5 pts) at zero extra VRAM (2,503 MB).")
    pdf.bullet("QA early-EOS regression", "Short single-span CUAD training samples caused LoRA to stop early on 2-part questions (100% → 75% keyword recall). Fix: rebalance training mix with multi-part QA.")
    pdf.bullet("Unmerged PEFT latency", "Running separate A/B matrices in eager bitsandbytes halved throughput. Fix: merge LoRA into Q5_K_M GGUF for single-model production serving.")
    pdf.bullet("Deployed smart routing", "Both ClauseInk UIs automatically route Extract → rope_lora (96.7% accuracy) and QA → rope (100% recall, ~2× faster), while keeping all 4 modes open in Evaluator Lab.")

    pdf.save(OUT_PDF)
    print(f"Saved RoPE & LoRA PDF report -> {OUT_PDF} ({OUT_PDF.stat().st_size/1024:.1f} KB)")


if __name__ == "__main__":
    main()

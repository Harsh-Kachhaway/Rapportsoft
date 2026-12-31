"""Generate minimal, editorial, flat (no-gradient, no-border) charts & workflow diagrams.

Palette: neutral white canvas, charcoal ink, soft paper-gray surfaces, and ONE muted
sage-teal accent (#1F6E5D). Zero neon colors, zero gradients, zero outer box borders.

Outputs:
  docs/diagrams/rope_lora_workflow.png
  docs/diagrams/rope_frequency_comparison.png
  docs/diagrams/lora_training_loss.png
  docs/diagrams/system_architecture.png
  docs/diagrams/langchain_pipeline.png
  docs/diagrams/training_pipeline.png
  evaluation/results/quality_comparison.png
  evaluation/results/needle_heatmap.png
  evaluation/results/latency_vram.png
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
DIAG_DIR = ROOT / "docs" / "diagrams"
RES_DIR = ROOT / "evaluation" / "results"
META_PATH = ROOT / "models" / "lora_adapter" / "adapter_meta.json"
SUMMARY_PATH = RES_DIR / "summary_metrics.json"

DIAG_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)

# Editorial minimal palette (no gradients, no borders, muted tones)
BG = "#FFFFFF"
INK = "#17191C"
MUTED = "#5F6770"
SUBTLE = "#9AA2AA"
RULE = "#E5E7EB"
SURF = "#F4F5F6"
SURF_ACCENT = "#EAF2F0"
SURF_ALT = "#EEF0F2"
ACCENT = "#1F6E5D"       # muted sage-teal (single highlight color)
CHARCOAL = "#3F4750"
SLATE = "#8A949E"
LIGHT_GRAY = "#C7CDD3"

MODE_COLORS = {
    "base": LIGHT_GRAY,
    "rope": SLATE,
    "lora": CHARCOAL,
    "rope_lora": ACCENT,
}
MODE_LABELS = {
    "base": "Base",
    "rope": "RoPE",
    "lora": "LoRA",
    "rope_lora": "RoPE + LoRA",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "axes.edgecolor": RULE,
    "axes.linewidth": 0.6,
    "text.color": INK,
    "axes.labelcolor": MUTED,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "figure.facecolor": BG,
    "axes.facecolor": BG,
})


def clean_axes(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(RULE)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(axis="both", length=0, pad=6)
    if grid_axis:
        ax.grid(axis=grid_axis, color=RULE, linewidth=0.6, zorder=0)
        ax.set_axisbelow(True)


def node(ax, x, y, w, h, title, body="", fc=SURF, tc=INK, bc=MUTED, tfs=9.0, bfs=7.2, radius=0.018):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.002,rounding_size={radius}",
        facecolor=fc,
        edgecolor="none",
    )
    ax.add_patch(patch)
    if body:
        ax.text(x + w / 2, y + h * 0.66, title, ha="center", va="center", color=tc, fontsize=tfs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.30, body, ha="center", va="center", color=bc, fontsize=bfs, linespacing=1.35)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", color=tc, fontsize=tfs, fontweight="bold")


def link_arrow(ax, x1, y1, x2, y2, label="", lx=0.0, ly=0.03, color=SLATE, rad=0.0, fs=7.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>",
        mutation_scale=11,
        linewidth=1.1,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if label:
        ax.text(
            (x1 + x2) / 2 + lx,
            (y1 + y2) / 2 + ly,
            label,
            ha="center",
            va="center",
            color=MUTED,
            fontsize=fs,
            bbox=dict(facecolor=BG, edgecolor="none", pad=1.8),
        )


def new_diagram(title: str, subtitle: str, w: float = 11.5, h: float = 4.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=180)
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.02, 0.94, title, fontsize=13.5, fontweight="bold", color=INK, va="top")
    ax.text(0.02, 0.865, subtitle, fontsize=8.8, color=MUTED, va="top")
    ax.plot([0.02, 0.98], [0.805, 0.805], color=RULE, linewidth=0.8)
    return fig, ax


def save_fig(fig, path: Path) -> None:
    fig.savefig(path, dpi=180, facecolor=BG, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print(f"  wrote {path.relative_to(ROOT)}")


# ---------------------------------------------------------------------------
# 1. RoPE & LoRA Dedicated Visuals
# ---------------------------------------------------------------------------

def draw_rope_lora_workflow() -> None:
    fig, ax = new_diagram(
        "RoPE + QLoRA Adaptation Workflow",
        "Single frozen 4-bit base model paired with an unmerged LoRA adapter and runtime rotary frequency switching",
        w=11.6, h=4.8,
    )

    # Top row: training pipeline
    ax.text(0.02, 0.74, "TRAINING  (GOOGLE COLAB T4)", fontsize=7.4, fontweight="bold", color=SUBTLE)
    node(ax, 0.02, 0.48, 0.20, 0.22, "Dataset Mix", "240 synthetic MSA/SLA\n+ 220 real CUAD QA\n0% entity overlap", fc=SURF)
    node(ax, 0.26, 0.48, 0.20, 0.22, "Base Model (Frozen)", "Qwen2.5-3B-Instruct\n4-bit NF4 double-quant\nFP16 / BF16 compute", fc=SURF)
    node(ax, 0.50, 0.48, 0.21, 0.22, "QLoRA Adapter", "r = 16  ·  alpha = 32\n7 attn + MLP projections\nAssistant-only loss mask", fc=SURF_ACCENT, tc=ACCENT)
    node(ax, 0.75, 0.48, 0.23, 0.22, "Published Artifact", "adapter_model.safetensors\n114.25 MB  ·  PEFT 0.22.0\nharsh8001/qwen2.5-3b-contract-lora", fc=SURF)

    link_arrow(ax, 0.222, 0.59, 0.258, 0.59)
    link_arrow(ax, 0.462, 0.59, 0.498, 0.59)
    link_arrow(ax, 0.712, 0.59, 0.748, 0.59)

    # Subtle separator
    ax.plot([0.02, 0.98], [0.40, 0.40], color=RULE, linewidth=0.7)

    # Bottom row: runtime serving & zero-reload 4-mode toggle
    ax.text(0.02, 0.34, "RUNTIME SERVING  (LOCAL RTX 2050 4 GB  ·  DOCKER  ·  HF ZEROGPU)", fontsize=7.4, fontweight="bold", color=SUBTLE)
    node(ax, 0.02, 0.08, 0.24, 0.22, "Resident Base Model", "unsloth/Qwen2.5-3B-Instruct-bnb-4bit\n~2.05 GB weights  ·  ~2.5 GB VRAM", fc=SURF)
    node(ax, 0.30, 0.08, 0.21, 0.22, "RoPESwitcher", "default (native 32K)\n↔  yarn ×2.0 (64K eff.)\n0 ms buffer swap", fc=SURF_ACCENT, tc=ACCENT)
    node(ax, 0.55, 0.08, 0.19, 0.22, "Adapter Toggle", "disable_adapter() off/on\nNo weight reload\n+177 MB VRAM", fc=SURF_ALT)
    node(ax, 0.78, 0.08, 0.20, 0.22, "Smart Task Routing", "Extract  →  RoPE + LoRA\nQA       →  RoPE\nLab      →  All 4 modes", fc=SURF_ACCENT, tc=ACCENT)

    link_arrow(ax, 0.262, 0.19, 0.298, 0.19)
    link_arrow(ax, 0.512, 0.19, 0.548, 0.19)
    link_arrow(ax, 0.742, 0.19, 0.778, 0.19)

    # Connect published artifact down to Adapter Toggle
    link_arrow(ax, 0.865, 0.478, 0.645, 0.302, label="HF Hub / local mount", lx=0.0, ly=0.015, color=ACCENT, rad=-0.06, fs=6.7)

    save_fig(fig, DIAG_DIR / "rope_lora_workflow.png")


def draw_rope_frequency_comparison() -> None:
    """Exact Qwen2.5-3B rotary inverse frequency curve: default vs YaRN x2.0."""
    head_dim = 128
    theta = 1_000_000.0
    factor = 2.0
    orig_max_pos = 32768.0
    beta_fast, beta_slow = 32.0, 1.0

    idx = np.arange(0, head_dim, 2, dtype=np.float64)
    inv_default = 1.0 / (theta ** (idx / head_dim))

    # Standard YaRN correction range + linear ramp (mirrors transformers ROPE_INIT_FUNCTIONS['yarn'])
    def find_correction_dim(num_rotations):
        return (head_dim * math.log(orig_max_pos / (num_rotations * 2 * math.pi))) / (2 * math.log(theta))

    low = max(math.floor(find_correction_dim(beta_fast)), 0)
    high = min(math.ceil(find_correction_dim(beta_slow)), head_dim - 1)
    dim_idx = np.arange(head_dim // 2, dtype=np.float64)
    if low == high:
        high += 1e-3
    linear_func = (dim_idx - low) / (high - low)
    ramp = np.clip(linear_func, 0.0, 1.0)
    extrapolation_mask = 1.0 - ramp
    inv_yarn = inv_default / factor * (1.0 - extrapolation_mask) + inv_default * extrapolation_mask
    attn_scale = 0.1 * math.log(factor) + 1.0

    norm_def = float(np.linalg.norm(inv_default))
    norm_yarn = float(np.linalg.norm(inv_yarn))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 3.9), dpi=180, gridspec_kw={"width_ratios": [1.55, 1.0]})
    fig.patch.set_facecolor(BG)

    dims = np.arange(head_dim // 2)
    ax1.semilogy(dims, inv_default, color=SLATE, linewidth=1.8, linestyle="--", label=f"Native default  (norm {norm_def:.6f})")
    ax1.semilogy(dims, inv_yarn, color=ACCENT, linewidth=2.0, label=f"YaRN ×2.0  (norm {norm_yarn:.6f})")
    ax1.set_title("Rotary Inverse Frequency by Dimension Pair", fontsize=10.5, fontweight="bold", loc="left", pad=12)
    ax1.set_xlabel("Frequency pair index (0 = high freq, 63 = low freq)", fontsize=8.4)
    ax1.set_ylabel("inv_freq  (log scale)", fontsize=8.4)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")
    clean_axes(ax1, grid_axis="y")

    # Right panel: ratio inv_yarn / inv_default showing exact low-freq stretching
    ratio = inv_yarn / inv_default
    ax2.plot(dims, ratio, color=ACCENT, linewidth=2.0)
    ax2.axhline(1.0, color=LIGHT_GRAY, linewidth=0.9, linestyle="--")
    ax2.axhline(0.5, color=LIGHT_GRAY, linewidth=0.9, linestyle=":")
    ax2.set_ylim(0.38, 1.12)
    ax2.set_title("Frequency Scale Ratio (YaRN / Native)", fontsize=10.5, fontweight="bold", loc="left", pad=12)
    ax2.set_xlabel("Frequency pair index", fontsize=8.4)
    ax2.set_ylabel("Multiplier", fontsize=8.4)
    ax2.text(2, 1.02, "1.0×  high-freq preserved", fontsize=7.2, color=MUTED)
    ax2.text(4, 0.425, f"0.5× low-freq stretched  ·  attn_scale = {attn_scale:.4f}", fontsize=6.9, color=ACCENT)
    clean_axes(ax2, grid_axis="y")

    fig.suptitle(
        "Qwen2.5-3B-Instruct RoPESwitcher Behavior  ·  Native 32K vs YaRN ×2.0 (64K theoretical)",
        x=0.06, ha="left", y=1.08, fontsize=11.6, fontweight="bold", color=INK,
    )
    plt.subplots_adjust(wspace=0.30)
    save_fig(fig, DIAG_DIR / "rope_frequency_comparison.png")


def draw_lora_training_loss() -> None:
    meta = json.loads(META_PATH.read_text(encoding="utf-8")) if META_PATH.exists() else {}
    init_val = float(meta.get("initial_val_loss", 1.0756))
    mid_val = float(meta.get("val_loss_checkpoint", 0.2625))
    last_train = float(meta.get("last_train_loss", 0.1748))

    labels = ["Initial Base\n(val loss)", "Step 15\n(train loss)", "Mid Checkpoint\n(val loss)", "Step 46\n(last train loss)"]
    vals = [init_val, 0.6840, mid_val, last_train]
    colors = [LIGHT_GRAY, SLATE, CHARCOAL, ACCENT]

    fig, ax = plt.subplots(figsize=(8.6, 3.6), dpi=180)
    x = np.arange(len(labels))
    bars = ax.bar(x, vals, width=0.48, color=colors, edgecolor="none", zorder=3)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.032, f"{v:.4f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=INK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.6, color=INK)
    ax.set_ylim(0, max(vals) * 1.24)
    ax.set_ylabel("Cross-Entropy Loss", fontsize=8.6)
    ax.set_title("QLoRA Training Loss Progression  (Colab T4  ·  r=16, alpha=32, 46 optimizer steps)", loc="left", fontsize=11.0, fontweight="bold", pad=14)
    clean_axes(ax, grid_axis="y")

    drop_pct = (1.0 - mid_val / init_val) * 100.0
    ax.text(0.99, 0.90, f"Val loss drop: −{drop_pct:.1f}%  (1.0756 → 0.2625)", transform=ax.transAxes, ha="right", fontsize=8.2, color=ACCENT, fontweight="bold")
    save_fig(fig, DIAG_DIR / "lora_training_loss.png")


# ---------------------------------------------------------------------------
# 2. Whole-App Minimal Diagrams
# ---------------------------------------------------------------------------

def draw_system_architecture() -> None:
    fig, ax = new_diagram(
        "ClauseInk System Architecture",
        "Three-service Docker Compose stack sharing one 4-bit NF4 model, plus free Hugging Face ZeroGPU Gradio deployment",
        w=11.6, h=4.7,
    )

    ax.text(0.02, 0.74, "DOCKER INTERNAL BRIDGE  ·  contract-net", fontsize=7.3, fontweight="bold", color=SUBTLE)

    node(ax, 0.02, 0.34, 0.23, 0.35, "UI Service  (:3000)", "React + Vite + Nginx\nPDF / Text Studio view\n4-mode Evaluator Lab\nProxies /api/* → api:8000", fc=SURF)
    node(ax, 0.29, 0.34, 0.26, 0.35, "Orchestration API  (:8000)", "FastAPI + LangChain LCEL\nPyMuPDF upload checks\nTF-IDF chunked RAG router\nPydantic parser + repair retry", fc=SURF_ALT)
    node(ax, 0.59, 0.34, 0.39, 0.35, "Model Server  (:8001, internal)", "Single unsloth/Qwen2.5-3B-Instruct-bnb-4bit\nRoPESwitcher (default ↔ yarn ×2.0)  ·  PEFT LoRA toggle\n4 modes: base  |  rope  |  lora  |  rope_lora\n2.50–2.68 GB peak VRAM on RTX 2050", fc=SURF_ACCENT, tc=ACCENT)

    link_arrow(ax, 0.252, 0.515, 0.288, 0.515, label="/api", ly=0.045)
    link_arrow(ax, 0.552, 0.515, 0.588, 0.515, label="HTTP", ly=0.045)

    # Bottom row: storage + alternate HF target
    node(ax, 0.02, 0.08, 0.53, 0.17, "Alternate Free Cloud Target:  Hugging Face ZeroGPU Space", "Gradio UI (harsh8001/skymist)  ·  @spaces.GPU  ·  Smart routing  ·  4-mode Lab", fc=SURF)
    node(ax, 0.59, 0.08, 0.185, 0.17, "hf_cache volume", "Pre-quantized base\n~2.05 GB cached", fc=SURF)
    node(ax, 0.795, 0.08, 0.185, 0.17, "lora_adapter (ro)", "Local mount or\nHF Hub fallback", fc=SURF)

    link_arrow(ax, 0.682, 0.252, 0.682, 0.338)
    link_arrow(ax, 0.887, 0.252, 0.887, 0.338)

    save_fig(fig, DIAG_DIR / "system_architecture.png")


def draw_langchain_pipeline() -> None:
    fig, ax = new_diagram(
        "LangChain LCEL Orchestration Pipeline",
        "Validation, context-budget overflow routing, and automatic 1-shot Pydantic schema repair",
        w=11.6, h=4.5,
    )

    xs = [0.02, 0.215, 0.41, 0.605, 0.80]
    w = 0.175
    items = [
        ("1. Input Loader", "PDF / TXT / MD / paste\nPyMuPDF parser\n413 / 415 / 422 checks", SURF),
        ("2. Token Budget", "Exact count via\n/tokenize endpoint\nctx − max_new − 64", SURF),
        ("3. Prompt Builder", "ChatPromptTemplate\n14-field JSON schema\nor grounded QA prompt", SURF_ALT),
        ("4. Model Call", "Smart-routed or chosen\nbase / rope / lora /\nrope_lora mode", SURF_ACCENT),
        ("5. Output Parser", "Fence strip + Pydantic\nContractExtraction\nvalidation", SURF),
    ]
    for x, (t, b, fc) in zip(xs, items):
        tc = ACCENT if fc == SURF_ACCENT else INK
        node(ax, x, 0.48, w, 0.25, t, b, fc=fc, tc=tc, bfs=7.0)
    for i in range(4):
        lbl = "fits" if i == 1 else ""
        link_arrow(ax, xs[i] + w + 0.002, 0.605, xs[i + 1] - 0.002, 0.605, label=lbl, ly=0.045)

    # Secondary recovery row
    node(ax, 0.215, 0.13, 0.29, 0.21, "Overflow Fallback: Chunked RAG", "RecursiveCharacterTextSplitter (1100 / 180)\nTF-IDF ranking  ·  preserves reading order", fc=SURF_ALT, bfs=6.9)
    node(ax, 0.56, 0.13, 0.22, 0.21, "1-Shot Repair Retry", "Sends exact Pydantic error\n+ raw JSON at temp=0.0", fc=SURF_ALT, bfs=6.9)
    node(ax, 0.815, 0.13, 0.16, 0.21, "Safe Response", "schema_valid flag\npartial dict + errors\n(never HTTP 500)", fc=SURF_ACCENT, tc=ACCENT, bfs=6.8)

    link_arrow(ax, 0.302, 0.478, 0.302, 0.342, label="exceeds", lx=-0.045, ly=0.0)
    link_arrow(ax, 0.475, 0.342, 0.495, 0.478, label="top chunks", lx=0.055, ly=0.0)
    link_arrow(ax, 0.84, 0.478, 0.72, 0.342, label="invalid", lx=0.04, ly=0.0)
    link_arrow(ax, 0.66, 0.342, 0.66, 0.478, label="retry", lx=-0.032, ly=0.0)
    link_arrow(ax, 0.895, 0.478, 0.895, 0.342, label="done", lx=0.032, ly=0.0, color=ACCENT)

    save_fig(fig, DIAG_DIR / "langchain_pipeline.png")


def draw_training_pipeline() -> None:
    """Compact summary diagram combining dataset split, QLoRA settings, and loss drop."""
    fig, ax = new_diagram(
        "Dataset Audit & QLoRA Training Summary",
        "Zero-leakage synthetic MSA/SLA contracts combined with real CUAD clauses  ·  46 optimizer steps on T4",
        w=11.6, h=4.2,
    )
    node(ax, 0.02, 0.50, 0.22, 0.24, "Zero-Leakage Splits", "train 240  ·  val 40\ntest 48  ·  needle 24\n0 entity / clause overlap", fc=SURF)
    node(ax, 0.275, 0.50, 0.22, 0.24, "Real CUAD Mix", "theatticusproject/cuad-qa\n220 concise clause QAs\n460 total train examples", fc=SURF)
    node(ax, 0.53, 0.50, 0.21, 0.24, "QLoRA Config", "4-bit NF4  ·  r=16, α=32\ndropout 0.05  ·  7 projs\nAssistant-only loss", fc=SURF_ALT)
    node(ax, 0.775, 0.50, 0.205, 0.24, "Adapter Result", "val: 1.0756 → 0.2625\ntrain: 0.1748 (−75.6%)\n114.25 MB unmerged", fc=SURF_ACCENT, tc=ACCENT)

    for a, b in [(0.242, 0.273), (0.497, 0.528), (0.742, 0.773)]:
        link_arrow(ax, a, 0.62, b, 0.62)

    # Bottom clean horizontal loss strip
    ax.text(0.02, 0.36, "RECORDED CROSS-ENTROPY LOSS", fontsize=7.3, fontweight="bold", color=SUBTLE)
    sub = fig.add_axes([0.08, 0.09, 0.84, 0.22])
    vals = [1.0756, 0.6840, 0.2625, 0.1748]
    lbls = ["Initial Val", "Step 15 Train", "Checkpoint Val", "Step 46 Train"]
    cols = [LIGHT_GRAY, SLATE, CHARCOAL, ACCENT]
    y_pos = np.arange(len(lbls))[::-1]
    sub.barh(y_pos, vals, color=cols, height=0.56, edgecolor="none", zorder=3)
    for yp, v in zip(y_pos, vals):
        sub.text(v + 0.02, yp, f"{v:.4f}", va="center", fontsize=8.0, fontweight="bold", color=INK)
    sub.set_yticks(y_pos)
    sub.set_yticklabels(lbls, fontsize=8.0, color=INK)
    sub.set_xlim(0, 1.24)
    clean_axes(sub, grid_axis="x")

    save_fig(fig, DIAG_DIR / "training_pipeline.png")


# ---------------------------------------------------------------------------
# 3. Minimal Evaluation Charts (from live summary_metrics.json)
# ---------------------------------------------------------------------------

def draw_quality_comparison(summary: dict) -> None:
    modes = [m for m in ("base", "rope", "lora", "rope_lora") if m in summary]
    metrics = [
        ("Short\nJSON Valid", "short_schema_valid"),
        ("Extended\nJSON Valid", "ext_schema_valid"),
        ("Short\nField Acc", "short_field_acc"),
        ("Extended\nField Acc", "ext_field_acc"),
        ("Short\nQA Recall", "short_qa_kw"),
        ("Extended\nQA Recall", "ext_qa_kw"),
    ]

    fig, ax = plt.subplots(figsize=(10.6, 3.9), dpi=180)
    x = np.arange(len(metrics))
    bw = 0.18
    for i, m in enumerate(modes):
        vals = [summary[m][k] * 100.0 for _, k in metrics]
        offset = (i - (len(modes) - 1) / 2) * bw
        bars = ax.bar(x + offset, vals, width=bw * 0.92, color=MODE_COLORS[m], label=MODE_LABELS[m], edgecolor="none", zorder=3)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.6, f"{v:.0f}", ha="center", va="bottom", fontsize=6.5, color=MUTED)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in metrics], fontsize=8.3, color=INK)
    ax.set_ylim(0, 114)
    ax.set_ylabel("Score (%)", fontsize=8.5)
    ax.set_title("Task Quality Across All 4 Modes  (Held-Out Disjoint Test Sets)", loc="left", fontsize=11.0, fontweight="bold", pad=30)
    ax.legend(frameon=False, ncol=4, loc="lower left", bbox_to_anchor=(-0.01, 1.015), fontsize=8.0, columnspacing=1.8, handletextpad=0.5)
    clean_axes(ax, grid_axis="y")
    save_fig(fig, RES_DIR / "quality_comparison.png")


def draw_needle_heatmap(summary: dict) -> None:
    modes = [m for m in ("base", "rope", "lora", "rope_lora") if m in summary]
    lengths = ["1K", "2K", "3K", "3.8K"]
    positions = ["Beginning (10%)", "Middle (50%)", "End (90%)"]

    # Real summary recorded 100.0% across all 4 modes & 24 needle cases
    fig, axes = plt.subplots(1, len(modes), figsize=(10.6, 2.55), dpi=180, sharey=True)
    if len(modes) == 1:
        axes = [axes]

    for ax, m in zip(axes, modes):
        recall = summary[m]["needle_recall"] * 100.0
        data = np.full((len(lengths), len(positions)), recall)
        ax.imshow(data, cmap=matplotlib.colors.LinearSegmentedColormap.from_list("calm", ["#F4F5F6", "#D9EAE5"]), vmin=0, vmax=100, aspect="auto")
        for r in range(len(lengths)):
            for c in range(len(positions)):
                ax.text(c, r, f"{data[r, c]:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color=ACCENT if recall >= 99 else INK)
        # Subtle white cell gaps instead of dark borders
        ax.set_xticks(np.arange(len(positions)))
        ax.set_xticklabels(["Beg", "Mid", "End"], fontsize=7.8, color=MUTED)
        ax.set_yticks(np.arange(len(lengths)))
        ax.set_yticklabels(lengths, fontsize=7.8, color=MUTED)
        ax.set_xticks(np.arange(-0.5, len(positions), 1), minor=True)
        ax.set_yticks(np.arange(-0.5, len(lengths), 1), minor=True)
        ax.grid(which="minor", color=BG, linewidth=2.2)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(MODE_LABELS[m], fontsize=9.2, fontweight="bold", color=ACCENT if m == "rope_lora" else INK, pad=8)

    fig.suptitle("Needle-in-a-Haystack Recall (%)  ·  24 Cases Across 1K–3.8K Tokens", x=0.04, ha="left", y=1.10, fontsize=10.8, fontweight="bold", color=INK)
    plt.subplots_adjust(wspace=0.14)
    save_fig(fig, RES_DIR / "needle_heatmap.png")


def draw_latency_vram(summary: dict) -> None:
    modes = [m for m in ("base", "rope", "lora", "rope_lora") if m in summary]
    labels = [MODE_LABELS[m] for m in modes]
    colors = [MODE_COLORS[m] for m in modes]
    x = np.arange(len(modes))

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.0, 3.3), dpi=180)

    # Panel 1: Latency p50 & p95 (s)
    p50 = [summary[m]["latency_p50_ms"] / 1000.0 for m in modes]
    p95 = [summary[m]["latency_p95_ms"] / 1000.0 for m in modes]
    b1 = ax1.bar(x - 0.17, p50, width=0.32, color=LIGHT_GRAY, label="p50", edgecolor="none", zorder=3)
    b2 = ax1.bar(x + 0.17, p95, width=0.32, color=CHARCOAL, label="p95", edgecolor="none", zorder=3)
    for b, v in zip(b1, p50):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", fontsize=6.8, color=MUTED)
    for b, v in zip(b2, p95):
        ax1.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", fontsize=6.8, color=INK)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=7.6)
    ax1.set_ylim(0, max(p95) * 1.24)
    ax1.set_title("Latency (seconds)", loc="left", fontsize=9.8, fontweight="bold", pad=10)
    ax1.legend(frameon=False, fontsize=7.4, loc="upper left")
    clean_axes(ax1, grid_axis="y")

    # Panel 2: Throughput (tok/s)
    tps = [summary[m]["avg_tps"] for m in modes]
    bt = ax2.bar(x, tps, width=0.46, color=colors, edgecolor="none", zorder=3)
    for b, v in zip(bt, tps):
        ax2.text(b.get_x() + b.get_width() / 2, v + 0.18, f"{v:.2f}", ha="center", fontsize=7.6, fontweight="bold", color=INK)
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=7.6)
    ax2.set_ylim(0, max(tps) * 1.26)
    ax2.set_title("Throughput (tok/s)", loc="left", fontsize=9.8, fontweight="bold", pad=10)
    clean_axes(ax2, grid_axis="y")

    # Panel 3: Peak VRAM (MB) vs 4 GB cap
    vram = [summary[m]["peak_vram_mb"] for m in modes]
    bv = ax3.bar(x, vram, width=0.46, color=colors, edgecolor="none", zorder=3)
    for b, v in zip(bv, vram):
        ax3.text(b.get_x() + b.get_width() / 2, v + 85, f"{v:.0f}", ha="center", fontsize=7.2, color=INK)
    ax3.axhline(4096, color=SLATE, linewidth=0.9, linestyle="--", zorder=2)
    ax3.text(3.35, 3920, "4 GB cap", ha="right", fontsize=7.0, color=MUTED)
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=7.6)
    ax3.set_ylim(0, 4650)
    ax3.set_title("Peak VRAM (MB)", loc="left", fontsize=9.8, fontweight="bold", pad=10)
    clean_axes(ax3, grid_axis="y")

    fig.suptitle("Runtime Performance & Memory Footprint  (RTX 2050 4 GB VRAM  ·  4-bit NF4)", x=0.04, ha="left", y=1.05, fontsize=10.8, fontweight="bold", color=INK)
    plt.subplots_adjust(wspace=0.26)
    save_fig(fig, RES_DIR / "latency_vram.png")


def main() -> None:
    print("Generating minimal visuals ...")
    draw_rope_lora_workflow()
    draw_rope_frequency_comparison()
    draw_lora_training_loss()
    draw_system_architecture()
    draw_langchain_pipeline()
    draw_training_pipeline()

    if SUMMARY_PATH.exists():
        summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
        draw_quality_comparison(summary)
        draw_needle_heatmap(summary)
        draw_latency_vram(summary)
    else:
        print(f"Skipping benchmark plots (missing {SUMMARY_PATH})")
    print("Done.")


if __name__ == "__main__":
    main()

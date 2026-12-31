"""Generate crisp, publication-grade PNG diagrams for README and PDF report.

Outputs (saved in docs/diagrams/):
  1. system_architecture.png  - Docker Compose 3-service + shared GPU model + HF Space target
  2. langchain_pipeline.png   - LCEL orchestration, overflow router, Pydantic repair loop
  3. training_pipeline.png    - Zero-leakage MSA/SLA + CUAD -> Colab T4 QLoRA -> loss progress
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

OUT_DIR = Path(__file__).resolve().parent / "diagrams"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def box(ax, x, y, w, h, title, subtitle="", fc="#1e293b", ec="#38bdf8", tc="#f8fafc", sc="#cbd5e1", lw=1.6, title_fs=9.5, sub_fs=7.6):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.004,rounding_size=0.016",
        facecolor=fc, edgecolor=ec, linewidth=lw,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", color=tc, fontsize=title_fs, fontweight="bold")
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", color=sc, fontsize=sub_fs, linespacing=1.25)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", color=tc, fontsize=title_fs, fontweight="bold")


def arrow(ax, x1, y1, x2, y2, label="", color="#94a3b8", lx=0.0, ly=0.02, style="-|>", rad=0.0, fs=7.5):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style,
        mutation_scale=13,
        linewidth=1.5,
        color=color,
        connectionstyle=f"arc3,rad={rad}",
    )
    ax.add_patch(arr)
    if label:
        ax.text((x1 + x2) / 2 + lx, (y1 + y2) / 2 + ly, label, ha="center", va="center", color=color, fontsize=fs, fontweight="bold")


def new_canvas(title: str, subtitle: str, w: float = 12, h: float = 5.6):
    fig, ax = plt.subplots(figsize=(w, h), dpi=170)
    fig.patch.set_facecolor("#0b1020")
    ax.set_facecolor("#0b1020")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.03, 0.94, title, color="#f8fafc", fontsize=14, fontweight="bold", va="top")
    ax.text(0.03, 0.875, subtitle, color="#94a3b8", fontsize=9.2, va="top")
    return fig, ax


def draw_system_architecture() -> None:
    fig, ax = new_canvas(
        "System Architecture — Docker Compose & Single-GPU Shared Serving",
        "All 4 modes (base, rope, lora, rope_lora) run on ONE 4-bit NF4 Qwen2.5-3B-Instruct instance inside 4 GB RTX 2050 VRAM",
    )

    # Internal Docker network bounding box
    net = FancyBboxPatch(
        (0.03, 0.14), 0.94, 0.67,
        boxstyle="round,pad=0.01,rounding_size=0.025",
        facecolor="#0f172a", edgecolor="#334155", linewidth=1.4, linestyle="--",
    )
    ax.add_patch(net)
    ax.text(0.05, 0.78, "Docker Internal Bridge Network: contract-net", color="#64748b", fontsize=8.2, fontweight="bold")

    # Service 1: UI
    box(
        ax, 0.05, 0.34, 0.21, 0.34,
        "Testing UI (ui)",
        "React + Vite + Nginx\nHost Port :3000 -> :80\nSide-by-side comparison\nPDF/TXT upload + token meter\nLive RoPE & Schema badges",
        fc="#112236", ec="#38bdf8",
    )

    # Service 2: API
    box(
        ax, 0.32, 0.34, 0.25, 0.34,
        "Orchestration API (api)",
        "FastAPI + LangChain LCEL\nHost Port :8000 -> :8000\nPyMuPDF + size checks (413/422)\nTF-IDF chunked RAG router\nPydantic parser + repair retry",
        fc="#132a27", ec="#2dd4bf",
    )

    # Service 3: Model Server
    ms_box = FancyBboxPatch(
        (0.63, 0.18), 0.32, 0.56,
        boxstyle="round,pad=0.012,rounding_size=0.02",
        facecolor="#1b1a33", edgecolor="#818cf8", linewidth=1.8,
    )
    ax.add_patch(ms_box)
    ax.text(0.79, 0.70, "Model Server (model-server)", ha="center", color="#f8fafc", fontsize=10, fontweight="bold")
    ax.text(0.79, 0.65, "Internal Only :8001 | CUDA 4-bit NF4", ha="center", color="#c7d2fe", fontsize=7.6)

    box(ax, 0.655, 0.48, 0.27, 0.13, "Qwen2.5-3B-Instruct (Frozen)", "~2.2 GB VRAM (bitsandbytes NF4)\n32,768 native context | FP16 compute", fc="#26254a", ec="#a5b4fc", title_fs=8.5, sub_fs=7.0)
    box(ax, 0.655, 0.32, 0.128, 0.12, "RoPESwitcher", "default vs\nyarn x2.0\n(0 ms swap)", fc="#1e3a5f", ec="#38bdf8", title_fs=8.0, sub_fs=6.8)
    box(ax, 0.797, 0.32, 0.128, 0.12, "PEFT LoRA", "114 MB FP16\nr=16, alpha=32\ndisable_adapter()", fc="#3b2611", ec="#fbbf24", title_fs=8.0, sub_fs=6.8)
    box(ax, 0.655, 0.205, 0.27, 0.085, "4 Instant Modes: base | rope | lora | rope_lora", "", fc="#0f172a", ec="#64748b", title_fs=7.4)

    # Arrows between services
    arrow(ax, 0.264, 0.51, 0.316, 0.51, "/api/*\nproxy", color="#38bdf8", ly=0.055, fs=7.2)
    arrow(ax, 0.574, 0.51, 0.626, 0.51, "internal\nHTTP", color="#2dd4bf", ly=0.055, fs=7.2)

    # Persistent volumes strip
    box(ax, 0.63, 0.04, 0.15, 0.075, "hf_cache volume", "Qwen weights (~6 GB)", fc="#1e293b", ec="#475569", title_fs=7.5, sub_fs=6.5)
    box(ax, 0.80, 0.04, 0.15, 0.075, "lora_adapter (ro)", "safetensors + meta", fc="#1e293b", ec="#fbbf24", title_fs=7.5, sub_fs=6.5)
    arrow(ax, 0.705, 0.115, 0.705, 0.18, "", color="#64748b")
    arrow(ax, 0.875, 0.115, 0.875, 0.18, "", color="#fbbf24")

    # HF Space alternate deployment note
    box(ax, 0.05, 0.04, 0.52, 0.075, "Alternate Single-Container Target: hf_space/Dockerfile (:7860)", "FastAPI REST API + Gradio side-by-side UI mounted together for Hugging Face Spaces (16 GB RAM)", fc="#162032", ec="#64748b", title_fs=7.6, sub_fs=6.5)

    # User badge
    ax.text(0.155, 0.725, "Browser / User", ha="center", color="#38bdf8", fontsize=8.0, fontweight="bold")
    arrow(ax, 0.155, 0.705, 0.155, 0.68, "", color="#38bdf8")

    plt.tight_layout(pad=0.3)
    plt.savefig(OUT_DIR / "system_architecture.png", facecolor=fig.get_facecolor())
    plt.close()


def draw_langchain_pipeline() -> None:
    fig, ax = new_canvas(
        "LangChain LCEL Orchestration & Failure-Handling Pipeline",
        "Deterministic input validation, memory-budget overflow routing, and automatic Pydantic schema repair retry",
        w=12, h=5.4,
    )

    # Main top flow
    box(ax, 0.03, 0.52, 0.145, 0.25, "1. Input Loader", "Raw text / .txt / .pdf\nPyMuPDF extraction\nMIME + 5 MB checks\n(413 / 415 / 422)", fc="#112236", ec="#38bdf8", title_fs=8.8, sub_fs=6.9)
    box(ax, 0.215, 0.52, 0.145, 0.25, "2. Token Check", "Exact count via\n/tokenize endpoint\nBudget = ctx_limit\n- max_new - 64", fc="#1e293b", ec="#94a3b8", title_fs=8.8, sub_fs=6.9)
    box(ax, 0.405, 0.52, 0.155, 0.25, "3. Prompt Builder", "ChatPromptTemplate\nContractExtraction\nschema OR QA prompt\n+ session memory", fc="#132a27", ec="#2dd4bf", title_fs=8.8, sub_fs=6.9)
    box(ax, 0.60, 0.52, 0.155, 0.25, "4. Model Server", "Selected mode:\nbase | rope | lora\n| rope_lora\nTracks VRAM & tok/s", fc="#1b1a33", ec="#818cf8", title_fs=8.8, sub_fs=6.9)
    box(ax, 0.795, 0.52, 0.175, 0.25, "5. Output Parser", "Fence stripping +\nPydanticOutputParser\n(ContractExtraction)\n14 typed fields", fc="#2e2310", ec="#fbbf24", title_fs=8.8, sub_fs=6.9)

    arrow(ax, 0.179, 0.645, 0.211, 0.645, color="#38bdf8")
    arrow(ax, 0.364, 0.645, 0.401, 0.645, "fits", color="#4ade80", ly=0.04)
    arrow(ax, 0.564, 0.645, 0.596, 0.645, color="#2dd4bf")
    arrow(ax, 0.759, 0.645, 0.791, 0.645, color="#818cf8")

    # Overflow branch
    box(ax, 0.21, 0.17, 0.26, 0.22, "Overflow Fallback: Chunked Retrieval", "RecursiveCharacterTextSplitter (1100 / 180)\nTF-IDF scoring (QA) or Beginning/Middle/End\nkeyword coverage (Extract) -> reading order", fc="#2b1919", ec="#f87171", title_fs=8.3, sub_fs=6.8)
    arrow(ax, 0.285, 0.52, 0.285, 0.39, "exceeds\nbudget", color="#f87171", lx=-0.05, ly=0.0)
    arrow(ax, 0.44, 0.39, 0.475, 0.52, "selected\nchunks", color="#f87171", lx=0.055, ly=0.0)

    # Repair retry branch
    box(ax, 0.55, 0.17, 0.24, 0.22, "1-Shot Repair Retry", "Feeds exact Pydantic validation errors\n+ invalid JSON back to model-server\n(temperature=0.0) to recover schema", fc="#2e2310", ec="#fb923c", title_fs=8.3, sub_fs=6.8)
    arrow(ax, 0.83, 0.52, 0.73, 0.39, "invalid\nJSON", color="#fb923c", lx=0.045, ly=0.0)
    arrow(ax, 0.66, 0.39, 0.66, 0.52, "retry", color="#fb923c", lx=-0.035, ly=0.0)

    # Graceful output
    box(ax, 0.82, 0.17, 0.15, 0.22, "Safe Response", "schema_valid flag\npartial dict fallback\nwarnings + errors[]\n(never HTTP 500)", fc="#132a27", ec="#4ade80", title_fs=8.3, sub_fs=6.8)
    arrow(ax, 0.895, 0.52, 0.895, 0.39, "valid /\nfallback", color="#4ade80", lx=0.045, ly=0.0)

    # Bottom footer
    ax.text(0.03, 0.06, "Compare Mode (/api/compare): executes Left and Right modes sequentially under model-server GPU lock, returning delta latency & prompt tokens.", color="#94a3b8", fontsize=8.0)

    plt.tight_layout(pad=0.3)
    plt.savefig(OUT_DIR / "langchain_pipeline.png", facecolor=fig.get_facecolor())
    plt.close()


def draw_training_pipeline() -> None:
    fig, ax = new_canvas(
        "Colab T4 QLoRA Training Pipeline & Recorded Loss Drop",
        "Zero-leakage synthetic MSA/SLA contracts mixed with real public CUAD clauses -> 114.25 MB FP16 LoRA adapter",
        w=12, h=5.0,
    )

    box(ax, 0.03, 0.48, 0.20, 0.29, "Zero-Leakage Datasets", "Synthetic MSA/SLA:\n  train=240 | val=40\n  test=48 | needle=24\n+ CUAD real QA: ~220\n(0 entity/title overlap)", fc="#112236", ec="#38bdf8", title_fs=8.7, sub_fs=6.9)
    box(ax, 0.27, 0.48, 0.20, 0.29, "QLoRA Setup (T4 16GB)", "Qwen2.5-3B-Instruct\n4-bit NF4 double-quant\nLoRA r=16, alpha=32\nAll 7 attn+MLP projs\nAssistant-only loss mask", fc="#1b1a33", ec="#818cf8", title_fs=8.7, sub_fs=6.9)
    box(ax, 0.51, 0.48, 0.20, 0.29, "Training & Artifact", "46 optimizer steps\n(15 init + 31 sorted)\nadapter_model.safetensors\n114.25 MB | PEFT 0.22.0\nMerged? NO (0 ms toggle)", fc="#3b2611", ec="#fbbf24", title_fs=8.7, sub_fs=6.9)
    box(ax, 0.75, 0.48, 0.22, 0.29, "Loss Progress (Real)", "Initial val_loss : 1.0756\nVal checkpoint   : 0.2625\nLast train_loss  : 0.1748\n(-75.6% val loss drop!)", fc="#132a27", ec="#4ade80", title_fs=8.7, sub_fs=7.1)

    arrow(ax, 0.23, 0.625, 0.27, 0.625, color="#38bdf8")
    arrow(ax, 0.47, 0.625, 0.51, 0.625, color="#818cf8")
    arrow(ax, 0.71, 0.625, 0.75, 0.625, color="#4ade80")

    # Small embedded bar chart of loss values
    sub_ax = fig.add_axes([0.08, 0.11, 0.84, 0.25])
    sub_ax.set_facecolor("#0f172a")
    labels = ["Initial Base\n(val_loss)", "Step 15\n(train_loss)", "Mid Checkpoint\n(val_loss)", "Step 46\n(last train_loss)"]
    vals = [1.0756, 0.6840, 0.2625, 0.1748]
    colors = ["#ef4444", "#f59e0b", "#38bdf8", "#10b981"]
    bars = sub_ax.bar(labels, vals, color=colors, width=0.5)
    sub_ax.set_ylim(0, 1.3)
    sub_ax.set_ylabel("Cross-Entropy Loss", color="#cbd5e1", fontsize=8)
    sub_ax.tick_params(colors="#cbd5e1", labelsize=8)
    sub_ax.grid(axis="y", alpha=0.2, color="#94a3b8")
    for spine in sub_ax.spines.values():
        spine.set_color("#334155")
    for b, v in zip(bars, vals):
        sub_ax.text(b.get_x() + b.get_width() / 2, v + 0.04, f"{v:.4f}", ha="center", color="#f8fafc", fontsize=8.5, fontweight="bold")

    plt.savefig(OUT_DIR / "training_pipeline.png", facecolor=fig.get_facecolor(), bbox_inches="tight", pad_inches=0.22)
    plt.close()


if __name__ == "__main__":
    draw_system_architecture()
    draw_langchain_pipeline()
    draw_training_pipeline()
    print(f"Generated 3 PNG diagrams in {OUT_DIR}")

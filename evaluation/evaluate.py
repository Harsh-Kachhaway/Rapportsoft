"""Evaluation suite comparing Qwen2.5-3B-Instruct Base vs LoRA across context budgets.

Evaluates on held-out sets (zero template/entity overlap with training):
  - data/test_short.jsonl    : Short contracts (800-1,300 tokens)
  - data/test_extended.jsonl : Extended contracts (2,300-3,500 tokens)
  - data/test_needle.jsonl   : Needle-in-a-haystack (10%/50%/90% depth x 1K/2K/3K/3.8K tokens)

Produces:
  - evaluation/results/raw_predictions.jsonl
  - evaluation/results/summary_metrics.json
  - evaluation/results/summary_table.csv
  - evaluation/results/quality_comparison.png
  - evaluation/results/needle_heatmap.png
  - evaluation/results/latency_vram.png
  - evaluation/report.md (with measured metrics + 3 documented failure cases)
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import httpx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "services" / "api"))
from chains import parse_contract_json, QA_PROMPT, EXTRACT_PROMPT  # noqa: E402
from schemas import get_extraction_schema_prompt  # noqa: E402

DATA_DIR = ROOT / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
REPORT_PATH = Path(__file__).resolve().parent / "report.md"

SCALAR_FIELDS = [
    "agreement_title", "vendor_name", "customer_name", "effective_date",
    "initial_term_months", "payment_terms_days", "sla_uptime_percent",
    "data_breach_notice_hours", "auto_renewal", "governing_law",
    "liability_cap", "termination_notice_days",
]
LIST_FIELDS = ["key_penalties", "notable_risks"]

# Evaluation configurations: (label, model_mode, context_limit)
DEFAULT_CONFIGS = [
    ("base", "base", 4096),
    ("rope", "rope", 4096),
    ("lora", "lora", 4096),
    ("rope_lora", "rope_lora", 4096),
]


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def _norm_str(v: Any) -> str:
    return re.sub(r"\s+", " ", str(v).strip().lower()).rstrip(".")


def score_extraction(parsed: dict[str, Any] | None, gold: dict[str, Any]) -> dict[str, float]:
    if not parsed:
        return {"field_acc": 0.0, "scalar_acc": 0.0, "list_f1": 0.0}

    scalar_hits = 0
    for k in SCALAR_FIELDS:
        if k not in parsed:
            continue
        gv = gold[k]
        pv = parsed[k]
        if isinstance(gv, bool):
            scalar_hits += int(isinstance(pv, bool) and pv == gv)
        elif isinstance(gv, (int, float)):
            try:
                scalar_hits += int(abs(float(pv) - float(gv)) < 1e-3)
            except Exception:
                pass
        else:
            gs = _norm_str(gv)
            ps = _norm_str(pv)
            scalar_hits += int(gs == ps or (len(gs) >= 6 and gs in ps))
    scalar_acc = scalar_hits / len(SCALAR_FIELDS)

    f1s = []
    for k in LIST_FIELDS:
        glist = [_norm_str(x) for x in gold.get(k, [])]
        plist = [_norm_str(x) for x in (parsed.get(k) or []) if isinstance(x, str)]
        if not glist and not plist:
            f1s.append(1.0)
            continue
        if not glist or not plist:
            f1s.append(0.0)
            continue
        matched = 0
        for g in glist:
            gtoks = set(re.findall(r"[a-z0-9.%$]+", g))
            best = max(
                (len(gtoks & set(re.findall(r"[a-z0-9.%$]+", p))) / max(1, len(gtoks)) for p in plist),
                default=0.0,
            )
            if best >= 0.55:
                matched += 1
        prec = matched / len(plist)
        rec = matched / len(glist)
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    list_f1 = sum(f1s) / len(f1s)
    return {
        "field_acc": 0.8 * scalar_acc + 0.2 * list_f1,
        "scalar_acc": scalar_acc,
        "list_f1": list_f1,
    }


def score_qa(pred: str, expected_keywords: list[str], reference: str) -> dict[str, float]:
    pred_l = _norm_str(pred)
    kw_hits = sum(1 for kw in expected_keywords if _norm_str(kw) in pred_l)
    kw_acc = kw_hits / max(1, len(expected_keywords))
    pt = re.findall(r"[a-z0-9.%$-]+", pred_l)
    rt = re.findall(r"[a-z0-9.%$-]+", _norm_str(reference))
    if not pt or not rt:
        tok_f1 = 0.0
    else:
        pc, rc = defaultdict(int), defaultdict(int)
        for t in pt:
            pc[t] += 1
        for t in rt:
            rc[t] += 1
        overlap = sum(min(pc[t], rc[t]) for t in pc)
        prec = overlap / len(pt)
        rec = overlap / len(rt)
        tok_f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {"exact_all_kw": float(kw_acc == 1.0), "kw_recall": kw_acc, "token_f1": tok_f1}


def to_chat_messages(lc_msgs) -> list[dict[str, str]]:
    role_map = {"system": "system", "human": "user", "ai": "assistant"}
    return [{"role": role_map.get(m.type, "user"), "content": str(m.content)} for m in lc_msgs]


def call_model_server(
    client: httpx.Client,
    base_url: str,
    mode: str,
    context_limit: int,
    messages: list[dict[str, str]],
    max_new_tokens: int,
) -> dict[str, Any]:
    resp = client.post(
        f"{base_url.rstrip('/')}/generate",
        json={
            "mode": mode,
            "context_limit": context_limit,
            "messages": messages,
            "max_new_tokens": max_new_tokens,
            "temperature": 0.0,
            "truncate_to_context": True,
        },
        timeout=240.0,
    )
    resp.raise_for_status()
    return resp.json()


def make_plots(summary: dict[str, Any], needle_grid: dict[str, Any], labels: list[str]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.dpi": 140, "font.size": 9})

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    metrics = [
        ("short_schema_valid", "ext_schema_valid", "JSON Schema Valid %"),
        ("short_field_acc", "ext_field_acc", "Field Accuracy %"),
        ("short_qa_kw", "ext_qa_kw", "QA Keyword Recall %"),
    ]
    x = np.arange(len(labels))
    for ax, (mk1, mk2, title) in zip(axes, metrics):
        w = 0.36
        v1 = [100 * summary[lb].get(mk1, 0.0) for lb in labels]
        v2 = [100 * summary[lb].get(mk2, 0.0) for lb in labels]
        ax.bar(x - w / 2, v1, w, label="Short (0.8–1.3K)", color="#38bdf8")
        ax.bar(x + w / 2, v2, w, label="Extended (2.3–3.5K)", color="#0f766e")
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylim(0, 110)
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        for i, val in enumerate(v1):
            ax.text(i - w / 2, val + 1.5, f"{val:.0f}", ha="center", fontsize=7.5)
        for i, val in enumerate(v2):
            ax.text(i + w / 2, val + 1.5, f"{val:.0f}", ha="center", fontsize=7.5)
    axes[0].legend(fontsize=8)
    fig.suptitle("Qwen2.5-3B-Instruct: Base vs LoRA (2K vs 4K Context Budgets)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "quality_comparison.png")
    plt.close()

    lengths = [1024, 2048, 3072, 3840]
    positions = ["beginning", "middle", "end"]
    fig, axes = plt.subplots(1, len(labels), figsize=(3.4 * len(labels), 3.6), sharey=True)
    if len(labels) == 1:
        axes = [axes]
    for ax, lb in zip(axes, labels):
        mat = np.zeros((len(positions), len(lengths)))
        for r, pos in enumerate(positions):
            for c, length in enumerate(lengths):
                vals = needle_grid[lb].get((pos, length), [])
                mat[r, c] = 100 * (sum(vals) / len(vals)) if vals else 0.0
        ax.imshow(mat, vmin=0, vmax=100, cmap="RdYlGn", aspect="auto")
        ax.set_xticks(range(len(lengths)))
        ax.set_xticklabels(["1K", "2K", "3K", "3.8K"])
        ax.set_yticks(range(len(positions)))
        ax.set_yticklabels(["Beginning\n(10%)", "Middle\n(50%)", "End\n(90%)"])
        ax.set_title(lb)
        for r in range(len(positions)):
            for c in range(len(lengths)):
                ax.text(c, r, f"{mat[r, c]:.0f}%", ha="center", va="center", color="#0f172a", fontsize=8, fontweight="bold")
    fig.suptitle("Needle-in-a-Haystack Recall (%) — Position & Length", fontsize=12, fontweight="bold")
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "needle_heatmap.png")
    plt.close()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8))
    p50 = [summary[lb]["latency_p50_ms"] / 1000.0 for lb in labels]
    p95 = [summary[lb]["latency_p95_ms"] / 1000.0 for lb in labels]
    ax1.bar(x - 0.18, p50, 0.36, label="p50 (s)", color="#6366f1")
    ax1.bar(x + 0.18, p95, 0.36, label="p95 (s)", color="#a855f7")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Seconds")
    ax1.set_title("Inference Latency (p50 / p95)")
    ax1.legend()
    ax1.grid(axis="y", alpha=0.25)

    vram = [summary[lb]["peak_vram_mb"] for lb in labels]
    ax2.bar(x, vram, 0.5, color="#0ea5e9")
    ax2.axhline(4096, color="#ef4444", linestyle="--", linewidth=1.2, label="RTX 2050 4 GB Limit")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylabel("MB")
    ax2.set_title("Peak GPU VRAM Usage")
    ax2.legend()
    ax2.grid(axis="y", alpha=0.25)
    for i, val in enumerate(vram):
        ax2.text(i, val + 60, f"{val:.0f}", ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "latency_vram.png")
    plt.close()


def write_report(summary: dict[str, Any], needle_grid: dict[str, Any], failures: list[dict[str, Any]], labels: list[str]) -> None:
    lines = [
        "# Evaluation Report — Qwen2.5-3B-Instruct (Base vs RoPE vs LoRA vs RoPE+LoRA)",
        "",
        "Model: `Qwen/Qwen2.5-3B-Instruct` (4-bit NF4 local inference on RTX 2050 4 GB VRAM; 32,768 native context).",
        "All 4 modes (`base`, `rope`, `lora`, `rope_lora`) share one base model in VRAM with instant runtime `RoPESwitcher` + PEFT adapter toggling.",
        "*(Engineering note: Qwen2.5-3B already supports 32K natively, so this report measures honestly whether enabling RoPE scaling at 1K–4K helps, stays flat, or slightly shifts recall/perplexity compared to native No-RoPE.)*",
        "Held-out test sets use **disjoint vendor/customer entities, boilerplate clauses, and wording templates** from training.",
        "",
        "## 1. Summary Benchmark Table",
        "",
        "| Config | Short JSON Valid % | Ext JSON Valid % | Short Field Acc % | Ext Field Acc % | Short QA KW % | Ext QA KW % | Needle Recall % | p50 (ms) | p95 (ms) | Tok/s | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for lb in labels:
        s = summary[lb]
        lines.append(
            f"| `{lb}` | {100*s['short_schema_valid']:.1f}% | {100*s['ext_schema_valid']:.1f}% | "
            f"{100*s['short_field_acc']:.1f}% | {100*s['ext_field_acc']:.1f}% | "
            f"{100*s['short_qa_kw']:.1f}% | {100*s['ext_qa_kw']:.1f}% | "
            f"{100*s['needle_recall']:.1f}% | {s['latency_p50_ms']:.0f} | {s['latency_p95_ms']:.0f} | "
            f"{s['avg_tps']:.1f} | {s['peak_vram_mb']:.0f} |"
        )
    lines += [
        "",
        "![Task Quality Comparison](results/quality_comparison.png)",
        "",
        "## 2. Position & Length Recall (Needle-in-a-Haystack)",
        "",
        "| Config | Length | Beginning (10%) | Middle (50%) | End (90%) |",
        "|---|---|---:|---:|---:|",
    ]
    for lb in labels:
        for length in [1024, 2048, 3072, 3840]:
            b = needle_grid[lb].get(("beginning", length), [])
            mid = needle_grid[lb].get(("middle", length), [])
            e = needle_grid[lb].get(("end", length), [])
            fb = f"{100*sum(b)/len(b):.0f}%" if b else "-"
            fm = f"{100*sum(mid)/len(mid):.0f}%" if mid else "-"
            fe = f"{100*sum(e)/len(e):.0f}%" if e else "-"
            lines.append(f"| `{lb}` | {length} | {fb} | {fm} | {fe} |")

    lines += [
        "",
        "![Needle Heatmap](results/needle_heatmap.png)",
        "",
        "## 3. Inference Latency & Memory Usage",
        "",
        "![Latency and VRAM](results/latency_vram.png)",
        "",
        "## 4. Documented Failure Cases & Possible Improvements",
        "",
    ]
    if not failures:
        lines.append("- No failures recorded in this run.")
    else:
        for idx, fc in enumerate(failures[:5], start=1):
            lines += [
                f"### Failure Case {idx}: `{fc['config']}` on `{fc['id']}` ({fc['task']}, ~{fc['prompt_tokens']} prompt tokens)",
                f"- **Observation:** {fc['reason']}",
                f"- **Output snippet:** `{fc['snippet']}`",
                f"- **Root cause & improvement:** {fc['improvement']}",
                "",
            ]
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-server-url", default="http://localhost:8001")
    parser.add_argument("--only-base", action="store_true", help="Evaluate base & rope only (before adapter is mounted)")
    parser.add_argument("--max-per-split", type=int, default=0)
    args = parser.parse_args()

    configs = [c for c in DEFAULT_CONFIGS if c[1] in ("base", "rope")] if args.only_base else DEFAULT_CONFIGS
    labels = [c[0] for c in configs]

    test_short = load_jsonl(DATA_DIR / "test_short.jsonl")
    test_ext = load_jsonl(DATA_DIR / "test_extended.jsonl")
    test_needle = load_jsonl(DATA_DIR / "test_needle.jsonl")

    if args.max_per_split > 0:
        def trim(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
            ext = [r for r in rows if r["task"] == "extract"][: max(1, n // 2)]
            qa = [r for r in rows if r["task"] == "qa"][: max(1, n // 2)]
            return ext + qa
        test_short = trim(test_short, args.max_per_split)
        test_ext = trim(test_ext, args.max_per_split)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    summary: dict[str, Any] = {}
    needle_grid: dict[str, dict[tuple[str, int], list[float]]] = {lb: defaultdict(list) for lb in labels}
    failures: list[dict[str, Any]] = []
    all_preds: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    with httpx.Client() as client:
        for label, mode, ctx_limit in configs:
            print(f"\n=== Evaluating {label} (mode={mode}, context_limit={ctx_limit}) ===")
            latencies, tps_list = [], []
            peak_vram = 0.0
            short_valid, short_facc, short_qa_kw = [], [], []
            ext_valid, ext_facc, ext_qa_kw = [], [], []
            needle_hits = []

            for split_name, rows in [("short", test_short), ("extended", test_ext)]:
                for r in rows:
                    if r["task"] == "extract":
                        msgs = to_chat_messages(
                            EXTRACT_PROMPT.format_messages(schema=get_extraction_schema_prompt(), document=r["document"])
                        )
                        gen = call_model_server(client, args.model_server_url, mode, ctx_limit, msgs, max_new_tokens=360)
                        parsed, valid, errs = parse_contract_json(gen["text"])
                        sc = score_extraction(parsed, r["extraction"])
                        if split_name == "short":
                            short_valid.append(float(valid))
                            short_facc.append(sc["field_acc"])
                        else:
                            ext_valid.append(float(valid))
                            ext_facc.append(sc["field_acc"])
                        all_preds.append({
                            "config": label, "split": split_name, "id": r["id"], "task": "extract",
                            "prompt_tokens": gen["prompt_tokens"], "truncated": gen["truncated"],
                            "latency_ms": gen["latency_ms"], "tps": gen["tokens_per_sec"],
                            "peak_vram_mb": gen["peak_vram_mb"], "schema_valid": valid,
                            "errors": errs, "field_acc": round(sc["field_acc"], 4), "output": gen["text"],
                        })
                        if not valid and len([f for f in failures if f["category"] == "schema"]) < 2:
                            failures.append({
                                "category": "schema", "config": label, "id": r["id"], "task": "extract",
                                "prompt_tokens": gen["prompt_tokens"],
                                "reason": f"Schema validation failed ({'; '.join(errs[:2])}).",
                                "snippet": gen["text"].replace("\n", " ")[:220],
                                "improvement": "Use the QLoRA adapter + LangChain 1-shot Pydantic repair retry (or constrained JSON decoding).",
                            })
                    else:
                        msgs = to_chat_messages(
                            QA_PROMPT.format_messages(history_block="", document=r["document"], question=r["question"])
                        )
                        gen = call_model_server(client, args.model_server_url, mode, ctx_limit, msgs, max_new_tokens=96)
                        sc = score_qa(gen["text"], r["expected_keywords"], r["answer"])
                        if split_name == "short":
                            short_qa_kw.append(sc["kw_recall"])
                        else:
                            ext_qa_kw.append(sc["kw_recall"])
                        all_preds.append({
                            "config": label, "split": split_name, "id": r["id"], "task": "qa",
                            "position": r.get("position"), "prompt_tokens": gen["prompt_tokens"],
                            "truncated": gen["truncated"], "latency_ms": gen["latency_ms"],
                            "tps": gen["tokens_per_sec"], "peak_vram_mb": gen["peak_vram_mb"],
                            "kw_recall": round(sc["kw_recall"], 4), "token_f1": round(sc["token_f1"], 4),
                            "output": gen["text"],
                        })
                    latencies.append(float(gen["latency_ms"]))
                    tps_list.append(float(gen["tokens_per_sec"]))
                    peak_vram = max(peak_vram, float(gen["peak_vram_mb"]))

            for r in test_needle:
                msgs = to_chat_messages(
                    QA_PROMPT.format_messages(history_block="", document=r["document"], question=r["question"])
                )
                gen = call_model_server(client, args.model_server_url, mode, ctx_limit, msgs, max_new_tokens=64)
                hit = float(_norm_str(r["expected_value"]) in _norm_str(gen["text"]))
                needle_hits.append(hit)
                needle_grid[label][(r["position"], int(r["target_tokens"]))].append(hit)
                latencies.append(float(gen["latency_ms"]))
                tps_list.append(float(gen["tokens_per_sec"]))
                peak_vram = max(peak_vram, float(gen["peak_vram_mb"]))
                all_preds.append({
                    "config": label, "split": "needle", "id": r["id"], "task": "needle_qa",
                    "target_tokens": r["target_tokens"], "position": r["position"],
                    "prompt_tokens": gen["prompt_tokens"], "truncated": gen["truncated"],
                    "expected": r["expected_value"], "hit": hit, "latency_ms": gen["latency_ms"],
                    "output": gen["text"],
                })
                if hit == 0.0 and len([f for f in failures if f["category"] == "needle"]) < 2:
                    failures.append({
                        "category": "needle", "config": label, "id": r["id"], "task": "needle_qa",
                        "prompt_tokens": gen["prompt_tokens"],
                        "reason": f"Missed needle '{r['expected_value']}' at {r['position']} ({int(r['depth']*100)}%) of {r['target_tokens']}-token doc (truncated={gen['truncated']}).",
                        "snippet": gen["text"].replace("\n", " ")[:220],
                        "improvement": "Increase context_limit to 4096+ (fits directly inside Qwen2.5 32K native window) or enable LangChain chunked retrieval for overflow documents.",
                    })

            lat_sorted = sorted(latencies)
            summary[label] = {
                "short_schema_valid": float(np.mean(short_valid)) if short_valid else 0.0,
                "ext_schema_valid": float(np.mean(ext_valid)) if ext_valid else 0.0,
                "short_field_acc": float(np.mean(short_facc)) if short_facc else 0.0,
                "ext_field_acc": float(np.mean(ext_facc)) if ext_facc else 0.0,
                "short_qa_kw": float(np.mean(short_qa_kw)) if short_qa_kw else 0.0,
                "ext_qa_kw": float(np.mean(ext_qa_kw)) if ext_qa_kw else 0.0,
                "needle_recall": float(np.mean(needle_hits)) if needle_hits else 0.0,
                "latency_p50_ms": round(statistics.median(lat_sorted), 1) if lat_sorted else 0.0,
                "latency_p95_ms": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 1) if lat_sorted else 0.0,
                "avg_tps": round(float(np.mean(tps_list)), 2) if tps_list else 0.0,
                "peak_vram_mb": round(peak_vram, 1),
            }
            print(f"  -> {summary[label]}")

    (RESULTS_DIR / "raw_predictions.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in all_preds) + "\n", encoding="utf-8"
    )
    (RESULTS_DIR / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (RESULTS_DIR / "summary_table.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["config"] + list(next(iter(summary.values())).keys()))
        writer.writeheader()
        for lb in labels:
            writer.writerow({"config": lb, **summary[lb]})

    make_plots(summary, needle_grid, labels)
    write_report(summary, needle_grid, failures, labels)
    print(f"\nDone in {time.perf_counter() - t0:.1f}s -> {REPORT_PATH}")


if __name__ == "__main__":
    main()

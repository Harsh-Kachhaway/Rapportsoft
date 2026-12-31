"""Optional RoPE scaling configuration helpers for HuggingFace causal LMs.

Note:
  - Qwen2.5-3B-Instruct natively supports 32,768 tokens, so ROPE_SCALING_TYPE='none' is recommended.
  - When serving a shorter-context model (e.g. TinyLlama-1.1B with 2,048 native context),
    set ROPE_SCALING_TYPE='dynamic' or 'yarn' and ROPE_FACTOR=2.0 to extend the window cleanly.
"""

from __future__ import annotations

from typing import Any


VALID_ROPE_TYPES = {"none", "linear", "dynamic", "yarn"}


def build_rope_scaling_config(
    rope_scaling_type: str,
    rope_factor: float,
    native_max_context: int,
) -> dict[str, Any] | None:
    """Return a transformers >= 4.42 compatible rope_scaling dict, or None if disabled."""
    norm = (rope_scaling_type or "none").strip().lower()
    if norm in ("none", "default", ""):
        return None
    if norm not in VALID_ROPE_TYPES:
        raise ValueError(f"Unsupported ROPE_SCALING_TYPE='{rope_scaling_type}'. Choose from {sorted(VALID_ROPE_TYPES)}.")
    if rope_factor <= 1.0:
        return None

    cfg: dict[str, Any] = {
        "rope_type": norm,
        "factor": float(rope_factor),
    }
    if norm == "yarn":
        cfg["original_max_position_embeddings"] = int(native_max_context)
    return cfg

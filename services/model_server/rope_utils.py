"""Runtime RoPE vs No-RoPE configuration and zero-reload switcher for Qwen2 / Llama models.

Works directly with transformers >= 4.48 RotaryEmbedding internals:
  - self.rope_type
  - self.rope_init_fn
  - self.inv_freq (buffer)
  - self.original_inv_freq
  - self.attention_scaling
  - self.max_seq_len_cached
  - self.original_max_seq_len
  - self.config.rope_scaling

Allows instant toggling between 'default' (No-RoPE scaling) and 'yarn' / 'dynamic' / 'linear'
without duplicating model weights in VRAM.
"""

from __future__ import annotations

import copy
from contextlib import contextmanager
from typing import Any, Iterator

import torch
from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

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
        raise ValueError(
            f"Unsupported ROPE_SCALING_TYPE='{rope_scaling_type}'. Choose from {sorted(VALID_ROPE_TYPES)}."
        )
    if rope_factor <= 1.0:
        return None

    cfg: dict[str, Any] = {
        "rope_type": norm,
        "factor": float(rope_factor),
    }
    if norm == "yarn":
        cfg["original_max_position_embeddings"] = int(native_max_context)
    return cfg


def get_rotary_emb(model: Any) -> Any:
    """Locate the shared rotary_emb module on plain CausalLM or PEFT-wrapped PeftModel."""
    target = model.get_base_model() if hasattr(model, "get_base_model") else model
    if hasattr(target, "model") and hasattr(target.model, "rotary_emb"):
        return target.model.rotary_emb
    raise AttributeError(f"Could not locate rotary_emb on {type(target).__name__}")


class RoPESwitcher:
    """Precomputes default (No-RoPE) and scaled RoPE states for zero-reload toggling."""

    def __init__(
        self,
        model: Any,
        base_config: Any,
        rope_scaling_type: str,
        rope_factor: float,
        native_max_context: int,
    ) -> None:
        self.rotary_emb = get_rotary_emb(model)
        self.native_max_context = int(native_max_context)
        self.scaled_cfg = build_rope_scaling_config(rope_scaling_type, rope_factor, self.native_max_context)
        self.device = self.rotary_emb.inv_freq.device

        # Snapshot untouched native ("default") RoPE state
        default_cfg_obj = copy.deepcopy(base_config)
        default_cfg_obj.rope_scaling = None
        default_cfg_obj.max_position_embeddings = self.native_max_context
        default_inv, default_scale = ROPE_INIT_FUNCTIONS["default"](default_cfg_obj, self.device)
        self._default_state = {
            "rope_type": "default",
            "rope_factor": 1.0,
            "rope_scaling": None,
            "max_pos": self.native_max_context,
            "config": default_cfg_obj,
            "inv_freq": default_inv.to(self.device),
            "attention_scaling": float(default_scale),
        }

        # Precompute scaled RoPE state (if configured)
        if self.scaled_cfg is not None:
            r_type = self.scaled_cfg["rope_type"]
            r_factor = float(self.scaled_cfg["factor"])
            scaled_cfg_obj = copy.deepcopy(base_config)
            scaled_cfg_obj.rope_scaling = copy.deepcopy(self.scaled_cfg)
            scaled_cfg_obj.max_position_embeddings = int(self.native_max_context * r_factor)
            scaled_inv, scaled_scale = ROPE_INIT_FUNCTIONS[r_type](scaled_cfg_obj, self.device)
            self._scaled_state = {
                "rope_type": r_type,
                "rope_factor": r_factor,
                "rope_scaling": copy.deepcopy(self.scaled_cfg),
                "max_pos": scaled_cfg_obj.max_position_embeddings,
                "config": scaled_cfg_obj,
                "inv_freq": scaled_inv.to(self.device),
                "attention_scaling": float(scaled_scale),
            }
        else:
            self._scaled_state = None

        self.active_state = self._default_state

    @property
    def scaling_available(self) -> bool:
        return self._scaled_state is not None

    @property
    def scaled_info(self) -> dict[str, Any]:
        if self._scaled_state is None:
            return {"enabled": False, "rope_type": "default", "factor": 1.0, "attention_scaling": 1.0}
        return {
            "enabled": True,
            "rope_type": self._scaled_state["rope_type"],
            "factor": self._scaled_state["rope_factor"],
            "attention_scaling": round(self._scaled_state["attention_scaling"], 4),
            "effective_max_position_embeddings": self._scaled_state["max_pos"],
        }

    def _apply(self, state: dict[str, Any]) -> None:
        emb = self.rotary_emb
        emb.rope_type = state["rope_type"]
        emb.rope_init_fn = ROPE_INIT_FUNCTIONS[state["rope_type"]]
        emb.config = state["config"]
        emb.max_seq_len_cached = state["max_pos"]
        emb.original_max_seq_len = self.native_max_context
        emb.attention_scaling = state["attention_scaling"]
        inv_copy = state["inv_freq"].clone()
        emb.register_buffer("inv_freq", inv_copy, persistent=False)
        emb.original_inv_freq = inv_copy
        self.active_state = state

    @contextmanager
    def use(self, rope_enabled: bool) -> Iterator[dict[str, Any]]:
        """Temporarily switch between scaled RoPE (True) and native No-RoPE (False)."""
        prev = self.active_state
        target = self._scaled_state if (rope_enabled and self._scaled_state is not None) else self._default_state
        self._apply(target)
        try:
            yield {
                "rope_enabled": target is self._scaled_state and self._scaled_state is not None,
                "rope_type": target["rope_type"],
                "rope_factor": target["rope_factor"],
                "attention_scaling": round(target["attention_scaling"], 4),
                "inv_freq_norm": round(float(torch.linalg.vector_norm(target["inv_freq"].float()).item()), 6),
            }
        finally:
            self._apply(prev)

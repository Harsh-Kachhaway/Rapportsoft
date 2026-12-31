"""Runtime RoPE vs No-RoPE configuration and zero-reload switcher for Qwen2 / Llama models.

Compatible with BOTH transformers 4.x (`rope_scaling`, 2-arg ROPE_INIT_FUNCTIONS)
and transformers 5.x (`rope_parameters`, 1-arg ROPE_INIT_FUNCTIONS, no 'default' key).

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
    """Return a transformers 4.x / 5.x compatible rope_scaling dict, or None if disabled."""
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


def _compute_scaled_rope(rope_type: str, cfg_obj: Any, device: torch.device) -> tuple[torch.Tensor, float]:
    """Call ROPE_INIT_FUNCTIONS cleanly across transformers 4.x (2-arg) and 5.x (1-arg)."""
    fn = ROPE_INIT_FUNCTIONS[rope_type]
    try:
        inv_freq, attn_scale = fn(cfg_obj)
    except TypeError:
        inv_freq, attn_scale = fn(cfg_obj, device)
    return inv_freq.to(device), float(attn_scale)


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
        self._is_v5 = hasattr(self.rotary_emb, "compute_default_rope_parameters") or hasattr(
            base_config, "rope_parameters"
        )

        # Snapshot untouched native ("default") RoPE state directly from loaded module
        default_cfg_obj = copy.deepcopy(base_config)
        default_cfg_obj.max_position_embeddings = self.native_max_context
        if self._is_v5 and hasattr(default_cfg_obj, "rope_parameters"):
            rp = dict(getattr(default_cfg_obj, "rope_parameters", None) or {})
            rp["rope_type"] = "default"
            rp.pop("factor", None)
            default_cfg_obj.rope_parameters = rp
        else:
            default_cfg_obj.rope_scaling = None

        self._default_state = {
            "rope_type": "default",
            "rope_factor": 1.0,
            "max_pos": self.native_max_context,
            "config": default_cfg_obj,
            "inv_freq": self.rotary_emb.inv_freq.detach().clone().to(self.device),
            "attention_scaling": float(self.rotary_emb.attention_scaling),
        }

        # Precompute scaled RoPE state (if configured)
        if self.scaled_cfg is not None:
            r_type = self.scaled_cfg["rope_type"]
            r_factor = float(self.scaled_cfg["factor"])
            scaled_cfg_obj = copy.deepcopy(base_config)
            scaled_cfg_obj.max_position_embeddings = int(self.native_max_context * r_factor)

            if self._is_v5 and hasattr(scaled_cfg_obj, "rope_parameters"):
                rope_theta = getattr(scaled_cfg_obj, "rope_theta", None)
                if rope_theta is None and isinstance(getattr(base_config, "rope_parameters", None), dict):
                    rope_theta = base_config.rope_parameters.get("rope_theta", 1000000.0)
                rp = dict(self.scaled_cfg)
                if rope_theta is not None:
                    rp["rope_theta"] = float(rope_theta)
                scaled_cfg_obj.rope_parameters = rp
            else:
                scaled_cfg_obj.rope_scaling = copy.deepcopy(self.scaled_cfg)

            scaled_inv, scaled_scale = _compute_scaled_rope(r_type, scaled_cfg_obj, self.device)
            self._scaled_state = {
                "rope_type": r_type,
                "rope_factor": r_factor,
                "max_pos": scaled_cfg_obj.max_position_embeddings,
                "config": scaled_cfg_obj,
                "inv_freq": scaled_inv.detach().clone().to(self.device),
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
        r_type = state["rope_type"]
        emb.rope_type = r_type
        if r_type == "default" and hasattr(emb, "compute_default_rope_parameters"):
            emb.rope_init_fn = emb.compute_default_rope_parameters
        elif r_type in ROPE_INIT_FUNCTIONS:
            emb.rope_init_fn = ROPE_INIT_FUNCTIONS[r_type]
        emb.config = state["config"]
        emb.max_seq_len_cached = state["max_pos"]
        emb.original_max_seq_len = self.native_max_context
        emb.attention_scaling = state["attention_scaling"]
        inv_copy = state["inv_freq"].clone().to(self.device)
        if "inv_freq" in emb._buffers:
            emb._buffers["inv_freq"] = inv_copy
        else:
            emb.register_buffer("inv_freq", inv_copy, persistent=False)
        if "original_inv_freq" in emb._buffers:
            emb._buffers["original_inv_freq"] = inv_copy.clone()
        else:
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

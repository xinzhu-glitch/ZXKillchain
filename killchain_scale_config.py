from __future__ import annotations

import json
from pathlib import Path
from typing import Any


CONFIG_PATH = Path(__file__).resolve().parent / "scenario_scale_config.json"


def load_config() -> dict[str, Any]:
    """Load the unified scale/algorithm configuration for all phases."""
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def _resolve_phase4_war_scale(scale_cfg: dict[str, Any], war_scale: int | None) -> dict[str, Any]:
    presets = scale_cfg.get("war_scale_presets")
    if not isinstance(presets, dict):
        return scale_cfg

    default_scale = int(scale_cfg.get("default_war_scale", 0))
    selected_scale = default_scale if war_scale is None else int(war_scale)
    preset_key = str(selected_scale)
    if preset_key not in presets:
        raise ValueError(f"Unsupported phase4 war_scale={selected_scale}, expected one of {sorted(presets.keys())}")

    merged = {
        key: value
        for key, value in scale_cfg.items()
        if key not in {"war_scale_presets"}
    }
    merged.update(presets[preset_key])
    merged["war_scale"] = selected_scale
    return merged


def get_phase_scale(phase_name: str, war_scale: int | None = None) -> dict[str, Any]:
    cfg = load_config()
    if phase_name not in cfg:
        raise KeyError(f"Phase config '{phase_name}' not found in {CONFIG_PATH}")
    scale_cfg = cfg[phase_name]
    if phase_name == "phase4":
        return _resolve_phase4_war_scale(scale_cfg, war_scale)
    return scale_cfg


def get_algorithm_config(phase_name: str) -> dict[str, Any]:
    cfg = load_config()
    alg_cfg = cfg.get("algorithms", {})
    if phase_name not in alg_cfg:
        raise KeyError(f"Algorithm config '{phase_name}' not found in {CONFIG_PATH}")
    return alg_cfg[phase_name]

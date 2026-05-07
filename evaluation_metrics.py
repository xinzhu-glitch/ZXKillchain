from __future__ import annotations

from collections import defaultdict
from typing import Any, Sequence

import numpy as np


def _get_step_id(assignment: Any) -> int:
    if hasattr(assignment, "global_step"):
        return int(getattr(assignment, "global_step"))
    if hasattr(assignment, "step"):
        return int(getattr(assignment, "step"))
    return 0


def compute_comprehensive_metrics(
    assignments: Sequence[Any],
    strike_units: Sequence[Any],
    recon_units: Sequence[Any],
    command_units: Sequence[Any],
    total_targets: int,
    total_steps: int,
    targets_neutralized: int | None = None,
) -> dict[str, float]:
    strike_map = {item.name: item for item in strike_units}
    recon_map = {item.name: item for item in recon_units}
    command_map = {item.name: item for item in command_units}

    launch_strikes = [strike for item in assignments for strike in getattr(item, "strikes", [])]
    unique_strikes = set(launch_strikes)

    weapon_cost = sum(float(strike_map[name].ammo_cost) for name in launch_strikes if name in strike_map)
    weapon_cost_unique = sum(float(strike_map[name].ammo_cost) for name in unique_strikes if name in strike_map)

    step_recon_usage: dict[int, set[str]] = defaultdict(set)
    step_command_usage: dict[int, set[str]] = defaultdict(set)
    for item in assignments:
        step_id = _get_step_id(item)
        step_recon_usage[step_id].add(getattr(item, "recon", ""))
        step_command_usage[step_id].add(getattr(item, "command", ""))

    threat_damage = 0.0
    for step_id in set(step_recon_usage.keys()) | set(step_command_usage.keys()):
        threat_damage += sum(
            float(recon_map[name].cost) * float(recon_map[name].threat)
            for name in step_recon_usage.get(step_id, set())
            if name in recon_map
        )
        threat_damage += sum(
            float(command_map[name].cost) * float(command_map[name].threat)
            for name in step_command_usage.get(step_id, set())
            if name in command_map
        )

    used_recon = {getattr(item, "recon", "") for item in assignments}
    used_command = {getattr(item, "command", "") for item in assignments}
    threat_damage_unique = sum(
        float(recon_map[name].cost) * float(recon_map[name].threat)
        for name in used_recon
        if name in recon_map
    ) + sum(
        float(command_map[name].cost) * float(command_map[name].threat)
        for name in used_command
        if name in command_map
    )

    strike_efficiency = sum(
        float(getattr(item, "target_value", 0.0)) * float(getattr(item, "kill_probability", 0.0))
        for item in assignments
    )
    kill_probs = [float(getattr(item, "kill_probability", 0.0)) for item in assignments]

    covered_targets = {getattr(item, "target", "") for item in assignments}
    target_coverage_ratio = len(covered_targets) / max(1, int(total_targets))

    avg_kill_probability = float(np.mean(kill_probs)) if kill_probs else 0.0
    kill_probability_std = float(np.std(kill_probs)) if kill_probs else 0.0
    avg_strikes_per_assignment = len(launch_strikes) / max(1, len(assignments))
    assignments_per_step = len(assignments) / max(1, int(total_steps))

    denominator = weapon_cost + threat_damage
    resource_efficiency = strike_efficiency / denominator if denominator > 1e-9 else 0.0
    combat_effect_score = strike_efficiency - weapon_cost - threat_damage

    metrics: dict[str, float] = {
        "strike_efficiency": round(strike_efficiency, 4),
        "weapon_cost": round(weapon_cost, 4),
        "threat_damage": round(threat_damage, 4),
        "weapon_cost_unique": round(weapon_cost_unique, 4),
        "threat_damage_unique": round(threat_damage_unique, 4),
        "target_coverage_ratio": round(target_coverage_ratio, 4),
        "avg_kill_probability": round(avg_kill_probability, 4),
        "kill_probability_std": round(kill_probability_std, 4),
        "avg_strikes_per_assignment": round(avg_strikes_per_assignment, 4),
        "assignments_per_step": round(assignments_per_step, 4),
        "resource_efficiency": round(resource_efficiency, 4),
        "combat_effect_score": round(combat_effect_score, 4),
    }

    if targets_neutralized is not None:
        metrics["target_neutralization_rate"] = round(float(targets_neutralized) / max(1, int(total_targets)), 4)

    mission_values = {getattr(item, "mission", None) for item in assignments if hasattr(item, "mission")}
    if mission_values:
        for mission in sorted(m for m in mission_values if isinstance(m, str)):
            mission_items = [item for item in assignments if getattr(item, "mission", None) == mission]
            mission_efficiency = sum(
                float(getattr(item, "target_value", 0.0)) * float(getattr(item, "kill_probability", 0.0))
                for item in mission_items
            )
            metrics[f"{mission}_assignments"] = float(len(mission_items))
            metrics[f"{mission}_efficiency"] = round(mission_efficiency, 4)

    return metrics

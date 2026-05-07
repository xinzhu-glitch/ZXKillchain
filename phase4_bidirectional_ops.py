from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch

from evaluation_metrics import compute_comprehensive_metrics
from killchain_scale_config import get_algorithm_config, get_phase_scale

from phase1_static_single_wave import (
    CommandUnit,
    ReconUnit,
    StrikeUnit,
    compute_kill_probability,
    target_commandable,
    target_detectable,
    target_strikeable,
)


RESULT_DIR = Path(__file__).resolve().parent / "results" / "phase4"


# Phase4 solves attack-defense coupling in one optimization loop. One candidate
# set includes both defensive and offensive options, then a joint BGWO solves
# resource conflicts in the same step.


@dataclass(frozen=True)
class DynamicTarget:
    name: str
    mission: str
    category: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    value: float
    damage_threshold: float
    active: bool = True


@dataclass(frozen=True)
class CandidateAssignment:
    mission: str
    target: str
    recon: str
    command: str
    strikes: list[str]
    kill_probability: float
    target_value: float
    score: float


@dataclass(frozen=True)
class StepAssignment:
    step: int
    mission: str
    target: str
    recon: str
    command: str
    strikes: list[str]
    kill_probability: float
    target_value: float
    target_position: tuple[float, float]


@dataclass(frozen=True)
class StepRecord:
    step: int
    defense_priority_used: float
    offense_priority_used: float
    active_blue_before: int
    active_red_before: int
    defense_assignments: int
    offense_assignments: int
    contention_count: int
    neutralized_blue: int
    neutralized_red: int
    active_blue_after: int
    active_red_after: int
    key_assets_remaining: int


@dataclass
class ResourceState:
    strike_ammo: dict[str, int]
    strike_cooldown: dict[str, int]
    recon_active: set[str]
    command_active: set[str]
    key_assets_remaining: int


@dataclass(frozen=True)
class Phase4Scenario:
    recon_units: list[ReconUnit]
    command_units: list[CommandUnit]
    strike_units: list[StrikeUnit]
    recon_command_links: np.ndarray
    command_strike_links: np.ndarray
    blue_targets: list[DynamicTarget]
    red_targets: list[DynamicTarget]
    dt: float
    total_steps: int
    strike_ammo_init: int
    strike_cooldown_steps: int
    key_assets_init: int
    defense_priority: float
    offense_priority: float
    war_scale: int
    penetration_outer_x: float
    penetration_inner_x: float
    penetration_distance_power: float
    penetration_probabilities: dict[str, float]
    rng_seed: int


@dataclass(frozen=True)
class Phase4RuntimeOptions:
    enable_dynamic_priority: bool = False
    defense_boost: float = 0.8
    critical_asset_ratio: float = 0.6


def _to_xy(value: list[float] | tuple[float, float]) -> tuple[float, float]:
    return float(value[0]), float(value[1])


def _load_recon_units(cfg_items: list[dict]) -> list[ReconUnit]:
    return [
        ReconUnit(
            name=str(item["name"]),
            position=_to_xy(item["position"]),
            detect_range=float(item["detect_range"]),
            detect_prob=float(item["detect_prob"]),
            cost=float(item["cost"]),
            threat=float(item["threat"]),
            capacity=int(item["capacity"]),
        )
        for item in cfg_items
    ]


def _load_command_units(cfg_items: list[dict]) -> list[CommandUnit]:
    return [
        CommandUnit(
            name=str(item["name"]),
            position=_to_xy(item["position"]),
            command_range=float(item["command_range"]),
            command_prob=float(item["command_prob"]),
            cost=float(item["cost"]),
            threat=float(item["threat"]),
            capacity=int(item["capacity"]),
        )
        for item in cfg_items
    ]


def _load_strike_units(cfg_items: list[dict]) -> list[StrikeUnit]:
    return [
        StrikeUnit(
            name=str(item["name"]),
            position=_to_xy(item["position"]),
            strike_range=float(item["strike_range"]),
            hit_prob=float(item["hit_prob"]),
            ammo_cost=float(item["ammo_cost"]),
        )
        for item in cfg_items
    ]


def _load_dynamic_targets(cfg_items: list[dict]) -> list[DynamicTarget]:
    return [
        DynamicTarget(
            name=str(item["name"]),
            mission=str(item["mission"]),
            category=str(item["category"]),
            position=_to_xy(item["position"]),
            velocity=_to_xy(item["velocity"]),
            value=float(item["value"]),
            damage_threshold=float(item["damage_threshold"]),
        )
        for item in cfg_items
    ]


def _expand_recon_units(base_units: list[ReconUnit], count: int) -> list[ReconUnit]:
    expanded: list[ReconUnit] = []
    for idx in range(count):
        base = base_units[idx % len(base_units)]
        layer = idx // len(base_units)
        expanded.append(replace(base, name=f"R{idx + 1}", position=(base.position[0] + 2.0 * layer, base.position[1] + 3.0 * layer)))
    return expanded


def _expand_command_units(base_units: list[CommandUnit], count: int) -> list[CommandUnit]:
    expanded: list[CommandUnit] = []
    for idx in range(count):
        base = base_units[idx % len(base_units)]
        layer = idx // len(base_units)
        expanded.append(replace(base, name=f"C{idx + 1}", position=(base.position[0] + 2.0 * layer, base.position[1] + 3.0 * layer)))
    return expanded


def _expand_strike_units(base_units: list[StrikeUnit], count: int) -> list[StrikeUnit]:
    expanded: list[StrikeUnit] = []
    for idx in range(count):
        base = base_units[idx % len(base_units)]
        layer = idx // len(base_units)
        expanded.append(replace(base, name=f"S{idx + 1}", position=(base.position[0] + 1.5 * layer, base.position[1] + 2.5 * layer)))
    return expanded


def _build_relation_matrix(rows: int, cols: int, pattern_stride: int) -> np.ndarray:
    matrix = np.ones((rows, cols), dtype=int)
    for i in range(rows):
        for j in range(cols):
            if (i + pattern_stride * j) % 5 == 0:
                matrix[i, j] = 0
    for i in range(rows):
        if np.sum(matrix[i, :]) == 0:
            matrix[i, i % cols] = 1
    for j in range(cols):
        if np.sum(matrix[:, j]) == 0:
            matrix[j % rows, j] = 1
    return matrix


def _expand_dynamic_targets(base_targets: list[DynamicTarget], count: int, prefix: str) -> list[DynamicTarget]:
    expanded: list[DynamicTarget] = []
    for idx in range(count):
        base = base_targets[idx % len(base_targets)]
        layer = idx // len(base_targets)
        vx, vy = base.velocity
        expanded.append(
            replace(
                base,
                name=f"{prefix}{idx + 1}",
                position=(base.position[0] + 4.0 * layer, base.position[1] + 2.0 * layer),
                velocity=(vx * (1.0 + 0.03 * layer), vy * (1.0 + 0.03 * layer)),
            )
        )
    return expanded


def build_phase4_scenario(war_scale: int = 0) -> Phase4Scenario:
    scale_cfg = get_phase_scale("phase4", war_scale=war_scale)
    m1 = int(scale_cfg["m1"])
    m2 = int(scale_cfg["m2"])
    m3 = int(scale_cfg["m3"])

    recon_units = _load_recon_units(scale_cfg["recon_units_base"])
    command_units = _load_command_units(scale_cfg["command_units_base"])
    strike_units = _load_strike_units(scale_cfg["strike_units_base"])

    recon_units = _expand_recon_units(recon_units, m1)
    command_units = _expand_command_units(command_units, m2)
    strike_units = _expand_strike_units(strike_units, m3)

    recon_command_links = _build_relation_matrix(m1, m2, pattern_stride=2)
    command_strike_links = _build_relation_matrix(m2, m3, pattern_stride=3)

    blue_targets = _load_dynamic_targets(scale_cfg["blue_targets_base"])
    red_targets = _load_dynamic_targets(scale_cfg["red_targets_base"])

    blue_targets = _expand_dynamic_targets(blue_targets, int(scale_cfg["blue_targets"]), prefix="B")
    red_targets = _expand_dynamic_targets(red_targets, int(scale_cfg["red_targets"]), prefix="RNode")

    return Phase4Scenario(
        recon_units=recon_units,
        command_units=command_units,
        strike_units=strike_units,
        recon_command_links=recon_command_links,
        command_strike_links=command_strike_links,
        blue_targets=blue_targets,
        red_targets=red_targets,
        dt=float(scale_cfg["dt"]),
        total_steps=int(scale_cfg["total_steps"]),
        strike_ammo_init=int(scale_cfg["strike_ammo_init"]),
        strike_cooldown_steps=int(scale_cfg["strike_cooldown_steps"]),
        key_assets_init=int(scale_cfg["key_assets_init"]),
        defense_priority=float(scale_cfg["defense_priority"]),
        offense_priority=float(scale_cfg["offense_priority"]),
        war_scale=int(scale_cfg.get("war_scale", war_scale)),
        penetration_outer_x=float(scale_cfg["penetration_outer_x"]),
        penetration_inner_x=float(scale_cfg["penetration_inner_x"]),
        penetration_distance_power=float(scale_cfg["penetration_distance_power"]),
        penetration_probabilities={str(key): float(val) for key, val in scale_cfg["penetration_probabilities"].items()},
        rng_seed=int(scale_cfg["seed"]),
    )


def penetration_distance_factor(scenario: Phase4Scenario, target: DynamicTarget) -> float:
    outer_x = float(scenario.penetration_outer_x)
    inner_x = float(scenario.penetration_inner_x)
    if inner_x >= outer_x:
        raise ValueError("phase4 penetration model requires penetration_inner_x < penetration_outer_x")

    target_x = float(target.position[0])
    if target_x >= outer_x:
        return 0.0
    if target_x <= inner_x:
        return 1.0

    progress = (outer_x - target_x) / max(1e-6, outer_x - inner_x)
    return float(np.clip(progress, 0.0, 1.0) ** max(0.1, float(scenario.penetration_distance_power)))


def build_penetration_model_summary(scenario: Phase4Scenario) -> dict[str, float]:
    return {
        "outer_x": round(float(scenario.penetration_outer_x), 4),
        "inner_x": round(float(scenario.penetration_inner_x), 4),
        "distance_power": round(float(scenario.penetration_distance_power), 4),
    }


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def advance_target(target: DynamicTarget, dt: float) -> DynamicTarget:
    if not target.active:
        return target
    x, y = target.position
    vx, vy = target.velocity
    return replace(target, position=(x + vx * dt, y + vy * dt))


def decrement_cooldown(state: ResourceState) -> None:
    for strike_name, value in state.strike_cooldown.items():
        if value > 0:
            state.strike_cooldown[strike_name] = value - 1


def build_candidates_for_targets(
    scenario: Phase4Scenario,
    state: ResourceState,
    targets: list[DynamicTarget],
    mission: str,
    mission_priority: float,
) -> list[CandidateAssignment]:
    candidates: list[CandidateAssignment] = []

    for target in targets:
        if not target.active:
            continue

        for r_idx, recon in enumerate(scenario.recon_units):
            if recon.name not in state.recon_active:
                continue
            if not target_detectable(recon, target):
                continue

            for c_idx, command in enumerate(scenario.command_units):
                if command.name not in state.command_active:
                    continue
                if scenario.recon_command_links[r_idx, c_idx] != 1:
                    continue
                if not target_commandable(command, target):
                    continue

                linked_strikes = []
                for s_idx, strike in enumerate(scenario.strike_units):
                    if scenario.command_strike_links[c_idx, s_idx] != 1:
                        continue
                    if state.strike_ammo[strike.name] <= 0:
                        continue
                    if state.strike_cooldown[strike.name] > 0:
                        continue
                    if not target_strikeable(strike, target):
                        continue
                    linked_strikes.append(strike)

                linked_strikes.sort(key=lambda unit: unit.hit_prob, reverse=True)
                selected: list[StrikeUnit] = []
                kill_probability = 0.0
                for strike in linked_strikes:
                    selected.append(strike)
                    kill_probability = compute_kill_probability(recon, command, selected)
                    if kill_probability >= target.damage_threshold:
                        break

                if kill_probability < target.damage_threshold:
                    continue

                ammo_cost = sum(unit.ammo_cost for unit in selected)
                score = mission_priority * target.value * kill_probability - ammo_cost
                candidates.append(
                    CandidateAssignment(
                        mission=mission,
                        target=target.name,
                        recon=recon.name,
                        command=command.name,
                        strikes=[unit.name for unit in selected],
                        kill_probability=kill_probability,
                        target_value=target.value,
                        score=score,
                    )
                )

    return candidates


def decode_solution(
    scenario: Phase4Scenario,
    state: ResourceState,
    candidates: list[CandidateAssignment],
    position: np.ndarray,
) -> tuple[list[CandidateAssignment], int]:
    # Joint decoding: mission-shared resources mean defense/offense candidates
    # are filtered together under the same capacity and ammo constraints.
    recon_cap = {unit.name: unit.capacity for unit in scenario.recon_units}
    command_cap = {unit.name: unit.capacity for unit in scenario.command_units}
    recon_load = {unit.name: 0 for unit in scenario.recon_units}
    command_load = {unit.name: 0 for unit in scenario.command_units}

    selected_idx = np.where(position >= 0.5)[0].tolist()
    selected_idx.sort(key=lambda idx: candidates[idx].score, reverse=True)

    accepted: list[CandidateAssignment] = []
    used_targets: set[str] = set()
    used_strikes: set[str] = set()

    for idx in selected_idx:
        candidate = candidates[idx]
        if candidate.target in used_targets:
            continue
        if recon_load[candidate.recon] >= recon_cap[candidate.recon]:
            continue
        if command_load[candidate.command] >= command_cap[candidate.command]:
            continue
        if any(strike in used_strikes for strike in candidate.strikes):
            continue
        if any(state.strike_ammo[strike] <= 0 or state.strike_cooldown[strike] > 0 for strike in candidate.strikes):
            continue

        accepted.append(candidate)
        used_targets.add(candidate.target)
        recon_load[candidate.recon] += 1
        command_load[candidate.command] += 1
        used_strikes.update(candidate.strikes)

    conflict_count = max(0, len(selected_idx) - len(accepted))
    return accepted, conflict_count


def evaluate_solution(
    scenario: Phase4Scenario,
    state: ResourceState,
    candidates: list[CandidateAssignment],
    position: np.ndarray,
    active_blue: list[DynamicTarget],
    active_red: list[DynamicTarget],
    defense_priority: float,
    offense_priority: float,
) -> float:
    # Composite objective with asymmetric penalties: uncovered defense targets
    # are penalized harder than uncovered offense targets.
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}

    accepted, conflict_count = decode_solution(scenario, state, candidates, position)
    if not accepted:
        return -4000.0 - 1800.0 * len(active_blue) - 900.0 * len(active_red)

    defense_eff = sum(item.target_value * item.kill_probability for item in accepted if item.mission == "defense")
    offense_eff = sum(item.target_value * item.kill_probability for item in accepted if item.mission == "offense")

    strike_used = {name for item in accepted for name in item.strikes}
    recon_used = {item.recon for item in accepted}
    command_used = {item.command for item in accepted}

    ammo_cost = sum(strike_map[name].ammo_cost for name in strike_used)
    threat_cost = sum(recon_map[name].cost * recon_map[name].threat for name in recon_used) + \
        sum(command_map[name].cost * command_map[name].threat for name in command_used)

    covered_blue = {item.target for item in accepted if item.mission == "defense"}
    covered_red = {item.target for item in accepted if item.mission == "offense"}
    uncovered_blue = len(active_blue) - len(covered_blue)
    uncovered_red = len(active_red) - len(covered_red)

    return (
        float(defense_priority) * defense_eff
        + float(offense_priority) * offense_eff
        - ammo_cost
        - 0.22 * threat_cost
        - 1800.0 * uncovered_blue
        - 900.0 * uncovered_red
        - 400.0 * conflict_count
    )


def warm_seed_vector(candidates: list[CandidateAssignment], prev_assignments: list[StepAssignment] | None) -> np.ndarray | None:
    if not prev_assignments:
        return None

    prev_keys = {(item.mission, item.target, item.recon, item.command) for item in prev_assignments}
    seed = np.zeros(len(candidates), dtype=float)
    for idx, candidate in enumerate(candidates):
        key = (candidate.mission, candidate.target, candidate.recon, candidate.command)
        if key in prev_keys:
            seed[idx] = 1.0

    if np.count_nonzero(seed) == 0:
        return None
    return seed


def bgwo_joint_optimize(
    scenario: Phase4Scenario,
    state: ResourceState,
    candidates: list[CandidateAssignment],
    active_blue: list[DynamicTarget],
    active_red: list[DynamicTarget],
    defense_priority: float,
    offense_priority: float,
    prev_assignments: list[StepAssignment] | None,
    rng: np.random.Generator,
) -> list[CandidateAssignment]:
    if not candidates:
        return []

    alg_cfg = get_algorithm_config("phase4")
    n_wolves = int(alg_cfg["n_wolves"])
    n_iter = int(alg_cfg["n_iter"])
    sigmoid_gain = float(alg_cfg["sigmoid_gain"])
    n_var = len(candidates)

    wolves = rng.integers(0, 2, size=(n_wolves, n_var)).astype(float)
    seed = warm_seed_vector(candidates, prev_assignments)
    if seed is not None:
        wolves[0] = seed

    alpha = wolves[0].copy()
    beta = wolves[1].copy()
    delta = wolves[2].copy()

    for iteration in range(n_iter):
        # Alpha/Beta/Delta guide binary assignment search in joint candidate space.
        scores = np.array([
            evaluate_solution(
                scenario,
                state,
                candidates,
                wolf,
                active_blue,
                active_red,
                defense_priority,
                offense_priority,
            )
            for wolf in wolves
        ])
        order = np.argsort(scores)[::-1]
        alpha = wolves[order[0]].copy()
        beta = wolves[order[1]].copy()
        delta = wolves[order[2]].copy()

        a = 2.0 - 2.0 * iteration / max(1, n_iter - 1)
        new_wolves = np.zeros_like(wolves)
        for i in range(n_wolves):
            for j in range(n_var):
                r1, r2 = rng.random(), rng.random()
                a1 = 2.0 * a * r1 - a
                c1 = 2.0 * r2
                d_alpha = abs(c1 * alpha[j] - wolves[i, j])
                x1 = alpha[j] - a1 * d_alpha

                r1, r2 = rng.random(), rng.random()
                a2 = 2.0 * a * r1 - a
                c2 = 2.0 * r2
                d_beta = abs(c2 * beta[j] - wolves[i, j])
                x2 = beta[j] - a2 * d_beta

                r1, r2 = rng.random(), rng.random()
                a3 = 2.0 * a * r1 - a
                c3 = 2.0 * r2
                d_delta = abs(c3 * delta[j] - wolves[i, j])
                x3 = delta[j] - a3 * d_delta

                x_new = (x1 + x2 + x3) / 3.0
                # Binary projection keeps optimizer compatible with 0/1 decisions.
                prob = sigmoid(sigmoid_gain * (x_new - 0.5))
                new_wolves[i, j] = 1.0 if rng.random() < prob else 0.0

        wolves = new_wolves

    final_scores = np.array([
        evaluate_solution(
            scenario,
            state,
            candidates,
            wolf,
            active_blue,
            active_red,
            defense_priority,
            offense_priority,
        )
        for wolf in wolves
    ])
    best_idx = int(np.argmax(final_scores))
    accepted, _ = decode_solution(scenario, state, candidates, wolves[best_idx])
    return accepted


def apply_blue_penetration(
    scenario: Phase4Scenario,
    state: ResourceState,
    blue_targets: list[DynamicTarget],
    rng: np.random.Generator,
) -> int:
    losses = 0
    for target in blue_targets:
        if not target.active:
            continue
        if state.key_assets_remaining <= 0:
            break
        distance_factor = penetration_distance_factor(scenario, target)
        if distance_factor <= 0.0:
            continue
        penetration_probability = scenario.penetration_probabilities.get(target.category, 0.05) * distance_factor
        if rng.random() < penetration_probability:
            state.key_assets_remaining -= 1
            losses += 1
    return losses


def resolve_step_priorities(
    scenario: Phase4Scenario,
    state: ResourceState,
    active_blue: list[DynamicTarget],
    active_red: list[DynamicTarget],
    runtime_options: Phase4RuntimeOptions,
) -> tuple[float, float]:
    defense_priority = scenario.defense_priority
    offense_priority = scenario.offense_priority
    if not runtime_options.enable_dynamic_priority:
        return defense_priority, offense_priority

    blue_pressure = len(active_blue) / max(1, len(scenario.blue_targets))
    red_pressure = len(active_red) / max(1, len(scenario.red_targets))
    key_asset_loss = 1.0 - state.key_assets_remaining / max(1, scenario.key_assets_init)

    pressure = 0.55 * blue_pressure + 0.45 * key_asset_loss
    critical_assets = max(1, int(np.ceil(runtime_options.critical_asset_ratio * scenario.key_assets_init)))
    if state.key_assets_remaining <= critical_assets:
        pressure = min(1.0, pressure + 0.2)

    defense_priority *= 1.0 + max(0.0, runtime_options.defense_boost) * pressure
    offense_priority *= max(0.2, 1.0 - 0.65 * pressure + 0.2 * red_pressure)
    return defense_priority, offense_priority


def run_phase4_simulation(
    scenario: Phase4Scenario,
    runtime_options: Phase4RuntimeOptions | None = None,
) -> tuple[list[StepRecord], list[StepAssignment], list[tuple[int, int]], list[tuple[int, int]], dict]:
    options = runtime_options or Phase4RuntimeOptions()
    rng = np.random.default_rng(scenario.rng_seed)
    state = ResourceState(
        strike_ammo={unit.name: scenario.strike_ammo_init for unit in scenario.strike_units},
        strike_cooldown={unit.name: 0 for unit in scenario.strike_units},
        recon_active={unit.name for unit in scenario.recon_units},
        command_active={unit.name for unit in scenario.command_units},
        key_assets_remaining=scenario.key_assets_init,
    )

    blue_targets = [replace(item) for item in scenario.blue_targets]
    red_targets = [replace(item) for item in scenario.red_targets]

    step_records: list[StepRecord] = []
    assignment_logs: list[StepAssignment] = []
    ammo_timeline: list[tuple[int, int]] = []
    key_timeline: list[tuple[int, int]] = []
    strike_usage: dict[str, list[dict]] = defaultdict(list)
    strike_cooldown_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    strike_contention_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)

    prev_assignments: list[StepAssignment] | None = None

    for step in range(scenario.total_steps):
        decrement_cooldown(state)

        active_blue = [item for item in blue_targets if item.active]
        active_red = [item for item in red_targets if item.active]

        if not active_blue and not active_red:
            break

        defense_priority, offense_priority = resolve_step_priorities(
            scenario,
            state,
            active_blue,
            active_red,
            options,
        )

        defense_candidates = build_candidates_for_targets(
            scenario,
            state,
            active_blue,
            mission="defense",
            mission_priority=defense_priority,
        )
        offense_candidates = build_candidates_for_targets(
            scenario,
            state,
            active_red,
            mission="offense",
            mission_priority=offense_priority,
        )
        all_candidates = defense_candidates + offense_candidates

        defense_demand = {strike for item in defense_candidates for strike in item.strikes}
        offense_demand = {strike for item in offense_candidates for strike in item.strikes}
        contention_strikes = defense_demand & offense_demand
        for strike_name in contention_strikes:
            strike_contention_windows[strike_name].append((step, 1))

        # A single optimizer call allocates scarce resources between two
        # mission sets (defense/offense) in the same time step.
        selected = bgwo_joint_optimize(
            scenario,
            state,
            all_candidates,
            active_blue,
            active_red,
            defense_priority,
            offense_priority,
            prev_assignments,
            rng,
        )

        selected_map = {(item.mission, item.target): item for item in selected}

        defense_assignments = 0
        offense_assignments = 0
        neutralized_blue = 0
        neutralized_red = 0
        step_assignments: list[StepAssignment] = []

        for mission, targets in (("defense", blue_targets), ("offense", red_targets)):
            for idx, target in enumerate(targets):
                if not target.active:
                    continue
                candidate = selected_map.get((mission, target.name))
                if candidate is None:
                    continue

                for strike_name in candidate.strikes:
                    state.strike_ammo[strike_name] -= 1
                    state.strike_cooldown[strike_name] = scenario.strike_cooldown_steps
                    strike_usage[strike_name].append({"step": step, "mission": mission})
                    if scenario.strike_cooldown_steps > 0:
                        strike_cooldown_windows[strike_name].append((step + 1, scenario.strike_cooldown_steps))

                step_assignments.append(
                    StepAssignment(
                        step=step,
                        mission=mission,
                        target=target.name,
                        recon=candidate.recon,
                        command=candidate.command,
                        strikes=candidate.strikes,
                        kill_probability=candidate.kill_probability,
                        target_value=candidate.target_value,
                        target_position=target.position,
                    )
                )

                targets[idx] = replace(targets[idx], active=False)
                if mission == "defense":
                    defense_assignments += 1
                    neutralized_blue += 1
                else:
                    offense_assignments += 1
                    neutralized_red += 1

        apply_blue_penetration(scenario, state, [item for item in blue_targets if item.active], rng)

        blue_targets = [advance_target(item, scenario.dt) for item in blue_targets]
        red_targets = [advance_target(item, scenario.dt) for item in red_targets]

        step_records.append(
            StepRecord(
                step=step,
                defense_priority_used=defense_priority,
                offense_priority_used=offense_priority,
                active_blue_before=len(active_blue),
                active_red_before=len(active_red),
                defense_assignments=defense_assignments,
                offense_assignments=offense_assignments,
                contention_count=len(contention_strikes),
                neutralized_blue=neutralized_blue,
                neutralized_red=neutralized_red,
                active_blue_after=sum(item.active for item in blue_targets),
                active_red_after=sum(item.active for item in red_targets),
                key_assets_remaining=state.key_assets_remaining,
            )
        )

        assignment_logs.extend(step_assignments)
        prev_assignments = step_assignments

        ammo_timeline.append((step, sum(state.strike_ammo.values())))
        key_timeline.append((step, state.key_assets_remaining))

    gantt_data = {
        "strike_usage": {name: list(events) for name, events in strike_usage.items()},
        "strike_cooldown_windows": {name: list(events) for name, events in strike_cooldown_windows.items()},
        "strike_contention_windows": {name: list(events) for name, events in strike_contention_windows.items()},
    }
    return step_records, assignment_logs, ammo_timeline, key_timeline, gantt_data


def export_phase4_summary(
    scenario: Phase4Scenario,
    step_records: list[StepRecord],
    assignments: list[StepAssignment],
    ammo_timeline: list[tuple[int, int]],
    key_timeline: list[tuple[int, int]],
    runtime_options: Phase4RuntimeOptions,
) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    defense_neutralized = sum(item.neutralized_blue for item in step_records)
    offense_neutralized = sum(item.neutralized_red for item in step_records)
    targets_total = len(scenario.blue_targets) + len(scenario.red_targets)
    targets_neutralized = int(defense_neutralized + offense_neutralized)
    comprehensive_metrics = compute_comprehensive_metrics(
        assignments,
        strike_units=scenario.strike_units,
        recon_units=scenario.recon_units,
        command_units=scenario.command_units,
        total_targets=targets_total,
        total_steps=max(1, len(step_records)),
        targets_neutralized=targets_neutralized,
    )

    final_key_assets = key_timeline[-1][1] if key_timeline else scenario.key_assets_init
    active_blue_end = step_records[-1].active_blue_after if step_records else len(scenario.blue_targets)
    active_red_end = step_records[-1].active_red_after if step_records else len(scenario.red_targets)

    metrics = {
        "steps_total": len(step_records),
        "blue_targets_total": len(scenario.blue_targets),
        "red_targets_total": len(scenario.red_targets),
        "neutralized_blue": int(defense_neutralized),
        "neutralized_red": int(offense_neutralized),
        "blue_remaining": int(active_blue_end),
        "red_remaining": int(active_red_end),
        "key_assets_initial": scenario.key_assets_init,
        "key_assets_remaining": int(final_key_assets),
        "assignments_total": len(assignments),
        "contention_total": int(sum(item.contention_count for item in step_records)),
    }
    metrics.update(comprehensive_metrics)

    payload = {
        "phase": "phase4_bidirectional_ops",
        "algorithm": "Hybrid-BGWO",
        "scenario": {
            "war_scale": int(scenario.war_scale),
            "dt": scenario.dt,
            "total_steps": scenario.total_steps,
            "strike_ammo_init": scenario.strike_ammo_init,
            "strike_cooldown_steps": scenario.strike_cooldown_steps,
            "defense_priority": scenario.defense_priority,
            "offense_priority": scenario.offense_priority,
            "penetration_model": build_penetration_model_summary(scenario),
        },
        "runtime_options": asdict(runtime_options),
        "metrics": metrics,
        "step_records": [asdict(item) for item in step_records],
        "assignments": [asdict(item) for item in assignments],
        "ammo_timeline": [[step, value] for step, value in ammo_timeline],
        "key_timeline": [[step, value] for step, value in key_timeline],
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "Phase 4 Bidirectional Ops Summary",
        "Algorithm: Hybrid-BGWO",
        f"War scale: {scenario.war_scale}",
        f"Penetration model: outer_x={scenario.penetration_outer_x:.1f}, inner_x={scenario.penetration_inner_x:.1f}, power={scenario.penetration_distance_power:.2f}",
        f"Strike efficiency: {metrics['strike_efficiency']:.4f}",
        f"Weapon cost: {metrics['weapon_cost']:.4f}",
        f"Threat damage: {metrics['threat_damage']:.4f}",
        f"Combat effect score: {metrics['combat_effect_score']:.4f}",
        f"Resource efficiency: {metrics['resource_efficiency']:.4f}",
        f"Target coverage ratio: {metrics['target_coverage_ratio']:.4f}",
        f"Target neutralization rate: {metrics['target_neutralization_rate']:.4f}",
        f"Avg kill probability: {metrics['avg_kill_probability']:.4f} (std={metrics['kill_probability_std']:.4f})",
        f"Avg strikes/assignment: {metrics['avg_strikes_per_assignment']:.4f}",
        f"Assignments/step: {metrics['assignments_per_step']:.4f}",
        f"Defense neutralized: {metrics['neutralized_blue']}/{metrics['blue_targets_total']}",
        f"Offense neutralized: {metrics['neutralized_red']}/{metrics['red_targets_total']}",
        f"Defense assignments: {int(metrics.get('defense_assignments', 0))} | efficiency={metrics.get('defense_efficiency', 0.0):.4f}",
        f"Offense assignments: {int(metrics.get('offense_assignments', 0))} | efficiency={metrics.get('offense_efficiency', 0.0):.4f}",
        f"Key assets remaining: {metrics['key_assets_remaining']}/{metrics['key_assets_initial']}",
        f"Assignments total: {metrics['assignments_total']}",
        f"Contention total: {metrics['contention_total']}",
        "",
        "Step details:",
    ]
    for item in step_records:
        lines.append(
            f"step={item.step} def_asg={item.defense_assignments} off_asg={item.offense_assignments} "
            f"cont={item.contention_count} def_w={item.defense_priority_used:.3f} off_w={item.offense_priority_used:.3f} "
            f"blue_after={item.active_blue_after} red_after={item.active_red_after} key_assets={item.key_assets_remaining}"
        )
    (RESULT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_conflict_gantt(
    scenario: Phase4Scenario,
    gantt_data: dict,
) -> None:
    strike_names = [unit.name for unit in scenario.strike_units]
    if not strike_names:
        return

    usage = gantt_data.get("strike_usage", {})
    cooldown_windows = gantt_data.get("strike_cooldown_windows", {})
    contention_windows = gantt_data.get("strike_contention_windows", {})

    fig_height = max(5.5, 0.45 * len(strike_names) + 2.2)
    fig, ax = plt.subplots(figsize=(13, fig_height))

    for idx, strike_name in enumerate(strike_names):
        base_y = idx * 10

        for item in usage.get(strike_name, []):
            color = "#1f77b4" if item.get("mission") == "defense" else "#ff7f0e"
            ax.broken_barh([(item.get("step", 0), 0.9)], (base_y + 0.4, 3.2), facecolors=color, alpha=0.88)

        for start, duration in cooldown_windows.get(strike_name, []):
            ax.broken_barh([(start, duration)], (base_y + 4.2, 2.0), facecolors="#9e9e9e", alpha=0.55)

        for start, duration in contention_windows.get(strike_name, []):
            ax.broken_barh([(start, duration)], (base_y + 6.6, 1.6), facecolors="#d62728", alpha=0.82)

    ax.set_xlim(0, max(1, scenario.total_steps))
    ax.set_ylim(0, len(strike_names) * 10)
    ax.set_xlabel("Step")
    ax.set_ylabel("Strike platform")
    ax.set_yticks([idx * 10 + 4 for idx in range(len(strike_names))])
    ax.set_yticklabels(strike_names)
    ax.set_title("Phase 4 Mission Contention and Cooldown Gantt")
    ax.grid(axis="x", alpha=0.25)
    ax.legend(
        handles=[
            Patch(color="#1f77b4", label="Defense fire"),
            Patch(color="#ff7f0e", label="Offense fire"),
            Patch(color="#9e9e9e", label="Cooldown"),
            Patch(color="#d62728", label="Contention window"),
        ],
        loc="upper right",
    )
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "conflict_gantt.png", dpi=220)
    plt.close(fig)


def plot_attack_defense_activity(step_records: list[StepRecord]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    steps = [item.step for item in step_records]
    def_asg = [item.defense_assignments for item in step_records]
    off_asg = [item.offense_assignments for item in step_records]
    neutral_blue = [item.neutralized_blue for item in step_records]
    neutral_red = [item.neutralized_red for item in step_records]

    ax.bar(steps, def_asg, alpha=0.45, label="Defense assignments", color="#1f77b4")
    ax.bar(steps, off_asg, alpha=0.45, label="Offense assignments", color="#ff7f0e")
    ax.plot(steps, neutral_blue, marker="o", linewidth=2.0, color="#2ca02c", label="Blue neutralized")
    ax.plot(steps, neutral_red, marker="s", linewidth=2.0, color="#d62728", label="Red neutralized")

    ax.set_xlabel("Step")
    ax.set_ylabel("Count")
    ax.set_title("Phase 4 Attack-Defense Activity")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "attack_defense_activity.png", dpi=200)
    plt.close(fig)


def plot_key_nodes_timeline(
    scenario: Phase4Scenario,
    step_records: list[StepRecord],
    key_timeline: list[tuple[int, int]],
) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    steps = [item.step for item in step_records]
    red_remaining = [item.active_red_after for item in step_records]
    key_assets = [value for _, value in key_timeline]

    if steps:
        ax.plot(steps, red_remaining, marker="o", linewidth=2.0, color="#d62728", label="Red key nodes remaining")
        ax.plot(steps, key_assets, marker="s", linewidth=2.0, color="#1f77b4", label="A key assets remaining")

    ax.set_xlabel("Step")
    ax.set_ylabel("Count")
    ax.set_title("Phase 4 Key Node Timeline")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "key_nodes_timeline.png", dpi=200)
    plt.close(fig)


def plot_resource_timeline(ammo_timeline: list[tuple[int, int]]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if ammo_timeline:
        steps = [step for step, _ in ammo_timeline]
        ammo = [value for _, value in ammo_timeline]
        ax.plot(steps, ammo, marker="o", linewidth=2.0, color="#9467bd")

    ax.set_xlabel("Step")
    ax.set_ylabel("Total strike ammo remaining")
    ax.set_title("Phase 4 Resource Timeline")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "resource_timeline.png", dpi=200)
    plt.close(fig)


def plot_kill_chain_graph(assignments: list[StepAssignment]) -> None:
    if not assignments:
        return

    recon_nodes = sorted({item.recon for item in assignments})
    command_nodes = sorted({item.command for item in assignments})
    strike_nodes = sorted({strike for item in assignments for strike in item.strikes})
    target_nodes = sorted({item.target for item in assignments})

    def node_positions(names: list[str], x: float) -> dict[str, tuple[float, float]]:
        ys = np.linspace(0.9, 0.1, len(names)) if names else []
        return {name: (x, float(y)) for name, y in zip(names, ys)}

    pos = {}
    pos.update(node_positions(recon_nodes, 0.1))
    pos.update(node_positions(command_nodes, 0.37))
    pos.update(node_positions(strike_nodes, 0.64))
    pos.update(node_positions(target_nodes, 0.9))

    edge_weights: dict[tuple[str, str], int] = {}
    for item in assignments:
        edge_weights[(item.recon, item.command)] = edge_weights.get((item.recon, item.command), 0) + 1
        for strike in item.strikes:
            edge_weights[(item.command, strike)] = edge_weights.get((item.command, strike), 0) + 1
            edge_weights[(strike, item.target)] = edge_weights.get((strike, item.target), 0) + 1

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_title("Phase 4 Kill-Chain Relation Graph")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    for (src, dst), weight in edge_weights.items():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        ax.plot([x0, x1], [y0, y1], color="#7f7f7f", linewidth=0.8 + 0.5 * weight, alpha=0.75)

    for names, color in (
        (recon_nodes, "#1f77b4"),
        (command_nodes, "#2ca02c"),
        (strike_nodes, "#ff7f0e"),
        (target_nodes, "#d62728"),
    ):
        for name in names:
            x, y = pos[name]
            ax.scatter([x], [y], s=140, c=color)
            ax.text(x + 0.01, y + 0.01, name, fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULT_DIR / "kill_chain_graph.png", dpi=200)
    plt.close(fig)


def save_attack_defense_gif(step_records: list[StepRecord]) -> None:
    if not step_records:
        return

    steps = [item.step for item in step_records]
    def_asg = [item.defense_assignments for item in step_records]
    off_asg = [item.offense_assignments for item in step_records]
    key_assets = [item.key_assets_remaining for item in step_records]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    def draw_frame(frame_idx: int) -> None:
        ax.clear()
        s = steps[: frame_idx + 1]
        d = def_asg[: frame_idx + 1]
        o = off_asg[: frame_idx + 1]
        k = key_assets[: frame_idx + 1]

        ax.bar(s, d, alpha=0.45, label="Defense assignments", color="#1f77b4")
        ax.bar(s, o, alpha=0.45, label="Offense assignments", color="#ff7f0e")
        ax.plot(s, k, marker="s", linewidth=2.0, color="#2ca02c", label="Key assets")
        ax.set_xlabel("Step")
        ax.set_ylabel("Count")
        ax.set_title(f"Phase 4 Attack-Defense Demo (step {steps[frame_idx]})")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(step_records), interval=700)
    anim.save(RESULT_DIR / "attack_defense_demo.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def save_battle_layout_gif(
    scenario: Phase4Scenario,
    step_records: list[StepRecord],
    assignments: list[StepAssignment],
) -> None:
    if not step_records:
        return

    assignments_by_step: dict[int, list[StepAssignment]] = {}
    for item in assignments:
        assignments_by_step.setdefault(item.step, []).append(item)

    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}
    strike_map = {unit.name: unit for unit in scenario.strike_units}

    fig, ax = plt.subplots(figsize=(11, 6.5))

    def draw_frame(frame_idx: int) -> None:
        step = step_records[frame_idx].step
        ax.clear()

        recon_positions = np.array([unit.position for unit in scenario.recon_units])
        command_positions = np.array([unit.position for unit in scenario.command_units])
        strike_positions = np.array([unit.position for unit in scenario.strike_units])
        ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=68, label="Recon")
        ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=74, label="Command")
        ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=68, label="Strike")

        bx = [target.position[0] + target.velocity[0] * scenario.dt * step for target in scenario.blue_targets]
        by = [target.position[1] + target.velocity[1] * scenario.dt * step for target in scenario.blue_targets]
        rx = [target.position[0] + target.velocity[0] * scenario.dt * step for target in scenario.red_targets]
        ry = [target.position[1] + target.velocity[1] * scenario.dt * step for target in scenario.red_targets]
        ax.scatter(bx, by, c="#d62728", marker="X", s=82, label="Blue targets")
        ax.scatter(rx, ry, c="#9467bd", marker="D", s=62, label="Red nodes")

        for item in assignments_by_step.get(step, []):
            recon = recon_map[item.recon]
            command = command_map[item.command]
            tx, ty = item.target_position
            ax.plot([recon.position[0], command.position[0]], [recon.position[1], command.position[1]], "--", color="#4c78a8", linewidth=1.0)
            for strike_name in item.strikes:
                strike = strike_map[strike_name]
                edge_color = "#e45756" if item.mission == "defense" else "#6f4ef2"
                ax.plot([command.position[0], strike.position[0]], [command.position[1], strike.position[1]], ":", color="#54a24b", linewidth=1.0)
                ax.plot([strike.position[0], tx], [strike.position[1], ty], "-", color=edge_color, linewidth=1.3)

        ax.set_title(f"Phase 4 Spatial Combat Demo (step {step})")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(step_records), interval=700)
    anim.save(RESULT_DIR / "battle_layout.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 bidirectional operations simulation")
    parser.add_argument(
        "--war-scale",
        type=int,
        choices=[0, 1],
        default=0,
        help="Phase4 scenario scale: 0=small, 1=large. Default uses small-scale config.",
    )
    parser.add_argument(
        "--enable-dynamic-priority",
        action="store_true",
        help="Dynamically increase defense priority when key assets are under higher threat.",
    )
    parser.add_argument(
        "--defense-boost",
        type=float,
        default=0.8,
        help="Defense priority boost strength when dynamic priority is enabled.",
    )
    parser.add_argument(
        "--critical-asset-ratio",
        type=float,
        default=0.6,
        help="Critical key asset ratio threshold to trigger stronger defense priority boost.",
    )
    parser.add_argument(
        "--enable-conflict-gantt",
        action="store_true",
        help="Generate strike contention/cooldown Gantt chart.",
    )
    parser.add_argument(
        "--skip-visuals",
        action="store_true",
        help="Skip plotting and GIF generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.defense_boost < 0.0:
        raise ValueError("--defense-boost must be non-negative")
    if not 0.0 <= args.critical_asset_ratio <= 1.0:
        raise ValueError("--critical-asset-ratio must be in [0, 1]")

    runtime_options = Phase4RuntimeOptions(
        enable_dynamic_priority=args.enable_dynamic_priority,
        defense_boost=args.defense_boost,
        critical_asset_ratio=args.critical_asset_ratio,
    )

    scenario = build_phase4_scenario(war_scale=args.war_scale)
    step_records, assignments, ammo_timeline, key_timeline, gantt_data = run_phase4_simulation(
        scenario,
        runtime_options=runtime_options,
    )
    export_phase4_summary(scenario, step_records, assignments, ammo_timeline, key_timeline, runtime_options)
    if not args.skip_visuals:
        plot_attack_defense_activity(step_records)
        plot_key_nodes_timeline(scenario, step_records, key_timeline)
        plot_resource_timeline(ammo_timeline)
        plot_kill_chain_graph(assignments)
        save_attack_defense_gif(step_records)
        save_battle_layout_gif(scenario, step_records, assignments)
        if args.enable_conflict_gantt:
            plot_conflict_gantt(scenario, gantt_data)

    metrics = {
        "war_scale": int(args.war_scale),
        "steps_total": len(step_records),
        "neutralized_blue": int(sum(item.neutralized_blue for item in step_records)),
        "neutralized_red": int(sum(item.neutralized_red for item in step_records)),
        "dynamic_priority_enabled": args.enable_dynamic_priority,
        "key_assets_remaining": int(key_timeline[-1][1] if key_timeline else scenario.key_assets_init),
        "result_dir": str(RESULT_DIR),
    }
    print("Phase 4 completed.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

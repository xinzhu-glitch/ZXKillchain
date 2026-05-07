from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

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


RESULT_DIR = Path(__file__).resolve().parent / "results" / "phase3"


# Phase3 models sustained operations across waves. The key addition is a
# cross-wave resource state (ammo/cooldown/platform survival) and BGWO
# optimization at each decision step.


@dataclass(frozen=True)
class WaveTarget:
    name: str
    wave_id: int
    category: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    value: float
    damage_threshold: float
    active: bool = True
    neutralized_at_step: int | None = None


@dataclass(frozen=True)
class CandidateAssignment:
    target: str
    recon: str
    command: str
    strikes: list[str]
    kill_probability: float
    target_value: float
    score: float


@dataclass(frozen=True)
class StepAssignment:
    global_step: int
    wave_id: int
    step_in_wave: int
    target: str
    recon: str
    command: str
    strikes: list[str]
    kill_probability: float
    target_value: float
    target_position: tuple[float, float]


@dataclass(frozen=True)
class StepRecord:
    global_step: int
    wave_id: int
    step_in_wave: int
    active_before: int
    assignments_count: int
    neutralized_count: int
    active_after: int


@dataclass(frozen=True)
class WaveSummary:
    wave_id: int
    wave_intensity: float
    total_targets: int
    neutralized_targets: int
    remaining_targets: int
    steps_executed: int
    recon_active_end: int
    command_active_end: int
    strike_ammo_remaining: int


@dataclass
class ResourceState:
    strike_ammo: dict[str, int]
    strike_cooldown: dict[str, int]
    recon_active: set[str]
    command_active: set[str]


@dataclass(frozen=True)
class Phase3Scenario:
    recon_units: list[ReconUnit]
    command_units: list[CommandUnit]
    strike_units: list[StrikeUnit]
    recon_command_links: np.ndarray
    command_strike_links: np.ndarray
    waves: dict[int, list[WaveTarget]]
    wave_intensity_by_id: dict[int, float]
    dt: float
    max_steps_per_wave: int
    strike_cooldown_steps: int
    strike_ammo_init: int
    recon_attrition_prob: float
    command_attrition_prob: float
    rng_seed: int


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


def build_phase3_scenario(
    enable_difficulty_curve: bool = False,
    wave_intensity_growth: float = 0.08,
) -> Phase3Scenario:
    scale_cfg = get_phase_scale("phase3")
    m1 = int(scale_cfg["m1"])
    m2 = int(scale_cfg["m2"])
    m3 = int(scale_cfg["m3"])
    waves_count = int(scale_cfg["waves"])
    targets_per_wave = int(scale_cfg["targets_per_wave"])

    recon_units = _load_recon_units(scale_cfg["recon_units_base"])
    command_units = _load_command_units(scale_cfg["command_units_base"])
    strike_units = _load_strike_units(scale_cfg["strike_units_base"])

    recon_units = _expand_recon_units(recon_units, m1)
    command_units = _expand_command_units(command_units, m2)
    strike_units = _expand_strike_units(strike_units, m3)

    recon_command_links = _build_relation_matrix(m1, m2, pattern_stride=2)
    command_strike_links = _build_relation_matrix(m2, m3, pattern_stride=3)

    wave_templates: list[list[dict]] = scale_cfg["wave_templates"]

    # Build arbitrary wave count from templates so problem scale is fully config-driven.
    waves: dict[int, list[WaveTarget]] = {}
    wave_intensity_by_id: dict[int, float] = {}
    growth = max(0.0, float(wave_intensity_growth))
    for wave_id in range(1, waves_count + 1):
        src = wave_templates[(wave_id - 1) % len(wave_templates)]
        intensity = 1.0 + growth * (wave_id - 1) if enable_difficulty_curve else 1.0
        wave_intensity_by_id[wave_id] = intensity
        targets: list[WaveTarget] = []
        for idx in range(targets_per_wave):
            item = src[idx % len(src)]
            category = str(item["category"])
            position = _to_xy(item["position"])
            velocity = _to_xy(item["velocity"])
            value = float(item["value"])
            threshold = float(item["damage_threshold"])
            layer = idx // len(src)
            velocity_scale = (1.0 + 0.02 * layer) * (1.0 + 0.35 * (intensity - 1.0))
            targets.append(
                WaveTarget(
                    name=f"W{wave_id}_T{idx + 1}",
                    wave_id=wave_id,
                    category=category,
                    position=(position[0] + 3.0 * layer, position[1] + 2.0 * layer),
                    velocity=(velocity[0] * velocity_scale, velocity[1] * velocity_scale),
                    value=value * (1.0 + 0.01 * layer) * intensity,
                    damage_threshold=min(0.95, threshold + 0.005 * layer + 0.03 * (intensity - 1.0)),
                )
            )
        waves[wave_id] = targets

    return Phase3Scenario(
        recon_units=recon_units,
        command_units=command_units,
        strike_units=strike_units,
        recon_command_links=recon_command_links,
        command_strike_links=command_strike_links,
        waves=waves,
        wave_intensity_by_id=wave_intensity_by_id,
        dt=float(scale_cfg["dt"]),
        max_steps_per_wave=int(scale_cfg["max_steps_per_wave"]),
        strike_cooldown_steps=int(scale_cfg["strike_cooldown_steps"]),
        strike_ammo_init=int(scale_cfg["strike_ammo_init"]),
        recon_attrition_prob=float(scale_cfg["recon_attrition_prob"]),
        command_attrition_prob=float(scale_cfg["command_attrition_prob"]),
        rng_seed=int(scale_cfg["seed"]),
    )


def advance_target(target: WaveTarget, dt: float) -> WaveTarget:
    if not target.active:
        return target
    x, y = target.position
    vx, vy = target.velocity
    return replace(target, position=(x + vx * dt, y + vy * dt))


def decrement_cooldown(state: ResourceState) -> None:
    for strike_name, value in state.strike_cooldown.items():
        if value > 0:
            state.strike_cooldown[strike_name] = value - 1


def build_feasible_candidates(
    scenario: Phase3Scenario,
    state: ResourceState,
    active_targets: list[WaveTarget],
) -> list[CandidateAssignment]:
    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}

    candidates: list[CandidateAssignment] = []
    for target in active_targets:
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
                score = target.value * kill_probability - ammo_cost
                candidates.append(
                    CandidateAssignment(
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


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))


def decode_solution(
    scenario: Phase3Scenario,
    state: ResourceState,
    candidates: list[CandidateAssignment],
    position: np.ndarray,
    active_targets: list[WaveTarget],
) -> tuple[list[CandidateAssignment], int, int]:
    # Decode binary vector into a conflict-free assignment set under
    # capacity, ammo and cooldown constraints.
    recon_cap = {unit.name: unit.capacity for unit in scenario.recon_units}
    command_cap = {unit.name: unit.capacity for unit in scenario.command_units}
    recon_load = {unit.name: 0 for unit in scenario.recon_units}
    command_load = {unit.name: 0 for unit in scenario.command_units}

    ranked = np.where(position >= 0.5)[0].tolist()
    ranked.sort(key=lambda idx: candidates[idx].score, reverse=True)

    accepted: list[CandidateAssignment] = []
    used_targets: set[str] = set()
    used_strikes: set[str] = set()

    for idx in ranked:
        candidate = candidates[idx]
        if candidate.target in used_targets:
            continue
        if candidate.recon not in state.recon_active or candidate.command not in state.command_active:
            continue
        if recon_load[candidate.recon] >= recon_cap[candidate.recon]:
            continue
        if command_load[candidate.command] >= command_cap[candidate.command]:
            continue
        if any(name in used_strikes for name in candidate.strikes):
            continue
        if any(state.strike_ammo[name] <= 0 or state.strike_cooldown[name] > 0 for name in candidate.strikes):
            continue

        accepted.append(candidate)
        used_targets.add(candidate.target)
        recon_load[candidate.recon] += 1
        command_load[candidate.command] += 1
        used_strikes.update(candidate.strikes)

    selected_count = len(ranked)
    conflict_count = max(0, selected_count - len(accepted))
    uncovered_count = len(active_targets) - len(used_targets)
    return accepted, conflict_count, uncovered_count


def evaluate_solution(
    scenario: Phase3Scenario,
    state: ResourceState,
    candidates: list[CandidateAssignment],
    position: np.ndarray,
    active_targets: list[WaveTarget],
) -> float:
    # Multi-term objective: maximize neutralization value while penalizing
    # ammo/threat costs, conflicts and uncovered targets.
    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}
    strike_map = {unit.name: unit for unit in scenario.strike_units}

    accepted, conflict_count, uncovered_count = decode_solution(scenario, state, candidates, position, active_targets)
    if not accepted:
        return -5000.0 - 1200.0 * uncovered_count

    strike_used = {name for item in accepted for name in item.strikes}
    recon_used = {item.recon for item in accepted}
    command_used = {item.command for item in accepted}

    efficiency = sum(item.target_value * item.kill_probability for item in accepted)
    ammo_cost = sum(strike_map[name].ammo_cost for name in strike_used)
    threat = sum(recon_map[name].cost * recon_map[name].threat for name in recon_used) + \
        sum(command_map[name].cost * command_map[name].threat for name in command_used)

    return efficiency - ammo_cost - 0.22 * threat - 500.0 * conflict_count - 1500.0 * uncovered_count


def warm_seed_vector(candidates: list[CandidateAssignment], prev_assignments: list[StepAssignment] | None) -> np.ndarray | None:
    if not prev_assignments:
        return None

    prev_pairs = {(item.target, item.recon, item.command) for item in prev_assignments}
    seed = np.zeros(len(candidates), dtype=float)
    for idx, candidate in enumerate(candidates):
        if (candidate.target, candidate.recon, candidate.command) in prev_pairs:
            seed[idx] = 1.0

    if np.count_nonzero(seed) == 0:
        return None
    return seed


def bgwo_optimize_step(
    scenario: Phase3Scenario,
    state: ResourceState,
    active_targets: list[WaveTarget],
    candidates: list[CandidateAssignment],
    rng: np.random.Generator,
    prev_assignments: list[StepAssignment] | None,
) -> list[CandidateAssignment]:
    if not candidates:
        return []

    alg_cfg = get_algorithm_config("phase3")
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
        # Keep alpha/beta/delta leaders and update pack positions.
        scores = np.array(
            [
                evaluate_solution(scenario, state, candidates, wolf, active_targets)
                for wolf in wolves
            ]
        )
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
                # Continuous-to-binary projection for discrete assignment.
                prob = sigmoid(sigmoid_gain * (x_new - 0.5))
                new_wolves[i, j] = 1.0 if rng.random() < prob else 0.0

        wolves = new_wolves

    final_scores = np.array(
        [
            evaluate_solution(scenario, state, candidates, wolf, active_targets)
            for wolf in wolves
        ]
    )
    best_idx = int(np.argmax(final_scores))
    best_position = wolves[best_idx]
    accepted, _, _ = decode_solution(scenario, state, candidates, best_position, active_targets)
    return accepted


def apply_assignments(
    scenario: Phase3Scenario,
    state: ResourceState,
    targets: list[WaveTarget],
    wave_id: int,
    step_in_wave: int,
    global_step: int,
    selected: list[CandidateAssignment],
) -> tuple[list[WaveTarget], list[StepAssignment], int]:
    assignment_logs: list[StepAssignment] = []
    selected_map = {candidate.target: candidate for candidate in selected}

    next_targets: list[WaveTarget] = []
    neutralized_count = 0
    for target in targets:
        candidate = selected_map.get(target.name)
        if candidate is None:
            next_targets.append(target)
            continue

        for strike_name in candidate.strikes:
            state.strike_ammo[strike_name] -= 1
            state.strike_cooldown[strike_name] = scenario.strike_cooldown_steps

        assignment_logs.append(
            StepAssignment(
                global_step=global_step,
                wave_id=wave_id,
                step_in_wave=step_in_wave,
                target=target.name,
                recon=candidate.recon,
                command=candidate.command,
                strikes=candidate.strikes,
                kill_probability=candidate.kill_probability,
                target_value=candidate.target_value,
                target_position=target.position,
            )
        )

        target = replace(target, active=False, neutralized_at_step=global_step)
        neutralized_count += 1
        next_targets.append(target)

    return next_targets, assignment_logs, neutralized_count


def apply_wave_attrition(
    scenario: Phase3Scenario,
    state: ResourceState,
    wave_assignments: list[StepAssignment],
    rng: np.random.Generator,
) -> None:
    recon_usage = {assignment.recon for assignment in wave_assignments}
    command_usage = {assignment.command for assignment in wave_assignments}

    for recon_name in list(recon_usage):
        if recon_name in state.recon_active and rng.random() < scenario.recon_attrition_prob:
            state.recon_active.remove(recon_name)

    for command_name in list(command_usage):
        if command_name in state.command_active and rng.random() < scenario.command_attrition_prob:
            state.command_active.remove(command_name)


def validate_state_transition(
    scenario: Phase3Scenario,
    state: ResourceState,
    pre_ammo: dict[str, int],
    pre_cooldown: dict[str, int],
    used_strikes: set[str],
    active_targets_count: int,
) -> tuple[list[str], list[str]]:
    hard_errors: list[str] = []
    soft_warnings: list[str] = []

    all_recon = {item.name for item in scenario.recon_units}
    all_command = {item.name for item in scenario.command_units}
    if not state.recon_active.issubset(all_recon):
        hard_errors.append("recon_active contains unknown platform")
    if not state.command_active.issubset(all_command):
        hard_errors.append("command_active contains unknown platform")

    for strike_name, ammo in state.strike_ammo.items():
        if ammo < 0:
            hard_errors.append(f"strike {strike_name} ammo became negative ({ammo})")

    for strike_name, cooldown in state.strike_cooldown.items():
        if cooldown < 0:
            hard_errors.append(f"strike {strike_name} cooldown became negative ({cooldown})")

    for strike_name, before_ammo in pre_ammo.items():
        after_ammo = state.strike_ammo[strike_name]
        if strike_name in used_strikes:
            if after_ammo != before_ammo - 1:
                hard_errors.append(
                    f"strike {strike_name} ammo mismatch: expected {before_ammo - 1}, got {after_ammo}"
                )
            if state.strike_cooldown[strike_name] != scenario.strike_cooldown_steps:
                hard_errors.append(
                    f"strike {strike_name} cooldown mismatch: expected {scenario.strike_cooldown_steps}, got {state.strike_cooldown[strike_name]}"
                )
        elif after_ammo != before_ammo:
            hard_errors.append(
                f"strike {strike_name} ammo changed without firing: before={before_ammo}, after={after_ammo}"
            )

    total_ammo = sum(state.strike_ammo.values())
    total_ammo_capacity = scenario.strike_ammo_init * max(1, len(scenario.strike_units))
    if total_ammo_capacity > 0 and total_ammo / total_ammo_capacity < 0.2:
        soft_warnings.append("ammo below 20% of initial capacity")

    if active_targets_count > 0 and all(value > 0 for value in state.strike_cooldown.values()):
        soft_warnings.append("all strike platforms cooling down while targets remain active")

    return hard_errors, soft_warnings


def run_phase3_simulation(
    scenario: Phase3Scenario,
    enable_state_validation: bool = False,
) -> tuple[list[WaveSummary], list[StepRecord], list[StepAssignment], list[tuple[int, int]], dict]:
    rng = np.random.default_rng(scenario.rng_seed)
    state = ResourceState(
        strike_ammo={unit.name: scenario.strike_ammo_init for unit in scenario.strike_units},
        strike_cooldown={unit.name: 0 for unit in scenario.strike_units},
        recon_active={unit.name for unit in scenario.recon_units},
        command_active={unit.name for unit in scenario.command_units},
    )

    wave_summaries: list[WaveSummary] = []
    step_records: list[StepRecord] = []
    all_assignments: list[StepAssignment] = []
    ammo_timeline: list[tuple[int, int]] = []
    validation_summary = {
        "enabled": bool(enable_state_validation),
        "hard_violation_count": 0,
        "soft_warning_count": 0,
        "soft_warnings": [],
    }

    global_step = 0
    for wave_id in sorted(scenario.waves.keys()):
        # Cross-wave state is persistent: remaining ammo/availability from
        # previous waves directly constrains this wave.
        targets = [replace(target) for target in scenario.waves[wave_id]]
        prev_assignments: list[StepAssignment] | None = None
        wave_assignments: list[StepAssignment] = []
        steps_executed = 0

        for step_in_wave in range(scenario.max_steps_per_wave):
            decrement_cooldown(state)
            active_targets = [target for target in targets if target.active]
            if not active_targets:
                break

            pre_ammo = dict(state.strike_ammo)
            pre_cooldown = dict(state.strike_cooldown)

            candidates = build_feasible_candidates(scenario, state, active_targets)
            selected = bgwo_optimize_step(
                scenario,
                state,
                active_targets,
                candidates,
                rng,
                prev_assignments,
            )

            active_before = len(active_targets)
            targets, assignments, neutralized_count = apply_assignments(
                scenario,
                state,
                targets,
                wave_id,
                step_in_wave,
                global_step,
                selected,
            )

            if enable_state_validation:
                used_strikes = {strike for item in assignments for strike in item.strikes}
                hard_errors, soft_warnings = validate_state_transition(
                    scenario,
                    state,
                    pre_ammo,
                    pre_cooldown,
                    used_strikes,
                    active_targets_count=active_before,
                )
                if hard_errors:
                    validation_summary["hard_violation_count"] += len(hard_errors)
                    joined = " | ".join(hard_errors)
                    raise RuntimeError(
                        f"Hard state consistency violation at wave={wave_id}, step={step_in_wave}, global={global_step}: {joined}"
                    )
                if soft_warnings:
                    validation_summary["soft_warning_count"] += len(soft_warnings)
                    for item in soft_warnings:
                        validation_summary["soft_warnings"].append(
                            f"wave={wave_id}, step={step_in_wave}, global={global_step}: {item}"
                        )

            step_records.append(
                StepRecord(
                    global_step=global_step,
                    wave_id=wave_id,
                    step_in_wave=step_in_wave,
                    active_before=active_before,
                    assignments_count=len(assignments),
                    neutralized_count=neutralized_count,
                    active_after=sum(target.active for target in targets),
                )
            )

            all_assignments.extend(assignments)
            wave_assignments.extend(assignments)
            prev_assignments = assignments
            steps_executed += 1

            targets = [advance_target(target, scenario.dt) for target in targets]
            ammo_timeline.append((global_step, sum(state.strike_ammo.values())))
            global_step += 1

        apply_wave_attrition(scenario, state, wave_assignments, rng)

        remaining_targets = sum(target.active for target in targets)
        wave_summaries.append(
            WaveSummary(
                wave_id=wave_id,
                wave_intensity=scenario.wave_intensity_by_id.get(wave_id, 1.0),
                total_targets=len(scenario.waves[wave_id]),
                neutralized_targets=len(scenario.waves[wave_id]) - remaining_targets,
                remaining_targets=remaining_targets,
                steps_executed=steps_executed,
                recon_active_end=len(state.recon_active),
                command_active_end=len(state.command_active),
                strike_ammo_remaining=sum(state.strike_ammo.values()),
            )
        )

    return wave_summaries, step_records, all_assignments, ammo_timeline, validation_summary


def export_phase3_summary(
    scenario: Phase3Scenario,
    wave_summaries: list[WaveSummary],
    step_records: list[StepRecord],
    assignments: list[StepAssignment],
    ammo_timeline: list[tuple[int, int]],
    validation_summary: dict,
) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    targets_total = int(sum(item.total_targets for item in wave_summaries))
    targets_neutralized = int(sum(item.neutralized_targets for item in wave_summaries))
    comprehensive_metrics = compute_comprehensive_metrics(
        assignments,
        strike_units=scenario.strike_units,
        recon_units=scenario.recon_units,
        command_units=scenario.command_units,
        total_targets=targets_total,
        total_steps=len(step_records),
        targets_neutralized=targets_neutralized,
    )

    metrics = {
        "waves_total": len(wave_summaries),
        "targets_total": targets_total,
        "targets_neutralized": targets_neutralized,
        "targets_remaining": int(sum(item.remaining_targets for item in wave_summaries)),
        "assignments_total": len(assignments),
        "steps_total": len(step_records),
    }
    metrics.update(comprehensive_metrics)

    payload = {
        "phase": "phase3_multi_wave_defense",
        "algorithm": "BGWO",
        "scenario": {
            "dt": scenario.dt,
            "max_steps_per_wave": scenario.max_steps_per_wave,
            "strike_cooldown_steps": scenario.strike_cooldown_steps,
            "strike_ammo_init": scenario.strike_ammo_init,
            "wave_intensity_by_id": {
                str(wave_id): round(value, 4) for wave_id, value in scenario.wave_intensity_by_id.items()
            },
        },
        "metrics": metrics,
        "state_validation": {
            "enabled": bool(validation_summary.get("enabled", False)),
            "hard_violation_count": int(validation_summary.get("hard_violation_count", 0)),
            "soft_warning_count": int(validation_summary.get("soft_warning_count", 0)),
            "soft_warnings": list(validation_summary.get("soft_warnings", [])),
        },
        "wave_summaries": [asdict(item) for item in wave_summaries],
        "step_records": [asdict(item) for item in step_records],
        "assignments": [asdict(item) for item in assignments],
        "ammo_timeline": [[step, ammo] for step, ammo in ammo_timeline],
    }

    (RESULT_DIR / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "Phase 3 Multi-Wave Defense Summary",
        "Algorithm: BGWO",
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
        f"Waves total: {metrics['waves_total']}",
        f"Targets neutralized: {metrics['targets_neutralized']}/{metrics['targets_total']}",
        f"Assignments total: {metrics['assignments_total']}",
        (
            "State validation: "
            f"enabled={bool(validation_summary.get('enabled', False))}, "
            f"hard={int(validation_summary.get('hard_violation_count', 0))}, "
            f"soft={int(validation_summary.get('soft_warning_count', 0))}"
        ),
        "",
        "Wave details:",
    ]
    for item in wave_summaries:
        lines.append(
            f"wave={item.wave_id} intensity={item.wave_intensity:.3f} neutralized={item.neutralized_targets}/{item.total_targets} "
            f"remaining={item.remaining_targets} recon_active_end={item.recon_active_end} "
            f"command_active_end={item.command_active_end} ammo_end={item.strike_ammo_remaining}"
        )
    (RESULT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_wave_outcome(wave_summaries: list[WaveSummary]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    waves = [item.wave_id for item in wave_summaries]
    neutralized = [item.neutralized_targets for item in wave_summaries]
    remaining = [item.remaining_targets for item in wave_summaries]

    ax.bar(waves, neutralized, color="#2ca02c", label="Neutralized")
    ax.bar(waves, remaining, bottom=neutralized, color="#d62728", label="Remaining")
    ax.set_xlabel("Wave")
    ax.set_ylabel("Target count")
    ax.set_title("Phase 3 Wave Outcome")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "wave_outcome.png", dpi=200)
    plt.close(fig)


def plot_resource_timeline(ammo_timeline: list[tuple[int, int]]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    if ammo_timeline:
        steps = [item[0] for item in ammo_timeline]
        ammo = [item[1] for item in ammo_timeline]
        ax.plot(steps, ammo, marker="o", linewidth=2.0, color="#1f77b4")

    ax.set_xlabel("Global step")
    ax.set_ylabel("Total strike ammo remaining")
    ax.set_title("Phase 3 Strike Ammo Timeline")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "resource_timeline.png", dpi=200)
    plt.close(fig)


def plot_step_activity(step_records: list[StepRecord]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    steps = [item.global_step for item in step_records]
    active_before = [item.active_before for item in step_records]
    assigned = [item.assignments_count for item in step_records]

    ax.plot(steps, active_before, marker="s", linewidth=2.0, label="Active before")
    ax.bar(steps, assigned, alpha=0.4, color="#ff7f0e", label="Assignments")
    ax.set_xlabel("Global step")
    ax.set_ylabel("Count")
    ax.set_title("Phase 3 Step Activity")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "step_activity.png", dpi=200)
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
    ax.set_title("Phase 3 Kill-Chain Relation Graph")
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


def save_step_activity_gif(step_records: list[StepRecord]) -> None:
    if not step_records:
        return

    steps = [item.global_step for item in step_records]
    active_before = [item.active_before for item in step_records]
    active_after = [item.active_after for item in step_records]
    assignments = [item.assignments_count for item in step_records]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    def draw_frame(frame_idx: int) -> None:
        ax.clear()
        s = steps[: frame_idx + 1]
        b = active_before[: frame_idx + 1]
        a = active_after[: frame_idx + 1]
        g = assignments[: frame_idx + 1]
        ax.plot(s, b, marker="o", linewidth=2.0, label="Active before")
        ax.plot(s, a, marker="s", linewidth=2.0, label="Active after")
        ax.bar(s, g, alpha=0.35, color="#4c78a8", label="Assignments")
        ax.set_xlabel("Global step")
        ax.set_ylabel("Count")
        ax.set_title(f"Phase 3 Multi-Wave Activity (step {steps[frame_idx]})")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(step_records), interval=700)
    anim.save(RESULT_DIR / "activity_demo.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def save_battle_layout_gif(
    scenario: Phase3Scenario,
    step_records: list[StepRecord],
    assignments: list[StepAssignment],
) -> None:
    if not step_records:
        return

    record_by_step = {item.global_step: item for item in step_records}
    assignments_by_step: dict[int, list[StepAssignment]] = {}
    for item in assignments:
        assignments_by_step.setdefault(item.global_step, []).append(item)

    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}
    strike_map = {unit.name: unit for unit in scenario.strike_units}

    fig, ax = plt.subplots(figsize=(11, 6.5))

    def draw_frame(frame_idx: int) -> None:
        step = step_records[frame_idx].global_step
        record = record_by_step[step]
        current_wave_targets = scenario.waves.get(record.wave_id, [])

        ax.clear()
        recon_positions = np.array([unit.position for unit in scenario.recon_units])
        command_positions = np.array([unit.position for unit in scenario.command_units])
        strike_positions = np.array([unit.position for unit in scenario.strike_units])
        ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=70, label="Recon")
        ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=75, label="Command")
        ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=70, label="Strike")

        if current_wave_targets:
            tx = [target.position[0] + target.velocity[0] * scenario.dt * record.step_in_wave for target in current_wave_targets]
            ty = [target.position[1] + target.velocity[1] * scenario.dt * record.step_in_wave for target in current_wave_targets]
            ax.scatter(tx, ty, c="#d62728", marker="X", s=85, label="Targets (wave)")

        for item in assignments_by_step.get(step, []):
            recon = recon_map[item.recon]
            command = command_map[item.command]
            tx, ty = item.target_position
            ax.plot([recon.position[0], command.position[0]], [recon.position[1], command.position[1]], "--", color="#4c78a8", linewidth=1.1)
            for strike_name in item.strikes:
                strike = strike_map[strike_name]
                ax.plot([command.position[0], strike.position[0]], [command.position[1], strike.position[1]], ":", color="#54a24b", linewidth=1.1)
                ax.plot([strike.position[0], tx], [strike.position[1], ty], "-", color="#e45756", linewidth=1.3)

        ax.set_title(f"Phase 3 Spatial Combat Demo (global step {step}, wave {record.wave_id})")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(step_records), interval=700)
    anim.save(RESULT_DIR / "battle_layout.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 3 multi-wave defense simulation")
    parser.add_argument(
        "--enable-difficulty-curve",
        action="store_true",
        help="Enable increasing wave intensity along wave index.",
    )
    parser.add_argument(
        "--wave-intensity-growth",
        type=float,
        default=0.08,
        help="Per-wave intensity growth ratio used when --enable-difficulty-curve is set.",
    )
    parser.add_argument(
        "--enable-state-validation",
        action="store_true",
        help="Enable layered hard/soft cross-wave state consistency checks.",
    )
    parser.add_argument(
        "--skip-visuals",
        action="store_true",
        help="Skip plotting and GIF generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.wave_intensity_growth < 0.0:
        raise ValueError("--wave-intensity-growth must be non-negative")

    scenario = build_phase3_scenario(
        enable_difficulty_curve=args.enable_difficulty_curve,
        wave_intensity_growth=args.wave_intensity_growth,
    )
    wave_summaries, step_records, assignments, ammo_timeline, validation_summary = run_phase3_simulation(
        scenario,
        enable_state_validation=args.enable_state_validation,
    )
    export_phase3_summary(scenario, wave_summaries, step_records, assignments, ammo_timeline, validation_summary)
    if not args.skip_visuals:
        plot_wave_outcome(wave_summaries)
        plot_resource_timeline(ammo_timeline)
        plot_step_activity(step_records)
        plot_kill_chain_graph(assignments)
        save_step_activity_gif(step_records)
        save_battle_layout_gif(scenario, step_records, assignments)

    metrics = {
        "waves": len(wave_summaries),
        "targets_neutralized": int(sum(item.neutralized_targets for item in wave_summaries)),
        "targets_total": int(sum(item.total_targets for item in wave_summaries)),
        "difficulty_curve_enabled": args.enable_difficulty_curve,
        "state_validation_enabled": args.enable_state_validation,
        "result_dir": str(RESULT_DIR),
    }
    print("Phase 3 completed.")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

from __future__ import annotations

import argparse
import json
import random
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


RESULT_DIR = Path(__file__).resolve().parent / "results" / "phase2"


# Phase2 adds target kinematics and rolling replanning. Each step solves a
# static subproblem with MO-FWA and then advances the battlefield state.


@dataclass(frozen=True)
class DynamicTarget:
    name: str
    category: str
    position: tuple[float, float]
    velocity: tuple[float, float]
    value: float
    damage_threshold: float
    active: bool = True
    neutralized_at_step: int | None = None


@dataclass(frozen=True)
class DynamicAssignment:
    step: int
    target: str
    recon: str
    command: str
    strikes: list[str]
    kill_probability: float
    target_value: float
    target_position: tuple[float, float]


@dataclass(frozen=True)
class Phase2Scenario:
    recon_units: list[ReconUnit]
    command_units: list[CommandUnit]
    strike_units: list[StrikeUnit]
    targets: list[DynamicTarget]
    recon_command_links: np.ndarray
    command_strike_links: np.ndarray
    dt: float
    total_steps: int
    rng_seed: int


@dataclass(frozen=True)
class StepRecord:
    step: int
    active_targets_before: int
    assignments: list[DynamicAssignment]
    active_targets_after: int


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


def _expand_dynamic_targets(base_targets: list[DynamicTarget], count: int) -> list[DynamicTarget]:
    expanded: list[DynamicTarget] = []
    for idx in range(count):
        base = base_targets[idx % len(base_targets)]
        layer = idx // len(base_targets)
        vx, vy = base.velocity
        expanded.append(
            replace(
                base,
                name=f"T{idx + 1}",
                position=(base.position[0] + 4.0 * layer, base.position[1] + 2.0 * layer),
                velocity=(vx * (1.0 + 0.03 * layer), vy * (1.0 + 0.03 * layer)),
            )
        )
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


def build_phase2_scenario() -> Phase2Scenario:
    scale_cfg = get_phase_scale("phase2")
    m1 = int(scale_cfg["m1"])
    m2 = int(scale_cfg["m2"])
    m3 = int(scale_cfg["m3"])
    n_targets = int(scale_cfg["n_targets"])

    recon_units = _load_recon_units(scale_cfg["recon_units_base"])
    command_units = _load_command_units(scale_cfg["command_units_base"])
    strike_units = _load_strike_units(scale_cfg["strike_units_base"])
    targets = _load_dynamic_targets(scale_cfg["targets_base"])

    recon_units = _expand_recon_units(recon_units, m1)
    command_units = _expand_command_units(command_units, m2)
    strike_units = _expand_strike_units(strike_units, m3)
    targets = _expand_dynamic_targets(targets, n_targets)

    recon_command_links = _build_relation_matrix(m1, m2, pattern_stride=2)
    command_strike_links = _build_relation_matrix(m2, m3, pattern_stride=3)

    return Phase2Scenario(
        recon_units=recon_units,
        command_units=command_units,
        strike_units=strike_units,
        targets=targets,
        recon_command_links=recon_command_links,
        command_strike_links=command_strike_links,
        dt=float(scale_cfg["dt"]),
        total_steps=int(scale_cfg["total_steps"]),
        rng_seed=int(scale_cfg["seed"]),
    )


def advance_target(target: DynamicTarget, dt: float) -> DynamicTarget:
    if not target.active:
        return target
    return replace(target, position=(target.position[0] + target.velocity[0] * dt, target.position[1] + target.velocity[1] * dt))


def observe_targets_with_gaussian_noise(
    targets: list[DynamicTarget],
    rng: np.random.Generator,
    noise_std: float,
) -> list[DynamicTarget]:
    if noise_std <= 0.0:
        return targets

    observed: list[DynamicTarget] = []
    for target in targets:
        if not target.active:
            observed.append(target)
            continue
        dx, dy = rng.normal(0.0, noise_std, size=2)
        observed.append(
            replace(
                target,
                position=(target.position[0] + float(dx), target.position[1] + float(dy)),
            )
        )
    return observed


def random_dynamic_assignment(
    scenario: Phase2Scenario,
    targets: list[DynamicTarget],
    step: int,
    rng: random.Random,
    target_order: list[str] | None = None,
) -> list[DynamicAssignment]:
    recon_load = {unit.name: 0 for unit in scenario.recon_units}
    command_load = {unit.name: 0 for unit in scenario.command_units}
    strike_available = {unit.name: True for unit in scenario.strike_units}
    target_map = {target.name: target for target in targets if target.active}
    assignments: list[DynamicAssignment] = []

    available_targets = [target_map[name] for name in target_order if name in target_map] if target_order else list(target_map.values())
    if target_order is None:
        rng.shuffle(available_targets)

    for target in available_targets:
        valid = []
        for r_idx, recon in enumerate(scenario.recon_units):
            if recon_load[recon.name] >= recon.capacity or not target_detectable(recon, target):
                continue
            for c_idx, command in enumerate(scenario.command_units):
                if command_load[command.name] >= command.capacity:
                    continue
                if scenario.recon_command_links[r_idx, c_idx] != 1 or not target_commandable(command, target):
                    continue

                candidate_strikes = [
                    strike
                    for s_idx, strike in enumerate(scenario.strike_units)
                    if strike_available[strike.name]
                    and scenario.command_strike_links[c_idx, s_idx] == 1
                    and target_strikeable(strike, target)
                ]
                if not candidate_strikes:
                    continue

                rng.shuffle(candidate_strikes)
                selected, kp = [], 0.0
                for strike in candidate_strikes:
                    selected.append(strike)
                    kp = compute_kill_probability(recon, command, selected)
                    if kp >= target.damage_threshold:
                        break
                if kp < target.damage_threshold:
                    continue

                local_score = target.value * kp - sum(unit.ammo_cost for unit in selected)
                valid.append((local_score, recon, command, selected, kp))

        if valid:
            valid.sort(key=lambda item: item[0], reverse=True)
            top = valid[: min(3, len(valid))]
            picked = top[0] if rng.random() < 0.65 else rng.choice(top)
            _, recon, command, selected, kp = picked
            recon_load[recon.name] += 1
            command_load[command.name] += 1
            for strike in selected:
                strike_available[strike.name] = False
            assignments.append(
                DynamicAssignment(
                    step=step,
                    target=target.name,
                    recon=recon.name,
                    command=command.name,
                    strikes=[unit.name for unit in selected],
                    kill_probability=kp,
                    target_value=target.value,
                    target_position=target.position,
                )
            )
    return assignments


def eval_dynamic(scenario: Phase2Scenario, assignments: list[DynamicAssignment], active_target_count: int) -> float:
    efficiency = sum(item.target_value * item.kill_probability for item in assignments)
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    used_strikes = {name for item in assignments for name in item.strikes}
    strike_cost = sum(strike_map[name].ammo_cost for name in used_strikes)
    uncovered_penalty = (active_target_count - len({item.target for item in assignments})) * 1500.0
    return efficiency * 2.0 - strike_cost - uncovered_penalty


def explode_dynamic_assignment(
    scenario: Phase2Scenario,
    targets: list[DynamicTarget],
    step: int,
    base_assignment: list[DynamicAssignment],
    rng: random.Random,
) -> list[DynamicAssignment]:
    base_order = [item.target for item in base_assignment]
    active_names = [target.name for target in targets if target.active]
    missing = [name for name in active_names if name not in base_order]
    exploded_order = base_order + missing

    if len(exploded_order) > 1:
        i, j = rng.sample(range(len(exploded_order)), 2)
        exploded_order[i], exploded_order[j] = exploded_order[j], exploded_order[i]

    return random_dynamic_assignment(scenario, targets, step, rng, exploded_order)


def mo_fwa_assign_targets_for_step(
    scenario: Phase2Scenario,
    targets: list[DynamicTarget],
    step: int,
    warm_start: list[DynamicAssignment] | None = None,
) -> list[DynamicAssignment]:
    alg_cfg = get_algorithm_config("phase2")
    scale_cfg = get_phase_scale("phase2")
    rng = random.Random(int(scale_cfg["seed"]) + step)

    active_targets = [target for target in targets if target.active]
    if not active_targets:
        return []

    pop_size = int(alg_cfg["pop_size"])
    max_gen = int(alg_cfg["max_gen"])
    sparks_per_firework = int(alg_cfg["sparks_per_firework"])

    fireworks: list[list[DynamicAssignment]] = []
    if warm_start:
        warm_order = [item.target for item in warm_start]
        fireworks.append(random_dynamic_assignment(scenario, targets, step, rng, warm_order))

    while len(fireworks) < pop_size:
        fireworks.append(random_dynamic_assignment(scenario, targets, step, rng))

    best_solution: list[DynamicAssignment] = []
    best_score = float("-inf")

    # MO-FWA iteration: explosion around each firework + elitist survivor selection.
    for _ in range(max_gen):
        pool = list(fireworks)
        for firework in fireworks:
            for _ in range(sparks_per_firework):
                pool.append(explode_dynamic_assignment(scenario, targets, step, firework, rng))

        scored = [(solution, eval_dynamic(scenario, solution, len(active_targets))) for solution in pool]
        scored.sort(key=lambda item: item[1], reverse=True)

        if scored and scored[0][1] > best_score:
            best_solution, best_score = scored[0]

        fireworks = [solution for solution, _ in scored[:pop_size]]

    return best_solution


def run_phase2_simulation(
    scenario: Phase2Scenario,
    use_gaussian_noise: bool = False,
    noise_std: float = 0.0,
) -> tuple[list[DynamicTarget], list[StepRecord], dict[str, list[tuple[float, float]]]]:
    targets = list(scenario.targets)
    trajectory_history: dict[str, list[tuple[float, float]]] = {target.name: [target.position] for target in targets}
    step_records: list[StepRecord] = []
    warm_start_assignments: list[DynamicAssignment] | None = None
    obs_rng = np.random.default_rng(scenario.rng_seed + 11_111)
    effective_noise_std = max(0.0, float(noise_std))

    for step in range(scenario.total_steps):
        active_before = sum(target.active for target in targets)
        assignment_targets = observe_targets_with_gaussian_noise(targets, obs_rng, effective_noise_std) if use_gaussian_noise else targets
        assignments = mo_fwa_assign_targets_for_step(scenario, assignment_targets, step, warm_start_assignments)

        assigned_names = {assignment.target for assignment in assignments}
        next_targets = []
        for target in targets:
            if target.name in assigned_names:
                matched = next(item for item in assignments if item.target == target.name)
                if matched.kill_probability >= target.damage_threshold:
                    target = replace(target, active=False, neutralized_at_step=step)
            next_targets.append(target)

        step_records.append(
            StepRecord(
                step=step,
                active_targets_before=active_before,
                assignments=assignments,
                active_targets_after=sum(target.active for target in next_targets),
            )
        )

        moved_targets = [advance_target(target, scenario.dt) for target in next_targets]
        for target in moved_targets:
            trajectory_history[target.name].append(target.position)
        targets = moved_targets
        warm_start_assignments = assignments

    return targets, step_records, trajectory_history


def export_phase2_summary(
    scenario: Phase2Scenario,
    final_targets: list[DynamicTarget],
    step_records: list[StepRecord],
    trajectory_history: dict[str, list[tuple[float, float]]],
    use_gaussian_noise: bool = False,
    noise_std: float = 0.0,
) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    step_payload = []
    all_assignments = []
    for record in step_records:
        assignment_payload = [asdict(item) for item in record.assignments]
        step_payload.append(
            {
                "step": record.step,
                "active_targets_before": record.active_targets_before,
                "active_targets_after": record.active_targets_after,
                "assignments": assignment_payload,
            }
        )
        all_assignments.extend(record.assignments)

    targets_neutralized = sum(not target.active for target in final_targets)
    comprehensive_metrics = compute_comprehensive_metrics(
        all_assignments,
        strike_units=scenario.strike_units,
        recon_units=scenario.recon_units,
        command_units=scenario.command_units,
        total_targets=len(final_targets),
        total_steps=scenario.total_steps,
        targets_neutralized=targets_neutralized,
    )
    metrics = {
        "total_steps": scenario.total_steps,
        "targets_total": len(final_targets),
        "targets_neutralized": targets_neutralized,
        "targets_remaining": len(final_targets) - targets_neutralized,
        "assignments_total": len(all_assignments),
        "steps_with_assignments": sum(1 for record in step_records if record.assignments),
        "use_gaussian_noise": bool(use_gaussian_noise),
        "noise_std": float(max(0.0, noise_std)),
    }
    metrics.update(comprehensive_metrics)

    summary = {
        "phase": "phase2_dynamic_single_wave",
        "scenario": {
            "dt": scenario.dt,
            "total_steps": scenario.total_steps,
            "rng_seed": scenario.rng_seed,
            "targets": [asdict(item) for item in scenario.targets],
        },
        "step_records": step_payload,
        "final_targets": [asdict(item) for item in final_targets],
        "trajectory_history": {
            name: [list(position) for position in positions]
            for name, positions in trajectory_history.items()
        },
        "metrics": metrics,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "Phase 2 Dynamic Single Wave Summary",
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
        f"Total steps: {metrics['total_steps']}",
        f"Targets neutralized: {metrics['targets_neutralized']}/{metrics['targets_total']}",
        f"Assignments total: {metrics['assignments_total']}",
        f"Gaussian noise enabled: {metrics['use_gaussian_noise']} (std={metrics['noise_std']:.3f})",
        "",
        "Step records:",
    ]
    for record in step_records:
        assigned_targets = ", ".join(item.target for item in record.assignments) or "none"
        lines.append(
            f"step={record.step} active_before={record.active_targets_before} "
            f"active_after={record.active_targets_after} assigned={assigned_targets}"
        )
    (RESULT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_trajectories(
    scenario: Phase2Scenario,
    final_targets: list[DynamicTarget],
    trajectory_history: dict[str, list[tuple[float, float]]],
) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))

    recon_positions = np.array([unit.position for unit in scenario.recon_units])
    command_positions = np.array([unit.position for unit in scenario.command_units])
    strike_positions = np.array([unit.position for unit in scenario.strike_units])
    ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=110, label="Recon")
    ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=130, label="Command")
    ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=110, label="Strike")

    final_target_map = {target.name: target for target in final_targets}
    colors = {"uav": "#9467bd", "bomber": "#8c564b", "missile_truck": "#d62728"}
    for name, positions in trajectory_history.items():
        xs = [position[0] for position in positions]
        ys = [position[1] for position in positions]
        category = final_target_map[name].category
        color = colors.get(category, "#7f7f7f")
        ax.plot(xs, ys, color=color, linewidth=2.0, alpha=0.9)
        ax.scatter(xs[0], ys[0], color=color, marker="o", s=70)
        ax.scatter(xs[-1], ys[-1], color=color, marker="X", s=90)
        ax.text(xs[0] + 1.0, ys[0] + 1.0, f"{name}-start", fontsize=8)
        ax.text(xs[-1] + 1.0, ys[-1] + 1.0, f"{name}-end", fontsize=8)

    ax.set_title("Phase 2 Dynamic Trajectories and Defense Layout")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "trajectories.png", dpi=200)
    plt.close(fig)


def plot_step_activity(step_records: list[StepRecord]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    steps = [record.step for record in step_records]
    active_before = [record.active_targets_before for record in step_records]
    assigned_counts = [len(record.assignments) for record in step_records]
    active_after = [record.active_targets_after for record in step_records]

    ax.plot(steps, active_before, marker="o", linewidth=2.0, label="Active before")
    ax.plot(steps, active_after, marker="s", linewidth=2.0, label="Active after")
    ax.bar(steps, assigned_counts, alpha=0.35, color="#4c78a8", label="Assignments")
    ax.set_xlabel("Step")
    ax.set_ylabel("Count")
    ax.set_title("Phase 2 Rolling Replanning Activity")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "step_activity.png", dpi=200)
    plt.close(fig)


def plot_kill_chain_graph(step_records: list[StepRecord]) -> None:
    assignments = [item for record in step_records for item in record.assignments]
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
    ax.set_title("Phase 2 Kill-Chain Relation Graph")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    for (src, dst), weight in edge_weights.items():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        ax.plot([x0, x1], [y0, y1], color="#7f7f7f", linewidth=0.8 + 0.6 * weight, alpha=0.75)

    for names, color in (
        (recon_nodes, "#1f77b4"),
        (command_nodes, "#2ca02c"),
        (strike_nodes, "#ff7f0e"),
        (target_nodes, "#d62728"),
    ):
        for name in names:
            x, y = pos[name]
            ax.scatter([x], [y], s=150, c=color)
            ax.text(x + 0.01, y + 0.01, name, fontsize=8)

    fig.tight_layout()
    fig.savefig(RESULT_DIR / "kill_chain_graph.png", dpi=200)
    plt.close(fig)


def save_trajectory_gif(
    scenario: Phase2Scenario,
    final_targets: list[DynamicTarget],
    trajectory_history: dict[str, list[tuple[float, float]]],
    step_records: list[StepRecord],
) -> None:
    fig, ax = plt.subplots(figsize=(11, 6.5))
    final_target_map = {item.name: item for item in final_targets}
    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    colors = {"uav": "#9467bd", "bomber": "#8c564b", "missile_truck": "#d62728"}

    def draw_frame(frame_idx: int) -> None:
        ax.clear()
        recon_positions = np.array([unit.position for unit in scenario.recon_units])
        command_positions = np.array([unit.position for unit in scenario.command_units])
        strike_positions = np.array([unit.position for unit in scenario.strike_units])
        ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=70, label="Recon")
        ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=80, label="Command")
        ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=70, label="Strike")

        for name, history in trajectory_history.items():
            idx = min(frame_idx, len(history) - 1)
            x, y = history[idx]
            target = final_target_map[name]
            neutralized = target.neutralized_at_step is not None and target.neutralized_at_step <= frame_idx
            color = "#9e9e9e" if neutralized else colors.get(target.category, "#7f7f7f")
            marker = "X" if neutralized else "o"
            ax.scatter([x], [y], c=color, s=85, marker=marker)
            ax.text(x + 0.8, y + 0.8, name, fontsize=7)

        if frame_idx < len(step_records):
            for item in step_records[frame_idx].assignments:
                recon = recon_map[item.recon]
                command = command_map[item.command]
                tx, ty = item.target_position
                ax.plot([recon.position[0], command.position[0]], [recon.position[1], command.position[1]], "--", color="#4c78a8", linewidth=1.0)
                for strike_name in item.strikes:
                    strike = strike_map[strike_name]
                    ax.plot([command.position[0], strike.position[0]], [command.position[1], strike.position[1]], ":", color="#54a24b", linewidth=1.0)
                    ax.plot([strike.position[0], tx], [strike.position[1], ty], "-", color="#e45756", linewidth=1.2)

        ax.set_title(f"Phase 2 Dynamic Engagement Demo (step {frame_idx})")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")

    frame_count = max(1, len(step_records))
    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=frame_count, interval=750)
    anim.save(RESULT_DIR / "dynamic_demo.gif", writer=PillowWriter(fps=1.4))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 2 dynamic single-wave simulation")
    parser.add_argument(
        "--use-gaussian-noise",
        action="store_true",
        help="Enable Gaussian observation noise on target positions during assignment.",
    )
    parser.add_argument(
        "--noise-std",
        type=float,
        default=2.0,
        help="Standard deviation of Gaussian observation noise (only used when --use-gaussian-noise is set).",
    )
    parser.add_argument(
        "--skip-visuals",
        action="store_true",
        help="Skip plotting and GIF generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.noise_std < 0.0:
        raise ValueError("--noise-std must be non-negative")

    scenario = build_phase2_scenario()
    final_targets, step_records, trajectory_history = run_phase2_simulation(
        scenario,
        use_gaussian_noise=args.use_gaussian_noise,
        noise_std=args.noise_std,
    )
    export_phase2_summary(
        scenario,
        final_targets,
        step_records,
        trajectory_history,
        use_gaussian_noise=args.use_gaussian_noise,
        noise_std=args.noise_std,
    )
    if not args.skip_visuals:
        plot_trajectories(scenario, final_targets, trajectory_history)
        plot_step_activity(step_records)
        plot_kill_chain_graph(step_records)
        save_trajectory_gif(scenario, final_targets, trajectory_history, step_records)

    remaining = [target.name for target in final_targets if target.active]
    print("Phase 2 completed.")
    print(
        json.dumps(
            {
                "targets_remaining": remaining,
                "steps_with_assignments": sum(1 for record in step_records if record.assignments),
                "use_gaussian_noise": args.use_gaussian_noise,
                "result_dir": str(RESULT_DIR),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

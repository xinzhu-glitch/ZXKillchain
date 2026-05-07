from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from killchain_scale_config import get_algorithm_config, get_phase_scale


RESULT_DIR = Path(__file__).resolve().parent / "results" / "phase1"


# This phase keeps the simplest static engagement model and uses MO-FWA to
# optimize closed kill-chain assignment under discrete 0-1 style constraints.


@dataclass(frozen=True)
class ReconUnit:
    name: str
    position: tuple[float, float]
    detect_range: float
    detect_prob: float
    cost: float
    threat: float
    capacity: int


@dataclass(frozen=True)
class CommandUnit:
    name: str
    position: tuple[float, float]
    command_range: float
    command_prob: float
    cost: float
    threat: float
    capacity: int


@dataclass(frozen=True)
class StrikeUnit:
    name: str
    position: tuple[float, float]
    strike_range: float
    hit_prob: float
    ammo_cost: float


@dataclass(frozen=True)
class Target:
    name: str
    position: tuple[float, float]
    value: float
    damage_threshold: float
    speed: float
    heading: str


@dataclass(frozen=True)
class KillChainAssignment:
    target: str
    recon: str
    command: str
    strikes: list[str]
    kill_probability: float
    target_value: float
    objective_contribution: float


@dataclass(frozen=True)
class Phase1Scenario:
    recon_units: list[ReconUnit]
    command_units: list[CommandUnit]
    strike_units: list[StrikeUnit]
    targets: list[Target]
    recon_command_links: np.ndarray
    command_strike_links: np.ndarray


def _expand_recon_units(base_units: list[ReconUnit], count: int) -> list[ReconUnit]:
    expanded: list[ReconUnit] = []
    for idx in range(count):
        base = base_units[idx % len(base_units)]
        layer = idx // len(base_units)
        expanded.append(
            replace(
                base,
                name=f"R{idx + 1}",
                position=(base.position[0] + 2.0 * layer, base.position[1] + 3.0 * layer),
            )
        )
    return expanded


def _expand_command_units(base_units: list[CommandUnit], count: int) -> list[CommandUnit]:
    expanded: list[CommandUnit] = []
    for idx in range(count):
        base = base_units[idx % len(base_units)]
        layer = idx // len(base_units)
        expanded.append(
            replace(
                base,
                name=f"C{idx + 1}",
                position=(base.position[0] + 2.0 * layer, base.position[1] + 3.0 * layer),
            )
        )
    return expanded


def _expand_strike_units(base_units: list[StrikeUnit], count: int) -> list[StrikeUnit]:
    expanded: list[StrikeUnit] = []
    for idx in range(count):
        base = base_units[idx % len(base_units)]
        layer = idx // len(base_units)
        expanded.append(
            replace(
                base,
                name=f"S{idx + 1}",
                position=(base.position[0] + 1.5 * layer, base.position[1] + 2.5 * layer),
            )
        )
    return expanded


def _expand_targets(base_targets: list[Target], count: int) -> list[Target]:
    expanded: list[Target] = []
    for idx in range(count):
        base = base_targets[idx % len(base_targets)]
        layer = idx // len(base_targets)
        expanded.append(
            replace(
                base,
                name=f"T{idx + 1}",
                position=(base.position[0] + 4.0 * layer, base.position[1] + 2.0 * layer),
            )
        )
    return expanded


def _build_relation_matrix(rows: int, cols: int, pattern_stride: int) -> np.ndarray:
    # Start from fully connected graph and drop part of edges, then fix isolated
    # rows/cols to keep each platform still usable by optimization.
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


def euclidean_distance(point_a: tuple[float, float], point_b: tuple[float, float]) -> float:
    ax, ay = point_a
    bx, by = point_b
    return float(np.hypot(ax - bx, ay - by))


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


def _load_targets(cfg_items: list[dict]) -> list[Target]:
    return [
        Target(
            name=str(item["name"]),
            position=_to_xy(item["position"]),
            value=float(item["value"]),
            damage_threshold=float(item["damage_threshold"]),
            speed=float(item["speed"]),
            heading=str(item["heading"]),
        )
        for item in cfg_items
    ]


def build_phase1_scenario() -> Phase1Scenario:
    scale_cfg = get_phase_scale("phase1")
    m1 = int(scale_cfg["m1"])
    m2 = int(scale_cfg["m2"])
    m3 = int(scale_cfg["m3"])
    n_targets = int(scale_cfg["n_targets"])

    recon_units = _load_recon_units(scale_cfg["recon_units_base"])
    command_units = _load_command_units(scale_cfg["command_units_base"])
    strike_units = _load_strike_units(scale_cfg["strike_units_base"])
    targets = _load_targets(scale_cfg["targets_base"])

    # Scale all platform/target sets from the unified config file.
    recon_units = _expand_recon_units(recon_units, m1)
    command_units = _expand_command_units(command_units, m2)
    strike_units = _expand_strike_units(strike_units, m3)
    targets = _expand_targets(targets, n_targets)

    recon_command_links = _build_relation_matrix(m1, m2, pattern_stride=2)
    command_strike_links = _build_relation_matrix(m2, m3, pattern_stride=3)
    return Phase1Scenario(
        recon_units=recon_units,
        command_units=command_units,
        strike_units=strike_units,
        targets=targets,
        recon_command_links=recon_command_links,
        command_strike_links=command_strike_links,
    )


def target_detectable(recon: ReconUnit, target: Target) -> bool:
    return euclidean_distance(recon.position, target.position) <= recon.detect_range


def target_commandable(command: CommandUnit, target: Target) -> bool:
    return euclidean_distance(command.position, target.position) <= command.command_range


def target_strikeable(strike: StrikeUnit, target: Target) -> bool:
    return euclidean_distance(strike.position, target.position) <= strike.strike_range


def compute_kill_probability(recon: ReconUnit, command: CommandUnit, strikes: list[StrikeUnit]) -> float:
    strike_success = 1.0 - float(np.prod([1.0 - unit.hit_prob for unit in strikes]))
    return recon.detect_prob * command.command_prob * strike_success


def build_phase1_assignment_with_order(
    scenario: Phase1Scenario,
    target_order: list[str],
    rng: random.Random,
) -> list[KillChainAssignment]:
    # A single construction pass under a fixed target order. This is the
    # building block used by MO-FWA individuals and sparks.
    recon_load = {unit.name: 0 for unit in scenario.recon_units}
    command_load = {unit.name: 0 for unit in scenario.command_units}
    strike_available = {unit.name: True for unit in scenario.strike_units}
    target_map = {unit.name: unit for unit in scenario.targets}
    assignments: list[KillChainAssignment] = []

    for target_name in target_order:
        target = target_map[target_name]
        feasible_choices = []

        for recon_idx, recon in enumerate(scenario.recon_units):
            if recon_load[recon.name] >= recon.capacity or not target_detectable(recon, target):
                continue

            for command_idx, command in enumerate(scenario.command_units):
                if command_load[command.name] >= command.capacity:
                    continue
                if scenario.recon_command_links[recon_idx, command_idx] != 1:
                    continue
                if not target_commandable(command, target):
                    continue

                candidate_strikes = []
                for strike_idx, strike in enumerate(scenario.strike_units):
                    if not strike_available[strike.name]:
                        continue
                    if scenario.command_strike_links[command_idx, strike_idx] != 1:
                        continue
                    if not target_strikeable(strike, target):
                        continue
                    candidate_strikes.append(strike)

                rng.shuffle(candidate_strikes)
                selected_strikes = []
                kill_probability = 0.0
                for strike in candidate_strikes:
                    selected_strikes.append(strike)
                    kill_probability = compute_kill_probability(recon, command, selected_strikes)
                    if kill_probability >= target.damage_threshold:
                        break

                if kill_probability < target.damage_threshold:
                    continue

                ammo_cost = sum(unit.ammo_cost for unit in selected_strikes)
                contribution = target.value * kill_probability
                local_score = contribution - ammo_cost
                feasible_choices.append((local_score, recon, command, selected_strikes, kill_probability, contribution))

        if not feasible_choices:
            continue

        feasible_choices.sort(key=lambda item: item[0], reverse=True)
        sampled_candidates = feasible_choices[: min(3, len(feasible_choices))]
        picked = sampled_candidates[0] if rng.random() < 0.6 else rng.choice(sampled_candidates)
        _, recon, command, selected_strikes, kill_probability, objective_gain = picked
        recon_load[recon.name] += 1
        command_load[command.name] += 1
        for strike in selected_strikes:
            strike_available[strike.name] = False

        assignments.append(
            KillChainAssignment(
                target=target.name,
                recon=recon.name,
                command=command.name,
                strikes=[unit.name for unit in selected_strikes],
                kill_probability=kill_probability,
                target_value=target.value,
                objective_contribution=objective_gain,
            )
        )

    return assignments


def random_phase1_assignment(scenario: Phase1Scenario, rng: random.Random) -> list[KillChainAssignment]:
    target_order = [target.name for target in scenario.targets]
    rng.shuffle(target_order)
    return build_phase1_assignment_with_order(scenario, target_order, rng)


def explode_phase1_assignment(
    base_assignment: list[KillChainAssignment],
    scenario: Phase1Scenario,
    rng: random.Random,
) -> list[KillChainAssignment]:
    base_order = [item.target for item in base_assignment]
    all_targets = [target.name for target in scenario.targets]
    missing_targets = [name for name in all_targets if name not in base_order]
    exploded_order = base_order + missing_targets

    if len(exploded_order) > 1:
        i, j = rng.sample(range(len(exploded_order)), 2)
        exploded_order[i], exploded_order[j] = exploded_order[j], exploded_order[i]

    return build_phase1_assignment_with_order(scenario, exploded_order, rng)


def evaluate_phase1_solution(scenario: Phase1Scenario, assignments: list[KillChainAssignment]) -> float:
    # Fitness combines effectiveness, resource usage and uncovered-target penalty.
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}

    used_strikes = {name for item in assignments for name in item.strikes}
    used_recon = {item.recon for item in assignments}
    used_command = {item.command for item in assignments}
    covered_targets = {item.target for item in assignments}

    strike_cost = sum(strike_map[name].ammo_cost for name in used_strikes)
    threat_damage = sum(recon_map[name].cost * recon_map[name].threat for name in used_recon) + \
        sum(command_map[name].cost * command_map[name].threat for name in used_command)
    strike_efficiency = sum(item.objective_contribution for item in assignments)
    uncovered_penalty = (len(scenario.targets) - len(covered_targets)) * 2000.0

    return strike_efficiency - strike_cost - threat_damage - uncovered_penalty


def compute_phase1_metrics(scenario: Phase1Scenario, assignments: list[KillChainAssignment]) -> dict[str, float]:
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}

    used_strikes = {name for item in assignments for name in item.strikes}
    used_recon = {item.recon for item in assignments}
    used_command = {item.command for item in assignments}

    total_strike_cost = sum(strike_map[name].ammo_cost for name in used_strikes)
    total_threat = sum(recon_map[name].cost * recon_map[name].threat for name in used_recon) + \
        sum(command_map[name].cost * command_map[name].threat for name in used_command)
    total_efficiency = sum(item.objective_contribution for item in assignments)

    return {
        "strike_efficiency": round(total_efficiency, 4),
        "weapon_cost": round(total_strike_cost, 4),
        "threat_damage": round(total_threat, 4),
        "targets_assigned": len({item.target for item in assignments}),
    }


def mo_fwa_phase1_assignment(
    scenario: Phase1Scenario,
    pop_size: int | None = None,
    max_gen: int | None = None,
    sparks_per_firework: int | None = None,
    seed: int | None = None,
) -> tuple[list[KillChainAssignment], dict[str, float]]:
    alg_cfg = get_algorithm_config("phase1")
    scale_cfg = get_phase_scale("phase1")
    pop_size = int(pop_size if pop_size is not None else alg_cfg["pop_size"])
    max_gen = int(max_gen if max_gen is not None else alg_cfg["max_gen"])
    sparks_per_firework = int(sparks_per_firework if sparks_per_firework is not None else alg_cfg["sparks_per_firework"])
    seed = int(seed if seed is not None else scale_cfg["seed"])

    # MO-FWA core loop: fireworks = current solutions, sparks = neighborhood
    # perturbations around each firework, top-k survive to next generation.
    rng = random.Random(seed)

    fireworks = [random_phase1_assignment(scenario, rng) for _ in range(pop_size)]
    best_solution = []
    best_score = float("-inf")

    for _ in range(max_gen):
        # Explosion: create local perturbations around each firework.
        pool = list(fireworks)
        for firework in fireworks:
            for _ in range(sparks_per_firework):
                pool.append(explode_phase1_assignment(firework, scenario, rng))

        scored = [(solution, evaluate_phase1_solution(scenario, solution)) for solution in pool]
        scored.sort(key=lambda item: item[1], reverse=True)

        if scored and scored[0][1] > best_score:
            best_solution, best_score = scored[0]

        fireworks = [solution for solution, _ in scored[:pop_size]]

    if len({item.target for item in best_solution}) < len(scenario.targets):
        fallback_order = [target.name for target in sorted(scenario.targets, key=lambda item: item.value, reverse=True)]
        fallback_solution = build_phase1_assignment_with_order(scenario, fallback_order, rng)
        if evaluate_phase1_solution(scenario, fallback_solution) > best_score:
            best_solution = fallback_solution

    if len({item.target for item in best_solution}) < len(scenario.targets):
        raise RuntimeError("MO-FWA 未找到覆盖全部目标的可行闭合杀伤链方案")

    return best_solution, compute_phase1_metrics(scenario, best_solution)


def export_summary(
    scenario: Phase1Scenario,
    assignments: list[KillChainAssignment],
    metrics: dict[str, float],
) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    summary = {
        "phase": "phase1_static_single_wave",
        "scenario": {
            "recon_units": [unit.__dict__ for unit in scenario.recon_units],
            "command_units": [unit.__dict__ for unit in scenario.command_units],
            "strike_units": [unit.__dict__ for unit in scenario.strike_units],
            "targets": [unit.__dict__ for unit in scenario.targets],
            "recon_command_links": scenario.recon_command_links.tolist(),
            "command_strike_links": scenario.command_strike_links.tolist(),
        },
        "assignments": [item.__dict__ for item in assignments],
        "metrics": metrics,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    lines = [
        "Phase 1 Static Single Wave Summary",
        f"Strike efficiency: {metrics['strike_efficiency']:.4f}",
        f"Weapon cost: {metrics['weapon_cost']:.4f}",
        f"Threat damage: {metrics['threat_damage']:.4f}",
        "",
        "Assignments:",
    ]
    for item in assignments:
        lines.append(
            f"{item.target}: {item.recon} -> {item.command} -> {', '.join(item.strikes)} | "
            f"kill_probability={item.kill_probability:.4f}"
        )
    (RESULT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def plot_battle_layout(scenario: Phase1Scenario, assignments: list[KillChainAssignment]) -> None:
    fig, ax = plt.subplots(figsize=(12, 7))

    recon_positions = np.array([unit.position for unit in scenario.recon_units])
    command_positions = np.array([unit.position for unit in scenario.command_units])
    strike_positions = np.array([unit.position for unit in scenario.strike_units])
    target_positions = np.array([unit.position for unit in scenario.targets])

    ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=100, label="Recon")
    ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=120, label="Command")
    ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=100, label="Strike")
    ax.scatter(target_positions[:, 0], target_positions[:, 1], c="#d62728", s=130, marker="X", label="Target")

    for unit in scenario.recon_units + scenario.command_units + scenario.strike_units + scenario.targets:
        ax.text(unit.position[0] + 1.5, unit.position[1] + 1.5, unit.name, fontsize=9)

    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    target_map = {unit.name: unit for unit in scenario.targets}

    for item in assignments:
        recon = recon_map[item.recon]
        command = command_map[item.command]
        target = target_map[item.target]
        ax.plot(
            [recon.position[0], command.position[0]],
            [recon.position[1], command.position[1]],
            linestyle="--",
            color="#4c78a8",
            linewidth=1.4,
        )
        for strike_name in item.strikes:
            strike = strike_map[strike_name]
            ax.plot(
                [command.position[0], strike.position[0]],
                [command.position[1], strike.position[1]],
                linestyle=":",
                color="#54a24b",
                linewidth=1.4,
            )
            ax.plot(
                [strike.position[0], target.position[0]],
                [strike.position[1], target.position[1]],
                linestyle="-",
                color="#e45756",
                linewidth=1.6,
                alpha=0.8,
            )

    ax.set_title("Phase 1 Battle Layout and Closed Kill Chains")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "battle_layout.png", dpi=200)
    plt.close(fig)


def plot_chain_summary(assignments: list[KillChainAssignment]) -> None:
    fig, ax = plt.subplots(figsize=(10, 5.5))
    targets = [item.target for item in assignments]
    probabilities = [item.kill_probability for item in assignments]
    thresholds = [0.0] * len(assignments)

    ax.bar(targets, probabilities, color="#4c78a8", alpha=0.85, label="Kill probability")
    for idx, item in enumerate(assignments):
        thresholds[idx] = item.kill_probability
        ax.text(idx, item.kill_probability + 0.015, f"{item.kill_probability:.2f}", ha="center", fontsize=9)

    ax.set_ylim(0.0, 1.0)
    ax.set_ylabel("Probability")
    ax.set_title("Phase 1 Target Kill Probability")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "kill_probability.png", dpi=200)
    plt.close(fig)


def plot_kill_chain_graph(assignments: list[KillChainAssignment]) -> None:
    recon_nodes = sorted({item.recon for item in assignments})
    command_nodes = sorted({item.command for item in assignments})
    strike_nodes = sorted({strike for item in assignments for strike in item.strikes})
    target_nodes = sorted({item.target for item in assignments})

    def node_positions(names: list[str], x: float) -> dict[str, tuple[float, float]]:
        if not names:
            return {}
        ys = np.linspace(0.9, 0.1, len(names))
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
    ax.set_title("Phase 1 Kill-Chain Relation Graph")
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.axis("off")

    for (src, dst), weight in edge_weights.items():
        x0, y0 = pos[src]
        x1, y1 = pos[dst]
        ax.plot([x0, x1], [y0, y1], color="#7f7f7f", linewidth=0.8 + 0.7 * weight, alpha=0.75)

    for names, color in (
        (recon_nodes, "#1f77b4"),
        (command_nodes, "#2ca02c"),
        (strike_nodes, "#ff7f0e"),
        (target_nodes, "#d62728"),
    ):
        for name in names:
            x, y = pos[name]
            ax.scatter([x], [y], s=160, c=color)
            ax.text(x + 0.01, y + 0.01, name, fontsize=8)

    ax.text(0.1, 0.97, "Recon", fontsize=10, ha="center")
    ax.text(0.37, 0.97, "Command", fontsize=10, ha="center")
    ax.text(0.64, 0.97, "Strike", fontsize=10, ha="center")
    ax.text(0.9, 0.97, "Target", fontsize=10, ha="center")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "kill_chain_graph.png", dpi=200)
    plt.close(fig)


def save_battle_layout_gif(scenario: Phase1Scenario, assignments: list[KillChainAssignment]) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))

    recon_map = {unit.name: unit for unit in scenario.recon_units}
    command_map = {unit.name: unit for unit in scenario.command_units}
    strike_map = {unit.name: unit for unit in scenario.strike_units}
    target_map = {unit.name: unit for unit in scenario.targets}

    def draw_frame(frame_idx: int) -> None:
        ax.clear()
        recon_positions = np.array([unit.position for unit in scenario.recon_units])
        command_positions = np.array([unit.position for unit in scenario.command_units])
        strike_positions = np.array([unit.position for unit in scenario.strike_units])
        target_positions = np.array([unit.position for unit in scenario.targets])

        ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=80, label="Recon")
        ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=90, label="Command")
        ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=80, label="Strike")
        ax.scatter(target_positions[:, 0], target_positions[:, 1], c="#d62728", s=100, marker="X", label="Target")

        for unit in scenario.recon_units + scenario.command_units + scenario.strike_units + scenario.targets:
            ax.text(unit.position[0] + 1.2, unit.position[1] + 1.0, unit.name, fontsize=7)

        for item in assignments[:frame_idx]:
            recon = recon_map[item.recon]
            command = command_map[item.command]
            target = target_map[item.target]
            ax.plot([recon.position[0], command.position[0]], [recon.position[1], command.position[1]], "--", color="#4c78a8", linewidth=1.2)
            for strike_name in item.strikes:
                strike = strike_map[strike_name]
                ax.plot([command.position[0], strike.position[0]], [command.position[1], strike.position[1]], ":", color="#54a24b", linewidth=1.2)
                ax.plot([strike.position[0], target.position[0]], [strike.position[1], target.position[1]], "-", color="#e45756", linewidth=1.4)

        ax.set_title(f"Phase 1 Kill-Chain Build Process (frame {frame_idx}/{len(assignments)})")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(assignments) + 1, interval=850)
    anim.save(RESULT_DIR / "battle_layout.gif", writer=PillowWriter(fps=1.2))
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 1 static single-wave simulation")
    parser.add_argument(
        "--skip-visuals",
        action="store_true",
        help="Skip plotting and GIF generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenario = build_phase1_scenario()
    try:
        assignments, metrics = mo_fwa_phase1_assignment(scenario)
    except RuntimeError as exc:
        # Keep result generation available even under infeasible full-coverage
        # scale settings, so users can still inspect partial chains.
        fallback_order = [target.name for target in sorted(scenario.targets, key=lambda item: item.value, reverse=True)]
        fallback_rng = random.Random(int(get_phase_scale("phase1")["seed"]))
        assignments = build_phase1_assignment_with_order(scenario, fallback_order, fallback_rng)
        metrics = compute_phase1_metrics(scenario, assignments)
        metrics["targets_total"] = len(scenario.targets)
        metrics["coverage_ratio"] = round(len({item.target for item in assignments}) / max(1, len(scenario.targets)), 4)
        metrics["warning"] = str(exc)

    export_summary(scenario, assignments, metrics)
    if not args.skip_visuals:
        plot_battle_layout(scenario, assignments)
        plot_chain_summary(assignments)
        plot_kill_chain_graph(assignments)
        save_battle_layout_gif(scenario, assignments)

    print("Phase 1 completed.")
    print(json.dumps(metrics, indent=2))
    print(f"Results saved to: {RESULT_DIR}")


if __name__ == "__main__":
    main()

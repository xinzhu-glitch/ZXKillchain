from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter

from killchain_scale_config import get_phase_scale
from phase4_bidirectional_ops import (
    DynamicTarget,
    Phase4Scenario,
    Phase4RuntimeOptions,
    StepAssignment,
    build_penetration_model_summary,
    build_phase4_scenario,
    run_phase4_simulation,
)


RESULT_DIR = Path(__file__).resolve().parent / "results" / "phase5"


# Phase5 performs strategy-vs-strategy batch evaluation on top of Phase4
# simulator, then ranks combinations by a composite combat-effectiveness score.


@dataclass(frozen=True)
class AStrategy:
    name: str
    defense_priority: float
    offense_priority: float
    strike_ammo_init: int
    cooldown_steps: int


@dataclass(frozen=True)
class BStrategy:
    name: str
    blue_layout: list[str]
    speed_scale: float
    threshold_shift: float
    value_scale: float
    red_hardening: float


def get_category_template() -> dict[str, dict]:
    cfg = get_phase_scale("phase5")
    return {str(key): value for key, value in cfg["category_template"].items()}


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def build_blue_targets(base_targets: list[DynamicTarget], strategy: BStrategy) -> list[DynamicTarget]:
    category_template = get_category_template()
    rebuilt: list[DynamicTarget] = []
    for idx, base_target in enumerate(base_targets):
        category = strategy.blue_layout[idx % len(strategy.blue_layout)]
        template = category_template[category]
        vx, vy = float(template["velocity"][0]), float(template["velocity"][1])
        rebuilt.append(
            DynamicTarget(
                name=f"B{idx+1}",
                mission="defense",
                category=category,
                position=base_target.position,
                velocity=(vx * strategy.speed_scale, vy * strategy.speed_scale),
                value=float(template["value"]) * strategy.value_scale,
                damage_threshold=clamp(float(template["threshold"]) + strategy.threshold_shift, 0.45, 0.88),
                active=True,
            )
        )
    return rebuilt


def build_red_targets(base_targets: list[DynamicTarget], strategy: BStrategy) -> list[DynamicTarget]:
    rebuilt: list[DynamicTarget] = []
    for target in base_targets:
        rebuilt.append(
            replace(
                target,
                value=target.value * (1.0 + 0.08 * strategy.red_hardening),
                damage_threshold=clamp(target.damage_threshold + 0.04 * strategy.red_hardening, 0.45, 0.9),
                active=True,
            )
        )
    return rebuilt


def build_scenario_for_pair(
    base_scenario: Phase4Scenario,
    a_strategy: AStrategy,
    b_strategy: BStrategy,
    seed_offset: int,
) -> Phase4Scenario:
    return replace(
        base_scenario,
        blue_targets=build_blue_targets(base_scenario.blue_targets, b_strategy),
        red_targets=build_red_targets(base_scenario.red_targets, b_strategy),
        defense_priority=a_strategy.defense_priority,
        offense_priority=a_strategy.offense_priority,
        strike_ammo_init=a_strategy.strike_ammo_init,
        strike_cooldown_steps=a_strategy.cooldown_steps,
        rng_seed=base_scenario.rng_seed + seed_offset,
    )


def compute_pair_metrics(
    scenario: Phase4Scenario,
    step_records,
    assignments: list[StepAssignment],
    ammo_timeline,
    key_timeline,
    runtime_seconds: float,
) -> dict[str, float]:
    # Build a comparable scoreboard across strategy pairs. We keep both
    # interpretable sub-metrics and a weighted composite score for ranking.
    blue_total = len(scenario.blue_targets)
    red_total = len(scenario.red_targets)

    neutralized_blue = sum(item.neutralized_blue for item in step_records)
    neutralized_red = sum(item.neutralized_red for item in step_records)
    defense_rate = neutralized_blue / blue_total if blue_total else 0.0
    offense_rate = neutralized_red / red_total if red_total else 0.0

    key_assets_remaining = key_timeline[-1][1] if key_timeline else scenario.key_assets_init
    key_survival = key_assets_remaining / scenario.key_assets_init if scenario.key_assets_init else 0.0

    total_initial_ammo = scenario.strike_ammo_init * len(scenario.strike_units)
    final_ammo = ammo_timeline[-1][1] if ammo_timeline else total_initial_ammo
    ammo_used_ratio = (total_initial_ammo - final_ammo) / max(1, total_initial_ammo)

    defense_steps = [item.step for item in assignments if item.mission == "defense"]
    response_speed = 0.0
    if defense_steps and scenario.total_steps > 1:
        response_speed = 1.0 - (sum(defense_steps) / len(defense_steps)) / (scenario.total_steps - 1)

    composite_score = (
        0.38 * defense_rate
        + 0.20 * offense_rate
        + 0.24 * key_survival
        + 0.08 * (1.0 - ammo_used_ratio)
        + 0.10 * response_speed
    )

    return {
        "defense_rate": round(defense_rate, 4),
        "offense_rate": round(offense_rate, 4),
        "key_survival": round(key_survival, 4),
        "ammo_used_ratio": round(ammo_used_ratio, 4),
        "response_speed": round(response_speed, 4),
        "composite_score": round(composite_score, 4),
        "neutralized_blue": int(neutralized_blue),
        "neutralized_red": int(neutralized_red),
        "key_assets_remaining": int(key_assets_remaining),
        "steps_executed": int(len(step_records)),
        "runtime_seconds": round(float(runtime_seconds), 4),
    }


def strategy_grid() -> tuple[list[AStrategy], list[BStrategy]]:
    scale_cfg = get_phase_scale("phase5")
    a_count = int(scale_cfg["a_strategy_count"])
    b_count = int(scale_cfg["b_strategy_count"])

    a_strategies = [AStrategy(**item) for item in scale_cfg["a_strategies"]]
    b_strategies = [BStrategy(**item) for item in scale_cfg["b_strategies"]]

    # Config-driven truncation controls evaluation scale without touching code.
    return a_strategies[: max(1, min(a_count, len(a_strategies)))], b_strategies[: max(1, min(b_count, len(b_strategies)))]


def evaluate_strategy_pair_task(task: tuple[Phase4Scenario, AStrategy, BStrategy, int, Phase4RuntimeOptions]) -> dict:
    base_scenario, a_strategy, b_strategy, seed, runtime_options = task
    start = time.perf_counter()
    scenario = build_scenario_for_pair(base_scenario, a_strategy, b_strategy, seed_offset=seed)
    step_records, assignments, ammo_timeline, key_timeline, _ = run_phase4_simulation(
        scenario,
        runtime_options=runtime_options,
    )
    runtime_seconds = time.perf_counter() - start
    metrics = compute_pair_metrics(
        scenario,
        step_records,
        assignments,
        ammo_timeline,
        key_timeline,
        runtime_seconds=runtime_seconds,
    )
    return {
        "a_strategy": a_strategy.name,
        "b_strategy": b_strategy.name,
        "scenario": {
            "defense_priority": scenario.defense_priority,
            "offense_priority": scenario.offense_priority,
            "strike_ammo_init": scenario.strike_ammo_init,
            "cooldown_steps": scenario.strike_cooldown_steps,
        },
        "metrics": metrics,
        "detail": {
            "a_strategy": a_strategy.name,
            "b_strategy": b_strategy.name,
            "scenario": scenario,
            "step_records": step_records,
            "assignments": assignments,
            "key_timeline": key_timeline,
        },
    }


def run_strategy_evaluation(
    use_parallel: bool = False,
    jobs: int | None = None,
    phase4_runtime_options: Phase4RuntimeOptions | None = None,
) -> tuple[list[dict], list[AStrategy], list[BStrategy], dict]:
    scale_cfg = get_phase_scale("phase5")
    base_seed = int(scale_cfg["seed"])

    base_scenario = build_phase4_scenario()
    a_strategies, b_strategies = strategy_grid()
    runtime_options = phase4_runtime_options or Phase4RuntimeOptions()

    tasks: list[tuple[Phase4Scenario, AStrategy, BStrategy, int, Phase4RuntimeOptions]] = []
    run_idx = 0
    for a_strategy in a_strategies:
        for b_strategy in b_strategies:
            tasks.append((base_scenario, a_strategy, b_strategy, base_seed + run_idx, runtime_options))
            run_idx += 1

    pair_payloads: list[dict]
    if use_parallel and len(tasks) > 1:
        worker_count = jobs if jobs and jobs > 0 else min(len(tasks), mp.cpu_count())
        with mp.get_context("spawn").Pool(processes=worker_count) as pool:
            pair_payloads = pool.map(evaluate_strategy_pair_task, tasks)
    else:
        pair_payloads = [evaluate_strategy_pair_task(task) for task in tasks]

    results: list[dict] = []
    best_detail: dict | None = None
    best_score = float("-inf")
    for payload in pair_payloads:
        results.append(
            {
                "a_strategy": payload["a_strategy"],
                "b_strategy": payload["b_strategy"],
                "scenario": payload["scenario"],
                "metrics": payload["metrics"],
            }
        )

        if payload["metrics"]["composite_score"] > best_score:
            best_score = payload["metrics"]["composite_score"]
            best_detail = payload["detail"]

    results.sort(key=lambda item: item["metrics"]["composite_score"], reverse=True)
    return results, a_strategies, b_strategies, (best_detail or {"step_records": [], "assignments": []})


def plot_score_heatmap(results: list[dict], a_strategies: list[AStrategy], b_strategies: list[BStrategy]) -> None:
    score_matrix = np.zeros((len(a_strategies), len(b_strategies)), dtype=float)
    a_index = {item.name: idx for idx, item in enumerate(a_strategies)}
    b_index = {item.name: idx for idx, item in enumerate(b_strategies)}

    for item in results:
        ai = a_index[item["a_strategy"]]
        bi = b_index[item["b_strategy"]]
        score_matrix[ai, bi] = item["metrics"]["composite_score"]

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(score_matrix, cmap="YlGnBu", aspect="auto")

    ax.set_xticks(range(len(b_strategies)))
    ax.set_xticklabels([item.name for item in b_strategies], rotation=20)
    ax.set_yticks(range(len(a_strategies)))
    ax.set_yticklabels([item.name for item in a_strategies])
    ax.set_title("Phase 5 Composite Score Heatmap")

    for i in range(score_matrix.shape[0]):
        for j in range(score_matrix.shape[1]):
            ax.text(j, i, f"{score_matrix[i, j]:.2f}", ha="center", va="center", color="black", fontsize=9)

    fig.colorbar(im, ax=ax, label="Composite score")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "score_heatmap.png", dpi=200)
    plt.close(fig)


def plot_top_pairs(results: list[dict], top_n: int = 6) -> None:
    top = results[:top_n]
    labels = [f"{item['a_strategy']}\nvs\n{item['b_strategy']}" for item in top]
    scores = [item["metrics"]["composite_score"] for item in top]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(labels, scores, color="#4c78a8")
    ax.set_ylabel("Composite score")
    ax.set_title("Phase 5 Top Strategy Pairs")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "top_pairs.png", dpi=200)
    plt.close(fig)


def plot_tradeoff(results: list[dict]) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    defense = [item["metrics"]["defense_rate"] for item in results]
    offense = [item["metrics"]["offense_rate"] for item in results]
    key_survival = [item["metrics"]["key_survival"] for item in results]

    scatter = ax.scatter(defense, offense, c=key_survival, cmap="viridis", s=80, alpha=0.85)
    ax.set_xlabel("Defense success rate")
    ax.set_ylabel("Offense success rate")
    ax.set_title("Phase 5 Strategy Tradeoff")
    ax.grid(alpha=0.25)
    fig.colorbar(scatter, ax=ax, label="Key asset survival")
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "tradeoff.png", dpi=200)
    plt.close(fig)


def plot_radar_metrics(results: list[dict], top_n: int = 3) -> None:
    if not results:
        return

    top = results[: max(1, top_n)]
    metric_labels = [
        "Blue survival",
        "Resource remain",
        "Red neutralization",
        "Counterstrike effect",
        "Compute efficiency",
    ]

    angles = np.linspace(0, 2 * np.pi, len(metric_labels), endpoint=False).tolist()
    angles += angles[:1]

    runtimes = [max(1e-6, float(item["metrics"].get("runtime_seconds", 1.0))) for item in top]
    min_runtime = min(runtimes)

    fig, ax = plt.subplots(figsize=(8.2, 7.5), subplot_kw={"polar": True})
    palette = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]

    for idx, item in enumerate(top):
        metrics = item["metrics"]
        values = [
            float(metrics["key_survival"]),
            max(0.0, min(1.0, 1.0 - float(metrics["ammo_used_ratio"]))),
            float(metrics["offense_rate"]),
            float(metrics["defense_rate"]),
            max(0.0, min(1.0, min_runtime / max(1e-6, float(metrics.get("runtime_seconds", 1.0))))),
        ]
        values += values[:1]

        color = palette[idx % len(palette)]
        label = f"{item['a_strategy']} vs {item['b_strategy']}"
        ax.plot(angles, values, linewidth=2.0, color=color, label=label)
        ax.fill(angles, values, color=color, alpha=0.12)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_labels)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
    ax.set_title("Phase 5 Multi-Metric Radar (Top Strategy Pairs)")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1))
    fig.tight_layout()
    fig.savefig(RESULT_DIR / "radar_metrics.png", dpi=220)
    plt.close(fig)


def plot_kill_chain_graph(best_detail: dict) -> None:
    assignments = best_detail.get("assignments", [])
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
    ax.set_title("Phase 5 Best-Pair Kill-Chain Relation Graph")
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


def save_best_pair_demo_gif(best_detail: dict) -> None:
    step_records = best_detail.get("step_records", [])
    if not step_records:
        return

    steps = [item.step for item in step_records]
    def_asg = [item.defense_assignments for item in step_records]
    off_asg = [item.offense_assignments for item in step_records]
    neutral_blue = [item.neutralized_blue for item in step_records]
    neutral_red = [item.neutralized_red for item in step_records]

    fig, ax = plt.subplots(figsize=(10, 5.5))

    def draw_frame(frame_idx: int) -> None:
        ax.clear()
        s = steps[: frame_idx + 1]
        d = def_asg[: frame_idx + 1]
        o = off_asg[: frame_idx + 1]
        nb = neutral_blue[: frame_idx + 1]
        nr = neutral_red[: frame_idx + 1]
        ax.bar(s, d, alpha=0.45, color="#1f77b4", label="Defense assignments")
        ax.bar(s, o, alpha=0.45, color="#ff7f0e", label="Offense assignments")
        ax.plot(s, nb, marker="o", linewidth=2.0, color="#2ca02c", label="Blue neutralized")
        ax.plot(s, nr, marker="s", linewidth=2.0, color="#d62728", label="Red neutralized")
        ax.set_xlabel("Step")
        ax.set_ylabel("Count")
        ax.set_title(f"Phase 5 Best-Pair Combat Demo (step {steps[frame_idx]})")
        ax.grid(alpha=0.25)
        ax.legend(loc="upper right")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(step_records), interval=700)
    anim.save(RESULT_DIR / "best_pair_demo.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def save_best_pair_battle_layout_gif(best_detail: dict) -> None:
    scenario: Phase4Scenario | None = best_detail.get("scenario")
    step_records = best_detail.get("step_records", [])
    assignments = best_detail.get("assignments", [])
    if scenario is None or not step_records:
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
        ax.scatter(recon_positions[:, 0], recon_positions[:, 1], c="#1f77b4", s=66, label="Recon")
        ax.scatter(command_positions[:, 0], command_positions[:, 1], c="#2ca02c", s=72, label="Command")
        ax.scatter(strike_positions[:, 0], strike_positions[:, 1], c="#ff7f0e", s=66, label="Strike")

        bx = [target.position[0] + target.velocity[0] * scenario.dt * step for target in scenario.blue_targets]
        by = [target.position[1] + target.velocity[1] * scenario.dt * step for target in scenario.blue_targets]
        rx = [target.position[0] + target.velocity[0] * scenario.dt * step for target in scenario.red_targets]
        ry = [target.position[1] + target.velocity[1] * scenario.dt * step for target in scenario.red_targets]
        ax.scatter(bx, by, c="#d62728", marker="X", s=80, label="Blue targets")
        ax.scatter(rx, ry, c="#9467bd", marker="D", s=60, label="Red nodes")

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

        ax.set_title(
            f"Phase 5 Best-Pair Spatial Combat Demo (step {step})\n"
            f"A={best_detail.get('a_strategy', 'N/A')} vs B={best_detail.get('b_strategy', 'N/A')}"
        )
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.2)
        ax.legend(loc="upper left")

    anim = FuncAnimation(fig, lambda i: draw_frame(i), frames=len(step_records), interval=700)
    anim.save(RESULT_DIR / "battle_layout.gif", writer=PillowWriter(fps=1.5))
    plt.close(fig)


def export_summary(results: list[dict], a_strategies: list[AStrategy], b_strategies: list[BStrategy], base_scenario: Phase4Scenario) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    payload = {
        "phase": "phase5_strategy_evaluation",
        "algorithm": "BGWO Strategy Evaluation",
        "phase4_penetration_model": build_penetration_model_summary(base_scenario),
        "a_strategies": [asdict(item) for item in a_strategies],
        "b_strategies": [asdict(item) for item in b_strategies],
        "results": results,
    }
    (RESULT_DIR / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "Phase 5 Strategy Evaluation Summary",
        f"Total strategy pairs: {len(results)}",
        f"Phase4 penetration model: outer_x={base_scenario.penetration_outer_x:.1f}, inner_x={base_scenario.penetration_inner_x:.1f}, power={base_scenario.penetration_distance_power:.2f}",
        "",
        "Top pairs:",
    ]
    for rank, item in enumerate(results[:8], start=1):
        metrics = item["metrics"]
        lines.append(
            f"{rank}. A={item['a_strategy']} | B={item['b_strategy']} | "
            f"score={metrics['composite_score']:.4f} | def={metrics['defense_rate']:.4f} | "
            f"off={metrics['offense_rate']:.4f} | key={metrics['key_survival']:.4f} | rt={metrics['runtime_seconds']:.4f}s"
        )
    (RESULT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 5 strategy evaluation")
    parser.add_argument(
        "--parallel",
        action="store_true",
        help="Enable multiprocessing acceleration for strategy pair simulation.",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=0,
        help="Worker processes for --parallel (<=0 means auto).",
    )
    parser.add_argument(
        "--enable-radar-chart",
        action="store_true",
        help="Generate multi-metric radar chart for top strategy pairs.",
    )
    parser.add_argument(
        "--radar-top-n",
        type=int,
        default=3,
        help="How many top strategy pairs to include in radar chart.",
    )
    parser.add_argument(
        "--phase4-enable-dynamic-priority",
        action="store_true",
        help="Enable dynamic defense/offense priority while running embedded Phase4 simulations.",
    )
    parser.add_argument(
        "--phase4-defense-boost",
        type=float,
        default=0.8,
        help="Defense boost factor for embedded Phase4 dynamic priority.",
    )
    parser.add_argument(
        "--phase4-critical-asset-ratio",
        type=float,
        default=0.6,
        help="Critical key-asset ratio threshold for embedded Phase4 dynamic priority.",
    )
    parser.add_argument(
        "--skip-visuals",
        action="store_true",
        help="Skip plotting and GIF generation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.jobs < 0:
        raise ValueError("--jobs must be >= 0")
    if args.radar_top_n <= 0:
        raise ValueError("--radar-top-n must be > 0")
    if args.phase4_defense_boost < 0.0:
        raise ValueError("--phase4-defense-boost must be non-negative")
    if not 0.0 <= args.phase4_critical_asset_ratio <= 1.0:
        raise ValueError("--phase4-critical-asset-ratio must be in [0, 1]")

    runtime_options = Phase4RuntimeOptions(
        enable_dynamic_priority=args.phase4_enable_dynamic_priority,
        defense_boost=args.phase4_defense_boost,
        critical_asset_ratio=args.phase4_critical_asset_ratio,
    )

    results, a_strategies, b_strategies, best_detail = run_strategy_evaluation(
        use_parallel=args.parallel,
        jobs=args.jobs,
        phase4_runtime_options=runtime_options,
    )
    export_summary(results, a_strategies, b_strategies, best_detail.get("scenario") or build_phase4_scenario())
    if not args.skip_visuals:
        plot_score_heatmap(results, a_strategies, b_strategies)
        plot_top_pairs(results)
        plot_tradeoff(results)
        if args.enable_radar_chart:
            plot_radar_metrics(results, top_n=args.radar_top_n)
        plot_kill_chain_graph(best_detail)
        save_best_pair_demo_gif(best_detail)
        save_best_pair_battle_layout_gif(best_detail)

    best = results[0]
    print("Phase 5 completed.")
    print(
        json.dumps(
            {
                "best_a_strategy": best["a_strategy"],
                "best_b_strategy": best["b_strategy"],
                "best_score": best["metrics"]["composite_score"],
                "parallel": args.parallel,
                "result_dir": str(RESULT_DIR),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

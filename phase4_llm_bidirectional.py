from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from evaluation_metrics import compute_comprehensive_metrics
from llm_commander import DeepSeekCommander, strategy_to_priority_weights
from phase4_bidirectional_ops import (
    CandidateAssignment,
    Phase4RuntimeOptions,
    Phase4Scenario,
    ResourceState,
    StepAssignment,
    StepRecord,
    advance_target,
    apply_blue_penetration,
    bgwo_joint_optimize,
    build_penetration_model_summary,
    build_candidates_for_targets,
    build_phase4_scenario,
    decrement_cooldown,
    penetration_distance_factor,
    resolve_step_priorities,
)


RESULT_DIR = Path(__file__).resolve().parent / "results" / "phase4_llm"


_CATEGORY_THREAT_MULTIPLIER = {
    "bomber": 1.35,
    "missile_truck": 1.25,
    "uav": 1.0,
    "tank": 0.75,
}


def _closing_speed(target: Any) -> float:
    vx = float(target.velocity[0]) if hasattr(target, "velocity") else 0.0
    return max(0.0, -vx)


def _blue_threat_urgency(scenario: Phase4Scenario, target: Any) -> float:
    penetration = float(scenario.penetration_probabilities.get(target.category, 0.05))
    category_multiplier = float(_CATEGORY_THREAT_MULTIPLIER.get(target.category, 1.0))
    closing = _closing_speed(target)
    distance_risk = penetration_distance_factor(scenario, target)
    return float(target.value) * penetration * category_multiplier * (0.35 + 1.65 * distance_risk) * (1.0 + closing / 12.0)


def _red_node_value(target: Any) -> float:
    return float(target.value) * float(target.damage_threshold)


@dataclass(frozen=True)
class LLMIntegrationOptions:
    mode: str = "soft"  # shadow | soft | hard
    blend_factor: float = 0.65
    confidence_threshold: float = 0.55
    priority_target_boost: float = 1.2
    defense_priority_target_boost: float = 1.4
    offense_priority_target_boost: float = 1.2
    enable_safety_gate: bool = True
    disable_network_llm: bool = False


def build_phase4_metrics(
    scenario: Phase4Scenario,
    step_records: list[StepRecord],
    assignments: list[StepAssignment],
) -> dict[str, float]:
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

    final_key_assets = step_records[-1].key_assets_remaining if step_records else scenario.key_assets_init
    active_blue_end = step_records[-1].active_blue_after if step_records else len(scenario.blue_targets)
    active_red_end = step_records[-1].active_red_after if step_records else len(scenario.red_targets)

    metrics: dict[str, float] = {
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
    return metrics


def _build_situation_snapshot(
    step: int,
    scenario: Phase4Scenario,
    state: ResourceState,
    active_blue: list[Any],
    active_red: list[Any],
    base_defense_priority: float,
    base_offense_priority: float,
) -> dict[str, Any]:
    remaining_steps = max(0, scenario.total_steps - step)
    key_asset_ratio = state.key_assets_remaining / max(1, scenario.key_assets_init)
    ammo_remaining_total = int(sum(state.strike_ammo.values()))
    max_ammo_total = max(1, len(scenario.strike_units) * scenario.strike_ammo_init)
    ammo_ratio = ammo_remaining_total / max_ammo_total
    blue_watchlist = sorted(active_blue, key=lambda item: _blue_threat_urgency(scenario, item), reverse=True)
    red_watchlist = sorted(active_red, key=_red_node_value, reverse=True)

    return {
        "step": step,
        "total_steps": scenario.total_steps,
        "remaining_steps": remaining_steps,
        "step_progress_ratio": round(step / max(1, scenario.total_steps), 6),
        "mission_semantics": {
            "active_blue": "incoming hostile threats for the defense mission; neutralizing them protects own key assets",
            "active_red": "enemy operational nodes for the counterstrike mission; neutralizing them improves offensive effect",
            "priority_targets": "may include names from either active_blue or active_red, but defense targets should dominate when asset risk is high",
        },
        "metric_objectives": {
            "maximize": [
                "combat_effect_score",
                "strike_efficiency",
                "target_neutralization_rate",
                "target_coverage_ratio",
                "resource_efficiency",
                "key_assets_remaining",
            ],
            "minimize": ["weapon_cost", "threat_damage"],
            "combat_effect_score_formula": "strike_efficiency - weapon_cost - threat_damage",
            "threat_damage_note": "In this benchmark threat_damage is a risk/exposure cost from the recon-command chain; avoid low-value engagements that expand exposure without improving coverage or asset safety.",
            "optimizer_note": "Defense candidates receive asymmetric value because uncovered incoming threats penalize the joint optimizer more heavily than uncovered counterstrike nodes.",
        },
        "base_defense_priority": round(base_defense_priority, 6),
        "base_offense_priority": round(base_offense_priority, 6),
        "key_assets_remaining": state.key_assets_remaining,
        "key_assets_initial": scenario.key_assets_init,
        "key_asset_ratio": round(key_asset_ratio, 6),
        "strike_ammo_remaining_total": ammo_remaining_total,
        "strike_ammo_remaining_ratio": round(ammo_ratio, 6),
        "strike_platforms_ready": int(sum(1 for v in state.strike_cooldown.values() if v == 0)),
        "active_blue_count": len(active_blue),
        "active_red_count": len(active_red),
        "penetration_probabilities": scenario.penetration_probabilities,
        "defensive_watchlist": [
            {
                "name": item.name,
                "category": item.category,
                "urgency_score": round(_blue_threat_urgency(scenario, item), 4),
                "penetration_probability": round(float(scenario.penetration_probabilities.get(item.category, 0.05)), 4),
                "closing_speed": round(_closing_speed(item), 4),
                "value": round(float(item.value), 4),
            }
            for item in blue_watchlist[: min(8, len(blue_watchlist))]
        ],
        "offensive_watchlist": [
            {
                "name": item.name,
                "category": item.category,
                "node_value_score": round(_red_node_value(item), 4),
                "value": round(float(item.value), 4),
            }
            for item in red_watchlist[: min(4, len(red_watchlist))]
        ],
        "active_blue": [
            {
                "name": item.name,
                "category": item.category,
                "value": round(float(item.value), 4),
                "damage_threshold": round(float(item.damage_threshold), 4),
                "position": [round(float(item.position[0]), 3), round(float(item.position[1]), 3)],
                "velocity": [round(float(item.velocity[0]), 3), round(float(item.velocity[1]), 3)],
                "penetration_probability": round(float(scenario.penetration_probabilities.get(item.category, 0.05)), 4),
                "urgency_score": round(_blue_threat_urgency(scenario, item), 4),
            }
            for item in active_blue
        ],
        "active_red": [
            {
                "name": item.name,
                "category": item.category,
                "value": round(float(item.value), 4),
                "damage_threshold": round(float(item.damage_threshold), 4),
                "position": [round(float(item.position[0]), 3), round(float(item.position[1]), 3)],
                "velocity": [round(float(item.velocity[0]), 3), round(float(item.velocity[1]), 3)],
                "node_value_score": round(_red_node_value(item), 4),
            }
            for item in active_red
        ],
        "allowed_targets": [item.name for item in active_blue] + [item.name for item in active_red],
    }


def _boost_priority_targets(
    candidates: list[CandidateAssignment],
    priority_targets: list[str],
    boost: float,
) -> list[CandidateAssignment]:
    if boost <= 1.0 or not priority_targets:
        return candidates

    priority_set = set(priority_targets)
    boosted: list[CandidateAssignment] = []
    for item in candidates:
        if item.target in priority_set:
            boosted.append(replace(item, score=float(item.score) * boost))
        else:
            boosted.append(item)
    return boosted


def _split_priority_targets(
    priority_targets: list[str],
    active_blue: list[Any],
    active_red: list[Any],
) -> tuple[list[str], list[str]]:
    blue_names = {item.name for item in active_blue}
    red_names = {item.name for item in active_red}
    defense_targets = [name for name in priority_targets if name in blue_names]
    offense_targets = [name for name in priority_targets if name in red_names]
    return defense_targets, offense_targets


def _defense_ratio_floor(snapshot: dict[str, Any]) -> tuple[float, str]:
    active_blue_count = int(snapshot.get("active_blue_count", 0))
    active_red_count = int(snapshot.get("active_red_count", 0))
    key_asset_ratio = float(snapshot.get("key_asset_ratio", 1.0))
    watchlist = snapshot.get("defensive_watchlist", [])
    top_categories = {
        str(item.get("category", ""))
        for item in watchlist[:3]
        if isinstance(item, dict)
    }

    if active_blue_count <= 0:
        return 0.0, "no_active_defense_threats"
    if key_asset_ratio <= 0.35:
        return 0.9, "critical_key_asset_ratio"
    if key_asset_ratio <= 0.5:
        return 0.84, "low_key_asset_ratio"
    if active_blue_count >= 4 * max(1, active_red_count):
        return 0.8, "high_blue_pressure"
    if {"bomber", "missile_truck"} & top_categories:
        return 0.74, "high_risk_defense_category"
    return 0.0, "not_triggered"


def _limit_boost(model_boost: float, max_boost: float) -> float:
    return max(1.0, min(float(model_boost), float(max_boost)))


def run_phase4_llm_simulation(
    scenario: Phase4Scenario,
    phase4_runtime_options: Phase4RuntimeOptions,
    llm_options: LLMIntegrationOptions,
) -> tuple[
    list[StepRecord],
    list[StepAssignment],
    list[tuple[int, int]],
    list[tuple[int, int]],
    dict[str, Any],
    list[dict[str, Any]],
]:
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

    strike_usage: dict[str, list[dict[str, Any]]] = defaultdict(list)
    strike_cooldown_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)
    strike_contention_windows: dict[str, list[tuple[int, int]]] = defaultdict(list)

    commander = DeepSeekCommander()
    prev_assignments: list[StepAssignment] | None = None
    llm_trace: list[dict[str, Any]] = []

    for step in range(scenario.total_steps):
        decrement_cooldown(state)

        active_blue = [item for item in blue_targets if item.active]
        active_red = [item for item in red_targets if item.active]
        if not active_blue and not active_red:
            break

        base_defense_priority, base_offense_priority = resolve_step_priorities(
            scenario,
            state,
            active_blue,
            active_red,
            phase4_runtime_options,
        )

        defense_priority = base_defense_priority
        offense_priority = base_offense_priority
        suggested_targets: list[str] = []
        suggested_defense_targets: list[str] = []
        suggested_offense_targets: list[str] = []
        defense_target_boost_used = 1.0
        offense_target_boost_used = 1.0
        safety_gate = {"triggered": False, "floor": 0.0, "reason": "not_evaluated"}

        snapshot = _build_situation_snapshot(
            step,
            scenario,
            state,
            active_blue,
            active_red,
            base_defense_priority,
            base_offense_priority,
        )
        call_result = None
        adopted = False
        fallback_reason = ""

        if llm_options.disable_network_llm:
            fallback_reason = "network_llm_disabled"
        elif llm_options.mode not in {"shadow", "soft", "hard"}:
            fallback_reason = "invalid_llm_mode"
        else:
            call_result = commander.request_phase4_strategy(snapshot)
            if call_result.error:
                fallback_reason = f"llm_error:{call_result.error}"
            elif call_result.strategy is None:
                fallback_reason = "llm_no_strategy"
            else:
                strategy = call_result.strategy
                confidence = 1.0 if strategy.confidence is None else float(strategy.confidence)
                if confidence < llm_options.confidence_threshold:
                    fallback_reason = f"low_confidence:{confidence:.3f}"
                else:
                    fallback_defense_targets, fallback_offense_targets = _split_priority_targets(
                        strategy.priority_targets,
                        active_blue,
                        active_red,
                    )
                    suggested_defense_targets = list(
                        dict.fromkeys(strategy.defense_priority_targets or fallback_defense_targets)
                    )
                    suggested_offense_targets = list(
                        dict.fromkeys(strategy.offense_priority_targets or fallback_offense_targets)
                    )
                    suggested_targets = list(dict.fromkeys(suggested_defense_targets + suggested_offense_targets))
                    if llm_options.mode == "shadow":
                        adopted = False
                        fallback_reason = "shadow_mode_no_adoption"
                    else:
                        strategy_for_weights = strategy
                        floor, gate_reason = _defense_ratio_floor(snapshot)
                        requested_floor = max(floor, float(getattr(strategy, "minimum_defense_ratio", 0.0)))
                        if llm_options.enable_safety_gate and requested_floor > strategy.defense_offense_ratio:
                            strategy_for_weights = replace(
                                strategy,
                                defense_offense_ratio=requested_floor,
                                minimum_defense_ratio=requested_floor,
                            )
                            safety_gate = {
                                "triggered": True,
                                "floor": round(requested_floor, 6),
                                "reason": gate_reason,
                            }
                        else:
                            safety_gate = {
                                "triggered": False,
                                "floor": round(requested_floor, 6),
                                "reason": gate_reason,
                            }
                        blend = 1.0 if llm_options.mode == "hard" else llm_options.blend_factor
                        defense_priority, offense_priority = strategy_to_priority_weights(
                            base_defense_priority,
                            base_offense_priority,
                            strategy_for_weights,
                            blend_factor=blend,
                        )
                        if strategy_for_weights.suppress_offense and active_blue:
                            offense_priority *= 0.55
                            suggested_offense_targets = []
                            suggested_targets = suggested_defense_targets
                        defense_target_boost_used = _limit_boost(
                            strategy_for_weights.defense_target_boost,
                            llm_options.defense_priority_target_boost,
                        )
                        offense_target_boost_used = _limit_boost(
                            strategy_for_weights.offense_target_boost,
                            llm_options.offense_priority_target_boost,
                        )
                        adopted = True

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

        defense_candidates = _boost_priority_targets(
            defense_candidates,
            suggested_defense_targets,
            defense_target_boost_used,
        )
        offense_candidates = _boost_priority_targets(
            offense_candidates,
            suggested_offense_targets,
            offense_target_boost_used,
        )
        if suggested_targets and not suggested_defense_targets and not suggested_offense_targets:
            defense_candidates = _boost_priority_targets(
                defense_candidates,
                suggested_targets,
                llm_options.priority_target_boost,
            )
            offense_candidates = _boost_priority_targets(
                offense_candidates,
                suggested_targets,
                llm_options.priority_target_boost,
            )
        all_candidates = defense_candidates + offense_candidates

        defense_demand = {strike for item in defense_candidates for strike in item.strikes}
        offense_demand = {strike for item in offense_candidates for strike in item.strikes}
        contention_strikes = defense_demand & offense_demand
        for strike_name in contention_strikes:
            strike_contention_windows[strike_name].append((step, 1))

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

        llm_trace.append(
            {
                "step": step,
                "adopted": adopted,
                "fallback_reason": fallback_reason,
                "base_priorities": {
                    "defense": round(base_defense_priority, 6),
                    "offense": round(base_offense_priority, 6),
                },
                "used_priorities": {
                    "defense": round(defense_priority, 6),
                    "offense": round(offense_priority, 6),
                },
                "priority_targets_used": suggested_targets,
                "priority_targets_by_mission": {
                    "defense": suggested_defense_targets,
                    "offense": suggested_offense_targets,
                },
                "target_boosts_used": {
                    "defense": round(defense_target_boost_used, 6),
                    "offense": round(offense_target_boost_used, 6),
                },
                "safety_gate": safety_gate,
                "llm": None if call_result is None else call_result.to_dict(),
            }
        )

    gantt_data = {
        "strike_usage": {name: list(events) for name, events in strike_usage.items()},
        "strike_cooldown_windows": {name: list(events) for name, events in strike_cooldown_windows.items()},
        "strike_contention_windows": {name: list(events) for name, events in strike_contention_windows.items()},
    }
    return step_records, assignment_logs, ammo_timeline, key_timeline, gantt_data, llm_trace


def export_phase4_llm_summary(
    scenario: Phase4Scenario,
    phase4_runtime_options: Phase4RuntimeOptions,
    llm_options: LLMIntegrationOptions,
    step_records: list[StepRecord],
    assignments: list[StepAssignment],
    ammo_timeline: list[tuple[int, int]],
    key_timeline: list[tuple[int, int]],
    llm_trace: list[dict[str, Any]],
) -> dict[str, float]:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    metrics = build_phase4_metrics(scenario, step_records, assignments)

    llm_calls = [item for item in llm_trace if item.get("llm") is not None]
    llm_adopted = [item for item in llm_trace if item.get("adopted")]
    llm_errors = [item for item in llm_calls if item.get("llm", {}).get("error")]
    latencies = [
        float(item.get("llm", {}).get("latency_ms", 0.0))
        for item in llm_calls
        if isinstance(item.get("llm", {}).get("latency_ms"), (int, float))
    ]
    confidences: list[float] = []
    for item in llm_calls:
        llm_payload = item.get("llm", {})
        strategy_payload = llm_payload.get("strategy")
        if not isinstance(strategy_payload, dict):
            continue
        confidence = strategy_payload.get("confidence")
        if isinstance(confidence, (int, float)):
            confidences.append(float(confidence))

    llm_stats = {
        "mode": llm_options.mode,
        "calls_total": len(llm_calls),
        "adopted_total": len(llm_adopted),
        "fallback_total": len(llm_trace) - len(llm_adopted),
        "error_total": len(llm_errors),
        "avg_latency_ms": round(float(np.mean(latencies)), 4) if latencies else 0.0,
        "avg_confidence": round(float(np.mean(confidences)), 4) if confidences else 0.0,
    }

    payload = {
        "phase": "phase4_llm_bidirectional",
        "algorithm": "Hybrid-BGWO + DeepSeek",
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
        "phase4_runtime_options": asdict(phase4_runtime_options),
        "llm_integration_options": asdict(llm_options),
        "llm_stats": llm_stats,
        "metrics": metrics,
        "step_records": [asdict(item) for item in step_records],
        "assignments": [asdict(item) for item in assignments],
        "ammo_timeline": [[step, value] for step, value in ammo_timeline],
        "key_timeline": [[step, value] for step, value in key_timeline],
    }

    (RESULT_DIR / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (RESULT_DIR / "llm_trace.json").write_text(json.dumps(llm_trace, indent=2), encoding="utf-8")

    lines = [
        "Phase 4 LLM Side-loading Summary",
        f"War scale: {scenario.war_scale}",
        f"Penetration model: outer_x={scenario.penetration_outer_x:.1f}, inner_x={scenario.penetration_inner_x:.1f}, power={scenario.penetration_distance_power:.2f}",
        f"LLM mode: {llm_options.mode}",
        f"Strike efficiency: {metrics['strike_efficiency']:.4f}",
        f"Weapon cost: {metrics['weapon_cost']:.4f}",
        f"Threat damage: {metrics['threat_damage']:.4f}",
        f"Combat effect score: {metrics['combat_effect_score']:.4f}",
        f"Target neutralization rate: {metrics['target_neutralization_rate']:.4f}",
        f"Key assets remaining: {int(metrics['key_assets_remaining'])}/{int(metrics['key_assets_initial'])}",
        f"LLM calls/adopted/errors: {llm_stats['calls_total']}/{llm_stats['adopted_total']}/{llm_stats['error_total']}",
        f"LLM avg latency: {llm_stats['avg_latency_ms']:.3f} ms",
    ]
    (RESULT_DIR / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
    return metrics


def run_phase4_baseline_trial(seed: int, runtime_options: Phase4RuntimeOptions, war_scale: int = 0) -> dict[str, Any]:
    from phase4_bidirectional_ops import run_phase4_simulation

    scenario = replace(build_phase4_scenario(war_scale=war_scale), rng_seed=int(seed))
    step_records, assignments, ammo_timeline, key_timeline, _ = run_phase4_simulation(
        scenario,
        runtime_options=runtime_options,
    )
    metrics = build_phase4_metrics(scenario, step_records, assignments)
    return {
        "seed": int(seed),
        "metrics": metrics,
        "steps": len(step_records),
        "assignments": len(assignments),
        "ammo_timeline": ammo_timeline,
        "key_timeline": key_timeline,
    }


def run_phase4_llm_trial(
    seed: int,
    runtime_options: Phase4RuntimeOptions,
    llm_options: LLMIntegrationOptions,
    war_scale: int = 0,
) -> dict[str, Any]:
    scenario = replace(build_phase4_scenario(war_scale=war_scale), rng_seed=int(seed))
    step_records, assignments, ammo_timeline, key_timeline, _, llm_trace = run_phase4_llm_simulation(
        scenario,
        phase4_runtime_options=runtime_options,
        llm_options=llm_options,
    )
    metrics = build_phase4_metrics(scenario, step_records, assignments)
    adopted_count = sum(1 for item in llm_trace if item.get("adopted"))
    return {
        "seed": int(seed),
        "metrics": metrics,
        "steps": len(step_records),
        "assignments": len(assignments),
        "llm_adopted_steps": adopted_count,
        "llm_trace": llm_trace,
        "ammo_timeline": ammo_timeline,
        "key_timeline": key_timeline,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 4 LLM side-loading simulation")
    parser.add_argument(
        "--war-scale",
        type=int,
        choices=[0, 1],
        default=0,
        help="Phase4 scenario scale: 0=small, 1=large. Default uses small-scale config.",
    )
    parser.add_argument("--enable-dynamic-priority", action="store_true", help="Enable baseline dynamic priority.")
    parser.add_argument("--defense-boost", type=float, default=0.8, help="Baseline dynamic defense boost.")
    parser.add_argument("--critical-asset-ratio", type=float, default=0.6, help="Critical key-asset ratio in [0,1].")

    parser.add_argument(
        "--llm-mode",
        type=str,
        choices=["shadow", "soft", "hard"],
        default="soft",
        help="shadow: no execution impact; soft: blended impact; hard: full LLM ratio.",
    )
    parser.add_argument("--llm-blend-factor", type=float, default=0.65, help="Blend factor for soft mode in [0,1].")
    parser.add_argument(
        "--llm-confidence-threshold",
        type=float,
        default=0.55,
        help="Below this confidence, suggestion is logged but not adopted.",
    )
    parser.add_argument(
        "--llm-priority-target-boost",
        type=float,
        default=1.2,
        help="Score multiplier applied to LLM-priority targets.",
    )
    parser.add_argument(
        "--llm-defense-target-boost",
        type=float,
        default=1.4,
        help="Maximum score multiplier for LLM-selected defense targets.",
    )
    parser.add_argument(
        "--llm-offense-target-boost",
        type=float,
        default=1.2,
        help="Maximum score multiplier for LLM-selected counterstrike targets.",
    )
    parser.add_argument(
        "--disable-llm-safety-gate",
        action="store_true",
        help="Disable local defense-ratio safety floor for LLM decisions.",
    )
    parser.add_argument(
        "--disable-llm-network",
        action="store_true",
        help="Disable network call to DeepSeek API for dry-run testing.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.defense_boost < 0.0:
        raise ValueError("--defense-boost must be non-negative")
    if not 0.0 <= args.critical_asset_ratio <= 1.0:
        raise ValueError("--critical-asset-ratio must be in [0, 1]")
    if not 0.0 <= args.llm_blend_factor <= 1.0:
        raise ValueError("--llm-blend-factor must be in [0, 1]")
    if not 0.0 <= args.llm_confidence_threshold <= 1.0:
        raise ValueError("--llm-confidence-threshold must be in [0, 1]")
    if args.llm_priority_target_boost < 1.0:
        raise ValueError("--llm-priority-target-boost must be >= 1.0")
    if args.llm_defense_target_boost < 1.0:
        raise ValueError("--llm-defense-target-boost must be >= 1.0")
    if args.llm_offense_target_boost < 1.0:
        raise ValueError("--llm-offense-target-boost must be >= 1.0")

    phase4_runtime_options = Phase4RuntimeOptions(
        enable_dynamic_priority=bool(args.enable_dynamic_priority),
        defense_boost=float(args.defense_boost),
        critical_asset_ratio=float(args.critical_asset_ratio),
    )
    llm_options = LLMIntegrationOptions(
        mode=str(args.llm_mode),
        blend_factor=float(args.llm_blend_factor),
        confidence_threshold=float(args.llm_confidence_threshold),
        priority_target_boost=float(args.llm_priority_target_boost),
        defense_priority_target_boost=float(args.llm_defense_target_boost),
        offense_priority_target_boost=float(args.llm_offense_target_boost),
        enable_safety_gate=not bool(args.disable_llm_safety_gate),
        disable_network_llm=bool(args.disable_llm_network),
    )

    scenario = build_phase4_scenario(war_scale=args.war_scale)
    step_records, assignments, ammo_timeline, key_timeline, _, llm_trace = run_phase4_llm_simulation(
        scenario,
        phase4_runtime_options,
        llm_options,
    )
    metrics = export_phase4_llm_summary(
        scenario,
        phase4_runtime_options,
        llm_options,
        step_records,
        assignments,
        ammo_timeline,
        key_timeline,
        llm_trace,
    )

    print("Phase 4 LLM side-loading completed.")
    print(
        json.dumps(
            {
                "war_scale": int(args.war_scale),
                "llm_mode": llm_options.mode,
                "steps_total": len(step_records),
                "neutralized_blue": int(metrics.get("neutralized_blue", 0)),
                "neutralized_red": int(metrics.get("neutralized_red", 0)),
                "key_assets_remaining": int(metrics.get("key_assets_remaining", scenario.key_assets_init)),
                "result_dir": str(RESULT_DIR),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

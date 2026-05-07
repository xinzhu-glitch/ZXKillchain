from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np

from phase4_bidirectional_ops import Phase4RuntimeOptions
from phase4_llm_bidirectional import (
    LLMIntegrationOptions,
    run_phase4_baseline_trial,
    run_phase4_llm_trial,
)


MetricRunner = Callable[[int], dict[str, Any]]


@dataclass(frozen=True)
class BenchmarkConfig:
    scenario_name: str = "phase4_bidirectional"
    trials: int = 8
    seed_base: int = 2026
    output_dir: str = "results/llm_benchmark"


class LLMBenchmarkEvaluator:
    """A/B benchmark tool with paired-seed comparison and stability metrics."""

    # +1 means higher is better, -1 means lower is better.
    DIRECTION_MAP: dict[str, int] = {
        "combat_effect_score": 1,
        "target_neutralization_rate": 1,
        "target_coverage_ratio": 1,
        "avg_kill_probability": 1,
        "resource_efficiency": 1,
        "key_assets_remaining": 1,
        "weapon_cost": -1,
        "threat_damage": -1,
    }

    RADAR_KEYS: list[str] = [
        "target_neutralization_rate",
        "target_coverage_ratio",
        "avg_kill_probability",
        "resource_efficiency",
        "key_assets_remaining",
    ]

    BAR_KEYS: list[str] = [
        "combat_effect_score",
        "target_neutralization_rate",
        "weapon_cost",
        "threat_damage",
    ]

    def __init__(self, config: BenchmarkConfig) -> None:
        self.config = config
        self.output_dir = Path(config.output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _numeric_metrics(payload: dict[str, Any]) -> dict[str, float]:
        if "metrics" in payload and isinstance(payload["metrics"], dict):
            source = payload["metrics"]
        else:
            source = payload
        return {
            key: float(val)
            for key, val in source.items()
            if isinstance(val, (int, float))
        }

    @staticmethod
    def _mean_std(history: list[dict[str, float]]) -> tuple[dict[str, float], dict[str, float]]:
        if not history:
            return {}, {}
        keys = sorted(set().union(*[set(item.keys()) for item in history]))
        mean: dict[str, float] = {}
        std: dict[str, float] = {}
        for key in keys:
            values = np.array([item[key] for item in history if key in item], dtype=float)
            if values.size == 0:
                continue
            mean[key] = float(np.mean(values))
            std[key] = float(np.std(values))
        return mean, std

    def _paired_deltas(
        self,
        baseline_history: list[dict[str, float]],
        llm_history: list[dict[str, float]],
    ) -> dict[str, dict[str, float]]:
        keys = sorted(set().union(*[set(item.keys()) for item in baseline_history + llm_history]))
        deltas: dict[str, dict[str, float]] = {}
        for key in keys:
            paired = [
                llm_history[idx][key] - baseline_history[idx][key]
                for idx in range(min(len(baseline_history), len(llm_history)))
                if key in baseline_history[idx] and key in llm_history[idx]
            ]
            if not paired:
                continue
            arr = np.array(paired, dtype=float)
            direction = self.DIRECTION_MAP.get(key, 1)
            wins = np.sum((arr * direction) > 0)
            ties = np.sum(np.isclose(arr, 0.0))
            deltas[key] = {
                "delta_mean": float(np.mean(arr)),
                "delta_std": float(np.std(arr)),
                "delta_median": float(np.median(arr)),
                "win_rate": float(wins / max(1, len(arr))),
                "tie_rate": float(ties / max(1, len(arr))),
            }
        return deltas

    def _composite_win_rate(
        self,
        baseline_history: list[dict[str, float]],
        llm_history: list[dict[str, float]],
    ) -> float:
        if not baseline_history or not llm_history:
            return 0.0

        compare_keys = [
            "combat_effect_score",
            "target_neutralization_rate",
            "target_coverage_ratio",
            "resource_efficiency",
            "weapon_cost",
            "threat_damage",
        ]

        win_count = 0
        valid_count = 0
        for idx in range(min(len(baseline_history), len(llm_history))):
            score = 0.0
            used = 0
            for key in compare_keys:
                if key not in baseline_history[idx] or key not in llm_history[idx]:
                    continue
                delta = llm_history[idx][key] - baseline_history[idx][key]
                score += float(self.DIRECTION_MAP.get(key, 1)) * delta
                used += 1
            if used == 0:
                continue
            valid_count += 1
            if score > 0:
                win_count += 1
        return float(win_count / max(1, valid_count))

    def run_comparison(self, baseline_runner: MetricRunner, llm_runner: MetricRunner) -> dict[str, Any]:
        print(
            f"[LLM Benchmark] Scenario={self.config.scenario_name}, trials={self.config.trials}, seed_base={self.config.seed_base}"
        )

        trial_records: list[dict[str, Any]] = []
        baseline_history: list[dict[str, float]] = []
        llm_history: list[dict[str, float]] = []

        for trial_idx in range(self.config.trials):
            seed = int(self.config.seed_base + trial_idx)
            print(f"  -> trial {trial_idx + 1}/{self.config.trials}, seed={seed}")

            baseline_payload = baseline_runner(seed)
            llm_payload = llm_runner(seed)
            baseline_metrics = self._numeric_metrics(baseline_payload)
            llm_metrics = self._numeric_metrics(llm_payload)

            baseline_history.append(baseline_metrics)
            llm_history.append(llm_metrics)

            trial_records.append(
                {
                    "trial_index": trial_idx,
                    "seed": seed,
                    "baseline": baseline_payload,
                    "llm": llm_payload,
                }
            )

        baseline_mean, baseline_std = self._mean_std(baseline_history)
        llm_mean, llm_std = self._mean_std(llm_history)
        deltas = self._paired_deltas(baseline_history, llm_history)
        composite_win_rate = self._composite_win_rate(baseline_history, llm_history)

        report = {
            "scenario": self.config.scenario_name,
            "trials": self.config.trials,
            "seed_base": self.config.seed_base,
            "baseline": {"mean": baseline_mean, "std": baseline_std},
            "llm": {"mean": llm_mean, "std": llm_std},
            "paired_delta": deltas,
            "composite_win_rate": composite_win_rate,
            "trial_records": trial_records,
        }

        self._export_report(report)
        self._plot_bar(report)
        self._plot_radar(report)
        self._export_text_summary(report)
        print(f"[LLM Benchmark] done, output={self.output_dir}")
        return report

    def _export_report(self, report: dict[str, Any]) -> None:
        out = self.output_dir / f"{self.config.scenario_name}_report.json"
        out.write_text(json.dumps(report, indent=2), encoding="utf-8")

    def _export_text_summary(self, report: dict[str, Any]) -> None:
        baseline_mean = report["baseline"]["mean"]
        llm_mean = report["llm"]["mean"]
        deltas = report["paired_delta"]

        lines = [
            "LLM A/B Benchmark Summary",
            f"Scenario: {report['scenario']}",
            f"Trials: {report['trials']}",
            f"Composite win-rate: {report['composite_win_rate']:.4f}",
            "",
            "Key metric means:",
        ]
        for key in [
            "combat_effect_score",
            "target_neutralization_rate",
            "target_coverage_ratio",
            "resource_efficiency",
            "weapon_cost",
            "threat_damage",
            "key_assets_remaining",
        ]:
            if key not in baseline_mean or key not in llm_mean:
                continue
            delta_mean = deltas.get(key, {}).get("delta_mean", 0.0)
            win_rate = deltas.get(key, {}).get("win_rate", 0.0)
            lines.append(
                f"- {key}: baseline={baseline_mean[key]:.4f}, llm={llm_mean[key]:.4f}, "
                f"delta={delta_mean:+.4f}, win_rate={win_rate:.4f}"
            )

        (self.output_dir / f"{self.config.scenario_name}_summary.txt").write_text("\n".join(lines), encoding="utf-8")

    def _plot_bar(self, report: dict[str, Any]) -> None:
        baseline_mean = report["baseline"]["mean"]
        llm_mean = report["llm"]["mean"]
        baseline_std = report["baseline"]["std"]
        llm_std = report["llm"]["std"]

        keys = [key for key in self.BAR_KEYS if key in baseline_mean and key in llm_mean]
        if not keys:
            return

        x = np.arange(len(keys))
        width = 0.35
        base_vals = [baseline_mean[key] for key in keys]
        llm_vals = [llm_mean[key] for key in keys]
        base_err = [baseline_std.get(key, 0.0) for key in keys]
        llm_err = [llm_std.get(key, 0.0) for key in keys]

        fig, ax = plt.subplots(figsize=(10.5, 6.2))
        ax.bar(x - width / 2, base_vals, width, yerr=base_err, capsize=4, label="Baseline", color="#4c78a8")
        ax.bar(x + width / 2, llm_vals, width, yerr=llm_err, capsize=4, label="LLM", color="#f58518")
        ax.set_xticks(x)
        ax.set_xticklabels(keys, rotation=12)
        ax.set_title(f"A/B mean comparison: {self.config.scenario_name}")
        ax.grid(axis="y", alpha=0.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(self.output_dir / f"{self.config.scenario_name}_bar_chart.png", dpi=220)
        plt.close(fig)

    def _plot_radar(self, report: dict[str, Any]) -> None:
        baseline_mean = report["baseline"]["mean"]
        llm_mean = report["llm"]["mean"]

        keys = [key for key in self.RADAR_KEYS if key in baseline_mean and key in llm_mean]
        if len(keys) < 3:
            return

        # Normalize each axis to [0, 1] using min/max between A and B means.
        baseline_vals: list[float] = []
        llm_vals: list[float] = []
        for key in keys:
            b = float(baseline_mean[key])
            l = float(llm_mean[key])
            low = min(b, l)
            high = max(b, l)
            direction = self.DIRECTION_MAP.get(key, 1)
            if np.isclose(high, low):
                baseline_norm = 0.5
                llm_norm = 0.5
            else:
                if direction > 0:
                    baseline_norm = (b - low) / (high - low)
                    llm_norm = (l - low) / (high - low)
                else:
                    baseline_norm = (high - b) / (high - low)
                    llm_norm = (high - l) / (high - low)
            baseline_vals.append(float(baseline_norm))
            llm_vals.append(float(llm_norm))

        baseline_vals += baseline_vals[:1]
        llm_vals += llm_vals[:1]
        angles = np.linspace(0, 2 * np.pi, len(keys), endpoint=False).tolist()
        angles += angles[:1]

        fig, ax = plt.subplots(figsize=(8, 8), subplot_kw={"polar": True})
        ax.plot(angles, baseline_vals, linewidth=2.0, color="#4c78a8", label="Baseline")
        ax.fill(angles, baseline_vals, color="#4c78a8", alpha=0.22)
        ax.plot(angles, llm_vals, linewidth=2.0, color="#f58518", label="LLM")
        ax.fill(angles, llm_vals, color="#f58518", alpha=0.22)

        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(keys)
        ax.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
        ax.set_yticklabels(["0.2", "0.4", "0.6", "0.8", "1.0"])
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f"A/B radar (normalized): {self.config.scenario_name}")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(self.output_dir / f"{self.config.scenario_name}_radar_chart.png", dpi=220)
        plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline vs LLM A/B benchmark")
    parser.add_argument("--trials", type=int, default=8, help="How many paired trials to run.")
    parser.add_argument("--seed-base", type=int, default=2026, help="Base seed value for paired sampling.")
    parser.add_argument("--output-dir", type=str, default="results/llm_benchmark", help="Benchmark output directory.")
    parser.add_argument("--war-scale", type=int, choices=[0, 1], default=0, help="Phase4 scenario scale: 0=small, 1=large.")

    parser.add_argument("--enable-dynamic-priority", action="store_true", help="Enable baseline dynamic priority.")
    parser.add_argument("--defense-boost", type=float, default=0.8, help="Dynamic defense boost.")
    parser.add_argument("--critical-asset-ratio", type=float, default=0.6, help="Critical asset ratio threshold.")

    parser.add_argument("--llm-mode", choices=["shadow", "soft", "hard"], default="soft")
    parser.add_argument("--llm-blend-factor", type=float, default=0.65)
    parser.add_argument("--llm-confidence-threshold", type=float, default=0.55)
    parser.add_argument("--llm-priority-target-boost", type=float, default=1.2)
    parser.add_argument("--llm-defense-target-boost", type=float, default=1.4)
    parser.add_argument("--llm-offense-target-boost", type=float, default=1.2)
    parser.add_argument("--disable-llm-safety-gate", action="store_true")
    parser.add_argument("--disable-llm-network", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.trials <= 0:
        raise ValueError("--trials must be > 0")
    if args.seed_base < 0:
        raise ValueError("--seed-base must be >= 0")
    if args.defense_boost < 0.0:
        raise ValueError("--defense-boost must be non-negative")
    if not 0.0 <= args.critical_asset_ratio <= 1.0:
        raise ValueError("--critical-asset-ratio must be in [0,1]")
    if not 0.0 <= args.llm_blend_factor <= 1.0:
        raise ValueError("--llm-blend-factor must be in [0,1]")
    if not 0.0 <= args.llm_confidence_threshold <= 1.0:
        raise ValueError("--llm-confidence-threshold must be in [0,1]")
    if args.llm_priority_target_boost < 1.0:
        raise ValueError("--llm-priority-target-boost must be >= 1.0")
    if args.llm_defense_target_boost < 1.0:
        raise ValueError("--llm-defense-target-boost must be >= 1.0")
    if args.llm_offense_target_boost < 1.0:
        raise ValueError("--llm-offense-target-boost must be >= 1.0")

    phase4_runtime = Phase4RuntimeOptions(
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

    evaluator = LLMBenchmarkEvaluator(
        BenchmarkConfig(
            scenario_name=f"phase4_baseline_vs_llm_{args.llm_mode}",
            trials=int(args.trials),
            seed_base=int(args.seed_base),
            output_dir=str(Path(args.output_dir) / args.llm_mode),
        )
    )

    def baseline_runner(seed: int) -> dict[str, Any]:
        return run_phase4_baseline_trial(seed=seed, runtime_options=phase4_runtime, war_scale=int(args.war_scale))

    def llm_runner(seed: int) -> dict[str, Any]:
        payload = run_phase4_llm_trial(
            seed=seed,
            runtime_options=phase4_runtime,
            llm_options=llm_options,
            war_scale=int(args.war_scale),
        )
        # Keep report compact while preserving aggregate LLM adoption.
        payload.pop("llm_trace", None)
        return payload

    report = evaluator.run_comparison(baseline_runner=baseline_runner, llm_runner=llm_runner)
    print(json.dumps({"composite_win_rate": report["composite_win_rate"], "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()

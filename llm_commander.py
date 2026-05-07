from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, asdict, field
from typing import Any


class LLMParseError(RuntimeError):
    """Raised when LLM output cannot be parsed into the required schema."""


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _parse_target_list(raw_targets: Any) -> list[str]:
    parsed_targets: list[str] = []
    if isinstance(raw_targets, list):
        for item in raw_targets:
            if isinstance(item, str) and item.strip():
                parsed_targets.append(item.strip())
            elif isinstance(item, int):
                parsed_targets.append(str(item))
    return parsed_targets


def _payload_float(payload: dict[str, Any], key: str, default: float) -> float:
    value = payload.get(key, default)
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _payload_bool(payload: dict[str, Any], key: str, default: bool = False) -> bool:
    value = payload.get(key, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y"}
    return bool(value)


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_\-]*", "", cleaned).strip()
        if cleaned.endswith("```"):
            cleaned = cleaned[:-3].strip()

    try:
        payload = json.loads(cleaned)
        if isinstance(payload, dict):
            return payload
        if isinstance(payload, list) and payload and isinstance(payload[0], dict):
            return payload[0]
    except json.JSONDecodeError:
        pass

    for candidate in _json_object_candidates(cleaned):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise LLMParseError("No JSON object found in LLM response")
    raise LLMParseError("No valid JSON object found in LLM response")


def _json_object_candidates(text: str) -> list[str]:
    candidates: list[str] = []
    start_index: int | None = None
    depth = 0
    in_string = False
    escaped = False
    for index, char in enumerate(text):
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start_index = index
            depth += 1
        elif char == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start_index is not None:
                candidates.append(text[start_index : index + 1])
                start_index = None
    return candidates


def _message_content_to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if content is None:
        return ""
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict):
                text = item.get("text") or item.get("content")
                if isinstance(text, str):
                    parts.append(text)
                elif isinstance(text, dict):
                    parts.append(json.dumps(text, ensure_ascii=False))
        return "\n".join(part for part in parts if part)
    if isinstance(content, dict):
        return json.dumps(content, ensure_ascii=False)
    return str(content)


@dataclass(frozen=True)
class StrategyDirective:
    situation_assessment: str
    intent: str
    primary_threat: str
    priority_targets: list[str]
    resource_conservation: float
    defense_offense_ratio: float
    reasoning: str
    confidence: float | None = None
    defense_priority_targets: list[str] = field(default_factory=list)
    offense_priority_targets: list[str] = field(default_factory=list)
    defense_target_boost: float = 1.0
    offense_target_boost: float = 1.0
    minimum_defense_ratio: float = 0.0
    suppress_offense: bool = False

    @staticmethod
    def from_payload(payload: dict[str, Any]) -> "StrategyDirective":
        parsed_targets = _parse_target_list(payload.get("priority_targets", []))
        defense_targets = _parse_target_list(payload.get("defense_priority_targets", []))
        offense_targets = _parse_target_list(payload.get("offense_priority_targets", []))
        if not defense_targets and not offense_targets and parsed_targets:
            defense_targets = [target for target in parsed_targets if target.upper().startswith("B")]
            offense_targets = [target for target in parsed_targets if target not in defense_targets]

        combined_targets = list(dict.fromkeys(defense_targets + offense_targets + parsed_targets))
        conservation = _payload_float(payload, "resource_conservation", 0.5)
        ratio = _payload_float(payload, "defense_offense_ratio", 0.5)
        minimum_defense_ratio = _clamp(_payload_float(payload, "minimum_defense_ratio", 0.0), 0.0, 1.0)
        ratio = max(ratio, minimum_defense_ratio)

        confidence_raw = payload.get("confidence")
        confidence = None
        if isinstance(confidence_raw, (int, float)):
            confidence = float(confidence_raw)

        return StrategyDirective(
            situation_assessment=str(payload.get("situation_assessment", "")),
            intent=str(payload.get("intent", "")),
            primary_threat=str(payload.get("primary_threat", "")),
            priority_targets=combined_targets,
            resource_conservation=_clamp(conservation, 0.0, 1.0),
            defense_offense_ratio=_clamp(ratio, 0.0, 1.0),
            reasoning=str(payload.get("reasoning", "")),
            confidence=None if confidence is None else _clamp(confidence, 0.0, 1.0),
            defense_priority_targets=defense_targets,
            offense_priority_targets=offense_targets,
            defense_target_boost=_clamp(_payload_float(payload, "defense_target_boost", 1.0), 1.0, 1.6),
            offense_target_boost=_clamp(_payload_float(payload, "offense_target_boost", 1.0), 1.0, 1.4),
            minimum_defense_ratio=minimum_defense_ratio,
            suppress_offense=_payload_bool(payload, "suppress_offense", False),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class LLMCallResult:
    prompt: str
    raw_response: str
    latency_ms: float
    strategy: StrategyDirective | None
    error: str | None
    usage: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        if self.strategy is not None:
            payload["strategy"] = self.strategy.to_dict()
        return payload


@dataclass(frozen=True)
class CommanderConfig:
    model: str = "deepseek-v4-flash"
    endpoint: str = "https://api.deepseek.com/chat/completions"
    temperature: float = 0.0
    timeout_seconds: float = 20.0
    max_tokens: int = 450


class DeepSeekCommander:
    """OpenAI-compatible DeepSeek caller with strict JSON parsing."""

    def __init__(self, config: CommanderConfig | None = None, api_key: str | None = None) -> None:
        self.config = config or CommanderConfig(
            model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
            endpoint=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/chat/completions"),
            temperature=float(os.getenv("DEEPSEEK_TEMPERATURE", "0")),
            timeout_seconds=float(os.getenv("DEEPSEEK_TIMEOUT_SECONDS", "25")),
            max_tokens=int(os.getenv("DEEPSEEK_MAX_TOKENS", "700")),
        )
        self.api_key = api_key or os.getenv("DEEPSEEK_API_KEY")

    @property
    def enabled(self) -> bool:
        return bool(self.api_key)

    def _request_chat_completion(self, prompt: str) -> tuple[str, dict[str, Any] | None]:
        if not self.enabled:
            raise RuntimeError("DEEPSEEK_API_KEY is not set")

        body = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a kill-chain controller for a rolling sensor-command-shooter simulator. "
                        "Return one compact JSON object only. No markdown. No hidden chain-of-thought."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            "response_format": {"type": "json_object"},
        }

        req = urllib.request.Request(
            self.config.endpoint,
            data=json.dumps(body).encode("utf-8"),
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=self.config.timeout_seconds) as resp:
                response_obj = json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"DeepSeek HTTP {exc.code}: {detail}") from exc
        except urllib.error.URLError as exc:
            raise RuntimeError(f"DeepSeek connection error: {exc}") from exc

        try:
            choice = response_obj["choices"][0]
            message = choice["message"]
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"Unexpected DeepSeek response shape: {response_obj}") from exc
        content = _message_content_to_text(message.get("content"))
        if not content.strip():
            content = _message_content_to_text(message.get("reasoning_content"))
        if not content.strip():
            raise RuntimeError(
                "DeepSeek returned empty message content "
                f"(finish_reason={choice.get('finish_reason')}, usage={response_obj.get('usage')})"
            )

        usage = response_obj.get("usage")
        return content, usage if isinstance(usage, dict) else None

    def build_phase4_prompt(self, situation: dict[str, Any]) -> str:
        allowed_targets = situation.get("allowed_targets", [])
        compact_situation = {
            key: situation.get(key)
            for key in [
                "step",
                "total_steps",
                "remaining_steps",
                "base_defense_priority",
                "base_offense_priority",
                "key_assets_remaining",
                "key_assets_initial",
                "key_asset_ratio",
                "strike_ammo_remaining_ratio",
                "strike_platforms_ready",
                "active_blue_count",
                "active_red_count",
                "penetration_probabilities",
                "defensive_watchlist",
                "offensive_watchlist",
            ]
            if key in situation
        }
        return (
            "You control Phase4 policy knobs only. active_blue are incoming defense threats; active_red are counterstrike nodes.\n"
            "Goal: improve combat_effect_score = strike_efficiency - weapon_cost - threat_damage while preserving key assets and coverage.\n"
            "Rules: use defensive_watchlist first when asset risk is high; use offensive_watchlist only when defense is stable. Do not boost every target.\n"
            "Ratio rubric: emergency defense 0.88-0.98; high defense 0.75-0.87; balanced 0.55-0.74; exploitation 0.25-0.54; pure offense 0.05-0.24.\n"
            "Boost rubric: defense_target_boost 1.20-1.55 for urgent blue threats; offense_target_boost 1.05-1.25 for selected red nodes; use 1.0 for no boost.\n"
            "Set suppress_offense=true if key_asset_ratio<=0.5 or active_blue_count >= 4*max(1, active_red_count).\n"
            "Return exactly this JSON schema with numeric fields in range and target names from allowed_targets only:\n"
            "{\n"
            "  \"situation_assessment\": \"brief risk state\",\n"
            "  \"intent\": \"brief step intent\",\n"
            "  \"primary_threat\": \"one allowed target or risk phrase\",\n"
            "  \"defense_priority_targets\": [\"blue_target_name\"],\n"
            "  \"offense_priority_targets\": [\"red_target_name\"],\n"
            "  \"resource_conservation\": 0.0,\n"
            "  \"defense_offense_ratio\": 0.0,\n"
            "  \"minimum_defense_ratio\": 0.0,\n"
            "  \"defense_target_boost\": 1.0,\n"
            "  \"offense_target_boost\": 1.0,\n"
            "  \"suppress_offense\": false,\n"
            "  \"confidence\": 0.0,\n"
            "  \"reasoning\": \"brief metric rationale\"\n"
            "}\n\n"
            "Compact situation JSON:\n"
            f"{json.dumps(compact_situation, ensure_ascii=False)}\n"
            "Allowed targets JSON:\n"
            f"{json.dumps(allowed_targets, ensure_ascii=False)}"
        )

    def request_phase4_strategy(self, situation: dict[str, Any]) -> LLMCallResult:
        prompt = self.build_phase4_prompt(situation)
        started = time.perf_counter()
        raw = ""
        usage: dict[str, Any] | None = None

        try:
            raw, usage = self._request_chat_completion(prompt)
            payload = _extract_json_object(raw)
            directive = StrategyDirective.from_payload(payload)
            error = None
        except Exception as exc:  # noqa: BLE001
            directive = None
            error = str(exc)

        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return LLMCallResult(
            prompt=prompt,
            raw_response=raw,
            latency_ms=round(elapsed_ms, 3),
            strategy=directive,
            error=error,
            usage=usage,
        )


def strategy_to_priority_weights(
    base_defense_priority: float,
    base_offense_priority: float,
    directive: StrategyDirective,
    blend_factor: float = 0.65,
) -> tuple[float, float]:
    """
    Convert LLM high-level strategy into optimizer mission priorities.

    Blend keeps baseline behavior as a safety anchor while still allowing
    the model to influence decision direction.
    """

    blend = _clamp(blend_factor, 0.0, 1.0)
    llm_defense_ratio = _clamp(directive.defense_offense_ratio, 0.0, 1.0)
    llm_offense_ratio = 1.0 - llm_defense_ratio

    base_total = max(1e-6, base_defense_priority + base_offense_priority)
    llm_defense = base_total * llm_defense_ratio
    llm_offense = base_total * llm_offense_ratio

    defense = (1.0 - blend) * base_defense_priority + blend * llm_defense
    offense = (1.0 - blend) * base_offense_priority + blend * llm_offense

    # resource_conservation controls overall aggression in both missions.
    scale = 0.7 + 0.6 * _clamp(directive.resource_conservation, 0.0, 1.0)
    defense *= scale
    offense *= scale

    return max(1e-6, defense), max(1e-6, offense)

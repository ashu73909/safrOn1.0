"""Four resource tiers with immediate downscaling and measured recovery cadence."""

import time
from collections import deque
from dataclasses import asdict, dataclass
from threading import RLock

from app.core.config import settings
from app.core.device_state import DeviceState, ThermalState

NO_REASONING_INSTRUCTION = (
    "Answer directly and concisely. Do not show step-by-step reasoning "
    "or use <think> tags. Go straight to the final answer."
)
STRICT_NO_REASONING_RETRY_INSTRUCTION = (
    "IMPORTANT: your previous attempt ran out of space while reasoning. "
    "Output ONLY the final answer, starting with the very first word."
)


@dataclass(frozen=True)
class Tier:
    name: str
    context: int
    top_k: int
    max_tokens: int


TIERS = (
    Tier("Green", settings.GREEN_CONTEXT, settings.GREEN_TOP_K, settings.GREEN_OUTPUT),
    Tier("Balanced", settings.BALANCED_CONTEXT, settings.BALANCED_TOP_K, settings.BALANCED_OUTPUT),
    Tier("Constrained", settings.CONSTRAINED_CONTEXT, settings.CONSTRAINED_TOP_K, settings.CONSTRAINED_OUTPUT),
    Tier("Critical", settings.CRITICAL_CONTEXT, settings.CRITICAL_TOP_K, settings.CRITICAL_OUTPUT),
)


@dataclass
class RoutingDecision:
    tier: str
    path: str
    context: int
    top_k: int
    max_tokens: int
    suppress_reasoning: bool
    reasons: list[str]
    recovery_samples: int = 0
    transition: dict | None = None


def sensor_tier(state, recovery=False, signals=("memory", "battery", "thermal")):
    ram_margin = settings.RAM_RECOVERY_MARGIN_MB if recovery else 0
    battery_margin = settings.BATTERY_RECOVERY_MARGIN if recovery else 0
    observations = [(0, "Normal operating conditions")]
    if "memory" in signals:
        thresholds = (settings.RAM_GREEN_THRESHOLD_MB, settings.RAM_LOW_THRESHOLD_MB,
                      settings.RAM_CRITICAL_THRESHOLD_MB)
        for tier, threshold in enumerate(thresholds, start=1):
            if state.ram_available_mb < threshold + ram_margin:
                observations.append((tier, f"Available RAM {state.ram_available_mb:.0f} MiB"))
    if "battery" in signals and state.battery_percent is not None:
        battery = state.battery_percent
        if battery < settings.BATTERY_LOW_THRESHOLD_PERCENT + battery_margin:
            observations.append((2, f"Low battery {battery:.0f}%"))
        if battery < 8 + battery_margin:
            observations.append((3, f"Critical battery {battery:.0f}%"))
    if "thermal" in signals:
        thermal = {ThermalState.WARM: 1, ThermalState.HOT: 2, ThermalState.CRITICAL: 3}
        if state.thermal_state in thermal:
            observations.append((thermal[state.thermal_state], f"Device thermal state is {state.thermal_state.value}"))
    target = max(tier for tier, _ in observations)
    return target, list(dict.fromkeys(reason for tier, reason in observations if tier == target))


def decision_for(index, requested_top_k=None, requested_max_tokens=None, reasons=None,
                 recovery_samples=0, transition=None):
    tier = TIERS[index]
    return RoutingDecision(
        tier.name, "fast" if index >= 2 else "standard", tier.context,
        min(tier.top_k, requested_top_k or tier.top_k),
        min(tier.max_tokens, requested_max_tokens or settings.DEFAULT_MAX_TOKENS),
        index >= 2 and settings.FAST_PATH_SUPPRESS_REASONING,
        reasons or ["Fixed Green configuration"], recovery_samples, transition,
    )


class ResourceRouter:
    def __init__(self, clock=time.monotonic, hysteresis=True, signals=("memory", "battery", "thermal")):
        self.clock = clock
        self.hysteresis = hysteresis
        self.signals = signals
        self._lock = RLock()
        self.reset()

    def reset(self):
        with self._lock:
            self.active = 0
            self.safe_samples = 0
            self.last_sample = None
            self.current = None
            self.transitions = deque(maxlen=60)
            self.observations = deque(maxlen=60)

    def observe(self, state: DeviceState, requested_top_k=None, requested_max_tokens=None):
        with self._lock:
            now = self.clock()
            target, reasons = sensor_tier(state, signals=self.signals)
            previous = self.active
            interval_elapsed = (self.last_sample is None or now - self.last_sample >= settings.ROUTER_SAMPLE_SECONDS)
            if not self.hysteresis or target > self.active:
                self.active = target
                self.safe_samples = 0
                self.last_sample = now
            elif target == self.active:
                self.safe_samples = 0
                if interval_elapsed:
                    self.last_sample = now
            elif sensor_tier(state, recovery=True, signals=self.signals)[0] >= self.active:
                self.safe_samples = 0
                self.last_sample = now if interval_elapsed else self.last_sample
                reasons = ["Holding tier until resource recovery margins are met"]
            else:
                if interval_elapsed:
                    self.last_sample = now
                    self.safe_samples += 1
                if self.safe_samples >= settings.ROUTER_RECOVERY_SAMPLES:
                    self.active -= 1
                    self.safe_samples = 0
                    reasons = ["Recovered one tier after consecutive safe samples"]
                else:
                    reasons = ["Holding tier for consecutive safe samples"]
            transition = None
            if previous != self.active:
                transition = {"from": TIERS[previous].name, "to": TIERS[self.active].name,
                              "timestamp": state.sampled_at, "reasons": reasons}
                self.transitions.append(transition)
            decision = decision_for(
                self.active, requested_top_k, requested_max_tokens, reasons, self.safe_samples, transition,
            )
            if interval_elapsed or transition or not self.observations:
                self.observations.append({"state": asdict(state), "tier": decision.tier})
            self.current = decision
            return decision

    def history(self):
        with self._lock:
            return {"transitions": list(self.transitions), "observations": list(self.observations)}


def decide_route(device_state, requested_top_k, requested_max_tokens):
    """Evaluate a single independent observation for callers without policy state."""
    level, reasons = sensor_tier(device_state)
    return decision_for(level, requested_top_k, requested_max_tokens, reasons)


live_router = ResourceRouter()

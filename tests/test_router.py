from app.core.device_state import DeviceState, ThermalState
from app.inference.router import decide_route


def _state(
    ram_available_mb=4000.0,
    ram_total_mb=8000.0,
    cpu_percent=20.0,
    battery_percent=80.0,
    battery_charging=True,
    thermal_state=ThermalState.NORMAL,
):
    return DeviceState(
        ram_available_mb=ram_available_mb,
        ram_total_mb=ram_total_mb,
        cpu_percent=cpu_percent,
        battery_percent=battery_percent,
        battery_charging=battery_charging,
        thermal_state=thermal_state,
    )


def test_normal_conditions_apply_green_ceiling():
    decision = decide_route(_state(), requested_top_k=6, requested_max_tokens=512)
    assert decision.path == "standard"
    assert decision.top_k == 6
    assert decision.tier == "Green"
    assert decision.max_tokens == 384


def test_low_ram_triggers_fast_path():
    decision = decide_route(
        _state(ram_available_mb=200.0), requested_top_k=6, requested_max_tokens=512
    )
    assert decision.path == "fast"
    assert any("RAM" in r for r in decision.reasons)


def test_low_battery_not_charging_triggers_fast_path():
    decision = decide_route(
        _state(battery_percent=5.0, battery_charging=False),
        requested_top_k=6,
        requested_max_tokens=512,
    )
    assert decision.path == "fast"
    assert any("battery" in r for r in decision.reasons)


def test_critical_battery_applies_while_charging():
    decision = decide_route(
        _state(battery_percent=5.0, battery_charging=True),
        requested_top_k=6,
        requested_max_tokens=512,
    )
    assert decision.tier == "Critical"


def test_hot_thermal_state_triggers_fast_path():
    decision = decide_route(
        _state(thermal_state=ThermalState.HOT), requested_top_k=6, requested_max_tokens=512
    )
    assert decision.path == "fast"
    assert any("thermal" in r for r in decision.reasons)


def test_fast_path_never_exceeds_fast_path_ceilings():
    from app.core.config import settings

    decision = decide_route(
        _state(ram_available_mb=200.0), requested_top_k=10, requested_max_tokens=4000
    )
    assert decision.top_k <= settings.FAST_PATH_TOP_K
    assert decision.max_tokens <= settings.FAST_PATH_MAX_TOKENS


def test_fast_path_never_grants_more_than_requested():
    """Router only tightens, never loosens what the caller asked for."""
    decision = decide_route(
        _state(ram_available_mb=200.0), requested_top_k=1, requested_max_tokens=50
    )
    assert decision.top_k <= 1
    assert decision.max_tokens <= 50


def test_missing_battery_info_does_not_trigger_low_battery_path():
    """A desktop with no battery shouldn't be treated as low-battery-constrained."""
    decision = decide_route(
        _state(battery_percent=None, battery_charging=None),
        requested_top_k=6,
        requested_max_tokens=512,
    )
    assert decision.path == "standard"


def test_unknown_thermal_state_does_not_trigger_fast_path():
    decision = decide_route(
        _state(thermal_state=ThermalState.UNKNOWN), requested_top_k=6, requested_max_tokens=512
    )
    assert decision.path == "standard"


def test_fast_path_suppresses_reasoning_by_default():
    decision = decide_route(
        _state(ram_available_mb=200.0), requested_top_k=6, requested_max_tokens=512
    )
    assert decision.suppress_reasoning is True


def test_standard_path_never_suppresses_reasoning():
    decision = decide_route(_state(), requested_top_k=6, requested_max_tokens=512)
    assert decision.suppress_reasoning is False


def test_fast_path_reasoning_suppression_can_be_disabled_via_settings(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "FAST_PATH_SUPPRESS_REASONING", False)
    decision = decide_route(
        _state(ram_available_mb=200.0), requested_top_k=6, requested_max_tokens=512
    )
    assert decision.path == "fast"
    assert decision.suppress_reasoning is False


def test_no_requested_max_tokens_falls_back_to_default():
    from app.core.config import settings

    decision = decide_route(_state(), requested_top_k=4, requested_max_tokens=None)
    assert decision.max_tokens == settings.DEFAULT_MAX_TOKENS

"""Current routing policy and underlying sensor availability."""

from dataclasses import asdict

from fastapi import APIRouter

from app.core.config import settings
from app.core.device_state import device_state_provider
from app.inference.router import TIERS, live_router

router = APIRouter()


@router.get("/device-state")
def device_state():
    state = device_state_provider.get_state()
    decision = live_router.observe(state)
    return {**asdict(state), "memory_pressure": state.memory_pressure,
            "current_routing_path": decision.path, "decision": asdict(decision),
            "tiers": [asdict(tier) for tier in TIERS],
            "recovery": {"samples": settings.ROUTER_RECOVERY_SAMPLES, "seconds": settings.ROUTER_SAMPLE_SECONDS,
                         "ram_margin_mib": settings.RAM_RECOVERY_MARGIN_MB,
                         "battery_margin_points": settings.BATTERY_RECOVERY_MARGIN},
            **live_router.history()}

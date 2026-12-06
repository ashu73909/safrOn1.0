"""Live resource observations with explicit telemetry provenance."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from time import time

from app.core.config import settings


class ThermalState(str, Enum):
    NORMAL = "normal"
    WARM = "warm"
    HOT = "hot"
    CRITICAL = "critical"
    UNKNOWN = "unknown"


@dataclass
class DeviceState:
    ram_available_mb: float
    ram_total_mb: float
    cpu_percent: float
    battery_percent: float | None
    battery_charging: bool | None
    thermal_state: ThermalState
    sampled_at: float = field(default_factory=time)
    origin: str = "OS / psutil"

    @property
    def memory_pressure(self):
        return 1 - self.ram_available_mb / self.ram_total_mb if self.ram_total_mb else None


class DeviceStateProvider(ABC):
    @abstractmethod
    def get_state(self) -> DeviceState: ...


def _memory_scope(available, total):
    root = Path("/sys/fs/cgroup")
    for limit_path, usage_path in (
        (root / "memory.max", root / "memory.current"),
        (root / "memory/memory.limit_in_bytes", root / "memory/memory.usage_in_bytes"),
    ):
        try:
            limit, used = int(limit_path.read_text()), int(usage_path.read_text())
        except (ValueError, OSError):
            continue
        if 0 < limit <= total:
            return max(0, min(available, limit - used)), limit, "Container cgroup memory / VM CPU"
    origin = "Container Linux VM / psutil" if Path("/.dockerenv").exists() else "OS / psutil"
    return available, total, origin


class PsutilDeviceStateProvider(DeviceStateProvider):
    def get_state(self):
        import psutil

        vm = psutil.virtual_memory()
        available, total, origin = _memory_scope(vm.available, vm.total)
        is_container = origin.startswith("Container")
        battery = None
        thermal = ThermalState.UNKNOWN
        if not is_container:
            try:
                battery = psutil.sensors_battery()
            except (AttributeError, OSError, NotImplementedError):
                pass
            try:
                temps = psutil.sensors_temperatures()
                hottest = max((reading.current for group in temps.values() for reading in group
                               if reading.current is not None), default=None)
                if hottest is not None:
                    thermal = (ThermalState.CRITICAL if hottest >= settings.THERMAL_CRITICAL_C else
                               ThermalState.HOT if hottest >= settings.THERMAL_HOT_C else
                               ThermalState.WARM if hottest >= settings.THERMAL_WARM_C else ThermalState.NORMAL)
            except (AttributeError, OSError, NotImplementedError):
                pass
        mib = 1024**2
        return DeviceState(available / mib, total / mib, psutil.cpu_percent(),
                           battery.percent if battery else None,
                           battery.power_plugged if battery else None, thermal, origin=origin)


device_state_provider = PsutilDeviceStateProvider()
